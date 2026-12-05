import contextlib
import copy
import json
import math
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ..data import build_loaders
from ..losses import build_loss
from ..models import build_model
from ..utils.config import save_config
from ..utils.torch_utils import (autocast_ctx, count_params, get_logger, get_rng_state, seed_everything,
                                 set_rng_state, to_device)
from .builders import build_optimizer, build_scheduler
from .checkpoint import load_checkpoint, save_checkpoint
from .evaluator import evaluate


class ModelEMA:
    """Exponential Moving Average of model weights with step-warmup ramp (zero overhead on small/medium models)."""

    def __init__(self, model, decay=0.995):
        self.decay = float(decay)
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)

    def state_dict(self):
        return {"decay": self.decay, "updates": self.updates, "module": self.module.state_dict()}

    def load_state_dict(self, st):
        self.decay = float(st.get("decay", self.decay))
        self.updates = int(st.get("updates", 0))
        self.module.load_state_dict(st["module"])


class Trainer:
    """Architecture-agnostic trainer supporting single-GPU, optional Model EMA, and multi-GPU DDP (torchrun).

    Checkpoints: ``last.pt`` (everything needed to resume, written every epoch) and ``best.pt``
    (weights of the best validation epoch — EMA weights if EMA is enabled).
    """

    def __init__(self, cfg, run_dir, resume=None):
        self.cfg, self.run_dir = cfg, run_dir

        # Detect torchrun DDP environment automatically (zero overhead in single-GPU runs)
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.distributed = self.world_size > 1
        self.is_main = (self.rank == 0)
        self._created_pg = False

        want = str(cfg.get("device", "cuda"))
        use_cuda = (want == "cuda" and torch.cuda.is_available())
        if self.distributed:
            if use_cuda:
                torch.cuda.set_device(self.local_rank)
                self.device = torch.device(f"cuda:{self.local_rank}")
                backend = "nccl"
            else:
                self.device = torch.device("cpu")
                backend = "gloo"
            if not dist.is_initialized():
                dist.init_process_group(backend=backend)
                self._created_pg = True
        else:
            self.device = torch.device(want if (want != "cuda" or torch.cuda.is_available()) else "cpu")

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        if self.is_main:
            os.makedirs(run_dir, exist_ok=True)
        if self.distributed:
            dist.barrier()

        log_path = os.path.join(run_dir, "train.log") if self.is_main else None
        self.log = get_logger(f"trainer_r{self.rank}" if self.distributed else "trainer", log_path)
        seed_everything(int(cfg.seed) + self.rank)

        self.amp = str(cfg.train.get("amp", "none")).lower()

        self.train_loader, self.val_loader, info = build_loaders(
            cfg, distributed=self.distributed, rank=self.rank, world_size=self.world_size
        )
        self.train_sampler = info.get("train_sampler")

        self.raw_model = build_model(cfg, info["in_channels"]).to(self.device)
        ema_decay = cfg.train.get("ema_decay")
        self.ema = ModelEMA(self.raw_model, decay=float(ema_decay)) if (ema_decay and float(ema_decay) > 0.0) else None

        if self.distributed:
            ddp_kwargs = {"device_ids": [self.local_rank], "output_device": self.local_rank} if self.device.type == "cuda" else {}
            self.model = DDP(self.raw_model, find_unused_parameters=False, **ddp_kwargs)
        else:
            self.model = self.raw_model

        self.loss_fn = build_loss(cfg).to(self.device)
        self.optimizer = build_optimizer(cfg, self.raw_model)

        lim = cfg.train.get("limit_batches")
        self.n_batches = len(self.train_loader) if lim is None else min(len(self.train_loader), int(lim))
        self.accum = max(1, int(cfg.train.get("accum_steps", 1)))
        self.steps_per_epoch = math.ceil(self.n_batches / self.accum)
        self.scheduler = build_scheduler(cfg, self.optimizer, self.steps_per_epoch)
        self.plateau = isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)

        self.scaler = None
        if self.amp in ("fp16", "float16", "half") and self.device.type == "cuda":
            try:
                self.scaler = torch.amp.GradScaler("cuda")
            except (AttributeError, TypeError):
                self.scaler = torch.cuda.amp.GradScaler()

        self.writer = None
        if self.is_main:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(os.path.join(run_dir, "tb"))
            except Exception:  # noqa: BLE001
                pass

        self.start_epoch, self.best, self.global_step = 0, None, 0
        self.bad_epochs = 0
        if self.is_main:
            save_config(cfg, os.path.join(run_dir, "config.yaml"))
            ema_str = f" ema={self.ema.decay}" if self.ema else ""
            ddp_str = f" ddp={self.world_size}x" if self.distributed else ""
            self.log.info(
                f"model={cfg.model.name} params={count_params(self.raw_model) / 1e6:.2f}M in_channels={info['in_channels']} "
                f"device={self.device} amp={self.amp}{ema_str}{ddp_str} train_batches/epoch={self.n_batches} accum={self.accum}"
            )
        if resume:
            self._load(resume)

    # ------------------------------------------------------------------ state
    def _state(self, epoch):
        return {
            "model": self.raw_model.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "epoch": epoch,  # last COMPLETED epoch (0-based)
            "global_step": self.global_step,
            "best": self.best,
            "bad_epochs": self.bad_epochs,
            "rng": get_rng_state(),
            "config": self.cfg.to_dict(),
        }

    def _load(self, path):
        ck = load_checkpoint(path)
        self.raw_model.load_state_dict(ck["model"])
        if self.ema is not None:
            if ck.get("ema"):
                self.ema.load_state_dict(ck["ema"])
            else:
                self.ema.module.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        if self.scaler is not None and ck.get("scaler"):
            self.scaler.load_state_dict(ck["scaler"])
        self.start_epoch = int(ck["epoch"]) + 1
        self.global_step = int(ck.get("global_step", 0))
        self.best = ck.get("best")
        self.bad_epochs = int(ck.get("bad_epochs", 0))
        if ck.get("rng") and not self.distributed:
            set_rng_state(ck["rng"])
        if self.is_main:
            self.log.info(f"resumed from {path}: continuing at epoch {self.start_epoch + 1}, best={self.best}")

    # ------------------------------------------------------------------ loops
    def train_one_epoch(self, epoch):
        cfg, model = self.cfg, self.model
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        model.train()
        self.optimizer.zero_grad(set_to_none=True)
        clip = cfg.train.get("grad_clip")
        log_every = max(1, int(cfg.train.get("log_every", 20)))
        sums, n_seen = {}, 0
        for i, batch in enumerate(self.train_loader):
            if i >= self.n_batches:
                break
            batch = to_device(batch, self.device)
            is_step = ((i + 1) % self.accum == 0) or ((i + 1) == self.n_batches)
            sync_ctx = (
                self.model.no_sync()
                if (self.distributed and not is_step)
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with autocast_ctx(self.device, self.amp):
                    out = model(batch)
                loss, parts = self.loss_fn(out, batch)  # computed in fp32, outside autocast

                finite = bool(torch.isfinite(loss))
                if self.distributed:
                    ok = torch.tensor(1 if finite else 0, device=self.device, dtype=torch.int32)
                    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                    finite = (ok.item() == 1)
                if not finite:
                    if self.is_main:
                        self.log.warning(f"non-finite loss at epoch {epoch + 1} batch {i}; skipping")
                    self.optimizer.zero_grad(set_to_none=True)
                    continue

                scaled = loss / self.accum
                if self.scaler is not None:
                    self.scaler.scale(scaled).backward()
                else:
                    scaled.backward()

            if is_step:
                if clip:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), float(clip))
                stepped = True
                if self.scaler is not None:
                    scale_before = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    stepped = self.scaler.get_scale() >= scale_before
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                if stepped:
                    if self.ema is not None:
                        self.ema.update(self.raw_model)
                    if not self.plateau:
                        self.scheduler.step()
                self.global_step += 1

            loss_val = float(loss.detach())
            sums["loss"] = sums.get("loss", 0.0) + loss_val
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n_seen += 1
            if self.is_main and i % log_every == 0:
                self.log.info(
                    f"epoch {epoch + 1} [{i + 1}/{self.n_batches}] loss {loss_val:.4f} "
                    f"lr {self.optimizer.param_groups[0]['lr']:.2e}"
                )

        if self.distributed:
            keys = sorted(sums.keys())
            vec = torch.tensor([sums[k] for k in keys] + [float(n_seen)], device=self.device, dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            denom = max(1.0, float(vec[-1].item()))
            return {k: float(vec[idx].item()) / denom for idx, k in enumerate(keys)}
        return {k: v / max(1, n_seen) for k, v in sums.items()}

    def fit(self):
        cfg = self.cfg
        epochs = int(cfg.train.epochs)
        stop = epochs
        per_run = cfg.train.get("max_epochs_this_run")
        if per_run:
            stop = min(epochs, self.start_epoch + int(per_run))
        vcfg = cfg.val
        metric, mode = str(vcfg.get("metric", "dose_score")), str(vcfg.get("mode", "min"))
        metric_names = list(vcfg.get("metrics", [metric]))
        if metric not in metric_names:
            metric_names.append(metric)
        save_every = max(1, int(cfg.get("checkpoint", {}).get("save_every", 1)))

        es = cfg.train.get("early_stopping") or {}
        es_patience = int(es.get("patience", 0)) if es else 0
        es_delta = float(es.get("min_delta", 0.0)) if es else 0.0
        if es_patience > 0 and self.bad_epochs >= es_patience:
            if self.is_main:
                self.log.info(f"already early-stopped ({self.bad_epochs} validation epochs without improvement): nothing to do")
            return self.best

        try:
            for epoch in range(self.start_epoch, stop):
                t0 = time.time()
                tr = self.train_one_epoch(epoch)
                rec = {"epoch": epoch + 1, "lr": self.optimizer.param_groups[0]["lr"]}
                rec.update({f"train/{k}": v for k, v in tr.items()})

                improved = False
                should_stop = False
                cur_val = None
                do_val = ((epoch + 1) % int(vcfg.get("every", 1)) == 0) or (epoch + 1 == epochs)

                if self.is_main:
                    if do_val:
                        eval_model = self.ema.module if self.ema is not None else self.raw_model
                        res = evaluate(eval_model, self.val_loader, cfg, self.device, metric_names, self.loss_fn,
                                       self.amp, vcfg.get("limit_batches"))
                        rec.update({f"val/{k}": v for k, v in res["mean"].items()})
                        cur_val = float(res["mean"][metric])
                        prev_best = self.best
                        improved = prev_best is None or (cur_val < prev_best if mode == "min" else cur_val > prev_best)
                        if improved:
                            self.best = cur_val
                        gain = prev_best is None or (cur_val < prev_best - es_delta if mode == "min" else cur_val > prev_best + es_delta)
                        self.bad_epochs = 0 if gain else self.bad_epochs + 1

                    if (epoch + 1) % save_every == 0 or epoch + 1 >= stop or improved:
                        save_checkpoint(os.path.join(self.run_dir, "last.pt"), self._state(epoch))
                    if improved:
                        best_model = self.ema.module if self.ema is not None else self.raw_model
                        save_checkpoint(os.path.join(self.run_dir, "best.pt"), {
                            "model": best_model.state_dict(), "epoch": epoch, "metric": metric,
                            "best": self.best, "config": cfg.to_dict(),
                        })

                    rec["time_s"] = time.time() - t0
                    self.log.info(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items())
                                  + (" *best*" if improved else ""))
                    with open(os.path.join(self.run_dir, "history.jsonl"), "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    if self.writer:
                        for k, v in rec.items():
                            if k != "epoch" and isinstance(v, (int, float)):
                                self.writer.add_scalar(k, v, epoch + 1)
                    if es_patience > 0 and self.bad_epochs >= es_patience:
                        self.log.info(f"early stopping: no improvement of {metric} for {self.bad_epochs} validation epochs")
                        with open(os.path.join(self.run_dir, "early_stopped.txt"), "w") as f:
                            f.write(f"epoch {epoch + 1}\n")
                        should_stop = True

                if self.distributed:
                    # Sync plateau metric & early-stopping decision cleanly across all ranks
                    sync_t = torch.tensor(
                        [1.0 if should_stop else 0.0, cur_val if cur_val is not None else 0.0],
                        device=self.device,
                        dtype=torch.float64,
                    )
                    dist.broadcast(sync_t, src=0)
                    should_stop = (sync_t[0].item() > 0.5)
                    if do_val and self.plateau:
                        self.scheduler.step(float(sync_t[1].item()))
                    dist.barrier()
                else:
                    if do_val and self.plateau and cur_val is not None:
                        self.scheduler.step(cur_val)

                if should_stop:
                    break
        finally:
            if self.writer:
                self.writer.close()
            if self.is_main:
                self.log.info(f"finished (best {metric} = {self.best})")
            if self._created_pg and dist.is_initialized():
                dist.destroy_process_group()
        return self.best
