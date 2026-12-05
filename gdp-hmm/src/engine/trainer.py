import json
import math
import os
import time

import torch

from ..data import build_loaders
from ..losses import build_loss
from ..models import build_model
from ..utils.config import save_config
from ..utils.torch_utils import (autocast_ctx, count_params, get_logger, get_rng_state, seed_everything,
                                 set_rng_state, to_device)
from .builders import build_optimizer, build_scheduler
from .checkpoint import load_checkpoint, save_checkpoint
from .evaluator import evaluate


class Trainer:
    """Architecture-agnostic trainer. Everything model/loss/data specific comes from the config registries.

    Checkpoints: ``last.pt`` (everything needed to resume, written every epoch) and ``best.pt``
    (weights of the best validation epoch). ``resume`` is a path to a checkpoint (see engine.checkpoint.find_resume).
    """

    def __init__(self, cfg, run_dir, resume=None):
        self.cfg, self.run_dir = cfg, run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.log = get_logger("trainer", os.path.join(run_dir, "train.log"))
        seed_everything(int(cfg.seed))

        want = str(cfg.get("device", "cuda"))
        self.device = torch.device(want if (want != "cuda" or torch.cuda.is_available()) else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.amp = str(cfg.train.get("amp", "none")).lower()

        self.train_loader, self.val_loader, info = build_loaders(cfg)
        self.model = build_model(cfg, info["in_channels"]).to(self.device)
        self.loss_fn = build_loss(cfg).to(self.device)
        self.optimizer = build_optimizer(cfg, self.model)

        lim = cfg.train.get("limit_batches")
        self.n_batches = len(self.train_loader) if lim is None else min(len(self.train_loader), int(lim))
        self.accum = max(1, int(cfg.train.get("accum_steps", 1)))
        self.steps_per_epoch = math.ceil(self.n_batches / self.accum)
        self.scheduler = build_scheduler(cfg, self.optimizer, self.steps_per_epoch)
        self.plateau = isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)   # stepped per validation epoch, not per optimizer step

        self.scaler = None
        if self.amp in ("fp16", "float16", "half") and self.device.type == "cuda":
            try:
                self.scaler = torch.amp.GradScaler("cuda")
            except (AttributeError, TypeError):
                self.scaler = torch.cuda.amp.GradScaler()

        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(os.path.join(run_dir, "tb"))
        except Exception:  # noqa: BLE001  (tensorboard is optional)
            pass

        self.start_epoch, self.best, self.global_step = 0, None, 0
        self.bad_epochs = 0                                                       # validation epochs without improvement (early stopping)
        save_config(cfg, os.path.join(run_dir, "config.yaml"))
        self.log.info(
            f"model={cfg.model.name} params={count_params(self.model) / 1e6:.2f}M in_channels={info['in_channels']} "
            f"device={self.device} amp={self.amp} train_batches/epoch={self.n_batches} accum={self.accum}"
        )
        if resume:
            self._load(resume)

    # ------------------------------------------------------------------ state
    def _state(self, epoch):
        return {
            "model": self.model.state_dict(),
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
        self.model.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        if self.scaler is not None and ck.get("scaler"):
            self.scaler.load_state_dict(ck["scaler"])
        self.start_epoch = int(ck["epoch"]) + 1
        self.global_step = int(ck.get("global_step", 0))
        self.best = ck.get("best")
        self.bad_epochs = int(ck.get("bad_epochs", 0))
        if ck.get("rng"):
            set_rng_state(ck["rng"])
        self.log.info(f"resumed from {path}: continuing at epoch {self.start_epoch + 1}, best={self.best}")

    # ------------------------------------------------------------------ loops
    def train_one_epoch(self, epoch):
        cfg, model = self.cfg, self.model
        model.train()
        self.optimizer.zero_grad(set_to_none=True)
        clip = cfg.train.get("grad_clip")
        log_every = max(1, int(cfg.train.get("log_every", 20)))
        sums, n_seen = {}, 0
        for i, batch in enumerate(self.train_loader):
            if i >= self.n_batches:
                break
            batch = to_device(batch, self.device)
            with autocast_ctx(self.device, self.amp):
                out = model(batch)
            loss, parts = self.loss_fn(out, batch)  # computed in fp32, outside autocast
            if not torch.isfinite(loss):
                self.log.warning(f"non-finite loss at epoch {epoch + 1} batch {i}; skipping")
                self.optimizer.zero_grad(set_to_none=True)
                continue

            scaled = loss / self.accum
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()

            if (i + 1) % self.accum == 0 or (i + 1) == self.n_batches:
                if clip:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
                stepped = True
                if self.scaler is not None:
                    scale_before = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    stepped = self.scaler.get_scale() >= scale_before
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                if stepped and not self.plateau:
                    self.scheduler.step()
                self.global_step += 1

            loss_val = float(loss.detach())
            sums["loss"] = sums.get("loss", 0.0) + loss_val
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n_seen += 1
            if i % log_every == 0:
                self.log.info(
                    f"epoch {epoch + 1} [{i + 1}/{self.n_batches}] loss {loss_val:.4f} "
                    f"lr {self.optimizer.param_groups[0]['lr']:.2e}"
                )
        return {k: v / max(1, n_seen) for k, v in sums.items()}

    def fit(self):
        cfg = self.cfg
        epochs = int(cfg.train.epochs)
        stop = epochs
        per_run = cfg.train.get("max_epochs_this_run")  # e.g. for time-limited jobs / tests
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
            self.log.info(f"already early-stopped ({self.bad_epochs} validation epochs without improvement): nothing to do")
            return self.best

        for epoch in range(self.start_epoch, stop):
            t0 = time.time()
            tr = self.train_one_epoch(epoch)
            rec = {"epoch": epoch + 1, "lr": self.optimizer.param_groups[0]["lr"]}
            rec.update({f"train/{k}": v for k, v in tr.items()})

            improved = False
            if (epoch + 1) % int(vcfg.get("every", 1)) == 0 or epoch + 1 == epochs:
                res = evaluate(self.model, self.val_loader, cfg, self.device, metric_names, self.loss_fn,
                               self.amp, vcfg.get("limit_batches"))
                rec.update({f"val/{k}": v for k, v in res["mean"].items()})
                cur = res["mean"][metric]
                prev_best = self.best
                improved = prev_best is None or (cur < prev_best if mode == "min" else cur > prev_best)
                if improved:
                    self.best = cur
                gain = prev_best is None or (cur < prev_best - es_delta if mode == "min" else cur > prev_best + es_delta)
                self.bad_epochs = 0 if gain else self.bad_epochs + 1
                if self.plateau:
                    self.scheduler.step(cur)

            if (epoch + 1) % save_every == 0 or epoch + 1 >= stop or improved:
                save_checkpoint(os.path.join(self.run_dir, "last.pt"), self._state(epoch))
            if improved:
                save_checkpoint(os.path.join(self.run_dir, "best.pt"), {
                    "model": self.model.state_dict(), "epoch": epoch, "metric": metric,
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
                break
        if self.writer:
            self.writer.close()
        self.log.info(f"finished (best {metric} = {self.best})")
        return self.best
