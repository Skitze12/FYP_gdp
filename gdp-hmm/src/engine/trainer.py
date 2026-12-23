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
                if backend == "nccl":
                    try:
                        dist.init_process_group(backend=backend, device_id=self.device)
                    except TypeError:
                        dist.init_process_group(backend=backend)
                else:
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

        # Optional warm-start / cross-version weight transfer (e.g. cbno3d_v2 best.pt -> cbno3d_v3 probe/fine-tune)
        init_from = cfg.train.get("init_from")
        if init_from and not resume:
            self._init_from_checkpoint(str(init_from))

        # Optional selective parameter freezing (e.g. V3_p3_probe: train ONLY ['unc_head'] on frozen Ep-30 backbone!)
        self.trainable_prefixes = list(cfg.train.get("trainable_prefixes", []) or [])
        if self.trainable_prefixes:
            self._apply_trainable_prefixes(self.trainable_prefixes)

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
    def _init_from_checkpoint(self, path):
        """Warm-start matching weights (strict=False), supporting wrapper/inner state_dicts (e.g. v2 -> v3)
        AND exact function-preserving ordinal -> OneHotOAR stem morphism (zero Step-0 warm-start shock!)."""
        ck = load_checkpoint(path)
        # Prefer EMA weights when warm-starting from a last.pt checkpoint (best.pt already stores EMA in ck["model"])
        ema_sd = ck.get("ema", {}).get("module") if isinstance(ck, dict) and isinstance(ck.get("ema"), dict) else None
        sd = ema_sd if ema_sd is not None else (ck["model"] if isinstance(ck, dict) and "model" in ck else ck)

        # Strip optional leading "net." prefixes when comparing wrapped vs unwrapped models (e.g. ModelWithHead -> OneHotOAR -> net)
        def _strip_net(d):
            if d and all(k.startswith("net.") for k in d):
                return {k[4:]: v for k, v in d.items()}
            return d

        sd_variants = [sd]
        cur = sd
        for _ in range(4):
            nxt = _strip_net(cur)
            if nxt is not cur:
                sd_variants.append(nxt)
                cur = nxt

        candidates = []
        mod = self.raw_model
        while mod is not None:
            candidates.append(mod)
            mod = getattr(mod, "net", None)
        best_target, best_sd, best_matched = self.raw_model, sd, -1
        for cand in candidates:
            csd = cand.state_dict()
            for sdv in sd_variants:
                matched = sum(1 for k, v in sdv.items() if k in csd and csd[k].shape == v.shape)
                if matched > best_matched:
                    best_target, best_sd, best_matched = cand, sdv, matched

        csd = best_target.state_dict()
        filtered = {k: v for k, v in best_sd.items() if k in csd and csd[k].shape == v.shape}

        # Exact function-preserving stem morphisms for ordinal -> OneHotOAR (+extra at ch 2) and/or PhysicsRayPrior3D (+n_phys at tail):
        # preserves exact Step-0 output y_v3(x_new) == y_v2(x_10) with ZERO warm-start shock!
        morphed = 0
        data_cfg = self.cfg.get("data", {}) or {}
        use_onehot = str(data_cfg.get("oar_mode", "ordinal")).lower() == "onehot"
        n_cls = int(data_cfg.get("n_oar_classes", 30))
        n_roles = 4 if (use_onehot and bool(data_cfg.get("open_set_roles", False))) else 0
        norm_oar = bool(data_cfg.get("norm_oar", True))
        extra = (n_cls + n_roles - 1) if use_onehot else 0
        n_phys = 4 if bool(data_cfg.get("physics_prior", False)) else 0
        if extra > 0 or n_phys > 0:
            for k, v in best_sd.items():
                if k in filtered or k not in csd:
                    continue
                tgt_t = csd[k]
                if not (v.ndim == 5 and tgt_t.ndim == 5 and v.shape[0] == tgt_t.shape[0] and v.shape[2:] == tgt_t.shape[2:]):
                    continue
                delta = int(tgt_t.shape[1]) - int(v.shape[1])
                if extra > 0 and delta in (extra, extra + n_phys) and v.shape[1] >= 3:
                    # Expand ch 2 (ordinal OAR) -> n_cls binary OARs; optional tail n_phys channels stay exact 0.0!
                    w_new = torch.zeros_like(tgt_t, device=v.device, dtype=v.dtype)
                    w_new[:, :2] = v[:, :2]
                    if v.shape[1] > 3:
                        n_after = int(v.shape[1]) - 3
                        w_new[:, 2 + n_cls + n_roles : 2 + n_cls + n_roles + n_after] = v[:, 3:]
                    alphas = torch.tensor(
                        [(1.0 + 4.0 * idx / 30.0) if norm_oar else float(idx) for idx in range(1, n_cls + 1)],
                        device=v.device,
                        dtype=v.dtype,
                    ).view(1, n_cls, 1, 1, 1)
                    w_new[:, 2 : 2 + n_cls] = v[:, 2:3] * alphas
                    filtered[k] = w_new
                    morphed += 1
                elif n_phys > 0 and delta == n_phys:
                    # Tail-only physics append (e.g. source_enc.fine_im 5->9 or ordinal+phys 10->14): copy existing, zero-init tail!
                    w_new = torch.zeros_like(tgt_t, device=v.device, dtype=v.dtype)
                    w_new[:, : v.shape[1]] = v
                    filtered[k] = w_new
                    morphed += 1

        res = best_target.load_state_dict(filtered, strict=False)
        if self.is_main:
            m_str = f", morphed_stems={morphed}" if morphed else ""
            self.log.info(
                f"init_from={path}: loaded {len(filtered)}/{len(csd)} tensors{m_str} "
                f"(missing={len(res.missing_keys)}, skipped_src={len(best_sd) - len(filtered)})"
            )

    def _apply_trainable_prefixes(self, prefixes):
        """Freeze all parameters except those matching any name prefix (matches both full and unwrapped names)."""
        norm = tuple(str(p).strip() for p in prefixes if str(p).strip())
        n_train, n_frozen = 0, 0
        for name, p in self.raw_model.named_parameters():
            stripped = name[4:] if name.startswith("net.") else name
            keep = any(
                name.startswith(pf) or stripped.startswith(pf) or (f".{pf}." in name) or name.endswith(f".{pf}")
                for pf in norm
            )
            p.requires_grad_(keep)
            if keep:
                n_train += p.numel()
            else:
                n_frozen += p.numel()
        if n_train == 0:
            raise ValueError(f"train.trainable_prefixes={prefixes} matched 0 trainable parameters!")
        if self.is_main:
            self.log.info(
                f"trainable_prefixes={list(norm)}: trainable={n_train / 1e3:.1f}K params, frozen={n_frozen / 1e6:.2f}M params"
            )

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

    # Keys that are pure CPU metadata or duplicates of batch['data'] channels 5/6 (saves ~27 MB PCIe copy/step)
    _TRAIN_CPU_ONLY_KEYS = frozenset({
        "beam_plate", "angle_plate", "ori_img_size", "ori_isocenter",
        "n5_crop", "n5_full", "sum5_outside_gy", "prescrbed_dose",
    })

    # ------------------------------------------------------------------ loops
    def _update_oar_id_dropout(self, epoch: int):
        """Optional linear annealing of OneHotOAR.oar_id_dropout from start -> end over anneal_epochs."""
        end_p = self.cfg.data.get("oar_id_dropout_end", None)
        if end_p is None:
            return
        start_p = float(self.cfg.data.get("oar_id_dropout", 0.0))
        end_p = float(end_p)
        anneal_ep = max(1, int(self.cfg.data.get("oar_id_dropout_anneal_epochs", max(1, int(self.cfg.train.epochs) * 2 // 3))))
        frac = min(1.0, max(0.0, float(epoch) / float(anneal_ep)))
        cur_p = start_p + (end_p - start_p) * frac
        for mod in self.raw_model.modules():
            if hasattr(mod, "oar_id_dropout"):
                mod.oar_id_dropout = cur_p

    def train_one_epoch(self, epoch):
        cfg, model = self.cfg, self.model
        self._update_oar_id_dropout(epoch)
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        model.train()
        if self.trainable_prefixes:
            # Keep frozen submodules in eval mode (no BN running-stat drift or unnecessary checkpointing)
            for mod in self.raw_model.modules():
                params = list(mod.parameters(recurse=True))
                if params and not any(p.requires_grad for p in params):
                    mod.eval()
        self.optimizer.zero_grad(set_to_none=True)
        clip = cfg.train.get("grad_clip")
        trainable_params = [p for p in self.raw_model.parameters() if p.requires_grad] if clip else None
        log_every = max(1, int(cfg.train.get("log_every", 20)))
        sums, n_seen = {}, 0
        for i, batch in enumerate(self.train_loader):
            if i >= self.n_batches:
                break
            batch = {
                k: (v if k in self._TRAIN_CPU_ONLY_KEYS else to_device(v, self.device))
                for k, v in batch.items()
            }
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
                    torch.nn.utils.clip_grad_norm_(trainable_params, float(clip))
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

            # Accumulate detached loss scalars on-device (eliminates 7+ GPU->CPU syncs per step!)
            loss_det = loss.detach()
            sums["loss"] = (sums["loss"] + loss_det) if "loss" in sums else loss_det.clone()
            for k, v in parts.items():
                vd = v.detach() if torch.is_tensor(v) else torch.tensor(float(v), device=self.device)
                sums[k] = (sums[k] + vd) if k in sums else vd.clone()
            n_seen += 1
            if self.is_main and i % log_every == 0:
                self.log.info(
                    f"epoch {epoch + 1} [{i + 1}/{self.n_batches}] loss {float(loss_det):.4f} "
                    f"lr {self.optimizer.param_groups[0]['lr']:.2e}"
                )

        if self.distributed:
            keys = sorted(sums.keys())
            vals_f64 = [sums[k].to(torch.float64) for k in keys] + [torch.tensor(float(n_seen), device=self.device, dtype=torch.float64)]
            vec = torch.stack(vals_f64)
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            denom = max(1.0, float(vec[-1].item()))
            return {k: float(vec[idx].item()) / denom for idx, k in enumerate(keys)}
        return {k: float(v.item()) / max(1, n_seen) for k, v in sums.items()}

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
