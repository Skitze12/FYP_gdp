import math

import torch


def build_optimizer(cfg, model):
    t = cfg.train
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)  # no weight decay on norms / biases
    groups = [
        {"params": decay, "weight_decay": float(t.weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    name = str(t.get("optimizer", "adamw")).lower()
    lr = float(t.lr)
    use_fused = bool(t.get("fused_optimizer", True)) and len(groups) > 0 and all(
        p.is_cuda for g in groups for p in g["params"]
    )
    if name == "adamw":
        if use_fused:
            try:
                return torch.optim.AdamW(groups, lr=lr, betas=tuple(t.get("betas", [0.9, 0.999])), fused=True)
            except (TypeError, RuntimeError):
                pass
        return torch.optim.AdamW(groups, lr=lr, betas=tuple(t.get("betas", [0.9, 0.999])))
    if name == "adam":
        if use_fused:
            try:
                return torch.optim.Adam(groups, lr=lr, betas=tuple(t.get("betas", [0.9, 0.999])), fused=True)
            except (TypeError, RuntimeError):
                pass
        return torch.optim.Adam(groups, lr=lr, betas=tuple(t.get("betas", [0.9, 0.999])))
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=float(t.get("momentum", 0.99)), nesterov=True)
    raise ValueError(f"unknown optimizer '{name}'")


def build_scheduler(cfg, optimizer, steps_per_epoch):
    """LR schedule. cosine / poly / constant: per optimizer step with linear warm-up. plateau: ReduceLROnPlateau, stepped once per validation epoch."""
    t = cfg.train
    s = t.get("scheduler", {}) or {}
    name = str(s.get("name", "cosine")).lower()
    if name == "plateau":
        # ReduceLROnPlateau on the monitored validation metric (val.metric / val.mode). It is stepped ONCE per validation epoch by the Trainer, not per optimizer step.
        # No warm-up. scheduler.factor (0.75), patience (3), threshold (1e-4, relative) and min_lr follow the top solution's training script.
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=str(cfg.val.get("mode", "min")), factor=float(s.get("factor", 0.75)), patience=int(s.get("patience", 3)),
            threshold=float(s.get("threshold", 1e-4)), min_lr=float(s.get("min_lr", 0.0)))
    total = max(1, int(t.epochs) * steps_per_epoch)
    warmup = int(float(s.get("warmup_epochs", 0)) * steps_per_epoch)
    min_ratio = float(s.get("min_lr", 0.0)) / float(t.lr)
    t0_steps = max(1, int(float(s.get("T_0_epochs", max(1, int(t.epochs) // 3))) * steps_per_epoch))
    t_mult = max(1, int(s.get("T_mult", 1)))

    def lr_lambda(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if name == "cosine_restarts":
            rem = step - warmup
            cur_len = t0_steps
            while rem >= cur_len:
                rem -= cur_len
                cur_len *= t_mult
            pos = rem / max(1, cur_len)
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * pos))
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        if name == "constant":
            return 1.0
        if name == "poly":
            return max(min_ratio, (1.0 - progress) ** float(s.get("power", 0.9)))
        if name == "cosine":
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"unknown scheduler '{name}'")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
