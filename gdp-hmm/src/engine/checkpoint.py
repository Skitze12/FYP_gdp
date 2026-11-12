import os

import torch


def save_checkpoint(path, state):
    """Atomic write (a crash mid-save never corrupts last.pt)."""
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, map_location="cpu"):
    # full state incl. RNG / config -> not just tensors
    return torch.load(path, map_location=map_location, weights_only=False)


def find_resume(run_dir, spec):
    """spec: None -> no resume | 'auto' -> run_dir/last.pt if it exists | explicit path."""
    if not spec:
        return None
    if spec == "auto":
        p = os.path.join(run_dir, "last.pt")
        return p if os.path.isfile(p) else None
    if not os.path.isfile(spec):
        raise FileNotFoundError(f"--resume checkpoint not found: {spec}")
    return spec
