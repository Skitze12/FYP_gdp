import torch.nn.functional as F


def pad_to_multiple(x, m):
    """Zero-pad the last three dims (D, H, W) up to a multiple of m. Returns (x_padded, original_size)."""
    d, h, w = x.shape[-3:]
    pd, ph, pw = (-d) % m, (-h) % m, (-w) % m
    if pd == ph == pw == 0:
        return x, (d, h, w)
    return F.pad(x, (0, pw, 0, ph, 0, pd)), (d, h, w)


def crop_to(x, size):
    d, h, w = size
    return x[..., :d, :h, :w]
