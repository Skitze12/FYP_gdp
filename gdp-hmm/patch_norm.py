#!/usr/bin/env python
"""One-off patch for src/models/base_u_net.py: adds the norm kinds `layer` (GroupNorm with 1 group), `none`, and `groupN` (e.g. group4, group16, group32),
next to the existing instance | batch | group. With `none` the convolutions get a bias (they are bias-free when a norm follows).
Usage (project root):   python patch_norm.py src/models/base_u_net.py
Stops without writing if your copy differs from the version it expects."""
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else "src/models/base_u_net.py")
s = p.read_text()
if '"layer"' in s:
    sys.exit("already patched")
edits = [
    ('''    if kind == "group":
        return nn.GroupNorm(min(8, ch), ch)
    raise ValueError''',
     '''    if kind == "group":
        return nn.GroupNorm(min(8, ch), ch)
    if kind == "layer":                                    # one group = normalise over all channels and voxels of a sample
        return nn.GroupNorm(1, ch)
    if kind == "none":
        return nn.Identity()
    if kind.startswith("group") and kind[5:].isdigit():    # group4, group16, group32 ...
        g = min(int(kind[5:]), ch)
        if ch % g:
            raise ValueError(f"norm '{kind}': {ch} channels are not divisible by {g} groups")
        return nn.GroupNorm(g, ch)
    raise ValueError'''),
    ('nn.Conv3d(a, b, 3, padding=1, bias=False)', 'nn.Conv3d(a, b, 3, padding=1, bias=(norm == "none"))'),
]
for old, new in edits:
    if s.count(old) != 1:
        sys.exit(f"cannot patch: expected exactly one match of:\n{old}\nfound {s.count(old)}; nothing written")
    s = s.replace(old, new)
p.write_text(s)
print("patched", p)
