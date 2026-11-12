#!/usr/bin/env python
"""One-off patch for src/engine/trainer.py: two optional speed switches, both OFF unless set in the config (so nothing changes by default)
    train.cudnn_benchmark: true     let cuDNN autotune the convolution algorithms (the input size is fixed, so this is safe)
    train.channels_last_3d: true    use the channels_last_3d memory layout for the model (often faster for 3D convolutions with bf16 on recent GPUs)

    python patch_speed.py src/engine/trainer.py

Stops WITHOUT writing if your copy differs from the version it expects. Independent of patch_trainer.py (apply them in either order)."""
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else "src/engine/trainer.py")
s = p.read_text()
if "cudnn_benchmark" in s:
    sys.exit("already patched")
old = '        self.model = build_model(cfg, info["in_channels"]).to(self.device)\n'
new = (old +
       '        torch.backends.cudnn.benchmark = bool(cfg.train.get("cudnn_benchmark", False))      # autotune conv algorithms (fixed input size)\n'
       '        if bool(cfg.train.get("channels_last_3d", False)) and self.device.type == "cuda":\n'
       '            self.model = self.model.to(memory_format=torch.channels_last_3d)\n')
if s.count(old) != 1:
    sys.exit(f"cannot patch: expected exactly one match of:\n{old}found {s.count(old)}; nothing written")
p.write_text(s.replace(old, new))
print("patched", p)
