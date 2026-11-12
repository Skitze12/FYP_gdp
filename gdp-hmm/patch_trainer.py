#!/usr/bin/env python
"""One-off patch for src/engine/trainer.py: adds (1) the plateau scheduler (stepped once per validation epoch with the monitored metric) and
(2) optional early stopping (train.early_stopping: {patience: N, min_delta: 0.0}); a run that stops early writes early_stopped.txt, and its counter is kept in last.pt.

    python patch_trainer.py src/engine/trainer.py

It only changes text it finds exactly once and stops WITHOUT writing if your copy differs from the version it expects. Use together with the new src/engine/builders.py."""
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else "src/engine/trainer.py")
s = p.read_text()
if "self.plateau" in s:
    sys.exit("already patched")
edits = [
    ("        self.scheduler = build_scheduler(cfg, self.optimizer, self.steps_per_epoch)\n",
     "        self.scheduler = build_scheduler(cfg, self.optimizer, self.steps_per_epoch)\n"
     "        self.plateau = isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)   # stepped per validation epoch, not per optimizer step\n"),
    ("        self.start_epoch, self.best, self.global_step = 0, None, 0\n",
     "        self.start_epoch, self.best, self.global_step = 0, None, 0\n        self.bad_epochs = 0                                                       # validation epochs without improvement (early stopping)\n"),
    ('            "best": self.best,\n            "rng": get_rng_state(),\n',
     '            "best": self.best,\n            "bad_epochs": self.bad_epochs,\n            "rng": get_rng_state(),\n'),
    ('        self.best = ck.get("best")\n',
     '        self.best = ck.get("best")\n        self.bad_epochs = int(ck.get("bad_epochs", 0))\n'),
    ("                self.scheduler.step()\n                self.global_step += 1\n",
     "                if not self.plateau:\n                    self.scheduler.step()\n                self.global_step += 1\n"),
    ("        for epoch in range(self.start_epoch, stop):\n            t0 = time.time()\n",
     '        es = cfg.train.get("early_stopping") or {}\n'
     '        es_patience = int(es.get("patience", 0)) if es else 0\n'
     '        es_delta = float(es.get("min_delta", 0.0)) if es else 0.0\n'
     '        if es_patience > 0 and self.bad_epochs >= es_patience:\n'
     '            self.log.info(f"already early-stopped ({self.bad_epochs} validation epochs without improvement): nothing to do")\n'
     '            return self.best\n\n'
     "        for epoch in range(self.start_epoch, stop):\n            t0 = time.time()\n"),
    ('                improved = self.best is None or (cur < self.best if mode == "min" else cur > self.best)\n                if improved:\n                    self.best = cur\n',
     '                prev_best = self.best\n'
     '                improved = prev_best is None or (cur < prev_best if mode == "min" else cur > prev_best)\n'
     '                if improved:\n                    self.best = cur\n'
     '                gain = prev_best is None or (cur < prev_best - es_delta if mode == "min" else cur > prev_best + es_delta)\n'
     '                self.bad_epochs = 0 if gain else self.bad_epochs + 1\n'
     '                if self.plateau:\n                    self.scheduler.step(cur)\n'),
    ("                        self.writer.add_scalar(k, v, epoch + 1)\n        if self.writer:\n            self.writer.close()\n",
     "                        self.writer.add_scalar(k, v, epoch + 1)\n"
     "            if es_patience > 0 and self.bad_epochs >= es_patience:\n"
     '                self.log.info(f"early stopping: no improvement of {metric} for {self.bad_epochs} validation epochs")\n'
     '                with open(os.path.join(self.run_dir, "early_stopped.txt"), "w") as f:\n'
     '                    f.write(f"epoch {epoch + 1}\\n")\n'
     "                break\n"
     "        if self.writer:\n            self.writer.close()\n"),
]
for old, new in edits:
    if s.count(old) != 1:
        sys.exit(f"cannot patch: expected exactly one match of:\n{old}\nfound {s.count(old)}; nothing written")
    s = s.replace(old, new)
p.write_text(s)
print("patched", p)
