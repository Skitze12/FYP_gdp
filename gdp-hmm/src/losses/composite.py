import torch.nn as nn

from ..utils.registry import LOSSES


class CompositeLoss(nn.Module):
    """Weighted sum of registered losses, built from the ``loss:`` list of the config.

    Item fields: name (required), weight (1.0), key (output to supervise, 'pred'),
    target_key ('label'), params ({} - passed to the loss constructor).
    Returns (total, {label: detached value}) so every component can be logged.
    """

    def __init__(self, items):
        super().__init__()
        self.labels, self.weights, self.keys, self.target_keys = [], [], [], []
        fns = []
        for i, item in enumerate(items):
            item = dict(item)
            name = item.pop("name")
            key = item.pop("key", "pred")
            label = name if key == "pred" else f"{name}@{key}"
            if label in self.labels:
                label = f"{label}_{i}"
            self.labels.append(label)
            self.weights.append(float(item.pop("weight", 1.0)))
            self.keys.append(key)
            self.target_keys.append(item.pop("target_key", "label"))
            fns.append(LOSSES.get(name)(**(item.pop("params", None) or {})))
        self.fns = nn.ModuleList(fns)

    def forward(self, out, batch):
        total = 0.0
        parts = {}
        for label, w, key, tkey, fn in zip(self.labels, self.weights, self.keys, self.target_keys, self.fns):
            if key not in out:
                raise KeyError(f"loss '{label}' needs model output '{key}', model returned {sorted(out)}")
            v = fn(out[key].float(), batch[tkey].float(), batch)
            parts[label] = v.detach()
            total = total + w * v
        return total, parts
