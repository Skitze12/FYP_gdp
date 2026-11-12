"""YAML configs with hierarchy.

* ``_base_: <path or [paths]>`` (relative to the file) is deep-merged first, later entries win.
* CLI overrides: ``--opts train.lr=1e-4 model.params.depth=5``
* Dicts merge key by key; lists and scalars are replaced.
"""
import copy
import os
import re

import yaml


class AttrDict(dict):
    """dict with attribute access (cfg.train.lr)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v

    def to_dict(self):
        return _to_plain(self)


def _wrap(o):
    if isinstance(o, dict):
        return AttrDict({k: _wrap(v) for k, v in o.items()})
    if isinstance(o, (list, tuple)):
        return [_wrap(v) for v in o]
    return o


def _to_plain(o):
    if isinstance(o, dict):
        return {k: _to_plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_plain(v) for v in o]
    return o


def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path, _chain=()):
    path = os.path.abspath(path)
    if path in _chain:
        raise ValueError(f"Cyclic _base_ reference: {' -> '.join(_chain + (path,))}")
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    bases = d.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged = {}
    for b in bases:
        merged = deep_merge(merged, _load_raw(os.path.join(os.path.dirname(path), b), _chain + (path,)))
    return deep_merge(merged, d)


_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def parse_value(s):
    v = yaml.safe_load(s)
    if isinstance(v, str) and _NUM.match(v.strip()):  # PyYAML reads "1e-4" as a string
        f = float(v)
        return int(f) if re.fullmatch(r"[+-]?\d+", v.strip()) else f
    return v


def set_by_path(d, dotted, value):
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        if not isinstance(cur.get(k), dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def load_config(path, overrides=None):
    d = _load_raw(path)
    for o in overrides or []:
        k, sep, v = o.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got '{o}'")
        set_by_path(d, k.strip(), parse_value(v))
    return _wrap(d)


def save_config(cfg, path):
    plain = cfg.to_dict() if isinstance(cfg, AttrDict) else cfg
    with open(path, "w") as f:
        yaml.safe_dump(plain, f, sort_keys=False)
