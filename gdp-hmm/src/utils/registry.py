"""Tiny name -> object registries (models, losses, metrics, datasets).

Adding a component = write one file, decorate the class, reference it by name in a YAML.
"""
import importlib
import pkgutil
import warnings


class Registry:
    def __init__(self, kind):
        self.kind = kind
        self._items = {}

    def register(self, name=None):
        def deco(obj):
            key = (name or obj.__name__).lower()
            if key in self._items and self._items[key] is not obj:
                raise KeyError(f"{self.kind} '{key}' is already registered")
            self._items[key] = obj
            return obj

        return deco

    def get(self, name):
        key = str(name).lower()
        if key not in self._items:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {sorted(self._items)}")
        return self._items[key]

    def build(self, name, *args, **kwargs):
        return self.get(name)(*args, **kwargs)

    def names(self):
        return sorted(self._items)

    def __contains__(self, name):
        return str(name).lower() in self._items


MODELS = Registry("model")
LOSSES = Registry("loss")
METRICS = Registry("metric")
DATASETS = Registry("dataset")


def import_submodules(package_name):
    """Import every public submodule/subpackage so their @register decorators run.

    Modules starting with '_' (templates, helpers) are skipped. A module that fails to
    import (e.g. optional dependency missing) only produces a warning.
    """
    pkg = importlib.import_module(package_name)
    for info in pkgutil.iter_modules(pkg.__path__):
        if info.name.startswith("_"):
            continue
        try:
            importlib.import_module(f"{package_name}.{info.name}")
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"Could not import {package_name}.{info.name}: {e!r}")
