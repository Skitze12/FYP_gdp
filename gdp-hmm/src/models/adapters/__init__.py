"""Adapters that wrap third_party/top_solutions/* behind the same model contract, so that
``test.py`` evaluates them with exactly the same data pipeline and metrics as our own models."""
from ...utils.registry import import_submodules

import_submodules(__name__)
