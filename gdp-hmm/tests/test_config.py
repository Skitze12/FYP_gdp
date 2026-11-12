import os

import pytest

from src.utils.config import deep_merge, load_config, parse_value
from src.utils.registry import Registry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cfgpath(name):
    return os.path.join(ROOT, "configs", "experiments", name)


def test_hierarchy_merges_base_data_model():
    cfg = load_config(cfgpath("unet3d_l1.yaml"))
    assert cfg.train.epochs == 100 and cfg.train.lr == 1e-4        # from base.yaml
    assert cfg.data.name == "gdp_hmm"                                # from data/gdp_hmm.yaml
    assert cfg.model.name == "unet3d" and cfg.model.params.depth == 4  # from models/unet3d.yaml


def test_nested_base_and_dict_vs_list_merge():
    cfg = load_config(cfgpath("abl_unet3d_width32.yaml"))            # base -> unet3d_l1 -> base/data/model
    assert cfg.model.params.base_channels == 32 and cfg.model.params.depth == 4  # dicts merge
    cfg = load_config(cfgpath("abl_unet3d_loss_l1_gradient.yaml"))
    assert [i["name"] for i in cfg.loss] == ["l1", "gradient"]         # lists replace


def test_overrides_and_scientific_notation():
    cfg = load_config(cfgpath("unet3d_l1.yaml"), ["train.lr=3e-4", "model.params.depth=5", "data.debug_n=4", "new.key=[1, 2]"])
    assert cfg.train.lr == pytest.approx(3e-4) and isinstance(cfg.train.lr, float)
    assert cfg.model.params.depth == 5 and cfg.data.debug_n == 4 and cfg.new.key == [1, 2]
    assert parse_value("1e-4") == pytest.approx(1e-4)
    assert parse_value("abc") == "abc" and parse_value("true") is True


def test_bad_override_raises():
    with pytest.raises(ValueError):
        load_config(cfgpath("unet3d_l1.yaml"), ["oops"])


def test_deep_merge_does_not_mutate():
    a = {"x": {"y": 1}}
    b = {"x": {"z": 2}}
    c = deep_merge(a, b)
    assert a == {"x": {"y": 1}} and c == {"x": {"y": 1, "z": 2}}


def test_registry():
    r = Registry("thing")

    @r.register("a")
    class A:
        pass

    assert r.get("A") is A and "a" in r
    with pytest.raises(KeyError):
        r.get("missing")
    with pytest.raises(KeyError):
        r.register("a")(type("B", (), {}))
