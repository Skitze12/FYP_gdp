"""Needs torch. Fast CPU tests on synthetic data: forward shapes, one training run, and --resume exactness."""
import os

import pytest

torch = pytest.importorskip("torch")

from src.engine.checkpoint import find_resume, load_checkpoint  # noqa: E402
from src.engine.trainer import Trainer  # noqa: E402
from src.losses import build_loss  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOKE = os.path.join(ROOT, "configs", "experiments", "smoke_synthetic.yaml")


def make_cfg(tmp, name, extra=()):
    return load_config(SMOKE, [f"output_root={tmp}", f"exp_name={name}", *extra])


def fake_batch(c=4, size=(16, 12, 20)):
    return {"data": torch.rand(2, c, *size), "label": torch.rand(2, 1, *size) * 5, "body": torch.ones(2, 1, *size),
            "oar": (torch.rand(2, 3, *size) > 0.5).float(), "ptv": (torch.rand(2, 2, *size) > 0.5).float(), "id": ["a", "b"]}


@pytest.mark.parametrize("name,params", [
    ("unet3d", {"base_channels": 4, "depth": 3}),               # odd size -> padding path
    ("cascade3d", {"coarse_channels": 4, "coarse_depth": 2, "fine_channels": 4, "fine_depth": 2}),
])
def test_models_forward_and_backward(name, params):
    cfg = load_config(SMOKE, [f"model.name={name}"])
    cfg.model.params = params
    model = build_model(cfg, in_channels=4)
    batch = fake_batch()
    out = model(batch)
    assert out["pred"].shape == batch["label"].shape
    assert (out["pred"] >= 0).all() and (out["pred"] <= 10).all()   # sigmoid * scale_out
    loss, parts = build_loss(cfg)(out, batch)
    loss.backward()
    assert torch.isfinite(loss)


def test_all_losses_run():
    cfg = load_config(SMOKE)
    cfg.loss = [{"name": n, "weight": 1.0} for n in ("l1", "mse", "smooth_l1", "weighted_l1", "gradient", "structure_mean")]
    batch = fake_batch()
    pred = torch.rand_like(batch["label"], requires_grad=True)
    loss, parts = build_loss(cfg)({"pred": pred}, batch)
    loss.backward()
    assert set(parts) == {"l1", "mse", "smooth_l1", "weighted_l1", "gradient", "structure_mean"}


def test_training_reduces_loss(tmp_path):
    cfg = make_cfg(str(tmp_path), "run", ["train.epochs=6"])
    Trainer(cfg, str(tmp_path / "run")).fit()
    rows = [__import__("json").loads(l) for l in open(tmp_path / "run" / "history.jsonl")]
    assert rows[-1]["train/loss"] < rows[0]["train/loss"]
    assert (tmp_path / "run" / "best.pt").exists() and (tmp_path / "run" / "last.pt").exists()


def test_resume_matches_uninterrupted_run(tmp_path):
    tmp = str(tmp_path)
    Trainer(make_cfg(tmp, "full"), os.path.join(tmp, "full")).fit()                      # 4 epochs straight
    Trainer(make_cfg(tmp, "part", ["train.max_epochs_this_run=2"]), os.path.join(tmp, "part")).fit()  # stops after 2
    ck = find_resume(os.path.join(tmp, "part"), "auto")
    assert load_checkpoint(ck)["epoch"] == 1
    Trainer(make_cfg(tmp, "part"), os.path.join(tmp, "part"), resume=ck).fit()           # finishes epochs 3-4
    a = load_checkpoint(os.path.join(tmp, "full", "last.pt"))
    b = load_checkpoint(os.path.join(tmp, "part", "last.pt"))
    assert a["epoch"] == b["epoch"] == 3 and a["global_step"] == b["global_step"]
    for k in a["model"]:
        assert torch.allclose(a["model"][k], b["model"][k], atol=1e-5, rtol=1e-4), k
