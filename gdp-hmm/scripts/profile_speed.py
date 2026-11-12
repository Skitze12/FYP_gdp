#!/usr/bin/env python
"""Where does the time go? Run from the project root (takes about 2-3 minutes, needs the GPU):

    python scripts/profile_speed.py                      # baseline0
    python scripts/profile_speed.py configs/experiments/baseline0.yaml --steps 8

It measures, separately:
  1. the data loader alone (how fast can batches be produced, with nothing else running),
  2. the GPU alone (forward + backward + optimizer on one batch kept on the GPU, so no loading is involved), in several settings
     (as configured, cuDNN autotuning, channels_last_3d memory layout, no mixed precision),
  3. which GPU operations take the time (PyTorch profiler),
and then says whether training is limited by the data or by the GPU, and what an epoch / a run would cost.
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/experiments/baseline0.yaml")
    ap.add_argument("--steps", type=int, default=6, help="timed training steps per GPU variant")
    ap.add_argument("--loader-batches", type=int, default=16, help="timed batches for the loader test")
    ap.add_argument("--no-profile", action="store_true", help="skip the operator profile")
    ap.add_argument("--e2e-batches", type=int, default=40, help="batches for the end-to-end test (real loader + real training steps)")
    ap.add_argument("--opts", nargs="*", default=[], help="config overrides, e.g. data.num_workers=6")
    a = ap.parse_args()

    from src.data import build_loader
    from src.engine.builders import build_optimizer
    from src.losses import build_loss
    from src.models import build_model
    from src.utils.config import load_config
    from src.utils.torch_utils import autocast_ctx, to_device

    cfg = load_config(a.config, a.opts)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = int(cfg.train.batch_size)
    print("=" * 78)
    print(f"torch {torch.__version__}, device {dev}", end="")
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f": {p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {p.major}.{p.minor}, {p.multi_processor_count} SMs")
    else:
        print("   (no GPU: the numbers below are meaningless for training)")
    print(f"config {a.config}: amp={cfg.train.get('amp')}, batch_size={bs}, data.num_workers={cfg.data.get('num_workers')}, "
          f"cache={Path(cfg.data.cache_dir).resolve()}")
    print(f"cudnn.benchmark currently = {torch.backends.cudnn.benchmark}, cudnn.deterministic = {torch.backends.cudnn.deterministic}")

    # ------------------------------------------------------------------ 1. loader alone
    print("\n[1] data loader alone (the GPU does nothing)")
    loader = build_loader(cfg, "train")
    n_train_batches = len(loader)
    it = iter(loader)
    t0 = time.time()
    first = next(it)
    print(f"    first batch after {time.time() - t0:.1f} s (worker start-up included)")
    for _ in range(8):                                   # drain what the workers have already prefetched
        next(it)
    t0 = time.time()
    for _ in range(a.loader_batches):
        next(it)
    loader_s = (time.time() - t0) / a.loader_batches
    print(f"    steady state: {loader_s:.2f} s per batch of {bs} ({bs / loader_s:.1f} plans/s)")
    del it, loader

    if dev.type != "cuda":
        return

    # ------------------------------------------------------------------ 2. GPU alone
    print("\n[2] GPU alone: one batch kept on the GPU, forward + backward + optimizer step")
    batch = to_device(first, dev)
    c_in = int(first["data"].shape[1])
    amp = str(cfg.train.get("amp", "none"))

    def run_variant(label, benchmark=False, channels_last=False, amp_mode=amp, profile=False):
        torch.backends.cudnn.benchmark = benchmark
        torch.manual_seed(0)
        model = build_model(cfg, c_in).to(dev)
        if channels_last:
            model = model.to(memory_format=torch.channels_last_3d)
        opt = build_optimizer(cfg, model)
        loss_fn = build_loss(cfg).to(dev)
        times = []

        def step():
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(dev, amp_mode):
                loss, _ = loss_fn(model(batch), batch)
            loss.backward()
            opt.step()

        try:
            torch.cuda.reset_peak_memory_stats()
            for i in range(a.steps + 2):
                sync()
                t = time.time()
                step()
                sync()
                times.append(time.time() - t)
            s = statistics.median(times[2:])                 # the first two steps include autotuning / allocation
            print(f"    {label:<44} {s:6.2f} s per batch   peak memory {torch.cuda.max_memory_allocated() / 2**30:5.1f} GB")
            if profile:
                from torch.profiler import ProfilerActivity, profile as prof_ctx
                with prof_ctx(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        step()
                    sync()
                for key in ("cuda_time_total", "device_time_total", "self_cuda_time_total"):
                    try:
                        print("\n[3] what the GPU spends its time on (3 training steps, top operators):")
                        print(prof.key_averages().table(sort_by=key, row_limit=12, max_name_column_width=48))
                        break
                    except Exception:
                        continue
            return s
        except torch.cuda.OutOfMemoryError:
            print(f"    {label:<44} out of GPU memory")
            return None
        finally:
            del model, opt, loss_fn
            torch.cuda.empty_cache()

    res = {}
    res["as configured"] = run_variant("as configured", profile=not a.no_profile)
    res["benchmark"] = run_variant("cudnn.benchmark = True", benchmark=True)
    res["benchmark+cl"] = run_variant("benchmark + channels_last_3d", benchmark=True, channels_last=True)
    res["fp32"] = run_variant("no mixed precision (fp32), as configured", amp_mode="none")

    # ------------------------------------------------------------------ 4. end to end
    print("\n[4] end to end: the real loader feeding real training steps (what train.py does)")
    e2e_wait = e2e_step = None
    try:
        torch.backends.cudnn.benchmark = False
        loader = build_loader(cfg, "train")
        it = iter(loader)
        torch.manual_seed(0)
        model = build_model(cfg, c_in).to(dev)
        opt = build_optimizer(cfg, model)
        loss_fn = build_loss(cfg).to(dev)
        waits, steps = [], []
        for i in range(a.e2e_batches + 6):
            t0 = time.time()
            b = next(it)                                   # time spent waiting for the data
            t1 = time.time()
            b = to_device(b, dev)
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(dev, amp):
                loss, _ = loss_fn(model(b), b)
            loss.backward()
            opt.step()
            sync()
            t2 = time.time()
            if i >= 6:                                     # skip start-up and the prefetched batches
                waits.append(t1 - t0)
                steps.append(t2 - t1)
        e2e_wait, e2e_step = sum(waits) / len(waits), sum(steps) / len(steps)
        print(f"    per batch: waiting for data {e2e_wait:.2f} s + GPU step {e2e_step:.2f} s = {e2e_wait + e2e_step:.2f} s "
              f"(data wait is {100 * e2e_wait / (e2e_wait + e2e_step):.0f}% of the time)")
        del it, loader, model, opt, loss_fn
        torch.cuda.empty_cache()
    except Exception as e:                                 # noqa: BLE001
        print(f"    end-to-end test failed: {type(e).__name__}: {e}")

    # ------------------------------------------------------------------ verdict
    base = res["as configured"]
    cands = {k: v for k, v in res.items() if v and k != "fp32"}
    best_k = min(cands, key=cands.get) if cands else None
    print("\n" + "=" * 78)
    if base is None:
        print("the GPU test did not finish (out of memory?): try --opts train.batch_size=1")
        return
    print(f"loader alone: {loader_s:.2f} s per batch    GPU step alone: {base:.2f} s per batch")
    ref = max(loader_s, base)
    if e2e_wait is not None:
        tot = e2e_wait + e2e_step
        print(f"end to end:   {tot:.2f} s per batch  (data wait {e2e_wait:.2f} s, GPU {e2e_step:.2f} s)")
        ref = tot
        if e2e_wait > 0.5 * e2e_step:
            print("VERDICT: the GPU often waits for data. Raise data.num_workers (RAM permitting), keep the cache on the SSD, exclude it from Windows Defender real-time scanning.")
        elif tot > 1.5 * max(loader_s, base):
            print("VERDICT: the combination is slower than its parts: look for something competing for CPU, RAM or disk.")
        else:
            print("VERDICT: healthy. Loader and GPU are matched and overlap well.")
    else:
        print("VERDICT (components only): loader and GPU are of similar speed." if 0.5 < loader_s / base < 2 else
              ("VERDICT (components only): data-bound." if loader_s > base else "VERDICT (components only): GPU-bound."))
    if best_k and best_k != "as configured" and cands[best_k] < 0.9 * base:
        flags = {"benchmark": "train.cudnn_benchmark=true", "benchmark+cl": "train.cudnn_benchmark=true train.channels_last_3d=true"}[best_k]
        print(f"  * '{best_k}' is {base / cands[best_k]:.2f}x faster: add   --extra-opts {flags}   (needs patch_speed.py, README step 10b)")
    else:
        print("  * the cuDNN options (autotuning, channels_last_3d) give no gain here: patch_speed.py is not needed")
    if res["fp32"] and res["fp32"] < base:
        print("  * fp32 is faster than the mixed-precision setting: set train.amp=none")
    ep = n_train_batches * ref / 60
    print(f"  expected from these numbers: one epoch of {n_train_batches} batches = {ep:.0f} min (training only); 12 epochs = {ep * 12 / 60:.1f} h; 30 epochs = {ep * 30 / 60:.1f} h")
    print("  compare this with the epoch time (time_s) in a real run's log: if the real run is much slower, the difference comes from that run's settings or from what else was running.")


if __name__ == "__main__":
    main()
