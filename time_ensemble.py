#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference time of one network and of the full five-network MC-dropout ensemble.

The uncertainty-aware prediction of the paper pools 5 networks x 50 MC-dropout passes = 250 samples
per engine. This script times, in one session on the same
GPU and with the same conventions as analyze_main.latency() (median over repeated runs, after warm-up):

  one network : deterministic batch 1; deterministic per window at batch 256; 50 passes batched;
                50 passes sequential
  ensemble    : 5 x 50 passes, one batched call per network (networks one after another);
                5 x 50 passes in a single compiled call over all five networks;
                250 passes sequential (one window per call)

Output: <out>/tables/ensemble_latency.csv (and a .txt copy), one row per subset.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import tp_core as core
from analyze_main import load_full_models, flops_full

T = core.MAIN_PASSES


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/cap125")
    ap.add_argument("--out", default="paper_tables/main")
    ap.add_argument("--repeats", type=int, default=200, help="timed repetitions of each batched call")
    ap.add_argument("--seq-repeats", type=int, default=20, help="timed repetitions of each sequential loop")
    args = ap.parse_args()
    tf = core.setup_tf()
    gpus = tf.config.list_physical_devices("GPU")
    device = "CPU"
    if gpus:
        try:
            device = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
        except Exception:
            device = "GPU"
    print(f"[DEVICE] {device}", flush=True)

    def timed(fn, x, r, n, warm=10):
        x, r = tf.constant(x), tf.constant(r)
        for _ in range(warm):
            np.asarray(fn(x, r))
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            np.asarray(fn(x, r))
            ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts))

    def timed_loop(calls, n, warm=2):
        """calls: list of zero-argument callables executed in order; returns the median total time."""
        for _ in range(warm):
            for c in calls:
                np.asarray(c())
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            for c in calls:
                np.asarray(c())
            ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts))

    rows = []
    root = Path(args.root)
    for s in core.SUBSETS:
        if not (root / s / "prepared_test.npz").is_file():
            continue
        models, cfg, feats, _ = load_full_models(tf, root, s)
        if len(models) != 5:
            raise SystemExit(f"{s}: expected 5 trained networks, found {len(models)}")
        z = np.load(root / s / "prepared_test.npz")
        X, R = z["X"], z["R"]
        det_fns = [tf.function(lambda x, r, m=m: m([x, r], training=False)) for m in models]
        mc_fns = [tf.function(lambda x, r, m=m: m([x, r], training=True)) for m in models]
        fused = tf.function(lambda x, r: tf.concat([m([x, r], training=True) for m in models], axis=0))

        idx = np.arange(256) % len(X)
        x1, r1 = X[:1], R[:1]
        x50, r50 = np.repeat(x1, T, 0), np.repeat(r1, T, 0)

        # one network (the first seed)
        b1 = timed(det_fns[0], x1, r1, args.repeats)
        b256 = timed(det_fns[0], X[idx], R[idx], args.repeats) / 256
        one_b = timed(mc_fns[0], x50, r50, args.repeats)
        tx1, tr1 = tf.constant(x1), tf.constant(r1)
        one_s = timed_loop([lambda: mc_fns[0](tx1, tr1)] * T, args.seq_repeats)

        # full ensemble: 5 networks x 50 passes
        tx50, tr50 = tf.constant(x50), tf.constant(r50)
        ens_b = timed_loop([lambda f=f: f(tx50, tr50) for f in mc_fns], args.repeats, warm=10)
        ens_f = timed(fused, x50, r50, args.repeats)
        ens_s = timed_loop([lambda f=f: f(tx1, tr1) for f in mc_fns for _ in range(T)], args.seq_repeats)
        n_out = int(np.asarray(fused(tx50, tr50)).shape[0])
        if n_out != 5 * T:
            raise SystemExit(f"{s}: fused call returned {n_out} samples, expected {5 * T}")

        rows.append({"Subset": s, "device": device, "n_networks": len(models), "passes_per_network": T,
                     "n_parameters_one_network": int(models[0].count_params()),
                     "FLOPs_per_window": flops_full(cfg, len(feats)),
                     "one_det_batch1_ms": b1, "one_det_batch256_ms_per_window": b256,
                     "one_mc50_batched_ms": one_b, "one_mc50_sequential_ms": one_s,
                     "ens_5x50_batched_per_network_ms": ens_b, "ens_5x50_single_call_ms": ens_f,
                     "ens_5x50_sequential_ms": ens_s})
        print(f"[ENSEMBLE LATENCY] {s}: one network 50 passes batched {one_b:.2f} ms | "
              f"5 x 50 batched per network {ens_b:.2f} ms | single call {ens_f:.2f} ms | "
              f"sequential {ens_s:.0f} ms", flush=True)

    out = Path(args.out) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "ensemble_latency.csv", index=False)
    (out / "ensemble_latency.txt").write_text(df.to_string(index=False, float_format="%.3f") + "\n", encoding="utf-8")
    print("ENSEMBLE LATENCY COMPLETE", out / "ensemble_latency.csv", flush=True)


if __name__ == "__main__":
    main()
