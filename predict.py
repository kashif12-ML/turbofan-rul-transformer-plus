#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick start: load the published five-seed Transformer+ ensembles and predict all 707 C-MAPSS test engines.

No C-MAPSS download and no GPU are needed: the prepared test inputs and the trained weights are in results/cap125.

  python predict.py                    predict with the trained networks (needs TensorFlow)
  python predict.py --records-only     only re-compute the paper's metrics from the saved predictions (no TensorFlow)
  python predict.py --out my_preds     also write one CSV per subset: RUL, MC-dropout sd and calibrated 95% interval

MC dropout is random, so predicted values differ slightly from the published ones between runs and devices
(less than about 0.1 cycle in RMSE). The saved predictions reproduce the published numbers exactly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import tp_core as core

HERE = Path(__file__).resolve().parent


def published(root, subset):
    """Ensemble prediction from the saved per-seed predictions (the numbers of the paper)."""
    runs = [pd.read_csv(p) for p in sorted((root / subset).glob("seed_*/full/test_predictions.csv"))]
    if not runs:
        raise SystemExit(f"No saved predictions in {root / subset}")
    y = runs[0].y_true.to_numpy()
    return core.metric(y, np.mean([r.y_pred.to_numpy() for r in runs], axis=0))


def predict_subset(tf, root, subset, passes):
    """(passes x 5 networks, engines) clipped MC-dropout samples, plus the prepared test inputs."""
    prot = core.jread(root / subset / "protocol.json")
    z = np.load(root / subset / "prepared_test.npz")
    samples = []
    for d in sorted((root / subset).glob("seed_*/full")):
        core.seed_tf(tf, int(d.parent.name.split("_")[1]))
        model = core.build_model(tf, prot["config"], len(prot["features"]), core.FLAGS["full"])
        model.load_weights(d / "model.weights.h5")
        samples.append(np.clip(core.predict_passes(tf, model, z["X"], z["R"], True, passes), 0.0, prot["cap"]))
    return np.concatenate(samples), z


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", nargs="+", choices=core.SUBSETS, default=list(core.SUBSETS))
    ap.add_argument("--root", default=str(HERE / "results" / "cap125"))
    ap.add_argument("--passes", type=int, default=core.MAIN_PASSES, help="MC-dropout passes per network")
    ap.add_argument("--records-only", action="store_true")
    ap.add_argument("--out", default=None, help="folder for the prediction CSV files")
    args = ap.parse_args()
    root = Path(args.root)
    tf = None if args.records_only else core.setup_tf()
    unc = pd.read_csv(HERE / "paper_tables" / "main" / "tables" / "uncertainty_summary.csv").set_index("Subset")
    rows = []
    for s in args.subsets:
        ref = published(root, s)
        row = {"Subset": s, "Engines": ref["n_engines"], "RMSE (paper)": ref["RMSE"], "MAE (paper)": ref["MAE"],
               "NASA (paper)": ref["NASA_Score"]}
        if tf is not None:
            samples, z = predict_subset(tf, root, s, args.passes)
            point, half = samples.mean(axis=0), unc.conf_width_95[s] / 2      # half-width fitted on held-out training engines
            m = core.metric(z["y"], point)
            row.update({"RMSE (now)": m["RMSE"], "MAE (now)": m["MAE"], "NASA (now)": m["NASA_Score"],
                        "95% interval coverage": float(np.mean(np.abs(z["y"] - point) <= half))})
            if args.out:
                Path(args.out).mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"unit": z["unit"], "RUL_true": z["y"], "RUL_pred": point, "mc_sd": samples.std(axis=0),
                              "lower_95": point - half, "upper_95": point + half}
                             ).to_csv(Path(args.out) / f"predictions_{s}.csv", index=False)
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
