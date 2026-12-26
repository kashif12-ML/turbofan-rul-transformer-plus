#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FD004 robustness check: does the global-normalisation collapse disappear at lower learning rates?

Compares, on the official FD004 test engines (5-seed ensembles and single-model mean +/- sd):
  * the proposed pipeline (per-cluster normalisation, selected lr = 1e-3), with / without regime embedding;
  * one global scaler at lr 1e-3 (the regime-conditioning ablation), 5e-4, 2e-4 and 1e-4.
A run counts as "collapsed" when its predictions are nearly constant across test engines (sd < 2 cycles),
i.e. the network learned only the mean RUL.

Output: <out>/tables/fd004_globalnorm_lr_check.{csv,tex}
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_main as av
import tp_core as core

ROWS = [("per-cluster", "1e-3 (selected)", "cap125"),
        ("global", "1e-3 (selected)", "globalnorm_cap125"),
        ("global", "5e-4", "globalnorm_lr5e-4_cap125"),
        ("global", "2e-4", "globalnorm_lr2e-4_cap125"),
        ("global", "1e-4", "globalnorm_lr1e-4_cap125")]
VARIANTS = [("yes", "full"), ("no", "full_no_regime")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper_tables/main")
    args = ap.parse_args()
    out = Path(args.out) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for norm, lr, root in ROWS:
        for emb, variant in VARIANTS:
            runs = av.load_runs(Path(args.results) / root, "FD004", variant)
            if not runs:
                print(f"[MISSING] {root} FD004 {variant}")
                continue
            y = runs[0]["y"]
            sp = av.seed_points(runs)
            m = core.metric(y, sp.mean(axis=0))
            per_seed = [core.rmse(y, q) for q in sp]
            rows.append({"normalisation": norm, "learning_rate": lr, "regime_embedding": emb, "folder": root,
                         "n_seeds": len(runs), **{k: m[k] for k in ("RMSE", "MAE", "R2", "NASA_Score")},
                         "single_RMSE_mean": float(np.mean(per_seed)),
                         "single_RMSE_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan,
                         "collapsed_seeds": int(sum(q.std() < 2.0 for q in sp)),
                         "best_epoch_mean": float(np.mean([r["result"]["best_val_epoch"] for r in runs])),
                         "best_val_mse_mean": float(np.mean([r["result"]["best_val_mse"] for r in runs]))})
    if not rows:
        print("No runs found")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "fd004_globalnorm_lr_check.csv", index=False)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{FD004: per-cluster versus global input normalisation at several learning rates "
             r"(5-seed ensembles; collapsed: seeds whose predictions are nearly constant across test engines).}",
             r"\label{tab:fd004_norm_lr}", r"\footnotesize", r"\begin{tabular}{@{}lllrrr@{}}", r"\toprule",
             r"Normalisation & LR & Embedding & RMSE & Single-model RMSE & Collapsed \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r.normalisation} & {r.learning_rate} & {r.regime_embedding} & {r.RMSE:.2f} & "
                     f"{r.single_RMSE_mean:.2f} $\\pm$ {r.single_RMSE_sd:.2f} & {r.collapsed_seeds}/{r.n_seeds} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "fd004_globalnorm_lr_check.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df[["normalisation", "learning_rate", "regime_embedding", "n_seeds", "RMSE", "single_RMSE_mean",
              "single_RMSE_sd", "collapsed_seeds", "best_epoch_mean"]].round(3).to_string(index=False))
    print("LR CHECK COMPLETE", out / "fd004_globalnorm_lr_check.csv")


if __name__ == "__main__":
    main()
