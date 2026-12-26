#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Accuracy, uncertainty quality and computational cost, from the saved runs of the paper.

CPU only, no retraining: uses the stored MC-dropout samples (test engines and held-out calibration inputs)
and the stored latency measurements of results/cap125 / results/globalnorm_cap125 / paper_tables/main.
Definitions identical to the paper (T = 50 passes, five-seed ensemble, conformal-style 95% interval).

Outputs (--out, default paper_tables/tradeoff/):
  tradeoff_variants.csv     every architecture/normalisation variant: RMSE, NASA, CRPS, raw and calibrated
                            95% coverage, width and interval (Winkler) score, parameters
  ensemble_size.csv         1-5 networks (mean over all seed combinations): accuracy, CRPS, calibrated width,
                            measured latency of the complete uncertainty-aware prediction
  coverage_by_regime.csv    calibrated 95% coverage per operating regime (FD002/FD004) and per true-RUL band
  published_context.csv     published uncertainty results of close methods next to ours (PICP / PINAW)
  TRADEOFF_RESULTS.md       all tables in readable form
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

import tp_core as core

T = core.MAIN_PASSES
LEVEL = 0.95
ALPHA = 1 - LEVEL
VARIANTS = [("results/cap125", "full", "Full Transformer+"),
            ("results/cap125", "full_no_regime", "Without regime embedding"),
            ("results/cap125", "full_no_attention", "Without channel gate"),
            ("results/cap125", "base_regime_attention", "Without convolution"),
            ("results/cap125", "base_regime", "Base + regime embedding"),
            ("results/cap125", "base", "Base Transformer"),
            ("results/globalnorm_cap125", "full", "Global normalisation, with embedding"),
            ("results/globalnorm_cap125", "full_no_regime", "Global normalisation, no embedding")]
# Published uncertainty results (as reported by the authors; protocols differ, descriptive only).
PUBLISHED = [
    # source, subset, RMSE, PICP %, PINAW %, interval construction
    ("Yang et al. (2026), ASEJ 17:103992", "FD001", 11.71, 96.95, 37.50, "mean +/- (sigma_MC + Q0.95 of calibration residuals)"),
    ("Yang et al. (2026), ASEJ 17:103992", "FD003", 10.50, 97.99, 38.00, "mean +/- (sigma_MC + Q0.95 of calibration residuals)"),
    ("Yang et al. (2025), IJSIMM 24:611", "FD001", 10.99, 97.65, 36.13, "raw MC dropout"),
    ("Yilma et al. (2026), C&IE 216:111979 (DET-MCD)", "FD001", 10.46, 97.00, 38.24, "Gaussian +/-1.96 sigma_total (evidential + MC)"),
    ("Yilma et al. (2026), C&IE 216:111979 (DET-MCD)", "FD002", 12.05, 96.14, 34.30, "Gaussian +/-1.96 sigma_total (evidential + MC)"),
    ("Yilma et al. (2026), C&IE 216:111979 (DET-MCD)", "FD003", 8.99, 98.00, 33.09, "Gaussian +/-1.96 sigma_total (evidential + MC)"),
    ("Yilma et al. (2026), C&IE 216:111979 (DET-MCD)", "FD004", 13.96, 98.00, 77.57, "Gaussian +/-1.96 sigma_total (evidential + MC)"),
]


def load_runs(root, subset, variant):
    runs = []
    for d in sorted((Path(root) / subset).glob(f"seed_*/{variant}")):
        if (d / "result.json").is_file() and (d / "mc_samples.npz").is_file():
            z = np.load(d / "mc_samples.npz")
            runs.append(dict(result=core.jread(d / "result.json"), samples=z["samples"], y=z["y"], unit=z["unit"],
                             val_samples=z["val_samples"], val_y=z["val_y"]))
    return runs


def clip(a, cap=core.MAIN_CAP):
    return np.clip(a[:T], 0, cap)


def crps(S, y):
    M = S.shape[0]
    xs = np.sort(S, axis=0)
    i = np.arange(1, M + 1)[:, None]
    return np.abs(S - y[None, :]).mean(axis=0) - (1.0 / M ** 2) * ((2 * i - M - 1) * xs).sum(axis=0)


def conformal_q(scores, level=LEVEL):
    s = np.sort(np.asarray(scores, np.float64))
    return float(s[min(len(s), int(math.ceil((len(s) + 1) * level))) - 1])


def winkler(y, lo, hi, alpha=ALPHA):
    return float(np.mean((hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)))


def evaluate(runs):
    """Ensemble metrics for a list of seed runs (any size >= 1)."""
    y, vy = runs[0]["y"], runs[0]["val_y"]
    point = np.mean([clip(r["samples"]).mean(axis=0) for r in runs], axis=0)
    vpoint = np.mean([clip(r["val_samples"]).mean(axis=0) for r in runs], axis=0)
    pooled = np.concatenate([clip(r["samples"]) for r in runs])
    q = conformal_q(np.abs(vy - vpoint))
    rlo, rhi = np.quantile(pooled, ALPHA / 2, axis=0), np.quantile(pooled, 1 - ALPHA / 2, axis=0)
    m = core.metric(y, point)
    return {"RMSE": m["RMSE"], "NASA": m["NASA_Score"], "CRPS": float(crps(pooled, y).mean()),
            "raw95_coverage": float(np.mean((y >= rlo) & (y <= rhi))), "raw95_width": float(np.mean(rhi - rlo)),
            "raw95_interval_score": winkler(y, rlo, rhi),
            "cal95_coverage": float(np.mean(np.abs(y - point) <= q)), "cal95_width": 2 * q,
            "cal95_interval_score": winkler(y, point - q, point + q), "_point": point, "_q": q}


def md(df, cols, d=2):
    if df.empty:
        return "_none_\n"
    out = df[[c for c in cols if c in df.columns]].copy()
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = out[c].map(lambda v, c=c: "--" if not np.isfinite(v) else
                                (f"{100 * v:.1f}%" if "coverage" in c else f"{v:.{d}f}"))
    return ("| " + " | ".join(out.columns) + " |\n|" + "---|" * len(out.columns) + "\n" +
            "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in out.itertuples(index=False)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default=".")
    ap.add_argument("--out", default="paper_tables/tradeoff")
    args = ap.parse_args()
    ref, out = Path(args.reference), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lat = pd.read_csv(ref / "paper_tables" / "main" / "tables" / "ensemble_latency.csv").set_index("Subset")

    # 1. variants
    rows = []
    for s in core.SUBSETS:
        for root, variant, label in VARIANTS:
            runs = load_runs(ref / root, s, variant)
            if len(runs) < 5:
                continue
            e = evaluate(runs)
            rows.append({"Subset": s, "Variant": label, "n_parameters": runs[0]["result"]["n_parameters"],
                         **{k: v for k, v in e.items() if not k.startswith("_")}})
    var = pd.DataFrame(rows)
    var.to_csv(out / "tradeoff_variants.csv", index=False)

    # 2. ensemble size (full model), mean over all seed combinations
    rows = []
    for s in core.SUBSETS:
        runs = load_runs(ref / "results/cap125", s, "full")
        L = lat.loc[s]
        for m in range(1, len(runs) + 1):
            es = [evaluate([runs[i] for i in c]) for c in itertools.combinations(range(len(runs)), m)]
            row = {"Subset": s, "n_networks": m, "n_combinations": len(es)}
            for k in ("RMSE", "NASA", "CRPS", "raw95_coverage", "cal95_coverage", "cal95_width", "cal95_interval_score"):
                row[k] = float(np.mean([e[k] for e in es]))
            row["RMSE_sd_over_combinations"] = float(np.std([e["RMSE"] for e in es], ddof=1)) if len(es) > 1 else np.nan
            row["parameters_total"] = int(runs[0]["result"]["n_parameters"]) * m
            row["latency_ms_measured"] = (float(L.one_mc50_batched_ms) if m == 1 else
                                          float(L.ens_5x50_single_call_ms) if m == 5 else np.nan)
            rows.append(row)
    ens = pd.DataFrame(rows)
    ens.to_csv(out / "ensemble_size.csv", index=False)

    # 3. calibrated coverage per operating regime and per RUL band (full model)
    rows = []
    for s in core.SUBSETS:
        runs = load_runs(ref / "results/cap125", s, "full")
        e = evaluate(runs)
        y, point, q = runs[0]["y"], e["_point"], e["_q"]
        covered = np.abs(y - point) <= q
        groups = {}
        if s in ("FD002", "FD004"):
            te = pd.read_csv(ref / "results/cap125" / s / "test_scaled.csv.gz", usecols=["unit", "cycle", "regime"])
            last = te.sort_values("cycle").groupby("unit").regime.last()
            reg = last.reindex(runs[0]["unit"]).to_numpy()
            for r in np.unique(reg):
                groups[f"regime {int(r)} (last cycle)"] = reg == r
        for name, msk in (("true RUL <= 50", y <= 50), ("50 < true RUL <= 100", (y > 50) & (y <= 100)),
                          ("true RUL > 100", y > 100)):
            groups[name] = msk
        for g, msk in groups.items():
            rows.append({"Subset": s, "Group": g, "n_engines": int(msk.sum()),
                         "cal95_coverage": float(covered[msk].mean()),
                         "RMSE": core.rmse(y[msk], point[msk]) if msk.any() else np.nan})
    grp = pd.DataFrame(rows)
    grp.to_csv(out / "coverage_by_regime.csv", index=False)

    # 4. published context (PINAW = mean width / range of the true test RUL)
    rows = [{"Method": a, "Subset": s, "RMSE": r, "PICP_%": p, "PINAW_%": w, "Interval": c, "Calibration set": "see paper"}
            for a, s, r, p, w, c in PUBLISHED]
    for s in core.SUBSETS:
        runs = load_runs(ref / "results/cap125", s, "full")
        e = evaluate(runs)
        R = float(runs[0]["y"].max() - runs[0]["y"].min())
        rows.append({"Method": "Transformer+ (this work), calibrated", "Subset": s, "RMSE": e["RMSE"],
                     "PICP_%": 100 * e["cal95_coverage"], "PINAW_%": 100 * e["cal95_width"] / R,
                     "Interval": "point +/- conformal-style quantile", "Calibration set": "held-out training engines"})
        rows.append({"Method": "Transformer+ (this work), raw MC dropout", "Subset": s, "RMSE": e["RMSE"],
                     "PICP_%": 100 * e["raw95_coverage"], "PINAW_%": 100 * e["raw95_width"] / R,
                     "Interval": "quantiles of 5 x 50 MC samples", "Calibration set": "none"})
    pub = pd.DataFrame(rows)
    pub.to_csv(out / "published_context.csv", index=False)

    text = ["# Accuracy, uncertainty quality and cost\n",
            "\n## Variants (five-seed ensembles)\n",
            md(var, ["Subset", "Variant", "n_parameters", "RMSE", "NASA", "CRPS", "raw95_coverage", "raw95_width",
                     "cal95_coverage", "cal95_width", "cal95_interval_score"]),
            "\n## Ensemble size (full model; mean over all seed combinations)\n",
            md(ens, ["Subset", "n_networks", "n_combinations", "RMSE", "RMSE_sd_over_combinations", "CRPS",
                     "raw95_coverage", "cal95_coverage", "cal95_width", "cal95_interval_score", "parameters_total",
                     "latency_ms_measured"]),
            "\n## Calibrated 95% coverage by operating regime and RUL band (full model)\n",
            md(grp, ["Subset", "Group", "n_engines", "cal95_coverage", "RMSE"]),
            "\n## Published uncertainty results of close methods (descriptive; protocols differ)\n",
            md(pub, ["Method", "Subset", "RMSE", "PICP_%", "PINAW_%", "Interval", "Calibration set"])]
    (out / "TRADEOFF_RESULTS.md").write_text("".join(text), encoding="utf-8")
    print(f"Wrote {out}/TRADEOFF_RESULTS.md")


if __name__ == "__main__":
    main()
