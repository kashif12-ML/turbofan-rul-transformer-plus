#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Main tables and figures of the paper, built only from the saved search and final runs.

Conventions
  * Point prediction: per seed, mean of the first T = 50 MC-dropout passes clipped to [0, H];
    the ensemble prediction is the mean over the 5 seeds. "Single model" numbers are the mean
    (and sd) over seeds of the per-seed metrics, i.e. comparable to papers that average runs.
  * Raw predictive distribution: the 5 x 50 clipped samples pooled per engine.
  * Conformal calibration: residuals of the ensemble on the test-like cut validation inputs of
    the held-out 20% training engines (phase-A models) give the interval half-width (absolute)
    or the multiplier of the predictive sd (normalised); applied unchanged to the test set.

Outputs: <out>/tables/*.csv|*.tex, <out>/figures/*.pdf|*.png
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tp_core as core

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 12, "savefig.dpi": 300, "savefig.bbox": "tight"})
T_MAIN = core.MAIN_PASSES
LEVELS = [0.5, 0.8, 0.9, 0.95]
REL_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
OUT = None


# ================================================================ loading
def load_runs(root, subset, variant):
    runs = []
    for d in sorted((Path(root) / subset).glob(f"seed_*/{variant}")):
        if not ((d / "result.json").is_file() and (d / "mc_samples.npz").is_file()):
            continue
        res = core.jread(d / "result.json")
        z = np.load(d / "mc_samples.npz")
        runs.append(dict(seed=int(res["seed"]), result=res, dir=d, samples=z["samples"], det=z["det"], y=z["y"],
                         unit=z["unit"], val_samples=z["val_samples"], val_y=z["val_y"], val_unit=z["val_unit"]))
    for r in runs[1:]:
        if not (np.array_equal(r["unit"], runs[0]["unit"]) and np.array_equal(r["y"], runs[0]["y"])
                and np.array_equal(r["val_y"], runs[0]["val_y"])):
            raise AssertionError(f"Mismatched engines/labels in {root}/{subset}/{variant}")
    if len({r["result"]["protocol_sha256"] for r in runs}) > 1:
        raise AssertionError(f"Mixed protocols in {root}/{subset}/{variant}")
    return runs


def cap_of(runs):
    return float(runs[0]["result"]["cap"])


def seed_points(runs, T=T_MAIN, key="samples"):
    cap = cap_of(runs)
    return np.stack([np.clip(r[key][:T], 0, cap).mean(axis=0) for r in runs])


def ens_point(runs, T=T_MAIN, key="samples"):
    return seed_points(runs, T, key).mean(axis=0)


def pooled(runs, T=T_MAIN, key="samples"):
    cap = cap_of(runs)
    return np.concatenate([np.clip(r[key][:T], 0, cap) for r in runs], axis=0)


# ================================================================ statistics
def crps(S, y):
    M = S.shape[0]
    t1 = np.abs(S - y[None, :]).mean(axis=0)
    xs = np.sort(S, axis=0)
    i = np.arange(1, M + 1)[:, None]
    return t1 - 0.5 * (2.0 / M ** 2) * ((2 * i - M - 1) * xs).sum(axis=0)


def central(S, level):
    return np.quantile(S, (1 - level) / 2, axis=0), np.quantile(S, (1 + level) / 2, axis=0)


def conformal_q(scores, level):
    """Split-conformal quantile with the finite-sample correction ceil((n+1) * level) / n."""
    s = np.sort(np.asarray(scores, np.float64))
    k = min(len(s), int(math.ceil((len(s) + 1) * level)))
    return float(s[k - 1])


def bootstrap_ci(y, p, B=1000, seed=1337):
    rng = np.random.default_rng(seed)
    n = len(y)
    acc = {"RMSE": [], "MAE": [], "R2": []}
    for _ in range(B):
        b = rng.integers(0, n, n)
        m = core.metric(y[b], p[b])
        for k in acc:
            acc[k].append(m[k])
    return {f"{k}_{s}": float(np.percentile(v, q)) for k, v in acc.items() for s, q in (("lo", 2.5), ("hi", 97.5))}


def paired_delta_ci(y, p_var, p_full, B=2000, seed=1337):
    rng = np.random.default_rng(seed)
    n = len(y)
    d = [core.rmse(y[b], p_var[b]) - core.rmse(y[b], p_full[b]) for b in (rng.integers(0, n, n) for _ in range(B))]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ================================================================ output helpers
def f2(v, d=2):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def pct(v):
    return "--" if v is None or not np.isfinite(v) else f"{100 * v:.1f}%"


def write_table(raw, show, name, caption, label, wide=False, group_col=True):
    tdir = OUT / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(tdir / f"{name}.csv", index=False)
    env = "table*" if wide else "table"
    cols = list(show.columns)
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_") if "$" not in str(s) else str(s).replace("%", r"\%")
    lines = [f"\\begin{{{env}}}[t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\footnotesize",
             f"\\begin{{tabular}}{{@{{}}l{'r' * (len(cols) - 1)}@{{}}}}", r"\toprule",
             " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    prev = None
    for _, row in show.iterrows():
        if group_col and prev is not None and row.iloc[0] != prev:
            lines.append(r"\midrule")
        prev = row.iloc[0]
        lines.append(" & ".join(esc(v) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", f"\\end{{{env}}}"]
    (tdir / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[TABLE] {name}", flush=True)


def save_fig(fig, name):
    fdir = OUT / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fdir / f"{name}.pdf")
    fig.savefig(fdir / f"{name}.png")
    plt.close(fig)
    print(f"[FIGURE] {name}", flush=True)


# ================================================================ tables
def main_results(root):
    rows, ci_rows, pad_rows = [], [], []
    for s in core.SUBSETS:
        runs = load_runs(root, s, "full")
        if not runs:
            continue
        y = runs[0]["y"]
        sp = seed_points(runs)
        p = sp.mean(axis=0)
        m = core.metric(y, p)
        per_seed = [core.metric(y, q) for q in sp]
        prot = core.jread(Path(root) / s / "protocol.json")
        rows.append({"Subset": s, "cap": cap_of(runs), "n_seeds": len(runs), "n_engines": m["n_engines"],
                     "n_left_padded": prot["n_test_engines_padded"], "window": prot["config"]["window"],
                     **{f"ens_{k}": m[k] for k in ("RMSE", "MAE", "R2", "NASA_Score")},
                     **{f"single_{k}_mean": float(np.mean([q[k] for q in per_seed])) for k in ("RMSE", "MAE", "R2", "NASA_Score")},
                     **{f"single_{k}_sd": float(np.std([q[k] for q in per_seed], ddof=1)) if len(per_seed) > 1 else np.nan
                        for k in ("RMSE", "MAE", "R2", "NASA_Score")},
                     "best_epoch_mean": float(np.mean([r["result"]["best_val_epoch"] for r in runs])),
                     "n_parameters": runs[0]["result"]["n_parameters"]})
        ci_rows.append({"Subset": s, "n_engines": m["n_engines"], **bootstrap_ci(y, p)})
        z = np.load(Path(root) / s / "prepared_test.npz")
        pad = z["pad"] > 0
        assert np.array_equal(z["unit"], runs[0]["unit"])
        for name, mask in (("not padded", ~pad), ("left-padded", pad)):
            if mask.any():
                pad_rows.append({"Subset": s, "group": name, "n": int(mask.sum()), "RMSE": core.rmse(y[mask], p[mask]),
                                 "MAE": float(np.mean(np.abs(p[mask] - y[mask]))),
                                 "median_true_RUL": float(np.median(y[mask])),
                                 "median_history": float(np.median(z["length"][mask]))})
        pd.DataFrame({"unit": runs[0]["unit"], "history_length": z["length"], "left_padded_cycles": z["pad"],
                      "y_true": y, "y_pred_ensemble": p, **{f"y_pred_seed_{r['seed']}": q for r, q in zip(runs, sp)}}
                     ).to_csv(OUT / "tables" / f"predictions_full_{s}.csv", index=False)
    if not rows:
        return
    df = pd.DataFrame(rows)
    show = pd.DataFrame({"Subset": df.Subset, "Engines": df.n_engines, "RMSE": df.ens_RMSE.map(f2),
                         "MAE": df.ens_MAE.map(f2), "$R^2$": df.ens_R2.map(lambda v: f2(v, 3)),
                         "NASA": df.ens_NASA_Score.map(lambda v: f2(v, 1)),
                         "Single-model RMSE": [f"{f2(a)} $\\pm$ {f2(b)}" for a, b in zip(df.single_RMSE_mean, df.single_RMSE_sd)],
                         "Single-model NASA": [f"{f2(a, 0)} $\\pm$ {f2(b, 0)}" for a, b in zip(df.single_NASA_Score_mean, df.single_NASA_Score_sd)]})
    write_table(df, show, "main_results",
                f"Transformer+ on the official C--MAPSS test sets (RUL cap {int(df.cap.iloc[0])}, all test engines). "
                f"RMSE/MAE/$R^2$/NASA: {int(df.n_seeds.iloc[0])}-seed ensemble; single-model values are mean $\\pm$ sd over seeds.",
                "tab:main_results", wide=True, group_col=False)
    mean_row = {"Subset": f"Mean ({len(df)} subsets)", **{c: df[c].mean() for c in df.columns if c.startswith(("ens_", "single_")) and c.endswith(("RMSE", "NASA_Score", "RMSE_mean", "NASA_Score_mean"))}}
    comp = pd.concat([df[["Subset", "ens_RMSE", "ens_NASA_Score", "single_RMSE_mean", "single_RMSE_sd",
                          "single_NASA_Score_mean", "single_NASA_Score_sd"]], pd.DataFrame([mean_row])], ignore_index=True)
    comp.to_csv(OUT / "tables" / "comparison_rows_for_sota_table.csv", index=False)
    print("[TABLE] comparison_rows_for_sota_table", flush=True)
    ci = pd.DataFrame(ci_rows)
    show = pd.DataFrame({"Subset": ci.Subset, "RMSE 95% CI": [f"[{f2(a)}, {f2(b)}]" for a, b in zip(ci.RMSE_lo, ci.RMSE_hi)],
                         "MAE 95% CI": [f"[{f2(a)}, {f2(b)}]" for a, b in zip(ci.MAE_lo, ci.MAE_hi)],
                         "$R^2$ 95% CI": [f"[{f2(a, 3)}, {f2(b, 3)}]" for a, b in zip(ci.R2_lo, ci.R2_hi)]})
    write_table(ci, show, "bootstrap_ci", "Engine-level bootstrap 95\\% confidence intervals (1000 resamples, ensemble predictions).",
                "tab:subset_ci", group_col=False)
    pr = pd.DataFrame(pad_rows)
    show = pd.DataFrame({"Subset": pr.Subset, "Test engines": pr.group, "n": pr.n, "RMSE": pr.RMSE.map(f2),
                         "MAE": pr.MAE.map(f2), "Median true RUL": pr.median_true_RUL.map(lambda v: f2(v, 0)),
                         "Median history": pr.median_history.map(lambda v: f2(v, 0))})
    write_table(pr, show, "padded_vs_unpadded",
                "Test error for engines whose observed history is shorter than the window (left-padded) versus the rest.",
                "tab:padding")


def ablation(root):
    rows = []
    for s in core.SUBSETS:
        full = load_runs(root, s, "full")
        if not full:
            continue
        y = full[0]["y"]
        sp_full = seed_points(full)
        p_full = sp_full.mean(axis=0)
        full_by_seed = {r["seed"]: core.rmse(y, q) for r, q in zip(full, sp_full)}
        for key in core.ABLATION_ORDER:
            runs = load_runs(root, s, core.ALIASES.get(key, key))
            if not runs:
                continue
            sp = seed_points(runs)
            p = sp.mean(axis=0)
            m = core.metric(y, p)
            per_seed = {r["seed"]: core.rmse(y, q) for r, q in zip(runs, sp)}
            common = sorted(set(per_seed) & set(full_by_seed))
            lo, hi = paired_delta_ci(y, p, p_full) if key != "full" else (0.0, 0.0)
            flags = core.FLAGS[core.ALIASES.get(key, key)]
            rows.append({"Subset": s, "variant": key, "Configuration": core.DISPLAY[key],
                         "regime": flags[0], "channel_attention": flags[1], "convolution": flags[2],
                         "n_seeds": len(runs), **{k: m[k] for k in ("RMSE", "MAE", "R2", "NASA_Score")},
                         "single_RMSE_mean": float(np.mean(list(per_seed.values()))),
                         "single_RMSE_sd": float(np.std(list(per_seed.values()), ddof=1)) if len(per_seed) > 1 else np.nan,
                         "dRMSE_vs_full": m["RMSE"] - core.rmse(y, p_full), "dRMSE_CI_lo": lo, "dRMSE_CI_hi": hi,
                         "seeds_full_better": int(sum(per_seed[k] > full_by_seed[k] for k in common)),
                         "seeds_compared": len(common),
                         "best_epoch_mean": float(np.mean([r["result"]["best_val_epoch"] for r in runs])),
                         "n_parameters": runs[0]["result"]["n_parameters"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    show = pd.DataFrame({"Subset": df.Subset, "Configuration": df.Configuration, "RMSE": df.RMSE.map(f2),
                         "Single-model RMSE": [f"{f2(a)} $\\pm$ {f2(b)}" for a, b in zip(df.single_RMSE_mean, df.single_RMSE_sd)],
                         "$\\Delta$RMSE vs Full [95% CI]": ["--" if v == "full" else f"{d:+.2f} [{a:+.2f}, {b:+.2f}]"
                                                          for v, d, a, b in zip(df.variant, df.dRMSE_vs_full, df.dRMSE_CI_lo, df.dRMSE_CI_hi)],
                         "Full better (seeds)": ["--" if v == "full" else f"{a}/{b}" for v, a, b in zip(df.variant, df.seeds_full_better, df.seeds_compared)],
                         "MAE": df.MAE.map(f2), "$R^2$": df.R2.map(lambda v: f2(v, 3)), "NASA": df.NASA_Score.map(lambda v: f2(v, 1))})
    write_table(df, show, "component_ablation",
                f"Component-wise ablation ({int(df.n_seeds.min())}-seed ensemble). $\\Delta$RMSE: variant minus Full, with a paired engine-level "
                "bootstrap 95\\% CI; ``Full better (seeds)'': seeds in which the Full model had the lower RMSE. "
                "``Full without convolution'' is the same architecture as ``Base + regime + channel attention''.",
                "tab:component_ablation", wide=True)


def uncertainty(root):
    raw_rows, rel_rows, sens_rows = [], [], []
    for s in core.SUBSETS:
        runs = load_runs(root, s, "full")
        if not runs:
            continue
        y, vy = runs[0]["y"], runs[0]["val_y"]
        S, Sv = pooled(runs), pooled(runs, key="val_samples")
        p, pv = ens_point(runs), ens_point(runs, key="val_samples")
        sd, sdv = S.std(axis=0), Sv.std(axis=0)
        row = {"Subset": s, "n_samples_per_engine": int(S.shape[0]), "n_calibration": int(len(vy)),
               "mean_sigma": float(sd.mean()), "CRPS": float(crps(S, y).mean()),
               "CRPS_single_seed_MC_mean": float(np.mean([crps(np.clip(r["samples"][:T_MAIN], 0, cap_of(runs)), y).mean() for r in runs]))}
        for q in LEVELS:
            lo, hi = central(S, q)
            row[f"raw_cov_{int(q * 100)}"] = float(np.mean((y >= lo) & (y <= hi)))
            row[f"raw_width_{int(q * 100)}"] = float(np.mean(hi - lo))
            qa = conformal_q(np.abs(vy - pv), q)
            row[f"conf_cov_{int(q * 100)}"] = float(np.mean(np.abs(y - p) <= qa))
            row[f"conf_width_{int(q * 100)}"] = 2 * qa
            qs = conformal_q(np.abs(vy - pv) / np.maximum(sdv, 1e-6), q)
            row[f"confnorm_cov_{int(q * 100)}"] = float(np.mean(np.abs(y - p) <= qs * np.maximum(sd, 1e-6)))
            row[f"confnorm_width_{int(q * 100)}"] = float(np.mean(2 * qs * np.maximum(sd, 1e-6)))
            row[f"raw_cov_{int(q * 100)}_single_seed_MC"] = float(np.mean(
                [np.mean((y >= central(np.clip(r["samples"][:T_MAIN], 0, cap_of(runs)), q)[0]) &
                         (y <= central(np.clip(r["samples"][:T_MAIN], 0, cap_of(runs)), q)[1])) for r in runs]))
        raw_rows.append(row)
        for q in REL_LEVELS:
            lo, hi = central(S, q)
            qs = conformal_q(np.abs(vy - pv) / np.maximum(sdv, 1e-6), q)
            qa = conformal_q(np.abs(vy - pv), q)
            rel_rows.append({"Subset": s, "nominal": q, "raw": float(np.mean((y >= lo) & (y <= hi))),
                             "conformal_absolute": float(np.mean(np.abs(y - p) <= qa)),
                             "conformal_normalised": float(np.mean(np.abs(y - p) <= qs * np.maximum(sd, 1e-6)))})
        Tmax = min(r["samples"].shape[0] for r in runs)
        for T in [t for t in (10, 20, 50, 100) if t <= Tmax]:
            St = pooled(runs, T)
            lo, hi = central(St, 0.95)
            sens_rows.append({"Subset": s, "T": T, "RMSE": core.rmse(y, ens_point(runs, T)), "CRPS": float(crps(St, y).mean()),
                              "raw_cov_95": float(np.mean((y >= lo) & (y <= hi))), "relative_passes": T / T_MAIN})
    if not raw_rows:
        return
    df = pd.DataFrame(raw_rows)
    show = pd.DataFrame({"Subset": df.Subset, "Mean $\\sigma$": df.mean_sigma.map(f2), "CRPS": df.CRPS.map(lambda v: f2(v, 3)),
                         **{f"Raw {int(q * 100)}%": df[f"raw_cov_{int(q * 100)}"].map(pct) for q in (0.8, 0.95)},
                         **{f"Calibrated {int(q * 100)}%": df[f"conf_cov_{int(q * 100)}"].map(pct) for q in (0.8, 0.95)},
                         "Raw 95% width": df.raw_width_95.map(f2), "Calibrated 95% width": df.conf_width_95.map(f2)})
    write_table(df, show, "uncertainty_summary",
                f"Predictive uncertainty on the official test engines. Raw: central intervals of {int(df.n_samples_per_engine.iloc[0])} "
                f"pooled MC-dropout samples per engine ({int(df.n_samples_per_engine.iloc[0]) // T_MAIN} seeds $\\times$ {T_MAIN} passes). "
                "Calibrated: split-conformal intervals (absolute residuals) fitted on test-like validation inputs of held-out "
                "training engines and applied unchanged to the test engines. "
                "Percentages are empirical coverage of the nominal level.",
                "tab:unc_summary", wide=True, group_col=False)
    rdf = pd.DataFrame(rel_rows)
    rdf.to_csv(OUT / "tables" / "reliability_diagram.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained", sharey=True)
    for ax, col, title in ((axes[0], "raw", "Raw MC-dropout ensemble"), (axes[1], "conformal_absolute", "After conformal calibration")):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal")
        for s, g in rdf.groupby("Subset"):
            ax.plot(g.nominal, g[col], marker="o", label=s)
        ax.set_title(title); ax.set_xlabel("Nominal central-interval coverage"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Empirical coverage on test engines"); axes[0].legend(loc="upper left")
    save_fig(fig, "reliability_diagram")
    sdf = pd.DataFrame(sens_rows)
    show = pd.DataFrame({"Subset": sdf.Subset, "$T$": sdf["T"], "RMSE": sdf.RMSE.map(lambda v: f2(v, 3)),
                         "CRPS": sdf.CRPS.map(lambda v: f2(v, 3)), "Raw 95% cov.": sdf.raw_cov_95.map(pct),
                         "Relative passes": sdf.relative_passes.map(lambda v: f"{v:.1f}$\\times$")})
    write_table(sdf, show, "mc_pass_sensitivity",
                "MC-dropout pass-count sensitivity: first $T$ of the same stored passes, seed ensemble.", "tab:mc_pass_sensitivity")



def regime_conditioning(root, global_root):
    """2 x 2 test of how regime information is used: normalisation (per cluster / global) x embedding (yes / no)."""
    if global_root is None or not Path(global_root).is_dir():
        return
    cells = [("regime-wise", "yes", root, "full"), ("regime-wise", "no", root, "full_no_regime"),
             ("global", "yes", global_root, "full"), ("global", "no", global_root, "full_no_regime")]
    rows = []
    for s in core.SUBSETS:
        ref = load_runs(root, s, "full")
        if not ref:
            continue
        y = ref[0]["y"]
        sp_ref = seed_points(ref)
        p_ref = sp_ref.mean(axis=0)
        ref_by_seed = {r["seed"]: core.rmse(y, q) for r, q in zip(ref, sp_ref)}
        for norm, emb, rt, variant in cells:
            runs = load_runs(rt, s, variant)
            if not runs:
                continue
            if not np.array_equal(runs[0]["y"], y):
                raise AssertionError(f"Test labels differ between {root} and {rt} for {s}")
            sp = seed_points(runs)
            p = sp.mean(axis=0)
            m = core.metric(y, p)
            per_seed = {r["seed"]: core.rmse(y, q) for r, q in zip(runs, sp)}
            common = sorted(set(per_seed) & set(ref_by_seed))
            is_ref = (rt == root and variant == "full")
            lo, hi = (0.0, 0.0) if is_ref else paired_delta_ci(y, p, p_ref)
            rows.append({"Subset": s, "normalisation": norm, "regime_embedding": emb, "n_seeds": len(runs),
                         **{k: m[k] for k in ("RMSE", "MAE", "R2", "NASA_Score")},
                         "single_RMSE_mean": float(np.mean(list(per_seed.values()))),
                         "single_RMSE_sd": float(np.std(list(per_seed.values()), ddof=1)) if len(per_seed) > 1 else np.nan,
                         "dRMSE_vs_full": m["RMSE"] - core.rmse(y, p_ref), "dRMSE_CI_lo": lo, "dRMSE_CI_hi": hi,
                         "seeds_full_better": int(sum(per_seed[k] > ref_by_seed[k] for k in common)),
                         "seeds_compared": len(common), "reference": is_ref})
    if not rows:
        return
    df = pd.DataFrame(rows)
    show = pd.DataFrame({"Subset": df.Subset, "Normalisation": df.normalisation, "Regime embedding": df.regime_embedding,
                         "RMSE": df.RMSE.map(f2),
                         "Single-model RMSE": [f"{f2(a)} $\\pm$ {f2(b)}" for a, b in zip(df.single_RMSE_mean, df.single_RMSE_sd)],
                         "$\\Delta$RMSE vs Full [95% CI]": ["--" if r else f"{d:+.2f} [{a:+.2f}, {b:+.2f}]"
                                                          for r, d, a, b in zip(df.reference, df.dRMSE_vs_full, df.dRMSE_CI_lo, df.dRMSE_CI_hi)],
                         "Full better (seeds)": ["--" if r else f"{a}/{b}" for r, a, b in zip(df.reference, df.seeds_full_better, df.seeds_compared)],
                         "NASA": df.NASA_Score.map(lambda v: f2(v, 1))})
    write_table(df, show, "regime_conditioning",
                f"Where the regime information acts ({int(df.n_seeds.min())}-seed ensembles, full architecture): input normalisation per "
                "K-means cluster or with one global scaler, with or without the learned regime embedding. The first row of each "
                "subset is the proposed Full Transformer+; $\\Delta$RMSE uses a paired engine-level bootstrap 95\\% CI.",
                "tab:regime_conditioning", wide=True)


def cap_sweep(cap_roots):
    rows = []
    for root in cap_roots:
        runs = load_runs(root, "FD001", "full")
        if runs:
            y = runs[0]["y"]
            m = core.metric(y, ens_point(runs))
            rows.append({"cap": int(cap_of(runs)), "n_seeds": len(runs), "folder": Path(root).name,
                         **{k: m[k] for k in ("RMSE", "MAE", "R2", "NASA_Score")}})
    if len(rows) < 2:
        return
    df = pd.DataFrame(rows).sort_values("cap")
    show = pd.DataFrame({"RUL cap $H$": df.cap, "RMSE": df.RMSE.map(f2), "MAE": df.MAE.map(f2),
                         "$R^2$": df.R2.map(lambda v: f2(v, 3)), "NASA Score": df.NASA_Score.map(lambda v: f2(v, 1))})
    write_table(df, show, "fd001_cap_sweep",
                "FD001 sensitivity to the RUL cap with the architecture, training protocol and all 100 test engines held fixed "
                "(Full Transformer+, 5-seed ensemble).", "tab:cap_ablation", group_col=False)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.plot(df.cap, df.RMSE, marker="o")
    ax.set_xlabel("RUL cap $H$ (cycles)"); ax.set_ylabel("RMSE (cycles)"); ax.grid(alpha=0.3)
    save_fig(fig, "fd001_cap_sweep_rmse")


def search_tables(search_root, root):
    rows, top_rows = [], []
    for s in core.SUBSETS:
        sel_p = Path(search_root) / s / "selected.json"
        if not sel_p.is_file():
            continue
        sel = core.jread(sel_p)
        trials = pd.read_csv(Path(search_root) / s / "trials.csv")
        complete = trials[trials.n_folds_ok == 3].sort_values("cut_rmse_mean")
        full = load_runs(root, s, "full")
        c = sel["config"]
        rows.append({"Subset": s, **{k: c[k] for k in core.CONFIG_KEYS}, "d_r": core.REGIME_EMB_DIM, "K": core.N_REGIMES,
                     "n_parameters": full[0]["result"]["n_parameters"] if full else np.nan,
                     "best_epoch_mean": float(np.mean([r["result"]["best_val_epoch"] for r in full])) if full else np.nan,
                     "selected_trial": sel["trial"], "selected_source": sel["source"],
                     "cut_val_RMSE_selected": sel["cut_rmse_mean"], "cut_val_RMSE_original_config": sel["original_config_cut_rmse"],
                     "n_trials_complete": sel["n_trials_complete"], "n_trials_started": sel["n_trials_started"],
                     "search_hours": sel["search_hours"],
                     "minutes_per_trial": float(complete.minutes_total.mean()) if len(complete) else np.nan})
        top = complete.head(5).copy()
        top.insert(0, "Subset", s)
        top_rows.append(top)
    if not rows:
        return
    df = pd.DataFrame(rows)
    show = pd.DataFrame({"Subset": df.Subset, "$W$": df.window, "$d_{\\mathrm{model}}$": df.d_model, "$H_a$": df.heads,
                         "$N_b$": df.blocks, "$m_{\\mathrm{ff}}$": df.ff_mult, "Dropout": df.dropout, "LR": df.lr,
                         "Batch": df.batch_size, "$d_r$": df.d_r, "$K$": df.K,
                         "Params": df.n_parameters.map(lambda v: "--" if not np.isfinite(v) else f"{v / 1000:.0f}k"),
                         "Epochs": df.best_epoch_mean.map(lambda v: f2(v, 1))})
    write_table(df, show, "selected_hyperparameters",
                "Selected Transformer+ configurations (validation-only search, RUL cap 125). Epochs: mean phase-A best epoch over seeds, "
                "used for retraining on all training engines.", "tab:selected_hyperparameters", wide=True, group_col=False)
    show = pd.DataFrame({"Subset": df.Subset, "Trials completed": df.n_trials_complete,
                         "Search time (GPU h)": df.search_hours.map(f2), "Minutes per trial (3 folds)": df.minutes_per_trial.map(lambda v: f2(v, 1)),
                         "Validation RMSE, selected": df.cut_val_RMSE_selected.map(f2),
                         "Validation RMSE, original config": df.cut_val_RMSE_original_config.map(lambda v: f2(v) if v is not None else "--")})
    write_table(df, show, "search_summary",
                "Hyperparameter search cost and outcome. Validation RMSE: mean over 3 engine-disjoint folds on test-like truncated "
                "validation histories; the official test set was not used.", "tab:search_summary", group_col=False)
    if top_rows:
        pd.concat(top_rows).to_csv(OUT / "tables" / "search_top5_per_subset.csv", index=False)


# ================================================================ model-based analyses
def load_full_models(tf, root, subset):
    prot = core.jread(Path(root) / subset / "protocol.json")
    cfg, feats = prot["config"], prot["features"]
    models = []
    for d in sorted((Path(root) / subset).glob("seed_*/full")):
        if (d / "model.weights.h5").is_file():
            m = core.build_model(tf, cfg, len(feats), core.FLAGS["full"])
            m.load_weights(d / "model.weights.h5")
            models.append(m)
    return models, cfg, feats, prot


def det_predict(models, X, R, batch=1024):
    return np.mean([m.predict([X, R], batch_size=batch, verbose=0).reshape(-1) for m in models], axis=0)


def occlusion(tf, root):
    rows = []
    for s in core.SUBSETS:
        if not (Path(root) / s / "prepared_test.npz").is_file():
            continue
        models, cfg, feats, prot = load_full_models(tf, root, s)
        if not models:
            continue
        cap = float(prot["cap"])
        z = np.load(Path(root) / s / "prepared_test.npz")
        X, R, y = z["X"], z["R"], z["y"]
        base = core.metric(y, np.clip(det_predict(models, X, R), 0, cap))
        for j, name in enumerate(feats):
            Xo = X.copy()
            Xo[:, :, j] = 0.0      # standardised space: 0 = training mean within the engine's cluster
            m = core.metric(y, np.clip(det_predict(models, Xo, R), 0, cap))
            rows.append({"Subset": s, "Feature": name, "Delta_RMSE": m["RMSE"] - base["RMSE"],
                         "Delta_MAE": m["MAE"] - base["MAE"], "Base_RMSE": base["RMSE"]})
        print(f"[OCCLUSION] {s} ({len(feats)} features, {len(models)} models)", flush=True)
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(["Subset", "Delta_RMSE"], ascending=[True, False])
    df.to_csv(OUT / "tables" / "occlusion_importance.csv", index=False)
    subs = list(dict.fromkeys(df.Subset))
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), layout="constrained") if len(subs) > 1 else \
        plt.subplots(1, 1, figsize=(6.5, 5), layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax, s in zip(axes, subs):
        top = df[df.Subset == s].head(15)[::-1]
        ax.barh(top.Feature, top.Delta_RMSE, color="#3b6ea5")
        ax.set_title(s); ax.set_xlabel(r"$\Delta$RMSE when feature set to its training mean"); ax.grid(axis="x", alpha=0.3)
    for ax in axes[len(subs):]:
        ax.axis("off")
    save_fig(fig, "occlusion_top15")


def flops_full(cfg, n_features, kernel_dw=5):
    T, C, h = int(cfg["window"]), int(cfg["d_model"]), int(cfg["heads"])
    d_k, ff = max(1, C // h), int(cfg["ff_mult"])
    fl = 2 * T * (n_features + core.REGIME_EMB_DIM) * C
    for _ in range(int(cfg["blocks"])):
        r = max(1, C // 4)
        fl += T * C + 2 * (C * r + r * C) + 2 * T * C * kernel_dw + 2 * T * C * C
        fl += 2 * 3 * T * C * C + 2 * h * (2 * T * T * d_k) + 2 * T * C * C + 2 * T * (2 * C * ff * C) + 4 * T * C
    return int(fl + 2 * C)


def latency(tf, root, repeats):
    gpus = tf.config.list_physical_devices("GPU")
    device = "CPU"
    if gpus:
        try:
            device = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
        except Exception:
            device = "GPU"
    rows = []
    for s in core.SUBSETS:
        if not (Path(root) / s / "prepared_test.npz").is_file():
            continue
        models, cfg, feats, prot = load_full_models(tf, root, s)
        if not models:
            continue
        model = models[0]
        z = np.load(Path(root) / s / "prepared_test.npz")
        X, R = z["X"], z["R"]
        det_fn = tf.function(lambda x, r: model([x, r], training=False))
        mc_fn = tf.function(lambda x, r: model([x, r], training=True))

        def timed(fn, x, r, n=repeats, warm=10):
            x, r = tf.constant(x), tf.constant(r)
            for _ in range(warm):
                np.asarray(fn(x, r))
            ts = []
            for _ in range(n):
                t0 = time.perf_counter(); np.asarray(fn(x, r)); ts.append((time.perf_counter() - t0) * 1000)
            return float(np.median(ts))

        idx = np.arange(256) % len(X)
        b1 = timed(det_fn, X[:1], R[:1])
        b256 = timed(det_fn, X[idx], R[idx]) / 256
        mc_b = timed(mc_fn, np.repeat(X[:1], T_MAIN, 0), np.repeat(R[:1], T_MAIN, 0))
        x1, r1 = tf.constant(X[:1]), tf.constant(R[:1])
        seq = []
        for _ in range(max(5, repeats // 10)):
            t0 = time.perf_counter()
            for _ in range(T_MAIN):
                np.asarray(mc_fn(x1, r1))
            seq.append((time.perf_counter() - t0) * 1000)
        rows.append({"Subset": s, "device": device, **{k: cfg[k] for k in ("window", "d_model", "heads", "blocks", "ff_mult")},
                     "n_features": len(feats), "n_parameters": int(model.count_params()), "FLOPs_per_window": flops_full(cfg, len(feats)),
                     "det_batch1_ms": b1, "det_batch256_ms_per_sample": b256,
                     f"mc{T_MAIN}_one_engine_batched_ms": mc_b, f"mc{T_MAIN}_one_engine_sequential_ms": float(np.median(seq))})
        print(f"[LATENCY] {s} on {device}", flush=True)
    if not rows:
        return
    df = pd.DataFrame(rows)
    show = pd.DataFrame({"Subset": df.Subset, "Params": df.n_parameters.map(lambda v: f"{v / 1000:.0f}k"),
                         "MFLOPs": (df.FLOPs_per_window / 1e6).map(lambda v: f"{v:.1f}"),
                         "1 pass, batch 1 (ms)": df.det_batch1_ms.map(f2),
                         "1 pass, per sample at batch 256 (ms)": df.det_batch256_ms_per_sample.map(lambda v: f2(v, 3)),
                         f"{T_MAIN} passes, one engine, batched (ms)": df[f"mc{T_MAIN}_one_engine_batched_ms"].map(f2),
                         f"{T_MAIN} passes, one engine, sequential (ms)": df[f"mc{T_MAIN}_one_engine_sequential_ms"].map(lambda v: f2(v, 1))})
    write_table(df, show, "complexity_latency",
                f"Model size and measured inference time on {device} (median of repeated runs). The {T_MAIN}-pass columns are the "
                "cost of one uncertainty-aware prediction for one engine.", "tab:complexity", wide=True, group_col=False)


def trajectories(tf, root):
    subs = [s for s in core.SUBSETS if (Path(root) / s / "test_scaled.csv.gz").is_file()]
    if not subs:
        return
    fig, axes = plt.subplots(len(subs), 1, figsize=(12, 3.0 * len(subs)), squeeze=False, layout="constrained")
    for ax, s in zip(axes[:, 0], subs):
        models, cfg, feats, prot = load_full_models(tf, root, s)
        if not models:
            ax.axis("off"); continue
        W, cap = int(cfg["window"]), float(prot["cap"])
        te = pd.read_csv(Path(root) / s / "test_scaled.csv.gz")
        Xs, Rs, ys = [], [], []
        for _, g in te.groupby("unit", sort=True):
            g = g.sort_values("cycle")
            vals, reg = g[feats].to_numpy(np.float32), g.regime.to_numpy(np.int32)
            pv = np.concatenate((np.repeat(vals[:1], W - 1, axis=0), vals))
            pr = np.concatenate((np.repeat(reg[:1], W - 1), reg))
            Xs.append(np.lib.stride_tricks.sliding_window_view(pv, W, axis=0).transpose(0, 2, 1))
            Rs.append(np.lib.stride_tricks.sliding_window_view(pr, W))
            ys.append(g.RUL.to_numpy(np.float32))
        pred = np.clip(det_predict(models, np.ascontiguousarray(np.concatenate(Xs)), np.ascontiguousarray(np.concatenate(Rs))), 0, cap)
        yt, yp, st = [], [], 0
        for ye in ys:
            yt += [ye, [np.nan]]; yp += [pred[st:st + len(ye)], [np.nan]]; st += len(ye)
        yt, yp = np.concatenate(yt), np.concatenate(yp)
        ax.plot(yt, color="black", lw=1.0, label="Actual RUL")
        ax.plot(yp, color="red", lw=0.8, label="Predicted RUL")
        ax.set_title(s); ax.set_ylabel("RUL (cycles)"); ax.set_ylim(-5, cap + 10); ax.set_xlim(0, len(yt))
        print(f"[TRAJECTORY] {s}", flush=True)
    axes[-1, 0].set_xlabel("Concatenated test cycles (gaps separate engines)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=2, frameon=False)
    save_fig(fig, "rul_trajectories")


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/cap125")
    ap.add_argument("--search-root", default="search_results")
    ap.add_argument("--cap-glob", default="results/cap*")
    ap.add_argument("--global-root", default="results/globalnorm_cap125",
                    help="runs with one global scaler (regime-conditioning ablation); skipped if missing")
    ap.add_argument("--out", default="paper_tables/main")
    ap.add_argument("--latency-repeats", type=int, default=200)
    ap.add_argument("--skip-occlusion", action="store_true")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--skip-trajectories", action="store_true")
    args = ap.parse_args()
    OUT = Path(args.out).resolve()
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    root = Path(args.root).resolve()
    cap_roots = sorted(p.resolve() for p in Path(".").glob(args.cap_glob) if p.is_dir())
    main_results(root)
    ablation(root)
    uncertainty(root)
    regime_conditioning(root, Path(args.global_root).resolve())
    cap_sweep(cap_roots)
    search_tables(Path(args.search_root).resolve(), root)
    if not (args.skip_occlusion and args.skip_latency and args.skip_trajectories):
        tf = core.setup_tf()
        if not args.skip_occlusion:
            occlusion(tf, root)
        if not args.skip_latency:
            latency(tf, root, args.latency_repeats)
        if not args.skip_trajectories:
            trajectories(tf, root)
    print("ANALYSIS COMPLETE", OUT, flush=True)


if __name__ == "__main__":
    main()
