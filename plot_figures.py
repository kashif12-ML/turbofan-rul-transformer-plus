#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Result figures of the paper, drawn at their final printed size.

Each figure is drawn at the width it is printed with (7.0 in for two-column figures, 3.35 in for the single-column
Figure 3) and is included in the manuscript without scaling, so the font sizes below are the printed sizes.

  Figure 3  RUL-cap sweep            <- tables/fd001_cap_sweep.csv
  Figure 4  occlusion (top 15)       <- tables/occlusion_importance.csv
  Figure 5  reliability diagrams     <- tables/reliability_diagram.csv
  Figure 6  RUL trajectories         <- trained five-seed ensembles (deterministic passes); the per-cycle predictions
                                        are saved to tables/rul_trajectories_predictions.csv for re-plotting.
            Panels (e), (f): one FD001 and one FD004 engine, chosen by a fixed rule: among test engines with at least
            MIN_CYCLES observed cycles, the engine whose per-engine RMSE over all its cycles is the median.

Output: <out>/figures/*.pdf|*.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PT = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
      "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
      "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
      "lines.linewidth": 1.0, "savefig.dpi": 300, "pdf.fonttype": 42}
plt.rcParams.update(PT)
FULL, COL = 7.0, 3.35          # printed widths in inches (IJPHM text width 7.0 in, column 3.38 in)
MIN_CYCLES = 150


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print(f"[FIGURE] {name}", flush=True)


def nice(feat):
    return feat.replace("op_", "op").replace("*", "×")


def fig3(tables, out):
    df = pd.read_csv(tables / "fd001_cap_sweep.csv").sort_values("cap")
    fig, ax = plt.subplots(figsize=(COL, 2.2), layout="constrained")
    ax.plot(df.cap, df.RMSE, marker="o", ms=3.5, color="black")
    # labels above the points, except at the three closely spaced caps 120/125/130 (left, above, below)
    place = {120: ((-5, 3), "right"), 130: ((0, -12), "center")}
    for c, r in zip(df.cap, df.RMSE):
        xy, ha = place.get(int(c), ((0, 5), "center"))
        ax.annotate(f"{r:.2f}", (c, r), textcoords="offset points", xytext=xy, ha=ha, fontsize=7.5)
    ax.set_xlabel("RUL cap $H$ (cycles)")
    ax.set_ylabel("RMSE (cycles)")
    ax.set_ylim(0, df.RMSE.max() * 1.18)
    ax.grid(alpha=0.3, linewidth=0.5)
    save(fig, out, "fd001_cap_sweep_rmse")


def fig4(tables, out):
    df = pd.read_csv(tables / "occlusion_importance.csv")
    subs = list(dict.fromkeys(df.Subset))
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 5.4), layout="constrained")
    for ax, s, lab in zip(axes.ravel(), subs, "abcd"):
        top = df[df.Subset == s].sort_values("Delta_RMSE", ascending=False).head(15)[::-1]
        ax.barh([nice(f) for f in top.Feature], top.Delta_RMSE, color="0.35", height=0.7)
        ax.set_title(f"({lab}) {s}")
        ax.set_xlabel("Increase in RMSE (cycles)")
        ax.grid(axis="x", alpha=0.3, linewidth=0.5)
        ax.tick_params(axis="y", length=0)
    save(fig, out, "occlusion_top15")


def fig5(tables, out):
    rdf = pd.read_csv(tables / "reliability_diagram.csv")
    marks = {"FD001": "o", "FD002": "s", "FD003": "^", "FD004": "D"}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.9), layout="constrained", sharey=True)
    for ax, col, title in ((axes[0], "raw", "(a) Raw five-seed MC-dropout ensemble"),
                           (axes[1], "conformal_absolute", "(b) After conformal-style calibration")):
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Ideal")
        for s, g in rdf.groupby("Subset"):
            ax.plot(g.nominal, g[col], marker=marks.get(s, "o"), ms=3.5, lw=0.9, label=s)
        ax.set_title(title)
        ax.set_xlabel("Nominal central-interval coverage")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(alpha=0.3, linewidth=0.5)
    axes[0].set_ylabel("Empirical coverage")
    axes[0].legend(loc="upper left", frameon=False)
    save(fig, out, "reliability_diagram")


def trajectory_predictions(root, tables):
    """Deterministic five-seed ensemble prediction at every observed cycle of every official test engine."""
    import tp_core as core
    from analyze_main import load_full_models, det_predict
    tf = core.setup_tf()
    rows = []
    for s in core.SUBSETS:
        if not (Path(root) / s / "test_scaled.csv.gz").is_file():
            continue
        models, cfg, feats, prot = load_full_models(tf, root, s)
        W, cap = int(cfg["window"]), float(prot["cap"])
        te = pd.read_csv(Path(root) / s / "test_scaled.csv.gz")
        Xs, Rs, meta = [], [], []
        for unit, g in te.groupby("unit", sort=True):
            g = g.sort_values("cycle")
            vals, reg = g[feats].to_numpy(np.float32), g.regime.to_numpy(np.int32)
            pv = np.concatenate((np.repeat(vals[:1], W - 1, axis=0), vals))
            pr = np.concatenate((np.repeat(reg[:1], W - 1), reg))
            Xs.append(np.lib.stride_tricks.sliding_window_view(pv, W, axis=0).transpose(0, 2, 1))
            Rs.append(np.lib.stride_tricks.sliding_window_view(pr, W))
            meta.append(pd.DataFrame({"Subset": s, "unit": int(unit), "cycle": g.cycle.to_numpy(), "RUL_true": g.RUL.to_numpy()}))
        pred = np.clip(det_predict(models, np.ascontiguousarray(np.concatenate(Xs)), np.ascontiguousarray(np.concatenate(Rs))), 0, cap)
        m = pd.concat(meta, ignore_index=True)
        m["RUL_pred"] = pred
        rows.append(m)
        print(f"[TRAJECTORY] {s}: {len(m)} cycles, {m.unit.nunique()} engines", flush=True)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(tables / "rul_trajectories_predictions.csv", index=False)
    return df


def representative(df, s):
    g = df[df.Subset == s]
    per = g.groupby("unit").apply(lambda e: pd.Series({"n": len(e), "rmse": float(np.sqrt(np.mean((e.RUL_pred - e.RUL_true) ** 2)))}),
                                  include_groups=False)
    per = per[per.n >= MIN_CYCLES].sort_values("rmse")
    return int(per.index[len(per) // 2]), per


def fig6(df, out):
    plt.rcParams.update(PT)          # analyze_main (imported for the predictions) changes the global style
    plt.rcParams["savefig.bbox"] = None
    fig = plt.figure(figsize=(FULL, 5.6), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25])
    subs = list(dict.fromkeys(df.Subset))
    for k, (s, lab) in enumerate(zip(subs, "abcd")):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        yt, yp = [], []
        for _, e in df[df.Subset == s].groupby("unit", sort=True):
            yt += [e.RUL_true.to_numpy(), [np.nan]]
            yp += [e.RUL_pred.to_numpy(), [np.nan]]
        yt, yp = np.concatenate(yt), np.concatenate(yp)
        ax.plot(yt, color="black", lw=0.6, label="Actual RUL")
        ax.plot(yp, color="tab:red", lw=0.45, label="Predicted RUL")
        ax.set_title(f"({lab}) {s}, all test engines (concatenated)")
        ax.set_xlim(0, len(yt)); ax.set_ylim(-5, 135)
        ax.set_ylabel("RUL (cycles)")
        ax.set_xlabel("Concatenated test cycles")
    chosen = {}
    for k, (s, lab) in enumerate((("FD001", "e"), ("FD004", "f"))):
        unit, per = representative(df, s)
        chosen[s] = (unit, len(per))
        e = df[(df.Subset == s) & (df.unit == unit)].sort_values("cycle")
        ax = fig.add_subplot(gs[2, k])
        ax.plot(e.cycle, e.RUL_true, color="black", lw=1.0, label="Actual RUL")
        ax.plot(e.cycle, e.RUL_pred, color="tab:red", lw=0.9, ls="--", label="Predicted RUL")
        rmse = float(np.sqrt(np.mean((e.RUL_pred - e.RUL_true) ** 2)))
        ax.set_title(f"({lab}) {s}, engine {unit} (RMSE {rmse:.1f} cycles)")
        ax.set_xlabel("Cycle"); ax.set_ylabel("RUL (cycles)")
        ax.set_ylim(-5, 135)
        ax.grid(alpha=0.3, linewidth=0.5)
        if k == 0:
            ax.legend(loc="lower left", frameon=False)
    save(fig, out, "rul_trajectories")
    for s, (u, n) in chosen.items():
        print(f"[REPRESENTATIVE] {s}: engine {u} (median per-engine RMSE among {n} engines with >= {MIN_CYCLES} cycles)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/cap125")
    ap.add_argument("--outputs", default="paper_tables/main")
    ap.add_argument("--reuse-trajectories", action="store_true", help="re-plot Figure 6 from the saved CSV")
    a = ap.parse_args()
    tables, out = Path(a.outputs) / "tables", Path(a.outputs) / "figures"
    fig3(tables, out); fig4(tables, out); fig5(tables, out)
    csv = tables / "rul_trajectories_predictions.csv"
    df = pd.read_csv(csv) if a.reuse_trajectories and csv.is_file() else trajectory_predictions(a.root, tables)
    fig6(df, out)


if __name__ == "__main__":
    main()
