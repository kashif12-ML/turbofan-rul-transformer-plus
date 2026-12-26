#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tables of the robustness experiments (retuned variants, cluster count, interaction features). CPU only, no TensorFlow.

Uses exactly the definitions of the paper's analysis (analyze_main.py):
  * point prediction: per seed, mean of the first T = 50 MC-dropout passes clipped to [0, 125], averaged
    over the seeds (five-seed ensemble);
  * paired engine-level bootstrap of Delta RMSE (2000 resamples, seed 1337), descriptive / exploratory;
  * conformal-style 95% interval: quantile ceil((n+1)0.95) of the ensemble's absolute residuals on the
    held-out cut validation inputs, applied unchanged to the test engines.

Reference results of the paper are read from --reference (the folder with results/cap125 and
results/globalnorm_cap125). Missing cells are skipped, so the script can be run while jobs are running.

Outputs (in --out, default paper_tables/robustness/):
  EH_retuned_variants.csv      E-H: each main variant after its own equal-budget search
  EK_cluster_count.csv         E-K: K in {1 (global), 3, 4, 6, 9, 12} x embedding
  EF_features.csv              E-F: interaction features none / fixed / datadriven per conditioning cell
  contrasts_findings.csv       the paper's ablation findings re-tested under every setting (Delta RMSE + CI)
  silhouette.csv               silhouette score of K-means on the training operating settings
  ROBUSTNESS_RESULTS.md        everything above as readable tables
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import tp_core as core

T_MAIN = core.MAIN_PASSES
SUBSETS = ("FD002", "FD004")
EH_TAGS = {"no_regime": ("full_no_regime", "regime"), "no_gate": ("full_no_attention", "regime"),
           "no_conv": ("base_regime_attention", "regime"), "global_emb": ("full", "global"),
           "global_noemb": ("full_no_regime", "global")}
EH_LABEL = {"full": "Full Transformer+ (regime norm., embedding)", "no_regime": "Without regime embedding",
            "no_gate": "Without channel gate", "no_conv": "Without convolution",
            "global_emb": "Global normalisation, with embedding", "global_noemb": "Global normalisation, no embedding"}
# reference (fixed-hyperparameter) runs of the paper for each tag
REF_FIXED = {"full": ("results/cap125", "full"), "no_regime": ("results/cap125", "full_no_regime"),
             "no_gate": ("results/cap125", "full_no_attention"), "no_conv": ("results/cap125", "base_regime_attention"),
             "global_emb": ("results/globalnorm_cap125", "full"), "global_noemb": ("results/globalnorm_cap125", "full_no_regime")}
K_GRID = (3, 4, 9, 12)
EF_CELLS = {"regime_emb": ("full", "full"), "regime_noemb": ("full_no_regime", "no_regime"),
            "global_emb": ("full", "global_emb"), "global_noemb": ("full_no_regime", "global_noemb")}


# ---------------------------------------------------------------- loading (as analyze_main.py)
def load_runs(root, subset, variant):
    runs = []
    for d in sorted((Path(root) / subset).glob(f"seed_*/{variant}")):
        if not ((d / "result.json").is_file() and (d / "mc_samples.npz").is_file()):
            continue
        res = core.jread(d / "result.json")
        z = np.load(d / "mc_samples.npz")
        runs.append(dict(seed=int(res["seed"]), result=res, samples=z["samples"], y=z["y"], unit=z["unit"],
                         val_samples=z["val_samples"], val_y=z["val_y"]))
    for r in runs[1:]:
        if not (np.array_equal(r["unit"], runs[0]["unit"]) and np.array_equal(r["y"], runs[0]["y"])
                and np.array_equal(r["val_y"], runs[0]["val_y"])):
            raise AssertionError(f"Mismatched engines/labels in {root}/{subset}/{variant}")
    if len({r["result"]["protocol_sha256"] for r in runs}) > 1:
        raise AssertionError(f"Mixed protocols in {root}/{subset}/{variant}")
    return runs


def seed_points(runs, key="samples"):
    cap = float(runs[0]["result"]["cap"])
    return np.stack([np.clip(r[key][:T_MAIN], 0, cap).mean(axis=0) for r in runs])


def crps(S, y):
    M = S.shape[0]
    t1 = np.abs(S - y[None, :]).mean(axis=0)
    xs = np.sort(S, axis=0)
    i = np.arange(1, M + 1)[:, None]
    return t1 - (1.0 / M ** 2) * ((2 * i - M - 1) * xs).sum(axis=0)


def conformal_q(scores, level=0.95):
    s = np.sort(np.asarray(scores, np.float64))
    return float(s[min(len(s), int(math.ceil((len(s) + 1) * level))) - 1])


def paired_delta_ci(y, p_a, p_b, B=2000, seed=1337):
    rng = np.random.default_rng(seed)
    n = len(y)
    d = [core.rmse(y[b], p_a[b]) - core.rmse(y[b], p_b[b]) for b in (rng.integers(0, n, n) for _ in range(B))]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


class Cell:
    """Five-seed ensemble of one experimental cell."""

    def __init__(self, root, subset, variant):
        self.runs = load_runs(root, subset, variant)
        self.ok = len(self.runs) > 0
        if not self.ok:
            return
        r0 = self.runs[0]
        self.y, self.seeds = r0["y"], [r["seed"] for r in self.runs]
        sp = seed_points(self.runs)
        self.point = sp.mean(axis=0)
        self.seed_rmse = {r["seed"]: core.rmse(self.y, p) for r, p in zip(self.runs, sp)}
        m = core.metric(self.y, self.point)
        q = conformal_q(np.abs(r0["val_y"] - seed_points(self.runs, "val_samples").mean(axis=0)))
        cap = float(r0["result"]["cap"])
        pooled = np.concatenate([np.clip(r["samples"][:T_MAIN], 0, cap) for r in self.runs])
        self.row = {"n_seeds": len(self.runs), "RMSE": m["RMSE"], "MAE": m["MAE"], "NASA": m["NASA_Score"],
                    "single_RMSE_mean": float(np.mean(list(self.seed_rmse.values()))),
                    "single_RMSE_sd": float(np.std(list(self.seed_rmse.values()), ddof=1)) if len(self.runs) > 1 else np.nan,
                    "cal95_coverage": float(np.mean(np.abs(self.y - self.point) <= q)), "cal95_width": 2 * q,
                    "CRPS": float(crps(pooled, self.y).mean()), "n_parameters": r0["result"].get("n_parameters"),
                    "config": {k: r0["result"]["config"][k] for k in core.CONFIG_KEYS}}

    def contrast(self, other):
        """Delta RMSE = self - other with paired bootstrap CI, and seeds in which `other` is better."""
        if not (self.ok and other.ok):
            return {}
        assert np.array_equal(self.y, other.y)
        lo, hi = paired_delta_ci(self.y, self.point, other.point)
        common = sorted(set(self.seed_rmse) & set(other.seed_rmse))
        return {"dRMSE": core.rmse(self.y, self.point) - core.rmse(other.y, other.point), "CI_lo": lo, "CI_hi": hi,
                "resolved": bool(lo > 0 or hi < 0),
                "seeds_other_better": f"{sum(other.seed_rmse[k] < self.seed_rmse[k] for k in common)}/{len(common)}"}


def fmt_ci(c):
    return "--" if not c else f"{c['dRMSE']:+.2f} [{c['CI_lo']:+.2f}, {c['CI_hi']:+.2f}]"


# ---------------------------------------------------------------- experiments
def cells_for(subset, ref, new):
    """All cells of one subset, keyed by name."""
    C = {}
    for tag, (root, variant) in REF_FIXED.items():
        C[f"fixed:{tag}"] = Cell(ref / root, subset, variant)
    C["EH:full"] = C["fixed:full"]                      # the full model's existing search is its E-H search
    for tag, (variant, _) in EH_TAGS.items():
        C[f"EH:{tag}"] = Cell(new / "results" / "robustness" / f"EH_{tag}", subset, variant)
    for K in K_GRID:
        C[f"EK:{K}:emb"] = Cell(new / "results" / "robustness" / f"EK_K{K}", subset, "full")
        C[f"EK:{K}:noemb"] = Cell(new / "results" / "robustness" / f"EK_K{K}", subset, "full_no_regime")
    C["EK:6:emb"], C["EK:6:noemb"] = C["fixed:full"], C["fixed:no_regime"]
    for fm in ("none", "datadriven"):
        for cell, (variant, _) in EF_CELLS.items():
            C[f"EF:{fm}:{cell}"] = Cell(new / "results" / "robustness" / f"EF_{fm}_{cell}", subset, variant)
    for cell, (_, eh_tag) in EF_CELLS.items():           # fixed features = the E-H (retuned) cell
        C[f"EF:fixed:{cell}"] = C[f"EH:{eh_tag}"]
    return C


def selected_search(new, ref_search, subset, tag):
    p = (ref_search if tag == "full" else new / "search_variants" / tag) / subset / "selected.json"
    return core.jread(p) if p.is_file() else None


def eh_table(C, subset, new, ref_search):
    rows = []
    for tag in ["full"] + list(EH_TAGS):
        c, fixed = C[f"EH:{tag}"], C[f"fixed:{tag}"]
        sel = selected_search(new, ref_search, subset, tag)
        row = {"Subset": subset, "Variant": EH_LABEL[tag],
               "search_val_RMSE": sel["cut_rmse_mean"] if sel else np.nan,
               "search_trial": sel["trial"] if sel else "", "search_complete": sel["n_trials_complete"] if sel else 0,
               "fixed_HP_RMSE": fixed.row["RMSE"] if fixed.ok else np.nan}
        if c.ok:
            row.update({k: v for k, v in c.row.items() if k != "config"}, **{f"cfg_{k}": v for k, v in c.row["config"].items()})
            if tag != "full":
                ct = c.contrast(C["EH:full"])
                row.update({"dRMSE_vs_full [95% CI]": fmt_ci(ct), "full_better_seeds": ct.get("seeds_other_better", "")})
        rows.append(row)
    return rows


def ek_table(C, subset, sil):
    rows = []
    g = {"emb": C["EH:global_emb"] if C["EH:global_emb"].ok else C["fixed:global_emb"],
         "noemb": C["EH:global_noemb"] if C["EH:global_noemb"].ok else C["fixed:global_noemb"]}
    for emb in ("emb", "noemb"):
        if g[emb].ok:
            rows.append({"Subset": subset, "K": "1 (global)", "Embedding": emb == "emb", **{k: v for k, v in g[emb].row.items() if k != "config"},
                         "silhouette": np.nan, "dRMSE_vs_K6 [95% CI]": fmt_ci(g[emb].contrast(C[f"EK:6:{emb}"])),
                         "dRMSE_vs_global [95% CI]": "--"})
        for K in sorted(K_GRID + (6,)):
            c = C[f"EK:{K}:{emb}"]
            if not c.ok:
                continue
            rows.append({"Subset": subset, "K": K, "Embedding": emb == "emb", **{k: v for k, v in c.row.items() if k != "config"},
                         "silhouette": sil.get((subset, K), np.nan),
                         "dRMSE_vs_K6 [95% CI]": "--" if K == 6 else fmt_ci(c.contrast(C[f"EK:6:{emb}"])),
                         "dRMSE_vs_global [95% CI]": fmt_ci(c.contrast(g[emb])) if g[emb].ok else "--"})
    return rows


def ef_table(C, subset, new):
    rows = []
    for cell in EF_CELLS:
        for fm in ("none", "fixed", "datadriven"):
            c = C[f"EF:{fm}:{cell}"]
            if not c.ok:
                continue
            sensors = "s11, s9, s14" if fm == "fixed" else ("--" if fm == "none" else "")
            if fm == "datadriven":
                p = new / "results" / "robustness" / f"EF_datadriven_{cell}" / subset / "protocol.json"
                if p.is_file():
                    sensors = ", ".join(core.jread(p)["phaseB_preprocessing"].get("interaction_sensors", []))
            ref = C[f"EF:fixed:{cell}"]
            rows.append({"Subset": subset, "Cell": cell, "Features": fm, "Interaction sensors": sensors,
                         **{k: v for k, v in c.row.items() if k != "config"},
                         "dRMSE_vs_fixed [95% CI]": "--" if fm == "fixed" else fmt_ci(c.contrast(ref))})
    return rows


def contrasts(C, subset):
    """The paper's ablation findings, re-tested in every setting. Delta = A - B (positive: B better)."""
    out = []

    def add(finding, setting, a, b):
        if C[a].ok and C[b].ok:
            ct = C[a].contrast(C[b])
            out.append({"Subset": subset, "Finding": finding, "Setting": setting, "A": a, "B": b, **ct})

    F1 = "Regime-wise normalisation helps (global minus regime-wise)"
    add(F1, "retuned, with embedding", "EH:global_emb", "EH:full")
    add(F1, "retuned, no embedding", "EH:global_noemb", "EH:no_regime")
    for K in sorted(K_GRID + (6,)):
        add(F1, f"K={K}, no embedding (fixed HP)", "EH:global_noemb" if C["EH:global_noemb"].ok else "fixed:global_noemb", f"EK:{K}:noemb")
    for fm in ("none", "datadriven"):
        add(F1, f"features={fm}, with embedding", f"EF:{fm}:global_emb", f"EF:{fm}:regime_emb")
        add(F1, f"features={fm}, no embedding", f"EF:{fm}:global_noemb", f"EF:{fm}:regime_noemb")
    F2 = "Embedding redundant given regime-wise normalisation (no embedding minus embedding)"
    add(F2, "retuned", "EH:no_regime", "EH:full")
    for K in sorted(K_GRID + (6,)):
        add(F2, f"K={K} (fixed HP)", f"EK:{K}:noemb", f"EK:{K}:emb")
    for fm in ("none", "datadriven"):
        add(F2, f"features={fm}", f"EF:{fm}:regime_noemb", f"EF:{fm}:regime_emb")
    F3 = "Embedding partly substitutes under global normalisation (no embedding minus embedding)"
    add(F3, "retuned", "EH:global_noemb", "EH:global_emb")
    for fm in ("none", "datadriven"):
        add(F3, f"features={fm}", f"EF:{fm}:global_noemb", f"EF:{fm}:global_emb")
    add("Channel gate helps (without gate minus full)", "retuned", "EH:no_gate", "EH:full")
    add("Convolution effect (without convolution minus full)", "retuned", "EH:no_conv", "EH:full")
    return out


def silhouette_table(data_dir):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    rows = []
    for s in core.SUBSETS:
        tr, _, _ = core.read_subset(data_dir, s)
        X = tr[core.OPS].to_numpy(np.float64)
        idx = np.random.default_rng(0).choice(len(X), min(8000, len(X)), replace=False)
        for K in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12):
            lab = KMeans(n_clusters=K, n_init=10, random_state=1337).fit_predict(X)
            rows.append({"Subset": s, "K": K, "silhouette": float(silhouette_score(X[idx], lab[idx]))})
    return pd.DataFrame(rows)


def md_table(df, cols, floatfmt=2):
    if df.empty:
        return "_no results yet_\n"
    d = df[[c for c in cols if c in df.columns]].copy()

    def f(c, v):
        if not np.isfinite(v):
            return "--"
        if "coverage" in c:
            return f"{100 * v:.1f}%"
        if c == "cfg_lr":
            return f"{v:g}"
        if c in ("n_seeds", "n_parameters", "search_complete") or (c.startswith("cfg_") and c != "cfg_dropout"):
            return f"{int(round(v))}"
        return f"{v:.{floatfmt}f}"

    for c in d.columns:
        if d[c].dtype.kind in "fi":
            d[c] = d[c].map(lambda v, c=c: f(c, float(v)))
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in d.itertuples(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default=".",
                    help="folder with results/cap125 and results/globalnorm_cap125 of the paper")
    ap.add_argument("--new", default=".", help="folder with results/robustness/ and search_variants/ (e.g. . or rerun)")
    ap.add_argument("--reference-search", default="search_results")
    ap.add_argument("--data-dir", default="CMAPSSData")
    ap.add_argument("--out", default="paper_tables/robustness")
    args = ap.parse_args()
    ref, new, out = Path(args.reference), Path(args.new), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for need in ("results/cap125", "results/globalnorm_cap125"):
        if not (ref / need).is_dir():
            raise SystemExit(f"Reference folder {ref / need} not found (use --reference)")
    sil_df = silhouette_table(args.data_dir)
    sil_df.to_csv(out / "silhouette.csv", index=False)
    sil = {(r.Subset, r.K): r.silhouette for r in sil_df.itertuples()}
    EH, EK, EF, CT = [], [], [], []
    for s in SUBSETS:
        C = cells_for(s, ref, new)
        EH += eh_table(C, s, new, Path(args.reference_search))
        EK += ek_table(C, s, sil)
        EF += ef_table(C, s, new)
        CT += contrasts(C, s)
    EH, EK, EF, CT = (pd.DataFrame(x) for x in (EH, EK, EF, CT))
    EH.to_csv(out / "EH_retuned_variants.csv", index=False)
    EK.to_csv(out / "EK_cluster_count.csv", index=False)
    EF.to_csv(out / "EF_features.csv", index=False)
    CT.to_csv(out / "contrasts_findings.csv", index=False)
    if not CT.empty:
        CT["dRMSE [95% CI]"] = [fmt_ci(r) for r in CT.to_dict("records")]
    base = ["RMSE", "single_RMSE_mean", "single_RMSE_sd", "NASA", "cal95_coverage", "cal95_width", "CRPS", "n_seeds"]
    md = ["# Robustness of the ablation findings\n",
          "Five-seed ensembles on all official test engines; Delta RMSE with paired engine-level bootstrap 95% CI "
          "(exploratory, not adjusted for multiple comparisons).\n",
          "\n## E-H: main variants after their own equal-budget search\n",
          md_table(EH, ["Subset", "Variant", "search_val_RMSE", "fixed_HP_RMSE"] + base +
                   ["n_parameters", "dRMSE_vs_full [95% CI]", "full_better_seeds"] + [f"cfg_{k}" for k in core.CONFIG_KEYS]),
          "\n## E-K: number of K-means clusters (full model's configuration)\n",
          md_table(EK, ["Subset", "K", "Embedding", "silhouette"] + base + ["dRMSE_vs_K6 [95% CI]", "dRMSE_vs_global [95% CI]"]),
          "\n## E-F: interaction features\n",
          md_table(EF, ["Subset", "Cell", "Features", "Interaction sensors"] + base + ["dRMSE_vs_fixed [95% CI]"]),
          "\n## Findings re-tested (Delta = A - B)\n",
          md_table(CT, ["Subset", "Finding", "Setting", "dRMSE [95% CI]", "resolved", "seeds_other_better"]),
          "\n## Silhouette of K-means on the training operating settings\n",
          md_table(sil_df.pivot(index="K", columns="Subset", values="silhouette").reset_index(), ["K"] + list(core.SUBSETS), 3)]
    (out / "ROBUSTNESS_RESULTS.md").write_text("".join(md), encoding="utf-8")
    print(f"Wrote {out}/ROBUSTNESS_RESULTS.md and CSV tables "
          f"({len(EH)} E-H rows, {len(EK)} E-K rows, {len(EF)} E-F rows, {len(CT)} contrasts)")


if __name__ == "__main__":
    main()
