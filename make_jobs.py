#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Write the ordered job list of the robustness experiments.

Each line: JOB_ID|PREREQUISITE_JOB_ID or -|COMMAND
scripts/run_robustness.sh runs the jobs in order; every prerequisite comes before the jobs that need it.

Experiments (FD002 and FD004, RUL cap 125, all official test engines, seeds 1337-1341):
  E-H  equal-budget hyperparameter search for each main ablation variant (the same 31 candidates,
       folds and cut points as the full model's search), then five seeds of the selected configuration.
  E-K  number of K-means clusters K in {3, 4, 9, 12}, with and without the regime embedding,
       regime-wise normalisation, the full model's selected configuration (K = 6 and global exist).
  E-F  interaction features "none" and "datadriven" for the four regime-conditioning cells
       (normalisation regime/global x embedding yes/no), each at its own validation-selected
       configuration (full model: existing search; other cells: E-H search).

Usage:  python make_jobs.py               -> robustness_jobs.txt (outputs under rerun/)
        python make_jobs.py --smoke       -> smoke_jobs.txt (tiny CPU check, outputs under smoke/)
"""
from __future__ import annotations

import argparse
from pathlib import Path

SUBSETS = ["FD004", "FD002"]          # FD004 first: its jobs are the longest
# tag: (variant, normalisation)
EH = {
    "no_regime": ("full_no_regime", "regime"),
    "no_gate": ("full_no_attention", "regime"),
    "no_conv": ("full_no_convolution", "regime"),
    "global_emb": ("full", "global"),
    "global_noemb": ("full_no_regime", "global"),
}
K_GRID = [3, 4, 9, 12]
FEATURE_MODES = ["none", "datadriven"]
# E-F cells: tag -> (variant, normalisation, config tag or None for the full model's search)
EF_CELLS = {
    "regime_emb": ("full", "regime", None),
    "regime_noemb": ("full_no_regime", "regime", "no_regime"),
    "global_emb": ("full", "global", "global_emb"),
    "global_noemb": ("full_no_regime", "global", "global_noemb"),
}


def build(smoke: bool):
    root = "smoke/" if smoke else "rerun/"
    search_extra = " --n-random 1 --limit-train-windows 256 --max-epochs 1" if smoke else ""
    run_extra = " --seeds 1337 --mc-passes 50 --limit-train-windows 256 --max-epochs 1 --verbose 0" if smoke else ""
    full_cfg = "search_results"
    jobs = []
    # 1. E-H searches (longest; start first)
    for s in SUBSETS:
        for tag, (variant, norm) in EH.items():
            jobs.append((f"EHsearch_{tag}_{s}", "-",
                         f"python -u search_variants.py --subsets {s} --variant {variant} --norm {norm} "
                         f"--output {root}search_variants/{tag}{search_extra}"))
    # 2. Jobs without prerequisites: E-K and the E-F cell of the full model
    for s in SUBSETS:
        for K in K_GRID:
            jobs.append((f"EK_K{K}_{s}", "-",
                         f"python -u train.py --subsets {s} --variants full full_no_regime --n-regimes {K} "
                         f"--config-source {full_cfg} --output {root}results/robustness/EK_K{K}{run_extra}"))
        for fm in FEATURE_MODES:
            variant, norm, _ = EF_CELLS["regime_emb"]
            jobs.append((f"EF_{fm}_regime_emb_{s}", "-",
                         f"python -u train.py --subsets {s} --variants {variant} --norm {norm} --features {fm} "
                         f"--config-source {full_cfg} --output {root}results/robustness/EF_{fm}_regime_emb{run_extra}"))
    # 3. E-H final runs (need their search)
    for s in SUBSETS:
        for tag, (variant, norm) in EH.items():
            jobs.append((f"EHfinal_{tag}_{s}", f"EHsearch_{tag}_{s}",
                         f"python -u train.py --subsets {s} --variants {variant} --norm {norm} "
                         f"--config-source {root}search_variants/{tag} --output {root}results/robustness/EH_{tag}{run_extra}"))
    # 4. E-F cells that use an E-H configuration
    for s in SUBSETS:
        for fm in FEATURE_MODES:
            for cell, (variant, norm, cfg_tag) in EF_CELLS.items():
                if cfg_tag is None:
                    continue
                jobs.append((f"EF_{fm}_{cell}_{s}", f"EHsearch_{cfg_tag}_{s}",
                             f"python -u train.py --subsets {s} --variants {variant} --norm {norm} --features {fm} "
                             f"--config-source {root}search_variants/{cfg_tag} --output {root}results/robustness/EF_{fm}_{cell}{run_extra}"))
    ids = [j[0] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    assert all(p == "-" or p in ids for _, p, _ in jobs), "unknown prerequisite"
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    jobs = build(args.smoke)
    out = Path(__file__).with_name("smoke_jobs.txt" if args.smoke else "robustness_jobs.txt")
    out.write_text("".join(f"{i}|{p}|{c}\n" for i, p, c in jobs), encoding="utf-8", newline="\n")
    print(f"{len(jobs)} jobs -> {out.name}")


if __name__ == "__main__":
    main()
