#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Equal-budget hyperparameter search for ONE ablation variant.

Identical to the full-model search of the paper (search_hparams.py) except for the trained variant:
  * the same 31 candidates (candidate 0 + 30 seeded random draws), the same 3 engine-disjoint folds,
    the same validation cut points, the same seed and early-stopping rule;
  * --variant / --norm choose the architecture (core.FLAGS) and the input normalisation.
Before training, the candidate list and the folds are checked against the full-model search
(--reference, default search_results); any mismatch aborts. The full model itself is not
re-searched: its existing search IS the equal-budget search.

Original description:

For every subset:
  * 3-fold GroupKFold over the official TRAINING engines (engine-disjoint folds).
  * Per fold, K-means / sensor filter / scalers are fitted on that fold's training engines.
  * Each candidate (full Transformer+, seed 1337, RUL cap 125) is trained on the fold's training
    engines with early stopping on the fold's validation windows, then scored on test-like
    validation inputs: every validation engine cut at N_CUTS random points (same cuts for every
    candidate), one last-window prediction per cut, left-padded when the history is short.
  * Score = mean over folds of that RMSE. The lowest score is selected.
  * Candidate 0 is the configuration chosen by the original search, for reference.

Resumable: finished (trial, fold) results are kept and skipped on restart. A time budget
(--max-hours, counted over all recorded folds, also across restarts) stops new trials.

Outputs: search_results/<subset>/trial_XXX/{config.json, fold_k.json}, trials.csv, selected.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import tp_core as core

SEARCH_SPACE = {
    "window": [30, 40, 50, 60, 80, 100],
    "d_model": [32, 48, 64, 96],
    "heads": [2, 4, 8],
    "blocks": [2, 3, 4, 5],
    "ff_mult": [2, 4],
    "dropout": [0.1, 0.2, 0.3],
    "lr": [0.0005, 0.001],
    "batch_size": [64, 128],
}
SEARCH_SEED = 1337
N_FOLDS = 3


def config_hash(cfg):
    return hashlib.sha256(json.dumps({k: cfg[k] for k in core.CONFIG_KEYS}, sort_keys=True).encode()).hexdigest()[:12]


def candidate_list(subset, n_random, original):
    """Candidate 0 = original configuration; then n_random distinct random configurations."""
    rng = np.random.default_rng(SEARCH_SEED + core.SUBSETS.index(subset))
    cands = [dict({k: original[k] for k in core.CONFIG_KEYS}, source="original_search")]
    seen = {config_hash(cands[0])}
    tries = 0
    while len(cands) < n_random + 1 and tries < 10000:
        tries += 1
        c = {k: (v[int(rng.integers(len(v)))]) for k, v in SEARCH_SPACE.items()}
        c = {k: (float(v) if k in ("dropout", "lr") else int(v)) for k, v in c.items()}
        if c["d_model"] // c["heads"] < 8:         # keep at least 8 dimensions per attention head
            continue
        h = config_hash(c)
        if h in seen:
            continue
        seen.add(h)
        cands.append(dict(c, source="random"))
    return cands


def verify_against_reference(ref_sub, cands, folds):
    """Abort unless candidates and folds equal those of the full-model search (equal budget)."""
    setup = core.jread(ref_sub / "search_setup.json")
    if len(cands) != int(setup["n_candidates"]):
        sys.exit(f"Candidate count {len(cands)} != reference {setup['n_candidates']}")
    for t, cand in enumerate(cands):
        ref = core.jread(ref_sub / f"trial_{t:03d}" / "config.json")
        if config_hash(cand) != config_hash(ref):
            sys.exit(f"Candidate {t} differs from the reference search: {cand} vs {ref}")
    for f, rf in zip(folds, setup["folds"]):
        if sorted(f["fit_ids"]) != rf["fit_ids"] or sorted(f["val_ids"]) != rf["val_ids"]:
            sys.exit(f"Fold {f['k']} engines differ from the reference search")
    print(f"[verify] {len(cands)} candidates and {len(folds)} folds identical to {ref_sub}", flush=True)


def fold_ids(tr, ref_setup=None):
    """Engine ids per fold. With a reference search_setup.json the reference folds are used verbatim,
    so that the folds do not depend on the scikit-learn version (GroupKFold's assignment changed)."""
    if ref_setup is not None:
        return [({int(u) for u in f["fit_ids"]}, {int(u) for u in f["val_ids"]}) for f in ref_setup["folds"]]
    units = tr.unit.to_numpy()
    return [({int(u) for u in np.unique(units[a])}, {int(u) for u in np.unique(units[b])})
            for a, b in GroupKFold(n_splits=N_FOLDS).split(tr, groups=units)]


def prepare_folds(tr, te, subset, norm="regime", ref_setup=None):
    """Per fold: fitted/scaled training frame, features and engine id sets."""
    folds = []
    for k, (fit_ids, val_ids) in enumerate(fold_ids(tr, ref_setup)):
        assert not fit_ids & val_ids and fit_ids | val_ids == {int(u) for u in tr.unit.unique()}
        trf, _, features, meta = core.fit_transform_inputs(tr, te, fit_ids, norm=norm)
        folds.append(dict(k=k, frame=trf, features=features, fit_ids=fit_ids, val_ids=val_ids, meta=meta))
        print(f"[{subset}] fold {k}: fit engines={len(fit_ids)} val engines={len(val_ids)} "
              f"features={len(features)}", flush=True)
    return folds


def recorded_seconds(sub_root):
    total = 0.0
    for p in sub_root.glob("trial_*/fold_*.json"):
        try:
            total += float(core.jread(p).get("seconds", 0.0))
        except Exception:
            pass
    return total


def summarise(sub_root, subset, max_epochs, patience, variant="full", norm="regime"):
    rows = []
    for tdir in sorted(sub_root.glob("trial_*")):
        if not (tdir / "config.json").is_file():
            continue
        cfg = core.jread(tdir / "config.json")
        folds = [core.jread(p) for p in sorted(tdir.glob("fold_*.json"))]
        ok = [f for f in folds if f.get("status") == "ok"]
        row = {"trial": tdir.name, "source": cfg.get("source", ""), **{k: cfg[k] for k in core.CONFIG_KEYS},
               "n_folds_ok": len(ok), "n_folds_failed": sum(f.get("status") == "failed" for f in folds),
               "cut_rmse_mean": float(np.mean([f["cut_rmse"] for f in ok])) if ok else np.nan,
               "cut_rmse_sd": float(np.std([f["cut_rmse"] for f in ok], ddof=1)) if len(ok) > 1 else np.nan,
               "cut_mae_mean": float(np.mean([f["cut_mae"] for f in ok])) if ok else np.nan,
               "best_epoch_mean": float(np.mean([f["best_epoch"] for f in ok])) if ok else np.nan,
               "minutes_total": sum(float(f.get("seconds", 0)) for f in folds) / 60.0,
               "n_parameters": ok[0]["n_parameters"] if ok else np.nan}
        rows.append(row)
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values(["cut_rmse_mean", "trial"], na_position="last")
    df.to_csv(sub_root / "trials.csv", index=False)
    complete = df[df.n_folds_ok == N_FOLDS]
    if complete.empty:
        return None
    best = complete.iloc[0]
    original = df[df.source == "original_search"]
    cfg = {k: (float(best[k]) if k in ("dropout", "lr") else int(best[k])) for k in core.CONFIG_KEYS}
    cfg.update(max_epochs=int(max_epochs), patience=int(patience),
               n_regimes=core.N_REGIMES, regime_emb_dim=core.REGIME_EMB_DIM)
    selected = {"subset": subset, "variant": variant, "normalisation": norm,
                "config": cfg, "trial": best.trial, "source": best.source,
                "cut_rmse_mean": float(best.cut_rmse_mean), "cut_rmse_sd": float(best.cut_rmse_sd),
                "n_trials_complete": int(len(complete)), "n_trials_started": int(len(df)),
                "search_hours": float(df.minutes_total.sum() / 60.0),
                "original_config_cut_rmse": (float(original.cut_rmse_mean.iloc[0])
                                             if not original.empty and np.isfinite(original.cut_rmse_mean.iloc[0]) else None),
                "criterion": f"lowest mean RMSE over {N_FOLDS} engine-disjoint folds on test-like cut validation "
                             f"inputs ({core.N_CUTS} random cuts per validation engine, min {core.MIN_CUT} cycles); "
                             "official test data never used",
                "search_space": SEARCH_SPACE, "cap": core.MAIN_CAP, "seed": SEARCH_SEED}
    core.jwrite(sub_root / "selected.json", selected)
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", nargs="+", choices=core.SUBSETS, required=True)
    ap.add_argument("--output", default=None, help="new folder, e.g. rerun/search_variants/no_regime (required except --self-test)")
    ap.add_argument("--variant", choices=tuple(core.FLAGS) + tuple(core.ALIASES), default=None)
    ap.add_argument("--norm", choices=("regime", "global"), default="regime")
    ap.add_argument("--reference", default="search_results",
                    help="full-model search whose candidates and folds must be reproduced exactly")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--original-config", default=str(Path(__file__).resolve().parent / "configs" / "original_search_configs.json"))
    ap.add_argument("--n-random", type=int, default=30, help="random candidates in addition to the original one")
    ap.add_argument("--max-hours", type=float, default=None, help="stop starting new trials after this much recorded time")
    ap.add_argument("--max-epochs", type=int, default=core.MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=core.PATIENCE)
    ap.add_argument("--limit-train-windows", type=int, default=None, help="smoke tests only")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--collect", action="store_true", help="only rebuild trials.csv / selected.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        core.self_test()
        c = candidate_list("FD002", 30, core.jread(args.original_config)["FD002"])
        assert len(c) == 31 and len({config_hash(x) for x in c}) == 31
        assert all(x["d_model"] // x["heads"] >= 8 for x in c[1:])
        data_dir = core.data_dir_of(args.data_dir)
        originals = core.jread(args.original_config)
        for s in args.subsets:                  # candidates and folds identical to the paper's search
            ref_sub = Path(args.reference).resolve() / s
            tr_raw, te_raw, rul = core.read_subset(data_dir, s)
            tr, te = core.add_rul(tr_raw, te_raw, rul, core.MAIN_CAP)
            ref_setup = core.jread(ref_sub / "search_setup.json")
            folds = prepare_folds(tr, te, s, "regime", ref_setup)
            verify_against_reference(ref_sub, candidate_list(s, args.n_random, originals[s]), folds)
            for f, rf in zip(folds, ref_setup["folds"]):
                assert f["features"] == rf["features"], f"{s} fold {f['k']}: features differ from the reference"
                if f["meta"]["fit_regime_counts"] != rf["fit_regime_counts"]:
                    print(f"[{s}] NOTE fold {f['k']}: K-means cluster sizes differ from the reference "
                          f"(different scikit-learn version?)", flush=True)
        print("SEARCH SELF-TEST PASSED")
        return
    if args.output is None or args.variant is None:
        ap.error("--output and --variant are required")
    variant = core.ALIASES.get(args.variant, args.variant)
    if variant == "full" and args.norm == "regime":
        sys.exit("The full model with regime-wise normalisation was already searched (search_results); "
                 "its search is reused unchanged.")
    flags = core.FLAGS[variant]
    root = Path(args.output).resolve()
    data_dir = core.data_dir_of(args.data_dir)
    originals = core.jread(args.original_config)
    ref_root = Path(args.reference).resolve()
    if args.collect:
        for s in args.subsets:
            sel = summarise(root / s, s, args.max_epochs, args.patience, variant, args.norm)
            print(s, "selected:", None if sel is None else (sel["trial"], round(sel["cut_rmse_mean"], 3), sel["config"]))
        return
    tf = core.setup_tf(args.threads)
    print("TF", tf.__version__, "devices", tf.config.list_physical_devices(), flush=True)
    for subset in args.subsets:
        sub_root = root / subset
        sub_root.mkdir(parents=True, exist_ok=True)
        tr_raw, te_raw, rul = core.read_subset(data_dir, subset)
        tr, te = core.add_rul(tr_raw, te_raw, rul, core.MAIN_CAP)
        ref_setup = core.jread(ref_root / subset / "search_setup.json")
        folds = prepare_folds(tr, te, subset, args.norm, ref_setup)
        cands = candidate_list(subset, args.n_random, originals[subset])
        if args.limit_train_windows is None:      # smoke tests may use fewer candidates
            verify_against_reference(ref_root / subset, cands, folds)
        core.jwrite(sub_root / "search_setup.json", {
            "subset": subset, "variant": variant, "normalisation": args.norm, "reference": f"{args.reference}/{subset}",
            "cap": core.MAIN_CAP, "n_folds": N_FOLDS, "n_cuts": core.N_CUTS,
            "min_cut": core.MIN_CUT, "max_epochs": args.max_epochs, "patience": args.patience,
            "search_space": SEARCH_SPACE, "seed": SEARCH_SEED, "n_candidates": len(cands),
            "limit_train_windows": args.limit_train_windows,
            "folds": [{"k": f["k"], "fit_ids": sorted(f["fit_ids"]), "val_ids": sorted(f["val_ids"]),
                       "features": f["features"], "fit_regime_counts": f["meta"]["fit_regime_counts"]} for f in folds]})
        for t, cand in enumerate(cands):
            tdir = sub_root / f"trial_{t:03d}"
            done_folds = [p for p in tdir.glob("fold_*.json") if core.jread(p).get("status") == "ok"]
            if len(done_folds) == N_FOLDS:
                continue
            spent_h = recorded_seconds(sub_root) / 3600.0
            if args.max_hours is not None and spent_h >= args.max_hours:
                print(f"[{subset}] time budget reached ({spent_h:.2f} h >= {args.max_hours} h); "
                      f"stopping before trial {t}", flush=True)
                break
            core.jwrite(tdir / "config.json", dict(cand, config_hash=config_hash(cand)))
            for fold in folds:
                fpath = tdir / f"fold_{fold['k']}.json"
                if fpath.is_file() and core.jread(fpath).get("status") == "ok":
                    continue
                t0 = time.perf_counter()
                try:
                    W = int(cand["window"])
                    fit = core.sliding(fold["frame"], fold["features"], W, fold["fit_ids"])[:3]
                    val = core.sliding(fold["frame"], fold["features"], W, fold["val_ids"])[:3]
                    if args.limit_train_windows:
                        fit = core.subsample(fit, args.limit_train_windows)
                        val = core.subsample(val, max(64, args.limit_train_windows // 4))
                    cut = core.cut_windows(fold["frame"], fold["features"], W, fold["val_ids"],
                                           seed=2026 + 100 * fold["k"])
                    model, hist, _, best_epoch = core.train_early_stopping(
                        tf, cand, flags, core.DEFAULT_SEEDS[0], fit, val,
                        max_epochs=args.max_epochs, patience=args.patience, verbose=args.verbose)
                    pred = np.clip(core.predict_passes(tf, model, cut["X"], cut["R"], flags[0], 1, training=False)[0],
                                   0, core.MAIN_CAP)
                    res = {"status": "ok", "cut_rmse": core.rmse(cut["y"], pred),
                           "cut_mae": float(np.mean(np.abs(pred - cut["y"]))), "n_cut_inputs": int(len(cut["y"])),
                           "cut_padded_share": float(np.mean(cut["pad"] > 0)),
                           "best_epoch": best_epoch, "epochs_ran": len(hist["loss"]),
                           "best_val_mse": float(np.min(hist["val_loss"])), "n_parameters": int(model.count_params()),
                           "n_fit_windows": int(len(fit[2])), "seconds": time.perf_counter() - t0}
                    print(f"[{subset}] trial {t:03d} fold {fold['k']}: cut RMSE={res['cut_rmse']:.3f} "
                          f"best_epoch={best_epoch} {res['seconds'] / 60:.1f} min | {cand}", flush=True)
                except Exception:
                    res = {"status": "failed", "error": traceback.format_exc(), "seconds": time.perf_counter() - t0}
                    print(f"[{subset}] trial {t:03d} fold {fold['k']} FAILED:\n{res['error']}", flush=True)
                core.jwrite(fpath, res)
                tf.keras.backend.clear_session()
            summarise(sub_root, subset, args.max_epochs, args.patience, variant, args.norm)
        sel = summarise(sub_root, subset, args.max_epochs, args.patience, variant, args.norm)
        if sel is None:
            print(f"[{subset}] NO COMPLETE TRIAL — nothing selected", flush=True)
            sys.exit(1)
        print(f"[{subset}] SELECTED {sel['trial']} cut RMSE={sel['cut_rmse_mean']:.3f} "
              f"(original config: {sel['original_config_cut_rmse']}) "
              f"from {sel['n_trials_complete']} complete trials, {sel['search_hours']:.2f} h: {sel['config']}", flush=True)
    print("SEARCH COMPLETE", flush=True)


if __name__ == "__main__":
    main()
