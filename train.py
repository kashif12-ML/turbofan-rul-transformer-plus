#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train and evaluate the final Transformer+ models (main results, ablations, robustness experiments).

Main options (defaults = the protocol of the paper's main results):
  --variants V ...     architecture variants (see tp_core.FLAGS); default: all six
  --norm MODE          regime (one scaler per K-means cluster, the method) | global (ablation)
  --cap H              RUL cap in cycles; paper: 125
  --n-regimes K        number of K-means clusters (also the embedding vocabulary size); paper: 6
  --features MODE      interaction terms: fixed (paper) | none | datadriven (see tp_core)
  --config-source DIR  search folder with <subset>/selected.json (e.g. a variant-specific search)

Per (subset, variant, seed):
  Phase A  train on 80% of the training engines (first split of 5-fold GroupKFold),
           early stopping on the other 20% (best weights restored); record the best epoch
           and the learning rate used at every epoch. Predict the test-like cut validation
           inputs of the 20% engines with 100 MC-dropout passes (used for calibration).
  Phase B  refit K-means / sensor filter / scalers on ALL training engines, re-initialise the
           model with the same seed, train on all training windows for the phase-A best epoch
           count with the phase-A learning-rate trajectory. Predict every official test engine
           with 100 MC-dropout passes and once deterministically.

Saved per run: model.weights.h5 (phase B), mc_samples.npz (test + validation samples),
test_predictions.csv, training_history_phaseA.csv, result.json.
Hyperparameters come from <config-source>/<subset>/selected.json (or a JSON file).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import tp_core as core

PROTOCOL_VERSION = "v2-search-phaseA-phaseB-2026-10-18"


def load_config(source, subset, n_regimes=core.N_REGIMES):
    src = Path(source)
    if src.is_dir():
        sel = src / subset / "selected.json"
        if not sel.is_file():
            raise FileNotFoundError(f"{sel} not found: run search_hparams.py for {subset} first")
        cfg = dict(core.jread(sel)["config"])
    else:
        cfg = dict(core.jread(src)[subset])
    for k in core.CONFIG_KEYS + ("max_epochs", "patience"):
        if k not in cfg:
            raise ValueError(f"{subset}: config is missing '{k}'")
    cfg["n_regimes"], cfg["regime_emb_dim"] = int(n_regimes), core.REGIME_EMB_DIM
    return cfg


def reference_split(split_dir, subset):
    """Phase-A engine split of the paper's runs, used verbatim so that
    the split does not depend on the scikit-learn version (GroupKFold's assignment changed between versions)."""
    path = Path(split_dir) / f"{subset}.json"
    if not path.is_file():
        return None
    ref = core.jread(path)
    return {int(u) for u in ref["fit_engine_ids"]}, {int(u) for u in ref["validation_engine_ids"]}


def prepare_subset(data_dir, subset, cfg, cap, limit, norm="regime", features_mode="fixed", split_dir=Path(__file__).resolve().parent / "splits"):
    tr_raw, te_raw, rul = core.read_subset(data_dir, subset)
    tr, te = core.add_rul(tr_raw, te_raw, rul, cap)
    W = int(cfg["window"])
    units = tr.unit.to_numpy()
    ref = reference_split(split_dir, subset)
    if ref is not None:
        fit_ids, val_ids = ref
    else:
        print(f"[{subset}] WARNING: no reference split in {split_dir}; using GroupKFold of this scikit-learn version",
              flush=True)
        i_fit, i_val = next(GroupKFold(n_splits=5).split(tr, groups=units))
        fit_ids = {int(u) for u in np.unique(units[i_fit])}
        val_ids = {int(u) for u in np.unique(units[i_val])}
    all_ids = fit_ids | val_ids
    assert not fit_ids & val_ids and all_ids == {int(u) for u in np.unique(units)}
    # Phase A preprocessing: fitted on the 80% fitting engines only.
    K = int(cfg["n_regimes"])
    trA, _, featA, metaA = core.fit_transform_inputs(tr, te, fit_ids, n_regimes=K, norm=norm, features_mode=features_mode)
    fitA = core.sliding(trA, featA, W, fit_ids)
    valA = core.sliding(trA, featA, W, val_ids)
    cutA = core.cut_windows(trA, featA, W, val_ids, seed=7001)
    # Phase B preprocessing: refitted on ALL training engines; the test set is transformed with it.
    trB, teB, featB, metaB = core.fit_transform_inputs(tr, te, all_ids, n_regimes=K, norm=norm, features_mode=features_mode)
    allB = core.sliding(trB, featB, W, all_ids)
    test = core.terminal_windows(teB, featB, W, subset)
    arrays = dict(fitA=fitA[:3], valA=valA[:3], cutA=cutA, allB=allB[:3], test=test, featA=featA, featB=featB)
    if limit:
        arrays["fitA"] = core.subsample(arrays["fitA"], limit)
        arrays["valA"] = core.subsample(arrays["valA"], max(64, limit // 4))
        arrays["allB"] = core.subsample(arrays["allB"], limit)
    info = {"fit_engine_ids": sorted(fit_ids), "validation_engine_ids": sorted(val_ids),
            "phaseA_preprocessing": metaA, "phaseB_preprocessing": metaB,
            "short_engines_skipped": {"fitA": fitA[3], "valA": valA[3], "allB": allB[3]},
            "n_windows": {"fitA": int(len(arrays["fitA"][2])), "valA": int(len(arrays["valA"][2])),
                          "allB": int(len(arrays["allB"][2])), "cut_validation": int(len(cutA["y"]))},
            "n_test_engines": int(len(test["y"])), "n_test_engines_padded": int((test["pad"] > 0).sum()),
            "n_cut_validation_padded": int((cutA["pad"] > 0).sum())}
    return arrays, info, teB, featB


def signature(cfg, subset, cap, passes, featA, featB, limit, norm="regime", features_mode="fixed"):
    d = {"protocol": PROTOCOL_VERSION, "subset": subset, "config": cfg, "cap": cap, "passes": passes,
         "featA": featA, "featB": featB, "limit": limit, "cuts": [core.N_CUTS, core.MIN_CUT, 7001]}
    if norm != "regime":          # only added for the ablation, so existing runs keep their signature
        d["norm"] = norm
    if features_mode != "fixed":
        d["features_mode"] = features_mode
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def train_one(tf, args, root, subset, cfg, arrays, seed, variant, sig):
    dest = root / subset / f"seed_{seed}" / variant
    done = dest / "result.json"
    if done.exists() and not args.overwrite:
        old = core.jread(done)
        if old.get("protocol_sha256") != sig:
            raise ValueError(f"Protocol changed for {done}. Use a new --output folder or --overwrite")
        for needed in ("mc_samples.npz", "model.weights.h5", "test_predictions.csv"):
            if not (dest / needed).is_file():
                raise ValueError(f"Missing {dest / needed}; use --overwrite")
        print(f"[REUSE] {subset} cap={args.cap} {variant} seed={seed}", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    flags = core.FLAGS[variant]
    use_regime = flags[0]
    t0 = time.perf_counter()
    # ---------------- phase A
    modelA, histA, lrs, best_epoch = core.train_early_stopping(
        tf, cfg, flags, seed, arrays["fitA"], arrays["valA"],
        max_epochs=cfg["max_epochs"], patience=cfg["patience"], verbose=args.verbose)
    cut = arrays["cutA"]
    val_samples = core.predict_passes(tf, modelA, cut["X"], cut["R"], use_regime, args.mc_passes, training=True)
    val_det = core.predict_passes(tf, modelA, cut["X"], cut["R"], use_regime, 1, training=False)[0]
    tA = time.perf_counter() - t0
    pd.DataFrame({"epoch": np.arange(1, len(histA["loss"]) + 1), "train_mse": histA["loss"],
                  "val_mse": histA["val_loss"], "learning_rate": lrs[:len(histA["loss"])]}
                 ).to_csv(dest / "training_history_phaseA.csv", index=False)
    # ---------------- phase B
    t1 = time.perf_counter()
    modelB, histB = core.train_fixed_epochs(tf, cfg, flags, seed, arrays["allB"], best_epoch, lrs, verbose=args.verbose)
    tB = time.perf_counter() - t1
    modelB.save_weights(dest / "model.weights.h5")
    test = arrays["test"]
    samples = core.predict_passes(tf, modelB, test["X"], test["R"], use_regime, args.mc_passes, training=True)
    det = core.predict_passes(tf, modelB, test["X"], test["R"], use_regime, 1, training=False)[0]
    np.savez_compressed(dest / "mc_samples.npz", samples=samples, det=det, y=test["y"], unit=test["unit"],
                        val_samples=val_samples, val_det=val_det, val_y=cut["y"], val_unit=cut["unit"])
    mc = np.clip(samples[:core.MAIN_PASSES], 0.0, args.cap)
    point = mc.mean(axis=0)
    scores = core.metric(test["y"], point)
    val_point = np.clip(val_samples[:core.MAIN_PASSES], 0.0, args.cap).mean(axis=0)
    pd.DataFrame({"unit": test["unit"], "trajectory_length": test["length"], "left_padded_cycles": test["pad"],
                  "y_true": test["y"], "y_pred": point, "mc_std": mc.std(axis=0),
                  "y_pred_deterministic": np.clip(det, 0.0, args.cap), "error": point - test["y"]}
                 ).to_csv(dest / "test_predictions.csv", index=False)
    result = {"subset": subset, "variant": variant, "name": core.DISPLAY[variant], "seed": seed,
              "protocol": PROTOCOL_VERSION, "protocol_sha256": sig, "config": cfg, "components": list(flags),
              "cap": args.cap, "normalisation": args.norm, "features_mode": args.features,
              "n_regimes": int(cfg["n_regimes"]), "MC_passes_stored": args.mc_passes, "MC_passes_reported": core.MAIN_PASSES,
              "phaseA_epochs_ran": len(histA["loss"]), "best_val_epoch": best_epoch,
              "best_val_mse": float(np.min(histA["val_loss"])), "phaseB_epochs": best_epoch,
              "phaseB_final_train_mse": float(histB["loss"][-1]),
              "cut_validation_RMSE": core.rmse(cut["y"], val_point),
              "phaseA_seconds": round(tA, 2), "phaseB_seconds": round(tB, 2),
              "n_parameters": int(modelB.count_params()), "n_test_engines_padded": int((test["pad"] > 0).sum()),
              "time_utc": datetime.now(timezone.utc).isoformat(), **scores}
    core.jwrite(done, result)
    print(f"[DONE] {subset} cap={args.cap} {variant} seed={seed}: test RMSE={scores['RMSE']:.3f} "
          f"MAE={scores['MAE']:.3f} R2={scores['R2']:.3f} NASA={scores['NASA_Score']:.1f} | "
          f"cut-val RMSE={result['cut_validation_RMSE']:.3f} best_epoch={best_epoch} "
          f"A={tA / 60:.1f}min B={tB / 60:.1f}min", flush=True)
    tf.keras.backend.clear_session()


def export_subset(root, subset):
    rows = []
    for p in sorted((root / subset).glob("seed_*/*/result.json")):
        r = core.jread(p)
        rows.append({k: v for k, v in r.items() if not isinstance(v, (list, dict))})
    if rows:
        pd.DataFrame(rows).sort_values(["variant", "seed"]).to_csv(root / subset / "runs.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", nargs="+", choices=core.SUBSETS, required=True)
    ap.add_argument("--config-source", default="search_results",
                    help="search_results folder (uses <subset>/selected.json) or a JSON file keyed by subset")
    ap.add_argument("--output", required=True, help="new folder per experiment, e.g. rerun/results/cap125")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=core.DEFAULT_SEEDS)
    ap.add_argument("--variants", nargs="+", choices=tuple(core.FLAGS) + tuple(core.ALIASES), default=list(core.FLAGS))
    ap.add_argument("--cap", type=int, default=core.MAIN_CAP)
    ap.add_argument("--mc-passes", type=int, default=core.STORED_PASSES)
    ap.add_argument("--max-epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--limit-train-windows", type=int, default=None, help="smoke tests only")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--verbose", type=int, choices=(0, 1, 2), default=2)
    ap.add_argument("--norm", choices=("regime", "global"), default="regime",
                    help="input normalisation: per K-means cluster (method) or one global scaler (ablation)")
    ap.add_argument("--n-regimes", type=int, default=core.N_REGIMES,
                    help="number of K-means clusters K (paper: 6); also the embedding vocabulary size")
    ap.add_argument("--features", choices=core.FEATURE_MODES, default="fixed",
                    help="interaction terms: fixed (paper), none, or datadriven (training engines only)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.n_regimes < 1:
        ap.error("--n-regimes must be >= 1")
    if args.mc_passes < core.MAIN_PASSES:
        ap.error(f"--mc-passes must be >= {core.MAIN_PASSES}")
    if len(set(args.seeds)) != len(args.seeds):
        ap.error("Repeated seeds")
    root = Path(args.output).resolve()
    data_dir = core.data_dir_of(args.data_dir)
    wanted = list(dict.fromkeys(core.ALIASES.get(v, v) for v in args.variants))
    configs = {}
    for s in args.subsets:
        configs[s] = load_config(args.config_source, s, args.n_regimes)
        if args.max_epochs:
            configs[s]["max_epochs"] = args.max_epochs
        core.read_subset(data_dir, s)
    print(f"Output: {root}\nNormalisation: {args.norm}\nK (n_regimes): {args.n_regimes}\nFeatures: {args.features}\n"
          f"Config source: {args.config_source}\nCap: {args.cap}\nSubsets: {args.subsets}\nSeeds: {args.seeds}\n"
          f"Variants: {wanted}", flush=True)
    for s in args.subsets:
        print(s, configs[s], flush=True)
    if args.dry_run:
        print(f"DRY RUN: {len(args.subsets) * len(args.seeds) * len(wanted)} model fits (minus completed runs)")
        return
    tf = core.setup_tf(args.threads)
    print("TF", tf.__version__, "devices", tf.config.list_physical_devices(), flush=True)
    errors = []
    for subset in args.subsets:
        cfg = configs[subset]
        arrays, info, teB, featB = prepare_subset(data_dir, subset, cfg, args.cap, args.limit_train_windows,
                                                  args.norm, args.features)
        sig = signature(cfg, subset, args.cap, args.mc_passes, arrays["featA"], featB, args.limit_train_windows,
                        args.norm, args.features)
        sub = root / subset
        sub.mkdir(parents=True, exist_ok=True)
        core.jwrite(sub / "protocol.json", {"protocol": PROTOCOL_VERSION, "sha256": sig, "cap": args.cap,
                                            "config": cfg, "config_source": str(args.config_source),
                                            "features": featB, "features_phaseA": arrays["featA"],
                                            "MC_passes_stored": args.mc_passes, "MC_passes_reported": core.MAIN_PASSES,
                                            "cut_validation": {"n_cuts": core.N_CUTS, "min_cut": core.MIN_CUT, "seed": 7001},
                                            "limit_train_windows": args.limit_train_windows, "normalisation": args.norm,
                                            "n_regimes": args.n_regimes, "features_mode": args.features, **info})
        np.savez_compressed(sub / "prepared_test.npz", **arrays["test"])
        np.savez_compressed(sub / "prepared_cut_validation.npz", **arrays["cutA"])
        teB[["unit", "cycle", "RUL", "regime"] + featB].to_csv(sub / "test_scaled.csv.gz", index=False)
        print(f"[{subset}] {info['n_windows']} test engines={info['n_test_engines']} "
              f"padded={info['n_test_engines_padded']} cfg={cfg}", flush=True)
        for variant in wanted:                # all seeds of "full" first, then the ablation variants
            for seed in args.seeds:
                try:
                    train_one(tf, args, root, subset, cfg, arrays, seed, variant, sig)
                    export_subset(root, subset)
                except KeyboardInterrupt:
                    print("Interrupted. Finished runs are kept and reused on restart.")
                    raise
                except Exception:
                    msg = traceback.format_exc()
                    errors.append(f"{subset} {variant} seed={seed}")
                    path = root / subset / f"seed_{seed}" / variant / "failure.txt"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(msg, encoding="utf-8")
                    print("[FAILED]", subset, variant, seed, "\n", msg, flush=True)
        tf.keras.backend.clear_session()
    if errors:
        print(f"{len(errors)} FAILED runs: {errors}", file=sys.stderr, flush=True)
        sys.exit(1)
    print("COMPLETE", root, flush=True)


if __name__ == "__main__":
    main()
