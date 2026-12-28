# Transformer+: regime-aware and uncertainty-aware RUL prediction for turbofan engines

Code, configurations, trained models and per-engine predictions for the paper

> K. Khan and M. H. Miraz, "A Lightweight Regime-Aware and Uncertainty-Aware Framework for Turbofan Remaining
> Useful Life Prediction," *International Journal of Prognostics and Health Management*, vol. 17, no. 2, 2026.
> https://doi.org/10.36001/ijphm.2026.v17i2.5083

Transformer+ is a compact Transformer encoder (30k–384k parameters per network) for the four NASA C-MAPSS subsets.
It combines K-means-based regime-wise normalization, learned regime embeddings, a squeeze-and-excitation channel
gate, depthwise-separable convolution and Monte Carlo (MC) dropout with conformal-style calibration.

## Results

Five-seed ensemble, RUL cap of 125 cycles, **all 707 official test engines**. Hyperparameters were selected on
training engines only.

| Subset | Test engines | RMSE | MAE | R² | NASA score | Single-model RMSE | Parameters per network |
|---|---|---|---|---|---|---|---|
| FD001 | 100 | 13.73 | 10.38 | 0.883 | 272.3 | 15.36 ± 0.78 | 47,593 |
| FD002 | 259 | 12.82 | 9.35 | 0.911 | 712.8 | 14.44 ± 0.43 | 30,497 |
| FD003 | 100 | 13.42 | 9.20 | 0.883 | 394.4 | 14.61 ± 0.79 | 98,485 |
| FD004 | 248 | 14.31 | 9.73 | 0.889 | 927.3 | 15.93 ± 0.61 | 383,929 |

When you compare with these numbers, please state whether you use the ensemble or the single-model values.

![Predicted and actual RUL on the C-MAPSS test engines](paper_tables/main/figures/rul_trajectories.png)

## Quick start

Python 3.10 or newer. The trained main models and the prepared test inputs are included, so neither the C-MAPSS
files nor a GPU is needed here.

```bash
pip install -r requirements.txt
python predict.py --records-only     # the paper's metrics, from the saved predictions (a few seconds)
python predict.py                    # predictions from the trained networks
python predict.py --out my_preds     # also saves RUL, MC-dropout sd and calibrated 95% interval per engine
```

## Reproduce the tables

The analysis scripts read stored MC-dropout samples, which are too large for the Git repository. Download the
archives from the [Releases](https://github.com/kashif12-ML/turbofan-rul-transformer-plus/releases) page and unzip them in the repository folder:

| Archive | Contents |
|---|---|
| `mc_samples.zip` | MC-dropout samples of every run and the prepared test and calibration inputs |
| `trained_models.zip` | Weights of the 215 networks of the main study: all ablation variants, cap sweep and global-normalization runs |
| `robustness_models.zip` | Weights of the 210 robustness networks: cluster count, interaction features and retuned variants (FD002 and FD004) |

```bash
python analyze_main.py --skip-occlusion --skip-latency --skip-trajectories --out check/main   # no TensorFlow needed
python analyze_learning_rate.py --out check/main
python analyze_tradeoff.py --out check/tradeoff
python analyze_robustness.py --out check/robustness      # needs the C-MAPSS files (silhouette scores)
```

Of the three archives, these commands need only `mc_samples.zip`; the others are for running the networks. The prepared test
inputs of the robustness networks are not included; `prepare_subset` in `train.py` rebuilds them from the C-MAPSS files.

Compare the output with [`paper_tables/`](paper_tables). [`paper_tables/README.md`](paper_tables/README.md) lists
which file belongs to which table or figure of the paper.

## Retrain from scratch

1. Download the C-MAPSS turbofan data set from NASA (search for "CMAPSS Jet Engine Simulated Data" on
   [data.nasa.gov](https://data.nasa.gov)) and put the 12 files `train_FD00x.txt`, `test_FD00x.txt` and
   `RUL_FD00x.txt` in `CMAPSSData/`.
2. Run the study. New results go to `rerun/`; the published ones are not changed.

```bash
# one subset with the published hyperparameters: five seeds of the full model
python train.py --subsets FD001 --variants full --output rerun/results/cap125

# everything: searches, main runs, ablations, cap sweep, global normalization, then the tables
bash scripts/run_main_study.sh
bash scripts/run_robustness.sh
```

The hyperparameter searches took 2–3.4 GPU-hours per subset, and the robustness experiments about 42 GPU-hours in
total, on NVIDIA RTX 3070 cards. Both scripts resume where they stopped.

**What to expect.** Training on a GPU is not bit-for-bit deterministic, so retrained networks will differ slightly
from the published ones. The paper used TensorFlow 2.20 and Python 3.10. The engine splits are stored in `splits/`
and in the search records because scikit-learn's `GroupKFold` assigns engines differently in different versions.

## Protocol in brief

* **Inputs:** three operating settings, the informative sensors, and nine setting × sensor interaction terms.
* **Preprocessing:** K-means (K = 6) on the operating settings and one standard scaler per cluster, fitted on
  training engines only.
* **Hyperparameter search:** 31 candidates, three engine-disjoint folds, validation engines cut at random points to
  imitate the official test set. Test data are never used.
* **Final models:** phase A finds the number of epochs on 80% of the training engines; phase B retrains on all of them.
* **Uncertainty:** 5 networks × 50 MC-dropout passes. The 95% interval half-width comes from the residuals on the
  held-out training engines.

## Contents

| Path | Purpose |
|---|---|
| `tp_core.py` | The whole protocol: data, preprocessing, model, training phases, metrics |
| `predict.py` | Quick start with the trained models |
| `search_hparams.py`, `search_variants.py` | Hyperparameter search for the full model, and with an equal budget for each ablation variant |
| `train.py` | Final training and test predictions |
| `analyze_*.py`, `plot_figures.py`, `time_ensemble.py` | Tables, figures and latency measurements |
| `make_jobs.py`, `scripts/` | Complete runs |
| `configs/`, `splits/` | Configurations and engine splits |
| `search_results/`, `search_variants/` | Records of every search trial and fold |
| `results/` | One folder per experiment: `result.json`, per-engine `test_predictions.csv`, training histories |
| `paper_tables/` | Tables and figures as published |

In file and variant names, "attention" (for example `full_no_attention`) refers to the squeeze-and-excitation
channel gate, not to the multi-head self-attention, which is present in every variant.

## Citation

Please cite the paper if you use this code, the models or the predictions (see also [`CITATION.cff`](CITATION.cff)).

```bibtex
@article{Khan2026TransformerPlus,
  author  = {Khan, Kashif and Miraz, Mahadi Hasan},
  title   = {A Lightweight Regime-Aware and Uncertainty-Aware Framework for Turbofan Remaining Useful Life Prediction},
  journal = {International Journal of Prognostics and Health Management},
  volume  = {17},
  number  = {2},
  year    = {2026},
  doi     = {10.36001/ijphm.2026.v17i2.5083}
}
```

If you use C-MAPSS, please also cite Saxena, Goebel, Simon and Eklund, "Damage propagation modeling for aircraft
engine run-to-failure simulation," PHM 2008.

## License

[MIT](LICENSE). The C-MAPSS data are provided by NASA and are not redistributed in raw form here.

Questions and problems: please open an issue.
