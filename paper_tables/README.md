# Published tables and figures

Point predictions are per-seed means of 50 MC-dropout passes clipped to [0, 125], averaged over five seeds.
Table numbers are those of the accepted manuscript.

| Paper | File |
|---|---|
| Table 3, selected hyperparameters | `main/tables/selected_hyperparameters.csv` |
| Table 4, predictive accuracy | `main/tables/main_results.csv` |
| Table 5, bootstrap confidence intervals | `main/tables/bootstrap_ci.csv` |
| Tables 6–7, Transformer+ rows of the literature comparison | `main/tables/comparison_rows_for_sota_table.csv` |
| Table 8, component ablation | `main/tables/component_ablation.csv` |
| Table 9, regime conditioning | `main/tables/regime_conditioning.csv` |
| Table 10, retuned variants | `robustness/EH_retuned_variants.csv` |
| Table 11 and Figure 3, RUL-cap sensitivity | `main/tables/fd001_cap_sweep.csv` |
| Figure 4, occlusion | `main/tables/occlusion_importance.csv` |
| Table 12 and Figure 5, uncertainty and calibration | `main/tables/uncertainty_summary.csv`, `reliability_diagram.csv` |
| Table 14, published uncertainty results next to ours | `tradeoff/published_context.csv` |
| Table 15, size and inference time | `main/tables/ensemble_latency.csv` |
| Table 16, ensemble size trade-off | `tradeoff/ensemble_size.csv` |
| Figure 6, RUL trajectories | `main/tables/rul_trajectories_predictions.csv` |
| Table 17, left-padded engines | `main/tables/padded_vs_unpadded.csv` |
| Table 18, number of MC-dropout passes | `main/tables/mc_pass_sensitivity.csv` |
| Table 19, FD004 learning-rate check | `main/tables/fd004_globalnorm_lr_check.csv` |
| Table 20, configurations of the retuned variants | `robustness/EH_retuned_variants.csv` |
| Table 21, number of clusters | `robustness/EK_cluster_count.csv`, `silhouette.csv` |
| Table 22, interaction features | `robustness/EF_features.csv` |
| Table 23, coverage per operating regime and RUL band | `tradeoff/coverage_by_regime.csv` |
| Per-engine predictions of the main models | `main/tables/predictions_full_FD00x.csv` |
| Hyperparameter search summary | `main/tables/search_summary.csv`, `search_top5_per_subset.csv` |

The figures in `main/figures/` are the versions printed in the paper.
