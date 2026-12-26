# Robustness of the ablation findings
Five-seed ensembles on all official test engines; Delta RMSE with paired engine-level bootstrap 95% CI (exploratory, not adjusted for multiple comparisons).

## E-H: main variants after their own equal-budget search
| Subset | Variant | search_val_RMSE | fixed_HP_RMSE | RMSE | single_RMSE_mean | single_RMSE_sd | NASA | cal95_coverage | cal95_width | CRPS | n_seeds | n_parameters | dRMSE_vs_full [95% CI] | full_better_seeds | cfg_window | cfg_d_model | cfg_heads | cfg_blocks | cfg_ff_mult | cfg_dropout | cfg_lr | cfg_batch_size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD002 | Full Transformer+ (regime norm., embedding) | 15.64 | 12.82 | 12.82 | 14.44 | 0.43 | 712.78 | 96.9% | 66.07 | 7.02 | 5 | 30497 | nan | nan | 80 | 32 | 2 | 2 | 4 | 0.20 | 0.001 | 64 |
| FD002 | Without regime embedding | 17.17 | 12.87 | 12.67 | 14.27 | 0.40 | 842.61 | 98.5% | 71.13 | 7.05 | 5 | 66025 | -0.15 [-1.50, +1.30] | 2/5 | 60 | 48 | 2 | 2 | 4 | 0.20 | 0.001 | 64 |
| FD002 | Without channel gate | 16.54 | 14.15 | 13.98 | 16.19 | 1.30 | 747.88 | 98.1% | 73.99 | 7.23 | 5 | 29393 | +1.16 [+0.02, +2.38] | 4/5 | 80 | 32 | 2 | 2 | 4 | 0.20 | 0.001 | 64 |
| FD002 | Without convolution | 15.75 | 12.75 | 13.19 | 14.49 | 0.84 | 789.53 | 96.9% | 63.18 | 7.44 | 5 | 163009 | +0.36 [-1.12, +1.84] | 3/5 | 100 | 96 | 4 | 2 | 2 | 0.10 | 0.001 | 128 |
| FD002 | Global normalisation, with embedding | 15.04 | 13.23 | 13.11 | 15.06 | 1.76 | 689.89 | 96.9% | 64.15 | 7.03 | 5 | 30497 | +0.29 [-1.17, +1.87] | 3/5 | 80 | 32 | 2 | 2 | 4 | 0.20 | 0.001 | 64 |
| FD002 | Global normalisation, no embedding | 17.33 | 14.70 | 17.85 | 22.67 | 11.85 | 1336.43 | 96.1% | 73.42 | 8.88 | 5 | 256465 | +5.03 [+2.93, +7.25] | 5/5 | 80 | 96 | 8 | 2 | 4 | 0.30 | 0.001 | 128 |
| FD004 | Full Transformer+ (regime norm., embedding) | 16.57 | 14.31 | 14.31 | 15.93 | 0.61 | 927.33 | 96.0% | 67.10 | 7.33 | 5 | 383929 | nan | nan | 80 | 96 | 8 | 3 | 4 | 0.20 | 0.001 | 64 |
| FD004 | Without regime embedding | 16.52 | 14.40 | 15.17 | 16.80 | 0.28 | 1288.34 | 95.6% | 71.30 | 7.85 | 5 | 163201 | +0.86 [-0.38, +2.02] | 5/5 | 60 | 64 | 2 | 4 | 2 | 0.10 | 0.0005 | 128 |
| FD004 | Without channel gate | 16.99 | 15.54 | 14.54 | 16.11 | 1.03 | 1013.44 | 95.2% | 64.64 | 7.68 | 5 | 136909 | +0.23 [-0.97, +1.36] | 2/5 | 60 | 60 | 10 | 4 | 2 | 0.10 | 0.0008 | 64 |
| FD004 | Without convolution | 16.65 | 14.55 | 15.29 | 16.84 | 1.06 | 1286.78 | 95.6% | 74.84 | 8.00 | 5 | 353689 | +0.98 [+0.08, +1.86] | 5/5 | 80 | 96 | 8 | 3 | 4 | 0.20 | 0.001 | 64 |
| FD004 | Global normalisation, with embedding | 16.36 | 41.94 | 15.09 | 16.39 | 0.65 | 1273.18 | 96.4% | 72.02 | 8.03 | 5 | 30497 | +0.77 [-0.81, +2.37] | 4/5 | 60 | 32 | 2 | 2 | 4 | 0.10 | 0.0005 | 128 |
| FD004 | Global normalisation, no embedding | 17.19 | 42.98 | 17.46 | 22.35 | 11.73 | 1214.32 | 94.8% | 66.23 | 9.04 | 5 | 59329 | +3.14 [+1.81, +4.54] | 4/5 | 60 | 32 | 2 | 4 | 4 | 0.20 | 0.001 | 64 |

## E-K: number of K-means clusters (full model's configuration)
| Subset | K | Embedding | silhouette | RMSE | single_RMSE_mean | single_RMSE_sd | NASA | cal95_coverage | cal95_width | CRPS | n_seeds | dRMSE_vs_K6 [95% CI] | dRMSE_vs_global [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD002 | 1 (global) | True | -- | 13.11 | 15.06 | 1.76 | 689.89 | 96.9% | 64.15 | 7.03 | 5 | +0.29 [-1.17, +1.87] | -- |
| FD002 | 3 | True | 0.80 | 13.74 | 15.81 | 1.06 | 857.51 | 98.5% | 74.29 | 7.07 | 5 | +0.92 [-0.67, +2.73] | +0.62 [-1.14, +2.47] |
| FD002 | 4 | True | 0.82 | 13.95 | 15.80 | 1.44 | 748.77 | 98.1% | 81.69 | 7.22 | 5 | +1.13 [-0.55, +2.89] | +0.83 [-0.74, +2.39] |
| FD002 | 6 | True | 1.00 | 12.82 | 14.44 | 0.43 | 712.78 | 96.9% | 66.07 | 7.02 | 5 | -- | -0.29 [-1.87, +1.17] |
| FD002 | 9 | True | 0.77 | 13.33 | 15.21 | 0.70 | 696.29 | 97.3% | 70.21 | 6.91 | 5 | +0.51 [-0.24, +1.28] | +0.21 [-1.46, +1.82] |
| FD002 | 12 | True | 0.62 | 13.58 | 15.62 | 1.28 | 647.95 | 96.9% | 67.52 | 7.02 | 5 | +0.76 [-0.16, +1.71] | +0.47 [-1.15, +2.03] |
| FD002 | 1 (global) | False | -- | 17.85 | 22.67 | 11.85 | 1336.43 | 96.1% | 73.42 | 8.88 | 5 | +4.98 [+2.86, +7.13] | -- |
| FD002 | 3 | False | 0.80 | 15.16 | 17.05 | 0.61 | 870.25 | 97.7% | 76.75 | 8.46 | 5 | +2.29 [+0.68, +3.92] | -2.69 [-4.75, -0.65] |
| FD002 | 4 | False | 0.82 | 13.04 | 15.06 | 0.69 | 700.24 | 99.2% | 74.74 | 6.87 | 5 | +0.17 [-1.17, +1.57] | -4.82 [-6.89, -2.80] |
| FD002 | 6 | False | 1.00 | 12.87 | 14.60 | 0.81 | 692.80 | 99.6% | 75.52 | 7.10 | 5 | -- | -4.98 [-7.13, -2.86] |
| FD002 | 9 | False | 0.77 | 13.15 | 15.19 | 0.87 | 678.80 | 98.1% | 69.70 | 6.99 | 5 | +0.28 [-0.61, +1.20] | -4.70 [-6.87, -2.47] |
| FD002 | 12 | False | 0.62 | 12.97 | 14.85 | 0.60 | 666.67 | 97.3% | 67.79 | 7.00 | 5 | +0.10 [-0.54, +0.74] | -4.88 [-6.92, -2.85] |
| FD004 | 1 (global) | True | -- | 15.09 | 16.39 | 0.65 | 1273.18 | 96.4% | 72.02 | 8.03 | 5 | +0.77 [-0.81, +2.37] | -- |
| FD004 | 3 | True | 0.80 | 15.31 | 16.84 | 0.31 | 1227.76 | 95.2% | 70.02 | 7.91 | 5 | +0.99 [-0.17, +2.16] | +0.22 [-1.39, +1.82] |
| FD004 | 4 | True | 0.83 | 14.32 | 16.08 | 0.63 | 1092.96 | 96.4% | 65.74 | 7.32 | 5 | +0.01 [-1.01, +0.96] | -0.76 [-2.42, +0.69] |
| FD004 | 6 | True | 1.00 | 14.31 | 15.93 | 0.61 | 927.33 | 96.0% | 67.10 | 7.33 | 5 | -- | -0.77 [-2.37, +0.81] |
| FD004 | 9 | True | 0.77 | 14.51 | 15.98 | 0.30 | 913.78 | 96.0% | 66.79 | 7.71 | 5 | +0.19 [-0.40, +0.85] | -0.58 [-2.05, +0.98] |
| FD004 | 12 | True | 0.62 | 14.86 | 16.38 | 0.69 | 910.01 | 96.0% | 68.09 | 7.90 | 5 | +0.54 [-0.11, +1.23] | -0.23 [-1.93, +1.36] |
| FD004 | 1 (global) | False | -- | 17.46 | 22.35 | 11.73 | 1214.32 | 94.8% | 66.23 | 9.04 | 5 | +3.06 [+1.76, +4.51] | -- |
| FD004 | 3 | False | 0.80 | 15.88 | 18.00 | 1.08 | 1189.03 | 96.8% | 77.55 | 8.25 | 5 | +1.48 [+0.08, +2.95] | -1.58 [-3.05, -0.16] |
| FD004 | 4 | False | 0.83 | 14.10 | 15.83 | 0.96 | 916.80 | 96.4% | 63.04 | 7.45 | 5 | -0.30 [-1.40, +0.78] | -3.35 [-4.59, -2.26] |
| FD004 | 6 | False | 1.00 | 14.40 | 16.02 | 0.73 | 947.95 | 95.6% | 66.93 | 7.54 | 5 | -- | -3.06 [-4.51, -1.76] |
| FD004 | 9 | False | 0.77 | 14.34 | 15.64 | 0.47 | 850.76 | 95.2% | 64.32 | 7.77 | 5 | -0.06 [-0.77, +0.60] | -3.11 [-4.44, -1.80] |
| FD004 | 12 | False | 0.62 | 15.19 | 16.48 | 0.80 | 1088.70 | 95.6% | 65.25 | 7.96 | 5 | +0.79 [-0.07, +1.62] | -2.27 [-3.72, -0.88] |

## E-F: interaction features
| Subset | Cell | Features | Interaction sensors | RMSE | single_RMSE_mean | single_RMSE_sd | NASA | cal95_coverage | cal95_width | CRPS | n_seeds | dRMSE_vs_fixed [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD002 | regime_emb | none | -- | 13.60 | 15.18 | 0.62 | 887.11 | 97.7% | 71.65 | 7.58 | 5 | +0.78 [-0.19, +1.86] |
| FD002 | regime_emb | fixed | s11, s9, s14 | 12.82 | 14.44 | 0.43 | 712.78 | 96.9% | 66.07 | 7.02 | 5 | -- |
| FD002 | regime_emb | datadriven | s11, s4, s15 | 13.98 | 16.11 | 1.42 | 674.56 | 97.3% | 71.19 | 7.16 | 5 | +1.15 [+0.17, +2.16] |
| FD002 | regime_noemb | none | -- | 13.20 | 14.82 | 0.97 | 719.23 | 98.1% | 68.80 | 7.39 | 5 | +0.53 [-0.34, +1.31] |
| FD002 | regime_noemb | fixed | s11, s9, s14 | 12.67 | 14.27 | 0.40 | 842.61 | 98.5% | 71.13 | 7.05 | 5 | -- |
| FD002 | regime_noemb | datadriven | s11, s4, s15 | 13.25 | 14.93 | 0.52 | 805.06 | 97.7% | 74.87 | 7.27 | 5 | +0.58 [-0.19, +1.29] |
| FD002 | global_emb | none | -- | 13.24 | 14.71 | 2.02 | 740.19 | 97.3% | 61.55 | 7.43 | 5 | +0.12 [-0.48, +0.68] |
| FD002 | global_emb | fixed | s11, s9, s14 | 13.11 | 15.06 | 1.76 | 689.89 | 96.9% | 64.15 | 7.03 | 5 | -- |
| FD002 | global_emb | datadriven | s11, s4, s15 | 13.45 | 15.66 | 1.30 | 771.16 | 97.3% | 70.92 | 7.01 | 5 | +0.34 [-0.50, +1.18] |
| FD002 | global_noemb | none | -- | 18.81 | 23.31 | 11.47 | 1751.03 | 94.6% | 66.42 | 9.49 | 5 | +0.96 [+0.04, +1.85] |
| FD002 | global_noemb | fixed | s11, s9, s14 | 17.85 | 22.67 | 11.85 | 1336.43 | 96.1% | 73.42 | 8.88 | 5 | -- |
| FD002 | global_noemb | datadriven | s11, s4, s15 | 14.45 | 16.02 | 1.50 | 1070.69 | 96.1% | 69.27 | 7.54 | 5 | -3.40 [-4.81, -1.97] |
| FD004 | regime_emb | none | -- | 13.84 | 15.44 | 0.75 | 843.79 | 96.8% | 71.45 | 7.13 | 5 | -0.47 [-1.12, +0.18] |
| FD004 | regime_emb | fixed | s11, s9, s14 | 14.31 | 15.93 | 0.61 | 927.33 | 96.0% | 67.10 | 7.33 | 5 | -- |
| FD004 | regime_emb | datadriven | s11, s4, s17 | 14.74 | 15.97 | 0.32 | 874.63 | 97.2% | 74.65 | 8.14 | 5 | +0.43 [-0.21, +1.13] |
| FD004 | regime_noemb | none | -- | 15.21 | 17.08 | 0.96 | 1194.53 | 94.4% | 67.94 | 7.94 | 5 | +0.04 [-0.94, +1.01] |
| FD004 | regime_noemb | fixed | s11, s9, s14 | 15.17 | 16.80 | 0.28 | 1288.34 | 95.6% | 71.30 | 7.85 | 5 | -- |
| FD004 | regime_noemb | datadriven | s11, s4, s17 | 15.52 | 16.97 | 0.42 | 1355.39 | 95.2% | 72.65 | 8.08 | 5 | +0.35 [-0.32, +1.07] |
| FD004 | global_emb | none | -- | 14.72 | 15.61 | 0.65 | 1200.93 | 95.6% | 67.10 | 7.92 | 5 | -0.36 [-0.89, +0.17] |
| FD004 | global_emb | fixed | s11, s9, s14 | 15.09 | 16.39 | 0.65 | 1273.18 | 96.4% | 72.02 | 8.03 | 5 | -- |
| FD004 | global_emb | datadriven | s11, s4, s17 | 15.51 | 16.85 | 1.10 | 1293.22 | 95.2% | 71.65 | 8.25 | 5 | +0.43 [-0.00, +0.89] |
| FD004 | global_noemb | none | -- | 17.02 | 22.03 | 11.90 | 1177.25 | 94.4% | 65.20 | 8.45 | 5 | -0.44 [-0.98, +0.09] |
| FD004 | global_noemb | fixed | s11, s9, s14 | 17.46 | 22.35 | 11.73 | 1214.32 | 94.8% | 66.23 | 9.04 | 5 | -- |
| FD004 | global_noemb | datadriven | s11, s4, s17 | 29.20 | 34.26 | 12.34 | 5601.97 | 75.8% | 72.65 | 18.43 | 5 | +11.74 [+10.05, +13.50] |

## Findings re-tested (Delta = A - B)
| Subset | Finding | Setting | dRMSE [95% CI] | resolved | seeds_other_better |
|---|---|---|---|---|---|
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | retuned, with embedding | +0.29 [-1.17, +1.87] | False | 3/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | retuned, no embedding | +5.18 [+2.98, +7.32] | True | 5/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | K=3, no embedding (fixed HP) | +2.69 [+0.65, +4.75] | True | 3/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | K=4, no embedding (fixed HP) | +4.82 [+2.80, +6.89] | True | 5/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | K=6, no embedding (fixed HP) | +4.98 [+2.86, +7.13] | True | 5/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | K=9, no embedding (fixed HP) | +4.70 [+2.47, +6.87] | True | 5/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | K=12, no embedding (fixed HP) | +4.88 [+2.85, +6.92] | True | 5/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | features=none, with embedding | -0.37 [-2.05, +1.10] | False | 2/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | features=none, no embedding | +5.61 [+3.31, +7.93] | True | 5/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | features=datadriven, with embedding | -0.53 [-2.18, +1.13] | False | 2/5 |
| FD002 | Regime-wise normalisation helps (global minus regime-wise) | features=datadriven, no embedding | +1.21 [-0.61, +2.98] | False | 4/5 |
| FD002 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | retuned | -0.15 [-1.50, +1.30] | False | 2/5 |
| FD002 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=3 (fixed HP) | +1.42 [+0.38, +2.45] | True | 4/5 |
| FD002 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=4 (fixed HP) | -0.91 [-2.20, +0.27] | False | 2/5 |
| FD002 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=6 (fixed HP) | +0.05 [-0.75, +0.85] | False | 3/5 |
| FD002 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=9 (fixed HP) | -0.18 [-1.44, +1.01] | False | 3/5 |
| FD002 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=12 (fixed HP) | -0.61 [-1.62, +0.35] | False | 2/5 |
| FD002 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | features=none | -0.40 [-1.97, +0.97] | False | 2/5 |
| FD002 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | features=datadriven | -0.73 [-2.11, +0.74] | False | 1/5 |
| FD002 | Embedding partly substitutes under global normalisation (no embedding minus embedding) | retuned | +4.74 [+2.89, +6.54] | True | 4/5 |
| FD002 | Embedding partly substitutes under global normalisation (no embedding minus embedding) | features=none | +5.58 [+3.43, +7.65] | True | 4/5 |
| FD002 | Embedding partly substitutes under global normalisation (no embedding minus embedding) | features=datadriven | +1.00 [-0.24, +2.36] | False | 3/5 |
| FD002 | Channel gate helps (without gate minus full) | retuned | +1.16 [+0.02, +2.38] | True | 4/5 |
| FD002 | Convolution effect (without convolution minus full) | retuned | +0.36 [-1.12, +1.84] | False | 3/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | retuned, with embedding | +0.77 [-0.81, +2.37] | False | 4/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | retuned, no embedding | +2.29 [+0.90, +3.87] | True | 4/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | K=3, no embedding (fixed HP) | +1.58 [+0.16, +3.05] | True | 2/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | K=4, no embedding (fixed HP) | +3.35 [+2.26, +4.59] | True | 5/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | K=6, no embedding (fixed HP) | +3.06 [+1.76, +4.51] | True | 5/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | K=9, no embedding (fixed HP) | +3.11 [+1.80, +4.44] | True | 5/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | K=12, no embedding (fixed HP) | +2.27 [+0.88, +3.72] | True | 3/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | features=none, with embedding | +0.88 [-0.53, +2.32] | False | 3/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | features=none, no embedding | +1.80 [+0.51, +3.19] | True | 2/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | features=datadriven, with embedding | +0.77 [-0.79, +2.46] | False | 3/5 |
| FD004 | Regime-wise normalisation helps (global minus regime-wise) | features=datadriven, no embedding | +13.67 [+11.23, +16.37] | True | 5/5 |
| FD004 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | retuned | +0.86 [-0.38, +2.02] | False | 5/5 |
| FD004 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=3 (fixed HP) | +0.57 [-0.29, +1.43] | False | 5/5 |
| FD004 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=4 (fixed HP) | -0.22 [-0.95, +0.51] | False | 2/5 |
| FD004 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=6 (fixed HP) | +0.09 [-0.61, +0.84] | False | 3/5 |
| FD004 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=9 (fixed HP) | -0.16 [-0.84, +0.52] | False | 1/5 |
| FD004 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | K=12 (fixed HP) | +0.33 [-0.61, +1.19] | False | 3/5 |
| FD004 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | features=none | +1.37 [+0.15, +2.55] | True | 5/5 |
| FD004 | Embedding redundant given regime-wise normalisation (no embedding minus embedding) | features=datadriven | +0.78 [-0.61, +2.08] | False | 5/5 |
| FD004 | Embedding partly substitutes under global normalisation (no embedding minus embedding) | retuned | +2.37 [+1.11, +3.56] | True | 4/5 |
| FD004 | Embedding partly substitutes under global normalisation (no embedding minus embedding) | features=none | +2.29 [+1.07, +3.55] | True | 5/5 |
| FD004 | Embedding partly substitutes under global normalisation (no embedding minus embedding) | features=datadriven | +13.68 [+11.31, +16.07] | True | 5/5 |
| FD004 | Channel gate helps (without gate minus full) | retuned | +0.23 [-0.97, +1.36] | False | 2/5 |
| FD004 | Convolution effect (without convolution minus full) | retuned | +0.98 [+0.08, +1.86] | True | 5/5 |

## Silhouette of K-means on the training operating settings
| K | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| 2.000 | 0.524 | 0.652 | 0.527 | 0.653 |
| 3.000 | 0.493 | 0.803 | 0.491 | 0.803 |
| 4.000 | 0.474 | 0.816 | 0.471 | 0.827 |
| 5.000 | 0.452 | 0.929 | 0.447 | 0.926 |
| 6.000 | 0.432 | 1.000 | 0.426 | 1.000 |
| 7.000 | 0.423 | 0.898 | 0.420 | 0.894 |
| 8.000 | 0.405 | 0.834 | 0.395 | 0.832 |
| 9.000 | 0.391 | 0.770 | 0.389 | 0.770 |
| 10.000 | 0.368 | 0.704 | 0.378 | 0.703 |
| 12.000 | 0.336 | 0.616 | 0.347 | 0.620 |
