# Accuracy, uncertainty quality and cost

## Variants (five-seed ensembles)
| Subset | Variant | n_parameters | RMSE | NASA | CRPS | raw95_coverage | raw95_width | cal95_coverage | cal95_width | cal95_interval_score |
|---|---|---|---|---|---|---|---|---|---|---|
| FD001 | Full Transformer+ | 47593 | 13.73 | 272.34 | 7.78 | 64.0% | 24.33 | 95.0% | 59.68 | 72.76 |
| FD001 | Without regime embedding | 47161 | 14.11 | 303.05 | 8.01 | 62.0% | 26.22 | 93.0% | 57.36 | 71.64 |
| FD001 | Without channel gate | 45169 | 13.89 | 273.01 | 7.48 | 76.0% | 29.05 | 95.0% | 62.93 | 79.31 |
| FD001 | Without convolution | 42121 | 13.98 | 293.34 | 7.88 | 62.0% | 22.83 | 94.0% | 57.66 | 71.73 |
| FD001 | Base + regime embedding | 39697 | 14.44 | 350.97 | 8.30 | 60.0% | 21.85 | 93.0% | 59.13 | 75.42 |
| FD001 | Base Transformer | 39265 | 15.29 | 387.10 | 8.59 | 60.0% | 23.98 | 85.0% | 47.42 | 98.56 |
| FD001 | Global normalisation, with embedding | 47593 | 14.26 | 301.76 | 8.00 | 61.0% | 23.91 | 97.0% | 61.93 | 72.09 |
| FD001 | Global normalisation, no embedding | 47161 | 13.87 | 298.95 | 7.78 | 65.0% | 25.59 | 96.0% | 61.74 | 72.87 |
| FD002 | Full Transformer+ | 30497 | 12.82 | 712.78 | 7.02 | 55.2% | 21.87 | 96.9% | 66.07 | 72.86 |
| FD002 | Without regime embedding | 30193 | 12.87 | 692.80 | 7.10 | 56.4% | 22.96 | 99.6% | 75.52 | 77.37 |
| FD002 | Without channel gate | 29393 | 14.15 | 763.71 | 7.29 | 68.0% | 27.94 | 97.7% | 74.57 | 80.25 |
| FD002 | Without convolution | 27873 | 12.75 | 675.02 | 7.29 | 57.9% | 21.53 | 98.8% | 75.49 | 77.88 |
| FD002 | Base + regime embedding | 26769 | 12.88 | 639.55 | 6.83 | 68.0% | 24.40 | 97.7% | 68.47 | 74.63 |
| FD002 | Base Transformer | 26465 | 12.98 | 687.23 | 7.44 | 60.2% | 24.17 | 98.8% | 65.87 | 67.80 |
| FD002 | Global normalisation, with embedding | 30497 | 13.23 | 679.93 | 7.48 | 55.2% | 22.37 | 97.7% | 61.99 | 68.75 |
| FD002 | Global normalisation, no embedding | 30193 | 14.70 | 1001.55 | 7.50 | 71.0% | 27.23 | 95.4% | 65.64 | 82.96 |
| FD003 | Full Transformer+ | 98485 | 13.42 | 394.43 | 7.25 | 65.0% | 20.45 | 94.0% | 61.39 | 75.56 |
| FD003 | Without regime embedding | 98053 | 12.94 | 344.94 | 6.81 | 66.0% | 21.12 | 99.0% | 71.54 | 75.38 |
| FD003 | Without channel gate | 94849 | 14.25 | 379.02 | 7.91 | 65.0% | 21.87 | 96.0% | 65.34 | 71.28 |
| FD003 | Without convolution | 90277 | 14.81 | 616.62 | 7.97 | 61.0% | 21.06 | 91.0% | 55.63 | 91.10 |
| FD003 | Base + regime embedding | 86641 | 14.96 | 503.05 | 7.90 | 70.0% | 22.76 | 91.0% | 57.30 | 88.47 |
| FD003 | Base Transformer | 86209 | 15.53 | 679.77 | 8.14 | 70.0% | 24.08 | 92.0% | 57.78 | 91.06 |
| FD003 | Global normalisation, with embedding | 98485 | 13.51 | 385.71 | 7.11 | 62.0% | 21.24 | 93.0% | 53.26 | 77.38 |
| FD003 | Global normalisation, no embedding | 98053 | 14.42 | 466.29 | 7.86 | 65.0% | 22.58 | 94.0% | 61.96 | 77.65 |
| FD004 | Full Transformer+ | 383929 | 14.31 | 927.33 | 7.33 | 62.9% | 22.08 | 96.0% | 67.10 | 84.39 |
| FD004 | Without regime embedding | 383113 | 14.40 | 947.95 | 7.54 | 64.5% | 21.32 | 95.6% | 66.93 | 82.88 |
| FD004 | Without channel gate | 369745 | 15.54 | 1062.57 | 8.47 | 58.5% | 18.09 | 95.2% | 70.05 | 87.98 |
| FD004 | Without convolution | 353689 | 14.55 | 966.89 | 7.45 | 65.3% | 21.33 | 96.0% | 75.76 | 89.56 |
| FD004 | Base + regime embedding | 339505 | 15.39 | 1182.91 | 8.12 | 66.5% | 21.75 | 95.6% | 71.73 | 90.57 |
| FD004 | Base Transformer | 338689 | 15.01 | 1163.28 | 7.61 | 69.8% | 21.04 | 94.8% | 69.24 | 88.41 |
| FD004 | Global normalisation, with embedding | 383929 | 41.94 | 33079.76 | 35.16 | 6.9% | 16.00 | 97.2% | 137.61 | 139.95 |
| FD004 | Global normalisation, no embedding | 383113 | 42.98 | 38363.22 | 37.65 | 2.0% | 4.35 | 97.6% | 139.88 | 140.84 |

## Ensemble size (full model; mean over all seed combinations)
| Subset | n_networks | n_combinations | RMSE | RMSE_sd_over_combinations | CRPS | raw95_coverage | cal95_coverage | cal95_width | cal95_interval_score | parameters_total | latency_ms_measured |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FD001 | 1 | 5 | 15.36 | 0.78 | 9.69 | 39.4% | 95.6% | 67.05 | 81.01 | 47593 | 4.34 |
| FD001 | 2 | 10 | 14.37 | 0.35 | 8.50 | 52.0% | 95.6% | 62.61 | 75.58 | 95186 | -- |
| FD001 | 3 | 10 | 14.02 | 0.22 | 8.10 | 58.2% | 95.6% | 61.42 | 73.82 | 142779 | -- |
| FD001 | 4 | 5 | 13.84 | 0.15 | 7.90 | 61.4% | 95.8% | 60.50 | 73.09 | 190372 | -- |
| FD001 | 5 | 1 | 13.73 | -- | 7.78 | 64.0% | 95.0% | 59.68 | 72.76 | 237965 | 15.38 |
| FD002 | 1 | 5 | 14.44 | 0.43 | 8.91 | 31.4% | 97.6% | 75.11 | 83.08 | 30497 | 3.58 |
| FD002 | 2 | 10 | 13.45 | 0.38 | 7.73 | 44.2% | 97.9% | 72.39 | 77.91 | 60994 | -- |
| FD002 | 3 | 10 | 13.10 | 0.28 | 7.33 | 50.7% | 97.7% | 70.17 | 75.47 | 91491 | -- |
| FD002 | 4 | 5 | 12.93 | 0.19 | 7.14 | 53.7% | 97.4% | 68.84 | 74.22 | 121988 | -- |
| FD002 | 5 | 1 | 12.82 | -- | 7.02 | 55.2% | 96.9% | 66.07 | 72.86 | 152485 | 15.20 |
| FD003 | 1 | 5 | 14.61 | 0.79 | 8.93 | 33.8% | 93.8% | 65.04 | 80.75 | 98485 | 6.01 |
| FD003 | 2 | 10 | 13.88 | 0.48 | 7.88 | 51.4% | 94.7% | 63.49 | 76.91 | 196970 | -- |
| FD003 | 3 | 10 | 13.63 | 0.32 | 7.53 | 60.1% | 94.2% | 62.23 | 76.37 | 295455 | -- |
| FD003 | 4 | 5 | 13.50 | 0.21 | 7.35 | 63.6% | 94.4% | 61.86 | 76.04 | 393940 | -- |
| FD003 | 5 | 1 | 13.42 | -- | 7.25 | 65.0% | 94.0% | 61.39 | 75.56 | 492425 | 21.30 |
| FD004 | 1 | 5 | 15.93 | 0.61 | 9.64 | 29.3% | 96.2% | 77.63 | 93.24 | 383929 | 6.17 |
| FD004 | 2 | 10 | 14.94 | 0.34 | 8.20 | 48.1% | 96.2% | 71.19 | 87.33 | 767858 | -- |
| FD004 | 3 | 10 | 14.60 | 0.22 | 7.72 | 56.3% | 96.0% | 69.77 | 85.80 | 1151787 | -- |
| FD004 | 4 | 5 | 14.42 | 0.14 | 7.48 | 60.2% | 96.3% | 69.81 | 85.36 | 1535716 | -- |
| FD004 | 5 | 1 | 14.31 | -- | 7.33 | 62.9% | 96.0% | 67.10 | 84.39 | 1919645 | 28.25 |

## Calibrated 95% coverage by operating regime and RUL band (full model)
| Subset | Group | n_engines | cal95_coverage | RMSE |
|---|---|---|---|---|
| FD001 | true RUL <= 50 | 33 | 100.0% | 5.21 |
| FD001 | 50 < true RUL <= 100 | 34 | 94.1% | 16.51 |
| FD001 | true RUL > 100 | 33 | 90.9% | 16.24 |
| FD002 | regime 0 (last cycle) | 42 | 97.6% | 11.67 |
| FD002 | regime 1 (last cycle) | 36 | 97.2% | 11.85 |
| FD002 | regime 2 (last cycle) | 39 | 100.0% | 11.80 |
| FD002 | regime 3 (last cycle) | 32 | 93.8% | 15.79 |
| FD002 | regime 4 (last cycle) | 41 | 100.0% | 10.32 |
| FD002 | regime 5 (last cycle) | 69 | 94.2% | 14.26 |
| FD002 | true RUL <= 50 | 88 | 100.0% | 5.14 |
| FD002 | 50 < true RUL <= 100 | 79 | 93.7% | 17.23 |
| FD002 | true RUL > 100 | 92 | 96.7% | 13.51 |
| FD003 | true RUL <= 50 | 29 | 100.0% | 5.51 |
| FD003 | 50 < true RUL <= 100 | 39 | 84.6% | 18.47 |
| FD003 | true RUL > 100 | 32 | 100.0% | 10.94 |
| FD004 | regime 0 (last cycle) | 64 | 95.3% | 16.62 |
| FD004 | regime 1 (last cycle) | 33 | 97.0% | 15.19 |
| FD004 | regime 2 (last cycle) | 43 | 93.0% | 12.82 |
| FD004 | regime 3 (last cycle) | 30 | 96.7% | 16.40 |
| FD004 | regime 4 (last cycle) | 39 | 100.0% | 9.23 |
| FD004 | regime 5 (last cycle) | 39 | 94.9% | 13.45 |
| FD004 | true RUL <= 50 | 80 | 100.0% | 7.28 |
| FD004 | 50 < true RUL <= 100 | 68 | 94.1% | 17.94 |
| FD004 | true RUL > 100 | 100 | 94.0% | 15.71 |

## Published uncertainty results of close methods (descriptive; protocols differ)
| Method | Subset | RMSE | PICP_% | PINAW_% | Interval | Calibration set |
|---|---|---|---|---|---|---|
| Yang et al. (2026), ASEJ 17:103992 | FD001 | 11.71 | 96.95 | 37.50 | mean +/- (sigma_MC + Q0.95 of calibration residuals) | see paper |
| Yang et al. (2026), ASEJ 17:103992 | FD003 | 10.50 | 97.99 | 38.00 | mean +/- (sigma_MC + Q0.95 of calibration residuals) | see paper |
| Yang et al. (2025), IJSIMM 24:611 | FD001 | 10.99 | 97.65 | 36.13 | raw MC dropout | see paper |
| Yilma et al. (2026), C&IE 216:111979 (DET-MCD) | FD001 | 10.46 | 97.00 | 38.24 | Gaussian +/-1.96 sigma_total (evidential + MC) | see paper |
| Yilma et al. (2026), C&IE 216:111979 (DET-MCD) | FD002 | 12.05 | 96.14 | 34.30 | Gaussian +/-1.96 sigma_total (evidential + MC) | see paper |
| Yilma et al. (2026), C&IE 216:111979 (DET-MCD) | FD003 | 8.99 | 98.00 | 33.09 | Gaussian +/-1.96 sigma_total (evidential + MC) | see paper |
| Yilma et al. (2026), C&IE 216:111979 (DET-MCD) | FD004 | 13.96 | 98.00 | 77.57 | Gaussian +/-1.96 sigma_total (evidential + MC) | see paper |
| Transformer+ (this work), calibrated | FD001 | 13.73 | 95.00 | 50.58 | point +/- conformal-style quantile | held-out training engines |
| Transformer+ (this work), raw MC dropout | FD001 | 13.73 | 64.00 | 20.62 | quantiles of 5 x 50 MC samples | none |
| Transformer+ (this work), calibrated | FD002 | 12.82 | 96.91 | 55.52 | point +/- conformal-style quantile | held-out training engines |
| Transformer+ (this work), raw MC dropout | FD002 | 12.82 | 55.21 | 18.38 | quantiles of 5 x 50 MC samples | none |
| Transformer+ (this work), calibrated | FD003 | 13.42 | 94.00 | 51.59 | point +/- conformal-style quantile | held-out training engines |
| Transformer+ (this work), raw MC dropout | FD003 | 13.42 | 65.00 | 17.19 | quantiles of 5 x 50 MC samples | none |
| Transformer+ (this work), calibrated | FD004 | 14.31 | 95.97 | 56.38 | point +/- conformal-style quantile | held-out training engines |
| Transformer+ (this work), raw MC dropout | FD004 | 14.31 | 62.90 | 18.56 | quantiles of 5 x 50 MC samples | none |
