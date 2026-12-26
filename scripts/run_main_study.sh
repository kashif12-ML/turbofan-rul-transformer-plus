#!/usr/bin/env bash
# The complete main study on one GPU: searches, final runs, ablations, cap sweep, global normalisation, tables.
# Results go to rerun/ (change with OUT=...). Finished trials and runs are skipped after a restart.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT="${OUT:-rerun}"
R="$OUT/results"; S="$OUT/search_results"

for D in FD001 FD002 FD003 FD004; do
  python -u search_hparams.py --subsets "$D" --output "$S"                                             # 31 candidates x 3 folds
  python -u train.py --subsets "$D" --config-source "$S" --output "$R/cap125"                          # 6 variants x 5 seeds
  python -u train.py --subsets "$D" --config-source "$S" --output "$R/globalnorm_cap125" \
         --norm global --variants full full_no_regime
done
for H in 60 80 100 120 130; do                                                                         # RUL-cap sweep
  python -u train.py --subsets FD001 --config-source "$S" --variants full --cap "$H" --output "$R/cap$H"
done
for LR in 5e-4 2e-4 1e-4; do                                                                           # FD004 learning-rate check
  python -u train.py --subsets FD004 --config-source "configs/fd004_lr$LR.json" \
         --norm global --variants full full_no_regime --output "$R/globalnorm_lr${LR}_cap125"
done

T="$OUT/paper_tables/main"
python -u analyze_main.py --root "$R/cap125" --search-root "$S" --cap-glob "$R/cap*" --global-root "$R/globalnorm_cap125" --out "$T"
python -u analyze_learning_rate.py --results "$R" --out "$T"
python -u time_ensemble.py --root "$R/cap125" --out "$T"
python -u plot_figures.py --root "$R/cap125" --outputs "$T"
echo "MAIN STUDY COMPLETE: $OUT"
