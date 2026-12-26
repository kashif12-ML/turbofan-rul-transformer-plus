#!/usr/bin/env bash
# The robustness experiments (retuned variants, cluster count, interaction features) on one GPU, one job after another.
# Results go to rerun/. Finished trials and runs are skipped after a restart.
#   bash scripts/run_robustness.sh            full experiments (about 42 GPU-hours on an RTX 3070)
#   bash scripts/run_robustness.sh --smoke    tiny check of all 44 jobs, outputs under smoke/
# The final tables compare with the published main runs, so mc_samples.zip must be unzipped first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ "${1:-}" = "--smoke" ]; then JOBS=smoke_jobs.txt; NEW=smoke; else JOBS=robustness_jobs.txt; NEW=rerun; fi
python make_jobs.py "$@"
while IFS='|' read -r -u 3 ID _ CMD; do
  echo "=== $ID"
  # shellcheck disable=SC2086
  $CMD < /dev/null
done 3< "$JOBS"
python -u analyze_robustness.py --new "$NEW" --out "$NEW/paper_tables/robustness"
echo "ROBUSTNESS EXPERIMENTS COMPLETE: $NEW"
