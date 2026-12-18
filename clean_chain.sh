#!/bin/bash
set -euo pipefail
export ROLLOUT_ROOT=frozen317
job=$1
[[ "$job" =~ ^[0-9]+$ ]]
test ! -e logs/clean-audit.id
opts=(--parsable -p cnall,cnmix --exclude=ibc12b09n24,ibc13b07n04,ibc11b10n28,ibc11b09n16,ibc11b11n35)
audit=$(sbatch "${opts[@]}" --dependency=afterok:$job -N1 -n1 -c8 -t 03:00:00 -o logs/clean-audit.out --wrap='bash scale_runtime.sh new clean_audit.py' | tee logs/clean-audit.id)
train=$(sbatch "${opts[@]}" --dependency=afterok:$audit --array=0-5 clean_fit.sh | tee logs/clean-fit.id)
sbatch "${opts[@]}" --dependency=afterok:$train -N1 -n1 -c8 -t 01:00:00 -o logs/clean-report.out --wrap='bash scale_runtime.sh new clean_report.py && sha256sum clean_results.json clean_manifest.json >logs/clean.sha256 && echo CLEAN_COMPLETE' | tee logs/clean-report.id
cat logs/clean*.id
