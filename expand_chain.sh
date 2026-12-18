#!/bin/bash
set -euo pipefail
export ROLLOUT_ROOT=frozen317
job=$(cat logs/expand.id)
[[ "$job" =~ ^[0-9]+$ ]]
test ! -e logs/expand-audit.id
opts=(--parsable -p cnall,cnmix --exclude=ibc13b07n04,ibc11b10n28,ibc11b09n16,ibc11b11n35)
audit=$(sbatch "${opts[@]}" --dependency=afterok:$job -N1 -n1 -c8 -t 02:00:00 -o logs/expand-audit.out --wrap='bash scale_runtime.sh new scale_audit.py --extended' | tee logs/expand-audit.id)
train=$(sbatch "${opts[@]}" --dependency=afterok:$audit --array=12-14 loss_job.sh | tee logs/expand-fit.id)
sbatch "${opts[@]}" --dependency=afterok:$train -N1 -n1 -c8 -t 02:00:00 -o logs/expand-report.out --wrap='bash scale_runtime.sh new curve_report.py --extended && sha256sum extended_results.json extra_manifest.json >logs/expand.sha256 && echo EXPAND_COMPLETE' | tee logs/expand-report.id
cat logs/expand*.id
