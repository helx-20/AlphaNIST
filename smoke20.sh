#!/bin/bash
set -eo pipefail
source env.sh
mode=${1:-risk_iw}
run=runs/shared-$mode
python -m assembly_policy.train --tasks all20 --bank-dir "$PWD/banks20" --envs 128 --nthread 28 --iters 40 --save-every 20 --run-dir "$run" --no-eval --full-clock --action-rate-coef 0 --sampler "$mode"
