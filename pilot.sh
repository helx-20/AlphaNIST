#!/bin/bash
set -eo pipefail
source env.sh
mode=$1
run=runs/pilot-$mode
python -m assembly_policy.train --tasks R16 --envs 256 --nthread 16 --iters 40 --save-every 20 --run-dir "$run" --no-eval --full-clock --action-rate-coef 0 --sampler "$mode"
python -m assembly_policy.evaluate --policy "$run/model_000040.pt" --tasks R16 --nthread 16 --out "$run/eval.json"
