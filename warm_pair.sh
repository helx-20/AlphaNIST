#!/bin/bash
set -eo pipefail
source env317.sh
python - <<'PY'
import mujoco, numpy as np
from frozen_fit import dataset, ROOT
assert str(ROOT) == 'frozen317'
assert (mujoco.__version__, np.__version__) == ('3.17.0','2.1.2')
assert (ROOT/'risk.pt').exists()
for split in ('train','eval'):
    s,t,f,o = dataset(split)
    print(split, o[:,:3].sum(0), 'N16', o[t==14,:3].sum(0))
PY
mkdir -p logs
# Complete and evaluate the proposed method before starting controls.
CUDA_VISIBLE_DEVICES=1 python warm.py risk_iw --threads 22 >logs/warm-risk_iw 2>&1
bash collect.sh risk_iw eval >logs/first-eval-risk_iw 2>&1
python paired.py --method-only
CUDA_VISIBLE_DEVICES=0 python warm.py beta --threads 22 >logs/warm-beta 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=2 python warm.py uniform --threads 22 >logs/warm-uniform 2>&1 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if [ "$rc" != 0 ]; then exit 1; fi
for mode in beta uniform; do
  bash collect.sh "$mode" eval >"logs/warm-eval-$mode" 2>&1
done
python paired.py
echo FINISHED
