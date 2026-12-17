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
CUDA_VISIBLE_DEVICES=0 python warm.py beta >logs/warm-beta 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=1 python warm.py risk_iw >logs/warm-risk_iw 2>&1 &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
if [ "$rc" != 0 ]; then exit 1; fi
for mode in beta risk_iw; do
  bash collect.sh "$mode" eval >"logs/warm-eval-$mode" 2>&1
done
echo FINISHED
