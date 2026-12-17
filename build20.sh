#!/bin/bash
set -eo pipefail
source env.sh
mkdir -p logs banks20
python -c 'from assembly_policy.sim.tasks import resolve_tasks; print(*resolve_tasks("all20"),sep="\n")' | xargs -P 8 -n 1 bash -c 'python source/scripts/build_banks.py --tasks "$1" --workers 6 --per-family 8 --eval-per-family 4 --out banks20 >"logs/bank-$1" 2>&1' _
