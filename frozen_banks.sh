#!/bin/bash
set -eo pipefail
source env.sh
export BANK_NAMESPACE=rsi_frozen_v1
mkdir -p logs frozen/banks
printf "%s\n" N4 Gs Gl Gm WP N8 N12 N16 USB RJ45 DSUB BNC R4 P4 R8 P8 R12 P12 R16 P16 | xargs -P 10 -n 1 bash -c 'python source/scripts/build_banks.py --tasks "$1" --workers 6 --per-family 64 --eval-per-family 32 --out frozen/banks >"logs/frozen-$1" 2>&1' _
