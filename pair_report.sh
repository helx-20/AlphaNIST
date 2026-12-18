#!/bin/bash
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new pair_report.py
sha256sum pair_results.json > logs/pair.sha256
echo PAIR_COMPLETE
