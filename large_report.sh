#!/bin/bash
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new large_report.py
sha256sum large_results.json >logs/large.sha256
echo LARGE_COMPLETE
