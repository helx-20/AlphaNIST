#!/bin/bash
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new mid_report.py
sha256sum mid_results.json >logs/mid.sha256
echo MID_COMPLETE
