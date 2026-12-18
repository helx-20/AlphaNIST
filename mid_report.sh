#!/bin/bash
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new mid_report.py
sha256sum mid_valid.json >logs/mid-valid.sha256
echo MID_COMPLETE
