#!/bin/bash
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new cap_report.py
sha256sum cap_results.json >logs/cap.sha256
echo CAP_COMPLETE
