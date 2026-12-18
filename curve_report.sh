#!/bin/bash
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new curve_report.py
sha256sum curve_results.json valid_manifest.json > logs/curve.sha256
echo CURVE_COMPLETE
