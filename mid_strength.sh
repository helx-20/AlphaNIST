#!/bin/bash
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new mid_strength.py
sha256sum mid_strength.json >logs/strength.sha256
echo STRENGTH_COMPLETE
