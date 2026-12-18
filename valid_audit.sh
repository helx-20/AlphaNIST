#!/bin/bash
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new valid_audit.py
