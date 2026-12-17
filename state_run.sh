#!/bin/bash
set -eo pipefail
source env317.sh
python state_reset.py >logs/state-train 2>&1
bash collect.sh state eval >logs/state-eval 2>&1
echo FINISHED
