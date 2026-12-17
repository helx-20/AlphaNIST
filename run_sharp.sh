#!/bin/bash
set -eo pipefail
source env317.sh
mkdir -p logs
python -m unittest test_choice test_pilot
python step_train.py --sharp >logs/sharp-train 2>&1
bash collect.sh sharp eval >logs/sharp-eval 2>&1
bash collect.sh sharp_gate eval >logs/sharp-gate-eval 2>&1
python step_report.py --sharp
echo FINISHED
