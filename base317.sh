#!/bin/bash
set -eo pipefail
source env317.sh
python -c 'import numpy,mujoco; assert (numpy.__version__,mujoco.__version__)==("2.1.2","3.17.0")'
bash collect.sh base eval >logs/317-eval 2>&1
bash collect.sh base train >logs/317-train 2>&1
python frozen_fit.py >logs/317-fit 2>&1
echo FINISHED
