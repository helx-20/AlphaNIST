#!/bin/bash
#SBATCH -N1
#SBATCH -n1
#SBATCH -c16
#SBATCH -t 04:00:00
#SBATCH -o logs/fit-%j.out
set -eu
export ROLLOUT_ROOT=frozen317 PYTHONUNBUFFERED=1
bash scale_runtime.sh new scale_audit.py
bash scale_runtime.sh new -c 'import torch; torch.set_num_threads(6); import scale_fit; print(scale_fit.DEVICE); scale_fit.main()'
bash scale_runtime.sh new scale_interval.py
echo FIT_COMPLETE
