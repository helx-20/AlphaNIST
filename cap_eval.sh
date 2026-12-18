#!/bin/bash
#SBATCH -N1
#SBATCH -n1
#SBATCH -c28
#SBATCH -t 02:00:00
#SBATCH -o logs/cap-%A-%a.out
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new cap_eval.py "$SLURM_ARRAY_TASK_ID"
