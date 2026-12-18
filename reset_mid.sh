#!/bin/bash
#SBATCH -N1
#SBATCH -n1
#SBATCH -c14
#SBATCH -t 02:00:00
#SBATCH -o logs/mid-%A-%a.out
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new reset_mid.py "$SLURM_ARRAY_TASK_ID"
