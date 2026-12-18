#!/bin/bash
#SBATCH -N1
#SBATCH -n1
#SBATCH -c14
#SBATCH -t 02:00:00
#SBATCH -o logs/large-%A-%a.out
set -eu
export ROLLOUT_ROOT=frozen317
bash scale_runtime.sh new large_split.py "$SLURM_ARRAY_TASK_ID"
