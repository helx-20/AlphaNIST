#!/bin/bash
#SBATCH -N1
#SBATCH -n1
#SBATCH -c14
#SBATCH -t 03:00:00
#SBATCH -o logs/clean-%A-%a.out
set -eu
export ROLLOUT_ROOT=frozen317
for i in "$SLURM_ARRAY_TASK_ID" "$((SLURM_ARRAY_TASK_ID+690))"; do
  bash scale_runtime.sh new clean_collect.py "$i"
done
