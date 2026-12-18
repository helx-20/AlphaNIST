#!/bin/bash
#SBATCH -N1
#SBATCH -n1
#SBATCH -c56
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 12:00:00
#SBATCH -o logs/clean-fit-%A-%a.out
set -eu
export ROLLOUT_ROOT=frozen317 PYTHONUNBUFFERED=1
bash scale_runtime.sh new clean_curve.py "$SLURM_ARRAY_TASK_ID"
