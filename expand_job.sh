#!/bin/bash
#SBATCH -N1
#SBATCH -n1
#SBATCH -c28
#SBATCH -t 02:00:00
#SBATCH -o logs/job-%A-%a.out
set -eu
idx=$((SLURM_ARRAY_TASK_ID+680))
for mode in bank roll;do
  version=old
  if [ "$mode" = roll ];then version=new;fi
  bash scale_runtime.sh "$version" scale_collect.py "$mode" "$idx" shards "$@"
done
