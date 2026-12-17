#!/bin/bash
set -eo pipefail
if [ "${ROLLOUT_ROOT:-}" = frozen317 ]; then source env317.sh; else source env.sh; fi
mode=$1
split=$2
mkdir -p logs
printf "%s\n" N4 N8 N12 N16 Gs Gm Gl WP USB RJ45 DSUB BNC R4 P4 R8 P8 R12 P12 R16 P16 | xargs -P 10 -n 1 python frozen_rollout.py "$mode" "$split"
