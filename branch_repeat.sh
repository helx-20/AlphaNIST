#!/bin/bash
set -eo pipefail
source env317.sh
printf "%s\n" N16 N8 N12 N4 USB RJ45 WP DSUB BNC Gs Gm Gl R4 P4 R8 P8 R12 P12 R16 P16 | xargs -P 6 -n 1 python branch_repeat.py
python branch_repeat.py
echo FINISHED
