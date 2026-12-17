#!/bin/bash
set -eo pipefail
source env317.sh
for split in train eval; do
 printf "%s\n" N16 N8 N12 N4 USB RJ45 WP DSUB BNC Gs Gm Gl R4 P4 R8 P8 R12 P12 R16 P16 | xargs -P 10 -n 1 python steps_collect.py "$split"
done
echo FINISHED
