#!/bin/bash
set -eu
D=$PWD/logs/portable
v=$1; shift
export PYTHONHOME=$D/py PYTHONPATH=$D/$v:$D/common:$PWD/source:$PWD PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 ASSEMBLENIST_SDF_PLUGIN=$D/$v/libassemblenist_sdf.so
export PYGLFW_LIBRARY=$D/$v/glfw/x11/libglfw.so
exec "$D/lib/ld-linux-x86-64.so.2" --library-path "$D/lib:$D/common/torch/lib:$D/$v/mujoco" "$D/py/bin/python3.11" "$@"
