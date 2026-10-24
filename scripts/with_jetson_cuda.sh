#!/usr/bin/env bash
# Run a command from lerobot_env with JetPack's tested CUDA 12.6 cuBLAS.
# Example: bash /home/thumbi/with_jetson_cuda.sh python your_script.py
# This changes only the launched process environment, not installed packages.
set -euo pipefail
if [[ $# -eq 0 ]]; then
    echo "Usage: bash /home/thumbi/with_jetson_cuda.sh COMMAND [ARGUMENTS...]" >&2
    exit 2
fi
rig_cublas="/usr/local/cuda/lib64/libcublas.so.12"
rig_cublas_lt="/usr/local/cuda/lib64/libcublasLt.so.12"
[[ -r "$rig_cublas" && -r "$rig_cublas_lt" ]]
export LD_PRELOAD="${rig_cublas_lt}:${rig_cublas}${LD_PRELOAD:+:${LD_PRELOAD}}"
export PATH="/home/thumbi/workspaces/lerobot_env/bin:$PATH"
exec "$@"
