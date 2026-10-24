#!/usr/bin/env bash
# Temporary process-only selection of JetPack's CUDA 12.6 cuBLAS libraries.
# No package installation, deletion, or persistent environment changes.
set -euo pipefail
rig_cublas="/usr/local/cuda/lib64/libcublas.so.12"
rig_cublas_lt="/usr/local/cuda/lib64/libcublasLt.so.12"
[[ -r "$rig_cublas" && -r "$rig_cublas_lt" ]]
export LD_PRELOAD="${rig_cublas_lt}:${rig_cublas}${LD_PRELOAD:+:${LD_PRELOAD}}"
exec /home/thumbi/workspaces/lerobot_env/bin/python /home/thumbi/so101_preflight.py \
    --seconds 90 --fps 60 --output /home/thumbi/so101_preflight_repeat.json
