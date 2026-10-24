#!/bin/bash
set -e

echo "=== 1. CLOCK & POWER STATE ==="
sudo nvpmodel -q | grep "NVPM"
sudo jetson_clocks --show | head -n 4

echo -e "\n=== 2. COMPUTE STACK & ACCELERATION ==="
python3 -c "
import torch
assert torch.cuda.is_available(), 'CUDA NOT AVAILABLE!'
print(f'PyTorch: {torch.__version__}')
print(f'CUDA Device: {torch.cuda.get_device_name(0)}')
print(f'Allocated Memory: {torch.cuda.memory_allocated(0)} bytes')
"

echo -e "\n=== 3. LEROBOT ENTRYPOINTS ==="
which lerobot-find-port
which lerobot-calibrate
which lerobot-teleoperate

echo -e "\n=== 4. SYSTEM PERMISSIONS & BRLTTY ==="
groups | grep -q "dialout" && echo "Group dialout: OK" || echo "Group dialout: MISSING!"
groups | grep -q "video" && echo "Group video: OK" || echo "Group video: MISSING!"
dpkg -l | grep -q brltty && echo "WARNING: brltty is installed!" || echo "brltty: Purged (OK)"

echo -e "\n=== PRE-FLIGHT CHECK PASSED ==="
