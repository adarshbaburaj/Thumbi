#!/bin/bash
echo "=== 1. CLOCK & POWER PROFILE ==="
sudo nvpmodel -q | grep -E "NVPM|MODE"
sudo jetson_clocks --show | head -n 8

echo -e "\n=== 2. COMPUTE STACK ==="
nvcc --version | grep "release"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo -e "\n=== 3. PYTORCH CUDA ACCELERATION ==="
python3 -c "import torch; print(f'PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0)}')"

echo -e "\n=== 4. LEROBOT INSTALLATION ==="
which lerobot-find-port
which lerobot-calibrate
which lerobot-teleoperate

echo -e "\n=== 5. SERIAL GROUPS & BRLTTY ==="
groups | grep -E "dialout|video"
dpkg -l | grep brltty || echo "brltty is completely removed (GOOD)"

echo -e "\n=== HEALTH CHECK COMPLETE ==="
