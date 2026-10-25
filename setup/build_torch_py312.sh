#!/usr/bin/env bash
# Build PyTorch 2.11.0 + torchvision 0.26.0 for Python 3.12 on the Jetson AGX Orin,
# matching NVIDIA's Jetson AI Lab cp310 build (JetPack 6.2.3, CUDA 12.6, cuDNN 9.3, sm_87,
# OpenBLAS, no MKLDNN, flash + mem-efficient attention). NCCL off: single-GPU device.
# Installs only into ~/workspaces/lerobot_v061_env; no system packages are changed.
# Log: ~/workspaces/build/build.log   Wheels: ~/workspaces/build/wheels
set -euo pipefail

ws="/home/thumbi/workspaces"
env_dir="$ws/lerobot_v061_env"
build_dir="$ws/build"
wheel_dir="$build_dir/wheels"
uv="/home/thumbi/.local/bin/uv"
mkdir -p "$build_dir" "$wheel_dir"
stage() { echo "STAGE: $* ($(date '+%H:%M:%S'))"; }
trap 'echo "BUILD_FAILED at line $LINENO ($(date "+%H:%M:%S"))"' ERR

stage "recreate clean Python 3.12 env"
rm -rf "$env_dir"
"$uv" venv -q --seed --python 3.12 "$env_dir"
py="$env_dir/bin/python"
"$py" --version
VIRTUAL_ENV="$env_dir" "$uv" pip install -q "cmake>=3.27,<4.2" ninja "numpy==2.2.6" pyyaml \
    "typing_extensions>=4.10" "setuptools>=71,<82" wheel packaging sympy filelock jinja2 networkx fsspec requests six

export CUDA_HOME=/usr/local/cuda
export PATH="$env_dir/bin:$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="8.7"
export USE_CUDA=1 USE_CUDNN=1 USE_CUSPARSELT=0 USE_CUDSS=0 USE_CUFILE=0
export USE_NCCL=0 USE_DISTRIBUTED=1 USE_GLOO=1 USE_MPI=0
export USE_MKLDNN=0 BLAS=OpenBLAS USE_NNPACK=1 USE_XNNPACK=1 USE_PYTORCH_QNNPACK=1 USE_KINETO=1
export USE_FLASH_ATTENTION=1 USE_MEM_EFF_ATTENTION=1
export USE_ROCM=0 USE_XPU=0 BUILD_TEST=0
export MAX_JOBS=8
export PYTORCH_BUILD_VERSION=2.11.0 PYTORCH_BUILD_NUMBER=1

stage "fetch pytorch v2.11.0 (commit 70d99e99)"
if [[ ! -d "$build_dir/pytorch/.git" ]]; then
    git clone -q --branch v2.11.0 --depth 1 --recurse-submodules --shallow-submodules -j 8 \
        https://github.com/pytorch/pytorch.git "$build_dir/pytorch"
fi
[[ "$(git -C "$build_dir/pytorch" rev-parse HEAD)" == 70d99e998b4955e0049d13a98d77ae1b14db1f45 ]]
VIRTUAL_ENV="$env_dir" "$uv" pip install -q -r "$build_dir/pytorch/requirements-build.txt" "cmake>=3.27,<4.2"

stage "build torch wheel (several hours)"
cd "$build_dir/pytorch"
"$py" -m pip wheel . --no-build-isolation --no-deps -w "$wheel_dir"
VIRTUAL_ENV="$env_dir" "$uv" pip install -q "$wheel_dir"/torch-2.11.0-*.whl

stage "fetch torchvision v0.26.0"
if [[ ! -d "$build_dir/vision/.git" ]]; then
    git clone -q --branch v0.26.0 --depth 1 https://github.com/pytorch/vision.git "$build_dir/vision"
fi
stage "build torchvision wheel"
cd "$build_dir/vision"
FORCE_CUDA=1 BUILD_VERSION=0.26.0 "$py" -m pip wheel . --no-build-isolation --no-deps -w "$wheel_dir"
VIRTUAL_ENV="$env_dir" "$uv" pip install -q "$wheel_dir"/torchvision-0.26.0-*.whl

stage "GPU smoke test"
cd "$ws"
"$py" - <<'EOF'
import torch, torchvision, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "arches", torch.cuda.get_arch_list())
assert torch.cuda.is_available() and torch.cuda.get_arch_list() == ["sm_87"]
a = torch.ones((128, 128), device="cuda")
assert (a + a).sum().item() == 32768 and (a @ a)[0, 0].item() == 128
assert F.conv2d(torch.ones(1, 1, 8, 8, device="cuda"), torch.ones(1, 1, 3, 3, device="cuda"))[0, 0, 0, 0].item() == 9
q = torch.randn(1, 8, 128, 64, device="cuda", dtype=torch.float16)
for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION):
    with sdpa_kernel(backend):
        F.scaled_dot_product_attention(q, q, q)
print("torchvision", torchvision.__version__, torchvision.ops.nms(torch.rand(4, 4, device="cuda") * 10, torch.rand(4, device="cuda"), 0.5).device)
libs = sorted({l.split()[-1] for l in open("/proc/self/maps") if "libcu" in l or "libcudnn" in l})
print("CUDA libs:", *libs, sep="\n  ")
assert all(l.startswith(("/usr/local/cuda", "/usr/lib/aarch64-linux-gnu")) for l in libs), "non-system CUDA libs loaded"
print("SMOKE_TEST_PASS")
EOF
echo "BUILD_DONE ($(date '+%H:%M:%S'))"
