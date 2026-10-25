#!/usr/bin/env bash
# Build torchcodec 0.11.1 for the LeRobot 0.6.1 env against our source-built torch 2.11.0
# and the Orin's system FFmpeg 4.4 (CPU decode). Replaces the PyPI aarch64 wheel, which is
# linked against CUDA 13 (libnvrtc.so.13) and cannot load on JetPack 6 / CUDA 12.6.
# Needs FFmpeg headers first (one-time, matches installed FFmpeg 4.4.2):
#   sudo apt install -y libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
#       libswresample-dev libavfilter-dev libavdevice-dev
set -euo pipefail

ws="/home/thumbi/workspaces"
env_dir="$ws/lerobot_v061_env"
build_dir="$ws/build"
py="$env_dir/bin/python"
uv="/home/thumbi/.local/bin/uv"

for lib in libavcodec libavformat libavutil libswscale libswresample libavfilter libavdevice; do
    pkg-config --exists "$lib" || { echo "Missing FFmpeg headers ($lib). Run the sudo apt command at the top of this script." >&2; exit 2; }
done
echo "FFmpeg headers: libavcodec $(pkg-config --modversion libavcodec)"

if [[ ! -d "$build_dir/torchcodec/.git" ]]; then
    git clone -q --branch v0.11.1 --depth 1 https://github.com/pytorch/torchcodec.git "$build_dir/torchcodec"
fi
VIRTUAL_ENV="$env_dir" "$uv" pip install -q pybind11 "cmake>=3.27,<4.2" ninja

cd "$build_dir/torchcodec"
export PATH="$env_dir/bin:$PATH" ENABLE_CUDA=0 I_CONFIRM_THIS_IS_NOT_A_LICENSE_VIOLATION=1
export TORCHCODEC_CMAKE_BUILD_DIR="$build_dir/torchcodec/build"
"$py" -m pip wheel . --no-build-isolation --no-deps -w "$build_dir/wheels"
VIRTUAL_ENV="$env_dir" "$uv" pip uninstall -q torchcodec
VIRTUAL_ENV="$env_dir" "$uv" pip install -q --no-deps "$build_dir"/wheels/torchcodec-0.11.1*.whl

cd "$ws"
"$py" - <<'EOF'
import glob, subprocess, tempfile, numpy as np, av, torch
from torchcodec.decoders import VideoDecoder
import torchcodec
for so in glob.glob(torchcodec.__path__[0] + "/libtorchcodec_core*.so"):
    deps = subprocess.run(["ldd", so], capture_output=True, text=True).stdout
    assert "not found" not in deps and "nvrtc" not in deps, deps
path = tempfile.mktemp(suffix=".mp4")
with av.open(path, "w") as out:  # encode like LeRobot does (AV1, yuv420p)
    s = out.add_stream("libsvtav1", rate=30); s.width, s.height, s.pix_fmt = 640, 480, "yuv420p"
    for i in range(30):
        frame = np.full((480, 640, 3), i * 8, dtype=np.uint8)
        out.mux(s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
    out.mux(s.encode())
dec = VideoDecoder(path)
print("torchcodec", torchcodec.__version__, "frames", dec.metadata.num_frames, "shape", tuple(dec[10].shape))
from lerobot.datasets.video_utils import decode_video_frames
frames = decode_video_frames(path, [0.0, 0.5], tolerance_s=0.05, backend="torchcodec")
print("LeRobot decode_video_frames (torchcodec):", tuple(frames.shape))
print("TORCHCODEC_PASS")
EOF
