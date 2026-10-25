# LeRobot 0.6.1 on Jetson AGX Orin (JetPack 6.2.3)

LeRobot 0.6.1 needs Python 3.12. JetPack 6 ships Python 3.10, and the official PyTorch aarch64 cp312 wheels
leave out the Orin's `sm_87` (they fail with "no kernel image"). So torch and torchvision are built from source:

1. `bash build_torch_py312.sh`: torch 2.11.0 + torchvision 0.26.0 for py3.12, CUDA 12.6, cuDNN 9.3, sm_87.
   Settings match NVIDIA's Jetson AI Lab cp310 build (same commit, OpenBLAS, flash/mem-efficient attention; NCCL off).
   Takes about 2.5 h on AGX Orin at MAXN. Creates `~/workspaces/lerobot_v061_env`.
2. Install LeRobot pinned to those wheels:
   ```bash
   uv pip install --override overrides.txt -e "lerobot_v061[feetech,core_scripts,training,smolvla,diffusion,peft,async]"
   ```
   `overrides.txt` points `torch` and `torchvision` at the local wheels.
3. `bash build_torchcodec.sh`: the PyPI torchcodec aarch64 wheel links CUDA 13 (`libnvrtc.so.13`), so it is rebuilt
   CPU-only against the system FFmpeg 4.4. Needs the FFmpeg `-dev` packages first (see the top of the script).

Verified: only system CUDA 12.6 / cuDNN 9.3 libraries load, with no pip `nvidia-*` packages present.
