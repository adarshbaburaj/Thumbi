# Thumbi — SO101 bimanual rig on Jetson AGX Orin

> These are the rig setup notes from October 2026, written before the robot code. For what Thumbi does now, see the [front page](../README.md).

Four SO101 arms (2 leaders, 2 followers) and three USB cameras (left wrist, right wrist, top)
on an NVIDIA Jetson AGX Orin (JetPack 6.2.3, L4T 36.5.2, CUDA 12.6), using LeRobot 0.4.0.

**Status:** the USB layout with all 7 devices is verified (4 arms at 60 Hz plus 3 cameras at ~29.3 FPS,
640x480 MJPG, 60 s, no USB drops). Calibration, motion, teleoperation and training have **not** been started.
Full details: [`SO101_HANDOVER.txt`](SO101_HANDOVER.txt).

## Daily check (run after every restart)

```bash
bash ~/so101_daily_check.sh             # full check: 4 arms + 3 cameras + GPU (~30 s)
bash ~/so101_daily_check.sh --no-cameras  # arms only
bash ~/so101_daily_check.sh --seconds 30  # longer live test
```

The check is read-only: it needs no sudo and doesn't write to the motors or change torque. It checks the ch341 driver, that the installed
udev rules match, that the hubs are present, that every arm alias is on its expected USB socket, that the camera by-path
links exist, USB power management and kernel USB errors. It then runs a short concurrent test: 60 Hz reads on each arm,
3 cameras at 640x480@30 MJPG, port reopen and GPU, and finally prints PASS/FAIL per device.
Reports go to `~/so101_daily/` and camera snapshots to `~/so101_daily/latest_frames/`.
Exit code 0 means everything passed.

## Layout

| Directory | Contents |
|---|---|
| `scripts/` | Read-only preflight/probe scripts, udev installer, CUDA launcher (`with_jetson_cuda.sh`) |
| `udev/` | `99-so101-arms.rules` (installed, current layout), plus older direct/baseline variants |
| `config/` | `so101_cameras.json`: LeRobot OpenCV camera config using `/dev/v4l/by-path` |
| `reports/` | JSON evidence from each hardware test |
| `docs/` | Detailed handover / audit log |
| `images/` | Camera snapshots from the 7-device test (with lens caps on, then with caps removed) |

## Device names

| Alias | USB path | Physical |
|---|---|---|
| `/dev/ttyFollowerLeft` | 1-4.4 | Orin USB-A (top, beside GPIO) — cable 1 |
| `/dev/ttyFollowerRight` | 1-4.3 | Orin USB-A below it — cable 2 |
| `/dev/ttyLeaderLeft` | 1-1.2 | WCH USB-C dock — cable 3 |
| `/dev/ttyLeaderRight` | 1-1.3 | WCH USB-C dock — cable 4 |

Cameras: wrist cameras are in UGREEN hub sockets 1 (left) and 2 (right); the top camera goes straight into the Orin (1-4.2).
Udev names follow the USB socket, so moving a cable means updating the rules and the camera config.

## Notes

- The scripts reference absolute paths under `/home/thumbi/`; they are copies of the working files on the Orin.
- Run GPU work through `scripts/with_jetson_cuda.sh` (works around the pip cuBLAS 12.9 vs JetPack 12.6 conflict).
- Open items: per-arm calibration, a bimanual SO101 wrapper (LeRobot 0.4.0 only has bimanual SO100),
  Torch 2.11 / torchvision 0.26 are newer than the versions LeRobot declares, and reboot persistence is untested.
