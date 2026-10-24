#!/usr/bin/env python3
"""SO101 read-only preflight. Run with lerobot_env Python in a normal terminal.

Close other programs using the arm ports first. This sends only motor ping/read
requests. It does not change torque, goals, IDs, limits, or calibration. Opening
the USB serial port still initializes the host's serial connection.

Optional cameras: --camera /dev/video0 --camera /dev/video2.
This checks communication under read traffic, not motor movement or power peaks.
"""

import argparse
import concurrent.futures
import importlib.metadata
import json
import platform
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


PORTS = {
    "follower_left": "/dev/ttyFollowerLeft",
    "follower_right": "/dev/ttyFollowerRight",
    "leader_left": "/dev/ttyLeaderLeft",
    "leader_right": "/dev/ttyLeaderRight",
}
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def usb_snapshot():
    devices = {}
    for path in sorted(Path("/sys/bus/usb/devices").glob("*")):
        if not (path / "idVendor").exists():
            continue
        devices[path.name] = {
            field: read_text(path / field)
            for field in ("idVendor", "idProduct", "product", "speed", "devnum", "power/control")
        }
    return devices


def serial_inventory():
    result = {}
    for path in sorted(Path("/sys/class/tty").glob("*")):
        if path.name.startswith(("ttyCH341USB", "ttyUSB", "ttyACM")):
            result[path.name] = {
                "sysfs_path": str(path.resolve()),
                "device_visible": Path("/dev", path.name).exists(),
            }
    return result


def test_bus(label, port, seconds, fps, close_barrier=None):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    result = {"port": port, "status": "FAIL", "samples": 0, "errors": []}
    if not Path(port).exists():
        result["errors"].append("Device alias missing or hidden by execution sandbox")
        return label, result

    # Block register writes even if a future LeRobot handshake changes behavior.
    class ReadOnlyBus(FeetechMotorsBus):
        def write(self, *args, **kwargs):
            raise RuntimeError("Register writes are forbidden in this diagnostic")

        def sync_write(self, *args, **kwargs):
            raise RuntimeError("Register writes are forbidden in this diagnostic")

    bus = ReadOnlyBus(
        port=port,
        motors={name: Motor(i, "sts3215", MotorNormMode.DEGREES) for i, name in enumerate(JOINTS, 1)},
    )
    timings = []
    try:
        print(f"{label}: checking six motors on {port}", flush=True)
        bus.connect()  # Pings IDs 1..6, checks model and firmware; no configure().
        result["baudrate"] = bus.port_handler.getBaudRate()
        if result["baudrate"] != 1_000_000:
            raise RuntimeError("Expected host baudrate 1000000")
        result["handshake"] = "PASS: expected IDs/models and same firmware within arm"
        result["registers_raw"] = {
            name: {
                register: bus.read(register, name, normalize=False)
                for register in ("Present_Position", "Present_Voltage", "Present_Temperature", "Torque_Enable", "Status")
            }
            for name in JOINTS
        }
        start = time.monotonic()
        deadline = start + seconds
        next_sample = start
        next_progress = start + 15
        while time.monotonic() < deadline:
            tick = time.monotonic()
            positions = bus.sync_read("Present_Position", normalize=False)
            if set(positions) != set(JOINTS):
                raise RuntimeError(f"Incomplete response: {positions}")
            timings.append((time.monotonic() - tick) * 1000)
            result["samples"] += 1
            result["last_positions_raw"] = positions
            if time.monotonic() >= next_progress:
                print(f"{label}: {result['samples']} reads, no errors", flush=True)
                next_progress += 15
            next_sample += 1 / fps
            time.sleep(max(0, next_sample - time.monotonic()))
        elapsed = time.monotonic() - start
        achieved = result["samples"] / elapsed
        result.update({"elapsed_s": round(elapsed, 3), "achieved_hz": round(achieved, 2),
                       "read_p95_ms": round(sorted(timings)[int((len(timings) - 1) * 0.95)], 2),
                       "read_max_ms": round(max(timings), 2)})
        if achieved < fps * 0.95:
            raise RuntimeError(f"Read rate below 95% of requested {fps} Hz")
        result["status"] = "PASS"
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        causes = []
        cause = exc.__cause__
        while cause is not None:
            causes.append(f"{type(cause).__name__}: {cause}")
            cause = cause.__cause__
        if causes:
            result["error_causes"] = causes
    finally:
        # Keep every port open until all steady-state read loops finish. This
        # separates serial-close/USB control traffic from other arms' sampling.
        if close_barrier is not None:
            try:
                close_barrier.wait(timeout=30)
            except threading.BrokenBarrierError:
                pass
        if bus.is_connected:
            try:
                bus.disconnect(disable_torque=False)
            except Exception as exc:
                result["errors"].append(f"Close error: {exc}")
                result["status"] = "FAIL"
    print(f"{label}: {result['status']} ({result['samples']} reads)", flush=True)
    return label, result


def test_camera(device, seconds, fps, width, height, fourcc=None, snapshot_path=None):
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    import cv2

    camera = OpenCVCamera(OpenCVCameraConfig(
        index_or_path=int(device) if device.isdigit() else Path(device),
        fps=fps, width=width, height=height, fourcc=fourcc,
    ))
    result = {"device": device, "status": "FAIL", "frames": 0}
    try:
        print(f"Camera {device}: opening with LeRobot", flush=True)
        camera.connect()
        cap = camera.videocapture
        result["backend"] = cap.getBackendName()
        result["driver"] = "lerobot.cameras.opencv.OpenCVCamera"
        actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        actual_fourcc_name = "".join(chr((actual_fourcc >> (8 * i)) & 255) for i in range(4))
        result["negotiated"] = {"width": cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                                "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                                "fps": cap.get(cv2.CAP_PROP_FPS),
                                "fourcc": actual_fourcc_name}
        if fourcc is not None and actual_fourcc_name != fourcc:
            raise RuntimeError(f"Requested {fourcc}, negotiated {actual_fourcc_name!r}")
        if abs(result["negotiated"]["fps"] - fps) > fps * 1e-3:
            raise RuntimeError(f"Cannot negotiate requested {fps} FPS: {result['negotiated']['fps']}")
        if (result["negotiated"]["width"], result["negotiated"]["height"]) != (width, height):
            raise RuntimeError(f"Cannot negotiate requested {width}x{height} resolution")
        start = time.monotonic()
        next_progress = start + 15
        while time.monotonic() - start < seconds:
            frame = camera.read()
            if frame is None:
                raise RuntimeError("Camera frame read failed")
            result["frames"] += 1
            if result["frames"] == 1:
                result["first_frame_stats"] = {
                    "mean": round(float(frame.mean()), 3), "std": round(float(frame.std()), 3),
                    "min": int(frame.min()), "max": int(frame.max()),
                }
                if snapshot_path is not None:
                    from PIL import Image
                    Image.fromarray(frame).save(snapshot_path)
                    result["snapshot"] = str(snapshot_path)
            if time.monotonic() >= next_progress:
                print(f"Camera {device}: {result['frames']} frames, no errors", flush=True)
                next_progress += 15
        result["last_frame_stats"] = {
            "mean": round(float(frame.mean()), 3), "std": round(float(frame.std()), 3),
            "min": int(frame.min()), "max": int(frame.max()),
        }
        if snapshot_path is not None:
            from PIL import Image
            Image.fromarray(frame).save(snapshot_path)
        result["achieved_fps"] = round(result["frames"] / (time.monotonic() - start), 2)
        result["status"] = "PASS"
        if result["achieved_fps"] < fps * 0.95:
            raise RuntimeError("Camera frame rate below 95% of requested rate")
        if frame.shape[:2] != (height, width):
            raise RuntimeError("Camera negotiated a different resolution")
    except Exception as exc:
        result.update(status="FAIL", error=str(exc))
    finally:
        if camera.is_connected:
            try:
                camera.disconnect()
            except Exception as exc:
                result.update(status="FAIL", error=f"Camera close failed: {exc}")
    print(f"Camera {device}: {result['status']} ({result['frames']} frames)", flush=True)
    return device, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--fps", type=float, default=30, help="Position reads/second per arm")
    parser.add_argument("--camera", action="append", default=[], help="Repeat for each capture device")
    parser.add_argument("--camera-fps", type=float, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fourcc", help="Camera transport format, e.g. MJPG; must be supported by camera")
    parser.add_argument("--snapshot-dir", type=Path, help="Optionally save one RGB image per camera locally")
    parser.add_argument("--inventory-only", action="store_true", help="Skip motor, camera and GPU access")
    parser.add_argument("--output", type=Path, default=Path.home() / "so101_preflight_results.json")
    for label, port in PORTS.items():
        parser.add_argument("--" + label.replace("_", "-"), default=port,
                            help="Override this arm's serial device during topology diagnosis")
    args = parser.parse_args()
    ports = {label: getattr(args, label) for label in PORTS}
    if args.seconds <= 0 or args.fps <= 0 or args.camera_fps <= 0:
        parser.error("Duration and frame rates must be positive")
    if len(set(args.camera)) != len(args.camera):
        parser.error("Camera devices must be distinct")
    if args.fourcc is not None and len(args.fourcc) != 4:
        parser.error("Camera fourcc must contain exactly four characters")
    if args.snapshot_dir is not None:
        args.snapshot_dir.mkdir(parents=True, exist_ok=True)
    existing = [str(Path(p).resolve()) for p in ports.values() if Path(p).exists()]
    if len(existing) != len(set(existing)):
        parser.error("Multiple arm aliases point to the same device; fix udev rules first")
    report = {
        "utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "kernel": platform.release(), "usb_initial": usb_snapshot(), "serial_inventory": serial_inventory(),
        "autosuspend": read_text("/sys/module/usbcore/parameters/autosuspend"),
        "camera_nodes": [str(p) for p in Path("/sys/class/video4linux").glob("*")],
        "requested": {"seconds": args.seconds, "arm_hz": args.fps, "cameras": args.camera, "ports": ports,
                      "camera_fps": args.camera_fps, "camera_width": args.width,
                      "camera_height": args.height, "camera_fourcc": args.fourcc},
        "limitations": "Read traffic only. No motor motion, supply measurements, reconnect or reboot test.",
    }
    check = subprocess.run([__import__("sys").executable, "-m", "pip", "check"],
                           capture_output=True, text=True, timeout=30)
    report["pip_check"] = {"returncode": check.returncode, "output": check.stdout + check.stderr}
    report["versions"] = {}
    for name in ("lerobot", "numpy", "pandas", "deepdiff", "torch", "torchvision", "feetech-servo-sdk"):
        try:
            report["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["versions"][name] = "MISSING"
    failed = False
    if not args.inventory_only:
        stop = threading.Event()
        usb_changes = []

        def watch():
            previous = usb_snapshot()
            while not stop.wait(0.25):
                current = usb_snapshot()
                if current != previous:
                    usb_changes.append({"utc": datetime.now(timezone.utc).isoformat(), "devices": current})
                    previous = current

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4 + len(args.camera)) as pool:
                close_barrier = threading.Barrier(4) if all(Path(p).exists() for p in ports.values()) else None
                buses = [pool.submit(test_bus, label, port, args.seconds, args.fps, close_barrier)
                         for label, port in ports.items()]
                cameras = [pool.submit(test_camera, d, args.seconds, args.camera_fps,
                                       args.width, args.height, args.fourcc,
                                       args.snapshot_dir / f"camera_{i}.png" if args.snapshot_dir else None)
                           for i, d in enumerate(args.camera)]
                report["buses"] = dict(f.result() for f in buses)
                report["cameras"] = dict(f.result() for f in cameras)
                if all(r["status"] == "PASS" for r in report["buses"].values()):
                    print("Checking that all four serial ports can reopen...", flush=True)
                    reopen_barrier = threading.Barrier(4)
                    reopened = [pool.submit(test_bus, label, port, 1.0, 30, reopen_barrier)
                                for label, port in ports.items()]
                    report["reopen_buses"] = dict(f.result() for f in reopened)
        finally:
            stop.set()
            watcher.join(timeout=2)
        report["usb_changes"] = usb_changes
        report["usb_final"] = usb_snapshot()
        failed = bool(usb_changes) or any(r["status"] != "PASS" for r in report["buses"].values())
        failed |= any(r["status"] != "PASS" for r in report["cameras"].values())
        failed |= any(r["status"] != "PASS" for r in report.get("reopen_buses", {}).values())
        report["gpu"] = {}
        try:
            import torch
            available = torch.cuda.is_available()
            report["gpu"] = {"cuda_build": torch.version.cuda, "available": available,
                             "status": "FAIL"}
            if available:
                report["gpu"]["name"] = torch.cuda.get_device_name(0)
                report["gpu"]["memory_free_total_bytes"] = list(torch.cuda.mem_get_info())
                a = torch.ones((128, 128), device="cuda")
                report["gpu"]["elementwise_sum"] = float((a + a).sum().item())
                report["gpu"]["matmul_value"] = float((a @ a)[0, 0].item())
                image = torch.ones((1, 1, 8, 8), device="cuda")
                kernel = torch.ones((1, 1, 3, 3), device="cuda")
                report["gpu"]["conv_value"] = float(torch.nn.functional.conv2d(image, kernel)[0, 0, 0, 0].item())
                report["gpu"]["cudnn_version"] = torch.backends.cudnn.version()
                if (report["gpu"]["matmul_value"] != 128.0
                        or report["gpu"]["conv_value"] != 9.0
                        or report["gpu"]["elementwise_sum"] != 32768.0):
                    raise RuntimeError("GPU computation returned unexpected values")
                report["gpu"]["status"] = "PASS"
        except Exception as exc:
            report["gpu"].update(error=str(exc))
        report["gpu"]["loaded_libraries"] = sorted({
            line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
            if any(s in line for s in ("libcublas", "libnvrtc", "libcudnn", "libcudart"))
        })
        report["communication_result"] = "FAIL" if failed else "PASS"
        report["full_setup_approved"] = False
        report["approval_note"] = "Review package conflicts, GPU, intended cameras, identity/reconnect tests and motion separately."
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report: {args.output}")
    if not args.inventory_only:
        print(f"Communication test: {report['communication_result']}; cameras tested: {len(args.camera)}")
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
