#!/usr/bin/env python3
"""Read camera identities and supported modes from a normal Orin terminal."""
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=15)
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


report = {"utc": datetime.now(timezone.utc).isoformat(), "nodes": []}
for node in sorted(Path("/sys/class/video4linux").glob("video*")):
    device = "/dev/" + node.name
    print(f"Inspecting {device}...", flush=True)
    props = command(["udevadm", "info", "-q", "property", "-p", str(node)])
    properties = dict(line.split("=", 1) for line in props["stdout"].splitlines() if "=" in line)
    info = command(["v4l2-ctl", "-d", device, "--info"])
    modes = command(["v4l2-ctl", "-d", device, "--list-formats-ext"])
    formats = re.findall(r"\[\d+\]: '(.{4})'", modes["stdout"])
    report["nodes"].append({
        "device": device,
        "name": (node / "name").read_text().strip(),
        "sysfs_path": str(node.resolve()),
        "udev": {k: properties.get(k) for k in
                 ("ID_PATH", "ID_SERIAL", "ID_VENDOR_ID", "ID_MODEL_ID", "ID_V4L_PRODUCT", "DEVLINKS")},
        "info": info, "modes": modes, "formats": formats,
        "capture_formats_reported": bool(formats),
    })
output = Path.home() / "so101_camera_inventory.json"
output.write_text(json.dumps(report, indent=2) + "\n")
print(f"Saved {len(report['nodes'])} video-node descriptions to {output}")
