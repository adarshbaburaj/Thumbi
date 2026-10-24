#!/usr/bin/env bash
# Temporary diagnostic: both leaders on the two-USB-A dock, followers direct.
# Keep the dock awake; do not install or alter arm naming rules during comparison.
set -euo pipefail
rig_hub="/sys/bus/usb/devices/1-1"
if [[ "$(cat "$rig_hub/idVendor")" != "1a86" || "$(cat "$rig_hub/idProduct")" != "809d" ]]; then
    echo "Expected WCH dock not found at the inspected USB-C path; recheck topology." >&2
    exit 2
fi
if [[ ! -e /sys/bus/usb/devices/1-1.2/1-1.2:1.0/tty/ttyCH341USB2 ]]; then
    echo "Left leader USB mapping changed; recheck topology before testing." >&2
    exit 2
fi
if [[ ! -e /sys/bus/usb/devices/1-1.3/1-1.3:1.0/tty/ttyCH341USB3 ]]; then
    echo "Right leader USB mapping changed; recheck topology before testing." >&2
    exit 2
fi
printf 'on\n' | sudo tee "$rig_hub/power/control" >/dev/null
exec bash /home/thumbi/with_jetson_cuda.sh python /home/thumbi/so101_preflight.py \
    --seconds 60 --fps 60 --leader-left /dev/ttyCH341USB2 \
    --leader-right /dev/ttyCH341USB3 --output /home/thumbi/so101_dock_two_arms.json
