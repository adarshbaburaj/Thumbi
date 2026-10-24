#!/usr/bin/env bash
# Candidate seven-device layout: followers direct; leaders on USB-C dock;
# two wrist cameras on UGREEN USB-A hub; main camera direct. No arm writes.
set -euo pipefail
rig_left_camera="/dev/v4l/by-path/platform-3610000.usb-usb-0:4.1.4:1.0-video-index0"
rig_right_camera="/dev/v4l/by-path/platform-3610000.usb-usb-0:4.1.3:1.0-video-index0"
rig_top_camera="/dev/v4l/by-path/platform-3610000.usb-usb-0:4.2:1.0-video-index0"
for rig_camera in "$rig_left_camera" "$rig_right_camera" "$rig_top_camera"; do
    if [[ ! -c "$rig_camera" ]]; then
        echo "Expected camera missing at $rig_camera; recheck USB topology." >&2
        exit 2
    fi
done
exec bash /home/thumbi/with_jetson_cuda.sh python /home/thumbi/so101_preflight.py \
    --seconds 60 --fps 60 --leader-left /dev/ttyCH341USB2 --leader-right /dev/ttyCH341USB3 \
    --camera "$rig_left_camera" --camera "$rig_right_camera" --camera "$rig_top_camera" \
    --width 640 --height 480 --camera-fps 30 --fourcc MJPG \
    --snapshot-dir /home/thumbi/so101_camera_frames \
    --output /home/thumbi/so101_seven_devices.json
