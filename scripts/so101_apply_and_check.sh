#!/usr/bin/env bash
# Run in a normal Orin terminal. Installs reviewed USB naming/power rules,
# retaining a backup, then runs read-only motor diagnostics in lerobot_env.
set -euo pipefail

rig_dir="/home/thumbi"
rig_rules="/etc/udev/rules.d/99-so101-arms.rules"
rig_backup="${rig_rules}.backup-$(date +%Y%m%d-%H%M%S)"
rig_seconds="${1:-90}"
rig_report="${2:-$rig_dir/so101_preflight_latest.json}"

if [[ -e "$rig_rules" ]]; then
    sudo cp -p -- "$rig_rules" "$rig_backup"
    echo "Previous rules backed up to $rig_backup"
fi
sudo install -m 0644 -- "$rig_dir/99-so101-arms.rules" "$rig_rules"
sudo udevadm control --reload-rules
sudo udevadm trigger --action=change --subsystem-match=usb --attr-match=idVendor=1a86 --attr-match=idProduct=809d
sudo udevadm trigger --action=change --subsystem-match=usb --attr-match=idVendor=0c45 --attr-match=idProduct=6230
sudo udevadm trigger --action=change --subsystem-match=tty --sysname-match='ttyCH341USB*'
sudo udevadm settle --timeout=10

for rig_alias in ttyFollowerLeft ttyFollowerRight ttyLeaderLeft ttyLeaderRight; do
    if [[ ! -c "/dev/$rig_alias" ]]; then
        echo "Missing serial device: /dev/$rig_alias. Stop and recheck wiring." >&2
        exit 2
    fi
    ls -l -- "/dev/$rig_alias"
done

exec bash "$rig_dir/with_jetson_cuda.sh" python "$rig_dir/so101_preflight.py" \
    --seconds "$rig_seconds" --fps 60 --output "$rig_report"
