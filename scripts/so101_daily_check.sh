#!/usr/bin/env bash
# Daily SO101 rig check after a restart. Read-only: no sudo, no motor writes,
# no torque changes, no calibration. Checks wiring/names, then runs a short
# concurrent read test of all four arms + three cameras + GPU.
#
# Usage: bash ~/so101_daily_check.sh [--seconds N] [--no-cameras]
# Exit code 0 = all PASS, 1 = something failed (see the summary).
set -uo pipefail

rig_dir="/home/thumbi"
rig_seconds=10
rig_cameras=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --seconds) rig_seconds="$2"; shift 2 ;;
        --no-cameras) rig_cameras=0; shift ;;
        -h|--help) sed -n 2,8p "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

rig_report_dir="$rig_dir/so101_daily"
mkdir -p "$rig_report_dir"
rig_report="$rig_report_dir/so101_daily_$(date +%Y%m%d-%H%M%S).json"

rig_fail=0
rig_warn=0
pass() { printf '  \e[32mPASS\e[0m  %s\n' "$1"; }
fail() { printf '  \e[31mFAIL\e[0m  %s\n' "$1"; rig_fail=1; }
warn() { printf '  \e[33mWARN\e[0m  %s\n' "$1"; rig_warn=1; }
skip() { printf '  \e[90mSKIP\e[0m  %s\n' "$1"; }

usb_id() { echo "$(cat "/sys/bus/usb/devices/$1/idVendor" 2>/dev/null):$(cat "/sys/bus/usb/devices/$1/idProduct" 2>/dev/null)"; }

echo "=== SO101 daily rig check  $(date '+%Y-%m-%d %H:%M:%S')  (booted $(uptime -s)) ==="

echo "--- Driver and udev rules"
if grep -q '^ch341 ' /proc/modules; then pass "ch341 driver loaded"; else fail "ch341 driver not loaded (sudo modprobe ch341)"; fi
if cmp -s /etc/udev/rules.d/99-so101-arms.rules "$rig_dir/99-so101-arms.rules"; then
    pass "installed udev rules match $rig_dir/99-so101-arms.rules"
else
    fail "installed udev rules differ from $rig_dir/99-so101-arms.rules (re-run so101_apply_and_check.sh)"
fi

echo "--- Hubs"
if [[ "$(usb_id 1-1)" == "1a86:809d" ]]; then pass "WCH USB-C dock at 1-1"; else fail "WCH USB-C dock missing at 1-1 (check the Orin USB-C data port)"; fi
if [[ $rig_cameras -eq 1 ]]; then
    if [[ -e /sys/bus/usb/devices/1-4.1/idVendor ]]; then pass "UGREEN hub at 1-4.1 ($(usb_id 1-4.1))"; else fail "UGREEN hub missing at 1-4.1"; fi
fi

echo "--- Arms (alias -> expected USB socket)"
declare -A rig_arm_paths=(
    [ttyFollowerLeft]="1-4.4|cable 1, top Orin USB-A beside GPIO"
    [ttyFollowerRight]="1-4.3|cable 2, Orin USB-A below cable 1"
    [ttyLeaderLeft]="1-1.2|cable 3, USB-C dock"
    [ttyLeaderRight]="1-1.3|cable 4, USB-C dock"
)
for rig_alias in ttyFollowerLeft ttyFollowerRight ttyLeaderLeft ttyLeaderRight; do
    rig_expect="${rig_arm_paths[$rig_alias]%%|*}"
    rig_where="${rig_arm_paths[$rig_alias]#*|}"
    if [[ ! -c "/dev/$rig_alias" ]]; then
        fail "/dev/$rig_alias missing — plug in $rig_where"
        continue
    fi
    rig_tty="$(basename "$(readlink -f "/dev/$rig_alias")")"
    rig_actual="$(readlink -f "/sys/class/tty/$rig_tty/device" | grep -o '/1-[0-9.]*:' | tr -d '/:' | head -1)"
    if [[ "$rig_actual" == "$rig_expect" ]]; then
        pass "/dev/$rig_alias -> $rig_tty on $rig_actual ($rig_where)"
    else
        fail "/dev/$rig_alias is on $rig_actual, expected $rig_expect ($rig_where)"
    fi
done

rig_camera_args=()
echo "--- Cameras"
if [[ $rig_cameras -eq 1 ]]; then
    for rig_cam in "left_wrist|4.1.4|UGREEN socket 1" "right_wrist|4.1.3|UGREEN socket 2" "top|4.2|Orin USB-A, direct"; do
        IFS='|' read -r rig_name rig_port rig_where <<< "$rig_cam"
        rig_node="/dev/v4l/by-path/platform-3610000.usb-usb-0:${rig_port}:1.0-video-index0"
        if [[ -c "$rig_node" ]]; then
            pass "$rig_name camera on 1-$rig_port ($rig_where) -> $(basename "$(readlink -f "$rig_node")")"
            rig_camera_args+=(--camera "$rig_node")
        else
            fail "$rig_name camera missing at 1-$rig_port — plug into $rig_where"
        fi
    done
else
    skip "cameras (--no-cameras)"
fi

echo "--- USB power management"
rig_autosuspend="$(cat /sys/module/usbcore/parameters/autosuspend)"
for rig_dev in /sys/bus/usb/devices/*; do
    [[ -e "$rig_dev/idVendor" ]] || continue
    case "$(cat "$rig_dev/idVendor"):$(cat "$rig_dev/idProduct")" in
        1a86:7523|1a86:809d|0c45:6230)
            if [[ "$(cat "$rig_dev/power/control")" != "on" ]]; then
                warn "$(basename "$rig_dev") power/control=$(cat "$rig_dev/power/control") (expected on)"
                rig_pm_bad=1
            fi ;;
    esac
done
[[ -z "${rig_pm_bad:-}" ]] && pass "arm controllers, dock and cameras kept awake (power/control=on; global autosuspend=$rig_autosuspend)"

echo "--- Kernel USB errors since boot"
rig_kernel_errors="$(journalctl -k -b --no-pager 2>/dev/null | grep -Ei 'error -71|error -110|disabled by hub|unable to enumerate|device descriptor read|cannot reset' | tail -5)"
if [[ -z "$rig_kernel_errors" ]]; then
    pass "no USB enumeration/reset errors in this boot's kernel log"
else
    warn "USB errors in kernel log since boot (last 5):"
    sed 's/^/        /' <<< "$rig_kernel_errors"
fi

if [[ $rig_fail -ne 0 ]]; then
    echo
    printf '\e[31mRESULT: FAIL\e[0m — fix the items above before the live test (nothing was opened).\n'
    exit 1
fi

echo "--- Live test: ${rig_seconds}s, arms 60 Hz read-only + $(( ${#rig_camera_args[@]} / 2 )) camera(s) 640x480@30 MJPG + GPU"
bash "$rig_dir/with_jetson_cuda.sh" python "$rig_dir/so101_preflight.py" \
    --seconds "$rig_seconds" --fps 60 \
    "${rig_camera_args[@]}" --width 640 --height 480 --camera-fps 30 --fourcc MJPG \
    --snapshot-dir "$rig_report_dir/latest_frames" \
    --output "$rig_report" > "$rig_report_dir/last_run.log" 2>&1
rig_rc=$?

"$rig_dir/workspaces/lerobot_env/bin/python" -I - "$rig_report" "$rig_rc" <<'EOF'
import json, sys
path, rc = sys.argv[1], int(sys.argv[2])
try:
    r = json.load(open(path))
except (OSError, ValueError) as exc:
    print(f"  \033[31mFAIL\033[0m  no report written (exit {rc}): {exc}; see {path.rsplit('/', 1)[0]}/last_run.log")
    sys.exit(1)
ok = True
def line(good, text):
    global ok
    ok &= good
    tag = "\033[32mPASS" if good else "\033[31mFAIL"
    print(f"  {tag}\033[0m  {text}")
for name, b in r.get("buses", {}).items():
    reopen = r.get("reopen_buses", {}).get(name, {}).get("status")
    detail = f"{b['samples']} reads, {b.get('achieved_hz', '-')} Hz, p95 {b.get('read_p95_ms', '-')} ms, reopen {reopen or 'not run'}"
    if b.get("errors"):
        detail += f" — {b['errors'][0]}"
    temps = [v.get("Present_Temperature") for v in b.get("registers_raw", {}).values()]
    volts = [v.get("Present_Voltage") for v in b.get("registers_raw", {}).values()]
    if temps:
        detail += f", temp max {max(temps)}C, voltage {min(volts)/10:.1f}-{max(volts)/10:.1f}V"
    line(b["status"] == "PASS" and reopen == "PASS", f"{name:15s} {detail}")
for dev, c in r.get("cameras", {}).items():
    name = {"4.1.4": "left_wrist", "4.1.3": "right_wrist", "4.2": "top"}.get(dev.split("usb-0:")[-1].split(":")[0], dev)
    stats = c.get("last_frame_stats", {})
    detail = f"{c['frames']} frames, {c.get('achieved_fps', '-')} FPS"
    if stats:
        detail += f", brightness {stats['mean']}"
    if c.get("error"):
        detail += f" — {c['error']}"
    line(c["status"] == "PASS", f"{name:15s} {detail}")
    if c["status"] == "PASS" and stats and stats["std"] < 3:
        print(f"  \033[33mWARN\033[0m  {name}: image looks blank (lens cap on or covered?)")
line(not r.get("usb_changes"), f"USB stability    {len(r.get('usb_changes', []))} topology changes during the test")
g = r.get("gpu", {})
line(g.get("status") == "PASS", f"GPU              {g.get('name', '-')}, {g.get('error', 'matmul/conv OK')}")
print()
print(f"Report: {path}")
print(f"Snapshots: {path.rsplit('/', 1)[0]}/latest_frames/")
print("\033[32mRESULT: PASS — rig is ready\033[0m" if ok else "\033[31mRESULT: FAIL — see items above\033[0m")
sys.exit(0 if ok else 1)
EOF
rig_summary_rc=$?
[[ $rig_warn -ne 0 && $rig_summary_rc -eq 0 ]] && echo "(warnings above are informational)"
exit $rig_summary_rc
