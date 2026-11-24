"""Live test of the ACT policy trained on the right-arm colour-sort demos (2026-11-23).

Model: ~/so101_daily/train_tests/act_v3v4/checkpoints/last (thumbi/r1_right_v3v4, 28 eps, 30k steps). Inputs: 6 joint
positions (degrees) + top + wrist cameras 640x480; output: 100-step chunks of 6 joint targets at 30 Hz.

The demos were recorded with the OLD motor calibration (thumbi_right_motorcal_before_20261122.json). The user's
2026-11-22 recalibration reads the same physical pose 5.5 deg different on shoulder_lift and 8 deg on wrist_flex, and
the gripper differently -> ACT (pure joint space) would aim cm off. So for the run:
  1. at rest, write the OLD calibration to the motors under robot id 'thumbi_right_demo' (so LeRobot does not stop to
     ask for calibration)
  2. lerobot-rollout with the policy: max 5 deg per step, torque stays ON at the end (no collapse)
  3. bring the arm slowly back to its rest pose (old-calibration degrees, read at step 1)
  4. write the CURRENT calibration (thumbi_right) back, so the hybrid stack (two_arm / Mover) is unchanged
Stop: Ctrl+C on this script (arm holds where it is), or the 12 V plug.

  python act_trial.py --duration 45
"""
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--duration", type=float, default=45.0)
ap.add_argument("--policy", default=str(Path.home() / "so101_daily/train_tests/act_v3v4/checkpoints/last/pretrained_model"))
ap.add_argument("--max-step-deg", type=float, default=5.0)
ap.add_argument("--task", default="Colour sort: put a green or yellow object in the bin of the same colour.")
ap.add_argument("--keep-old-cal", action="store_true", help="do not write the current calibration back at the end")
A = ap.parse_args()

E = Path.home() / "workspaces/lerobot_v061_env/bin"
CAL_DIR = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"
OLD = Path.home() / "chand/thumbi_right_motorcal_before_20261122.json"
import two_arm
DEMO_ID, LIVE_ID = "thumbi_right_demo", "thumbi_right"
PORT = two_arm.PORTS["right"][0]          # the ONE arm <-> port map
CAMS = ("{ top: {type: opencv, index_or_path: /dev/v4l/by-path/platform-3610000.usb-usb-0:4.2:1.0-video-index0, width: 640, "
        "height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: "
        "/dev/v4l/by-path/platform-3610000.usb-usb-0:4.1.3:1.0-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG}}")
LOG = Path.home() / "chand/logs/act"; LOG.mkdir(parents=True, exist_ok=True)


def robot(id_):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    r = SO101Follower(SO101FollowerConfig(port=PORT, id=id_, cameras={}, disable_torque_on_disconnect=False))
    r.connect(calibrate=False)
    return r


def write_cal(id_):
    """Write calibration file `id_` into the motors (arm must be at rest: torque goes off for the EEPROM write)."""
    r = robot(id_)
    # the motors on PORT must hold the right arm's live OR demo calibration (a crash mid-trial leaves the demo one);
    # anything else = another arm on this port -> never write the right arm's calibration into it
    now = {m: c.homing_offset for m, c in r.bus.read_calibration().items()}
    known = {k: {m: c["homing_offset"] for m, c in json.loads((CAL_DIR / f"{k}.json").read_text()).items()}
             for k in (LIVE_ID, DEMO_ID) if (CAL_DIR / f"{k}.json").exists()}
    if not any(now == v for v in known.values()):
        r.disconnect()
        raise SystemExit(f"{PORT}: homing offsets {now} match neither {list(known)} -> wrong arm on this port? Not writing.")
    r.bus.disable_torque()
    r.bus.write_calibration(r.calibration)
    ok = r.is_calibrated
    q = r.get_observation()
    r.bus.enable_torque()
    r.disconnect()
    pos = [round(float(q[f"{m}.pos"]), 1) for m in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
    print(f"  motors now on calibration '{id_}' (matches file: {ok}); position {pos}", flush=True)
    return ok, np.array(pos)


def slow_to(id_, target, secs=5.0):
    r = robot(id_)
    q0 = np.array([r.get_observation()[f"{m}.pos"] for m in r.bus.motors], float)
    n = int(secs * 30)
    for k in range(1, n + 1):
        q = q0 + (target - q0) * (k / n)
        r.send_action({f"{m}.pos": float(v) for m, v in zip(r.bus.motors, q)})
        time.sleep(1 / 30)
    time.sleep(0.5)
    r.disconnect()


def main():
    shutil.copy(OLD, CAL_DIR / f"{DEMO_ID}.json")
    print("1) old (demo) calibration onto the motors", flush=True)
    ok, rest_old = write_cal(DEMO_ID)
    if not ok:
        print("STOP: calibration write did not verify"); return
    tag = time.strftime("%H%M%S")
    cmd = [str(E / "lerobot-rollout"), "--strategy.type=base", f"--policy.path={A.policy}", "--robot.type=so101_follower",
           f"--robot.port={PORT}", f"--robot.id={DEMO_ID}", f"--robot.cameras={CAMS}",
           f"--robot.max_relative_target={A.max_step_deg}", "--robot.disable_torque_on_disconnect=false",
           f"--task={A.task}", f"--duration={A.duration}"]
    print(f"2) ACT rollout {A.duration:.0f} s (log logs/act/rollout_{tag}.log)", flush=True)
    try:
        with open(LOG / f"rollout_{tag}.log", "w") as fl:
            subprocess.run(cmd, stdout=fl, stderr=subprocess.STDOUT, check=False)
    except KeyboardInterrupt:
        print("  interrupted: arm holds where it is", flush=True)
    print("3) back to rest", flush=True)
    slow_to(DEMO_ID, rest_old, 5.0)
    if not A.keep_old_cal:
        print("4) current calibration back onto the motors", flush=True)
        write_cal(LIVE_ID)
    print("ACT TRIAL DONE", flush=True)


if __name__ == "__main__":
    main()
