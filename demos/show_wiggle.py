# Show for the judges: BOTH arms move together in the AIR near their own base (never over the table centre):
# stand up, wave the wrist, twist, look left/right, open/close the gripper, bow, then back to where they started.
# Uses the existing Mover (contact guard, torque caps, tune speed). --dry: print the poses' tip positions only.
import sys, json, threading, time
import numpy as np
sys.path.insert(0, "/home/thumbi/chand")
import execute, kin, two_arm

DRY = "--dry" in sys.argv
REST = json.load(open("/home/thumbi/chand/rest_poses.json"))


def routine(q0):
    """Pose list from this arm's start pose q0. Shoulder/elbow absolute (both arms share their sign); wrist flex,
    roll and pan only wiggle around their own start values."""
    p, wf, rl = q0[0], q0[3], q0[4]
    up = np.array([p, -50.0, 0.0, wf, rl])
    seq = [("stand up", up, None)]
    for _ in range(3):
        seq += [("wave", up + [0, 0, 0, 22, 0], None), ("wave", up + [0, 0, 0, -22, 0], None)]
    seq += [("wave", up, None)]
    for _ in range(2):
        seq += [("twist", up + [0, 0, 0, 0, 40], None), ("twist", up + [0, 0, 0, 0, -40], None)]
    seq += [("twist", up, None)]
    for _ in range(2):
        seq += [("look", up + [18, 0, 0, 0, 0], None), ("look", up + [-18, 0, 0, 0, 0], None)]
    seq += [("look", up, None)]
    seq += [("grip", up, "open"), ("grip", up, "close"), ("grip", up, "open"), ("grip", up, "close")]
    bow = np.array([p, -72.0, 42.0, wf, rl])
    seq += [("bow", bow, None), ("stand up", up, None), ("bow", bow, None), ("stand up", up, None)]
    seq += [("home", q0, None)]
    return seq


def check(name, q0):
    worst = None
    for label, q, _ in routine(q0):
        tip = kin.fk_xyz(np.asarray(q, float)); r = float(np.hypot(*tip[:2]))
        worst = max(worst or 0, r)
        if label in ("stand up", "bow") or worst == r:
            pass
    tips = [kin.fk_xyz(np.asarray(q, float)) for _, q, _ in routine(q0)]
    print(f"{name}: start tip {np.round(kin.fk_xyz(q0), 0).tolist()}  max reach {max(np.hypot(*t[:2]) for t in tips):.0f} mm"
          f"  lowest tip z {min(t[2] for t in tips):.0f} (start {kin.fk_xyz(q0)[2]:.0f})", flush=True)
    return max(np.hypot(*t[:2]) for t in tips) < 260 and min(t[2] for t in tips) >= kin.fk_xyz(q0)[2] - 5


def run(name, mv, q0, g0, errs):
    try:
        for label, q, grip in routine(q0):
            if grip == "open":
                mv.gripper(g0 + 25.0, wait=0.2)
            elif grip == "close":
                mv.gripper(g0, wait=0.2)
            elif label == "home":
                mv.move(q)                          # full settle: the fast setting stopped ~20 deg short of the fold
            else:
                mv.move(q, settle_s=0.05, tol=2.0)
            print(f"  [{name}] {label}", flush=True)
    except Exception as e:
        errs[name] = f"{type(e).__name__}: {e}"
        print(f"  [{name}] STOPPED (holding pose): {errs[name]}", flush=True)


if DRY:
    for a in ("right", "left"):
        print(a, "ok" if check(a, np.array(REST[a], float)) else "REJECT")
    sys.exit()

arms = {}
for a in ("right", "left"):
    f = two_arm.connect(a); execute.smooth_servos(f)
    mv = execute.Mover(f, name=a)
    q0 = mv.read().copy(); g0 = float(mv._obs()["gripper.pos"])
    if not check(a, q0):
        raise SystemExit(f"{a}: routine from this start pose leaves the safe air zone -> not moving")
    arms[a] = (f, mv, q0, g0)
errs = {}
th = [threading.Thread(target=run, args=(a, mv, q0, g0, errs)) for a, (f, mv, q0, g0) in arms.items()]
t0 = time.time()
[t.start() for t in th]; [t.join() for t in th]
print(f"show done in {time.time() - t0:.0f} s; problems: {errs or 'none'}", flush=True)
for a, (f, mv, q0, g0) in arms.items():
    print(a, "end q", np.round(mv.read(), 1).tolist(), "start q", np.round(q0, 1).tolist(), flush=True)
    try:
        f.bus.port_handler.closePort()      # keep torque on: the arm holds its pose
    except Exception:
        pass
