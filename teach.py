"""M4 teach-once. Record ONE leader demo (pick a red rock -> drop in the red bin -> back to rest),
then extract the skill and ask Muse Spark for the rule.

  python teach.py              record (window: SPACE teleop on/off, R start/stop recording, Q quit)
  python teach.py --task pour  Game 2 rice pour op1 demos (right leader; R record/save, X throw away, Q quit)
  python teach.py --process    re-process the last recording (no robot)
  add --dry to print the Spark prompt instead of sending it

Start AND end the recording with the arm at rest, out of the top cam view (the first and last frames
are the before/after scene).
"""
import json, sys, time, base64
from pathlib import Path
import cv2, numpy as np
import kin, perceive, brain

HERE = Path(__file__).parent
REC = HERE / "recordings"
J = [f"{j}.pos" for j in kin.JOINTS]
LEADER_PORT, ARM_ID = "/dev/ttyLeaderRight", "thumbi_right"   # follower port: two_arm.PORTS (the old map here was swapped)
WRIST_CAM = "/dev/v4l/by-path/platform-3610000.usb-usb-0:4.1.3:1.0-video-index0"


def _cam(path):
    c = cv2.VideoCapture(path, cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); c.set(3, 640); c.set(4, 480)
    return c


# Recording tasks. 'rock' = the original teach-once demo (processed into skill.json afterwards).
# 'pour' = Game 2 Round 1 rice pour, OPTION 1 (29 Nov user): the RIGHT leader drives the right follower through the whole
# pour (grasp the cylinder with the rice -> to the bowl -> pour -> cup back upright -> arm to rest). Several demos per
# session, each in recordings/pour_op1/demo_HHMMSS; nothing is processed (raw demos for a taught pour skill / ACT later).
TASKS = {
    "rock": dict(dir="", target=1, title="chand teach",
                 rec_msg="RECORDING: pick ONE red rock, drop it in the bin, back to rest, then R"),
    "pour": dict(dir="pour_op1", target=5, title="chand teach: GAME 2 rice pour op1 (right leader)",
                 rec_msg="RECORDING: grasp cup -> over bowl -> pour -> cup back upright -> rest, then R (X = throw away)"),
}


def record(task="rock"):
    """Keys: SPACE teleop on/off, R start/stop (= save) a demo, X throw away (the running demo, or the last saved one),
    Q quit. Video is written while recording (no RAM build-up, no pause when saving)."""
    import shutil
    import tkinter as tk
    from PIL import Image, ImageTk
    from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
    import two_arm
    T = TASKS[task]
    follower = two_arm.connect("right")              # refuses a port <-> calibration mismatch
    if task == "pour":                               # Q / STOP with the cup in the jaws: the arm keeps holding (HOME after)
        follower.config.disable_torque_on_disconnect = False
    leader = SOLeader(SOLeaderTeleopConfig(port=LEADER_PORT, id=ARM_ID))
    leader.connect(calibrate=False)
    top, wrist = _cam(perceive.TOP_CAM), _cam(WRIST_CAM)
    root = tk.Tk(); root.title(T["title"]); panel = tk.Label(root); panel.pack()
    keys = []
    root.bind("<Key>", lambda e: keys.append(e.char.lower() if e.char else ""))
    root.protocol("WM_DELETE_WINDOW", lambda: keys.append("q"))
    teleop, rec, rows = False, False, []
    vw_top = vw_wrist = None
    first = last = None
    msg = "PAUSED: match leader to follower, SPACE. Arm at rest, then R to start recording"
    base = REC / T["dir"] if T["dir"] else REC
    base.mkdir(parents=True, exist_ok=True)
    saved = []                                       # demos saved in this session (X removes the last one)
    out = None
    t0 = None

    def writer(path):
        return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))

    def close_writers():
        nonlocal vw_top, vw_wrist
        for v in (vw_top, vw_wrist):
            if v is not None: v.release()
        vw_top = vw_wrist = None

    try:
        while True:
            act = leader.get_action()
            if teleop:
                follower.send_action(act)
            ok, f = top.read()
            ok2, w = wrist.read()
            obs = follower.get_observation()
            if rec:
                # t, 5 follower joints, gripper measured, gripper commanded, then the 5 leader joint commands
                rows.append([time.time() - t0] + [obs[k] for k in J] + [obs["gripper.pos"], act["gripper.pos"]]
                            + [act[k] for k in J])
                if ok:
                    vw_top.write(f); last = f
                    if first is None: first = f
                if ok2: vw_wrist.write(w)
            view = f.copy() if ok else np.zeros((480, 640, 3), np.uint8)
            wview = cv2.resize(w, (640, 480)) if ok2 else np.zeros((480, 640, 3), np.uint8)
            cv2.putText(wview, "RIGHT WRIST", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            head = f"{'REC %.1fs' % (time.time() - t0) if rec else 'not recording'} | {'teleop' if teleop else 'PAUSED'}"
            if task != "rock":
                head += f" | saved {len(saved)}/{T['target']}"
            cv2.putText(view, head, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if rec else (0, 128, 0), 2)
            cv2.putText(view, msg, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 2)
            view = np.hstack([view, wview])               # top camera | right wrist camera
            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
            panel.configure(image=img); panel.image = img; root.update()
            c = keys.pop(0) if keys else ""
            if c == " ":
                teleop = not teleop; msg = "teleop ON" if teleop else "PAUSED (follower holds)"
            elif c == "r":
                if not rec:
                    out = base / time.strftime("demo_%H%M%S")
                    out.mkdir(parents=True, exist_ok=True)
                    vw_top, vw_wrist = writer(out / "top.avi"), writer(out / "wrist.avi")
                    rec, t0, rows, first, last = True, time.time(), [], None, None
                    msg = T["rec_msg"]
                    print(f"recording {out.name} ...", flush=True)
                else:
                    rec = False
                    close_writers()
                    np.save(out / "joints.npy", np.array(rows))
                    if first is not None:
                        cv2.imwrite(str(out / "top_first.jpg"), first); cv2.imwrite(str(out / "top_last.jpg"), last)
                    json.dump({"task": task, "arm": "right", "steps": len(rows), "duration_s": round(rows[-1][0], 2) if rows else 0,
                               "columns": ["t"] + [f"follower.{k}" for k in J] + ["follower.gripper.pos", "leader.gripper.pos"]
                               + [f"leader.{k}" for k in J], "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                              open(out / "meta.json", "w"), indent=1)
                    saved.append(out)
                    msg = (f"saved {out.name} ({rows[-1][0]:.1f}s)" if rows else f"saved {out.name} (empty)") + \
                          (f" = {len(saved)}/{T['target']}. R = next demo, X = throw it away, Q = quit" if task != "rock"
                           else ". Q to quit, R to redo")
                    print(msg, flush=True)
            elif c == "x" and task != "rock":
                if rec:                                  # throw away the running demo
                    rec = False; close_writers()
                    shutil.rmtree(out, ignore_errors=True)
                    msg = f"THROWN AWAY (running demo {out.name}). R = record again"
                elif saved:                              # throw away the last saved demo
                    gone = saved.pop()
                    shutil.rmtree(gone, ignore_errors=True)
                    msg = f"THROWN AWAY {gone.name}. saved {len(saved)}/{T['target']}. R = record again"
                else:
                    msg = "nothing to throw away"
                print(msg, flush=True)
            elif c == "q":
                break
    finally:
        if rec and out is not None:                       # quit / STOP mid-demo = not a demo
            close_writers(); shutil.rmtree(out, ignore_errors=True)
            print(f"stopped mid-demo -> {out.name} thrown away", flush=True)
        close_writers()
        top.release(); wrist.release()
        try: root.destroy()
        except Exception: pass
        if task != "rock":
            print(f"session end: {len(saved)} demo(s) kept in {base}: {[p.name for p in saved]}", flush=True)
        follower.disconnect(); leader.disconnect()
    return out


def segment(D, gap=4.0, min_s=0.5):
    """Holding = the rock blocks the gripper: measured stays > commanded by `gap`. The longest such
    stretch is the carry. Works whether the gripper starts open or closed.
    D columns: t, 5 joints, gripper(meas), gripper(cmd)."""
    t, g, gc = D[:, 0], D[:, 6], D[:, 7]
    hold = (g - gc) > gap
    best, i = (0, 0), 0
    while i < len(hold):
        if hold[i]:
            j = i
            while j < len(hold) and hold[j]:
                j += 1
            if t[j - 1] - t[i] > t[best[1] - 1] - t[best[0]] if best[1] else True:
                best = (i, j)
            i = j
        else:
            i += 1
    i_closed, i_release = best
    if not i_release or t[i_release - 1] - t[i_closed] < min_s:
        raise RuntimeError("no holding stretch found (gripper never blocked by a rock)")
    i_release -= 1
    i_close = i_closed                    # walk back to where the closing began (gripper still moving down)
    while i_close > 0 and g[i_close - 1] > g[i_close] + 0.05:
        i_close -= 1
    pre = slice(max(0, i_close - 30), i_close)
    g_open = float(np.median(g[pre]))     # opening used just before the grasp
    return dict(g_open=g_open, g_min=float(g[i_closed:i_release].min()), i_close=i_close, i_closed=i_closed,
                i_release=i_release, i_open=i_release)


def process(out, dry=False):
    D = np.load(out / "joints.npy"); t = D[:, 0]; Q = D[:, 1:6]
    seg = segment(D)
    calib = perceive.load_calib()
    before = cv2.imread(str(out / "top_first.jpg")); after = cv2.imread(str(out / "top_last.jpg"))
    rocks_before, bin_mm = perceive.scene(before, calib)
    rocks_after, _ = perceive.scene(after, calib)
    q_grasp = Q[seg["i_close"]]
    tip = kin.fk(q_grasp)
    picked = min(rocks_before, key=lambda r: np.hypot(r["x_mm"] - tip[0, 3], r["y_mm"] - tip[1, 3]))
    off = [float(tip[0, 3] - picked["x_mm"]), float(tip[1, 3] - picked["y_mm"]), float(tip[2, 3] - calib["rock_top_z_mm"])]
    i_pre = int(np.searchsorted(t, t[seg["i_close"]] - 1.0))    # 1 s before closing = approach pose
    drop_tip = kin.fk_xyz(Q[seg["i_release"]])
    # carry waypoints at 5 Hz from 'closed' to release
    idx = np.arange(seg["i_closed"], seg["i_release"] + 1, 6)
    grip_hold = float(np.median(D[seg["i_closed"]:seg["i_release"], 6]))
    skill = {
        "demo": out.name, "duration_s": round(float(t[-1]), 1),
        "picked": {k: picked[k] for k in ("colour", "x_mm", "y_mm", "angle_deg")},
        "grasp": {"q_deg": q_grasp.round(2).tolist(), "tip_mm": tip[:3, 3].round(1).tolist(),
                  "tool_z": tip[:3, 2].round(3).tolist(), "offset_from_rock_top_mm": np.round(off, 1).tolist(),
                  "wrist_roll_minus_rock_angle": round(float(q_grasp[4] - picked["angle_deg"]), 1)},
        "approach_q_deg": Q[i_pre].round(2).tolist(),
        "gripper": {"open": round(seg["g_open"], 1), "closed_on_rock": round(grip_hold, 1),
                    "close_cmd": round(grip_hold - 3, 1)},   # just past the object, not 0 (overload lesson)
        "carry_q_deg": Q[idx].round(2).tolist(),
        "drop_q_deg": Q[seg["i_release"]].round(2).tolist(), "drop_tip_mm": drop_tip.round(1).tolist(),
        "rest_q_deg": Q[-1].round(2).tolist(),
        "segments_s": {k: round(float(t[v]), 2) for k, v in seg.items() if k.startswith("i_")},
        "scene_before": rocks_before, "scene_after": rocks_after, "bin_mm": bin_mm,
    }
    print(json.dumps({k: v for k, v in skill.items() if k not in ("carry_q_deg",)}, indent=1))
    skill["rule"] = ask_rule(skill, before, after, dry)
    json.dump(skill, open(HERE / "skill.json", "w"), indent=1)
    json.dump(skill, open(out / "skill.json", "w"), indent=1)
    print("rule:", json.dumps(skill["rule"], indent=1))
    return skill


def ask_rule(skill, before, after, dry):
    summary = {
        "table_before": [{"id": r["id"], "colour": r["colour"], "x_mm": r["x_mm"], "y_mm": r["y_mm"]} for r in skill["scene_before"]],
        "note": "White objects are also on the table (the colour detector only lists red ones). The red bin is the container.",
        "operator_picked": skill["picked"],
        "released_at_mm": skill["drop_tip_mm"], "red_bin_centre_mm": skill["bin_mm"],
        "red_left_on_table_after": len(skill["scene_after"]),
    }
    sys_p = ("You turn ONE human demonstration of a robot arm into a general sorting rule for a rover that will "
             "repeat the task alone. Reply with ONLY a JSON object: "
             '{"pick": {"colour": "<colour>"}, "place_in": "<container id>", "leave_alone": ["<colour>", ...], '
             '"stop_when": "<condition>", "rule_text": "<one sentence>"}')
    text = [{"type": "text", "text": "Demonstration summary (arm base frame, mm):\n" + json.dumps(summary, indent=1) +
             "\nThe images are the top camera before and after the demo."}]
    content = text
    for im in (before, after):
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])
        content = content + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf).decode()}}]
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": content}]
    if dry:
        brain.chat([{"role": "system", "content": sys_p}, {"role": "user", "content": text[0]["text"] + "\n[+2 images]"}], dry=True)
        return {"pick": {"colour": "red"}, "place_in": "red_bin", "leave_alone": ["white"], "stop_when": "no red left", "rule_text": "(dry run)"}
    try:
        reply = brain.chat(msgs, tag="teach_rule", reasoning_effort="low")
    except Exception as e:  # images not accepted -> text only
        print("image call failed:", e, "-> text only")
        reply = brain.chat([msgs[0], {"role": "user", "content": text[0]["text"]}], tag="teach_rule_text", reasoning_effort="low")
    rule = brain.parse_json(reply)
    rule["source"] = "muse-spark"
    return rule


if __name__ == "__main__":
    dry = "--dry" in sys.argv
    if "--task" in sys.argv:                         # python teach.py --task pour  (raw demos only, no processing)
        task = sys.argv[sys.argv.index("--task") + 1]
        if task not in TASKS:
            raise SystemExit(f"unknown --task {task} (choose {list(TASKS)})")
        if task != "rock":
            record(task); sys.exit(0)
    if "--process" in sys.argv:
        out = sorted(REC.glob("demo_*"))[-1]
    else:
        out = record()
    if out is not None and (out / "joints.npy").exists():
        process(out, dry)
