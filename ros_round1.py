"""Round 1 policy and release evidence for the ROS worker."""
import json
import os
import sys
import threading
import time

import cv2
import numpy as np


class DeliveryFault(RuntimeError):
    """Hold the current pose for operator review."""


def bin_centre(bin_info):
    """Centroid of the observed bin pixels; polygon fallback for older observations."""
    if bin_info.get("predicted"):                     # 28 Nov: clipped bin completed -> the predicted full-bin centre
        return float(bin_info["u"]), float(bin_info["v"])
    mask = bin_info.get("mask")
    if mask is not None:
        y, x = np.nonzero(mask)
        if len(x):
            return float(x.mean()), float(y.mean())
    moments = cv2.moments(np.asarray(bin_info["contour"], np.float32))
    if not moments["m00"]:
        raise ValueError("bin outline has no measurable area")
    return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


def event(kind, **fields):
    print("THUMBI_EVENT " + json.dumps({"kind": kind, "timestamp": time.time(), **fields}, default=str), flush=True)


def select_style(allowed, failed, tried):
    """Select only from the currently feasible styles."""
    order = ("vertical_1", "vertical_2") if failed < 2 else ("tilted", "low_side")
    options = [style for style in order if style in allowed]
    if not options:
        return None
    return min(options, key=lambda style: (tried.get(style, 0), order.index(style)))


def interior_mask(image, bin_info, margin=12):
    x0, y0, x1, y1 = bin_info["box"]
    height, width = image.shape[:2]
    if x0 <= 1 or y0 <= 1 or x1 >= width - 2 or y1 >= height - 2:
        # tests 28 Nov (user: "if you see the bins starting, just assume the centre and drop it"): a bin cut by the image
        # edge is used as seen (visible part, its centre) instead of faulting the delivery
        print("  bin clipped by the image edge -> using the visible part", flush=True)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.asarray(bin_info["contour"], np.int32)], 1)
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*margin+1, 2*margin+1)))
    return mask.astype(bool)


def bin_objects(image, interior, colour):
    """Visual object evidence inside an inset of the bin outline."""
    import perceive
    import sam3_detect

    detections = sam3_detect.segment_many(image, {perceive.G1_PROMPT: perceive.G1_SAM_THRESHOLD})
    if detections is None:
        raise DeliveryFault("SAM unavailable for placement evidence")
    found = []
    for obj in detections.get(perceive.G1_PROMPT, ()):
        mask = obj["mask"].astype(bool)
        area = int(mask.sum())
        if not perceive.G1_OBJ_AREA[0] <= area <= perceive.G1_OBJ_AREA[1]:
            continue
        if np.count_nonzero(mask & interior) < .95*area:
            continue
        label, _ = perceive._lab_colour(image, mask)
        if label == colour:
            y, x = np.nonzero(mask)
            found.append((float(x.mean()), float(y.mean())))
    return found


def new_bin_object(before, after, expected, window=36):
    """Require one new detection near the measured release location."""
    new = [point for point in after if all(np.linalg.norm(np.subtract(point, old)) > 12 for old in before)]
    return bool(len(new) == 1 and np.linalg.norm(np.subtract(new[0], expected)) <= window)   # 28 Nov: np.bool_ failed `is True`


# ---------------------------------------------------------------- approved top-down grasp (user, 2026-11-28 03:09)
# One list of top-view grasps for BOTH the executor (mission.g_rock: vertical_1 = [0], vertical_2 = [1]) and the
# plan image, so the arrows the operator approves are the jaw directions the arm uses.
BGR = {"green": (40, 170, 40), "blue": (220, 90, 30), "red": (40, 40, 210), "yellow": (0, 200, 230)}
MAGENTA = (255, 0, 255)


def top_grasps(obj, cal, jaw_max_mm):
    """Grasp candidates whose jaw opening fits the gripper, best first (same filter as the legacy g_rock)."""
    a2 = np.asarray(cal["A_px_to_mm"], float)[:, :2]
    return [g for g in (obj.get("grasps") or [])
            if np.linalg.norm(a2 @ (np.asarray(g["close_dir_px"], float) * g["width_px"])) <= jaw_max_mm]


def close_dir_mm(grasp, cal):
    n = np.asarray(cal["A_px_to_mm"], float)[:, :2] @ np.asarray(grasp["close_dir_px"], float)
    return n / max(1e-6, float(np.linalg.norm(n)))


def draw_plan(frame, rows, bins, banner=""):
    """The approved picture: per object two opposing arrows on the jaw-closing line of its first clear top grasp,
    the track id, and an X on every bin's centroid (the drop aim). rows: dicts with u, v, tid, grasp|None, note."""
    out = frame.copy()
    for colour, b in bins.items():
        try:
            cx, cy = bin_centre(b)
        except ValueError:
            continue
        c = BGR.get(colour, (255, 255, 255))
        p = (int(round(cx)), int(round(cy)))
        cv2.drawMarker(out, p, c, cv2.MARKER_TILTED_CROSS, 26, 3)
        lbl_ = f"{colour.upper()} {'predicted ' if b.get('predicted') else ''}centre"
        cv2.putText(out, lbl_, (p[0] - 40, p[1] - 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 3)
        cv2.putText(out, lbl_, (p[0] - 40, p[1] - 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
        if b.get("predicted"):
            cv2.polylines(out, [np.asarray(b["contour"], np.int32)], True, c, 1)   # the completed (predicted) outline
    for r in rows:
        g = r.get("grasp")
        if g is not None:
            n = np.asarray(g["close_dir_px"], float); n /= max(1e-6, float(np.linalg.norm(n)))
            c = np.asarray([g["u"], g["v"]], float); half = g["width_px"] / 2
            for s in (1, -1):
                tip, tail = c + s * n * (half + 2), c + s * n * (half + 22)
                cv2.arrowedLine(out, tuple(np.rint(tail).astype(int)), tuple(np.rint(tip).astype(int)), MAGENTA, 2,
                                tipLength=.4)
        else:
            u, v = int(r["u"]), int(r["v"])
            cv2.line(out, (u - 10, v - 10), (u + 10, v + 10), (128, 128, 128), 2)
            cv2.line(out, (u - 10, v + 10), (u + 10, v - 10), (128, 128, 128), 2)
        p = (int(r["u"]), int(r["v"]))
        cv2.circle(out, p, 11, (255, 255, 255) if g is not None else (150, 150, 150), -1)   # grey = no clear top grasp now
        cv2.circle(out, p, 11, (0, 255, 255) if r.get("active") else (0, 0, 0), 2)
        cv2.putText(out, str(r["tid"]), (p[0] - 4 - 4 * (r["tid"] > 9), p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
    if banner:
        cv2.putText(out, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 3)
        cv2.putText(out, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
    return out


def write_jpeg(path, image, quality=85):
    """Atomic: readers never see a half-written file."""
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("jpeg encode failed")
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf.tobytes())
    os.replace(tmp, path)


# ---------------------------------------------------------------- process safety
def busy_devices(paths):
    """{device: [pid, ...]} for devices another process already has open (never open a port held by another
    robot process). Reads /proc only; opens nothing."""
    want = {}
    for p in paths:
        try:
            want[os.path.realpath(p)] = p
        except OSError:
            continue
    held = {}
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    target = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if target in want:
                    held.setdefault(want[target], []).append(int(pid))
        except OSError:
            continue
    return held


def start_control(st, on_stop):
    """ROS server -> worker commands on stdin, one per line: go | pause | stop. EOF (server gone) = stop."""
    def loop():
        for line in sys.stdin:
            cmd = line.strip().lower()
            if cmd == "go":
                st["pause"] = False
                event("phase", phase="started")
            elif cmd == "pause":
                st["pause"] = True
                event("phase", phase="paused")
            elif cmd == "stop":
                on_stop()
        on_stop()

    threading.Thread(target=loop, daemon=True, name="ros-stdin").start()
