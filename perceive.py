"""Chand eyes: top-cam snapshot -> object list.
Hackathon mode (red objects): SAM 3 "small red object" with HSV fallback.  python perceive.py [image.jpg]
Game 1 mode (4 colours, 4 shapes, 2 sizes, 4 bins): detect_g1().        python perceive.py --g1 [image.jpg] [--no-vlm]
(no image = grab from the top cam; --g1 needs llama-server with Qwen3-VL on CHAND_VLM_URL for learned shapes)
"""
import sys, json, cv2, numpy as np

TOP_CAM = "/dev/v4l/by-path/platform-3610000.usb-usb-0:4.2:1.0-video-index0"
MIN_AREA = 400          # px, ignores specks
BIN_ROI = (465, 20, 640, 200)  # x0,y0,x1,y1 px of the red bin in the top cam. Nothing in here is ore.
                               # Re-set this if the bin or the camera moves.


def grab(path=TOP_CAM, warm=15):
    import cams   # always-on cameras (mission): fresh frame from the running thread, no device re-open
    name = cams.by_path(path)
    if name:
        return cams.active().fresh(name)
    c = cv2.VideoCapture(path, cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    c.set(3, 640); c.set(4, 480)
    f = None
    for _ in range(warm):
        ok, f = c.read()
    c.release()
    if f is None:
        raise RuntimeError("top cam read failed")
    return f


def red_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 90, 40), (10, 255, 255)) | cv2.inRange(hsv, (165, 90, 40), (180, 255, 255))
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def shape_of(c, w, h):
    """Rough shape class from the top view (used as the key of the grasp memory)."""
    if max(w, h) / max(1.0, min(w, h)) > 1.6:
        return "long"            # e.g. a cylinder lying down
    n = len(cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True))
    return {4: "square", 5: "pentagon", 6: "hexagon"}.get(n, "round" if n > 6 else f"poly{n}")


_WA = None


def in_work_area(u, v):
    """True if pixel (u, v) is between the two black tape lines (work_area.json); everything counts if no file."""
    global _WA
    if _WA is None:
        import os
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work_area.json")
        _WA = json.load(open(f)) if os.path.exists(f) else {}
    if not _WA:
        return True
    m = _WA.get("inset_px", 6)
    if "poly" in _WA:                                   # tape rectangle corners (current camera)
        return cv2.pointPolygonTest(np.array(_WA["poly"], np.float32), (float(u), float(v)), True) > m
    (a, b), (c, d) = _WA["top_line"], _WA["bottom_line"]
    return a * u + b + m < v < c * u + d - m


def bin_roi():
    """Bin box (x0, y0, x1, y1) in top-cam px: from work_area.json if set, else the old fixed BIN_ROI."""
    in_work_area(0, 0)
    return tuple(_WA["bin_box"]) if _WA and "bin_box" in _WA else BIN_ROI


USE_SAM3 = __import__("os").environ.get("CHAND_NO_SAM3") is None   # Meta SAM 3 for the top camera (local GPU)
LAST_SOURCE = {"detector": "colour"}


def _detect_sam3(img):
    """Objects from SAM 3 masks ("small red object"); each mask must really be red (colour check inside the mask)."""
    import sam3_detect
    res = sam3_detect.segment(img)
    if res is None:
        return None
    red = red_mask(img) > 0
    x0, y0, x1, y1 = bin_roi()
    objs = []
    for r in sorted(res, key=lambda r: -r["score"]):
        m = r["mask"]
        area = int(m.sum())
        if area < MIN_AREA or area > 20000:                       # too small / too big (the bin, the table)
            continue
        if red[m].mean() < 0.35:                                   # SAM found an object, but it is not red
            continue
        cs, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if (x0 <= cx <= x1 and y0 <= cy <= y1) or not in_work_area(cx, cy):
            continue
        if any(np.hypot(o["u"] - cx, o["v"] - cy) < 12 for o in objs):   # duplicate mask of the same object
            continue
        a_long = np.deg2rad(ang if w >= h else ang + 90.0)
        objs.append({"id": f"red_{len(objs)}", "colour": "red", "u": round(cx), "v": round(cy),
                     "angle_deg": round(ang, 1), "size_px": round(max(w, h)), "contour": c, "shape": shape_of(c, w, h),
                     "axis_px": [round(float(np.cos(a_long)), 3), round(float(np.sin(a_long)), 3)],
                     "score": round(r["score"], 2), "detector": "sam3"})
    return objs


def detect(img):
    if USE_SAM3:
        try:
            o = _detect_sam3(img)
            if o is not None:
                LAST_SOURCE["detector"] = "sam3"
                x0, y0, x1, y1 = bin_roi()
                return o, (x0, y0, x1 - x0, y1 - y0)
        except Exception as e:
            print("SAM 3 detection failed, colour fallback:", e, flush=True)
    LAST_SOURCE["detector"] = "colour"
    return _detect_colour(img)


def _detect_colour(img):
    objs = []
    cnts, _ = cv2.findContours(red_mask(img), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x0, y0, x1, y1 = bin_roi()
    bin_box = (x0, y0, x1 - x0, y1 - y0)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        a = cv2.contourArea(c)
        if a < MIN_AREA:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            continue
        if not in_work_area(cx, cy):          # outside the black lines: not our job
            continue
        a_long = np.deg2rad(ang if w >= h else ang + 90.0)          # direction of the object's long side (px)
        objs.append({"id": f"red_{len(objs)}", "colour": "red", "u": round(cx), "v": round(cy),
                     "angle_deg": round(ang, 1), "size_px": round(max(w, h)), "contour": c, "shape": shape_of(c, w, h),
                     "axis_px": [round(float(np.cos(a_long)), 3), round(float(np.sin(a_long)), 3)]})
    return objs, bin_box


def draw(img, objs, bin_box):
    out = img.copy()
    if bin_box:
        x, y, w, h = bin_box
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(out, "red_bin", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    for o in objs:
        cv2.drawContours(out, [o["contour"]], -1, (0, 255, 0), 2)
        cv2.putText(out, o["id"], (o["u"] + 8, o["v"]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


# =====================================================================================================
# Game 1 (Malta, 2026-11-20): all 4 colours, 4 shapes, 2 sizes + the 4 bins.
#   SAM 3 ("toy block on the table") -> one mask per object
#   colour = majority hue inside the mask, size = mask area (> G1_SIZE_SPLIT_PX = large)
#   shape  = learned: Qwen3-VL (llama-server on 127.0.0.1) on a contrast-boosted 3x crop, 4 requests in parallel
#            (fallback when the server is down: contour polygon count, marked "shape_src": "geometry")
#   bins   = big blobs per colour, centre + box every snapshot (they can move in Round 3)
# Benchmarks: ~/thumbi_research/RESEARCH_LOG.md (scatter 2: shape 20/20 with Qwen3-VL-8B, 4.3 s for 20 objects).
# =====================================================================================================
import os
G1_PROMPT = "toy block on the table"
# 2026-11-28 live: a LONE red cylinder scored 0.08 for "toy block on the table" (prompt = blocks; nothing else on the
# table) but 0.53 for "toy" -> a second prompt in the same SAM pass; its masks are only ADDED where no block mask is
# (IoU < 0.3), so every object found before is found exactly as before. Same threshold and all filters still apply.
G1_EXTRA_PROMPT = "toy"
G1_SAM_THRESHOLD = 0.25         # 0.3 dropped a large green cylinder (score 0.32 -> sometimes below) 2026-11-20
G1_BIN_PROMPT, G1_BIN_THRESHOLD = "plastic bin", 0.5    # SAM 3 finds all 4 bins whole (0.87-0.91), even the dark red/blue
G1_BIN_SAM_MIN_AREA = 8000                                # px; a toy block can also score ~0.4 as "plastic bin"
# bin colour from the mean Lab (a*, b*) angle of the mask's not-black pixels (dark bins: HSV hue is noise at V 13-44)
G1_BIN_HUE_DEG = {"red": 25, "yellow": 85, "green": 145, "blue": 280}
# SAM mask area split small/large. 27 Nov Malta: camera ~1.35x higher -> small 545-913 px, large 1047-1334 px (one table,
# 16 objects; was 1700 for small 1000-1430 / large 2000-2400). Provisional 980, set before a run with CHAND_SIZE_SPLIT_PX.
# Areas within +-CHAND_SIZE_BAND_PX of the split are flagged size_uncertain (still labelled by the split; logged, never silent).
G1_SIZE_SPLIT_PX = float(os.environ.get("CHAND_SIZE_SPLIT_PX", "980"))
G1_SIZE_BAND_PX = float(os.environ.get("CHAND_SIZE_BAND_PX", "50"))
G1_ARM_ZONE_V = 70               # objects whose centre is above this image row are arm parts
G1_TABLE_RING_PX = (4, 14)      # ring just outside an object's mask that must be TABLE (white) for the object to be pickable
G1_TABLE_MIN_FRAC = 0.5          # >= this share of the ring (other objects' pixels left out) must be table-white
G1_TABLE_MAX_S = 75              # table = low saturation (pink-white table S 30-46; bin floors S 80-250)
G1_TABLE_MIN_V_REL = 0.55        # ... and brighter than 0.55 x the frame's table brightness (dark red/blue bins V 15-110)
G1_OBJ_AREA = (150, 6000)        # px; bigger = bin, smaller = speck
G1_BIN_MIN_AREA = 5000           # px of one colour in one blob = a bin (dark red/blue bins at the image edge: ~6200-6400 px; 2 touching objects < 4400)
VLM_URL = os.environ.get("CHAND_VLM_URL", "http://127.0.0.1:8090")
# FAST CHECKER (user 2026-11-22): a second, smaller VLM (Qwen3-VL-4B, ~0.25 s/crop) that runs all the time as an
# independent vote next to the 8B: a shape is only trusted when both agree; a disagreement = pause + re-ask both.
FAST_URL = os.environ.get("CHAND_VLM_FAST_URL", "http://127.0.0.1:8091")
SHAPE_MAX_ASKS = int(os.environ.get("CHAND_SHAPE_MAX_ASKS") or 6)   # 13:45 user: more effort before 'other' (was 3)
SHAPES = ("cube", "cylinder", "dodecahedron", "pentagonal prism")   # rulebook "hexagonal prism" = our pentagonal prism
POINTS = {("pentagonal prism", "small"): 5, ("pentagonal prism", "large"): 5, ("dodecahedron", "small"): 3,
          ("dodecahedron", "large"): 4, ("cylinder", "small"): 2, ("cylinder", "large"): 3,
          ("cube", "small"): 1, ("cube", "large"): 2}


def _hue_masks(hsv, s_min=35, v_min=35):
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    ok = (S > s_min) & (V > v_min)
    return {"red": ok & ((H < 8) | (H > 160)), "yellow": ok & (H >= 8) & (H < 35),
            "green": ok & (H >= 35) & (H < 90), "blue": ok & (H >= 95) & (H < 135)}


def colour_of(hsv, mask):
    """Majority colour inside a mask, or None (white / grey object)."""
    votes = {c: int((m & mask).sum()) for c, m in _hue_masks(hsv).items()}
    c = max(votes, key=votes.get)
    return c if votes[c] >= 30 else None


def detect_bins(img):
    """The 4 bins by colour: {colour: {"u","v","box":[x0,y0,x1,y1],"area","contour"}} (biggest blob per colour)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    k = np.ones((9, 9), np.uint8)
    out = {}
    for c, m in _hue_masks(hsv, s_min=60, v_min=15).items():
        m = cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if BIN_INSIDE_LINE:                               # 13:45 user: the 4 bins are ALWAYS inside the black line
            def _in(x_):                                  # (13:40 frame: green 'bin' = cable strip at the top; real red
                bx, by, bw, bh = cv2.boundingRect(x_); mo_ = cv2.moments(x_)   # bin 4284 px, cut by the image bottom)
                if mo_["m00"] <= 0 or cv2.pointPolygonTest(BLACK_LINE_POLY, (mo_["m10"] / mo_["m00"], mo_["m01"] / mo_["m00"]), False) < 0:
                    return False
                bottom = by + bh >= img.shape[0] - 2           # 14:50: red bin only a 16 px strip at the bottom (~1500 px)
                edge = bottom or bx <= 1 or bx + bw >= img.shape[1] - 2
                return cv2.contourArea(x_) >= (BIN_MIN_BOTTOM if bottom and bw >= 2.5 * bh else BIN_MIN_EDGE if edge else BIN_MIN_IN)
            cs = [x for x in cs if _in(x)]
        else:
            cs = [x for x in cs if cv2.contourArea(x) >= G1_BIN_MIN_AREA]
        if BIN_COMPLETE:                                  # 07:50: the dark cable strip above the table read as 'green bin'
            cs = [x for x in cs if cv2.boundingRect(x)[1] + cv2.boundingRect(x)[3] / 2 > BIN_MIN_V]
        if not cs:
            continue
        b = max(cs, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(b)
        mo = cv2.moments(b)
        out[c] = {"u": round(mo["m10"] / mo["m00"]), "v": round(mo["m01"] / mo["m00"]), "box": [x, y, x + w, y + h],
                  "area": int(cv2.contourArea(b)), "contour": cv2.convexHull(b)}
    return out


WRIST_HUE = {"red": [(0, 10)], "yellow": [(14, 35)], "green": [(36, 90)], "blue": [(95, 135)]}   # red: NOT 165-180 =
                                                     # the pink finger grips (H 171-177) seen in every wrist frame


def wrist_object(img, colour, prior=(385, 330), min_area=1200):
    """The target object in a WRIST frame (640x480): blob of its colour nearest `prior` (where a grasped object sits).
    Returns (cx, cy, area) or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.zeros(H.shape, bool)
    for lo, hi in WRIST_HUE.get(colour, []):
        m |= (H >= lo) & (H <= hi)
    m &= (S > 60) & (V > 15)
    k = np.ones((7, 7), np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_area:
            continue
        d = np.hypot(cen[i][0] - prior[0], cen[i][1] - prior[1])
        if best is None or d < best[0]:
            best = (d, float(cen[i][0]), float(cen[i][1]), int(st[i, cv2.CC_STAT_AREA]))
    return None if best is None else best[1:]


def _crop_for_vlm(img, box, pad=10, full=None):
    """Contrast-boosted crop around a 640x480 box. full = the same frame at a higher resolution (top cam 1280x960):
    the crop is then cut from it (more real pixels per object instead of upscaled ones)."""
    x0, y0, x1, y1 = box
    if full is not None and full.shape[1] > img.shape[1]:
        k = full.shape[1] / img.shape[1]
        x0, y0, x1, y1, pad = (int(round(v * k)) for v in (x0, y0, x1, y1, pad))
        img, up = full, 3 / k
    else:
        up = 3
    c = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(l)          # dark blue blocks need the contrast
    c = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return cv2.resize(c, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)


def vlm_up(url=None, timeout=1.0):
    import urllib.request
    try:
        return b"ok" in urllib.request.urlopen((url or VLM_URL) + "/health", timeout=timeout).read()
    except Exception:
        return False


_SHAPE_Q = {   # two wordings that each scored 20/20 on scatter 2 (bench 2026-11-20, ~/thumbi_research/data/vlm_speed)
    "name": "Top-down camera photo of ONE toy block on a plain table. Shapes: {s}, other. Answer with the shape name only.",
    "json": 'Top-down camera photo of ONE toy block on a plain table. Shapes: {s}, other. JSON only: {{"shape":"..."}}'}
_SHAPE_GRAMMAR = {
    "name": "root ::= " + " | ".join(f'"{x}"' for x in SHAPES + ("other",)),
    "json": 'root ::= "{\\"shape\\":\\"" (' + " | ".join(f'"{x}"' for x in SHAPES + ("other",)) + ') "\\"}"'}


def _ask_shape(crop, mode="name", url=None, timeout=20):
    """One VLM call; the grammar forces a valid shape name (no parsing failures, 3-8 output tokens)."""
    import base64, urllib.request
    b64 = base64.b64encode(cv2.imencode(".png", crop)[1].tobytes()).decode()
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        {"type": "text", "text": _SHAPE_Q[mode].format(s=", ".join(SHAPES))}]}],
        "temperature": 0, "max_tokens": 16, "grammar": _SHAPE_GRAMMAR[mode]}
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            (url or VLM_URL) + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}),
            timeout=timeout))
        t = r["choices"][0]["message"]["content"]
        return next((x for x in SHAPES if x in t), "other")
    except Exception:
        return None


WATCH_Q = "Is a robot gripper touching the wall of a plastic bin? Answer yes or no."   # best of 4 wordings tested 2026-11-22
# (bad frame yes, but 3/6 normal frames also yes -> watchdog OFF by default in mission.py)


def vlm_yesno(img, question, url=None, timeout=8):
    """One grammar-constrained yes/no VLM answer on a full frame (watchdog). Returns True / False / None (server)."""
    import base64, urllib.request
    small = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1]))) if img.shape[1] > 640 else img
    b64 = base64.b64encode(cv2.imencode(".jpg", small)[1].tobytes()).decode()
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}, {"type": "text", "text": question}]}],
        "temperature": 0, "max_tokens": 3, "grammar": 'root ::= "yes" | "no"'}
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            (url or VLM_URL) + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}),
            timeout=timeout))
        return r["choices"][0]["message"]["content"].strip().startswith("yes")
    except Exception:
        return None


def confirm_shape(crop):
    """Second opinion during a move: 4 fresh answers (fast 4B x2 wordings, big 8B x2), run in parallel.
    Returns (majority shape or None, votes). A tie or no answers -> None (keep what we had)."""
    from concurrent.futures import ThreadPoolExecutor
    from collections import Counter
    jobs = [(FAST_URL, "name"), (FAST_URL, "json"), (VLM_URL, "name"), (VLM_URL, "json")]
    with ThreadPoolExecutor(4) as ex:
        votes = list(ex.map(lambda j: _ask_shape(crop, j[1], j[0], 8), jobs))
    c = Counter(v for v in votes if v)
    if not c:
        return None, votes
    top = c.most_common(2)
    if len(top) > 1 and top[0][1] == top[1][1]:
        if votes[0] and votes[0] == votes[1]:         # tie: the fast model's two answers decide (more accurate)
            return votes[0], votes
        return None, votes
    return top[0][0], votes


def fast_shape(crop):
    """One fast-model answer (the always-on checker)."""
    return _ask_shape(crop, "name", FAST_URL, 5)


def classify_shapes(crops, url=None, workers=4, timeout=20, vote=False):
    """Learned shape per crop (Qwen3-VL-8B via llama-server, --parallel 4). Returns shape names ("other" if unsure,
    None if the server failed). vote=True asks both wordings and returns "unsure" when they disagree (wrong bin =
    negative points, so an unsure object is better left for a second look)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(c):
        a = _ask_shape(c, "name", url, timeout)
        if not vote or a is None:
            return a
        b = _ask_shape(c, "json", url, timeout)
        return a if b is None or a == b else "unsure"
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, crops))


def _geom_shape(c):
    """Fallback only (no VLM): polygon count of the top-view outline."""
    n = len(cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True))
    return {4: "cube", 5: "pentagonal prism"}.get(n, "cylinder" if n > 8 else "dodecahedron" if n >= 6 else "other")


def _lab_colour(img, mask, lab=None):
    """lab: the image already converted (float32 LAB) - pass it when classifying several masks of one image."""
    if lab is None:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = mask & (lab[..., 0] > 15)
    if sel.sum() < 50:
        return None, None
    ang = float(np.degrees(np.arctan2(lab[..., 2][sel].mean() - 128, lab[..., 1][sel].mean() - 128)) % 360)
    d = {c: min(abs(ang - h), 360 - abs(ang - h)) for c, h in G1_BIN_HUE_DEG.items()}
    c = min(d, key=d.get)
    return (c if d[c] < 35 else None), round(ang)


def _bins_from_sam(img, res):
    """{colour: bin} from SAM 'plastic bin' masks (biggest per colour). bin = u, v (mask centroid), box, area, contour
    (convex hull), mask, src."""
    out = {}
    lab_ = None                                         # 28 Nov (review): LAB once per image, only if a mask needs it
    for r in res or []:
        m = r["mask"]; a = int(m.sum())
        if a < G1_BIN_SAM_MIN_AREA:
            continue
        if BIN_COMPLETE and (r["box"][1] + r["box"][3]) / 2 <= BIN_MIN_V:
            continue                                      # 07:50: never a bin above the table (arm bases / cables)
        if lab_ is None:
            lab_ = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        c, ang = _lab_colour(img, m, lab_)
        if c is None or (c in out and out[c]["area"] >= a):
            continue
        cs, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = cv2.convexHull(max(cs, key=cv2.contourArea))
        ys, xs = np.nonzero(m)
        x, y, w, h = cv2.boundingRect(cnt)
        out[c] = {"u": int(round(xs.mean())), "v": int(round(ys.mean())), "box": [x, y, x + w, y + h], "area": a,
                  "contour": cnt, "mask": m, "src": "sam", "lab_deg": ang, "score": round(r["score"], 2)}
    return out


def table_mask(img, hsv=None):
    """Pixels that look like the white table: low saturation and not dark (relative to this frame's table)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    S, V = hsv[..., 1], hsv[..., 2]
    low = S < G1_TABLE_MAX_S
    ref = float(np.median(V[low])) if low.any() else 160.0
    return low & (V > G1_TABLE_MIN_V_REL * ref)


def on_table(mask, table, others=None):
    """Share of the ring just outside `mask` that is white table. Pixels of other objects (`others`) are left out of
    the ring, so objects touching each other on the table still pass; a bin floor/rim is never an object -> fails."""
    k_in = np.ones((2 * G1_TABLE_RING_PX[0] + 1,) * 2, np.uint8)
    k_out = np.ones((2 * G1_TABLE_RING_PX[1] + 1,) * 2, np.uint8)
    m = mask.astype(np.uint8)
    ring = (cv2.dilate(m, k_out) > 0) & ~(cv2.dilate(m, k_in) > 0)
    if others is not None:
        ring &= ~others
    n = int(ring.sum())
    return float((ring & table).sum()) / n if n else 0.0


GRASP_STEP_DEG = 5
GRASP_TOL_PX = 2.5          # contour points this close to a jaw line count as touching that jaw
GRASP_MIN_SEP_DEG = 25      # top-3 grasps must differ by at least this much in angle


def grasp_candidates(contour, top=3, diagnostics=False):
    """Top-down parallel-jaw grasps from the object's top-view outline (SAM 3 mask contour), no depth needed.
    For every jaw closing direction n (5 deg steps): the two jaw lines touch the outline at its extremes along n;
    each touching set spans an interval along the jaw (t). A grasp is STABLE when the two intervals overlap (flat face
    against flat face, or a corner pressed into the middle of the opposite face) - that is the antipodal condition.
    score = mean touching length / object length along t, x1 if the intervals overlap else x0.3.
    Works for any shape: cube -> across two faces; dodecahedron -> parallel faces; standing cylinder -> any angle;
    pentagonal prism -> a face against the opposite corner.
    Returns up to `top` grasps, best first, >= GRASP_MIN_SEP_DEG apart:
    {u, v (jaw centre px), close_dir_px [dx, dy] (jaw closing direction), width_px, contact_px, stable, score, angle_deg}"""
    pts = np.asarray(contour, float).reshape(-1, 2)
    if len(pts) < 3:
        return []
    # densify the polygon (CHAIN_APPROX_SIMPLE keeps only corners) so contact lengths are measured along faces
    dense = []
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(1, int(np.hypot(*(b - a)) // 2))
        dense.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    P = np.vstack(dense)
    mo = cv2.moments(np.asarray(contour, np.float32).reshape(-1, 1, 2))
    cen = np.array([mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]) if mo["m00"] else P.mean(0)   # the object's centre "dot"
    cands = []
    for th in np.arange(0, 180, GRASP_STEP_DEG):
        n = np.array([np.cos(np.radians(th)), np.sin(np.radians(th))]); t = np.array([-n[1], n[0]])
        pn, pt = P @ n, P @ t
        lo, hi = pn.min(), pn.max()
        A, B = pt[pn <= lo + GRASP_TOL_PX], pt[pn >= hi - GRASP_TOL_PX]
        la, lb = A.max() - A.min(), B.max() - B.min()
        ov_lo, ov_hi = max(A.min(), B.min()), min(A.max(), B.max())
        stable = ov_hi >= ov_lo - 0.5
        span = max(1.0, pt.max() - pt.min())
        score = (la + lb) / 2 / span * (1.0 if stable else 0.3)
        # user 2026-11-22: grasp around the object's CENTRE dot: along the jaws, aim at the centroid (kept inside the
        # stable contact overlap), not at the middle of the contact faces
        tc = float(np.clip(cen @ t, ov_lo, ov_hi)) if stable else float(cen @ t)
        c = n * (lo + hi) / 2 + t * tc
        cands.append({"u": round(float(c[0]), 1), "v": round(float(c[1]), 1), "close_dir_px": [round(float(n[0]), 4), round(float(n[1]), 4)],
                      "width_px": round(float(hi - lo), 1), "contact_px": round(float(max(0.0, ov_hi - ov_lo)), 1),
                      "stable": bool(stable), "score": round(float(score), 3), "angle_deg": int(th)})
        if diagnostics:
            # Silhouette support lines only: these are NOT measured 3D contacts or force closure.
            cands[-1].update(contact_a_px=(n * lo + t * tc).tolist(),
                             contact_b_px=(n * hi + t * tc).tolist(),
                             contact_region_width_px=[float(la), float(lb)],
                             contact_overlap_px=float(max(0.0, ov_hi - ov_lo)),
                             support_normals_px=[(-n).tolist(), n.tolist()],
                             surface_normals_3d=None, jaw_centre_px=c.tolist(),
                             object_outline_angle_deg=float(cv2.minAreaRect(np.asarray(contour, np.float32))[2]),
                             contact_geometry_uncertainty="silhouette only; slopes and contact height unknown")
    sc = np.array([g["score"] for g in cands]); wd = np.array([g["width_px"] for g in cands])
    is_round = bool((sc.max() - sc.min()) < 0.2 * sc.max() and (wd.max() - wd.min()) < 0.15 * wd.max())
    aspect = round(float(wd.max() / max(1.0, wd.min())), 2)   # outline length / width
    for g in cands:
        g["round"] = is_round              # circle-like outline: grasp angle does not matter (use the natural wrist)
        g["aspect"] = aspect
    cands.sort(key=lambda g: (-g["score"], g["width_px"]))
    out = []
    for g in cands:
        if all(min(abs(g["angle_deg"] - o["angle_deg"]), 180 - abs(g["angle_deg"] - o["angle_deg"])) >= GRASP_MIN_SEP_DEG for o in out):
            out.append(g)
        if len(out) == top:
            break
    return out


def segment_g1(img, bins=None, keep_out=None, rejected=None, diagnostics=False):
    """SAM 3 objects for Game 1 WITHOUT shapes: list of {colour, u, v, angle_deg, area_px, size, score, box, contour}.
    One SAM vision pass, two prompts: objects + "plastic bin" (bins from SAM; colour thresholds only fill in a bin SAM
    missed). Objects inside a bin (mask, grown 8 px), cut by the image edge or in the arm zone are dropped.
    Only objects on WHITE TABLE are kept (on_table >= G1_TABLE_MIN_FRAC): an object in or on a bin is never picked,
    even when this frame's bin detection missed the bin. keep_out: extra bool mask (e.g. remembered bin outlines from
    G1World) where nothing is picked. rejected: optional list, gets {u, v, colour, why} for dropped objects (debug).
    Returns (objects, bins)."""
    import sam3_detect
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    many = sam3_detect.segment_many(img, {G1_PROMPT: G1_SAM_THRESHOLD, G1_EXTRA_PROMPT: G1_SAM_THRESHOLD,
                                          G1_BIN_PROMPT: G1_BIN_THRESHOLD}) or {}
    res = list(many.get(G1_PROMPT, []))
    area_ = {}                                          # 28 Nov (review): no mask copies, each area counted once;
    for r_ in many.get(G1_EXTRA_PROMPT, []):            # union = a + b - intersection (same IoU < 0.3 rule, same order)
        m_ = np.asarray(r_["mask"], bool); a_ = np.count_nonzero(m_)
        ok_ = True
        for r0 in res:
            m0 = np.asarray(r0["mask"], bool)
            if id(r0) not in area_:
                area_[id(r0)] = np.count_nonzero(m0)
            inter = np.count_nonzero(m_ & m0)
            if not inter < 0.3 * (a_ + area_[id(r0)] - inter):
                ok_ = False
                break
        if ok_:
            res.append(r_)
    sam_bins = _bins_from_sam(img, many.get(G1_BIN_PROMPT))
    if bins is None:
        bins = detect_bins(img)
    if BIN_INSIDE_LINE:   # 14:50: SAM put the green bin 25 px off (merged a green object) and won over the colour bins
        # (35/35 frames right) -> colour bins first; SAM only for a colour the colour finder missed, inside the black line
        bins = {**{c: b for c, b in sam_bins.items() if c not in bins
                   and cv2.pointPolygonTest(BLACK_LINE_POLY, (float(b["u"]), float(b["v"])), False) >= 0}, **bins}
    else:
        bins = {**{c: b for c, b in bins.items() if c not in sam_bins}, **sam_bins}
    if BIN_COMPLETE:                                     # user 07:48: a bin cut by the image edge -> predict the full bin
        bins = complete_clipped_bins(bins, img.shape[1], img.shape[0])
    in_bin = np.zeros(img.shape[:2], np.uint8)
    for c_, b in bins.items():
        if BIN_REJECT_TIGHT:
            m_ = np.zeros(img.shape[:2], np.uint8)
            sm_ = sam_bins.get(c_)
            if sm_ is not None and "mask" in sm_:
                pts_ = cv2.findNonZero(sm_["mask"].astype(np.uint8))
                if pts_ is not None:
                    cv2.fillPoly(m_, [cv2.convexHull(pts_)], 1)   # the bin + its contents, nothing above the rim
            elif "mask" in b:
                m_ = b["mask"].astype(np.uint8)
            else:
                cv2.drawContours(m_, [np.asarray(b.get("visible_contour", b["contour"]), np.int32)], -1, 1, -1)
            b["reject_mask"] = m_ > 0
            in_bin |= m_
        elif "mask" in b:
            in_bin |= b["mask"].astype(np.uint8)
        else:
            cv2.drawContours(in_bin, [b["contour"]], -1, 1, -1)
    if keep_out is not None:
        in_bin |= keep_out.astype(np.uint8)
    in_bin = cv2.dilate(in_bin, np.ones((17, 17), np.uint8)) > 0
    H, W = img.shape[:2]
    table = table_mask(img, hsv)
    objs_px = np.zeros(img.shape[:2], bool)
    for r in res:
        if G1_OBJ_AREA[0] <= int(r["mask"].sum()) <= G1_OBJ_AREA[1]:
            objs_px |= r["mask"].astype(bool)
    cand = []

    def rej(m, x0, y0, x1, y1, why):
        if rejected is not None:
            rejected.append({"u": (x0 + x1) // 2, "v": (y0 + y1) // 2, "colour": colour_of(hsv, m), "why": why})

    for r in sorted(res, key=lambda r: -r["score"]):
        m = r["mask"]
        a = int(m.sum())
        x0, y0, x1, y1 = [int(v) for v in r["box"]]
        if not (G1_OBJ_AREA[0] <= a <= G1_OBJ_AREA[1]) or (y0 + y1) / 2 < G1_ARM_ZONE_V:
            continue
        if x0 <= 1 or x1 >= W - 2 or y1 >= H - 2:                       # cut by the image edge
            continue
        if (m & in_bin).sum() > 0.3 * a:
            rej(m, x0, y0, x1, y1, "in bin"); continue                 # in (or on the rim of) a bin
        tf = on_table(m, table, objs_px & ~m.astype(bool))
        if tf < G1_TABLE_MIN_FRAC:
            rej(m, x0, y0, x1, y1, f"not on white table ({tf:.2f})"); continue
        col = colour_of(hsv, m)
        if col is None:
            continue
        if COLOUR_STRICT:     # 28 Nov 07:40 (user): the pink grippers were picked as 'red'; white/grey arm parts as red/blue
            mb_ = m.astype(bool)
            hm, sm, vm = hsv[..., 0][mb_], hsv[..., 1][mb_], hsv[..., 2][mb_]
            pink_ = float(((hm >= 150) & (hm <= 178) & (sm >= 80) & (vm >= 170)).mean())
            if col not in ("red", "green", "blue", "yellow") or pink_ > 0.4 or np.median(sm) < 50:
                rej(m, x0, y0, x1, y1, f"not a game colour (pink {pink_:.2f}, sat {np.median(sm):.0f})"); continue
        cs, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if any(np.hypot(o["u"] - cx, o["v"] - cy) < 12 for o in cand):  # duplicate mask
            continue
        cand.append({"colour": col, "u": round(cx), "v": round(cy), "angle_deg": round(ang, 1), "area_px": a,
                     "size": "large" if a > G1_SIZE_SPLIT_PX else "small", "score": round(r["score"], 2),
                     "size_uncertain": bool(abs(a - G1_SIZE_SPLIT_PX) <= G1_SIZE_BAND_PX),
                     "box": [x0, y0, x1, y1], "contour": c, "table_frac": round(tf, 2),
                     "grasps": grasp_candidates(c, diagnostics=diagnostics)})
        if diagnostics:
            cand[-1]["mask"] = m.astype(bool).copy()
    return cand, bins


def detect_g1(img, classify=True, url=None, diagnostics=False):
    """Game 1 scene, one shot: (objects, bins, timing). Objects sorted by points (highest first).
    object = {id, colour, shape, size, points, u, v, angle_deg, area_px, score, shape_src, box, contour}"""
    import time
    t0 = time.time()
    cand, bins = segment_g1(img, diagnostics=diagnostics)
    t_sam = time.time() - t0
    t1 = time.time()
    shapes = classify_shapes([_crop_for_vlm(img, o["box"]) for o in cand], url) if classify and cand and vlm_up(url) \
        else [None] * len(cand)
    for o, sh in zip(cand, shapes):
        o["shape"], o["shape_src"] = (sh, "vlm") if sh else (_geom_shape(o["contour"]), "geometry")
        o["points"] = POINTS.get((o["shape"], o["size"]), 0)
    cand.sort(key=lambda o: (-o["points"], o["v"]))
    for i, o in enumerate(cand):
        o["id"] = f"{o['colour']}_{o['shape'].replace(' ', '_')}_{o['size'][0]}{i}"
    return cand, bins, {"sam_s": round(t_sam, 2), "shape_s": round(time.time() - t1, 2), "total_s": round(time.time() - t0, 2)}


class G1World:
    """Live Game 1 world model for the mission (Round 3: bins and objects move while the arms work).

    A background thread loops: newest top frame -> bins (HSV, ~10 ms) + SAM 3 objects (~0.6 s compiled) -> TRACKS.
    A detection joins the nearest track of the same colour within TRACK_PX (and similar area); otherwise it is a
    new track. Each new track's crop goes to the VLM pool at once (shape vote, ~0.3-0.5 s, 4 in parallel), so the
    arms never wait for shapes, and a shape is asked only ONCE per object, not every frame.
    A track that moved more than MOVED_PX (judge moved it) keeps its shape if the area matches.
    Tracks not seen for LOST_S disappear (picked, binned, or under an arm: `occluded(u, v)` from the mission keeps
    a track alive while an arm hides it). snapshot() never blocks."""
    TRACK_PX = 28
    LOST_S = 2.5
    BIN_LOST_S = 30.0

    def __init__(self, grab, vote=True, url=None, occluded=lambda u, v: False, ignore=lambda u, v: False):
        import threading
        self.grab, self.vote, self.url, self.occluded, self.ignore = grab, vote, url, occluded, ignore
        self.tracks, self.bins, self.next_id = {}, {}, 0
        self.bin_memory = {}       # colour -> last seen bin outline (bool mask): never pick there, even when this frame
                                   # misses the bin (arm over it, dark bin). A new sighting of that colour replaces it.
        self.rejected = []
        self.lock = threading.Lock()
        self.running = False
        self.stats = {"looks": 0, "look_s": 0.0, "vlm_calls": 0, "vlm_s": 0.0}
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(4)                  # = llama-server --parallel 4
        self.vlm_ok = vlm_up(url)
        self.fast_ok = vlm_up(FAST_URL)

    # ---------------------------------------------------------------- classification (VLM pool)
    def _classify(self, tid, crop, mode="name"):
        """mode "name": first answer (fast). Then a second, differently-worded "json" answer on the same crop
        VERIFIES it in the background (queued behind all first answers): agree -> verified; disagree -> shape
        cleared and asked again on a newer frame (max 3 rounds, then "other" = never picked in shape rounds)."""
        import time
        t0 = time.time()
        sh = _ask_shape(crop, mode, self.url)
        with self.lock:
            self.stats["vlm_calls"] += 1; self.stats["vlm_s"] += time.time() - t0
            t = self.tracks.get(tid)
            if t is None:
                return
            if sh is None:                                  # server down -> outline geometry, marked, never verified
                t.update(shape=t["geom"], shape_src="geometry", pending=False)
                return
            if mode == "name":
                t["asks"] += 1
                t.update(shape=sh, shape_src="vlm", verified=False)
                if self.vote:
                    self.pool.submit(self._classify, tid, crop, "json")
                    return                                  # still pending until verified
                t["pending"] = False
            else:
                fs = _ask_shape(crop, "name", FAST_URL) if self.fast_ok else None    # the fast model's own vote
                t["shape_fast"] = fs
                if fs is not None and fs != t["shape"]:
                    self.stats["fast_disagree"] = self.stats.get("fast_disagree", 0) + 1
                first = t["shape"]
                agree = sh == first and fs in (None, first)
                # 2 of 3 agree and the odd one only said "other" (8B's json wording says "other" for dodecahedrons,
                # bench 2026-11-22) -> trusted; a DIFFERENT real shape from any voter -> not trusted, ask again
                two_one = (first == fs and sh == "other") or (sh == fs and first == "other" and fs not in (None, "other"))
                if two_one and fs not in (None, "other"):
                    t["shape"] = fs
                # 4B as TIE-BREAKER (live 17 table: 8B says "pentagonal prism" x2 for the small red dodecahedron, the 4B
                # says dodecahedron x2; bench 2026-11-22: 4B 56/56, 8B 52/56): the 4B asked again with the other
                # wording; if it says the same real shape twice, it wins
                if not two_one and fs not in (None, "other") and fs != first and sh == first:
                    f2 = _ask_shape(crop, "json", FAST_URL)
                    if f2 == fs:
                        t["shape"] = fs; t["shape_src"] = "fast x2 over 8B"; two_one = True
                votes_ = t.setdefault("votes", []); votes_ += [v_ for v_ in (first, sh, fs) if v_ not in (None, "other")]
                if not (agree or (two_one and t["shape"] not in (None, "other"))) and t["asks"] >= 3 and votes_:
                    # 13:45 user: try harder to see it - after 3 rounds take the MAJORITY of every real-shape answer
                    # (8B + 4B, both wordings) if >= 3 votes and >= 60 %; else keep asking up to SHAPE_MAX_ASKS rounds
                    from collections import Counter as _C
                    top_, n_ = _C(votes_).most_common(1)[0]
                    if n_ >= 3 and n_ >= 0.6 * len(votes_):
                        t.update(shape=top_, shape_src=f"majority {n_}/{len(votes_)}"); agree = True
                if agree or (two_one and t["shape"] not in (None, "other")):
                    t["verified"] = True
                elif t["asks"] < SHAPE_MAX_ASKS:
                    t.update(shape=None, shape_src="disagree", verified=False)   # re-asked on the next look
                else:
                    t.update(shape="other", shape_src="unsure x3", verified=False)   # (after SHAPE_MAX_ASKS rounds)
                t["pending"] = False

    # ---------------------------------------------------------------- one look
    def look(self, img=None):
        import time
        t0 = time.time()
        full = self.grab() if img is None else img
        img = full if full.shape[1] <= 640 else cv2.resize(full, (640, int(round(full.shape[0] * 640 / full.shape[1]))), interpolation=cv2.INTER_AREA)
        with self.lock:
            mem = list(self.bin_memory.values())
        keep_out = None
        for m in mem:
            if m.shape == img.shape[:2]:
                keep_out = m.copy() if keep_out is None else (keep_out | m)
        rejected = []
        dets, bins_now = segment_g1(img, keep_out=keep_out, rejected=rejected)
        now = time.time()
        with self.lock:
            self.rejected = rejected
            for c, b in bins_now.items():
                bm = np.zeros(img.shape[:2], np.uint8)
                if b.get("reject_mask") is not None:      # 19:20: remember the TIGHT bin area, not the predicted outline
                    bm = b["reject_mask"].astype(np.uint8)
                elif "mask" in b:
                    bm = b["mask"].astype(np.uint8)
                else:
                    cv2.drawContours(bm, [b["contour"]], -1, 1, -1)
                self.bin_memory[c] = bm > 0
                b["seen"] = now
                old = self.bins.get(c)
                b["moved_px"] = 0.0 if old is None else float(np.hypot(b["u"] - old["u"], b["v"] - old["v"]))
                self.bins[c] = b
            for c in list(self.bins):
                if now - self.bins[c]["seen"] > self.BIN_LOST_S:
                    del self.bins[c]
            used = set()
            for d in sorted(dets, key=lambda d: -d["area_px"]):
                if self.ignore(d["u"], d["v"]):
                    continue                                   # e.g. the object an arm is carrying
                best, bd = None, 1e9
                for tid, t in self.tracks.items():
                    if tid in used or t["colour"] != d["colour"]:
                        continue
                    dist = np.hypot(t["u"] - d["u"], t["v"] - d["v"])
                    if dist < bd:
                        best, bd = tid, dist
                if best is not None and bd <= self.TRACK_PX:
                    t = self.tracks[best]
                elif best is not None and bd <= 4 * self.TRACK_PX and abs(self.tracks[best]["area_px"] - d["area_px"]) < 0.25 * d["area_px"] \
                        and now - self.tracks[best]["seen"] > 0.3:
                    t = self.tracks[best]; t["moved"] = now          # same object, moved by the judge
                else:
                    best = self.next_id; self.next_id += 1
                    t = self.tracks[best] = {"tid": best, "shape": None, "shape_src": None, "pending": False, "asks": 0, "verified": False,
                                             "born": now, "moved": None}
                used.add(best)
                t.update({k: d[k] for k in ("colour", "u", "v", "angle_deg", "area_px", "size", "score", "box", "contour", "grasps")},
                         size_uncertain=d.get("size_uncertain", False), seen=now, geom=_geom_shape(d["contour"]))
                if t["shape"] is None and not t["pending"]:   # new, or the two wordings disagreed
                    t["pending"] = True
                    if self.vlm_ok:
                        self.pool.submit(self._classify, best, _crop_for_vlm(img, d["box"]))   # 640-px crop: 28/28 vs 21-23/28 hi-res (bench 2026-11-22)
                    else:
                        t["shape"], t["shape_src"], t["pending"] = t["geom"], "geometry", False
            for tid in list(self.tracks):
                t = self.tracks[tid]
                if tid not in used and now - t["seen"] > self.LOST_S and not self.occluded(t["u"], t["v"]):
                    del self.tracks[tid]
            self.frame, self.full, self.frame_t = img, full, now
            self.stats["looks"] += 1; self.stats["look_s"] = round(time.time() - t0, 2)

    def forget(self, tid):
        with self.lock:
            self.tracks.pop(tid, None)

    def snapshot(self):
        """(objects, bins): copies. object = track + points + id (tracks keep their tid across frames)."""
        with self.lock:
            objs = []
            for t in self.tracks.values():
                o = {k: v for k, v in t.items() if k != "contour"}
                o["contour"] = t["contour"]
                if DODECA_OUTLINE and t.get("shape") == "pentagonal prism" and dodeca_outline(t["contour"]):
                    o["shape"] = "dodecahedron"; o["shape_src"] = "outline (VLM said prism)"
                    if not t.get("outline_said"):
                        t["outline_said"] = True
                        print(f"  SHAPE FIX: t{t['tid']} {t['colour']} {t['size']}: VLM said pentagonal prism, outline is a "
                              f"dodecahedron (round, >= 6 corners) -> dodecahedron", flush=True)
                o["points"] = POINTS.get((o["shape"], t["size"]), 0) if o["shape"] else 0
                o["id"] = f"t{t['tid']}_{t['colour']}_{(o['shape'] or '?').replace(' ', '_')}_{t['size'][0]}"
                objs.append(o)
            return objs, {c: dict(b) for c, b in self.bins.items()}

    def pending(self):
        with self.lock:
            return sum(1 for t in self.tracks.values() if t["pending"] and t["shape"] is None)

    def start(self, min_period=1.0, busy_vlm=6):
        """min_period: at most one SAM look per second (SAM and the VLM share the GPU: looking flat out made the first
        20 shapes take 23 s instead of ~10). While more than busy_vlm shapes are queued (start of a round), looks
        wait, so the VLM gets the GPU."""
        import threading, time
        self.running = True

        def loop():
            while self.running:
                t0 = time.time()
                try:
                    self.look()
                except Exception as e:
                    print("G1World look failed:", e, flush=True)
                while self.running and (time.time() - t0 < min_period or self.pending() > busy_vlm):
                    time.sleep(0.05)
        threading.Thread(target=loop, daemon=True).start()
        return self

    def stop(self):
        self.running = False
        self.pool.shutdown(wait=False, cancel_futures=True)


BGR = {"red": (40, 40, 220), "green": (60, 180, 60), "blue": (200, 90, 30), "yellow": (40, 210, 230)}


def draw_g1(img, objs, bins):
    out = img.copy()
    for c, b in bins.items():
        cv2.drawContours(out, [b["contour"]], -1, BGR[c], 2)
        cv2.putText(out, f"{c} bin", (b["u"] - 25, b["v"]), 0, 0.5, (0, 0, 0), 2)
    for o in objs:
        cv2.drawContours(out, [o["contour"]], -1, (255, 255, 255), 1)
        t = f"{o['shape'][:4]} {o['size'][0].upper()} {o['points']}p" + ("" if o["shape_src"] == "vlm" else "?")
        cv2.putText(out, t, (o["box"][0], o["box"][1] - 3), 0, 0.38, (0, 0, 0), 2)
        cv2.putText(out, t, (o["box"][0], o["box"][1] - 3), 0, 0.38, BGR[o["colour"]], 1)
    return out


def g1_table(objs, bins, timing, calib=None):
    lines = [f"{'id':34s} {'colour':7s} {'shape':17s} {'size':6s} pts   u    v   angle" + ("   x_mm  y_mm" if calib else "")]
    for o in objs:
        l = f"{o['id']:34s} {o['colour']:7s} {o['shape']:17s} {o['size']:6s} {o['points']:3d} {o['u']:4d} {o['v']:4d} {o['angle_deg']:6.1f}"
        if calib:
            x, y = to_mm(o["u"], o["v"], calib)
            l += f" {x:6.0f} {y:5.0f}"
        lines.append(l + ("" if o["shape_src"] == "vlm" else "  (shape from geometry)"))
    lines.append("bins: " + ", ".join(f"{c} ({b['u']},{b['v']})" for c, b in bins.items()) + f"   missing: {[c for c in BGR if c not in bins]}")
    lines.append(f"time: SAM {timing['sam_s']} s, shapes {timing['shape_s']} s, total {timing['total_s']} s")
    return "\n".join(lines)


if __name__ == "__main__":
    if "--g1" in sys.argv:          # Game 1: python perceive.py --g1 [image.jpg] [--no-vlm]
        a = [x for x in sys.argv[1:] if not x.startswith("--")]
        img = cv2.imread(a[0]) if a else grab()
        objs, bins, timing = detect_g1(img, classify="--no-vlm" not in sys.argv)
        print(g1_table(objs, bins, timing))
        import time as _t
        f = f"snapshots/g1_{_t.strftime('%H%M%S')}.jpg"
        cv2.imwrite(f, draw_g1(img, objs, bins)); cv2.imwrite("snapshots/g1_last.jpg", draw_g1(img, objs, bins)); print("saved", f)
        sys.exit(0)
    img = cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else grab()
    objs, bin_box = detect(img)
    cv2.imwrite("snapshots/perceive_last.jpg", draw(img, objs, bin_box))
    print(json.dumps({"red_bin_px": bin_box,
                      "objects": [{k: v for k, v in o.items() if k != "contour"} for o in objs]}, indent=1))


# ---- pixels -> arm mm (calib.json from calibrate.py) ----
def load_calib(path="calib.json"):
    return json.load(open(path))


def to_mm(u, v, calib):
    A = np.asarray(calib["A_px_to_mm"])
    return (A @ np.array([u, v, 1.0])).tolist()


# ---------------------------------------------------------------- 3D camera model (selfcal --heights, 2026-11-22)
# The flat calibration (A_px_to_mm) is only right at ONE height (the resting cube's top). The top camera looks down at
# an angle, so anything higher (a tall object's top, the gripper over a bin at 135-160 mm, a bin rim at 100 mm) shows
# up shifted. P_mm_to_px is a full projective camera (3x4, DLT) in the ARM's base frame, fitted from the calibration
# cube at several heights; to_mm_z() intersects a pixel's ray with a horizontal plane at height z (arm frame, mm).

def fit_dlt(xyz, uv):
    """3x4 projection from >= 6 3D<->pixel pairs (normalised DLT). Returns (P, reprojection errors px)."""
    X = np.asarray(xyz, float); U = np.asarray(uv, float)
    mx, sx = X.mean(0), np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()) / np.sqrt(3)
    mu, su = U.mean(0), np.sqrt(((U - U.mean(0)) ** 2).sum(1).mean()) / np.sqrt(2)
    T3 = np.diag([1 / sx] * 3 + [1.0]); T3[:3, 3] = -mx / sx
    T2 = np.diag([1 / su] * 2 + [1.0]); T2[:2, 2] = -mu / su
    Xn = (T3 @ np.c_[X, np.ones(len(X))].T).T; Un = (T2 @ np.c_[U, np.ones(len(U))].T).T
    rows = []
    for (x, y, z, w), (u, v, _) in zip(Xn, Un):
        rows.append([x, y, z, w, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u * w])
        rows.append([0, 0, 0, 0, x, y, z, w, -v * x, -v * y, -v * z, -v * w])
    Pn = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 4)
    P = np.linalg.inv(T2) @ Pn @ T3
    P /= np.linalg.norm(P[2, :3])
    return P, np.linalg.norm(project(P, X) - U, axis=1)


def project(P, xyz):
    X = np.c_[np.atleast_2d(np.asarray(xyz, float)), np.ones(len(np.atleast_2d(xyz)))]
    h = (np.asarray(P) @ X.T).T
    return h[:, :2] / h[:, 2:3]


def fit_camera_centre(flat_xy, xyz, z0, cam_z=None):
    """CAMERA-CENTRE model (2026-11-22, 3 unknowns instead of DLT's 11): the flat calibration is exact on the plane
    z0; a point at height z appears where the ray from the camera centre C through it meets that plane, so
        X_xy - f = (z - z0) (a - k f),   a = k C_xy,  k = 1 / (C_z - z0)        (linear in a, k)
    cam_z (arm frame mm) known -> k is known and only C_xy is fitted (much more stable with few points).
    Returns C = [x, y, z] in the arm frame, mm."""
    F = np.asarray(flat_xy, float); X = np.asarray(xyz, float)
    A, b = [], []
    for f, x in zip(F, X):
        dz = x[2] - z0
        if cam_z is None:
            A += [[dz, 0, -dz * f[0]], [0, dz, -dz * f[1]]]; b += [x[0] - f[0], x[1] - f[1]]
        else:
            k = 1.0 / (cam_z - z0)
            A += [[dz, 0], [0, dz]]; b += [x[0] - f[0] + dz * k * f[0], x[1] - f[1] + dz * k * f[1]]
    sol = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    if cam_z is None:
        ax, ay, k = sol
        return [float(ax / k), float(ay / k), float(z0 + 1 / k)]
    k = 1.0 / (cam_z - z0)
    return [float(sol[0] / k), float(sol[1] / k), float(cam_z)]


def camera_correct(f_xy, z, C, z0):
    """Flat-calibration xy (exact at z0) of a point that is really at height z -> its true xy (camera-centre model)."""
    C = np.asarray(C, float); f = np.asarray(f_xy, float)
    return (C[:2] + (f - C[:2]) * (C[2] - z) / (C[2] - z0)).tolist()


def to_mm_z(u, v, z, calib):
    """to_mm_z_base + the self-maintained correction calib['auto_corr'] (autocal.py, fitted from the mission's own picks)."""
    xy = to_mm_z_base(u, v, z, calib)
    C = calib.get("auto_corr")
    if C is None:
        return xy
    C = np.asarray(C, float)
    return (C @ np.array([xy[0], xy[1], 1.0])).tolist()


def to_mm_z_base(u, v, z, calib):
    """Pixel -> arm (x, y) mm on the horizontal plane at height z (arm frame mm). Uses the 3D model when the arm has
    one (full DLT P_mm_to_px, else the camera-centre model camera_mm), else the flat calibration (which is only exact
    at the resting cube's top height)."""
    P = calib.get("P_mm_to_px")
    if calib.get("camera_mm") is not None:          # preferred: 3 parameters, robust with few lifted points
        return camera_correct(to_mm(u, v, calib), z, calib["camera_mm"], calib["rock_top_z_mm"])
    if P is None:
        return to_mm(u, v, calib)
    P = np.asarray(P, float)
    # [u, v, 1] ~ P [x, y, z, 1]  ->  2 linear equations in x, y
    M = np.array([[P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]], [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]]])
    b = -np.array([P[0, 2] * z + P[0, 3] - u * (P[2, 2] * z + P[2, 3]), P[1, 2] * z + P[1, 3] - v * (P[2, 2] * z + P[2, 3])])
    return np.linalg.solve(M, b).tolist()


def scene(img, calib):
    """Object list in arm mm, for the brain/executor. Bin centre in mm too."""
    objs, bin_box = detect(img)
    out = []
    for o in objs:
        x, y = to_mm(o["u"], o["v"], calib)
        out.append({"id": o["id"], "colour": o["colour"], "x_mm": round(x), "y_mm": round(y),
                    "angle_deg": o["angle_deg"], "u": o["u"], "v": o["v"], "shape": o["shape"], "axis_px": o["axis_px"]})
    b = None
    if bin_box:
        bx, by, bw, bh = bin_box
        b = [round(c) for c in to_mm(bx + bw / 2, by + bh / 2, calib)]
    return out, b


# ------------------------------------------------------------------------- wrist-camera centring (2026-11-22)
# User: "live adjusting - don't hardcode it, use the camera". At the pre-grasp pose the wrist camera sees both pink
# finger grips and the object ahead. The camera sits between the fingers, so "object centred between the grips in the
# image" = centred between the jaws in the world (along the closing axis). SAM 3 finds the object (works on wrist
# images: 2026-11-22 test), its colour must match the target's, the pink grips give the closing axis.
PINK_HSV = ((158, 110, 120), (179, 255, 255))
BIN_COMPLETE = os.environ.get("CHAND_BIN_COMPLETE") == "1"
# 19:20 (live 18:53: left arm idle the last 50 s with its half full): the 'never pick here' area used the PREDICTED full-bin
# outline of colour bins (no mask) - grown ~100 px UP over the table - and colour bins merged with same-colour objects next to
# them: 24 of 33 table objects were rejected 'in bin', the world tracked 9. Now the TIGHT area: SAM bin mask (filled hull)
# for every colour SAM found, else the VISIBLE colour outline; predicted outlines only aim the drops (unchanged).
BIN_REJECT_TIGHT = os.environ.get("CHAND_BIN_REJECT_TIGHT", "1") != "0"
# 20:50 user (R2 20:12: a 'pentagonal prism' went to the yellow bin - it was a large blue DODECAHEDRON; t1_yellow 'prism' too): seen from
# above a dodecahedron shows a pentagon face ringed by faces and both VLMs say prism. Outline (14 real dodecas / 4 real standing prisms,
# 15-20 h photos): dodeca hull roundness 0.95-0.98, 6-8 corners, aspect 1.00-1.11; standing prism 0.89-0.94, 5 corners (one 6 @ 0.91).
# A 'pentagonal prism' track with roundness >= 0.955, >= 6 corners, aspect <= 1.15 -> dodecahedron (lying prism = rectangle: untouched).
DODECA_OUTLINE = os.environ.get("CHAND_DODECA_OUTLINE", "1") != "0"


def dodeca_outline(contour):
    """True when a top-view outline looks like a dodecahedron (round decagon), not a standing pentagonal prism."""
    try:
        cc = np.asarray(contour, np.float32).reshape(-1, 1, 2)
        hull = cv2.convexHull(cc); per = cv2.arcLength(hull, True)
        if per <= 0:
            return False
        n = len(cv2.approxPolyDP(hull, 0.04 * per, True)); circ = 4 * np.pi * cv2.contourArea(hull) / per ** 2
        (w, h) = cv2.minAreaRect(cc)[1]
        return circ >= 0.955 and n >= 6 and max(w, h) <= 1.15 * max(1.0, min(w, h))
    except Exception:
        return False
BIN_INSIDE_LINE = os.environ.get("CHAND_BIN_INSIDE_LINE", "1") != "0"
# inner edge of the black tape, measured on the live top frame 28 Nov 13:40 (640x480; the bottom tape is below the image)
BLACK_LINE_POLY = np.array([[38, 168], [591, 168], [628, 480], [1, 480]], np.float32)
BIN_COMPLETE_BLEND = float(os.environ.get("CHAND_BIN_COMPLETE_BLEND") or 0.4)   # 0 = visible centroid, 1 = full prediction
BIN_MIN_IN, BIN_MIN_EDGE, BIN_MIN_BOTTOM = 3500, 2500, 1200   # bottom: a wide flat strip (bin cut by the image bottom)   # px: bins 4300-14400 (red cut by the image edge 4284); objects <= ~3100
BIN_MIN_V = 130                     # bins are ON the table: box centre below this image row (the tape top is ~150)
BIN_FULL_PX = (150.0, 115.0)        # fallback full-bin rectangle (long, short) in top px when no bin is fully in view


def complete_clipped_bins(bins, W, H, margin=3):
    """User 07:48: a bin cut by the image edge has its centroid pulled toward the visible part. Complete it: the full bin
    size comes from the bins that ARE fully in view (median min-area rectangle), the clipped side is extended past the
    image edge to that size, and u, v = the predicted full-bin centre (b['predicted'] = True, b['visible_uv'] kept)."""
    rects, full = {}, []
    for c, b in bins.items():
        cnt = np.asarray(b["contour"], np.float32).reshape(-1, 2)
        edges = []
        if cnt[:, 0].min() <= margin: edges.append((-1.0, 0.0))
        if cnt[:, 0].max() >= W - 1 - margin: edges.append((1.0, 0.0))
        if cnt[:, 1].min() <= margin: edges.append((0.0, -1.0))
        if cnt[:, 1].max() >= H - 1 - margin: edges.append((0.0, 1.0))
        p = cv2.boxPoints(cv2.minAreaRect(cnt))
        ax = [p[1] - p[0], p[2] - p[1]]
        dims = [float(np.linalg.norm(v)) for v in ax]
        ax = [v / max(d, 1e-6) for v, d in zip(ax, dims)]
        rects[c] = (p.mean(0), ax, dims, edges)
        if not edges:
            full.append(sorted(dims, reverse=True))
    L, S = (np.median([f[0] for f in full]), np.median([f[1] for f in full])) if full else BIN_FULL_PX
    out = {}
    for c, b in bins.items():
        ctr, ax, dims, edges = rects[c]
        if not edges:
            out[c] = b
            continue
        ctr = ctr.astype(float).copy(); dims = list(dims)
        for d in edges:
            d = np.asarray(d)
            k = int(np.argmax([abs(ax[0] @ d), abs(ax[1] @ d)]))
            expect = S if abs(dims[1 - k] - L) < abs(dims[1 - k] - S) else L
            if dims[k] < 0.95 * expect:
                ctr += ax[k] * np.sign(ax[k] @ d) * (expect - dims[k]) / 2.0
                dims[k] = expect
        h0, h1 = ax[0] * dims[0] / 2, ax[1] * dims[1] / 2
        poly = np.array([ctr - h0 - h1, ctr + h0 - h1, ctr + h0 + h1, ctr - h0 + h1])
        nb = dict(b)
        if BIN_INSIDE_LINE:   # 14:55: no bin fully in view -> 'full size' over-estimated, centres pushed 22-45 px past the
            k_ = BIN_COMPLETE_BLEND   # visible part (drops at the far rim). Go only part of the way from the visible centroid.
            ctr = np.array([b["u"] + k_ * (ctr[0] - b["u"]), b["v"] + k_ * (ctr[1] - b["v"])])
        nb.update(u=float(ctr[0]), v=float(ctr[1]), contour=np.round(poly).astype(np.int32).reshape(-1, 1, 2),
                  predicted=True, visible_uv=(b.get("u"), b.get("v")), visible_contour=b["contour"])
        out[c] = nb
    return out
COLOUR_STRICT = os.environ.get("CHAND_COLOUR_STRICT") == "1"   # tests 28 Nov: drop bright-pink + colourless detections


def wrist_fingers(img):
    """Two pink grip blobs -> [(x, y), (x, y)] sorted left->right, or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, *PINK_HSV)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, c = cv2.connectedComponentsWithStats(m)
    bl = sorted([(st[i, cv2.CC_STAT_AREA], c[i]) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 1500], key=lambda b: -b[0])[:2]
    if len(bl) < 2:
        return None, m
    return sorted([b[1] for b in bl], key=lambda p: p[0]), m


def wrist_object(img, colour, fingers, pink_mask):
    """The target in the wrist image: SAM 'toy block' masks, not the grips, not a bin-sized region, colour = colour.
    Returns dict(c=(x, y), e_px=offset along the grip axis from the grips' midpoint, w_px=width along that axis, area)
    or None."""
    import sam3_detect
    r = sam3_detect.segment_many(img, {G1_PROMPT: 0.25}) or {}
    a, b = np.asarray(fingers[0], float), np.asarray(fingers[1], float)
    lat = (b - a) / max(1e-6, np.linalg.norm(b - a)); mid = (a + b) / 2
    best = None
    lab_w = None                                        # 28 Nov (review): LAB once per wrist image
    for d in r.get(G1_PROMPT) or []:
        mk = d["mask"].astype(bool)
        area = int(mk.sum())
        if area < 800 or area > 0.25 * mk.size or (mk & (pink_mask > 0)).sum() > 0.3 * area:
            continue
        if lab_w is None:
            lab_w = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        col, _ = _lab_colour(img, mk, lab_w)
        if colour and col not in (colour, None):          # dark blue often reads as no colour -> allowed
            continue
        ys, xs = np.nonzero(mk)
        c = np.array([xs.mean(), ys.mean()])
        proj = (np.c_[xs, ys] - mid) @ lat
        cand = {"c": c.round(1).tolist(), "e_px": float(np.median(proj)), "w_px": float(np.percentile(proj, 97) - np.percentile(proj, 3)),
                "lo_px": float(np.percentile(proj, 3)), "hi_px": float(np.percentile(proj, 97)),   # edges (fixed-jaw grasp)
                "area": area, "score": float(d["score"])}
        key = abs(cand["e_px"]) + 0.3 * abs(c[1] - mid[1])           # nearest to the gap between the grips
        if best is None or key < best[0]:
            best = (key, cand)
    if best is None and colour:
        # COLOUR FALLBACK (2026-11-23: SAM 'toy block' missed an upright green cylinder seen side-on by a tilted wrist):
        # the target's own colour, grips (and their red-ish pink) cut out, biggest blob of a plausible size
        # 2026-11-23 stack run: a RED cube under the gripper is dark (V 24-32) and the grips' rims are red-ish -> the
        # fallback picked the left grip's rim. Now the whole finger (convex hull of each pink grip, grown 41 px) is
        # cut out, and a second, dark-but-saturated pass (S > 80, V > 18) runs if the normal one finds nothing.
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        fz = np.zeros(img.shape[:2], np.uint8)
        pk = cv2.morphologyEx((pink_mask > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(pk)
        for i_ in range(1, n_):
            if st_[i_, cv2.CC_STAT_AREA] > 1500:
                cv2.fillPoly(fz, [cv2.convexHull(np.argwhere(lab_ == i_)[:, ::-1].astype(np.int32))], 1)
        fz = cv2.dilate(fz, np.ones((41, 41), np.uint8)) > 0
        for s_min, v_min in ((60, 40), (80, 18)):
            m = _hue_masks(hsv, s_min=s_min, v_min=v_min).get(colour)
            if m is None:
                break
            m = (m & ~fz).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m)
            ok = [i for i in range(1, n) if 1500 <= st[i, cv2.CC_STAT_AREA] <= 0.25 * m.size]
            if ok:
                i = max(ok, key=lambda i: st[i, cv2.CC_STAT_AREA]); mk = lab == i
                ys, xs = np.nonzero(mk); c = np.array([xs.mean(), ys.mean()]); proj = (np.c_[xs, ys] - mid) @ lat
                best = (0.0, {"c": c.round(1).tolist(), "e_px": float(np.median(proj)),
                              "w_px": float(np.percentile(proj, 97) - np.percentile(proj, 3)), "area": int(mk.sum()),
                              "lo_px": float(np.percentile(proj, 3)), "hi_px": float(np.percentile(proj, 97)),
                              "score": 0.0, "src": "colour" if v_min >= 40 else "colour-dark"})
                break
    return None if best is None else best[1]


# ---- GRASP ZONE (moved from mission.py 2026-11-23 so stack_trial uses the same check)
ZONE_E = 0.08                   # |offset across the jaws| / grip gap
ZONE_F = (-0.40, 0.10)          # offset along the fingers / grip gap (negative = towards the camera side of the tips)
ZONE_W_MIN = 0.30               # object width across the jaws / grip gap (smaller = too far = fingertips too high)
ZONE_NUDGE_MAX = 0.25           # only off ACROSS by up to this much -> nudge sideways at the grasp height and re-check
ZONE_NUDGES = 2                 # (wrist centring is done from above: at the grasp height objects read ~5-7 mm off)


def grasp_zone(img, colour, save=None):
    """Is the object's centre on the gripper's dot (midpoint between the pink grips) in the wrist image?"""
    fing, pm = wrist_fingers(img)
    if fing is None:
        return {"ok": True, "why": "grips not visible -> not judged"}
    o = wrist_object(img, colour, fing, pm)
    a_, b_ = np.asarray(fing[0], float), np.asarray(fing[1], float); gap = float(np.linalg.norm(b_ - a_))
    lat = (b_ - a_) / gap; fwd = np.array([-lat[1], lat[0]]); mid = (a_ + b_) / 2
    vis = img.copy() if save is not None else None
    if vis is not None:
        cv2.circle(vis, tuple(int(v) for v in mid), 8, (0, 255, 255), -1)          # the gripper's dot
        box = [mid + lat * ZONE_E * gap * sx + fwd * (ZONE_F[0] if sy < 0 else ZONE_F[1]) * gap for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        cv2.polylines(vis, [np.array(box, np.int32)], True, (0, 255, 255), 2)
    if o is None:
        r = {"ok": False, "why": "object not in the wrist view"}
    else:
        d = np.array(o["c"]) - mid; e = float(d @ lat) / gap; f = float(d @ fwd) / gap; w = o["w_px"] / gap
        bad = []
        if abs(e) > ZONE_E: bad.append(f"{e:+.2f} gap across")
        if not ZONE_F[0] <= f <= ZONE_F[1]: bad.append(f"{f:+.2f} gap along")
        if w < ZONE_W_MIN: bad.append(f"looks small ({w:.2f}): fingertips too high")
        r = {"ok": not bad, "e": round(e, 3), "f": round(f, 3), "w": round(w, 3),
             "across_only": bool(bad) and abs(e) <= ZONE_NUDGE_MAX and ZONE_F[0] <= f <= ZONE_F[1] and w >= ZONE_W_MIN,
             "why": ("ON the dot" if not bad else "off the dot: " + ", ".join(bad))}
        if vis is not None:
            cv2.circle(vis, tuple(int(v) for v in o["c"]), 8, (0, 255, 0) if not bad else (0, 0, 255), -1)
    if vis is not None:
        cv2.putText(vis, r["why"][:60], (10, 30), 0, 0.7, (0, 255, 255), 2); cv2.imwrite(str(save), vis)
    return r


def held_colour(img, chroma_min=22.0):
    """User 28 Nov 11:40 (red dropped in the blue bin: the jaws had grabbed a red NEIGHBOUR): colour of what sits
    BETWEEN the grips, per-pixel LAB hue vote over colourful pixels, grips cut out. Checked on today's 12 pre-release
    wrist photos: both wrong-object cases read red, correct grasps read their colour; dim/unclear -> colour None.
    Returns {colour|None, share, counts}."""
    fing, pm = wrist_fingers(img)
    if fing is None:
        return {"colour": None, "why": "grips not visible"}
    a, b = np.asarray(fing[0], float), np.asarray(fing[1], float); gap = float(np.linalg.norm(b - a))
    lat = (b - a) / gap; fwd = np.array([-lat[1], lat[0]])
    if fwd[1] > 0:
        fwd = -fwd                                      # towards the fingertips (up in the wrist image)
    a2, b2 = a + lat * 0.12 * gap, b - lat * 0.12 * gap
    poly = np.array([a2 - fwd * 0.25 * gap, b2 - fwd * 0.25 * gap, b2 + fwd * 0.45 * gap, a2 + fwd * 0.45 * gap], np.int32)
    roi = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(roi, [poly], 1)
    roi = (roi > 0) & ~(cv2.dilate((pm > 0).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    A, B = lab[..., 1] - 128, lab[..., 2] - 128
    sel = roi & (np.hypot(A, B) > chroma_min) & (lab[..., 0] > 15)
    ang = np.degrees(np.arctan2(B[sel], A[sel])) % 360
    cnt = {}
    for c, h in G1_BIN_HUE_DEG.items():
        d = np.minimum(np.abs(ang - h), 360 - np.abs(ang - h)); cnt[c] = int((d < 35).sum())
    n = int(roi.sum()); c = max(cnt, key=cnt.get); share = cnt[c] / max(1, n)
    return {"colour": c if share >= 0.12 else None, "share": round(share, 2), "counts": cnt}


def held_colour_wrong(hc, expected):
    """A CLEAR mismatch only: another colour fills >= 25 % of the jaw area and the expected colour is < 1/4 of it."""
    c = hc.get("colour")
    if c is None or c == expected or not hc.get("counts"):
        return None
    return c if hc["share"] >= 0.25 and hc["counts"].get(expected, 0) < 0.25 * hc["counts"][c] else None


def fixed_jaw_gap(img, colour, moving_right=True, obj_w_mm=30.0, save=None):
    """FIXED-JAW GRASP (user 28 Nov 08:40): the fixed finger goes right next to the object's body and the moving finger
    closes it against the fixed one. At the grasp height (tips beside the object) measure, across the jaws, the gap
    from the FIXED grip's inner pad face to the object's near edge. moving_right: the moving grip is the image-right
    pink blob (every run so far, both arms). mm from the object's known width (same scale as the zone nudge).
    Returns dict(gap_mm, gap_px, mm_per_px, why) or dict(why) when it cannot be measured."""
    fing, pm = wrist_fingers(img)
    if fing is None:
        return {"why": "grips not visible"}
    o = wrist_object(img, colour, fing, pm)
    if o is None or "lo_px" not in o:
        return {"why": "object not in the wrist view"}
    a_, b_ = np.asarray(fing[0], float), np.asarray(fing[1], float)
    lat = (b_ - a_) / max(1e-6, np.linalg.norm(b_ - a_)); mid = (a_ + b_) / 2
    fixed = a_ if moving_right else b_
    # inner face of the fixed pad = the edge of its pink blob that faces the other grip
    n, lab, _, cen = cv2.connectedComponentsWithStats((pm > 0).astype(np.uint8))
    if n < 2:
        return {"why": "fixed grip blob not found"}
    i = 1 + int(np.argmin([np.hypot(*(cen[k] - fixed)) for k in range(1, n)]))
    ys, xs = np.nonzero(lab == i); proj = (np.c_[xs, ys] - mid) @ lat
    if moving_right:      # fixed on the left: face = its rightmost part, object near edge = its left edge
        face = float(np.percentile(proj, 97)); gap_px = o["lo_px"] - face
    else:
        face = float(np.percentile(proj, 3)); gap_px = face - o["hi_px"]
    mmpp = float(np.clip(obj_w_mm / max(o["w_px"], 1.0), 0.05, 0.6))
    r = {"gap_px": round(gap_px, 1), "gap_mm": round(gap_px * mmpp, 1), "mm_per_px": round(mmpp, 3), "w_px": round(o["w_px"], 1),
         "why": f"fixed jaw {gap_px * mmpp:+.1f} mm from the object"}
    if save is not None:
        vis = img.copy()
        for x_, col in ((face, (255, 0, 255)), (o["lo_px"] if moving_right else o["hi_px"], (0, 255, 0))):
            p0 = mid + lat * x_; nrm = np.array([-lat[1], lat[0]])
            cv2.line(vis, tuple(int(v) for v in p0 - 120 * nrm), tuple(int(v) for v in p0 + 120 * nrm), col, 2)
        cv2.putText(vis, r["why"], (10, 30), 0, 0.7, (255, 0, 255), 2); cv2.imwrite(str(save), vis)
    return r


# ---------------------------------------------------------------- DECLUSTER (user 28 Nov 09:25, opt-in CHAND_DECLUSTER=1)
# "if a lot of items are scattered together (touching / clustered), break it first, before the items that are alone go
# to the bins". Pure geometry on the top image (no camera, no arm): mission.py turns the chosen push into arm mm + IK.
# GAP: a vertical grasp puts each fingertip in a ~22 mm wide box right beside the object (mission.footprint_mm: half
# length 11 mm along the closing direction) and the clearance test grows neighbours by 3 px -> an outline gap below
# ~20 mm cannot take a fingertip = those two objects are 'clustered'.
DECLUSTER_GAP_MM = 20.0
DECLUSTER_PAD_R_MM = 12.0         # closed fingertips seen from above: ~24 mm across -> 12 mm radius
DECLUSTER_LAND_CLEAR_MM = 4.0     # pad edge at least this far from every other object where it comes down
DECLUSTER_START_GAP_MM = 10.0     # pad edge this far behind the object's back face when it comes down (start ~22 mm behind)
DECLUSTER_BIN_KEEP_MM = 60.0      # the pushed object (whole outline) ends at least this far from every bin outline
DECLUSTER_BIN_NEAR_MM = 120.0     # a bin closer than this to the object: the push must not bring the object nearer to it
DECLUSTER_DIRS = 24               # push directions tried (every 15 deg)


def _pts(c):
    return np.asarray(c, np.float32).reshape(-1, 2)


def poly_gap(c1, c2):
    """Shortest distance (px) between two outlines; 0 if they overlap. Exact for polygons: the closest pair always
    involves a vertex of one of them (pointPolygonTest gives the distance to the other's edges)."""
    a, b = _pts(c1), _pts(c2)
    ca, cb = a.reshape(-1, 1, 2), b.reshape(-1, 1, 2)
    da = [cv2.pointPolygonTest(cb, (float(p[0]), float(p[1])), True) for p in a]
    db = [cv2.pointPolygonTest(ca, (float(p[0]), float(p[1])), True) for p in b]
    m = max(max(da), max(db))            # > 0 = a vertex inside the other polygon
    return 0.0 if m >= 0 else float(-m)


def find_clusters(objs, gap_px):
    """Groups (lists of objects, >= 2 each) whose outlines are chained together by gaps < gap_px (connected components).
    Objects without a contour are ignored. Sorted biggest group first."""
    ob = [o for o in objs if o.get("contour") is not None and len(_pts(o["contour"])) >= 3]
    n = len(ob); par = list(range(n))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        bi = ob[i]["box"] if ob[i].get("box") is not None else None
        for j in range(i + 1, n):
            bj = ob[j]["box"] if ob[j].get("box") is not None else None
            if bi is not None and bj is not None and (bi[0] - bj[2] > gap_px or bj[0] - bi[2] > gap_px
                                                      or bi[1] - bj[3] > gap_px or bj[1] - bi[3] > gap_px):
                continue                     # boxes already further apart than the gap
            if poly_gap(ob[i]["contour"], ob[j]["contour"]) < gap_px:
                par[root(i)] = root(j)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(ob[i])
    return sorted([g for g in groups.values() if len(g) >= 2], key=lambda g: -len(g))


def plan_cluster_push(cluster, objs, bins, mm_per_px, own=lambda u, v: True, reach=lambda u, v: True, push_mm=40.0,
                      gap_mm=DECLUSTER_GAP_MM, img_wh=(640, 480), v_min=None, top=5, why=None):
    """Push candidates (best first, at most `top`) that break `cluster` apart, in top-image px.
    For every member and DECLUSTER_DIRS directions d: the closed fingertips (pad, radius DECLUSTER_PAD_R_MM) come down
    behind the object (start = back face + pad + DECLUSTER_START_GAP_MM along -d), push straight along d until the
    object has moved push_mm, then lift. Rules (user motion rules): the pad lands on free table (no object under it),
    the pad's path touches no other object, the object never moves INTO another object, never toward a near bin and
    ends >= DECLUSTER_BIN_KEEP_MM from every bin outline, everything stays inside the image/table area, on this arm's
    side (own(u, v)) and within reach (reach(u, v)). Score: gap to the nearest other object after the push (capped at
    2 x gap_mm, +50 when it is >= gap_mm = separated) + 15 x alignment with 'from the cluster centroid through the
    object' (outward first; rotated only when the rules need it). Interior objects have no free landing spot -> only
    edge objects are pushed. Returns list of dicts: obj, dir_px, start_px, end_px (pad end), obj_end_px, push_mm,
    gap_after_mm, turn_deg, score, members (tids/ids). why: optional dict, counts the rejected (object, direction)
    pairs per rule (for the 'not pushable' log line). A push must also widen the object's smallest gap by >= 8 mm
    (or reach gap_mm), else it is not worth a move."""
    W, H = img_wh
    why = {} if why is None else why

    def no(rule):
        why[rule] = why.get(rule, 0) + 1
    v_min = (G1_ARM_ZONE_V + 30) if v_min is None else v_min
    k = 1.0 / float(mm_per_px)                                   # px per mm
    pad, gap_px, push_px = DECLUSTER_PAD_R_MM * k, gap_mm * k, float(push_mm) * k
    keep_px, near_px = DECLUSTER_BIN_KEEP_MM * k, DECLUSTER_BIN_NEAR_MM * k
    cen = np.mean([[o["u"], o["v"]] for o in cluster], axis=0)
    others_all = [o for o in objs if o.get("contour") is not None]
    bin_c = [_pts(b["contour"]).reshape(-1, 1, 2) for b in bins.values() if b.get("contour") is not None]
    members = [o.get("tid", o.get("id")) for o in cluster]

    def bin_dist(pts):                                          # min distance of points to any bin outline (<0 inside)
        if not bin_c:
            return 1e9
        return min(min(-cv2.pointPolygonTest(bc, (float(p[0]), float(p[1])), True) for p in pts) for bc in bin_c)

    out = []
    for o in cluster:
        c0 = np.array([o["u"], o["v"]], float); P = _pts(o["contour"]).astype(float)
        near_ = 150.0 * k                                    # only objects this close can meet the pad / the push
        rest = [o2 for o2 in others_all if o2 is not o and o2.get("tid", id(o2)) != o.get("tid", id(o))
                and np.hypot(o2["u"] - c0[0], o2["v"] - c0[1]) < near_]
        rest_c = [_pts(o2["contour"]) for o2 in rest]
        gap0 = [poly_gap(P, rc) for rc in rest_c]
        outsider = [not any(o2 is m for m in cluster) for o2 in rest]
        out_dir = c0 - cen; out_dir = out_dir / np.linalg.norm(out_dir) if np.linalg.norm(out_dir) > 1 else None
        bd0 = [(-cv2.pointPolygonTest(bc, (float(c0[0]), float(c0[1])), True)) for bc in bin_c]
        lengths = [push_px] + ([30.0 * k] if push_mm > 30.0 else [])   # user's 30-50 mm: shorter push if the long one breaks a rule
        done_th = set()
        for th, L_px in [(th_, L_) for th_ in np.arange(DECLUSTER_DIRS) * (2 * np.pi / DECLUSTER_DIRS) for L_ in lengths]:
            if th in done_th:
                continue
            d = np.array([np.cos(th), np.sin(th)])
            proj = (P - c0) @ d
            back, front = float(-proj.min()), float(proj.max())
            s = c0 - (back + pad + DECLUSTER_START_GAP_MM * k) * d          # pad centre when it lands
            e = c0 - (back + pad) * d + L_px * d                          # pad centre at the end (object moved L_px)
            c1 = c0 + L_px * d; P1 = P + L_px * d
            # area / side / reach: pad start + end, the moved object's whole outline
            chk = [s, e, c1] + list(P1)
            if any(not (15 <= p[0] <= W - 15 and v_min <= p[1] <= H - 15) for p in chk):
                no("table area"); continue
            if not all(own(float(p[0]), float(p[1])) for p in [s, e, c1]) or not all(own(float(p[0]), float(p[1])) for p in P1[::3]):
                no("other arm's side"); continue
            if not (reach(float(s[0]), float(s[1])) and reach(float(e[0]), float(e[1])) and reach(float(c1[0]), float(c1[1]))):
                no("reach"); continue
            # pad lands on free table and its path touches no other object
            if any(-cv2.pointPolygonTest(rc.reshape(-1, 1, 2), (float(s[0]), float(s[1])), True) < pad + DECLUSTER_LAND_CLEAR_MM * k for rc in rest_c):
                no("no free landing spot"); continue
            line_ = [s + (e - s) * t for t in np.linspace(0, 1, max(2, int(np.linalg.norm(e - s) / 2) + 1))]
            if any(-cv2.pointPolygonTest(rc.reshape(-1, 1, 2), (float(q[0]), float(q[1])), True) < pad + 2 * k
                   for rc in rest_c for q in line_):
                no("pad path hits an object"); continue
            # bins: pad start clear, object ends far from every bin and never comes nearer to a near bin
            if bin_dist([s, e]) < pad + 15 * k or bin_dist(P1) < min(keep_px, bin_dist(P)):   # already nearer: never nearer
                no("too near a bin"); continue
            bd1 = [(-cv2.pointPolygonTest(bc, (float(c1[0]), float(c1[1])), True)) for bc in bin_c]
            if any(b0 < near_px and b1 < b0 for b0, b1 in zip(bd0, bd1)):
                no("toward a bin"); continue
            # never shove the object INTO another one (it would push a second object: unpredictable)
            bad, joins, g_new = False, False, 1e9
            for g0, rc, out_ in zip(gap0, rest_c, outsider):
                for t in (0.25, 0.5, 0.75, 1.0):
                    g_t = poly_gap(P + t * L_px * d, rc)
                    if g_t < 1.0 and g_t < g0 - 0.5:
                        bad = True; break
                if bad:
                    break
                g1_ = poly_gap(P1, rc)
                g_new = min(g_new, g1_)
                joins = joins or (out_ and g1_ < gap_px and g1_ < g0)
            if bad:
                no("pushes into another object"); continue
            if joins:
                no("would join another group"); continue      # breaking one cluster must not build the next one
            g_mm = (g_new if g_new < 1e8 else 2 * gap_px) / k
            if g_mm < min(gap_mm, min(gap0, default=1e9) / k + 8.0):
                no("gap would not grow enough"); continue
            align = float(np.dot(d, out_dir)) if out_dir is not None else 0.0
            score = min(g_mm, 2 * gap_mm) + (50.0 if g_mm >= gap_mm else 0.0) + 15.0 * align
            turn = float(np.degrees(np.arccos(np.clip(align, -1, 1)))) if out_dir is not None else None
            out.append({"obj": o, "dir_px": d.tolist(), "start_px": s.tolist(), "end_px": e.tolist(), "obj_end_px": c1.tolist(),
                        "push_mm": round(L_px / k, 1), "gap_after_mm": round(g_mm, 1), "turn_deg": None if turn is None else round(turn),
                        "score": round(score, 1), "members": members, "back_px": back, "front_px": front})
            done_th.add(th)
    out.sort(key=lambda r: -r["score"])
    best = []
    for r in out:                         # diversity: at most 2 directions per object in the returned list
        key = r["obj"].get("tid", id(r["obj"]))
        if sum(1 for b in best if b["obj"].get("tid", id(b["obj"])) == key) >= 2:
            continue
        best.append(r)
        if len(best) >= top:
            break
    return best
