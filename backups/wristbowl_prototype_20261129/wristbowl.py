"""Offline prototype: grey bowl wall vs the pink jaw pads in the LEFT wrist image (640x480).

wrist_bowl(img) -> dict | None   (None = no bowl found). Pure cv2/numpy, no hardware imports.

Image conventions seen in the saved left-wrist frames (29 Nov):
  * FIXED pad = left finger; its tip sits at ~(262, 284) in every frame (it is rigid w.r.t. the camera).
  * MOVING pad = right finger; its tip moves right/down as the jaw opens (35 % -> ~(525, 300); 58 % -> off-image).
  * image +x ~ radially INTO the bowl (fixed finger outside the wall, moving finger inside, pour.rim_q).
"""
import cv2
import numpy as np

PINK_HSV = ((158, 110, 120), (179, 255, 255))        # perceive.PINK_HSV
FIXED_TIP_PRIOR = (262.0, 284.0)                     # fixed pad tip, identical in all 7 saved frames


def FIXED_EDGE(y):
    """x of the fixed pad's right edge at row y (rigid in this camera; measured on the closed-jaw frames)."""
    return 276.0 - 0.12 * (np.asarray(y, float) - 280.0)
BOWL_OD_MM = 100.0


# ------------------------------------------------------------------------------------------------ fingers
def _tip(xs, ys):
    """Top-most point of a pad (fingers enter from the bottom edge, so the tip is the smallest y)."""
    y0 = ys.min(); sel = ys <= y0 + 3
    return float(xs[sel].mean()), float(y0)


def find_fingers(hsv):
    """-> (fixed, moving, pink_mask); each finger = dict(tip=(x, y), reliable=bool, area, mask) or None."""
    H, W = hsv.shape[:2]
    pink = cv2.inRange(hsv, *PINK_HSV)
    pink = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    pink = cv2.morphologyEx(pink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(pink)
    blobs = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 600 or y + h < 0.75 * H:              # pads always reach into the bottom quarter
            continue
        ys, xs = np.nonzero(lab == i)
        blobs.append(dict(xs=xs, ys=ys, area=int(a), box=(x, y, w, h)))
    # closed jaws merge both pads into one blob -> cut along the fixed pad's right edge (rigid in this camera)
    out = []
    for b in blobs:
        right = b["xs"] > FIXED_EDGE(b["ys"])
        has_fixed = np.any(np.hypot(b["xs"] - FIXED_TIP_PRIOR[0], b["ys"] - FIXED_TIP_PRIOR[1]) < 15)
        if has_fixed and right.sum() > 600 and (~right).sum() > 600:
            for keep in (~right, right):
                out.append(dict(xs=b["xs"][keep], ys=b["ys"][keep], area=int(keep.sum()), box=None))
        else:
            out.append(b)
    for b in out:
        b["tip"] = _tip(b["xs"], b["ys"])
        b["d_fixed"] = float(np.hypot(b["tip"][0] - FIXED_TIP_PRIOR[0], b["tip"][1] - FIXED_TIP_PRIOR[1]))
    fixed = min(out, key=lambda b: b["d_fixed"]) if out else None
    if fixed is not None and fixed["d_fixed"] > 60:
        fixed = None
    rest = [b for b in out if b is not fixed and b["tip"][0] > FIXED_TIP_PRIOR[0] + 10]
    moving = max(rest, key=lambda b: b["area"]) if rest else None

    def pack(b, is_fixed):
        if b is None:
            return None
        tx, ty = b["tip"]
        cut = b["xs"].max() >= W - 2 or ty > H - 60          # pad leaves the frame: the 'tip' is just its edge
        m = np.zeros((H, W), bool); m[b["ys"], b["xs"]] = True
        return dict(tip=(tx, ty), reliable=bool(is_fixed or not cut), area=b["area"], mask=m)
    return pack(fixed, True), pack(moving, False), pink > 0


# ------------------------------------------------------------------------------------------------ bowl
def bowl_mask(hsv, pink):
    """Grey PLA: dark & unsaturated, or mid-grey with the bowl's cyan-ish hue (table is neutral/warm, S < ~15)."""
    Hh, S, V = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    grey = (S < 110) & ((V < 100) | ((V < 150) & (Hh >= 35) & (Hh <= 125) & (S >= 10)))
    grey &= ~cv2.dilate(pink.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    grey = cv2.morphologyEx(grey.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))  # tape lines, specks
    grey = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))               # bridge the rim line
    return grey


def _is_rod(st_i, cnt, W, H):
    """Grey cylinder lying in the bottom-right corner: elongated blob touching the right/bottom border."""
    x, y, w, h, a = st_i
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    elong = max(rw, rh) / max(1.0, min(rw, rh))
    touches = x + w >= W - 2 or y + h >= H - 2
    return touches and x > 0.55 * W and y > 0.45 * H and elong > 1.8


def pick_bowl(grey, W, H):
    n, lab, st, cen = cv2.connectedComponentsWithStats(grey)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 3000:
            continue
        m = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cs, key=cv2.contourArea)
        if _is_rod(st[i], cnt, W, H):
            continue
        if cen[i][1] > 0.8 * H and y + h >= H - 2:         # shadow at the finger roots
            continue
        if best is None or a > best[0]:
            best = (a, i)
    if best is None:
        return None
    m = (lab == best[1]).astype(np.uint8)
    # fill holes (light floor / rim line inside the outline)
    ff = np.pad(m, 1); inv = (1 - ff).astype(np.uint8)
    cv2.floodFill(inv, None, (0, 0), 0)
    filled = (ff | inv)[1:-1, 1:-1]
    # a bowl's silhouette is convex: the hull also covers the light floor / lit outer wall the colour test misses
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(m)
    cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cs))], 1)
    return m.astype(bool), (filled | hull).astype(bool)


def _ellipse_pts(e, n=720):
    (cx, cy), (w, h), ang = e
    t = np.linspace(0, 2 * np.pi, n, endpoint=False); a = np.radians(ang)
    x, y = 0.5 * w * np.cos(t), 0.5 * h * np.sin(t)
    return np.c_[cx + x * np.cos(a) - y * np.sin(a), cy + x * np.sin(a) + y * np.cos(a)]


def fit_rim(gray, filled, avoid, iters=600, seed=0):
    """Rim ellipse = best-supported ellipse inside the bowl region. Candidates: ellipses fitted to long Canny edge
    chains and bright-ridge arcs (singly and in pairs) + a RANSAC over ridge-biased 5-point samples. The rim's 3 mm top
    face is a bright ridge with an edge on each side (scored double); its far half is the silhouette.
    -> (ellipse RotatedRect, support = fraction of the in-view ellipse lying on edges) or (None, 0)."""
    H, W = gray.shape
    roi = cv2.dilate(filled.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool) & ~avoid
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    ed = (cv2.Canny(g, 20, 60) > 0) & roi
    ridge = (cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)) > 14) & roi
    pool = ed | ridge
    if pool.sum() < 50:
        return None, 0.0
    near = cv2.distanceTransform((~pool).astype(np.uint8), cv2.DIST_L2, 3) <= 2.5
    rnear = cv2.distanceTransform((~ridge).astype(np.uint8), cv2.DIST_L2, 3) <= 3.0
    filled_d = cv2.dilate(filled.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)

    def score(e, n=720):
        (cx, cy), (w, h), _ = e
        mj, mn = max(w, h), min(w, h)
        if not (120 < mj < 1500) or mn / mj < 0.25 or not (-400 < cx < W + 400) or not (-400 < cy < H + 400):
            return -1, 0.0, None
        p = _ellipse_pts(e, n)
        inv = (p[:, 0] >= 0) & (p[:, 0] < W - 1) & (p[:, 1] >= 0) & (p[:, 1] < H - 1)
        if inv.sum() < 0.2 * n:
            return -1, 0.0, None
        q = p[inv].astype(int)
        ok = filled_d[q[:, 1], q[:, 0]]
        hit = near[q[:, 1], q[:, 0]] & ok
        rh = rnear[q[:, 1], q[:, 0]] & ok
        a_, b_ = mj / 2, mn / 2                                  # samples -> pixels of supported arc (Ramanujan)
        per = np.pi * (3 * (a_ + b_) - np.sqrt((3 * a_ + b_) * (a_ + 3 * b_)))
        return float((hit.sum() + rh.sum()) * per / n), float(hit.mean()), p

    def interior_ok(p):
        fm = np.zeros((H, W), np.uint8)
        cv2.fillPoly(fm, [np.round(p).astype(np.int32)], 1)
        ins = fm > 0
        return ins.any() and filled[ins].mean() >= 0.8            # inside the rim must be bowl

    # --- candidates
    cands = []
    for m in (ed, ridge):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cs = sorted([c.reshape(-1, 2) for c in cs if len(c) >= 30], key=len, reverse=True)[:14]
        cands += cs + [np.vstack([cs[i], cs[j]]) for i in range(len(cs)) for j in range(i + 1, len(cs))]
    rng = np.random.default_rng(seed)
    ry, rx = np.nonzero(ridge); ay, ax = np.nonzero(pool)
    for _ in range(iters):
        k_r = 3 if len(rx) >= 20 else 0
        a = np.c_[rx, ry][rng.choice(len(rx), k_r, replace=False)] if k_r else np.zeros((0, 2), int)
        b = np.c_[ax, ay][rng.choice(len(ax), 5 - k_r, replace=False)]
        cands.append(np.vstack([a, b]))
    best, best_s, best_f = None, 0, 0.0
    for c in cands:
        try:
            e = cv2.fitEllipse(c.astype(np.float32))
        except cv2.error:
            continue
        s, f, p = score(e)
        if s <= best_s or f < 0.35 or not interior_ok(p):
            continue
        best, best_s, best_f = e, s, f
    if best is None:
        return None, 0.0
    ys, xs = np.nonzero(pool); pts = np.c_[xs, ys].astype(np.float32)
    for _ in range(2):                                              # refine on the inliers
        p = _ellipse_pts(best, 360)
        d = np.full(len(pts), np.inf)
        for i in range(0, len(pts), 4000):
            blk = pts[i:i + 4000]
            d[i:i + 4000] = np.min(np.hypot(blk[:, None, 0] - p[None, :, 0], blk[:, None, 1] - p[None, :, 1]), 1)
        inl = pts[d < 3.0]
        if len(inl) < 20:
            break
        e = cv2.fitEllipse(inl)
        s, f, p = score(e)
        if p is not None and s >= 0.95 * best_s and interior_ok(p):
            best, best_s, best_f = e, max(s, best_s), f
    return best, best_f


# ------------------------------------------------------------------------------------------------ main
def wrist_bowl(img):
    """-> dict or None.
    keys: fixed_tip, moving_tip (None if not seen / cut by the border), moving_tip_reliable, jaw_ref (x, y) = midpoint of
    the tips if both reliable else the fixed tip, jaw_ref_kind ('mid'|'fixed'), rim (cx, cy, major, minor, major-axis angle deg), rim_box (raw cv2 RotatedRect)
    or None, rim_support (0..1 fraction of the in-view ellipse on edges), rim_near (ellipse point nearest jaw_ref),
    rim_x_at_tip_row (rim crossing of the row y=jaw_ref.y nearest jaw_ref.x), dx_px = rim_x_at_tip_row - jaw_ref.x
    (+ = wall right of the jaw reference = further INTO the bowl side), rim_y_at_mid (rim crossing of the column
    x=jaw_ref.x nearest the tips; > tip y = rim appears BELOW the tips, i.e. between the finger shafts),
    ratio_fixed = (rim_x_at_tip_row - fixed_tip.x) / rim major  (scale-free like wrist_cylinder's ratio; x 100 mm
    ~ mm at the rim depth), near_fixed_norm = (rim point nearest the fixed tip - fixed tip) / rim major (2-D, works
    from the hover where the rim does not cross the tip row), wall_x_mask (nearest grey pixel on the tip row,
    fallback when no ellipse), mm_per_px_rim (100 mm / major axis, valid AT the rim depth only),
    moving_tip_over_bowl (pad drawn over bowl pixels; says nothing about inside/outside), conf (0..1),
    mask (grey bowl pixels), filled (convex outline)."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fixed, moving, pink = find_fingers(hsv)
    grey = bowl_mask(hsv, pink)
    pb = pick_bowl(grey, W, H)
    if pb is None:
        return None
    mask, filled = pb
    avoid = cv2.dilate(pink.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    rim, sup = fit_rim(gray, filled, avoid)

    if fixed is not None and moving is not None and moving["reliable"]:
        ref = ((fixed["tip"][0] + moving["tip"][0]) / 2, (fixed["tip"][1] + moving["tip"][1]) / 2); kind = "mid"
    elif fixed is not None:
        ref, kind = fixed["tip"], "fixed"
    else:
        ref, kind = FIXED_TIP_PRIOR, "prior"
    rx, ry = ref
    fx, fy = fixed["tip"] if fixed is not None else FIXED_TIP_PRIOR

    out = dict(fixed_tip=None if fixed is None else tuple(round(v, 1) for v in fixed["tip"]),
               moving_tip=None if moving is None else tuple(round(v, 1) for v in moving["tip"]),
               moving_tip_reliable=bool(moving is not None and moving["reliable"]),
               jaw_ref=(round(rx, 1), round(ry, 1)), jaw_ref_kind=kind, rim=None, rim_box=None,
               rim_support=round(sup, 2), rim_near=None, rim_near_dist_px=None, rim_x_at_tip_row=None, dx_px=None,
               rim_y_at_mid=None, mm_per_px_rim=None, ratio_fixed=None, near_fixed_norm=None,
               mask=mask, filled=filled, bowl_area=int(filled.sum()))
    if rim is not None:
        (cx, cy), (w, h), ang = rim
        mj = max(w, h)
        out["rim"] = (round(cx, 1), round(cy, 1), round(mj, 1), round(min(w, h), 1),
                      round((ang if w >= h else ang + 90.0) % 180.0, 1))      # angle of the MAJOR axis
        out["rim_box"] = rim                                                   # raw cv2 RotatedRect
        out["mm_per_px_rim"] = round(BOWL_OD_MM / mj, 3)
        p = _ellipse_pts(rim, 2880)
        d = np.hypot(p[:, 0] - rx, p[:, 1] - ry); k = int(np.argmin(d))
        out["rim_near"] = (round(float(p[k, 0]), 1), round(float(p[k, 1]), 1)); out["rim_near_dist_px"] = round(float(d[k]), 1)
        row = np.nonzero(np.abs(np.diff(np.sign(p[:, 1] - ry))) > 0)[0]   # crossings of y = ry
        if len(row):
            xs = p[row, 0]; xb = float(xs[np.argmin(np.abs(xs - rx))])
            out["rim_x_at_tip_row"] = round(xb, 1); out["dx_px"] = round(xb - rx, 1)
            out["ratio_fixed"] = round((xb - fx) / mj, 3)
        col = np.nonzero(np.abs(np.diff(np.sign(p[:, 0] - rx))) > 0)[0]   # crossings of x = rx
        if len(col):
            ys = p[col, 1]; out["rim_y_at_mid"] = round(float(ys[np.argmin(np.abs(ys - ry))]), 1)
        df = np.hypot(p[:, 0] - fx, p[:, 1] - fy); kf = int(np.argmin(df))   # scale-free, jaw-opening-free
        out["near_fixed_norm"] = (round(float(p[kf, 0] - fx) / mj, 3), round(float(p[kf, 1] - fy) / mj, 3))
    # mask fallback (no ellipse): nearest grey pixel on the tip row band
    band = mask[max(0, int(ry) - 6):int(ry) + 7].any(0)
    xs = np.nonzero(band)[0]
    out["wall_x_mask"] = None if not len(xs) else float(xs[np.argmin(np.abs(xs - rx))])
    if out["dx_px"] is None and rim is None and out["wall_x_mask"] is not None:
        out["dx_px"] = round(out["wall_x_mask"] - rx, 1)
    # image overlap only: a pad drawn over bowl pixels. Front/behind (inside/outside the wall) is NOT decidable here.
    out["moving_tip_over_bowl"] = False
    if moving is not None:
        mx, my = moving["tip"]
        y0, x0 = int(max(0, my - 12)), int(np.clip(mx, 0, W - 1))
        out["moving_tip_over_bowl"] = bool(my > 12 and filled[y0:int(my), max(0, x0 - 6):x0 + 7].mean() > 0.5)
    # confidence: rim fit support, bowl size sanity, finger reference quality
    c = 0.5 * min(1.0, sup / 0.8) if rim is not None else 0.0
    c += 0.2 if out["bowl_area"] > 8000 else 0.0
    c += {"mid": 0.3, "fixed": 0.25, "prior": 0.0}[kind]
    if rim is None:
        c = min(c, 0.3)                                         # no rim -> do not servo on this frame
    out["conf"] = round(min(c, 1.0), 2)
    return out


def draw(img, r, title=""):
    v = img.copy()
    if r is None:
        cv2.putText(v, title + "  NO BOWL", (5, 20), 0, 0.6, (0, 0, 255), 2); return v
    v[r["filled"]] = (0.65 * v[r["filled"]] + (0, 60, 0)).astype(np.uint8)
    v[r["mask"]] = (0.6 * v[r["mask"]] + (0, 100, 0)).astype(np.uint8)
    if r["rim"] is not None:
        e = r["rim_box"]; cx, cy = e[0]
        cv2.polylines(v, [np.round(_ellipse_pts(e, 360)).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 2)
        cv2.circle(v, (int(cx), int(cy)), 4, (0, 255, 255), -1)
    rx, ry = r["jaw_ref"]
    cv2.line(v, (int(rx), 0), (int(rx), v.shape[0] - 1), (255, 255, 0), 1)
    cv2.line(v, (0, int(ry)), (v.shape[1] - 1, int(ry)), (255, 255, 0), 1)
    for k, col in (("fixed_tip", (255, 0, 0)), ("moving_tip", (255, 0, 255))):
        if r[k] is not None:
            cv2.circle(v, tuple(int(t) for t in r[k]), 7, col, 2)
    cv2.drawMarker(v, (int(rx), int(ry)), (255, 255, 0), cv2.MARKER_CROSS, 18, 2)
    if r["rim_near"] is not None:
        cv2.circle(v, tuple(int(t) for t in r["rim_near"]), 6, (0, 0, 255), -1)
    if r["rim_x_at_tip_row"] is not None:
        cv2.drawMarker(v, (int(r["rim_x_at_tip_row"]), int(ry)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
    if r.get("rim_y_at_mid") is not None:
        cv2.drawMarker(v, (int(rx), int(r["rim_y_at_mid"])), (0, 128, 255), cv2.MARKER_DIAMOND, 14, 2)
    mm = r["mm_per_px_rim"]
    lines = [title,
             f"ref {r['jaw_ref_kind']} {r['jaw_ref']}  dx {r['dx_px']} px"
             + (f" (~{r['dx_px'] * mm:+.0f} mm @rim)" if mm and r['dx_px'] is not None else ""),
             f"rim {r['rim']} sup {r['rim_support']}  ratio_fixed {r['ratio_fixed']}  near/maj {r['near_fixed_norm']}",
             f"moving {r['moving_tip']} rel={r['moving_tip_reliable']} over={r['moving_tip_over_bowl']}  conf {r['conf']}"]
    for i, t in enumerate(lines):
        cv2.putText(v, t, (5, 18 + 17 * i), 0, 0.45, (0, 0, 0), 3)
        cv2.putText(v, t, (5, 18 + 17 * i), 0, 0.45, (255, 255, 255), 1)
    return v
