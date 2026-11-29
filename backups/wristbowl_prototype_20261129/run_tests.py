"""Run wrist_bowl on every saved left-wrist frame; write <run>_<name>_ann.jpg overlays next to this script + summary."""
import glob
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from wristbowl import wrist_bowl, draw  # noqa: E402

LOGS = os.path.expanduser("~/chand-tests/logs/pour")

files = sorted(glob.glob(f"{LOGS}/*/left_wrist_*.jpg"))
print(f"{len(files)} images")
print(f"{'image':42s} {'ref':6s} {'fixed_tip':14s} {'moving_tip':16s} {'dx_px':>6s} {'mm/px':>6s} "
      f"{'~dx_mm':>7s} {'rim cx,cy,maj,min':24s} {'sup':>4s} {'ratio_fx':>8s} {'over':>5s} {'conf':>4s} {'ms':>4s}")
for f in files:
    img = cv2.imread(f)
    t0 = time.time(); r = wrist_bowl(img); ms = (time.time() - t0) * 1000
    tag = f"{f.split('/')[-2]}_{os.path.basename(f)[:-4]}"
    cv2.imwrite(os.path.join(HERE, f"{tag}_ann.jpg"), draw(img, r, tag))
    if r is None:
        print(f"{tag:42s} NO BOWL"); continue
    mm = r["mm_per_px_rim"]
    dmm = f"{r['dx_px'] * mm:+.0f}" if (mm and r["dx_px"] is not None) else "-"
    rim = "-" if r["rim"] is None else ",".join(f"{v:.0f}" for v in r["rim"][:4])
    mt = "-" if r["moving_tip"] is None else f"{r['moving_tip']}{'' if r['moving_tip_reliable'] else '*'}"
    print(f"{tag:42s} {r['jaw_ref_kind']:6s} {str(r['fixed_tip']):14s} {mt:16s} {str(r['dx_px']):>6s} "
          f"{str(mm):>6s} {dmm:>7s} {rim:24s} {r['rim_support']:4.2f} {str(r['ratio_fixed']):>8s} "
          f"{str(r['moving_tip_over_bowl']):>5s} {r['conf']:4.2f} {ms:4.0f}")
print("* = moving pad cut by the image border (tip not used)")
anns = [cv2.resize(cv2.imread(os.path.join(HERE, f"{f.split('/')[-2]}_{os.path.basename(f)[:-4]}_ann.jpg")), (480, 360))
        for f in files]
if anns:
    import numpy as np
    while len(anns) % 2:
        anns.append(np.zeros_like(anns[0]))
    cv2.imwrite(os.path.join(HERE, "overlays_montage.jpg"),
                np.vstack([np.hstack(anns[i:i + 2]) for i in range(0, len(anns), 2)]))

# --- stability: brightness x0.8 / x1.2 and +-1 px blur should move the measured rim point by only a few px
print("\nstability (rim_x_at_tip_row or rim_near x under brightness 0.8 / 1.0 / 1.2):")
for f in files:
    vals = []
    for gain in (0.8, 1.0, 1.2):
        im = cv2.convertScaleAbs(cv2.imread(f), alpha=gain)
        r = wrist_bowl(im)
        v = None if r is None else (r["rim_x_at_tip_row"] or (r["rim_near"] or (None,))[0])
        vals.append(None if v is None else round(float(v), 1))
    print(f"  {f.split('/')[-2]}_{os.path.basename(f)[:-4]:30s} {vals}")

# --- negative: closed jaws in front of a dark background, no bowl in view
neg = sorted(glob.glob(f"{LOGS}/cameras_*/left_wrist.jpg"))
for f in neg:
    r = wrist_bowl(cv2.imread(f))
    print(f"\nnegative {f.split('/')[-2]}: {'None (ok)' if r is None else 'FOUND rim ' + str(r['rim']) + ' conf ' + str(r['conf'])}")
