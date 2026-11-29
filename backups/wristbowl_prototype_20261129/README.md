# wristbowl: left-wrist bowl detector

**Measures**: fixed pad tip (rigid, ~(261,280)), moving tip if not cut off. Rim ellipse (RANSAC on edges + bright rim face), `dx_px` (rim x at tip row − jaw ref), scale-free `ratio_fixed` = (rim x − fixed x)/major, `near_fixed_norm` (works from hover), `mm_per_px_rim` = 100/major, and `conf`.

**Overlays**: the rim fit is correct on 034014, both 034313 frames, hover and 041438-before (support ≥0.95, ±2 px under ±20 % brightness). On 041438-after it is only approximate (0.62): the closed pad hides the near rim; flips at 1.2x brightness. No bowl in view: rim None, conf 0.3.

**Failure modes**: rim hidden by pads or cut by borders. Merged pads are split on a fixed line. `moving_tip_over_bowl` is image overlap only.

**Key finding**: in all three misses the rim crossed the tip row INSIDE the jaw gap (−13 mm from mid; +39 and +7 mm from fixed), yet both fingers were outside. The pads cover the rim, so the rim lies beyond the tips. At pinch height the offset is mixed with parallax.

**Servo proposal** (`centred_grasp` recipe):
1. Stand off about 60 mm back along the tool axis, jaws at 58 %, whole rim visible.
2. Teach: hand-place a correct pinch, back out along the axis, then record `ratio_fixed`/`near_fixed_norm` and the major. Repeat 2-3×.
3. e_mm ≈ Δratio × 100. Step along tool x (gain 0.8, ≤12 mm) until under 2.5 mm.
4. Advance along the axis until the major reaches the taught value, then close.

Verify sign/scale with `Vision._calibrate`'s 2-jog Jacobian (× major/major_ref).

**Unknown**: the real tip height (the images suggest it is near or above the rim), inside vs outside, the axis vanishing point, and the image-x↔tool direction.

**Top camera**: the bowl estimate repeats within 2 mm per placement. 10-30 mm jumps are the bowl being moved (`top_bowl_crops.jpg`).
