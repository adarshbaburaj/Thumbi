# Grasp lessons (auto-written 2026-11-22 10:53, 17 tries in memory)

Reward: binned +1, dropped on the way +0.4, missed 0, pushed until the guard stopped it -0.5.

## Rules learned the hard way
- Keep the jaws LEVEL: rolling the wrist with a tilted tool tips the jaw line vertical (one finger on top, one at the table).
- After a miss the object has usually moved: clear the camera view and LOOK AGAIN before the next try.
- Never pick from a bin: only objects on white table count (white-ring test + remembered bin outlines).
- Drop like the user: lower into the red bin (tip ~60 mm) / release ~126 mm over green, straight down from above.
- Heights matter: the flat camera calibration is 55-100 mm off at 70-120 mm height; use the camera-centre model.
- Shape naming: Qwen3-VL-8B 20/20 at 0.11 s/object; Inkling 2 Mini 18/20 at ~5 s/object (removed).

## Grasp styles
- **vertical_1**: tool straight down, jaws level, wrist turned to the best face pair (grasp predictor #1)
- **vertical_2**: tool straight down, jaws level, wrist turned to the second-best face pair (predictor #2)
- **tilted**: tool tilted like the user's demos (~45 deg), jaws level, wrist NOT turned, aim at the object centre

## Success rate per arm / shape / size (style: successes/tries)
- left large cube: vertical_1 1.0/1, vertical_2 1.0/1  -> next best guess: **tilted**
- left large dodecahedron: vertical_1 1.0/3, vertical_2 0.0/1  -> next best guess: **tilted**
- left large pentagonal prism: vertical_1 0.0/2, vertical_2 0.0/1  -> next best guess: **tilted**
- left small pentagonal prism: vertical_1 0.0/2  -> next best guess: **tilted**
- right large cube: vertical_1 0.0/1  -> next best guess: **tilted**
- right small cube: vertical_1 0.0/1  -> next best guess: **tilted**
- right large cylinder: vertical_1 1.0/2, vertical_2 0.0/1  -> next best guess: **tilted**
- right small cylinder: vertical_2 0.0/1  -> next best guess: **tilted**

## What NOT to do (guard stops = the arm pushed on something)
- none yet

## Recent misses (13 total; wrist photos in logs/grasp_frames/)
- 2026-11-22 10:52:00 left large pentagonal prism r None mm style vertical_2 photo 103319_left_t6_blue_pentagonal_prism_l_try2
- 2026-11-22 10:52:00 right large cylinder r None mm style vertical_1 photo 103327_right_t8_green_cylinder_l_try1
- 2026-11-22 10:52:00 right large cylinder r None mm style vertical_2 photo 103350_right_t8_green_cylinder_l_try2
- 2026-11-22 10:52:00 left large dodecahedron r None mm style vertical_1 photo 104130_left_t3_blue_dodecahedron_l_try1
- 2026-11-22 10:52:00 left large dodecahedron r None mm style vertical_1 photo 104156_left_t3_blue_dodecahedron_l_try2
- 2026-11-22 10:52:00 left large dodecahedron r None mm style vertical_2 photo 104223_left_t3_blue_dodecahedron_l_try3
- 2026-11-22 10:52:00 left large pentagonal prism r None mm style vertical_1 photo 104308_left_t10_blue_pentagonal_prism_l_try1
- 2026-11-22 10:52:00 left small pentagonal prism r None mm style vertical_1 photo 104407_left_t5_yellow_pentagonal_prism_s_try1
- 2026-11-22 10:52:00 right small cube r None mm style vertical_1 photo 104429_right_t6_red_cube_s_try1
- 2026-11-22 10:52:00 left small pentagonal prism r None mm style vertical_1 photo 104435_left_t11_yellow_pentagonal_prism_s_try1
