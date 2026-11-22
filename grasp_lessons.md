# Grasp lessons (auto-written 2026-11-22 11:20, 38 tries in memory)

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
- left large cube: vertical_1 1.0/1, vertical_2 3.0/3  -> next best guess: **vertical_2**
- left large cylinder: vertical_1 0.0/1, vertical_2 0.0/1  -> next best guess: **tilted**
- left large dodecahedron: vertical_1 1.0/3, vertical_2 1.0/2, tilted 0.0/1  -> next best guess: **vertical_2**
- left large pentagonal prism: vertical_1 0.0/2, vertical_2 0.0/1, tilted 1.0/1  -> next best guess: **tilted**
- left small pentagonal prism: vertical_1 0.0/4, vertical_2 0.0/1, tilted 0.0/2  -> next best guess: **tilted**
- right large cube: vertical_1 0.0/3, vertical_2 2.0/2  -> next best guess: **vertical_2**
- right small cube: vertical_1 0.0/1, tilted 2.0/2  -> next best guess: **tilted**
- right large cylinder: vertical_1 1.0/2, vertical_2 0.0/1, tilted 1.0/1  -> next best guess: **tilted**
- right small cylinder: vertical_2 0.0/1  -> next best guess: **tilted**
- right small dodecahedron: tilted 1.0/1  -> next best guess: **tilted**
- right small pentagonal prism: vertical_1 0.0/1  -> next best guess: **tilted**

## What NOT to do (guard stops = the arm pushed on something)
- none yet

## Recent misses (24 total; wrist photos in logs/grasp_frames/)
- 2026-11-22 10:59:01 left large dodecahedron r 230 mm style tilted photo 105848_left_t1_blue_dodecahedron_l_try1
- 2026-11-22 10:59:07 right large cube r 316 mm style vertical_1 photo 105854_right_t5_green_cube_l_try1
- 2026-11-22 10:59:36 right large cube r 325 mm style vertical_1 photo 105921_right_t5_green_cube_l_try2
- 2026-11-22 10:59:46 left small pentagonal prism r 327 mm style vertical_2 photo 105930_left_t3_yellow_pentagonal_prism_s_try1
- 2026-11-22 11:00:11 left small pentagonal prism r 332 mm style tilted photo 105959_left_t3_yellow_pentagonal_prism_s_try2
- 2026-11-22 11:01:05 left small pentagonal prism r 337 mm style vertical_1 photo 110050_left_t3_yellow_pentagonal_prism_s_try3
- 2026-11-22 11:01:35 left small pentagonal prism r 343 mm style vertical_1 photo 110118_left_t36_yellow_pentagonal_prism_s_try1
- 2026-11-22 11:18:17 left large cylinder r 297 mm style vertical_1 photo 111801_left_t2_blue_cylinder_l_try1
- 2026-11-22 11:18:49 left large cylinder r 271 mm style vertical_2 photo 111833_left_t11_blue_cylinder_l_try1
- 2026-11-22 11:20:10 left small pentagonal prism r 353 mm style tilted photo 111930_left_t7_yellow_pentagonal_prism_s_try1
