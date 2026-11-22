# Grasp lessons (auto-written 2026-11-22 12:00, 62 tries in memory)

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
- left large cube: vertical_1 1.0/1, vertical_2 6.0/7, tilted 1.0/1  -> next best guess: **vertical_2**
- left large cylinder: vertical_1 0.0/1, vertical_2 0.0/2, tilted 0.0/2  -> next best guess: **tilted**
- left large dodecahedron: vertical_1 1.0/4, vertical_2 2.0/5, tilted 0.0/2  -> next best guess: **vertical_2**
- left large pentagonal prism: vertical_1 0.0/2, vertical_2 0.0/1, tilted 1.0/1  -> next best guess: **tilted**
- left small pentagonal prism: vertical_1 0.0/4, vertical_2 0.0/1, tilted 0.0/2  -> next best guess: **tilted**
- right large cube: vertical_1 0.0/3, vertical_2 2.0/5, tilted 2.0/4  -> next best guess: **tilted**
- right small cube: vertical_1 0.0/1, tilted 3.0/4  -> next best guess: **tilted**
- right large cylinder: vertical_1 1.0/2, vertical_2 0.0/1, tilted 2.0/2  -> next best guess: **tilted**
- right small cylinder: vertical_2 0.0/1  -> next best guess: **tilted**
- right small dodecahedron: tilted 2.0/2  -> next best guess: **tilted**
- right small pentagonal prism: vertical_1 0.0/1  -> next best guess: **tilted**

## What NOT to do (guard stops = the arm pushed on something)
- none yet

## Recent misses (38 total; wrist photos in logs/grasp_frames/)
- 2026-11-22 11:42:42 right large cube r 246 mm style vertical_2 photo 114225_right_t0_green_cube_l_try1
- 2026-11-22 11:42:44 left large cylinder r 318 mm style vertical_2 photo 114226_left_t3_blue_cylinder_l_try1
- 2026-11-22 11:43:07 left large dodecahedron r 197 mm style tilted photo 114255_left_t21_blue_dodecahedron_l_try1
- 2026-11-22 11:43:29 left large dodecahedron r 191 mm style vertical_1 photo 114315_left_t21_blue_dodecahedron_l_try2
- 2026-11-22 11:43:48 left large dodecahedron r 186 mm style vertical_2 photo 114336_left_t21_blue_dodecahedron_l_try3
- 2026-11-22 11:44:22 left large dodecahedron r 184 mm style vertical_2 photo 114356_left_t21_blue_dodecahedron_l_try4
- 2026-11-22 11:45:24 right small cube r 358 mm style tilted photo 114507_right_t26_yellow_cube_s_try1
- 2026-11-22 11:45:52 left large cylinder r 323 mm style tilted photo 114532_left_t3_blue_cylinder_l_try2
- 2026-11-22 11:53:17 right large cube r 319 mm style tilted photo 115302_right_t7_green_cube_l_try1
- 2026-11-22 11:59:46 right large cube r 319 mm style tilted photo 115932_right_t1_green_cube_l_try1
