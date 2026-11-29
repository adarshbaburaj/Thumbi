# Grasp lessons (auto-written 2026-11-28 19:06, 105 tries in memory)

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
- **low_side**: tool almost flat (70 deg from vertical) coming low from the base side, fingertips at the object's middle, jaws level across the approach (user 2026-11-22: 'from down, like a parallel gripper')

## Success rate per arm / shape / size (style: successes/tries)
- left large cube: vertical_1 1.0/1, vertical_2 6.0/7, tilted 1.0/1  -> next best guess: **low_side**
- left small cube: vertical_2 1.0/1  -> next best guess: **low_side**
- left large cylinder: vertical_1 0.0/1, vertical_2 0.0/2, tilted 2.0/4  -> next best guess: **low_side**
- left large dodecahedron: vertical_1 1.0/5, vertical_2 3.0/7, tilted 0.0/3, low_side 1.0/1  -> next best guess: **low_side**
- left small dodecahedron: vertical_1 1.0/1, vertical_2 0.0/1, tilted 0.0/1, low_side 0.0/2  -> next best guess: **low_side**
- left large pentagonal prism: vertical_1 0.0/2, vertical_2 0.0/1, tilted 1.0/1  -> next best guess: **low_side**
- left small pentagonal prism: vertical_1 0.0/4, vertical_2 1.0/3, tilted 0.0/4  -> next best guess: **low_side**
- right large cube: vertical_1 1.0/4, vertical_2 4.0/12, tilted 2.0/7  -> next best guess: **low_side**
- right small cube: vertical_1 1.0/2, vertical_2 1.0/1, tilted 3.0/7  -> next best guess: **low_side**
- right large cylinder: vertical_1 1.0/4, vertical_2 0.0/3, tilted 2.0/2  -> next best guess: **low_side**
- right small cylinder: vertical_2 0.0/1  -> next best guess: **low_side**
- right small dodecahedron: vertical_2 0.0/2, tilted 2.0/6  -> next best guess: **low_side**
- right small pentagonal prism: vertical_1 0.0/1  -> next best guess: **low_side**

## What NOT to do (guard stops = the arm pushed on something)
- none yet

## Recent misses (69 total; wrist photos in logs/grasp_frames/)
- 2026-11-23 08:46:40 right large cylinder r 262 mm style vertical_2 photo 084624_right_t0_green_cylinder_l_try2
- 2026-11-23 08:47:07 right large cylinder r 262 mm style vertical_1 photo 084651_right_t0_green_cylinder_l_try3
- 2026-11-23 08:47:15 left small dodecahedron r 339 mm style low_side photo 084656_left_t5_red_dodecahedron_s_try2
- 2026-11-23 08:47:51 left small dodecahedron r 358 mm style vertical_2 photo 084730_left_t5_red_dodecahedron_s_try3
- 2026-11-23 08:47:52 right large cylinder r 262 mm style vertical_1 photo 084718_right_t0_green_cylinder_l_try4
- 2026-11-23 09:51:26 left small dodecahedron r 315 mm style tilted photo 095113_left_t4_red_dodecahedron_s_try1
- 2026-11-24 20:30:11 right large cube r 218 mm style vertical_2 photo 202951_right_t0_green_cube_l_try1
- 2026-11-24 20:32:27 right large cube r 190 mm style vertical_2 photo 203148_right_t0_green_cube_l_try3
- 2026-11-24 20:44:13 right large cube r 224 mm style vertical_2 photo 204351_right_t6_green_cube_l_try1
- 2026-11-25 20:12:37 right large cube r 228 mm style vertical_2 photo 201207_right_t1_green_cube_l_try1
