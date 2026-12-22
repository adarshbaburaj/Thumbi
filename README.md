# Thumbi

**A two-arm robot that knows when it missed, and tries again.**

2nd place, Robot Arm AI Challenge, IEEE Global Robot Championships 2026 (Malta), with 94/100 in rice pouring.

[Watch the pour](https://www.youtube.com/live/Wa0GDQY246I?t=5780) · [Watch the award](https://www.youtube.com/live/Wa0GDQY246I?t=33019) · [Go to the robot code](https://github.com/adarshbaburaj/Thumbi/tree/pour-sweep-20261129)

I built Thumbi from two low-cost SO-101 arms, three USB cameras and one NVIDIA Jetson AGX Orin. In a scored run it all happens on that one Jetson. No cloud calls.

I have one rule: models decide *what* to do and *whether* it worked. Plain code decides *how* the arm moves. No AI model sits inside the 50 Hz motor loop.

## How it works

1. **See.** SAM 3 finds the objects in the top camera. Qwen3-VL, running locally through llama.cpp, names their shapes.
2. **Decide.** The planner picks the next object, the arm and how to grab it.
3. **Move.** Inverse kinematics and smooth 50 Hz motion, with torque caps. If an arm pushes on something, it freezes.
4. **Feel.** The gripper closes slowly. Servo load and position tell a held object from air.
5. **Check.** The wrist camera checks the grasp too. One picture isn't enough: early on, a vision model was up to 94% sure about grasps that had closed on nothing.
6. **Learn.** Every try is scored and saved. The next grasp style is picked from that memory with Thompson sampling, so a style that keeps missing gets used less.

## Best measured results

| Test | Result |
|---|---|
| Malta 2026, rice pouring round, official score | 94 of 100, with full marks for rice transferred, spillage and two-arm coordination |
| Live grasps, 27 and 28 November, when the wrist camera saw the object lined up in the jaws | 29 of 33 held (88%) |
| Same tests, object not lined up | 18 of 52 held |
| Right arm self-calibration: place a cube, step away, find it and pick it up again | 10 of 10 |
| First two-arm run, 5 November | 4 objects binned in 271 s, every grasp first try |

The gap between the two live-grasp rows is why Thumbi checks before it closes.

## What's next

Tactile sensors on the grippers, so Thumbi can feel whether it has the object and not only see it.

## Where the code is

`main` holds the rig setup. The robot code is on these branches:

| Branch | What is in it |
|---|---|
| [`pour-sweep-20261129`](https://github.com/adarshbaburaj/Thumbi/tree/pour-sweep-20261129) | **Start here.** The latest competition code: sorting, rice pouring, cloth folding, tower stacking, ROS 2 and the one-window launcher |
| [`ieee-malta-2026`](https://github.com/adarshbaburaj/Thumbi/tree/ieee-malta-2026/IEEE_Malta_2026) | The technical submission sent before the event, with a [full write-up](https://github.com/adarshbaburaj/Thumbi/blob/ieee-malta-2026/IEEE_Malta_2026/docs/Thumbi_Technical_Document.md) |

The main files on `pour-sweep-20261129`:

| File | Job |
|---|---|
| `launcher.py` | One button per game and round |
| `mission.py`, `two_arm.py` | Sorting with one or both arms |
| `perceive.py`, `sam3_detect.py` | Object, bin and shape detection |
| `kin.py`, `execute.py` | Kinematics, motion and force-checked gripping |
| `grasp_brain.py`, [`grasp_lessons.md`](https://github.com/adarshbaburaj/Thumbi/blob/pour-sweep-20261129/grasp_lessons.md) | Grasp memory and what it learned |
| `pour.py` | One arm brings the bowl into reach, the other grasps the cylinder and pours |
| `fold_trial.py`, `stack_trial.py` | Cloth folding and tower building |
| `ros2_ws/` | ROS 2 action server around the sorting worker |

Rig wiring, USB layout and the daily hardware check are in [`docs/RIG_SETUP.md`](docs/RIG_SETUP.md).

## What I learned

- Cubes work best. Cylinders, dodecahedra and prisms are much harder. `grasp_lessons.md` keeps the misses as well as the hits.
- I tried SmolVLA too. It didn't go well on this robot, so I went with the stack above.

Built by [Adarsh Baburaj](https://adarshbaburaj.com/).
