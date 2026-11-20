# Chand: one-shot pick and place with two SO-101 arms

Chand teaches a pair of low-cost **SO-101** robot arms a pick-and-place task from **one human demonstration**, with no robot training at all. You show the right arm once, with the leader arm, how to pick a red object and drop it in a bin. From then on, both arms clear every red object off the table on their own.

| | |
|---|---|
| **Demonstrations** | **1** (a single leader-arm teleoperation) |
| **Robot learning / pre-training** | **none**: no VLA, no pretrained robot policy, no imitation-learning model |
| **Cameras** | one ordinary top camera + one wrist camera per arm (**no stereo, no depth camera**) |
| **AI models** | **Meta Muse Spark** (Meta Model API) and **Meta SAM 3** (runs locally on the Jetson GPU) |
| **Compute** | NVIDIA Jetson AGX Orin |
| **Cost per run** | about $0.003 to $0.02 of Muse Spark API calls |

## How it works

```
 one human demo ──► skill.json      grasp pose relative to the object, carry path, drop pose, gripper widths
       │                            + Muse Spark reads the before/after photos and writes the task rule
       ▼                              ("pick every red object into the red bin, leave the white ones")
 top camera ──► Meta SAM 3 ──► object masks ("small red object") + colour check
                                    │  pixel → mm through a hand-eye calibration
                                    ▼
             Muse Spark ──► which object next, which arm (plans the order, re-plans after a failure)
                                    ▼
   per object:  inverse kinematics on the URDF, the demo grasp rotated to the new object
                smooth minimum-jerk motion at 50 Hz with gravity-sag compensation
                force-feedback gripping: close slowly, stop when the jaw feels the object (servo load)
                3 simple retries (wider jaws, slide deeper), then the other arm helps
                carry → drop in the taught bin centre → force check that it was still held
```

* **Perception: Meta SAM 3.** A text prompt (`"small red object"`) returns a pixel mask for every matching object. A colour check inside each mask keeps the red ones. The bin and anything outside the taped work area are ignored. If SAM 3 isn't available, the code falls back to plain colour segmentation. SAM 3 runs locally on the Orin GPU in bfloat16: about 0.6 s per top-camera frame after an 11 s load. *(The two-arm results below were recorded before SAM 3 was switched on, with the colour path.)*
* **Reasoning: Meta Muse Spark.** Spark turns the single demonstration into a written rule. During a run it decides the order of the objects and re-plans after a failed grasp. Each arm's painted reach map decides which arm can take an object. All answers are strict JSON with validation and a rule-based fallback, so the arms never wait on the network.
* **Everything else is classical robotics, and transparent:**
  * **calibration:** touch calibration or **self-calibration**, where the arm puts a cube down and the camera finds it;
  * **motion:** numpy forward/inverse kinematics, smooth trajectories;
  * **grasping:** grasp success measured from the gripper servo's load and position.

## Two arms

* Each arm's reachable area is **painted by hand**: torque off, the gripper tip is the brush (`paint_workspace.py`).
* Objects only the **left** arm can reach are picked by the left arm and put on a **handoff spot** that both arms reach. The right arm then bins them.
* If the right arm misses an object three times, it backs off a few centimetres and the left arm takes the object to the handoff spot.
* Both arms work **at the same time**, each in its own thread on its own serial bus. A lock on the shared area means only one arm is in the middle at a time.

## Results (real robot)

| Run | Mined | Notes |
|---|---|---|
| two-arm run, old camera | 4 / 4 | every grasp succeeded on the first try; 2 objects handed from the left arm to the right; 271 s |
| self-calibration, new camera | 10 / 10 re-picks (right arm) | leave-one-out position error about 12 mm |

## Hardware

* 2 × SO-101 follower arms (Feetech STS3215 servos), 1 × SO-101 leader arm (used only for the demo and the touch calibration)
* NVIDIA Jetson AGX Orin (JetPack 6, CUDA 12.6), Python 3.12, PyTorch 2.11, LeRobot 0.6.1 (motor drivers)
* 3 USB cameras: top view, right wrist, left wrist

## Quick start

```bash
# 0. environment: LeRobot 0.6.1 + transformers (SAM 3), META_API_KEY=... in .env
# 1. teach once with the leader arm (records the demo, Muse Spark writes the rule)
python teach.py
# 2. calibrate each arm to the top camera (automatic: the arm places a cube, the camera finds it)
python selfcal.py --arm right
python selfcal.py --arm left
# 3. paint each arm's reachable area (torque off, move it by hand)
python paint_workspace.py --arm right
python paint_workspace.py --arm left
# 4. teach the drop point over the bin (right arm limp, hold the tip over the bin centre, SPACE)
python teach_bin.py
# 5. run: both arms, SPACE to start, Q to stop (both arms go home)
python mission.py --backend meta_api
```

The mission window shows each arm's state, the planner's decision and the live API cost. A Rerun window shows the three cameras, joint angles, gripper force and every decision.

## Files

| File | What it does |
|---|---|
| `mission.py` | the mission: dispatcher + one thread per arm, handoffs, shared-area lock, live cost |
| `perceive.py`, `sam3_detect.py` | top-camera perception (Meta SAM 3, colour fallback), pixel → mm |
| `brain.py` | Muse Spark client (Meta Model API, OpenAI-compatible), call log and cap |
| `teach.py` | records the one demonstration, builds `skill.json`, asks Spark for the rule |
| `execute.py` | motion (`Mover`), force-feedback grasping, grasp planning and retries |
| `kin.py` | SO-101 forward/inverse kinematics from the URDF (numpy only) |
| `two_arm.py` | which arm can reach what, handoff spot, left-arm handoff |
| `selfcal.py`, `calibrate.py` | camera calibration: automatic (arm places a cube) or by touch |
| `paint_workspace.py` | paint each arm's working area with its gripper tip |
| `teach_bin.py` | hand-teach the drop point over the bin |
| `cams.py`, `viz.py` | always-on cameras, live Rerun view |
| `cost.py` | dollar cost of the API calls per run |
| `tune.py`, `autotune.py`, `capture.py` | optional: live tuning sliders, auto-tuning, wrist-camera capture zone (off by default) |
| `grip_probe.py` | measures gripper force with and without an object |

## Safety

* Every motor command is limited to 5° from the current position (`max_relative_target`). The gripper's overload limit is raised for a firmer grip, but the over-current and 70 °C protections stay on.
* `Q` (or closing the window) aborts safely: the gripper opens and the arm lifts, then goes home.
* Arms work one at a time in the shared middle area.

## Limitations

* Objects must be roughly cube-sized (about 25 to 35 mm) to fit the demo's grasp; very different shapes need another demonstration.
* Positions are accurate to about 1 cm with the current calibration; the retries and the second arm cover the rest.
