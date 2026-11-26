# Thumbi: Technical Submission and Best AI Award Assessment

*Team Thumbi (Adarsh Baburaj, team lead) | IEEE Global Robot Championships Malta 2026, Robot Arm AI Challenge*

Code base: Chand (github.com/adarshbaburaj/Chand_arm, commit fc52b9060c80b3550908db44b2eedf91c5531ecf, 5 Nov 2026) | Compute: NVIDIA Jetson AGX Orin


## 1. Summary

Thumbi is a low cost two arm manipulation system built from SO-101 arms. The idea behind it is simple: let large pretrained vision and language models do the thinking (what is on the table, which object next, did the grasp work) and keep the actual motion in a small action model of my own that is built from one teleoperated demonstration, a handful of calibration touches and the robot's own logged attempts. That way the robot gets a lot of capability straight from the VLM without needing hundreds of demonstrations or a large training run.

The rule across the whole stack is that models decide what and whether, and code I wrote decides how. No model sits inside the 50 Hz motor loop. Everything below is taken from the repository and its build log; where something is a design that is not yet finished it is labelled as such.


## 2. Hardware and compute

- Two SO-101 follower arms (Feetech STS3215 servos) about 47 cm apart (bases measured 467 to 473 mm apart after calibration), plus SO-101 leader arms used only for teaching and calibration, never during a scored run.
- Three USB cameras at 640x480 MJPG: one fixed top camera over the work area and one wrist camera on each follower.
- Single computer: NVIDIA Jetson AGX Orin (JetPack 6.2.3, CUDA 12.6), LeRobot for the arm drivers, Python, NumPy and OpenCV. All motor drivers and cameras connect to this one machine through udev aliases that are fixed per USB socket.
- Gripper force sensing comes from the servo itself (Present_Load, current and the lag between commanded and measured jaw position), so no extra sensor is needed.


## 3. System architecture

The system is layered so that every layer can be checked on its own:

| Layer | What it does | Implementation |
|---|---|---|
| Reasoning (VLM / LLM) | Reads the scene and the task rule, picks which object to take next and with which arm, settles disagreements by looking at the image | brain.py with a local llama.cpp backend (Muse Glimmer GGUF) or a hosted backend; strict JSON output, validated, one retry, then a plain rule fallback |
| Verification (vision judge) | Typed yes or no questions on camera frames: is this a real target, is the object between the fingers, is it held after the lift | judge.py, fused with the force signal; unsure answers (0.3 to 0.7) are escalated, never read as a no |
| Custom action model | Turns a chosen object into a grasp, carry and drop for a specific arm | teach.py, execute.py, capture.py, two_arm.py (Section 5) |
| Motion and safety | Smooth, safe joint motion at 50 Hz | execute.Mover: smooth motion profiles with load compensation, every command clipped to 5 degrees, gripper temperature guard, software e-stop |

Perception for coordinates is local and fast: the top camera image is segmented into objects with their colour, angle and a rough shape class, and located on the table for each arm through that arm's calibration. The VLM layers never output coordinates or joint angles, only choices and checks.

Competition configuration: Malta rules 5.4.2.2 and 5.4.5.4 to 5.4.5.6 forbid cloud compute in scored runs. The mission runner has an --offline mode that blocks every network connection except 127.0.0.1 (the socket connect call is patched) and selects the local llama.cpp backend on the Orin. In the hackathon runs described in Section 7 the reasoning and judge calls went to hosted models (Meta Muse Spark and TypeSafe Jev); those are switched off for Malta.


## 4. How the VLM is used

The VLM is treated as a source of common sense, not as a controller. It gets a short text scene (object list in mm with colour and shape) and, when needed, a camera frame, and it answers in a fixed JSON schema: which object, which arm, done or not. This gives the robot the ability to follow a plain language rule (for example red goes to the bin, leave the white ones, stop when no red is left) and to reason about order and arm choice without any task specific training.

The rule itself is extracted once from the teaching demonstration: teach.py shows the model the before and after frames of the demo and asks for the rule as JSON, which is saved into skill.json. A vision judge then answers fast typed questions at each phase of a pick so the robot never acts blind and knows whether a step worked. Judge answers are always fused with the physical force reading from the gripper, because the build log showed that a single 2D image is poor at judging depth (the judge said between the fingers with 0.79 to 0.94 confidence on grasps that closed on air).


## 5. The custom action model (minimal data)

Instead of training a large end to end policy, the action side is a compact model built from very little data:

- One demonstration. teach.py records a single leader to follower demo at 30 Hz (joints, gripper, top camera). The demo is split at gripper close and open. The grasp style is stored relative to the object (tool axis, offset from the object top, wrist roll relative to the object angle) together with the carry and drop poses. The recorded demo in the repo (demo_211726) is 46.4 s long.
- Generalising to new objects. For a new object, my custom action model adapts the demonstrated grasp style to the new object's position and angle and turns it into a full approach, grasp, carry and drop for the chosen arm, starting from the closest taught pose.
- Learning from its own attempts. Every grasp outcome updates a per arm, per shape grasp memory (grasp_memory.json): a running average of the offset that worked, with success and failure counts. Per arm reach maps were painted by hand guiding each gripper over its whole workspace (556 points for the left arm).
- Taught perception to action links. A capture zone in each wrist camera is taught automatically (the arm puts a cube down, opens without moving and photographs it), giving the picture of a sure grasp. A local visual servo (red blob tracking at about 10 Hz) can nudge the gripper until the object sits in that zone.
- Force feedback grasp. The gripper closes slowly; contact is detected when the jaw stops following the command or the load rises; it then squeezes only a few degrees past contact and confirms the hold by pushback after settling and after the lift. Measured on the arm: a held 30 mm cube showed contact at 16.6 to 23.4 and about 31 percent load, an empty gripper 3 to 6 percent.
- Recovery ladder. Up to three simple grasps (wider jaws and deeper each time), then troubleshooting: the right arm backs off and the left arm brings the object to a shared handoff spot both arms can reach; camera servo; a steeper angle of attack.

Together this is what I mean by getting more independent capability straight from the VLM with minimal training data: the VLM supplies understanding and judgement, and one demonstration plus calibration and self collected outcomes supply the motion.


## 6. Calibration

- Touch calibration (calibrate.py): the leader guides the tip onto the top centre of an object and the same point is marked in the top image, which links what the camera sees to where each arm reaches. Right arm: 11 points, leave one out error 7.4 mm. Table height was measured at minus 28.1 mm in the arm frame.
- Left arm: 10 points, mean error 6.1 mm, leave one out 9.9 mm.
- Self calibration after the top camera was raised (selfcal.py): the arm places a cube at about 10 spots by itself, steps out, the camera finds it and the arm picks it back up. Right arm: 9 points, leave one out 11.6 mm, re picks 10 of 10. Left arm: 9 points, leave one out 12.6 mm, re picks 6 of 10, all misses short, which led to an extra depth offset for the left arm.


## 7. Results so far (real runs, from the build log)

- Calibration check (milestone M3): 4 of 4 objects centred in the wrist camera at a 35 mm hover.
- First pick and place runs (M5): 2 objects, then 1 object into the bin; a gripper ramp bug was found and fixed.
- Run 8, first two arm run: 4 objects into the bin in 271 s, including 2 left to right handoffs, and every grasp succeeded on the first try (square, hexagon, pentagon, square). One object was outside both arms' reach and was correctly skipped.
- Later parallel runs (9 to 16) were mixed: typically 1 to 2 objects per run, with misses on the left arm and on non square shapes. These failures drove the per arm depth offsets, the grasp ladder and the decision to make simple mode the default.
- Zero shot VLA tests on the Orin, outside the scripted stack: the public pi0.5 SO-100/101 checkpoint picked a cube but dropped it after about 2 s, was jittery and took about 1.4 s per 50 step chunk; a public SmolVLA SO-101 pick and place checkpoint was not usable zero shot. This is why the learned end to end policy is not in the main loop yet.

I am not reporting an overall success rate because the runs were development runs with changing code, not a fixed benchmark.


## 8. Limitations and honest status

- No neural network weights have been trained or fine tuned by the team for this code base. Learned components are pretrained models used as they are, plus the data driven parts described in Section 5.
- Object detection for coordinates is colour based (HSV) and tuned for red objects; SAM 3 is planned as the primary detector but is not wired in at this commit. Multi colour sorting for Game 1 needs the colour classes extended.
- The local VLM on the Orin currently runs text only (the vision projector file for Muse Glimmer was not yet downloaded at this commit), so image based checks offline fall back to the force signal and the local servo.
- Grasps on the left side of the table and on non square shapes are the weakest point.


## 9. Third party models, software and data

- Arms: SO-101 (TheRobotStudio SO-ARM100 design) and its published robot description file.
- Software: LeRobot (Hugging Face), PyTorch, OpenCV, NumPy, llama.cpp, Rerun for live visualisation, httpx, Tkinter.
- Models: Meta Muse Glimmer (local GGUF, reasoning backend); Meta Muse Spark and TypeSafe Jev (hosted, used only in hackathon development runs, not in Malta scored runs); Meta SAM 3 (planned); hqfang/pi05-so100_101 (pi0.5 fine tuned on the MolmoAct2 SO-100/101 dataset), a SmolVLA SO-101 pick and place checkpoint and MolmoAct2 SO-100/101 for zero shot evaluation only. Scale AI FineART is referenced for the subtask data format only.
- Data: all robot data (demonstration, calibration points, workspace maps, grasp memory, run logs) was collected by the team on its own rig. No personal data is collected.


## 10. Next steps

- Log every attempt as a LeRobot v3 episode with a language subtask timeline (the format used by FineART), so failures and successes become training data automatically.
- Fine tune pi0.5 SO-100/101 on our own two arm episodes and use it as a guarded skill that a progress monitor can stop, replacing scripted skills only when it wins an A/B test.
- A fast System 1 action model on the Orin with the VLM as the slower System 2 planner, for lower control latency.
- Local vision for the VLM on the Orin and SAM 3 segmentation for colour and shape sorting.
