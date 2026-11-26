Team Thumbi, IEEE Global Robot Championships Malta 2026, Robot Arm AI Challenge
Team lead: Adarsh Baburaj (adarshbaburaj8@gmail.com), IEEE student branch MAHE, United Arab Emirates

Contents
  docs/Thumbi_Technical_Document.md    system architecture, AI components, data, calibration, results, limitations, third party declaration
  code/                                source code and configuration (Chand stack)
  Game_01_Round_01/data/               robot data collected by the team: the teaching demonstration skill file, calibration data,
                                       capture zones, workspace maps, grasp memory
  Game_01_Round_01/models/             no team trained weights at this stage; pretrained models used are listed in models/README.txt
  Game_01_Round_01/training-notes/     how the action model is built from one demonstration (see notes.txt)

Running (on the Jetson AGX Orin, LeRobot environment)
  python calibrate.py --arm right|left     touch calibration (the leader guides the tip), writes calib.json / calib_left.json
  python teach.py                          record one demonstration, writes skill.json
  python capture.py --arm right|left       teach the wrist camera capture zone
  python mission.py --backend glimmer_local --offline --max-picks 8
                                           competition mode: no network except 127.0.0.1, local llama.cpp reasoning backend
  SPACE starts the mission, Q is a safe abort to the home pose.

External resources: none required beyond public pretrained checkpoints named in Game_01_Round_01/models/README.txt.
