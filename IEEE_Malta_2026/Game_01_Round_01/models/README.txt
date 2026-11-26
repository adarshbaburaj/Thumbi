No neural network weights have been trained or fine tuned by the team for this code base.
Pretrained models used as published:
  Muse Glimmer (Meta), local GGUF via llama.cpp: reasoning backend in competition mode
  hqfang/pi05-so100_101 (Hugging Face): zero shot evaluation only, not in the competition loop
  SmolVLA SO-101 pick and place checkpoint and MolmoAct2 SO-100/101: evaluated or downloaded for comparison only
Hosted models used only during development (not in scored runs): Meta Muse Spark, TypeSafe Jev.
The task specific model is the custom action model built from one demonstration: ../data/skill.json, the calibration data and grasp_memory.json.
