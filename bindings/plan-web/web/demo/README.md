# Demo without a phone

`home.mp4`, `home.json` and `depth.bin` are a walk through a virtual home made
by `scripts/floor_plan/make_test_home.py`, as `tools/make_demo.py` writes them:
the video, its simulated IMU with the camera rig, and the disparity maps of some
frames (made beforehand with Depth Anything V2 Small, so that the demo needs no
network).

`result.json` is the plan the page made of that walk, kept by
`tools/record_result.mjs`. `check.jpg` is a frame of the same video, to try the
network on.
