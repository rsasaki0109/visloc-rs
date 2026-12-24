# Demos without a phone

Each folder has a walk as `tools/make_demo.py` writes it: the video
(`walk.mp4`), its IMU samples with the camera rig (`walk.json`) and the
disparity maps of some frames (`depth.bin`, made beforehand with Depth Anything
V2 Small, so that the demo needs no network). `result.json` is the plan the page
made of it, kept by `tools/record_result.mjs`.

- `room`: a real living room, video 42446137 of Apple's
  [ARKitScenes](https://github.com/apple/ARKitScenes) with the iPad's motion
  samples, as `scripts/floor_plan/arkit_home.py` converts it: shortened, made
  smaller and compressed again. `walk.json` also has the room's outline from the
  laser scan and the iPad's own path, only to compare the result with. The data
  are Apple's, under the terms in [room/LICENSE](room/LICENSE), not this
  repository's licence. G. Baruch et al., "ARKitScenes: A Diverse Real-World
  Dataset For 3D Indoor Scene Understanding Using Mobile RGB-D Data", NeurIPS
  Datasets and Benchmarks, 2021.
- `home`: a virtual home made by `scripts/floor_plan/make_test_home.py`.

`check.jpg` is a frame of the virtual home's video, to try the network on.
