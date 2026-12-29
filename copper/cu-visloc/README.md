# cu-visloc

[Copper](https://github.com/copper-project/copper-rs) (`cu29`) tasks for
visloc-rs: the repository's Basalt stereo-inertial VIO port
(`pipelines/basalt`), the VIO with Basalt's online mapper (loop closure and
global BA, the ROS 2 node's `mapper:=true`), map localization correcting
the VIO into a saved map (the ROS 2 node's core, `pipelines/map-localize`),
single images localized in a COLMAP map, and people placed in the map, as
Copper tasks, plus a EuRoC playback source and TUM trajectory sinks for
running them on recorded data.

## Replay a walk in Rerun

[![Rerun showing the tracked phone video, estimated 3D path, landmarks and performance plots](https://raw.githubusercontent.com/copper-project/visloc-rs/086456102c171863771ddf7aaf9ff0fc23a0393f/copper/cu-visloc/advio-rerun.png)](https://raw.githubusercontent.com/copper-project/visloc-rs/086456102c171863771ddf7aaf9ff0fc23a0393f/copper/cu-visloc/advio-rerun.png)

*Copper replay of ADVIO 02 (Cortés et al., ECCV 2018, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).*

The optional `demo` feature builds the native Rerun viewer. Install
Rust 1.98 with `rustup toolchain install 1.98.0` and put FFmpeg on your
PATH. On Ubuntu, install `libudev-dev` and `pkg-config` for gamepad support.

From the repository root, `cargo run -r` selects the Copper toolchain and
enables the demo. From `copper/cu-visloc`, run the binary directly with

```sh
cargo run -r --locked --features demo
```

The Rerun desktop window opens on a one-minute walk through a shopping
mall. The decoder reads the bundled video and the Copper graph streams
results directly into the viewer in memory. No Rerun installation, camera
or separate dataset download is needed.

- **Camera** shows the phone video with green dots on tracked features.
- **World** shows the estimated camera path in orange, the phone in yellow
  and the current 3D landmarks in teal. Grid lines are five metres apart.
  Drag to orbit and scroll to zoom.
- **Plots** show the number of tracked features, speed in m/s and the time
  spent processing each frame in Basalt in milliseconds.

Press Space to pause the display, then scrub the timeline to inspect a
frame. Close the window to stop the replay. The [Copper graph](sim.ron)
feeds recorded IMU samples and camera frames into a native monocular
Basalt session, which computes poses and tracks during playback.

The [bundled recording](../../bindings/wasm/web/demo/README.md) is an
excerpt from [ADVIO](https://github.com/AaltoVision/ADVIO), sequence 02,
by S. Cortés, A. Solin, E. Rahtu and J. Kannala (ECCV 2018). The video and
sensor data retain their [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
license.

| task | Copper kind | inputs → outputs |
|---|---|---|
| `cu_visloc::tasks::BasaltVioTask` | `CuTask` | `ImuBatch`, `CameraFrame` → `VioPose` |
| `cu_visloc::tasks::BasaltVioMapperTask` | `CuTask` | `ImuBatch`, `CameraFrame` → `VioPose`, `MapPose` |
| `cu_visloc::tasks::MapLocalizeTask` | `CuTask` | `CameraFrame`, `VioPose` → `MapPose` |
| `cu_visloc::tasks::BasaltVioFusionTask` | `CuTask` | `ImuBatch`, `CameraFrame`, `WheelOdometry`, `VioFeedback` → `VioPose` |
| `cu_visloc::tasks::MapLocalizeFusionTask` | `CuTask` | `CameraFrame`, `VioPose`, `WheelOdometry` → `MapPose`, `VioFeedback` |
| `cu_visloc::tasks::ColmapLocalizeTask` | `CuTask` | `CameraFrame` → `CameraLocalization` |
| `cu_visloc::tasks::YoloxPeopleTask` (`PeopleTask<D>`) | `CuTask` | `CameraFrame`, `MapPose` → `PeopleInMap` |
| `cu_visloc::tasks::WheelCalibrationTask` | `CuTask` | `WheelOdometry`, `ImuBatch`, `VioPose`, `VioFeedback` → `WheelOdometry` (calibrated) |
| `cu_visloc::tasks::NoWheelOdometry` | `CuSrcTask` | → `WheelOdometry` (never sent) |
| `cu_visloc::feedback::VioFeedbackLoopSink` | `CuSinkTask` | `VioFeedback` → loop channel |
| `cu_visloc::feedback::VioFeedbackLoopSource` | `CuSrcTask` | loop channel → `VioFeedback` |
| `cu_visloc::tasks::EurocSource` | `CuSrcTask` | → `ImuBatch`, `CameraFrame` |
| `cu_visloc::tasks::TumTrajectorySink` | `CuSinkTask` | `VioPose` → TUM file |
| `cu_visloc::tasks::TumMapPoseSink` | `CuSinkTask` | `MapPose` → TUM file |
| `cu_visloc::tasks::PeopleCsvSink` | `CuSinkTask` | `PeopleInMap` → CSV |

The message types (`cu_visloc::msgs`) are plain data: a camera or IMU
driver task can produce them without depending on visloc.

This crate is **not** a member of the root Cargo workspace (listed in the
root `[workspace] exclude`; it declares its own `[workspace]`) and has its
own `Cargo.lock`. Copper 1.4 needs Rust 1.98, newer than the repository-wide
1.94 pin, so the crate pins its own toolchain (`rust-toolchain.toml`).

## Build and test

```sh
cd copper/cu-visloc
cargo build --release
cargo test
```

The tests run real Copper graphs (`#[copper_runtime]`):

- `tests/copper_graph.rs`: a synthetic static stereo rig → `BasaltVioTask` →
  a collecting sink. Every frame is estimated in the cycle it arrives, stays
  near the origin and is gravity-aligned. The threaded estimator, `lossless`,
  gives the same poses as the inline one; fed faster than it runs, it skips
  frames only when live, and ends at the newest frame.
- `tests/euroc_playback.rs`: the example graph on a synthetic sequence in
  EuRoC layout. Its TUM trajectory is identical, line for line, to the
  repository's direct path (`EurocSensorDataset::frame` into the Basalt
  adapter, as `basalt_euroc_vio_demo` runs it).
- `tests/mapper_graph.rs`: the synthetic rig → `BasaltVioMapperTask` in a
  Copper graph, with a keyframe on every frame so keyframes reach the
  mapper. The mapper's correction arrives during the run, and stopping the
  graph writes the loop-closed trajectory, one pose per frame. Outside a
  graph, its VIO poses are identical to `BasaltVioTask`'s (retaining the
  mapper's MargData does not change the trajectory).
- `tests/map_localize_graph.rs`: a camera at the origin of a synthetic saved
  map, with VIO odometry in an offset frame → `MapLocalizeTask`. Once the
  fixes set the correction, every pose comes out at the map origin, inline
  in a Copper graph and with localization on its own thread.
- `tests/fusion.rs`: the fusion tasks. The wheel velocity and the static
  hold go into the estimator; a 2 s blackout of the camera is bridged on
  the wheel odometry (no output-frame reset, the VIO takes over where the
  wheels left off); map fixes become pose priors and a recovery request
  resets the VIO; and a Copper graph closes the map feedback loop
  (`tests/fusion_graph.ron`).
- `tests/replay.rs`: Copper log replay of that loop. The graph is recorded
  with its copperlists, twice, and the two logs are identical. A
  simulation build of the graph then re-runs the first log: the sources,
  and so the fed-back fixes, come from the log; the VIO and map
  localization run again; the sinks are suppressed. Every copperlist comes
  out byte for byte as recorded.
- `tests/wheel_calibration.rs`: `WheelCalibrationTask` on a synthetic drive
  (1 m, a turn in place, 1 m back) with the body 5 cm off the wheels' point,
  a VIO 2% long and a map 1% long. It passes the wheels through, then takes
  the offset from the VIO and the scale from the map's localizations, with
  no jump where the estimate takes over. The saved calibration applies from
  the first pose of the next run. The test graph (`tests/fusion_graph.ron`)
  also runs it, between the loop and map localization.
- `tests/colmap_localize.rs`: `ColmapLocalizeTask` on a COLMAP text model
  and descriptor store written to disk (three slabs at 4, 6 and 8 m): a
  query image taken 16 cm along x is localized there, failures (no right
  image, a wrong image size) are reported, frames are skipped by
  `localize_every`, and a Copper graph localizes every other frame
  (`tests/colmap_localize_graph.ron`). Threaded, every image taken is
  localized and output in order, the first and the last included.
- `tests/people.rs`: `PeopleTask` with a detector that sees one person
  3 m in front of a camera 1 m above the floor. The person is placed in the
  map with the body's map pose at the image's stamp, keeps one ID, waits
  for a map pose that comes later, and is dropped without one; a Copper
  graph whose map poses come a frame late (`tests/people_graph.ron`).
  Threaded, with a detector taking 200 ms an image, no cycle takes 100 ms
  and the images come out in time order.

## Run on EuRoC

```sh
cargo run --release --example copper_euroc_vio -- \
    --dataset /data/euroc/MH_01_easy --output mh01_copper.txt
```

The graph is `examples/copperconfig.ron`; the example fills in its paths
from the command line (`--calibration`, `--config` default to the
repository's `configs/basalt/variants/official_euroc_ds/` pair). Other
options: `--max-frames <n>`, `--threaded`, `--lossless`, `--rate <hz>`,
`--log <file.copper>` (the Copper log), `--no-urgent-keyframes`.

On EuRoC MH_01 (all 3,682 frames) with `--no-urgent-keyframes` the
trajectory is identical to `basalt_euroc_vio_demo --no-marg-data` on the same
sequence: 3.00 cm rigid ATE against ground truth. With the urgent-keyframe
defaults (the online demo's and the ROS 2 node's) it is 4.78 cm.

## Map localization on EuRoC

`examples/map_localize.ron`: EuRoC playback → VIO → `MapLocalizeTask` →
the VIO and the map-frame trajectories.

```sh
# A map of MH_01, once (from the repository root):
cargo run --release --features basalt-lm-workspace-reuse \
    --example basalt_euroc_online_slam_demo -- --euroc-dir $D/MH_01_easy \
    --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
    --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
    --out-dir runs/mh01_slam --save-map runs/mh01_map
# MH_02 localized in it:
cd copper/cu-visloc
cargo run --release --example copper_euroc_map_localize -- \
    --dataset $D/MH_02_easy --map ../../runs/mh01_map --output mh02_map.txt
```

Options: `--vio-output`, `--localize-every <n>` (5),
`--initial-localize-every <n>` (1), `--projection-radius-px <px>` (20),
`--threaded`, `--rate <hz>`, `--no-urgent-keyframes`, `--max-frames`,
`--log`. `--map-prior` runs `examples/map_localize_feedback.ron` instead:
the localization's fixes go back into the VIO as pose priors through the
feedback loop (see [the fusion tasks](#wheels-and-map-feedback-the-fusion-tasks)).
`--recover-after <n>` (only with `--map-prior`) also has the localization
ask the VIO to reset after `n` rejected full fixes in a row.


MH_02 localized in a map of MH_01 (a different flight), scored like
[docs/basalt_map_localization.md](../../docs/basalt_map_localization.md)
(`scripts/evaluate_map_localization.py --mode fixed`, the map-to-ground-truth
transform fitted once on the SLAM run that built the map), all with
`--no-urgent-keyframes`:

| run | map poses | RMSE | median | max |
|---|---|---|---|---|
| `basalt_euroc_localize_demo --vio` (reference) | 3,039 / 3,040 | 1.94 cm | 1.55 cm | 5.0 cm |
| Copper, inline (as fast as it runs, ~15.5 frames/s) | 3,038 / 3,040 | 1.97 cm | 1.58 cm | 5.0 cm |
| Copper, `--threaded`, played at 20 Hz | 2,916 / 3,040 | 2.45 cm | 1.59 cm | 7.4 cm |
| Copper, inline, `--map-prior` | 3,038 / 3,040 | 1.77 cm | 1.38 cm | 4.9 cm |

The inline run is not bit-identical to the demo (which has its own
localization loop) but matches it to 0.3 mm RMSE. In the threaded run on a
4-core VM, the VIO could not always keep up with 20 Hz while the playback's
PNG decoding and the localization shared the CPU, and dropped 120 frames
(gaps of at most 0.2 s) as designed; that run predates skipping to the
newest frame. With `--map-prior` the fixes also
pull the VIO itself toward the map: its own rigid ATE falls from 3.50 cm to
3.29 cm.

## Online mapper (SLAM) on EuRoC

`examples/slam.ron`: EuRoC playback → `BasaltVioMapperTask` → the VIO
odometry and the live map-frame poses; when the graph stops, the mapper's
final global optimization and the loop-closed trajectory.

```sh
cargo run --release --example copper_euroc_slam -- \
    --dataset /data/euroc/MH_01_easy \
    --output vio.txt --map-output map_poses.txt --final-output slam.txt
```

Other options: `--mapper-queue <n>` (64), `--optimize-every-k <n>` (100),
`--threaded`, `--rate <hz>`, `--no-urgent-keyframes`, `--max-frames`,
`--calibration`, `--config`, `--log`.

On EuRoC MH_01 (all 3,682 frames, urgent-keyframe defaults, inline, played
as fast as it runs), rigid ATE against ground truth:

| trajectory | RMSE | max |
|---|---|---|
| VIO odometry (`--output`) | 4.78 cm | 11.6 cm |
| live map-frame poses (`--map-output`) | 3.51 cm | 8.0 cm |
| loop-closed, after the final optimization (`--final-output`) | 1.53 cm | 5.0 cm |
| `basalt_euroc_online_slam_demo`'s `trajectory_online.tum` (reference) | 1.53 cm | 5.0 cm |

The loop-closed trajectory matches the demo's to within 2.9 mm per pose. It
is not bit-identical: the background global BA passes finish at different
points of the run, and the mapper's RANSAC is seeded from the wall clock in
both.

## Using the VIO task in your own graph

```ron
(
    tasks: [
        (id: "imu", type: "my_drivers::Imu"),        // outputs ImuBatch
        (id: "camera", type: "my_drivers::Stereo"),  // outputs CameraFrame
        (
            id: "vio",
            type: "cu_visloc::tasks::BasaltVioTask",
            config: {
                "calibration": "/path/to/basalt_calib.json",
                "config": "/path/to/basalt_config.json",
                "threaded": true,
            },
        ),
        // ...
    ],
    cnx: [
        // The VIO task's inputs in this order: IMU first, then the camera.
        (src: "imu", dst: "vio", msg: "cu_visloc::msgs::ImuBatch"),
        (src: "camera", dst: "vio", msg: "cu_visloc::msgs::CameraFrame"),
        (src: "vio", dst: "...", msg: "cu_visloc::msgs::VioPose"),
    ],
)
```

`BasaltVioTask` configuration keys:

| key | default | meaning |
|---|---|---|
| `calibration` | required | Basalt calibration JSON (`{"value0": {...}}`) |
| `config` | required | Basalt VIO config JSON |
| `mono_camera` | unset (stereo) | monocular-inertial VIO on this camera of the calibration |
| `imu_seed_klt` | `false` | seed KLT with the IMU rotation |
| `max_iterations` | config | overrides `config.vio_max_iterations` |
| `urgent_keyframes` | `true` | the online demo's urgent-keyframe defaults (config values win) |
| `max_queued_frames` | `4` | frames waiting for IMU (and, with `threaded`, for the worker) before the oldest is dropped |
| `imu_capacity` | `4000` | IMU samples buffered before the oldest is dropped |
| `threaded` | `false` | run the estimator on its own thread |
| `lossless` | `false` | never drop a frame, for a recording: a `threaded` estimator that falls behind holds the graph up |

Behaviour:

- **Inputs.** `ImuBatch` holds the IMU readings since the previous cycle, in
  the IMU frame and clock of the calibration. `CameraFrame` holds the left
  (cam0) and, for stereo, the right (cam1) image in Basalt's 16-bit
  convention (`GrayImage16::from_mono8` converts 8-bit luma). Its stamp is the
  camera clock; the task adds the calibration's `cam_time_offset_ns`. A frame
  is estimated once the IMU reaches its stamp, with the same IMU intervals as
  the EuRoC reader and the ROS 2 node.
- **Output.** One estimate per cycle, the oldest not yet output (no payload
  when none is waiting): estimates that finish together come out in the
  following cycles, so every one reaches the graph, in order. Each holds the
  body (IMU) pose in Basalt's gravity-aligned world frame, velocity,
  biases. `reset_count` increases when the estimator failed and restarted
  (a new world frame).
- **Inline or threaded.** A Basalt step takes milliseconds to tens of
  milliseconds. Inline (the default) runs it inside `process`, which keeps
  the run deterministic per cycle (Copper's log replay relies on that) but
  holds up the rest of the graph for that time. `threaded: true` runs it on
  its own thread: `process` only hands over the inputs and picks up finished
  estimates, so they arrive a cycle or more later.
- **When a threaded estimator falls behind** it goes on with the newest frame
  and drops those that came in meanwhile, so the pose stays recent instead of
  catching up on old frames (below). The IMU readings of a dropped frame are
  kept, so the estimate has no gap. Frames released together while the
  estimator is idle (IMU in late batches) are all estimated. For a recording
  that has to be estimated in full, set `lossless: true`: `process` then waits
  for the worker instead.
- **Counters.** `counters()` of the task has `frames_dropped`, and
  `pose_age_ns` and `max_pose_age_ns`: how far the newest frame was ahead of
  the pose when that came out, on the camera's clock. A task that dropped
  frames says so once on stderr when it stops.

  Age of the pose (median / 99th percentile over all IMU ticks) before and
  after skipping to the newest frame, on 35 s of EuRoC V1_01 (V1) and TUM VI
  room1 and room4 (R1, R4), mean of three runs on a 4-core VM. A slower
  computer is played as faster sensors, ages are in sensor time:

  | computer | before | after | ATE before, V1 / R1 / R4 | ATE after |
  |---|---|---|---|---|
  | twice as fast (one run) | 50-55 / 84-100 ms | 50-55 / 82-90 ms | 2.6 / 1.8 / 2.3 cm | 2.6 / 1.8 / 2.3 cm |
  | this VM | 79-342 / 503-575 ms | 72-98 / 154-183 ms | 2.7 / 2.1 / 2.5 cm | 2.6 / 2.0 / 2.7 cm |
  | half as fast | 474-620 / 841-975 ms | 144-175 / 286-362 ms | 2.5 / 4.1 / 5.1 cm | 2.6 / 4.0 / 4.2 cm |
  | a quarter as fast | 979-1193 / 1602-1859 ms | 243-280 / 511-575 ms | 4.6 / 5.8 / 5.8 cm | 3.1 / 7.2 / 8.7 cm |

  With a quarter of the speed only every third frame or so can be tracked, so
  a pose that is there sooner is not always a better one: V1 gains, the rooms
  lose accuracy.
- **Copper keyframes.** Basalt's state is not serialized (`Freezable` is
  empty), so a Copper replay re-runs the estimator from the start of the log
  rather than resuming from a keyframe.

## Using the map localization task

Connect the camera first, then the VIO pose:

```ron
(id: "localize", type: "cu_visloc::tasks::MapLocalizeTask",
 config: {"map": "/path/to/saved_map", "threaded": true}),
// ...
(src: "camera", dst: "localize", msg: "cu_visloc::msgs::CameraFrame"),
(src: "vio", dst: "localize", msg: "cu_visloc::msgs::VioPose"),
(src: "localize", dst: "...", msg: "cu_visloc::msgs::MapPose"),
```

| key | default | meaning |
|---|---|---|
| `map` | required | map directory saved by `basalt_euroc_online_slam_demo --save-map` |
| `camera` | `0` | map camera of the images (0: the frame's left image, 1: the right) |
| `localize_every` | `5` | localize every N-th image once there is a map pose |
| `initial_localize_every` | `1` | ... and every N-th before, or within `initial_window_s` of the latest localization |
| `initial_window_s` | `30` | |
| `prior_wait_s` | `0.3` | how long a picked image waits for the VIO pose at its stamp (the projection prior) |
| `min_inliers`, `max_hamming`, `projection_radius_px`, `match_threads` | measured defaults | localization tunables (`visloc_map_localize::MapLocalizeOptions`) |
| `threaded` | `false` | localize on its own thread |

It is the ROS 2 node `visloc_map_localize_node`'s core (now the shared
`visloc-map-localize` crate): each localized image gives a fix, paired with
the VIO pose at its stamp to keep the `map -> odom` correction, and every
VIO pose is output in the map frame (`MapPose`: body pose, the correction,
time and travel since the newest fix). Only one image is localized at a
time; with `threaded`, a picked image waits while the worker is busy and is
replaced by newer picks. A VIO reset (`VioPose::reset_count`) restarts the
correction.

## Localizing single images in a COLMAP map

`ColmapLocalizeTask` is the ROS 2 node `visloc_localize_node`'s core (now
`visloc_map_localize::colmap_localize`): each picked image is localized on
its own, with no odometry: SIFT (the repository's pure-Rust SIFT), matching
against the map's landmark descriptors, PnP RANSAC.

```ron
(id: "localize", type: "cu_visloc::tasks::ColmapLocalizeTask",
 config: {"map": "/path/to/colmap/sparse/0",
          "descriptors": "/path/to/landmark_descriptors.txt"}),
// ...
(src: "camera", dst: "localize", msg: "cu_visloc::msgs::CameraFrame"),
(src: "localize", dst: "...", msg: "cu_visloc::msgs::CameraLocalization"),
```

| key | default | meaning |
|---|---|---|
| `map` | required | COLMAP model directory (`cameras/images/points3D`, `.bin` or `.txt`) |
| `descriptors` | unset | landmark descriptor store (`<landmark_id> <floats...>` per line); unset: descriptors embedded in the map (a COLMAP model has none) |
| `camera_id` | smallest | map camera the images are localized with |
| `camera` | `0` | image of the frame (0: left, 1: right) |
| `localize_every` | `1` | localize every N-th frame |
| `min_inliers` | `12` | |
| `ransac_iterations` | `128` | |
| `reprojection_threshold` | `4.0` | PnP inlier threshold (px) |
| `ratio` | `0.8` | descriptor ratio test (<= 0 disables) |
| `sift_max_keypoints` | `4000` | |
| `sift_root` | `false` | RootSIFT descriptors |
| `threaded` | `false` | localize on its own thread |

Each localized image gives a `CameraLocalization`: the camera's pose in
the map (`T_map_camera`, identity when not localized), the feature, match
and inlier counts, the reprojection error, and the failure reason. The
map's descriptors must come from a compatible extractor (128-D SIFT, L2 or
RootSIFT as `sift_root` says). The image must have the map camera's size;
it is not rescaled.

Localization runs inline unless `threaded` is set, and SIFT on a full
image takes a while. In a release build, a 320x240 image held the graph's
cycle for 0.7 s inline and for 27 µs threaded. With `threaded`, an image
picked while the worker is busy waits, replaced by any newer pick, and each
localization is output in a later cycle, one per cycle. Threaded output
depends on timing, so a log of it does not replay identically.

## People in the map

`PeopleTask` is the ROS 2 node `visloc_people_node`'s core (now
`visloc_map_localize::people`): camera-0 images go through a person
detector and ByteTrack, and each tracked person is placed on the floor
with the body's pose in the map at the image's stamp. The floor is found
in the saved map (`map`) or set by the camera's height
(`camera_height_m`). People keep an ID in the map over image track
changes, and when seen again within `reid_forget_s`.

`YoloxPeopleTask` runs YOLOX with ONNX Runtime. Build with the crate's
`people` feature (`ORT_DYLIB_PATH` names the ONNX Runtime library at run
time):

```ron
(id: "people", type: "cu_visloc::tasks::YoloxPeopleTask",
 config: {"model": "/path/to/yolox_nano.onnx",
          "calibration": "/path/to/calibration.json",
          "map": "/path/to/saved_map"}),
// ...
(src: "camera", dst: "people", msg: "cu_visloc::msgs::CameraFrame"),
(src: "localize", dst: "people", msg: "cu_visloc::msgs::MapPose"),
(src: "people", dst: "...", msg: "cu_visloc::msgs::PeopleInMap"),
```

| key | default | meaning |
|---|---|---|
| `model` | required | YOLOX ONNX model |
| `input_size` | `416` | the model's input size: 416 (nano, tiny) or 640 (s, m, l, x) |
| `calibration` | required | Basalt calibration JSON (camera 0 and `T_imu_cam`) |
| `map` | unset | saved map directory: the floor from its points |
| `camera_height_m` | unset | without `map`: the camera's height above the floor (m) |
| `min_score` | `0.5` | place tracked people scored at least this |
| `keep_head_cut` | `true` | keep boxes cut only by the top of the image |
| `body_radius_m` | `0.15` | put the person this far beyond the box's bottom |
| `reid_forget_s`, `reid_gate_m` | `60`, `0.4` | IDs in the map (`reid_forget_s` 0: the image tracks' IDs) |
| `min_height_m`, `max_height_m` | `0`, `0` | drop people placed shorter (not boxes cut at the top) or taller (0: no bound) |
| `detect_every` | `1` | detect in every N-th frame |
| `max_pose_gap_ms` | `60` | the map pose used is within this of the image's stamp |
| `pose_wait_ms` | `300` | an image waits for its map pose until frames this much later (sensor time) have come |
| `threaded` | `false` | detect on its own thread |

Each image placed gives a `PeopleInMap`: each person's ID in the map, the
image track's ID, where they stand (map frame, z up), their height and
distance, and the score. Images are placed in order, one per cycle, once
the map pose at their stamp has come. Detection runs inline unless
`threaded` is set. With `threaded`, the detector runs on its own thread; a
frame picked while it is busy waits, replaced by any newer pick, and
tracking and placement follow, in time order, when its detections come
back. As with `ColmapLocalizeTask`, threaded output does not replay
identically from a log.

### On a photo, with YOLOX

`examples/copper_people_photo.rs` runs `YoloxPeopleTask` on one photo,
with a level pinhole camera at a given height, and also runs the same
model on the colour photo for comparison (`CameraFrame` is grayscale):

```sh
# yolox_nano.onnx: https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
# (sha256 in docs/object_tracking.md)
ORT_DYLIB_PATH=/path/to/libonnxruntime.so \
cargo run --release --features people --example copper_people_photo -- \
    --model yolox_nano.onnx --image photo.png --focal-px 870 --camera-height-m 1.5
```

On a street photo (810x1080, two people in full view and two cut off by
the sides), with YOLOX nano and ONNX Runtime 1.29 on 4 CPU cores:

| input | people found (score) | detection |
|---|---|---|
| colour | 4 (0.85, 0.81, 0.68, 0.25) | 14 ms |
| gray (what the task sees) | the same 4 (0.86, 0.78, 0.47, 0.30), and a false one at 0.14 | 12 ms |

The task places the two in full view. It skips the two cut by the sides
(their feet are out of view) and the false one (below `min_score`). The
cycle took 26.7 ms inline (including the session's first run) and 1.6 ms
with `threaded`. The positions and heights are only as good as the guessed
camera (focal length, height, level): the heights came out at 2.1-2.2 m,
probably because the phone was tilted down.

Another detector: implement `PeopleDetector` (`visloc_objects::ObjectDetector`,
built from the task's configuration, plus `cu29::reflect::TypePath`) and
name `PeopleTask<YourDetector>` through a type alias in the graph, as the
test does.

### The whole graph, on EuRoC

`examples/map_localize_people.ron` is the whole robot graph in one Copper
app, what the ROS 2 launch file starts as nodes: EuRoC playback, Basalt
VIO, localization in a saved map, and `YoloxPeopleTask` placing people in
the map, with the map-frame trajectory (`TumMapPoseSink`) and the people
(`PeopleCsvSink`, the columns of `visloc_people_node --record`) written
out. `examples/copper_euroc_people.rs` runs it at a camera's pace (20 Hz
by default):

```sh
ORT_DYLIB_PATH=/path/to/libonnxruntime.so \
cargo run --release --features people --example copper_euroc_people -- \
    --dataset $D/MH_02_easy --map ../../runs/mh01_map --model yolox_nano.onnx \
    --threaded --output mh02_map.txt --people-output people.csv
```

The floor for the people comes from the map's points. `--threaded` puts
the VIO and the localization on their own threads; YOLOX is on its own
thread unless `--inline-detection` is given.

On MH_02 in the MH_01 map, with YOLOX nano and ONNX Runtime 1.29 on 4 CPU
cores, all 3040 frames ran at 20 fps. The cycle took 2.8 ms (median),
7.5 ms (p99) and 9.1 ms at most. The map-frame trajectory's ATE was
0.020 m (SE(3) alignment, 2556 poses). The machine hall has an operator
on a raised platform, and YOLOX finds them: 191 of the 214 rows placed are
theirs, and the other 23 are pipes. Placed with the floor's height under
the camera, the operator comes out at distances and heights that jump
around (0.3-2.9 m tall), so they get 21 IDs instead of one. Dropping
people outside 1.0-2.3 m (`--min-height 1 --max-height 2.3`) makes it
worse: it keeps 14 of the operator's rows and 21 of the pipes'. Which
frames the threaded detector picks depends on timing, so the people differ
a little from run to run.

## Using the VIO + online mapper task

Same inputs (IMU first, then the camera) and configuration keys as
`BasaltVioTask`, plus the mapper's; two outputs, the odometry pose first:

```ron
(id: "slam", type: "cu_visloc::tasks::BasaltVioMapperTask",
 config: {
     "calibration": "/path/to/basalt_calib.json",
     "config": "/path/to/basalt_config.json",
     "mapper_trajectory_out": "/path/to/slam.txt",
 }),
// ...
(src: "slam", dst: "...", msg: "cu_visloc::msgs::VioPose"),
(src: "slam", dst: "...", msg: "cu_visloc::msgs::MapPose"),
```

| key | default | meaning |
|---|---|---|
| every `BasaltVioTask` key | | |
| `mapper_queue` | `64` | mapper packets queued before new ones are dropped |
| `mapper_optimize_every_k` | `100` | new keyframes between background global BA passes |
| `mapper_trajectory_out` | unset | TUM file for the loop-closed trajectory, written when the task stops; unset skips the final optimization |

It is the ROS 2 node's `mapper:=true` (the session is shared:
`visloc_basalt::mapper_live`). The VIO retains the MargData of the keyframes
it marginalizes and sends it to Basalt's `OnlineNfrMapper` on its own
thread, through a bounded queue that drops packets when the mapper falls
behind instead of stalling the graph. `VioPose` is exactly `BasaltVioTask`'s
output. `MapPose` is the same pose in the map frame by the latest
`map -> odom` correction, `T_map_odom = T_mapper(k) * T_vio(k)^-1` for the
newest keyframe `k` a global BA has optimized (identity before the first;
`seconds_since_fix` / `metres_since_fix` count from `k` and are infinite
until then). When the task stops with `mapper_trajectory_out` set, the
mapper ingests the queued packets, runs its final global optimization and
corrects every VIO frame (interpolated between keyframes, as the demo's
`trajectory_online.tum`). A VIO reset restarts the mapper.

## Wheels and map feedback: the fusion tasks

`BasaltVioFusionTask` and `MapLocalizeFusionTask` are `BasaltVioTask` and
`MapLocalizeTask` with what the ROS 2 nodes (`visloc_vio_node`,
`visloc_map_localize_node`) add around them: a second odometry (wheels),
the VIO's external factors (map fixes as pose priors, the wheel velocity,
the static hold), the lost-tracking monitor with the wheel bridge, and the
recovery request. The shared, transport-agnostic parts are
`visloc_basalt::vio_live` and `visloc_map_localize`; `cu_visloc::fusion`
is the Copper-independent wrapper. Every feature is off by default, and
with all of them off the tasks give exactly the plain tasks' poses.

`WheelOdometry` is the wheel odometry's pose (in its own odometry frame)
and twist (in its body frame), stamped on the camera clock. Without wheels,
connect a `NoWheelOdometry` source: Copper needs every input connected.

### The feedback loop

The VIO's priors come from map localization, which runs after it, and a
Copper graph must be acyclic. So the feedback goes around the graph through
a named in-process channel: `VioFeedbackLoopSink` puts map localization's
`VioFeedback` (the fixes the correction used, every localization in the map
frame, and the count of recovery requests) into the channel at the end of a cycle, and
`VioFeedbackLoopSource` takes it out at the start of the next, before the
VIO runs. Feedback that has not been taken is merged. The channel name
(`channel`, default `"vio_feedback"`) must match on both ends and be unique
per graph in a process.

```ron
(id: "wheels", type: "cu_visloc::tasks::NoWheelOdometry"),
(id: "feedback_in", type: "cu_visloc::feedback::VioFeedbackLoopSource",
 config: {"channel": "map_feedback"}),
(id: "vio", type: "cu_visloc::tasks::BasaltVioFusionTask",
 config: {"calibration": "...", "config": "...", "map_prior": true}),
(id: "localize", type: "cu_visloc::tasks::MapLocalizeFusionTask",
 config: {"map": "/path/to/saved_map"}),
(id: "feedback_out", type: "cu_visloc::feedback::VioFeedbackLoopSink",
 config: {"channel": "map_feedback"}),
// ...
// The VIO's inputs, in order: IMU, camera, wheels, feedback.
(src: "euroc", dst: "vio", msg: "cu_visloc::msgs::ImuBatch"),
(src: "euroc", dst: "vio", msg: "cu_visloc::msgs::CameraFrame"),
(src: "wheels", dst: "vio", msg: "cu_visloc::msgs::WheelOdometry"),
(src: "feedback_in", dst: "vio", msg: "cu_visloc::msgs::VioFeedback"),
// The localization's: camera, VIO pose, wheels; outputs: map pose, then
// the feedback.
(src: "euroc", dst: "localize", msg: "cu_visloc::msgs::CameraFrame"),
(src: "vio", dst: "localize", msg: "cu_visloc::msgs::VioPose"),
(src: "wheels", dst: "localize", msg: "cu_visloc::msgs::WheelOdometry"),
(src: "localize", dst: "...", msg: "cu_visloc::msgs::MapPose"),
(src: "localize", dst: "feedback_out", msg: "cu_visloc::msgs::VioFeedback"),
```

Without map feedback, connect `VioFeedbackLoopSource` on a channel nothing
writes, and send `MapLocalizeFusionTask`'s feedback to `"__nc__"`. The
whole graph is `examples/map_localize_feedback.ron`
(`copper_euroc_map_localize --map-prior`).

### `BasaltVioFusionTask`

Every `BasaltVioTask` key, plus (named as `visloc_vio_node`'s parameters):

| key | default | meaning |
|---|---|---|
| `wheel_velocity` | `false` | the wheel twist as a body-velocity factor on every frame (a wheel reading within 100 ms of it) |
| `wheel_velocity_stddev` | `0.02` | its 1-sigma (m/s), plus 2% of the speed |
| `wheel_bridge` | `false` | through lost tracking, carry the outputs on with the wheel odometry |
| `imu_from_wheel_translation`, `imu_from_wheel_rotation_xyzw` | identity | `T_imu_wheel` (arrays: set them in RON) |
| `lost_min_observations` | `0` (off) | lost tracking: fewer tracked observations per frame for `lost_after_s` resets the estimator and holds the outputs until tracking holds for `recover_after_s` |
| `lost_after_s`, `recover_after_s` | `0.5`, `1.0` | |
| `lost_max_speed` | `0` (off) | lost tracking: an estimated speed above this (m/s) |
| `map_prior` | `false` | map localization's fixes as pose priors on the VIO frames at their stamps |
| `map_prior_stddev_m`, `map_prior_stddev_deg` | `0.03`, `1` | their 1-sigma |
| `map_prior_tilt_stddev_deg` | `1` (`0` for a monocular VIO without `wheel_velocity`) | roll/pitch 1-sigma (0: none) |
| `map_recover` | `false` | reset the estimator when map localization asks |
| `static_hold` | `false` | from a static start, a zero velocity on every frame until the IMU first shows motion |

`VioPose::reset_count` counts the resets of the output frame: a reset
bridged on the wheels keeps the frame (the poses carry on from the wheels,
then from the restarted VIO aligned to them) and does not count; a reset
without the bridge, or a recovery, does. Bridged poses have
`VioPose::on_wheels` set. While tracking is lost and not bridged, nothing
is output.

### `MapLocalizeFusionTask`

Every `MapLocalizeTask` key, plus (named as `visloc_map_localize_node`'s
parameters):

| key | default | meaning |
|---|---|---|
| `recover_after` | `0` (off) | after this many full fixes in a row are rejected, ask the VIO to reset |
| `weak_reset_after`, `settle_gate_per_m` | the core's | correction tunables |
| `wheel_fusion` | `false` | fuse the wheel odometry with the VIO and the fixes in a sliding-window pose graph (the node's `fusion`) |
| `imu_from_wheel_translation`, `imu_from_wheel_rotation_xyzw` | identity | `T_imu_wheel` |
| `fusion_source_check_s`, `fusion_seed_s`, `fusion_max_speed_m_s`, `fusion_adaptive_noise_s`, `fusion_drop_vio_after_gap_s`, `fusion_drop_vio_max_s` | the core's (off) | fusion tunables (`visloc_map_localize::FusionOptions`) |

`VioFeedback` has no payload in cycles where nothing changed.

### `WheelCalibrationTask`

`visloc_wheel_calibration_node` as a Copper task (the shared calibrator is
`visloc_map_localize::wheel_odom`). Wheel odometry reports the point the
robot turns about, in a level frame, at the wheels' scale; the body
(`base_link`) may sit centimetres from that point and a degree or two off
level, and the map may be a few percent off the wheels' scale. The task fits
the offset from the VIO (once the wheels have turned and travelled enough)
and the lean and the scale from map localization's localizations, and outputs
each wheel pose as the body's: levelled, at the map's scale, continuous
wherever a new estimate takes over. Until then it passes the wheels through.
With an IMU, the wheels' heading comes from the gyro (wheels slip in turns).
See the [ROS 2 README](../../ros2/visloc-ros2/README.md#visloc_wheel_calibration_node)
for the method and its results on OpenLORIS-Scene.

Inputs, in order: the raw `WheelOdometry`, `ImuBatch` (any IMU on the robot,
on the wheels' clock), `VioPose` (poses bridged on the wheels are left out)
and `VioFeedback` from the loop source (its `map_fixes`). The output goes to
`MapLocalizeFusionTask`'s wheel input; the VIO's `wheel_velocity` keeps the
raw wheels. Connected this way the graph stays acyclic:

```ron
(src: "wheels", dst: "calibrate", msg: "cu_visloc::msgs::WheelOdometry"),
(src: "imu", dst: "calibrate", msg: "cu_visloc::msgs::ImuBatch"),
(src: "vio", dst: "calibrate", msg: "cu_visloc::msgs::VioPose"),
(src: "feedback_in", dst: "calibrate", msg: "cu_visloc::msgs::VioFeedback"),
(src: "calibrate", dst: "localize", msg: "cu_visloc::msgs::WheelOdometry"),
```

| key | default | meaning |
|---|---|---|
| `calibration_file` | unset | JSON calibration (the node's format): applied from the start if it exists, written at each new estimate |
| `min_turn_deg`, `min_travel_m`, `min_pairs` | `180`, `1.0`, `200` | the VIO's offset once the wheels have turned and travelled this much over this many pairs; the map's scale once its localizations span `min_travel_m` |
| `min_fixes` | `20` | map localizations for the lean (and the scale) |
| `refine_s` | `5` | refit this often (s); `0` keeps the first estimate, or the saved one |
| `window_s` | `120` | fit over this many seconds of pairs; `0` keeps them all |
| `segment_s`, `fix_segment_s` | `5`, `30` | each stretch of this many seconds of VIO pairs, or of localizations, gets its own heading |
| `level`, `gyro_heading`, `apply_scale`, `publish_uncalibrated` | `true` | as the node's parameters |
| `imu_from_wheel_translation`, `imu_from_wheel_rotation_xyzw` | identity | `T_imu_wheel`, the body in the IMU (VIO) frame, as in the fusion tasks |

The VIO's world frame is assumed not to reset; with the wheel bridge,
`BasaltVioFusionTask`'s output frame does not.

## Log replay

The graphs here (examples and tests) set `logging: (enable_task_logging:
false)`: a copperlist holds a frame's stereo pair (about 1.5 MB), and a
EuRoC sequence would log gigabytes. `--log` then holds only Copper's text
log. To record a graph for replay, turn task logging on and make the log
sections large enough for a copperlist:

```ron
logging: (enable_task_logging: true, section_size_mib: 16),
```

The same change can be made at run time on the `CuConfig` (`logging`),
as `tests/replay.rs` does. Keyframe logging is compiled in only when both
flags are on when the graph is built, so a graph compiled with task logging
off has to set `enable_keyframe_logging: false` when it turns task logging
on at run time. Keyframes would hold nothing anyway: Basalt's state is not
serialized, so a replay re-runs the estimator from the start of the log.

A replay reproduces the recording only with every task inline (the
default): `threaded: true` makes the outputs depend on thread timing. The
feedback loop is no exception: `VioFeedbackLoopSource` is a source, so a
replay takes the feedback from the log.

Every task is `Send + Sync` (checked at compile time), as cu29's `reflect`
feature (used by Copper's monitors and debugger, and by `cu29-export`)
requires.

### Sensor timing in the phone graph

The application loads the dataset once. Two source tasks share the same
immutable recording and advance one exposure per Copper iteration. The
camera stamps the exposure on the message (`Tov::Time`). The IMU stamps
the batch interval and keeps the individual sample times for integration.
Both use nanoseconds from the same dataset clock. Wall-clock pacing affects
only when the application runs an iteration.

The estimator receives the calibrated rig as a resource. It consumes IMU
samples even on iterations without an image. A camera message must arrive
in increasing exposure order with IMU coverage through that exposure.
Replay includes the first sample at or after exposure. Live sources need
clock synchronization and a bounded aligner if images can arrive earlier.
The pose carries the exposure time so the viewer can use sensor time even
when processing takes longer than a frame period.

### Replace the camera

Compare [sim.ron](sim.ron) with [tests/phone.ron](tests/phone.ron).
The test replaces the decoder with a synthetic padded camera, skips one
exposure and checks pose times. Run it without FFmpeg or a device using
`cargo test --locked -r --features demo --bin cu-visloc`.

1. Supply a Copper source with output `CuImage<Vec<u8>>` (the local
   `CameraImage` alias). Set the negotiated width, height, byte stride,
   FourCC, sequence number and exposure time. Clear the output on idle cycles.
2. Bind the rig calibration for that resolution to both Luma and PhoneVio.
   Luma accepts packed or padded GRAY, GREY, Y800 and even-width YUYV.
   A compressed stream needs a decoder before Luma.
3. For a live application, replace the replay loop and recorded IMU with
   live scheduling and synchronized samples. The demo still uses the ADVIO
   schedule. Changing a camera node alone cannot synchronize two clocks.

FFmpeg writes directly into a pool buffer. Packed mono travels by handle
through Luma to both consumers. Padded and YUYV inputs require one pass
into a second pool. Each pool has two slots for this inline graph with
task logging disabled. Holding both slots reports exhaustion. Release a
handle to make its slot available again. Revisit capacity before adding
asynchronous consumers. Rerun takes an owned copy so it can outlive the
camera buffer. The separate stereo examples still use `CameraFrame`.
