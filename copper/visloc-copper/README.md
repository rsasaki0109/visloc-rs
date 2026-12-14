# visloc-copper

[Copper](https://github.com/copper-project/copper-rs) (`cu29`) tasks for
visloc-rs: the repository's Basalt stereo-inertial VIO port
(`pipelines/basalt`), the VIO with Basalt's online mapper (loop closure and
global BA, the ROS 2 node's `mapper:=true`), and map localization correcting
the VIO into a saved map (the ROS 2 node's core, `pipelines/map-localize`)
as Copper tasks, plus a
EuRoC playback source and TUM trajectory sinks for running them on recorded
data.

| task | Copper kind | inputs → outputs |
|---|---|---|
| `visloc_copper::tasks::BasaltVioTask` | `CuTask` | `ImuBatch`, `CameraFrame` → `VioPose` |
| `visloc_copper::tasks::BasaltVioMapperTask` | `CuTask` | `ImuBatch`, `CameraFrame` → `VioPose`, `MapPose` |
| `visloc_copper::tasks::MapLocalizeTask` | `CuTask` | `CameraFrame`, `VioPose` → `MapPose` |
| `visloc_copper::tasks::EurocSource` | `CuSrcTask` | → `ImuBatch`, `CameraFrame` |
| `visloc_copper::tasks::TumTrajectorySink` | `CuSinkTask` | `VioPose` → TUM file |
| `visloc_copper::tasks::TumMapPoseSink` | `CuSinkTask` | `MapPose` → TUM file |

The message types (`visloc_copper::msgs`) are plain data: a camera or IMU
driver task can produce them without depending on visloc.

This crate is **not** a member of the root Cargo workspace (listed in the
root `[workspace] exclude`; it declares its own `[workspace]`) and has its
own `Cargo.lock`. Copper 1.4 needs Rust 1.98, newer than the repository-wide
1.94 pin, so the crate pins its own toolchain (`rust-toolchain.toml`).

## Build and test

```sh
cd copper/visloc-copper
cargo build --release
cargo test
```

The tests run real Copper graphs (`#[copper_runtime]`):

- `tests/copper_graph.rs`: a synthetic static stereo rig → `BasaltVioTask` →
  a collecting sink. Every frame is estimated in the cycle it arrives, stays
  near the origin and is gravity-aligned. The threaded estimator gives the
  same poses as the inline one.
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

## Run on EuRoC

```sh
cargo run --release --example copper_euroc_vio -- \
    --dataset /data/euroc/MH_01_easy --output mh01_copper.txt
```

The graph is `examples/copperconfig.ron`; the example fills in its paths
from the command line (`--calibration`, `--config` default to the
repository's `configs/basalt/variants/official_euroc_ds/` pair). Other
options: `--max-frames <n>`, `--threaded`, `--rate <hz>`,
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
cd copper/visloc-copper
cargo run --release --example copper_euroc_map_localize -- \
    --dataset $D/MH_02_easy --map ../../runs/mh01_map --output mh02_map.txt
```

Options: `--vio-output`, `--localize-every <n>` (5),
`--initial-localize-every <n>` (1), `--projection-radius-px <px>` (20),
`--threaded`, `--rate <hz>`, `--no-urgent-keyframes`, `--max-frames`,
`--log`.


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

The inline run is not bit-identical to the demo (which has its own
localization loop) but matches it to 0.3 mm RMSE. In the threaded run on a
4-core VM, the VIO could not always keep up with 20 Hz while the playback's
PNG decoding and the localization shared the CPU, and dropped 120 frames
(gaps of at most 0.2 s) as designed.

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
            type: "visloc_copper::tasks::BasaltVioTask",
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
        (src: "imu", dst: "vio", msg: "visloc_copper::msgs::ImuBatch"),
        (src: "camera", dst: "vio", msg: "visloc_copper::msgs::CameraFrame"),
        (src: "vio", dst: "...", msg: "visloc_copper::msgs::VioPose"),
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
| `max_queued_frames` | `4` | frames waiting for IMU before the oldest is dropped |
| `imu_capacity` | `4000` | IMU samples buffered before the oldest is dropped |
| `threaded` | `false` | run the estimator on its own thread |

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
  estimates, so they arrive a cycle or more later, and when the estimator
  falls behind the oldest queued frames are dropped.
- **Copper keyframes.** Basalt's state is not serialized (`Freezable` is
  empty), so a Copper replay re-runs the estimator from the start of the log
  rather than resuming from a keyframe.

## Using the map localization task

Connect the camera first, then the VIO pose:

```ron
(id: "localize", type: "visloc_copper::tasks::MapLocalizeTask",
 config: {"map": "/path/to/saved_map", "threaded": true}),
// ...
(src: "camera", dst: "localize", msg: "visloc_copper::msgs::CameraFrame"),
(src: "vio", dst: "localize", msg: "visloc_copper::msgs::VioPose"),
(src: "localize", dst: "...", msg: "visloc_copper::msgs::MapPose"),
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

## Using the VIO + online mapper task

Same inputs (IMU first, then the camera) and configuration keys as
`BasaltVioTask`, plus the mapper's; two outputs, the odometry pose first:

```ron
(id: "slam", type: "visloc_copper::tasks::BasaltVioMapperTask",
 config: {
     "calibration": "/path/to/basalt_calib.json",
     "config": "/path/to/basalt_config.json",
     "mapper_trajectory_out": "/path/to/slam.txt",
 }),
// ...
(src: "slam", dst: "...", msg: "visloc_copper::msgs::VioPose"),
(src: "slam", dst: "...", msg: "visloc_copper::msgs::MapPose"),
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

## Not covered yet

A second odometry fused with the VIO (wheels), the
VIO's external factors (map fixes and wheel velocity fed back into the
estimator) and the recovery request are available in the ROS 2 nodes
([ros2/visloc-ros2](../../ros2/visloc-ros2/README.md)) but not yet as Copper
tasks.
