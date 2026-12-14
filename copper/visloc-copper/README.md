# visloc-copper

[Copper](https://github.com/copper-project/copper-rs) (`cu29`) tasks for
visloc-rs: the repository's Basalt stereo-inertial VIO port
(`pipelines/basalt`) as a Copper task, plus a EuRoC playback source and a TUM
trajectory sink for running it on recorded data.

| task | Copper kind | inputs → outputs |
|---|---|---|
| `visloc_copper::tasks::BasaltVioTask` | `CuTask` | `ImuBatch`, `CameraFrame` → `VioPose` |
| `visloc_copper::tasks::EurocSource` | `CuSrcTask` | → `ImuBatch`, `CameraFrame` |
| `visloc_copper::tasks::TumTrajectorySink` | `CuSinkTask` | `VioPose` → TUM file |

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

## Run on EuRoC

```sh
cargo run --release --example copper_euroc_vio -- \
    --dataset /data/euroc/MH_01_easy --output mh01_copper.txt
```

The graph is `examples/copperconfig.ron`; the example fills in its paths
from the command line (`--calibration`, `--config` default to the
repository's `configs/basalt/variants/official_euroc_ds/` pair). Other
options: `--max-frames <n>`, `--threaded`, `--rate <hz>`,
`--log <file.copper>` (the Copper log).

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
- **Output.** The newest estimate finished in the cycle (no payload when
  none): body (IMU) pose in Basalt's gravity-aligned world frame, velocity,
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

## Not covered yet

Map-based localization, the online mapper and external factors (wheel
odometry, map fixes) are available as ROS 2 nodes
([ros2/visloc-ros2](../../ros2/visloc-ros2/README.md)) but not yet as Copper
tasks.
