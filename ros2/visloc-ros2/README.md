# visloc-ros2

ROS 2 nodes for visloc-rs, written against the pure-Rust ROS 2 client
[`ros2-client`](https://crates.io/crates/ros2-client) (built on
[RustDDS](https://crates.io/crates/rustdds)). They talk DDS/RTPS directly:
**no ROS 2 installation, `colcon` workspace or `rclcpp`/`rclrs` toolchain is
needed to build or run them**, and they still join an ordinary ROS 2 graph.

| binary | what it does |
|---|---|
| `visloc_vio_node` | Stereo-inertial VIO: the repository's faithful Basalt port (`pipelines/basalt`) fed from two `sensor_msgs/Image` streams and `sensor_msgs/Imu`. Publishes odometry, pose, path and TF; opt-in (`mapper:=true`), also the online mapper's loop-closed poses and `map -> odom`. |
| `visloc_localize_node` | Map-based localization: loads a COLMAP model plus a landmark descriptor store at start, extracts SIFT on each incoming image, matches against the map and solves PnP-RANSAC. Publishes the camera pose, inlier count and diagnostics. |
| `visloc_map_localize_node` | Robot-style map localization: loads a map saved by the stereo-inertial SLAM (`basalt_euroc_online_slam_demo --save-map`), localizes camera images against it and corrects the VIO odometry into the map frame. Publishes `/tf` `map -> odom` (REP-105), the body pose in the map and diagnostics. |
| `visloc_wheel_calibration_node` | A robot's wheel odometry calibrated while driving, against `visloc_vio_node` and `visloc_map_localize_node`'s localizations: where the wheel odometry is measured relative to `base_link`, the lean of `base_link`, and the map's scale. Publishes the wheel odometry as `base_link`'s pose and `odom -> base_link`, for `visloc_map_localize_node`. |
| `visloc_people_node` | The people around the robot, from its camera, placed in the map while it localizes: YOLOX and ByteTrack on camera 0, each tracked person's foot on the floor with `visloc_map_localize_node`'s `map_pose`. Publishes `people` (`sensor_msgs/PointCloud2`: x, y, z, track ID). Built with `--features people` (ONNX Runtime). |
| `visloc_nav_sim_node` | A simulated camera robot (`visloc_navigation::sim`) localized by visloc in its map, for driving with Nav2 without a robot: takes `cmd_vel`, publishes wheel odometry, a depth scan and `map -> odom` (in place of AMCL). See [docs/navigation.md](../../docs/navigation.md). |
| `visloc_stop_gate_node` | Stops the robot while the VIO's pose is not to be trusted: sits between the navigation stack's `cmd_vel` and the base, stops on `visloc_vio_node`'s `vio_uncertainty`, slows on `vio_degeneracy`, and drives on once the view is back. See [below](#visloc_stop_gate_node). |

This crate is **not** a member of the root Cargo workspace (it is listed in
the root `[workspace] exclude` and declares its own `[workspace]`), has its
own `Cargo.lock`, and depends on the workspace crates by path. The root
workspace's builds, `cargo deny`, MSRV and packaging checks never see its
dependency tree.

## Build

```sh
cd ros2/visloc-ros2
cargo build --release            # both node binaries
cargo test                       # unit + core + over-the-wire DDS tests
```

Rust 1.88 or newer (the `ros2-client` floor; the repository pins 1.94 via
`rust-toolchain.toml`). The `dev` profile optimizes dependencies
(`opt-level = 2`) because the Basalt estimator and SIFT are impractically
slow unoptimized; use `--release` for real data.

## `visloc_vio_node`

```sh
visloc_vio_node \
  --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --remap left/image_raw=/cam0/image_raw \
  --remap right/image_raw=/cam1/image_raw \
  --remap imu=/imu0
```

The calibration and config are the same Basalt JSON files
`examples/basalt_euroc_online_slam_demo.rs` uses, parsed by the same
`BasaltCalibration` / `BasaltConfig` code, and the estimator is built the
same way (`BasaltVioEstimatorAdapter::from_config`, with the demo's
urgent-keyframe defaults unless the config sets them). By default the node
runs the lean VIO path (`process_without_marg_data_no_trace`) and publishes
odometry only. With `mapper:=true` it also runs the demo's online mapper
(loop closure and global BA) and publishes loop-closed poses in a `map`
frame; see [the online mapper](#online-mapper-mappertrue) below.

| topic | type | dir | notes |
|---|---|---|---|
| `left/image_raw` | `sensor_msgs/Image` | in | cam0 of the calibration (reference camera) |
| `right/image_raw` | `sensor_msgs/Image` | in | cam1 |
| `imu` | `sensor_msgs/Imu` | in | `angular_velocity` (rad/s) and `linear_acceleration` (m/s²) in the IMU frame of the calibration; orientation ignored |
| `/tf_static` | `tf2_msgs/TFMessage` | in | only with `base_frame`: where the base sits relative to `body_frame` |
| `odom` | `nav_msgs/Odometry` | out | pose of the IMU (body), or of `base_frame`, in a gravity-aligned, z-up `odom` frame; twist in that frame |
| `pose` | `geometry_msgs/PoseStamped` | out | same pose |
| `path` | `nav_msgs/Path` | out | last `path_max_length` poses |
| `/tf` | `tf2_msgs/TFMessage` | out | `odom_frame -> body_frame`, or `odom_frame -> base_frame`; with `mapper`, also `map_frame -> odom_frame` |
| `map_pose` | `geometry_msgs/PoseStamped` | out | only with `mapper`: the same pose in `map_frame`, loop-closure corrected |
| `map_path` | `nav_msgs/Path` | out | only with `mapper` and `publish_path`: last `path_max_length` `map_pose`s |
| `odom_reset` | `std_msgs/Int32` | out | number of estimator resets so far (0 at start), transient-local; each reset starts a new `odom` frame, and `visloc_map_localize_node` relocalizes on it |
| `odom_fix` | `geometry_msgs/PoseWithCovarianceStamped` | in | only with `map_prior`: `visloc_map_localize_node`'s used fixes, as poses in `odom` ([map fixes and wheel speed in the VIO](#map-fixes-and-wheel-speed-inside-the-vio)) |

Output stamps are the left image's header stamps.

Parameters (`--name value`, `--name=value` or `--ros-args -p name:=value`):

| parameter | default | |
|---|---|---|
| `calibration` | required | Basalt calibration JSON |
| `config` | required | Basalt VIO config JSON |
| `odom_frame` / `body_frame` | `odom` / `imu_link` | output frame ids; `body_frame` is the IMU's frame |
| `base_frame` | none | publish this frame's pose instead of the IMU's, e.g. `base_link` (REP-105 `odom -> base_link`), placed by the `/tf_static` transform between `body_frame` and it; nothing is published until that transform arrives |
| `publish_tf`, `publish_path` | `true` | |
| `path_max_length` | `2000` | |
| `stereo_sync_tolerance_ms` | `2.0` | max left/right stamp difference |
| `profile` | `default` | `mono_no_wheels`: a monocular VIO without wheels, localized against a map: `mono`, `map_prior`, `static_hold` and `map_recover` on. Pair it with `visloc_map_localize_node -p profile:=mono_no_wheels` ([below](#monocular-without-wheels-on-a-map-profilemono_no_wheels)). Parameters given explicitly still win; the node logs the values it uses |
| `mono` | `false` | monocular-inertial VIO: subscribe `left/image_raw` only, each image is a frame ([below](#monocular-monotrue)) |
| `mono_camera` | `0` | with `mono`, which camera of the calibration `left/image_raw` carries (`0` or `1`) |
| `frame_queue` | `1` | paired frames waiting for the frontend (drop-oldest) |
| `imu_gap_reset_s` | `0` (off) | reset the estimator, instead of integrating, when a frame's IMU interval holds a step between IMU samples longer than this (s): an outage with no frame inside it (the cameras lost too, or longer than `imu_wait_queue`). The reset is announced on `odom_reset` or bridged by the wheel odometry. Set it above the camera period. On MH_03 / MH_04 with the cameras and IMU out for 0.5 s, it replaces silent jumps of up to 0.3 m with announced restarts; the accuracy between outages stays the same ([docs/localization_integrity.md](../../docs/localization_integrity.md#when-the-cameras-drop-out-too-a-reset-2026-12-12)) |
| `imu_wait_queue` | `0` (off) | frames kept while they wait for IMU data to reach their stamps (an IMU dropout), and until that backlog has been estimated, instead of dropping the oldest. A frame dropped inside a dropout leaves one IMU interval across it, held on a single sample: on MH_03, three 0.5 s dropouts cost 0.249 m ATE with drop-oldest and nothing with `40` (0.068 m, healthy 0.072). Outputs lag by the dropout while the backlog is estimated ([docs/localization_integrity.md](../../docs/localization_integrity.md#why-an-imu-dropout-hurt-and-the-fix-2026-12-12)) |
| `frontend_threads` | `2` | worker threads of the KLT frontend (`0`: share the estimator's pool) |
| `imu_buffer` | `4000` | buffered IMU samples (drop-oldest) |
| `image_qos_depth`, `imu_qos_depth` | `5`, `400` | subscription history depth |
| `urgent_keyframes` | `true` | the demo's urgent-keyframe defaults |
| `imu_seed_klt` | `false` | `config.optical_flow_imu_seed_rotation` |
| `max_iterations` | `3`; `0` with `mono` | LM iterations per frame, overriding `config.vio_max_iterations` (`0` keeps the config's); see the replay results below |
| `mapper` | `false` | run the online mapper and publish `map_frame -> odom_frame`, `map_pose`, `map_path` |
| `map_frame` | `map` | with `mapper` |
| `mapper_queue` | `64` | mapper packets waiting for the mapper; when full, new packets are dropped (counted as `mapper_dropped`) |
| `mapper_optimize_every_k` | `100` | new keyframes between background global BA passes (the demo's `--optimize-every-k`) |
| `mapper_trajectory_out` | none | on SIGINT/SIGTERM, write the loop-closed trajectory of every frame here (TUM) |
| `lost_min_observations` | `0` (off) | fewer tracked observations than this in a frame is weak tracking ([lost tracking](#lost-tracking)) |
| `lost_after_s` | `0.5` | weak tracking for this long is lost tracking |
| `recover_after_s` | `1.0` | after a reset, tracking must hold this long before anything is published again |
| `lost_max_speed` | `0` (off) | an estimated speed above this (m/s) is lost tracking at once |
| `wheel_odom_topic` | empty | a wheel odometry (`nav_msgs/Odometry`): carries the outputs through lost tracking ([on a ground robot](#on-a-ground-robot)), and with `wheel_velocity` feeds the estimator |
| `wheel_velocity` | `false` | feed `wheel_odom_topic`'s twist into the estimator as a body velocity on every frame; its `child_frame_id` is placed relative to `body_frame` by `/tf_static` |
| `wheel_velocity_stddev` | `0.02` m/s | 1-sigma of that velocity, plus 2% of the speed |
| `map_prior` | `false` | feed each fix `visloc_map_localize_node` used (`odom_fix`) into the estimator as a pose prior on its frame |
| `map_prior_stddev_m`, `map_prior_stddev_deg` | `0.03`, `1.0` | 1-sigma position and yaw of such a prior |
| `map_prior_tilt_stddev_deg` | `1.0`; `0` with `mono` and no `wheel_velocity` | 1-sigma roll/pitch of such a prior (`0`: none); a monocular VIO without wheel velocity can run away under a roll/pitch prior that is a degree off its gravity |
| `static_hold` | `false` | from a static start, a zero velocity on every frame until the IMU first shows motion (`visloc_basalt::vio::StaticHold`); with `map_prior` and `mono`, stops the run-away the map prior can start while the robot stands still (OpenLORIS-Scene office1-7: 14 m to 2.88 cm, [docs/odometry_fusion.md](../../docs/odometry_fusion.md#a-static-start-held-still)) |
| `map_recover` | `false` | reset the estimator when `visloc_map_localize_node` asks on `vio_recover` (its `recover_after`): full fixes rejected in a row show the VIO left the map. With `map_prior` and `static_hold`, no OpenLORIS-Scene office replay diverges ([docs/odometry_fusion.md](../../docs/odometry_fusion.md#recovery-a-vio-the-map-shows-to-be-wrong)) |
| `vio_health` | `false` | watch the VIO's own health on `/diagnostics` (`visloc_localization::VioHealthMonitor`): rolling medians of the rotation correction the window optimization applies to the IMU prediction (a camera-IMU clock offset raises it) and of the accelerometer bias norm (a wrong camera-IMU rotation raises it). WARN with the likely cause while a median is above its bound, and a log line when a check starts or stops flagging; the estimator is not reset, which would not fix a calibration. Needs a bound below, set from healthy runs of the platform ([docs/localization_integrity.md](../../docs/localization_integrity.md#the-vios-own-health-next-to-the-nis-2026-12-12)) |
| `vio_degeneracy` | `false` | watch how well each frame's view of the window's landmarks determines its pose, on `/diagnostics` (`visloc_ros2::vio_degeneracy`, Zhang & Singh on the bearings, IMU and landmark error left out): WARN while the `vio_degeneracy_window_s` (`1`) median of the position's largest 1-sigma is above `vio_degeneracy_max_position_stddev_m` (m, required; a frame with too few observations counts as above), with the IMU axis it is weakest along, and a log line when it starts or stops. It says the images have gone weak, not that the pose has drifted: the IMU bridges a moderate loss. Nothing is reset. On Newer College's handheld Alphasense, `0.025` (twice the healthy maximum) flagged a view cut to 12% of each image 0.5 s in, 6 s before the drift showed ([docs/localization_integrity.md](../../docs/localization_integrity.md#degeneracy-of-the-vio-itself-newer-college-2026-12-20)) |
| `vio_uncertainty` | `false` | the later, firmer companion of `vio_degeneracy` on `/diagnostics` (`visloc_ros2::vio_uncertainty`): ERROR while the largest 1-sigma of the velocity in the estimator's own covariance (prior, IMU and landmarks) is above `vio_uncertainty_max_velocity_stddev_m_s` (m/s, required), and a log line when it starts or stops; only WARN in the first `vio_uncertainty_warmup_s` (`2`) after a start or reset. Nothing is reset or stopped by the node: a robot that should stop has to act on it. The bound is a detection threshold, not an error in m/s; with `tumvi_512_config.json`, `0.03` caught three losses of view 1 to 2 s in, on Newer College and TUM-VI, with no false alarm ([docs/localization_integrity.md](../../docs/localization_integrity.md#the-vios-own-covariance-2026-12-30)). `wheel_velocity` pins the velocity too, so set the bound again with it |
| `sensor_watchdog` | `false` | watch the camera and IMU inputs on `/diagnostics` (`visloc_ros2::sensor_watchdog`): gaps (a stamp interval above `sensor_watchdog_max_gap_periods` median periods), stamps that jump ahead of the arrivals or run backwards (WARN for `sensor_watchdog_hold_s`), silent streams and camera stamps off the IMU's clock (ERROR until they clear). Each event is logged once. Nothing is reset ([docs/localization_integrity.md](../../docs/localization_integrity.md#the-sensors-themselves-a-watchdog-2026-12-12)) |
| `sensor_watchdog_max_gap_periods`, `sensor_watchdog_max_jump_s`, `sensor_watchdog_timeout_s`, `sensor_watchdog_max_skew_s`, `sensor_watchdog_hold_s` | `2.5`, `1`, `1`, `0.5`, `5` | its bounds: a gap in the stream's median periods; a jump, the stamp's advance beyond the arrivals' (s); silence (s, arrival time); the largest camera-to-IMU stamp difference (s); how long WARN is held (s) |
| `vio_health_window_s`, `vio_health_warmup_s` | `30`, `30` | the slow check's window and its warm-up after a start or reset (s). For long runs use `120`, `120` with bounds from a long healthy run: a 30 s median cannot tell a healthy bias episode from a 1° extrinsic ([TUM-VI magistrale](../../docs/localization_integrity.md#the-vio-health-checks-on-long-runs-tum-vi-magistrale-2026-12-12); there `0.0213`, `0.106`) |
| `vio_health_max_rotation_correction_deg`, `vio_health_max_accel_bias` | `0`, `0` (off) | the slow check's bounds on the medians (deg, m/s²). EuRoC (from healthy MH_02 / MH_03): `0.0225`, `0.0611`. Outdoors, leave both accelerometer-bias bounds at `0`: on TUM-VI's outdoor walks the healthy bias estimate rose to 0.24–1.2 m/s², as high as with a 1° extrinsic, while the rotation-correction bounds from indoors held ([docs/localization_integrity.md](../../docs/localization_integrity.md#the-vio-health-checks-outdoors-tum-vi-outdoors-2026-12-13)) |
| `vio_health_fast_window_s`, `vio_health_fast_warmup_s`, `vio_health_fast_max_rotation_correction_deg`, `vio_health_fast_max_accel_bias` | `5`, `10`, `0`, `0` | a second, fast check for gross faults, on when one of its bounds is set. EuRoC: `0.0594`, `0.1425` |
| `domain_id` | `$ROS_DOMAIN_ID` or 0 | |
| `node_name` | `visloc_vio` | also `-r __node:=...`, `-r __ns:=...` |

Data flow and threading: one receive thread per subscription decodes images
(mono8 / mono16 / rgb8 / bgr8 / rgba8 / bgra8; colour is converted with
BT.601 luma; 8-bit is widened `u16 = u8 << 8` exactly like the EuRoC
reader) and hands them to a stereo synchronizer (closest stamp within the
tolerance). Paired frames go into a bounded drop-oldest queue. A frame is
released only once IMU data reaches its stamp, with the half-open IMU
interval `(previous frame, this frame]`, which is the `EurocSensorFrame`
contract. As in upstream Basalt, KLT tracking and the estimator run on two
threads: the frontend thread tracks frame N+1 (on its own pool of
`frontend_threads` workers) while the estimator thread solves frame N and
publishes. The frontend hands each tracked frame over directly, so it is at
most one frame ahead. If the estimator falls behind, the queued frames are
dropped, oldest first, before tracking. The newest frame is processed next
and latency stays bounded. The IMU interval of the next processed frame
still starts at the last processed frame, so preintegration stays
contiguous. The two-thread split gives the same estimates as running both
stages in turn (`tests/core_pipeline.rs` checks this). The `imu_seed_klt`
seed is the exception: it uses the latest gyro bias the estimator has
published, not the previous frame's. `cam_time_offset_ns` from the
calibration is added to camera stamps. On an estimator error the node logs
it, rebuilds both stages and re-initializes from IMU. Every 10 s it logs
the dropped-frame counts, the frontend/estimator time per frame, and the
min/avg tracked observations per frame.

### Lost tracking

When the cameras see nothing (a covered lens, a blank wall up close, the
lights off), the VIO integrates the IMU alone and its pose runs away, while
a robot driving on it goes on as if nothing happened. With
`lost_min_observations` (and/or `lost_max_speed`) the node watches every
estimate: fewer tracked observations than that for `lost_after_s`, or a
speed above `lost_max_speed`, counts as lost tracking. The node then resets
the estimator, as on an estimator error, and publishes nothing (no
`odom`, `pose`, TF) until tracking has held for `recover_after_s`. A
navigation stack loses the robot's pose and stops it instead of driving
blind. Each reset, from the monitor or an estimator error, bumps
`odom_reset`; `visloc_map_localize_node` then drops its `map -> odom` and
localizes every image until it has a new one. A dip shorter than
`lost_after_s` is still published. Off by default. In Gazebo, a 5 s camera
blackout with `lost_min_observations 20 lost_max_speed 1.0` stopped the
robot within 7 cm, where without it the robot drove 1.5 m blind with up to
43 cm of error ([docs/navigation.md](../../docs/navigation.md)). Leave a
margin: under extra CPU load the VIO dropped frames, tracked 19
observations for 0.5 s in normal driving and the monitor fired. With 10, no
false alarm in the runs there. A robot stopped in front of a bare wall may
not relocalize where it stands; something must turn it (the Gazebo goal
runner's `--spin-after`).

### Monocular (`mono:=true`)

The node runs monocular-inertial VIO, as `basalt_euroc_vio_demo --mono`
does (docs/mono_inertial_vio.md):

- The calibration is cut to the one camera `mono_camera` names
  (`BasaltCalibration::select_camera`), so a stereo calibration file works
  unchanged.
- Only `left/image_raw` is subscribed; remap it to that camera's topic.
- There is no stereo pairing: each image is a frame once IMU data reaches
  its stamp.
- With `mapper:=true` the online mapper runs on the one-camera rig. It
  builds landmarks from temporal keyframe matches.

```sh
visloc_vio_node \
  --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  --config my_config_with_vio_init_accel_average_s.json \
  -p mono:=true -p mapper:=true \
  --remap left/image_raw=/cam0/image_raw --remap imu=/imu0
```

Metric scale comes from the IMU, so the platform must accelerate. A
recording that starts at rest benefits from the averaged initial tilt
(`config.vio_init_accel_average_s`).

### Monocular without wheels on a map (`profile:=mono_no_wheels`)

One camera and an IMU, no wheel odometry, against a saved map. Each
setting of the profile fixes one failure measured on OpenLORIS-Scene
([docs/odometry_fusion.md](../../docs/odometry_fusion.md#monocular-vio)):
the map prior corrects the VIO's drift, the static hold keeps a robot that
stands still from running away, the recovery resets a VIO the map shows
to be wrong, the weak reset uses agreeing weak fixes once the VIO drifted
beyond every gate, and the settle gate lets the first fixes after that
correct a VIO whose scale drifted. The VIO config must start levelled by
the averaged IMU (`config.vio_init_accel_average_s`, as in
`euroc_config_mono_static_start.json`).

```sh
visloc_vio_node --calibration calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config_mono_static_start.json \
  -p profile:=mono_no_wheels \
  --remap left/image_raw=/cam0/image_raw --remap imu=/imu0
visloc_map_localize_node --map runs/map -p profile:=mono_no_wheels \
  --remap image=/cam0/image_raw
```

Replayed over DDS at 0.2x (RMSE in cm for the office pairs, median of the
local error for the corridor; VIO resets asked for in brackets):

| Query → map | `map_prior`, `static_hold`, `map_recover`, `recover_after:=3` | `profile:=mono_no_wheels` (adds `weak_reset_after` and `settle_gate_per_m`) |
|---|---:|---:|
| office1-1 → 1-6 | 15.1 (4) | **10.6** (1) |
| office1-7 → 1-2 | 2.22 (0) | 2.24 (0) |
| office1-6 → 1-1 | 1.85 (0) | 1.98 (0); 1.85 with the profile parameters alone |
| office1-2 → 1-7 | 3.31 (0) | 3.55 (0) |
| office1-3 → 1-1 | 9.17 (1) | 9.28 (1) |
| corridor1-1 → 1-5 (stereo map) | 271 (12) | **6.2** (0) |

The office differences other than office1-1 are within replay-to-replay
variation. Where the robot runs for a long time with no fix at all, the
VIO still drifts metres (corridor 160–180 s); wheels
(`wheel_velocity`) are the fix for that.

### Online mapper (`mapper:=true`)

```sh
visloc_vio_node --ros-args \
  -p calibration:=configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  -p config:=configs/basalt/variants/official_euroc_ds/euroc_config.json \
  -p mapper:=true -p mapper_trajectory_out:=trajectory_map.tum \
  -r left/image_raw:=/cam0/image_raw -r right/image_raw:=/cam1/image_raw -r imu:=/imu0
```

Opt-in; without it the node's outputs and behavior are unchanged. It attaches
`OnlineNfrMapper` the way `examples/basalt_euroc_online_slam_demo.rs` does:
the mapper settings come from the same config file
(`mapper_config` / `offline_mapper_config` / `mapper_global_ba_config`), with
the demo's defaults (`--num-opt-iter 10`, loop matching on,
`--optimize-every-k 100`). The estimator runs the MargData-retaining path
(compact LM variant, `set_lean_marg_data(true)`), which gives the same
trajectory as the lean path (`tests/core_pipeline.rs` checks this) but keeps
the window keyframes' images. Each frame that marginalizes keyframes yields a
mapper packet; already-sent images are stripped (`SentImageFilter`) and the
packet goes through a bounded queue to a mapper thread (below-normal OS
priority), which ingests it: features, stereo and BoW matching, loop
candidates, and every `mapper_optimize_every_k` keyframes (or after a loop) a
global BA on a background thread, merged into the map when it finishes.

The node publishes REP-105's tree `map -> odom -> base` (`base` being
`body_frame` or `base_frame`): `odom -> base` is the VIO as before, and
`map_frame -> odom_frame` is the mapper's correction, sent in the same `/tf`
message, with the same stamp. After every ingested packet the mapper thread
takes the newest keyframe `k` whose pose the global BA has optimized and sets

```text
T_map_odom = T_mapper(k) * T_vio(k)^-1
```

where `T_vio(k)` is the pose the VIO published for that frame (the node keeps
every frame's VIO pose, about 100 bytes per frame, for this and for the
final trajectory). Until the first global BA
merges, `T_map_odom` is the identity. `map_pose` is `T_map_odom` applied to
`pose`; `map_path` collects the `map_pose`s as published, so it is not
corrected retroactively when a later loop closure moves the map.

The VIO thread never waits for the mapper. When `mapper_queue` packets are
already waiting, a new packet is dropped and counted (`mapper_dropped` in the
10 s status line, next to `mapper_sent`, `mapper_ingested`, `keyframes`,
`merges`, `loops` and `correction_kf`). A dropped packet's keyframes and
relative-pose factors never reach the map, which weakens the map there, but
the VIO keeps its rate. The online demo makes the other choice and blocks
its VIO when its 256-packet queue is full. A queued packet holds its new
keyframes' images, about 1.4 MB per EuRoC stereo keyframe, so the default
bound of 64 caps the backlog near 100 MB.

On SIGINT or SIGTERM (Ctrl-C, `ros2 launch` shutdown) the node stops
processing frames, lets the mapper ingest the queued packets, runs its final
global optimization (`OnlineNfrMapper::finalize`, the demo's) and, with
`mapper_trajectory_out`, writes every VIO frame's IMU pose in the map frame as
a TUM file: the keyframe corrections interpolated between keyframes, as the
demo's `trajectory_online.tum` (`visloc_basalt::mapper_correction::
propagate_interpolated`), stamped with the left image stamps. This can take
from seconds to minutes on a long run. A second signal exits at once without
it; `ros2 launch` sends SIGTERM 5 s after SIGINT by default, so raise
`sigterm_timeout` to keep the final optimization there. Without `mapper` the
node installs no signal handler and stops as before.

Limitations:

* The mapper's output is **not deterministic run to run**: its RANSAC uses a
  wall-clock seed and the background BA merges at timing-dependent packets,
  as in the demo. The VIO outputs (`odom`, `pose`, `odom -> base`) stay
  deterministic for a given frame sequence.
* `T_map_odom` changes in steps, when a global BA merges, not smoothly.
* On an estimator reset the VIO's world frame starts over, so the mapper
  starts over too: the old map is discarded, `T_map_odom` returns to the
  identity, and the trajectory file covers the frames since the last reset.
* Stereo and mono (`mono:=true`). Measured through `ros2 bag play` on ROS 2
  Jazzy and without DDS (`examples/euroc_mapper_replay.rs`), both below.
* Do not run it next to `visloc_map_localize_node` with the same `map_frame`:
  both publish `map -> odom` (and both name their output `map_pose`, with
  different types).

#### On EuRoC, through `ros2 bag play`

The node was run on ROS 2 Jazzy (Ubuntu 24.04, `packages.ros.org`, the
default `rmw_fastrtps_cpp`). EuRoC V1_01_easy was converted with
`tools/euroc_to_rosbag2.py` and played at 1.0x with `--delay 3`.
`ros2 bag record` captured `/odom /map_pose /map_path /tf`, and the node was
stopped with SIGINT after playback. The run was 2026-11-18, on 4 cores, with
the online benchmark's calibration and config
(`configs/basalt/variants/official_euroc_ds/`). SE(3) ATE against the ground
truth:

| V1_01, `mapper:=true` | `odom` | live `map_pose` | shutdown trajectory | Same run without DDS |
| --- | ---: | ---: | ---: | ---: |
| stereo | 0.0390 m | 0.0385 m | **0.0355 m** | 0.0390 / 0.0385 / 0.0354 m |
| mono (`mono:=true`) | 0.074 m | 0.065 m | **0.034 m** | demo `--mono`, upstream init: 0.034 m |

- **Every frame was processed.** Both runs processed all 2,912 frames with
  none dropped, and lost no mapper packet. Stereo sent 409 packets (276 loop
  pairs, 3 BA merges) and mono 466 (174 loop pairs, 4 merges).
- **`/tf` carried both transforms on every frame.** It has `map -> odom` and
  `odom -> imu_link` 2,912 times each.
- **Shutdown.** The final optimization took 15.7 s (stereo) and 24.6 s
  (mono) after SIGINT, and both runs wrote their trajectory file.
- **Mono's initial tilt.** These runs predate the node reading
  `config.vio_init_accel_average_s`, so mono started from one IMU sample.
  The node now starts as the EuRoC reader does
  ([below](#map-fixes-and-wheel-speed-inside-the-vio)). Mono's mean
  frontend / estimator time was 4.1 / 6.8 ms per frame.
- **Python version.** Jazzy's Python packages are built for Python 3.12. On a
  machine whose `/usr/bin/python3` is another version, run the tools as
  `python3.12 /opt/ros/jazzy/bin/ros2 ...` and
  `python3.12 tools/euroc_to_rosbag2.py ...`.

#### On EuRoC, without DDS

`examples/euroc_mapper_replay.rs` drives the node's own pieces on a EuRoC
recording: `VioCore`'s two stages with `retain_marg_data`, `MapperSession`
with its bounded, dropping queue, and `map_from_odom()` after each frame.
Frames are paced at the recording's rate, as a live node receives them. It
writes the live `map_pose` of every frame, the VIO poses and the shutdown
trajectory (`mapper_trajectory_out`).

```bash
cargo run --release --manifest-path ros2/visloc-ros2/Cargo.toml --example euroc_mapper_replay -- \
  --euroc-dir /data/V1_01_easy \
  --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --out-dir target/ros2_mapper_v101
```

V1_01_easy, 2026-11-17, 4 cores, SE(3) ATE against the ground truth:

| Output | ATE |
| --- | ---: |
| `odom` (VIO) | 0.0390 m |
| live `map_pose` | 0.0385 m |
| shutdown trajectory | **0.0354 m** |
| demo `trajectory_online.tum`, same settings | 0.0354 m |

409 packets were sent and none dropped, with 278 loop pairs and 3 BA merges
during the run.
- **The shutdown trajectory** matches the demo's.
- **The live `map_pose`** is only slightly better than the VIO. It is
  corrected with whatever the last merged BA said, by default every 100
  keyframes, and the large corrections arrive in the final optimization.

`--mono` replays cam0 + IMU as `mono:=true` receives it. On V1_01_easy, with
the online benchmark's config plus `config.vio_init_accel_average_s: 0.5`:

| Output | ATE |
| --- | ---: |
| `odom` (VIO) | 0.088 m |
| live `map_pose` | 0.086 m |
| shutdown trajectory | **0.040 m** |
| demo `--mono` `trajectory_online.tum`, same settings | 0.040 m |

No packet was dropped; there were 448 packets, 168 loop pairs and 4 BA
merges.

## `visloc_stop_gate_node`

```sh
visloc_vio_node --calibration calib.json --config config.json --ros-args \
  -p vio_degeneracy:=true -p vio_degeneracy_max_position_stddev_m:=0.035 \
  -p vio_uncertainty:=true -p vio_uncertainty_max_velocity_stddev_m_s:=0.02
visloc_stop_gate_node --ros-args -p max_metres_since_fix:=1.0 \
  --remap cmd_vel_gated:=/base/cmd_vel
```

Set both bounds from healthy runs of the platform. The gate passes `cmd_vel`
on to `cmd_vel_gated`, slowed on a WARN and zero on a stop, and publishes
`stopped` (`std_msgs/Bool`, transient-local). It fails safe: the robot stands
until every watched status has been OK, and when one goes silent.

| parameter | default | |
|---|---|---|
| `watch` | `VIO uncertainty,VIO degeneracy` | the diagnostics to act on, by the end of their name; each must be published |
| `warn_speed_factor` | `0.5` | speed factor on a WARN |
| `stop_after_s` | `0.3` | stop once an ERROR has lasted this long; a healthy run crosses the bound for a frame or two |
| `resume_after_s` | `1` | after a stop, drive again once everything has been OK this long |
| `timeout_s` | `0.5` | stop when a status has been silent this long (arrival time; the map localization gets four times as long) |
| `max_metres_since_fix` | `0` (off) | also stop this far from the last map fix (`visloc_map_localize_node`), until the next one. Set it above the longest gap between fixes in healthy runs of the place: 0.2 m in one, 14.5 m in another. A robot that stops facing nothing the map knows stays there |

It is not a certified safety device: keep the robot's own bumpers, scanners
and emergency stop. Measured in Gazebo with Nav2:
[docs/navigation.md](../../docs/navigation.md#a-view-mostly-blocked-the-stop-gate).

## `visloc_localize_node`

```sh
visloc_localize_node --map <colmap_model_dir> \
  --descriptors <landmark_descriptors.txt> \
  --remap image=/camera/image_raw --remap camera_info=/camera/camera_info
```

The map is a COLMAP model directory (`cameras/images/points3D` in `.bin`,
or `.txt` if no `cameras.bin` exists) read with `visloc-io`. The descriptor
store has one `<landmark_id> <float> <float> ...` line per landmark, as
written by `scripts/export_openloris_localization_map.py`. Localization
follows `examples/localize_openloris_map.rs`
(`LocalizationPipeline<BruteForceMatcher, AllLandmarksSelector, PnPRansac>`
with a minimum-inlier floor), except that the query features are extracted
in the node with the repository's pure-Rust SIFT.

**The map descriptors must come from a compatible extractor** (128-D SIFT;
choose L2 or RootSIFT normalization with `sift_root`). Descriptors from a
different extractor or normalization still "work" mechanically but match
poorly.

| topic | type | dir | notes |
|---|---|---|---|
| `image` | `sensor_msgs/Image` | in | raw (unrectified) image, same encodings as above |
| `camera_info` | `sensor_msgs/CameraInfo` | in, optional | `K`/`D` override the map camera; `plumb_bob`, `rational_polynomial`, `equidistant` |
| `pose` | `geometry_msgs/PoseWithCovarianceStamped` | out | camera (optical frame) pose in `map_frame`, only on success |
| `inlier_count` | `std_msgs/Int32` | out | PnP inliers, every frame (0 on failure) |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | out | success, inliers, matches, features, reprojection error, time |

| parameter | default | |
|---|---|---|
| `map` | required | COLMAP model directory |
| `descriptors` | none | descriptor store (otherwise descriptors embedded in the map) |
| `camera_id` | smallest id | map camera used without `camera_info` |
| `use_camera_info` | `true` | |
| `map_frame` | `map` | |
| `min_inliers` | `12` | |
| `ransac_iterations`, `reprojection_threshold`, `ratio` | `128`, `4.0`, `0.8` | `ratio <= 0` disables the ratio test |
| `sift_max_keypoints`, `sift_root` | `4000`, `false` | |
| `position_stddev`, `orientation_stddev` | `0.1` m, `0.05` rad | written to the covariance diagonal (PnP gives no calibrated covariance) |
| `image_queue` | `1` | images waiting while one is localized (drop-oldest: always the latest) |
| `domain_id`, `node_name` | | as above |

Images whose size differs from the camera are rejected (reported as a
failure), not rescaled.

## `visloc_map_localize_node`

Localization against a map built and saved by the repository's
stereo-inertial SLAM, the way a robot localizes in a prebuilt map: run it
next to `visloc_vio_node`, and it publishes the `map -> odom` transform that
places the VIO's drifting `odom` frame in the map (REP-105). Together with
the VIO's `odom -> imu_link`, every frame has a map pose.

```sh
# Once: map the place and save the map (repository root)
cargo run --release --example basalt_euroc_online_slam_demo -- \
  --euroc-dir /data/MH_01_easy \
  --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --out-dir runs/mh01_slam --save-map runs/mh01_map

# On the robot
visloc_vio_node --calibration .../euroc_ds_calib.json --config .../euroc_config.json \
  --remap left/image_raw=/cam0/image_raw --remap right/image_raw=/cam1/image_raw --remap imu=/imu0
visloc_map_localize_node --map runs/mh01_map --remap image=/cam0/image_raw
```

Every `localize_every`-th image goes through the SLAM mapper's own ORB
frontend (every `initial_localize_every`-th, by default every image, until
the odometry has a map pose, which needs two agreeing fixes), is matched to
the map's landmarks by Hamming distance and solved with P3P RANSAC; a pose
with at least `min_inliers` inliers is a *fix*. Until the odometry has a
map pose, every keypoint is compared with every landmark. After that, the
correction and the odometry at the image's stamp predict the pose (the node
waits up to `prior_wait_ms` for that odometry). Each landmark is projected
with the predicted pose and compared only with the keypoints within
`projection_radius` pixels. If that does not localize, the node falls back
to the map-wide search. On EuRoC this cuts matching and PnP from about 50 ms
to 4 ms per image, and doubles the inliers (169 vs 81 on MH_02 against the
MH_01 map). Both searches pack the map's descriptors once
(`visloc_localization::BinaryLandmarkIndex`).
Each fix is paired with the odometry pose of the same stamp (the VIO node
stamps its odometry with the left image's stamp; a fix that arrives before
its odometry waits for it, and a stamp between two odometry poses at most
0.2 s apart is interpolated) and fed to `visloc_localization::OdomCorrection`,
which keeps the odometry-to-map transform:

- the transform is a yaw and a translation (both frames are gravity-aligned),
  averaged over the fixes of the last 5 s;
- it starts once two consecutive fixes agree, or three when one of them is
  a weak fix (`weak_min_inliers`); weak fixes are not used after that,
  unless `weak_gate_m` is set;
- it accepts a fix within 15 cm / 3 deg of where it puts the odometry pose,
  widened by 5 cm / 1 deg per metre travelled since the last accepted fix,
  along the path of every odometry message;
  three agreeing rejected fixes in a row replace it (a VIO jump).

Between fixes the VIO carries the pose, so its error grows with the distance
since the last fix. The published covariance follows that
(`position_stddev + position_stddev_per_m * metres_since_fix`, fitted to
EuRoC), and `/diagnostics` reports `seconds_since_fix` and
`metres_since_fix`. See `docs/basalt_map_localization.md` for the
measurements behind the defaults.

| topic | type | dir | notes |
|---|---|---|---|
| `image` | `sensor_msgs/Image` | in | raw images of the map's `camera` (cam0 by default), the same stream the VIO uses |
| `odom` | `nav_msgs/Odometry` | in | gravity-aligned odometry of a body frame, e.g. `visloc_vio_node`'s or a ground robot's wheel odometry; its `header.frame_id` names the odometry frame and its `child_frame_id` the body |
| `/tf_static` | `tf2_msgs/TFMessage` | in | only with `extrinsics tf`: where the camera sits relative to the body |
| `odom_reset` | `std_msgs/Int32` | in | `visloc_vio_node`'s reset count (transient-local): on a change, the correction is dropped and the node localizes every image until it has a new one |
| `odom2` | `nav_msgs/Odometry` | in | with `fusion:=true`: a second odometry (e.g. the wheels next to the VIO on `odom`), fused with `odom` and the fixes |
| `/tf` | `tf2_msgs/TFMessage` | out | `map_frame -> <odometry frame>`, stamped with each odometry message once the correction is set |
| `map_pose` | `geometry_msgs/PoseWithCovarianceStamped` | out | body pose in `map_frame` for each odometry message once the correction is set (not `pose`, which `visloc_vio_node` publishes) |
| `map_fix` | `geometry_msgs/PoseWithCovarianceStamped` | out | body pose of each image localized with `min_inliers`, stamped with the image (for `visloc_wheel_calibration_node`) |
| `odom_fix` | `geometry_msgs/PoseWithCovarianceStamped` | out | each fix the correction used (initialized from, accepted, reset to), as the body pose it implies in the odometry frame, stamped with the image; for `visloc_vio_node`'s `map_prior` |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | out | per localization attempt: localized, inliers, matches, matching (`projection` / `global`), time, `map_pose` (whether the odometry has one yet), seconds/metres since the last fix, pending fixes; WARN with `map_problem` when the map does not fit its own images (it has to be saved again) |
| `map_cloud` | `sensor_msgs/PointCloud2` | out | the map's landmarks in `map_frame`, published once at start, transient-local (a late subscriber such as RViz still gets it) |

| parameter | default | |
|---|---|---|
| `map` | required | directory written by `--save-map` (`map.json`, `sparse/`, `landmark_descriptors.txt`), or a map merged from several flights by `basalt_map_merge` (see `docs/basalt_map_localization.md`); a map built with `--equalize-local-contrast`, `--smooth-features` or `--detector-quality` makes the node equalize, blur and detect every image the same way |
| `camera` | `0` | Basalt camera index of `image` |
| `map_frame` | `map` | |
| `extrinsics` | `map` | where the camera sits relative to the odometry's body: `map` takes the map's IMU-from-camera (`map.json`; the body is the map's IMU, as with `visloc_vio_node`'s default output); `tf` looks up the `/tf_static` transform from the camera's frame to the odometry's `child_frame_id`, e.g. `base_link` (see [on a ground robot](#on-a-ground-robot)) |
| `camera_frame` | the image's `frame_id` | with `extrinsics tf`, the camera's frame |
| `publish_tf` | `true` | |
| `publish_map_cloud` | `true` | publish `map_cloud` |
| `localize_every` | `5` | localize every N-th received image |
| `initial_localize_every` | `1` | ... and every N-th until the first map pose; while localizing is slower than the camera, the node takes the newest image whenever it is free |
| `initial_window_s` | `30` | ... only within this many seconds of the first image or of the latest localization; after that every `localize_every`-th until an image localizes |
| `min_inliers` | `30` | below 30, wrong poses appear on EuRoC |
| `weak_min_inliers` | `15` | a map-wide localization with at least this many inliers, but fewer than `min_inliers`, is a *weak fix*: it counts only toward the first map pose, which then needs three agreeing fixes instead of two (`>= min_inliers`: off) |
| `weak_gate_m` | `0` (off) | once the odometry has a map pose, a weak localization (also one matched by projection) within this many metres and 2 deg of the corrected odometry is used as a fix too; helps where images rarely reach `min_inliers` (OpenLORIS-Scene office1-7: 6.9 to 3.4 cm), costs a little where they often do (EuRoC: up to +0.5 cm) |
| `weak_reset_after` | `0` (off) | once the odometry has a map pose, this many consecutive weak or rejected localizations that agree with each other, while the odometry moves farther than they agree within (`agreement_m`, 10 cm, or 3 deg of turn), replace its correction; for a monocular VIO that drifted metres while only weak localizations came (OpenLORIS-Scene corridor1-1, offline: 20.1 to 7.0 cm median) |
| `settle_gate_per_m` | `0` (off) | right after the map pose is set or replaced, until two fixes are accepted, the fix gate widens by this much per metre of travel instead of 0.05; for a monocular VIO that comes back onto the map with its scale drifted (OpenLORIS-Scene corridor1-1 replayed with `weak_reset_after:=3`: 11.6 to 6.2 cm median, VIO resets 11 to 0, with 0.15) |
| `max_hamming`, `ratio` | `70`, `0.8` | ORB match gates (`ratio <= 0` disables) |
| `ransac_iterations`, `reprojection_threshold` | `1000`, `3.0` | P3P RANSAC |
| `p3p_solver` | `grunert` | the P3P solver in RANSAC: `grunert`, or `lambda-twist` (Persson & Nordberg), which is more accurate when most landmarks in view are on walls (a room, a corridor, a building front) |
| `inlier_refits` | `0` | after RANSAC, re-collect the refined pose's inliers and refine again, up to this many times; the RANSAC winner's inliers can hold outliers that sit within the threshold of its three-point pose (in simulation, 3 rounds cut the position error by about 20%) |
| `projection_radius` | `20` px | once the odometry has a map pose, search radius around each landmark's predicted projection (`<= 0`: always map-wide) |
| `projection_fresh_s`, `projection_fresh_m` | `5` s, `2` m | the prediction is used only this long and this far (odometry travel) after the correction's newest fix; after a longer gap the image is matched map-wide, since a drifted prediction can steer the projection search to a wrong pose that agrees with it |
| `prior_wait_ms` | `300` | longest wait for the odometry of an image's stamp before searching map-wide |
| `recover_after` | `0` (off) | after this many full fixes in a row are rejected without agreeing among themselves (the odometry left the map), bump `vio_recover` (`std_msgs/Int32`, transient-local) for `visloc_vio_node`'s `map_recover`; 3 matches the correction's own reset, which takes rejected fixes that do agree |
| `dump_inliers` | none | CSV file: each accepted localization's PnP inliers, `timestamp_ns,x,y,landmark_id` (the image keypoint in pixels and the map landmark it matched), for visualizations |
| `match_threads` | `1` | threads of the map-wide search |
| `duplicate_radius` | `0` (off) | map-wide search: landmarks within this many metres of the best one count as the same point in the ratio test; helps merged maps (see `docs/basalt_map_localization.md`) |
| `extra_descriptors` | `0` | with a map saved by `basalt_euroc_online_slam_demo --extra-descriptors`: match each landmark at the nearest of its main descriptor and up to this many of its other views' (finds more fixes, but less accurate ones on EuRoC; see `docs/basalt_map_localization.md`) |
| `profile` | `default` | `dynamic_indoor`: the defaults measured with people about (`docs/dynamic_obstacle_localization.md`): `init_warmup_s` 3, `map_pose_needs_full` true, `reset_speed_m_s` 1 with `speed_reset_after` 1 and, with `fusion:=true`, `fusion_source_check_s` 1, `fusion_seed_s` 3 and `fusion_max_speed_m_s` 1.5. `mono_no_wheels`: for `visloc_vio_node -p profile:=mono_no_wheels`, `recover_after` 3, `weak_reset_after` 3 and `settle_gate_per_m` 0.15 ([below](#monocular-without-wheels-on-a-map-profilemono_no_wheels)). Parameters given explicitly still win; the node logs the values it uses |
| `reset_speed_m_s` | `0` | rejected localizations consistent by their map positions at this speed (m/s) replace the correction: the odometry between them was dragged (a VIO stalled by people walking ahead); `speed_reset_after` (`2`) of them, or with `1` one consistent with the last used localization |
| `fusion` | `false` | also fuse `odom2` with `odom` and the fixes in `visloc_localization::fusion::MapFusion` (a sliding-window pose graph); `map_pose` and `map -> odom` follow the fusion. A fix is used if the correction initializes or resets from it, or once the fusion has a pose, if it lies within 15 cm / 3 deg of the fusion's prediction |
| `odom_noise`, `odom2_noise` | `vio`, `wheel` | drift models of the two odometries: `vio`, `wheel` or `legged` |
| `odom2_body_offset` | identity | `odom2`'s body in `odom`'s body frame (`T_body_body2`), `tx,ty,tz,qx,qy,qz,qw`, e.g. a VIO's IMU <- `base_link` |
| `fusion_source_check_s` | `0` (off) | leave out an odometry whose motion over the last this many seconds disagrees with the fixes, while it does (people walking just ahead drag a VIO); `1` measured in RNE (`docs/dynamic_obstacle_localization.md`) |
| `fusion_adaptive_noise_s` | `0` (off) | measure each odometry's drift against the fixes over this window (s) and weigh one that drifts more than its model (position past three times it, yaw past it) by what was measured, so wheels that slip or bias their heading pull the pose less past the map's end; `10` tried on InCrowd-VI and in RNE (`docs/dynamic_obstacle_localization.md`, Off the map) |
| `fusion_drop_vio_after_gap_s` | `0` (off) | leave `odom` (the VIO) out of the fusion while the newest fix is older than this (s), so `odom2` (wheels) carries the pose where people fill the view (no fix, and the VIO tracks only them), unless `fusion_source_check_s` has the wheels suspect (slipping, bumped); `2` was in `dynamic_indoor` until a correct simulated IMU showed it does not help (`docs/dynamic_obstacle_localization.md`, Through the ROS 2 nodes, with the correct IMU) |
| `fusion_drop_vio_max_s` | `10` | hold `odom` out for at most this long (s) per gap; a hold that ends with no fix since it began (the map's end, not people) puts the VIO back retroactively (`MapFusion::release`): past the map's end, wheels a few percent off would otherwise carry the pose for good (`docs/dynamic_obstacle_localization.md`, Off the map) |
| `min_inlier_cells`, `init_warmup_s` | `0` (off) | see `docs/dynamic_obstacle_localization.md` |
| `integrity` | `false` | integrity monitoring of each localization (experimental, [`docs/localization_integrity.md`](../../docs/localization_integrity.md)): its covariance from the inliers' reprojection Jacobians, a chi-square test of its residuals and a horizontal protection level (RAIM), on `diagnostics`. `integrity_pixel_sigma` (`1.0` px), `integrity_map_stddev_m` (`0`; the map's own error, ~`0.01` on EuRoC, without which the covariance is ~3x too small), `integrity_false_alarm` and `integrity_missed_detection` (`0.001`) set the model; `integrity_residual_test` (`false`), `integrity_max_position_stddev_m`, `integrity_max_rotation_stddev_deg` and `integrity_max_protection_level_m` (`0`, off) turn down the localizations that fail them; `integrity_covariance` (`false`) publishes the integrity covariance on `map_fix` |
| `consistency` | `false` | with `integrity:=true`: a CUSUM on each fix's NIS against the odometry raises an alarm after a run of fixes that are each only somewhat inconsistent, which the gate and `recover_after` let through (`consistency_cusum`, `consistency_alarms` on `diagnostics`). `consistency_variance_ratio` (`4`), `consistency_threshold` (`10`); `consistency_recover` (`false`) also bumps `vio_recover` on an alarm. Experimental ([`docs/localization_integrity.md`](../../docs/localization_integrity.md#sequential-consistency-check-cusum)) |
| `fix_chi2_gate` | `0` (off) | with `integrity:=true`: gate each localization against the odometry by a chi-square test at this probability (e.g. `0.999`) with its integrity covariance plus the correction's own, instead of the metre / degree gate, and weight `map -> odom` by each fix's covariance. `fix_chi2_offset_stddev_m` (`0.05`), `fix_chi2_drift_per_m` (`0.0167`), `fix_chi2_offset_yaw_stddev_deg` (`1`), `fix_chi2_yaw_drift_per_m_deg` (`0.333`): the correction's own 1-sigma and its growth with travel. Experimental ([`docs/localization_integrity.md`](../../docs/localization_integrity.md#the-odometry-corrections-chi-square-gate)) |
| `max_points` | the map's | ORB keypoints per image |
| `position_stddev`, `position_stddev_per_m` | `0.03` m, `0.025` m/m | published position 1-sigma |
| `orientation_stddev` | `0.02` rad | |
| `image_queue` | `1` | images waiting while one is localized (drop-oldest) |
| `domain_id`, `node_name` | | as above |

**With people about** (a VIO on `odom`, the wheels on `odom2`): measured in
RNE with people walking just ahead of the robot, 1–2 cm through the nodes
indoors and 2.4 cm outdoors (`docs/dynamic_obstacle_localization.md`). Give
the VIO the wheels' velocity too: outdoors the people made a VIO without it
run away at the start (metres off until the fusion could leave it out):

```sh
visloc_vio_node --calibration calib.json --config config.json \
  --ros-args -p map_prior:=true -p wheel_odom_topic:=wheel/odom \
  -p wheel_velocity:=true -r left/image_raw:=cam0/image_raw \
  -r right/image_raw:=cam1/image_raw -r imu:=imu0
visloc_map_localize_node --map runs/map --ros-args -p profile:=dynamic_indoor \
  -p fusion:=true -r odom2:=wheel/odom -r image:=cam0/image_raw \
  -p odom2_body_offset:=<tx,ty,tz,qx,qy,qz,qw of base_link in the IMU frame>
```

**EuRoC, replayed over DDS.** A RustDDS player published MH_02's stereo
images and IMU to `visloc_vio_node` and `visloc_map_localize_node` (map
built from MH_01), all three processes on one 4-core Xeon. Scored against
ground truth as in `docs/basalt_map_localization.md`. Latency runs from the
player publishing a frame to its `map_pose` arriving back:

| replay speed | VIO frames processed | `map_pose` published | RMSE / max | latency p50 / p90 / max |
|---|---|---|---|---|
| 0.5x | 3,040 / 3,040 | 99.8% of frames | 2.06 / 5.2 cm | 54 / 72 / 137 ms |
| 1.0x | 3,035 / 3,040 (5 dropped behind) | 99.6% of frames | 2.05 / 5.2 cm | 49 / 90 / 195 ms |
| 1.0x, before the changes below | 2,743 / 3,040 (297 dropped behind) | 90.0% of frames | 2.02 / 5.9 cm | 171 / 271 / 339 ms |

Three runs at 1.0x dropped 1, 5 and 14 frames. The offline
`basalt_euroc_localize_demo --vio --localize-every 5 --projection-radius-px 0` gives 99.8% at 2.05 /
5.7 cm on the same data. These changes made the real-time run possible on
4 cores:

- The VIO frontend and estimator run on separate threads (see above).
- The estimator is about 26% faster with a bit-identical trajectory: two
  serial loops of its LM iteration (the linearization and the model cost
  decrease) now run per landmark in parallel.
- The KLT frontend is about 38% faster, also bit-identical (12.3 to 7.6 ms
  per frame).
- The node runs 3 LM iterations per frame instead of the config's 5
  (`max_iterations`). On the eight EuRoC sequences in
  `docs/basalt_map_localization.md`, the VIO's ATE changed by at most
  0.13 cm. The estimator got 15-30% faster.
- Localization uses the projection search once the odometry has a map pose.

The remaining drops are in MH_02's busiest stretch, where the estimator
still takes up to about 100 ms on a frame while sharing the cores with the
player and the map node. There the node drops frames instead of falling
behind. A dropped frame gets no pose, and drops did not change the VIO's
accuracy. With the VIO node alone at 0.3x, the latency is about 47 ms: the
frontend, the estimator and the DDS transport.

### Map fixes and wheel speed inside the VIO

By default the map only corrects the VIO's output (`map -> odom`); the VIO
itself never hears of it. Two options of `visloc_vio_node` feed the
estimator directly ([`visloc_ros2::vio_external`](../../pipelines/basalt/src/vio_live/external.rs)):

- `map_prior:=true` subscribes `odom_fix` and puts each used fix into the
  VIO's sliding window as a pose prior on the frame of its stamp, so the
  map also corrects the VIO's velocity and biases;
- `wheel_velocity:=true` (with `wheel_odom_topic`) puts the wheel
  odometry's twist into the window as a body velocity on every frame.

```sh
visloc_vio_node --calibration ... --config ... --map_prior true \
  --wheel_odom_topic /wheel/odom --wheel_velocity true   # + the usual remaps
visloc_map_localize_node --map runs/o11_map --remap image=/cam0/image_raw
```

A fix arrives after the VIO has processed its frame (localization takes
tens of milliseconds). It is used if that frame is still in the VIO's
window, which on these runs held for every fix; the status line counts
`map_priors=used/received`. Measured on OpenLORIS-Scene office (wheeled robot, maps from the
scaled calibration of `docs/openloris_map_localization.md`), replayed over
DDS at 0.2x by `examples/euroc_dds_replay.rs` and scored like the offline
runs in `docs/odometry_fusion.md`:

| query → map | default | `map_prior` + `wheel_velocity` |
|---|---|---|
| office1-6 → office1-1 | 99.8%, 2.25 / 3.5 cm | 99.8%, **1.66 / 2.6 cm** |
| office1-7 → office1-2 | 99.3%, 6.38 / 12.7 cm | 99.7%, **4.50 / 9.8 cm** |
| office1-6 → office1-1, `mono:=true`, mono map | 98.2%, 7.87 / 28.3 cm | 98.2%, **1.30 / 2.1 cm** |
| office1-7 → office1-2, `mono:=true`, mono map (before the two changes below) | 99.5%, 60.3 / 113.4 cm | 99.5%, **7.89 / 17.6 cm** |

With `mono:=true` (and, for a robot that starts still,
`configs/basalt/variants/official_euroc_ds/euroc_config_mono_static_start.json`) the maps were built by `basalt_euroc_online_slam_demo
--mono --save-map`, so the robot has one camera throughout. A monocular
VIO on a ground robot barely sees its scale; the wheel velocity is what
holds it.

Two things made `mono:=true` match the offline demo
(`basalt_euroc_localize_demo --vio --mono`, office1-6 on the mono map:
7.66 cm without the map prior or wheels):

- **The averaged initial tilt.** With `config.vio_init_accel_average_s`
  (the static-start config sets 0.5 s), the node starts the stream that
  long after its first frame and levels it with the mean IMU sample over
  the span, as the EuRoC reader does. It used to take one sample. Offline,
  one sample makes the monocular VIO diverge on office1-6 (199 m); through
  the node it was 57.8 cm. After a reset the node re-initializes from one
  sample, as before.
- **The config's LM iterations.** `max_iterations` defaults to `3` for
  stereo, to stay real time on 4 cores, and now to `0` (the config's 5)
  with `mono`, whose estimator is cheaper: 11.0 ms on average and 20 ms at
  most per frame here. With 3 iterations office1-6 is 14.4 cm; with 5,
  7.87 cm.

office1-6 went from 57.8 to 7.87 cm (default) and from 1.88 to 1.30 cm
(`map_prior` + `wheel_velocity`). Each replay was run once; a repeat of the
3-iteration case gave the same 14.43 cm. office1-7 was not rerun.

```sh
# Replay a converted sequence over DDS and record map_pose (no ROS 2 needed)
cargo run --release --example euroc_dds_replay -- --euroc-dir data/office1-6 \
  --domain-id 42 --rate 0.2 --odometry data/office1-6/odom.tum \
  --imu-from-body -0.0314,-0.8938,-0.2587,-0.5059,-0.5042,-0.4958,0.4940 \
  --record-map-pose map_pose.tum
# ... with the two nodes on the same domain, remapped to cam0/image_raw,
# cam1/image_raw, imu0 and wheel/odom
```

## Launch file, URDF and RViz

`launch/map_localization.launch.py` starts the whole stack:

- `robot_state_publisher` with a URDF;
- `visloc_vio_node`, publishing `odom -> base_link`;
- with `wheel_odom_topic`, `visloc_wheel_calibration_node`: the robot's
  wheel odometry, calibrated against the VIO and the map's localizations,
  becomes `odom_topic` and `odom -> base_link` (the VIO then only feeds
  it, on `vio_odom_topic`);
- `visloc_map_localize_node`, with the camera extrinsics from `/tf_static`;
- RViz (`rviz:=true`) with `launch/rviz/map_localization.rviz`. It shows
  the map's landmarks, the VIO path, the map pose with its covariance, the
  TF tree and the camera image, and follows `base_link`.

The nodes are plain binaries, not a colcon package, so `bin_dir` defaults to
this crate's `target/release`.

```sh
source /opt/ros/jazzy/setup.bash
ros2 launch ros2/visloc-ros2/launch/map_localization.launch.py map:=runs/mh01_map rviz:=true
ros2 bag play mh02_bag --delay 3      # or the robot's drivers
```

On a wheeled robot, with the wheel driver's own `odom -> base_link` turned
off (e.g. `enable_odom_tf: false` for `diff_drive_controller`):

```sh
ros2 launch ros2/visloc-ros2/launch/map_localization.launch.py map:=office_map \
  urdf:=robot.urdf wheel_odom_topic:=/wheel/odom \
  wheel_calibration_file:=$HOME/.ros/robot_wheel_calibration.json
```

The first launch calibrates while the robot drives; turns in place and
straight runs show the offset and the scale soonest. Each estimate is
saved to `wheel_calibration_file`, and later launches start from it.

| argument | default | |
|---|---|---|
| `map` | required | saved or merged map |
| `calibration`, `config` | the EuRoC files | Basalt calibration and VIO config |
| `urdf` | `launch/euroc_rig.urdf` | robot description for `robot_state_publisher` |
| `left_topic`, `right_topic`, `imu_topic` | `/cam0/image_raw`, `/cam1/image_raw`, `/imu0` | sensor topics; the left camera is the map's |
| `imu_frame`, `base_frame` | `imu0`, `base_link` | the IMU's and the base's links in the URDF |
| `use_vio` | `true` | `false`: another node (e.g. wheel odometry) publishes `odom_topic` |
| `odom_topic` | `/odom` | the odometry the map localization corrects into the map frame |
| `wheel_odom_topic` | empty | the robot's wheel odometry, to calibrate and use as `odom_topic` |
| `vio_odom_topic` | `/vio/odom` | with `wheel_odom_topic`, where the VIO publishes |
| `wheel_calibration_file` | empty | with `wheel_odom_topic`, where the calibration is kept between launches |
| `bin_dir` | `ros2/visloc-ros2/target/release` | where the node binaries are |
| `rviz`, `rviz_config` | `false`, `launch/rviz/map_localization.rviz` | |

`tools/calib_to_urdf.py` writes a URDF of a Basalt rig: `base_link`, the
IMU, and each camera's optical frame from the calibration's `T_imu_cam`.
`launch/euroc_rig.urdf` is the EuRoC rig made with it, with `base_link` at
the IMU. On a robot, use the robot's own URDF, with the IMU and camera
links named as the IMU and image messages' `frame_id`s.

Tested with ROS 2 Jazzy on EuRoC MH_02 against the MH_01 map, played at
1.0x. Through the launch file, 99.6% of frames get a map pose at 2.06 /
5.2 cm RMSE / max, the same as the nodes started by hand. With RViz
rendering in software on the same 4 cores (under Xvfb), the VIO dropped 11
of 3,040 frames:

![RViz: the MH_01 map's landmarks, the VIO path and the map pose during MH_02](../../docs/assets/ros2_map_localization_rviz.png)

With `wheel_odom_topic`, on OpenLORIS-Scene office1-6 against map A (the
bag at real time; a URDF from the dataset's `base_link -> imu0` and
calibration, written by `tools/calib_to_urdf.py --base-from-imu`), the
first launch gave 5.49 / 9.5 cm and a second one, starting from the saved
calibration, 5.11 / 9.4 cm. `/tf` carried `map -> odom` from the map
localization and `odom -> base_link` from the wheel calibration only.

## Running inside a ROS 2 graph

* **Discovery / domain**: standard SPDP multicast discovery on
  `ROS_DOMAIN_ID` (or `--domain-id`). Domain ids above ~230 overflow the
  RTPS port mapping, as in any DDS. RustDDS does not implement Fast DDS's
  *discovery server* or Cyclone's unicast-only peer lists. If your network
  blocks multicast, these nodes will not be discovered.
* **RMW interoperability**: RustDDS speaks standard RTPS 2.x with CDR
  (`CDR_LE`) payloads and ROS 2's topic/type mangling (`rt/<topic>`,
  `sensor_msgs::msg::dds_::Image_`). That is what `rmw_fastrtps_cpp` (the
  default in Humble/Jazzy) and `rmw_cyclonedds_cpp` use. Both are tested
  against ROS 2 Jazzy and Lyrical, see [below](#tested-against-ros-2-jazzy). `rmw_zenoh`
  is a different protocol and is not supported by these binaries.
* **Topic names** are resolved like `rclcpp` does: a relative name goes
  under the node namespace (`odom` is `/odom`, or `/robot1/odom` with
  `-r __ns:=/robot1`), and an absolute one (`/tf`) is kept. The nodes
  resolve names before handing them to `ros2-client` 0.11, whose own
  resolution would publish `rt//odom` in the root namespace, a topic only
  other `ros2-client` nodes see.
* **Startup**: discovery between these nodes and a newly started ROS 2
  publisher takes about 1.5 s, and samples published before it completes
  are lost (volatile QoS). Start the nodes first and give a bag player a
  head start, e.g. `ros2 bag play --delay 3`.
* **Message layouts** are hand-written serde mirrors of the ROS IDL
  (`src/msgs.rs`), and they match the Humble through Lyrical definitions. Unit
  tests pin the CDR bytes against hand-assembled references (alignment,
  string NUL terminators, `uint8[]` vs fixed arrays).
* **QoS**: subscriptions are best-effort / volatile, which matches both
  `SensorDataQoS` drivers and reliable publishers. Publishers are reliable
  / volatile keep-last (the rclcpp default `QoS(10)`), which RViz and
  `ros2 topic echo` match with either reliability. Note that `/tf` is
  published volatile, the same as `tf2_ros::TransformBroadcaster`.
* **Large images** are fragmented over UDP (RTPS `DATA_FRAG`). Fast DDS
  uses shared memory only between Fast DDS peers and falls back to UDP for
  RustDDS, so expect UDP-loopback costs for full-resolution streams.
* **Type hashes (Jazzy+)**: `ros2-client` is built with its default
  `jazzy` feature. Type-description hashes are not computed for these
  hand-written messages, so `ros2 topic info -v` may show an empty hash.
  Matching is by type name, so this does not affect data flow.
* Parameters are command-line only. There are no runtime parameter
  services, no `--params-file`, and no lifecycle node. Security (SROS2)
  is off.

## Tested against ROS 2 Jazzy

On Ubuntu 24.04 with ROS 2 Jazzy from `packages.ros.org` (`rmw_fastrtps_cpp`
8.4 / Fast DDS 2.14, and `rmw_cyclonedds_cpp` 2.2 / Cyclone DDS 0.10), on
one host, with both RMWs:

* `ros2 topic list -t` / `ros2 node list` show the nodes and their topics
  with the right names and types, also in a namespace.
* `ros2 topic echo` decodes `odom`, `map_pose` and `/diagnostics`, and
  `ros2 topic hz` sees full-rate `odom` and 752x480 images.
* `ros2 run tf2_ros tf2_echo map imu_link` resolves the chain `map -> odom`
  (from `visloc_map_localize_node`) and `odom -> imu_link` (from
  `visloc_vio_node`).
* The nodes run on a rosbag2: EuRoC MH_02 converted with
  `tools/euroc_to_rosbag2.py` and played with `ros2 bag play`, with the
  outputs recorded by `ros2 bag record` and scored with
  `tools/bag_to_tum.py`. The bag publishers can be reliable (the
  default) or best-effort (`--qos-profile-overrides-path`).

| `ros2 bag play` MH_02 at 1.0x | `map_pose` published | RMSE / max |
|---|---|---|
| Fast DDS | 99.7% of frames | 2.06 / 5.2 cm |
| Cyclone DDS | 98.7% of frames | 2.06 / 6.0 cm |

These are the same accuracy as the RustDDS replay above. The Fast DDS run
used `--delay 3`; the Cyclone run had none and lost the first 1.6 s of
images to discovery. To reproduce:

```sh
source /opt/ros/jazzy/setup.bash
python3 tools/euroc_to_rosbag2.py /data/MH_02_easy mh02_bag     # needs Pillow
# a robot's wheel odometry too (TUM, seconds) on /wheel/odom, odom -> base_link:
#   python3 tools/euroc_to_rosbag2.py data/office1-7 o17_bag --odometry data/office1-7/odom.tum
visloc_vio_node --calibration .../euroc_ds_calib.json --config .../euroc_config.json \
  --ros-args -r left/image_raw:=/cam0/image_raw -r right/image_raw:=/cam1/image_raw -r imu:=/imu0 &
visloc_map_localize_node --map runs/mh01_map --ros-args -r image:=/cam0/image_raw &
ros2 bag record -o out --topics /odom /map_pose /tf &
ros2 bag play mh02_bag --delay 3
python3 tools/bag_to_tum.py out /map_pose map_pose.tum
```

**All eight EuRoC queries.** The same setup (Fast DDS, 1.0x, `--delay 3`)
on every query sequence of `docs/basalt_map_localization.md`, each against
its room's map, next to the offline `basalt_euroc_localize_demo --vio
--localize-every 5` with its defaults (projection matching, every image
until the first map pose):

| query → map | VIO frames dropped | `map_pose` published (offline) | RMSE / max (offline) | first map pose |
|---|---|---|---|---|
| MH_02 → MH_01 | 0 | 99.8% (99.97%) | 2.1 / 5.2 cm (2.0 / 5.6) | 0.3 s |
| MH_03 → MH_01 | 10 | 99.5% (99.96%) | 4.3 / 13.2 cm (4.5 / 10.6) | 0.2 s |
| MH_04 → MH_01 | 1 | 73.3% (73.6%) | 21.5 / 40.0 cm (22.7 / 44.6) | 27.0 s |
| MH_05 → MH_01 | 0 | 78.1% (78.2%) | 17.9 / 30.2 cm (15.7 / 27.9) | 24.9 s |
| V1_02 → V1_01 | 15 | 94.2% (94.3%) | 3.3 / 5.9 cm (3.4 / 5.9) | 5.0 s |
| V1_03 → V1_01 | 7 | 99.6% (99.95%) | 4.7 / 11.0 cm (4.6 / 9.6) | 0.1 s |
| V2_02 → V2_01 | 0 | 99.9% (99.96%) | 3.6 / 14.1 cm (3.5 / 12.0) | 0.1 s |
| V2_03 → V2_01 | 4 | 77.5% (77.8%) | 27.1 / 43.1 cm (29.6 / 70.4) | 21.4 s |

No run reset the VIO, and none dropped more than 0.9% of its frames, also
while the node tried every image before the first map pose (MH_04 and
MH_05 for 25-27 s). The node's results follow the offline ones, also where
those are poor:

- MH_04 and MH_05 fly through parts of the hall the MH_01 map never saw.
  The first map pose comes only after 25-27 s, and the VIO carries the pose
  through long stretches without a fix. On MH_05 two fixes after such a
  stretch were rejected and the third reset the correction.
- V2_03 localized 8 of the 700 images the node tried. That is enough for a
  map pose from 21 s on (with every 5th image from the start, it never got
  one), but the VIO carries the pose most of the time: 27 cm RMSE.
- MH_03 has no 23 cm pose any more. In an earlier replay, before the node
  stopped trusting its prediction 5 s or 2 m after the newest fix
  (`projection_fresh_s`, `projection_fresh_m`), the first fix after a
  27 s gap was matched around the 27 s old prediction, with 30 inliers,
  and accepted. The next two, with 85 and 110 inliers, were rejected and
  the third reset the correction; the worst pose was 23 cm off. Now that
  image is matched map-wide, no fix is rejected and the worst pose is
  13.2 cm off.

Read the bag once before playing it (`cat bag/*.mcap > /dev/null`), as
every run above did. Played straight after a reboot, MH_02 lost 1,106 of
its 3,040 frames: reads from the cold disk made the playback bursty, and
the VIO's one-frame queue dropped the bursts. An MH_05 run with the test
suite compiling on the same cores dropped 194 frames; the run above dropped
none.

### ROS 2 Lyrical

On Ubuntu 26.04 with ROS 2 Lyrical from `packages.ros.org`
(`rmw_fastrtps_cpp` 9.4 / Fast DDS 3.6, and `rmw_cyclonedds_cpp` 4.1 /
Cyclone DDS 11.0), on one host, the same checks pass with both RMWs:
`ros2 node list` and `ros2 topic list -t` show both nodes and all their
topics with the right types, `ros2 topic echo` decodes `odom`, `map_pose`
and `/diagnostics`, `ros2 topic hz` sees 20 Hz `odom` and images, and
`tf2_echo map imu_link` resolves. The nodes are the same binaries; nothing
in them changed for Lyrical. MH_02 against the MH_01 map, at 1.0x with
`--delay 3`:

| `ros2 bag play` MH_02 at 1.0x | `map_pose` published | RMSE / max |
|---|---|---|
| Fast DDS | 99.9% of frames | 2.0 / 5.0 cm |
| Cyclone DDS | 99.9% of frames | 2.0 / 5.0 cm |

All eight queries with Fast DDS, as above (the maps were rebuilt for these
runs):

| query → map | VIO frames dropped | `map_pose` published | RMSE / max | first map pose |
|---|---|---|---|---|
| MH_02 → MH_01 | 0 | 99.9% | 2.0 / 5.0 cm | 0.1 s |
| MH_03 → MH_01 | 0 | 99.9% | 4.2 / 12.9 cm | 0.1 s |
| MH_04 → MH_01 | 0 | 76.0% | 22.2 / 41.2 cm | 24.4 s |
| MH_05 → MH_01 | 0 | 78.5% | 17.9 / 30.6 cm | 24.4 s |
| V1_02 → V1_01 | 0 | 94.4% | 3.5 / 6.9 cm | 4.7 s |
| V1_03 → V1_01 | 0 | 99.9% | 5.0 / 10.5 cm | 0.1 s |
| V2_02 → V2_01 | 2 | 99.8% | 3.7 / 14.0 cm | 0.1 s |
| V2_03 → V2_01 | 0 | 77.8% | 20.3 / 42.8 cm | 21.4 s |

The results follow the Jazzy runs. The published share is within 2.7
points and the RMSE within 0.7 cm on every query, except V2_03's RMSE:
20.3 cm here, 27.1 cm on Jazzy. Two things changed in Lyrical's tools:

- `ros2 bag record` takes topics only after `--topics`; the positional form
  is an error. The command above uses `--topics`, which Jazzy accepts too.
- `rosbag2_py`'s `read_next()` is deprecated. `tools/bag_to_tum.py` calls
  `read_next_ext()` where it exists.

Not covered: Humble, several hosts on a real network, and live sensors. RViz
was run under Xvfb only, and only on Jazzy
([launch file](#launch-file-urdf-and-rviz)).

## On a ground robot

A ground robot's frames follow REP-105: `map -> odom -> base_link`, with
each sensor fixed to `base_link` on `/tf_static` (from
`robot_state_publisher` and the URDF, or `static_transform_publisher`).
Both nodes fit into that tree:

- `visloc_vio_node -p body_frame:=<IMU frame> -p base_frame:=base_link`
  publishes `odom -> base_link`: the odometry's `child_frame_id` is
  `base_link` and its twist is `base_link`'s, from the `/tf_static`
  transform between the IMU's frame and `base_link`. Without
  `base_frame`, the node publishes `odom -> imu_link`. On a robot that
  gives the IMU frame a second parent next to `base_link -> imu_link`,
  which tf2 does not allow.
- `visloc_map_localize_node -p extrinsics:=tf` takes the camera's position
  from `/tf_static` (from the image's `frame_id` to the odometry's
  `child_frame_id`) instead of the map's IMU-from-camera calibration. The
  odometry's body can then be any frame. Wheel odometry works as well as
  the VIO: on a level floor its `odom` frame is gravity-aligned (z up),
  and the correction only estimates a yaw and a translation.

The map is still built by the stereo-inertial SLAM, and the localized camera
must be the map's camera.

Tested with ROS 2 Jazzy on EuRoC MH_02 against the MH_01 map, played at
1.0x. Two `static_transform_publisher`s provided `base_link -> imu0` (the
IMU 10 cm ahead of, 5 cm to the right of and 25 cm above the base, yawed
90°) and `imu0 -> cam0` (the calibration). `map_pose` is then `base_link`'s
pose; it is scored after moving it back to the IMU:

| odometry | `map_pose` published | RMSE / max | the odometry alone |
|---|---|---|---|
| `visloc_vio_node`, `base_frame:=base_link` | 99.5% of frames | 2.21 / 6.6 cm | 4.4 cm |
| simulated wheel odometry, 20 Hz | 98.3% of frames | 3.45 / 7.8 cm | 98.7 cm |

"The odometry alone" is its ATE after a rigid fit to ground truth. Both
nodes received the transforms from rclcpp's transient-local `/tf_static`
publishers. In the VIO run, `tf2_echo map imu0` resolved
`map -> odom -> base_link -> imu0`. The wheel odometry is simulated
(`base_link`'s ground-truth path with a 2% scale error and a yaw error
growing by 0.5° per metre), because no wheeled-robot data with a
stereo-inertial map was at hand. Real wheel odometry on an uneven floor
also tilts, which this does not model.

**A real robot: OpenLORIS-Scene.** Its sessions were played from rosbag2s
with the robot's own wheel odometry (`tools/euroc_to_rosbag2.py --odometry`)
into the nodes at real time, against maps of other sessions
([details](../../docs/openloris_map_localization.md#on-ros-2)):

| odometry | office1-6 → map A | office1-7 → map B |
|---|---|---|
| `visloc_vio_node`, `base_frame:=base_link` | 1.51 / 2.7 cm | 2.22 / 5.0 cm |
| wheel odometry on `/wheel/odom`, 20 Hz | 2.47 / 4.4 cm | 3.25 / 8.8 cm |

(RMSE / max of `map_pose`, `extrinsics:=tf`, `weak_gate_m:=0.05`.) Both
reproduce the offline demo within 0.4 cm. The wheel odometry needs
`base_link` where it reports it: `scripts/calibrate_wheel_offset.py` fits
that point and the level of the frame from a VIO run. As shipped, the
dataset's `base_link` is 5–8 cm from that point and leans 1.9°, with the
camera 0.9 m above it; office1-7's wheel odometry was 4.67 cm with the
point corrected but not the lean.

**A dim, grainy camera such as the T265.** Build its map with
`basalt_euroc_online_slam_demo --smooth-features 1.5 --detector-quality
0.003`: on OpenLORIS-Scene that took office1-7 against office1-2's map from
5 localizations to 186 and from 6.86 to 2.66 cm (VIO + map, offline demo;
[details](../../docs/openloris_map_localization.md#and-a-lower-detector-threshold)).
`map.json` records both, and `visloc_map_localize_node` blurs and detects
every image the way the map was built, so neither the node nor the launch
file has a setting for it. Played into the nodes at real time
(`visloc_vio_node` + `visloc_map_localize_node`, `extrinsics:=tf`), office1-7
against office1-2's map:

| office1-2's map | Localized (first 200 attempts) | `map_pose` RMSE / max | Dropped images |
|---|---|---|---|
| As built by default | 23 | 5.30 / 10.2 cm | 4 |
| `--smooth-features 1.5 --detector-quality 0.003` | 167 | **2.60 / 4.1 cm** | 3 |

The node keeps up: an attempt takes about 73 ms (median of the attempts it
logs, VIO running alongside), and at every 5th image of the 30 Hz camera it
has 167 ms.

## `visloc_wheel_calibration_node`

Wheel odometry reports the point the robot turns about, in a level frame, at
the wheels' scale. A robot's description may put `base_link` centimetres from
that point and a degree or two off level; with the camera high above the
wheels, either moves the camera pose the wheel odometry implies by
centimetres in every turn. The map, built by a VIO, may also be a few
percent off the wheels' scale.

The node fits, in the plane, `base_link`'s path in a reference against the
wheel odometry's: the offset in the body frame, a rotation, a translation
and a scale (`visloc_localization::WheelCalibration`). Two references feed
it, and each gives what it measures best:

- **`visloc_vio_node`'s odometry** (paired within 20 ms, through the
  `/tf_static` transform between the VIO's frame and `base_link`) follows
  every turn, so it gives the offset, once the wheel odometry has turned
  `min_turn_deg` (180) and travelled `min_travel_m` (1 m): turns in place
  show the offset, and travel tells it from the scale.
- **`visloc_map_localize_node`'s localizations** (`map_fix`, each paired
  with the wheel odometry interpolated to its image) come only where the
  camera sees the map, rarely through a turn, but they carry the map's
  scale and gravity, which is what the map localization needs. From
  `min_fixes` (20) of them it takes `base_link`'s lean; once they span
  `min_travel_m`, the scale, and without the VIO's offset its own estimate
  of the offset, held within about 3 cm of the saved one (or of zero) where
  their turns do not show it. Localizations more than 10 cm from the fit
  through the others are left out.

A VIO session's scale is not the map's (it varied by up to 3.6% between
OpenLORIS-Scene sessions), so the node reports it but does not use it.
Until a reference shows a value, it keeps the saved calibration's, or none.

It refits every `refine_s` (5) seconds over the last `window_s` (120)
seconds of pairs, giving each `segment_s` (5) seconds of VIO pairs, and
each `fix_segment_s` (30) seconds of map localizations, their own heading
against the reference: the wheels slip in turns, and their heading drifts
by tens of degrees over minutes. It publishes each wheel odometry
message as `base_link`'s pose, levelled and at the map's scale, with a yaw
and a translation that keep the output continuous wherever a new estimate
takes over. Before the
first estimate it passes the wheel odometry through. With
`calibration_file`, a saved calibration applies from the first message, and
each new estimate is written there. It also publishes the same pose on
`/tf`, so that `map -> odom -> base_link` agrees with `map_pose`: turn the
wheel driver's own `odom -> base_link` off (as for `robot_localization`).
`scripts/calibrate_wheel_offset.py` fits the VIO's part offline, and
`examples/wheel_calibration_replay.rs` runs the node's calibration on
recorded wheel odometry, VIO and map localizations (TUM files) without ROS.

```sh
visloc_vio_node ... -p body_frame:=imu0 -p publish_tf:=false -r odom:=/vio/odom
visloc_wheel_calibration_node -p calibration_file:=wheel.json -r imu:=/imu0 \
  -r wheel_odom:=/wheel/odom -r vio_odom:=/vio/odom -r odom:=/wheel/odom_calibrated
visloc_map_localize_node --map ... -p extrinsics:=tf -r odom:=/wheel/odom_calibrated
```

Without a VIO, leave `visloc_vio_node` out: the map's localizations alone
give the lean, the scale and the offset. The [launch file](#launch-file-urdf-and-rviz)
starts all three with `wheel_odom_topic`.

Wheels slip in turns in place, so the wheel odometry's heading drifts with
every turn. Given an IMU on `imu` (any IMU on the robot, mounted any way;
here the VIO's), the node keeps the wheels' travel but turns it by the
heading the gyro integrates about the vertical, which the accelerometer
gives, and takes the gyro's bias wherever the wheels stand still. On
OpenLORIS-Scene's corridor (284 s, 232 m) the heading then stays within
5.6° of the ground truth instead of 44°, and 60 s after a known pose the
odometry is at most 1.4 m off instead of 16 m
([details](../../docs/openloris_map_localization.md#the-wheels-heading-from-a-gyro)).

| topic | type | dir | notes |
|---|---|---|---|
| `wheel_odom` | `nav_msgs/Odometry` | in | the wheel odometry; its `child_frame_id` is the body (`base_link`) |
| `imu` | `sensor_msgs/Imu` | in | optional: any IMU on the robot, in any orientation; the wheel odometry's heading comes from its gyro (`gyro_heading`) |
| `vio_odom` | `nav_msgs/Odometry` | in | optional: `visloc_vio_node`'s odometry (or `base_link`'s, with `base_frame`) |
| `map_fix` | `geometry_msgs/PoseWithCovarianceStamped` | in | optional: `visloc_map_localize_node`'s localizations of `base_link` (`extrinsics:=tf`) |
| `/tf_static` | `tf2_msgs/TFMessage` | in | the VIO's frame relative to the body, unless both are the same |
| `odom` | `nav_msgs/Odometry` | out | `base_link`'s pose, in the wheel odometry's frame and the map's scale; twist and covariances as received |
| `/tf` | `tf2_msgs/TFMessage` | out | the same pose, wheel odometry frame `-> base_link` (`publish_tf`) |

| parameter | default | |
|---|---|---|
| `calibration_file` | none | JSON calibration: applied from the start if it exists, written at each new estimate |
| `min_turn_deg`, `min_travel_m`, `min_pairs` | `180`, `1.0`, `200` | the VIO's offset once the wheel odometry has turned and travelled this much over this many pairs; the map's scale once its localizations span `min_travel_m` |
| `min_fixes` | `20` | map localizations for the lean (and the scale) |
| `refine_s` | `5` | refit this often (s); `0` keeps the first estimate, or the saved one |
| `window_s` | `120` | fit over this many seconds of pairs; `0` keeps them all |
| `segment_s`, `fix_segment_s` | `5`, `30` | each stretch of this many seconds of VIO pairs, or of map localizations, gets its own heading against them, so the wheels' heading drift stays out of the fit; `0`: one for all |
| `level` | `true` | level `base_link` against gravity (assumes a level floor) |
| `gyro_heading` | `true` | with `imu`, turn the wheels' travel by the gyro's heading instead of the wheels' own |
| `apply_scale` | `true` | publish at the map's scale |
| `publish_uncalibrated` | `true` | pass the wheel odometry through until calibrated |
| `publish_tf` | `true` | publish the output on `/tf` (turn the wheel driver's off) |

On OpenLORIS-Scene (both rosbag2s at real time, maps as shipped, the
dataset's own `base_link -> imu0`;
[details](../../docs/openloris_map_localization.md#calibrating-the-wheel-odometry-online)),
RMSE / max of `map_pose`:

| wheel odometry into `visloc_map_localize_node` | office1-6 → map A | office1-7 → map B |
|---|---|---|
| as is | 8.01 / 14.0 cm | 12.10 / 22.8 cm |
| calibrated in the run, map localizations only | **5.49 / 9.5 cm** | 10.89 / 21.6 cm |
| ... with the VIO too | 5.46 / 9.4 cm | 10.88 / 21.5 cm |
| office1-3's offline calibration, saved | 4.92 / 8.3 cm | 4.66 / 10.4 cm |
| ... and refined in the run (map; VIO and map) | 5.01 / 9.3; 5.16 / 9.7 cm | 4.66 / 10.5; 4.89 / 10.9 cm |

Without a VIO or a saved calibration, office1-6's own localizations take
the error from 8.01 to 5.49 cm. office1-7's 24 localizations span 0.5 m,
enough for the lean only, and the VIO turns 180° only at the end of the
36 s session. A saved calibration from a drive with turns and straight
runs stays the best start; these sessions are too short for refining to
improve on it.

## `visloc_people_node`

People tracked from the camera and placed in the map, alongside
`visloc_map_localize_node` (`visloc_ros2::people`).

- **Detection and tracking:** YOLOX (ONNX Runtime, loaded at run time from
  `ORT_DYLIB_PATH`; nano at 416 px by default) and ByteTrack on camera 0,
  people only. Images come faster than the detector runs: the newest waiting
  image is taken.
- **Placement:** each tracked box's foot, where the ray through the middle of
  its bottom edge meets the floor, with the body's map pose at the image's
  time (`visloc_objects::ground`). The pose comes after the image, as the
  localization takes its time: detected images wait for it in a queue
  (`pose_wait_ms`), so the detector keeps running meanwhile.
- **The floor:** from the saved map (`map`: the densest layer of the map's
  points below the path its keyframes were taken along), or a fixed
  `camera_height_m`.
- **Cut boxes:** boxes cut by the sides or bottom of the image are skipped
  (no foot); those cut only at the top are kept (`keep_head_cut`), as
  people close to a low camera lose their heads first.
- **Where the person stands:** the box's bottom is the front of the feet, so
  the person is put `body_radius_m` (0.15 m) further along the ray, where
  the middle of the body is.
- **Heights:** with `min_height_m` or `max_height_m` set (both off by
  default), people placed shorter (not for boxes cut at the top) or taller
  are dropped. A person standing above the floor's height (on a platform)
  is placed with a wrong height too: on EuRoC MH_02, an operator on a
  platform came out 0.3-2.9 m tall, and bounds of 1.0-2.3 m dropped most of
  their placements while keeping the false detections.
- **IDs in the map:** published IDs are people's, not image tracks': a
  person placed within `reid_gate_m` (0.4 m) of one seen in the last
  `reid_forget_s` (60 s) keeps their ID, so they keep it when hidden for a
  while or seen again on the next lap (`reid_forget_s:=0`: ByteTrack's IDs).

```sh
cargo build --release --features people --bin visloc_people_node
ORT_DYLIB_PATH=/path/to/libonnxruntime.so visloc_people_node \
  --model yolox_nano.onnx --calibration calib.json --map map_dir \
  --ros-args -r image:=cam0/image_raw
```

On RNE's crowds, replayed in real time with `visloc_vio_node` (map prior),
`visloc_map_localize_node` (`profile:=dynamic_indoor`, wheels fused) and this
node on its own core (YOLOX-nano, CPU), scored with
`scripts/evaluate_people_tracking.py` against the walkers' true positions:

| Run | per image | dropped | placed people real | walkers in view found (not hidden) | position error, median (p90) | map pose |
| --- | --- | --- | --- | --- | --- | --- |
| party indoors, 32 people | 31 ms | 1 / 800 | 99% | 49% (87%) | 11 (24) cm | 1.1 (3.1) cm |
| parade crowd outdoors, 64 people | 33 ms | 4 / 1,600 | 87% | 43% (78%) | 21 (42) cm | 1.8 (10.1) cm |

The localization is as accurate as without the node. "Walkers in view"
counts everyone whose feet are in the image, hidden or not (RNE's boxes
ignore occlusion); "not hidden" leaves out those more than half behind
nearer people, cut by the image's sides, or behind the truck. Most of the
people missed are hidden by others in their group.

## `visloc_nav_sim_node`

A camera robot in the simulated apartment of `visloc_navigation::sim`,
localized in a map saved by `nav_sim_build_map`
(`cargo run --release --example nav_sim_build_map -- --out runs/nav_sim/map`)
with visloc's localization pipeline and `OdomCorrection`. It presents the
robot to Nav2 the way a base driver plus a localization node do, so Nav2
runs unchanged with no AMCL. `launch/nav_sim.launch.py` starts it with
Nav2's `map_server` (on the map's `occupancy.yaml`) and navigation servers
(`launch/nav_sim_nav2_params.yaml`). `tools/nav_sim_goals.py` sends goals
and scores the drive against the ground truth. Results and commands:
[docs/navigation.md](../../docs/navigation.md).

| topic | type | dir | notes |
|---|---|---|---|
| `cmd_vel` | `geometry_msgs/Twist` | in | zero after `cmd_timeout_s` without one |
| `odom` | `nav_msgs/Odometry` | out | wheel odometry, `odom -> base_link` |
| `scan` | `sensor_msgs/LaserScan` | out | depth-camera slice, 87 degrees, 4 m, frame `base_link`; `+inf` beyond range |
| `/tf` | `tf2_msgs/TFMessage` | out | `odom -> base_link`; `map -> odom` once localized |
| `ground_truth` | `nav_msgs/Odometry` | out | true pose in `map` (evaluation) |
| `map_pose` | `geometry_msgs/PoseStamped` | out | the pose the robot believes, `map -> odom -> base_link` |
| `collisions` | `std_msgs/Int32` | out | simulation steps a wall stopped the robot |

Parameters: `map_dir` (required), `mode` (`visloc`, `odometry` or
`ground_truth`: where `map -> odom` comes from), `world_seed`, `start_x`,
`start_y`, `start_yaw`, `extra_box` (`x0,y0,x1,y1,height`, an obstacle the
map lacks), `rate_hz` (20), `camera_rate_hz` (5), `cmd_timeout_s` (0.5),
`record` (a CSV of true and believed poses), and the frame names. Stamps
are wall-clock time, so run Nav2 with `use_sim_time: false`.

## Tests

```sh
cargo test                 # everything below
cargo test --lib           # message CDR layouts, image encodings, stereo/IMU sync, params, queue
cargo test --test core_pipeline   # cores end to end, no DDS
cargo test --test dds_nodes       # node binaries over real RTPS/DDS
```

* `core_pipeline` drives the transport-agnostic cores synchronously. It
  feeds 30 synthetic 752x480 stereo frames plus 200 Hz static IMU through
  `VioInputs` and `VioCore` with the EuRoC calibration/config, and checks
  every frame yields a pose, the drift stays under 0.5 m and gravity
  alignment is correct. It also localizes a rendered query against a
  synthetic three-depth-slab COLMAP map (written to disk and read back) and
  recovers the 0.16 m camera translation within 2 cm. With a config that
  takes a keyframe on every frame, it checks that the MargData-retaining
  stages give the lean path's estimates while emitting mapper packets, and
  runs a `MapperSession` over them to a final, full-frame corrected
  trajectory.
* `dds_nodes` spawns the real `visloc_vio_node` / `visloc_localize_node` /
  `visloc_map_localize_node` binaries on a private domain id, and drives
  them from a `ros2-client` test node with synthetic images, IMU and
  odometry. It asserts that `odom`/`pose`, `pose`/`inlier_count`/
  `/diagnostics`, and `/tf` (`map -> odom`) / `map_pose` arrive with sane
  content; the last against a saved map written from the ORB corners of a
  synthetic image, with a stationary odometry pose to recover, once with
  the map's extrinsics and once with `extrinsics tf` and a `base_link`
  camera offset published once on a transient-local `/tf_static`. The VIO
  node also runs with `mapper:=true`: `map -> odom` and `map_pose` must
  arrive, and after a SIGINT the node must exit cleanly having written the
  corrected trajectory. These tests need UDP multicast on loopback. They pass in an Ubuntu 24.04
  development container with no ROS installed. GitHub's `ubuntu-latest`
  runners are expected to work too, since `ros2-client`'s own CI runs
  equivalent loopback tests, but the CI job's first run is the
  confirmation.

## Limits (read before relying on this)

* **Tested with ROS 2 Jazzy and Lyrical on one host only**
  ([above](#tested-against-ros-2-jazzy)), RViz included (under Xvfb, Jazzy only). It
  has not been tested with Humble, several hosts on a real network, or live
  sensors. Please
  report results.
* VIO accuracy is the Basalt port's (see the root README's EuRoC results).
  The node adds no tuning. It has been run on synthetic data and on all
  eight EuRoC query sequences, replayed over DDS by a RustDDS player (MH_02)
  and played from a rosbag2, not on a live sensor.
* The VIO node's online mapper (`mapper:=true`) is tested on synthetic data
  only, and its output is not deterministic run to run
  ([above](#online-mapper-mappertrue)).
* `nav_msgs/Odometry` covariances are zero (unknown): the marginalized
  Basalt window does not expose a calibrated per-frame covariance.
* The localization covariance is a fixed, configurable diagonal, not an
  estimate.
* Localization extracts SIFT on the CPU per frame, which takes about a
  second per 320x240 image in the test profile. Expect a few Hz at best in
  `--release` at VGA, so the node keeps only the newest image. There is no
  tracking prior between frames.
* The default PnP minimal solver (DLT) needs non-coplanar landmarks.
  Real SfM maps are fine; a map of a single wall is not.
* The camera/IMU time offset is taken from the calibration
  (`cam_time_offset_ns`) and not estimated online.
* `visloc_map_localize_node` needs gravity-aligned odometry (z up), as a
  VIO provides. Planar wheel odometry qualifies on level floors only; on a
  ramp its missing pitch and height change are errors the correction can
  only remove at fixes. It has been tested with simulated wheel odometry and
  with a real robot's on a level office floor ([above](#on-a-ground-robot)).
  A RustDDS reader sometimes never receives a transient-local
  `/tf_static` writer's transforms (about 2% of readers started alongside
  freshly started publishers, in a test); both nodes then subscribe again,
  5 s after the first subscription and with doubling waits, up to six
  times, while a transform they need is missing
  (`examples/tf_static_probe.rs` reproduces it). Camera extrinsics come from the
  map or from `/tf_static`, which is read as static: a camera that moves
  on the robot (pan-tilt) is not supported. Its map is the stereo-inertial SLAM's (ORB),
  not a COLMAP/SIFT model. The correction is a filtered yaw + translation
  offset, not a joint optimization with the VIO, so the pose error grows
  between fixes where the map does not cover the route.
