# Changelog

All notable changes to `visloc-rs` will be documented here.

## Unreleased

### Breaking changes

- `visloc-basalt`'s `DirectKltConfig` has a new public field,
  `hold_to_first_patch`; code that writes out every field must add it (`false`
  is off).
- `visloc-basalt`'s `OutlierFilter` has a new public field,
  `screen_new_landmarks`; code that writes out every field must add it
  (`0` is off).
- New public fields: Basalt VIO's `EstimatorConfig::rest_prior` and
  `WindowProblem::rest_prior`. Code that writes out every field must add
  `rest_prior: None`.
- `visloc-basalt`'s `OnlineMapperConfig` has a new public field,
  `match_recent_keyframes`; code that writes out every field must add it
  (`0` is off).
- `visloc_gsplat_train::dual_fisheye::extract_dual_fisheye_frames` takes the
  lenses as `VideoLens` instead of `InsvLens`: wrap them in
  `VideoLens::Insta360`, or read them with `read_video_lenses`.
- `cu-visloc`: `ThreadedVio::spawn` takes what to do when the estimator falls
  behind (`BasaltVioConfig::overload`), and `BasaltVioConfig` and
  `VioCounters` have new public fields.
- `visloc_gsplat_train`'s `PhotoSfmConfig` has a new public field,
  `exact_cpu_match` (`false` is the new default, below), and
  `lens_distortion` (`true` is the new default, below); `visloc_slam`'s
  `PipelineOptions` has `ba_final_refine_lens`.
- New public fields: `visloc-map-localize`'s `MapLocalizeOptions::integrity` and
  `consistency` and `Fix::integrity`, and `OdomCorrectionConfig`'s
  `chi2_*` fields. Code that writes out every field must add them; the defaults
  change nothing.

- `visloc-gsplat-render`'s GPU buffers belong to their owner now
  (`OwnedBuffer`): dropping a `Renderer`, `RadixSorter` or `PrefixScanner`
  frees them even if a clone of a handle is left, `SortBuffers`' fields are
  `OwnedBuffer`s and `GpuScene::from_buffers` takes them.

### Added

- `config.optical_flow_hold_to_first_patch` (Basalt VIO, off by default): after
  the frame-to-frame search, each track's first patch is fitted again to the new
  image, turned and scaled as seen now, so that long tracks do not slide off
  their points. On a simulated flight of three drones through a city (4 minutes),
  the VIO's mean position error goes from 0.14, 0.16 and 0.35 m to 0.08, 0.14 and
  0.11 m; on a second flight, which the fit's limits were not chosen on, from 0.23,
  0.24 and 0.24 m to 0.10, 0.17 and 0.16 m. Not yet measured on real images.
- Loading a saved Basalt map checks it against its own images
  (`visloc_basalt::mapper::map_reprojection`, `SavedBasaltMap::problem`) and warns when
  its landmarks do not reproject onto their observations, as in maps saved with the
  wrong lens described under Fixed. `visloc_map_localize_node` repeats the warning on
  `/diagnostics` (`map_problem`). Localization itself is unchanged.
- Room map (`docs/room_map.md`): `visloc_objects::RoomMapper` turns poses,
  feature tracks and named boxes of a walk through a room into the things in
  it, each once, with place and size; `examples/objects_room_map.rs` runs it
  on a recording and `bindings/room-web` in a phone's browser, at `/room/`.

- `gsplat_photos` solves the photos' lens distortion. Photos as the camera
  wrote them were solved as if their lens had none: on eight ETH3D scenes the
  mean AUC@1° goes from 1.2 to 70.0 (COLMAP 4.2.1's defaults: 26.7;
  docs/eth3d_auc_benchmark.md). The working images of a lens that bends them
  by more than half a pixel are undistorted, so `sparse/0` and the training
  cameras stay pinhole. `--no-lens-distortion` solves as before. In
  `visloc_slam`, the mapper option is `PipelineOptions::ba_final_refine_lens`.
- The browser SfM page solves the photos' lens distortion too where the photos
  show one, and undistorts them for the splat and the dense points. Eight
  ETH3D scenes as the camera wrote them, at the page's 800 px, go from a mean
  AUC@1° of 0.7 to 34.6; undistorted ones stay as they were or better.
- The store map's page is made for real phones: iPhones run a smaller product
  detector on the CPU with half the memory, loaded only to film; the page says
  how much of the shelf in view is on the map, stops and asks to go back when
  nothing is in view for 1.5 s, says what a failed walk lacked, and after a
  crash what happened (`docs/store_map.md`).
- `gsplat_photos --cpu` matches photos 5 to 10 times faster: descriptors are
  compared within the cells of a codebook shared by all photos
  (`visloc_vision::matching::CellCodebook`) instead of all with all. From
  photos to camera poses on 4 cores without a GPU, nine ETH3D scenes take
  280 s instead of 1,087 s; COLMAP 4.2.1 takes 713 s at a similar accuracy
  (docs/eth3d_auc_benchmark.md, "Without a GPU"). 1 to 4% of the matches
  differ; `--exact-match` compares everything as before.
- `visloc doctor` on a COLMAP project says why photos were left out: reads
  `database.db` and `sparse/` without COLMAP, also as nerfstudio and the 3DGS
  reference code lay them out. Tells photos that were never compared from
  photos that do not overlap, names the gap to fill, and warns when `sparse/0`
  is not the model to use. For a video that fell into pieces it lists where it
  broke, and it tells a focal length that hardly any lens has
  (docs/doctor.md).
- `config.vio_screen_new_landmarks` (Basalt VIO, off by default): at a keyframe
  that still sees at least this many landmarks, the new ones enter the solve
  only after the outlier filter has tested them.
- `config.vio_init_rest_tilt_weight` and `config.vio_init_rest_velocity_weight`
  (off): with `vio_init_static_bias`, after a start at rest, hold the first
  roll, pitch and velocity to what the rest gives. Upstream's prior leaves
  them free, and at a simulated drone's take-off the first frames tilted the
  VIO by up to 3.5 degrees; with both it is 0.02.
- **DJI Osmo 360 videos** (docs/osmo360.md): `gsplat_photos --osv VIDEO.OSV`
  reconstructs the raw `.OSV` as `--insv` does an Insta360's, from the lens
  calibration in its metadata (`visloc_io::osv`). Tested on one 1920 px
  recording: all 400 faces of 40 frames register, and the refined lenses are
  within 0.2% of the factory's focal lengths. `--imu VIDEO.OSV` also scales
  the model to metres; experimental, with no ground truth to check it against.
- `gsplat_photos --masks` and `--camera-mask` work with `--insv` and `--osv`:
  the masks are of the dual-fisheye frames, and each lens face takes its part
  through the lens.
- `gsplat_photos --mask-people MODEL.onnx` (feature `people`) masks the people
  in photos and videos, and the bags with them, with an RF-DETR Seg model
  through ONNX Runtime (`visloc_objects::PeopleSegmenter`,
  docs/photos_to_splat.md). No model is bundled.
- `gsplat_cpu_train --alpha-mask`, as `gsplat_train`'s: leaves the pixels
  those masks hide out of the loss and the eval PSNR
  (`TrainView::with_mask`).
- Copper VIO tasks: `lossless: true` estimates every frame of a recording even
  with `threaded: true`, and the counters have the dropped frames and the age
  of the pose.

- Integrity monitoring of map localizations, opt-in and experimental
  (`visloc_localization::pose_integrity`, `IntegrityGate`, `position_nis`):
  each PnP fix's covariance from its inliers' reprojection Jacobians, its
  least determined direction (Zhang & Singh's degeneracy analysis), the
  global chi-square residual test and data snooping of least-squares RAIM,
  and a slope-based horizontal protection level.
  `visloc_map_localize_node -p integrity:=true` reports them on `diagnostics`;
  `integrity_residual_test`, `integrity_max_position_stddev_m`,
  `integrity_max_rotation_stddev_deg` and `integrity_max_protection_level_m`
  turn down the fixes that fail them, and `integrity_covariance` publishes the
  covariance on `map_fix`. Checked on synthetic data (the covariance matches
  Monte Carlo within 0.8-1.25 per axis; the protection level bounds every
  undetected single-inlier fault tried); not yet measured on real data. See
  docs/localization_integrity.md.

- Localization integrity measured on EuRoC (MH_02-MH_05 in an MH_01 map, CPU):
  the keypoint-only covariance is ~3x too optimistic (NEES mean 51), so
  `PoseIntegrityConfig::map_position_stddev_m` (`-p integrity_map_stddev_m`) adds the
  map's own error; 1 cm gives 79 / 94 / 97% coverage at 68 / 95 / 99% on MH_02. The
  residual test does not catch wrong fixes there (passes 99.9%, 2 m errors included); the
  predicted stddev ranks the error better than the inlier count. On top of the default
  30 inliers, `integrity_max_position_stddev_m 0.025` never worsens the worst case on
  MH_02-05 and halves it on MH_03 (19.0 -> 10.3 cm) and MH_05 (21.6 -> 10.6 cm), for
  0-24% of the fixes; a stddev gate in place of the inlier count (2 cm, scanned on
  MH_02/03) drops a third of the fixes on the held-out MH_04/05. Opt-in. `map_fix_integrity_eval` and
  `scripts/evaluate_fix_integrity.py` reproduce it.

- Sequential consistency check (`visloc_localization::ChiSquareCusum`, Page's CUSUM on a
  variance change of chi-square statistics; `MapLocalizeOptions::consistency`;
  `visloc_map_localize_node -p consistency:=true` with `integrity:=true`): each full fix's
  NIS against the odometry feeds the CUSUM, which raises an alarm after a run of fixes
  that are each only somewhat inconsistent; `consistency_recover` also asks the VIO to
  reset. Monte Carlo: no alarm in 400,000 consistent fixes; innovations twice their
  covariance alarm after 5.8 fixes, 1.4 times after 32, where 3 rejections in a row
  fired 3 times in 20,000. `OdomCorrection::last_nis` is now reported for every fix with
  a covariance, gate on or off. Opt-in.

- `basalt_euroc_localize_demo --integrity-map-stddev-m M`: each full fix's integrity
  covariance goes to the correction (map poses byte-identical without a gate) and its NIS,
  innovation and travel to `fix_nis.csv`; `--fix-chi2-gate P`, `--fix-chi2-sigma
  M,PER_M,YAW_DEG,YAW_PER_M_DEG`, `--consistency` and `--integrity-max-stddev-cm` turn on
  the correction's chi-square gate, its spread, the CUSUM and a stddev gate. Measured with
  stereo VIO on EuRoC MH_02-05: the default spread is ~6x too wide in stddev (NIS mean
  0.1-0.5, the gate never fires); fitted to MH_02/03 innovations and rounded up to
  0.005,0.03,0.1,0.25 the fixes the gate turns down are 7-11 cm off (median; kept ones 1.1-1.3 cm), MH_03
  map-pose RMSE 5.20 -> 5.10 cm, others within 0.06 cm; the CUSUM gives no alarm in 799
  fixes and catches fixes 3x noisier than they claim in 4-6 fixes (injected, open loop).
  The 2.5 cm stddev gate hurts with VIO (MH_03 5.20 -> 5.63 cm): fewer fixes. Defaults
  unchanged. See docs/localization_integrity.md.

- `scripts/make_euroc_faults.py`: EuRoC sequences with a camera-IMU clock offset (whole
  run or from a given point) and calibrations with a rotated camera-IMU extrinsic. Run
  through the VIO and the map on MH_02 / MH_03, the fixes' NIS rises with every fault
  (mean 1.6-1.8 healthy, 3.8-5.1 at 30 ms, 7.3-8.5 at 3 deg; 1.0 -> 4.4-5.2 at a mid-run
  onset); the recommended CUSUM alarms on the gross ones (3 deg: 14-42 alarms) but 22-55 s
  after a mid-run 30 ms onset, and a CUSUM twice as sensitive takes 4.3-4.5 s at 6 false
  alarms in 8.4 min of healthy flight. A moderate fault (10 ms, 1 deg) gives the NIS of a
  hard but healthy flight (MH_05). The gate does not reduce the error of a wrong
  calibration (at most 0.3 cm RMSE).

- `basalt_euroc_localize_demo --vio-health FILE` (measurement only) and
  `scripts/evaluate_vio_health.py`: the VIO's own health per frame. On EuRoC the
  optimizer's rotation correction to the IMU prediction rises 2x with a 10 ms clock offset
  and 6x with 30 ms, and the accelerometer bias 3x with a 1 deg extrinsic error and 10x
  with 3 deg, while a hard healthy flight (MH_05, NIS as high as a 30 ms fault) stays
  normal. Rolling medians against 1.5x the healthy MH_02/03 maximum over 30 s flag every
  fault and neither held-out healthy flight; 2x over 5 s flags a mid-run 30 ms offset in
  4-5 s (the CUSUM: 22-55 s). Thresholds are per platform.

- `visloc_vio_node -p imu_gap_reset_s:=S`: a frame whose IMU interval spans a step between
  samples longer than S (an outage with no frame inside it) resets the estimator instead of
  being integrated across it on one held sample; announced on `odom_reset`. With the
  cameras and IMU out together for 0.5 s on MH_03 / MH_04, the odometry otherwise jumped by
  up to 0.09 / 0.30 m with no sign; with the reset the segments between outages are as
  accurate as without it (0.035 / 0.064 m against 0.037 / 0.056 m). Off by default.

- `visloc_vio_node -p imu_wait_queue:=N` (`VioInputs::with_imu_wait_frames`): frames that
  wait for the IMU through a dropout are kept, up to N, instead of dropped. The default
  one-frame drop-oldest queue dropped them, leaving one IMU interval across the dropout held
  on a single sample. On MH_03 over DDS, three 0.5 s / 1.0 s IMU dropouts cost 0.249 /
  0.822 m ATE with drop-oldest and nothing with N = 40 (0.068 m; healthy 0.072).
  `scripts/make_euroc_faults.py imu-drop [--with-cameras]` makes such dropouts offline.
  Weakening or interpolating the IMU link across the gap instead was tried and did not
  help (documented). Off by default.

- Sensor watchdog: `visloc_vio_node -p sensor_watchdog:=true`
  (`visloc_ros2::sensor_watchdog`) reports camera and IMU gaps (relative to each stream's
  median period), stamp jumps and stamps running backwards, silent streams and camera stamps
  off the IMU's clock, on `/diagnostics` and once each in the log. `euroc_dds_replay` gains
  `--drop STREAM,FROM,FOR` and `--jump STREAM,AT,BY` to inject them. On MH_03 replayed over
  DDS: no event while healthy; each injected fault reported as it happened. Without it, a
  0.5 s IMU dropout moved the VIO 0.19 m (up to 0.75 m in the next 20 s) with no other sign
  (see `imu_wait_queue` above), and a
  2 s camera clock jump stopped the VIO silently. Off by default.

- VIO health bounds calibrated on a second platform, TUM-VI (handheld, BMI160): bounds from
  healthy room1 / room2 flag no frame of held-out room3 / room4, and every injected clock
  offset and extrinsic rotation there (mid-run 30 ms offset: 13-17 s slow, 4-6 s fast).
  EuRoC's slow accelerometer-bias bound flags 10-14% of healthy TUM-VI frames, so the bounds
  are per platform. `scripts/evaluate_vio_health.py --limits CLOCK_DEG,BIAS` applies fixed
  bounds. On long runs (TUM-VI magistrale1 / 3, 13 / 8 min): the rotation-correction
  checks never flag healthy frames and catch a clock offset 9.6 min in after 3.2 s; the
  accelerometer bias shows no drift but a 50 s healthy episode that a 30 s median cannot tell
  from a 1° extrinsic. A 120 s slow window with bounds from a long run can (held-out 1°
  extrinsic flagged from 238 s, nothing healthy flagged). Outdoors (TUM-VI outdoors4 / 8,
  12 / 14 min), the rotation-correction checks still flag no healthy frame and catch a
  30 ms clock offset after 2.8 / 3.4 s, but the healthy accelerometer-bias estimate rises
  to 0.24-1.2 m/s², as high as with a 1° extrinsic: outdoors, leave the bias bounds off.
  See docs/localization_integrity.md.

- `scripts/newer_college_to_euroc.py`: Newer College (2021, Alphasense) in the EuRoC
  layout, for outdoor VIO with ground truth over the whole walk. `bag` streams the
  sequence's ROS bags (mostly LiDAR, not stored) and keeps the front stereo pair, the IMU
  and the ground truth moved to the IMU frame; `calib` refits Kalibr's pinhole-equidistant
  cameras with the double-sphere model (RMS 0.02 / 0.03 px on collection 1:
  `configs/basalt/newer_college/collection1_ds_calib.json`). `scripts/rosbag_stream.py`
  holds the streaming bag reader (plain, bz2 and lz4 chunks; resume over HTTP).

- `scripts/tumvi_imu_temperature.py SEQUENCE OUT.csv`: the BMI160 temperature of a TUM-VI
  sequence, which only its ROS bags carry (in `/imu0`'s `orientation_covariance[1]`; the
  EuRoC export has no temperature column). The bag is streamed, not stored, and a dropped
  connection resumes from the last record read. On outdoors4 / outdoors8 the IMU cooled by
  19 / 15 °C outside; the gyroscope bias estimate followed it (r = −0.79 / −0.81), the
  accelerometer-bias estimate did not consistently (r = −0.66 / +0.06), and magistrale1's
  indoor bias episode came at a steady 31 °C.

- Outdoor VIO with ground truth (Newer College quad-easy, 3 min, and park, 26 min / 2.4 km):
  ATE 0.79 m and 3.39 m. The accelerometer-bias estimate matched the bias solved from the
  ground truth within 0.07 m/s² (vertical within 0.01) and stayed at 0.08-0.12 m/s² over the
  whole park walk. The rotation-correction check with TUM-VI's bounds flagged no healthy
  frame and caught a 30 ms clock offset after 4.0 s. The bias norm differed by 0.13 m/s²
  between two days of the same unit, more than a 1° extrinsic adds (0.08).

- `basalt_euroc_online_slam_demo --match-recent-keyframes N`
  (`OnlineMapperConfig::match_recent_keyframes`, default 0 = off): also matches each
  keyframe with the N before it, whatever their BoW score. In the Depot warehouse the
  mapper skipped most consecutive keyframes in front of bricks and racks, and 27% of the
  saved map's images had no landmark; with N = 2 none, and the trajectory RMSE fell from
  7.4 to 5.1 cm. Building took 519 s instead of 194 s, longer than the drive. With that map
  and looser localization settings (`gz/nav.launch.py`'s new `localize_args`), the longest
  distance without a map fix fell from 14.5 m to 0.1 m, and two robots that drove 4.5 m
  blind found their pose again within 0.7 s of seeing (docs/navigation.md).

- `visloc_stop_gate_node`: a gate between the navigation stack's `cmd_vel` and the base
  that stops the robot on `vio_uncertainty`'s ERROR, slows it on `vio_degeneracy`'s WARN,
  optionally stops it some distance after the last map fix, and drives on once all is
  well. It stands when a status is silent. In Gazebo with Nav2 and 3 to 5% of the cameras'
  view left, the robot stopped after 0.3 to 1.2 m instead of driving 4.4 m blind, with no
  stop in clear view (docs/navigation.md). In the Depot warehouse a robot without it ended
  2.0 m from a goal that Nav2 reported as reached; with it, 0.16 m. `gz/camera_blackout.py --keep` blocks part of
  the view, and `gz/nav.launch.py` takes `stop_gate:=true`.

- The VIO's own covariance: `BasaltVioEstimator::state_covariance` (newest state, and the
  motion since the window's oldest frame, from the window's prior, IMU links and
  landmarks) and `basalt_euroc_vio_demo --covariance FILE`; read-only, about 3.5 ms a
  frame. `scripts/evaluate_vio_covariance.py` scores it against ground truth: the error is
  3 to 9 times the claimed sigma, so it is no error bar in metres. The velocity's sigma
  above 0.03 m/s flags all three losses of view tried, 1 to 2 s in, and after start-up
  nothing in eight healthy Newer College and TUM-VI runs. Online, opt-in:
  `visloc_vio_node -p vio_uncertainty:=true -p vio_uncertainty_max_velocity_stddev_m_s:=0.03`
  reports ERROR on `/diagnostics`, after `vio_degeneracy`'s earlier WARN. See
  docs/localization_integrity.md.

- VIO degeneracy, opt-in and experimental (`visloc_localization::vio_degeneracy`;
  `basalt_euroc_vio_demo --degeneracy FILE`): per frame, the information the newest
  frame's bearings to the window's landmarks give its body pose, with Zhang & Singh's
  smallest eigenvalue, the position's largest one-sigma (rotation marginalized or held)
  and its body axis. On Newer College, with a bound of 2.5 cm from healthy quad-easy:
  a 20 s view cut to the top 12% of each image is flagged 0.53 s in, 6 s before the
  drift leaves its healthy range (2 s drift 0.06 -> 0.27 m, ATE 0.79 -> 1.15 m); a cut
  to 30% that did not hurt the VIO is mostly not flagged; stairs / quad-hard / maths-hard
  are flagged on 3.4 / 0.3 / 1.6% of frames, and the rank correlation with the drift is
  only +0.10 to +0.27. The reported axis did not point along the drift. Also the
  collection 3 (maths institute) calibration. See docs/localization_integrity.md.
  `visloc_vio_node -p vio_degeneracy:=true -p vio_degeneracy_max_position_stddev_m:=B`
  reports it on `/diagnostics` (WARN while the 1 s median is above `B`); replayed online,
  the 12% blockage raised one WARN from 0.53 s in to 0.6 s after, the healthy walk none.
  With the same bound on a second rig, TUM-VI slides1 and slides2 (a real loss of view, in
  a dark tube slide) are flagged on every frame of the slide and nowhere else.

- The `--vio-health` log of `basalt_euroc_vio_demo` and `basalt_euroc_localize_demo` ends
  with six more columns: the accelerometer bias (IMU frame) and the velocity (world
  frame) as vectors, to compare with a ground truth. The earlier columns are unchanged.

- `basalt_euroc_vio_demo --vio-health FILE`: the per-frame VIO health log of
  `basalt_euroc_localize_demo`, without a map. `scripts/tumvi_fetch.py` fetches every
  TUM-VI sequence, not only the rooms.

- VIO health online: `visloc_localization::VioHealthMonitor` (rolling medians per check:
  window, warm-up, bounds) and `visloc_vio_node -p vio_health:=true` with
  `vio_health_max_rotation_correction_deg` / `vio_health_max_accel_bias` (slow check, 30 s)
  and the `vio_health_fast_*` bounds (5 s): WARN on `/diagnostics` naming the likely cause
  (clock offset or extrinsic), and a log line when a check starts flagging or has been back
  within bounds for a whole window. `VioEstimate::rotation_correction_deg` is new. Replayed
  over DDS with EuRoC's bounds: a mid-run 30 ms clock offset on MH_03 flagged 4.7 s (fast)
  and 15.5 s (slow) after the onset; healthy MH_03 and MH_04 never flagged. Off by default.

- `OdomCorrectionConfig::chi2_gate_probability` (`OdomCorrection::add_fix_with_covariance`,
  `visloc_map_localize_node -p fix_chi2_gate:=P` with `integrity:=true`): a fix with a
  covariance is gated against the odometry by a chi-square test of its position and yaw
  innovation (its covariance plus the correction's own, which grows with travel) instead
  of the metre / degree gate, and the offset weighs each fix by its information. Opt-in;
  without covariances the outputs are bit-identical. Synthetic, 40% of fixes poorly
  determined along one axis: offset RMS 8-13 mm -> 2.7-3.9 mm, all of it from the
  weighting (an ablation of the gate gives the same). See
  docs/localization_integrity.md.

### Changed

- Copper VIO tasks with `threaded: true` go on with the newest frame when the
  estimator falls behind, instead of working through up to four old ones, and
  hand over each pose at once. On three recordings at half the test machine's
  speed the pose was 0.14 to 0.18 s old (median), not 0.47 to 0.62 s.
  The queues to and from the estimator's thread are bounded (#701).
- `configs/basalt/variants/accurate_imu/config.json` trusts slightly wrong
  points less (`vio_obs_huber_thresh` 0.15 px, points over 1.5 px removed),
  sets the two weights above and holds the accelerometer's bias to 3e-4 m/s^2.
  Replaying a simulated flight of three drones for 250 s, the VIO's mean error
  falls from 0.32 to 0.15 m, at the same speed. The pixel limits suit drawn
  images; a real camera may need wider ones.

### Fixed

- Browser splats (the site's `slam/` and `sfm/`) on an iPhone could end in "No
  splat: no gaussians to write": Safari 26 does not compile shaders that call
  `atomicCompareExchangeWeak`, so the backward pass did nothing and every
  gaussian faded and was pruned. The backward pass without subgroups now adds
  with `atomicExchange`. An iPhone now trains 59,806 gaussians
  from 58 photos in 30 s.
- Browser splats stop with the name of a shader the browser cannot build, and
  its message, instead of training on to nothing
  (`visloc_gsplat_render::KernelWatch`, `gpu::kernel_failure`), and as soon as
  no gaussians are left.
- Browser splats free the GPU memory of every buffer they replace. wgpu leaves
  that to the JavaScript garbage collector, and each refinement or added
  keyframe left at least 16 MB behind (17 MB grew to 224 MB over a 300-step
  synthetic run; now 34 MB at most). An iPhone 17 that stopped with
  "Unreachable code should not be executed" now finishes. A
  rebuilt renderer also reuses its compiled shaders, and the preview's GPU
  device goes when the final run starts.
- The `slam/` page says what a panic in the splat trainer was about instead of
  "Unreachable code should not be executed".
- `visloc-basalt`'s online mapper puts its map back at the VIO's first
  keyframe after every optimization. Bundle adjustment leaves the map's
  position and yaw free, and one nearly degenerate point could make a solve
  move the whole map, its shape unchanged, by tens of metres (254 m in a
  simulated drone flight).
- Maps saved by `basalt_euroc_online_slam_demo --save-map` from a Double Sphere camera
  with `ξ != 0` (TUM-VI, Newer College; not EuRoC's calibration here) had a wrong lens:
  `fit_opencv_fisheye` kept the focal length instead of dividing it by `1 + ξ`, up to
  8.7 px off. Localizing TUM-VI's room2 to room4 in room1's map, the median fix error
  falls from 27-31 cm to 1.0-1.1 cm, and 1.7 to 2.8 times as many images localize. Save such maps
  again (docs/basalt_map_localization.md).
- Floor plan page (`/plan/`): pointed at a curtain or a bare wall, with nothing
  to follow, the position ran off for metres on the motion sensors alone. After
  a second it now stops where it last saw something and asks to go back there.
  With 8 blank seconds put into six real walks, the position was 0.2 to 2.2 m
  off afterwards, not 1.6 to 4.9 m. Walls are no longer drawn from such poses
  (`Watchdog::max_blind_s`, `setWatchdog({ maxBlindSeconds })`).
- Browser VIO: turning the phone while tracking starts over no longer turns
  everything after it: the restarted estimate faces where the gyroscope says.
- Browser VIO (`bindings/wasm`): bad new points no longer make the pose jump at
  keyframes and back (`vio_screen_new_landmarks`, 40), which made the path in
  the simulator's crowded street 16 % too long; now 4 %.
- Browser VIO (`bindings/wasm`): the gyroscope is also trusted more while a hand
  only sways the phone, where points slightly off tilted the estimate and made
  it too fast. Its noise now shrinks with the cube of the shaking. With the
  camera's clock 30 ms off, slow walks get worse.
- Basalt VIO, `config.vio_init_static_bias`: the first prior took the biases
  measured at rest off twice, so the first solve pulled them to twice their
  value, and a high `vio_init_ba_weight` or `vio_init_bg_weight` kept them
  there. Without the option the biases start at zero and nothing changes.
- The metric scale from an IMU (`visloc_slam::estimate_imu_scale`,
  `gsplat_photos --insv` and `--imu`) failed with "only 0 registered frames"
  when the photos were more than three video frames apart, as with the default
  `--frame-step 10`.

## 0.7.0 - 2026-12-26

### Breaking changes

- The Copper integration moved from `copper/visloc-copper` to
  `copper/cu-visloc`. Update Cargo dependencies from `visloc-copper` to
  `cu-visloc` and Rust imports and RON task paths from `visloc_copper::`
  to `cu_visloc::`.
- wgpu 31 (from 30) for the GPU renderer, SIFT, MVS and bundle adjustment
  crates and the browser bindings: code passing `wgpu` types to them must
  use wgpu 31.
- New public fields: code that writes out every field of these structs must
  add them, or end with `..Default::default()` where the type has it.
  - Settings: `StereoVoFrontendConfig` (`motion_prior_pnp*`),
    `VoLoopClosureConfig` (`sequential_edge_sigmas`),
    `colmap_incremental::PipelineOptions` (`position_priors`),
    `PoseGraphConfig` (`max_loop_tilt`, `max_loop_yaw`, `loop_sigma_scale`,
    `prior_sigma_scale`) and `OutlierFilter` (`sparse_landmarks`,
    `sparse_threshold_px`).
  - Results: `StereoVoPairDiagnostics` (`motion_prior_rescued`),
    `VoLoopClosureResult` (`loop_edge_informations`) and
    `PoseGraphSolution` (`priors_used`, `priors_dropped`).
- `visloc_mvs`'s `WorkspaceError` has a new variant, `ImageCount`: a `match`
  over all of them needs an arm for it.

### Added

- `visloc doctor` (new crate `visloc-doctor`): finds out why a camera + IMU
  recording does not work with SLAM, without running any. It checks
  timestamps, gaps, units, images and noise values, and compares the
  rotation the images show with the gyroscope's to find an inverted or
  permuted camera-IMU rotation, a time offset, a left-handed or wrongly
  scaled gyroscope and a wrong focal length. Reads rosbag2 files (MCAP and
  sqlite3) without ROS and EuRoC-layout recordings, with their
  `camera_info`, their `sensor.yaml` or Kalibr results; `--json` for scripts
  ([docs/doctor.md](docs/doctor.md)).
- `config.vio_double_precision` (off): solve the Basalt VIO window in double
  precision, and `configs/basalt/variants/accurate_imu/config.json`, which
  sets it with a lighter damping for an IMU far better than EuRoC's. With the
  EuRoC config such an IMU's true noise made the VIO worse (0.31 to 6.25 m on
  three simulated drone flights), because the solver stopped far from the
  solution; with this one the error is 0.21 m. The config also starts the
  biases at their mean at rest and holds them to its precision.
- `basalt_vio_stream_server` honours `config.vio_init_accel_average_s`: it
  levels the first pose with the mean of the IMU samples sent in that many
  seconds up to the first frame. It was ignored there.
- `basalt_vio_stream_server --static-hold`: hold the VIO still until the IMU
  first shows motion. Without it the first window's velocity is free, and over
  a plain ground next to the camera the VIO was up to 0.5 m and 13 degrees off
  for its first half second; a loop to one of those keyframes later turned a
  flight's whole trajectory by 0.66 degrees.
- `PoseGraphConfig::loop_sigma_scale` and `basalt_vio_stream_server
  --loop-sigma-scale S`: weight a pose graph loop as if its noise were S
  times its own, with the same outlier gate. Loops of one keyframe share
  their errors, and a few of them could move the pose by most of a metre.
- `PoseGraphConfig::max_loop_tilt` and `basalt_vio_stream_server --loop-tilt
  DEG` (off): leave out a loop whose rotation is off the VIO's by more than
  this in roll and pitch, which gravity keeps from drifting. On three recorded
  simulated flights 0.2 degrees takes the mean error from 0.44 to 0.42, 0.38
  to 0.33 and 0.28 to 0.23 m.
- `PoseGraphConfig::max_loop_yaw` and `basalt_vio_stream_server --loop-yaw
  DEG` (off): leave out a loop whose yaw change is off the VIO's by more than
  this, and `--odometry-yaw-sigma DEG` (0.2): how far the pose graph lets the
  VIO turn between two keyframes. For a VIO that drifts less in yaw than a
  loop is off: on a simulated flight where it was 0.02 degrees off, loops
  about 1 degree off turned the pose by 0.6, 1.7 m by the end.
- Browser VIO (`bindings/wasm`, the site's `slam/`): **Splat** trains a
  Gaussian splat of what the camera films, live on the tracker's keyframes
  and then afresh on their refined path, without an SfM. For it:
  - `visloc_sfm_web::live` refines a tracked path (ORB matches between
    keyframes that see the same place, bundle adjustment of poses, one focal
    factor and points), `visloc_sfm_web::capture` turns keyframes into
    training views and gaussians; `examples/live.rs` runs both natively.
  - **Train more** goes on with a finished splat (`SplatRun::pause` and
    `resume`, `Trainer::context`; `GpuContext` is `Clone`).
  - **Result card**, here and on the `sfm/` page: one picture of the splat,
    the device and what it took, to share, copy or save
    (`SplatRun::picture`).
  - The `slam/` page keeps the last finished splat in the browser and opens
    it again after a reload (`SplatRun::open`).
  - `Trainer::add_view`, `append`, `set_cameras` and `set_recent` grow a run
    while it trains.
- Browser SfM (`bindings/sfm-web`, the site's `sfm/`): **Make the Gaussian
  splat** trains a splat of the photos on the device, on WebGPU, for about a
  minute, showing it as it trains, and saves `.ply` and `.splat`. For it:
  - `Trainer::from_images` (images in memory), `step_async`,
    `render_async`, `scene_async`, `take_mean_loss_async` and
    `set_total_steps`; the blocking methods drive the same code.
  - A `trainer` feature of `visloc-gsplat-train`: the wgpu trainer without
    the rest of `gpu`, which also builds for wasm32.
  - `TrainConfig::quick_preset`, a schedule for hundreds to a few thousand
    steps.
  - A rasterizer backward pass without subgroup operations
    (`Renderer::set_portable_backward`), used where the device has none and
    in browsers, so training no longer needs the `SUBGROUP` feature (the
    geometry losses still do).
  - `visloc_gsplat_render::Present`, moved from `bindings/splat-web`.
- `visloc_mvs` orthophotos (and the browser SfM's) even out the photos'
  exposures and blend their coarse colours across the seams:
  `RasterOptions::balance_colours`, on by default. `Orthophoto::source` says
  which photo each pixel shows, and `Orthophoto::seam_step` measures the
  seams. See docs/web-wasm-sfm_plan.md §9.
- `basalt_vio_stream_server --match-quality Q`: the weakest corner `M`
  uses, as a share of the image's strongest, 0.01 by default. At 0.003 with
  `--match-depth 64`, views of dark paving under a skyline matched that
  had too few corners before.
- `basalt_vio_stream_server --match-inliers N`: the inliers `M` needs, 30
  by default. On images of facades with few corners 20 still place the
  camera to 0.3 m.
- Browser SfM: the photos' GPS fixes take part in the reconstruction. Above
  40 photos each is also matched with its 16 nearest, and the mapper's
  global bundle adjustments hold the cameras to their fixes: new
  `colmap_incremental::PipelineOptions::position_priors` (COLMAP's
  `use_prior_position`), `None` by default and then without effect. See
  docs/web-wasm-sfm_plan.md §9.
- Browser SfM (`bindings/sfm-web`, the site's `sfm/`): a dense step after
  the model. **Make the dense point cloud** runs `visloc-mvs`'s PatchMatch
  (ACMMP) on WebGPU in the worker, fuses the maps into a coloured cloud,
  draws it and saves `dense.ply`. For it, `visloc-mvs` gained
  `multi_scale_depth_maps_async` (and `geometric_pass_async`,
  `planar_prior_pass_async`) over an `AsyncEstimators` trait, non-blocking
  `GpuPatchMatch::estimate*_async`, `Workspace::from_images`,
  `parse_text_model` and `ply_bytes`; the blocking functions run the same
  code, and their results are unchanged. Prompted by WebSfM
  (arXiv:2612.31255); see docs/web-wasm-sfm_plan.md §9.
- DEM and orthophoto from a dense cloud: `visloc_mvs::raster` (`dem`,
  `orthophoto`, `GroundFrame`), in the browser SfM after the dense step
  (`dem.asc`, `dem.json`, `relief.png`, `ortho.png`) and in its native
  example (`photos --dense 640 --raster <dir>`). Photos with GPS fixes in
  their EXIF place them on the UTM grid in metres (`visloc_mvs::georef`),
  as GeoTIFFs (`dem.tif`, `ortho.tif`); without, they are in the model's
  units.
- `visloc_objects::store_map` and `examples/objects_store_map.rs`: a metric 3D
  map of a store's shelves and products from a phone's walk, from the browser
  demo's VIO (or a COLMAP model) and product boxes, with scripts for a virtual
  test store, scoring and a video (docs/store_map.md).
- `bindings/store-web`: "On the shelves", what stands where after a walk: every
  shelf from the front, facings, possible gaps, share of shelf, products at eye
  level, names read off the packages, and a CSV (docs/store_map.md). Takes the
  store's sales by product and lists candidates for more and for less room.
  Finished walks are kept in the browser and can be opened again.
- `visloc_objects::StoreMapper`, the same map built live from a tracker's
  frames and late, occasional detections, and `bindings/store-web`, a page
  that does it in a phone's browser.
- `scripts/floor_plan/arkit_home.py`: real rooms of ARKitScenes, with their
  motion samples, as phone recordings. Tuned on 11 of them and checked on 7
  others, `bindings/plan-web` now gives the VIO a third of the IMU noise:
  distances are off by half as much. It also starts over at 2 m/s instead
  of 3, so that a lost estimate is noticed sooner.
- `scripts/floor_plan/score_plan.py`: the overlap of a floor plan with the
  real room, from ARKitScenes' LiDAR mesh.
- `visloc_objects::FloorPlanner::agreement`: how much of a plan slightly other
  settings find too; `bindings/plan-web` warns when it is under 0.8. In tests
  with real rooms 10 of 12 badly wrong plans were found that way, with 10
  warnings in the 60 others.
- `bindings/plan-web`: no longer killed over and over on an iPhone, it is hoped:
  loads nothing heavy when the page opens, runs an 8-bit network (27 MB) with
  the runtime's smaller build where the CPU is used, uses the CPU on iPhones and
  iPads, and says when the page was killed the time before.
- `bindings/plan-web`: screens made anew. One button leads to your own room, by
  way of a page on how to film while the network loads; sizes show only once a
  room is done; a recording without a plan says what was missing and can be
  filmed again at once; errors say what to do. `?debug` shows the timings.
- `bindings/plan-web`: uses the phone's GPU for depth again. Its test map had
  moved with the second demo, so every phone fell back to the CPU, about 2 s a
  picture on an iPhone. The page now says why it is on the CPU, and what to
  do when only the bare ceiling is in view or the phone stands still.
- `bindings/plan-web`: type in the length of a wall you measured, and all walls
  are corrected; a second one across it corrects the two directions apart. In
  tests with real rooms one wall brought length times width from 6.2 to 3.2 %
  off (median).
- `bindings/plan-web`: a real living room (ARKitScenes) as a second demo, its
  plan drawn with the walls of a laser scan.
- `bindings/plan-web`: says while you walk what is still missing (floor,
  ceiling, walls not seen yet and the way to turn) and when a room is done;
  `visloc_objects::Room` has the stretches nobody looked at (`unseen`, `seen()`).
- `visloc_objects::FloorPlanner`: a home's rooms, areas, ceiling height and
  doors from a phone's walk, from the VIO and a single-image depth network;
  `examples/objects_floor_plan.rs`, scripts for a virtual test home, and
  `bindings/plan-web`, a page that does it in a phone's browser
  (docs/floor_plan.md).
- `photos_sfm` example in `gsplat-train`: photos to a COLMAP text model on the
  CPU.
- `gsplat_photos --video FILE`: a video in place of `--images`. ffmpeg
  samples it at `--video-fps` (or `--density low|medium|dense`: 1, 3 or 6
  frames a second) times `--sharpest-of` (default 3), and the sharpest
  frame of every `--sharpest-of` (variance of the Laplacian) is kept, so
  motion-blurred frames are passed over. Scores in
  `<out>/video_frames.txt`; `visloc_gsplat_train::video_frames`. See
  docs/photos_to_splat.md ("From a video").
- `visloc_web` takes a video as well as a photo folder, and opens its page
  in the default browser when started (`--no-open` to not).

- `StereoVoFrontendConfig::motion_prior_pnp` (example `--motion-prior-pnp`; off
  by default): when PnP consensus is weak, a constant-velocity challenger is
  solved on the correspondences near the predicted pose and replaces a
  consensus captured by a crossing vehicle; online BA filters those pairs by
  step consistency. `StereoVoPairDiagnostics` gains `motion_prior_rescued`,
  also a new column in `frontend_pair_diagnostics.csv`. With the accuracy
  profile in docs/kitti_multiseq_benchmark.md, APE against KITTI raw GPS/INS
  is 0.85 m on seq05 and 0.41 m on seq07 (benchmark configuration 1.55 and
  1.12 m); both sequences were used for tuning.

- `VoLoopClosureConfig::sequential_edge_sigmas` (example
  `--loop-sequential-sigmas <t_m>,<r_rad>`; benchmark script default
  `0.05,0.002`, `none` restores the old edges; library default unchanged):
  per-axis noise for the odometry edges of the loop-closure pose graph,
  which carried identity information and so let the solver absorb loop
  misclosure by bending headings. On fixed KITTI graphs (13 runs over
  00/05/06/07/09) the mean SE(3) ATE drops 2.06 → 1.80 m with no run worse
  by more than 3 mm, and seq06's 1.1–2.9 m swing between runs with the same
  odometry and loops becomes 0.9–1.0 m. `optimize_vo_loop_pose_graph` exposes
  the pose-graph stage on its own; every run writes the graph it solved to
  `loop_pose_graph.txt`, and `examples/vo_loop_pose_graph_replay.rs`
  re-solves one (docs/kitti_multiseq_benchmark.md).

- `scripts/make_companion_mask_gif.py` and
  `docs/assets/companion_mask_incrowd.gif`: on InCrowd-VI "Cafe exit" a
  companion walking alongside stops the VIO (31.8 m for 120 m walked), and
  a fixed mask over them gives back the whole walk (121.1 m). Passers-by
  are blurred. See docs/dynamic_obstacle_localization.md ("Winterthur HB").

- Browser VIO (`bindings/wasm`, the site's `slam/`): loop closure
  (`src/loops.rs`). Keyframes keep ORB descriptors at their landmarks and a
  bag of words; a place seen again is placed by P3P RANSAC, confirmed by
  the next keyframe, and the Basalt port's 4-DoF pose graph moves the path
  and the map points onto the loop. On the ADVIO sequences that come back
  to places, the path's gap at the revisits went from 4.21 to 1.62 m
  (advio-03), 2.80 to 1.58 m (advio-06) and 1.57 to 0.57 m (advio-13), with
  no false loops; the whole path's error did not always drop (README,
  "Loop closure"). `examples/advio.rs --loops` scores it. The map view
  gains "whole map", which frames the path and the map from above.
- Browser VIO (`bindings/wasm`, the site's `slam/`): the map view keeps
  the points the VIO has mapped, not only the window's: a landmark seen in
  two snapshots and within 12 m stays once it leaves the window
  (`Vio.landmarkIds`). About 3,600 points over the 60 s demo.
- Browser SfM (`bindings/sfm-web`, the site's `sfm/`): a video in, from a
  phone's camera too. Up to 40 frames, the sharpest of three moments in
  each share of the video, go through the same SfM; with no EXIF, the
  mapper starts from a phone's 27 mm. The page scrolls on phones, with the
  3D view below the panel. A video's frames are matched with their next 8
  and every 4th with every other 4th, not every pair: 54 s instead of 80 s
  for 38 frames (Pixel 7 emulation, CPU), all still placed.
- `obstacles_offline --map-static` and
  `scripts/evaluate_kitti_landmark_localization.py`: a map layer of every
  candidate the crop CNN does not call a vehicle or a person, and 2D ICP
  against the map where a drive comes back to a place. Over 800 revisits
  of the SemanticKITTI drives, from 2 m and 5 degrees off, 73 % end within
  0.5 m and 2 degrees with the static layer, 44 % with trees and poles
  alone (docs/object_pipeline_plan.md, Phase 6).
- `obstacles_offline --map FILE` (`visloc_objects::landmark_map`) and
  `scripts/evaluate_kitti_landmark_map.py`: a map of the trees and poles
  the verifiers accepted, one landmark per track seen often enough, near
  tracks merged. On the five SemanticKITTI drives: trees precision 0.58,
  recall 0.41; poles 0.56, 0.51; about 0.4 m from the true positions
  (docs/object_pipeline_plan.md, Phase 6).
- `obstacles_offline --verifier FILE` and `objects_verifier_eval --obstacles
  --save DIR`: the obstacle verifier at run time
  (`visloc_objects::ObstacleVerifier`), with the features moved to
  `visloc_objects::ObstacleFeatures`. Each row gets
  `<type>_probability,<type>_accepted`; on the five SemanticKITTI drives
  the verdicts match the evaluation's on all 87,675 candidates, at 0.2 ms a
  frame for two verifiers (docs/object_pipeline_plan.md, Phase 6).
- `scripts/train_crop_classifier.py --size N --channels C1,C2,...`: a
  smaller crop CNN. At 32 x 32 it is about 2.3 times faster in
  `obstacles_offline` (16 ms a frame on drive 06, one thread). Verifier
  F1 (nested, 06/07/09): offline within 0.01 of 64 x 64, online trees
  0.66 to 0.63, poles 0.53 to 0.56 (docs/object_pipeline_plan.md,
  Phase 6).
- `visloc_objects::CropClassifier` and `obstacles_offline --crop-classifier
  WEIGHTS`: the crop CNN in Rust, from weights that
  `scripts/train_crop_classifier.py --save-weights DIR` writes. On the five
  SemanticKITTI drives its `crop_*` columns match the script's on all
  87,675 candidates (within 1e-4); about 2.8 ms a crop on one thread. The
  weights stay out of the repository (docs/object_pipeline_plan.md,
  Phase 6).
- `objects_verifier_eval --crop-skip C1,C2`: leave `crop_*` classes out of
  the features. Without `other`, trees online (nested) go from F1 0.59 to
  0.66 on 06/07/09: drive 06's young trees stand on stakes the LiDAR calls
  `other`, a class the other drives' trees never have
  (docs/object_pipeline_plan.md, Phase 6).
- `scripts/train_crop_classifier.py --nested`: one more network per pair
  of drives, and one table per held drive, so the verifier's training
  drives carry no probabilities from networks that saw the held drive.
  Without that leak, the CNN's gain holds for poles (offline F1 0.50 to
  0.58 on 06/07/09) but roughly halves for trees offline (0.62 to 0.65)
  and is gone for trees online on 06/07/09 (docs/object_pipeline_plan.md,
  Phase 6).
- `objects_verifier_eval`: with `crop_*` columns, their mean over the
  track is a track feature too (over the frames so far with `--causal`).
  Offline it lifts trees on all five SemanticKITTI drives from F1 0.55 to
  0.58; online it adds nothing (docs/object_pipeline_plan.md, Phase 6).
- `scripts/train_crop_classifier.py`: a small CNN from each obstacle
  candidate's camera crop to the SemanticKITTI class of the LiDAR points in
  its footprint, leave one drive out, written as `crop_*` columns that
  `objects_verifier_eval --obstacles` takes as features. Trees: F1 0.62 to
  0.68 on 06/07/09, 0.44 to 0.55 on all five; poles 0.50 to 0.55
  (docs/object_pipeline_plan.md, Phase 6).
- A visual-inertial SLAM simulator in the browser
  (`bindings/wasm/web/sim/`, on GitHub Pages at `slam/sim/`): the wasm VIO
  on a virtual camera in a synthetic room with exact ground truth. Camera
  path, texture, image size, frame rate, field of view, IMU noise and
  camera-IMU time offset per run; speed, image noise, motion blur, gyro and
  accel bias and the watchdog live; shake, cover the lens, or drive the
  camera with the keys. Shows the tracked points, the landmarks, the drift,
  the 4-DoF ATE and the estimated against the true biases.
- `obstacles_offline --width-profile`: each box's width also 0.3-0.8,
  1.8-2.4 and 2.6-3.2 m above the ground (`width_low,width_upper,
  width_top`), used by `objects_verifier_eval --obstacles` when present. It
  does not help: pole F1 0.52 without, 0.51 with, on SemanticKITTI; the
  widths are as narrow on walls and hedges (docs/object_pipeline_plan.md,
  Phase 6).
- `scripts/render_landmarks_gif.py`: a GIF of one SemanticKITTI drive with
  the obstacle candidates, the ones the online verifier accepts as trees or
  poles, and where they fall against the labelled landmarks
  (docs/object_pipeline_plan.md, Phase 5).
- `PoseGraphConfig::prior_sigma_scale` and `basalt_vio_stream_server
  --prior-sigma-scale S`: weight a pose graph prior as if its sigmas were S
  times its own while still dropping it past three of its own, so a prior
  corrects most of a metre of drift over hundreds of tight VIO edges.
- `objects_verifier_eval --causal`: the track features see only the
  track up to each candidate, as a verifier running while the track grows.
  On SemanticKITTI trees the F1 goes from 0.62 to 0.61 and a tree is first
  accepted 0.2 s after it is first seen at the median
  (docs/object_pipeline_plan.md, Phase 4).
- The breast-height scan builds its window costs once per image row
  (`stereo::RowCosts`) and the texture test reads whole rows: on KITTI
  06, one thread, a frame with `--scan-candidates` takes 91 ms instead of
  166 ms (43 instead of 59 ms without), with the same output
  (docs/object_pipeline_plan.md, Phase 4).
- `obstacles_offline` prints the milliseconds per frame of each stage.
  The stereo window costs are now summed for all disparities at once
  (`stereo::sad_costs`): on KITTI 06, one thread, a frame takes 59 ms
  instead of 227 ms, with the same output (docs/object_pipeline_plan.md,
  Phase 4).
- `obstacles_offline --scan-candidates`: the breast-height scan's trunks
  join the candidates (`source`, `rises` columns), and
  `objects_verifier_eval --obstacles` uses both. On SemanticKITTI the trees
  found after the verifier move from 62 to 63 %: on streets the scan finds
  the trees the clustering finds (docs/object_pipeline_plan.md, Phase 6).
- `visloc_objects::scan` (`breast_height_scan`, `band_scan`,
  `scan_trunks`): a horizontal scan at breast height from the stereo pair
  and the trunks that stand out of it, as a forestry LiDAR finds stems.
  `obstacles_offline --trunk-scan` writes them, with the share of each
  trunk that goes on up 2–3 m. On SemanticKITTI 06, 07 and 09, half of
  those that go on up stand on a tree, a pole or a sign, but only a
  quarter of the trees are found (docs/object_pipeline_plan.md, Phase 6).
- docs/fomo_forest.md, "Trees": the KITTI-trained tree stages on two
  minutes of FoMo's forest trail. The verifier accepts 7 of 2,857
  candidates: the trail's edges cluster into walls, the crowns are out of
  view and the 0.12 m stereo baseline is short.
- `visloc_objects::oriented_gradients` (`GradientParams`): a histogram of
  oriented gradients of a box in the image (2 x 4 cells, 8 bins).
  `obstacles_offline` writes it for each candidate (`hog_*`), and
  `objects_verifier_eval --obstacles --gradients` uses it. The verifier's
  F1 for trees on SemanticKITTI 06, 07 and 09 rises from 0.62 to 0.65;
  poles and signs do not gain (docs/object_pipeline_plan.md, Phase 6).
- `visloc_map_localize::people`: `min_height_m` and `max_height_m` drop
  people placed shorter (not for boxes cut at the top) or taller, in
  `visloc_people_node` and the Copper `PeopleTask` too. Both are off by
  default: on EuRoC MH_02 in the MH_01 map, 191 of the 214 people placed
  are an operator on a platform, placed 0.3-2.9 m tall, and bounds of
  1.0-2.3 m keep 14 of theirs and 21 of the 23 false detections.
- Copper `examples/map_localize_people.ron` and
  `examples/copper_euroc_people.rs`: the whole graph (EuRoC playback, VIO,
  map localization, people by YOLOX) as one app, the ROS 2 launch file's
  counterpart, and `PeopleCsvSink`, which writes the people placed as
  `visloc_people_node --record` does. MH_02 in the MH_01 map runs at
  20 fps with a 2.8 ms median cycle and a map-frame ATE of 0.020 m.
- `visloc_objects::appearance` (`Appearance`): grey-level statistics of a
  box in the image (edges by direction, how much the columns explain, mean
  and spread). `obstacles_offline` writes them for each candidate
  (`look_*`), and `objects_verifier_eval --obstacles` uses them and the
  trunk width (whether one was found, its width, and the track's share and
  median). Trained on SemanticKITTI 00, 05, 06, 07 and 09, the verifier's
  F1 on 06, 07 and 09 rises from 0.53 to 0.62 for trees and from 0.46 to
  0.50 for poles (docs/object_pipeline_plan.md, Phase 6).
- `basalt_vio_stream_server` for several robots, each with its own
  server: `M query.png peer.png peer_depth.png [guess]` matches the query
  image's ORB corners to the peer frame's corners with depth (near where a
  guess of the relative pose puts them, when given) and answers the query
  camera's pose in the peer camera's frame by P3P RANSAC; `A t_ns sigma_m
  sigma_deg pose` adds an absolute pose measurement of a frame to the
  `--pose-graph` graph, on the nearest keyframe. `--match-depth` caps the
  peer depths used (40 m).
- `mapper_pose_graph::solve_with_priors` / `PosePrior`: the 4-DoF pose
  graph with absolute keyframe pose measurements, each with its own noise,
  dropped past three sigmas like a loop.
- `visloc_objects::trunk_width` (`TrunkParams`, `TrunkWidth`): a trunk's
  width at breast height from the rectified stereo pair, with a left-right
  check. `obstacles_offline` writes it for candidates 1.6 m tall or more
  (`trunk_width`). `semantic_kitti_landmarks.py` measures the LiDAR trunk
  diameter as the silhouette across the line of sight (median over scans)
  instead of a one-sided circle fit, and `evaluate_kitti_landmarks.py`
  writes each candidate's `landmark`. On SemanticKITTI 06, 07 and 09 the
  stereo width is 6–9 cm off in the median, but it hardly ranks trunk
  sizes (correlation 0.16–0.34) (docs/object_pipeline_plan.md, Phase 6).
- docs/object_pipeline_plan.md, Phase 6: trunk widths combined over a
  track (the median: relative error 50 % → 43 %), why the widest misses
  are the reference's and the candidate's, and where the tree stages stand.
- docs/object_pipeline_plan.md, Phase 6: SemanticKITTI sequences 00 and
  05 added to the tree evaluation. Twice the training data raises the
  verifier's F1 on 06, 07 and 09 from 0.50 to 0.53 for trees and from 0.42
  to 0.45 for poles.
- Copper `examples/copper_people_photo.rs`: `YoloxPeopleTask` with a real
  YOLOX model on a photo, next to the model on the colour photo. On a
  street photo, YOLOX nano finds the same four people in gray as in
  colour, and the task places the two in full view. CI's Copper job now
  also runs clippy with the `people` feature.
- `visloc_objects::canopy` (`CanopyParams`, `Canopy`): the stereo points
  over a detector-free candidate, 3–12 m above the ground.
  `obstacles_offline` writes them (`canopy_points`, `canopy_top`,
  `canopy_radius`), and `objects_verifier_eval --obstacles` uses them;
  `--seed` sets the verifier's initialization. On SemanticKITTI sequences
  06, 07 and 09, the verifier's F1 rises for trees from 0.45 to 0.50 and
  for poles from 0.32 to 0.42 (docs/object_pipeline_plan.md, Phase 6).
- Copper `ColmapLocalizeTask` and `PeopleTask`: `threaded` runs the
  localization or the detector on its own thread, so that the graph's cycle
  does not wait for SIFT or YOLOX. An image picked while the worker is busy
  waits, replaced by any newer pick, as in `MapLocalizeTask`. In a release
  build, a 320x240 image held the cycle for 0.7 s inline and for 27 µs
  threaded. The worker is `cu_visloc::worker::LatestWorker`; the people
  core gains `PeoplePerception::track` for detections made elsewhere.
- `scripts/semantic_kitti_landmarks.py`: trees, poles and traffic signs of
  a KITTI odometry sequence from the SemanticKITTI point labels, in the
  frame of `kitti_raw_to_euroc.py`'s `gt_imu.tum`, with a trunk diameter at
  breast height, a height and a crown width for each tree.
  `scripts/evaluate_kitti_landmarks.py` scores `obstacles_offline`'s
  candidates against them and labels the candidates, and
  `objects_verifier_eval --real-type T` trains the verifier on one kind. On
  sequences 06, 07 and 09 the candidates find 56–90 % of tree frames, and
  the verifier picks out trees at F1 0.47 against 0.20 for a points
  threshold (docs/object_pipeline_plan.md, Phase 6).
- `scripts/run_kitti_objects_eval.sh` takes `TILES=N` (`yolox_track_demo
  --tiles`). docs/object_pipeline_plan.md (Phase 2) puts the missed
  pedestrians and cyclists down to detection rather than tracking or
  class, and compares the detector's settings on 19 KITTI drives: three
  strips reach 58 % recall for pedestrians and 50 % for cyclists, at a
  lower precision; a lower tracker threshold does not help.
- Copper `ColmapLocalizeTask` (`CameraFrame` → `CameraLocalization`): the
  ROS 2 `visloc_localize_node` as a Copper task. Each picked image is
  localized on its own in a COLMAP map (SIFT, matching against the map's
  landmark descriptors, PnP RANSAC), with the node's parameters as keys.
- Copper `PeopleTask` (`CameraFrame`, `MapPose` → `PeopleInMap`): the ROS 2
  `visloc_people_node` as a Copper task. People are detected, tracked and
  placed in the map with the body's map pose at the image's stamp, and keep
  an ID in the map. `YoloxPeopleTask` runs YOLOX through ONNX Runtime (the
  crate's new `people` feature); any detector can be plugged in through
  `PeopleDetector`.
- `scripts/evaluate_kitti_obstacle_fusion.py`: what verified obstacle
  tracks add to the YOLOX object pipeline on KITTI. `obstacles_offline`
  also writes each box's projection in the image (`u_min`..`v_max`), and
  `evaluate_kitti_obstacles.py --candidates` the matched tracklet's
  `gt_id`. On 19 drives, cars gain 2–3 points of recall for 8–14 points of
  precision, and pedestrians and cyclists next to nothing; tiled
  detection remains the better way to recall more
  (docs/object_pipeline_plan.md, Phase 2).
- `visloc_objects::track_obstacles` (`ObstacleTrackParams`): links
  detector-free boxes from frame to frame on the ground at constant
  velocity. `obstacles_offline` writes a `track_id`, and
  `objects_verifier_eval --obstacles` adds track features (length, size
  spread, speed, how often the detector overlapped it); `--predictions`
  writes the held-out verdicts. On 18 KITTI drives, F1 rises from 0.58 to
  0.61 on geometry and from 0.69 to 0.71 with the detector overlap, and
  the verifier keeps 94 real objects that YOLOX did not see, most of
  them cyclists and pedestrians (docs/object_pipeline_plan.md, Phase 2).
- Copper ADVIO demo, by @gbin (#695, #696): `cargo run -r` from the
  repository root replays a one-minute phone walk through a Copper graph with
  live Basalt tracking, in a Rerun window (`demo` feature of
  `copper/cu-visloc`; Rust 1.98 and FFmpeg).
- `DirectKltStream::process_frame_recycling`: hands back the image buffer
  tracking is done with, so that a phone session no longer allocates one per
  frame (#703).

### Changed

- `image` 0.25.10, from exactly 0.25.5 (#694).
- `configs/basalt/variants/accurate_imu/config.json` averages 10 s at rest, not
  0.5 s, and holds the gyroscope's bias to that mean. On a simulated flight of
  250 s the heading is then at most 0.2 degrees off, from 0.5, and the
  position 0.38 m on average, from 0.47. The robot must stand still that long.
- `visloc_map_localize_node`'s `profile:=dynamic_indoor` no longer sets
  `fusion_drop_vio_after_gap_s` (it was 2). Measured again through the nodes
  with a correct simulated IMU, the gate cost 6 to 16 cm of maximum error
  with bad wheels among 48 and 64 people and gained 1 cm at best; in a crowd
  whose people no longer stand inside each other it helped nowhere. Set
  `fusion_drop_vio_after_gap_s:=2` to have it back.
- The browser SLAM simulator moves to Robot Native Engine
  (<https://rsasaki0109.github.io/RobotNativeEngine/vio_sim/>, source in
  RNE's `web/vio_sim/`), where the scenes and sensor models belong. It
  gains a living room, an office corridor, a warehouse and a city street,
  lens distortion, rolling shutter, vignetting, auto exposure, walking
  people and changing light, and still runs this repository's wasm VIO,
  pinned to a commit. `slam/sim/` redirects there.
- The transport-agnostic cores of `visloc_localize_node` and
  `visloc_people_node` moved from the ROS 2 crate to
  `visloc_map_localize::colmap_localize` and `visloc_map_localize::people`,
  which `visloc_ros2::localize` and `visloc_ros2::people` re-export.
  `visloc-map-localize` now depends on `visloc-objects` (without ONNX).
  `LocalizeCore::localize` takes `(width, height, pixels in [0, 1], camera)`
  as `localize_unit`; the ROS 2 `LocalizeRos` trait keeps `localize` on a
  `LumaImage`, and `pose_msg`.
- Browser VIO (`bindings/wasm`): the page shows how tracking last started
  (held still, in motion with its speed, or with the speed unknown) and how
  long the frame that solved for a start in motion took (`FrameUpdate::start`).

### Fixed

- Basalt VIO, `ScalarMode::ExtendedF64` only: the visual and IMU factors took
  their derivatives at the current estimate also for poses the
  marginalization prior had frozen, which gives the window a heading nothing
  measures. They are now taken at the frozen poses, as the default single
  precision already did.
- Browser VIO (`bindings/wasm`): a hand's sway before the first step no longer
  passes for travel, which put the first points far too deep and let the speed
  run away. While the hand sways, the velocity is held loosely to zero
  (`StillHold::sway_rad`, `sway_max_drift_rad`, `sway_velocity_sigma_m_s`).
- Browser VIO (`bindings/wasm`): observations are dropped from 0.7 px, not 1 px,
  off where the solved window puts their landmark, and the robust loss is
  tighter alike. Smaller misses at the crossings of near and far edges still
  made the estimate too fast on a street.
- Browser VIO (`bindings/wasm`): a slow walk is no longer taken for a phone held
  still, which held its speed at zero. The points must now also stay in place
  over half a second (`StillHold::max_drift_rad`), not just from frame to frame.
- Browser VIO (`bindings/wasm`): a phone that sets off before its second of
  stillness is over no longer starts at zero velocity while it moves. The
  session keeps the estimator it began in the rest, from 0.4 s of it on
  (`StillStart::early_still_s`, `StillStart::max_drift_rad`).
- Browser VIO (`bindings/wasm`): a swaying hand at the start no longer makes the
  estimate run away on a street. The session waits for 1 s of stillness, not
  0.18 s, before it starts, and holds the first roll and pitch to 2°
  (`StillStart::still_s`, `StillStart::tilt_sigma_deg`).
- Browser VIO (`bindings/wasm`): the gyroscope is trusted more while the phone
  turns smoothly, so that a few bad points in a blurred turn no longer tilt the
  estimate until it runs away (on ADVIO's advio-01, 1 of 35 starts instead of
  12). `BasaltVioEstimator::set_gyro_noise_factor` scales the noise per frame.
  The shaking is measured between means over 15 ms: a 240 Hz sensor's own noise
  no longer passes for it.
- `mapper_pose_graph`: the solve stopped before it had converged on graphs
  of about 500 keyframes and more, leaving some keyframes up to 0.8 m and
  the newest up to 0.6 m from the solution. It now goes all the way, and 1000
  keyframes take 7 ms instead of 150.
- Browser VIO (`bindings/wasm`): a start in motion with the camera's clock up
  to 50 ms off the IMU's finds the offset and corrects it
  (`MovingStartGate::find_clock_offset`) instead of starting at zero speed. On
  ADVIO with the images shifted by 45 ms the mean trajectory error falls from
  3.34 m to 1.01 m, and the resets from 8 to 0.
- Browser VIO (`bindings/wasm`): after a dark or covered camera, the new
  estimate goes on at the speed from before (`Watchdog::carry_over`, `carryOver`
  in `Vio.setWatchdog`) instead of waiting for a still phone. In a smooth ride
  it took the phone for still and kept a speed near zero. With 3 s of black
  picture on 21 ADVIO stretches the mean trajectory error falls from 2.15 m to
  0.95 m.
- Browser VIO (`bindings/wasm`): when the phone is never still, the estimator
  starts from the velocity and gravity solved from the last 2 s
  (`moving_start`, `BasaltVioEstimator::set_initial_body_velocity`) instead
  of at zero velocity, which made the speed run away after a start or a reset
  in mid-walk. Walking past a far scene no longer passes for a still start
  (`StillStart::max_accel_rms_m_s2`).
- `bindings/wasm/examples/advio.rs`: `--start` could begin one video frame
  late, putting every image 17 ms off the IMU. The lens calibration for
  advio-18 and advio-19 no longer has its tangential terms, which bent the
  heading by 28 degrees over 125 s of advio-19 (ATE 4.28 m, now 1.39 m).
- Browser VIO (`bindings/wasm`): observations more than 1 px from where the
  solved window puts their landmark are dropped (`vio_filter_outliers`), or
  2 px with few landmarks in view or just after a stop, and the robust loss
  is tighter. Crossings of near edges and far lines, which are no points of
  the scene, made the estimate too fast. New options for the first case:
  `config.vio_outlier_sparse_landmarks` and
  `config.vio_outlier_sparse_threshold` (`OutlierFilter::sparse_landmarks`,
  `sparse_threshold_px`), off by default.
- Browser VIO (`bindings/wasm`): the rest between a still start and the
  first move gets zero velocity (`StillHold::start_max_flow_px`). The
  accelerometer's bias passed for motion there, and points triangulated from
  that false baseline kept the scale of slow starts wrong.
- `visloc_objects::FloorPlanner` placed ceilings too low: it now measures them
  only where the camera looks up steeply, as the depth network sees a ceiling at
  a flat angle too near. In 18 real rooms, 2.2 % too low instead of 3.4 %
  (median).
- `visloc_objects::FloorPlanner` found no floor in walks that start with the
  phone held low (about 0.5 m), and so gave no plan.
- Browser VIO (`bindings/wasm`): the still hold no longer starts while the
  estimate itself moves faster than 0.3 m/s (`StillHold::max_speed_m_s`).
  Gliding smoothly past far points read as still, and one to three frames of
  zero velocity at 1.2 m/s collapsed the scale. In two of three simulated
  walks down warehouse aisles the trajectory error falls from 0.80 and
  0.39 m to 0.03 and 0.04 m; the third never held.
- `scripts/export_superpoint_lightglue.py`: with `--start-frame` or
  `--frame-stride`, left images were paired with the wrong right images (#697).

## 0.6.0 - 2026-12-14

### Added

- `visloc_objects::obstacles` (`disparity_points`, `fit_ground_plane`,
  `cluster_obstacles`) and `obstacles_offline`: candidates without a
  detector. Grid stereo points above a RANSAC ground plane are clustered
  in a bird's-eye grid and boxed on the ground. With `--boxes`, each box
  records the detector box that overlaps it in the image.
  `evaluate_kitti_obstacles.py` scores them per frame, and
  `objects_verifier_eval --obstacles` trains the verifier on them. On 18
  KITTI drives (OXTS poses) they find 84 % of cars and 70 % of
  pedestrians per frame; the verifier lifts F1 from 0.33 (points
  threshold) to 0.58 on geometry, and to 0.69 with the detector overlap,
  which alone does as well (docs/object_pipeline_plan.md, Phase 2).

- `visloc_objects::summarize_ground_track_with_ranges` (`RangeSample`):
  an object on the ground takes its velocity from stereo points on its
  surface, rather than from feet that jitter with the 2D box's bottom edge.
  `objects_metric_offline --stereo` uses it. On 19 KITTI drives (stereo +
  IMU) the median speed error falls for pedestrians from 0.97 to 0.14 m/s,
  and for cars from 0.31 to 0.15 m/s.
- `visloc_objects::TiledDetector` (`yolox_track_demo --tiles N`): also
  runs the detector on N overlapping vertical strips, and merges the boxes
  with the whole image's. Boxes cut by a strip edge are dropped, and the
  rest go through per-class NMS. With two strips on 19 KITTI drives
  (stereo + IMU), recall rises for pedestrians from 39 % to 51 %, cyclists
  from 29 % to 46 % and cars from 83 % to 87 %. Detection costs about 2.6
  times as much. The precision as scored falls, mostly on objects KITTI
  does not label (docs/object_pipeline_plan.md, Phase 2).
- `visloc_objects::riders` (`find_riders`, `merge_riders`): a person's
  track and a bicycle's or motorcycle's track become one cyclist track,
  with the union of their boxes. `objects_metric_offline` merges riders
  before placing objects on the ground, and writes `boxes_merged.csv`.
  `--min-ground-seconds` defaults to 0.5 s, down from 1 s.
  `evaluate_kitti_objects.py` now matches seated people
  (`Person (sitting)`). On 19 KITTI drives (stereo + IMU), cyclists go
  from 10 % precision and 4 % recall to 36 % and 29 %, pedestrians from
  30 % to 39 % recall, and cars from 75 % to 83 % recall at 95 % precision.
- `visloc_objects::verifier` (`Verifier`): a small two-layer perceptron
  that scores a track as real or not. Alongside it:
  - `objects_verifier_eval`: leave-one-drive-out against a threshold on
    the detector score;
  - `yolox_track_demo --track-score`;
  - `objects_metric_offline --min-ground-score`, and the score and stereo
    residual columns in `ground_objects.csv`;
  - `evaluate_kitti_objects.py --candidates`.

  On KITTI the verifier only ties the score threshold (F1 0.90). The
  tracks KITTI leaves unlabelled are almost all real objects, so the labels
  have no false objects to learn from (docs/object_pipeline_plan.md,
  Phase 2).
- `basalt_vio_stream_server --moving-tracks` turns on the estimator's
  box-free moving-track filter (`--moving-px`, `--moving-ratio`,
  `--moving-strikes` set its thresholds). RNE example 165 flying over
  Shibuya with 24 cars and 60 people in view: without it the answered
  pose ran away at 60 s (162 m), with it the flight closed its loops at
  1.08 m mean error (0.38 m without traffic).

- `visloc_objects::stereo` (`box_disparity`): the median disparity in the
  middle of a 2D box on a rectified stereo pair.
  `fit_ground_box_with_ranges` fits the ground box to such distances as
  well as to the 2D boxes. `objects_metric_offline --stereo MAV0_DIR` uses
  them. On KITTI cars beyond 20 m (stereo + IMU) the centre error falls from
  4.05 m to 1.22 m and the median BEV IoU rises from 0 to 0.23; within
  20 m, from 0.60 m to 0.49 m (docs/object_pipeline_plan.md, Phase 1).
- `visloc_objects::fit_ground_box` (`ground_box`): a full upright box
  (centre, length, width, height, heading, and velocity when moving) for an
  object on the ground. The box is fitted so that it projects tightly into
  every frame's 2D box, with a size prior per class.
  `objects_metric_offline` writes it in `ground_objects.csv` (`box_*`), and
  `evaluate_kitti_objects.py` scores it. On KITTI cars within 20 m (stereo +
  IMU): median BEV IoU 0.47, centre 0.6 m off, width and height within a
  few percent, heading 11 degrees. Beyond 20 m the ground-contact distance
  is too coarse (docs/object_pipeline_plan.md, Phase 1).
- Pose-graph loops over a city (`OnlineMapperConfig::pose_graph_max_depth_m`,
  `pose_graph_pointwise_deg`; `basalt_vio_stream_server --loop-depth`,
  `--loop-pointwise`, `--loop-sigma`). A drone flying 10-30 m over Shibuya
  (RNE example 165 `--city`) got no loop into the pose graph: the rigid fit
  took stereo points within 8 m only, and its loops matched buildings
  20-60 m away. With a longer reach the rigid fit was off by metres (depth
  error grows with the square of the depth); fitting the loop to the angles
  between one keyframe's stereo points and the other's rays instead brought
  the loop edges to 0.1-0.4 m of the truth. With the drone flying back to
  an earlier view every 150 m, the answered pose's error over a 550 m
  flight was 0.56 m mean / 1.26 m max (0.26 m at the end), against
  1.02 / 2.92 m (2.79 m) on the same mission without revisits.
  `BASALT_ONLINE_MAPPER_TRACE` also traces each loop's stereo points and
  pose-graph edge.

- `docs/object_pipeline_plan.md`: a four-stage object pipeline
  (trajectory, candidates, verification, structure). Phase 0 scores the
  current pipeline as a 3D detector on seven KITTI raw drives. With stereo
  + IMU, cars are 99 % precise with 86 % recall, pedestrians 69 % and 33 %.
  The near-edge position error is 1.6 m for cars and 0.8 m for pedestrians
  (median); cyclists are not yet matched. `evaluate_kitti_objects.py` gains
  precision, recall, the position against the tracklets (trajectory aligned
  over each object's frames), and the static boxes' bird's-eye-view IoU and
  heading. `scripts/summarize_kitti_objects.py` totals the drives.
- `OnlineStereoVoBaConfig::step_consistency_max_px` (example
  `--ba-step-consistency-max-px`, benchmark script
  `--ba-step-consistency-max-px`; off by default): online BA builds tracks
  only from temporal matches that agree with their own pair's relative pose,
  so matches on moving objects (rejected by the frontend's PnP RANSAC but
  re-read by BA track building) no longer bend the trajectory. On KITTI with
  3 px the odometry without loop closure improves on every sequence tried
  (seq05 13.6 → 2.4 m, 06 4.4 → 2.9, 07 4.2 → 3.0, 09 4.3 → 3.5, 00 6.0 →
  5.5 m ATE); with loop closure 00/05/06 improve 15–31 %, 07 is flat and 09
  ends 0.2 m worse (docs/kitti_multiseq_benchmark.md).

- Copper `WheelCalibrationTask`: `visloc_wheel_calibration_node` as a Copper
  task. It fits where the wheel odometry is measured on the body (from the
  VIO), and the body's lean and the map's scale (from map localization's
  localizations), and outputs the wheel odometry as the body's pose for
  `MapLocalizeFusionTask`'s `wheel_fusion`. The localizations reach it
  through the feedback loop (`VioFeedback::map_fixes`, new), so the graph
  stays acyclic. The transport-agnostic calibrator moved from the ROS 2
  crate to `visloc_map_localize::wheel_odom`. `visloc_ros2::wheel_odom`
  re-exports it, next to its `/tf` output.

- Copper fusion tasks, covering what the ROS 2 nodes add around the VIO and
  map localization. `BasaltVioFusionTask` adds:
  - wheel odometry: its twist as a velocity factor (`wheel_velocity`), and
    the outputs carried on the wheels through lost tracking
    (`wheel_bridge`);
  - map fixes as pose priors (`map_prior`);
  - recovery on request (`map_recover`);
  - the static hold and the lost-tracking monitor.

  `MapLocalizeFusionTask` adds the wheel odometry fused with the VIO
  (`wheel_fusion`), and sends the fixes and recovery requests
  (`recover_after`) back to the VIO. A Copper graph must be acyclic, so this
  feedback goes through a named channel from the end of one cycle to the
  start of the next (`VioFeedbackLoopSink` / `VioFeedbackLoopSource`).
  `NoWheelOdometry` stands in for the wheels on a robot without them.
  `copper_euroc_map_localize --map-prior` runs the loop on EuRoC. MH_02 in
  the MH_01 map (`--no-urgent-keyframes`, `evaluate_map_localization.py
  --mode fixed`) scores 1.77 cm RMSE against 1.97 cm without priors; the
  VIO's own rigid ATE is 3.29 cm against 3.50 cm. The transport-agnostic
  VIO parts (external factors, lost-tracking monitor, wheel bridge) moved
  from the ROS 2 crate to `visloc_basalt::vio_live`. `visloc_ros2`
  re-exports them under their old names (`vio_external`, `tracking`,
  `odom_bridge`).

- Copper `BasaltVioMapperTask`: the VIO with Basalt's online mapper (loop
  closure + global BA) as a Copper task, like `visloc_vio_node`'s
  `mapper:=true`: the odometry pose plus the same pose in the map frame by
  the mapper's live `map -> odom` correction, and the loop-closed trajectory
  after the final global optimization when the task stops. Example graph
  `copper_euroc_slam`; on EuRoC MH_01 its loop-closed trajectory scores the
  same 1.53 cm rigid ATE as `basalt_euroc_online_slam_demo`'s (VIO alone:
  4.78 cm). The live mapper session (mapper thread, bounded packet
  queue, correction tracking, final optimization) moved from the ROS 2 crate
  to `visloc_basalt::mapper_live`, shared by both; `visloc_ros2::vio_mapper`
  re-exports it.

- Copper (copper-rs, `cu29` 1.4) tasks in `copper/visloc-copper`: the Basalt
  stereo-/mono-inertial VIO as a Copper task (`BasaltVioTask`, inline or on
  its own thread), map localization correcting it into a saved map
  (`MapLocalizeTask`, the ROS 2 node's core), a EuRoC playback source and TUM
  trajectory sinks, with example graphs (`copper_euroc_vio`,
  `copper_euroc_map_localize`). On EuRoC MH_01 the Copper VIO trajectory is
  identical to `basalt_euroc_vio_demo`'s (3.00 cm rigid ATE). Standalone
  crate (own lockfile, Rust 1.98 pin), checked by a new CI job.

- `visloc-map-localize` (`pipelines/map-localize`): the transport-agnostic
  core of `visloc_map_localize_node` (map loading, `MapLocalizer`,
  `OdomCorrector`, `ImageCadence`) moved out of `ros2/visloc-ros2` so the ROS 2
  node and the Copper task share it; `visloc_ros2::map_localize` re-exports
  it, so its paths are unchanged.

- Online mapper 4-DoF pose graph (`OnlineMapperConfig::pose_graph_loops`,
  `OnlineNfrMapper::solve_pose_graph`, `mapper_pose_graph`): each accepted
  loop keeps a relative pose from a rigid fit of the two keyframes' stereo
  points, and a pose graph over the keyframes' VIO poses (position and yaw;
  linear in two stages, loops that disagree dropped) is solved in about
  90 ms for 1000 keyframes. `basalt_vio_stream_server --pose-graph` answers
  each frame corrected by it on every accepted loop, instead of when the
  background global BA merges (50-60 s later at that size). On an RNE
  example 165 drone flight in a ReplicaCAD apartment the answered pose's
  error went from 0.19 m mean / 0.83 m max to 0.08 / 0.17 m with the drone
  flying on it. The server also takes `--periodic-iterations`,
  `--loop-factors` and `--propagate-merge`.

- `basalt_euroc_online_slam_demo --object-masks DIR`: camera-0 masks for the
  VIO, as in the localize demo. On InCrowd-VI "Cafe exit" a fixed mask over
  a companion walking alongside turns a VIO that stood still into one 61 cm
  off over 120 m (docs/dynamic_obstacle_localization.md, "Winterthur HB").

- `MapFusionConfig::adaptive_noise_window_s` (demo
  `--fusion-adaptive-noise-s`, ROS `fusion_adaptive_noise_s`; off by
  default): at each fix the fusion measures every source's drift per metre
  against the fixes and weighs a source that drifts more than its model by
  what was measured (`MapFusion::measured_drift`, `effective_noise`). Past
  the map's end on the InCrowd-VI ramp, wheels biased 3-5 deg/m end
  2.5-3.3 m off instead of 7.4-11.8 m (the VIO alone: 2 m); perfect wheels
  and RNE are unchanged or better. See docs/dynamic_obstacle_localization.md
  ("Weighing the wheels by their measured drift").

- Browser VIO (`bindings/wasm`): a still hold (`StillHold`). While the phone
  is held still (the tracked points' median motion after the gyroscope's
  rotation, the angular rate and the accelerometer's spread all small), each
  frame gets a zero-velocity factor, so people walking through the view no
  longer drag the displayed position (#614). On synthetic recordings of a
  still phone with 4 to 8 people walking past, the drift goes from 0.7–2.5 cm
  to 0.3–1.1 cm and the wandering halves. Walking is never held (advio-02
  unchanged). ⚙ → "Hold the position while the phone is held still" (on by
  default), `Vio.setWatchdog({ stillHold })`, `replay --no-still-hold`. See
  `bindings/wasm/README.md` ("Holding still among people").

- `gsplat_train --pose-lr <lr> [--pose-start <step>]`
  (`visloc_gsplat_train::pose_opt`) refines the training views' poses
  during training, through the gradient of the projected means, and writes
  them to `<out>.images.txt`. It removes part of an added 0.3 m / 1 degree
  noise. It does not fix the SfM scale jumps on KITTI raw 0018: at the
  GPS/INS poses those splats still score 8.4 and 11.6 dB. See
  docs/splat_reference_poses.md.

- `gsplat_eval --ref-data <colmap_root>` (`visloc_gsplat_train::reference`)
  also scores each held-out view at a reference pose (GNSS/INS, motion
  capture; any frame and scale). One similarity is fitted on the training
  views' camera centres. On KITTI raw 0018, splats trained on LiDAR-inertial,
  visual-inertial and camera-only SfM poses all score about 19 dB the usual
  way. At the GPS/INS poses they score 15.1, 14.8 and 8.4-11.4 dB. See
  docs/splat_reference_poses.md.

- `splat_format_fidelity --spz-attributes` splits the `.spz` loss by
  attribute. On the 7,000-step courtyard it puts 0.71 of the 0.72 dB on the
  higher SH: SPZ's fixed 4-bit step (0.125) rounds most coefficients
  (standard deviation 0.033) to zero. See docs/splat_editing.md.
- `basalt_euroc_localize_demo --object-masks DIR` (`BasaltVioEstimator::set_object_masks`,
  `visloc_basalt::dynamic_objects::PixelMask`): every VIO track on a masked camera-0 pixel
  (a person's silhouette) is left out of its frame. `--fusion-blind-masks DIR` /
  `--fusion-drop-vio-after-gap-s S` leave the VIO out of the fusion (with `--odometry`)
  while people fill the view or no fix has come for S s. In the Dr Johnson party packed to
  64 people (view up to 98% people, no fix for 6 s) the camera-only pose is 18.0 cm off
  (max 1.0 m) and 11.9 (67) cm with the wheels fused; with the VIO out of the fusion while
  blind, 2.1 cm (max 5-9 cm). 32 and 48 people, the outdoor parade, a4, a4n and c4s are
  unchanged. Masking people's tracks takes the VIO alone from 47 to 9 cm at 32 people
  but does not save the map pose when they fill the view. See
  `docs/dynamic_obstacle_localization.md` (Denser crowds).

- `visloc_map_localize_node -p fusion_drop_vio_after_gap_s:=S` (`FusionOptions::drop_first_after_gap_s`):
  leaves `odom` (the VIO) out of the fusion while the newest fix is older than S s, so
  `odom2` (wheels) carries the pose. `profile:=dynamic_indoor` sets 2 s with `fusion:=true`.
  Replayed over DDS with 64 people: 9.5 (55) cm -> 2.0 (5.2) cm; 32 and 48 people unchanged.

- `scripts/degrade_wheel_odometry.py`: re-integrates a planar wheel odometry with a scale
  error, a curvature bias, yaw noise, slips and bumps. The fix-gap gate
  (`--fusion-drop-vio-after-gap-s`, `fusion_drop_vio_after_gap_s`) no longer drops the VIO
  while the source check has the wheels suspect: with slipping, bumped wheels (10 deg/m
  bias) it had handed them the pose through a fix gap and run 1.1 m off. With 64 people
  and wheels 10% off with a 5 deg/m bias, the gate holds 9.6 (27) cm against 17.8 (85) cm
  without it (`docs/dynamic_obstacle_localization.md`, Worse wheels).

- `MapFusion::hold_out` / `release` (`visloc_localization::MAX_HOLD_S`): a held source's
  poses are kept but its edges are left out, and the window grows meanwhile; a release
  with restore puts them back. The fix-gap gate now holds the VIO out for at most
  `--fusion-drop-vio-max-s` / `fusion_drop_vio_max_s` (10 s) per gap, and puts it back
  where no fix came during the hold: walking past the map's end (InCrowd-VI Zurich
  airport, pseudo-wheels 5% / 3 deg/m off) the first gate ran 27 m off, against 7.4 m
  without it; now 7.4 m. `scripts/pseudo_wheels_from_groundtruth.py` makes wheels for
  data without them (`docs/dynamic_obstacle_localization.md`, Off the map).

- The web viewer (`bindings/splat-web`, the site's `/splat/` page) reads
  `.ply`, `.spz` and `.sog` as well as `.splat`, told apart by their first
  bytes, with their spherical harmonics (dropping the highest bands only
  when the device's buffers are too small). **Open a file…** or dropping
  one on the page views a scene of your own without uploading it; `U`
  turns its up axis.
- `crates/gsplat-core/tests/damaged_ply_splat.rs`: the `.ply` and `.splat`
  readers on cut, flipped, random and lying input.
- `basalt_vio_stream_server`: stereo + IMU VIO and the online mapper fed
  one frame at a time over stdin, answering each frame with its pose, so a
  simulated robot can steer on visual SLAM (RobotNativeEngine example 164
  `--visloc`). The answer is the VIO pose corrected by the mapper's last
  merged optimization (every 20 keyframes, `--optimize-every`); on `Q` it
  writes the demo's trajectories and, with `--save-map`, the map.
  - Fed example 113's ReplicaCAD export (250 s, 5,000 frames), the poses
    it answered were 0.14 m off the truth on average, against VIO alone's
    0.17 m.
  - Steering a robot through the apartment (RNE 164, 130–145 s), they were
    3.8 cm off on average, 13 cm at most; the robot saw 94 % of it.
- `crates/gsplat-core/tests/compressed_formats.rs`: `.spz` / `.sog` /
  `.splat` round trips rendered and compared (worst view 35.5 / 62.2 /
  26.9 dB), every SH degree, edge cases (one gaussian, coincident centres,
  extreme opacities, non-unit quaternions) and damaged files (cut short:
  an error; flipped bytes: never a panic). CI now runs the
  `compressed-formats` tests, which the workspace test leaves off.
- The live view (`gsplat_train --viewer`, `gsplat_photos`, `gsplat_studio`)
  charts the training loss (log scale) and gaussian count by step, from a
  new `/history` route that keeps at most 512 points, thinned evenly.
  `gsplat_studio` now reads the loss every 100 steps for it.
- The live view also charts the held-out PSNR given to
  `LiveView::add_eval`: `gsplat_studio` measures it every 1000 steps (one
  render per held-out view, the images read once), `gsplat_train --viewer`
  at its `--eval-every` evaluations. `gsplat_photos --viewer` measures it
  every 1000 steps too, with the loss every 100; without a viewer it runs
  as before.
- `gsplat_train_cuda --quality high` and
  `TrainConfig::brush_high_quality_preset()`: brush's preset with growth
  threshold 2e-5 and a 10M cap, the setting measured in
  docs/gsplat_cuda.md (outdoor LPIPS 0.020 lower, 1.5-2x the time and twice
  the gaussians). Flags such as `--max-gaussians` still apply on top.
- `gsplat_train_cuda --growth-threshold / --growth-fraction / --growth-stop`
  set brush's growth rule, and `bench_3dgs_paper.sh --train-args` passes
  flags to the trainer. A threshold of 2e-5 with a 10M cap gives 0.020
  lower LPIPS and +0.07 dB on the outdoor Mip-NeRF 360 scenes (+0.36 dB on
  room) over three runs, at 1.5-2x the training time; the defaults are
  unchanged (docs/gsplat_cuda.md).
- `basalt_euroc_online_slam_demo --joint-relative-pose`
  (`MapperConfig::joint_relative_pose`, `MapperFactors::joint_relative_pose`,
  off by default): one joint factor per marginalized keyframe, the inverse
  of the stacked covariance of all its relative-pose links, so the VIO prior
  is counted once instead of once per link. Deterministic FoMo night_blue
  2.12 -> 1.62 m with winter_blue 0.97 -> 1.00 m. On 27 real-time field runs
  it helps the garage (2.41 -> 2.27 m) and the AQUALOC median (0.61 -> 0.45 m)
  but breaks archaeo_10 (0.92 -> 3.90 m), so it is not in the recipe; see
  `docs/field_vio_cross_environment.md`.
- `config.vio_obs_std_dev_adaptive_max` (`EstimatorConfig::adaptive_stddev_max`,
  off by default): per-camera visual standard deviation scaled by the
  cameras' residual ratio. On RGB + thermal SubT-MRS it is worse than the
  fixed 0.5 / 2.0 px (0.83-2.1 m against 0.43-0.55 m); kept for
  experiments, see `docs/smoke_subt_mrs.md`.
- `basalt_euroc_online_slam_demo --mapper-cooldown-factor F`,
  `--mapper-propagate-correction` and `--mapper-seed N`
  (`OnlineMapperConfig::{optimize_cooldown_factor, propagate_merge_correction,
  ransac_seed}`). With cooldown 0, propagation and `--num-opt-iter 50`, real-time
  online SLAM on AQUALOC improves from 0.809 to 0.714 m mean ATE (archaeo_10
  2.65 -> 0.92 m) and FoMo winter_blue from 1.42 to 0.97 m. night_blue, which
  has no accepted loop, gets worse (1.62 -> 2.12 m); a VIO fallback on
  `loops=0` was checked and rejected (the mapper wins on 4 of 6 such runs).
  Config/deterministic RANSAC seeds are derived per keyframe pair.
- `basalt_euroc_online_slam_demo --mapper-deterministic`
  (`OnlineMapperConfig::deterministic`): reproducible online SLAM for
  evaluation. The background optimize is merged at the next packet, the
  wall-clock cooldown is skipped, and loop RANSAC uses a fixed seed. Two
  runs give byte-identical trajectories (EuRoC V1_02, FoMo winter_blue,
  AQUALOC archaeo_10), where normal runs differed by up to 1.8 m.
- Docs: the field SLAM recipe now includes `--loop-min-travelled-m 1`.
  Re-measured on 27 field runs, it is neutral within the online run-to-run
  spread (~0.4 m); see `docs/field_vio_cross_environment.md`.
- `basalt_euroc_online_slam_demo --mapper-cam0-only`
  (`OnlineMapperConfig::cam0_only`): the online mapper uses cam0 only, for
  rigs whose cameras are not a stereo pair. RGB + thermal VI-SLAM gets
  0.38 m on SmokeRoom (RGB only: 1.26 m) and 0.16 m on FlashLight. With
  `--loop-min-travelled-m 1`, which drops the thousands of loops between
  standing-still keyframes, SmokeRoom gets 0.22 m and its slowest global
  optimization drops from 115 s to 28 s (EuRoC MH_03 / V1_02 unchanged).
- RGB + thermal VIO on SubT-MRS SmokeRoom (`docs/smoke_subt_mrs.md#rgb--thermal`):
  `config.optical_flow_matching_guess_type: "NONE"` turns off cam0-to-cam1
  matching for cameras of different kinds,
  `configs/basalt/variants/field/field_config_rgb_thermal.json`,
  `scripts/pair_cameras_euroc.py`, and `thermal_flat_field.py --blur`.
  With `config.vio_obs_std_dev_per_camera` (new, opt-in: a visual
  standard deviation per camera; thermal at 2 px) the pair gets 0.43-0.55 m
  ATE over four start times, against 0.9-3.1 m for RGB alone. On a second
  recording without smoke (FlashLight) it matches RGB alone (0.47 m against
  0.44 m).
- Thermal VIO on SubT-MRS SmokeRoom (`docs/smoke_subt_mrs.md#thermal`,
  `scripts/thermal_flat_field.py`). The thermal camera's fixed pattern
  makes the tracker think the robot is still in the low-contrast room;
  flat-field + CLAHE cuts the ATE from 24 m to 9 m, but RGB with a speed
  limit (2.1 m) is still better on this recording.
- Smoke test on SubT-MRS SmokeRoom (`docs/smoke_subt_mrs.md`,
  `scripts/subt_mrs_to_euroc.py`). Mono VIO tracks to about 6 cm in clear
  air and holds in thin smoke. A 10 s white-out makes it diverge, and
  `--speed-limit 0.7 --speed-limit-sigma 0.05` prevents that: 2.1 m ATE
  over 107 m.
- `basalt_euroc_online_slam_demo --loop-max-map-distance M[:PER_M]`
  (`OnlineMapperConfig::loop_max_map_distance_m`, `_per_m`): reject loop
  matches whose keyframes are far apart in the current map. It removes
  most false loops between look-alike bays in the 4Seasons parking garage.
  `--rotation-prior-ransac` (`match_temporal_ransac_rotation_prior`):
  verify match candidates with a 2-point, translation-only RANSAC whose
  rotation is the map's. This fixes the 5-point solver's yaw/sideways
  ambiguity in forward motion (garage rotation error 5.3 -> 0 degrees,
  other environments unchanged). The garage ATE does not improve yet
  (`docs/field_vio_cross_environment.md`). `examples/mapper_ransac_probe.rs`
  compares the mapper's two-view RANSAC with a trajectory on image pairs.
  `--track-check-max-residual-deg D` (`drop_tracks_inconsistent_with_poses`)
  drops feature tracks that do not meet at one point under the keyframes'
  first VIO poses, and `scripts/check_map_track_consistency.py` measures
  that on a saved map. In the garage, 40% of the loop-closed map's tracks
  merged different points. The check removes the gross ones (parking_garage_1
  2.80 -> 1.36 m) but hurts the AQUALOC harbor, so it stays off by default.
  `--loop-metric-check M[:PER_M]` (+ `--loop-metric-check-strict`) checks
  loops against the map with a stereo 3D-3D fit. On this rig the fit is
  less accurate than the map itself, so it does not separate the garage's
  aliases. It stays off by default.
  Three repeated runs per setting on the three garages show that none of
  these options makes garage loop closure safe. The online map's mean ATE is
  0.88 m without loop matching (VIO 0.83 m), 2.13 m with loops, 1.72 m with
  `--loop-max-map-distance 5`, and 2.11 m with `--track-check-max-residual-deg 10`.
  Requiring consecutive keyframes to agree on a loop would not change the
  share of false loops (replayed on loop logs: 42/44/36% -> 42/42/35%).
  A 2 m map-distance gate removes them, but the ATE stays about 1.8 m:
  true loops still merge points of the facade's repeating pattern into one
  track.
  `--loop-pointwise-check DEG[:MIN]` checks each loop match against the
  stereo depth of both keyframes. Its fitted loop poses show that the
  garages' ground truth drifts 1-5 degrees in yaw between passes, as much
  as or more than the VIO, so the garage ATE cannot judge loop closure.
  `scripts/fourseasons_to_euroc.py` now applies `transform_S_AS`, which
  rotates the 4Seasons reference frame by up to 5.5 degrees.

- `gsplat_studio --images <folder> --out-dir <dir>` goes from photos to an
  edited splat in one page: the SfM's progress, the splat as it trains
  (with a Finish now button that ends training at the current step), then
  the editing panel on the trained `scene.ply`. `/status` now also says
  whether the program takes commands (`commands`).
- `scripts/bench_3dgs_paper.sh` runs the 3DGS paper's benchmark with the
  CUDA trainer: Mip-NeRF 360, Tanks and Temples and Deep Blending, scored
  with PSNR, SSIM and LPIPS (`scripts/score_renders.py`, both LPIPS input
  conventions). On an RTX 4090: 27.84 / 24.55 / 30.01 dB against the
  paper's 27.21 / 23.14 / 29.41, LPIPS lower on all three
  (docs/gsplat_cuda.md). `scripts/colmap_scale_cameras.py` scales a binary
  COLMAP model's cameras to downsampled images.
- `gsplat_studio` (`visloc-gsplat-train`, feature `studio`) opens a splat
  (PLY, `.splat`, SPZ or SOG) in the browser live view with an editing
  panel. It has a crop box drawn over the image, floater thresholds over the
  scene's opacity and scale histograms, and a preview of what the pending
  edit removes (in red). Apply and Undo commit and revert edits, and Save
  writes PLY, `.splat`, SPZ or SOG into `--out-dir`. The page lists the
  applied edits as `gsplat_edit` flags, which reproduce the same scene.
  `live_view` gains `POST /api/<name>` commands (`LiveView::enable_commands`,
  `take_command`, `reply`). They need an `X-Visloc-Studio: 1` header and a
  loopback `Host`, so another site cannot drive them. Without a GPU it
  draws with the CPU renderer. See `docs/splat_editing.md`.

- SPZ and SOG splat formats (`visloc_gsplat_core::{spz, sog}`, feature
  `compressed-formats`, all pure-Rust MIT / Apache dependencies), read and
  written by `gsplat_edit` by extension. SPZ: version 3 (gzip), converted
  between RDF and SPZ's RUB frame with the SH rotated. SOG: version 2
  (lossless WebP in a zip, Morton order, 1-D k-means codebooks, a k-means
  SH palette of `--sog-sh-palette` entries). The courtyard crop goes from
  9.9 MB of PLY to 2.4 MB of SPZ and 2.3 MB of SOG. Both are checked
  against separate Python decoders written from the published specs.
  See `docs/splat_editing.md#file-formats`.

- `--viewer [HOST:]PORT` on `gsplat_photos` and `gsplat_train`: watch a
  splat train from a browser (`visloc_gsplat_train::live_view`, standard
  library HTTP). The page shows stage, step, loss and gaussian count. Between
  training steps the trainer renders the view the page asks for, from an
  orbit camera or a training camera, at most one frame per 100 ms. Over SSH,
  forward the port. `--viewer-hold` keeps serving the trained splat. The
  idea comes from spirula-studio (GPL-3.0); no code was taken. See
  `docs/photos_to_splat.md#watching-training-live`.

- Splat editing: `visloc_gsplat_core::edit` and the `gsplat_edit` example.
  It crops to or cuts an oriented box or sphere, and removes floaters by
  opacity, largest scale or aspect ratio. It applies similarity transforms,
  rotating the spherical-harmonics colour with the scene (`ShRotation`,
  least squares on the renderer's own basis), and merges scenes,
  zero-padding SH degrees. It also prints statistics (1–99 % bounds,
  opacity and scale histograms) for choosing the thresholds. The ideas come
  from LichtFeld-Studio and spirula-studio. Both are GPL-3.0, so no code was
  taken; the rule is in `docs/decisions.md`. See `docs/splat_editing.md`.

- `basalt_euroc_online_slam_demo --mapper-threads N` runs the mapper's
  parallel work in its own below-normal-priority pool. With
  `configs/basalt/variants/field/field_edge_config.json` (70 px feature
  grid), the field VI-SLAM runs in real time on two cores in all five
  field environments. The online mapper computes each candidate's mutual
  matches once, in one fused pass (`mutual_descriptor_matches_fused`). It
  scores BoW candidates from the inverted index's postings
  (bit-identical): mapper match time on the FoMo trail is 928 -> 168 s.
  `--mapper-catch-up N` (`run_mapper_thread_with_catch_up`): while more
  than N packets wait, the mapper ingests them with fewer match candidates
  instead of letting its queue fill and block the VIO.
  `--frame-stride N` processes every Nth camera frame. It decodes no images
  for skipped frames and carries their IMU over to the next processed
  frame (`EurocSensorDataset::frame_imu`; a frame's IMU interval is now
  found by binary search). On two simulated half-speed cores it makes
  EuRoC MH_03 and UZH-FPV real time at the same accuracy. See `docs/realtime_edge.md`, which
  also covers the aarch64 cross-build.

- Field VIO across five datasets (FoMo forest, UZH-FPV racing drone, EuRoC,
  4Seasons parking garage, AQUALOC underwater). One config,
  `configs/basalt/variants/field/field_config_loose_klt.json`, diverges on
  none of 42 runs. Seven environment GIFs and a README montage
  (`scripts/make_field_vio_gif.py`, `scripts/make_field_montage.py`).
- `configs/basalt/variants/field/field_slam_config.json`: the field config
  with loose loop thresholds, for `basalt_euroc_online_slam_demo`. Loop
  closure improves every land and air run (EuRoC 0.067 -> 0.027 m), helps
  in the AQUALOC harbor, and hurts in the 4Seasons parking garage (false
  loops between look-alike floors). `make_field_vio_gif.py --slam-estimate`
  draws the loop-closed trajectory.
- `config.vio_filter_upstream_schedule`: run Basalt's outlier filter after
  `vio_filter_iteration` iterations, as upstream does, instead of
  re-solving after a full solve. The estimator is 7-16% faster, with
  land/air accuracy unchanged. It is off by default because it is worse
  on the AQUALOC mean.

- `scripts/aria_vrs_to_euroc.py --online-calibration`: take the IMU and SLAM cameras'
  calibration from MPS's `online_calibration.jsonl` (middle record) instead of the factory one.
  On InCrowd-VI's Zurich loop the SLAM map's error halves (2.97 -> 1.42 m; scale 1.05 -> 1.02).
  The docs also show the loop's 527 false loop pairs between look-alike counters
  (`--loop-min-travelled-m 50` drops them; the map barely changes).

- `scripts/rebase_map_to_reference.py`: put a saved map's keyframes at reference poses (a dataset's
  ground truth), landmarks carried with them. InCrowd-VI Zurich airport, across two days: the
  loop's SLAM map is bent by 3.3 m, so the ramp localizes to 1.2 m in it; in the map on the ground
  truth to 7-10 cm where the two sessions overlap (14-17 m, few people).

- `OdomCorrectionConfig::reset_speed_m_s` / `speed_reset_after` (demo `--reset-speed`,
  `--speed-reset-after`; node `reset_speed_m_s`, `speed_reset_after`, on in
  `profile:=dynamic_indoor` at 1 m/s, 1): rejected full fixes consistent by their map positions
  at the robot's speed reset the correction, where people walking ahead stalled the VIO and
  the usual reset, judging agreement through that odometry, waited. Camera only: a4n 6.6 ->
  3.0 cm (max 35.8 -> 24.6), a4 6.4 -> 4.6, a2 10.9 -> 4.2 (max 96.6 -> 43.0); other scenes
  and the nodes with wheels unchanged.
- `basalt_euroc_localize_demo --query-mask-boxes FILE [--query-mask-refill]`: query keypoints
  inside people's boxes dropped before map matching. Negative on RNE's crowds and a4n: map
  matching already rejects people (no people in the map); whole boxes lose the background
  between people (localized 71% -> 40% indoors), the middle half is neutral. Off by default.
- ROS 2 `visloc_people_node` (`--features people`): people tracked from camera 0 (YOLOX,
  ByteTrack) and placed on the floor in the map with `map_pose` as it comes, published as
  `people` (PointCloud2 x, y, z, id). Real time next to the VIO and map localization on
  RNE's crowds (30 ms per image with YOLOX-nano on one core), localization unchanged.
- People tracked in the map frame: `objects_metric_offline --keep-head-cut` (keeps boxes cut
  only at the top), `scripts/evaluate_people_tracking.py` (feet vs RNE's walkers), and
  `make_crowd_localization_gif.py --people-est` (crosses per track). First look: 100% / 77%
  of placed people are real, 42% / 47% of walkers in view found, 17 / 26 cm median error
  (32 indoors / 64 outdoors).
- `visloc_people_node`: people's IDs in the map (`PeopleIds`, `reid_forget_s` 60 s, `reid_gate_m`
  0.4 m) instead of ByteTrack's image tracks. Indoors on RNE's crowds 1.7-2.0 instead of 2.7-3.0
  IDs per person and up to 40% fewer ID switches; outdoors, with spectators 0.5 m apart, 10-17%
  fewer IDs per person but as many switches. `evaluate_people_tracking.py` adds `id_switches`,
  `ids_per_person`, `id_purity`.
- `visloc_people_node`: `body_radius_m` (0.15 m) puts each person beyond the box's bottom (the
  front of the feet), where the middle of the body stands. On RNE's six crowds the median error
  drops from 14-15 to 11-14 cm indoors and 28-29 to 21-22 cm outdoors, and 37-53% instead of
  32-42% of walkers in view are found. `evaluate_people_tracking.py` adds `recall_unoccluded`
  (walkers not hidden by nearer ones, the image's sides or an `--obstacle`): 73-87%.
- docs: the crowds over two more seeded layouts each and the nodes replayed twice: 1.3-2.4 cm
  without wheels, 1.1-1.8 cm (max 2.6-8.3) with them; people 78-100% real, 31-43% found.
- docs: crowd GIFs with 32 people indoors and 64 outdoors (RNE generated crowds), and a
  panel of the camera-only map fixes with the people's share of the image: without wheels
  1.4 / 2.4 cm (max 7.4 / 9.7), the nodes with the wheels fused 1.1 / 1.9 cm (max 3.4 /
  11.4); the VIO alone indoors 45 cm (max 2 m). The nodes before the fusion fixes do as
  well on these scenes except for one start.
- docs: outdoor crowd GIF now 32 spectators of a parade in groups (RNE `truck_parade_crowd`):
  without wheels 2.2 cm (max 5.8), the nodes with the wheels fused 1.7 cm (max 4.0); the
  party re-rendered with people standing feet together: 1.5 (5.6) and 1.1 (3.5) cm.
- docs: crowd GIFs of a party (17 people, indoors) and a parade (20, outdoors) from RNE's
  new `guest` and `marcher` roles: without wheels (map prior) 1.4 / 2.0 cm (max 6.1 /
  6.2), the nodes with the wheels fused 1.1 / 1.8 cm (max 7.6 / 3.7).
- docs: the crowd GIFs' no-wheels line is now the map-prior setting (2.1 / 1.1 cm, max
  6.7 / 2.6, outdoors / indoors) instead of `--vio` alone.
- VIO: box-free moving-track filter (`MovingTrackFilter`; demos `--moving-track-filter`,
  `--moving-track-params`), off by default. Negative on RNE: people's errors against the
  IMU prediction are as small as the background's once the VIO follows them.
- docs: without wheels, `--vio-map-prior` + `--map-pose-needs-full` + the fusion's speed
  cap gives 1.1-2.1 cm on the role and walker runs (was 2.1-4.3 cm with `--vio` alone)
  and 6.4-6.6 cm (max 30-36) with four people just ahead (was 66-70 cm).
- docs: crowd GIFs with walkers that have something to do (RNE `RNE_WALKER_SCENE`:
  visitors standing at points of interest, a pair that chats, people crossing; all go
  round the truck and step aside for the robot): VIO + map without wheels 4.0 / 2.1 cm
  (max 31 / 7.9) outdoors / indoors, the nodes with the wheels fused 1.7 / 1.1 cm (max
  3.4 / 2.6).
- docs: crowd GIFs with walkers that stay all run (RNE `route` outdoors, `crowd` on an
  area indoors): VIO + map without wheels 4.3 / 3.5 cm (max 31 / 14), the nodes with the
  wheels fused 1.6 / 1.2 cm (max 3.8 / 3.3).
- docs: indoor crowd GIF (RNE Dr Johnson, walkers on their own on the open floor): VIO +
  map without wheels 6.8 cm (max 35), the nodes with the wheels fused 1.1 cm (max 2.7).
- docs: with walkers that walk on their own outdoors (RNE `RNE_WALKER_MODE=crowd`) the
  VIO holds (9.6 cm) and the nodes give 1.7 cm (1.8 cm before the fusion fixes); the
  crowd GIF now shows that run.
- docs: the outdoor VIO runaway with people ahead came from RNE's sliding `ahead`
  walkers. With walkers that face their motion (RNE PR #602) the VIO holds outdoors,
  and the nodes give 2.6 cm (7.7 cm before the fusion fixes, from a bad start).
  Indoors (a4) the VIO still fails (60 cm) and fusing the wheels still holds 1.5 cm.
- With `map_pose_needs_full`, a first full fix within 30 cm of the fusion's weak start
  confirms it (map poses begin), and `profile:=dynamic_indoor` caps odometry speed at
  1.5 m/s. RNE outdoors with people ahead, through the nodes: first map pose at
  27.5 s instead of 33.1 s, 2.8 cm RMSE.
- `scripts/aria_vrs_to_euroc.py`: Project Aria recordings (InCrowd-VI) to EuRoC, with
  Double Sphere resampling and MPS ground truth at the IMU. The crowded InCrowd-VI
  evaluation is not done: Google Drive's download quota and two non-overlapping
  sequences stopped it (docs/dynamic_obstacle_localization.md).
- docs: OpenLORIS market's ground truth is off in time by a different amount per
  session (-1.06 s on market1-1, -0.34 s on market1-2; office about 0.1 s). Shifted,
  the market map's ATE is 60 cm instead of 112 cm, and localization around each
  pose about 43 cm instead of 95 cm (median): still not centimetres.
- `visloc_map_localize_node`'s `map_pose_needs_full` (on in `profile:=dynamic_indoor`)
  and `basalt_euroc_localize_demo --map-pose-needs-full`: no map pose until a full fix
  has been used. A correction started from weak fixes still steers the search. RNE
  outdoors through the nodes: 18.8 -> 1.7 cm without people, 12.2 -> 2.1 cm with
  people ahead and no wheel velocity. Office1-7 and RNE indoors unchanged.
- `gsplat_train --lidar-views <dir> [--lidar-weight 10] [--lidar-every 4]`
  (`Trainer::load_lidar_views` / `add_lidar_views`, `TrainConfig::lidar_weight`
  / `lidar_every`): depth-only views at the LiDAR, cameras with no photo whose
  prior is the scan projected into them (`<dir>/views.txt`: `name qw qx qy qz
  tx ty tz fx fy cx cy`, and `<name>.bin` in the `--depth-prior` format). Every
  `--lidar-every`-th step trains one of them with the depth-prior loss in place
  of a photo step, so the depth is supervised where the LiDAR sees and no
  camera does. A trade: on KITTI 0018 segment c it took a Velodyne simulated
  from the splat from 7.7 % to 5.7 % median range error outside the camera's
  view (2.5 % to 2.2 % inside it) and cost 0.85 dB of held-out PSNR; training
  longer to keep the photo steps cost more (1.3 dB).
- `profile:=mono_no_wheels` for `visloc_vio_node` (`mono`, `map_prior`,
  `static_hold`, `map_recover`) and `visloc_map_localize_node`
  (`recover_after` 3, `weak_reset_after` 3, `settle_gate_per_m` 0.15): the
  measured setup for a monocular VIO without wheels on a map in one
  parameter per node. Over DDS: office1-1 15.1 to 10.6 cm, the other four
  office pairs within replay variation, corridor1-1 271 to 6.2 cm median.
- `OdomCorrectionConfig::settle_gate_per_m` (`basalt_euroc_localize_demo
  --settle-gate-per-m`, `visloc_map_localize_node`'s `settle_gate_per_m`,
  opt-in): right after the correction is set or replaced, until two fixes
  are accepted, its gate widens by this much per metre of travel. A
  monocular VIO back on the map after 50 s off it runs 30% long; through
  ROS 2 its fixes were all rejected and the VIO ran away. OpenLORIS
  corridor1-1 replayed over DDS with `weak_reset_after:=3`: 11.6 to 6.2 cm
  median, VIO resets 11 to 0; offline runs unchanged.
- `gsplat_render_server --camera "OPENCV_FISHEYE W H FX FY CX CY K1 K2 K3 K4"`:
  a splat trained through a fisheye rendered through the same projection,
  its `--depth` the distance from the camera centre (the trainer's depth
  channel). A fisheye-trained splat rendered as a wide pinhole view gives a
  much shorter depth near the image centre than through its own camera, so
  its depth is measured through the fisheye.

- docs: why the OpenLORIS market map keeps about a metre: market1-1's end does
  not see its start (no fix from its last 35 s on a map of its first 40 s), so
  no loop can close it; `--loop-closure-factors` gives 112 -> 108 cm.
- `MapFusionConfig::max_speed_m_s` (`basalt_euroc_localize_demo
  --fusion-max-speed`, `visloc_map_localize_node` `fusion_max_speed_m_s`, 2 in
  `profile:=dynamic_indoor`): a source moving faster than the robot can is left
  out at once while another moves slower, and no pose comes from it alone. A weak
  fix that starts or resets the correction now starts the fusion too. RNE outdoors
  with people ahead and no wheel velocity, through the nodes: the first seconds go
  from 20.6 m to 32 cm, the run from 7.85 m to 12.2 cm. Indoors unchanged.
- `OdomCorrectionConfig::weak_reset_after` (`basalt_euroc_localize_demo
  --weak-reset-after N`, `visloc_map_localize_node`'s `weak_reset_after`,
  opt-in): N consecutive fixes the correction rejects, weak ones among
  them, replace its offset when they agree and the odometry moved farther
  than they agree within. For a VIO that drifted beyond every gate while
  only weak fixes came. OpenLORIS corridor1-1 against a corridor1-5 map,
  monocular VIO without wheels: 20.1 to 7.0 cm median; the office matrix
  is unchanged except office1-7 on the old mono map (32.3 to 20.0 cm). See
  docs/odometry_fusion.md.
- docs: the OpenLORIS market VIO's 6 % scale error comes from that session's
  shipped stereo calibration (the ground truth and wheels agree). Corrected from
  the wheels (baseline x 0.9185), the market map's ATE halves (222 to 112 cm),
  and localization with the wheels fused goes from 244 to 152 cm.
- docs: an outdoor run in RNE (Tanks and Temples truck street, people
  walking just ahead). The walkers make the VIO run off (all fixes then
  rejected); with `--vio-wheel-velocity` the recommended setting holds at
  2.5 cm.
- `visloc_map_localize_node`'s `recover_after` and `visloc_vio_node`'s
  `map_recover` (opt-in): after that many full fixes in a row are rejected
  without agreeing among themselves, the map node bumps `vio_recover` and
  the VIO node resets its estimator. With `map_prior` and `static_hold` on a
  monocular VIO without wheels, OpenLORIS-Scene office1-1 replayed over DDS
  goes from 437 m to 15.1 cm and office1-3 from 145 cm to 9.17 cm; it does
  not fire on the three replays that held. See `docs/odometry_fusion.md`.
- `basalt_euroc_localize_demo --vio-recover N`: after N full fixes in a row
  are rejected, without agreeing among themselves, the VIO is rebuilt and
  the correction starts over. With `--vio-static-hold` and the map prior on
  a monocular VIO without wheels, no run on five OpenLORIS-Scene query/map
  pairs diverges (office1-1, every 10th image: 231 m to 14.2 cm), and it
  fires on no other run. Not yet in the ROS 2 nodes. See
  `docs/odometry_fusion.md`.
- `visloc_map_localize_node -p profile:=dynamic_indoor`: the defaults measured with
  people about (`init_warmup_s` 3 and, with `fusion:=true`, `fusion_source_check_s` 1 and
  `fusion_seed_s` 3), each still overridable; the node logs the values it uses.
- `gsplat_cpu_train` colours the points of a model whose points are all
  white (as this repository's SfM writes them) from the training photos.
  bonsai from `unordered_sfm_demo` poses, 7,000 steps: 23.67 -> 25.55 dB
  (30.03 dB from the dataset's COLMAP model). See
  `docs/gsplat_cpu_trainer.md`, "From photos, with no GPU".
- `visloc_basalt::vio::StaticHold`, `basalt_euroc_localize_demo
  --vio-static-hold` and `visloc_vio_node`'s `static_hold` (opt-in): from a
  static start, a zero velocity in the VIO window on every frame until the
  IMU first shows motion. With the map prior on a monocular VIO without
  wheels it stops the run-away the prior can start while the robot stands
  still: OpenLORIS-Scene office1-7, replayed through ROS 2, 14 m to 2.88 cm.
  See `docs/odometry_fusion.md`.
- `--fusion-seed-s S` (`basalt_euroc_localize_demo`) / `fusion_seed_s`
  (`visloc_map_localize_node`), off by default: the fusion starts from the
  warm-up's fixes that agree under one odometry, not one fix, so the source
  check leaves a VIO that is wrong from the start out at once. RNE a2 / a4
  (people ahead): worst pose 37 / 22 cm -> 4.5 / 14 cm, RMSE 2.4 / 2.8 ->
  1.9 / 2.2 cm; neutral on OpenLORIS cafe.
- `visloc_map_localize_node -p fusion:=true` (off by default) subscribes
  `odom2`, a second odometry (e.g. the wheels next to the VIO on `odom`),
  and fuses both with the fixes in `MapFusion`; `map_pose` and
  `map -> odom` follow the fusion. Parameters `odom_noise`, `odom2_noise`,
  `odom2_body_offset` and `fusion_source_check_s`; `/diagnostics` reports
  the stretches the source check left out. Once set, the fusion takes the
  fixes within 15 cm / 3 deg of its own prediction, so a runaway first
  odometry cannot turn good fixes away.
- `MapFusionConfig::source_check_window_s` (`basalt_euroc_localize_demo
  --fusion-source-check-s S`, off by default): at every fix, an odometry
  whose motion disagrees with the fixes' is left out of the fusion while it
  does. On RNE with people walking just ahead of the robot, VIO + wheels +
  map prior + warm-up goes from 5.2 / 3.7 cm to 2.4 / 2.8 cm and stays at
  1.0-1.1 cm where the camera is clear; neutral on OpenLORIS cafe
  (`docs/dynamic_obstacle_localization.md`).
- The wgpu trainer takes a depth prior, as gsplat-cuda's: `gsplat_train
  --depth-prior DIR --depth-weight W --depth-every N` trains the rendered
  depth against `DIR/<image name>.bin`, e.g. `000000.jpg.bin` (a LiDAR scan projected into each
  view) with a relative L1. On three KITTI street segments posed by LiDAR SLAM
  (w = 10 chosen on one, every 4th step), the held-out median depth error
  against the projected scans falls from 6.1 % to 2.3-2.7 % with eval PSNR
  within -0.03..+0.35 dB; training takes ~1.6x as long on lavapipe.
- `gsplat_cpu_train --strategy brush`: brush's refine strategy, rates, aux
  losses and mean noise on the CPU trainer, as `gsplat_train --strategy
  brush` (`docs/gsplat_cpu_trainer.md`). bonsai `images_8`, 7,000 steps:
  31.39 dB in 1,168 s against `gsplat_train`'s 31.40 / 31.43 dB in
  1,775 / 1,709 s.
- `gsplat_train --seed`; `--mean-noise` and `--aux-weights` on both
  trainers (brush ablations).
- `visloc-gsplat-cpu`, a pure-CPU 3DGS trainer: no GPU, wgpu or lavapipe
  (`docs/gsplat_cpu_trainer.md`).
  - Projection, binning, both rasterizer passes, L1 + D-SSIM, Inria
    densification and a deferred sparse Adam (GS-Scale) on the host, with
    `gsplat_train`'s defaults.
  - Mip-NeRF 360 bonsai, 4 vCPUs: 1.50x faster than `gsplat_train` at
    390x260 over 7,000 steps (29.95 against 29.89 dB) and 1.38x at 780x520
    over 3,000 steps (28.93 against 28.86 dB).
  - Opt-in: a coarse-to-fine resolution schedule (`--res-schedule`, 10-17%
    for ~0.3 dB on two of three scenes), strided pixels (`--stride 2`, not
    worth it here) and an experimental per-gaussian Gauss-Newton step after
    3DGS² (`--optimizer newton`; 2.8x slower than Adam in wall time).
  - `visloc-gsplat-train` gains a `host-loss` feature: its host L1 / SSIM
    without wgpu.
  - A survey of 2024-2026 fast-training papers ranked for a CPU trainer
    (`docs/research/`, in Japanese).
- The 3DGS street simulator moves to Robot Native Engine (RNE)
  (`docs/rne_migration.md`). The ROS 2 simulator (`gs_sim.py` with Nav2) is
  frozen as the reference.
  - `rne_bundle.py` (and `real2sim.py --export-rne DIR`) writes a street as
    a bundle for RNE's example 163: the splat manifest, the solid and lane
    maps (`rne_nav` JSON), the ground grid, the walk, the kerbs and the
    robot model as gaussians.
  - `rne_crowd.py` adds the crowd: the start of `people.Crowd` with the
    run's seed, and every agent at 12 gait phases as 3DGS PLYs.
  - `visloc_map_localize_server` is `visloc_map_localize_node`'s core over
    stdin and stdout. It loads the map once and answers one image per line,
    with an optional prior.
  - On the OverMaps360 street in RNE:
    - On ground truth: 4/4 goals, no contacts, 9.9 s on the kerbs.
    - On visloc-rs fixes: 4/4 goals, pose RMSE 5.5 to 8.6 cm.
    - With the crowd, over 4 seeds: 4/4 goals, nobody on the road, nobody
      within 6 cm of the robot's body.
    - Headless, a drive takes seconds; a Nav2 run took 40 minutes.

- **Map fixes and wheel speed inside the VIO.** The Basalt estimator takes
  external factors (`BasaltVioEstimator::add_external_factor`: a pose
  prior, a body velocity) in its window; none are queued by default, so its
  output is unchanged. `basalt_euroc_localize_demo --vio-map-prior
  --vio-wheel-velocity` and the ROS 2 `visloc_vio_node`'s `map_prior` /
  `wheel_velocity` (fed by `visloc_map_localize_node`'s new `odom_fix`)
  use them. On OpenLORIS-Scene office the map error falls 8-22% with a
  stereo VIO, and a monocular VIO (`--mono`) with them matches the stereo
  one (1.40-5.82 cm against 8-50 cm without). See
  `docs/odometry_fusion.md`.
- `visloc_localization::MapFusion` (`--fusion`): a sliding-window pose
  graph over several odometries and the map fixes, which keeps a map pose
  through a VIO outage when a second odometry (wheels, legs) is fused.
- `scripts/synthesize_leg_odometry.py`, a synthetic legged odometry for
  testing; `ros2/visloc-ros2/examples/euroc_dds_replay.rs`, a DDS player
  and recorder for running the ROS 2 nodes on recorded data without ROS 2.
- `configs/basalt/variants/official_euroc_ds/euroc_config_mono_static_start.json`.
- **View diagnostics for map localization** (measurement only, for the
  dynamic-obstacle work in `docs/dynamic_obstacle_localization_plan.md`).
  `visloc_localization::{ExpectedVisibility, ImageGrid, view_diagnostics}`
  count the image cells holding inliers and the landmarks the map's nearest
  keyframes saw from the camera's pose that went unmatched.
  `basalt_euroc_localize_demo --diagnostics FILE [--diag-grid N]
  [--eval-mask-dir DIR]` writes them per attempt; every other output is
  unchanged (checked byte for byte with and without). Scripts:
  `tum_rgbd_to_euroc.py` (TUM RGB-D queries in the EuRoC layout),
  `synth_drift_odometry.py` (a drifting odometry from a ground truth) and
  `eval_dynamic_localization.py` (scores the runs). Results in
  `docs/dynamic_obstacle_localization.md`.
- `basalt_euroc_localize_demo`: opt-in fix-quality and correction-start
  switches, all off by default: `--min-inlier-cells K`
  (`visloc_localization::apply_inlier_spread_gate`), `--min-inlier-ratio R`,
  `--init-fixes N`, `--reset-after N` and `--init-min-inliers N`. On TUM
  walking_rpy, starting the correction only from fixes with 35 inliers or
  more takes the map pose from 10.0 to 3.2 cm RMSE
  (`docs/dynamic_obstacle_localization.md`).
- `OdomCorrectionConfig::init_warmup_s` (`--init-warmup-s`): start the
  correction from the strongest agreeing fixes after a warm-up, instead of
  the first two that agree (TUM walking_rpy 10.0 → 2.9 cm, no threshold to
  tune; not better on Bonn), and `init_min_travel_m` / `init_min_turn_deg`
  (recorded as not recommended). `visloc_map_localize_node` takes
  `min_inlier_cells` and `init_warmup_s`; all off by default.
- `lamaria_batch_ba.py online --jump-gate`: a window whose initial cost per
  observation jumps past this many times the window before's drops
  observations over 3 px from its first iteration. The BA chain passes
  `--jump-gate 3` for a monocular run in low light; on LaMAria
  sequence_4_3 (test) it removes a 25 m offset the online windows put in the
  first six minutes, and it never fires on the Low light training
  sequences. See `docs/lamaria_mono.md`.
- `scripts/lamaria_gps_bend.py` bends a LaMAria trajectory's slow heading
  and scale drift toward its recording's own GPS fixes. It works as a 2D pose
  graph on nodes every 5 s, with Cauchy pulls toward the fixes, and runs only
  when the median residual to the fixes is 4 m or more. On the six training
  monos with injected drift, the bent cases above the gate gain 31.6 CP
  points on average. No training mono reaches the gate on its own. See
  `docs/lamaria_mono.md`.

### Changed

- `Renderer::render_async` returns `Result<(), GpuError>`: a readback the
  GPU does not hand back (a lost device, a software adapter giving up) is
  the new `GpuError::Readback` instead of a panic, and the renderer stays
  usable. The web viewer skips that frame and says so, where it used to
  abort the whole page.
- `gsplat_studio`'s Save now suggests `edited.sog`: the smallest of the
  four formats and the closest to the original on a trained scene.

- `visloc-gsplat-cpu` Adam skips SH bands past the active degree (their
  gradient and moments are exactly zero until the band switches on) and
  vectorizes the colour update. Results are bit-identical. bonsai
  `images_8` brush, 7,000 steps: update stage 53.8 to 44.2 ms/step, total
  1,433 to 1,413 s; most of the gain is in the first 3,000 steps.
- `visloc-gsplat-cpu` rasterizer: a splat's rows and 8-lane half rows are
  bounded by the exact `alpha = 1/255` ellipse (f64, widened for the
  pixel loops' rounding) instead of a one-pixel pad, which left 28% of the
  walked half rows empty. Results are bit-identical. bonsai `images_8`,
  7,000 steps: brush 1,413 to 1,184 s, Inria 1,156 to 1,043 s.

### Fixed

- The Copper tasks now compile with cu29's `reflect` feature, which Copper's
  monitors and debugger use. That feature requires tasks to be
  `Send + Sync`, and the threaded VIO's and map localization's result
  channels were not `Sync`. A compile-time check now keeps every task
  `Send + Sync`. `ThreadedVio::drain` takes `&mut self`.
- The Copper README claimed `--log` could be replayed. The graphs do not
  log their copperlists, so `--log` holds only the text log. The README
  now says how to record a graph for replay. A new test records the map
  feedback loop and replays it from the log, and the replay matches the
  recording byte for byte (`tests/replay.rs`).
- `basalt_vio_stream_server` answers corrections in the VIO world of the
  mapper's first keyframe (its yaw and position): the mapper leaves the
  gauge free, and a merge that turned the map's start moved no answer.
- The online mapper's background optimize passes the loop-closure factors
  under `loop_closure_factors`; only `finalize` used them before.

- `.ply` reading: a header whose vertex count overflows (`element vertex
  99999999999999999999` or 2^64-1 times the row size) is an error, not an
  overflow panic in debug or a wrapped size check in release; a count that
  is not a number is an error instead of an empty scene; and a vertex
  property that is not `float` is refused instead of shifting every column
  after it.

- SOG (`encode_sog`, `gsplat_studio`'s and `gsplat_edit`'s `.sog`) lost the
  largest gaussians' scales: the 256-entry codebooks were started at the
  quantiles, so a sparse tail shared one entry and came back up to about 3x
  too big or small. Half the starting entries are now spread evenly over
  the range. On a trained courtyard splat (210k gaussians) the worst view
  against the original render goes from 25.1 to 41.5 dB, and the cost
  against the photos from -1.85 to -0.23 dB, at the same size. The new
  `splat_format_fidelity` example measures this on any trained splat.

- `gsplat_render_server --depth`, `gsplat_train` and every other user of the
  host rasterizer (`Renderer::set_cpu_raster`, the default on a software
  adapter) could panic in `bytemuck::cast_slice`
  (`TargetAlignmentGreaterAndInputNotAligned`): the read-back helpers
  returned `Vec<u8>`, which is only byte-aligned, and their callers viewed it
  as `u32` / `f32`. They now return 4-byte words. The same reads in
  `sift-gpu`'s matcher and `ba-gpu`'s solver copy instead of casting. Seen on
  a 608k-gaussian KITTI splat, every render.
- `gsplat_train --depth-prior`, `gsplat_train_cuda --depth-prior` and
  `gsplat_mesh_cuda --depth-maps` on a fisheye (`OPENCV_FISHEYE` and the
  other equidistant models): the depth files hold camera z, but a fisheye
  view's depth channel is the distance from the camera centre, so the prior
  pulled the depth short by `cos θ` off the axis. A fisheye view's map is now
  turned into distances when it is read
  (`PinholeCamera::depth_z_to_render`); pinhole views are unchanged.
- `basalt_euroc_localize_demo --fusion` now feeds its fusion as
  `visloc_map_localize_node` does (gated on its own prediction, restarted
  from fixes that move as one odometry, weak fixes left out, the
  correction's pose until it has one). It used to take only the fixes the
  correction accepted, so a runaway VIO kept it from every fix: RNE outdoors
  with people ahead, 15.5 m -> 2.2 cm after the start. Office1-7 unchanged.
  `visloc_localization::fixes_move_as_one_source` is shared by both.
- `visloc_map_localize_node` with `fusion:=true`: three faults that kept a
  runaway VIO in the map pose (RNE outdoors with people ahead, through the
  nodes: 1756 m to 2.2 cm after the start):
  - the fusion never started when the correction had started from weak
    fixes and then rejected every full fix against the VIO; it now starts
    from three fixes that agree under one odometry;
  - `MapFusion`'s source check cleared a runaway source's verdict at the
    first fix after a gap longer than its window, and at a fix that every
    source disagreed with; such checks now leave the verdicts as they were.
- The mapper drops detector corners that the Double Sphere model cannot
  unproject instead of failing the map (OpenLORIS market's right fisheye).
- `scripts/openloris_to_euroc.py`: the Double Sphere fit keeps only the
  Kannala-Brandt rays that invert cleanly and holds alpha below 1 (market's
  right lens: 159 px to 0.149 px RMS).
- `visloc_map_localize_node` with `fusion:=true`: a fusion carried more
  than 15 cm off (fixes missing while the VIO ran off) never took a fix
  again. It now restarts from three consecutive rejected fixes that move as
  one odometry did. RNE a4 with a lighter VIO config on one core: 7.6 m ->
  4.4 cm.
- `visloc_vio_node` with `mono:=true` now matches the offline demo. It reads
  `config.vio_init_accel_average_s` and starts the stream as the EuRoC
  reader does, levelled by the mean IMU sample over that span instead of
  one sample. `max_iterations` now defaults to the config's with `mono`
  (stereo stays at 3). On OpenLORIS office1-6 with a monocular map,
  replayed over DDS, the error goes from 57.8 to 7.87 cm, and from 1.88 to
  1.30 cm with `map_prior` and `wheel_velocity`. See the ROS 2 README.

- `visloc-gsplat-cpu`: the dense Adam path (brush, `--dense-adam`) left
  each gaussian's last-updated step stale, so every refine and evaluation
  replayed phantom momentum steps; this was the 0.35 dB gap to
  `gsplat_train --strategy brush`. `--no-densify` now also turns off
  brush's refine, as in `gsplat_train`.

## 0.5.0 - 2026-11-24

### Added

- **Selectable P3P solver for wall-heavy scenes** (`P3PSolver`, `P3P`
  in `visloc_vision::pnp`). Adds Lambda Twist (Persson & Nordberg 2018)
  next to Grunert. Grunert's quartic divides by terms that go through zero
  when the camera faces a wall head-on. Lambda Twist works from the depth
  constraints' quadratic forms, puts the longest side in the pair both
  conics share, polishes each root with Gauss-Newton, and is closed form
  throughout (Cardano, the known zero eigenvalue, the pose from the two
  congruent triangles without an SVD). Over 149k noise-free triples on
  walls tilted 0-85 degrees (`wall_scan`, an ignored test): no triple
  without a correct pose against 4 for Grunert, camera-centre error over
  wall distance median 4.8e-15 vs 1.7e-13 and p99 1.2e-11 vs 1.1e-7, and
  0.9 us per solve against 6.3 us. Grunert stays the default, so
  earlier results do not change. Choose with `p3p_solver` on
  `visloc_map_localize_node`, `--p3p-solver` on
  `basalt_euroc_localize_demo` and `nav_sim_drive`, and
  `SimRobotConfig::p3p_solver`, and as `PnpMinimalSolver::P3pLambdaTwist`
  (`--pnp-solver p3p-lambda-twist` in `localize_openloris_map` and
  `localize_rne_map_sequence`, `pnp_solver="p3p-lambda-twist"` in Python).
  In `nav_sim_drive --laps 2` (the
  apartment) both reach 34/34 waypoints at 2.4-3.1 cm RMSE, but the drive
  is not deterministic: the same settings twice gave 2.3 and 3.0 cm, so no
  difference between the solvers shows there. On real images (TUM-VI
  room2 localized in a map of room1, `basalt_euroc_localize_demo`) the
  two solvers gave the same result on 2881 of 2882 images (median pose
  difference 0): with real noise the solver is not what limits
  localization. That map localizes room2 to only about 20 cm against the
  motion capture with either solver, though SLAM on room1 is at 1 cm; the
  map's OPENCV_FISHEYE fit of TUM-VI's camera is off by up to 8.7 px at
  the image edge, a likely cause, not looked into here.
- **`PnPRansac::inlier_refits`**: after the final refinement, re-collect
  the refined pose's inliers and refine again (until the set stops
  changing, a round stops improving the score, or N rounds). The RANSAC
  winner comes from a three-point sample, and the outliers that happen to
  sit within the threshold of that noisy pose were fitted too. On
  synthetic scenes with 1 px noise and 30% outliers (`inlier_refit_scan`,
  an ignored test), 3 rounds cut the camera-centre error by about 20% at
  the median and 25% at p90, on walls and on 3D scenes alike, which brings
  it to that of a refinement from the true pose on the true inliers. 0,
  the default, keeps the single refinement, so earlier results do not
  change. `inlier_refits` on `visloc_map_localize_node`, `--inlier-refits`
  on `basalt_euroc_localize_demo` and `nav_sim_drive`.
  On TUM-VI room2 (above), 3 rounds localized a few more images at the
  inlier threshold (147 to 152 at 30, 371 to 375 at 20) at the same
  accuracy.
- **Faster search of dense maps** (`basalt_euroc_localize_demo`):
  `--fast-radius` (the radius search through the packed index;
  `BinaryLandmarkIndex::landmarks_within`, `match_among_threaded`),
  `--prior-hold N`, `--threads N` and `--no-global-with-prior`. On a
  681k-landmark map, 300 images of a second walk took 150 s instead of
  564 s, with 169 of the 175 fixes kept. A failed image no longer reports
  the previous image's pose.
- `scripts/openloris_to_tum_rgbd.py`: OpenLORIS-Scene's D435i colour and
  aligned depth as a TUM RGB-D sequence with motion-capture camera poses.
  A map of office1-1 localizes office1-6 (2.8 days later, furniture moved)
  63% of the time at 2.4 cm median.

- **Selectable PnP solver for wall-heavy scenes** (`LocalizationConfig::pnp_solver`,
  `visloc_vision::pnp::PnpMinimalSolver`). The default localization
  pipeline's RANSAC can now use P3P instead of the 6-point DLT, which is
  degenerate when the matched landmarks are coplanar (a view of one wall).
  `PnpMinimalSolver::Dlt` stays the default, so existing results do not
  change. A built pipeline switches with `set_pnp_solver` /
  `with_pnp_solver`. Also `--pnp-solver dlt|p3p` in
  `localize_openloris_map` and `localize_rne_map_sequence`, and
  `pnp_solver="p3p"` in the Python `localize` / `estimate_pose_pnp_ransac`.
  On a synthetic 25-point wall, DLT fails and P3P recovers the camera centre
  to under 0.1 mm. API change: the default pipeline type is now
  `LocalizationPipeline<_, _, LocalizationRansac>`
  (`PnPRansac<PnpMinimalSolver>`). Code that names
  `LocalizationPipeline<_, _, PnPRansac>` and calls `default()`, `new` or
  `with_candidate_selector` must switch to `LocalizationRansac`.
- **`visloc_vio_node` drives on through lost tracking on wheel odometry**
  (`wheel_odom_topic`, `visloc_ros2::odom_bridge`). A lost-tracking reset
  no longer silences the outputs: the pose follows the wheel odometry until
  tracking holds again, then the new estimator continues from there. The
  `odom` frame never jumps, so no `odom_reset` is published. In Gazebo, a
  5 s camera blackout no longer stops the robot: it reached 5/5 goals at
  the first try (1.62 m driven blind) in 3 of 4 runs. The fourth run got
  no goal through, because Nav2's controller never received `map -> odom`.
  `nav.launch.py wheel_odom:=`.
- **People in the 3DGS simulator** (`gs_sim.py --pedestrians N`,
  `gs/people.py`): they walk the route in the camera, drawn over the splat
  by depth, and in the scan. With eight people on the 360-degree street,
  Nav2 reached 4/4 goals with no contacts, at 4.2 cm `/map_pose` RMSE.
  `chase_video.py` draws them. They are gaussians rendered with the scene
  by default (`gsplat_render_server --dynamic`, `GpuScene::write_range`).
  `--cyclists` adds bicycles with pedalling riders. Everyone keeps clear of
  the robot and of each other (no overlap over 2 cm). With 6 walkers and 2
  cyclists, Nav2 reached 4/4 goals at the first try at 3.5 cm RMSE.
  `--dog-walkers`, `--strollers` and `--cars` (on a road estimated from
  the splat's grey ground, or given with `--road FILE`) add more traffic.
- **`gs/real2sim.py`**: an Insta360 `.insv` walk to a simulator, its map
  and, with `--nav`, Nav2 in one resumable command. It took about 1 h 45
  min on 4 CPU cores for a 121 m walk.
- **Appearance robustness for maps of rendered images**:
  `tum_rgbd_save_map --smoothing-sigma` and `--local-contrast` (recorded in
  `map.json`, so the localizers prepare queries alike).
  `gs/perturb_replay.py` sweeps darkening, gamma, noise, blur, synthetic
  night and patches over a replay. Smoothing keeps 838 of 858 images
  localized under σ 10 noise, where the plain map gets 218 fixes, metres
  wrong. `gs/real_map_test.py` localizes real held-out photos, splat
  renders and a second walk against a map of real photos. With
  `tum_rgbd_save_map --min-observations 1`, a real-photo map localizes
  58% of a second walk's images 12 minutes later (from 12%), all
  consistent with that walk's SfM, at 6x the search time.
- **Real to sim: a robot simulator made of a 3D Gaussian splat** (docs/navigation.md,
  `ros2/visloc-ros2/gs/`). From public photos (TUM RGB-D's Pioneer hall),
  visloc-rs's SfM (put in metres by a 7-number fit to the motion capture,
  3.7 cm RMSE) and 3DGS (held-out PSNR 25.0 dB) make the world;
  `gs_sim.py` drives a robot through it with the camera rendered by the new
  `gsplat_render_server` (pose in, image and optionally depth out), wheel
  odometry, a scan of a collision grid built from the splat, and `/clock`.
  Nav2 on `visloc_map_localize_node` reaches 5/5 goals with no contacts at
  8.7 cm `/map_pose` RMSE, on a map built from the splat's renders
  (`render_tum_seq.py`); a map of the real images localizes 4 of 450
  rendered images. Also `gsplat_train --alpha-mask`, `level_sfm.py`;
  and from a public 360-degree street walk (OverMaps360, its own IMU for
  scale, no ground truth), Nav2 reaches 4/4 goals along 121 m at 3.6 cm
  `/map_pose` RMSE with a longer projection window (`equirect.py` renders
  the robot's 360-degree view for videos).
- **Robot navigation with Nav2** (docs/navigation.md). New crate
  `visloc-navigation`: `OccupancyMapper` builds the 2D occupancy grid of a
  visual map from its landmarks and camera-to-landmark rays (a 2.5D log-odds
  grid, so low furniture survives rays passing over it), written in ROS
  `map_server` format; `examples/visual_map_to_occupancy.rs` converts a saved
  map for Nav2. `visloc_navigation::sim` simulates a camera robot (textured
  apartment, differential drive, drifting wheel odometry, synthetic
  detections, depth scan, mapping run) and `sim_robot` localizes it with
  visloc's pipeline (P3P-RANSAC) and `OdomCorrection`. New ROS 2 node
  `visloc_nav_sim_node` (with `sensor_msgs/LaserScan` and
  `geometry_msgs/Twist`), `launch/nav_sim.launch.py`, Nav2 parameters without
  AMCL, and `tools/nav_sim_goals.py`. Nav2 Jazzy in simulation: 5/5 goals at
  3.8 cm pose RMSE and 0 collisions on visloc localization, 0/5 on wheel
  odometry alone, 5/5 with an unmapped obstacle (replanned). ROS-free:
  `examples/nav_sim_build_map.rs`, `examples/nav_sim_drive.rs`. In Gazebo
  (`ros2/visloc-ros2/gz/`: world with rendered stereo cameras, IMU and lidar,
  mapping recorder, goal runner): Nav2 on the real nodes
  (`visloc_vio_node` + `visloc_map_localize_node`) and a map from visloc's own
  SLAM reaches 5/5 goals at 1.6 cm `/map_pose` RMSE, and 5/5 with an
  unmapped box (lidar obstacle layer, detour). The Gazebo Nav2 parameters
  lower both obstacle-height limits, since the SLAM map's frame starts at
  the IMU, 0.5 m above the floor. `visloc_vio_node` detects lost tracking
  (`lost_min_observations`, `lost_max_speed`; off by default): it resets the
  estimator and publishes nothing until tracking holds again, and announces
  each reset on `odom_reset`, on which `visloc_map_localize_node`
  relocalizes (it used to keep its old `map -> odom` across a VIO reset). A
  5 s camera blackout in Gazebo: the robot stops within 7 cm and goes on
  1 s after the cameras come back (5/5 goals, 4.4 cm max error), instead of
  driving 1.5 m blind with up to 43 cm of error. A threshold of 20
  observations raised a false alarm under extra CPU load; 10 did not. The
  Gazebo goal runner can turn a robot that stopped in front of a bare wall
  until it relocalizes (`--spin-after`). A 3D video of the runs:
  `docs/media/gz_nav2_blackout_3d.mp4`.
  In the public Depot warehouse (OpenRobotics, Gazebo Fuel, CC BY 4.0;
  `gz/make_depot_world.py`, which projects its meshes into a collision grid,
  and `--scene` for the route and goal tools): SLAM within 4.0 cm of the
  ground truth over 115 m, 5/5 goals at 6.1 cm `/map_pose` RMSE through the
  blackout with the monitor (20 cm max error without). Map localization now
  carries the last map pose over an odometry reset as a projection prior
  (`reset_prior_s`): without it the robot did not relocalize there.
  `scripts/plot_nav_sim.py` draws the runs.
- **GPS priors in incremental SfM (COLMAP `pose_prior_mapper` /
  `use_prior_position`).** `IncrementalSfmConfig::position_priors` takes a
  prior camera centre and per-axis σ per image.
  - **What it does.** Once three registered images have one, every global
    and periodic BA first aligns the model to the priors with a robust,
    deterministic Sim(3). It then adds a covariance-weighted camera-centre
    prior in place of the anchor/scale-anchor gauge. The model comes out
    metric in local ENU.
    - Every prior stays in the BA, under a Cauchy loss by default (COLMAP
      uses least squares; `--gps-prior-least-squares` restores that).
    - Without priors, or with fewer than three, nothing changes.
  - **Inputs.** `visloc_io::gps_prior` reads EXIF GPS and a
    `NAME LAT LON ALT [STD_H [STD_V]]` (or Cartesian) prior file and
    converts fixes to ENU (exact WGS84).
  - **CLIs.**
    - `unordered_sfm_demo --gps-priors FILE | --gps-priors-from-exif`
      (incremental mapper).
    - In the `colmap` shim, `feature_extractor` stores EXIF GPS, and
      `pose_prior_mapper` / `mapper --Mapper.use_prior_position 1` use it.
    - Both write `enu_origin.txt`. σ defaults to 1 m per axis, as COLMAP.
  - **Real onboard GNSS** (gravel-mine UAV set: 158 nadir images, low-cost
    GNSS, a reference adjusted against surveyed control points; default
    SIFT).
    - The block's shape is right to 2.5 cm with priors, 0.47 m without.
    - Camera positions land at 0.18 m once the GNSS's constant bias is
      removed; the GNSS itself scatters 1.72 m.
    - Least squares, Cauchy and σ 5/10 m are all equal there.
  - **ETH3D courtyard, simulated GPS** (σ 0.5/0.5/1 m, two 30 m jumps):
    38/38 registered, RMSE 0.30 m with the Cauchy default, 1.21 m with
    least squares.
  - **GPS pair selection** (COLMAP `spatial_matcher`):
    `unordered_sfm_demo --pair-source spatial` and `colmap spatial_matcher`
    pair each image with its nearest fixes (50 neighbours within 100 m,
    horizontal; `visloc_io::gps_prior::spatial_pairs`).
    - On the gravel set they recover 2,748 of the 2,781 pairs exhaustive
      matching verifies, from 37 % of the candidates.
    - VLAD retrieval was as good and cheaper there with the default SIFT.
  - Details in docs/gps_prior_sfm.md.

- **Localize a photo whose focal length is unknown**
  (`LocalizationPipeline::localize_with_unknown_focal`, `UnknownFocalLocalization`):
  P4Pf RANSAC (`visloc_vision::pnp::estimate_pose_with_focal`, minimal solver
  vendored from OpenMVG-rs) estimates the focal length from the 2D-3D
  correspondences, then the usual estimator and quality gate run with it.
  Leave-one-out on the browser SfM's courtyard sample: 36/38 localized at a
  1.03% median centre error, like the true-focal oracle (1.13%), against
  351% with the no-EXIF prior (docs/unknown_focal_localization.md,
  `bindings/sfm-web/examples/unknown_focal_loo.rs`).

- **`merge_maps` merges maps of another calibration of the rig**
  (another day's): a camera that differs from the base map's under the same
  id is added under a new id (`MergedMap::camera_ids`), instead of failing
  with `CameraMismatch`. `basalt_map_merge` records such a session's
  `t_imu_cam` in `map.json`. `scripts/euroc_stereo_to_rgbd.py` turns a
  rectified stereo sequence and its SLAM trajectory into the RGB-D layout of
  `tum_rgbd_save_map` (`--keep-world` keeps a visual-inertial world), and
  `fetch_kitti_raw_drive.py --colour-frames` fetches the colour cameras of
  chosen frames. Three KITTI raw drives on two days merge into one district map at
  1.12 m RMSE against the OXTS (docs/basalt_map_localization.md, GIF under
  KITTI's CC BY-NC-SA 3.0). `render_map_merge_gif.py --zoom` adds a
  close-up of where a session joined, `--drive` a street-level drive along a
  session's trajectory.

- **Maps from TUM RGB-D sequences, merged across sessions**
  (`examples/tum_rgbd_save_map.rs`). It saves a map in the layout
  `basalt_euroc_online_slam_demo --save-map` writes, from the RGB images,
  their depth and a trajectory (the virtual-stereo VO), levelled by the
  Kinect's accelerometer or, without one, the map's largest horizontal
  plane. `basalt_map_merge` merges four parts of fr3_long_office_household,
  each seeing one side of the desks, into the whole office at 13.1 cm RMSE
  against ground truth (docs/tum_rgbd_benchmark.md).
- **Map-merge GIFs** (`scripts/render_map_merge_gif.py`): separate SLAM maps
  growing in their own frames, then moved by the merge's transforms; with
  `--cloud`, RGB-D colour clouds (`scripts/rgbd_map_cloud.py`). EuRoC's five
  Machine Hall flights in one map at 6.2 cm RMSE (README), OpenLORIS-Scene's
  office over three days at 4.6 cm.

- **CUDA trainer: Mip-Splatting's 3D smoothing filter (opt-in,
  `gsplat_train_cuda --filter3d 0.2`, `CudaTrainer::set_filter3d`).**
  - **How.** Each gaussian's covariance gains `0.2 (z / fx)^2`, the finest
    footprint a training camera gives it. Its opacity is scaled so its
    integral stays the same. The filter is recomputed every 100 steps and
    after each refine.
  - **The step.** It renders and differentiates the filtered parameters,
    then chains the gradients to the raw ones (ABI 18).
  - **Output.** Renders, meshes and the written splat carry the filter.
  - **Evaluation at other resolutions.** `--eval-zoom <dir>` scores the
    held-out views on images at another resolution.
  - **Mip-NeRF 360, nine scenes, at the training resolution.** Level:
    27.89 dB on average against 27.86, with 0.4% more training time.
  - **Trained on `images_4`, rendered at 2x** (`images_2`): bonsai
    +1.38 dB and room +0.76 dB. At 0.5x (`images_8`) both gain
    +0.36-0.38 dB (docs/gsplat_cuda.md, "Mip-Splatting's 3D filter").

- **`visloc_vio_node` with the online mapper, through `ros2 bag play` on ROS 2
  Jazzy** (EuRoC V1_01, 1.0x, Fast DDS):
  - stereo: shutdown trajectory 0.0355 m (live `map_pose` 0.0385 m), the
    same as the DDS-free replay;
  - mono: 0.034 m;
  - all 2,912 frames processed in both runs, no mapper packet dropped, and
    `map -> odom` on `/tf` for every frame (ros2/visloc-ros2/README.md).

- **`visloc_vio_node` runs monocular-inertial VIO (opt-in, `mono:=true`).**
  - The calibration is cut to one camera (`mono_camera`, default 0), and only
    `left/image_raw` is subscribed. Every image is a frame once IMU data
    covers it (`VioInputs::new_mono`).
  - With `mapper:=true` the online mapper runs on the one-camera rig.
  - `SensorPacket::right` and `StereoPair::right` are now `Option`.
  - `euroc_mapper_replay --mono` measures it on V1_01 (0.5 s averaged tilt):
    VIO 0.088 m, live `map_pose` 0.086 m, shutdown trajectory 0.040 m, the
    same as the demo's `--mono` run. No packet was dropped.

- **GNSS fusion: an opt-in robust kernel on the VO factors**
  (`GnssPoseGraphConfig::vo_robust`, `kitti_raw_gnss_vo_fusion --vo-robust
  cauchy:<c>|huber:<delta>`). A corrupted VO step is down-weighted instead
  of the correct fixes around it being rejected.
  - KITTI raw 0027 (a truck crossing) with native fixes: batch 0.61 →
    0.18 m (Cauchy 3), fixes rejected 17 → 0, window 0.87 → 0.19 m.
  - With degraded GNSS it changes nothing to two decimals.
  - On 0020 the max error grows (1.21 → 1.79 m), so it stays off by default
    (docs/gnss_fusion.md, "Robust VO factors").

- **Monocular-inertial online SLAM: `basalt_euroc_online_slam_demo --mono`.**
  The online mapper (loop closure, global BA) now runs on a one-camera rig.
  - **What changed.** The mapper's stereo stage, both batch
    `NfrMapper::match_stereo` and the online per-timestamp match, returns
    without matching when the calibration has one camera. Before, it failed
    on the missing camera 1. Landmarks then come from temporal keyframe
    matches alone. A stereo rig never takes the branch: the stereo VIO
    trajectory is byte-identical.
  - **EuRoC, all 11** (with `config.vio_init_accel_average_s: 0.5`):
    - mean ATE 0.139 m for the VIO alone, **0.062 m** with the mapper;
    - every sequence improves;
    - lower than ORB-SLAM3 mono-inertial's published values on 5 of 11
      (its mean 0.043 m);
    - scale error −1.3 % to +1.8 %.
  - **TUM-VI room1:** 0.096 m → 0.014 m (stereo online 0.011 m).
  - Details in docs/mono_inertial_vio.md, "Mapping and loop closure".

- **`config.vio_mono_camera`: which camera a monocular EuRoC replay reads
  (opt-in, 0 or 1).**
  - **Why.** V2_03's mono failure at 73 s comes from cam0 dropping every
    other frame (414 gaps, mostly 55–75 s; cam1 has none). Turning at
    about 1 rad/s, the KLT tracks then live one frame, and no landmark is
    triangulated for about 15 s.
  - **Result on V2_03.** Reading cam1 takes the mono VIO from 0.828 m to
    0.104 m (scale +19 % → −0.2 %), and mono online SLAM from 0.100 m to
    0.045 m.
  - Urgent keyframes, IMU-seeded KLT and a fourth pyramid level only got
    cam0 to 0.21–0.29 m. On V1_01, which has no gaps, cam1 is not better
    (0.052 against 0.047 m).
  - `BasaltCalibration::select_camera(index)` builds the one-camera rig.
    Absent or 0, and on the stereo path, nothing changes.

- **`visloc_vio_node` can run the online mapper (opt-in, `mapper:=true`).**
  Loop closure and global BA as in `basalt_euroc_online_slam_demo`, with
  its mapper settings, so a ROS 2 user gets loop-closed poses.
  - The estimator runs the MargData-retaining path (same trajectory, checked
    by a test) and sends mapper packets through a bounded queue to a mapper
    thread. The VIO never waits: a full queue (`mapper_queue`, 64) drops
    the packet and counts it in the status line.
  - Live output, REP-105: `map -> odom` on `/tf`, from
    `T_mapper(k) * T_vio(k)^-1` at the newest keyframe the global BA has
    optimized, plus `map_pose` and `map_path`.
  - On SIGINT/SIGTERM the node runs the mapper's final optimization and,
    with `mapper_trajectory_out`, writes every frame's loop-closed pose
    (TUM, corrections interpolated between keyframes like the demo's
    `trajectory_online.tum`). A second signal exits at once.
  - Without `mapper` the node's outputs and signal handling are unchanged.
    The mapper's output is not deterministic run to run.
  - On EuRoC V1_01, replayed through the node's own stages and mapper
    session without DDS (`ros2/visloc-ros2/examples/euroc_mapper_replay.rs`,
    paced at the recording's rate):
    - the shutdown trajectory has ATE 0.0354 m, the same as the demo;
    - the live `map_pose` has 0.0385 m, against 0.0390 m for the VIO;
    - no packet was dropped.

    Not yet run through `ros2 bag play` (ros2/visloc-ros2/README.md,
    "Online mapper").
  - `BasaltVioFrontendStage::set_retain_marg_data` runs the two-thread
    stages on the MargData path (default off, lean path unchanged). The
    demo's keyframe-correction propagation moved, unchanged, to
    `visloc_basalt::mapper_correction`.

- **VO + GNSS fusion on real data: KITTI raw with OXTS ground truth.**
  - **What.** Three `2011_09_30` drives (odometry 07/06/05; 695 m, 1.2 km,
    2.2 km). The in-repo deep-frontend stereo VO is fused with the OXTS
    positions, degraded to a simulated 1 Hz receiver: 2 m / 4 m sigma, 80 %
    Gauss–Markov with τ = 45 s, multipath jumps of 10–30 m, and a 20 s
    dropout, from a fixed seed.
  - **Result.** Batch fusion beats both inputs on every drive and seed. The
    3-seed means are 3.5–4.8 m, against 9.2–10.1 m for the SE(3)-aligned VO
    and 6.0–6.6 m for the raw fixes. The gain is much smaller than the synthetic
    improvement (5.25 → 0.90 m). The correlated receiver error is not
    averaged out, and the sliding window is worse than batch
    (docs/gnss_fusion.md, "Results on KITTI raw").
  - **Negative results.** Correct fixes are rejected when the VO fails. Near
    a crossing truck on 0027 the error peaks at 4.9 m, even with native RTK
    fixes. The deep frontend's motion-scale rescue locks at 1.57 m per frame
    while the car decelerates on 0020 (VO 30 m). Both are recorded.
  - **Defect found, opt-in fix: `GnssVoFusionConfig::gate_at_fix_accuracy`.**
    Splitting a 1 Hz fix's information over ten 10 Hz frames also loosened
    its χ²/GNC gate by √10, so multipath jumps were accepted (0 of 151
    adjacent frames flagged on 0027). With the option, consistency is judged
    at the fix's own accuracy: 74–79 % of those frames are flagged, none
    elsewhere in batch, and the 3-seed mean batch ATE drops by 0.1–0.5 m
    (one of nine runs is 0.04 m worse). The weights are
    unchanged (`GnssPoseGraph::gnss_gate_scales`). It is off by default, and
    default outputs are unchanged (synthetic demo still 0.898 m, 19 frames).
  - **New code.** `visloc_io::kitti_raw_gnss` converts WGS84 to local ENU,
    gives OXTS IMU poses and GNSS fixes, and reads the raw
    `calib_{cam_to_cam,imu_to_velo,velo_to_cam}` chain.
    `examples/kitti_raw_gnss_vo_fusion.rs` and
    `scripts/run_kitti_raw_gnss_fusion_eval.sh` run the evaluation.
    `fetch_kitti_raw_drive.py` gains `--skip-tracklets` /
    `--skip-extract-oxts`.

- **A container image: `ghcr.io/rsasaki0109/visloc-rs`.** `gsplat_photos`,
  `visloc_mvs`, `colmap_incremental_mapper` and `visloc_web` on Debian 12,
  built by the new `Dockerfile` and pushed by the release workflow's new
  `image` job for each version tag (`:<version>`, `:<major>.<minor>`, and
  `:latest` for the newest tag). The GPU paths use wgpu through Vulkan: with
  `--gpus all` (NVIDIA Container Toolkit) on the GPU, otherwise on Mesa's
  software Vulkan device (docs/docker.md).

### Fixed

- The README's street GIFs credit OverMaps360 (OverTheReality), CC BY-NC
  4.0 in every frame, and show the latest drive: the hero no longer has
  the robot down the side street, and the cars GIF shows what its caption
  says (cars passing, the crossing and its light). The chase camera skips
  the splat within 1.5 m (`--near`, new in `gsplat_render_server` and
  `Renderer::set_near_plane`), so a sign it passes no longer fills the frame.
- 3DGS sim people keep off the road. Their side offsets (±1.6 m from the
  walk, plus dodging) took them up to 1.6 m onto the road where the
  pavement is narrow. `people.pavement_edges` finds where the pavement
  ends on the road side, along the route, from the splat's colours (warm
  flags until grey or no ground). `gs_sim.py` hands it to the crowd, and
  people and bikes, except on the crossing, stay on their side of it.
  Offline, 3 seeds × 400 s: from 20-40% of samples past the edge (up to
  1.6 m) to none, and nobody stood still longer than before (24 s).
- 3DGS sim people walk along the walk (the line the 360 video was walked,
  scene.json's new `walk`, written by `real2sim.py`), not along the
  straight lines between the goals. At the side street's mouth those cut
  1.2-1.7 m towards the road, so people walked along the real zebra
  crossing in the splat. Between kerbs they keep within 0.9 m of the walk
  (`people.kerb_spans`), as on a crossing, not out into the side street.
- 3DGS sim: room round the robot's body. People kept clear of a 0.2 m
  circle while the robot drawn in the video is 0.87 x 0.70 m, so a bike
  rode through it. `gs_sim.py --robot-body` (0.6 m) keeps people off the
  body, and `gs_nav.launch.py robot_radius:=` sets Nav2's footprint (0.45
  m for this robot), so it no longer squeezes between people.

- 3DGS sim cars (`gs/people.py`): a car held up in the queue at the light
  no longer turns back mid-road and drives on the wrong side while it
  crosses over. Cars wait, keep right, and U-turn only at the road's
  ends, in a half circle.
- 3DGS sim cars look and move like cars: sedans, hatchbacks and SUVs
  lofted from side profiles (wheel arches, glass and pillars, lights,
  plates, mirrors) in street colours, with a shadow. They no longer start
  and stop at once: 2 m/s² up, at most 6 m/s² down, braking for the car
  ahead and for the line, and slowing for the U-turn.
- 3DGS sim cars drive along the street, not along the robot's route
  offset sideways (`people.fit_road_lines`, `gs_sim --no-road-fit`):
  where the route cut across a side street they had driven 26° off it.
- 3DGS sim: people no longer walk into cars. A car's footprint is its body
  (seven circles as wide as it, and its corners), not three circles with a
  waist. Walkers wait for cars on or close to the crossing and go back if
  blocked there; head-on deadlocks on the pavement resolve by brushing
  past (people and bikes only). With 4 seeds over 600 s: nobody 5 cm into
  a car, no standstill over 20 s (there had been 400 s ones).
- 3DGS sim people look and walk like people: a lofted torso (shoulders,
  waist, hips), tapered limbs, shoes, a face left clear by the hair, and
  everyday clothes (trousers or a skirt, a T-shirt, a top or a jacket,
  long hair, a bun, a cap, a backpack). Knees bend in the swing, the
  pelvis bobs, and the arms swing with a bent elbow.
- `gs/lane_map.py`: Nav2's map free only within 1 m of the walk the 360
  video was taken on, so the robot keeps to that pavement
  (`gs_nav.launch.py occupancy:=`; `real2sim.py` by default,
  `--lane-half-width`). On the street, the robot's distance from the walk
  went from 0.37 m median / 2.5 m max to 0.20 / 0.55 m; 4/4 goals, 4.1 cm
  RMSE.
- `lane_map.py` cuts the walk's detours (a walker crossing a side street
  halfway down it), so the robot crosses on the crossing at the street's
  mouth. Off the lane is very costly rather than lethal, small clumps of
  stray map points on it are cleared, `make_gs_scene.py --open-path` opens
  the sim's fence along the lane, and `real2sim.py` puts the goals on it.
- 3DGS sim: posts, sign poles and tree trunks are solid
  (`make_gs_scene.py --column-bins`). The robot had driven through them,
  since too few of their thin gaussians passed the obstacle filters.
- 3DGS sim: kerbs. Where the robot crosses a street, the kerbs are found
  in the splat's colours (`kerbs.find_kerbs`, warm pavement against grey
  road; `make_gs_scene.py --crossings`). The road between them is 10 cm
  lower, the robot pitches on its wheels over them, and it crawls at
  0.12 m/s while a wheel is on one (`gs_sim.py --kerb-speed`).

- **Stereo VO no longer hangs on KITTI odometry 01.** On raw drive
  2011_10_03_0042 the stereo VO stopped for good at pair ~326.
  - **Cause.** `kabsch_n` converted its rotation with nalgebra's
    `UnitQuaternion::from_matrix`, an iterative projection with no iteration
    limit. On a ~180° rotation from a bad RANSAC sample it cycles forever.
  - **Fix.** The same projection, capped at 1,000 iterations, falls back to
    the matrix itself, which is already a rotation. Every converging case
    gives the same bits as before.
  - **Result.** The whole drive now runs (1,170 frames in 423 s), and its
    first 260 poses are byte-identical. Its accuracy over the full highway
    drive is poor (263 m ATE against OXTS); only the first 260 frames were
    ever tuned.
  - Every other unbounded `from_matrix` call in the workspace now goes
    through `visloc_core::geometry::rotation_from_matrix` (next entry).

- **No unbounded rotation projection left in the workspace**
  (`visloc_core::geometry::rotation_from_matrix`).
  - **What.** It replaces nalgebra's `UnitQuaternion::from_matrix` in P3P,
    PnP, generalized PnP, two-view, `SO3::from_matrix`, gsplat-train's photo
    alignment, the SfM debug alignment, the Basalt mapper's loop geometry and
    six examples.
  - **How.** It runs the same iteration with a cap of 1,000 and accepts the
    result only if one more iteration leaves it unchanged, which is how the
    unbounded loop stops. A converged result has the same bits as before:
    a test checks 200 rotations and general matrices.
  - **Otherwise.** It takes the nearest rotation from the SVD, which covers
    the half turn and other cycles. A non-finite input, which also looped
    forever, now returns a rotation.

### Changed

- **Built-in SIFT defaults to the COLMAP-compatible extractor**
  (`unordered_sfm_demo --feature-extractor sift` and the `colmap` shim's
  `feature_extractor`).
  - The VLFeat/COLMAP-compatible detector (subpixel localization) and
    descriptor, with `gsplat_photos`' settings (L1-root, magnification 3,
    two orientations, larger scales first).
  - The historical extractor reports integer-pixel keypoints. It stays
    behind `--sift-legacy`, and is also used, with a note, when a flag
    only it supports is given (`--sift-affine`, `--gpu-sift`, ...).
  - **ETH3D courtyard** (38 photos): 38 registered instead of 23, and the
    prior-free shape error is 0.088 m instead of 2.15 m.
  - **Gravel-mine drone block:** 158 registered instead of 142–147, and
    the shape error with GPS priors is 2.5 cm instead of 0.6 m.
  - **The `colmap` shim** registers 37 of the 38 courtyard photos instead
    of 12.
  - The shim keeps the legacy extractor with `--SiftExtraction.use_gpu 1`.
  - Feature extraction is slower: CPU only, with more keypoints matched.

- **Stereo VO: the motion-scale rescue no longer locks in on a slowdown**
  (`StereoVoFrontendConfig::motion_scale_rescue_release_full_window`, on by
  default; `--no-motion-scale-rescue-release` restores the old behaviour).
  - **The bug.** The rescue judged each step against its own rescued steps.
    During a real, sustained slowdown, every slower step counted as
    "collapsed" and was scaled back up to the old speed, for good.
  - **The fix.** Once a whole history window (20 pairs) has been rescued in a
    row, the streak is handed back to the raw step lengths and the current
    step is kept.
  - **KITTI raw, pure-Rust deep frontend:**
    - 0020: VO 30.2 → 10.2 m, GNSS-fused 24.4 → 4.8 m;
    - odometry 09: VO 122.3 → 18.5 m;
    - 0027 and odometry 01's 260-frame highway slice, which the rescue was
      tuned on, are byte-identical.
  - `online_slam_stereo_vo_kitti_demo` also gains
    `--motion-scale-rescue-max-inlier-ratio` (docs/gnss_fusion.md).

- **A manual run of the release workflow takes its release notes from its
  branch's `CHANGELOG.md`** (normally `main`) instead of the tag's, so a
  rerun keeps later edits such as 0.4.0's highlights; `notes_ref` still
  picks another ref. A new `image` input chooses whether the image is
  rebuilt.

### Fixed

- **The default SIFT was not rotation invariant** (CPU `extract_sift` and
  the GPU shaders, which mirrored it). A 180° turn of an image left 3
  ratio-test matches, all wrong.
  - **Orientation.** The isotropic orientation histogram read the gradient
    at the keypoint's row for every window row, so orientations stayed near
    0 / π whatever the image rotation.
  - **Descriptor.** The default and scale-adaptive descriptors binned
    samples by their image-frame offset instead of the keypoint-frame one,
    so the 4×4 grid never turned with the keypoint.
  - **Test.** The new `sift_descriptors_are_rotation_invariant` turns a
    texture by 90° and 180°: 4 / 3 consistent matches before, 163 / 149
    after.
  - **Effect on the gravel-mine drone block**, whose strips alternate
    heading by ~165°: exhaustive SfM registers 142 of 158 images (was 54)
    and verifies 1,280 pairs (was 448).
  - **Effect on ETH3D courtyard** (upright photos): 262 verified pairs and
    32k inlier correspondences (were 233 and 21k).
  - **The default SIFT output changes**, so results measured with the
    built-in extractor shift. That includes
    `--sift-vlfeat-compatible-descriptor`: its descriptor was already
    rotation invariant, but it takes the default detector's orientations.
    `--sift-vlfeat-compatible-detector` has its own orientation code and
    is unchanged.

## 0.4.0 - 2026-11-17

### Highlights

- **Localization in a saved map, for robots (ROS 2).**
  `basalt_euroc_online_slam_demo --save-map` saves a VI-SLAM map, and
  `visloc_map_localize_node`, next to `visloc_vio_node`, localizes against
  it and publishes `map -> odom`.
  - EuRoC MH_02 against an MH_01 map, replayed over DDS at real time with
    all three processes on 4 cores: 99.6% of frames get a map pose, at
    2.05 cm RMSE and a median latency of 49 ms.
  - Ground robots get `base_link`, wheel odometry, a wheel-odometry
    calibration node (`visloc_wheel_calibration_node`), and a launch file
    with a URDF and an RViz config.
  - Tested on ROS 2 Jazzy and Lyrical, with Fast DDS and Cyclone DDS.
- **On a real wheeled robot (OpenLORIS-Scene).** The office scene has seven
  sessions over four days. Sessions with the same lighting, up to 2.8 days
  later and with furniture moved, get a map pose for 95–99.7% of frames at
  2.8–4.1 cm. No session localizes across the change from day to night.
- **CUDA backends (experimental, opt-in).** Both load at runtime, and Cargo
  never compiles CUDA.
  - A 3DGS rasterizer and trainer (`visloc-gsplat-cuda`), for machines
    where wgpu cannot reach the GPU, such as WSL2. south-building trains
    30k steps in 691 s on an 8 GB laptop GPU, at 23.22 dB held-out PSNR.
  - PatchMatch MVS (`visloc-mvs --features cuda`). It scores what the CPU
    path does, 16 to 21 times faster.
- **Meshes from splats and MVS together.** Two new mesh paths: the splat's
  expected depth, and MVS depth maps with the splat filling their holes.
  On three ETH3D scenes, mesh F1 at 2 cm rises from 33.3% (a splat's own
  mesh) to as much as 71.0%.
- **Semantic splats.**
  - SAM 3 labels give each gaussian a class and an object.
  - `gsplat_extract --select` / `--drop` cut out or remove classes or
    single objects, and the web viewer names the object under a click.
  - On FIORD MeetingRoom_In: 82.6% of held-out pixels and mIoU 71.3% over
    11 classes. 3,728 SAM 3 instances become 65 objects.
- **Fisheye, distorted and 360° cameras end to end.**
  - SfM, 3DGS and meshes now run through every COLMAP lens model,
    including fisheyes wider than 180°.
  - Bundle adjustment can refine the distortion
    (`gsplat_photos --refine-camera`).
  - A dual fisheye's two lenses are solved as one rig.
  - Per-image and per-camera masks.
  - `gsplat_photos --insv` turns an Insta360 video straight into a metric
    model. On five OverMaps360 walks it registered 99.4–100% of the faces.
- **Visual-inertial odometry (VIO).**
  - The Basalt port's monocular-inertial VIO runs live in a phone browser
    (`bindings/wasm`: iPhone Safari, Android Chrome).
  - On EuRoC, an averaged initial tilt (`vio_init_accel_average_s`, opt-in)
    lets the monocular VIO track all 11 sequences; without it, 3 diverge.
- **Faster, with the same output.**
  - Basalt's KLT frontend is about 38% faster, and its VIO estimator about
    26% faster, both bit-identical.
  - The mapping ORB frontend is about four times faster.
- **Breaking:** `GpuMatcher::match_pairs` (and `match_pairs_async`) returns
  a `Result` (#469).
- **Release tooling.**
  - The release workflow can publish the crates to crates.io and the
    `visloc` Python package to PyPI. This is opt-in and was not done for
    0.4.0 (docs/publishing.md).
  - This release ships as a GitHub release with binaries for Linux,
    Windows and macOS.

### Full change log

The itemized 0.4.0 change log (every Added / Changed / Fixed entry from
2026-10-25 to 2026-11-17, about 1,670 lines) is archived in
[`docs/archive/changelog_0.4.0_full.md`](https://github.com/rsasaki0109/visloc-rs/blob/main/docs/archive/changelog_0.4.0_full.md).

## 0.3.1 - 2026-10-25

Patch release: `--help` on the release binaries, fewer cameras left far off
by `gsplat_photos`' intrinsics refinement, and prebuilt binaries attached
to every release.

### Fixed

- **`--help` on the release binaries' command-line tools.** `visloc_mvs`
  (the `mvs` example), `gsplat_photos` and `colmap_incremental_mapper`
  print their options with `-h` / `--help`. `visloc_mvs` panicked on it
  ("unknown argument --help"), `gsplat_photos` stopped with the same error
  and the mapper panicked on the missing `--manifest`. A missing or unknown
  argument now prints the message (with the usage for `visloc_mvs` and the
  mapper) and exits with status 2 instead of a panic and a backtrace.

### Changed

- **`gsplat_photos` damps its intrinsics refinement from the start.** The
  joint pose + intrinsics BA after the mapper starts Levenberg–Marquardt at
  λ = 1e4 instead of 1e-4. The damping is absolute and a photo set's
  Hessian diagonals are 1e4–1e8, so 1e-4 was no damping: its first steps
  swung cameras by up to a radian and were rejected until λ reached that
  scale.
  - **Three 500-image SmallCity pass-1 subsets**, camera centres against
    the release's COLMAP model (Sim(3) refit on errors under three times
    the median), median / p90 / max:

    | Subset | before | after |
    |---|---|---|
    | 0–499 | 13.6 / 22.6 / 282 cm (4 cameras over 1 m) | 12.1 / 17.3 / 23 cm (none) |
    | 500–999 | 23.8 / 29.2 / 66 cm | 24.9 / 30.8 / 69 cm |
    | 1000–1499 | 8.6 / 16.1 / 22 cm | 7.9 / 15.2 / 21 cm |

  - **ETH3D DSLR, all 13 training scenes** (one camera per scene, 1,600 px,
    the focal started 5% off, ground-truth poses): the same images register
    and the scores barely move. Means over the scenes before → after:
    relative rotation 0.084° → 0.085°, camera-centre median 0.76 → 0.79 cm,
    p90 1.38 → 1.42 cm, maximum 3.99 → 3.86 cm. meadow is the largest
    change either way (median 4.0 → 4.5 cm), then facade (1.71 → 1.61 cm),
    office (maximum 6.4 → 4.3 cm) and playground (0.26 → 0.30 cm); seven
    scenes are unchanged.
  - **Why the first subset needed it:** the mapper starts from images 66
    and 324, a revisit 3.5 m apart, because consecutive photos are too
    close for COLMAP's 16° initial-pair angle. Its model leaves image 66
    32 m off and images 319–352 bent by up to 29 m; the refinement pulls
    them back, and with the damping it no longer stops halfway. Starting
    from nearby photos instead (an 8° initial-pair angle, or a pair at most
    30 photos apart) avoids the bend but leaves a 18 cm median on that
    subset: the revisit pair also closes the loop, so neither is used.

### Added

- **Prebuilt binaries on every release** (`.github/workflows/release.yml`).
  A `v*` tag push creates the GitHub release from that version's CHANGELOG
  section and attaches `gsplat_photos`, `visloc_mvs` (the `mvs` example),
  `colmap_incremental_mapper` and `visloc_web`, built with their GPU
  features, for Linux x86_64 (built on Ubuntu 22.04, glibc 2.35), Windows
  x86_64 and macOS on Apple silicon, as `.tar.gz` / `.zip` with SHA-256
  sums. A manual run (`workflow_dispatch`, input `tag`) builds an existing
  tag, e.g. `v0.3.0`.

## 0.3.0 - 2026-10-24

### Highlights

- **Multi-view stereo: `visloc-mvs` (new crate).** Dense point clouds and
  meshes from a COLMAP model, on the CPU or on the GPU through wgpu. On
  the ETH3D high-res training set (13 scenes at 3,200 px, one NVIDIA L4)
  F1 at 2 cm is 83.7%, against the 83.42% ACMMP reports; against
  ACMMP's released code on the same L4, 83.4% against 83.2% over six
  scenes, in 27.5 minutes against 110. From the photos end to end,
  76.3% against 57.4% for COLMAP 4.2.1 CUDA over the 10 scenes both
  finished, in 58 minutes against 372.
- **City-scale photos to splats.** The README hero is Hierarchical 3DGS
  SmallCity: 5,822 photos, 5,583 registered, 4.7M gaussians and a
  5.9M-triangle mesh from one `gsplat_photos` command in 2.5 h on a Colab
  A100. Along the way: VLFeat-compatible SIFT on the GPU (SmallCity's
  photos in 43.8 s on an RTX 3090), optional GPU bundle adjustment, a
  converged final BA, completion of the largest model, and a COLMAP-port
  mapper more than twice as fast with about half the memory (SmallCity
  peak 9.0 GiB instead of 18.9 GiB).
- **SfM ahead of COLMAP 4.2.1 on ETH3D.** On COLMAP's matches of the 13
  DSLR training scenes the mapper scores a mean AUC@1°/3°/5° of
  53.69 / 79.94 / 86.90 (452 of 454 images), against 51.34 / 76.25 /
  82.88 for COLMAP's incremental mapper and 48.65 / 70.41 / 76.36 for
  its global mapper.
- **360° panoramas.** `gsplat_photos --equirect` (the six cube faces of a
  panorama as one rig) and `--equirect-native` (COLMAP 4.1's
  `EQUIRECTANGULAR` camera); `gsplat_train` trains on equirectangular
  COLMAP models.
- **New ways in.** `visloc_web` runs the photo pipeline from a browser;
  Python bindings (`bindings/python`, package `visloc`); ROS 2 nodes
  (`ros2/visloc-ros2`) for the VIO and localization.
- **Sensors and fusion.** Multi-camera Basalt VIO for divergent rigs
  (opt-in), monocular-inertial VIO (experimental), and a joint GNSS +
  visual-odometry pose graph.
- **Lens models in bundle adjustment.** Pose/structure BA and rig BA use
  each camera's full distortion model; tangential distortion can be
  self-calibrated (opt-in).

### Full change log

The itemized 0.3.0 change log (every Added / Changed / Fixed entry from
2026-10-08 to 2026-10-24, about 1,400 lines) is archived in
[`docs/archive/changelog_0.3.0_full.md`](docs/archive/changelog_0.3.0_full.md).

## 0.2.1 - 2026-10-08

Patch release: camera-distortion correctness fixes. Each fix below corrected
results that were silently wrong, not just errors that were reported.

### Fixed

- **COLMAP camera export with self-calibrated distortion.** A `Pinhole`
  camera carrying the refined radial `[k1, k2]` tail
  (`--refine-distortion`) was written as `PINHOLE` with 6 params, which is
  not valid COLMAP (`PINHOLE` has 4); COLMAP rejects it and other readers
  silently drop the distortion. Every COLMAP writer (text and binary) now
  exports it as `OPENCV` with `p1 = p2 = 0` (the identical projection), and
  fallible writers reject any camera whose parameter count does not match its
  COLMAP model. New public helper `visloc_io::colmap::colmap_camera_record`.
- **OPENCV tangential distortion.** `Camera::project` / `normalize_pixel` /
  `unit_ray_from_pixel` ignored `p1, p2` of an `OpenCv` camera, so a COLMAP
  `OPENCV` model with non-zero tangential terms was silently treated as
  radial-only. Such cameras now use the full Brown-Conrady model (shared with
  `FULL_OPENCV`, k3..k6 = 0); results with `p1 = p2 = 0` are bit-identical to
  before. New `Camera::tangential_distortion`.
- **Pose/structure BA ignored self-calibrated radial distortion.** With
  `refine_intrinsics = false` (e.g. the SfM polish / warm-start passes after
  `--refine-distortion`), `optimize_weighted` built its residuals and
  Jacobians with an undistorted pinhole while the cost it accepts steps
  against used the distorted `Camera::project`, so LM optimised a different
  model than it measured and could stall. The monocular residual and Jacobian
  (serial, parallel, and dense-QR assembly, plus the GNC residual vector) now
  apply `1 + k1·r² + k2·r⁴` with an analytic Jacobian; distortion-free cameras
  keep the historical closed form bit-for-bit.

### Added

- **`BaConfig::shared_focal` / `--shared-focal`** (unordered and sequential
  SfM demos): constrain intrinsics self-calibration to `fx == fy`. Previously
  `fx` and `fy` were always refined independently, so weakly observable
  motion (near-pure forward translation) could settle on a spurious aspect
  ratio. Default off; the joint solve is unchanged when it is not set.

## 0.2.0 - 2026-09-15

### Highlights

- **Real-data SfM at scale.** All ten ETH3D low-resolution many-view scenes:
  **9,996/10,008 cameras registered (99.88%)**, with no mapper run above
  3.32 GiB. Same-input ETH3D Electro 1,200 runs **3.46× faster than COLMAP**
  with **25.2% lower** camera-centre RMSE, and the 38-image courtyard control
  reaches **0.5379 cm vs COLMAP's 1.6166 cm**.
- **Visual-Inertial SLAM (faithful Basalt Rust port).** A tightly-coupled
  stereo-inertial VIO estimator plus offline mapper that matches native
  Basalt's ATE within **0.1%** on all 11 EuRoC sequences and, with EuRoC's
  official calibration, beats measured ORB-SLAM3 on **8 of 11** sequences.
- **COLMAP-compatible unordered SfM** with VLAD retrieval, essential-matrix
  verification, incremental mapping, connected-component models, and COLMAP
  text export for downstream 3DGS / MVS.
- **Online stereo SLAM** with loop closure, SE(3)/Sim(3) pose-graph
  optimization, GNC outlier rejection, and bundle adjustment, benchmarked on
  KITTI, EuRoC, and TUM RGB-D.
- **Opt-in deep frontend** (SuperPoint / LightGlue via in-Rust ONNX Runtime,
  CUDA-accelerated), plus public-data map-reuse localization and GNSS-prior
  tracking demos.

### Full change log

The itemized 0.2.0 change log (every Added / Changed / Fixed entry from
2026-05-07 to 2026-09-15, about 4,800 lines) is archived in
[`docs/archive/changelog_0.2.0_full.md`](docs/archive/changelog_0.2.0_full.md).

## 0.1.0 - 2026-05-07

### Added

- Workspace split into core, vision, IO, localization pipeline, and tracking pipeline crates.
- Core visual localization types: `Frame`, `Keyframe`, `VisualMap`, `Landmark`, `Observation`, `Camera`, `Pose`, and `LocalizationResult`.
- `SO3` / `SE3` pose wrappers and reprojection utilities built on `nalgebra`.
- Brute-force descriptor matching with L2 distance, ratio test, optional cross-checking, and match diagnostics.
- Minimal DLT PnP estimator, PnP RANSAC, pose-estimation diagnostics, and optional Gauss-Newton pose refinement.
- COLMAP text and binary map parsers for `cameras`, `images`, and `points3D`.
- Text parsers for landmark descriptors and query features.
- Localization pipeline over query descriptors and visual-map landmarks.
- Map providers, submap selectors, priors, localization quality gates, and map validation reports.
- Tracking skeleton with motion models, state transitions, and sequence examples.
- Local mapping skeleton with keyframe policy, local map windows, landmark candidates, linear triangulation, staged map updates, and local refinement hooks.
- Online SLAM MVP composition that combines tracking and local mapping without loop closure or global optimization.
- COLMAP text model writer for saving reusable sparse maps.
- Sensor-fusion foundation crate with timestamped frames/poses, GNSS/pose/IMU measurements, covariance types, measurement buffers, frame prior sources, and external localization-prior tracking hooks.
- GNSS-prior tracking example showing radius-submap narrowing before localization.
- COLMAP compatibility notes covering supported sparse model inputs, descriptor handling, writer behavior, and current limitations.
- Root crate prelude and top-level re-exports for common application-facing localization APIs.
- Pre-1.0 to v1.0 migration guide covering recommended imports, localization boundaries, COLMAP descriptor handling, tracking priors, and experimental layers.
- Package metadata and crate-content checks in the local quality gate and CI.
- crates.io package metadata now includes project homepage and repository URLs.
- Workspace member crates now use crate-specific descriptions and docs.rs URLs.
- Publishing guide documenting workspace crate publish order and package-check workflow.
- Examples, integration tests, design docs, local check script, and GitHub Actions CI.

### Not Yet Implemented

- Full Visual SLAM.
- Full SfM.
- Loop closure.
- Dense mapping.
- Full bundle adjustment.
- Full tightly-coupled visual-inertial or GNSS/INS fusion.
