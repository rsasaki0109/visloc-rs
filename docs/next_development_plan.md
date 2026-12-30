# Next Development Plan (as of 2026-10-08)

This is the short answer to "what next". Current state and the list of
closed threads are in [`PLAN.md`](../PLAN.md). The previous version of this
plan (2026-07-02) is archived at
[`archive/next_development_plan_2026-07.md`](archive/next_development_plan_2026-07.md).
All of its phases have since landed or been closed.

Scope rule for this round: **no new GPU work.** GPU paths (wgpu SfM, 3DGS,
DPVO CUDA) stay as they are; nothing here depends on them.

**Update 2026-10-29: GPU work resumes on a local laptop.** The laptop has an
8 GB GPU and runs WSL2, where the GPU is reachable through CUDA but not
through wgpu (no NVIDIA Vulkan driver). New GPU work is therefore an opt-in
CUDA backend that follows the DPVO pattern
([`gsplat_cuda.md`](gsplat_cuda.md)); wgpu stays the main implementation.
The planned order:

1. CUDA 3DGS rasterizer: forward and backward, checked against the CPU
   oracle. Done.
2. CUDA trainer on top of it. Measure south-building PSNR and time against
   the wgpu trainer's recorded numbers. Done: 30k steps in 691 s, held-out
   PSNR 23.22 dB. The README's wgpu run reached 22.77 dB with a different
   SfM and the depth-normal loss. The first version took 978 s; sub-tile
   masks and direct global gradient adds cut a step from 30.9 to 21 GPU ms.
   The remaining large stages are the dense Adam (opt-in sparse SH Adam
   halves it), raster_bwd and the sort.
3. Score `gsplat_mesh`'s mesh on ETH3D, which gives 3DGS geometry a
   baseline (visloc-mvs's mesh: F1 79.3% at 2 cm). Then move TSDF
   integration to CUDA: it is 28 of the 34 mesh minutes on SmallCity.
   Baseline done: on terrains, playground and office the 3DGS mesh scores
   a mean F1 of 33.1% at 2 cm, against 80.0% for visloc-mvs's clouds
   ([`gsplat_cuda.md`](gsplat_cuda.md#geometry-on-eth3d)). visloc-mvs
   depth supervision (`--depth-prior`, weight 0.1) raises it to 35.0%:
   accuracy rises, completeness does not
   ([`gsplat_cuda.md`](gsplat_cuda.md#depth-prior-from-visloc-mvs)). The
   depth-normal loss (CUDA, weight 0.005) does not help: 32.0% alone, 34.0%
   with the prior ([`gsplat_cuda.md`](gsplat_cuda.md#depth-normal-loss)).
   Meshing the expected depth instead, which those losses train, with the
   prior at weight 30 reaches 63.6% (the prior's MVS clouds: 67.6%), at the
   price of the image fit: 1.8 dB of held-out PSNR, or 0.8 dB with the
   prior fading 30 → 1 (54.6%). Fusing the MVS depth with a plain splat
   filling its holes reaches 62.7% with the image untouched (65.7% with the
   prior-trained splat)
   ([`gsplat_cuda.md`](gsplat_cuda.md#meshing-the-depth-the-losses-train)).
   TSDF on the GPU done for the CUDA meshes: the same F1 in 4–5x less time
   and 1/6 of the memory, and playground at 1 cm in 4.2 GB, where the CPU
   TSDF ran out of 11 GB ([`gsplat_cuda.md`](gsplat_cuda.md#tsdf-on-the-gpu)).
4. The rasterizer optimizations from Kopanas's
   [3DGS CUDA write-up](https://grgkopanas.github.io/3dgs_cuda_blog/), one at
   a time. Stopped at about 21 ms per step: the two-stage sort, a vectorized
   Adam and dropping the gradient memset each gained under 1%. The dense
   Adam is bound by memory, and raster_bwd needs steps 5 and 6
   ([`gsplat_cuda.md`](gsplat_cuda.md#tried-and-not-adopted)). Then two
   pixels per thread in raster_bwd (−9 to −10% there) and opt-in bf16 Adam
   moments (optimizer −28%) took a step to 18.6 ms
   ([`gsplat_cuda.md`](gsplat_cuda.md#two-pixels-per-thread-and-bf16-moments)).
   On four ETH3D scenes bf16 lands 0.34 dB below float on average (lower on
   three), within one run's spread, so it stays opt-in.
5. Two-view verification on the GPU: 450 s of SmallCity's 600 s front end.
   On the WSL2 laptop the CPU matcher was the bottleneck instead (no wgpu):
   on south-building it took 780 s, and verification 578 s only because the
   two shared the cores. Matching on CUDA (`gsplat_photos_cuda`, the CPU's
   matches bit for bit) brings the front end to 18.4 s and the whole SfM
   from 945 s to 148 s (the same model), with verification at 5.3 s on the
   CPU, so verification stays there
   ([`gsplat_cuda.md`](gsplat_cuda.md#matching-on-the-gpu)).

## Track 1: Correctness and release hygiene

| Item | Status | Gate |
| --- | --- | --- |
| 0.2.1 patch release (distortion fixes) | Done: version bumped, CHANGELOG cut | Tag `v0.2.1` after main CI is green |
| 0.3.0 release | Done: every crate bumped to 0.3.0, CHANGELOG cut (highlights; the itemized log in [`archive/changelog_0.3.0_full.md`](archive/changelog_0.3.0_full.md)) | Tag `v0.3.0` after main CI is green; publish (crates.io / PyPI tokens) |
| 0.3.1 patch release | Done: every crate bumped to 0.3.1, CHANGELOG cut (`--help` on the release binaries, the intrinsics-refinement damping, the release workflow) | Tag `v0.3.1` after main CI is green; the `release` workflow then builds the binaries |
| 0.4.0 release | Done: tagged 2026-11-17, GitHub release with binaries. Every crate bumped to 0.4.0 (breaking: `GpuMatcher::match_pairs` returns a `Result`), CHANGELOG cut (highlights; the itemized log in [`archive/changelog_0.4.0_full.md`](archive/changelog_0.4.0_full.md)). crates.io / PyPI skipped: the `release` workflow can publish them only on a manual run with `publish` ticked ([`publishing.md`](publishing.md#publishing-to-cratesio-and-pypi)) | — |
| `gsplat_photos` intrinsics refinement: damping | Done: the joint BA starts at λ = 1e4 (see CHANGELOG). Tried and not used: damping scaled by the Hessian's diagonal (Marquardt, λ₀ = 1e-4: 0–499 subset 10.0 cm median but 23 cameras over 1 m), λ ÷ 3 after an accepted step, 10 iterations instead of 20 | — |
| SmallCity 0–499: mapper initial pair across a revisit | Closed, not changed. The COLMAP-port mapper (as COLMAP) starts from images 66 and 324, 258 photos apart, because consecutive photos fail the 16° initial-pair angle; its model leaves image 66 32 m off and 319–352 bent by up to 29 m, which the intrinsics refinement (λ₀ = 1e4) pulls back to a 12.1 cm median, 23 cm max. Starting from a pair at most 30 photos apart (a prototype `init_max_image_gap`) avoids the bend but ends at 17.8 cm median, 71 cm max on that subset (23.4 / 8.1 cm against 24.9 / 7.9 cm on the other two): the revisit pair also closes the loop. An 8° angle behaves the same way (18.5 cm) | — |
| SmallCity 500–999: 24.9 cm median after `gsplat_photos` | Diagnosed, not changed. Locally consistent (3–5 cm after a Sim(3) refit per 100 photos), but the scale varies by ±2% with the period of the route around the block (±1% on 0–499, ±0.5% on 1000–1499), so the loop is warped. The self-calibrated focal length is 485.4 px against the release model's 486.97 (0–499: 488.8, 1000–1499: 484.6), and that subset's fx and fy end 0.9% apart (release: 0.02%). Holding the release model's intrinsics fixed gives 14.5 cm median and a ±1.3% warp, so the focal length explains about half of it. A shared focal length (`BaConfig::shared_focal`) leaves 500–999 at 24.5 cm and 1000–1499 at 8.1 cm but brings back 28 cameras over 1 m on 0–499, so it is not used. 2026-11-10: opt-in `--focal-prior-sigma` holds a known focal length in the mapper and keeps it in the final refinement: 500–999 25.1 → 20.5 cm, 1000–1499 8.6 → 3.6 cm, 0–499 16.3 → 18.7 cm with no camera over 1 m, and ETH3D from the ground-truth focal length 0.46 → 0.37 cm over seven scenes ([`photos_to_splat.md`](photos_to_splat.md#a-known-focal-length)). The rest of 500–999's warp comes with the principal point's refinement or the final refinement, which the fixed intrinsics (14.2 cm) leave out. 2026-11-16: on ETH3D, splats trained from these SfM poses score as from the ground truth (held-out PSNR 22.87 / 22.78 against 22.77 dB, within one run's spread), so poses within a few centimetres do not limit the splat; SmallCity's warp is not measured that way ([`photos_to_splat.md`](photos_to_splat.md#the-splats-from-these-poses)) | The rest of 500–999's warp |
| crates.io readiness | Done: all 16 crates package and verify-build from their packaged sources; root package trimmed from ~83 MB to 0.87 MiB compressed with an `include` allowlist | `cargo publish --workspace` (needs a crates.io token) |
| BA distortion models | Done: pose/structure BA linearises every lens model (OPENCV, FULL_OPENCV, the fisheye models, FOV, Double Sphere); opt-in p1/p2 self-calibration; rig observations use the sensor's lens too (2026-10-22). Open: matrix-free / GPU backends fall back for distorted cameras | `rig_sfm` on a distorted rig re-measured (OpenLORIS) |

## Track 2: Sensor coverage (the empty cells in the README sensor table)

| Item | Status | Gate |
| --- | --- | --- |
| Monocular + IMU VIO on the Basalt port | Done (experimental): `basalt_euroc_vio_demo --mono` and `basalt_euroc_online_slam_demo --mono` ([notes](mono_inertial_vio.md)). EuRoC, all 11 with the opt-in averaged tilt (`config.vio_init_accel_average_s: 0.5`): the online mapper (loop closure, global BA) takes the mean ATE from 0.139 m (VIO alone) to 0.062 m, against 0.043 m for ORB-SLAM3 mono-inertial; lower than ORB-SLAM3 on 5/11. V2_03's late failure (73 s) is cam0 dropping every other frame; the opt-in `config.vio_mono_camera: 1` reads cam1 instead (VIO 0.83 → 0.10 m, online 0.045 m) | MH_02/MH_04/MH_05 are 2× ORB-SLAM3; mono in the ROS 2 node; zero-velocity update and the motion-based initializer are untried (V2_01 still diverges with the upstream init) |
| GNSS fusion | Done (synthetic): joint VO + GNSS pose graph with estimated alignment, lever arm, GNC outlier rejection, dropout bridging; ATE 5.25 m → 0.90 m ([notes](gnss_fusion.md)) | Real-data run (e.g. KITTI raw OXTS); geodetic-to-ENU conversion; IMU in the graph |
| Metric scale of a 360-camera model from its IMU (arXiv 2610.35554) | Done (Python script, 2026-10-28): `scripts/insta360_imu_scale.py` reproduces the paper's per-run alignment on OverMaps360_50 (Insta360 X5). 50 scenes against ARKit: −0.21% mean, 1.91% MAE, 2.49% SD (paper: 0.997 ratio, SD 2.3%); the joint solve 3.89% SD. The dataset's IMU CSV is raw counts. The paper's estimate reads about 1 point low: the models' camera centres carry a rolling-shutter error proportional to the angular velocity, which also makes the scale grow with the frame spacing; fitted, +0.73% mean, 1.86% MAE. Against the phone's GPS log (49 scenes) the corrected IMU is the closest estimate (MAE 1.34%; ARKit 2.25%); the +3–4% on scenes with long phone captures is ARKit reading low there ([notes](insta360_imu_scale.md)) Rust port: `visloc_slam::estimate_imu_scale` and `gsplat_photos --imu` (CSV or `.insv`) output metric models; on 136 OverMaps360 frames the metric model agrees with the dataset's IMU scale within 0.01%. Raw video in: `gsplat_photos --insv` takes the `.insv`'s two lens streams (one ffmpeg command) with the factory lens calibration from its metadata ([lens notes](insta360_lens.md)), one rig per frame with the back lens refined; on 200 frames each of five OverMaps360 walks SfM registers 99.4–100% of the faces and the metric scale lands within 4% of the dataset's IMU scale outdoors, with 640 or 1024 px lens faces alike; in an indoor mall 640 px faces give a weak gravity fit and 12% error, 1024 px faces 1.2%; the estimator fits the gyro's bias (1.8°/s on one walk's camera); `gsplat_photos --insv VID.insv --out run` cuts the frames itself with ffmpeg, and writes the lens faces to disk as it cuts them (200 frames with 1024 px faces in 8.6 GB). Stitched: `insv_stitch` turns the `.insv` into equirectangular frames or video, the back lens's rotation, optical centre and the seam's distance fitted along the seam (0.12–0.18° median misalignment on five walks, against 0.85–1.15° from the recorded angles, whose third angle alone is decoded); each frame's lenses matched along the seam (semi-global matching on strips rectified about the baseline) and morphed into each other across it, 0.033–0.038° on frames the fit did not use; the lenses' exposure agrees within 1.7%, so it is not matched. Calibrated lenses (`--insv-calibrate`): each lens's optical centre and focal lengths from a first reconstruction plus seam matches; the camera track comes closer to the dataset's on two of three walks (median distance 0.148 → 0.109 m, 0.343 → 0.159 m; 0.307 → 0.340 m on the third), so it is opt-in | Other Insta360 models' calibration layouts; the lenses' common centre shift, which the faces see only weakly (the seam pins the relative one) |

## Track 3: Usability

| Item | Status | Gate |
| --- | --- | --- |
| Python bindings (pyo3 + maturin) | Done: `bindings/python` (Camera, Pose, COLMAP I/O, PnP localization, ATE/RPE), 42 pytest tests, CI job | Publish wheels to PyPI |
| ROS 2 nodes | Done: `ros2/visloc-ros2` VIO and localization nodes over pure-Rust DDS, tested end to end over RTPS, CI job. Tested against real ROS 2 installs, Jazzy (Ubuntu 24.04) and Lyrical (Ubuntu 26.04, 2026-11-17), with Fast DDS and Cyclone DDS: all eight EuRoC queries ran through `ros2 bag play` and match the offline results ([notes](../ros2/visloc-ros2/README.md#tested-against-ros-2-jazzy)). The online mapper is attached to the VIO node, opt-in (`mapper:=true`, 2026-11-17): loop closure and global BA as in the online demo, `map -> odom` and `map_pose` live, the loop-closed full-frame trajectory written on shutdown; tested on synthetic data over RTPS ([notes](../ros2/visloc-ros2/README.md#online-mapper-mappertrue)) | `mapper:=true` measured through `ros2 bag play` on Jazzy (2026-11-18, EuRoC V1_01: stereo 0.0355 m, mono 0.034 m, the same as the demo; [notes](../ros2/visloc-ros2/README.md#on-euroc-through-ros2-bag-play)); Humble and live sensors untested |

## Track 4: Maintainability

| Item | Status | Gate |
| --- | --- | --- |
| Planning docs | Done: `PLAN.md` (233 KB) and the itemized 0.2.0 CHANGELOG (~4,800 lines) moved to [`archive/`](archive/); short handoff and changelog in their place | — |
| Split very large source files | Done: `incremental_sfm`, `bundle`, `unordered_sfm_demo`, `vio/aom`, `rig_sfm`, `vio/window`, `euroc_online_slam_vi_image_demo` and `integrate_rig_atlas_landmarks` are now directories of submodules (pure moves; test names and counts unchanged, public API unchanged) | Remaining large files are single test modules (aom `tests.rs` 11k) whose test paths are used as filters, and the EuRoC demo's 4.9k-line `main()`, which only a refactor can split; next candidates `vio/estimator.rs` (8.7k), `online_slam.rs` (7.7k), `dpvo_vo.rs` (7.3k) |

## Needs real data (not runnable from a dataset-less environment)

These stay open, but each needs EuRoC / OpenLORIS access to measure:

- **Real-time margin.** The slowest EuRoC sequence runs at RTF 1.06×. LM
  inner iterations are about 80% of VIO wall time; any speed-up must be
  checked against the VIO trajectory hash. Tried 2026-11-17 and not kept:
  skipping the all-zero columns of the landmark QR is bit-identical and
  saves 4.1 % of instructions, but no wall time
  ([notes](vi_slam_benchmarks.md#vio-speed-skipping-zero-columns-in-the-landmark-qr-2026-11-17-not-kept)).
- **OpenLORIS 10k rig SfM RMSE parity.** 0.3890 m vs COLMAP's 0.3843 m.
- **GNSS fusion on real data** (for example KITTI raw OXTS as the GNSS source).
- **Localization integrity on more data.** Measured on MH_02 / MH_03 in the
  MH_01 map, MH_04 / MH_05 held out (map term 1 cm; a 2.5 cm stddev gate on
  top of the 30-inlier default halves the worst fix on MH_03 / MH_05, but
  hurts in front of the VIO correction). The correction's χ² gate and CUSUM
  measured with stereo VIO: the spread must be calibrated per odometry (the
  default is ~6× too wide); calibrated, the gate gains little because the
  remaining error on MH_04 / MH_05 is a bias the NIS cannot see. Next:
  calibrate the spread for wheel odometry and monocular VIO. Against real
  sensor faults (clock offset, extrinsic) the NIS rises with every fault but
  a moderate one looks like a hard healthy flight, and the recommended CUSUM
  takes 22-55 s. The VIO's own health (rotation correction, accelerometer
  bias) separates them; `visloc_vio_node -p vio_health:=true` flags a gross
  fault in 4.7 s online. Calibrated again on TUM-VI: the method carries over,
  the bias bounds do not. On 8-13 min runs the bias has healthy episodes, so
  a long-running platform needs a 120 s slow window and bounds from long runs.
  A sensor watchdog (`sensor_watchdog:=true`) reports input dropouts, clock
  jumps and skew; `imu_wait_queue` removes the cost of IMU dropouts up to
  its length (MH_03: 0.249 / 0.822 m → 0.068 m). `imu_gap_reset_s`
  resets the VIO after an outage with no frame inside it, announcing the
  restart instead of a silent jump of up to 0.3 m. Outdoors (TUM-VI), the
  rotation-correction checks hold but the accelerometer-bias check cannot
  tell a healthy walk from a 1° extrinsic. The IMU's temperature (from
  TUM-VI's bags) explains the gyroscope bias outdoors (r ≈ −0.8 over a
  15–19 °C drop) but not the accelerometer-bias estimate. With ground truth
  outdoors (Newer College, 26 min), the bias estimate was right and the
  rotation-correction check carried over; the bias norm changes between
  power-ups by more than a 1° extrinsic adds. A VIO degeneracy measure
  (`--degeneracy`, Zhang & Singh on the newest frame's bearings) flags a
  severe loss of view 0.53 s in, 6 s before the drift shows, on Newer
  College, online too (`visloc_vio_node -p vio_degeneracy:=true`); its axis
  did not point along the drift. With the same bound it flags TUM-VI's dark
  tube slides, a real loss of view, and nothing else in those recordings.
  The estimator's own velocity covariance (`vio_uncertainty`) gives a later,
  firmer flag; its scale is 3 to 9 times too small to be an error bar
  ([`localization_integrity.md`](localization_integrity.md#not-measured-yet)).

## On hold: GPU work (ETH3D MVS)

Recorded 2026-10-22. The ETH3D MVS and end-to-end work that followed this
plan ran on rented GPU pods; it is paused until the next round. Nothing below
is started.

**Where it stands** (ETH3D high-res training, 13 scenes, F1 at 2 cm; details
in [`mvs.md`](mvs.md)):

- visloc-mvs with ground-truth poses: **83.7%**. ACMMP reports 83.42%,
  HPM-MVS 84.58%, APD-MVS 86.84%. On the same L4, ACMMP's released code
  matches visloc-mvs's F1 over six scenes in four times the time
  ([`mvs.md`](mvs.md#against-acmmp-on-the-same-gpu)).
- End to end (gsplat_photos SfM, aligned to the ground truth, then
  visloc-mvs): **81.5%**. Aligned by the camera centres alone, 76.3%
  against 57.4% for COLMAP 4.2.1 CUDA's SfM and MVS on the 10 scenes it
  finished.
  The 13-scene end-to-end figure combines runs r49 to r53; it has not been
  re-measured on one commit since #312 and #313.
- The gap to APD-MVS is mostly four weakly textured scenes (r37, against
  APD's reported scores): office −11.7, playground −10.4, facade −8.1,
  kicker −5.1 points, about 2.7 of the 3.2 points of the mean. office loses
  on accuracy (wrong planes), playground on completeness.
- Already tried and not adopted: APD-MVS's deformable patches alone, and
  HPM-MVS's sampling, KNN prior and hierarchical priors
  ([`mvs.md`](mvs.md#tried-and-not-adopted-apd-mvss-deformable-patches)).

**Items, in the recommended order** (costs from earlier L4 runs: 13 scenes
of visloc-mvs end to end take about 2 hours, about $1.3):

| Item | What | Pod time (L4) | Cost |
| --- | --- | --- | --- |
| 1. APD-MVS on the same GPU | Done (r54, 2026-10-22, $2.7): on terrace, office, kicker, playground and facade APD-MVS scores 83.2% at 2 cm against visloc-mvs's 78.5% (its paper: 84.87%), ahead by 4.6 to 8.2 points on the four weakly textured scenes and behind on terrace, in 5.0 times the time ([`mvs.md`](mvs.md#against-apd-mvs-on-the-same-gpu-r54)). Depth maps were not kept | — | — |
| 2. APD's pipeline, not just its patches | A state-gated weak-pixel path next to the existing one: ambiguity-based weak/strong classification, coplanarity-verified anchors, candidates drawn only from anchor planes and a RANSAC-fitted plane, local refinement after each pass ([notes](apd_mvs_code_notes.md), §7, items 1–4). Started on CPU (2026-10-22): APD's strong-only median recovers the 2.4 points the deformable patches lose on office at 400 px, ending level with the defaults; its local refinement adds nothing ([`mvs.md`](mvs.md#tried-and-not-adopted-apd-mvss-deformable-patches)). On CUDA on the laptop (2026-11-09) the patches with the strong median add 1.5 points over five scenes at 1600 px (office +3.0, +4.9 with 20 sources), but cost office 0.5 at 3200 px in 2.8 times the time ([`mvs.md`](mvs.md#apds-patches-with-the-strong-median-on-cuda)). Closing the gap at 3200 px needs the rest of APD's pipeline. 2026-11-10: APD's update order (pixels without anchors, then weak ones) made the deformable runs repeatable; its stricter fusion for weak pixels trades accuracy for completeness scene by scene (kicker +1.5, pipes −1.8, at most +0.1 on the five scenes' mean) and was not adopted | about 10 runs, mostly subsets | $10–15 |
| 3. 13-scene re-measure | End to end and with ground-truth poses on one commit of current main | about 2 h | about $1.3 |
| 4. Official test set | Submit to the ETH3D high-res test benchmark, the only basis for a ranking claim | — | — |

Total, with failed starts and idle time: under about $25.

Not GPU work, but open from the same thread: electro's last unregistered
image (DSC_9291) and DSC_9292's 1.8 cm offset, diagnosed locally on the r49a
L4 exports ([`mvs.md`](mvs.md#electro-what-the-unregistered-images-cost-r51)).

**How the pod runs were done.** One RunPod NVIDIA L4 pod per run, from a
CUDA base image. The pod's start script checks out the branch at a fixed
commit and builds it. It receives the ETH3D archives (and, for end-to-end
runs, exported SfM models) through a token-protected upload server on port
8001, and serves `/workspace/out` (logs, scores, clouds) on port 8000. It runs
the official `ETH3DMultiViewEvaluation`, then deletes itself 20 minutes after
finishing or failing, and after a hard time limit. The deploy, upload and
fetch scripts lived in the agent's session scratchpad and are not in the
repository. The RunPod API key and the upload token come from the
environment and are never committed.

## Guardrails (unchanged)

- No mandatory OpenCV / ONNX / PyTorch / CUDA in default crates.
- New behavior is opt-in until measured; default outputs stay bit-identical.
- Claims are scoped to the benchmark registry and claim matrix; negative
  results are recorded, not deleted.
- Every behavior change updates README / CHANGELOG / the relevant `docs/`
  page, then passes `scripts/check.sh`.
