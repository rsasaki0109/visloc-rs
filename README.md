<h1 align="center">visloc-rs</h1>

<p align="center">
  <strong>Your robot needs to know where it is <em>now</em>.<br>
  Camera + IMU in, position out: real-time visual-inertial SLAM in pure Rust.</strong>
</p>

<p align="center">
  <img src="docs/assets/hero_pose_age.gif" alt="A drone seen from above on a computer that is half as fast as needed, next to its camera image. Left, visloc-rs before, working through old frames: the position the software reports trails the drone by 20 to 40 cm. Right, visloc-rs now, going to the newest frame: it mostly stays within 10 cm." width="840"><br>
  <sub>A recorded drone flight (EuRoC V1_01), played at twice real time on a 4-core VM to stand in for a slower computer. Both sides are visloc-rs: until #772 our Copper task worked through old frames, and the position was 0.6 s old and 19 cm off; now it is 0.2 s and 6 cm (medians). <a href="copper/cu-visloc/README.md#using-the-vio-task-in-your-own-graph">How it was measured</a>.</sub>
</p>

<p align="center">
  <b><a href="https://rsasaki0109.github.io/visloc-rs/slam/">▶ Try it on your phone</a></b> &nbsp;·&nbsp;
  <a href="ros2/visloc-ros2/README.md">ROS 2</a> &nbsp;·&nbsp;
  <a href="copper/cu-visloc/README.md">Copper</a> &nbsp;·&nbsp;
  <a href="https://docs.rs/visloc-rs">Rust</a> &nbsp;·&nbsp;
  <a href="bindings/python/README.md">Python</a>
</p>

<p align="center">
  <a href="https://github.com/rsasaki0109/visloc-rs/actions/workflows/ci.yml"><img src="https://github.com/rsasaki0109/visloc-rs/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/rust-1.88%2B-f46623" alt="Rust 1.88+">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="License: MIT OR Apache-2.0">
  <img src="https://img.shields.io/badge/core-no%20mandatory%20ML%20runtime-35d0ba" alt="No mandatory ML runtime">
</p>

## Why visloc-rs

- **It builds with `cargo`.** No C++, OpenCV or CUDA toolchain, and the ROS 2
  nodes build without a ROS install.
- **It keeps up.** Real time on all 11 EuRoC sequences, with a mean error of
  3.1 cm (ORB-SLAM3: 3.5 cm).
- **It holds outside the lab.** Snow, night, drones, a parking garage and
  under water: 42 runs with one config, none diverge.
- **It says why it fails.** [`visloc doctor`](#your-own-sensor-does-not-work-ask-the-doctor)
  finds a wrong calibration or time offset in your recording, also for
  ORB-SLAM3, OpenVINS or VINS-Fusion.
- **It does the rest too.** Photos to camera poses, Gaussian splats and
  meshes, and localization in saved maps, with models in COLMAP format.

<p align="center">
  <img src="docs/assets/hero_field_vislam.gif" alt="Seven tiles, one per environment, each with the camera image and its tracked points on the left and the estimated trajectory (blue) growing against ground truth (grey) on the right: a boreal forest in January snow, the same forest at night in rain, a racing drone, an indoor drone in a Vicon room, a car in a three-level parking garage, an ROV in a murky harbor, and an ROV over a wreck 390 m deep." width="720"><br>
  <sub>One config file in seven field environments, with per-sensor flags (mono + depth under water): a boreal forest in snow and at night in rain (<a href="docs/fomo_forest.md">FoMo</a>), a racing drone at up to 9 m/s (<a href="docs/uzh_fpv_drone_racing.md">UZH-FPV</a>), a fast indoor drone (EuRoC), a car in a parking garage (4Seasons), and an ROV in a harbor and over a wreck 390 m deep (<a href="docs/aqualoc_underwater.md">AQUALOC</a>). <b>42 runs, none diverge</b> (Basalt's EuRoC config loses 3). Blue: VIO. Magenta: the same run with loop closure (EuRoC 0.067 → 0.027 m, racing drone 0.20 → 0.04 m, harbor 0.21 → 0.045 m). <a href="docs/results.md#in-the-field-forest-drones-parking-garage-underwater">Details</a>.</sub>
</p>

## Try the visual SLAM demo

<p align="center">
  <a href="https://rsasaki0109.github.io/visloc-rs/slam/"><img src="docs/assets/slam_demo_preview.jpg" alt="The browser visual-inertial SLAM demo tracking points in a video of a walk through a shopping mall, with the camera path drawn in a 3D map below" width="640"></a><br>
  <sub>The browser demo on an ADVIO iPhone walk (Cortés et al., ECCV 2018, CC BY-NC 4.0).</sub>
</p>

**In your browser, nothing to install:**
**[open the visual-inertial SLAM demo](https://rsasaki0109.github.io/visloc-rs/slam/)**.
It is the same Rust VIO, compiled to WebAssembly and run on your device.
On a phone, press **Start** to track the phone's own camera and motion
sensors live; on any device, press **Watch a demo** to run it on a recorded
iPhone walk. Or **[open the simulator](https://rsasaki0109.github.io/RobotNativeEngine/vio_sim/)** (in [Robot Native Engine](https://github.com/rsasaki0109/RobotNativeEngine)):
the same VIO on a virtual camera in a living room, an office corridor, a
warehouse or a city street, with exact ground truth. Change the lens
distortion, rolling shutter, motion blur, exposure, lighting, people walking
by, IMU bias and camera-IMU timing live, cover the lens, or drive the camera
yourself.

To run it on your own machine instead, see [Try it](#try-it).

## Your own sensor does not work? Ask the doctor

SLAM that drifts off or keeps resetting on your own camera and IMU rarely says
why. `visloc doctor` does. It checks the recording and its calibration in about
15 seconds, without running any SLAM, so it helps with ORB-SLAM3, OpenVINS or
VINS-Fusion as much as with visloc-rs:

```text
$ visloc doctor V1_01_easy
✗ cam0: the image timestamps are off  [time-offset]
    images match the gyroscope best -29.7 ms from their timestamps
    → Set the time offset to -0.0297 s (t_imu = t_cam + offset, Kalibr's timeshift_cam_imu), ...
✗ cam0: the camera-IMU transform is the wrong way round  [extrinsics-inverted]
    178.4° from what the recording shows, 0.2° when inverted
    → Invert the 4x4 matrix. EuRoC's T_BS takes camera points to the body, Kalibr's T_cam_imu ...
✓ IMU timestamps: 29120 samples at 200 Hz, 0 missing
✓ Accelerometer units: 9.781 in the recording's quietest moments, gravity is 9.81 m/s²
```

<sub>Shortened output for EuRoC V1_01_easy, broken on purpose: images 30 ms late, extrinsics inverted.</sub>

It reads ROS 2 bags (MCAP and sqlite3, no ROS needed), EuRoC-layout recordings
and Kalibr results: `visloc doctor my_bag/ --calib camchain-imucam.yaml`.

**COLMAP used only some of your photos?** `visloc doctor my_project/` reads its
`database.db` and `sparse/` and says why each photo was left out, which model
to train on, and whether to match again or where to take more photos.
**[What it checks, how well, and what it cannot see](docs/doctor.md)**.

## In a nutshell

visloc-rs turns camera images (optionally with an IMU) into camera poses, 3D
maps and photorealistic scenes, and localizes new images against those maps.
Everything is Rust: no C++, OpenCV or CUDA toolchain to build. GPU work runs
on any GPU through wgpu. Models are read and written in COLMAP format.

### Performance at a glance

Measured on public real data. ATE / error: lower is better.

| Task | Dataset | visloc-rs | Baseline |
| --- | --- | ---: | ---: |
| Photo SfM | ETH3D Electro, 1,200 images | **3.50 cm**, mapper **3.46× faster** | COLMAP 3.9 CPU 4.68 cm |
| GPU SfM | EuRoC MH_05, 200 frames | **2.58 cm, 102 s** | COLMAP 4.1 CUDA 193.7 cm, 764 s |
| Stereo-inertial SLAM | EuRoC, 11 sequences (mean ATE) | **0.031 m**, real time on 11/11 | ORB-SLAM3 0.035 m (wins 2/11) |
| Field VI-SLAM | 5 datasets, 42 runs | **0 diverged** | Basalt's EuRoC config: 3 diverged |
| Egocentric VI-SLAM | LaMAria test set (Score, higher is better) | 57.8 (sixth) | Aria's SLAM 75.9 |
| Photos → 3DGS | 5 benchmark scenes | faster on **5/5**, PSNR within 0.05 dB on 4/5 | brush 0.3 |
| 3DGS training (CUDA) | Mip-NeRF 360, Tanks and Temples, Deep Blending (13 scenes) | **27.84 / 24.55 / 30.01 dB**, LPIPS lower on 3/3 | 3DGS paper 27.21 / 23.14 / 29.41 dB |
| Map localization | EuRoC MH_02 in an MH_01 map | **3,039 / 3,040** frames, 1.9 cm | — |
| Stereo VO | KITTI 00 / 09 | **1.23 m / 2.07 m** | ORB-SLAM2 1.3 m / 3.2 m |

**Where it still loses:** COLMAP CUDA is more accurate on 3/8 EuRoC
sequences; ORB-SLAM3 wins MH_04 and MH_05; five methods are ahead on
LaMAria's test set. All tables, figures and the sensor-support matrix are in
**[docs/results.md](docs/results.md)**.

## Try it

**In the browser, nothing to install:** [photo SfM](https://rsasaki0109.github.io/visloc-rs/sfm/),
[VIO](https://rsasaki0109.github.io/visloc-rs/slam/), a
[store map](https://rsasaki0109.github.io/visloc-rs/store/), a
[room map](https://rsasaki0109.github.io/visloc-rs/room/), a
[floor plan](https://rsasaki0109.github.io/visloc-rs/plan/) and a
[Gaussian splat viewer](https://rsasaki0109.github.io/visloc-rs/splat/).

**Locally** (Rust 1.88+ only; datasets are not bundled):

```bash
# Photos -> camera poses, Gaussian splat and mesh (GPU via wgpu)
cargo run --release -p visloc-gsplat-train --features gpu,euroc --example gsplat_photos -- \
  --images /path/to/my_photos --out runs/my-scene

# Stereo-inertial VI-SLAM on a EuRoC sequence
cargo run --release --example basalt_euroc_online_slam_demo --features basalt-lm-workspace-reuse -- \
  --euroc-dir /path/to/MH_01_easy \
  --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --out-dir target/basalt_mh01_online

# Why does SLAM fail on my recording?
cargo run --release -p visloc-doctor -- doctor /path/to/recording --calib camchain-imucam.yaml

# Smallest end-to-end check: localize a synthetic query, no data needed
cargo run --example localize_dummy
```

`scripts/check.sh` runs the full local quality gate (`fmt`, `clippy`, `test`, `doc`).

- **Rust library:** `cargo add visloc-rs` ([crates.io](https://crates.io/crates/visloc-rs), [API docs](https://docs.rs/visloc-rs))
- **Python:** `pip install visloc` ([bindings](bindings/python/README.md))
- **ROS 2:** VIO and map-localization nodes, no ROS install needed to build ([ros2/visloc-ros2](ros2/visloc-ros2/README.md)), with Nav2 integration ([navigation](docs/navigation.md))
- **Copper (copper-rs):** the stereo-inertial VIO, the VIO with the online mapper (loop closure + global BA) and map localization as Copper tasks, including the ROS 2 nodes' wheel odometry fusion and calibration, map priors and recovery requests (fed back through a loop channel), with a EuRoC playback source ([copper/cu-visloc](copper/cu-visloc/README.md))
- **Prebuilt binaries:** `visloc` (from 0.7.0), `gsplat_photos`, `visloc_mvs`, `colmap_incremental_mapper` and `visloc_web` for Linux, Windows and macOS on each [release](https://github.com/rsasaki0109/visloc-rs/releases), or the container image `ghcr.io/rsasaki0109/visloc-rs` ([docker](docs/docker.md))

## Sensor support

| Sensor setup | Tasks | Status |
| --- | --- | --- |
| Monocular photos / video | SfM, 3DGS, mesh, dense MVS | **Benchmarked** (MVS experimental) |
| Monocular + IMU | VIO + mapping | Experimental |
| Stereo, RGB-D | VO / SLAM | **Benchmarked** |
| Stereo + IMU | VIO + mapping, map save / localize | **Benchmarked** |
| Multi-camera rig | SfM, relocalization | Experimental / **Benchmarked** |
| Wheel odometry, GNSS | Corrected into a map frame / pose-graph fusion | Experimental |

LiDAR is not supported. Headline numbers and entry points per setup:
[full sensor matrix](docs/results.md#sensor-support).

## Structure from Motion

A COLMAP incremental-mapper port with GPU SIFT and matching. On the 13 ETH3D
DSLR training scenes, with the same COLMAP features and matches for all three
mappers:

| Mapper (4 threads) | Mean AUC@1° / 3° / 5° | Registered | Mapper time |
| --- | ---: | ---: | ---: |
| visloc-rs | 50.9 / 75.5 / 82.1 | 445 / 454 | **28.4 s** |
| COLMAP 4.2 incremental | 50.4 / 75.2 / 81.7 | 445 / 454 | 200.7 s |
| COLMAP 4.2 global (GLOMAP) | 51.6 / 75.5 / 81.7 | 454 / 454 | 184.4 s |

<p align="center">
  <img src="docs/assets/euroc_mh05_vs_colmap.gif" alt="EuRoC MH_05: COLMAP 4.1 GPU trajectory breaks (ATE 193.7 cm, 764 s) while visloc-rs stays on ground truth (2.58 cm, 102 s), then a 3D Gaussian Splatting flythrough trained from the visloc-rs poses" width="720"><br>
  <sub>EuRoC MH_05, same 200 frames, same GPU: COLMAP 4.1 CUDA breaks (193.7 cm, 764 s), visloc-rs stays at <b>2.58 cm</b> in <b>102 s</b>.</sub>
</p>

Details: [SfM results](docs/results.md#structure-from-motion),
[EuRoC vs COLMAP](docs/euroc_gpu_sfm_vs_colmap.md).

## Visual-inertial SLAM

A faithful Rust port of [Basalt](https://github.com/VladyslavUsenko/basalt)
(stereo-inertial VIO plus a keyframe / loop-closure mapper), matching native
Basalt's ATE to within 0.1% on all 11 EuRoC sequences. With the online
mapper it runs in real time on all 11 and beats ORB-SLAM3 on 9 of them:

<p align="center">
  <img src="docs/assets/basalt_online_vs_orbslam3.png" alt="Bar chart of full-trajectory SE(3) ATE, visloc-rs online VI-SLAM vs measured ORB-SLAM3, across all 11 EuRoC sequences" width="720">
</p>

<p align="center">
  <img src="docs/assets/hero_vislam_lamaria.gif" alt="Visual-inertial SLAM on LaMAria sequence_1_19 (Project Aria glasses, 1.0 km city walk). Left: both Aria SLAM cameras with the points the VIO is tracking. Right: top-down trajectories growing in time against the pseudo ground truth: visloc-rs (blue) and OpenVINS (orange) stay on the route, Basalt with its upstream configuration (red) drifts away." width="720"><br>
  <sub>Visual-inertial odometry on <a href="https://lamaria.ethz.ch">LaMAria</a> sequence_1_19: Project Aria glasses, 1.0 km city walk, 15 min, both SLAM cameras + IMU, no loop closure. LaMAria Score (official evaluator, higher is better): <b>visloc-rs 50.0</b>, OpenVINS 49.9 (estimate shipped with the LaMAria demo), Basalt with its upstream configuration 7.7 (run through this repository's parity-verified Basalt port). Trajectories are Sim(3)-aligned to the pseudo ground truth as the evaluator does. <a href="docs/lamaria_multicam.md">Details and the other training sequences</a>.</sub>
</p>

One field config also covers forest, night, drones, a parking garage and
underwater (42 runs, none diverge), and runs in real time on 2 x86 cores.
Details: [VI-SLAM results](docs/results.md#visual-inertial-slam-basalt-rust-port),
[field](docs/results.md#in-the-field-forest-drones-parking-garage-underwater),
[LaMAria](docs/results.md#project-aria-glasses-lamaria).

## Photos to splat and mesh

One `gsplat_photos` command runs SfM, trains a 3D Gaussian Splatting scene on
hand-written wgpu passes (faster than brush 0.3 on 5/5 benchmark scenes) and
fuses a mesh. `--equirect` takes 360° panoramas, and `--viewer 8090` shows
the splat in a browser as it trains.

<p align="center">
  <img src="docs/assets/photos_to_mesh.gif" alt="south-building: each raw input photo next to the trained Gaussian splat and the extracted mesh rendered from the same recovered pose" width="720"><br>
  <sub>COLMAP's south-building, 128 raw JPGs: each photo next to the trained splat and the mesh, all registered, held-out PSNR 22.77, 37 min end to end.</sub>
</p>

<p align="center">
  <img src="docs/assets/hero_reconstruction.gif" alt="One continuous orbit camera circling a whole city block (Hierarchical 3DGS SmallCity) from high above the rooftops, a viewpoint no input photo has: the sparse SfM point cloud of the surrounding streets and the 5,583 recovered camera frustums tracing the bicycle's path around the block pop in, dissolve into the photoreal 3D Gaussian splat rendered with visloc-rs's own Rust + wgpu renderer, streets and parked cars included, then dissolve into the extracted mesh." width="640"><br>
  <sub>5,822 photos of a city block &rarr; 5,583 camera poses &rarr; 4.7M-gaussian splat &rarr; 5.9M-triangle mesh in 2.5 h, one <code>gsplat_photos</code> command, no COLMAP or Python, orbited from high above where no input photo was taken. <a href="docs/photos_to_splat.md">Details</a>.</sub>
</p>

Details: [photos to splat and mesh](docs/photos_to_splat.md).
`gsplat_edit` crops a trained splat, removes floaters, transforms it (the
spherical-harmonics colour turns with it), merges scenes and converts
between PLY, `.splat`, SPZ and SOG, on the CPU; `gsplat_studio` does the
same edits in a browser with a live preview:
[editing a splat](docs/splat_editing.md).

## Localize against a map

The stereo-inertial SLAM saves its map as a COLMAP model, and another session
localizes in it without running SLAM again:

```bash
# 1. Map MH_01 and save the map
cargo run --release --example basalt_euroc_online_slam_demo -- \
  --euroc-dir /path/to/MH_01_easy \
  --calibration configs/basalt/variants/official_euroc_ds/euroc_ds_calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --out-dir target/mh01_slam --save-map target/mh01_map

# 2. Localize MH_02 against it
cargo run --release --example basalt_euroc_localize_demo -- \
  --map target/mh01_map --euroc-dir /path/to/MH_02_easy --out-dir target/mh02_on_mh01
```

<p align="center">
  <img src="docs/assets/hero_map_localization.gif" alt="Map-based localization on EuRoC: the 3D landmarks of a map saved by the stereo-inertial SLAM from the MH_01 flight, with the MH_02 flight's visual-inertial odometry corrected into its frame. Inset: the current camera image with the keypoints that matched the map in green. In the map: the current camera in red with green rays to the landmarks it matched, and its map-frame trajectory so far in orange, unbroken, tracing the flight's loops through the machine hall." width="720"><br>
  <sub>Map-based localization: EuRoC MH_02 in a map that the stereo-inertial SLAM saved from MH_01, a different flight. The map fixes correct the VIO into the map frame, so every frame gets a map pose (orange): <b>3,039 of the 3,040 frames, at 1.9 cm RMSE</b> against ground truth. Green: the keypoints that matched the map, searched around where the corrected VIO predicts each landmark (98% of the images match; 81% when each image is matched alone), and rays to those landmarks. The same runs in real time as ROS 2 nodes. <a href="docs/basalt_map_localization.md">Details and the other EuRoC queries</a>.</sub>
</p>

With `--vio`, the VIO is corrected into the map frame and every frame gets a
map pose. Maps of several sessions merge with `basalt_map_merge`, and the
ROS 2 nodes publish `map -> odom` for Nav2. Details:
[localization results](docs/results.md#localize-against-a-map),
[navigation](docs/navigation.md).

<p align="center">
  <img src="docs/assets/map_merge_kitti.gif" alt="Three KITTI raw drives through one residential district, recorded on two days, each mapped by its own stereo-inertial SLAM session in its own frame, then merged one at a time into one map of the district, and a drive at street level along a street two of them share, past parked cars and houses." width="720"><br>
  <sub>Multi-session mapping: three <a href="https://www.cvlibs.net/datasets/kitti/raw_data.php">KITTI raw</a> drives (4.9 km, 30 Sep and 3 Oct 2011), each mapped on its own, merged by <code>basalt_map_merge</code> into one district map: <b>1.1 m RMSE</b> against the OXTS ground truth over all three, about the base drive's own SLAM error. Each covers its own part of the district and they share a few streets, so only the merge makes the whole. Colours from the colour cameras, brightened for display. Data CC BY-NC-SA 3.0, and so is this GIF. <a href="docs/basalt_map_localization.md#across-days-three-kitti-raw-drives">Details</a>.</sub>
</p>

## Documentation

- [Results in detail](docs/results.md): every table, figure and run command
- [Demo index](docs/demo_strategy.md) and [archived README details](docs/readme_details.md)
- [Feature matrix](docs/feature_matrix.md), [API stability](docs/api_stability.md), [COLMAP compatibility](docs/colmap_compatibility.md), [migration notes](docs/migration.md)
- [visloc doctor](docs/doctor.md): why SLAM fails on a recording, and why COLMAP left photos out
- [Store map](docs/store_map.md): shelves and products in 3D from a phone's walk
- [Room map](docs/room_map.md): what stands where in a room, and how many of each
- [Reproducibility contract](docs/reproducibility.md)
- [Roadmap](docs/roadmap.md), [contributing](CONTRIBUTING.md), [security](SECURITY.md), [changelog](CHANGELOG.md)

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
