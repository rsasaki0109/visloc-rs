# TUM RGB-D: visloc-rs (Basalt port) vs RTAB-Map

RGB-D SLAM on eight [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
sequences, run on the same machine against
[RTAB-Map](https://github.com/introlab/rtabmap) 0.25.5 built from source. The
visloc side is the Basalt port with no ML runtime: a dense LK tracker, the depth
map as a virtual right camera, the estimator's stereo visual-only mode and the
online mapper (loop closure, global BA over multi-scale keyframe features
with the depth measurements), driven by
`examples/basalt_tum_rgbd_slam_demo.rs`. (The SuperPoint + LightGlue virtual
stereo path of [tum_rgbd_benchmark.md](tum_rgbd_benchmark.md) is a different
pipeline.)

Local development measurements on public data, not a leaderboard submission.

## Setup

**Inputs.** Each RGB image is paired with the depth image closest in time
(at most 20 ms apart); both tools use the same pairs (for example 573 on
fr1_desk). Depth is `pixel / 5000` for both, as RTAB-Map's `rgbd_dataset` tool
uses for every sequence. visloc undistorts the tracked fr1/fr2 points with
TUM's published distortion coefficients; RTAB-Map's tool uses the same
intrinsics without distortion.

**RTAB-Map.** `rtabmap-rgbd_dataset` with the settings that make every frame a
node, as used for its TUM evaluations:

```text
--Rtabmap/DetectionRate 0 --RGBD/LinearUpdate 0 --RGBD/AngularUpdate 0 --Mem/STMSize 30
```

RTAB-Map is not deterministic run to run (fr1_desk: 0.054, 0.038, 0.067, then
0.049 m with the same command), so the table gives every run made.

**visloc-rs.** `scripts/run_tum_rgbd_basalt.sh`, i.e.

```text
basalt_tum_rgbd_slam_demo --tum-dir SEQ --config configs/basalt/tum_rgbd/tum_rgbd_config.json \
  --out-dir OUT --mapper --mapper-relative-pose-weight 0.03 --loop-candidates 5 \
  --mapper-pyramid-levels 8 --mapper-depth-std 0.0015 --rigid-track-check
```

One config for all eight sequences. The run is deterministic (all eight
sequences repeated with a rebuilt binary: byte-identical trajectories).

**Metric.** ATE RMSE from `evo_ape tum groundtruth.txt EST -a` (SE(3)
alignment) over all frames. visloc's SLAM trajectory is
`trajectory_online.tum` (every frame, corrected by the mapper's keyframe
poses); odometry is `trajectory.tum`.

## Results

ATE RMSE (m), SE(3). Lower is better.

| sequence | frames | visloc odometry | **visloc SLAM** | RTAB-Map (each run) | verdict |
| --- | ---: | ---: | ---: | --- | --- |
| fr1_xyz | 792 | 0.0348 | **0.0089** | 0.0113, 0.0108, 0.0109 | win |
| fr1_desk | 573 | 0.0416 | **0.0176** | 0.0539, 0.0382, 0.0672, 0.0485, 0.0623, 0.0262¹, 0.0847, 0.0482, 0.0507 | win |
| fr1_desk2 | 620 | 0.0577 | **0.0249** | 0.0411, 0.0587, 0.0443 | win |
| fr1_room | 1,352 | 0.1186 | **0.0465** | 0.0645, 0.0799, 0.0850 | win |
| fr2_xyz | 3,615 | 0.0269 | **0.0161** | did not finish (stopped at 1,355 of 3,615 frames after 9.5 h) | – |
| fr2_desk | 2,893 | 0.0687 | **0.0691** | 0.1243 | win (SE(3); see below) |
| fr3_long_office_household | 2,488 | 0.0968 | **0.0170** | 0.0216 | win |
| fr3_nostructure_texture_near_withloop | 1,639 | 0.0643 | **0.0139** | 0.0188, 0.0178 | win |

¹ RTAB-Map's own RMSE for that run (its pose file was overwritten by the
next run; for the other two runs of that session RTAB-Map's own RMSE and
evo's agree to 0.05 mm).

On all seven sequences both tools finished, visloc's ATE is below every
RTAB-Map run. The closest margins are fr3_long_office (21%) and fr1_room
(28% below RTAB-Map's best run of three).

Per-frame drift (RPE RMSE, 1 frame, translation) is lower for visloc on all
seven: fr1_xyz 5.5 vs 6.2 mm, fr1_desk 8.9 vs 9.5 mm, fr1_desk2 9.5 vs 10.5
mm, fr1_room 9.3 vs 9.6 mm, fr2_desk 4.30 vs 4.37 mm, fr3_long_office 5.4 vs
6.2 mm and fr3_nostructure 9.4 vs 10.5 mm.

**fr2 depth scale.** On the Freiburg 2 sequences visloc's trajectories are about
4% too short (Sim(3) alignment: fr2_desk 0.0193 m, fr2_xyz 0.0087 m), the depth
scale error for which ORB-SLAM2's TUM2 settings use a depth factor of 5208
instead of 5000. Both tools read 5000 here. RTAB-Map's fr2_desk trajectory
has the same error and more (SE(3) 0.1243 m); with Sim(3) alignment, which
removes the scale error, RTAB-Map is ahead on fr2_desk (0.0162 vs 0.0193 m).

**Runtime.** fr1_desk, each tool alone on the same four-core machine (Xeon
2.3 GHz), one run after the other, twice: visloc 34.6 and 35.1 s (60–61 ms
per frame), RTAB-Map 80.7 and 71.7 s (125–141 ms per frame). visloc is about
2.2× faster. On the other sequences visloc takes 51–69 ms per frame on fr1
and fr3, 85 ms on fr2_desk and 82 ms on fr2_xyz. On a slower machine (Xeon
2.1 GHz), before item 13, the same comparison gave 102–117 against 192–213
ms per frame (four and three runs). RTAB-Map's time per frame grows with
its map: fr2_desk took 10.2 h, the last frames over 20 s each, and fr2_xyz
did not finish. Neither tool runs at the camera's 30 Hz in these settings.
An earlier session, before the changes in item 12, measured visloc at 267
ms and RTAB-Map at 109 ms per frame on fr1_desk.

## What it took

Starting point: the Basalt estimator had a visual-only mode for one camera
only, and its patch KLT frontend lost about a third of the tracks per frame
on TUM (nearly all on motion-blurred frames). Measured changes, in order:

1. **Stereo visual-only estimator** (`vio_visual_only` with two cameras): the
   counterpart of upstream's `SqrtKeypointVoEstimator`, metric from the
   baseline, no two-view bootstrap and no scale row. The depth map enters as a
   virtual right camera at `u - b * fx / d` (ORB-SLAM2's RGB-D convention).
   Synthetic test: exact stereo tracks recover the trajectory to 1.4e-7 m.
2. **Dense pyramidal LK tracker** (`visloc_basalt::dense_lk`): track survival
   on fr1 77% → 96% against Basalt's KLT on the same frames, seeded by a
   constant-angular-velocity rotation prediction.
3. **Stereo pair first when triangulating** a new landmark: the target frame
   still has its pre-solve pose, which a temporal pair would bake into the
   landmark (fr3_long_office odometry 0.495 → 0.402 m).
4. **Post-solve outlier filter on** (`vio_filter_outliers`): fr1_room odometry
   0.366 → 0.192 m, fr3_long_office 0.402 → 0.244 m.
5. **Gauge anchor**: keyframe solves moved the whole window (poses and
   landmarks together, at no visual cost) by up to 0.5 m, because the
   marginal prior did not hold the 6-DoF gauge. The oldest window frame is now
   held at its pre-solve pose during each solve (stereo visual-only only):
   fr3_long_office multi-centimetre frame jumps 26 → 6, odometry ATE 0.244 →
   0.208 m.
6. **Mapper relative-pose factor weight 0.03** (`--mapper-relative-pose-weight`,
   upstream 1): the odometry factors were overconfident against the mapper's
   own matches. fr3_long_office SLAM 0.042 → 0.023 m, fr1_desk2 0.059 →
   0.041 m.
7. **Loop candidates past the top-k** (`--loop-candidates 5`,
   `OnlineMapperConfig::loop_candidates_top_k`): the five best-scoring
   keyframes older than the loop gap are also matched, because recent
   keyframes fill the top-5. fr1_room loop pairs 12 → 22.
8. **A keyframe as soon as the connected-track ratio drops**
   (`vio_min_frames_after_kf` 5 → 1 in the TUM config): the window no longer
   starves during fast motion. fr1_room 0.079 → 0.059 m, fr1_desk2 0.041 →
   0.035 m, fr1_desk 0.019 → 0.018 m, but fr3_long_office 0.023 → 0.033 m.
9. **Multi-scale keyframe features** (`--mapper-pyramid-levels 8`,
   `OnlineMapperConfig::feature_pyramid_levels`): the mapper's ORB features
   were single-scale, and on fr3_nostructure the camera returns to the first
   poster from a different distance. On those image pairs OpenCV's ORB finds
   23–49 essential-matrix inliers with one level and 108–225 with eight. With
   an 8-level, 1.2× pyramid the mapper closes that loop: fr3_nostructure
   0.0521 → 0.0152 m, fr3_long_office 0.0326 → 0.0244 m, fr1_desk2 0.0348 →
   0.0251 m, but fr1_room 0.0592 → 0.0635 m.
10. **Depth in the global BA** (`--mapper-depth-std 0.0015`,
    `GlobalBaConfig::depth_inverse_std`): the mapper's BA used bearings
    only, so its map points had no depth measurement. Each observation with a
    depth (sampled at the feature, rejected across a depth edge) now adds an
    inverse-depth residual, `rho / z - 1 / d`, with a standard deviation of
    0.0015 m⁻¹ (Kinect noise grows with the square of the depth, so it is
    about constant in inverse depth). fr3_long_office 0.0244 → 0.0198 m
    (0.0224 at 0.01, 0.0206 at 0.003); finite-difference test of all
    Jacobians.
11. **Pyramid level in the pixel noise** (`MapperObservation::pixel_scale`):
    a corner found on level l is only located to about 1.2^l pixels of the
    full image, so its reprojection residual is whitened by that factor, as
    ORB-SLAM does. fr1_room 0.0637 → 0.0615 m, fr3_nostructure 0.0152 →
    0.0134 m, fr3_long_office 0.0198 → 0.0206 m.
12. **Speed, with the same output** (every trajectory of the eight
    sequences byte-identical before and after): the demo now uses the
    estimator's lean MargData path (`set_lean_marg_data`, as the EuRoC demos
    do), which skips re-factorizing every landmark per LM trial (estimator
    time on fr1_desk 216 → 46 s); the dense LK tracker computes each window
    column's x interpolation and each row's y interpolation once instead of
    per pixel (tracking 26 → 10 s, a test holds it to the per-pixel sample
    bit for bit); and image decoding, undistortion and mapper ingestion run
    on their own threads, in frame order. fr1_desk 423 → 102–117 ms per
    frame on the 2.1 GHz machine.
13. **Tracks checked against the depth points' rigid motion**
    (`--rigid-track-check`): a track with a valid depth in this and the
    previous frame gives a 3D point pair; a deterministic RANSAC (3-point
    Kabsch, 300 hypotheses, tolerance 2 cm + 0.005 d² for Kinect noise)
    finds the frame's rigid motion, and when at least 6 pairs and half of
    them agree, the tracks that do not are dropped before the solve and are
    no longer tracked. LK tracks that slide on motion blur or along an edge
    otherwise reach the estimator, whose reprojection outlier filter only
    runs after the solve. About 3.7 tracks per frame rejected on fr1_room.
    Odometry ATE fr1_room 0.258 → 0.119 m, fr3_long_office 0.285 → 0.097 m;
    SLAM fr1_room 0.0615 → 0.0465 m, fr3_long_office 0.0206 → 0.0170 m,
    fr2_desk 0.0741 → 0.0691 m (Sim(3) 0.0251 → 0.0193 m), fr2_xyz 0.0180 →
    0.0161 m; fr1_desk 0.0174 → 0.0176 m and fr3_nostructure 0.0134 →
    0.0139 m.

## Where it still loses, or nearly

- **fr2_desk with Sim(3) alignment**: 0.0193 vs 0.0162 m (the shared fr2
  depth-scale error favours neither tool under SE(3), but RTAB-Map's shape is
  better once scale is removed). Before item 13 the gap was 0.0251 m, and it
  was not the odometry: frame to frame visloc's error was lower (2.7 vs 3.8
  mm and 0.26° vs 0.43° RPE), and so was its unscaled drift over 1 s and 5 s
  (0.018 vs 0.021 m, 0.051 vs 0.072 m). Nor the loop closures: at places
  revisited after more than 10 s visloc's relative error was 0.012 m,
  RTAB-Map's 0.020 m. RTAB-Map's trajectory is 7% too large (Sim(3) scale
  0.934; the depth factor accounts for 4%, visloc's 0.962), and once that is
  removed its mid-sequence shape is better. No mapper setting moved visloc's
  0.025 m then (see the negative results); with the depth factor 5208 of
  ORB-SLAM2's TUM2 settings, outside this protocol, visloc gave 0.0214 m
  under both alignments. A larger mapper point budget with item 13 reaches
  0.0164 m, but loses fr3_nostructure's loop (negative results).
- **fr2_xyz** (0.0161 m) is still above its 0.0129 m from before items 9–11
  (1,000+ keyframes, 5,000 loop pairs on a scene the camera never leaves);
  RTAB-Map did not finish it, so there is no comparison.
- **fr1_room**: the odometry still drifts most where the camera sweeps a
  bare, motion-blurred cabinet at 28 s (image sharpness, the variance of the
  Laplacian, falls from 209 to 22); item 13 halved the odometry ATE there
  (0.258 → 0.119 m), and the SLAM result is 28% below RTAB-Map's best run.

## Negative results

- Basalt's patch KLT as the TUM frontend (`--frontend basalt`): one third of
  the tracks lost per frame; a ground-truth rotation seed did not help.
- LK forward-backward threshold: 2 px → fr1_room odometry 0.75 m; 0.5 px helps
  fr1_room (SLAM 0.064 m) but loses fr1_desk2 (0.050 m); 0.75 px diverged on
  fr1_room (1.6 m). 1 px is kept.
- Fundamental-matrix RANSAC on frame-to-frame tracks (1 px, as VINS-Mono):
  rejected 1.4% of the tracks, fr1_room odometry 0.28 → 0.74 m. Removed.
- Up to 20–30 LM iterations: removes the keyframe jumps that 5 fixes, but not
  the drift; slower.
- Landmarks from the depth pair only (no temporal triangulation):
  fr3_long_office better, fr1_room worse.
- An urgent-keyframe rule (ratio < 0.5 after one frame, regular spacing 5):
  fr1_room 0.062, fr1_desk2 0.035, fr3_long_office 0.032 m, no better than 8.
- A larger keyframe window with 8 on fr3_long_office: 10 keyframes 0.029 m,
  14 keyframes 0.057 m.
- The mapper without odometry factors: fr3_long_office 0.160 m. One joint
  relative-pose factor per keyframe (`--mapper-joint-factors`): 0.028 m,
  weaker than 6.
- fr2_desk under Sim(3), before item 13 (0.0251 m with the defaults):
  mapper depth σ 0.003 / 0.0008 / no depth residual 0.0255 / 0.0252 /
  0.0258 m; 10 loop candidates 0.0251; relative-pose weight 0.1 / 0.01
  0.0258 / 0.0258; 40 final LM iterations 0.0251; outlier threshold 2 px
  0.0251; 3 observations per landmark 0.0251; 10 BoW match candidates
  0.0260. Virtual baseline 0.2 / 0.4 m (depth weighted 2.5× / 5× more in
  the odometry): odometry 0.044 → 0.086 / 0.079 m, SLAM 0.0274 / 0.0250.
  Without the lens distortion (as RTAB-Map's tool reads it) 0.0261.
  Correcting the keyframe poses onto the per-frame odometry instead of the
  in-window refined poses: 0.0248.
- A larger mapper point budget (`config.mapper_detection_num_points`; the
  8-level pyramid leaves the full-resolution level about 22% of it). 3600
  points without item 13: fr2_xyz 0.0180 → 0.0149 m, fr1_desk 0.0166,
  fr1_desk2 0.0233, fr3_long_office 0.0200, fr2_desk Sim(3) 0.0225 m, but
  fr1_room 0.0671 m (behind RTAB-Map's best run) and fr3_nostructure 0.0155
  m. With item 13: fr2_desk Sim(3) 0.0164 m (RTAB-Map 0.0162 m), fr2_xyz
  0.0137 m, fr1_room 0.0465 m, but fr3_nostructure 0.0303 m (2400 points:
  0.0489 m, its end-of-sequence loop not closed; 3600 points with 10 loop
  candidates: 0.0301 m). 1600 points: fr3_nostructure 0.0165, fr2_desk
  Sim(3) 0.0187 m. 800 is kept. At 3600 points fr3_nostructure's error is
  spread over the whole run (not one bad loop) and the mapper accepts fewer
  consecutive-keyframe pairs (601 vs 672). Not the cause: corners repeated
  across pyramid levels making the ratio test ambiguous
  (`OnlineMapperConfig::match_distinct_radius_px` 4 px, which ignores such
  copies: fr3_nostructure 0.0301 m with 10 loop pairs instead of 4, fr2_desk
  Sim(3) 0.0176 m, fr1_room 0.0459 m; at 800 points fr3_nostructure 0.0137
  m); the depth residuals (none: 0.0281 m; σ 0.004: 0.0290 m); 4 instead of
  8 levels (0.0330 m; fr2_desk Sim(3) 0.0174 m).
- Fewer, coarser pyramid levels (4 levels, 1.4× apart): fr3_nostructure
  0.0156 m, fr1_room 0.0680 m with depth, worse than 9.
- A constant-velocity prior on each new frame in the odometry (σ 1–2 cm,
  1–2°), against the fr1_room break: the frames still stepped 0.07–0.25 m.
  The few remaining tracks agree on the wrong motion, and the prediction
  carries the previous frame's error. Removed.

## Reproduce

```bash
pip install evo
scripts/run_tum_rgbd_basalt.sh /data/rgbd_dataset_freiburg1_desk /data/rgbd_dataset_freiburg1_room
```
