# TUM RGB-D: visloc-rs (Basalt port) vs RTAB-Map

RGB-D SLAM on eight [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
sequences, run on the same machine against
[RTAB-Map](https://github.com/introlab/rtabmap) 0.25.5 built from source. The
visloc side is the Basalt port with no ML runtime: a dense LK tracker, the depth
map as a virtual right camera, the estimator's stereo visual-only mode and the
online mapper (loop closure, global BA), driven by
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

RTAB-Map is not deterministic run to run (fr1_desk: 0.054, 0.038, then 0.067 m
with the same command), so the table gives every run made.

**visloc-rs.** `scripts/run_tum_rgbd_basalt.sh`, i.e.

```text
basalt_tum_rgbd_slam_demo --tum-dir SEQ --config configs/basalt/tum_rgbd/tum_rgbd_config.json \
  --out-dir OUT --mapper --mapper-relative-pose-weight 0.03 --loop-candidates 5
```

One config for all eight sequences. The run is deterministic (fr1_desk
repeated: 0.0184 m both times).

**Metric.** ATE RMSE from `evo_ape tum groundtruth.txt EST -a` (SE(3)
alignment) over all frames. visloc's SLAM trajectory is
`trajectory_online.tum` (every frame, corrected by the mapper's keyframe
poses); odometry is `trajectory.tum`.

## Results

ATE RMSE (m), SE(3). Lower is better.

| sequence | frames | visloc odometry | **visloc SLAM** | RTAB-Map (each run) | verdict |
| --- | ---: | ---: | ---: | --- | --- |
| fr1_xyz | 792 | 0.0360 | **0.0094** | 0.0113, 0.0108, 0.0109 | win |
| fr1_desk | 573 | 0.0429 | **0.0184** | 0.0539, 0.0382, 0.0672 | win |
| fr1_desk2 | 620 | 0.0790 | **0.0348** | 0.0411, 0.0587, 0.0443 | win |
| fr1_room | 1,352 | 0.2578 | **0.0592** | 0.0645, 0.0799, 0.0850 | win |
| fr2_xyz | 3,615 | 0.0257 | **0.0129** | did not finish (stopped at 1,355 of 3,615 frames after 9.5 h) | – |
| fr2_desk | 2,893 | 0.0795 | **0.0718** | 0.1243 | win (SE(3); see below) |
| fr3_long_office_household | 2,488 | 0.2850 | 0.0326 | **0.0216** | behind |
| fr3_nostructure_texture_near_withloop | 1,639 | 0.0598 | 0.0521 | **0.0188**, **0.0178** | behind |

Of the seven sequences both tools finished, visloc's ATE is lower on five
(below every RTAB-Map run on each) and higher on two.

Per-frame drift (RPE RMSE, 1 frame, translation) is lower for visloc on
fr1_desk (8.9 vs 9.5 mm), fr1_desk2 (9.5 vs 10.5 mm) and
fr3_nostructure (9.4 vs 10.5 mm), higher on fr1_room (14.4 vs 9.6 mm) and
fr3_long_office (7.4 vs 6.2 mm).

**fr2 depth scale.** On the Freiburg 2 sequences visloc's trajectories are about
4% too short (Sim(3) alignment: fr2_desk 0.0219 m, fr2_xyz 0.0071 m), the depth
scale error for which ORB-SLAM2's TUM2 settings use a depth factor of 5208
instead of 5000. Both tools read 5000 here. RTAB-Map's fr2_desk trajectory
has the same error and more (SE(3) 0.1243 m); with Sim(3) alignment, which
removes the scale error, RTAB-Map is ahead on fr2_desk (0.0162 vs 0.0219 m).

**Runtime.** fr1_desk on the same machine and load (four cores, one other
process): visloc 354 ms per frame (odometry 116 ms, the rest the
synchronous, deterministic mapper), RTAB-Map 156 ms. Neither runs at the
camera's 30 Hz in these settings. RTAB-Map's time per frame grows with the map
(fr2_desk took 10.2 h, the last frames over 20 s each; fr2_xyz above); visloc's mapper also grows but finished every sequence.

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

## Where it still loses

- **fr3_long_office_household**: 0.0326 vs 0.0216 m. With
  `vio_min_frames_after_kf` 5 it is 0.0228 m (and fr1_room 0.0790 m), so one
  keyframe policy does not yet suit both.
- **fr3_nostructure_texture_near_withloop**: 0.0521 vs 0.0178–0.0188 m. The only loop
  is in the last two seconds, back over the first poster. The mapper finds no
  loop pair: the keyframes still in the odometry window when the sequence
  ends are never marginalized into the mapper, and BoW retrieval on this
  poster scene scores the right keyframes at noise level (best candidates
  0.04–0.05, 3–18 mutual matches).
- **Speed**: 2.3× RTAB-Map's time per frame on fr1_desk.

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

## Reproduce

```bash
pip install evo
scripts/run_tum_rgbd_basalt.sh /data/rgbd_dataset_freiburg1_desk /data/rgbd_dataset_freiburg1_room
```
