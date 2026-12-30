# Map localization among moving people: measurements

![RNE outdoor street: sixty-four people out for a parade on the west street (the parade itself is not drawn): groups of spectators pack the west and north pavements, more stand talking on the east one, two walk past. Left, the robot's camera. Middle, a top view 8 m around the robot with the map's landmarks, the people (orange: truth; crosses: tracked from the camera and placed in the map frame, numbered by track), the ground truth (grey band), VIO with the map prior and no wheels (red) and the current nodes with the wheels fused (blue). Right, both errors over time on a log scale, and below it the camera-only localization's map inliers per attempt (used or not) with the share of the image inside the people's boxes](assets/crowd_localization_outdoor.gif)

*Outdoors (RNE truck street), sixty-four people out for a parade on the
west street, which is not drawn (`scenes/truck_parade_crowd_big.walkers.toml`,
RNE PR #602). The robot does not lose itself. Without wheels (red: camera,
IMU and map only, `--vio-map-prior --map-pose-needs-full --fusion
--fusion-max-speed 1.5`) the pose stays within 9.7 cm (2.4 cm RMSE); with
the wheels fused (blue, the current nodes) within 11.4 cm (1.9 cm RMSE).
The bottom right panel shows that this is the camera's doing: map fixes keep
coming in and being used while people's boxes cover up to about 60% of the
image. Only at the end of the run, facing the packed pavement, do the fixes
thin out.*

![RNE Dr Johnson interior: a packed party of thirty-two, in groups of two to five talking all over the open floor, inside and round the robot's loop, and four guests mingling. Left, the robot's camera. Middle, a top view 4 m around the robot with the map's landmarks, the people (orange: truth; crosses: tracked from the camera, in the map frame), the ground truth (grey band), VIO with the map prior and no wheels (red) and the current nodes with the wheels fused (blue). Right, both errors over time on a log scale, and the camera-only localization's map inliers with the share of the image inside the people's boxes](assets/crowd_localization_indoor.gif)

*Indoors (RNE Dr Johnson), a packed party of thirty-two
(`scenes/drjohnson_crowd.walkers.toml`). The VIO alone is pulled 45 cm
(up to 2 m) by the people; with the map it is not. Without wheels (red) the
pose stays within 7.4 cm (1.4 cm RMSE), with the wheels fused (blue)
within 3.4 cm (1.1 cm RMSE), and the camera-only map fixes are used
throughout, with people's boxes over most of the image.*

> **The RNE numbers on this page were measured with a faulty IMU**, except
> those under [Measured again](#measured-again-with-a-correct-imu). RNE's
> example 113 wrote an accelerometer that felt gravity alone, never the
> robot's own acceleration (up to 0.7 m/s² in its turns). That makes the VIO
> look worse than it is, and the levers against a dragged VIO look better.
> The public datasets (TUM, OpenLORIS, InCrowd-VI) are not affected.

Results page of [dynamic_obstacle_localization_plan.md](dynamic_obstacle_localization_plan.md).
This is Phase 0: today's localization, measured indoors with people walking
in front of the camera, before any lever. Nothing in the localization has
changed; only measurement was added.

**Headline.** With people walking through the view (TUM RGB-D fr3 walking),
single-image localization accepts many wrong poses: **22 to 145 fixes more
than 10 cm off** per sequence, none on the sequence where they sit still.
Most wrong fixes have their inliers bunched in a few image cells: a fix with
inliers in at most 4 of 16 cells is more than 10 cm off **56%** of the
time, one with 8 or more only **5%**. With an odometry, the correction's
gate keeps the map pose within 2–4 cm on three of the four walking
sequences, but still takes in 3–27 wrong fixes, and on walking_rpy the map
pose is 10 cm RMSE (20 cm worst). The walking people hide a third of the
image cells where the map has landmarks (matched in 58–67% of them, against
92% with the people seated).

## What was added (measurement only)

- `visloc_localization::{ExpectedVisibility, ImageGrid, view_diagnostics}`
  and `basalt_euroc_localize_demo --diagnostics FILE [--diag-grid N]
  [--eval-mask-dir DIR]`: per attempt,
  - `inlier_cells`: cells of a 4 × 4 image grid holding an inlier;
  - `expected`: the landmarks the map's 5 nearest keyframes (within 1 m and
    30° of the camera's axis) saw, projected into the image, from the
    predicted pose (with an odometry) or the solved one;
  - `expected_cells` / `missing_cells`: cells holding 3 or more of them,
    and of those the cells holding no inlier at all;
  - with masks: keypoints and inliers on moving things.
  Every other output is byte-identical with and without `--diagnostics`
  (checked on walking_xyz in both modes; the latency column aside). Cost:
  0.1 ms median per attempt (0.3 ms worst), against 18–60 ms of
  localization.
- Landmark counts are of limited use on these maps: a map built along a
  sequence keeps a landmark per stretch of keyframes that tracked a point,
  so one physical point has several. The cell counts do not care, and are
  what the tables use.
- `scripts/tum_rgbd_to_euroc.py`, `scripts/synth_drift_odometry.py`,
  `scripts/eval_dynamic_localization.py`.

## Setup

- **Data.** TUM RGB-D Freiburg 3, from `cvg.cit.tum.de` (CC BY 4.0):
  `sitting_xyz` and `sitting_halfsphere` (two people seated at a desk,
  moving a little; handheld camera moving) for the map; queries
  `sitting_static` (people seated, camera still) as the control and
  `walking_static`, `walking_xyz`, `walking_halfsphere`, `walking_rpy`
  (two people walking around the desk and in front of the camera). All were
  recorded in one session in one motion-capture frame. SHA-256 of the
  archives:

  | Archive | SHA-256 |
  | --- | --- |
  | `rgbd_dataset_freiburg3_walking_xyz.tgz` | `1459e9488ac0e61a2ec80dfbc35cfb77942f6d8eabded1c8d26a70be650d0e1d` |
  | `rgbd_dataset_freiburg3_walking_static.tgz` | `8aca832bf01746aa95fcc0b15bf42d78ad3bb8edef672ba4cc94a404b194f6c1` |
  | `rgbd_dataset_freiburg3_walking_halfsphere.tgz` | `c4984f4894724398590dcf18c3d9d54dbb76cce925d51695f44ad8e697fc8458` |
  | `rgbd_dataset_freiburg3_walking_rpy.tgz` | `8727e72a01da0150996aa98a63682e1798e4d6d196c30d35e8f693b33fba3d5d` |
  | `rgbd_dataset_freiburg3_sitting_static.tgz` | `6239d4b7f6edcab719b51c76434acdc238d03dad666758b51e6046992a7c3914` |
  | `rgbd_dataset_freiburg3_sitting_xyz.tgz` | `05c071672cda22a668860a935124737a4eb4fa772cbad372e73d5a99ce4be205` |
  | `rgbd_dataset_freiburg3_sitting_halfsphere.tgz` | `ba9f0fab0d07e22f04fbfae16eb4e3fb44088a32c920ad36c782b5024ed4b767` |

- **Map.** `tum_rgbd_save_map --keep-world` along the ground truth of
  `sitting_xyz` and `sitting_halfsphere` concatenated (their stamps do not
  overlap): 663 keyframe images, 40,242 landmarks. The map is in the
  ground truth's frame, so poses are scored directly, with nothing fitted.
  The seated people are in it (F3 is part of what is measured).
- **Why not a static-camera map.** A map from `sitting_static` alone (the
  camera never moves) localized 0–6 images of each walking sequence: their
  views start 25 cm or more away, and that map has one viewpoint.
- **Query settings.** `--ratio none --max-hamming 60 --min-inliers 20`.
  With the default ratio test (tuned on EuRoC), even `sitting_static`
  localized only 139 of 707 images against a `sitting_xyz` map; without it,
  707. The many near-duplicate landmarks of an RGB-D map along a sequence
  make the second-best distance close to the best.
- **Modes.**
  - *Single image*: every image localized on its own. Shows the raw fixes.
  - *Odometry*: `--odometry` with a drifting odometry made from the ground
    truth (`synth_drift_odometry.py`: 2% scale, 3°/m of yaw, step noise;
    roll and pitch kept, as an IMU would), `--localize-every 3` (10 Hz).
    Freiburg 3 records no IMU. Three seeds.
- **Machine.** 4-core container, release build, `--threads 4`.

## Single image

| Query | Localized | Longest gap | Fix error RMSE / median / max | Fixes > 10 cm | Inlier cells (median) | Mapped cells matched (median) | Time / image |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| sitting_static (control) | 707/707 (100%) | 0.1 s | 2.9 / 2.2 / 8.5 cm | **0** | 12 | 92% | 50 ms |
| walking_static | 730/743 (98.3%) | 0.3 s | 4.2 / 2.8 / 25.3 cm | **22** | 8 | 67% | 57 ms |
| walking_xyz | 710/859 (82.7%) | 1.2 s | 7.1 / 3.4 / 59.1 cm | **70** | 7 | 62% | 60 ms |
| walking_halfsphere | 602/1067 (56.4%) | 3.4 s | 10.3 / 4.5 / 84.8 cm | **95** | 8 | 67% | 58 ms |
| walking_rpy | 385/910 (42.3%) | 2.7 s | 16.2 / 7.0 / 129.2 cm | **145** | 7 | 67% | 57 ms |

The runs are deterministic (the same output bytes on a rerun).

**Inlier spread against error**, all accepted fixes of the four walking
sequences:

| Inlier cells (of 16) | Fixes | > 10 cm off |
| --- | ---: | ---: |
| ≤ 4 | 93 | 52 (**56%**) |
| 5–6 | 540 | 145 (27%) |
| 7 | 483 | 67 (14%) |
| ≥ 8 | 1,295 | 68 (**5%**) |

On `sitting_static`, every fix has 5 or more inlier cells (median 12) and
none is 10 cm off.

![The four worst fixes of walking_xyz (59, 49, 46 and 38 cm off) and two good ones (1 cm), with their inliers in red. The bad ones have their inliers on the posters on the partition, bunched in one or two places; the good ones have them over the desk, the monitors and the partitions.](assets/dynamic_tum_wrong_fixes.jpg)

The four worst fixes of walking_xyz (top row and bottom left: 59, 49, 46,
38 cm) and two good ones (1 cm), inliers in red. The bad ones are not on
the people: their inliers sit on the posters of the partition, in one or two
blobs, seen from farther back than the map was. The good ones spread over
desk, monitors and partitions. Images: TUM RGB-D, CC BY 4.0.

## With an odometry (three seeds)

Median of the three seeds, range in brackets.

| Query | Images localized | Map pose RMSE | Map pose max | Wrong fixes used (> 10 cm) | Resets |
| --- | --- | --- | --- | --- | --- |
| sitting_static (control) | 100% | 1.5 (1.3–1.8) cm | 2.8 (2.4–3.3) cm | 0 | 0 |
| walking_static | 98.8% | 2.2 (1.8–2.3) cm | 4.0 (2.7–4.4) cm | 3 (2–4) | 0 |
| walking_xyz | 87.8% | 2.0 (1.7–4.8) cm | 5.9 (3.7–12.9) cm | 12 (11–21) | 1 (0–1) |
| walking_halfsphere | 67.7% | 3.1 (2.8–4.4) cm | 9.2 (9.2–10.4) cm | 13 (11–16) | 3 (2–3) |
| walking_rpy | 55.6% | **10.0** (10.0–10.1) cm | **20.2** (19.7–20.6) cm | **27** (23–27) | 1 |

"Wrong fixes used" are fixes more than 10 cm off that the correction
accepted, initialized or reset from. Its gate (15 cm and 3°, widened with
travel) lets through fixes that are wrong by less than the gate, and they
are averaged into the correction.

## Failure modes (F1–F5 of the plan)

- **F2/F5, bunched inliers: the main source of wrong fixes.** Wrong fixes
  have their inliers in few cells, on one textured patch (posters), often
  from a view farther back than the map's. The people take away the rest
  of the view, so what is left is a small, nearly planar patch, and P3P
  RANSAC on it is poorly conditioned. Movers' own keypoints are rarely the
  inliers in these images. Lever D1 (inlier spread) addresses this
  directly.
- **F1, occlusion.** The walking people hide about a third of the mapped
  cells (58–67% matched against 92%). Fewer images localize (42–98%), but
  the longest gap without a fix stays at 3.7 s or less.
- **F5 with an odometry.** 3–27 wrong fixes pass the gate per sequence; on
  walking_rpy (fast rotation) they hold the map pose 10 cm off.
- **F3, people in the map.** The map holds the seated people. Not separated
  out yet: no masks for TUM.
- **F4, dirty odometry.** Not tested: the odometry here is synthetic.

## Phase 1, first levers: fix quality and the correction's start

Two opt-in switches in `basalt_euroc_localize_demo`, both off by default
(outputs unchanged with them off, checked on walking_xyz):

- `--min-inlier-cells K` (lever D1, `visloc_localization::apply_inlier_spread_gate`):
  a localization whose inliers occupy fewer than K cells of the 4 × 4 grid
  is turned down as if it had too few inliers (it can still be a weak fix).
- `--min-inlier-ratio R`: the same below an inlier ratio R
  (`LocalizationConfig::min_inlier_ratio`, now exposed).
- `--init-fixes N`, `--reset-after N`: `OdomCorrectionConfig`'s agreeing
  fixes that start the correction (2) and that replace it (3).
- `--init-min-inliers N`: until the correction is set, only fixes with at
  least N inliers help start it (the others are logged as `held-back`).

### Single image: inlier cells are a weaker test than the inlier ratio

Wrong fixes are the fixes more than 10 cm off; the four walking sequences
together have 332 wrong and 2,095 good fixes without a gate.

| Gate | Wrong fixes | Good fixes |
| --- | ---: | ---: |
| none | 332 | 2,095 |
| `--min-inlier-cells 5` | 280 (−16%) | −2% |
| `--min-inlier-cells 6` | 213 (−36%) | −9% |
| `--min-inlier-cells 7` | 135 (−59%) | −21% |
| `--min-inlier-cells 8` | 68 (−80%) | −41% |

Ranking the same fixes by each feature, at the threshold that loses 10% of
the good fixes:

| Feature | Wrong fixes removed at 10% good lost |
| --- | ---: |
| inlier ratio (≥ 0.165) | 63% |
| inlier count (≥ 32) | 58% |
| inliers' convex hull (≥ 13% of the image) | 46% |
| inlier cells (≥ 6) | 36% |
| mapped cells without an inlier | 18% |

A grid search over all three together does no better than the inlier
ratio alone (61% at 9.4% lost). The thresholds were picked on the same four
sequences they score, so these numbers are optimistic. **The cell count,
the lever the plan proposed, is the weakest of the three**: the wrong fixes
bunch their inliers, but they also have few and a low share of them, and
those two say it better.

### With an odometry: the gates help walking_xyz, not walking_rpy

Median of three seeds (range in brackets); the control (sitting_static) is
unchanged by every setting (1.5–1.6 cm, no wrong fix used).

| Setting | walking_xyz RMSE / wrong used | walking_halfsphere RMSE / wrong used | walking_rpy RMSE / wrong used |
| --- | --- | --- | --- |
| none | 2.0 (1.7–4.8) cm / 12 | 3.1 (2.8–4.4) cm / 13 | 10.0 cm / 27 |
| `--min-inlier-cells 6` | 1.7 (1.6–1.9) cm / 6 | 2.8 (2.7–4.1) cm / 11 | 9.5 cm / 16 |
| `--min-inlier-cells 7` | 1.7 (1.5–1.8) cm / 3 | 3.1 (2.7–3.4) cm / 9 | 11.1 cm / 9 |
| `--min-inlier-ratio 0.16` | 2.0 (1.6–4.8) cm / 11 | 3.0 (2.8–3.6) cm / 10 | 10.9 cm / 19 |
| `--init-fixes 4` | 2.5 (2.2–4.0) cm / 12 | 3.0 (2.7–3.6) cm / 11 | 7.8 cm / 27 |
| `--init-fixes 3 --reset-after 2` | 3.2 (1.6–5.0) cm / 10 | 3.7 (3.4–5.2) cm / 15 | 7.5 (5.8–7.8) cm / 24 |
| `--init-fixes 4 --min-inlier-cells 6` | 1.7 (1.7–1.9) cm / 6 | 2.8 (2.7–3.4) cm / 9 | 8.9 cm / 16 |

With the projection search, the inlier ratio is high for most images, so
the ratio gate does little here. The cell gate halves the wrong fixes used
on walking_xyz and brings its worst seed from 4.8 to 1.9 cm, at the cost of
fewer localized images (88% → 76% with 6 cells, 59% with 7). None reaches
the target of no wrong fix used.

**walking_rpy's 10 cm is its start, not stray wrong fixes.** In the first 2 s
every fix is 11–25 cm off in the same direction (21–29 inliers, a view of
the partition with people in front), so they agree with each other and set
the correction; the good fixes that follow (1–3 cm) disagree with it and
are rejected, mixed with more wrong ones, until a reset at 7 s. From 8 s on
the map pose stays at 2.5–5.7 cm (median per 2 s). A rule that trusts
agreeing fixes cannot tell a consistent bias from the truth, so neither
more initial fixes nor a quicker reset fixes it (7.5–7.8 cm at best, and a
quicker reset hurts the other sequences).

`--fusion` (the sliding-window `MapFusion`) does not help either: it is
fed the fixes the correction used, so it inherits the wrong start (walking_rpy
12.1 cm).

### Starting the correction only from strong fixes

The biased first fixes have 21–29 inliers; the good ones later mostly 40–70.
Asking more inliers of the fixes that start the correction than of the fixes
that keep it going (`--init-min-inliers`) removes the bad start:

| Setting | sitting_static | walking_static | walking_xyz | walking_halfsphere | walking_rpy | walking_rpy max | Frames with a map pose (rpy) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | 1.5 | 2.2 | 2.0 (1.7–4.8) | 3.1 (2.8–4.4) | 10.0 | 20.2 | 901 of 906 |
| `--init-min-inliers 35` | 1.5 | 2.2 | 2.0 (1.7–4.8) | 2.9 (2.7–3.7) | **3.2** (3.1–3.7) | **7.0** | 802 |
| `--init-min-inliers 45` | 1.5 | 2.2 | 2.0 (1.7–4.8) | 2.8 (2.6–3.4) | 3.5 (3.0–4.6) | 10.6 | 794 |
| `--init-min-inliers 35 --min-inlier-cells 6` | 1.5 | 2.2 | **1.7** (1.6–1.9) | 2.8 (2.6–3.5) | 3.7 (3.3–4.8) | 8.0 | 802 |

Map pose RMSE in cm, median of three seeds (range). The correction starts
3.3 s later on walking_rpy (the first 99 frames get no map pose) and 0.5 s
later on walking_halfsphere; the other sequences start as before. The
wrong fixes the correction then uses (9–26 per sequence) are mostly 10–15 cm
off, inside its gate, and are averaged with good ones; they no longer
move the pose much.

### Where this leaves Phase 1

- **walking_rpy's target (under 5 cm) is met** with `--init-min-inliers 35`,
  without hurting the others. The other target, no wrong fix used, is not:
  the gate (15 cm) is wider than the threshold that counts a fix as wrong
  (10 cm).
- Best combination measured: `--init-min-inliers 35 --min-inlier-cells 6`,
  1.5–3.7 cm on all five sequences (worst seed 4.8 cm), control unchanged,
  at the cost of fewer localized images (walking_xyz 88% → 76%).
- These were tuned on the sequences they are scored on. No default
  changes until they hold on another indoor set (Bonn, OpenLORIS cafe).
- Without an odometry, the inlier ratio is the better single-image test.

## Bonn RGB-D Dynamic: a second indoor set

**Result.** On Bonn, today's localization finds few fixes (0–33% of the
images of the dynamic sequences, 0.3% of a static one from another day),
and the setting that fixed TUM walking_rpy (`--init-min-inliers 35`) does
not carry over: fixes reach 35 inliers so rarely that the correction
starts late or never. **No default changes**, and the TUM thresholds stay
tuned to TUM.

### Ground truth of the camera

Bonn's `groundtruth.txt` is the pose of the motion-capture markers, and the
published marker-to-camera matrix is not a rotation. `scripts/rgbd_hand_eye.py`
calibrates `T_body_cam` from the data: ORB matches between frame pairs with
the registered depth give the camera's relative motion (RANSAC rigid fit),
the ground truth gives the markers', and AX = XB is solved (Park–Martin
rotation, least-squares translation), with the time offset searched on a
grid.

- Pooling `static` (2019-01-23) and `static_close_far` (2019-01-24), 221
  pairs: `T_body_cam` = `-0.00933,0.10053,-0.02389,-0.125559,0.882537,-0.450645,0.047777`
  (tx,ty,tz,qx,qy,qz,qw), time offset 0–10 ms, residual 0.56° / 1.6 cm per
  pair (median).
- Each sequence alone gives the same rotation (within 1°) but translations
  8 cm apart: walking with a handheld camera turns it mostly about the
  vertical, which leaves part of the translation weakly observed. Pooled
  with pairs 8 or 20 frames apart, the translation moves by under 1 cm.
- The accepted fixes on the dynamic sequences are off by a consistent 4–5
  cm (mean error vector), which is the level of this calibration: errors
  under about 5 cm cannot be told apart on Bonn, so fixes count as wrong
  from 15 cm here.

### Map and setup

- `static` has depth images for its first 337 s only (the archive holds
  10,000 of the 10,908 listed in `depth.txt`; it unzipped without error),
  so the map uses that
  stretch, plus `static_close_far`: `tum_rgbd_save_map --keep-world
  --match-radius-px 8 --track-keyframes 10 --keyframe-m 0.05 --keyframe-deg 5`
  with the published intrinsics and distortion, 1,987 keyframe images,
  108,963 landmarks.
- With the defaults (4 px, 5 keyframes) the map kept 23 landmarks per
  keyframe and localized only 52% of its own images; tracking over more
  keyframes with a wider radius brings that to 82% (1.7 cm median).
- Queries: `crowd`, `crowd2` (three people walking around), `person_tracking`
  (the camera follows a walking person), `moving_obstructing_box`,
  `removing_obstructing_box` (a person carries a box through the view or
  takes it away), with the TUM query settings.

### Single image

| Query | Localized | Fix error RMSE / median / max | Fixes > 15 cm | Inlier cells (median) |
| --- | --- | --- | ---: | ---: |
| crowd | 0/928 | — | — | — |
| crowd2 | 0/895 | — | — | — |
| person_tracking | 90/580 (15.5%) | 10.5 / 8.9 / 20.7 cm | 9 | 9 |
| moving_obstructing_box | 108/590 (18.3%) | 8.7 / 6.9 / 18.9 cm | 3 | 9 |
| removing_obstructing_box | 284/963 (29.5%) | 9.0 / 7.2 / 25.3 cm | 14 | 10 |

Most images match the map in many places (150–180 matches) but few
matches agree (median 4–12 inliers). The map's nearest views are 0.4–1 m
from the queries' and look at the white-walled room from other angles; the
`crowd` sequences stand where the mapping walk never stood. That is map
coverage, not the people.

### With an odometry (three seeds; fixes > 15 cm count as wrong)

| Query | Setting | Images localized | Frames with a map pose | Map pose RMSE | Wrong fixes used |
| --- | --- | --- | --- | --- | ---: |
| person_tracking | none | 22.9% | 569 of 580 | 9.5 (9.4–9.6) cm | 0 |
| person_tracking | `--init-min-inliers 35 --min-inlier-cells 6` | 9.9% | **54** | 7.8 cm | 0 |
| moving_obstructing_box | none | 56.6% | 587 of 590 | 5.1 (5.0–5.3) cm | 1 |
| moving_obstructing_box | `--init-min-inliers 35 --min-inlier-cells 6` | 18.3% | **0** | — | 0 |
| removing_obstructing_box | none | 45.0% | 959 of 963 | 9.6 (9.1–10.1) cm | 6 |
| removing_obstructing_box | `--init-min-inliers 35 --min-inlier-cells 6` | 21.4% | **223** | 5.1 (4.7–5.1) cm | 0 |

Where it starts, the TUM setting is as accurate or better; but on these
sequences few fixes have 35 inliers, so it starts late or never. An
absolute inlier count does not transfer between maps and cameras; the start
needs a rule relative to what the map gives (for example the inliers of
the fixes seen so far, or agreement over a stretch of motion).

## Starting the correction only from fixes that agree across motion (negative)

`OdomCorrectionConfig::init_min_travel_m` / `init_min_turn_deg`
(`--init-min-travel-cm`, `--init-min-turn-deg`; off by default): the fixes
that set the first offset are drawn from the last 10 s and must agree *and*
span that much odometry travel or turn. The hypothesis was that walking_rpy's
biased first fixes, all from one view, would stop agreeing once the view
changed. **It does not hold**, and the rule has a fatal side effect.

Map pose RMSE, median of three seeds (range); frames with a map pose.

| Setting | TUM sitting_static | TUM walking_static | TUM walking_xyz | TUM walking_rpy | Bonn person_tracking | Bonn moving_obstructing_box | Bonn removing_obstructing_box |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none | 1.5 cm, 701 | 2.2 cm, 737 | 2.0 cm, 855 | 10.0 cm, 901 | 9.5 cm, 569 | 5.1 cm, 587 | 9.6 cm, 959 |
| `--init-min-inliers 35 --min-inlier-cells 6` | 1.5 cm, 701 | 2.2 cm, 737 | 1.7 cm, 855 | 3.7 cm, 802 | 7.8 cm, 54 | none, 0 | 5.1 cm, 223 |
| 20 cm or 10° | 1.7 cm, 502 | **none, 0** | 2.5 cm, 823 | 9.8 cm, 885 | 8.3 (5.7–10.9) cm, 254 | 5.1 cm, 543 | 7.9 cm, 916 |
| 40 cm or 20° | **none, 0** | **none, 0** | 2.7 cm, 736 | 7.3 cm, 872 | 5.6 (4.8–8.5) cm, 250 | 7.4 cm, 506 | 9.5 cm, 825 |
| 20 cm or 10°, `--min-inlier-cells 6` | 1.7 cm, 502 | **none, 0** | 2.0 cm, 823 | 9.9 cm, 885 | 5.7 (4.9–6.4) cm, 254 | 5.1 cm, 543 | 7.9 cm, 916 |

- **walking_rpy is not fixed** (7.3–9.9 cm against 10.0): its camera turns
  quickly from the start, so the biased fixes span 10–20° and still agree.
  The bias is not tied to a single view.
- **A camera that does not move never gets a map pose** (walking_static,
  and sitting_static at 40 cm / 20°). For a robot that starts standing
  still this is disqualifying.
- On Bonn it trades frames with a map pose for accuracy, as the inlier
  threshold did, less sharply.

The switch stays in the code, off by default, with this result recorded;
it is not recommended. What starts walking_rpy right is the strength of the
first fixes (`--init-min-inliers`), which does not transfer to Bonn as an
absolute number. A threshold relative to the map's own fixes is the next
thing to try, not more agreement.

## Starting from the strongest fixes after a warm-up

`OdomCorrectionConfig::init_warmup_s` (`--init-warmup-s S`; off by
default): the correction waits S seconds, then seeds itself with the fix
that has the most inliers among the fixes of the last 10 s (the next
strongest if too few agree with it) and starts once `init_fixes` agree
with the seed. Relative to the fixes the map actually gives, not an
absolute count, and a still camera starts too. With it off, the outputs
are unchanged (checked on walking_xyz).

Map pose RMSE (max), median of three seeds; frames with a map pose. Bonn
counts fixes as wrong from 15 cm, and its ground truth carries about 5 cm
of calibration error.

| Setting | TUM sitting_static | TUM walking_static | TUM walking_xyz | TUM walking_halfsphere | TUM walking_rpy |
| --- | --- | --- | --- | --- | --- |
| none | 1.5 (2.8) cm, 701 | 2.2 (4.0) cm, 737 | 2.0 (5.9) cm, 855 | 3.1 (9.2) cm, 1062 | 10.0 (20.2) cm, 901 |
| `--init-min-inliers 35 --min-inlier-cells 6` | 1.5 (2.8) cm, 701 | 2.2 (4.1) cm, 737 | 1.7 (3.5) cm, 855 | 2.8 (8.0) cm, 1057 | 3.7 (8.0) cm, 802 |
| `--init-warmup-s 2` | 1.5 (2.3) cm, 642 | 1.9 (3.1) cm, 678 | 2.5 (11.0) cm, 796 | 2.9 (8.0) cm, 1003 | 3.8 (12.1) cm, 845 |
| `--init-warmup-s 3` | 1.4 (2.2) cm, 613 | 2.1 (3.3) cm, 648 | 2.0 (5.9) cm, 766 | 2.9 (7.7) cm, 973 | **2.9 (5.4) cm**, 812 |
| `--init-warmup-s 5` | 1.6 (2.4) cm, 553 | 2.0 (3.1) cm, 589 | 1.8 (5.9) cm, 706 | 2.8 (7.0) cm, 914 | 2.9 (5.4) cm, 687 |
| `--init-warmup-s 3 --min-inlier-cells 6` | 1.4 (2.2) cm, 613 | 2.1 (3.3) cm, 648 | 1.8 (3.8) cm, 766 | 2.8 (7.8) cm, 973 | 3.5 (6.3) cm, 812 |

| Setting | Bonn person_tracking | Bonn moving_obstructing_box | Bonn removing_obstructing_box |
| --- | --- | --- | --- |
| none | 9.5 (15.4) cm, 569 | 5.1 (9.1) cm, 587 | 9.6 (13.6) cm, 959 |
| `--init-min-inliers 35 --min-inlier-cells 6` | 7.8 (8.5) cm, 54 | none, 0 | 5.1 (5.7) cm, 223 |
| `--init-warmup-s 3` | **13.6** (17.1) cm, 273 | **11.8** (5.9–15.1) cm, 499 | 6.7 (10.6) cm, 871 |
| `--init-warmup-s 5` | 13.6 (17.1) cm, 273 | 7.6 (9.5) cm, 237 | 8.0 (10.6) cm, 806 |

- **On TUM it does what the inlier threshold did, without a number to
  tune:** walking_rpy 10.0 → 2.9 cm (worst 20 → 5.4 cm) with 3 s, the
  still-camera sequences start (3 s later), the others hold or improve.
- **On Bonn it does not carry over:** better on removing_obstructing_box,
  worse on the other two. There the fixes are few and weak (median 4–12
  inliers per image, most images not localized), and the strongest fix of
  the first seconds is not reliably right; Bonn's 5 cm ground-truth error
  also blurs the comparison.
- So no default changes. With a map that covers the place (TUM-like),
  `--init-warmup-s 3` is the start rule to use; with sparse, weak fixes
  (Bonn), none of the start rules measured here is reliably better than
  the default.

## OpenLORIS-Scene cafe: a real robot among people

The switches on a real wheeled robot's data, in a café with people about:
cafe1-1's map (stereo-inertial SLAM, `--smooth-features 1.5
--detector-quality 0.003`, as in
[openloris_map_localization.md](openloris_map_localization.md#two-more-scenes-cafe-and-home)),
cafe1-2 localized with the stereo-inertial VIO + map (`--vio
--localize-every 5`), with the demo's default matching settings (ratio test
on, 30 inliers), not the TUM ones. Two runs per setting gave identical
outputs. Fixes are scored with the local fit (the map around each, 5 m),
map poses with the map's fixed alignment, since many lie far from the
map's own path.

| Setting | Fixes (scored) | Fix error RMSE / median / max | Fixes within 5 cm | Map poses | Map pose RMSE / median / max (fixed) |
| --- | --- | --- | --- | --- | --- |
| none | 206 (166) | 7.7 / 5.9 / 18.3 cm | 43% | 2,698 | 18.1 / 15.5 / 33.9 cm |
| `--min-inlier-cells 6` | 195 (159) | 7.7 / 5.8 / 18.3 cm | 44% | 2,698 | 17.9 / 15.4 / 33.8 cm |
| `--init-warmup-s 3` | 263 (214) | 7.5 / 6.4 / 18.3 cm | 35% | 2,609 | 17.9 / 15.5 / 34.1 cm |
| both | 246 (204) | 7.5 / 6.4 / 18.3 cm | 36% | 2,609 | 17.6 / 15.2 / 33.8 cm |

- **Neutral here.** Neither switch changes the map pose by more than 0.5
  cm; the warm-up costs the first 3 s of map poses (91 frames). The
  café's people do not cause the failures the switches address: no fix is
  more than 18 cm off, and the start is not biased.
- **What limits the café is the map, not the people**: the map itself is
  17–19 cm from the ground truth (no loop closes; see the OpenLORIS page),
  and a fix comes every 10 s (median; 55 s at most), so the VIO carries
  the pose 2.9 m between fixes at the median.
- Per image 53–56 ms on 4 cores with either switch (the cell count is
  free; the warm-up only waits).

Data: `package/cafe1-1_2-package.tar` from the dataset's Hugging Face
mirror (revision `cbc03108723d08322b23d0338680bffa9404cce9`), SHA-256
`6f42810f87f21b3c720f517f0c514c6ba37ccf789c596f96e75df60226f43899`,
converted with `scripts/openloris_to_euroc.py`. CC BY-ND 4.0.

## RNE: the Dr Johnson interior with people walking through

[Robot Native Engine](https://github.com/rsasaki0109/RobotNativeEngine)'s
example 113 drives a diff-drive robot with a stereo camera (20 Hz, 0.35 m
up) and an IMU (60 Hz) round a loop in the photo-real Dr Johnson 3DGS
interior and exports EuRoC. With `RNE_WALKERS` (RNE branch
`claude/drjohnson-walkers`, commit `d9ac5cd`), it adds walkers as splat actors
that pace lines across the loop, sorted and rendered with the scene, so they
occlude it and are occluded correctly; their gait phases come from
`ros2/visloc-ros2/gs/walker_splat_plys.py`. Rendered on the CPU (Mesa
llvmpipe): about 10 minutes per 40 s episode.

- **Map:** an episode without people, through the stereo-inertial SLAM
  (`--save-map`): 220 keyframe images, 4,724 landmarks, 1.3 cm ATE.
- **Queries:** the same loop from another waypoint, with 0, 4 and 6
  walkers, and one with 4 walkers from the map's own start. VIO + map,
  `--localize-every 2` (10 Hz), the demo's default matching settings.
  Scored with the map's fixed alignment to the ground truth
  (`scripts/rne/rne_gt_to_euroc.py`, then `evaluate_map_localization.py
  --mode fixed`). The runs are deterministic.

| Query | Setting | Fixes, error RMSE / max | Map poses | Map pose RMSE / median / max |
| --- | --- | --- | --- | --- |
| no people | none | 392, 2.5 / **38.2** cm | 799 | 2.1 / 1.6 / 7.9 cm |
| no people | `--min-inlier-cells 6` | 389, 1.1 / 4.1 cm | 799 | 2.1 / 1.6 / 7.8 cm |
| no people | `--init-warmup-s 3` | 387, 3.0 / 54.3 cm | 739 | 2.1 / 1.6 / 8.7 cm |
| 4 walkers | none | 377, 1.1 / 7.5 cm | 799 | **4.7** / 1.7 / **20.4** cm |
| 4 walkers | `--min-inlier-cells 6` | 375, 1.1 / 7.5 cm | 799 | 4.7 / 1.7 / 20.4 cm |
| 4 walkers | `--init-warmup-s 3` | 383, 3.0 / 54.8 cm | 739 | **2.1** / 1.6 / **9.5** cm |
| 4 walkers | both | 380, 1.0 / 4.0 cm | 739 | 2.1 / 1.6 / 9.5 cm |
| 6 walkers | none | 380, 2.7 / **47.7** cm | 799 | 2.5 / 1.6 / 10.0 cm |
| 6 walkers | `--min-inlier-cells 6` | 378, 1.1 / 6.3 cm | 799 | 2.5 / 1.6 / 9.9 cm |
| 6 walkers | both | 381, 1.1 / 6.3 cm | 739 | 2.4 / 1.6 / 11.0 cm |
| 4 walkers, map's start | none | 379, 1.3 / 5.5 cm | 799 | 2.4 / 1.4 / 12.6 cm |
| 4 walkers, map's start | `--init-warmup-s 3` | 395, 1.5 / 5.5 cm | 739 | 2.3 / 1.3 / 12.9 cm |

- **The walkers cost little here.** They hide about 7% of the mapped image
  cells (93% matched, against 100% without them; TUM's walking people hid
  a third), and the map pose stays at 2.1–2.5 cm RMSE with 4 or 6 of them.
- **`--min-inlier-cells 6` removes the wrong fixes** (worst 38–48 cm to 4–6
  cm), with or without people, losing 2–3 fixes in 400. The correction's
  gate had already turned them away, so the map pose does not change.
- **`--init-warmup-s 3` fixes a bad start** on the 4-walker query (4.7 →
  2.1 cm, worst 20 → 9.5 cm). There the correction started from two good
  fixes at 0.07 s, while the just-started VIO was still settling; it then
  turned away good fixes (0.7 cm off) and the map pose was 8–20 cm off from
  0.4 to 4.5 s. Starting 3 s in avoids it. The warm-up's own column of fix
  errors (up to 55 cm) is the fixes it waits through, none of them used.
- Both switches cost nothing per image (52–56 ms either way).

**Next, to make it harder:** walkers that stop or turn in front of the
robot, and more of them, so that they hide a large share of the view as on
TUM; masks from the actors (ids or depth) for the share of inliers on them.

## RNE: people walking just ahead of the robot (the hard case)

RNE's `RNE_WALKER_MODE=ahead` (branch `claude/drjohnson-walkers`, commit
`3f57f7f`) keeps each walker 0.8–2.0 m in front of the robot, crossing
its view from side to side as it drives: people walking just ahead of a
robot. Two queries from waypoint 2, with 2 and 4 such walkers (`a2`, `a4`),
besides the earlier ones (`q0`: nobody, `q4`/`q6`: walkers pacing lines
across the route). With 4 of them, 69% of the mapped cells are matched (93%
with walkers across the route, 100% with nobody).

Map pose RMSE / median / max (fixed alignment), and the VIO's own ATE:

| Setting | q0 | q4 | q6 | a2 | a4 |
| --- | --- | --- | --- | --- | --- |
| none | 2.1 / 1.6 / 7.9 cm | 4.7 / 1.7 / 20.4 | 2.5 / 1.6 / 10.0 | **60.8** / 2.4 / 288 | **70.2** / 6.8 / 373 |
| `--min-inlier-cells 6` | 2.1 / 1.6 / 7.8 | 4.7 / 1.7 / 20.4 | 2.5 / 1.6 / 9.9 | 61.2 / 2.4 / 288 | 71.4 / 6.7 / 373 |
| `--init-warmup-s 3` | 2.1 / 1.6 / 8.7 | 2.1 / 1.6 / 9.5 | 2.4 / 1.6 / 11.0 | 22.8 / 2.3 / 207 | 12.2 / 6.4 / 71 |
| `--vio-map-prior` | 1.5 / 1.2 / 5.2 | 1.4 / 1.0 / 10.8 | 1.3 / 1.1 / 4.9 | 58.9 / 5.2 / 296 | 62.5 / 4.2 / 326 |
| **`--vio-map-prior --init-warmup-s 3`** | **1.2 / 1.1 / 3.7** | **1.2 / 1.0 / 8.8** | **1.2 / 1.0 / 5.4** | **20.4** / 2.8 / 207 | **7.1** / 2.8 / 31 |
| the same with `--min-inlier-cells 6` | 1.2 / 1.1 / 3.7 | 1.2 / 1.0 / 8.8 | 1.2 / 1.0 / 5.4 | 20.8 / 2.8 / 207 | 8.5 / 2.8 / 41 |
| VIO ATE, no setting | 3.6 cm | 4.6 | 3.4 | **68.2** | **46.6** |

- **The localization holds; the VIO does not.** With walkers ahead, the
  fixes stay accurate (worst 4.5 cm on `a4`), but the stereo-inertial VIO
  is dragged off: ATE 47–68 cm, up to 2.7 m, against 3–5 cm otherwise.
  People who keep pace with the robot look static to its camera and take a
  large share of the tracked points, so the VIO reads its own motion
  wrongly: failure F4 of the plan, not F1–F3.
- **The correction cannot follow a runaway VIO.** It is a yaw and a
  translation averaged over 5 s of fixes; when the VIO moves metres between
  fixes, its gate rejects even fixes 1 cm off and it resets over and over
  (`a2`, 3–5 s: map pose up to 2 m off with every fix within 2 cm).
- **`--vio-map-prior`, which puts each accepted fix into the VIO's window,
  together with the 3 s warm-up**, is the best setting on every query:
  1.2 cm on the three earlier ones (1.2–4.7 cm without), 7.1 cm on `a4`
  (70.2 without), 20.4 cm on `a2` (60.8). Neither alone does it: without
  the warm-up the map prior is fed from a correction started on the
  unsettled VIO; without the map prior the correction still chases the
  VIO. The cell gate adds nothing here.
- **What is left is the start of `a2`:** 2–5 s, before the map prior has
  pulled the VIO in, at up to 2 m.

### The VIO's moving-object filter with the walkers' true boxes (negative)

`basalt_euroc_localize_demo --vio --object-boxes FILE` (new) passes
camera-0 boxes to the VIO's moving-object filter
(`visloc_basalt::dynamic_objects`, Phase 2 of the plan).
`scripts/rne/rne_walker_boxes.py` writes the walkers' true boxes (each a
0.3 m × 1.8 m cylinder projected into cam0, scene occlusion ignored): the
filter's best case, before any detector.

| Query | Setting | Boxes judged moving / undecided / all | Map pose RMSE / max | VIO ATE |
| --- | --- | --- | --- | --- |
| a2 | none | — | 60.8 / 288 cm | 68.2 cm |
| a2 | boxes | 180 / 609 / 1,600 | 67.5 / 288 cm | 73.4 cm |
| a2 | `--vio-map-prior --init-warmup-s 3` | — | 20.4 / 207 cm | 52.2 cm |
| a2 | the same with boxes | 215 / 615 / 1,600 | 21.1 / 227 cm | 82.0 cm |
| a4 | none | — | 70.2 / 373 cm | 46.6 cm |
| a4 | boxes | 656 / 2,012 / 3,200 | **diverges** (hundreds of m) | diverges |
| a4 | `--vio-map-prior --init-warmup-s 3` with boxes | 588 / 2,009 / 3,200 | **diverges** | diverges |
| q4 | `--vio-map-prior --init-warmup-s 3` with boxes | 33 / 210 / 583 | 1.2 / 8.8 cm (unchanged) | 2.2 cm |

**It makes things worse.** The filter decides "moving" by comparing the
points in a box with the points outside every box. With walkers just ahead,
the boxes cover most of the image: too few background points remain for the
comparison (most boxes undecided), and where boxes are judged moving,
dropping their tracks leaves the VIO too few points, and with 4 walkers it
diverges. The filter was built for movers that take a small share of the
view (it was neutral on LaMAria for that reason); it is no answer when
people fill the view. `--object-boxes` stays, off by default.

What a robot has that these runs do not is an odometry that people cannot
fool: its wheels. Fusing the wheel odometry with the VIO and the fixes
(`--fusion --odometry`, `MapFusion`) is the next thing to measure here; RNE
knows the wheels' motion but example 113 does not export it yet.

## RNE: wheel odometry, which the walkers cannot fool

RNE's example 113 now also exports the base's wheel odometry
(`wheel_odom.tum`, branch `claude/drjohnson-walkers` commit `20b84e0`): the
true planar motion per step with a 2 % distance and 3 % turn error plus
noise, as the visloc-rs simulator's wheels. For the episodes rendered
before that, `scripts/rne/rne_wheel_odom_from_gt.py` computes the same from
their `gt.tum`: an `a2` episode rendered again with RNE `main` (`71bfc94`)
gives a byte-identical `gt.tum`, and its exported `wheel_odom.tum` is
byte-identical to the script's. The body is the IMU turned −90° about x
(`--imu-from-body 0,0,0,-0.7071068,0,0,0.7071068`).

Map pose RMSE (max), with the map fixes at 10 Hz:

| Odometry | q0 (nobody) | q4 | q6 | a2 (2 ahead) | a4 (4 ahead) |
| --- | --- | --- | --- | --- | --- |
| VIO (none of the switches) | 2.1 (7.9) cm | 4.7 (20.4) | 2.5 (10.0) | 60.8 (288) | 70.2 (373) |
| VIO, `--vio-map-prior --init-warmup-s 3` | 1.2 (3.7) | 1.2 (8.8) | 1.2 (5.4) | 20.4 (207) | 7.1 (31) |
| **wheels** (`--odometry`) | 2.4 (3.7) | 2.4 (3.7) | 2.4 (4.8) | **2.5 (4.2)** | **2.6 (4.1)** |
| VIO + wheels (`--vio --fusion --odometry`) | 1.5 (5.0) | 2.8 (14.3) | 2.0 (8.4) | 11.5 (90) | 11.8 (105) |
| VIO + wheels, `--vio-map-prior --init-warmup-s 3` | **1.1 (1.9)** | **1.0 (3.1)** | **1.1 (2.2)** | 5.2 (60) | 3.7 (24) |

- **The wheels + map hold everywhere**: 2.4–2.6 cm and never more than
  4.8 cm, with or without people in front. The walkers cannot move the
  wheels, and the fixes stay accurate.
- **Where the VIO is sound, adding it is better** (1.0–1.1 cm with the map
  prior and the warm-up, against 2.4 cm on the wheels alone).
- **Where it is not, it drags the fusion off** (a2/a4: 3.7–11.8 cm, up to
  1 m): `MapFusion` weighs the VIO by its fixed noise model, and nothing
  tells it that the VIO has run away while the wheels and the fixes
  agree.
- For a wheeled robot among people, then: **wheel odometry + map is the
  robust choice; VIO + wheels + map prior + warm-up the accurate one where
  the camera is not crowded.** The source check below tells the two apart
  online and gets both.

## Leaving a runaway odometry out of the fusion (source check)

`MapFusionConfig::source_check_window_s` (`--fusion-source-check-s S`; off
by default): at every fix, each odometry's motion since the oldest fix of
the last S seconds is compared with the motion between the two fixes. A
source that disagrees (more than 5 cm + 10 % of the distance, or 3°) has
its edges over that stretch left out of the graph, stays out of the nodes
added until a check finds it agreeing again, and is not used for the
current pose; the sources that agree carry it. If every source disagrees,
none is left out (the fixes are more likely wrong). It acts one fix
interval late: until the next fix nothing tells the sources apart.

**RNE** (map pose RMSE (max); `--vio --fusion --odometry wheel_odom.tum`,
fixes at 10 Hz, `--fusion-source-check-s 1`):

| Setting | q0 | q4 | q6 | a2 | a4 |
| --- | --- | --- | --- | --- | --- |
| wheels + map | 2.4 (3.7) cm | 2.4 (3.7) | 2.4 (4.8) | 2.5 (4.2) | 2.6 (4.1) |
| VIO + wheels, `--vio-map-prior --init-warmup-s 3` | 1.1 (1.9) | 1.0 (3.1) | 1.1 (2.2) | 5.2 (60) | 3.7 (24) |
| **the same with the source check** | **1.1 (1.9)** | **1.0 (3.1)** | **1.1 (2.2)** | **2.4 (37)** | **2.8 (22)** |
| VIO edges left out (of ~2,700) | 0 | 0 | 0 | 5 | 129 |

With the check, one setting is the best or level with the best on every
query: 1.0–1.1 cm where the camera is clear (the wheels alone: 2.4), and
2.4–2.8 cm with people just ahead of the robot (the wheels alone: 2.5–2.6).
The worst poses left (22–37 cm) are a few frames after the start (a2: 6
poses over 8 cm, all within 0.3 s; a4: 19).

**OpenLORIS cafe** (real robot, people about; VIO + wheels + map, fixed
alignment; the map's own 17–19 cm error dominates):

| Setting | Map pose RMSE (max) | Edges left out (VIO, wheels) |
| --- | --- | --- |
| VIO + map (above) | 18.1 (33.9) cm | — |
| VIO + wheels | 20.0 (35.5) | — |
| VIO + wheels, source check | **17.6** (34.3) | 6, 213 |
| VIO + wheels, `--vio-map-prior --init-warmup-s 3` | 21.0 (37.6) | — |
| the same with the source check | 20.7 (36.8) | 0, 6 |

No harm on real data. Here it is mostly the **wheels** that it leaves out:
the café run turns 915° in 90 s, and the wheels slip in turns (see the
OpenLORIS page). The check leaves out whichever source the fixes
contradict.

## On ROS 2

`visloc_map_localize_node` takes the two measured switches as parameters,
both off by default (behaviour unchanged):

- `min_inlier_cells` (e.g. 6): turn down a localization whose inliers
  occupy fewer cells of a 4 × 4 image grid.
- `init_warmup_s` (e.g. 3): before the first map pose, wait that long and
  start from the strongest fixes (most inliers) that agree. The node passes
  each fix's inlier count to `OdomCorrector::add_scored_fix`.

```bash
visloc_map_localize_node --map runs/map -p min_inlier_cells:=6 -p init_warmup_s:=3
```

They were measured offline on TUM and Bonn only (above): use them where
the map covers the robot's surroundings, and check them on the robot before
relying on them.

**Fusion and the source check** (`fusion:=true`, off by default): the node
subscribes `odom2` (e.g. the wheels; `odom` stays the VIO) and fuses both
with the fixes as the demo's `--fusion`. One difference: once the fusion
has a pose, it takes every full fix within 15 cm / 3 deg of **its own**
prediction, whatever the correction of `odom` made of it. The demo passes
only the fixes that correction accepted, which fails when `odom` runs away:
the correction then turns the good fixes away (a unit test: VIO running 3x
too fast after 6 s, wheels fine, 1.04 m off with the demo's rule, under
5 cm with the node's). In RNE, where the source check catches the VIO
within a fix interval, the node's rule costs a little offline:

| `--fusion-source-check-s 1`, VIO + wheels | q0 | q4 | q6 | a2 | a4 |
| --- | --- | --- | --- | --- | --- |
| + map prior + warm-up, demo's rule (above) | 1.1 (1.9) | 1.0 (3.1) | 1.1 (2.2) | 2.4 (37) | 2.8 (22) |
| the same, node's rule | 1.1 (1.9) | 1.0 (3.1) | 1.1 (2.2) | 3.2 (37) | 3.4 (23) |
| no map prior or warm-up, demo's rule | 1.4 (4.3) | 2.7 (14) | 1.7 (6.5) | 11.2 (90) | 11.0 (105) |
| the same, node's rule | 1.5 (5.3) | 2.8 (14) | 1.7 (6.4) | 11.1 (90) | 12.3 (105) |

The demo keeps its rule (the numbers above stay as they are).

**Through the nodes over DDS** (`euroc_dds_replay --rate 0.2 --odometry
wheel_odom.tum` into `visloc_vio_node` and `visloc_map_localize_node
localize_every:=2`, one 4-core machine; `map_pose` scored as above; each
run once):

| Setting | q0 | a4 |
| --- | --- | --- |
| default (VIO only) | 2.2 (7.0) cm | 71.6 (353) |
| `fusion:=true fusion_source_check_s:=1` | 1.8 (6.4) | 11.2 (92) |
| ... + `init_warmup_s:=3`, VIO `map_prior:=true` | **1.1 (2.4)** | **3.6 (31)** |

```bash
visloc_map_localize_node --map runs/map -p fusion:=true -r odom2:=wheel/odom \
  -p odom2_body_offset:=0,0,0,-0.7071068,0,0,0.7071068 \
  -p fusion_source_check_s:=1 -p init_warmup_s:=3 -p fusion_seed_s:=3
# the same, as a profile:
visloc_map_localize_node --map runs/map -p profile:=dynamic_indoor -p fusion:=true \
  -r odom2:=wheel/odom -p odom2_body_offset:=0,0,0,-0.7071068,0,0,0.7071068
```

The nodes track the offline runs (default a4: 70.2 cm offline; last row:
3.4 / 1.1 offline with the node's rule).

## Starting the fusion from the warm-up's fixes (`--fusion-seed-s`)

The worst poses left above (a2: 37 cm, a4: 22 cm) come in the first two
seconds of the map pose. The wheels alone have none there (a2, a4: 1.7 /
1.4 cm at most in the first second, `--init-warmup-s 3`): it is the VIO,
not yet right after people blocked the start, that the fusion follows. The
source check cannot tell yet: the fusion starts from the one fix the
correction starts from, and the check needs a second of fixes.

`--fusion-seed-s S` (demo) / `fusion_seed_s` (node), off by default: when
the correction initializes or resets, the fusion starts from the full fixes
of the last S seconds that agree with that fix under one odometry's motion
(10 cm + 10 % of the distance, 3 deg;
`visloc_localization::fixes_agree_under_a_source`), oldest first. The
source check then has their history at once.

RNE, offline (map pose RMSE (max); first second of the map pose, max):

| `--vio-map-prior --init-warmup-s 3 --fusion-source-check-s 1` | q0 | q4 | q6 | a2 | a4 |
| --- | --- | --- | --- | --- | --- |
| as above | 1.1 (1.9) | 1.0 (3.1) | 1.1 (2.2) | 2.4 (37); 37 | 2.8 (22); 3.6 |
| `--fusion-seed-s 3` | 1.1 (1.8) | 1.1 (3.1) | 1.1 (2.3) | **1.9 (4.5); 1.3** | **2.2 (14); 1.4** |

The start-up errors are gone; a4's worst pose left (14 cm) is mid-run.
Through the nodes over DDS (one core, real time, one run each), a4 goes
from 2.0 (12) to **1.9 (10)** cm, its first second from 9.9 to 1.2 cm at
most; a2 (1.2 (4.1)) and q0 (1.1 (2.0)) are unchanged. On OpenLORIS cafe
it does no harm: 17.6 -> 17.7 cm (`--fusion-seed-s 1`, source check only)
and 20.7 -> 20.4 cm (with the map prior and warm-up, `--fusion-seed-s 3`).
A unit test (VIO off from the start, 3 s warm-up): 40 cm -> 0.

## A real person detector instead of the true boxes (YOLOX)

The boxes above were RNE's true walker boxes. With a detector
(`yolox_track_demo --boxes-csv`, the official YOLOX ONNX models of
`docs/object_tracking.md`, ONNX Runtime 1.32 on the CPU) on cam0:

| Model | Recall of the true boxes (a2, a4) | False detections | Time per frame, one Xeon core |
| --- | --- | --- | --- |
| `yolox_nano` (416) | 79 %, 81 % | 0 | 12 ms |
| `yolox_s` (640) | 84 %, 88 % | 0 | 64 ms |

(`scripts/rne/rne_box_recall.py`: true boxes of at least 2,000 px, found
at IoU >= 0.3. The true boxes ignore walls, so a walker hidden behind one
counts as missed: the recall is a lower bound. The time includes reading
the PNG and the tracker.)

The boxes into the VIO's moving-object filter, on top of the best setting
(`--vio-map-prior --init-warmup-s 3 --fusion-source-check-s 1
--fusion-seed-s 3`; map pose RMSE (max), VIO ATE):

| Boxes | a2 | a4 |
| --- | --- | --- |
| none | 1.9 (4.5) cm, VIO 51 cm | 2.2 (14) cm, VIO 36 cm |
| true | 1.7 (4.5), VIO 81 | **4.0** (14), VIO **242** |
| `yolox_nano` | 1.9 (5.0), VIO 51 | 2.0 (14), VIO 36 |

**Not worth its cost here.** The fusion already leaves the dragged VIO out,
so the filter has little left to fix: the detector's boxes change the map
pose by 0.2 cm at most, and the true boxes (more of them, people hidden
behind walls included) still break the VIO on a4, as above. A detector at
the camera rate would cost about a quarter of a Xeon core (`yolox_nano`)
for nothing measurable; on a Jetson its GPU could run it, but the budget is
better left to the VIO. The detector stays out of the recommended setting.

## The recommended setting on real data: OpenLORIS office

RNE tuned the setting; OpenLORIS-Scene office (a real wheeled robot, a
T265, few people) checks it on real data. The maps were built from
office1-1 and office1-2 (`basalt_euroc_online_slam_demo --smooth-features
1.5 --detector-quality 0.003`, SLAM ATE 2.8 / 1.7 cm). office1-6 and
office1-7 were localized against them, with fixes every 5th frame. Map
pose RMSE (max), fixed alignment:

| Setting | office1-6 → 1-1 | office1-7 → 1-2 |
| --- | --- | --- |
| VIO + map (`--vio`) | **3.13 (4.3)** cm | 2.59 (4.6) |
| wheels + map (`--odometry`) | 5.31 (7.9) | 5.95 (14.5) |
| VIO + wheels (`--fusion`) | 4.18 (5.2) | 1.84 (3.5) |
| ... + source check | 4.18 (5.2) | 1.84 (3.5) |
| recommended (+ map prior, warm-up, seed 3) | 4.23 (5.2) | **1.77 (3.4)** |

- **The parts for people do nothing here, and cost nothing.** The source
  check left no edge out on either run, and seeding and the warm-up moved
  the RMSE by 0.07 cm at most. With nobody dragging the VIO there is nothing
  for them to catch.
- **Fusing the wheels is what changes the result, in both directions.**
  It helps office1-7 (2.59 to 1.84 cm) and costs office1-6 1 cm (3.13 to
  4.18). These wheels alone are 5–6 cm off, twice the VIO. The fusion
  weighs them by the `wheel` noise model, which fits RNE's simulated wheels
  better than these.
- With people about (cafe, above) all settings stay within 17.6–21 cm, the
  map's own error. So the gains measured in RNE (people right in front of
  the robot) are not yet shown on real data. The crowded market (below)
  does not show them either, for want of a good map.

## OpenLORIS market: a crowded supermarket (map-limited)

market1-1 and market1-2 were fetched alone out of the 41.5 GB archive (HTTP
ranges) and converted with `scripts/openloris_to_euroc.py`. Its Double
Sphere fit now keeps only the Kannala-Brandt rays that invert cleanly and
holds alpha below 1: market's right lens had fitted to alpha 2.0 at 159 px
RMS, and now fits at 0.149 px. The mapper drops a corner that the fitted
model cannot unproject (one at the edge of market's right image failed the
whole map before).

The map is market1-1 (153 m around the aisles, same mapping flags as
office): SLAM ATE 222 cm, worse than its own VIO (164 cm). Both overestimate
the scale by 5–8 % (Sim3 scale 0.92–0.95; office and cafe: 0.98). That error
is not the ground truth's: the wheels measure a shorter path than it, the
VIO a longer one. The cause is not found yet. market1-2 (218 m, crowded) was
localized against it with fixes every 5th frame. The camera mount differs
from office: `--imu-from-body
-0.061520,-0.326334,-1.055358,-0.410897,-0.391417,-0.563650,0.600212`.

| Setting | Map pose RMSE, fixed alignment | Sim3-aligned alone | Fixes used / attempts |
| --- | --- | --- | --- |
| VIO + map (`--vio`) | 311 cm | 88 cm | 386 / 2255 |
| wheels + map (`--odometry`) | 276 | 240 | 272 / 2254 (31 resets) |
| VIO + wheels + source check | 244 | 93 | 386 / 2255 |
| recommended (+ map prior, warm-up, seed 3) | **243** | **86** | 375 / 2325 |
| (VIO alone, no map) | — | 72 | — |

- **The map's error decides the result.** Every setting is metres off,
  about the map's own 2.2 m and its scale error. Aligned with a Sim3 on
  its own, the localized path is no better than the VIO alone (86–93 cm
  against 72). This run cannot show what the parts for people do.
- **Nothing broke among the crowd.** With the VIO, 7–8 of about 400 fixes
  were rejected and the correction reset 3 times (recommended: 2 and 1).
  Wheels alone reset 31 times and are the worst by far.
- **Wheel fusion helps here, as on office1-7:** 311 to 244 cm. The
  recommended setting adds nothing to that (243).

### The market VIO's scale: the shipped calibration

The scale error is the VIO's, and it comes from the stereo geometry:

- **The ground truth is right.** Over 3 s windows, wheels / ground truth
  is 0.995, 0.974 and 0.983 on office1-1, cafe1-1 and market1-1. The VIO /
  ground truth is 1.021, 1.015 and **1.064**.
- **The stereo geometry sets it.** On the first 2500 frames of market1-1,
  the baseline × 0.94 takes the VIO from 1.067 to 1.003 of the ground
  truth's scale. Its shape stays the same: Sim3 ATE 0.67 m either way. The
  monocular VIO, which would take its scale from the IMU alone, diverges
  here (2.0x).
- **It is the session's calibration, not one error for the camera.**
  Turning the right camera by -0.2 deg about its y axis fixes market as
  well (0.994), but overshoots office (0.956) and cafe (0.939), which need
  about -0.05 deg. The dataset ships a calibration per scene, and market's
  differs slightly from office's.

So market is corrected as office was ([OpenLORIS map
localization](openloris_map_localization.md#correcting-the-scale)), from
the wheels and without the ground truth. `scripts/calibrate_wheel_offset.py`
gives a VIO scale of 1.0887 against the wheels for the market1-1 SLAM. The
baseline × 0.9185 (`scripts/scale_stereo_baseline.py`) goes to both
sessions, and the map is rebuilt:

| Setting | Shipped calibration | Baseline × 0.9185 |
| --- | --- | --- |
| map: SLAM ATE (its VIO) | 222 (164) cm | 112 (114) cm |
| VIO + map | 311 | 174 |
| wheels + map | 276 | 247 |
| VIO + wheels + source check | 244 | **152** |
| recommended | 243 | **153** |

The map's error halves, and every setting with it. 1.1 m is left over
153 m (0.7 %). The 8 loop merges no longer improve on the VIO, so the
map's error still decides the localization, about a metre at every
setting. Showing what the parts for people do in this crowd needs a
better map, which is a mapping problem, not a localization one.

### Why the market map keeps its last metre: no loop to close

market1-1 is one large loop, 58 x 29 m. It ends 3 m from where it started,
facing the same way (168 deg against 166 deg). It passes near its own path
once more, at 142 s, where it was at 122 s. The SLAM's accepted loops are at
about 41, 67 and 136 s. None of them closes the end onto the start, so the
map's error is the VIO's drift: Sim3 ATE about 1 m, mostly heading rather
than scale.

- **Loop-pose factors help a little:** with `--loop-closure-factors` (off
  by default) the map is 108 cm instead of 112 cm. With `--match-top-k 15`
  too, the mapper accepts 104 loops instead of 17, but none near the end,
  and the map is 115 cm.
- **The end does not see the start.** A map of the first 40 s alone takes
  every fix from those 40 s (309 inliers median). From the last 35 s it
  takes none (at most 5 inliers), although the robot is within 3 m of
  where it started. The views do not overlap, so no loop detector can
  close this loop.
- **Wheel velocity in the VIO does not help here:** 133 cm against 114 cm
  for the VIO alone (shipped calibration: 123 cm). The heading drift is
  the wheels' too.

**The ground truth's clock is off, by a different amount per session.**
Over 20 s windows, the VIO fits the ground truth best when the ground truth
is moved by -1.06 s on market1-1 and -0.34 s on market1-2 (window SE3
residual 17 / 14 cm, against 32 / 17 cm unshifted). On office1-1 the best
shift is +0.1 s (2.2 cm either way) and on cafe1-1 -0.2 s. At market's
0.85 m/s, a second is nearly a metre. With each session's ground truth
moved by its own offset (scored on the shifted copies, the data unchanged):

| | Ground truth as shipped | Shifted per session |
| --- | --- | --- |
| market1-1 map: SLAM ATE | 112 cm | **59.6 cm** |
| VIO + map, fixed / local (median) | 174 / 96 cm | 131 / 42 cm |
| wheels + map | 247 / 98 cm | 247 / 47 cm |
| VIO + wheels + source check | 152 / 94 cm | 102 / 43 cm |
| recommended | 153 / 98 cm | 102 / 45 cm |

("Local" fits the map to the ground truth within 5 m of each pose, so the
map's own drift drops out; median given.)

The offsets halve the map's error again, but about 40 cm remains, even
around each pose. The market VIO itself drifts 14–17 cm over 20 s windows,
where office's drifts 2.2 cm. So these market sessions still do not
resolve centimetres. The settings rank as before: fusing the wheels helps,
the wheels alone are worst, and the parts for people neither help nor hurt
here.

So this map cannot be brought under about a metre from this session alone.
That would take a map that sees the same places twice, for example built
from more than one market session, or a session that closes its loop
facing the same views. The crowd's effect on localization on real data
stays unmeasured at the centimetre level.

## A map built with people walking about (F3)

RNE example 113 rendered the mapping run again with six walkers wandering
the scene (`RNE_WALKERS`, `RNE_WALKER_COUNT=6`, the same path as the clean
map), and `basalt_euroc_online_slam_demo --save-map` built a map from it:
5,362 landmarks over 296 keyframes (the clean map: 4,724 over 220), SLAM
ATE 1.8 cm (clean: 1.3). The queries were localized against each map
(map pose RMSE (max); fixes: RMSE (max)):

| Query | Setting | Clean map | Map with walkers |
| --- | --- | --- | --- |
| q0 | default (`--vio`) | 2.1 (7.9) cm; fixes 2.5 (38) | 2.1 (6.9); fixes 1.3 (6.5) |
| q4 | default | 4.7 (20) | 3.2 (21) |
| a4 | default | 70.2 (373) | 80.4 (373) |
| q0 | best (fusion, source check, warm-up, map prior, seed 3) | 1.1 (1.8) | 1.0 (4.0) |
| q4 | best | 1.1 (3.1) | 1.1 (4.8) |
| a4 | best | 2.2 (14) | 2.5 (13) |

**No harm from people who keep walking.** Their points do not hold still
across the keyframes, so they are not triangulated into the map: counting
the landmarks within 0.45 m of a walker at an image that observes them
finds 9.9 % in the map with walkers, but 15 % in the clean map against the
same walker positions. The count catches background points near a
walker's path, not points on walkers. The worst fixes (38–55 cm, against
either map) are turned away by the correction or the fusion.

**People standing still while the map is built**, gone at localization
(a queue, a person at a desk): RNE example 113's `RNE_WALKER_MODE=still`
has the six walkers stand at the start of their lines all episode. That map
has 5,065 landmarks over 246 keyframes (SLAM ATE 1.3 cm), and 747 within
0.45 m of a standing person at an observing image, against 599 in the clean
map for the same positions: about 150 landmarks (3 %) on the people.

| Query | Setting | Clean map | Map with people standing |
| --- | --- | --- | --- |
| q0 | default | 2.1 (7.9) cm; fixes 2.5 (38) | 2.1 (7.9); fixes 1.2 (5.2) |
| q4 | default | 4.7 (20) | 4.6 (20) |
| a4 | default | 70.2 (373) | 70.1 (373) |
| q0 | best | 1.1 (1.8) | 1.1 (2.0) |
| q4 | best | 1.1 (3.1) | 1.2 (3.2) |
| a4 | best | 2.2 (14) | 2.1 (14) |

**No harm either.** The people's 3 % of the landmarks, now matched to empty
space, are outvoted in the RANSAC by the background around them. Six
people standing at the side of a room is the case measured; a map made
mostly of people (a crowded hall) is not.

## Outdoors: RNE street scene with people just ahead

RNE example 113 now renders other splat scenes (`RNE_SPLAT_MANIFEST`,
`RNE_WAYPOINTS`, `RNE_MAX_STEPS`). RNE's `tools/prepare_voxel51_truck_3dgs.py`
turns the Voxel51 Tanks and Temples truck into a street scene: a parking lot
before a café and buildings, trees, far facades. The ground plane is fitted
by RANSAC and put at y = 0. The metric scale is assumed from the truck
(about 6.6 m long); nothing in the capture measures it. The route is a
10.8 x 4.2 m loop around the truck, with the camera 0.35 m up.

The map run (90 s, no people) gave a map with SLAM ATE 2.2 cm (its VIO
alone: 5.6 cm). Two 80 s queries were run. Both start at the far corner
and drive about 20 s off the map's path before joining it. In one, four
walkers keep 0.8–2.2 m ahead of the robot all the way (`RNE_WALKER_MODE=ahead`);
the other has none. Fixes were taken every 2nd frame. Map pose RMSE (max)
after 27.5 s, when every setting has joined the path:

| Setting | No people | People ahead |
| --- | --- | --- |
| VIO + map (`--vio`) | 4.0 (35) cm | 1965 m: the VIO runs off |
| wheels + map (`--odometry`) | **2.1 (4.3)** | 3.1 (12) |
| VIO + wheels + source check | 2.4 (28.5) | 15.5 m (46 m) |
| recommended (+ map prior, warm-up, seed 3) | 1.7 (5.9) | 13.8 m (42 m) |
| ... + `--vio-recover 3` | 1.7 (5.9) | 36.6 cm (276) |
| ... + `--vio-wheel-velocity` | 1.8 (3.7) | **2.5 (7.5)** |
| VIO + map + `--vio-recover 3` | 8.6 (74) | 5.9 m (38 m) |

- **The walkers break the VIO outdoors.** With nobody about, it holds
  (4.0 cm). With people ahead, its visual tracking fails about 27 s in and
  it accelerates away on the IMU alone. From then on every fix disagrees
  with it, so all of them are rejected (402 of 402). Neither the source
  check nor seeding can help, because the fusion's own odometry is the one
  running off. Indoors (Dr Johnson, a4) the same walkers cost the VIO
  70 cm. Here, the near ground is blurred and most texture is far away,
  so they leave it far less to track.
- **Wheel speed in the VIO prevents the runaway (2.5 cm, max 7.5).** Only
  2 fixes were rejected. `--vio-recover` restarts the VIO after the fact,
  so it is off by metres until it does (median 2.3 cm, max 2.8 m).
- **For an outdoor robot with wheels, the recommended setting should
  include `--vio-wheel-velocity`.** It costs nothing without people
  (1.7 to 1.8 cm). On OpenLORIS office it also helped (1.88 to 1.30 cm
  through ROS 2).
- **A weakness of the warm-up start:** without people, the recommended
  setting starts 8 s earlier, from a weak fix off the map's path, and is
  56 cm (max 90) off until the strong fixes take over. The other settings
  wait for the path. Every setting was run once.
- The ~27 s without a map pose at the start comes from the route (the
  query starts off the map's path), not from the people: it is there
  without them too.

### Through the ROS 2 nodes: three fusion faults

Replayed over DDS in real time (`euroc_dds_replay` at 1.0x, the nodes on
three cores), with `profile:=dynamic_indoor`, `fusion:=true` and the VIO's
`map_prior:=true`. The people run then showed three faults the offline runs
had hidden (the offline demo's fusion then only took the fixes its correction
used; it now works as the node, below). Map pose RMSE (max), split at 35 s:

| Run | Before 35 s | From 35 s on |
| --- | --- | --- |
| people, as merged | 30.5 m (67 m) | 1756 m (4314 m) |
| people, fixed | 20.6 m (52 m) | **2.2 (4.4) cm** |
| people, fixed, + VIO `wheel_velocity:=true` | 37.4 (105) cm | 2.4 (7.5) |
| no people, fixed | 28.7 (81) cm | 1.8 (3.6) |
| no people, fixed, + `wheel_velocity` | 29.0 (87) cm | 1.8 (3.6) |

- **The fusion never started.** The correction started from weak fixes,
  which do not start the fusion. Then it rejected every full fix against
  the runaway VIO, so no fix ever started the fusion either. Now, once the
  correction is set, fixes that the fusion lacks or rejects go to its
  restart: three in a row that move as one odometry (here the wheels) did.
- **A gap in the fixes handed the prediction back to the VIO.** After more
  than the check window without fixes (people in front of the camera), the
  first fix found no earlier one to check the VIO against. The VIO then
  counted as sound again, and the prediction followed it, 37 m off within
  a second. Now a source that cannot be checked keeps its verdict.
- **So did one fix that every source disagreed with.** A wrong fix that the
  wheels contradict too says nothing about the sources. It used to clear
  the VIO's verdict as well (46 m spikes); now the verdicts stand.
- **The start remains.** For the first seconds the fusion has a single
  fix and cannot tell a runaway VIO from the wheels, so it is metres off
  until the source check has a second fix to compare. With `wheel_velocity`
  the VIO never runs away and the start stays within a metre.
- Indoors (RNE a4 / a2 / q0, one core, as for seeding above) the fixed nodes
  give 2.1 / 1.3 / 1.2 cm against 1.86 / 1.17 / 1.07 before, one run each.
- The early start without people (from 19.7 s, up to 81 cm off) is the
  warm-up's weak start described above. A run of the unfixed nodes that
  happened to start at 27.4 s gave 2.5 (10.2) cm before 35 s.

### The offline demo's fusion now works as the node's

`basalt_euroc_localize_demo --fusion` used to feed its fusion only the fixes
its correction accepted. A VIO that the correction rejects every fix
against therefore kept the fusion from ever taking one: the outdoor people
run gave 15.5 m (fusion + source check) and 13.8 m (recommended), where the
node gave 2.2 cm. It now does what `visloc_map_localize_node` does:

- the fusion starts (and restarts) with the correction;
- once running, it gates full fixes on its own prediction (15 cm, 3 deg);
- rejected fixes that move as one odometry did restart it, also when the
  correction started from weak fixes and the fusion has not;
- weak fixes stay out of it;
- until it has a pose, the correction's is the map pose.

The check for the restart, `fixes_move_as_one_source`, is now shared by
both. Offline, map pose RMSE (max), split at 35 s:

| Run | Setting | Before 35 s | From 35 s on |
| --- | --- | --- | --- |
| people | fusion + source check | 15.8 m (39 m) | **2.2 (4.3) cm** |
| people | recommended | 12.8 m (31 m) | **2.2 (4.3) cm** |
| no people | fusion + source check | 4.9 (26) cm | 1.8 (3.3) |
| no people | recommended | 32.0 (82) cm | 1.8 (3.6) |

OpenLORIS office1-7 is unchanged: 1.77 cm recommended, 1.83 cm with fusion
and the source check (1.84 before). The start without wheel velocity
remains, as through the nodes.

### The start without wheel velocity: a speed cap

What was left was the start of the outdoor people run when the VIO gets no
wheel velocity: metres off for the first seconds. There were two reasons.

- **The fusion was not running yet.** The correction starts from weak
  fixes, which did not start the fusion, so the first map poses were the
  correction's, on the runaway VIO. A weak fix that starts (or resets)
  the correction now starts the fusion too. Other weak fixes still stay
  out of it.
- **With one fix, nothing tells the sources apart.** The source check
  needs two fixes, and they were rare in those seconds. But the VIO runs
  away at speeds no robot drives: 7 m/s within 3 s, 19 m/s within 8 s.
  `MapFusionConfig::max_speed_m_s` now leaves out a source moving faster
  than that while another moves slower. It does so at once, when predicting
  as well as when adding a node, and keeps it out until the source check
  finds it agreeing. With the cap on, no map pose comes from such a source
  alone; that frame gets none, rather than one metres off. Speeds are
  measured over at least 0.1 s. Set it with `--fusion-max-speed`
  (demo) or `fusion_max_speed_m_s` (node); `profile:=dynamic_indoor` sets
  2 m/s.

Map pose RMSE (max), before 35 s / from 35 s on:

| Run | Before | Fusion from a weak start | + speed cap 2 m/s |
| --- | --- | --- | --- |
| people, nodes, recommended | 20.6 m / 2.2 cm | — | **31.6 (58) cm / 2.2 (4.4) cm** |
| people, nodes, + `wheel_velocity` | 37.4 (105) cm / 2.4 | — | **4.2 (12) cm / 2.4 (7.5)** |
| people, demo, fusion + source check | 15.8 m / 2.2 cm | 1.13 m / 2.2 cm | **5.6 (17) cm / 2.2** |
| people, demo, recommended | 12.8 m / 2.2 cm | 0.93 m / 2.2 cm | **12.3 (42) cm / 2.2** |
| no people, nodes, recommended | 28.7 (81) cm / 1.8 | — | 37.2 (92) cm / 1.8 |
| no people, demo, recommended | 32.0 (82) cm / 1.8 | 40.2 (90) cm / 1.8 | 40.2 (90) cm / 1.8 |

- The whole people run through the nodes, without wheel velocity: 12.2 cm
  RMSE, max 58 cm (7.85 m, max 52 m before).
- A first try without the "no pose from a too-fast source alone" rule had
  one frame 17.5 m off: the wheels' newest pose had not arrived, so only
  the VIO could carry the pose.
- **Unchanged:** RNE indoors through the nodes, one core, gives a4 / q0 / a2
  1.9 / 1.1 / 1.2 cm (2.1 / 1.2 / 1.3 before). OpenLORIS office1-7 (demo)
  gives 1.77 / 1.84 cm. The run without people is unchanged after 35 s. Its
  start is the warm-up's weak start (up to 0.9 m for about 8 s), which the
  cap cannot catch: that VIO is not running away.

### No map pose before a full fix (`map_pose_needs_full`)

The warm-up's weak start was the last metre-scale error: without people,
13 weak fixes seen off the map's path agreed on a pose 56 cm off. They
started the correction at 19.7 s, and the strong fixes only reset it at
27.5 s. The correction cannot tell such a group from a good one. With
people ahead, the weak start at 27.3 s was right, and the full fixes,
judged against the runaway VIO, never agree among themselves.

- **Requiring a full fix to start the correction does not work.** With
  people ahead, it never started (no map pose at all), because the full
  fixes never agree under a runaway VIO.
- **Publishing only once a full fix is used does.** The correction still
  starts from weak fixes and steers the projection search. The map pose is
  only published once the correction or the fusion has used a full fix:
  `map_pose_needs_full` (node, on in `profile:=dynamic_indoor`) or
  `--map-pose-needs-full` (demo). In the demo, the map pose also steers the
  search, so only its output is held back.

Map pose RMSE (max):

| Run | Before | With it |
| --- | --- | --- |
| RNE outdoors, no people, nodes (profile) | 18.8 (92) cm | **1.7 (3.4) cm** |
| RNE outdoors, people ahead, nodes, no wheel velocity | 12.2 (58) cm | **2.1 (4.2) cm** |
| RNE outdoors, people ahead, nodes, + `wheel_velocity` | 2.8 (12) cm | 2.4 (8.8) cm |
| RNE outdoors, no people, demo (recommended) | 20.4 (90) cm | **1.7 (6.1) cm** |
| RNE outdoors, people ahead, demo (recommended) | 5.2 (42) cm | **2.1 (4.1) cm** |
| OpenLORIS office1-7, demo | 1.77 (3.4) cm | 1.77 (3.4) cm |
| RNE indoors q0 / a4 / a2, demo | 1.05 / 2.26 / 1.91 cm | the same |
| RNE indoors q0 / a4 / a2, nodes, one core | 1.1 / 1.9 / 1.2 cm | 1.0 / 2.2 / 1.2 cm |

- **The cost is a later first map pose.** With people ahead it comes at
  33.1 s instead of 27.3 s (938 map poses instead of 1054). Without them it
  comes at 27.5 s instead of 19.7 s, when the other settings start too.
- Each run was made once.

## Denser crowds: where it breaks, and what holds

### People who keep apart

In the recordings of the sections below, the people walked and stood through
each other: among 64, 56 pairs were closer than 0.3 m in an average frame.
RNE's example 113 now keeps them 0.4 m apart (shoulder to shoulder). Spread
out like that, 64 people cover 85% of the image instead of 72% on average,
and more than 95% of it for 5.2 s of the 40 instead of 2.0 s. **This section
replaces the conclusions of those below**; the map, route, wheels and IMU are
the same.

Offline, map pose RMSE (max), the worst of five starts (0 to 2 s into the
episode). No run was lost:

| Wheels, people | camera only | + wheels (the profile) | + the 2 s gate | + wheels, `--vio-wheel-velocity` |
| --- | --- | --- | --- | --- |
| L0, 64 | 4.3 (12) cm | **3.5 (11) cm** | 5.9 (14) cm | 5.0 (9.9) cm |
| L3, 64 | | **11 (22) cm** | 16 (29) cm | 14 (28) cm |
| L0, 48 | 3.5 (11) cm | 1.9 (5.1) cm | 4.6 (16) cm | **1.6 (3.3) cm** |
| L3, 48 | | **8.8 (20) cm** | 20 (49) cm | 11 (24) cm |
| L0, 32 | 0.9 (2.9) cm | 0.9 (2.4) cm | 1.0 (2.4) cm | 1.0 (2.1) cm |
| L3, 32 | | **2.4 (8.7) cm** | 2.9 (15) cm | 4.1 (13) cm |

Through the ROS 2 nodes (as [below](#through-the-ros-2-nodes-with-the-correct-imu)),
the worst of two starts (0 and 2 s):

| Wheels, people | the profile | + the 2 s gate | + `wheel_velocity` |
| --- | --- | --- | --- |
| L0, 64 | **2.7 (7.6) cm** | 5.5 (13) cm | 5.0 (9.3) cm |
| L3, 64 | **11 (23) cm** | 15 (29) cm | 13 (27) cm |
| L0, 48 | **1.3 (2.6) cm** | 2.5 (9.9) cm | 1.5 (2.9) cm |
| L3, 48 | **7.0 (18) cm** | 13 (45) cm | 8.2 (22) cm |
| L0, 32 | 0.9 (2.0) cm | 0.9 (2.3) cm | 1.0 (2.1) cm |
| L3, 32 | **2.2 (7.2) cm** | 2.6 (11) cm | 4.0 (13) cm |

- **The 2 s fix-gap gate is right to be off.** It helps nowhere here, and at
  L3 with 48 people it more than doubles the worst error.
- **The start among 64 people no longer breaks the VIO.** The run that went
  kilometres off, and the late first poses that `wheel_velocity` prevented,
  were seen only in the crowd that stood inside itself. `wheel_velocity`
  mostly costs accuracy here, always with bad wheels.
- **Among 64 the first map pose takes 19 s**, whatever the setting and the
  start: until then people hide too much of the room.

#### The same crowd, as textured people

The people above are plain figures of about 2,500 Gaussians. The 64 again, at
the same places at the same moments, as 16 textured, skinned avatars with
captured walking and standing motion
(`ros2/visloc-ros2/gs/rocketbox_splat_plys.py`, `RNE_WALKER_NEAR=12`; the room
filmed with `RNE_OVERVIEW`), offline, the worst of the five starts, map pose
RMSE (max):

| Wheels, people | camera only | + wheels (the profile) | + the 2 s gate | + wheels, `--vio-wheel-velocity` |
| --- | --- | --- | --- | --- |
| L0, plain | 4.3 (12) cm | 3.5 (11) cm | 5.9 (14) cm | 5.0 (9.9) cm |
| L0, textured | 9.0 (23) cm | 5.2 (13) cm | 7.3 (19) cm | **2.2 (4.6) cm** |
| L3, plain | | 11 (22) cm | 16 (29) cm | 14 (28) cm |
| L3, textured | | **12 (25) cm** | 19 (39) cm | 29 (52) cm |

- No run was lost, and the gate still helps nowhere.
- Textured people are harder: the VIO alone drifts up to 71 cm RMSE instead of
  18, and the camera-only error doubles. They cover as much of the image on
  average (85%), but more than 95% of it for 10 s instead of 5.
- With good wheels `wheel_velocity` now halves the error; with bad ones it more
  than doubles it. It stays off in the profile.
- The first map pose comes after 16 s instead of 19.

Not repeated with these people: 32 and 48 of them, and the ROS 2 nodes.

### Measured again, with a correct IMU

Example 113 sampled its IMU without the previous velocity, so the
accelerometer held gravity alone. With the robot's own acceleration in it
(images, truth, wheels and gyroscope unchanged), the indoor crowds of 32, 48
and 64 were measured again. This replaced the conclusions of the sections
below, which are kept as they were measured. The people here still stood
inside each other ([above](#people-who-keep-apart)).

Each query was started at several moments (32 and 48 people: 0, 1 and 2 s
into the episode; 64: 0, 0.5, 1, 1.5 and 2 s), since what the camera sees
first decides a lot. Map pose RMSE (max), the worst over the starts; "lost":
no map pose in the whole run, with the number of starts. The map is built
with `--mapper-deterministic`: without it the same recording gave 2,680 to
4,864 landmarks, depending on the machine's load.

| Setting (L0 wheels) | 32 people | 48 | 64 |
| --- | --- | --- | --- |
| camera only | 0.5 (1.1) cm | 1.1 (3.8) cm | **lost 1 of 5**, else 4.5 (29) cm |
| camera only, silhouettes masked | 0.5 (1.8) cm | 0.5 (1.2) cm | 1.2 (6.3) cm |
| + wheels, source check | 0.8 (1.4) cm | 0.8 (1.9) cm | **lost 1 of 5**, else 1.9 (8.3) cm |
| + wheels, silhouettes masked | 0.8 (1.8) cm | 0.9 (2.4) cm | 1.7 (4.2) cm |
| + wheels, `--fusion-drop-vio-after-gap-s 2` | 0.8 (1.4) cm | 1.0 (2.9) cm | **lost 1 of 5**, else 2.0 (5.0) cm |
| + wheels, `--vio-wheel-velocity` | 0.8 (1.6) cm | 0.9 (1.9) cm | **1.8 (4.6) cm** |

With worse wheels (levels as [below](#worse-wheels)):

| Setting | 32, L3 | 48, L3 | 64, L2 | 64, L3 | 64, L4 |
| --- | --- | --- | --- | --- | --- |
| + wheels, source check | 2.4 (5.6) cm | 4.4 (15) cm | lost 1 of 5, else 5.3 (14) cm | lost 1 of 5, else 6.6 (26) cm | lost 1 of 5, else 16 (48) cm |
| + the 2 s gate | 2.4 (5.6) cm | 5.3 (21) cm | lost 1 of 5, else 6.2 (20) cm | lost 1 of 5, else 7.8 (30) cm | lost 1 of 5, else 20 (57) cm |
| + `--vio-wheel-velocity` | 3.6 (13) cm | 5.5 (17) cm | 5.0 (14) cm | 5.4 (13) cm | 17 (44) cm |

- **What breaks at 64 is the start.** From the first frame, with people over
  80% of the image, the VIO sets itself up on them and runs off within a
  second, kilometres by the end; no fix ever agrees with it. From 0.5 s in
  it survives but wanders (32 cm RMSE). The true initial velocity does not
  help. Masking the people for the first 2 s alone does.
- **Wheel speed inside the VIO prevents it** (`--vio-wheel-velocity`, ROS
  `visloc_vio_node`'s `wheel_velocity`): no start and no wheel level was
  lost. It is not free with bad wheels where the VIO was fine anyway: at 32
  people with L3 the worst goes from 5.6 to 13 cm.
- **The fix-gap gate no longer earns its place.** With good wheels it takes
  the worst from 8 to 5 cm at 64, and at 48 from 1.9 to 2.9 cm. With bad
  ones it makes things worse (L2 14 → 20 cm, L4 48 → 57 cm), and it does
  nothing for the start. The 67 cm it used to save was mostly the faulty
  IMU's doing. `profile:=dynamic_indoor` no longer sets it (below).
- **Masking people does help the VIO**, contrary to what is said below:
  with a sound IMU to carry it through the blind seconds, the camera alone
  holds 1.2 (6.3) cm at 64 from every start.
- **A noisy IMU changes none of this.** With white noise and slowly
  walking biases of a consumer MEMS part added (0.05 m/s², 0.004 rad/s;
  64 people, L0 and L2, three starts), the same start is lost and the others
  stay within 0.2 cm RMSE of the table with wheels.

```sh
# the map, the same every time
target/release/examples/basalt_euroc_online_slam_demo --euroc-dir WORK/map \
  --calibration WORK/map/visloc_calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --out-dir WORK/map_slam --save-map WORK/map_map --mapper-deterministic
# localization: the command at the end of this section, without the gate, plus
#   --fusion-source-check-s 1 --fusion-seed-s 3 --vio-wheel-velocity
# the video of two runs among 64 people
python3 scripts/make_crowd_start_video.py --query WORK/in64 \
  --map-slam WORK/map_slam/trajectory_online.tum --map-gt WORK/map/gt_s.tum \
  --without WORK/runs/fused --with WORK/runs/wheel_velocity --out crowd64.mp4
```

### Through the ROS 2 nodes, with the correct IMU

The same queries replayed over DDS in real time (`euroc_dds_replay --rate 1`,
one at a time on 4 cores, starts at 0, 1 and 2 s) into `visloc_vio_node -p
map_prior:=true` and `visloc_map_localize_node -p profile:=dynamic_indoor -p
fusion:=true -p localize_every:=2`. Map pose RMSE (max), the worst of the
three starts:

| Wheels, people | gate 2 s (the profile until now) | no gate (the profile now) | no gate, `wheel_velocity` | gate, `wheel_velocity` |
| --- | --- | --- | --- | --- |
| L0, 64 | 1.9 (4.4) cm * | 1.8 (5.4) cm | 1.7 (4.4) cm | 1.9 (4.4) cm |
| L3, 64 | 7.1 (30) cm * | 5.6 (14) cm * | 5.3 (14) cm | 7.4 (23) cm |
| L0, 48 | 1.0 (2.9) cm | 0.8 (1.7) cm | 0.9 (1.8) cm | 1.1 (3.1) cm |
| L3, 48 | 5.1 (20) cm | 4.1 (14) cm | 5.1 (16) cm | 6.0 (22) cm |
| L0, 32 | 0.8 (1.8) cm | 0.8 (1.8) cm | 0.8 (1.6) cm | 0.8 (1.6) cm |
| L3, 32 | 2.4 (6.7) cm | 2.4 (6.7) cm | 3.3 (12) cm | 3.3 (12) cm |

\* one of the three got its first map pose at 14.6 s instead of 6.8 s, so
that run is not scored on the blind stretch before it.

- **The gate is off in the profile.** It gave 1 cm of maximum error at L0
  with 64 people and cost 6 to 16 cm at L3 with 48 and 64.
- **No run was lost**, unlike offline, where the start from the first frame
  among 64 people was. Nor was it with the config's 5 LM iterations
  (`max_iterations:=0`, two runs) or two repeats with the node's 3. Why the
  nodes escape it was not found, so it may still happen.
- **`wheel_velocity` stays a choice.** Among 64 people, counting nine more
  runs without it and three with it (other starts, repeats), the first map
  pose came late in 5 of 21 runs without it and in none of 15 with it. With
  bad wheels it costs accuracy at 32 and 48 people.

### As first measured (faulty IMU)

The Dr Johnson party packed further: 32 (`drjohnson_crowd`), 48 and 64
people (`drjohnson_crowd48`, `drjohnson_crowd64`: the floor holds 30-36
standing, the rest walk between them; RNE `make_crowd_scene.py --singles`).
RNE exports each walker's silhouette in cam0 too (`RNE_PEOPLE_MASKS=1`: the
pixels the walkers change, from a second render with them hidden, occlusion
included). Offline (`basalt_euroc_localize_demo`, deterministic), each run
once; map pose RMSE (max) through the map's alignment, VIO alone after one
rigid fit. "Camera only" is `--vio --vio-map-prior --init-warmup-s 3
--map-pose-needs-full --fusion --fusion-max-speed 1.5`; "+ wheels" adds
`--odometry wheel_odom.tum --imu-from-body 0,0,0,-0.7071068,0,0,0.7071068`.

| Setting | 32 people | 48 | 64 |
| --- | --- | --- | --- |
| VIO alone | 47.1 (203) cm | 7.6 (37) cm | 29.9 (55) cm |
| VIO alone, people's silhouettes masked (`--object-masks`) | 8.8 (45) cm | 7.7 (31) cm | 21.2 (41) cm |
| camera only | 1.4 (7) cm | 1.8 (5) cm | **18.0 (102) cm** |
| camera only, silhouettes masked | 1.9 (8) cm | 2.0 (7) cm | 16.1 (75) cm |
| camera only, whole boxes masked | 4.1 (14) cm | 8.7 (29) cm | 8.4 (29) cm, 25% fewer poses |
| + wheels | 1.2 (7) cm | 1.2 (4) cm | **11.9 (67) cm** |
| + wheels, silhouettes masked | 1.5 (7) cm | 1.4 (4) cm | 9.6 (48) cm |
| wheels alone, corrected by the fixes (`--odometry`, no VIO) | 1.6 (3) cm | 2.1 (5) cm | 2.8 (8) cm |
| + wheels, VIO out of the fusion where silhouettes fill 90% (`--fusion-blind-masks`) | 1.2 (7) cm | 1.4 (3) cm | **2.1 (5) cm** |
| + wheels, VIO out of the fusion 2 s after the last fix (`--fusion-drop-vio-after-gap-s 2`) | 1.2 (7) cm | 1.3 (4) cm | **2.1 (9) cm** |

- **It breaks at 64, for a few seconds.** Outside 8-16 s every setting
  stays within 1-7 cm; the worst is at 12-16 s. From 11 s the people fill 81-98% of the image (silhouettes):
  28-46 keypoints at 12.5-13.5 s, no fix from 9 to 15 s. The map has
  nothing to match, and the VIO tracks nothing but people and is dragged.
- **Masking people's tracks does not save the VIO there:** with the people
  out, it has nothing left to track. The silhouettes take the VIO alone from
  47 to 9 cm at 32 people (where most of the view is still background), not
  at 48 or 64, and they barely change the map pose. Whole boxes, as before,
  throw the background away with the people.
- **The wheels carry it, if the fusion lets them.** Corrected by the fixes,
  the wheels alone hold 3-8 cm at every density. Fused with the VIO, the
  dragged VIO still pulls the fusion 67 cm off. Leaving the VIO out of the
  fusion while the camera is blind (it still steers the correction and gets
  the map prior) holds 2.1 cm (5-9 cm max) at 64, and changes nothing at
  32 and 48.
- **Blindness needs no people tracking to detect.** A fix gap of 2 s
  (`--fusion-drop-vio-after-gap-s`, people-free) does as well as the
  silhouettes (`--fusion-blind-masks`, threshold 0.7-0.9 all hold; 0.9 is
  best). Boxes instead of silhouettes (`--fusion-blind-masks` on the boxes)
  cover 90% nearly always, so they amount to wheels alone (2.9 (8) cm).
- **Elsewhere the gap gate does not fire:** the outdoor parade of 64
  (1.9 (9) cm), a4, a4n and c4s are unchanged; their fix gaps stay under
  2 s. a4n's 29 cm is a dragged VIO whose right fixes are rejected, not a
  blind one.
- **Without wheels, 64 is the limit:** with the view 98% people for 3 s,
  the IMU alone carries the pose and it drifts 0.5-1 m. Nothing in the
  camera can help then; the robot needs an odometry that people cannot
  fool, or a view people do not fill (a camera looking up, a wider one).

The wheels here are the simulator's (2% distance, 3% turn error on a level
floor): better than a real base's. Worse wheels are below.

The ROS 2 node does the same (`visloc_map_localize_node -p
fusion_drop_vio_after_gap_s:=2`, then on in `profile:=dynamic_indoor` with
`fusion:=true`). The queries were replayed over DDS in real time
(`euroc_dds_replay`, with `visloc_vio_node -p map_prior:=true`, wheels on
`odom2`), and each run twice; the two runs agreed:

| `profile:=dynamic_indoor fusion:=true`, wheels | 32 people | 48 | 64 |
| --- | --- | --- | --- |
| `fusion_drop_vio_after_gap_s:=0` | 1.1 (3.4) cm | 1.3 (5.2) cm | **9.5 (55) cm** |
| `fusion_drop_vio_after_gap_s:=2` | 1.1 (3.4) cm | 1.3 (5.2) cm | **2.0 (5.2) cm** |

### Worse wheels

The gate hands the pose to the wheels, and these are the simulator's.
`scripts/degrade_wheel_odometry.py` re-integrates them with a distance scale
error, a curvature bias (unequal wheel radii), yaw noise, slips (1 s losing
60% of the motion) and bumps (heading jumps), all at fixed random times
(seed 7):

| Level | scale | bias | noise | slips, bumps |
| --- | --- | --- | --- | --- |
| L0 | the simulator's wheels | | | |
| L1 | 1.03 | 1 deg/m | 0.5 deg/sqrt(m) | none |
| L2 | 1.05 | 3 deg/m | 1 deg/sqrt(m) | 2, 2 deg |
| L3 | 1.10 | 5 deg/m | 2 deg/sqrt(m) | 3, 5 deg |
| L4 | 0.85 | 10 deg/m | 3 deg/sqrt(m) | 4, 10 deg |

Offline, map pose RMSE (max), "camera + wheels" with the source check of
`profile:=dynamic_indoor` (`--fusion-source-check-s 1 --fusion-seed-s 3`):

| 64 people | L0 | L2 | L3 | L4 |
| --- | --- | --- | --- | --- |
| wheels alone, corrected by the fixes | 2.8 (8) cm | 8.2 (22) cm | 15.2 (37) cm | 35.5 (93) cm |
| camera + wheels | 12.5 (69) cm | 15.8 (80) cm | 17.8 (85) cm | 23.9 (94) cm |
| + `--fusion-drop-vio-after-gap-s 2` | **2.7 (10) cm** | **7.0 (21) cm** | **9.6 (27) cm** | 22.2 (60) cm |

At 32 people the gate changes nothing at any level (1.1 to 2.5 cm, max
3 to 9 cm): with the source check, even L4's wheels stay at 1.6 (4) cm
there, against 7.5 (19) cm without it.

- **Up to L3 (10% scale, 5 deg/m) the gate still roughly halves the error
  and holds the worst under 30 cm**, where the dragged VIO takes it to
  70-85 cm. What it holds degrades with the wheels: the pose through the
  blind 6 s is the wheels' dead reckoning.
- **At L4 nothing holds the blind stretch:** wheels and camera are both
  wrong there (60 cm max, wheels alone 93 cm).
- **The gate must not hand the pose to wheels caught lying.** At L4 the
  fixes also stop for 3 s at 24-27 s, where the camera still sees (the bad
  wheels' prediction turns right fixes down). The first version of the gate
  dropped the VIO there too and the pose ran 1.1 m off on the wheels. Now
  it leaves the VIO in while the source check has the wheels suspect
  (`MapFusion::suspect_sources`): 4 cm there, and nothing else changes.

Over DDS (the ROS 2 node, as above, once each):

| 64 people, `profile:=dynamic_indoor fusion:=true` | L0 | L3 | L4 |
| --- | --- | --- | --- |
| `fusion_drop_vio_after_gap_s:=0` | 9.5 (55) cm | 12.1 (62) cm | 14.9 (69) cm |
| `fusion_drop_vio_after_gap_s:=2` | **2.0 (5.2) cm** | **4.5 (14) cm** | **10.7 (29) cm** |

```sh
scripts/degrade_wheel_odometry.py WORK/in64/wheel_odom.tum WORK/in64_L3.tum \
  --scale 1.10 --yaw-per-m 5 --yaw-noise 2 --slips 3 --bump-deg 5
```

### Off the map: the gate on real data

A fix gap is not always people: walking off the map's edge gives one too,
and there the VIO is fine. The RNE queries never leave their map, so this
was tried on InCrowd-VI, with the Zurich airport ramp localized in the
check-in loop's map (below). The ramp shares 14 s (164-178 s) with the map
and then walks on for 94 s. Inside the overlap the fixes never stop for
more than 0.5 s: that stretch is not crowded.

Aria has no wheels, so the wheels are made from the ramp's MPS ground
truth (`scripts/pseudo_wheels_from_groundtruth.py`): the planar errors of
`degrade_wheel_odometry.py` (L0, L2, L3 as above) are put on it, keeping
tilt and height. Aria's IMU x axis points
almost straight down, and the fusion takes yaw from that axis. Wheels made
as a flat pose (tilt dropped) disagree with the VIO by the head's every nod,
and the source check then throws the VIO out (123 cm off in the overlap even
with perfect wheels).

The map poses were scored after one rigid fit on the overlap's fixes, RMSE
(max), with `--fusion-source-check-s 1 --fusion-seed-s 3`:

| Ramp | overlap | after the map, 178-200 s | 200-272 s |
| --- | --- | --- | --- |
| VIO only (no wheels) | 7 (30) cm | 89 (163) cm | 198 (211) cm |
| L2 wheels, no gate | 7 (30) cm | 204 (432) cm | 741 (896) cm |
| L2 wheels, gate as first built (no cap) | 7 (30) cm | 625 (1407) cm | **2659 (3363) cm** |
| L2 wheels, gate now (`--fusion-drop-vio-max-s 10`, put back) | 7 (30) cm | 226 (432) cm | 741 (896) cm |
| L3 wheels, no gate | 8 (30) cm | 347 (712) cm | 1177 (1410) cm |
| L3 wheels, gate as first built | 8 (30) cm | 1034 (2257) cm | **4084 (5149) cm** |
| L3 wheels, gate now | 8 (30) cm | 395 (712) cm | 1177 (1410) cm |
| perfect wheels (L0), no gate | 8 (30) cm | 53 (95) cm | 108 (119) cm |
| perfect wheels, gate now | 8 (30) cm | 50 (95) cm | 108 (119) cm |

- **The first gate ran 27-41 m off past the map's end.** It kept the VIO out
  for as long as no fix came: the whole 94 s, on wheels drifting 3-5 deg/m.
- **A cap alone is not enough.** Even 8 s on the wheels at the map's edge
  leaves a heading error that no fix comes to correct (16.6 m at L2).
- **So the hold is put back.** `MapFusion::hold_out` keeps the held VIO's
  poses but leaves its edges out, and the window grows meanwhile (up to
  60 s, `MAX_HOLD_S`). Where the hold ends with no fix since it began,
  `MapFusion::release` with restore puts the edges back, as if the VIO had
  never been left out. A hold ends at the cap (`--fusion-drop-vio-max-s`,
  `fusion_drop_vio_max_s`, 10 s) or when the wheels turn suspect. Past the
  map the pose then ends exactly where it would without the gate. The cost
  is the 10 s on the wheels (L2: 226 against 204 cm there).
- **The cap must outlast the people.** With L3 wheels at 64 people the fixes
  stop for 8.5 s. A 6 s cap ended the hold just before they came back and
  put the dragged VIO back (85 cm max). At 10 s, all the RNE results above
  are unchanged (in64 L0 2.6 (6) cm, L3 9.7 (27) cm).
- **Off the map, fused wheels cost more than the VIO alone** (7.4 m against
  2 m at L2), gate or not. That is the fusion trusting wheels it cannot
  check without fixes; it is not about the gate. Measuring their drift
  narrows that (next).

#### Weighing the wheels by their measured drift

With `--fusion-adaptive-noise-s 10` (`MapFusionConfig::adaptive_noise_window_s`,
ROS `fusion_adaptive_noise_s`) the fusion measures, at every fix, each
source's drift since the oldest fix in the last 10 s. It measures position
and yaw error per metre of the path along the fixes, once that path is at
least 3 m, less what the two fixes' own noise accounts for, as a running
mean. It then weighs the source by what was measured, never by less than
its model. Yaw is raised as soon as it is measured above the model.
Position is raised only past three times the model (a scale error,
slips): measured against fixes noisier than 3 cm, and with a VIO pulled
toward them by map priors, it reads a few percent per metre for every
source. Raising it there costs perfect wheels the one stretch off the
map: 196 cm at 200-272 s, against 108 cm.

The ramp, with the gate (2 s, cap 10 s), RMSE (max):

| Ramp | wheels' measured yaw drift | after the map, 178-200 s | 200-272 s |
| --- | --- | --- | --- |
| VIO only (no wheels) | | 89 (163) cm | 198 (211) cm |
| L0 wheels | 0.3 deg/m | 50 (95) cm → 54 (89) cm | 108 (119) cm → 112 (120) cm |
| L2 wheels (3 deg/m bias) | 1.8 deg/m | 226 (432) cm → 118 (211) cm | 741 (896) cm → **250 (266) cm** |
| L3 wheels (5 deg/m bias) | 3.4 deg/m | 395 (712) cm → 198 (460) cm | 1177 (1410) cm → **325 (342) cm** |

The measured drift is printed at the run's end; the VIO's stays at its
model or below (0.1-0.4 deg/m).

- **It cuts the off-map cost of bad wheels by 3-4 times,** but they still
  cost more than the VIO alone (2.5-3.3 m against 2 m). A fix every 10 s
  measures a heading bias only roughly, and the turn at the map's exit
  carries what is left of it for 70 s.
- **Perfect wheels keep what they gave** (112 against 108 cm).
- **In RNE nothing is lost.** There the fixes' path reaches 3 m in 10 s,
  so the drift is measured (wheels: L3 3.1 deg/m, L4 8.2 deg/m). The
  results: in64 L0 2.6 (6) cm, unchanged; L3 9.7 (27) → 9.2 (27) cm; L4
  22.2 (60) cm, unchanged; in32 L3 2.4 (9) → 1.3 (5) cm.
- **It stays off by default** (and out of `profile:=dynamic_indoor`): it
  has been tried on one real sequence only.

```sh
# pseudo-wheels: the ramp's ground truth with L2's planar errors
scripts/pseudo_wheels_from_groundtruth.py \
  WORK/ic/ramp_checkin2/mav0/state_groundtruth_estimate0/data.csv WORK/ic/sL2.tum \
  --scale 1.05 --yaw-per-m 3 --yaw-noise 1 --slips 2 --bump-deg 2
# the ramp in the loop's map, with the gate and its cap
target/release/examples/basalt_euroc_localize_demo --map WORK/ic/loop_map_ref \
  --euroc-dir WORK/ic/ramp_checkin2 --out-dir WORK/ic/ramp_L2 --localize-every 2 \
  --vio --calibration WORK/ic/ramp_checkin2/calibration.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --vio-map-prior --init-warmup-s 3 --map-pose-needs-full --fusion --fusion-max-speed 1.5 \
  --reset-speed 1.0 --speed-reset-after 1 --fusion-source-check-s 1 --fusion-seed-s 3 \
  --odometry WORK/ic/sL2.tum --imu-from-body 0,0,0,0,0,0,1 \
  --fusion-drop-vio-after-gap-s 2 --fusion-drop-vio-max-s 10 \
  --fusion-adaptive-noise-s 10   # weigh the wheels by their measured drift
```

```sh
# RNE: the query with silhouettes; N = 32 (drjohnson_crowd), 48, 64 (drjohnson_crowdN)
RNE_PEOPLE_MASKS=1 RNE_NO_PREVIEW=1 RNE_WALKERS=WALKERS RNE_WALKER_COUNT=64 \
  RNE_WALKER_SCENE=examples/113_drjohnson_euroc_export/scenes/drjohnson_crowd64.walkers.toml \
  RNE_START_WAYPOINT=2 target/release/examples/113_drjohnson_euroc_export WORK/in64
# visloc-rs: camera, wheels, the VIO out of the fusion while the camera is blind
target/release/examples/basalt_euroc_localize_demo --map WORK/rne/map_map \
  --euroc-dir WORK/in64 --out-dir WORK/runs/in64 --localize-every 2 \
  --vio --calibration WORK/in64/visloc_calib.json \
  --config configs/basalt/variants/official_euroc_ds/euroc_config.json \
  --vio-map-prior --init-warmup-s 3 --map-pose-needs-full --fusion --fusion-max-speed 1.5 \
  --odometry WORK/in64/wheel_odom.tum --imu-from-body 0,0,0,-0.7071068,0,0,0.7071068 \
  --fusion-drop-vio-after-gap-s 2   # or --fusion-blind-masks WORK/in64/mav0/cam0_mask
```

## InCrowd-VI: real crowds with 2 cm ground truth

InCrowd-VI (https://github.com/banafshebamdad/InCrowd-VI) records stations,
an airport and malls with Meta Aria glasses: 58 sequences, 20 of them with
more than 10 pedestrians per frame. Its ground truth is Aria MPS SLAM, about
2 cm. `scripts/aria_vrs_to_euroc.py` converts a recording:

- the two SLAM cameras are resampled into a fitted Double Sphere model;
- the rectified IMU is written as it is;
- MPS's closed-loop trajectory, at device time and moved to that IMU, is
  the ground truth.

The pipeline runs on it. A map of Winterthur HB "G6 loop" (104 m, crowded)
localizes its own images every time (151 of 151). The crowds weigh on the
VIO: on "G6 exit" (61 m) it is 174 cm off (Sim3 135 cm, scale 1.09).

It was not measured, for two reasons:

- **The data.** The recordings are on one public Google Drive folder, and
  its download quota stopped this session twice, after about 3 GB and
  after 0.5 GB. Ranges of 10 MB work until the quota is spent.
- **The overlap.** Each recording has its own ground-truth frame, and the
  two downloaded (G6 loop, G6 exit) do not share any place: no fix
  in 1,480 attempts. Neither revisits its own path. A pair that overlaps
  (likely Zurich airport "ramp checkin2" with "checkin2 large loop",
  8.6 GB) is the next step. Since the ground-truth frames differ, it would
  be scored after one rigid fit over the whole query.

### Zurich airport: across two days, in a map put on the ground truth

That pair is measured now: "checkin2 large loop" (June 18, morning; 348 m
round the check-in hall, 5 min, back within 0.4 m of its start) is the map,
"ramp checkin2" (June 17, afternoon; 3.7 min) the query.

- **The other way round fails.** On the ramp's moving walkway the handrail
  fills the image and moves with the camera, in a dark hall: the VIO runs
  away at 29 s and its map is useless.
- **The loop's SLAM map is bent by metres.** Its VIO is 2.8 m off over the
  loop (0.8%); the online SLAM, with 651 loop detections, is 3.3 m (max
  7.2 m): no better. Localized in it, the ramp is 1.2 m off with either
  setting: that measures the map.
- **So the map is put on the ground truth.**
  `scripts/rebase_map_to_reference.py` moves each keyframe to the MPS pose
  at its time and each landmark with the keyframes that see it (median of
  its position in each), keeping the SLAM's local structure. The map's
  world is then the loop's ground truth (z up).

Scored after one rigid fit, on the single-image fixes, between the two
ground truths:

| Ramp in the loop's map (on the ground truth) | n | RMSE | median | max |
| --- | --- | --- | --- | --- |
| single-image fixes, `--vio` (base) | 243 | 10.4 cm | 7.3 cm | 36 cm |
| map poses where the sessions overlap (base) | 513 | 9.1 cm | 7.1 cm | 19 cm |
| map poses where they overlap (`--vio-map-prior --map-pose-needs-full --fusion --fusion-max-speed 1.5 --reset-speed 1.0 --speed-reset-after 1`) | 410 | 7.3 cm | 4.7 cm | 30 cm |

The two sessions share only 14-17 m (163-177 s of the ramp), so 27% of its
frames get a map pose; after that stretch the map pose is the VIO's and
drifts 1.7-2.9 m. In a map that is right, a day-old session localizes to
7-10 cm. That stretch is not crowded (a few people), so the crowds are still
not measured on real data: that needs a pair that shares a crowded stretch.
The real-data problem it shows is the map: a SLAM map built through the
crowd is bent by metres (F3).

### Winterthur HB: a companion who walks along, and a pair walked in reverse

A pair with a crowded stretch in common was looked for, to measure how long
real crowds stop the fixes. No crowded sequence revisits its own path. By
path shape, "Cafe exit" (110 s, 120 m) is the stretch G8_cafe walks at
94-188 s: after a 2D fit the paths lie 8 cm apart (median).

![InCrowd-VI Winterthur HB "Cafe exit", 4x speed. Left: Aria camera 0, turned upright, with a fixed mask over the lower corner where a companion walks at the wearer's shoulder the whole way (tinted red and blurred; the rest is blurred lightly so no passer-by can be recognized). Right: the distance walked over time. The ground truth reaches 119.9 m. The VIO with the companion in view stops gaining after 20 s and ends at 31.8 m. The VIO with the companion masked follows the ground truth and ends at 121.1 m. Below: the same three paths top-down, each VIO started on the truth.](assets/companion_mask_incrowd.gif)

*InCrowd-VI (Bamdad et al., Sensors 2024), "Cafe exit", 4x. The VIO with
the companion in view (red) stops after 20 s: 31.8 m for 120 m walked. With
a fixed mask over the companion (blue) it walks the whole way. Made with
`scripts/make_companion_mask_gif.py`.*

- **A companion walking alongside stops the VIO.** In Cafe exit a second
  person walks at the wearer's shoulder the whole way, filling the lower
  right third of camera 0, and moves with the camera. The VIO tracks them
  and stands still: from 20 s on it moves 1-2 m per 10 s while the wearer
  walks 11 m. Its SLAM map was 34 m off the ground truth (RMSE). A fixed
  mask over that corner (`--object-masks`, one image for every frame; now
  also taken by `basalt_euroc_online_slam_demo`) gives back a VIO that
  follows the path (61 cm RMSE over 120 m after a rigid fit) and a map
  63 cm off before it is put on the ground truth. Cafe exit then localizes
  in its own map 333 times out of 333.
- **G8_cafe walks that stretch the other way,** so neither camera sees what
  the map's camera 0 saw from the same side: no fix in 2,575 attempts,
  with either camera. Its VIO also runs off from the first seconds, mask
  or not (cause not found). The pair cannot measure the fix gaps. A map
  from both cameras, or a pair walked the same way, is still needed.

### Why the crowded SLAM map is bent

Two causes, neither of them the people. Each figure is one run; map
errors are keyframe positions after one rigid fit to the ground truth.

- **Look-alike counters close false loops.** With
  `BASALT_ONLINE_MAPPER_LOOP_LOG=1` the online mapper logs each loop pair:
  of 648 it accepted, 527 (between 60 and 150 s) join check-in counters
  15-31 m apart. Only the 115 at the loop's end (306-322 s) are real
  (0.3 m). `--loop-min-travelled-m 50` drops the false ones, but the map
  barely changes (3.12 -> 2.97 m): the pose graph already outvoted them.
- **The scale, from the calibration.** The SLAM closes the loop right
  (end gap 0.40 m, ground truth 0.37 m), and after a Sim3 fit it is 0.96
  m off: most of the error is a scale about 5% too large. The two cameras
  look 76 deg apart and share little, so the scale comes from the IMU:
  stretching the stereo baseline by 5% either way does not change it.
  MPS's online calibration (IMU and cameras re-estimated over the
  recording) does: `scripts/aria_vrs_to_euroc.py --online-calibration
  slam/online_calibration.jsonl` takes its middle record instead of the
  factory one.

| Loop, `--loop-min-travelled-m 50` | factory calibration | MPS online calibration |
| --- | --- | --- |
| VIO, Sim3 RMSE (scale) | 2.33 m (1.034) | 1.27 m (1.027) |
| SLAM map keyframes, rigid fit | 2.97 m (max 4.11) | 1.42 m (max 2.47) |
| SLAM scale | about 1.05 | 1.020 |

The online calibration halves the map error, mostly by bending it less;
2-3% of scale remain. On Aria data, convert with it when MPS has one.

### An earlier first map pose: a full fix confirms the weak start

With `map_pose_needs_full`, the people run's first map pose came at 33.1 s,
although the route joins the map's path at 27.3 s. A full fix came at
27.4 s, 25 cm from the fusion's weak start, so the 15 cm gate rejected it.
Then the people hid the view, and no full fix came until 32.9 s; the
restart then waited for three.

- **A first full fix near the weak start confirms it.** Before any full fix
  has been used, one within 30 cm (and 6 deg) of the fusion's weak start is
  independent evidence for it. The fusion moves onto that fix and map poses
  begin. The bad weak start without people (56 cm off) is still not
  confirmed.
- **`profile:=dynamic_indoor` caps odometry speed at 1.5 m/s** (was 2). The
  VIO is already starting to run away at 27.5 s (1.6 m/s). Under the 2 m/s
  cap it pulled the new start 42 cm off. 1.0 m/s gives the same result here.

Through the nodes (profile), map pose RMSE (max) and first map pose:

| Run | Before | Now |
| --- | --- | --- |
| people ahead, no wheel velocity | 2.1 (4.2) cm from 33.1 s | **2.8 (10.2) cm from 27.5 s** |
| people ahead, + `wheel_velocity` | 2.4 (8.8) cm | 2.3 (7.4) cm from 30.3 s |
| no people | 1.7 (3.4) cm from 27.5 s | 1.7 (3.4) cm from 27.6 s |
| RNE indoors a4 / q0 / a2, one core | 2.2 / 1.0 / 1.2 cm | 1.9 / 1.1 / 1.1 cm |

The larger maximum comes while no full fix arrives. From 27.5 to 32.9 s the
wheels alone carry the pose from one fix, and the error grows from 1 to
11 cm. It is 2 cm again once fixes return. Offline the same: first map pose
at 27.4 s, 2.9 (11.4) cm; office1-7 unchanged.

### The walkers' motion: an artefact behind the outdoor runaway

The `ahead` walkers of RNE example 113 used to slide. They faced sideways
while carried forward with the robot, flipped 180 deg at each turn of their
crossing, and stepped with the sideways distance only (RNE PR #602 makes
them face the way they move and step with the distance they cover).

**Outdoors, that motion was what made the VIO run away.** With the walkers
as before, the VIO reached 1.2 m/s at 27 s and 179 m/s by the end, at a
true 0.4 m/s. With the walkers facing their motion it stays at 0.4 m/s the
whole run. Through the nodes on the new run:

| Nodes | RMSE (max) | First map pose |
| --- | --- | --- |
| before the fusion fixes (visloc-rs a6a8ad1), same settings | 7.7 (40) cm | 30.3 s, 30–40 cm off for 3 s |
| current `profile:=dynamic_indoor` | **2.6 (10.7) cm** | 32.9 s |

So the outdoor sections above measure the safeguards against an odometry
that runs away, but the people were not a realistic cause of it. With
realistic walkers the outdoor difference is the start only: weak fixes
30–40 cm off, published or held back. The weak-start confirmation did not
fire here; the first full fix was not within 30 cm of the weak start.

**Walkers on their own (`RNE_WALKER_MODE=crowd`, RNE PR #602).** Six
people appear 2–9 m ahead and walk straight on at 1.0–1.4 m/s: across the
robot's way, towards it, or ahead of it. Outdoors this is the most natural
of the three modes. The VIO alone is 9.6 cm (max 65) after a rigid fit to
the whole ground truth. The nodes give 1.8 (10.7) cm before the fusion fixes
and 1.7 (8.1) cm now, both from 27.4 s.

**Indoors, walkers on their own on the open floor** (`RNE_WALKER_MODE=crowd`
with `RNE_CROWD_AREA=-3.6,-5.6,-0.2,-2.2`, so they keep off the chairs and
the fireplace; four people, query from waypoint 2):

| Setting | RMSE (max) |
| --- | --- |
| VIO alone (rigid fit to the ground truth) | 9.0 (39.7) cm |
| VIO + map, no wheels (demo `--vio`) | 6.8 (34.7) cm |
| nodes before the fusion fixes, wheels fused | 1.2 (4.2) cm |
| current nodes, `profile:=dynamic_indoor` | **1.1 (2.7) cm** |

People passing close pull the VIO by tens of centimetres, and the map alone
does not hold it; fusing the wheels does. Without `RNE_CROWD_AREA` (walkers
4 m around the robot, through the furniture) the nodes before the fusion
fixes published a weak start 79 cm off for 2 s; the current ones started
0.4 s later at 1.5 cm.

**Walkers that stay for the whole run** (RNE PR #602; earlier walkers
popped in and out):

| Run | VIO alone | VIO + map, no wheels | nodes, wheels fused (`profile:=dynamic_indoor`) |
| --- | --- | --- | --- |
| outdoors, 6 walking the loop (`route`) | 11.1 (67) cm | 4.3 (31) cm | **1.6 (3.8) cm** |
| indoors, 4 on the open floor (`crowd` + area) | 5.2 (15) cm | 3.5 (14) cm | **1.2 (3.3) cm** |

(VIO alone after one rigid fit to the ground truth; the rest through the
map's alignment. Each run once.) With people walking naturally, the VIO
holds within decimetres, the map keeps it within about 30 cm, and fusing
the wheels keeps it within 4 cm.

**Walkers with something to do** (`RNE_WALKER_SCENE=FILE`, RNE PR #602).
Walking from one random point to the next looked aimless, so a scene file
gives each person a role for the whole run:

- **visitor**: walks to the scene's points of interest in turn and stands at
  each for a few seconds, facing it;
- **commuter**: walks between two portals (ends of the street, doors), pausing
  at each;
- **follower**: walks beside a leader; at a point marked `chat` both stand
  facing each other.

All go round obstacle boxes (the truck), slow down and step aside when the
robot is close ahead, and slow down behind each other. Scenes:
`examples/113_drjohnson_euroc_export/scenes/{drjohnson,truck_street}.walkers.toml`.

| Run | VIO alone | VIO + map, no wheels | nodes, wheels fused (`profile:=dynamic_indoor`) |
| --- | --- | --- | --- |
| outdoors, 6 people (3 visitors, 1 follower, 2 commuters) | 10.0 (65) cm | 4.0 (31) cm | **1.7 (3.4) cm** |
| indoors, 4 people (2 visitors, 1 follower, 1 commuter) | 3.1 (8.9) cm | 2.1 (7.9) cm | **1.1 (2.6) cm** |

Each run once. The picture is the same as with the walkers above: people
crossing the robot's way pull VIO + map up to 31 cm outdoors, and fusing
the wheels holds it within 4 cm. Indoors the VIO alone is closer than
before (3.1 against 5.2 cm); with one run each that is not read as an
effect of the roles.

**Indoors the VIO still fails with them.** On RNE a4 (Dr Johnson interior,
four people ahead) rendered again with the new walkers:

- the VIO alone is 60.5 cm (max 288) off (46.6 cm before);
- VIO + map in the demo is 65.8 cm (max 333), against 70.2 cm before.

Fusing the wheels still holds it: 1.5 (2.6) cm through the nodes, both before
the fusion fixes and now. So the indoor results stand, and the fixes since
then do not change them.

### A party and a parade (17 to 64 people)

Two more roles for `RNE_WALKER_SCENE` (RNE PR #602): `guest` stands in a
circle all run, turning now and then and stepping back when the robot
squeezes past; `marcher` marches a closed route in its place in a
procession (`truck_parade`; the GIF at the top shows only its spectators,
`truck_parade_crowd`). With a scene, up to 32 people, reusing the six
models; nobody comes closer than 0.4 m to the robot. People standing show
the gait phase with the feet closest together, not a frozen stride. Each
run once:

| Run | VIO alone | no wheels: VIO + map prior, `--map-pose-needs-full`, fusion cap 1.5 | nodes, wheels fused (`profile:=dynamic_indoor`) |
| --- | --- | --- | --- |
| party indoors, 17 people | 6.4 (25) cm | 1.5 (5.6) cm | **1.1 (3.5) cm** |
| parade outdoors, 20 people | 12.2 (54) cm | 2.0 (6.2) cm | **1.8 (3.7) cm** |
| parade spectators outdoors, 32 people (`truck_parade_crowd`) | 9.5 (64) cm | 2.2 (5.8) cm | **1.7 (4.0) cm** |
| packed party indoors, 32 people (`drjohnson_crowd`) | 44.9 (197) cm | 1.4 (7.4) cm | **1.1 (3.4) cm** |
| parade crowd outdoors, 64 people (`truck_parade_crowd_big`) | 10.2 (61) cm | 2.4 (9.7) cm | **1.9 (11.4) cm** |

(VIO alone after one rigid fit to the ground truth; the rest through the
map's alignment.) Many more people change little: they stand still or keep
to their circles and lanes, so the map sees past them. The 32 and 64 crowds
come from `scenes/make_crowd_scene.py` (seeded groups, clear of the robot's
path). With 32 people indoors the VIO alone is pulled up to 2 m; the map
keeps it within centimetres, with or without wheels.

**Before and after the fusion fixes on these scenes.** The nodes before the
fusion fixes (visloc-rs a6a8ad1, same settings) give 1.4 (12.9) cm on the
party (17) and 1.8 (4.6) cm on the 32 spectators, against 1.1 (3.5) and
1.7 (4.0) cm now; the only difference is a start 13 cm off at the party. So
these scenes show that localization holds among many people, not the fixes'
effect, which shows where the odometry runs away or the start is weak (the
sections above).

**Over other crowds and repeated runs.** Two more layouts of each crowd
(`make_crowd_scene.py`, same settings, other seeds: 13 and 17 indoors with
32 people, 6 and 7 outdoors with 63-64), and the nodes replayed twice on
each (they run in real time, so runs differ; the offline camera-only run
gives the same numbers every time). People tracked online alongside
(`visloc_people_node`, YOLOX-nano):

| Crowd (seed) | no wheels (offline) | nodes, wheels fused: run 1 / run 2 | people: real / found / median error |
| --- | --- | --- | --- |
| indoors 32 (9) | 1.4 (7.4) cm | 1.1 (3.3) / 1.2 (3.1) cm | 99% / 42-43% / 14 cm |
| indoors 32 (13) | 1.4 (6.4) cm | 1.1 (4.0) / 1.1 (2.6) cm | 99% / 36% / 15 cm |
| indoors 32 (17) | 1.3 (5.1) cm | 1.1 (4.4) / 1.1 (4.4) cm | 100% / 42% / 15 cm |
| outdoors 64 (5) | 2.4 (9.7) cm | 1.8 (8.3) / 1.7 (4.1) cm | 84% / 37-38% / 28-29 cm |
| outdoors 64 (6) | 2.2 (5.9) cm | 1.8 (3.4) / 1.7 (3.5) cm | 78% / 38% / 29 cm |
| outdoors 63 (7) | 2.2 (6.0) cm | 1.8 (3.7) / 1.7 (3.6) cm | 83-85% / 31-32% / 28 cm |

Over the six crowds the error is 1.3-2.4 cm (max 5-10 cm) without wheels
and 1.1-1.8 cm (max 2.6-8.3 cm) with them; the 11.4 cm maximum in the table
above was one run (8.3 and 4.1 cm when repeated). The people's numbers move
by a few points between crowds and hardly between runs.

### Tracking the people in the map frame (first look)

The crosses in the GIFs are the people tracked from the camera while the
robot localizes, put where they stand in the map:

1. `yolox_track_demo` (YOLOX-S, ByteTrack) on camera 0: boxes with track IDs.
2. `objects_metric_offline` with the map-frame trajectory of the camera-only
   localization (`basalt_euroc_localize_demo --vio --vio-map-prior ...`,
   `trajectory_map.tum`) and the VIO's feature tracks: each box's foot where
   its bottom edge meets the ground (`visloc_objects::ground`), so in the
   map frame. New `--keep-head-cut` keeps boxes cut only by the top of the
   image: people close to the 0.57 m high camera lose their heads, not their
   feet.
3. `scripts/evaluate_people_tracking.py`: the feet in the ground truth's
   frame through the map's alignment, matched within 0.5 m to RNE's walkers.
   Recall counts walkers whose feet are in view (box at least 120 px tall,
   bottom inside the image).

| Run | feet placed | real people (precision) | walkers found (recall) | position error, median (p90) | tracks on one person |
| --- | --- | --- | --- | --- | --- |
| party indoors, 32 people | 1,333 | 100% | 42% | 17 (28) cm | 41% |
| parade crowd outdoors, 64 people | 8,162 | 77% | 47% | 26 (43) cm | 27% |

**Online: `visloc_people_node`** (ROS 2) does the same while the robot
localizes, placing people with `map_pose` as it comes. Replayed in real
time next to the VIO and map localization nodes, on its own core with
YOLOX-nano: 32 / 30 ms per image, 1 image dropped per run; placed people 99% /
84% real, 42% / 38% of walkers in view found, 14 / 29 cm median error
(indoors 32 / outdoors 64). The map pose stays at 1.2 (3.1) / 1.7 (3.7) cm.
The GIFs' crosses are this node's output.

A first look, not tuned. Where a person is placed, the place is right
indoors and mostly right outdoors, within 20-30 cm. About half the people in
view are found: in groups they hide each other, and the tracker's boxes
jump between neighbours, so most tracks do not stay on one person. Better
association in crowds (appearance, or the people's map positions) is the
next step.

**Who is missed, and the body's middle.** RNE's boxes ignore occlusion, so
"walkers in view" also counts people hidden behind others.
`evaluate_people_tracking.py` now also gives `recall_unoccluded`: only the
walkers at most half covered by nearer walkers' boxes, not cut by the
image's sides and (`--obstacle`) not behind the truck. Two thirds of the
walkers in view indoors and half outdoors are hidden; of the rest the node
found 87% indoors (crowd 9) but only 69% outdoors. Outdoors the missed ones
are mostly 4-9 m away and placed, but 0.5-1 m off. Their error is a bias,
not noise (a median over a track's last positions changes nothing): the
person is placed 10-28 cm too close, as the box's bottom is the front of
the feet and the walker's position is the middle of the body. The node now
puts people `body_radius_m` (0.15 m) further along the ray. Replayed once
each on the six crowds above:

| Crowd (seed) | real | found in view | found, not hidden | median (p90) error |
| --- | --- | --- | --- | --- |
| indoors 32 (9) | 99% → 99% | 42% → 49% | 87% → 87% | 14 (27) → 11 (24) cm |
| indoors 32 (13) | 99% → 97% | 36% → 41% | 75% → 75% | 15 (29) → 12 (27) cm |
| indoors 32 (17) | 100% → 99% | 42% → 53% | 74% → 73% | 15 (26) → 14 (29) cm |
| outdoors 64 (5) | 84% → 87% | 38% → 43% | 69% → 78% | 28 (44) → 21 (42) cm |
| outdoors 64 (6) | 78% → 81% | 38% → 42% | 71% → 75% | 29 (44) → 21 (40) cm |
| outdoors 63 (7) | 85% → 91% | 32% → 37% | 73% → 80% | 28 (44) → 22 (41) cm |

The map pose is unchanged (1.1-1.8 cm). A larger radius fits these walkers
a little better outdoors (0.25 m: 18 cm median), but 0.15 m is about half a
body's depth and not tuned to the simulator.

**People's IDs in the map.** ByteTrack's IDs are image tracks: in a group
they jump to a neighbour, end when the person is hidden, and a person seen
again on the next lap gets a new one. `visloc_people_node` now publishes an
ID per person in the map (`PeopleIds`): a placed person within 0.4 m of one
seen in the last 60 s (`reid_forget_s`), and not placed in this image,
keeps that person's ID; an image track keeps its person while within
0.6 m. `evaluate_people_tracking.py` adds the identity: `id_switches` (a
walker's nearest track changes between the images it is found in),
`ids_per_person` and `id_purity`. Replayed once each:

| Crowd (seed) | ID switches | IDs per person | purity |
| --- | --- | --- | --- |
| indoors 32 (9) | 50 → 29 | 2.8 → 1.7 | 77% → 83% |
| indoors 32 (13) | 49 → 39 | 2.7 → 2.0 | 76% → 78% |
| indoors 32 (17) | 64 → 40 | 3.0 → 2.0 | 81% → 75% |
| outdoors 64 (5) | 164 → 163 | 3.0 → 2.5 | 84% → 89% |
| outdoors 64 (6) | 136 → 131 | 2.3 → 2.1 | 80% → 87% |
| outdoors 63 (7) | 136 → 141 | 2.8 → 2.4 | 89% → 87% |

Indoors, people seen again on the next lap keep their ID: a third fewer
IDs per person and up to 40% fewer switches. Outdoors the switches stay:
the spectators stand 0.45-0.6 m apart, about as close as a person is
placed (21 cm median, 40 cm p90), so position alone cannot tell
neighbours apart; that needs appearance. Placement and localization are
unchanged.

### People walking just ahead, without wheels: reset from fixes at the robot's speed

On a4n (four people walking just ahead), the camera-only setting erred up
to 36 cm. Second by second:

1. **3.6-4.0 s, the VIO stalls.** The people ahead walk with the camera, and
   the VIO slows to 0.05 m/s against a true 0.40 (19 cm by 4.0 s).
2. **4.1-5.3 s, right fixes rejected.** Full fixes at 4.1 s (38 inliers),
   4.4 s (30) and 5.2 s (53) are right but fall outside the gate around the
   dragged prediction; meanwhile the VIO jumps (4.2 m/s at 4.3 s). The
   usual reset needs rejected fixes that agree *through the odometry
   between them*, which is exactly what is wrong, so it waits until 5.3 s.

**The fix (`OdomCorrectionConfig::reset_speed_m_s`, `speed_reset_after`).**
Rejected full fixes also agree when their map positions alone are
consistent with the robot's speed: each within `reset_speed_m_s` times the
time since the previous one, plus `agreement_m`, and the yaws within the
gate. With `speed_reset_after` 1, a single rejected full fix consistent at
that speed with the last accepted fix resets the correction to it, once a
full fix has been accepted since the start. Demo `--reset-speed 1.0
--speed-reset-after 1`; node `reset_speed_m_s` / `speed_reset_after`, on
in `profile:=dynamic_indoor` (1 m/s, 1).

Camera only (`--vio --vio-map-prior --init-warmup-s 3 --map-pose-needs-full
--fusion --fusion-max-speed 1.5`), RMSE (max), each run once:

| Run | before | reset at 1 m/s |
| --- | --- | --- |
| a4n, 4 people just ahead | 6.6 (35.8) cm | **3.0 (24.6) cm** |
| a4, the same, earlier walkers | 6.4 (29.7) cm | **4.6 (23.6) cm** |
| a2, 2 people just ahead | 10.9 (96.6) cm | **4.2 (43.0) cm** |
| party indoors, 32 / parade crowd outdoors, 64 | 1.4 (7.4) / 2.4 (9.7) cm | unchanged |
| c4s / q0 / q4 / q6 / truck without people | 1.1-2.1 cm | unchanged |

On a4n the correction now resets at 4.1 s instead of 5.3 s. What is left is
the stall before it (3.8-4.1 s), with no fix to correct it. Through the
nodes with the wheels fused nothing changes: a4n 1.5 (2.6), a2 1.2 (3.7),
a4 1.8 (9.4; 10.4 without the reset), party 1.1 (3.1), q0 1.1 (2.5),
parade crowd 1.9 (11.4), truck without people 1.7 (3.4) cm.

**On the way:**

- **Catching the stall in the VIO (negative).** The velocity change the IMU
  measures against the VIO's, over 0.3 s, separates nothing: on a4n the
  people jostle the VIO all along, so the mismatch is 0.6-0.8 m/s before the
  stall as well; only the 4.3 s jump stands out.
- **The guard.** A single-fix reset right at the start reset the outdoor
  run without people onto a noisy fix (3.4 -> 11.5 cm max); it now waits
  for one full fix accepted. Waiting for three instead kept a2 at 96.6 cm.

### People's boxes out of map matching (negative)

Feeding the tracked people back: `basalt_euroc_localize_demo
--query-mask-boxes FILE` drops the query keypoints inside people's boxes
before matching against the map (`--query-mask-refill` enlarges the
detector's budget by the masked share). Boxes from YOLOX-S (people, score
>= 0.3); camera-only setting (`--vio --vio-map-prior --init-warmup-s 3
--map-pose-needs-full --fusion --fusion-max-speed 1.5`), each run once:

| Run | no mask | whole boxes masked | + refill | middle half of each box masked |
| --- | --- | --- | --- | --- |
| party indoors, 32: RMSE (max), localized | 1.4 (7.4) cm, 71% | 1.4 (4.8) cm, 40% | 1.4 (4.8) cm, 40% | 1.3 (4.3) cm, 68% |
| parade crowd outdoors, 64 | 2.4 (9.7) cm, 47% | 2.3 (10.2) cm, 46% | 2.3 (10.2) cm, 46% | 2.3 (9.7) cm, 47% |
| a4n, 4 people just ahead | 6.6 (36) cm, 83% | 6.9 (36) cm, 70% | 6.9 (36) cm, 70% | 6.8 (36) cm, 81% |

- **Map matching already leaves the people out.** The map has no people, so
  their keypoints find no consistent landmarks and RANSAC drops them. 46% of
  the query keypoints indoors lie in people's boxes, and 40% of the inliers
  too. But a box is much wider than the person, and those inliers are the
  background between and behind people.
- **Masking whole boxes throws that background away:** the share of images
  localized falls from 71% to 40% indoors and from 83% to 70% on a4n, for no
  gain in accuracy. The refill adds few keypoints: the detector is limited
  by its quality level, not its budget.
- **Masking the middle of each box** is neutral within one run's spread.
- **a4n's 36 cm** comes from the VIO dragged while people hide the map
  (above), not from matching. Masking does not reach it.

So the tracked people are not fed back into the localization; the options
stay, off by default.

### Without wheels: the map prior, not a moving-track filter

The "VIO + map, no wheels" rows above are `basalt_euroc_localize_demo --vio`
alone. That is not the best that runs without wheels: feeding the map pose
back into the VIO (`--vio-map-prior`, the VIO node's `map_prior`) with the
output gate and the fusion's speed cap does most of the work. Each run once,
map pose RMSE (max):

| Run | `--vio` | + `--vio-map-prior --init-warmup-s 3` | + `--map-pose-needs-full --fusion --fusion-max-speed 1.5` |
| --- | --- | --- | --- |
| a4n (4 people just ahead, indoors) | 65.8 (333) cm | 7.4 (40) cm | **6.6 (36) cm** |
| a4 (the same, earlier walkers) | 70.2 (373) cm | 7.1 (31) cm | **6.4 (30) cm** |
| c4s (roles, indoors) | 2.1 (7.9) cm | 1.3 (3.4) cm | **1.1 (2.6) cm** |
| c4p (walkers on the floor) | 3.5 (14) cm | 1.4 (5.3) cm | **1.2 (3.9) cm** |
| truck scene (roles, outdoors) | 4.0 (31) cm | 17.8 (55) cm | **2.1 (6.7) cm** |
| truck route | 4.3 (31) cm | 2.3 (12.7) cm | **2.1 (6.3) cm** |

On the truck scene the map prior alone published a weak start 49 cm off
for 8 s; `--map-pose-needs-full` holds it back. So without wheels the map
keeps people from dragging the pose, except where people fill the view
just ahead (a4, a4n).

**What remains on a4n.** At 3.6 s the people ahead walk with the camera
and the VIO slows to 0.12-0.18 m/s against a true 0.40. From 3.9 s they hide
the map for 1.3 s (no fix), and at 4.2 s the VIO jumps at 3 m/s. The full
fixes at 4.1, 4.4 and 5.2 s are right but rejected against the dragged
prediction; the reset at 5.3 s brings it back. `--reset-after 2`,
`--weak-reset-after 3`, a cap of 0.8-1.0 m/s and
`--fusion-source-check-s 1` leave the 30-36 cm maximum as it is.

**A box-free moving-track filter does not help (negative).**
`--moving-track-filter` (`visloc_basalt::dynamic_objects::MovingTrackFilter`,
off by default) scores each track against the IMU-predicted pose, like the
box filter, and leaves out tracks far above the frame's 0.3 quantile. With
the defaults or looser thresholds (1-2 px, ratio 2-3, 1-2 strikes) it
changes no run by more than the spread, and a loose setting makes a4
diverge. The reason, from the walkers' true boxes on a4n: 63% of the
observations are on people, and their errors against the prediction are as
small as the background's (median 0.3 against 0.2 px). The VIO has already
moved with the people, so its own prediction cannot tell them apart. As an
upper bound, dropping every track inside the true boxes takes the VIO alone
on a4n from 60.5 to 15.2 cm (a4: 46.6 to 16.6 cm), but on c4s and c4p it
makes things slightly worse (3.1 to 4.0 cm, 5.2 to 7.2 cm). The existing
`vio_filter_outliers` changes nothing there either, and on a4 it diverges.

### The GIF at the top

```sh
# RNE example 113 with RNE_WALKER_SCENE=examples/113_drjohnson_euroc_export/scenes/truck_parade_crowd_big.walkers.toml
# (RNE PR #602), RNE_WALKER_COUNT=64; no wheels: basalt_euroc_localize_demo --vio --vio-map-prior
# --init-warmup-s 3 --map-pose-needs-full --fusion --fusion-max-speed 1.5 (WORK/nw/Lfus)
# and the current nodes replayed over DDS with profile:=dynamic_indoor
python3 scripts/make_crowd_localization_gif.py --query WORK/truck/crowd64 \
  --map WORK/truck/map_map --map-slam WORK/truck/map_slam/trajectory_online.tum --map-gt WORK/truck/map/gt_s.tum \
  --before WORK/nw/Lpfus/truck_crowd64/trajectory_map.tum --before-label "VIO + map prior, no wheels" \
  --before-short "no wheels" --after WORK/truck/e2e/crowd64_now/map_pose.tum \
  --fixes WORK/nw/Lpfus/truck_crowd64/per_frame.csv --boxes WORK/truck/crowd64/boxes.csv \
  --color-dir WORK/truck/crowd64/preview_rgb/cam0 --start-s 24 \
  --out docs/assets/crowd_localization_outdoor.gif
```

```sh
# Indoor GIF: RNE example 113, Dr Johnson, RNE_WALKER_SCENE=.../scenes/drjohnson_crowd.walkers.toml,
# RNE_WALKER_COUNT=32, RNE_START_WAYPOINT=2
python3 scripts/make_crowd_localization_gif.py --query WORK/rne/crowd32 --map WORK/rne/map_map \
  --map-slam WORK/rne/map_slam/trajectory_online.tum --map-gt WORK/rne/map/gt_s.tum \
  --before WORK/nw/Lpfus/rne_crowd32/trajectory_map.tum --before-label "VIO + map prior, no wheels" \
  --before-short "no wheels" --after WORK/rne/e2e/crowd32_now/map_pose.tum \
  --fixes WORK/nw/Lpfus/rne_crowd32/per_frame.csv --boxes WORK/rne/crowd32/boxes.csv \
  --color-dir WORK/rne/crowd32/preview_rgb/cam0 --start-s 2 --every 5 --window-m 4 \
  --out docs/assets/crowd_localization_indoor.gif
```

## Compute budget (towards a Jetson)

No Jetson here, so the budget was measured on this machine's Xeon
(2.3 GHz) by pinning `visloc_vio_node` and `visloc_map_localize_node`
together to fewer cores (`taskset`; the player on its own core), replaying
in **real time** (20 Hz stereo + 200 Hz IMU, 40 s episodes) and faster (2x,
3x: as on a CPU that much slower). Setting: the last row above (fusion,
source check, warm-up, map prior), `localize_every:=2`. One run each; a
repeat of one case differed by a run with dropped frames, so read single
rows with care.

| Cores, speed | VIO config | q0 | a4 | CPU (both nodes) | VIO frames dropped |
| --- | --- | --- | --- | --- | --- |
| 1 core, 1x | default | 1.1 (2.3) cm | 2.0 (12) | 0.6-0.75 core | 0-5 of 783 |
| 1 core, 2x | default | 1.7 (11) | 3.9 (27) | | 17-241 |
| 1 core, 3x | default | — | 11.6 (69) | | 197 |
| 1 core, 1x | light | — | 4.4 (75) | 0.5 core | 0 |
| 1 core, 2x | light | 1.1 (3.0) | 2.5 (42) | | 20-28 |
| 1 core, 3x | light | — | 8.5 (57) | | 99 |

- **One Xeon core keeps up in real time**, with about 0.6-0.75 of it
  busy (VIO about 70 %, map localization the rest) and 210 MB of memory
  (VIO 120 MB, map localization 90 MB with this 4,700-landmark map). 2-3
  cores (1x) gave the same numbers.
- **At 2x** (a CPU core half as fast; a Jetson Orin's Cortex-A78AE core at
  1.5-2.2 GHz is roughly there, an estimate, not measured) the default
  config drops up to a third of the VIO frames on q0 (busier images) but
  the map pose holds. The **light** VIO config
  (`optical_flow_detection_grid_size` 50 -> 70, about half the points;
  `vio_max_kfs` 7 -> 5; `configs/basalt/variants/official_euroc_ds/euroc_config_light.json`) holds both at 2x with few drops. **At 3x** both
  degrade.
- Not levers: `max_iterations:=2` (the VIO's time is not in its LM
  iterations) and `localize_every:=4` (no better at 2x).
- So: **two Orin cores for the two nodes** should hold real time with the
  default config, one core with the light one. A Jetson run is still
  needed to confirm it.

**A fault the budget runs found.** With the light config at 1x, the VIO
broke down on a4 (people ahead) and the node's map pose ended up 7.6 m off.
The correction of the VIO rejected every fix after it (322). The fusion,
gating fixes only on its own prediction, never took one again once it was
more than 15 cm off, though the wheels were fine. The fusion now restarts
from `reset_after` (3) consecutive fixes it rejected that move as one
odometry did between them, as the correction resets. Same run: 757.7 cm
-> **4.4 cm**; the unit test (no fixes for 2 s while the VIO runs off):
1.04 m -> under 5 cm. Not repeated with the default config: a4 1x went
from 3.6 to 2.0 cm, q0 1.1 both.

## Not yet measured

- The Gazebo actors and masks: not started.
- **Detector cost on a Jetson:** needs hardware (on a Xeon core: above).
- **The nodes on a Jetson:** estimated above from a slowed Xeon only.
- **A map made mostly of people** (a crowded hall while it was mapped): six standing people were measured above.

## Targets (proposed with Phase 0)

On the walking sequences, against the Phase 0 tables:

- single image: fixes more than 10 cm off down by at least half, losing at
  most a tenth of the good fixes;
- with an odometry: no fix more than 10 cm off used, walking_rpy's map pose
  under 5 cm RMSE, the control unchanged;
- under 1 ms added per localized image.

## Reproduce

```bash
D=/data/tum   # rgbd_dataset_freiburg3_{sitting,walking}_*
W=/work
cargo build --release --example basalt_euroc_localize_demo
cargo build --release --features image-io --example tum_rgbd_save_map
# Map: sitting_xyz + sitting_halfsphere, concatenated (rgb.txt, depth.txt and
# groundtruth.txt merged and sorted by stamp; rgb/ and depth/ linked).
target/release/examples/tum_rgbd_save_map --seq-dir $W/tum_combined/sitting_moving \
  --trajectory $W/tum_combined/sitting_moving/groundtruth.txt --out $W/maps/sitting_moving \
  --keep-world --keyframe-m 0.02 --keyframe-deg 2 \
  --fx 535.4 --fy 539.2 --cx 320.1 --cy 247.6 --k1 0 --k2 0 --p1 0 --p2 0 --k3 0
Q="--ratio none --max-hamming 60 --min-inliers 20 --threads 4"
for s in sitting_static walking_static walking_xyz walking_halfsphere walking_rpy; do
  python3 scripts/tum_rgbd_to_euroc.py --seq-dir $D/rgbd_dataset_freiburg3_$s --out $W/tum/$s
  # Single image
  target/release/examples/basalt_euroc_localize_demo --map $W/maps/sitting_moving \
    --euroc-dir $W/tum/$s --out-dir $W/q/sm_$s $Q --diagnostics $W/q/sm_$s/diagnostics.csv
  python3 scripts/eval_dynamic_localization.py \
    --gt $D/rgbd_dataset_freiburg3_$s/groundtruth.txt --label $s $W/q/sm_$s
  # With a drifting odometry, seeds 1-3
  for seed in 1 2 3; do
    python3 scripts/synth_drift_odometry.py --gt $D/rgbd_dataset_freiburg3_$s/groundtruth.txt \
      --out $W/odom/$s.seed$seed.tum --seed $seed
    target/release/examples/basalt_euroc_localize_demo --map $W/maps/sitting_moving \
      --euroc-dir $W/tum/$s --out-dir $W/q/od${seed}_$s $Q \
      --odometry $W/odom/$s.seed$seed.tum --localize-every 3 \
      --diagnostics $W/q/od${seed}_$s/diagnostics.csv
    python3 scripts/eval_dynamic_localization.py \
      --gt $D/rgbd_dataset_freiburg3_$s/groundtruth.txt --label "$s s$seed" $W/q/od${seed}_$s
  done
done
```

### Bonn

Data from `www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/` (intrinsics
from that page: fx 542.822841, fy 542.576870, cx 315.593520, cy 237.756098,
distortion 0.039903, −0.099343, −0.000730, −0.000144, 0).

| Archive | SHA-256 |
| --- | --- |
| `rgbd_bonn_static.zip` | `6920c6ef01593446915c82189eb0e0eb8e62a3fdb3b3d8ae46e1966fab9a5bb2` |
| `rgbd_bonn_static_close_far.zip` | `a9fa11127385728c167df64eae8dd36609f61c1cff4a3d9f2b9af79579677ce2` |
| `rgbd_bonn_crowd.zip` | `76b30c86e4ccb78ab668dd427dab696faef4885633dba436bc391b3a8142df70` |
| `rgbd_bonn_crowd2.zip` | `e751ca1b64165f3789d1c396d5c5c3d25e7ceb49cab01fad9ec87993f6244840` |
| `rgbd_bonn_person_tracking.zip` | `a4810fd91ef2ea1d630b53fe0df5d76144c1b18d86ca91fb3a035debd0c9c5f5` |
| `rgbd_bonn_moving_obstructing_box.zip` | `d0fc8c33d896b6a4c4a506508f44ddec63bf7dc37c8f58524826cbca1bbba689` |
| `rgbd_bonn_removing_obstructing_box.zip` | `1dfedd7516b4ce25a7598dcc67f27178377d6ef48353d597750890d671a2a132` |

```bash
B=/data/bonn   # rgbd_bonn_*
K="--fx 542.822841 --fy 542.576870 --cx 315.593520 --cy 237.756098"
# Camera in the marker frame, from the two static sequences (needs numpy, OpenCV)
python3 scripts/rgbd_hand_eye.py --seq-dir $B/rgbd_bonn_static_close_far $B/rgbd_bonn_static \
  $K --dist 0.039903,-0.099343,-0.000730,-0.000144,0 --gap 8 --offsets-ms=0:10:10 --max-pairs 200
X=-0.00933,0.10053,-0.02389,-0.125559,0.882537,-0.450645,0.047777
for s in static static_close_far crowd crowd2 person_tracking moving_obstructing_box \
    removing_obstructing_box; do
  python3 scripts/rgbd_hand_eye.py --seq-dir $B/rgbd_bonn_$s $K --apply=$X --out-trajectory $W/bonn/$s.cam.tum
done
# Map: static (first 337 s, where depth exists) + static_close_far, concatenated
# as for TUM, along the camera ground truth
target/release/examples/tum_rgbd_save_map --seq-dir $W/bonn_seq/static_both \
  --trajectory $W/bonn/static_both.cam.tum --out $W/maps/bonn_both --keep-world \
  --match-radius-px 8 --track-keyframes 10 --keyframe-m 0.05 --keyframe-deg 5 \
  $K --k1 0.039903 --k2 -0.099343 --p1 -0.000730 --p2 -0.000144 --k3 0
# Queries as for TUM, scored with --gt $W/bonn/$s.cam.tum --wrong-cm 15
```
