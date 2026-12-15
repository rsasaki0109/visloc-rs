# LaMAria: batch visual-inertial bundle adjustment

The refined Basalt VIO still drifts slowly in heading and scale
([`lamaria_drift_analysis.md`](lamaria_drift_analysis.md)). Its sliding
window only sees short KLT tracks: on sequence_1_19, half of the tracks
last one frame and 90 % at most six, and an established track dies with a
probability of 10 % per frame. Points that stay in view for tens of seconds
are therefore re-detected as new landmarks many times, and nothing ties
keyframes more than a few seconds apart together.

[`scripts/lamaria_batch_ba.py`](../scripts/lamaria_batch_ba.py) refines the
VIO trajectory afterwards with one batch optimization over the whole
sequence. It uses no ground truth.

The sections below follow the development in order. The current pipeline and
its results on ten training sequences are in [Two sequences per
track](#two-sequences-per-track) (mean 74.64 over the five sequences it was
developed on, 54.34 over all ten), the commands in [Usage](#usage). Run on
windows of the latest 240 s as the data comes in, then once more over the
whole recording, it reaches 59.70 (see [Online, then one batch
pass](#online-then-one-batch-pass)). From Basalt's default VIO, causal and
within 4 cores, with a wider epipolar band for the matching, it averages
60.54, and 61.19 with the batch pass after the recording (see [Matching
guided by a drifting VIO](#matching-guided-by-a-drifting-vio)). With the gyro
bias random walk loosened in the first minutes of a recording (day tracks),
it averages 61.40 online and **64.35** with the pass (its random walk ten
times looser), above GroundedSLAM's 62.3 on the leaderboard (see [The first
minutes, online](#the-first-minutes-online)).

## Method

1. **Keyframes.** Every 10th frame of the VIO trajectory (2 Hz).
2. **Features.** SIFT on both cameras (OpenCV, 1,500 per image, contrast
   threshold 0.01).
3. **Matching.** Each keyframe is matched against the keyframes 1, 2, 3, 4,
   6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192 and 256 steps later (0.5 to
   128 s), within and across the two cameras, if their optical axes differ
   by less than 75° and the VIO puts them less than 200 m apart (see
   [Matches further apart](#matches-further-apart)). A
   candidate must lie within an epipolar band around the VIO's relative pose:
   2 px plus 0.1 px per keyframe step, at most 6 px. The descriptor ratio
   test (0.8) and a mutual check run among those candidates.
4. **Tracks.** Connected components of the match graph. Components with two
   features in one image are dropped. Each track is triangulated with the
   VIO poses (midpoint). Observations more than 4 px off are dropped, and the
   triangulation angle must reach 1°.
5. **Solve.** Levenberg-Marquardt over:
   - every keyframe's pose, velocity and IMU biases, with GTSAM's
     preintegrated IMU factor between consecutive keyframes (the
     calibration's noise densities);
   - every landmark, with Huber reprojection terms (σ 1 px, threshold 2 px);
   - each camera's IMU-camera rotation, one per eighth of the sequence (see
     [During a recording](#during-a-recording)).

   The landmarks are eliminated by the Schur complement. A landmark keeps
   its observations within 64 keyframes of its first one (`--band`), so the
   reduced system is banded and is factored by LAPACK's banded Cholesky.
   The second solve of the pipeline keeps all of them (see
   [Revisits](#revisits)).
   The camera rotations form a dense border. A prior on the first pose fixes
   the gauge.

   Each iteration first drops the observations more than 10 px off, then
   the landmarks left with a single observation. A landmark's damping is its
   Hessian diagonal floored at 1 % of its largest entry. Without both, a
   landmark seen with little parallax could take a step of hundreds of
   metres, and every damped step of an iteration raised the cost.

   From the 8th iteration on the threshold tightens to 3 px. By then the
   solution has settled and the median error is about 0.3 px, so an
   observation still 3 px off is almost always a wrong match. Huber alone
   lets each such observation pull like a 2 px residual; the 1–2 % of them
   bend the trajectory against the IMU (see [Results](#results)).

   A solve runs at most 60 iterations (`--iterations`) and stops earlier
   once an iteration lowers the cost by less than 1e-7 of it (`--rel-tol`);
   see [Iterations](#iterations).
6. **Output.** The VIO's per-frame trajectory, each frame moved by the
   correction of the surrounding keyframes (interpolated).
7. **Revisits (optional).** `loops` matches places visited again, and
   `loop-correct` turns those matches into relative poses for a pose graph
   over the solved keyframes. A second `solve` then starts from the
   corrected trajectory and adds the revisit matches (see
   [Revisits](#revisits)).

## The IMU-camera rotation of each camera

The batch problem observes each camera's rotation relative to the IMU.

### Device 1WM09370081264

On sequence_1_19 only cam0 is off:

| Estimate | cam0 (in the IMU frame) | cam1 |
|---|---|---:|
| Batch BA, first 75 s | 0.60° | 0.03° |
| Batch BA, whole sequence | [0.49, −0.26, 0.17]° (0.58°) | 0.04° |
| Gyroscope vs pseudo-GT, cam0 ([device table](lamaria_drift_analysis.md#per-device-refinement)) | [0.57, −0.29, 0.37]° (0.74°) | — |

The device table measured the cam0 rotation against the pseudo-GT, which is
given in the cam0 frame. It then rotated the whole rig, which also turned
cam1 by 0.74°. That explains why the table's rotation "overshoots" on this
device.

With cam0's rotation set to the BA estimate, the VIO alone gives these
results on sequence_1_19:

| Metric | Factory rotation | Corrected cam0 |
|---|---:|---:|
| Pose recall at 1 m | 76.3 % | 85.4 % |
| Sim(3) RMSE against the pseudo-GT | 0.88 m | 0.78 m |
| CP Score | 71.96 | 71.25 (14 control points) |

### Device 1WM093701G1276

On sequence_2_11, three 75 s windows each estimate about
[0.14, 0.13, −0.03]° (0.19°) in the IMU frame, for both cameras. The two
cameras agree to within 0.05–0.08°. The device table applies 0.36°.

### During a recording

The rotations also change while the glasses are worn. `--ext-segments 8`
(the default) estimates each camera's rotation separately in eight equal
time segments of the keyframes (2–4 min each), with a prior of 0.05°
(`--ext-seg-sigma`) on the change between consecutive segments. On
1WM093701G1276 both cameras then turn together relative to the IMU, by
about 0.1° over a recording. On 1WM09370081264 the segments stay within
0.02–0.05° of each other:

| Sequence | Device | Range of the common rotation | Correlation of the two cameras |
|---|---|---:|---:|
| sequence_1_19 | 1WM09370081264 | 0.05° (y) | 0.65 |
| sequence_1_20 | 1WM09370081264 | 0.02° (z) | 0.34 |
| sequence_2_11 | 1WM093701G1276 | 0.11° (y) | 0.94 |
| sequence_3_17 | 1WM093701G1276 | 0.09° (y) | 0.97 |
| sequence_4_10 | 1WM093701G1276 | 0.09° (x) | 0.97 |
| sequence_5_11 | 1WM093701G1276 | 0.10° (y) | 0.90 |

The common rotation is the mean of the two cameras' segment estimates, in
the IMU frame. The range is that of its component that varies most, and the
correlation is that of the two cameras' estimates in that component.

The number of segments matters little between four and eight. With the
prior scaled to the same smoothness per unit of time (0.07° for four
segments, 0.035° for sixteen), the first solve scores:

| Sequence | One rotation | 4 segments | 8 segments | 16 segments |
|---|---:|---:|---:|---:|
| sequence_2_11 | 68.88 | **71.84** | 71.18 | 69.97 |
| sequence_3_17 | 50.32 | 59.57 | **60.25** | 59.23 |
| sequence_5_11 | **59.81** | 56.83 | 56.22 | |

## Results

Official evaluator, one training sequence per track, plus sequence_1_20, a
second Short sequence of the device of sequence_1_19. The VIO and mapper
columns are the per-device-refined runs of
[`lamaria_drift_analysis.md`](lamaria_drift_analysis.md#with-the-online-mapper);
on sequence_1_20 the VIO has only the per-device time alignment, and there is
no mapper run. The batch BA starts from that VIO trajectory and uses the
factory camera rig. On sequence_4_10 the VIO is the low-light configuration
(0.5 px KLT threshold) and the BA's SIFT runs on CLAHE-equalized images. The
first version of the solver had neither the outlier rejection nor the
landmark damping floor; the 10 px column has both but keeps 10 px to the end;
the 3 px column also tightens it to 3 px from the 8th iteration on (see
[Method](#method)). The last column also estimates the camera
rotations in eight time segments (see [During a
recording](#during-a-recording)).

| Sequence | Track | Device | VIO | VIO + mapper | Batch BA, first version | Batch BA, 10 px | Batch BA, 3 px | Batch BA |
|---|---|---|---:|---:|---:|---:|---:|---:|
| sequence_1_19 | Short | 1WM09370081264 | 71.96 | 68.54 | 83.96 | 83.02 | 80.63 | **86.53** |
| sequence_2_11 | Medium | 1WM093701G1276 | 49.68 | 55.51 | 52.29 | 61.03 | 68.88 | **71.18** |
| sequence_3_17 | Long | 1WM093701G1276 | 50.06 | 46.68 | 49.59 | 50.14 | 50.32 | **60.25** |
| sequence_4_10 | Low light | 1WM093701G1276 | 39.00 | 36.65 | 44.28 | 45.79 | 47.43 | **47.65** |
| sequence_5_11 | Moving platform | 1WM093701G1276 | 43.14 | 49.84 | 55.70 | 59.06 | **59.81** | 56.22 |
| **Mean of the five tracks** | | | 50.77 | 51.44 | 57.16 | 59.81 | 61.41 | **64.36** |
| sequence_1_20 | Short | 1WM09370081264 | 38.10 | | 43.48 | 43.39 | 44.43 (**76.13** with `--modes yaw`, see [below](#slow-heading-drift)) | 44.41 |

The 3 px stage drops 1–2 % of the observations (11,400 of 874,000 on
sequence_2_11). The IMU then fits better: on sequence_2_11 the whitened
residual per factor falls from 1.61 to 0.91 for the position and from 6.60
to 4.94 for the velocity, and the fitted scale drift from +2.8 % to +1.8 %.
The trajectory improves on every sequence with pseudo-GT (table below); the
CP Score of sequence_1_19 falls by 2.4 even so, its CP errors growing from
0.33 to 0.37 m at the median, where the score falls steeply.

The eight rotation segments act on the slow drift, not on the local
accuracy. The RMSE of 60 s segments stays the same (table below), while the
Sim(3) RMSE falls on four of the five sequences with pseudo-GT: on
sequence_3_17 from 1.97 to 1.31 m, and its pose recall at 1 m rises from
17.0 % to 56.0 %. The fitted scale drift falls from +2.3 % to +1.4 % on
sequence_3_17 and from +1.9 % to +1.4 % on sequence_2_11 (drift table
below). sequence_5_11 loses 3.6 points: most of its CP errors grow by
0.1–0.6 m (1.09 → 1.23 m at the median, in a 2D similarity fit).

The same runs against the pseudo-GT:

| Sequence | Metric | VIO | VIO + mapper | Batch BA, 10 px | Batch BA, 3 px | Batch BA |
|---|---|---:|---:|---:|---:|---:|
| sequence_1_19 | Pose recall at 1 m | 76.3 % | 60.6 % | 91.5 % | 91.7 % | **94.0 %** |
| sequence_1_19 | Sim(3) RMSE | 0.88 m | 0.96 m | 0.55 m | 0.55 m | **0.44 m** |
| sequence_2_11 | Pose recall at 1 m | 30.9 % | 39.4 % | 51.3 % | 70.2 % | **76.8 %** |
| sequence_2_11 | Sim(3) RMSE | 2.31 m | 1.92 m | 1.51 m | 1.01 m | **0.87 m** |
| sequence_3_17 | Pose recall at 1 m | 24.7 % | 21.7 % | 16.3 % | 17.0 % | **56.0 %** |
| sequence_3_17 | Sim(3) RMSE | 2.07 m | 2.48 m | 2.02 m | 1.97 m | **1.31 m** |
| sequence_4_10 | Pose recall at 1 m | 14.1 % | | 19.3 % | **21.5 %** | 20.9 % |
| sequence_4_10 | Sim(3) RMSE | 3.11 m | | 2.36 m | 2.11 m | **2.05 m** |
| the four above | RMSE of 60 s segments, each Sim(3)-aligned | 0.151 / 0.264 / 0.182 / 0.381 m | | 0.127 / 0.206 / 0.147 / 0.336 m | 0.125 / 0.169 / 0.141 / 0.315 m | 0.125 / 0.169 / 0.141 / 0.317 m |
| sequence_1_20 | Pose recall at 1 m | 3.8 % | | 11.8 % | 14.4 % (**100 %** with `--modes yaw`) | 16.4 % |
| sequence_1_20 | Sim(3) RMSE | 3.03 m | | 2.41 m | **2.31 m** | 2.35 m |

On sequence_5_11 (no pseudo-GT) the BA brings AA2976 from 0.94 m (VIO) to
0.07 m and the fitted scale drift (without PB2) from −5.4 % to −2.5 %. PB2,
the only CP before the funicular ride, stays 19 m off.

The batch BA is the most accurate locally on every sequence with pseudo-GT.
The slow drift that remains, fitted to the CP residuals as a heading and a
scale drift linear in time:

| Sequence | Heading drift, 10 px | Scale drift, 10 px | Heading drift, 3 px | Scale drift, 3 px | Heading drift | Scale drift |
|---|---:|---:|---:|---:|---:|---:|
| sequence_1_19 | −0.14° | −0.6 % | −0.30° | −0.6 % | −0.19° | −0.5 % |
| sequence_2_11 | −0.34° | +2.8 % | −0.47° | +1.9 % | −0.50° | +1.4 % |
| sequence_3_17 | +0.82° | +2.3 % | +0.81° | +2.3 % | +0.48° | +1.4 % |
| sequence_4_10 | −0.58° | +4.0 % | −0.92° | +3.6 % | −0.86° | +3.5 % |
| sequence_5_11 (without PB2) | −0.35° | −2.5 % | −0.22° | −2.3 % | +0.25° | −2.4 % |

The sequences of 1WM093701G1276 keep 1.4–3.5 % of scale drift (2–4 % with
one rotation per camera), and their local scale (Sim(3) fits in 60 s
windows) varies by ±2–4 %, against ±1 % on sequence_1_19. Their IMU factors
also fit worse: the whitened position residual per factor is 1.6–1.8,
against 0.4–0.5 on 1WM09370081264 (10 px solve). These do not remove it
(sequence_2_11, 10 px, one rotation per camera, CP Score 61.03):

| Change | CP Score | Note |
|---|---:|---|
| Accelerometer y axis ×1.03 / ×0.97 | 60.40 / 56.48 | The IMU cost nearly doubles (20,600 → 39,100 / 36,700): the BA pins each axis' scale to well under 1 % |
| Accelerometer delayed by −2 / +2 ms | 61.14 / 61.14 | Final cost +1,100 / −90 |
| Accelerometer bias random walk ×10 | 60.49 | |
| IMU noise densities ×2 | 58.02 | |
| Keyframes at 4 Hz (every 5th frame), matches and band up to 128 keyframes | 60.05 | Scale drift +2.8 → +1.8 %, heading drift −0.35 → −0.02°, IMU position residual 1.61 → 0.75; the CPs of the first half gain what those of the second half lose |
| Camera translations estimated too (prior 1 cm) | 60.21 | They move by 2–4 mm; the scale stays (1.026 against the pseudo-GT) |
| Vertical Earth rotation in the IMU factors (`--omega-coriolis`) | 60.99 | The gyro bias absorbed it already |
| Cross-camera matches left out | 64.89 | With the first rotation prior loose as well, −2.2 on sequence_1_19, −2.0 on sequence_4_10 and −7.9 on sequence_5_11 against the 10 px solve; the stereo constraints carry sequence_5_11's funicular ride |

A fit of the accelerometer against the pseudo-GT's second differences had
suggested a y scale of 0.97 on this device; the BA rules that out. The
camera exposure does not explain the local scale either: it correlates
weakly with it on sequence_2_11 (−0.33), and on sequence_4_10 the exposure
stays at 14 ms while the local scale varies by ±7 %.

The IMU is not what shrinks the trajectory. With the BA's rotations fixed and
its positions replaced by the pseudo-GT's (aligned rigidly per 60 s window),
the scale the preintegrated IMU prefers is 1.006 ± 0.004 on sequence_2_11
(window to window ±1.7 %). The BA instead keeps the global scale of its
starting point, like its heading drift: the VIO is 2.4 % short against the
pseudo-GT, the BA 2.7 %, and a start stretched by 2.5 % ends 0.9 % short at a
slightly lower cost (229,625 against 229,821, with the first rotation prior
loose, see [below](#the-first-keyframes-rotation-prior)). The scale is a weak
direction of the objective; within a 60 s window the IMU constrains it to
only about ±1.7 %.

### Where the scale drift comes from

The scale drift of sequence_2_11 is the BA's own. In Sim(3) fits of 60 s
windows against the pseudo-GT, the VIO's local scale has no trend, the BA's
grows by 2.5 % per 1,000 s, and a solve started at the pseudo-GT drifts as
much: the objective prefers the drift. Changing one ingredient at a time
(eight segments unless noted):

| Run on sequence_2_11 | CP Score | Local scale, trend per 1,000 s |
|---|---:|---:|
| VIO | 49.68 | −0.3 % |
| Batch BA | 71.18 | +2.5 % |
| Started at the pseudo-GT (one rotation per camera, 10 px; diagnosis only) | 54.46 | +2.5 % |
| cam0 only | 64.75 | +2.9 % |
| cam1 only | 60.55 | +3.1 % |
| Cross-camera matches left out | **72.70** | +1.7 % |
| Matches at most 16 keyframes (8 s) apart | 68.19 | +1.7 % |
| IMU noise densities ×0.5 | 66.66 | +3.3 % |
| Intrinsics (fx, fy, cx, cy, k1, k2) estimated per segment too | 66.60 | **+1.2 %** |
| Intrinsics estimated once per camera (one rotation per camera) | 62.19 | +2.3 % |

Each camera alone drifts, so the rig does not cause it. Leaving out the
cross-camera matches or the long matches takes a third of it away, but
neither removes it. The solve leaves a small radial residual on
1WM093701G1276: observations lie 0.02–0.04 px further out than their
projections at 150–300 px from the principal point, on both cameras, against
at most 0.02 px inwards on 1WM09370081264. Estimating the intrinsics finds a
focal length 0.1–0.3 % longer and k1 ≈ +0.002 on both cameras of
1WM093701G1276 (−0.1 % and 0 on sequence_1_19), but that reduces the drift
only when the intrinsics may change per segment, and it costs points either
way.

The radial residual grows with the SIFT keypoint size, on both devices. At
200–250 px from the principal point (about 45° off axis, where the pinhole
image stretches fastest radially), by keypoint octave:

| Sequence | Octave −1 (upsampled) | Octave 0 | Octave 1 | Octave 2 |
|---|---:|---:|---:|---:|
| sequence_2_11 | +0.024 px | +0.038 px | +0.058 px | +0.075 px |
| sequence_1_19 | −0.007 px | −0.001 px | +0.012 px | +0.051 px |

Only the offset common to all octaves differs between the devices. Moving
every keypoint by its octave's and radius's mean residual (a table from the
first solve) leaves the local scale trend of
sequence_2_11 at +2.55 % per 1,000 s (+2.53 % with three times the
correction; CP Score 71.75 and 68.01), and keeping only matches between
keypoints of similar size raises it (+3.22 % within a size ratio of 1.25,
+2.82 % within 1.5). Neither the detector nor the residual distortion drives
the drift.

The ratio of the image's angular scale to the gyroscope's does. Changing the
focal lengths linearly over the recording (the mean unchanged; first solve,
eight segments) moves the trend in proportion:

| Focal length change from the first to the last segment | CP Score | Pose recall at 1 m | Local scale trend per 1,000 s |
|---|---:|---:|---:|
| −0.4 % | 63.42 | 55.8 % | +3.80 % |
| 0 (the calibration) | 71.18 | 76.8 % | +2.48 % |
| +0.4 % | **74.93** | **84.5 %** | +1.32 % |
| +1.2 % | 70.59 | 81.5 % | (fitted scale drift −1.2 %) |

Without outlier rejection, so that every run keeps the same observations,
the objective itself is lowest near +0.4 %: final costs 256,222 (−0.4 %),
254,336 (0), 253,950 (+0.4 %) and 255,206 (+0.8 %). Scaling the gyroscope
instead changes the scale drift alike but turns the heading: a gyroscope
scale from 1.003 to 0.997 over the recording raises the trend to +3.78 %
(CP Score 65.82), the opposite to +1.73 % (60.37, heading drift +0.21°). A
constant gyroscope scale of 1.003 gives 72.79 (pose recall 83.2 %) at a much
higher cost (190,737 against 181,127; the rotation residual per factor goes
from 7.6 to 13.4), so the gyroscope's own scale is right.

The same +0.4 % does not suit every sequence (first solve):

| Sequence | Device | Calibration | Focal length +0.4 % over the recording |
|---|---|---:|---:|
| sequence_1_19 | 1WM09370081264 | **86.53** | 81.24 |
| sequence_2_11 | 1WM093701G1276 | 71.18 | **74.93** |
| sequence_4_10 | 1WM093701G1276 | 47.65 | **50.97** |
| sequence_5_11 | 1WM093701G1276 | **56.22** | 51.27 |
| sequence_1_20 | 1WM09370081264 | 44.41 | **45.29** |

`--est-focal` estimates the focal lengths instead: one scale per camera and
time segment, next to its rotation, with priors on its change between
segments (0.05 %, `--focal-seg-sigma`) and on its value (1 %). The fit
improves on both sides: on sequence_2_11 the reprojection cost falls from
164,733 to 160,559 and the IMU cost from 16,386 to 15,489, and the IMU
position, velocity and rotation residuals per factor all shrink. The
estimates are consistent by device and conditions, which suggests the
temperature:

| Sequence | Device | Conditions | Focal length against the calibration, cam0 / cam1 (mean of the segments) | First and last segment, cam0 |
|---|---|---|---:|---:|
| sequence_1_19 | 1WM09370081264 | day | −0.11 % / −0.08 % | −0.15 % .. −0.15 % |
| sequence_1_20 | 1WM09370081264 | day | −0.11 % / −0.06 % | −0.13 % .. −0.10 % |
| sequence_2_11 | 1WM093701G1276 | day | +0.34 % / +0.26 % | +0.18 % .. +0.36 % |
| sequence_3_17 | 1WM093701G1276 | day | +0.41 % / +0.37 % | +0.32 % .. +0.45 % |
| sequence_4_10 | 1WM093701G1276 | night | −0.04 % / −0.04 % | −0.08 % .. +0.01 % |
| sequence_5_11 | 1WM093701G1276 | day, funicular | +0.57 % / +0.53 % | +0.41 % .. +0.59 % |

The pipeline with the revisits (first solve, `loop-correct`, second solve,
each with `--est-focal`):

| Sequence | First solve | `--est-focal` | Pipeline | `--est-focal` | Pose recall at 1 m, pipeline / `--est-focal` |
|---|---:|---:|---:|---:|---:|
| sequence_1_19 | **86.53** | 83.28 | 87.22 | | 96.5 % / |
| sequence_2_11 | **71.18** | 68.74 | 77.31 | **77.72** | 75.8 % / **94.1 %** |
| sequence_3_17 | 60.25 | **65.96** | 60.00 | **66.16** | 55.5 % / **63.4 %** |
| sequence_4_10 | 47.65 | **48.86** | 49.52 | **50.75** | 24.1 % / **25.8 %** |
| sequence_5_11 | **56.22** | 46.96 | **57.15** | 48.02 | |
| sequence_1_20 | 44.41 | **46.18** | 43.41 | **44.79** | 12.7 % / **14.1 %** |

On the moving platform the estimate goes wrong: there the IMU feels the
funicular, which the scene inside the car does not show, and the focal
lengths absorb the conflict (the fitted scale drift grows from −6.5 % to
−8.6 %). Pinning the mean of each camera's scales to the calibration
(`--focal-mean-sigma 0.00001`) does not save it (48.14).

Elsewhere the mean is what helps: with it pinned, sequence_3_17's first solve
scores 56.49, against 65.96 with the focal lengths estimated and 60.25 with
the calibration's.

### Keypoint size

A SIFT keypoint detected at a coarser scale is located less precisely. The
residuals of the first solve (robust spread, 1.4826 × MAD of the x residual)
by keypoint octave:

| Sequence | Octave −1 (2.7 px) | Octave 0 (4.8 px) | Octave 1 (9.3 px) | Octave 2 (18 px) | Octave 3 (37 px) |
|---|---:|---:|---:|---:|---:|
| sequence_1_19 | 0.19 px | 0.23 px | 0.32 px | 0.49 px | 0.59 px |
| sequence_2_11 | 0.24 px | 0.30 px | 0.40 px | 0.51 px | 0.59 px |
| sequence_4_10 | 0.42 px | 0.43 px | 0.51 px | 0.60 px | 0.66 px |

About ×1.27 per octave, that is σ ∝ size^0.35, except at the finest scale in
low light, where noise dominates. `--sigma-size 2.7 --sigma-size-pow 0.35`
gives each observation σ = 1 px × max(1, size / 2.7 px)^0.35 (first solve):

| Sequence | σ = 1 px | σ by keypoint size |
|---|---:|---:|
| sequence_1_19 | 86.53 | **87.46** |
| sequence_2_11 | 71.18 | **72.57** |
| sequence_3_17 | **60.25** | 60.09 |
| sequence_4_10 | **47.65** | 46.65 |
| sequence_5_11 | 56.22 | **56.54** |
| **Mean of the five tracks** | 64.36 | **64.66** |
| sequence_1_20 | 44.41 | **44.94** |

### Low light: features after denoising

On sequence_4_10 the BA keeps 191 observations per keyframe, against 360–500
on the other sequences, and its 60 s segments are twice as far off (0.32 m
RMSE). The images are dark (median grey level 10–30) and noisy at gain 15,
and the CLAHE equalization amplifies the noise: half the matches between
consecutive keyframes of the other sequences survive (137 instead of 259–362
per image pair), and 72 % of the keypoints come from the upsampled octave,
where the residuals are no smaller than one octave up (0.42 px MAD on
sequence_4_10, against 0.24 px on sequence_2_11).

Non-local means denoising (OpenCV, h = 7) before the equalization
(`features --denoise 7`) leaves fewer keypoints, but the ones that match agree
with the IMU. Each variant below runs features, matching and a solve on one
200 s window of keyframes; the RMSE is that of a Sim(3) fit to the pseudo-GT
over the window, and the IMU column the whitened position residual per
factor:

| Variant | Keypoints per image | Observations | RMSE, keyframes 1000–1400 | IMU | RMSE, 200–600 | RMSE, 2200–2600 |
|---|---:|---:|---:|---:|---:|---:|
| CLAHE (the default for low light) | 1,500 | 87,593 | 0.890 m | 2.09 | 0.706 m | **0.440 m** |
| No equalization | 1,403 | 81,460 | 0.809 m | 1.80 | | |
| CLAHE, clip limit 1.5 instead of 3 | 1,500 | 85,757 | 0.904 m | 2.27 | | |
| Gaussian blur (σ 1 px) before CLAHE | 1,500 | 95,751 | 0.889 m | 2.20 | | |
| 3,000 keypoints | 3,000 | 127,258 | 0.864 m | 4.58 | | |
| Non-local means, h = 4 | 1,083 | 82,983 | 0.476 m | 1.16 | | |
| Non-local means, h = 7 | 679 | 62,415 | **0.399 m** | 0.69 | **0.462 m** | 0.471 m |
| Non-local means, h = 10 | 508 | 50,101 | 0.428 m | 0.43 | | |
| Non-local means, h = 7, contrast threshold 0.005 | 1,326 | 74,238 | 0.900 m | 1.96 | | |

The weak keypoints are the problem: with the denoising but a lower contrast
threshold, the window is as far off as without it.

On the whole sequence the denoised features (556 per image, 2.6 million
matches against 4.1 million) take the fitted scale drift from +3.5 % to
+0.8 % and most CP errors under a metre:

| sequence_4_10 | First solve | + `loop-correct` | + second solve | Pose recall at 1 m |
|---|---:|---:|---:|---:|
| CLAHE | 47.65 | 47.54 | 49.52 | 24.1 % |
| Non-local means (h = 7), then CLAHE | 63.31 | 62.52 | 63.73 | **68.0 %** |
| The same, with `--est-focal` | **63.64** | **63.26** | **64.30** | 66.9 % |

What is left comes from the observations, not from the optimizer: the same
first solve started at the pseudo-GT moves away from it and ends at 60.10
(pose recall 45.9 %), below the solve started at the VIO. The local error
of 60 s segments is still about twice that of the day sequences (0.15–0.43 m),
the heading wanders by ±1° over the recording, and 2D errors of 1.5–2 m
remain at 60–180 s, 840 s and 1,020–1,080 s.

Other preprocessing and detector settings on top of the denoising, on four
200 s windows (Sim(3) RMSE against the pseudo-GT; one IMU-camera rotation
per camera):

| Variant | Keyframes 200–600 | 1000–1400 | 1600–2000 | 2200–2600 |
|---|---:|---:|---:|---:|
| Non-local means (h = 7), then CLAHE | 0.462 m | 0.399 m | 0.619 m | **0.471 m** |
| The same, SIFT contrast threshold 0.02 instead of 0.01 | **0.429 m** | **0.340 m** | **0.457 m** | 0.523 m |
| The same, contrast threshold 0.03 | 0.449 m | | | |
| Non-local means h = 10, contrast threshold 0.02 | 0.518 m | | | |
| CLAHE clip limit 2 instead of 3 | 0.484 m | 0.382 m | 0.578 m | 0.562 m |
| Gamma 0.5 instead of CLAHE | 0.516 m | 0.344 m | | 0.478 m |
| Keyframes at 4 Hz (offsets and band doubled) | | 0.344 m | | |
| Keyframes at 4 Hz, contrast threshold 0.02 | | 0.342 m | | |

No equalization, CLAHE tiles of 4 × 4, dropping the keypoints on dark
ground (mean grey level under 10) or larger than 20 px, and RootSIFT
descriptors (0.809 m) do not beat the denoised baseline on the 1000–1400
window either. The contrast threshold of 0.02 wins three windows of four, but
on the whole sequence (402 keypoints per image, 2.1 million matches) it ends
where the baseline does: 62.97 after the first solve and **64.35** after the
second (pose recall 62.1 %). The 200 s windows measure the local shape, while
the CP Score of this one-way route follows the drift over minutes.

The VIO's KLT tracks cannot fill in either. `basalt_euroc_vio_demo
--dump-tracks` writes the tracked points of every frame. A track lives a
median of one frame, 1.8 frames on average on sequence_4_11 at night and
2.5 by day (the first 2,000 frames of sequence_3_17); sampled at the 2 Hz
keyframes, 20–28 tracks per keyframe are seen twice or more, against 45–162
SIFT landmarks.

Learned features do not help on this window either. XFeat (1,500 keypoints
per image) and ALIKED-n16 (score threshold 0.2, 494 keypoints per image), on
the raw images and matched by the same VIO-guided ratio test, end at 0.833 m
and 0.836 m on the 1000–1400 window, against 0.399 m for denoised SIFT. They
locate their keypoints less precisely (median reprojection error 0.60 and
0.52 px, against 0.47 px), and the solve bends against the IMU (position
residual 4.4 and 1.6 per factor, against 0.69).

### The first minutes of a recording

The gyroscope disagrees with the solved rotations at the start of every
recording. The whitened rotation residual per IMU factor (median over 15 s,
eight-segment solves) falls to its usual 1–2 within about two minutes:

| Sequence | 0–15 s | 15–30 s | 30–45 s | 45–60 s | 60–75 s | 75–90 s | 90–105 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| sequence_1_19 | 25.9 | 13.6 | 2.4 | 2.3 | 1.9 | 6.2 | 1.9 |
| sequence_2_11 | 96.8 | 10.9 | 9.3 | 7.7 | 4.6 | 3.9 | 3.2 |
| sequence_3_17 | 11.7 | 8.1 | 5.7 | 2.9 | 2.6 | 3.7 | 1.1 |
| sequence_4_10 | 305.6 | 16.0 | 16.3 | 9.9 | 10.6 | 4.6 | 3.6 |

On sequence_4_10 the residual of the first two minutes does not depend on
how far the head turns between keyframes (about 10 for turns of 2–5° and of
more than 20°), which points at a bias rather than a scale: the gyro bias
still settles while the device warms up, and the tight bias random walk
(1e-7) keeps it constant. The recordings carry no IMU temperature (the field
is NaN in the VRS records). Letting the bias move does not help in general
(first solve):

| Run | sequence_2_11 | sequence_4_10 |
|---|---:|---:|
| Default | **71.18** | 47.65 |
| Gyro bias random walk ×100 | | 49.38 |
| Gyro bias random walk ×1000 | 66.56 | 50.53 |
| ×1000 at the start, decaying with a time constant of 120 s | 67.51 | **50.72** |
| The same with 300 s | | 49.29 |
| Accelerometer bias random walk ×30 at the start, 120 s | 68.36 | |

sequence_4_11, the second low-light sequence, shows how much is at stake.
Its VIO drifts in heading (−1.5° fitted to the CPs), and the BA keeps most
of it (−1.3°, CP Score 55.30 after the first solve). With the gyro bias
random walk ×100, the gyro bias of its first keyframe triples (2.8 mrad/s on
the y axis, then 0.45 mrad/s after nine minutes), the heading drift falls to
−0.5° and the first solve scores **70.47** (pose recall 28 % → 60 %). The
other sequences of 1WM093701G1276 let their gyro bias move as much with the
looser random walk (by 1–5 mrad/s on the y axis), and lose; the stable
1WM09370081264 gains a little. First solve with `--est-focal --sigma-size 2.7
--sigma-size-pow 0.35` (sequence_5_11 without `--est-focal`):

| Gyro bias random walk | sequence_1_19 | sequence_1_20 | sequence_2_11 | sequence_3_17 | sequence_4_10 | sequence_4_11 | sequence_5_11 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ×1 (1e-7, the default) | 84.12 | 46.64 | **70.93** | 65.24 | 62.18 | 55.30 | **56.54** |
| ×10 | **86.36** | **47.22** | 68.27 | **66.12** | **62.49** | 54.67 | 53.91 |
| ×100 | 85.64 | 46.66 | 64.10 | 61.47 | 55.21 | **70.47** | 55.30 |

Neither the costs nor the IMU residuals tell the cases apart: the cost falls
by 900–1,050 with ×100 on both sequence_4_11 and sequence_2_11, and
sequence_4_11 has the smallest whitened gyroscope residual of all with the
default (1.7 per factor, against 3.5–8.1 elsewhere). The default stays.

### What the gain on sequence_1_19 comes from

First version of the solver:

| Run | CP Score | Pose recall at 1 m |
|---|---:|---:|
| VIO | 71.96 | 76.3 % |
| VIO with the BA's cam0 rotation | 71.25 | 85.4 % |
| Batch BA, matches at most 4 keyframes (2 s) apart | 70.87 | 85.8 % |
| Batch BA, matches up to 64 keyframes (32 s) apart | **83.96** | 91.4 % |
| Batch BA, matches up to 128 keyframes (64 s) apart | 80.52 | **92.4 %** |

The camera rotation accounts for the first step in pose recall. The CP Score
gain comes from the long-range matches.

### Revisits

`loops` matches keyframes that are more than 64 keyframes apart but within
15 m (by the VIO) and look in similar directions. It matches them without a
pose prior, keeps a pair only if an essential matrix finds at least 25
inliers, and checks the rotation against the VIO (10°). On sequence_2_11 it
accepts 1,566 keyframe pairs:

- They lie 5.1 m apart in the pseudo-GT at the median and 19.3 m at most,
  so there is no false revisit.
- 750 of them are the revisit 120–240 s later between 570 s and 820 s.

Landmarks seen on both visits couple keyframes outside the band. The solver
then runs conjugate gradients on the full reduced system, preconditioned by
the banded factor, to a relative residual of 1e-4 (`--pcg-tol`, at most 200
iterations). Solving each step to 1e-9 instead took 5,816 iterations over the
30 steps of sequence_2_11's second solve, against 3,156, for the same result
(CP Score 77.31 and 77.30).

Added straight to the solve, the revisits do not close the loops. The
solved sequence_2_11 is about 1.3 m off between its two visits, and a revisit
observation that far off fails the 4 px triangulation check or the 10 px
rejection of the first iterations. What survives already agrees with the
trajectory: the solve keeps fewer observations than without the revisits
(845,000 against 874,000, as merged tracks conflict more often), stops at its
iteration limit and scores 53.15, against 68.88 without them. On
sequence_1_20 the 10 px solve fell from 43.39 to 38.97 the same way.

`loop-correct` closes the loops before a solve sees them:

1. It reads a finished solve (`solve --save-states`). For each revisit image
   pair (a, b), the features of a that are observations of a solved landmark
   give 3D points of a's visit. PnP with RANSAC (OpenCV, 3 px, at least 15
   inliers) places b's camera against them, and a's against b's visit. Each
   placement is a relative pose between keyframes a and b.
2. An edge that disagrees with the solve by more than 0.3 m plus 1 cm per
   second between the visits, or by more than 2°, is dropped: so much drift
   is not plausible.
3. The rest join a pose graph (GTSAM) whose odometry edges are the solve's
   consecutive relative poses (2e-4 rad and 2 cm per keyframe step); the loop
   edges are Cauchy-robust (0.005 rad, 0.1 m). The graph's keyframe
   corrections are spread over every frame, as `solve` spreads its own.
4. A second solve starts from that trajectory (as `--vio`) with `--loops`.
   The triangulation check and the outlier rejection now measure the revisit
   observations against the corrected trajectory.

On sequence_2_11 PnP places 1,160 edges, 1,050 within the gate. They disagree
with the solve by 1.29 m at the median, and the 941 edges of the revisit
120–240 s later agree with each other (1.67 m at the 90th percentile). The
graph moves the keyframes by 0.48 m at the median and 3.0 m at most, and the
revisited CP AA1812 goes from 1.8 to 1.1 m. With one rotation per camera
(the 3 px solve):

| Sequence | Revisit image pairs | Loop edges in the gate | Batch BA, 3 px | + `loop-correct` | + second solve |
|---|---:|---:|---:|---:|---:|
| sequence_1_19 | 966 | 220 | 80.63 | **81.79** | 81.76 |
| sequence_2_11 | 1,922 | 1,050 | 68.88 | 71.53 | **73.34** |
| sequence_3_17 | 415 | 45 | **50.32** | 50.15 | 50.06 |
| sequence_4_10 | 540 | 31 | 47.43 | 47.29 | **49.24** |
| sequence_5_11 | 529 | 84 | 59.81 | **61.31** | 61.20 |
| **Mean of the five tracks** | | | 61.41 | 62.41 | **63.12** |
| sequence_1_20 | 1,052 | 266 | **44.43** | 43.33 | 43.35 |

With the default eight rotation segments, in both solves:

| Sequence | Loop edges in the gate | Batch BA | + `loop-correct` | + second solve |
|---|---:|---:|---:|---:|
| sequence_1_19 | 219 | 86.53 | **87.35** | 87.22 |
| sequence_2_11 | 1,065 | 71.18 | 75.59 | **77.31** |
| sequence_3_17 | 46 | **60.25** | 60.03 | 60.00 |
| sequence_4_10 | 31 | 47.65 | 47.54 | **49.52** |
| sequence_5_11 | 84 | 56.22 | **57.45** | 57.15 |
| **Mean of the five tracks** | | 64.36 | 65.59 | **66.24** |
| sequence_1_20 | 270 | **44.41** | 43.44 | 43.41 |

The segmented solve of sequence_2_11 disagrees less with its revisits
(0.94 m at the median instead of 1.29 m), and the loops add 6.1 points
instead of 4.5.

On sequence_1_20 the revisits lie mostly under a minute apart and the solve
agrees with them already (0.10–0.18 m at the median). They cannot correct its
slow heading drift, and the 10 % of edges that disagree by more than a metre
cost a point.

### With the focal lengths, the keypoint sizes and denoising

The same pipeline (first solve, `loop-correct`, second solve), each solve
with the focal lengths estimated per segment (`--est-focal`, see [Where the
scale drift comes from](#where-the-scale-drift-comes-from)) and the pixel
noise by keypoint size (`--sigma-size 2.7 --sigma-size-pow 0.35`, see
[Keypoint size](#keypoint-size)); on sequence_4_10 the features are denoised
first ([Low light](#low-light-features-after-denoising)), and on the moving
platform the focal lengths stay at the calibration. Final CP Score (pose
recall at 1 m):

| Sequence | Track | Before (eight segments) | Focal lengths | Focal lengths and keypoint sizes |
|---|---|---:|---:|---:|
| sequence_1_19 | Short | **87.22** (96.5 %) | 84.47 (95.9 %) | 84.14 (**99.3 %**) |
| sequence_2_11 | Medium | 77.31 (75.8 %) | 77.72 (94.1 %) | **81.26** (**98.3 %**) |
| sequence_3_17 | Long | 60.00 (55.5 %) | **66.16** (**63.4 %**) | 65.38 (61.1 %) |
| sequence_4_10 | Low light | 49.52 (24.1 %) | **64.30** (66.9 %), denoised | 63.99 (59.6 %), denoised |
| sequence_5_11 | Moving platform | 57.15 | 57.15 | **57.70** (keypoint sizes only) |
| **Mean of the five tracks** | | 66.24 | 69.96 | **70.49** |
| sequence_1_20 | Short | 43.41 (12.7 %) | 44.79 (14.1 %) | **45.36** (**17.0 %**) |

The denoised features alone, without the focal lengths, give sequence_4_10
63.73 (68.0 %).

### Matches further apart

`match` used to stop at 64 keyframes (32 s) and 80 m. Matching also the
keyframes 96, 128, 192 and 256 steps later (up to 128 s), up to 200 m apart,
adds 23–24 % image pairs and 4–6 % matches (sequence_2_11: 81,565 pairs and
6.30 million matches, against 66,322 and 6.04 million) and takes up to
twice as long. The solve must take them in: its `--max-offset` was 64 as
well, which dropped them again and gave the same result as before.

The first solve still keeps a landmark's observations within 64 keyframes
of its first one; there the longer matches only merge tracks. The second
solve, which keeps every observation of a landmark, gains the most
(sequence_4_10: 62.18 → 63.44 after the first solve, 63.99 → 67.81 after the
second). The merged tracks are fewer and longer, 8–11 % fewer observations
pass the triangulation check against the starting trajectory, and the
solves take no longer. Final CP Score (pose recall at 1 m), the pipeline and
options of the table above:

| Sequence | Track | Up to 64 keyframes, 80 m | Up to 256 keyframes, 200 m |
|---|---|---:|---:|
| sequence_1_19 | Short | **84.14** (**99.3 %**) | 83.15 (93.4 %) |
| sequence_2_11 | Medium | 81.26 (98.3 %) | **83.83** (**99.3 %**) |
| sequence_3_17 | Long | 65.38 (61.1 %) | **65.41** (**61.7 %**) |
| sequence_4_10 | Low light | 63.99 (59.6 %) | **67.81** (**68.4 %**) |
| sequence_5_11 | Moving platform | **57.70** | 57.17 |
| **Mean of the five tracks** | | 70.49 | **71.47** |
| sequence_1_20 | Short | 45.36 (17.0 %) | **46.76** (**23.0 %**) |
| sequence_4_11 | Low light | 54.09 (27.2 %) | **56.49** (**37.6 %**) |

sequence_4_11 starts from the VIO of the test-submission pipeline
(`scripts/run_lamaria_test_submission.py --split training`), with denoised
features. These are now the defaults (`match --offsets`, `match
--max-dist`, `solve --max-offset`). Nearly all the matches beyond 64
keyframes are wrong, though; what they change is how far the solve stays
from its start (see [Matches far apart are wrong](#matches-far-apart-are-wrong)).

### Two sequences per track

The other five training sequences, through the test-submission pipeline's
VIO (`scripts/run_lamaria_test_submission.py --split training`, the
VIO-only build) and the same batch BA (the defaults above, `--est-focal
--sigma-size 2.7 --sigma-size-pow 0.35`, no `--est-focal` on the moving
platform). Final CP Score (pose recall at 1 m):

| Track | Sequence | VIO | Batch BA | Sequence | VIO | Batch BA | Mean |
|---|---|---:|---:|---|---:|---:|---:|
| Short | sequence_1_19 | 71.96 | 88.16 (95.8 %) | sequence_1_20 | 38.32 | 49.00 (27.8 %) | 68.58 |
| Medium | sequence_2_11 | 49.68 | 85.46 (99.5 %) | sequence_2_12 | 18.03 | 20.82 (0.4 %) | 53.14 |
| Long | sequence_3_17 | 50.06 | 71.43 (72.3 %) | sequence_3_18 | 34.68 | 36.13 (8.5 %) | 53.78 |
| Low light | sequence_4_10 | 38.99 | 67.81 (68.4 %)¹ | sequence_4_11 | 36.37 | 56.49 (37.6 %)¹ | 62.15 |
| Moving platform | sequence_5_11 | 43.14 | 60.32 | sequence_5_12 | 4.98 | 7.73 | 34.03 |
| **Mean** | | | **74.64** | | | 34.03 | **54.34** |

¹ 30 iterations per solve, as recommended in low light (see
[Iterations](#iterations)).

The first sequence of each track is the one the method was developed on.
On the second ones the BA gains far less. sequence_2_12, 3_18 and 1_20 keep
the heading drift of their VIO: see [A heading drift that is not linear:
sequence_2_12](#a-heading-drift-that-is-not-linear-sequence_2_12). The VIO
of sequence_3_18 runs +5.3° … −2.2° per 300 s window, and the BA +6.3° …
−2.1°.

sequence_5_12 starts on a moving platform. Between its first two control
points (19 s and 209 s) the route rises 23.4 m and runs 257 m in a straight
line, while the solve rises 9.6 m and runs 128 m. After that, its
control-point-to-control-point distances agree to 0–6 % for 15 minutes. The
first control point is 153 m off after the Sim(3) fit and the others 2–36 m,
until the last four minutes, where the solve runs 22–51 % too far.

The platform is a tram. From 75 s to 165 s the walking signature leaves the
accelerometer (the standard deviation of its norm falls from 1–4 to
0.13–0.34 m/s²), and the images show a tram's windows, ceiling and seats.
There, the solve's speed falls from 2.4 m/s to 1.2 m/s. Unguided matches
between consecutive keyframes split cleanly. On cam1, 100–224 of 300–500 are
explained by the gyroscope's rotation alone within 2 px: the cabin. An
essential matrix on the rest points the outside motion within 2–10° of the
solve's direction, so the direction holds and the speed does not. Starts
whose ride is 1.5, 2 and 2.5 times as fast end 2,000–3,200 lower in cost
than the VIO start (first solve), but score 5.21, 4.44 and 3.67 against
6.53. The first control point comes closer (153 → 102 m at twice the speed),
while the others drift too.

### Iterations

The solves used to stop at 30 iterations, most of them while the cost still
fell by 20–150 per iteration. At 60 (and `--rel-tol 1e-7`), in both solves
of the pipeline, final CP Score (pose recall at 1 m):

| Sequence | 30 iterations | 60 iterations |
|---|---:|---:|
| sequence_1_19 | 83.15 (93.4 %) | **88.16** (**95.8 %**) |
| sequence_1_20 | 46.31 (22.2 %) | **49.00** (**27.8 %**) |
| sequence_2_11 | 83.83 (99.3 %) | **85.46** (**99.5 %**) |
| sequence_3_17 | 65.41 (61.7 %) | **71.43** (**72.3 %**) |
| sequence_3_18 | 34.75 (8.7 %) | **36.13** (8.5 %) |
| sequence_4_10 | **67.81** (**68.4 %**) | 58.90 (43.1 %) |
| sequence_4_11 | **56.49** (**37.6 %**) | 52.27 (30.9 %) |
| sequence_5_11 | 57.17 | **60.32** |
| sequence_5_12 | 6.37 | **7.73** |

The extra iterations lower the cost by a few hundred at most (sequence_4_10,
first solve: 69,862 → 69,717, with 40 observations fewer), and yet move the
score by up to 9 points. They move the solution along the nearly flat
directions of a slow heading and scale drift. On sequence_4_10 the heading
error of the last 300 s grows from +1.1° to +1.8°. The seven day and
moving-platform sequences gain 1.4–6.0 points, the two low-light ones lose
4.2 and 8.9, where vision holds those directions least. 60 iterations are
the default; in low light the pipeline keeps 30 (`--iterations 30 --rel-tol
1e-5`). The second solve alone at 60 iterations, from the first solve's
30, scored 70.08 on sequence_4_10, so the first solve is where the extra
iterations hurt there.

Averaging the 30- and 60-iteration solutions frame by frame lands between
the two on every sequence (sequence_4_10: 65.35, sequence_3_17: 69.61). The
extra iterations move the solution one way, not around the truth.

In low light the error left is mostly local scale. Per 60 s window against
the pseudo-GT, the solve's scale is off by 2.4 % rms on sequence_4_10 and
2.2 % on sequence_4_11, against 0.7–1.4 % by day; the heading stays within
±0.9°. The VIO is worse still (5.4 % and 3.9 %). Keyframes at 10 Hz instead
of 2 Hz, on the 200 s window from keyframe 1000 of sequence_4_10 (the same
images, denoised SIFT, offsets scaled to the same times), do not tighten
it: 0.378 m against 0.389 m after a Sim(3) fit of the window, with sub-window
scales off by 4.8 % rms per 40 s against 4.1 %. The 2 Hz keyframes sample
the walking cadence at about one phase, but the scale does not hinge on
that.

### What is left on sequence_3_17

The CP errors left on the Long sequence are not a slow drift: fitting a
heading or scale drift to them leaves the median at 0.80 m (0.77 m without).
Against the pseudo-GT, the heading stays within ±0.7° for 1,500 s, then turns
by +0.7° between 1,500 and 1,590 s, and the position is 1.4 m further off
between 1,410 and 1,500 s (the CPs ETH2 and ETH1 there are 2.8 m and 2.0 m
off). That stretch crosses an open area against the sun, with dark ground and
a car passing close: the keyframes keep 160–170 observations (64 at the
least), against about 500 elsewhere. Over 1,380–1,580 s the VIO itself is
0.80 m off after a Sim(3) fit, its two halves 2.2 % apart in scale, and the
pipeline is 0.92 m off. Contrast equalization does not help these day
images on that window (one rotation per camera): 0.63 m without, 0.66 m with
CLAHE, 0.60 m with a clip limit of 1.5, 0.75 m with a gamma of 0.7.

In every image region the BA rejects about 1 % of the observations, so the
wearer's feet and the passers-by in the lower part of the images are already
left out by the matching.

### IMU-camera time offset

The BA reports the whitened IMU residual per factor. A sweep of the gyroscope
time offset on top of the per-device alignment (±2 ms, 150 s windows)
minimizes the total cost within 0.5 ms of the device table on both devices
(−0.4 ms on sequence_1_19, −0.5 ms on sequence_2_11). The time alignment
is therefore not what limits the sequences of 1WM093701G1276.

Nor does the exposure shift it. sequence_4_10's SLAM cameras expose for
13.98 ms throughout (gain 15), sequence_2_11's for 0.08 ms at the median (the
VRS image records), so a timestamp at the start or the end of the exposure
would move sequence_4_10 by 7 ms against the device table. Shifting both IMU
channels instead raises the cost of 150 s windowed solves (keyframes 100–400
and 1500–1800, one rotation per camera) on both sides:

| IMU shifted by | 0 ms | −6 ms | +6 ms | −12 ms | +12 ms |
|---|---:|---:|---:|---:|---:|
| Final cost, window 1 | **23,201** | 30,381 | 30,663 | 40,583 | 40,596 |
| Final cost, window 2 | **19,785** | 24,655 | 24,846 | 31,228 | 30,672 |

The timestamps are the middle of the exposure.

## Slow heading drift

### The solution keeps its starting point's drift

On sequence_1_20 the VIO trajectory drifts −5.3° in heading over 17
minutes, and the batch BA still ends at −4.6° (fitted to the CPs, CP Score
43.4). The drift is linear in time and does not follow the turns.

The usual suspects do not cause it:

| Run | Heading drift after the BA (fitted to the CPs) | CP Score |
|---|---:|---:|
| Both cameras | −4.64° | 43.4 |
| cam0 only | −5.99° | 43.4 |
| cam1 only | −4.55° | 44.1 |
| Gyro bias random walk ×1000 | −4.92° | 41.6 |
| Focal lengths, principal points and radial distortion estimated too | −4.42° | 45.2 |

The estimated focal lengths change by −0.13 % and the radial terms stay
near zero.

The starting point decides instead. Given the same observations, the BA
ends near the drift it starts from:

| Starting trajectory | Its heading drift (against the pseudo-GT) | After the BA (fitted to the CPs) | CP Score | Final cost |
|---|---:|---:|---:|---:|
| The VIO | −5.3° | −4.6° | 43.4 | 198,233 |
| A VIO with the device table's rig rotation | +10.5° | +7.2° | 29.3 | 200,686 |
| The pseudo-GT (diagnosis only) | 0° | −1.0° | 74.4 | (fewer observations) |
| The VIO, turned by −0.31°/min (diagnosis only) | −0.4° | −0.7° | 74.6 | 198,185 |

The objective barely tells these solutions apart: the drift-free one
started from the turned VIO ends 48 below the drifted one, out of 198,000.
Nothing separates them either. Along the straight path from the solution
started at the VIO to the one started at the pseudo-GT the cost falls
monotonically (by 12,400, most of it local differences), and it is nearly
flat at the first end. A heading drift that grows linearly in time moves
every keyframe and landmark a little. The gyroscope hardly sees it, because
one constant bias offset absorbs it; vision sees it only through the long
chain of overlapping windows. The damped Levenberg-Marquardt steps do not
follow such a long, flat direction: each one moves it by a fraction of a
degree, and the solve stops at its relative tolerance first.

### Deformation modes

`--modes yaw` adds that direction to the reduced system as one more border
unknown, next to the camera rotations: keyframe k turns about the vertical
by s_k times the mode's amplitude (s from 0 at the first keyframe to 1 at
the last). Positions are re-integrated from the turned displacements,
velocities turn, every landmark moves with its first keyframe, and the
gyro bias takes one offset (the mean body-frame vertical times the rate),
so that the preintegrated rotations still agree.

- The landmark coupling of the mode is eliminated with the landmarks, so
  they follow it optimally.
- The mode is undamped until a step fails; a rejected step damps it
  relative to its own curvature, and LM falls back to plain steps.
- Each step of the mode is capped at 0.01 rad (a trust region solved on
  the border alone).
- The mode's share of a step is applied as the exact finite deformation.
  GTSAM's Pose3 retraction couples rotation and translation, and a 0.09 rad
  turn through it would move far keyframes by decimetres.
- The mode joins at the fourth iteration, after the large first steps.

`--modes scale` stretches the displacements linearly in time instead.

On sequence_1_20 the yaw mode settles at −0.090 rad after 17 iterations:
CP Score 74.8 instead of 43.4, pose recall at 1 m 100 % instead of 12 %, a
fitted heading drift of −0.5°, from the VIO and without any ground truth.

Where the VIO starts with little drift, the mode moves the heading by a few
tenths of a degree, mostly the wrong way:

| Sequence | Without | `--modes yaw` | Fitted heading drift without / with |
|---|---:|---:|---:|
| sequence_1_19 | **83.02** | 74.81 | −0.14° / +0.46° |
| sequence_2_11 | **61.03** | 59.35 | −0.34° / −0.60° |
| sequence_3_17 | 50.14 | **53.64** | +0.82° / −0.05° |
| sequence_4_10 | **45.79** | 40.30 | −0.58° / −1.31° |
| sequence_5_11 | **59.06** | 56.19 | −1.88° / −2.25° (with PB2) |
| sequence_1_20 | 43.39 | **74.84** | −4.64° / −0.49° |

The objective is nearly flat along this mode: on sequence_1_20 the drifted
and the drift-free solutions end within 0–1,000 of each other out of
198,000. Its minimum is therefore only good to a few tenths of a degree,
which costs more than it brings when the start is already that good. The
mode stays off by default; it is the remedy for a start that drifts by
degrees, such as a VIO without the per-device refinement.

The tighter outlier threshold does not change that (3 px solve with one
rotation per camera, with and without the mode): sequence_1_20 goes from
44.43 to **76.13**, but sequence_1_19 from 80.63 to 74.87, sequence_2_11 from
68.88 to 59.17 and sequence_4_10 from 47.43 to 40.42. The cost cannot pick the cases either: the
mode lowers it by 126 on sequence_1_20 and by 107 on sequence_4_10, where it
turns the heading the wrong way, out of about 150,000–200,000. Neither does
Earth's rotation: with its full vector in the IMU factors (`--omega-coriolis`,
the north taken from the control points' LV95 frame for this check only), the
mode still ends at +0.50° on sequence_1_19 (74.50).

The current solver (eight rotation segments, the 3 px threshold) does the
same (first solve):

| Sequence | Without | `--modes yaw` | Cost on the observations active in both, without / with |
|---|---:|---:|---:|
| sequence_1_19 | **86.53** | 76.25 | |
| sequence_2_11 | **71.18** | 61.01 | 180,923 / 180,903 |
| sequence_4_10 (denoised features) | **63.31** | 51.50 | |
| sequence_1_20 | 44.41 | **77.74** (pose recall 99.7 %) | 147,923 / 147,685 |

On sequence_2_11 the mode also lowers the cost, by 20, and loses 10 points.

The scale mode, where the accelerometer does observe the mode, helps four
of the five tracks a little, but the low-light one, whose vision is weak,
loses 7 points:

| Sequence | Without | `--modes scale` | Mode at the end |
|---|---:|---:|---:|
| sequence_1_19 | 83.02 | **83.52** | −1.3 % |
| sequence_2_11 | 61.03 | **63.02** | +0.4 % |
| sequence_3_17 | 50.14 | **50.32** | −0.3 % |
| sequence_4_10 | **45.79** | 38.75 | −5.5 % |
| sequence_5_11 | 59.06 | **60.22** | +2.0 % |
| **Mean** | **59.81** | 59.17 | |

It stays off by default as well.

### A heading drift that is not linear: sequence_2_12

sequence_2_12 (Medium, 28 minutes) starts from a VIO whose heading error,
against the pseudo-GT per 120 s window, runs −4.1° … +1.6° … −0.4°: it is
neither linear in time nor a single step. The batch BA keeps it (−5.4° …
+1.2°): CP Score 21.0, pose recall 0 % (the VIO: 18.0). Locally it is
fine, with its 60 s segments 0.25 m off.

Started from the same VIO with only the heading error removed (from the
pseudo-GT, per 60 s window; diagnosis only), the first solve keeps the
heading within ±0.4° and scores 55.23 (pose recall 34.7 %, Sim(3) RMSE
1.67 m against 5.56 m). It also ends lower, at 172,310 against 173,335 with
0.3 % fewer observations, and its IMU cost is lower too, but both solves
stop at their 30 iterations still descending by about 40 per iteration, so
the difference does not show which minimum is lower. Nothing tried so far
gets there without the pseudo-GT (first solve, CP Score):

| Run | CP Score | Heading error per 300 s (°) |
|---|---:|---|
| Default | 20.98 | |
| Gyro bias random walk ×100 | 21.77 | −3.32 −1.58 −0.15 +0.58 +0.73 +0.18 |
| Gyro bias random walk ×1000 at the start, decaying over 300 s | 20.90 | −2.80 −1.58 −0.14 +0.66 +0.70 +0.10 |
| `--modes yaw` | 24.14 | −3.41 −1.49 −0.31 +0.42 +0.72 +0.49 |
| `--modes yaw8` (eight time pieces) | 17.65 | −3.03 −1.92 −0.57 +0.79 +2.18 +2.47 |
| IMU noise halved (`--imu-noise-scale 0.5`) | 19.22 | −4.24 −2.09 −0.40 +0.43 +0.73 +0.72 |
| No focal lengths, no keypoint sizes | 18.09 | −4.21 −2.12 −0.44 +0.40 +0.65 +0.47 |
| The same, one rotation per camera | 18.43 | −4.32 −2.21 −0.52 +0.40 +0.78 +0.64 |
| Triangulation check 15 px, outliers 30 px (the far observations stay in) | 19.99 | −4.09 −1.89 −0.45 +0.48 +0.82 +0.78 |
| The same, 3 px only from iteration 15, 40 iterations | 21.09 | −4.07 −1.79 −0.44 +0.52 +1.17 +1.28 |
| Started with the heading removed (pseudo-GT, diagnosis) | **55.23** | −0.09 −0.09 −0.24 −0.12 +0.40 +0.41 |
| Started at the pseudo-GT (diagnosis; 30 % of the observations) | **71.82** | +0.28 −0.01 −0.07 −0.18 +0.10 −0.12 |

`--modes yawN` splits the heading mode into N time pieces. Each piece turns
the heading over its own piece only, and the gyro bias takes the piece's turn
spread over the whole recording: a constant bias absorbs the pieces' mean
rate, and the gyroscope sees how they differ. Its steps on sequence_2_12
change sign from one iteration to the next, and it stops higher than the
default. Shapes chosen without ground truth do not help either. Starts with
an exponential heading change A (1 − e^(−t/300 s)) cost more than the VIO
after eight iterations for A = −7.5° (where the pseudo-GT puts it) and only
slightly less for −2.5° (230,149 against 230,437). Turning the solve to
the heading the gyroscope integrates with the solve's bias doubles the
error: that heading drifts +5° the other way.

The VIO does not cause it at its start either. With the solve's gyro bias
subtracted from the start (`calib_gyro_bias`), with a 100 times looser gyro
bias random walk, or with the solve's IMU-camera rotations instead of the
per-device rig rotation, its first five minutes keep the same heading error
(−3.6°, −4.6° and −4.2° in the first 30 s, against −4.0°). The online demo's
`trajectory_vio.tum` is the same as the VIO-only demo's there, so the
VIO-only runs of the second sequences of each track (sequence_1_20, 2_12,
3_18, 4_11) are not the difference either.

The far-apart views do not hold the heading either. On sequence_3_18, the
image pairs of the same camera with at least 40 matches number 1,152 at 24
keyframes apart, 282 at 64, 89 at 96 and 9 at 192: the 100,000 matches per
offset beyond 64 keyframes are spread a few per pair. An essential matrix
(RANSAC, 1 px) on those pairs measures the relative heading to about 0.3°.
That is more than the solve's heading error over such spans (0.11° at the
median against the pseudo-GT, on the 36 pairs it covers), and it does not
follow that error (correlation 0.05). Rotation averaging over these pairs
would know less than the BA already does.

Revisits cannot fix it on these routes. By the pseudo-GT, the keyframes
that come back within 10 m more than 120 s later are 3.8 % on sequence_2_12
(204 s at most), 3.5 % on sequence_1_20, and none on sequence_3_18,
sequence_4_11 and sequence_3_17, against 9.8 % on sequence_2_11. The
heading over a one-way route is the odometry's alone. sequence_3_17 and
sequence_2_11 start from VIOs that stay within ±1.5° and ±0.5° of it;
sequence_2_12, 3_18 and 4_11 do not. Within 30–90 s the
heading changes the solve, the gyroscope and the pseudo-GT measure between
pseudo-GT timestamps agree to 0.2–0.4° per interval. The solve still turns
1.5° more than the other two over the minute.

### The first keyframe's rotation prior

The gauge prior pins the first keyframe's pose, rotation included, at the
VIO's. On sequence_2_11 the first 30 IMU factors (15 s) then carry half of
the whole sequence's gyroscope residual and 44 % of its velocity residual:
the first keyframe has no visual observation, the VIO initialized while the
wearer walked, and its tilt is off. `--prior-rot-sigma 0.05` (rad) lets the
solve fix the tilt; gravity observes roll and pitch, and the 0.05 rad prior
still fixes the heading's gauge. The IMU cost halves on every sequence
(sequence_2_11: 20,600 → 11,700), but the CP Scores split (with the 3 px
threshold, prior loose minus pinned): +0.6, +0.1, −1.0, −4.6 and +4.2 on
sequence_1_19, sequence_1_20, sequence_2_11, sequence_4_10 and
sequence_5_11. A different start shifts the gyro bias and with it the
heading drift, along the same flat direction as above. It stays at 1e-4 by
default.

### Starting from the online mapper

On Medium and Moving platform the online mapper's trajectory beats the VIO
([`lamaria_plan.md`](lamaria_plan.md), lever 11). Starting the BA from it
(the observations still selected with the VIO) gives:

| Sequence | Start: VIO | Start: mapper | Final cost VIO / mapper start | Fitted heading drift VIO / mapper start |
|---|---:|---:|---:|---:|
| sequence_2_11 | **61.03** | 54.41 | 240,741 / 228,230 | −0.34° / +0.67° |
| sequence_5_11 | 59.06 | **62.84** | 294,609 / 293,437 | |

On sequence_2_11 the mapper start ends better by every measure but the
Score: a lower cost, half the IMU cost (11,300 against 20,600), the same
Sim(3) RMSE against the pseudo-GT (1.50 m) and a lower 60 s segment RMSE
(0.199 m against 0.206 m). It keeps the mapper's heading drift, though, and
that is what the CPs see. The lowest cost does not pick the better start.

### Where the second sequences' heading drift comes from

Against the pseudo-GT, per window, the heading change of the solve, of the
VIO and of the gyroscope integrated with the solve's biases (first solve):

| Sequence | Solve, whole sequence | Of it in the first ~6.5 min | VIO | Gyroscope |
|---|---:|---:|---:|---:|
| sequence_2_11 | within ±1.2° | −0.1° | −1.3° | +3.3° (+2.7° in the first 2 min) |
| sequence_2_12 | +9.0° | +5.5° | +6.8° (+5.1° in the first minute) | +14.0° |
| sequence_3_18 | −9.5° | −3.7° | −10.1° | −6.2° |

The gyroscope with the solve's biases drifts steadily: on sequence_2_12 its
vertical bias is 0.15 mrad/s off on average, whether the wearer walks or
not. The solve follows its errors there: the 30 s windows' heading errors,
with the trend removed, correlate with the gyroscope's at +0.76, against
+0.39 on sequence_2_11.

Without ground truth nothing pins that bias. On sequence_3_18 the first
solve started from the VIO with its heading error removed (pseudo-GT,
diagnosis only) keeps it and scores 74.97 instead of 36.01 (pose recall
89.4 % against 9.1 %), but ends at a higher cost (197,486 against 196,792):
its reprojection cost per observation is higher in 12 of the 15 windows of
120 s (by up to 0.7 %), the IMU cost the same. Both solves have converged. The objective
prefers the drift slightly, so neither more iterations nor another optimizer
would fix it. Nor do these:

- A third solve from the pipeline's result: 36.13, unchanged.
- Matching guided by the solve instead of the VIO: 8.6 % more matches, three
  quarters of them at offsets 4–32; at 64 and more, 0–4 % more.
- Revisits up to 100 m apart, at least 128 s later, with the optical axes
  within 45°: of 6,490 image pairs, none is verified.
- Longer tracks: a landmark of the solve projects into the image of 564,507
  keyframes within 32 of its observed span, but is observed in 8.9 % of them,
  and a feature with a similar descriptor lies within 3 px in another 1.5 %.
  SIFT does not find the same point again as the view changes.
- Far points: without the 1° triangulation angle the solve gains 69,537
  landmarks, 124 of them over 64 keyframes or more.
- The stops: sequence_3_18 has one of at least 4 s.
- A prior from other recordings: on 1WM093701G1276 the vertical component of
  the solved gyro bias ranges from −0.29 to +0.36 mrad/s between them.
- Horizontal building lines as a compass: by the pseudo-GT, the dominant
  direction of the frame's horizontal lines stays within 2° for at least 20 s
  in 11 stretches (285 s of 1,689 s), to 0.37° per frame. The shift between two
  frames' line-direction histograms 8–40 s apart follows the true change of
  the solve's heading error at a correlation of 0.35 at most, 0.34–0.71° off at
  the median, and its mean rate over the sequence misses the drift. On
  training R_12_10cp (cam0 at 2 Hz) the histograms of 10 s windows 30–180 s
  apart differ by 1.5–2.6° at the median even by the pseudo-GT, against
  0.15–0.18° of change in the heading error, and by the solve their shift
  does not follow it (correlation −0.19 … 0.00).

Over a one-way route, the heading beyond a minute is the integrated
gyroscope's, and the cameras and the IMU leave its bias undetermined.

### Far points out of view

Long tracks would hold the heading, but a head-worn camera keeps far points
in view only briefly. Along the BA's trajectory of sequence_3_18 (300–420 s
and 900–1,020 s), a direction on the horizon is in cam0's or cam1's view
(rectified, 758 × 572) 22–24 % of the time, for a median of 1.0 s at a time,
4.4 s at the 90th percentile and never 30 s. Pyramidal KLT at 20 Hz
(forward-backward within 0.5 px) comes close to that limit: on 300–330 s its
tracks last a median of 0.65 s, 2.7 s at the 90th percentile and 11 s at
most, and 55 % of those lasting 2 s or more triangulate within 2 px RMS along
the BA's trajectory (median depth 12 m). A better tracker cannot make them
much longer.

Nor would the fisheye's whole image. The rectified images keep 115° × 100°
of the SLAM cameras' view, about 152° × 114° on the 640 × 480 fisheye at the
same focal length. Over the whole fisheye a horizon direction is in cam0's view
29–30 % of the time instead of 21–23 %, and in both cameras' 8.1–8.9 % instead
of 3.7–4.4 %, but still for a median of 1.1 s at a time (4.0–4.3 s at the
90th percentile).

Nor do the points come back recognizably. For 351 such landmarks at least
20 m away (300–480 s), each return into view was searched for by warping the
patch around the landmark's middle observation into the new image (the plane
through the point facing that camera) and by normalized cross-correlation
within ±30 px of its projection. A find counts as right within 2 px of the
epipolar line, which a random one is in 5–8 % of the cases:

| Out of view for | Returns | Right among the finds (NCC ≥ 0.7) | Right among the returns |
|---|---:|---:|---:|
| 0 (the track's own ends) | 368 | 82 % | 76 % |
| 1–5 s | 438 | 56 % | 52 % |
| 5–20 s | 770 | 33 % | 26 % |
| 20–60 s | 1,558 | 20 % | 15 % |
| 60 s or more | 2,447 | 9 % | 3 % |

Walking for 20–60 s moves the camera 25–80 m, as far as the "far" points
themselves, so their look changes as much as their place. The links within
20 s the chain already has from its matches up to 64 keyframes apart.

The pseudo-GT could not serve as the reference here. Its orientations are
those of another body frame, 105° from the IMU's, and at 3.3 Hz it cannot be
interpolated to every image while the head turns. The BA's trajectory was
used instead; its own error may count some right finds after long gaps as
wrong.

### The gyroscope's share of the drift

Against the pseudo-GT (its orientations turned into the IMU's frame by the
rotation fitted to their changes), the chain's heading error changes over
256 s by 0.00° on average on sequence_1_20 and +0.03° on 2_11, with a spread
of 0.29–0.30° as over 1 s (the pseudo-GT's own noise); by −0.30° on 1_19 and
by −0.71° on 3_18 (spread 0.66°). Where the chain loses, the mean grows in
proportion to the time: a drift, not a random walk of noisy rotations.

On sequence_3_18 the pass solve once more, with the gyroscope's noise density
10 and 100 times the calibration's (the accelerometer's unchanged), so that
the cameras decide the rotations:

| Trajectory | Heading error at the end | Change over 256 s (mean) | CP Score |
|---|---:|---:|---:|
| The VIO | −26.9° | −6.80° | |
| The online result (the pass's start) | −3.1° | −0.93° | |
| The pass solve | −2.6° | −0.71° | **54.35** |
| Gyroscope noise ×10 | −2.1° | −0.64° | 52.09 |
| Gyroscope noise ×100 | −1.3° | −0.51° | 54.07 |

Without the gyroscope the drift shrinks by a third and the score stays. The
gyroscope's model does not make the drift. The cameras' constraints are too
weak over minutes to take out what the solve starts from ([The solution keeps
its starting point's drift](#the-solution-keeps-its-starting-points-drift)),
and a head-worn camera does not give them longer ones.

### A learned dense front end, and the VIO's calibration

Measured below at the poses whose timestamps match the pseudo-GT's within
2 ms, without interpolation (a keyframe trajectory cannot be interpolated
while the head turns): the body rotation fitted to the rotations' changes
between consecutive matches, the world rotation to the first 60 s, then the
error's rotation about the pseudo-GT's vertical. It counts the other way round
from the section above (the pass solve drifts by + here).

DROID-SLAM (monocular, its TartanAir weights, the frontend without the final
global BA) on sequence_3_18's rectified cam0, 300–700 s, at 10 Hz and
384 × 504:

| Trajectory | Rotation change over 1–3 s, off the pseudo-GT's (median) | Heading change over 256 s (mean) |
|---|---:|---:|
| The chain's pass solve | **0.07°** | **+1.34°** |
| The VIO | 0.07° | +7.04° |
| DROID-SLAM | 0.26° | +14.1° |

At 5 Hz and 240 × 312 (300–1,020 s) DROID-SLAM is 1.9–3.0° off over 1–3 s on
either camera and turns by 22–34° per 256 s. A learned dense front end does
not hold the heading better here; DBA-Fusion, which fuses DROID-SLAM's dense
BA with an IMU (monocular, GPL-3.0), was not pursued.

The VIO's drift takes the device's sign. Heading change over 256 s (mean),
whole sequences:

| Sequence | Device | VIO | Chain |
|---|---|---:|---:|
| sequence_1_19 | 1WM09370081264 | −1.27° | +0.19° |
| sequence_1_20 | 1WM09370081264 | −2.79° | +0.02° |
| R_11_5cp | 1WM093701G1276 | +1.12° | +1.74° |
| R_12_10cp | 1WM093701G1276 | +3.55° | +0.31° |
| sequence_2_11 | 1WM093701G1276 | +1.88° | +0.01° |
| sequence_3_18 | 1WM093701G1276 | +4.24° | +0.49° |
| sequence_4_10 (night) | 1WM093701G1276 | +0.57° | +0.13° |
| sequence_4_11 (night) | 1WM093701G1276 | −1.78° | −0.19° |

The chain takes most of it out; what it leaves is on 1WM093701G1276. Its own
calibration explains little of the VIO's drift, though. sequence_3_18's VIO
again, with the chain's estimate of each camera's rotation (mean of the eight
segments) and of the focal lengths (a calibration that knows the answer,
diagnosis only):

| VIO calibration | Heading change over 256 s | Heading error at the end | CP Score (VIO alone) |
|---|---:|---:|---:|
| The device table's | +4.24° | +26.6° | 19.94 |
| The chain's camera rotations | +3.93° | +24.5° | 22.41 |
| The chain's camera rotations and focal lengths | +3.20° | +20.1° | 24.61 |

A quarter of the drift goes, the rest stays: it is the VIO's short window,
which the chain's matches and revisits take out, not its calibration.

### The magnetometer as a compass

The recordings' magnetometer (`mag0`, 10 Hz, in the raw VRS files) is the one
sensor that measures heading in the world. To see what it could tell the
chain at best, its field, rectified by the factory model, is fitted against
the pseudo-GT's rotations over each whole recording: m(t) = R_mag_world(t) F +
b, with the Earth's field F, a hard-iron offset b and a small correction of the
CAD magnetometer-to-camera rotation (Cauchy loss, 2 µT). The fit knows the
answer, so it is an upper bound. Each sample then gives a heading, the
azimuth of R_world_mag(t) (m(t) − b) against F's, and its error is what the
magnetometer would tell the chain wrongly. The pseudo-GT's rotations are
interpolated at the magnetometer's times.

| Sequence | Residual (median) | Heading error, 60 s windows: median, max | 256 s windows: median, max |
|---|---:|---:|---:|
| sequence_1_19 | 5.09 µT | 3.75°, 15.16° | 1.55°, 6.77° |
| sequence_1_20 | 5.67 µT | 4.20°, 20.06° | 2.92°, 5.49° |
| sequence_2_11 | 6.44 µT | 3.53°, 20.50° | 2.56°, 8.00° |
| sequence_2_12 | 5.33 µT | 3.38°, 18.11° | 2.07°, 5.36° |
| sequence_3_17 | 5.34 µT | 2.99°, 32.43° | 0.43°, 3.22° |
| sequence_3_18 | 5.22 µT | 2.54°, 13.49° | 1.01°, 3.59° |
| sequence_4_10 | 4.77 µT | 2.56°, 20.55° | 1.50°, 4.77° |
| sequence_4_11 | 3.56 µT | 1.63°, 9.63° | 1.11°, 1.76° |

A window's error is the median of its samples' errors, and the table gives the
median and the largest of the windows' absolute errors.

- **The fit itself is sound.** F comes out alike on every recording: 45–47 µT,
  21–23 µT of it horizontal, inclined by 60–62°. b is 2.0–5.2 µT.
- **The street's field is not.** The residual, 3.6–6.4 µT at the median, is a
  sixth to more than a quarter of the horizontal field. A soft-iron fit (a
  general 3 × 3 in place of the rotation) leaves the residual and the heading
  errors nearly as they are, so the error does not come from the device: it is
  the local field along the streets.
- **The chain holds the heading better.** Its heading changes over 256 s by
  0.00° on average on sequence_1_20, +0.03° on 2_11, −0.30° on 1_19 and
  −0.71° on 3_18 ([The gyroscope's share of the
  drift](#the-gyroscopes-share-of-the-drift)). The magnetometer, even with
  the fit that knows the answer, is 0.4–2.9° off over 256 s at the median and
  up to 8°. The heading from the GPS failed the same way: the reference is
  worse than what the chain already has ([Heading from
  GPS](lamaria_gps.md#heading-from-gps-a-negative-result)).

### The raw fisheye images

The ASL release's pinhole images keep 115° × 100° of the SLAM cameras' view
([Far points out of view](#far-points-out-of-view)). The raw VRS images were
resampled once to a double-sphere camera fitted to the factory model, which
keeps the whole fisheye, and the chain ran on them from the VIO as it ran on
the pinhole images. A second run resampled the ASL pinhole images to the same
double-sphere camera: the same pixels as the pinhole run, through the fisheye
path. Both against seed 1 of [All twelve training sequences under the
seeds](#all-twelve-training-sequences-under-the-seeds) (the same noisy IMU,
the same command), one run each:

| Sequence | Pinhole images | Pinhole images, double sphere | Raw fisheye, double sphere |
|---|---:|---:|---:|
| sequence_1_19 | 82.95 | 87.99 | 84.10 |
| sequence_1_20 | 84.33 | 83.77 | 84.21 |
| sequence_2_11 | 88.12 | 81.00 | 81.14 |
| sequence_3_17 | 80.08 | 60.61 | 59.06 |
| sequence_3_18 | 55.01 | 58.66 | 60.94 |
| sequence_4_10 | 58.03 | 48.55 | 41.67 |
| sequence_4_11 | 70.86 | 55.22 | 65.44 |
| sequence_5_11 | 51.55 | 56.97 | 62.13 |
| sequence_5_12 | 5.77 | 5.80 | 5.62 |
| **Mean of nine** | **64.08** | 59.84 | 60.48 |
| sequence_2_12 | 50.80 | 60.33 | 42.49 |

- **The fisheye path loses on its own.** With the same pixels it costs 4.2 on
  the mean of nine, up to 19.5 on sequence_3_17. Why is not known: the
  resampling, or chain settings chosen for the pinhole images.
- **The wider view then gains little back:** 0.6 on the mean, from −6.9 on
  sequence_4_10 to +10.2 on 4_11. Dropping the raw fisheye's keypoints beyond
  60° off each camera's axis lands between the two (sequence_2_11 84.07,
  3_17 68.11, 4_10 51.73).
- So the field of view was not tested on its own terms. The loss of the path
  hides what it could bring, and the chain stays on the pinhole images.

### Both IMUs' gyroscopes

Aria carries two IMUs. imu-left's rectified gyroscope, rotated into
imu-right's frame and aligned in time (lag fitted, 2.3 ms on sequence_3_18),
was averaged with the chain's (imu-right's, with the device's corrections),
so that the two gyroscopes' independent noise and bias would average out. The
accelerometer stayed imu-right's. The chain ran on it from the VIO as it ran,
against seed 1 as above:

| Sequence | Seed 1 | Averaged | imu-left mapped onto imu-right first |
|---|---:|---:|---:|
| sequence_1_19 | 82.95 | 81.97 | 82.47 |
| sequence_1_20 | 84.33 | | 82.27 |
| sequence_2_11 | 88.12 | 74.90 | 85.14 |
| sequence_3_17 | 80.08 | | 67.56 |
| sequence_3_18 | 55.01 | 65.46 | 56.64 |
| sequence_4_10 | 58.03 | | 8.59 |
| sequence_4_11 | 70.86 | | 55.92 |
| sequence_5_11 | 51.55 | | 52.40 |
| sequence_5_12 | 5.77 | | 6.46 |
| sequence_2_12 | 50.80 | | 63.19 |

The second variant first maps imu-left's gyroscope onto imu-right's by a
3 × 3 and an offset, least squares over the recording, so that only the
independent wander averages out. It loses on six of the nine sequences other
than sequence_2_12. sequence_4_10 falls from 58.03 to 8.59, and the mean of
the other eight drops by 3.7. The two gyroscopes do not agree to the precision
the heading needs: on sequence_3_18, after the mapping, their difference
wanders by 0.4–0.7 mrad/s (std over 10 s windows, per axis), against the
0.15 mrad/s of vertical bias that drifts sequence_2_12 ([Where the second
sequences' heading drift comes
from](#where-the-second-sequences-heading-drift-comes-from)).

### The VIO's outlier filter

The VIO keeps every visual observation, bounded only by its Huber weight.
`config.vio_filter_outliers` removes those beyond 3 px after each solve ([VIO
outlier filter](lamaria_drift_analysis.md#vio-outlier-filter)). The VIO alone,
on the IMU as it is and on seed 1's, one run each:

| Sequence | VIO as it ran | With the filter | Seed 1's IMU | Seed 1's IMU, with the filter |
|---|---:|---:|---:|---:|
| sequence_2_11 | 29.94 | 30.44 | 29.96 | 31.61 |
| sequence_3_18 | 19.94 | 21.18 | 21.05 | 20.87 |
| sequence_4_10 | 34.69 | 57.41 | 35.89 | 55.17 |

On sequence_4_10, the night walk, the filter takes the VIO's mean error from
3.4 m to 1.3–1.4 m. The other two move no further than the seed moves them.

The chain then ran from the filtered VIO, against seed 1 of [All twelve
training sequences under the
seeds](#all-twelve-training-sequences-under-the-seeds) (the same noisy IMU for
the VIO and the chain, the same command, the run's SIFT keyframes), one run
each:

| Sequence | Seed 1 | From the filtered VIO | Difference |
|---|---:|---:|---:|
| sequence_1_19 | 82.95 | 80.27 | −2.7 |
| sequence_1_20 | 84.33 | 74.98 | −9.3 |
| sequence_2_11 | 88.12 | 85.97 | −2.1 |
| sequence_3_17 | 80.08 | 71.27 | −8.8 |
| sequence_3_18 | 55.01 | 54.02 | −1.0 |
| sequence_4_10 | 58.03 | 43.81 | −14.2 |
| sequence_4_11 | 70.86 | 70.95 | +0.1 |
| sequence_5_11 | 51.55 | 54.48 | +2.9 |
| sequence_5_12 | 5.77 | 5.01 | −0.8 |
| **Mean of nine** | **64.08** | 60.08 | −4.0 |
| sequence_2_12 | 50.80 | 50.59 | −0.2 |

- **The filter is not adopted.** Seven of the nine fall and the mean falls by
  4.0, where the seeds move a sequence by 0.2–0.8 ([How far the chain moves
  for nothing](#how-far-the-chain-moves-for-nothing)). The other two seeds
  were not run. Neither were R_11_5cp and R_12_10cp, whose extracted images
  are no longer on disk.
- **A better VIO did not make a better chain.** On sequence_4_10 the filtered
  VIO scores 55.17 alone and the chain from it 43.81. Over the first 256 s,
  against the pseudo-GT, the filtered VIO is 0.00° off in heading and 2.20 m
  in position. The chain from it is +6.16° and 6.03 m off there, and the chain
  from the VIO as it ran +1.70° and 1.96 m. Later the filter's chain holds its
  scale better (std over 256 s windows 0.0084 against 0.0151). The loss is at
  the online stage's start, not in the VIO. Why the start goes wrong is not
  known.

### A device's gyroscope correction

The rectified gyroscope still leaves a correction that depends on the device.
Fitted against the pseudo-GT's rotation changes over about 1 s (diagnosis
only): a symmetric correction, ω ← (I + δM) ω, with three axis scales and
three non-orthogonality terms. It is linearized around the measured
integration, with a bias per 60 s and a time offset. The antisymmetric part
is left out, since the fixed rotation between the IMU and the pseudo-GT's body
absorbs it.

| Sequence | Device | Scale x / y / z | Non-orthogonality xy / xz | Time offset | Residual, before → after |
|---|---|---|---|---:|---|
| sequence_1_19 | 1WM09370081264 | +0.13 / −0.01 / **+0.22 %** | −1.04 / −0.84 mrad | +0.6 ms | 0.229° → 0.115° |
| sequence_1_20 | 1WM09370081264 | +0.12 / −0.07 / **+0.19 %** | −1.12 / −0.64 mrad | +0.5 ms | 0.219° → 0.106° |
| R_11_5cp | 1WM093701G1276 | −0.23 / −0.21 / **−0.13 %** | −0.99 / −0.89 mrad | +1.0 ms | 0.287° → 0.134° |
| R_12_10cp | 1WM093701G1276 | −0.19 / −0.20 / **−0.15 %** | −0.85 / −0.75 mrad | +1.1 ms | 0.259° → 0.125° |
| sequence_2_11 | 1WM093701G1276 | −0.02 / −0.04 / **−0.13 %** | −0.48 / −0.90 mrad | +1.1 ms | 0.212° → 0.120° |
| sequence_3_18 | 1WM093701G1276 | +0.01 / −0.03 / **−0.13 %** | −0.54 / −0.94 mrad | +1.4 ms | 0.252° → 0.130° |
| sequence_4_10 | 1WM093701G1276 | −0.12 / −0.15 / **−0.13 %** | −0.63 / −0.32 mrad | +0.4 ms | 0.180° → 0.145° |
| sequence_4_11 | 1WM093701G1276 | −0.16 / −0.17 / **−0.12 %** | −0.49 / −0.72 mrad | +0.4 ms | 0.183° → 0.128° |

The z axis's scale splits by device: +0.19 … +0.22 % on 1WM09370081264,
−0.12 … −0.15 % on all six sequences of 1WM093701G1276. The biases and the
time offset alone take most of the residual down (sequence_3_18: 0.133°,
sequence_1_20: 0.136°).

The VIO takes the correction well. With a correction fitted on the device's
other sequences (leave one out: sequence_1_19's for 1_20, the mean of the
other five for 1WM093701G1276), CP Score of the VIO alone and its heading
change over 256 s:

| Sequence | Without | With the device's correction |
|---|---:|---:|
| sequence_1_20 | 33.55 (−2.79°) | **40.12** (−1.56°) |
| sequence_3_18 | 19.94 (+4.24°) | **26.38** (+2.79°) |
| sequence_4_11 | 41.95 (−1.78°) | **53.83** (−0.99°) |

The chain does not. With the correction in the VIO that starts it, in the IMU
it integrates, or in both (CP Score; the chain repeats its results exactly for
the same inputs, so every difference is the correction's):

| Sequence | Neither | The VIO | The chain's IMU | Both |
|---|---:|---:|---:|---:|
| sequence_1_20 | **88.65** | 77.94 | 77.62 | 79.04 |
| sequence_2_11 | **89.25** | 84.03 | 83.37 | 84.24 |
| sequence_3_18 | 54.27 | 53.83 | 58.15 | **58.18** |
| sequence_4_10 | **59.80** | 47.53 | 57.87 | 56.43 |
| sequence_4_11 | 71.07 | 66.51 | **73.40** | 69.87 |
| **Mean** | **72.61** | 65.97 | 70.08 | 69.55 |

The device's correction is not kept. Against the chain on a slightly noisier
IMU (next section), the correction in the chain's IMU costs 7.6 points on
sequence_1_20 and 5.0 on 2_11, and gains 3.5 on 3_18 and 2.0 on 4_11. Those
differences are well beyond what the noise moves.

### How far the chain moves for nothing

The chain repeats its results exactly for the same inputs. To see how far it
moves for an input change that should not matter, the same chain call ran
from the VIO as it ran, on the IMU with a tenth of its own noise density added
(three seeds; per sample 0.0089 rad/s × 0.1 and 0.51 m/s² × 0.1), with the
run's SIFT keyframes linked:

| Sequence | As it ran | Seed 1 | Seed 2 | Seed 3 | Seeds 1–3 (mean ± std) |
|---|---:|---:|---:|---:|---:|
| sequence_4_11 | 71.07 | 70.86 | 71.63 | 71.56 | 71.35 ± 0.43 |
| sequence_4_10 | 59.80 | 58.03 | 57.46 | 57.68 | 57.72 ± 0.29 |
| sequence_1_20 | 88.65 | 84.33 | 85.43 | 85.97 | 85.24 ± 0.84 |
| sequence_3_18 | 54.27 | 55.01 | 54.11 | 54.80 | 54.64 ± 0.47 |
| sequence_2_11 | 89.25 | 88.12 | 88.48 | 88.50 | 88.37 ± 0.21 |
| **Mean** | 72.61 | 71.27 | 71.42 | 71.70 | 71.46 ± 0.22 |

Between the seeds a sequence moves by 0.2–0.8 (std) and the mean of five by
0.2. The runs as they ran are on the lucky side, though: 3.4 points above the
seeds on sequence_1_20, 2.1 on 4_10, 0.9 on 2_11, 1.2 on the mean. The
chain's options were chosen on these exact inputs, and a sequence it has not
seen, like the test set's, is closer to a perturbed one.

A change is therefore measured against the seeds, not against the run as it
ran. It runs with the same three seeds, each seed is compared with the same
seed, and the change is kept if it raises the mean by about three times the
seeds' spread (0.7) and raises most of the sequences.

Submissions 5 and 6 chose the pass for the Short sequences of
1WM093701G1276 on R_11_5cp and R_12_10cp as they ran. Against seed 1 the
order and the gaps stay (as they ran in brackets):

| Sequence | SIFT | ALIKED, the VIO's band | ALIKED, the online result's band |
|---|---:|---:|---:|
| R_11_5cp | 86.77 (85.81) | 92.67 (92.20) | **97.41** (97.02) |
| R_12_10cp | 64.26 (64.61) | 74.63 (73.96) | **78.95** (79.31) |

The gaps, 4.5–10 points, are far beyond the seeds' spread, so the further
seeds were not run. Those choices were right on the training set. Submission
6 lost on the test set because two training sequences did not stand for the
five test sequences, not because of the noise.

### Where the device's correction gains

The device's gyroscope correction in the chain's IMU gains on sequence_3_18
and 4_11 and loses elsewhere ([A device's gyroscope
correction](#a-devices-gyroscope-correction)). It turns the chain's heading by
about the same amount whatever the chain had left, and the score follows
whether what was left shrinks. Heading change over 256 s (mean, against the
pseudo-GT as above) of the chain's result, without the correction and with it:

| Sequence | Heading change, without → with | CP Score, without → with |
|---|---:|---:|
| sequence_1_20 | +0.02° → −0.11° | 88.65 → 77.62 |
| sequence_2_11 | +0.01° → −0.24° | 89.25 → 83.37 |
| sequence_3_18 | +0.49° → +0.21° | 54.27 → **58.15** |
| sequence_4_10 | +0.13° → −0.16° | 59.80 → 57.87 |
| sequence_4_11 | −0.19° → −0.04° | 71.07 → **73.40** |

Where the chain held its heading (1_20, 2_11) the correction makes a drift;
where it had one left (3_18, 4_11) the correction happens to turn against it.

Each sequence's own fit (on its own pseudo-GT; diagnosis only) does the same
on sequence_3_18, and loses less on 2_11, but still loses:

| Sequence | Without | The device's (leave one out) | Its own fit |
|---|---:|---:|---:|
| sequence_2_11 | 89.25 (+0.01°) | 83.37 (−0.24°) | 87.55 (−0.11°) |
| sequence_3_18 | 54.27 (+0.49°) | 58.15 (+0.21°) | 57.71 (+0.20°) |

What turns the heading is the part both fits share, the z axis's scale
(−0.13 %) and the non-orthogonality. The x and y scales, where the two
differ (−0.14 and −0.15 % from the device, +0.01 and −0.03 % on sequence_3_18
itself), go into the focal lengths the chain estimates: the device's
correction moves them by +0.05–0.06 % on sequence_3_18 and +0.06–0.07 % on
2_11 (both cameras), the own fit by 0.00 and +0.02 %.

The chain cannot pick a correction by itself either. Its final cost and, in
brackets, the IMU's rotation residual per factor:

| Sequence | Without | The device's | Its own fit | CP Score, with the device's |
|---|---:|---:|---:|---:|
| sequence_1_20 | 91,149 (6.10) | **89,646** (5.10) | | −11.0 |
| sequence_2_11 | **109,454** (3.83) | 110,625 (4.18) | 109,663 (3.87) | −5.9 |
| sequence_3_18 | 203,355 (3.91) | 205,841 (4.62) | **203,274** (3.85) | +3.9 |

On sequence_1_20 the correction fits the cameras better and loses 11
points; on 3_18 it fits them worse and gains 3.9. Even the correction fitted
on the sequence's own ground truth loses on 2_11. The gyroscope's calibration
is not something the chain could correct on the test set, and the
correction stays not kept.

### All twelve training sequences under the seeds

The seeds of [How far the chain moves for
nothing](#how-far-the-chain-moves-for-nothing) covered five sequences. They
now cover all twelve, each with the pass submission 6 runs on it (ALIKED
within the online result's band on R_11_5cp and R_12_10cp, SIFT elsewhere).
sequence_3_17 and 2_12 first ran through the driver as in the baseline
(`--ba-chain`, the data on ext4); sequence_5_11 and 5_12 (Moving platform)
are scored on the control points alone.

| Sequence | As it ran | Seed 1 | Seed 2 | Seed 3 | Seeds 1–3 (mean ± std) |
|---|---:|---:|---:|---:|---:|
| R_11_5cp | 97.02 | 97.41 | 97.15 | 96.50 | 97.02 ± 0.47 |
| R_12_10cp | 79.31 | 78.95 | 80.04 | 81.11 | 80.03 ± 1.08 |
| sequence_1_19 | 82.25 | 82.95 | 83.01 | 82.66 | 82.87 ± 0.19 |
| sequence_1_20 | 88.65 | 84.33 | 85.43 | 85.97 | 85.24 ± 0.84 |
| sequence_2_11 | 89.25 | 88.12 | 88.48 | 88.50 | 88.37 ± 0.22 |
| sequence_2_12 | 51.97 | 50.80 | 47.54 | 57.87 | 52.07 ± 5.28 |
| sequence_3_17 | 79.87 | 80.08 | 79.86 | 80.06 | 80.00 ± 0.12 |
| sequence_3_18 | 54.27 | 55.01 | 54.11 | 54.80 | 54.64 ± 0.47 |
| sequence_4_10 | 59.80 | 58.03 | 57.46 | 57.68 | 57.73 ± 0.29 |
| sequence_4_11 | 71.07 | 70.86 | 71.63 | 71.56 | 71.35 ± 0.43 |
| sequence_5_11 | 51.46 | 51.55 | 51.44 | 51.43 | 51.47 ± 0.07 |
| sequence_5_12 | 5.80 | 5.77 | 5.75 | 5.74 | 5.75 ± 0.02 |
| **Mean of twelve** | 67.56 | 66.99 | 66.83 | 67.82 | 67.21 ± 0.54 |
| **Mean of eleven (not 2_12)** | 68.98 | 68.46 | 68.58 | 68.73 | **68.59 ± 0.13** |

- sequence_2_12 moves by 47.5–57.9 between the seeds; every other sequence
  by 0.02–1.1 (std). With it, the mean of twelve moves by 0.5 for nothing;
  without it, the mean of eleven by 0.13.
- The runs as they ran are lucky only where the chain was tuned: 1.2 points
  above the seeds on the mean of the first five (3.4 on sequence_1_20, 2.1 on
  4_10), 0.2 below them on the mean of the seven others.

A change is now measured on the eleven sequences other than sequence_2_12,
with seeds 1–3, each seed against the same seed. It is kept if it raises the
mean of eleven by about three times its spread (0.4) and raises most of the
eleven. sequence_2_12 is run and reported but does not decide. Three seeds
over the eleven take about eleven hours on the 8 GB GPU PC; the pass's
ALIKED on R_12_10cp (50 minutes a run) and the first five (75 minutes a
seed) take most of it.


### The twelve on Actions

The [`lamaria_training_eval`](../.github/workflows/lamaria_training_eval.yml) workflow runs the twelve
through the submission driver on GitHub Actions, one job each, and scores them with the official
evaluator. With `PASS_ARGS` set, each job also runs the default chain from the same VIO, online windows and
first matching (`--ba-compare`, `--ba-pass-args`), and the table pairs the two and applies the rule above. The
first run ([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45087869339), commit `17da711`) is
the chain as the driver runs it now: SIFT everywhere (the R sequences had ALIKED in the pass above, on a
GPU), the temperature terms by day, the low-light pass with the gyroscope matrix, the rematch:

| Sequence | As it ran above | Actions | Change |
|---|---:|---:|---:|
| R_11_5cp | 97.02 | 88.11 | −8.91 (SIFT for ALIKED) |
| R_12_10cp | 79.31 | 63.75 | −15.56 (SIFT for ALIKED) |
| sequence_1_19 | 82.25 | 85.32 | +3.07 |
| sequence_1_20 | 88.65 | 86.44 | −2.21 |
| sequence_2_11 | 89.25 | 88.62 | −0.63 |
| sequence_2_12 | 51.97 | 51.02 | −0.95 |
| sequence_3_17 | 79.87 | 80.38 | +0.51 |
| sequence_3_18 | 54.27 | 57.77 | +3.50 |
| sequence_4_10 | 59.80 | 68.23 | +8.43 |
| sequence_4_11 | 71.07 | 76.05 | +4.98 |
| sequence_5_11 | 51.46 | 65.54 | +14.08 |
| sequence_5_12 | 5.80 | 6.41 | +0.61 |
| **Mean of eleven (not 2_12)** | 68.98 | **69.69** | +0.71 |

Per track on Actions: Short 80.91, Medium 69.82, Long 69.07, Low light 72.14, Moving platform 35.97 (mean of
twelve 68.14). The low-light pass with the gyroscope matrix shows on both low-light sequences (+8.4, +5.0)
and on the test set (+4.7 on the track, submission 11). The two R sequences lose 9 and 16 points without
ALIKED, which the runners have no GPU for; sequence_5_11 gains 14 points, not looked into
yet. A run takes about 2 h 40 min for the twelve at six at a time.
This run is the reference for later ones with `PASS_ARGS`.

**The gyroscope bias random walk at 3× in the pass** (`PASS_ARGS="--gyro-rw-scale 3"`, against the
default 10×; [run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45110045079)). With the
temperature terms taking part of the bias's change by day, a tighter walk might hold the heading on the
one-way walks:

| Sequence | Default | 3× | Change |
|---|---:|---:|---:|
| R_11_5cp | 88.11 | 87.49 | −0.63 |
| R_12_10cp | 63.93 | 63.42 | −0.51 |
| sequence_1_19 | 85.34 | 83.40 | −1.94 |
| sequence_1_20 | 86.45 | 85.89 | −0.56 |
| sequence_2_11 | 88.62 | 89.38 | +0.75 |
| sequence_2_12 | 51.02 | 57.34 | +6.33 |
| sequence_3_17 | 80.36 | 80.00 | −0.36 |
| sequence_3_18 | 57.77 | 58.05 | +0.29 |
| sequence_4_10 | 68.23 | 72.21 | +3.98 |
| sequence_4_11 | 76.05 | 67.70 | −8.35 |
| sequence_5_11 | 63.22 | 63.70 | +0.48 |
| sequence_5_12 | 6.18 | 6.26 | +0.08 |

The eleven lose 0.62, five of them gain: not kept. sequence_3_18, the drift the change was for, moves by
+0.29; sequence_2_12's +6.3 is within its ±5 between runs. The day sequences without 2_12 lose 0.42 on
average, the two low-light ones split (+4.0, −8.4). The default chain reproduces the first run within
0.2 except sequence_5_11 (65.54 → 63.22), so a single CI run of a sequence moves by up to about 2 points.
### A ride the VIO halves

Keyframes on a moving platform are easy to find without ground truth: the
accelerometer norm varies by less than 0.5 m/s² over 4 s while the
trajectory still moves faster than 0.5 m/s. That marks 83–166 s of
sequence_5_12 (the tram; and 10 s around it), 119–188 s of sequence_5_11 (the
funicular) and nothing on sequence_3_18. The tracks of the cabin, whose observations the
rotation alone explains within 3 px, are already gone, though: dropping
them leaves sequence_5_12's landmarks the same (310,282 against 310,284),
and of sequence_5_11's 1,047 only 78 pass the triangulation check. The BA
keeps the ride the VIO gives it. Starts with the ride's displacements scaled
(first solve, sequence_5_12):

| Ride ×  | Ride length against the survey | Final cost | CP Score |
|---|---:|---:|---:|
| 1 (60 iterations, the others 30) | 0.50 | 131,722 | 8.05 |
| 1.5 | 0.70 | 130,613 | 5.21 |
| 2 | 0.92 | 130,122 | 4.44 |
| 2.5 | 1.15 | 129,381 | 3.67 |

The cost falls past the true length, so it cannot choose the factor, and the
score is set elsewhere: after the ride the CP errors (pipeline) stay at 2–16 m
for 13 minutes and grow to 24–37 m in the last five, where the distances
between the CPs come out 15–42 % too long after the Sim(3) fit.

Nor is the ride's length an accelerometer bias the solve made up. Over the
ride the first solve's accelerometer bias changes by 0.07 m/s² on one axis,
seven times its random walk's 1σ; with a random walk ten times stiffer
(`--accel-rw-scale 0.1`) it stays within 0.01 m/s², but the ride's
displacement from 80 s to 170 s stays 157 m and the score 8.11 (4.73 from
the ride doubled). The directions between consecutive CPs show what is left: in
every solution (pipeline, online, ride doubled) the first one, across the
ride, points 16–20° off, the next twelve 0.7–5.4° off, and the last three
+21°, −68° and +23° off.

### The rides, again

With the chain of [The first minutes, online](#the-first-minutes-online)
(pass with the looser random walk), sequence_5_11 scores 58.88 and
sequence_5_12 7.41. On sequence_5_11 every CP after the funicular is within
1.6 m and only the one before it misses (32.8 m); lengthening the ride by
1.19 or 1.25 (diagnosis, displacements rescaled) gives 61.17 and 63.62.

On sequence_5_12 the ride is not halved any more but folded. The solve
runs forward about 220 m at 3–6 m/s from 80 s to 130 s, stops at 132 s and
goes back 65 m by 186 s, so the first two CPs (19 s and 208 s) come out 151 m
apart against 257 m. The tram does not stop there: in consecutive frames
1 s apart at 146 s and 152 s the street outside shifts as much as at 95 s,
and the outer camera's parallax after removing the rotation stays at 4–8°
as on the ride (the inner camera, which sees the cabin and an advert inside
it, 1–2°). The solve does not take that turn from the cameras. Without any
camera observation from 78 s to 188 s, with the accelerometer bias held at
zero (prior 0.003 m/s², random walk ×0.01), or with the triangulation gate
at 20 px (and a 0.3° minimum angle), its velocities over the ride stay within
0.5 m/s of the pass and the score at 7.36–8.00. Over 110 s the IMU alone
cannot hold a ride: a tilt 0.3° off (a gyro bias 0.05 mrad/s off) leaks
0.05 m/s² of gravity into the direction of travel, a few m/s after a minute,
and the rectified IMU dead-reckoned from 78 s ends 808 m away. The solve
keeps the ride it starts from.

The last four minutes are not a scale error. Counted on the accelerometer
(peaks of the 1–3.5 Hz band at least 3 m/s² prominent, windows of 30 s at
1.5–2.2 steps/s), the pseudo-GT's stride varies by 4.7–11 % over the
steady-walking windows of six day sequences, and the solve's stride on
sequence_5_12 stays at 0.81 m (4.1 %) to the end; the CP chords there are
off by the turns (+21°, −68°, +23°). Rescaling the end by 0.8 (diagnosis)
gives 14.18: the walk after the ride still drifts from 2 m to 15 m.

### The last three control points of sequence_5_12

The turns are in the control points, not in the walk. In the default chain of run 49385401376 (CP Score
6.47), with a 2D similarity fitted on CPs 4–11, the trajectory where it sees tag 14 (8473) is 7 m from
where 8474 is surveyed, and where it sees tag 15 (8474) 8 m from 8475, while CPs 2–13 stay within
0.4–3.7 m. The chords agree with the shifted labels to 1 % (CP 13→14: 99.5 m against 101.4 m from 8641
to 8474; 14→15: 50.1 m against 50.8 m from 8474 to 8475), and so does the height: with CP 13's vertical
offset, tags 14 and 15 come out at 53.8 m and 56.4 m, the survey of 8474 and 8475 at 53.8 m and 56.5 m.
The trajectory where it sees tag 16 (8475) is 10 m higher than 8475, and the recording ends before tag 17
(8477) is seen.

Scored with 8473 given 8474's survey, 8474 given 8475's and 8475 left out (diagnosis only, not the
benchmark's file), the same estimate scores **36.98** (recall at 1 m 16.7 %) against 6.47, with CPs 14 and
15 at 1.0 and 1.6 m. The VIO alone goes from 7.83 to 18.20. What is left is the ride: CP 0, before it, is
64 m off and CP 1, after it, 13 m. sequence_5_12's score in the training tables is mostly this labelling,
the same for every method, and moves little with what the chain does after the ride.

### Finding the rides the VIO missed

On the test set, sequence_5_5 and 5_6 still score 3.1 and 2.4 with both
cameras' features (submission 4, [lamaria_test_results.md](lamaria_test_results.md)):
through a door's windows too few street tracks last, and the VIO and the BA
keep the cabin's standstill (sequence_5_5: about 35 m from 10.5 to 12.7 min).
The IMU shows such a ride without ground truth. Over 10 s windows, compare
the trajectory's velocity change with the accelerometer integrated in the
trajectory's orientation, its body-frame bias and the gravity vector fitted by
least squares on the windows outside the runs without steps (the 1.4–2.6 Hz
band of the accelerometer norm under 0.05 (m/s²)² for 30 s or more). On the
walks the two agree within 0.23–0.29 m/s at the median. In 3–4 windows of a
missed ride they differ by more than 1 m/s (sequence_5_5, 5_6, and 5_9 in
submission 3); in none of a ride the trajectory keeps (sequence_5_9 in
submission 4, training sequence_5_11 and 5_12).

Bridging such a ride with the IMU is not accurate enough, though.
Dead-reckoned from the trajectory's state where the run starts, the
gyroscope bias fitted to meet its orientation where the run ends and a
constant acceleration to meet its velocity there, the ride between training
sequence_5_12's CPs at 18 s and 208 s comes out 433 m against 257 m surveyed
(the trajectory: 263 m), and sequence_5_11's between 9 s and 264 s 167 m
against 203 m (the trajectory: 173 m). About 1° of tilt while the vehicle
accelerates is enough ([The rides, again](#the-rides-again)). The
trajectory's own orientation is no better: inside a missed ride the VIO tilts
to explain the vehicle's acceleration away, and dead reckoning in it gives
sequence_5_9's ride 265 m, against the 447 m of the run that kept it. Nor does
the velocity check see a wrong speed held constant, which is how
sequence_5_11's trajectory stays 15 % short and still passes. The chain does
not bridge rides.

### The platform filter where it stays off

The platform filter ([`platform.rs`](../pipelines/basalt/src/platform.rs))
turns on where enough tracks move beyond the gyroscope's rotation with one
common translation: at least 8 of them and 15 % of those it evaluates, in 14 of
20 frames, while the accelerometer is quiet. Its test, run on KLT tracks of the
rides (forward-backward within 0.5 px; they last longer than the VIO's, so the
counts are an upper bound), per camera (cam0 / cam1):

| Ride | Translation inliers per frame (median) | Their share | 20-frame windows that turn the filter on |
|---|---:|---:|---:|
| training sequence_5_12, 83–166 s | 76 / 40 | 34 % / 19 % | 83 % / 64 % |
| test sequence_5_5, 10.5–12.7 min (missed) | 7 / 8 | 7 % / 7 % | 21 % / 12 % |
| test sequence_5_6, 14.0–15.5 min (missed) | 4 / 6 | 2 % / 3 % | 7 % / 11 % |
| test sequence_5_9, 5.2–7.0 min (kept since submission 4) | 19 / 25 | 19 % / 22 % | 48 % / 56 % |

On a walk (sequence_5_12, 20–70 s) 2 % of cam0's windows would, as the
accelerometer is rarely quiet there.

Looser thresholds (`VISLOC_PLATFORM_PARAMS=min_inliers=5,min_inlier_share=0.05,evidence_on=10`)
let the VIO move through sequence_5_5's tram ride: 201 m of path and 165 m
net from 10.5 to 12.7 min, against 56 m and 3 m in submission 6, with the
walks before and after within 1 % of its path. They find 55 rides there,
though, and false ones on the training sequences, whose VIO loses (CP Score
of the VIO alone):

| Sequence | Default thresholds | Looser | Rides (frames), default → looser |
|---|---:|---:|---|
| sequence_5_12 | **6.40** | 5.05 | 10 (1,843) → 16 (1,933) |
| sequence_5_11 | **39.34** | 33.59 | 13 (1,533) → 21 (1,892) |

The defaults stay. Loosening only while the accelerometer disagrees with the
VIO's velocity ([Finding the rides the VIO missed](#finding-the-rides-the-vio-missed))
would leave the training sequences as they are, but nothing in the training
set could show what it does on a missed ride.

Nor does a missed ride made on purpose. With a training ride frozen in the
VIO (standing still through it, the rest moved back by its displacement), the
chain keeps the standstill whatever matches its pass:

| Sequence | Chain from the real VIO | Ride frozen: SIFT | ALIKED, essential matrix | ALIKED, two essential matrices¹ |
|---|---:|---:|---:|---:|
| sequence_5_12 (83–166 s) | 5.80 | 6.62 | 6.62 | 6.93 |
| sequence_5_11 (119–188 s) | **51.46** | 44.47 | 44.44 | 44.33 |

¹ A second essential matrix fitted to the first one's outliers (the street
outside the cabin); an experiment, not kept.

On sequence_5_12 the chain from the real VIO covers 267 m between the CPs at
19 s and 208 s (surveyed: 257 m), and the frozen ones 1 m with SIFT and 13 m
with the two essential matrices. The solve moves a trajectory only near where
it starts, and the street's observations do not triangulate from a standstill.

### Low light: matching guided by the solve

Matching the low-light sequences again, guided by the pipeline's final
trajectory instead of the VIO, and running the pipeline once more from the
VIO (30 iterations):

| Sequence | First solve | + `loop-correct` | + second solve |
|---|---:|---:|---:|
| sequence_4_10, VIO-guided matches | 63.44 | 63.09 | 67.81 |
| sequence_4_10, solve-guided matches | **69.11** | **69.57** | **71.13** (pose recall 74.5 %) |
| sequence_4_11, VIO-guided matches | **57.22** | **56.47** | **56.49** |
| sequence_4_11, solve-guided matches | 54.47 | 54.05 | 53.97 |

The track mean moves by 0.4: within the spread of the flat directions.

### Online mode

`online` runs the solve as the data comes in. Every 60 keyframes (30 s) it
solves the latest 480 (240 s) from the trajectory so far, with 10
iterations, two rotation segments and the revisits inside the window, and
carries the window's last correction to the frames after it. A match or a
revisit between keyframes i < j uses the VIO poses of i and j only, so the
batch matches and revisits are what a system running alongside the VIO
would have found by the time of j, and no window sees data after its last
keyframe. The window's first keyframe stays at its earlier estimate (the
solve's gauge prior).

Each window starts from the biases, velocities, camera rotations and focal
lengths of the one before. From zero the gyro bias needs about 30
iterations to settle in a 480-keyframe window (sequence_1_19), and with 10
the windows let it wander and the heading drift: started fresh, the online
sequence_1_19 scored 54.67 and its heading ran −1.9° … +2.9°; warm-started,
it stays within ±0.65°.

From the batch pipeline's VIO, with its matches and revisits, `--loops`,
the keypoint-size noise and `--est-focal` (not on the moving platform); two
sequences at a time on 4 cores, two threads each:

| Sequence | Batch pipeline | Online | Pose recall @ 1 m, online | Online run / recording |
|---|---:|---:|---:|---:|
| sequence_1_19 | **88.16** | 75.73 | 86.9 % | 0.69 |
| sequence_1_20 | 49.00 | **65.37** | 60.5 % | 0.76 |
| sequence_2_11 | **85.46** | 83.12 | 100.0 % | 0.67 |
| sequence_2_12 | **20.82** | 19.87 | 1.6 % | 1.34¹ |
| sequence_3_17 | **71.43** | 70.33 | 80.3 % | 0.73 |
| sequence_3_18 | 36.13 | **57.87** | 51.2 % | 0.76 |
| sequence_4_10 | 67.81 | **69.79** | 72.4 % | 0.40 |
| sequence_4_11 | 56.49 | **61.03** | 55.0 % | 0.42 |
| sequence_5_11 | **60.32** | 55.95 | – | 0.65 |
| sequence_5_12 | **7.73** | 5.17 | – | 0.58 |
| **Mean** | 54.34 | **56.42** | | |

¹ Alongside four other jobs; the others two at a time.

The one-way routes gain the most. Against the pseudo-GT after the
evaluator's Sim(3) fit, per 120 s window:

| Sequence | Heading error, range: batch | online | Sim(3) scale: batch | online | Mean 2D error: batch | online |
|---|---:|---:|---:|---:|---:|---:|
| sequence_1_19 | 1.26° | 1.00° | 0.9973 | 0.9999 | 0.34 m | 0.55 m |
| sequence_1_20 | 4.14° | 1.83° | 1.0056 | 1.0036 | 1.67 m | 0.90 m |
| sequence_2_11 | 0.57° | 0.26° | 1.0061 | 1.0030 | 0.36 m | 0.39 m |
| sequence_3_18 | 8.09° | 2.40° | 1.0210 | 1.0048 | 4.09 m | 1.48 m |

The batch solve keeps the heading drift of its starting trajectory over the
whole recording (see [The solution keeps its starting point's
drift](#the-solution-keeps-its-starting-points-drift)); on sequence_3_18 it
starts 6.3° off like the VIO. Online, the VIO's drift comes in 30 s at a
time, and each window starts from a first keyframe at the earlier windows'
estimate and from their gyro bias, so only a little of it stays. On
sequence_2_12 the heading error builds up in the first minutes, while the
windows are still short: −6.0° in the first 120 s window against the
median (batch −5.6°, VIO −4.1°). Where revisits tie the whole recording
together (sequence_1_19, sequence_2_11), the batch solve is better: a
window sees the revisits within its 240 s only. Low light gains too, as
with fewer iterations (see [Iterations](#iterations)). The moving platform
does not.

### Online, then one batch pass

After the recording, the batch pipeline's steps (`solve --save-states`,
`loop-correct`, `solve --loops`, the same options and iterations) can start
from the online trajectory instead of the VIO:

| Sequence | Batch pipeline | Online | Online + batch pass (pose recall @ 1 m) |
|---|---:|---:|---:|
| sequence_1_19 | **88.16** | 75.73 | 79.20 (89.4 %) |
| sequence_1_20 | 49.00 | 65.37 | **73.03** (90.2 %) |
| sequence_2_11 | 85.46 | 83.12 | **85.55** (100.0 %) |
| sequence_2_12 | **20.82** | 19.87 | 16.57 (0.0 %) |
| sequence_3_17 | 71.43 | 70.33 | **75.57** (79.4 %) |
| sequence_3_18 | 36.13 | 57.87 | **67.39** (68.2 %) |
| sequence_4_10 | 67.81 | **69.79** | 51.44 (22.1 %) |
| sequence_4_11 | 56.49 | **61.03** | 52.33 (39.1 %) |
| sequence_5_11 | 60.32 | 55.95 | **61.16** |
| sequence_5_12 | **7.73** | 5.17 | 7.66 |
| **Mean** | 54.34 | 56.42 | 56.99 |

By day the pass keeps the online heading and adds the revisits across the
whole recording: after its first solve the heading error of sequence_3_18
spans 2.13° per 120 s window (online 2.40°, batch 8.09°) and the mean 2D
error falls to 0.88 m (1.48 m, 4.09 m); on sequence_1_20, 1.23° and 0.59 m.
In low light it drifts again, as with more iterations: sequence_4_10's
heading error runs −1.6° … +2.4° after its first solve, against −1.2° …
+0.6° online. The online result in low light and the pass elsewhere,
chosen by track and not by sequence, average **59.70**:

| Track | Batch pipeline | Online, then the pass (low light: online) |
|---|---:|---:|
| Short | 68.58 | **76.12** |
| Medium | **53.14** | 51.06 |
| Long | 53.78 | **71.48** |
| Low light | 62.15 | **65.41** |
| Moving platform | 34.03 | **34.41** |
| **Mean** | 54.34 | **59.70** |

### Real time

A window finished within the 30 s of data the next one waits for (12–23 s
on average per sequence, at most 28.0 s), except 6 of the 34 of
sequence_1_20 (up to 34.8 s; the next ones caught up) and those of
sequence_2_12, which ran alongside four other jobs. What each stage takes
at the recording's pace, in CPU seconds per second of recording (4 cores;
the VIO from its CPU time while it waited for the frames as they arrived):

| Stage | Cores |
|---|---:|
| VIO, Basalt `euroc_config` | 1.47 |
| SIFT on the 2 Hz stereo keyframes | 0.85 |
| The same in low light, with non-local means (h = 7, search window 21) | 1.83 |
| The same, h = 11, search window 11 (`--denoise-window 11`) | 1.09 |
| `match` (`--tau-slope 0.3 --tau-max 20`) | 0.22 (0.27) |
| `loops` (candidate stride 2; stride 4) | 1.08; 0.26 |
| `online` (two threads) | 1.1 |
| **Sum, by day, `loops --step 4`** | **3.9** (4.0) |

The VIO of every result above, `euroc_config_big_window_multicam`, runs at
0.42 times real time on these 4 cores; `euroc_config` at 1.95 times. From
it, sequence_2_11 scores 72.50 online (the VIO alone 29.67), against 83.12
from the big-window VIO; with `loops --step 4` 72.48, without the revisits
66.99. Matching and revisits use only the VIO poses of the two keyframes,
and of the 1,579 verified revisits of sequence_2_11 all but one are within
480 keyframes, so both can run on each new keyframe as it arrives. The
search window 11 is as accurate on two 200 s windows of sequence_4_10
(Sim(3) RMSE 0.352 m and 0.516 m, against 0.389 m and 0.486 m with h = 7
and window 21; window 7: 0.835 m).

### The real-time chain on all ten sequences

Basalt's `euroc_config` (in low light `euroc_config_lowlight`, the same with
the 0.5 px KLT threshold), fed from the remote zip as the frames arrive;
matching and revisits (`loops --step 4`) guided by it, the batch features,
then `online`, and by day the batch pass after the recording. In brackets
the same steps from the big-window VIO; the last column is the default
VIO's CPU seconds per second of recording:

| Sequence | VIO | Online | Online + pass | VIO cores |
|---|---:|---:|---:|---:|
| sequence_1_19 | 63.44 (71.96) | 78.20 (75.73) | 79.78 (79.20) | 1.30 |
| sequence_1_20 | 33.55 (38.32) | 56.92 (65.37) | 69.13 (73.03) | 1.34 |
| sequence_2_11 | 29.67 (49.68) | 72.48 (83.12) | 86.50 (85.55) | 1.47 |
| sequence_2_12 | 31.45 (18.03) | **56.41** (19.87) | 47.45 (16.57) | 1.43 |
| sequence_3_17 | 11.20 (50.06) | 37.58 (70.33) | 43.55 (75.57) | 1.57 |
| sequence_3_18 | 19.94 (34.68) | 43.61 (57.87) | 51.33 (67.39) | 1.41 |
| sequence_4_10 | 35.66 (38.99) | 63.58 (69.79) | | 1.49 |
| sequence_4_11 | 41.95 (36.37) | 53.58 (61.03) | | 1.48 |
| sequence_5_11 | 38.55 (43.14) | 52.68 (55.95) | 50.97 (61.16) | 1.37 |
| sequence_5_12 | 10.76 (4.98) | 6.89 (5.17) | 7.54 (7.66) | 2.20 |
| **Mean** | 31.62 (38.62) | **52.19** (56.42) | 55.34 (59.70)¹ | |

¹ Low light: the online result.

On 4 cores and causal, the chain scores 52.19 on average, against 54.34
for the batch pipeline from the big-window VIO after the recording. The
default VIO keeps its heading better on sequence_2_12 (within −1.4° …
+1.1° per 120 s window for the first 22 minutes, against −4.1° in the first
window for the big window), so there the online result is the best of all (56.41,
pose recall 38.8 %) and the batch pass loses 9 points of it; on
sequence_3_17 the default VIO fails (11.20). On the tram of sequence_5_12
it needs 2.2 cores.

Averaging the two chains' results, the second turned onto the first by a
rigid fit, positions averaged and rotations met halfway, beats both where
they agree: sequence_2_11 91.52, sequence_1_19 81.38, sequence_1_20 73.73
(rigid fit residual 0.6–0.9 m). Where one fails the average lands between
them (sequence_2_12 27.77, sequence_3_17 63.36, sequence_3_18 57.23,
sequence_5_11 58.99; residual 2.2–5.2 m); in low light the averaged online
results stay slightly below the big window's (69.43 and 59.26; 1.2–1.3 m).
Averaging below a residual of 2 m and keeping the big-window result above
it gives 60.37 against 59.70, with the 2 m chosen on these sequences. It
needs both chains, twice the VIO and the solves, so it is not part of the
pipeline.

### Matching guided by a drifting VIO

On sequence_3_17 the default VIO's heading drifts steadily, +8.8° … −8.2°
per 120 s window against the pseudo-GT (0.16 mrad/s), and the chain scores
37.58 online. The matches cause it, not the VIO the windows start from:
with the big-window chain's matches, the default VIO's start and its own
revisits, `online` scores 72.00. With the default VIO's matches the windows
end at the same heading however they start: rotations of the new frames
from the gyroscope instead of the VIO (38.77), `--modes yaw` (40.02), 20
iterations per window (42.07) and revisits at candidate stride 2 (37.66)
barely move it. Both chains have as many matches per keyframe offset, but
those only the default VIO's guidance finds lie further off the pseudo-GT's
epipolar geometry (offsets 192–256: median 4.1 px against 3.2 px): the band
(2 px + 0.1 px per keyframe offset, at most 6 px) lets a drifting guide pick
the matches that agree with its drift (at those offsets nearly all of them
are wrong: see [Matches far apart are
wrong](#matches-far-apart-are-wrong)). A wider band, `match --tau-slope 0.3
--tau-max 20`, on the online result of the chain:

| Band | sequence_3_17 | sequence_2_12 | Mean of ten |
|---|---:|---:|---:|
| 2 px + 0.1 px per offset, at most 6 px (the default) | 37.58 | **56.41** | 52.19 |
| + 0.2 px per offset, at most 12 px | 60.64 | | |
| + 0.1 px per offset, at most 20 px | 66.37 | 53.22 | 57.60 |
| + 0.3 px per offset, at most 20 px | **74.95** | 37.75 | **60.54** |

Matching each new keyframe guided by the windows' trajectory as it stands
instead of the VIO raises the default band's sequence_3_17 to 51.46 and
sequence_2_11 to 77.01, but with the wide band it does worse than the VIO
(68.98, and 33.65 on sequence_2_12). An essential matrix fitted to each
pair's wide-band matches by RANSAC keeps fewer good ones (71.28 and 31.11)
and makes the matching five times slower.

The chain with the wide band, online and with the batch pass after the
recording (by day), against the default band:

| Sequence | Online | Online + pass |
|---|---:|---:|
| sequence_1_19 | 76.75 (78.20) | 79.62 (79.78) |
| sequence_1_20 | **81.53** (56.92) | 81.71 (69.13) |
| sequence_2_11 | 79.97 (72.48) | **89.84** (86.50) |
| sequence_2_12 | 37.75 (56.41) | 27.15 (47.45) |
| sequence_3_17 | **74.95** (37.58) | 74.04 (43.55) |
| sequence_3_18 | 54.40 (43.61) | 59.16 (51.33) |
| sequence_4_10 | 64.18 (63.58) | |
| sequence_4_11 | **71.07** (53.58) | |
| sequence_5_11 | 57.56 (52.68) | 57.53 (50.97) |
| sequence_5_12 | 7.24 (6.89) | 7.57 (7.54) |
| **Mean** | **60.54** (52.19) | **61.19** (55.34)¹ |

¹ Low light: the online result.

Causal and within 4 cores, the chain now beats the big-window pipeline run
after the recording (59.70); so do sequence_1_20 (81.53, pose recall
99.3 %, against 73.03) and sequence_4_11 (71.07 against 61.03), and
sequence_3_17 comes within 0.6 of it (74.95 against 75.57). Only
sequence_2_12 loses: there the default VIO's heading was already good, and
the wide band's extra matches turn its first two minutes 3.3° off (1.3°
with the default band). The matching takes about 0.27 cores instead of
0.22.

### Matches far apart are wrong

The matches between keyframes 96 to 256 apart are nearly all wrong. Their
signed distance from the pseudo-GT's epipolar lines (image b; 600 image
pairs per range of offsets) has a sharp peak at zero up to 48 keyframes
apart, a trace of one at 64 and 96, and none at 192–256, where the matches
spread evenly over the band.
Density in % per px on sequence_2_12, wide band:

| Offset (keyframes) | −20 … −8 px | −2 … −1 | −1 … 0 | 0 … 1 | 1 … 2 | 8 … 20 px |
|---|---:|---:|---:|---:|---:|---:|
| 1–4 | 0.2 | 9.1 | 27.7 | 31.4 | 11.9 | 0.2–0.3 |
| 24–48 | 1.0–1.2 | 7.6 | 13.9 | 17.3 | 9.8 | 0.9–1.3 |
| 64 | 1.7–2.2 | 3.5 | 5.2 | 4.1 | 3.6 | 2.3–2.8 |
| 96 | 2.0–2.5 | 3.1 | 3.8 | 4.0 | 2.7 | 2.4–2.6 |
| 192–256 | 2.4–2.7 | 2.9 | 2.0 | 2.4 | 2.3 | 2.1–2.8 |

With the default band they fill its ±6 px the same way, on the real-time
chain's matches of sequence_2_12 and 3_17 and the big-window chain's of
sequence_1_19, 2_11, 3_18 and 4_10 (a small peak at 96–128 on
sequence_2_11 and 4_10 only). Their SIFT distances are those of the right
ones (median 254 against 254 at 192–256 on sequence_2_12), so neither the
descriptor nor the band tells them apart. Within a window they mostly merge
tracks: the triangulation against the trajectory so far (4 px) decides
which observations of a merged track stay, and `--band` drops those more
than 64 keyframes after its first. What the band changed on sequence_3_17
was these matches, not the ones nearer in time. The real-time chain matched
only up to 64 keyframes apart (`--offsets 1,2,3,4,6,8,12,16,24,32,48,64`),
online:

| Sequence | Default band, to 256 | Wide band, to 256 | Default band, to 64 | Wide band, to 64 |
|---|---:|---:|---:|---:|
| sequence_1_19 | **78.20** | 76.75 | 76.07 | 73.28 |
| sequence_1_20 | 56.92 | 81.53 | 61.58 | **85.71** |
| sequence_2_11 | 72.48 | **79.97** | 76.99 | 79.85 |
| sequence_2_12 | **56.41** | 37.75 | 23.18 | 10.58 |
| sequence_3_17 | 37.58 | 74.95 | **76.82** | 76.62 |
| sequence_3_18 | 43.61 | 54.40 | 61.32 | **64.70** |
| sequence_4_10 | 63.58 | **64.18** | 62.20 | 54.63 |
| sequence_4_11 | 53.58 | **71.07** | 50.97 | 55.45 |
| sequence_5_11 | 52.68 | 57.56 | 54.45 | **58.73** |
| sequence_5_12 | 6.89 | 7.24 | **8.43** | 8.07 |
| **Mean** | 52.19 | **60.54** | 55.20 | 56.76 |

Without the far matches the windows hold the heading on their own: per
120 s window against the pseudo-GT, within ±0.55° on sequence_1_19, 1_20,
2_11, 3_17 and 3_18 (wide band), where the VIO's error reaches 2.3°, 5.7°,
5.2°, 8.8° and 13.0°. Where they lose is the start of sequence_2_12
(−7.05° in the first two minutes, 9.4° of turn over the first 22 minutes)
and of sequence_4_11 (−3.47°), and low light on sequence_4_10 (−1.2° …
+2.2°). There the far matches pull the solve back: on sequence_2_12 to the
VIO's heading, which stays within ±1.1° for 20 minutes (the default band
−1.32° … +0.84°, the wide band −3.33° … +0.89°); on sequence_4_11 the wide
band starts at −0.67°, better than the VIO's −3.29°. On the mean the wide
band with the far offsets stays ahead, and stays the chain's.

Two ways to get the pull without the wrong matches do not. A looser gyro
bias random walk online (wide band to 64) mends the starts (sequence_2_12
−2.66° in the first two minutes, sequence_4_11 −0.58°) but turns the others
off (sequence_3_18 +1.24° against +0.23°). A prior that keeps the rotation
change over every 64 keyframes within 0.3° or 1° of the VIO's changes
nothing: over 32 s the solve's own matches fix the rotation far more
tightly.

| Sequence | Wide band, to 64 | Gyro bias random walk ×10 | ×100 | VIO rotation prior 1° | 0.3° |
|---|---:|---:|---:|---:|---:|
| sequence_2_12 | 10.58 | 30.17 | 30.05 | 10.67 | 12.48 |
| sequence_4_11 | 55.45 | 65.71 | **65.94** | 55.28 | 53.74 |
| sequence_3_18 | **64.70** | 58.58 | 56.83 | 64.67 | 63.08 |
| sequence_1_20 | 85.71 | 78.98 | 73.71 | **85.83** | 84.63 |
| sequence_3_17 | 76.62 | | | 77.16 | **80.10** |

### The first minutes, online

The gyroscope disagrees with the solved rotations in the first minutes of
every recording while the device warms up ([The first minutes of a
recording](#the-first-minutes-of-a-recording)), and the windows' random walk
(1e-7) keeps their bias constant there. Online, sequence_2_12 starts 3.33°
off the pseudo-GT's heading and comes to +0.89° after 22 minutes. Ten times
looser everywhere, its first two minutes are −1.27° off, but the heading
wanders later in low light (sequence_4_10: 3.6° of spread per 120 s window
against 2.9°). `--gyro-rw-warmup 10 --gyro-rw-warmup-s 300` loosens it at
the start only: by 1 + 9 e^(−t / 300 s) at t seconds into the recording
(10 at the start, 4.3 after five minutes, 2.2 after ten). sequence_2_12's
heading then spans −1.33° … +0.56° online (−3.33° … +0.89° without) and
−1.73° … +1.23° after the pass (−3.45° … +1.91°). The wide-band chain,
online and with the batch pass after the recording, both solves of the pass
with the same warm-up:

| Sequence | Online | Random walk ×10 | Warm-up | Online + pass | Warm-up, + pass | Warm-up, + pass with ×10 |
|---|---:|---:|---:|---:|---:|---:|
| sequence_1_19 | 76.75 | **78.16** | 77.52 | 79.62 | 79.48 | **81.35** |
| sequence_1_20 | 81.53 | 81.01 | **81.79** | 81.71 | 81.71 | **86.20** |
| sequence_2_11 | **79.97** | 76.57 | 78.39 | 89.84 | **90.13** | 87.65 |
| sequence_2_12 | 37.75 | 51.51 | **56.00** | 27.15 | 43.07 | **51.96** |
| sequence_3_17 | **74.95** | 70.91 | 72.63 | 74.04 | 76.37 | **80.47** |
| sequence_3_18 | **54.40** | 53.11 | 53.93 | **59.16** | 58.94 | 54.32 |
| sequence_4_10 | **64.18** | 52.68 | 61.09 | | | |
| sequence_4_11 | 71.07 | **71.43** | 68.47 | | | |
| sequence_5_11 | **57.56** | 56.80 | 56.98 | 57.53 | 58.02 | **58.88** |
| sequence_5_12 | **7.24** | 7.12 | 7.15 | **7.57** | 7.32 | 7.41 |
| **Mean** | 60.54 | 59.93 | **61.40** | 61.19¹ | 63.03² | **64.35**² |

¹ Low light: the online result. ² Low light: the online result without the
warm-up, which costs both low-light sequences (−3.1 and −2.6; with it the
mean is 62.46). In low light the matches pin a moving bias less well, as
with the looser random walk throughout.

By track, with the leaderboard's GroundedSLAM (test set, 2026-10-17):

| Track | Online + pass | Warm-up, + pass | Warm-up, + pass with ×10 | GroundedSLAM |
|---|---:|---:|---:|---:|
| Short | 80.67 | 80.60 | **83.78** | 80.2 |
| Medium | 58.50 | 66.60 | **69.81** | 61.6 |
| Long | 66.60 | **67.66** | 67.40 | 59.9 |
| Low light (online, no warm-up) | 67.63 | 67.63 | 67.63 | **67.7** |
| Moving platform | 32.55 | 32.67 | 33.15 | **41.9** |
| **Mean** | 61.19 | 63.03 | **64.35** | 62.3 |

The pass with the warm-up alone still costs sequence_2_12 13 points (56.00
online): its solves keep one bias for the whole 28 minutes after the
warm-up, where each online window has its own. With the random walk ten
times looser in the pass (`--gyro-rw-scale 10` in both solves, on top of the
warm-up) it loses 4 (51.96), and six of the eight day sequences gain
(sequence_1_20 +4.5, 3_17 +4.1; 2_11 −2.5 and 3_18 −4.6).

In low light the pass still loses to the online result. From the wide-band
online results (no warm-up), sequence_4_10 and 4_11 score 54.40 and 62.27
after the pass, and 66.27 and 67.27 with its random walk ten times looser,
against 64.18 and 71.07 online (mean 66.77 against 67.63), so low light
keeps the online result. [`scripts/lamaria_ba_chain.py`](../scripts/lamaria_ba_chain.py)
runs these steps per track and reproduces the scratch runs: sequence_1_20
online 81.79, after the pass 86.20.

### Matching again after the pass

The Short test sequences furthest behind GroundedSLAM are fast walks (1.1–1.4
m/s) along open streets, 270–670 m across, where the sequences close to it
mostly wander within 160–280 m at 0.75–1.16 m/s
([lamaria_test_results.md](lamaria_test_results.md#against-groundedslam-sequence-by-sequence)).
Training R_12_10cp (1WM093701G1276, 17 minutes, 604 m across, 1.18 m/s, wide
streets and distant buildings) is one of them. Through the test pipeline:

| Stage | CP Score | CP recall at 1 m | Pose recall at 5 m |
|---|---:|---:|---:|
| VIO | 22.85 | 0 % | 43.8 % |
| Online | 60.75 | 40 % | 100 % |
| Loop-corrected after the pass's first solve | 62.82 | 50 % | 100 % |
| The pass with the revisits (submitted) | 61.09 | 40 % | 100 % |

The VIO's heading drifts linearly, +13.1° over 1,011 s (0.78°/min; the VIO
of sequence_1_20, 2_12, 3_18 and 4_11 drifts 0.14–0.32°/min), since the
windows do not settle the gyroscope bias. The pass's bias, [3.3, 20.6,
4.2]·10⁻⁴ rad/s, matches one fitted against the pseudo-GT ([3.6, 20.9,
3.8]·10⁻⁴ over 120 s windows on average), and the chain leaves 1.5° of the
heading drift. What is left are slow swings of the local scale (0.979–1.026
in 120 s windows) and of the heading (−1.2° … +0.7°); within a window the
error is 0.18 m. Corrected per 60 s
window from the pseudo-GT (diagnosis only), the scale alone gives 68.69, the
heading alone 65.82, both 96.09.

Matching once more, guided by the pass's trajectory (the same band and
revisit search), then one more solve with the revisits, started from the
pass's result:

| Matches guided by | CP Score |
|---|---:|
| The VIO (as in the chain; the extra solve alone) | 60.48 |
| The pass's trajectory | **64.30** |
| The pseudo-GT, filled in between its 5 Hz poses with the VIO (diagnosis only) | 64.53 |

The band lets the VIO's drift choose matches that agree with it ([Matching
guided by a drifting VIO](#matching-guided-by-a-drifting-vio)); the pass's
trajectory does as well as the pseudo-GT, so better guidance gets no more
here. The accelerometer bias moves by 0.06 m/s² (z) over the first two
minutes, but loosening its random walk there like the gyroscope's (×10,
decaying over 300 s) does not help (64.08).

`lamaria_ba_chain.py --rematch` adds these steps by day (work/rematch, result
ba3.tum), and the submission driver runs them by default. On the eight day
training sequences, one GitHub Actions run (the pass, then matched again
from the same VIO):

| Sequence | The pass | Matched again |
|---|---:|---:|
| sequence_1_19 | 81.75 | 82.25 |
| sequence_1_20 | 86.21 | 86.98 |
| sequence_2_11 | 88.84 | 89.02 |
| sequence_2_12 | 51.96 | 51.97 |
| sequence_3_17 | 79.88 | 80.03 |
| sequence_3_18 | 54.33 | 54.28 |
| sequence_5_11 | 66.27 | 66.77 |
| sequence_5_12 | 6.77 | 6.76 |
| **Mean** | 64.50 | **64.76** |

None loses more than 0.05; the gain is large only where the VIO's heading
drifts fast, as on R_12_10cp. sequence_2_12, whose heading goes wrong in its
first minutes, does not move.

### Learned features

SIFT rarely finds a landmark again as the view changes (see [Where the second
sequences' heading drift comes from](#where-the-second-sequences-heading-drift-comes-from)).
`features --extractor aliked|disk|superpoint` replaces it with one of
[LightGlue](https://github.com/cvg/LightGlue)'s learned extractors on the GPU,
and `match` and `loops` then match with LightGlue instead of the ratio test.
The VIO's epipolar band stays as the filter of LightGlue's matches, and `loops`
keeps its essential-matrix check. The learned keypoints have no size, so their
observations keep `--pixel-sigma`. (SuperPoint's weights are licensed for
non-commercial use only; ALIKED's and DISK's are not restricted.)

Each extractor keeps its 1,024 best keypoints per image (`--num-features 1024
--detection-threshold 0`). With the same number in every image, LightGlue
matches 16 image pairs per call: one pair per call takes about 27 ms on an 8 GB
GPU whatever the number of keypoints, 16 pairs of 1,024 keypoints 9 ms per pair
in half precision (98.8 % of the matches of LightGlue one pair at a time).
sequence_3_18's 97,000–103,000 image pairs take 15–16 min, against 73 s for
SIFT's ratio test on eight cores.

[`scripts/lamaria_track_stats.py`](../scripts/lamaria_track_stats.py) counts
how often a solve's landmarks are found again. It projects each landmark into
both cameras of every keyframe within 32 of its observed span; of the keyframes
where it lands inside an image, it counts those that observe it. For SIFT on
sequence_3_18 that is 7.8 % (the 8.9 % above came from a smaller count, 564,507
keyframes against 17.2 million). Each variant below runs the pass's first solve
(`ba1`) from the chain's online result, with the chain's options and its own
features and VIO-guided matches. (On this machine the chain itself ends at
54.27 on sequence_3_18, 64.61 on R_12_10cp and 88.65 on sequence_1_20, against
54.28, 64.30 and 86.98 on GitHub Actions.)

| sequence_3_18 | SIFT | ALIKED | DISK | SuperPoint |
|---|---:|---:|---:|---:|
| Keyframes that see a landmark and observe it | 7.8 % | 7.8 % | 7.8 % | 7.5 % |
| Keyframes per landmark, mean (99th percentile) | 3.07 (14) | 2.83 (10) | 2.96 (11) | 2.72 (10) |
| Landmarks | 439,618 | 387,907 | 467,008 | 343,315 |
| Tracks dropped with two features in one image | 12,095 | 54,182 | 35,068 | 36,811 |
| Not observed, a keypoint within 3 px | 23.8 % | 12.9 % | 13.2 % | 15.3 % |
| Cost per observation | 0.14 | 0.32 | 0.37 | 0.45 |
| CP Score | **54.35** | 49.02 | 48.75 | 49.22 |
| Pose recall at 1 m | **41.2 %** | 32.0 % | 29.3 % | 35.8 % |

| R_12_10cp | SIFT | ALIKED | DISK | SuperPoint |
|---|---:|---:|---:|---:|
| Keyframes that see a landmark and observe it | 7.0 % | 7.1 % | 7.1 % | 6.7 % |
| Keyframes per landmark, mean (99th percentile) | 3.03 (14) | 2.91 (11) | 3.08 (12) | 2.67 (9) |
| Landmarks | 179,017 | 181,794 | 223,316 | 158,822 |
| Tracks dropped with two features in one image | 6,540 | 24,726 | 17,692 | 17,928 |
| Not observed, a keypoint within 3 px | 25.1 % | 14.0 % | 11.8 % | 16.2 % |
| Cost per observation | 0.14 | 0.30 | 0.35 | 0.45 |
| CP Score | 63.27 | **68.15** | 62.02 | 64.42 |
| Pose recall at 1 m | 51.3 % | **84.3 %** | 51.8 % | 59.6 % |

"Not observed, a keypoint within 3 px" is the share of the images that see a
landmark without observing it where a keypoint lies within 3 px of its
projection; at their densities, chance alone gives about 9 % for SIFT and 7 %
for the learned keypoints.

None of them finds the landmarks again more often, and the longest tracks get
shorter. The learned detectors fire at the same point less often than SIFT as
the view changes; their keypoints are less precise (2.1–3.3 times SIFT's cost
per observation, as on sequence_4_10's window in [Low light: features after
denoising](#low-light-features-after-denoising)); and LightGlue's matches
disagree more between image pairs, so 2.7–4.5 times as many tracks are
dropped. ALIKED on sequence_1_20 gives the same picture (7.4 % against 7.5 %,
first solve 87.53 against 88.00).

The first solve's score follows none of this: ALIKED loses 5.3 on
sequence_3_18 and gains 4.9 on R_12_10cp, where DISK loses 1.3 and SuperPoint
gains 1.2. As the tracks are no longer than SIFT's, the eight day sequences were
not run.

ALIKED's gain on R_12_10cp is spread over the whole sequence. Against the
pseudo-GT (one similarity for the whole trajectory), its first solve is 0.77 m
off on average, against 0.98 m for SIFT's. The scale and heading of each 60 s
window, fitted to the pseudo-GT after that alignment, wander a little less:
scale 0.986–1.036 against 0.977–1.038 (standard deviation 0.012 against
0.015), heading standard deviation 0.57° against 0.64°. With the error that
close to the evaluation's 1 m, the small gain moves the pose recall at 1 m from
51 % to 84 %. On sequence_3_18 it goes the other way (1.73 m against 1.47 m).

R_11_5cp, the other Short training sequence that is not a `sequence_1_*`,
gains the same way: the first solve is 0.38 m off on average against 0.57 m,
its 60 s windows' heading has a standard deviation of 0.31° against 0.74°, and
it scores 85.23 against 81.32 (the chain with SIFT ends at 85.81).

The whole chain was then run two ways, both against the chain with SIFT on
this machine:

- with ALIKED throughout (`lamaria_ba_chain.py --features aliked`), the online
  windows included;
- with SIFT online and ALIKED in the pass after it (`--pass-features aliked`).
  The pass reads ALIKED's keypoints, matches and revisits, all guided by the VIO
  like the online windows' own, and the rematch goes there too.

| Sequence | Device | SIFT | ALIKED | SIFT online, ALIKED pass |
|---|---|---:|---:|---:|
| R_11_5cp | 1WM093701G1276 | 85.81 | 92.12 | **92.20** |
| R_12_10cp | 1WM093701G1276 | 64.61 | 72.03 | **73.96** |
| sequence_1_19 | 1WM09370081264 | **82.25** | 73.34 | 81.00 |
| sequence_1_20 | 1WM09370081264 | **88.65** | 63.13 | 86.95 |
| sequence_2_11 | 1WM093701G1276 | **89.25** | | 76.56 |
| sequence_3_18 | 1WM093701G1276 | **54.27** | | 49.23 |

With ALIKED in the online windows, sequence_1_20's heading turns by 2° over its
17 minutes (+0.9° … −1.2° per 60 s window against the pseudo-GT). Its online
result is 1.36 m off on average, against 0.38 m with SIFT. With SIFT online,
the pass gains 6.4 and 9.3 on the two R sequences and loses 1.2–12.7 on the
four others. Neither variant goes into the chain's defaults, and the remaining
day sequences were not run.

The device does not explain the split: sequence_2_11 and 3_18 come from the
R sequences' device too. Nothing else measured sets the R sequences apart:

- SIFT finds as many keypoints there (1,358–1,370 per image, against
  1,221–1,432 on the four others).
- ALIKED and LightGlue find as many matches per image pair (128–130, against
  112–128).
- The first solve's cost per observation is that of sequence_2_11 and 3_18
  (0.13 with SIFT, 0.29–0.32 with ALIKED).

Only their images are a little darker: a mean grey level of 68–69, against
75–82.

The pass with ALIKED shortens every trajectory, by 0.25–0.82 % (the scale of
one similarity to the pseudo-GT). The evaluation fits a similarity to the
control points as well, so that scale costs nothing either way. What the
scores follow is the shape left after the fit: the mean error after one
similarity, and the spread of the heading over 60 s windows fitted after it.

| Sequence | Mean error, SIFT | SIFT online, ALIKED pass | Heading spread, SIFT | SIFT online, ALIKED pass |
|---|---:|---:|---:|---:|
| R_11_5cp | 0.58 m | **0.24 m** | 0.88° | **0.25°** |
| R_12_10cp | 0.89 m | **0.60 m** | 0.58° | **0.49°** |
| sequence_1_19 | **0.44 m** | 0.46 m | **0.19°** | 0.29° |
| sequence_1_20 | **0.28 m** | 0.38 m | 0.21° | 0.21° |
| sequence_2_11 | **0.30 m** | 0.59 m | **0.19°** | 0.45° |
| sequence_3_18 | **1.46 m** | 1.71 m | 1.07° | 1.07° |

(Heading spread: the standard deviation over the 60 s windows.) ALIKED
steadies the heading where SIFT's wanders, as on the two R sequences. Where
SIFT's heading already holds within 0.2°, ALIKED unsettles it, as on
sequence_2_11.

In low light the chain ends with its online windows, so ALIKED goes there too
(`--features aliked`, after the same CLAHE and non-local means as SIFT;
learned matching had not been tried in low light, see [Low light: features
after denoising](#low-light-features-after-denoising)). It loses on both
low-light training sequences, both chains on this machine from the same VIO:

| Sequence | SIFT | ALIKED | Mean error, SIFT | ALIKED | Heading spread, SIFT | ALIKED |
|---|---:|---:|---:|---:|---:|---:|
| sequence_4_10 | **59.80** | 49.25 | **1.33 m** | 1.90 m | **1.10°** | 1.96° |
| sequence_4_11 | **71.07** | 48.26 | **0.77 m** | 3.15 m | **1.11°** | 2.38° |

As on sequence_1_20 by day, the online windows with ALIKED let the heading
wander: per 60 s window it reaches +6.5° on sequence_4_10 and +4.4° on 4_11.

### Learned matches without the VIO's band

The VIO's epipolar band lets a drifting VIO pick the matches ([Matching guided
by a drifting VIO](#matching-guided-by-a-drifting-vio)). LightGlue matches
without any guidance, so the pass with ALIKED can keep its matches by other
means:

- `match --verify essential` keeps those an essential matrix explains,
  checked as a revisit is (RANSAC at 1 px, at least 20 inliers, the rotation
  within 10° of the VIO's), whatever the VIO's translation.
- `match --vio online.tum` keeps those within the online result's band instead
  of the VIO's (`lamaria_ba_chain.py --pass-match online`).

Each runs with SIFT online, ALIKED's revisits (searched near the VIO) and the
rematch guided by the pass, on this machine:

| Sequence | SIFT | The VIO's band | Essential matrix | The online result's band |
|---|---:|---:|---:|---:|
| R_11_5cp | 85.81 | 92.20 | 96.98 | **97.02** |
| R_12_10cp | 64.61 | 73.96 | 75.43 | **79.31** |
| sequence_1_19 | **82.25** | 81.00 | 68.16 | 70.16 |
| sequence_1_20 | **88.65** | 86.95 | 86.15 | 80.78 |
| sequence_2_11 | **89.25** | 76.56 | 83.14 | 82.43 |
| sequence_3_18 | 54.27 | 49.23 | **62.12** | 53.92 |
| **Mean** | 77.47 | 76.65 | **78.66** | 77.27 |
| The two R sequences | 75.21 | 83.08 | 86.21 | **88.17** |
| The four others | **78.61** | 73.44 | 74.89 | 71.82 |

None of the variants beats SIFT outside the R sequences, and none of them
keeps its place across all six sequences. sequence_3_18 gains 7.8 with the
essential matrix, and sequence_1_19 loses 14.1 with it.

- **The essential matrix and the far pairs.** It keeps few pairs far apart. On
  sequence_1_19, at 128–256 keyframes apart, it keeps 3–142 image pairs per
  offset, against about 2,000 in the band. The few matches of such a pair rarely
  reach 20 inliers. Without them the heading of sequence_1_19's first solve
  spreads 0.67° over the 60 s windows, against 0.27° in the VIO's band. The
  online result's band keeps the far pairs and spreads 0.65° all the same.
- **The revisits.** On sequence_2_11 the first solve with the essential matrix
  scores 88.41, against 77.04 for SIFT's. The solve with the revisits then
  loses 5.4, where SIFT's gains 12.0. With ALIKED, 40,553 tracks are dropped for
  two features in one image (SIFT 7,669), and the revisits leave 7,857
  keyframe blocks outside the band (SIFT 36,461).
  - Dropping only the conflicting images' features of such a track helps
    R_12_10cp (77.16) and loses on sequence_2_11 (78.51) and 3_18 (57.53).
  - A pass without the revisits (the rematch guided by its first solve, no
    `--loops`) loses on all three tried. With the online result's band,
    sequence_1_19 scores 68.31, 2_11 71.24 and R_12_10cp 73.57.

The online result's band does best on the two R sequences. It replaced the
VIO's for the five Short test sequences of device 1WM093701G1276 in
submission 6, and four of them lost: 60.0 on average, against 61.5 with the
VIO's band ([lamaria_test_results.md](lamaria_test_results.md)).

### Revisits for place recognition

`loops` looks for revisits near the trajectory that guides it (the VIO, and
the pass's `ba2` when matching again): keyframes more than 64 apart, within
15 m and with camera axes within 60° ([Revisits](#revisits)). A global image
descriptor (NetVLAD, MixVPR, SALAD) would find a revisit however far the
trajectory has drifted, but only the revisits outside that gate need one. In
the pseudo-GT, at the keyframes' 2 Hz, a keyframe is on a revisit when it lies
within 15 m and 60° of heading of another after at least 50 m walked in
between (so standing at a crossing does not count):

| Sequence | Minutes | Walked | Keyframes on a revisit | Longest time between the visits |
|---|---:|---:|---:|---:|
| R_11_5cp | 7.9 | 459 m | 23.2 % | 136 s |
| R_12_10cp | 16.9 | 984 m | 0 % | |
| sequence_1_19 | 15.3 | 975 m | 0.2 % | 54 s |
| sequence_1_20 | 16.9 | 1,117 m | 15.0 % | 131 s |
| sequence_2_11 | 19.8 | 1,261 m | 13.2 % | 221 s |
| sequence_2_12 | 27.9 | 2,033 m | 15.9 % | 211 s |
| sequence_3_17 | 29.8 | 1,946 m | 4.4 % | 66 s |
| sequence_3_18 | 28.2 | 1,651 m | 3.7 % | 70 s |
| sequence_4_10 | 23.6 | 1,410 m | 10.5 % | 76 s |
| sequence_4_11 | 18.8 | 1,062 m | 2.0 % | 74 s |

Every revisit comes within four minutes of the first visit, too soon for the
VIO to drift out of the gate. On sequence_1_20 and 3_18 (the chain's first
`loops`, guided by the VIO), each revisit of the pseudo-GT (at least 10
keyframe pairs) has 71–100 % of its keyframe pairs within 15 m in the VIO as
well. `loops` verifies pairs on 7 of sequence_1_20's 9 revisits (93 % of their
keyframe pairs) and on 2 of sequence_3_18's 3 (96 %). The ones it misses are
13–14 m apart in the VIO at the median, inside the gate: their images fail the
essential-matrix check, so a global descriptor would propose them again to no
effect. The sequences furthest
behind, R_12_10cp and 3_18, barely revisit at all, and sequence_2_12's
revisits come after its first ten minutes, too late for the heading that goes
wrong at its start. Place recognition was not tried.

### Dense matches between distant keyframes

SIFT's matches thin out and go wrong as the keyframes grow apart ([Matches far
apart are wrong](#matches-far-apart-are-wrong)). RoMa
(https://github.com/Parskatt/RoMa, outdoor weights) matches two images densely.
Its warp, read at the chain's SIFT keypoints, gives matches the solve can take
as they are: a keypoint of image a goes to the keypoint of image b within 3 px
of RoMa's prediction, the warp back from that keypoint lands within 3 px of the
first, and RoMa's certainty is above 0.5 both ways. On 15 keyframe pairs per
offset, one camera, scored within 2 px of the epipolar lines of the chain's
final poses ("new": RoMa's matches in the VIO's band on the keypoints that the
pair's SIFT matches leave free, against SIFT's correct matches):

| Sequence | Apart | SIFT matches | Correct | RoMa matches | Correct | New correct |
|---|---:|---:|---:|---:|---:|---:|
| sequence_2_11 | 4 s | 1,123 | 75 % | 827 | 93 % | +29 % |
| | 8 s | 605 | 63 % | 349 | 93 % | +38 % |
| | 16 s | 390 | 40 % | 162 | 96 % | +45 % |
| | 32 s | 287 | 12 % | 9 | 78 % | +14 % |
| sequence_4_10 | 4 s | 250 | 57 % | 31 | 94 % | +11 % |
| | 8 s | 150 | 33 % | 4 | 100 % | +4 % |
| | 16 s | 159 | 23 % | 9 | 0 % | 0 |

RoMa then matched every fourth keyframe with those 8, 16 and 32 keyframes
later, each camera with itself, and both match steps (VIO-guided and the
rematch) took its matches within their band on the free keypoints: 32,317 and
37,451 of 95,161 on sequence_2_11, 33,229 and 41,046 of 98,803 on 3_18. Both
chains on this machine, from the VIO as it ran:

| Sequence | Matches | Online | First solve | With the revisits | Matching again | Mean error | Heading spread |
|---|---|---:|---:|---:|---:|---:|---:|
| sequence_2_11 | SIFT | **78.48** | **77.04** | 89.00 | **89.25** | 0.30 m | **0.19°** |
| | SIFT and RoMa | 73.81 | 73.59 | **89.13** | 88.96 | 0.30 m | 0.20° |
| sequence_3_18 | SIFT | **53.91** | **54.35** | **54.32** | **54.27** | **1.46 m** | **1.07°** |
| | SIFT and RoMa | 48.84 | 52.38 | 52.34 | 52.29 | 1.83 m | 1.37° |

The online windows lose 4.7 and 5.1. On sequence_2_11 the pass makes up for it
(−0.29, about the seeds' spread there, 0.22; see [How far the chain moves for
nothing](#how-far-the-chain-moves-for-nothing)). On sequence_3_18 it does not:
−1.98, four times the seeds' 0.47, and the heading wanders more. The seeds were
not run, and RoMa is not in the chain. It would not have fitted the real-time
chain either: at 1.1 s per image pair on an 8 GB GPU, it takes 3.2–3.4 times
the recording. Why the extra matches hurt sequence_3_18 was not
looked into: its final poses are 1.46 m off on average, too far off to tell
RoMa's right matches from its wrong ones as on sequence_2_11.

### What sequence_3_18 still loses

Against the pseudo-GT (diagnosis only), the heading error of the chain's
final poses on sequence_3_18 goes from −2.3° in the first 60 s windows to
+1.4° near the end, +0.11° per minute in a linear fit. Turning the
trajectory's steps by the windows' heading error, or stretching them by the
windows' scale, shows what each error costs:

| Removed with the pseudo-GT | CP Score | Mean error | Heading spread | Scale spread |
|---|---:|---:|---:|---:|
| Nothing | 54.27 | 1.46 m | 1.07° | 1.48 % |
| The heading's linear trend | 60.02 | 1.22 m | 0.57° | 1.48 % |
| The heading per window | 69.35 | 0.78 m | 0.12° | 1.48 % |
| The scale per window | 58.09 | 1.35 m | 1.07° | 0.42 % |
| Both per window | **86.92** | **0.32 m** | **0.12°** | **0.42 %** |

The heading alone is worth 15 points, the scale alone 4, both together 33.
The heading over this one-way route is the integrated gyroscope's ([Where the
second sequences' heading drift comes
from](#where-the-second-sequences-heading-drift-comes-from)), and the route
barely revisits ([Revisits for place
recognition](#revisits-for-place-recognition)).

The largest scale errors are in the windows at 780–900 s (0.936 and 0.985).
At 825–870 s the wearer moves at 1.5 m/s, and |accel| spreads 3.0–3.6 m/s²
over 5 s, against 2.0–2.3 when walking. The VIO overstates the speed there by
10–40 %, the chain by 3–10 %. Hard motion does not do that in general,
though: over 10 s stretches of six training sequences (the chain's and the
VIO's trajectories), the ratio of the path length to the pseudo-GT's
correlates with the |accel| spread at −0.15 … +0.30, with the sign changing
between sequences.

### What a perfect height would add

The glasses record a barometer, which the chain does not read. Before reading
it: what is the height worth? The evaluator aligns the estimate to the control
points in 3D, weighted by the surveyed sigmas (0.01 m horizontally, 0.03 m in
height on the 3–14 control points per sequence whose height was surveyed), and
scores the horizontal error only. The height counts through the fit alone.

On the seeds' runs ([All twelve training sequences under the
seeds](#all-twelve-training-sequences-under-the-seeds)), the evaluator's
triangulated control points are kept and the Sim(3) is fitted again with their
height set to the surveyed one, which is more than any height sensor could
give:

| Seed | As evaluated | With a perfect height | Difference |
|---|---:|---:|---:|
| 1 | 66.99 | 67.07 | +0.09 |
| 2 | 66.83 | 67.02 | +0.20 |
| 3 | 67.82 | 67.97 | +0.15 |

The means are over the twelve sequences; the refit with the heights as they
are gives the evaluator's score back within 0.06 on each. Per sequence, seed 1
moves by −0.90 (sequence_3_18) to +0.63 (sequence_1_19).

- **The barometer was not read.** A perfect height adds 0.1–0.2 to the mean,
  below what decides anything here ([How far the chain moves for
  nothing](#how-far-the-chain-moves-for-nothing)).
- **The height is not what the chain gets wrong.** After the alignment the
  control points are 0.13–0.83 m rms off in height on nine sequences of seed
  1, 1.72 m on sequence_3_18, 2.10 m on 5_11 and 4.80 m on 5_12, against
  0.10–1.89 m horizontally on the walks and 8.8–25.2 m on the two Moving
  ones.

### The poses before a late start

A VIO that diverges from the recording's first seconds starts again 10, 30 or
60 s in (`LATE_STARTS_S` in
[`run_lamaria_test_submission.py`](../scripts/run_lamaria_test_submission.py)),
and the estimate then has no poses before that start. In submission 7 that is the
first 60 s of test sequence_4_2 and the first 10 s of sequence_1_15: their
estimates begin 59.7 s and 9.6 s after the recording's first GPS row. The
other 61 begin before theirs, and all 63 run at 20 Hz without a gap, to within
1 s of the last GPS row.

The missing start is not free. In each of the twelve training recordings one
control point is seen only within the first 60 s (first seen at 5–23 s, last
at 18–48 s). In six of them it is seen only within the first 30 s, and in
none only within the first 10 s.

[`scripts/lamaria_reversed_start.py`](../scripts/lamaria_reversed_start.py)
fills the start from the same VIO, run backwards in time:
- **The reversed recording.** The first minute's frames in reverse order under
  mirrored timestamps (t′ = C − t), the gyroscope negated, the accelerometer
  as it is: the specific force does not change under time reversal. The run
  starts 20 s after the late start, where the VIO holds, and ends at the
  recording's first frame.
- **The join.** The reversed run's poses, back under the frames' own times,
  are moved onto the late VIO's by one rigid transform, fitted over the 5 s
  of common poses around 5 s after the late start. Every frame before that
  gets the reversed run's pose; the late VIO's poses from there on stay as
  they are.
- **The guards.** The reversed run goes through the same divergence check as
  any VIO, and the two runs must meet within 0.5 m rms at the join. Otherwise
  the estimate keeps its late start.

The chain then runs from the filled trajectory as from any VIO. Checked on
seven walking training sequences, one run each: the VIO started 60 s late on
purpose, on the IMU as recorded, and the chain run from it as seed 1 runs it
([All twelve training sequences under the
seeds](#all-twelve-training-sequences-under-the-seeds): seed 1's IMU noise,
the run's SIFT keyframes; from the late VIO alone, without the keyframes
before its first pose). The first column is seed 1 itself, whose VIO starts
with the recording, and "first 60 s cut" is that estimate without its first
60 s of poses:

| Sequence | VIO from the start | First 60 s cut | Started 60 s late | Filled | Filled − late | Join |
|---|---:|---:|---:|---:|---:|---:|
| sequence_1_20 | 84.33 | 77.99 | 84.78 | 87.41 | +2.6 | 0.046 m |
| sequence_2_11 | 88.12 | 84.24 | 71.47 | 76.28 | +4.8 | 0.007 m |
| sequence_2_12 | 50.80 | 47.55 | 47.59 | 51.80 | +4.2 | 0.054 m |
| sequence_3_17 | 80.08 | 76.50 | 43.65 | 76.64 | +33.0 | 0.028 m |
| sequence_3_18 | 55.01 | 55.08 | 55.00 | 56.53 | +1.5 | 0.027 m |
| sequence_4_10 | 58.03 | 56.03 | 27.14 | 26.28 | −0.9 | 0.130 m |
| sequence_4_11 | 70.86 | 64.94 | 65.10 | 70.11 | +5.0 | 0.048 m |

- **Six of the seven rise, by a median of 4.2.** On those six the pose recall
  at 5 m goes from 92.7–96.5 % to 100 %. Losing the first 60 s of poses alone
  costs 2.0–6.3 on six sequences and nothing on sequence_3_18.
- **sequence_4_11**: the first control point, seen at 14–48 s, comes back
  0.96 m off, against 0.27 m with the VIO from the start. The control-point
  recall at 1 m goes from 66.7 to 80.0 %.
- **sequence_3_17** loses 36 points to the late start itself and gets 33 back
  (control-point recall at 1 m 7.4 → 92.6 %). Why its chain from the late VIO
  falls that far was not looked into.
- **sequence_4_10**, the night walk, is not helped. The late VIO alone
  scores 26.8 against 34.7 from the start: the late start costs it the whole
  sequence, not the first minute. Its pose recall at 5 m falls from 88.9 to
  72.2 % with the fill.
- **The join** leaves 0.007–0.130 m rms and 0.12–0.36° between the two runs.
  The reversed runs' fastest 10 s are 0.99–1.78 m/s, a walk's. Joined 3–10 s
  after the late start, five of the sequences leave 0.01–0.21 m.
- **The filled minute** stays 0.12–0.89 m (median over the minute) from the
  VIO that ran from the recording's start, 0.54–2.04 m at most and 0.28–1.64 m
  at the first frame, with that VIO moved onto the late one at the join.
- **sequence_1_19 is not a sample.** Its VIO from 60 s diverges, and both
  chains fail. The join shows it: 24.2 m and 7.8°. The guard's 0.5 m lies
  between that and the seven good joins.
- **The cost** is one more VIO run over 80 s: 19–25 s.

One seed, and 60 s only: a start 10 s late, as on test sequence_1_15, was not
tried on training. The test driver fills every late start unless
`--no-fill-late-start` is given, and
[`lamaria_assemble_submission.py`](../scripts/lamaria_assemble_submission.py)
takes a replacement that adds poses to the base estimate's.

**Test sequence_4_2, rebuilt with the fill** (2026-11-11; nothing below uses
ground truth, and it was written before the estimate was scored: 59.7 against
55.9, see [the test results](lamaria_test_results.md#what-changed-between-the-submissions)):

- **The driver takes submission 4's path again.** The VIO diverges from the
  recording's start with either configuration and from 10 s and 30 s, and
  holds from 60 s. The reversed run passes both guards: its fastest 10 s are
  1.68 m/s, and it meets the late VIO within 0.089 m rms and 0.18°. The
  estimate has a pose for each of the 32,114 frames, against 30,914.
- **What the first minute holds**, by eye from the frames: from about 10 to
  28.5 s the wearer stands over a marker on the ground, and from about 31.5
  to 35.5 s a lit tram passes alongside. The walk begins at about 34 s: the
  accelerometer's norm peaks at 14.6 m/s² at most over 10–34 s and at
  18.1–26.2 m/s² in every 2 s from there to 60 s.
- **The reversed run does not pass the tram cleanly.** Over 28.5–32 s it
  moves 10.9 m. The chain's estimate moves 0.60 m there, and the three VIO
  runs forwards from 0 s and 10 s, which fail only after 32 s, 0.59–0.84 m.
  Neither guard sees it: over no 10 s does the run exceed the 1.68 m/s
  above, a walk's, and the join is 30 s later.
- **The chain takes the 10.9 m out, not all of the damage.** Over 10.5–28.5 s,
  the stand at the marker (0.98 m rms radius in the chain's estimate), the
  three forward runs agree in shape within 0.06–0.10 m rms. The reversed run
  is 1.56–1.63 m rms from them, and the chain's estimate lies between: 0.87–
  0.95 m from the forward runs, 0.76 m from the reversed one. Over 32–34 s no
  VIO run holds (the forward ones move 3.7–4.7 m, the reversed one 3.2 m);
  the chain's estimate moves 0.07 m, as a wearer standing would. Its largest
  step between two poses in the first 65 s is 0.32 m, at 28.2 s.
- **The recording's GPS does not decide.** Its reported accuracy over the
  first minute is 3–13 m, and the chain's estimate lies 7.5 m rms from it
  over 60–300 s.
- **Against the submitted estimate**, with a rigid fit over the poses after
  200 s: from 115 s on the two stay within 0.06–0.25 m (medians per window).
  Over 60–115 s they do not. The submitted estimate moves at 6.3 m/s over
  60–65 s (median between poses; 13.1 m/s at most) and at 3.5 m/s over
  65–70 s, the rebuilt one at 1.6 m/s; over 60–65 s the two are 16 m apart
  (median) and up to 30 m.

So on sequence_4_2 the fill gives a first minute whose stand at the marker is
about a metre uncertain in shape and is tied to the rest across the tram by
the chain's images alone, and a start after 60 s that walks. A guard on the
reversed run's speed over a few seconds would have tripped here and kept the
late start; none is added, since no training run has such a case to set it
on.

### SLAM Dunk's gyroscope matrix and time-varying calibration

The paper's own numbers and settings, next to these results: [SLAM Dunk and visloc-rs, side by side](lamaria_slam_dunk_comparison.md).

[SLAM Dunk](https://www.alphaxiv.org/abs/2611.slam-dunk.pdf) (Van Meter and
Paul) estimates a full 3×3 gyroscope response matrix per recording
(ω ← (I + M) ω, prior 0.2 %). It uses 5 s chunks for the relative stereo
rotation, translation and both cameras' focal lengths, with camera 0 fixed
to the IMU. The implementation here is based on the paper's description.
The initial `solve` experiments used:

- `--est-gyro-m`: M joins the dense border (nine parameters, prior
  `--gyro-m-sigma`). The IMU factors' Jacobian with respect to M comes from
  finite differences of a re-preintegration. Within a pass M enters to first
  order, and the factors are re-preintegrated every `--gyro-m-pass`
  iterations and at convergence.
- `--ext-seg-seconds 5`: rotation and focal segments of 5 s instead of a
  fixed count. `--ext-seg-sigma-cams` / `--focal-seg-sigma-cams` set the
  random walk per physical camera.

The chain passes them to its batch pass with `--pass-args="..."`. The
variants below rerun the pass, revisits, rematch and final solve from the
baseline's features and online result (track settings as in the chain):

| Run | R_11_5cp | sequence_2_12 | sequence_3_17 |
|---|---:|---:|---:|
| Baseline (the chain) | 85.91 | 47.84 (CP recall at 1 m 20 %) | **80.07** (100 %) |
| `--est-gyro-m` | 85.95 | 46.46 (10 %) | |
| Time-varying: `--est-extrinsic 0 --ext-seg-seconds 5 --ext-seg-sigma 0.057 --focal-seg-sigma 0.000145` | 80.79 | **50.57** (25 %) | 63.98 (63 %) |
| Both | **86.38** | 50.30 (25 %) | 64.18 (63 %) |
| As SLAM Dunk: `--est-gyro-m --ext-seg-seconds 5 --ext-seg-sigma-cams 0.057,0.001 --focal-seg-sigma-cams 0.000145,0.000145` (cam1 nearly fixed, both focal lengths free) | | | 73.61 (70 %) |

M is real and estimable without ground truth: on R_11 the solve finds the
axis scales −0.19 / −0.21 / −0.12 %, the values the pseudo-GT fit above
gives for this device. But the CP Score barely moves with it, and on
sequence_2_12 it finds a different, mostly antisymmetric M (a rotation the
camera rotations absorb as well) and loses 1.4. The 5 s calibration segments
help the one sequence whose heading bends (sequence_2_12: Sim(3) median
error against the pseudo-GT 2.38 → 1.84 m) and cost 16 points on
sequence_3_17, where the CP recall at 1 m falls from 100 % to 63 %: with a
camera rotation free every 5 s, the heading drift is no longer pinned by the
images. Neither is enabled in the chain. The variant closest to SLAM Dunk's model (cam1 the reference,
both focal lengths drifting) brings sequence_3_17 nearer the pseudo-GT
(SE(3) median 1.44 → 0.86 m) but loses 6.5 points: its last eight
CPs, after about 1,100 s, are 1.1–1.6 m off against 0.25–0.9 m. The
evaluator places the cameras with the factory IMU-camera rotations, so the
output could carry the BA's own camera rotations into the body pose; doing
so (0.24° on average) changes the CP Score by less than 0.02. sequence_2_12's remaining error is
mostly scale: the baseline is 0.84 % too large against the pseudo-GT over
its 672 m extent, with a heading bend of 2–4° in the last third.

The remaining pieces of their model, each on sequence_3_17 (the chain's
seeds move it by ±0.12, so one run decides there; sequence_2_12 moves by
±5.3, so its gains above are within its noise):

| Change (pass, revisits, rematch, final solve) | CP Score | CP recall at 1 m | SE(3) median error against the pseudo-GT |
|---|---:|---:|---:|
| Baseline (the chain) | **80.07** | 100 % | 1.44 m |
| Cauchy loss for the reprojections (`--huber -2`) | 76.04 | 96 % | 1.48 m |
| Accelerometer response matrix (`--est-accel-m`, prior 0.3 %) | 78.22 | 96 % | 1.11 m |
| RootSIFT keypoints (`--features rootsift`, descriptor distance limit 300 as SIFT's) | 43.92 | 11 % | 1.67 m (max 8.5 m) |
| RootSIFT keypoints, distance limit 225 (the default for RootSIFT) | 72.73 | 85 % | 0.93 m |
| Focal lengths following the camera temperature (`--focal-temp`, −0.015 % per °C) | **80.45** | 100 % | 1.41 m |

The accelerometer's matrix comes out at −0.31 / −0.15 / −0.09 % on its
diagonal. Like the 5 s calibration segments, it brings the trajectory nearer
the pseudo-GT and the CPs further away. The time offsets are already
calibrated ([IMU-camera time offset](#imu-camera-time-offset)).

RootSIFT's nearest-neighbour distances run at about 0.75 times SIFT's, so
SIFT's limit of 300 lets through 23 % more matches (12.1 M against 9.9 M),
mostly wrong ones. With the limit at 225 (8.1 M matches) the trajectory again
comes nearer the pseudo-GT and the CPs further away. SIFT stays.

SLAM Dunk also models the calibration's drift with the camera's temperature.
Each SLAM camera's image record in the VRS carries its sensor temperature
(whole °C; the IMU's field is NaN), so a sparse copy of every 200th record
gives a temperature curve per recording, its own data only:

```bash
python scripts/lamaria_vrs_fetch.py URL work/seq.vrs --sample-streams 1201-1,1201-2 --every 200
python scripts/lamaria_temperature.py work/seq.vrs work/seq_temperature.csv --every 200
```

`solve --focal-temp CSV --focal-temp-coef κ` scales each keypoint about the
principal point by 1 / (1 + κ (T − median T)), with T interpolated at the
keyframe. sequence_3_17 warms from 28 to 40 °C in its first 100 s and then
stays at 40–41 °C. On its first 300 keyframes (one calibration segment) the
solve's final cost is lowest near κ = −1.5e-4 per °C (17,146 at 0, 17,129
at −3e-4, 17,251 at +3e-4, 17,240 at −6e-4), a shallow minimum. With
κ = −1.5e-4 in the pass the CP Score rises by 0.38, three times the
sequence's seed spread. It does not carry over to two more sequences with a
temperature swing (each a full baseline run through the driver, then the
pass rerun from it with and without the correction; the rerun without it
reproduces the baseline to the digit):

| Sequence | Camera temperature | Baseline | With the temperature | Change |
|---|---|---:|---:|---:|
| sequence_3_17 | 28 → 40 °C in 100 s, then flat | 80.07 | 80.45 | +0.38 |
| sequence_2_11 | 23 → 41 °C | 89.07 | 88.73 | −0.34 |
| sequence_1_19 | 6 → 23 °C (outdoors) | 82.25 | 81.89 | −0.36 |
| Mean | | 83.80 | 83.69 | −0.11 |

The pseudo-GT errors do not move (sequence_2_11 0.28 m, sequence_1_19
0.43 m median, either way). The focal length segments already follow
whatever the temperature does to the focal length; the correction stays off.

The focal length the solve estimates is the rectified pinhole image's, but
the lens that changes is the fisheye behind it (both 241.6 px here). A
change ε of the fisheye's focal length moves a pinhole keypoint radially by
f (tan θ' − tan θ), where r(θ') = r(θ) / (1 + ε) in the factory
RAD_TAN_THIN_PRISM_FISHEYE model (r(θ) = θ + Σ k_i θ^(2i+3), k from the
recording's Aria calibration). At 57° off axis that is 2.1 times what a
pinhole scale of the same ε gives (3.08 px against 1.47 px at ε = 0.4 %).
`solve --focal-fisheye EPS0,EPS1 --fisheye-calib ARIA.json` moves the
keypoints by that before the solve; a negative ε needs the `=` form
(`--focal-fisheye=-0.0013,-0.0009`). The pinhole focal length segments stay
estimated on top. ε is each camera's mean focal change in the first pass
solve (`ba1_summary.json`), a rule without ground truth; each run reran the
pass, revisits, rematch and final solve with the correction from the
baseline's features and online result:

| Sequence | ε cam0 / cam1 | Baseline | With the fisheye correction | Change | SE(3) median against the pseudo-GT |
|---|---|---:|---:|---:|---|
| sequence_3_17 | +0.34 / +0.25 % (by hand) | 80.07 | 81.73 | +1.66 | 1.44 → 1.83 m |
| sequence_3_17 | +0.43 / +0.38 % | 80.07 | 82.05 | +1.98 | 1.44 → 2.02 m |
| sequence_2_11 | +0.36 / +0.26 % | 89.07 | 87.04 | −2.03 | 0.28 → 0.52 m |
| sequence_2_11 | +0.18 / +0.13 % (half) | 89.07 | 86.08 | −2.99 | 0.28 → 0.56 m |
| sequence_1_19 | −0.13 / −0.09 % | 82.25 | 83.01 | +0.76 | 0.43 → 0.35 m |
| Mean of the rule's three | | 83.80 | 84.03 | +0.24 | |

With the correction the pinhole focal segments that remain come out near
zero (sequence_3_17 −0.07 to +0.10 %, sequence_1_19 −0.03 to 0.00 %), so the
fisheye model fits the change better. But the CP Score does not follow:
sequence_2_11 loses 2 to 3 points, nine times its seed spread, and loses
more with half the correction than with all of it. A change that small to
the keypoints moves sequence_2_11 by more than its IMU seeds do. The
correction stays off.

### Low light: the pass after all

The chain stopped at the online windows in low light because the pass lost
there ([The first minutes, online](#the-first-minutes-online): 66.77 against
67.63). That was before the rematch, and with the pass's 60 iterations.
`lamaria_ba_chain.py` now runs the pass in low light too, on the low-light
keypoints (CLAHE, non-local means), and the rematch after it. Each variant
reran the pass from the baseline's online result on this machine:

| Pass in low light | sequence_4_10 | sequence_4_11 | Mean |
|---|---:|---:|---:|
| None (the online result) | 59.80 | **71.07** | 65.43 |
| 60 iterations | 69.04 | 63.94 | 66.49 |
| 30 iterations (`--iterations 30 --rel-tol 1e-5`) | 66.01 | 70.76 | **68.39** |
| 60 iterations, no warm-up | 63.31 | 52.05 | 57.68 |
| 30 iterations, no warm-up | **69.35** | 67.18 | 68.27 |

The rematch moves each by less than 0.5 (the pass with the revisits:
62.90 / 68.89 / 52.14 / 67.27 for the two no-warm-up rows). The pass with
30 iterations then ran under the seeds ([How far the chain moves for
nothing](#how-far-the-chain-moves-for-nothing): the IMU with a tenth of its
noise density added, the run's SIFT keyframes linked), the online result and
the pass from the same run:

| Sequence | Online, seeds 1 / 2 / 3 | Mean | Pass with 30 iterations, seeds 1 / 2 / 3 | Mean |
|---|---|---:|---|---:|
| sequence_4_10 | 58.03 / 56.62 / 57.67 | 57.44 | 64.05 / 64.72 / 66.94 | **65.24** |
| sequence_4_11 | 71.10 / 68.24 / 71.57 | 70.30 | 73.10 / 74.00 / 69.80 | **72.30** |
| Mean | | 63.87 | | **68.77** |

Five of the six seed pairs gain (+2.0 to +9.3; sequence_4_11's seed 3
loses 1.8), and the mean of the two by 4.90. The pass with 30 iterations,
the revisits and the rematch are now the chain's default in low light;
`--low-light-online` stops at the online result as before.

### Low light: the gyroscope's response matrix

Against the pseudo-GT, the low-light pass's error on sequence_4_10 is in the
local scale, not the heading. Its
keypoints rarely come back: sequence_4_10 keeps 115 observations per
keyframe, and 63 % of its tracks are seen in two keyframes only. Each
variant below reran the pass, revisits, rematch and final solve from the
baseline's online result, one run each; a sequence moves by ±1.5–2 between
runs there:

| Change in the low-light pass | sequence_4_10 | sequence_4_11 | Mean |
|---|---:|---:|---:|
| The chain (30 iterations) | 66.01 | 70.76 | 68.39 |
| Accelerometer bias random walk × 0.3 (`--accel-rw-scale 0.3`) | 67.21 | 69.48 | 68.34 |
| Accelerometer bias random walk × 3 | 66.01 | 72.33 | 69.17 |
| IMU noise densities × 0.7 (`--imu-noise-scale 0.7`) | 70.85 | 68.86 | 69.86 |
| IMU noise densities × 1.4 | 65.37 | 71.86 | 68.61 |
| **Gyroscope response matrix (`--est-gyro-m`)** | 68.20 | **76.05** | 72.13 |
| The matrix and SLAM Dunk's 5 s calibration segments (as in [SLAM Dunk's gyroscope matrix](#slam-dunks-gyroscope-matrix-and-time-varying-calibration)) | 68.09 | 74.22 | 71.16 |
| Descriptor ratio 0.9 in both matchings (`match --ratio 0.9`; the pass's and the rematch's) | 71.13 | 71.02 | 71.07 |
| Descriptor distance limit 350 (`--max-desc 350`) | 66.97 | 67.55 | 67.26 |
| Epipolar band up to 40 px (`--tau-max 40`) | 66.48 | 70.50 | 68.49 |
| **The matrix and ratio 0.9** | **71.97** | 73.22 | **72.59** |

More matches (ratio 0.9, distance limit 350) give the solve fewer
observations, not more: the tracks they merge fail the triangulation more
often. Both candidates then ran under the seeds of [the pass after
all](#low-light-the-pass-after-all), each chain from the start, so the
online result is the same run's. With ratio 0.9 the online windows read the
looser matches too, and on sequence_4_11 they lose 10 points (61.47 / 57.41
against 71.10 / 68.24 at seeds 1 and 2). Its pass then ends below the
chain's (sequence_4_10 63.43 / 63.28 / 66.11, sequence_4_11 63.69 / 56.54).
The matrix alone leaves the online result as it was (the same CP Scores to
the digit) and gains in five of the six pairs:

| Sequence | The chain, seeds 1 / 2 / 3 | Mean | With the matrix, seeds 1 / 2 / 3 | Mean |
|---|---|---:|---|---:|
| sequence_4_10 | 64.05 / 64.72 / 66.94 | 65.24 | 67.48 / 64.25 / 67.99 | **66.57** |
| sequence_4_11 | 73.10 / 74.00 / 69.80 | 72.30 | 74.57 / 77.85 / 75.02 | **75.81** |
| Mean | | 68.77 | | **71.19** |

The pairs change by +3.43 / −0.47 / +1.05 and +1.47 / +3.85 / +5.22, +2.42
on average. By day the matrix moved R_11_5cp by +0.04 and sequence_2_12 by
−1.4 (within its noise), so the chain estimates it in the low-light pass
only (both pass solves and the solve after the rematch, not the online
windows).

The keypoints' repeatability was the other suspect. `lamaria_batch_ba.py
flow` follows each keyframe's keypoints through the 20 Hz frames to the next
keyframe by Lucas-Kanade flow (21 px window, 4 levels, forward-backward
error under `--fb-max` 0.5 px). A tracked point links to a keypoint there
when one is within `--assoc` 1.5 px and the two are each other's nearest;
otherwise it becomes a new keypoint, at least `--min-dist` 3 px from the
others, whose descriptor matches nothing. `solve --flow flow.npz` adds the
links to the descriptor matches, and `lamaria_ba_chain.py --flow` runs the
step after the matching. On sequence_4_10, 46 % of the keypoints survive
the flow to the next keyframe, but only 17 % land within 1.5 px of a
keypoint detected there. The flow adds 1.30 M links and 0.90 M keypoints
(the solve's observations 328 k → 541 k) in 465 s. The CP Score goes from
66.01 to 67.67, within the sequence's noise, and the error over keyframes
1000–1400 against the pseudo-GT from 0.251 to 0.242 m, with the same 2.7 %
scale error in its sub-windows. More observations of the same kind do not
fix the scale; the flow stays off.

### The gyroscope and the temperature

SLAM Dunk's thermal model lets the gyroscope's bias and scale follow the
temperature. Here T is the SLAM cameras' mean temperature from the
recording's own VRS (the curve of [SLAM Dunk's gyroscope
matrix](#slam-dunks-gyroscope-matrix-and-time-varying-calibration),
interpolated at every IMU sample, less its median over the recording). The
solve reads each measured rate ω as ω + T (g_s ⊙ ω − g_b), with g_b the
bias change per degree and g_s the scale change per degree, three axes each.
`solve --imu-temp CSV --est-gyro-bias-temp` estimates g_b (prior 5e-5 rad/s
per °C), and `--est-gyro-scale-temp` adds g_s (prior 3e-5 per °C), in the
border like the response matrix. The bias random walk still runs on top.

The seeds of [How far the chain moves for
nothing](#how-far-the-chain-moves-for-nothing) apply: the IMU with a tenth of
its noise density added, and the run's SIFT keyframes linked. Each seed ran
the chain from the start, and both variants reran the pass, revisits,
rematch and final solve from that run's online result, so each pair differs
in the temperature terms only:

| Sequence | Camera temperature | Control, seeds 1 / 2 / 3 | Mean | Bias per degree | Mean | Bias and scale per degree | Mean |
|---|---|---|---:|---|---:|---|---:|
| sequence_1_19 | 6 → 23 °C (outdoors) | 82.79 / 82.95 / 82.73 | 82.82 | 84.18 / 84.21 / 83.32 | 83.90 | 86.85 / 86.21 / 85.95 | **86.33** |
| sequence_2_11 | 23 → 41 °C | 88.18 / 88.03 / 88.49 | 88.23 | 88.99 / 89.76 / 88.58 | 89.11 | 89.91 / 88.66 / 89.32 | **89.30** |
| sequence_3_17 | 28 → 40 °C in 100 s, then flat | 79.91 / 79.80 / 80.15 | 79.95 | 79.55 / 79.40 / 80.17 | 79.70 | 79.60 / 79.75 / 80.37 | 79.91 |
| Mean | | | 83.67 | | 84.24 | | **85.18** |

With the scale too, seven of the nine pairs gain: sequence_1_19 by +3.2 to
+4.1, sequence_2_11 by +0.6 to +1.7. sequence_3_17's temperature is flat
after its first 100 s, and its pairs stay within its seed spread (−0.31,
−0.04, +0.22). The mean rises by 1.51. The coefficients differ between the
recordings (bias per degree, single runs: sequence_3_17
[−51, −157, −48], sequence_2_11 [74, −272, −52], sequence_1_19 [69, 4, −88]
µrad/s per °C; scale up to −644 ppm per °C on sequence_1_19). They are a
property of the device and the recording, so each solve estimates its own.

By day, on Short, Medium and Long, the chain now estimates both
(`lamaria_ba_chain.py --temperature CSV`, which the pass's three solves
read; not the online windows). The submission driver fetches the curve per
sequence (`--ba-temperature`, on by default on `--ba-temperature-tracks`
1 2 3). It takes every 200th record of the two SLAM cameras' streams from
the `.vrs` over HTTP range requests, a sparse copy, then reads them with
projectaria_tools. A sequence without it runs the pass as before. Moving
platform stays without it (not measured), and Low light too: both low-light
training recordings warm from about 15 to 35 °C, more than the day ones, but
the low-light pass (with the response matrix, [Low light: the gyroscope's
response matrix](#low-light-the-gyroscopes-response-matrix)) loses with the
temperature terms on the same seeds' online results:

| Sequence | The chain, seeds 1 / 2 / 3 | Mean | With bias and scale per degree, seeds 1 / 2 / 3 | Mean |
|---|---|---:|---|---:|
| sequence_4_10 | 67.48 / 64.25 / 67.99 | **66.57** | 60.59 / 60.77 / 61.80 | 61.05 |
| sequence_4_11 | 74.57 / 77.85 / 75.02 | 75.81 | 76.59 / 78.29 / 74.02 | **76.30** |
| Mean | | **71.19** | | 68.68 |

On sequence_4_10 the bias change per degree comes out at
[−170, −579, −123] µrad/s per °C, twice the day sequences' largest and about
twelve times its prior. Over 20 °C that is 0.66 °/s on one axis. The
low-light pass's error there is in the local scale
(sequence_4_10 keeps few observations per keyframe), and the temperature
terms take it up instead of the gyroscope's real change.

By day the gyroscope's response matrix (`--est-gyro-m`) on top of the
temperature terms does not gain either. The first four runs of the same seeds
are below; the rest were not run:

| Sequence, seed | Bias and scale per degree | With the response matrix too | Change |
|---|---:|---:|---:|
| sequence_1_19, 1 | 86.85 | 85.34 | −1.51 |
| sequence_2_11, 1 | 89.91 | 90.47 | +0.56 |
| sequence_3_17, 1 | 79.60 | 80.18 | +0.58 |
| sequence_1_19, 2 | 86.21 | 84.13 | −2.08 |

### SLAM Dunk's final refinement

SLAM Dunk ends with one more solve in which the calibration stays as the
solves before left it. `solve --init-states STATES --fix-calib` does that:
it starts from a solve's `--save-states` (velocities, biases, each camera's
rotation and focal length per time segment, the IMU's response) and estimates
the trajectory only. `lamaria_ba_chain.py --final-refinement` runs it after
the chain's last solve (ba4.tum). On seed 1 of the seeds above, ba3 and ba4
come from the same run, so the pair differs in that solve only (ba3
reproduces the control's to the digit):

| Sequence | ba3 | ba4 (calibration held) | Change |
|---|---:|---:|---:|
| sequence_1_19 | 82.79 | 82.85 | +0.07 |
| sequence_2_11 | 88.18 | 87.80 | −0.38 |
| sequence_3_17 | 79.91 | 79.87 | −0.04 |
| sequence_4_10 | 67.48 | 67.33 | −0.15 |
| sequence_4_11 | 74.57 | 74.56 | −0.01 |
| Mean | 78.58 | 78.48 | −0.10 |

The last solve has already converged with the calibration free; holding it
moves the trajectory by less than the seeds do, and not upward. It stays
off.

### The IMU's clock

SLAM Dunk refines a time offset per IMU channel. Before adding one to the
solve, a sweep checked whether there is one to find: the accelerometer
readings shifted by ±2 and ±4 ms against the camera timestamps (each value
read at t + shift, linear interpolation), and the solve rerun on keyframes
300–600 of the baseline (`--kf-range 300:600`) with each:

| Accelerometer shift | −4 ms | −2 ms | 0 | +2 ms | +4 ms | Parabola's minimum |
|---|---:|---:|---:|---:|---:|---:|
| sequence_3_17, final cost | 20,231 | 20,045 | **20,023** | 20,142 | 20,397 | −0.6 ms |
| sequence_4_10, final cost | 3,005 | 2,970 | 2,971 | 2,981 | 3,009 | −0.2 ms |

Both minima are within a millisecond of zero, about one IMU sample, and the
cost changes by 0.1–0.3 % over ±2 ms. The recording's own time alignment
holds; the solve gets no time offset.

### Stereo calibration with a fixed reference

`solve --stereo-reference 0 --ext-seg-seconds 5 --est-focal` fixes the
factory camera-0-to-IMU transform and estimates camera 1's rotation and
translation in each segment. With a fixed reference, the isotropic
translation random walk can be applied in the IMU frame. The defaults from
Table 5 of the paper give the walk and the factory baseline-length prior
a sigma of 0.5 mm each (`--stereo-walk-sigma` and
`--stereo-baseline-sigma` are in metres). The boundaries follow the
keyframe timestamps. The solver uses one focal scale per camera on the
rectified pinhole images. The solve summary reports the keyframe count per
segment, the estimated baseline length, and the change in stereo offset
in mm. Use `--fix-stereo-translation` to test what rotation and focal
drift achieve with the factory baseline vector held fixed.
`loop-correct` and `solve --fix-calib` use the saved translations.
The full-sequence control-point comparison is in progress.

To compare with the default chain, run the same training sequence with
`--ba-chain` and then with `--ba-chain --ba-stereo-reference=0`, using
separate `--work-dir` and `--slam-dir` values. The submission driver enables
the model in the batch passes with 5 s segments. Add
`--ba-stereo-paper-priors` to use the paper's 1 mrad rotational and 0.035 px
focal-length walks. The pixel prior is converted to the existing log
focal scale at the factory focal lengths. `--ba-est-gyro-m` estimates
the recording-wide gyroscope matrix in the same passes, and
`--ba-stereo-fixed-translation` holds the factory translation.
Add `--ba-compare --log-dir DIR` to run both variants in one invocation
with the same VIO, online trajectory and initial matches. Compare
`baseline_ba2_estimate.txt` with `ba2_estimate.txt` to measure the change
before each variant's trajectory guides its own rematch. With rematch
enabled, compare `baseline_estimate.txt` with the final estimate as well.
With `--ba-stereo-fixed-translation --ba-compare --ba-compare-stereo-translation`,
the driver also runs the same 5 s stereo model with free translation and
saves `free_translation_estimate.txt`. Use `--no-ba-rematch` to compare
all three from the same initial matches without a separate rematching pass.
The training workflow's `score_control_points` input publishes CP score and
1 m recall for each estimate in the Actions summary.

For an existing VIO trajectory, use `lamaria_ba_chain.py
--pass-args="--stereo-reference 0 --ext-seg-seconds 5"` and a fresh
`--work` directory. The chain reuses completed passes when their output
files already exist.

### Dual accelerometer input

The paper fuses the two Aria accelerometers and uses the right gyroscope.
The ASL archive includes only the right IMU, so this experiment also needs
the complete left IMU stream from the raw VRS. The submission driver
`--ba-fuse-accelerometers` fetches that stream as a sparse VRS and uses
the fused measurements in the batch pass. Add `--ba-compare` to compare
against the default chain from the same online trajectory. The preparation command
rectifies that stream, interpolates to the right IMU timestamps, and
removes the tangential and centripetal acceleration from the IMU separation
before averaging. The right gyroscope and timestamps are preserved.
Control-point results for the fused input are pending.

For a local run with an existing right IMU CSV:

```bash
python scripts/lamaria_vrs_fetch.py URL recording.vrs --streams 1202-2,285-1,286-1
python scripts/aria_fuse_accelerometers.py --right-imu imu_rectified.csv \
  --vrs recording.vrs --factory-calib recording_factory_calib.json --out imu_fused.csv
```

Pass `--pass-args="--imu /path/to/imu_fused.csv"` to
`lamaria_ba_chain.py` for an offline ablation that shares the right-IMU
seed and online trajectory. The factory calibration JSON is extracted by
`aria_factory_imu_rectify.py extract`, as for the existing rectification.

### Short paired run on sequence_3_17

The first 182.45 s were decoded from the VRS and reprojected with the
released pinhole intrinsics. The 3,650 stereo pairs were matched to
within 76 µs. The four runs shared the Basalt initialization, online
trajectory, SIFT keypoints, initial matches and temperature model.
They used the batch output before rematching. The stereo variants used
5 s chunks with cam0 fixed to the IMU. The fused-input variant used
the default camera model and changed only the batch accelerometer input.

| Batch setting | Position RMSE (m) | Final 60 s RMSE (m) |
|---|---:|---:|
| Default | 0.228 | 0.202 |
| Time-varying stereo rotation, translation and focal scales | 0.201 | 0.187 |
| Time-varying rotation and focal scales, stereo translation fixed | 0.193 | 0.177 |
| Fused accelerometers | 0.216 | 0.195 |

Each trajectory was Sim(3)-aligned once to the same 664 pseudo-ground-truth
poses. The final 60 s use that same alignment. None of the four control
points visible in this prefix has a surveyed height. The official CP
evaluator requires at least three control points with heights for its
initial alignment. The two full-sequence comparisons were started on
[sequence_3_17](https://github.com/rsasaki0109/visloc-rs/actions/runs/44426102598)
and [sequence_1_19](https://github.com/rsasaki0109/visloc-rs/actions/runs/44426858799).

### Short paired run on sequence_1_19

The first 319.90 s were decoded from the VRS and reprojected to the released
pinhole calibration. The two runs shared all 3,200 stereo pairs (10 Hz),
the VIO, online trajectory, initial matches and temperature input.
Both were scored before rematching. The experimental batch used
`--ba-stereo-reference=0 --ba-stereo-paper-priors --ba-est-gyro-m`.

| Batch setting | CP score | CP recall at 1 m |
|---|---:|---:|
| Default | 83.04 | 100% |
| Time-varying stereo calibration with paper walk priors and gyro matrix | 80.70 | 100% |

The official evaluator scored the six control points visible in the
prefix. The larger batch model reduced the CP score by 2.34 points in
this prefix. The corresponding
[full-sequence comparison](https://github.com/rsasaki0109/visloc-rs/actions/runs/44426858799)
uses the ASL image stream.

### Focal lengths alone on sequence_3_17

In the four-condition run on the full sequence_3_17
([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/44584959211)), the camera and gyroscope model
together lowered the position RMSE from 1.478 to 1.047 m but the CP score from 79.88 to 73.10. Tags 20, 21,
22, 23, 24 and 26, all seen after the first 20 minutes, went over 1 m of horizontal error. Two solve options
separate the focal lengths from the camera rotations:

- `solve --fix-camera-rotations` (with `--stereo-reference` and `--est-focal`) keeps both cameras' factory
  rotations and estimates only each camera's focal length per segment;
- `solve --focal-seg-seconds 5` estimates the focal lengths per 5 s chunk and keeps both rotations in the
  default 8 segments: the chunks of one segment are tied by a 1e-4° prior (`--rot-tie-sigma`; they end at
  most 0.0009° apart), the segment boundaries keep the default 0.05°. A chunk joins the segment of its first
  keyframe, so the boundaries move by up to 5 s against the default's equal keyframe counts.

The [`visloc_focal_ablation`](../.github/workflows/visloc_focal_ablation.yml) workflow
([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/44675625943)) runs five passes from one VIO,
one online result and one first matching (the driver's `--ba-compare --ba-compare-focal-only`), with the
temperature terms and the rematch off. All but the default estimate the 3×3 gyroscope matrix; the 5 s
camera models keep the factory stereo translation and use SLAM Dunk's walks (1 mrad, 0.035 px):

| Pass | CP score | Recall at 1 m (%) | Position RMSE (m) | Final cost | Focal change, cam0 / cam1 (median %) |
|---|---:|---:|---:|---:|---|
| Default (rotations and focal lengths in 8 segments) | **79.88** | **100.0** | 1.478 | 198,697 | 0.43 / 0.41 |
| Gyroscope matrix | 79.65 | **100.0** | 1.337 | 197,388 | 0.41 / 0.38 |
| Matrix, focal lengths per 5 s, rotations in 8 segments | 76.78 | 74.1 | 1.188 | **196,956** | 0.41 / 0.36 |
| Matrix, focal lengths per 5 s, rotations at the factory's | 73.74 | 74.1 | 1.127 | 210,612 | 0.26 / 0.27 |
| Matrix, focal lengths and cam1's rotation per 5 s (cam0 fixed) | 73.20 | 77.8 | **1.091** | 199,382 | 0.38 / 0.37 |

Horizontal error of the six tags (m):

| Tag | First seen (s) | Default | Matrix | Focal 5 s, rotations 8 | Focal 5 s, factory rotations | Focal and rotation 5 s |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1252 | 0.704 | 0.789 | 1.202 | 1.414 | 1.268 |
| 21 | 1306 | 0.952 | 0.991 | 1.354 | 1.471 | 1.564 |
| 22 | 1378 | 0.624 | 0.656 | 1.205 | 1.286 | 1.394 |
| 23 | 1477 | 0.863 | 0.817 | 1.032 | 0.944 | 1.608 |
| 24 | 1612 | 0.685 | 0.675 | 1.352 | 1.243 | 1.355 |
| 26 | 1760 | 0.447 | 0.702 | 1.520 | 1.724 | 1.188 |

The default pass reproduces the earlier run (79.88, 1.478 m), and the gyroscope matrix alone leaves the CP
score where it was (−0.23) while lowering the RMSE by 0.14 m. The late tags follow the 5 s focal lengths:
with the rotations still in the default 8 segments, all six go over 1 m again (1.03–1.52 m; tags 19 and 25
reach 0.92 and 1.24 m) and the recall at 1 m falls to 74.1 %, the same as with the factory rotations. That
pass has the lowest final cost of the five, so the solver prefers it. The rotations decide the rest:
holding them at the factory's costs another 3.0 points on the earlier tags (tag 0 at 0.96 m, tags 7–9 at
0.44–0.54 m against 0.14–0.45 m) and raises the cost by 7 %. cam1's rotation per 5 s on top moves the score by
−0.5. With the 5 s focal lengths, tags 16–18 (15–18 minutes) improve from 0.65–0.96 m in every
variant (0.26–0.50 m across the three), so the focal walk fits the middle of the recording better and the last ten minutes worse. The
per-tag errors of all 27 control points are in each run's `control_points_by_condition.csv`.

### The accelerometer matrix with the 5 s focal lengths

SLAM Dunk estimates the accelerometer's response together with the camera drift. If the 5 s focal lengths
trade with the scale, the accelerometer's 3×3 matrix (`--est-accel-m`) could take that back. The focal
ablation workflow ([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/44864728230)) ran four
passes per sequence from shared inputs, with the temperature terms and the rematch off: the default pass,
the gyroscope matrix, the gyroscope matrix and the focal lengths per 5 s chunk with the default 8-segment
rotations (`--focal-seg-seconds 5`), and the same with the accelerometer matrix:

| Sequence | Pass | CP score | Recall at 1 m (%) | Position RMSE (m) | Final cost |
|---|---|---:|---:|---:|---:|
| sequence_3_17 | Default | **79.92** | **100.0** | 1.478 | 198,684 |
| | Gyroscope matrix | 79.74 | **100.0** | 1.336 | 197,398 |
| | Matrix, focal 5 s, rotations 8 | 76.76 | 74.1 | 1.188 | 196,948 |
| | Matrix, focal 5 s, rotations 8, accelerometer matrix | 73.87 | 74.1 | **1.046** | **196,364** |
| sequence_1_19 | Default | 81.92 | 100.0 | **0.517** | 77,965 |
| | Gyroscope matrix | 83.25 | 100.0 | 0.545 | 72,296 |
| | Matrix, focal 5 s, rotations 8 | **83.90** | 100.0 | 0.568 | 72,593 |
| | Matrix, focal 5 s, rotations 8, accelerometer matrix | 83.76 | 100.0 | 0.568 | **60,951** |

sequence_3_17's six late tags with the accelerometer matrix (m): 20 1.196, 21 1.464, 22 1.163, 23 1.350,
24 1.212, 26 1.103, all still over 1 m (without it 1.03–1.52). The matrix's diagonal comes out at −0.24,
−0.09 and −0.05 % on sequence_3_17 and +0.03, +0.05 and −0.12 % on sequence_1_19, and the focal lengths
move by less than 0.02 % with it. It does not take the late tags back; it lowers the cost and the RMSE
further and the CP score by another 2.9. On sequence_1_19, where no tag goes over 1 m in any pass, the
gyroscope matrix gains 1.3 and the 5 s focal lengths another 0.7.

On sequence_3_17 every model that lowers the RMSE against the pseudo-GT (1.478 → 1.046 m) loses on the
control points, in the last ten minutes. The two references disagree there: the camera and IMU models fit
the pseudo-GT better and the surveyed points worse. None of them is enabled.

## Usage

[`scripts/lamaria_ba_chain.py`](../scripts/lamaria_ba_chain.py) runs the real-time chain behind a VIO
trajectory, with the options of each track, and resumes where an earlier run stopped:

```bash
S=sequence_2_11
python scripts/lamaria_ba_chain.py --mav0 data/$S/mav0 --vio vio/$S.tum \
  --imu data/$S/mav0/imu0/data.csv --calib calib/$S.json --track 2 --work work/$S --out out/$S.tum
```

`scripts/run_lamaria_test_submission.py --ba-chain` runs it on every downloaded sequence (the VIO with
`euroc_config`, `euroc_config_lowlight` in low light) and packages its trajectories. The steps one by one:

```bash
pip install numpy scipy opencv-python gtsam numba
S=sequence_1_19
python scripts/lamaria_batch_ba.py features --mav0 data/$S/mav0 --vio vio/$S.tum --work work/$S
python scripts/lamaria_batch_ba.py match --work work/$S --vio vio/$S.tum --calib calib/$S.json
python scripts/lamaria_batch_ba.py solve --work work/$S --vio vio/$S.tum --calib calib/$S.json \
  --imu data/$S/mav0/imu0/data.csv --out out/$S.tum
```

With the revisits:

```bash
python scripts/lamaria_batch_ba.py loops --work work/$S --vio vio/$S.tum --calib calib/$S.json
python scripts/lamaria_batch_ba.py solve --work work/$S --vio vio/$S.tum --calib calib/$S.json \
  --imu data/$S/mav0/imu0/data.csv --out out/$S.ba1.tum --save-states
python scripts/lamaria_batch_ba.py loop-correct --work work/$S --calib calib/$S.json \
  --states out/$S.ba1_states.npz --tum out/$S.ba1.tum --out out/$S.lc.tum
python scripts/lamaria_batch_ba.py solve --work work/$S --vio out/$S.lc.tum --calib calib/$S.json \
  --imu data/$S/mav0/imu0/data.csv --out out/$S.tum --loops
```

- **IMU.** `--imu` is the IMU as the VIO read it, with the factory
  rectification and the per-device time alignment.
- **Calibration.** `--calib` is the Basalt calibration of the ASL pinhole
  images, with the factory camera rig: the BA estimates the camera rotations
  itself.
- **Output.** `solve` writes the corrected trajectory and a JSON summary
  next to it: the camera rotations, the biases, the costs and the whitened
  IMU residual per factor.
- **Robustness.** `--outlier-px` (10) and `--lm-damp-floor` (0.01) are the
  outlier rejection and the landmark damping floor; 0 turns them off.
  `--outlier-px2` (3) is the tighter threshold from iteration
  `--outlier-start2` (8) on.
- **Camera rotations.** `--ext-segments` (8) is the number of time segments
  with their own IMU-camera rotations, `--ext-seg-sigma` (0.05°) the prior
  between consecutive ones; `--ext-segments 1` keeps one rotation per camera.
  `--est-extrinsic` (01) picks the cameras whose rotations are estimated.
- **Revisits.** `solve --save-states` keeps what `loop-correct` needs.
  `loop-correct --gate BASE,RATE,MAX_ROT` (0.3 m, 0.01 m/s, 2°) sets the
  drift a loop edge may disagree by.
- **Other options.** `--prior-rot-sigma` loosens the first keyframe's
  rotation prior (1e-4 rad). `--omega-coriolis x,y,z` puts Earth's rotation
  (rad/s, in the VIO's world frame) into the IMU factors. `--imu-noise-scale`,
  `--gyro-rw-scale` and `--accel-rw-scale` multiply the calibration's noise
  densities and bias random walks. `--kf-range START:END` solves a window of
  keyframes only.
- **Online.** `online` takes the solve's options plus `--window` (480
  keyframes) and `--step` (60): every 60 keyframes it solves the latest 480
  (10 iterations and two rotation segments per window by default), each
  window starting from the biases, velocities, camera rotations and focal
  lengths of the one before, and writes the stitched trajectory to `--out`
  (see [Online mode](#online-mode)). By day (not in low light), the batch
  steps with the revisits from that trajectory, `solve --vio online.tum
  --save-states`, `loop-correct` and `solve --loops`, improve it after the
  recording (see [Online, then one batch pass](#online-then-one-batch-pass)).
  From Basalt's default VIO (`euroc_config`, the real-time chain), match
  with `--tau-slope 0.3 --tau-max 20` (see [Matching guided by a drifting
  VIO](#matching-guided-by-a-drifting-vio)); by day, `online` and both solves
  of the pass with `--gyro-rw-warmup 10 --gyro-rw-warmup-s 300`, the pass
  also with `--gyro-rw-scale 10` (see [The first minutes,
  online](#the-first-minutes-online)).
  `BASALT_EUROC_WAIT_S=120` lets the VIO demo wait for frames that a
  streaming reader has not written yet.
- **Heading drift.** `--modes yaw` lets the solve correct a slow heading
  drift of its starting trajectory (see [Slow heading drift](#slow-heading-drift));
  `--modes yawN` splits it into N time pieces.
- **Low light.** `features --clahe` equalizes the contrast before SIFT. On
  sequence_4_10 frames it raises the detections from 130–300 to 1,100–1,500
  per image. `--denoise 7` runs non-local means first (see [Low
  light](#low-light-features-after-denoising)); `--denoise 11
  --denoise-window 11` takes 40 % less time (see [Real time](#real-time)).
- **Focal lengths.** `solve --est-focal` estimates each camera's focal
  length per time segment (`--focal-seg-sigma`, `--focal-sigma`,
  `--focal-mean-sigma`); leave it off on a moving platform. `loop-correct`
  takes the estimates from the states.
- **Keypoint sizes.** `solve --sigma-size 2.7 --sigma-size-pow 0.35` gives
  larger keypoints a larger pixel sigma (`features` stores the sizes).
- **Learned features.** `features --extractor aliked|disk|superpoint
  --num-features 1024 --detection-threshold 0` needs torch and LightGlue (tried
  with cvg/LightGlue 5a650c4 and torch 2.14.1 on CUDA 13.0); `match` and `loops`
  then match with LightGlue (`--lg-batch` pairs per call, `--lg-threshold`,
  `--no-lg-mp` for single precision; `--matcher ratio` for the ratio test, whose
  `--max-desc` is then unlimited). `lamaria_ba_chain.py --features` passes the
  extractor to the features step (1,024 keypoints at detection threshold 0 by
  default), and `--pass-features` gives the pass by day an extractor of its own
  in `work/<extractor>`. They do not find the landmarks again more often (see
  [Learned features](#learned-features)).
- **Learned matches without the VIO's band.** `match --verify essential`
  keeps LightGlue's matches that an essential matrix explains (`--min-inliers`
  20, `--max-rot` 10°, fitted on `--jobs` threads) instead of those within the
  band. `lamaria_ba_chain.py --pass-match online|essential` picks the pass's
  matching: the online result's band, or the essential matrix (default `vio`,
  the VIO's band). See [Learned matches without the VIO's
  band](#learned-matches-without-the-vios-band).
- **Track statistics.** `scripts/lamaria_track_stats.py --states
  ba1_states.npz --calib CALIB --work WORK` prints how often a solve's landmarks
  are observed where they are visible, and the track lengths.
- **Optical flow.** `flow --mav0 MAV0 --work WORK` links consecutive
  keyframes by Lucas-Kanade flow through the frames between them and adds the
  tracked points as keypoints; `solve --flow WORK/flow.npz` reads the links.
  Off in the chain (see [Low light: the gyroscope's response
  matrix](#low-light-the-gyroscopes-response-matrix)).
- **Recommended.** The [table above](#with-the-focal-lengths-the-keypoint-sizes-and-denoising)
  uses `--est-focal --sigma-size 2.7 --sigma-size-pow 0.35` in both solves,
  `features --clahe --denoise 7` in low light, and no `--est-focal` on the
  moving platform. In low light, both solves also take `--iterations 30
  --rel-tol 1e-5` (see [Iterations](#iterations)), and the chain's pass
  `--est-gyro-m` (see [Low light: the gyroscope's response
  matrix](#low-light-the-gyroscopes-response-matrix)).
- **Cost.** On this 4-core container, a 15-minute sequence takes about
  15 min for the features (2 processes; non-local means adds about as much)
  and 2–7 min for the matching (with numba). The solve uses
  `NUMBA_NUM_THREADS` threads for the reprojection terms and the BLAS
  threads for the banded factor: on the 20-minute sequence_2_11 the first
  solve takes 269 s on one thread and 181 s on four (the same result), the
  second solve with the revisits 483 s on four, at 30 iterations; the
  default 60 take up to twice as long. `loops` takes 3–6 min with
  four processes and `loop-correct` a minute. sequence_3_17's solves need
  about 6.5 GB of memory.
- **Removed options.** The options of some experiments above that did not
  help are gone: the keypoint position correction, the focal length trend,
  the keypoint size ratio filter, an earlier warm-up random walk of the batch
  solve (`--gyro-rw-warmup` now does it, online), and the `sizes` stage for
  features written without sizes. Commit `adfe888` still has them.
