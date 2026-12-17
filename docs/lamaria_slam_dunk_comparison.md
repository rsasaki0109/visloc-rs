# SLAM Dunk and visloc-rs, side by side

SLAM Dunk (Van Meter and Paul, "SLAM Dunk: A recipe for long-horizon egocentric SLAM in the wild", 2026,
[alphaXiv 2611.slam-dunk](https://www.alphaxiv.org/abs/2611.slam-dunk), code
[jacobvm04/slam-dunk](https://github.com/jacobvm04/slam-dunk), AGPL-3.0) models two effects in an offline
bundle adjustment: the camera calibration drifting over time and the gyroscope's 3×3 intrinsics. This page
sets the paper's numbers and settings next to what visloc-rs measured when it tried the same ideas. It is
written from the paper alone; no SLAM Dunk code was read or copied.

## The numbers

The paper scores 13 training recordings with control points (R_11_5cp, R_12_10cp, R_13_15cp and the ten
sequence_* walks; visloc-rs has scored twelve, without R_13_15cp) with the official evaluator, and the ATE on 21 with dense references.

| | Paper (13 recordings) | visloc-rs |
|---|---:|---:|
| Baseline | 69.1 (64.9 on the ten walks) | 68.14 on twelve on Actions (the chain now, [The twelve on Actions](lamaria_batch_ba.md#the-twelve-on-actions)); the paper quotes 63.4 for visloc-rs on the ten walks (commit d47cdd8) |
| + gyroscope matrix | 71.5 (+2.3, 7 of 13 gain) | not kept by day (sequence_2_12 −1.4); +1.3 on sequence_1_19, −0.2 on sequence_3_17 |
| + time-varying camera | 77.1 (+8.0, 9 of 13) | −3 to −6 on sequence_3_17 in every variant tried |
| both | **82.4** (+13.3, 11 of 13; ATE 1.02 → 0.43 m) | sequence_3_17: CP 79.9 → 73.1, ATE 1.48 → 1.05 m |
| Test leaderboard mean | 75.5 | 58.7 (submission 12) |

The paper's removal study (each term taken out of the full system): camera path −11.0 CP, gyroscope matrix
−5.3, accelerometer intrinsics −3.3, clock offsets −2.3, thermal terms −0.5. Its per-recording plot puts
sequence_3_17 among those that gain with both additions; sequence_1_20 loses 4.8 and sequence_5_12 stays
unsolved (7 → 6), as it does here (6.4).

So the two baselines are level, and the paper's gain is the camera path. visloc-rs's camera path lowers
the ATE as the paper's does (sequence_3_17: 1.48 → 1.05 m against the paper's 1.02 → 0.43 m on average)
but loses on the control points, where the paper gains.

## Where the two differ

| | SLAM Dunk (paper, Table 5 and Section 4) | visloc-rs |
|---|---|---|
| Images and camera model | the factory **fisheye** model, focal lengths free | the ASL release's **rectified pinhole** images (115° × 100° of the view), focal scale on the pinhole K |
| Focal parameters | f_x and f_y per camera per 5 s chunk; walk 0.035 px, absolute 0.5√K px, f_x − f_y 0.05 px | one log scale (f_x and f_y together) per camera per segment; walk 0.035 px converted on the pinhole K, absolute 1 % |
| Stereo | cam0's transform to the IMU fixed; cam1 relative to cam0 per 5 s chunk: rotation (1 mrad), translation (0.5 mm), baseline length 0.5 mm | the same structure (`--stereo-reference 0`), translation optional (`--fix-stereo-translation`) |
| Biases | per 5 s chunk; gyroscope walk 2×10⁻⁵ rad/s around the temperature trend, absolute 0.002√K; accelerometer walk 0.005 m/s² | GTSAM combined IMU factors per keyframe, random walk from the calibration (gyro 1×10⁻⁷, ×10 in the pass) |
| Gyroscope matrix | I + G, σ_G 0.002 per entry, one per recording | the same (`--est-gyro-m`) |
| Accelerometers | both IMUs fused; misalignment 0.01 rad, scale 0.003 / 0.001 | the right IMU; `--est-accel-m`; fusion tried on the benchmark branch |
| Clock | IMU–camera and accelerometer–gyroscope offsets per recording, 1 ms prior | per-device delays fitted on the training pseudo-GT; a sweep found the accelerometer within 1 ms |
| Keyframes | every max(0.6 s, T / 1500) (1.2 s for 30 min) | 2 Hz |
| Front end | 900 RootSIFT per image, lags 1–32 and stereo, ratio 0.78, essential-matrix RANSAC; short optical-flow tracks; revisits by PnP within 25 m | SIFT matched within the VIO's epipolar band; revisits within 15 m and 60° |
| Robust passes | Huber 1 px, drop > 3 px; adaptive Cauchy 0.45–1.5 px; a last pass with the calibration frozen, tracks recovered within 0.8 px, SIFT-scale weights | Huber with keypoint-size sigmas, outliers over 10 px; the frozen-calibration pass tried (−0.10) |
| Solver | Ceres, up to 250 iterations a pass | own Levenberg–Marquardt with a banded Schur complement, 60 a pass |

## What the comparison suggests

1. **The camera model is the first suspect.** The paper estimates the focal lengths of the fisheye model
   on the raw images. visloc-rs estimates a scale of the rectified pinhole images. A change of the fisheye's
   focal length moves a pinhole keypoint radially by f (tan θ' − tan θ), 2.1 times a pinhole scale of the
   same size at 57° off axis ([The raw fisheye images](lamaria_batch_ba.md#the-raw-fisheye-images)). A
   pinhole scale cannot follow it, so the 5 s focal walk fits something else. That would explain a lower
   reprojection cost and ATE with worse control points on sequence_3_17's last ten minutes.
2. **f_x and f_y apart.** The paper keeps them separate, tied by 0.05 px. visloc-rs ties them into one
   scale.
3. **The bias model.** The paper's gyroscope bias is a walk per 5 s chunk around a temperature trend. Its
   σ_b is 2×10⁻⁵ rad/s per chunk, about 9×10⁻⁶ rad/s/√s, looser than visloc-rs's pass, and it is tied to
   the thermal slope. visloc-rs tightening the walk (×3) lost 0.62; loosening it with the thermal trend as
   the mean was not tried.
4. **The terms come as a set.** In the paper the extras that add 0.5 CP to the baseline cost 5.6 when they
   are taken out of the full system: the camera path and G need the accelerometer intrinsics and the clock
   offsets. visloc-rs added the camera path to a baseline without the clock offsets or the dual
   accelerometers.

The next experiment, by that reading: the focal walk on the fisheye model of the raw images (f_x and f_y
apart, the paper's priors), then the clock offsets per recording, measured with the twelve-sequence
workflow ([The twelve on Actions](lamaria_batch_ba.md#the-twelve-on-actions)).

## The paper's recipe on the thirteen, as far as visloc-rs has it

The training evaluation ([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45155545321), commit
`a2a26f6`) paired the default chain with an experimental pass that takes the paper's camera and IMU model
as far as visloc-rs implements it: the factory fisheye model with the fisheye's focal lengths
(`--ba-fisheye-model`), cam0 fixed and cam1's rotation and translation per 5 s chunk against it, both focal
lengths per chunk with the paper's walks (1 mrad, 0.5 mm, 0.035 px; `--ba-stereo-reference 0
--ba-stereo-paper-priors`), and the gyroscope and accelerometer matrices. The temperature terms and the
rematch run in both. Not in it: the clock offsets per recording, the two accelerometers fused, f_x and f_y
apart, the paper's bias model and robust passes.

| Recording | Default | Paper's model | Change | Paper, both additions |
|---|---:|---:|---:|---|
| R_11_5cp | 87.90 | 86.00 | −1.90 | gains |
| R_12_10cp | 63.74 | 57.23 | −6.51 | gains |
| R_13_15cp | 78.10 | 75.59 | −2.51 | gains |
| sequence_1_19 | 85.34 | 83.93 | −1.42 | gains |
| sequence_1_20 | 86.38 | 81.47 | **−4.90** | **−4.8** |
| sequence_2_11 | 88.47 | 84.21 | −4.26 | gains |
| sequence_2_12 | 51.02 | 61.33 | +10.31 | gains |
| sequence_3_17 | 80.38 | 73.93 | −6.45 | gains |
| sequence_3_18 | 57.78 | 53.94 | −3.84 | gains |
| sequence_4_10 | 68.18 | 67.66 | −0.52 | gains |
| sequence_4_11 | 76.05 | 75.98 | −0.07 | gains |
| sequence_5_11 | 66.10 | 68.04 | +1.94 | gains |
| sequence_5_12 | 5.62 | 5.76 | +0.15 | unsolved (7 → 6) |
| Mean of thirteen | 68.85 | 67.31 | −1.54 | 69.1 → 82.4 |

Without sequence_2_12 (±5 between runs) the twelve lose 2.52 and two gain: not kept. The paper's one loss,
sequence_1_20 (−4.8), comes out the same here (−4.90), but where the paper gains on the other eleven, this
pass loses on nine of them, most on R_12_10cp and sequence_3_17. The fisheye model therefore does not
explain the difference by itself. What remains between the two is the clock offsets per recording (the paper
loses 2.3 CP without them), the fused accelerometers, f_x and f_y apart, the bias walk per 5 s chunk around the
temperature trend, the robust passes, the keyframe spacing and the front end. The next measurement is the
fisheye model alone, without the time-varying calibration, to see whether the camera model or the camera
path costs these points.

## The fisheye model alone

The same evaluation with only `--ba-fisheye-model` in the experimental pass, the default calibration
otherwise (both cameras' rotations and focal lengths in 8 segments; [run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45228319544),
commit `7ea111b`). R_12_10cp's scoring step failed on a timeout fetching the evaluator's pycolmap from the ETH
server; its two estimates were scored locally with the same evaluator.

| Recording | Default | Fisheye model | Change | Paper's model (above) |
|---|---:|---:|---:|---:|
| R_11_5cp | 87.90 | 85.93 | −1.97 | −1.90 |
| R_12_10cp | 63.74 | 60.28 | −3.46 | −6.51 |
| R_13_15cp | 78.14 | 78.28 | +0.14 | −2.51 |
| sequence_1_19 | 85.34 | 84.64 | −0.70 | −1.42 |
| sequence_1_20 | 86.70 | 85.86 | −0.84 | −4.90 |
| sequence_2_11 | 88.56 | 80.05 | −8.50 | −4.26 |
| sequence_2_12 | 51.02 | 61.45 | +10.43 | +10.31 |
| sequence_3_17 | 80.35 | 78.98 | −1.37 | −6.45 |
| sequence_3_18 | 38.86 | 39.14 | +0.28 | −3.84 |
| sequence_4_10 | 68.18 | 65.68 | −2.50 | −0.52 |
| sequence_4_11 | 76.05 | 74.75 | −1.30 | −0.07 |
| sequence_5_11 | 66.92 | 66.92 | 0.00 | +1.94 |
| sequence_5_12 | 6.33 | 6.49 | +0.17 | +0.15 |
| Mean of the twelve without 2_12 | | | **−1.67** | **−2.52** |

The fisheye model alone costs 1.67 on the twelve, four of them gaining; the paper's time-varying path on top
of it costs another 0.85. In this pipeline the camera model the paper uses is itself the larger loss, so the
gap to the paper is not in how the calibration varies over time. Both runs put sequence_2_12 at about +10,
the same pass both times: its default chain is the one that varies (51 here and in every run so far against
61 with either model).

The default chain's sequence_3_18 fell from 57.78 to 38.86 in this run because its IMU was not rectified:
fetching the head of the `.vrs` hit "Connection reset by peer" and the driver went on with the raw IMU
(both chains of the pair share it, so the pair still compares like with like). Apart from that, the chain is
reproducible on Actions: across four runs the default chain repeats within about 0.3 on most recordings
(sequence_2_12 at 51.02 every time; sequence_5_11 moves by up to 2.3). The driver now retries its downloads
(5, 15, 45 and 120 s apart), and the training evaluation fails a job that ran on the raw IMU instead of scoring
it; the evaluator's packages are fetched with retries too.

## The clock offsets per recording

`solve --est-time-offsets` estimates the IMU's clock against the cameras' and the accelerometer's against the
gyroscope's (prior 1 ms; the paper loses 2.3 CP without them), as two more entries of the calibration vector
that carries the gyroscope matrix. On a window of sequence_3_17 with its IMU shifted by 3 ms on purpose, the
estimate moves by 3.00 ms. On the thirteen ([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45283299894),
commit `aff5383`), now decided on all thirteen since the chain repeats within about 0.3:

| Recording | Default | Clock offsets | Change | IMU–camera (ms) | Accelerometer–gyroscope (ms) |
|---|---:|---:|---:|---:|---:|
| R_11_5cp | 88.16 | 86.04 | −2.12 | −0.69 | −0.48 |
| R_12_10cp | 64.07 | 65.09 | +1.02 | −0.81 | −0.46 |
| R_13_15cp | 78.10 | 78.33 | +0.23 | −0.37 | −0.53 |
| sequence_1_19 | 85.34 | 84.61 | −0.73 | −0.21 | +0.01 |
| sequence_1_20 | 86.70 | 84.90 | −1.80 | −0.18 | +0.16 |
| sequence_2_11 | 88.49 | 85.73 | −2.76 | −0.72 | −0.55 |
| sequence_2_12 | 51.02 | 42.80 | −8.22 | −1.20 | −0.43 |
| sequence_3_17 | 80.33 | 73.50 | −6.84 | −0.98 | −0.30 |
| sequence_3_18 | 57.76 | 54.37 | −3.39 | −1.21 | −0.45 |
| sequence_4_10 | 68.22 | 68.95 | +0.73 | −0.20 | −0.62 |
| sequence_4_11 | 76.05 | 74.35 | −1.70 | −0.18 | −0.78 |
| sequence_5_11 | 66.10 | 68.84 | +2.74 | −1.34 | −1.03 |
| sequence_5_12 | 6.19 | 6.21 | +0.02 | −0.72 | −0.83 |
| Mean of thirteen | 68.96 | 67.21 | −1.76 | | |

Five of thirteen gain: not kept. The offsets come out small and alike (−0.2 to −1.3 ms between the IMU and
the cameras, about −0.5 ms between the accelerometer and the gyroscope), so the per-device delays the driver
already applies leave little to find, and what the solve finds costs control points.

## What the five measurements say

Every term of the paper tried here lowers the solve's cost and, where measured, the ATE against the
pseudo-GT, and every one of them loses on the control points (camera path with the fisheye model −2.52, the
fisheye model −1.67, the clock offsets −1.76, the accelerometer matrix and the 5 s focal lengths on
sequence_3_17). The temperature terms by day are the exception. The paper's terms work inside its own
objective: its inertial residuals are whitened with fixed sigmas and additive floors (accelerometer noise
3×10⁻³ m/s²/√Hz against visloc-rs's 1.6×10⁻², the gyroscope 5×10⁻⁴ rad/s/√Hz against 2.8×10⁻⁴), its biases
walk per 5 s chunk, and its robust passes end with the calibration frozen. In visloc-rs's objective the same
freedom fits the pseudo-GT better and the surveyed points worse, the pattern sequence_3_18's drift showed
before ([Where the second sequences' heading drift comes from](lamaria_batch_ba.md#where-the-second-sequences-heading-drift-comes-from)).
Adopting the paper's terms would mean adopting its objective first.

## The paper's IMU noise

The first step towards the paper's objective: its noise densities and bias walks in the pass
(`--accel-noise 3e-3 --gyro-noise 5e-4 --accel-bias-rw 2.2e-3 --gyro-bias-rw 8.9e-6`, the walks per 5 s chunk
taken per √s, the pass's ×10 off; [run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45329522916),
commit `b8471fc`):

| Recording | Default | Paper's IMU noise | Change |
|---|---:|---:|---:|
| R_11_5cp | 87.75 | 83.11 | −4.63 |
| R_12_10cp | 63.88 | 66.77 | +2.90 |
| R_13_15cp | 78.10 | 76.98 | −1.11 |
| sequence_1_19 | 85.34 | 91.34 | +6.00 |
| sequence_1_20 | 86.38 | 90.65 | +4.27 |
| sequence_2_11 | 88.47 | 84.10 | −4.37 |
| sequence_2_12 | 51.02 | 43.45 | −7.57 |
| sequence_3_17 | 80.33 | 79.95 | −0.38 |
| sequence_3_18 | 57.78 | 56.80 | −0.98 |
| sequence_4_10 | 68.18 | 64.61 | −3.57 |
| sequence_4_11 | 76.05 | 72.14 | −3.92 |
| sequence_5_11 | 69.02 | 66.50 | −2.52 |
| sequence_5_12 | 6.18 | 6.44 | +0.26 |
| Mean of thirteen | 69.11 | 67.91 | −1.20 |

Four of thirteen gain: not kept. It moves the recordings more than any term so far, both ways: the two
Short walks of the second device gain 4–6 (sequence_1_19 reaches 91.3, its best), R_12_10cp gains 2.9, and
the longer and the low-light recordings lose up to 7.6. The noise is half of the objective's IMU side; the
paper's also has bias states per 5 s chunk with an absolute prior and fixed whitening with additive floors,
which GTSAM's preintegrated factors here do not have, so this run does not yet put the paper's camera terms in
the paper's objective.

## The paper's IMU model: biases per 5 s chunk

`solve --bias-chunk-seconds 5` holds the biases nearly constant within 5 s chunks and lets them step by the
paper's sigmas between them (0.005 m/s², 2×10⁻⁵ rad/s; a thousandth of that inside a chunk), through the
per-factor bias covariance of the combined IMU factors. With the paper's noise densities as above
([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45384406106), commit `39841c6`):

| Recording | Default | Paper's IMU model | Change | Noise only (above) |
|---|---:|---:|---:|---:|
| R_11_5cp | 88.16 | 82.05 | −6.12 | −4.63 |
| R_12_10cp | 63.74 | 69.45 | +5.71 | +2.90 |
| R_13_15cp | 78.10 | 77.58 | −0.52 | −1.11 |
| sequence_1_19 | 85.34 | 90.66 | +5.32 | +6.00 |
| sequence_1_20 | 86.69 | 85.35 | −1.35 | +4.27 |
| sequence_2_11 | 88.47 | 87.46 | −1.02 | −4.37 |
| sequence_2_12 | 51.02 | 41.10 | −9.92 | −7.57 |
| sequence_3_17 | 80.35 | 80.27 | −0.07 | −0.38 |
| sequence_3_18 | 57.76 | 59.35 | +1.58 | −0.98 |
| sequence_4_10 | 68.23 | 63.45 | −4.78 | −3.57 |
| sequence_4_11 | 76.06 | 73.21 | −2.84 | −3.92 |
| sequence_5_11 | 65.44 | 67.54 | +2.10 | −2.52 |
| sequence_5_12 | 6.11 | 6.54 | +0.43 | +0.26 |
| Mean of thirteen | 68.88 | 68.00 | −0.88 | −1.20 |

Five of thirteen gain: not kept, but the closest of the paper's terms so far. Without the two low-light
recordings (whose pass has its own settings) and sequence_2_12, the ten gain 0.61 on average, five of them.
sequence_2_12 loses 7.6–9.9 under every run with the paper's noise; R_12_10cp, sequence_1_19 and 3_18
gain with the chunked biases.

## The paper's camera path on the paper's IMU model

Both chains on the paper's IMU model (its noise, biases per 5 s chunk; the driver's `--ba-common-pass-args`),
the experiment adding the paper's camera path as before (fisheye model, cam1 per 5 s against cam0, both focal
lengths per 5 s, the gyroscope and accelerometer matrices;
[run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45438023214), commit `52632ba`):

| Recording | Paper's IMU model | With the camera path | Change | Same camera path, default IMU (above) |
|---|---:|---:|---:|---:|
| R_11_5cp | 82.05 | 84.20 | +2.15 | −1.90 |
| R_12_10cp | 69.45 | 56.30 | −13.15 | −6.51 |
| R_13_15cp | 77.58 | 78.93 | +1.35 | −2.51 |
| sequence_1_19 | 90.65 | 87.34 | −3.31 | −1.42 |
| sequence_1_20 | 85.37 | 69.45 | −15.92 | −4.90 |
| sequence_2_11 | 87.42 | 82.26 | −5.16 | −4.26 |
| sequence_2_12 | 41.09 | 56.14 | +15.05 | +10.31 |
| sequence_3_17 | 80.10 | 73.72 | −6.38 | −6.45 |
| sequence_3_18 | 59.41 | 52.59 | −6.82 | −3.84 |
| sequence_4_10 | 63.36 | 61.73 | −1.63 | −0.52 |
| sequence_4_11 | 73.24 | 70.76 | −2.48 | −0.07 |
| sequence_5_11 | 68.02 | 70.12 | +2.10 | +1.94 |
| sequence_5_12 | 6.68 | 6.49 | −0.18 | +0.15 |
| Mean of thirteen | 68.03 | 65.39 | **−2.64** | |

Four of thirteen gain: not kept. With the IMU side of the objective moved to the paper's, the camera terms
lose more than on visloc-rs's own IMU model, and lose most on R_12_10cp and sequence_1_20 (−13, −16). The
IMU model alone reproduces its earlier run (68.03 against 68.00). So the paper's hypothesis, that the
remaining gap is the camera calibration's drift and the gyroscope's intrinsics, does not carry over to this
pipeline even with the paper's camera model, priors, IMU noise and bias model: whatever makes those terms
pay in SLAM Dunk lies in the parts not reproduced here (the robust passes and the frozen-calibration
refinement, the fixed whitening floors, the 0.6–1.2 s keyframes, the RootSIFT front end with flow tracks,
the fused accelerometers, Ceres).

## SLAM Dunk itself, config by config

The [`slam_dunk_reference`](../.github/workflows/slam_dunk_reference.yml) workflow runs SLAM Dunk as published
(commit `38896a3` of jacobvm04/slam-dunk, its Docker image, its own extraction from the `.vrs`; only executed,
nothing copied) with each of its configs end to end (`run`; this release's `refine` rejects the packets its
own `prepare` writes), and the trajectories are scored with the same evaluator
([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45550732914); scored locally, the job's
evaluator lacked `tqdm`).

| SLAM Dunk config | sequence_3_17 | R_12_10cp | sequence_1_20 |
|---|---:|---:|---:|
| baseline (no camera path, no G; with the accelerometer, clock and thermal terms) | 52.65 | 81.09 | 95.12 |
| camera_only | 64.26 | 78.42 | 90.73 |
| gyro_only | 61.32 | 80.56 | 94.72 |
| **full** | **87.64** | **82.13** | **90.83** |
| no_clock (full without the clock offsets) | 71.60 | 81.70 | 89.99 |
| no_accelerometer | 69.56 | 81.04 | 89.62 |
| no_thermal | 86.96 | 82.01 | 91.20 |
| no_final_refinement | 86.51 | 80.95 | 89.27 |
| ladder_0 / ladder_1 / ladder_2 | 56.70 / 48.36 / 52.32 | 79.43 / 81.03 / 81.28 | 94.30 / 94.94 / 95.48 |
| no_auxiliary | 54.75 | 80.94 | 89.24 |
| visloc-rs, default chain | 80.35 | 63.88 | 86.70 |

Two things follow:

- **On sequence_3_17 the terms pay only together.** SLAM Dunk's own baseline scores 52.65, far below
  visloc-rs's 80.35; the camera path alone or G alone adds 9–12; all of them together reach 87.64, and taking
  out just the clock offsets (71.60) or the accelerometer intrinsics (69.56) loses most of it again.
  visloc-rs's "paper's model" pass above had no clock offsets and scored 73.93 there, next to SLAM Dunk's
  no_clock 71.60. The terms were never measured here all at once.
- **sequence_1_20 is the paper's one loss, and it reproduces.** SLAM Dunk's baseline scores 95.12 and its
  full model 90.83 (−4.29; the paper: −4.8), against visloc-rs's 86.70; G alone keeps it at 94.72, the camera
  path costs it.
- **On R_12_10cp the gap is not the model.** SLAM Dunk's baseline already scores 81.09 against visloc-rs's
  63.88, and its full model adds 1.0. What makes the difference there, and on sequence_1_20 (95.12 against 86.70), is in the baseline
  pipeline: front end, keyframes, robust passes or solver. On sequence_3_17 the same baseline is 28 points
  below visloc-rs's.

## All of the paper's terms at once

The pass SLAM Dunk's full config corresponds to, as far as visloc-rs has it: the fisheye model, the camera
path with the paper's priors (cam0 as the reference), the gyro and accelerometer intrinsics and the clock
offsets, all in one pass, paired against the default chain from the same VIO, online windows and first matching
on the thirteen (`EXPERIMENT_ARGS="--ba-fisheye-model --ba-stereo-reference 0 --ba-stereo-paper-priors
--ba-est-gyro-m --ba-est-accel-m --ba-est-time-offsets"`, run 45573280189).

| Recording | Default CP | All terms | Change | Recall at 1 m, default → all (%) |
|---|---:|---:|---:|---:|
| R_11_5cp | 87.90 | 85.77 | −2.13 | 100.0 → 100.0 |
| R_12_10cp | 63.74 | 57.96 | −5.78 | 60.0 → 40.0 |
| R_13_15cp | 78.10 | 78.30 | +0.20 | 93.3 → 93.3 |
| sequence_1_19 | 85.34 | 83.36 | −1.99 | 100.0 → 100.0 |
| sequence_1_20 | 86.70 | 82.78 | −3.92 | 100.0 → 100.0 |
| sequence_2_11 | 88.47 | 79.03 | −9.44 | 100.0 → 100.0 |
| sequence_2_12 | 51.16 | 60.45 | +9.29 | 25.0 → 60.0 |
| sequence_3_17 | 80.33 | 75.21 | −5.12 | 100.0 → 70.4 |
| sequence_3_18 | 57.78 | 54.65 | −3.13 | 41.7 → 33.3 |
| sequence_4_10 | 68.23 | 67.81 | −0.42 | 81.2 → 75.0 |
| sequence_4_11 | 76.05 | 75.39 | −0.66 | 100.0 → 100.0 |
| sequence_5_11 | 65.03 | 71.32 | +6.29 | 71.4 → 78.6 |
| sequence_5_12 | 6.34 | 6.30 | −0.05 | 0.0 → 0.0 |

Mean of the thirteen 68.86 → 67.56 (**−1.30**), 3 of 13 gain: not kept. On sequence_3_17 the pass scores 75.21,
below the default chain's 80.33 and far from SLAM Dunk's full 87.64; it sits with SLAM Dunk's no_clock (71.60)
and visloc-rs's earlier pass without the clock offsets (73.93), so the clock offsets add little here. The terms
that lift SLAM Dunk's own baseline by 35 points on sequence_3_17 do not lift visloc-rs's; together with
R_12_10cp and sequence_1_20, where SLAM Dunk's baseline alone is 17 and 8 points ahead, the gap points at the
pipeline the terms sit on (front end, keyframes, robust passes) rather than at the calibration model.

## The paper's front end in the pass: RootSIFT and the keyframe spacing

With the calibration terms ruled out as the gap, the pass by day gets keypoints of its own
(`--ba-experiment-pass-features`, lamaria_ba_chain.py `--pass-features sift|rootsift` with `--pass-feature-args`
and `--pass-match-args`), paired against the default chain from the same VIO and online windows. The online
windows keep the default SIFT; in low light (track 4) the pass keeps the low-light keypoints, so there the
experiment is the default chain (change 0; the first runs failed there on a rematch bug, fixed in 21bdd1c).

**900 RootSIFT keypoints per image, ratio test 0.78** (the paper's count and ratio; RootSIFT's distance limit
225; run 45714906572):

| Recording | Default CP | RootSIFT 900 | Change | Recall at 1 m, default → RootSIFT (%) |
|---|---:|---:|---:|---:|
| R_11_5cp | 87.90 | 85.10 | −2.80 | 100.0 → 100.0 |
| R_12_10cp | 63.74 | 74.72 | +10.98 | 60.0 → 80.0 |
| R_13_15cp | 78.14 | 78.97 | +0.83 | 93.3 → 100.0 |
| sequence_1_19 | 85.34 | 91.30 | +5.96 | 100.0 → 100.0 |
| sequence_1_20 | 86.69 | 87.55 | +0.85 | 100.0 → 100.0 |
| sequence_2_11 | 88.47 | 83.03 | −5.45 | 100.0 → 100.0 |
| sequence_2_12 | 51.02 | 46.11 | −4.91 | 25.0 → 30.0 |
| sequence_3_17 | 80.33 | 77.71 | −2.62 | 100.0 → 92.6 |
| sequence_3_18 | 57.76 | 63.76 | +6.00 | 41.7 → 45.8 |
| sequence_4_10, sequence_4_11 | low light: the default chain | | 0 | |
| sequence_5_11 | 68.38 | 73.81 | +5.43 | 71.4 → 92.9 |
| sequence_5_12 | 6.53 | 5.70 | −0.83 | 0.0 → 0.0 |

Mean change over the thirteen **+1.03**, 6 of the 11 it applies to gain. The largest gain is on R_12_10cp, where
SLAM Dunk's baseline is 17 points ahead; this is the first change measured here that closes part of the
baseline-pipeline gap. One run is not yet a decision (sequence_2_12 and the Moving recordings move by several
points between runs): a repeat (run 45751972024) and 1,500 RootSIFT keypoints at ratio 0.78 (run 45751990291)
follow.

**Keyframes 1 s apart** (`--kf-step 20`, every second keyframe of the online windows; the paper spaces them
max(0.6 s, T/1500); run 45714886254): R_11_5cp −11.46, R_12_10cp −5.55, R_13_15cp −1.32, sequence_1_19 −8.59,
sequence_1_20 −13.31, sequence_2_11 −16.37, sequence_2_12 −10.40, sequence_3_17 −12.49, sequence_3_18 +2.92,
sequence_5_11 −11.67, sequence_5_12 −0.10; mean over the thirteen −6.80. The 0.5 s keyframes stay.

**The repeat and 1,500 keypoints.** The 900-keypoint run repeats within 0.4 on every recording (run 45751972024:
+1.10 over the thirteen, 6 gain; the low-light pair now runs, at 0). With 1,500 RootSIFT keypoints at ratio 0.78
(run 45751990291):

| Recording | Default CP | RootSIFT 1,500 | Change | Recall at 1 m, default → RootSIFT (%) |
|---|---:|---:|---:|---:|
| R_11_5cp | 87.90 | 87.75 | −0.15 | 100.0 → 100.0 |
| R_12_10cp | 64.07 | 75.81 | +11.74 | 60.0 → 90.0 |
| R_13_15cp | 77.72 | 76.19 | −1.53 | 93.3 → 100.0 |
| sequence_1_19 | 85.34 | 87.28 | +1.93 | 100.0 → 100.0 |
| sequence_1_20 | 86.70 | 87.27 | +0.57 | 100.0 → 100.0 |
| sequence_2_11 | 88.47 | 85.29 | −3.18 | 100.0 → 100.0 |
| sequence_2_12 | 51.02 | 45.49 | −5.53 | 25.0 → 20.0 |
| sequence_3_17 | 80.33 | 82.36 | +2.02 | 100.0 → 96.3 |
| sequence_3_18 | 57.76 | 64.57 | +6.80 | 41.7 → 50.0 |
| sequence_4_10 | 68.18 | 68.18 | 0 | 81.2 → 81.2 |
| sequence_4_11 | 76.05 | 76.05 | 0 | 100.0 → 100.0 |
| sequence_5_11 | 66.08 | 69.50 | +3.42 | 71.4 → 85.7 |
| sequence_5_12 | 6.06 | 6.68 | +0.63 | 0.0 → 0.0 |

Mean 68.90 → 70.19 (**+1.29**), 7 of 13 gain: kept. The ratio test and RootSIFT carry R_12_10cp (+11 with
either count); fewer keypoints help sequence_1_19 more (+6.0 against +1.9), more keypoints sequence_3_17 (−2.6
against +2.0) and R_11_5cp. Both counts lose on track 2 (sequence_2_11, 2_12). The driver's default is now the
pass on 1,500 RootSIFT keypoints of its own matched at ratio 0.78 (`--ba-pass-keypoints rootsift`; `sift` restores
the pass on the online windows' SIFT). Against SLAM Dunk's baseline: R_12_10cp 75.81 against 81.09 (the gap from
17 to 5 points), sequence_1_20 87.27 against 95.12 (still 8).

The new default chain on its own (run 45785508883, commit 9af669f): mean of the thirteen **70.18** (the default
before it: 68.86–69.03), within 0.6 of the paired run on every recording (R_12_10cp 76.28, sequence_3_17 82.35).

## Where visloc-rs's trajectory differs from SLAM Dunk's

The RootSIFT default chain (run 45785508883) against SLAM Dunk's baseline on the same recordings, both at 20 Hz on
the same timestamps. Per control point, horizontal error after the evaluator's alignment (m):

| | sequence_1_20 | R_12_10cp |
|---|---|---|
| visloc-rs (CP 87.20 / 76.28) | 0.03–0.42, median 0.27 | 0.25–1.29, median 0.51 |
| SLAM Dunk baseline (95.12 / 81.09) | 0.03–0.21, median 0.14 | 0.09–0.70, median 0.46 |

Which part of the trajectory carries the gap, by swapping parts of one trajectory into the other (SLAM Dunk's
baseline aligned to visloc-rs's by a similarity) and scoring:

| Trajectory scored | sequence_1_20 | R_12_10cp |
|---|---:|---:|
| SLAM Dunk baseline | 95.12 | 81.09 |
| SLAM Dunk's positions, visloc-rs's rotations | 95.08 | 81.07 |
| visloc-rs's positions, SLAM Dunk's rotations | 87.18 | 76.28 |
| SLAM Dunk's positions plus visloc-rs's position difference faster than 10 s | 95.12 | 81.14 |
| SLAM Dunk's positions plus visloc-rs's position difference slower than 10 s | 87.19 | 76.27 |
| visloc-rs | 87.20 | 76.28 |

The whole gap is in the positions over more than 10 s: the rotations (0.3° apart on average, a near-constant
offset of the body frame that removed changes nothing) and the motion within 10 s score as SLAM Dunk's. Local
similarities over eighths of each walk show what kind of drift it is: on sequence_1_20 visloc-rs's scale runs
1.3 % above SLAM Dunk's over the first eighth and 0.1–0.2 % below over the last four; on R_12_10cp its heading
turns from −0.85° to +0.86° over the walk, with ±1 % scale.

Long-range shape comes from long tracks and distant points. visloc-rs's pass on R_12_10cp keeps 249,145
landmarks with 918,299 observations (3.7 per landmark) from 5.5 M keypoints; 438,052 tracks go into the
triangulation and 41 % of them leave it there, most at the 1° triangulation angle gate (`--min-angle`) that
drops distant, low-parallax points. The paper triangulates from the initial poses and leaves outliers to its
robust passes.

**The angle gate is not it.** The pass with the gate at 0.25° (run 45912773073) keeps 23 % more landmarks on
R_12_10cp (305,648) but its heading drifts as before: R_11_5cp −1.99, R_12_10cp −0.77, R_13_15cp −0.91,
sequence_1_19 −1.01, 1_20 +1.01, 2_11 +0.43, 2_12 +1.39, 3_17 −0.20, 3_18 +0.26, 4_10 −0.64, 4_11 −1.52, 5_11 +0.42,
5_12 −0.21; mean −0.29. At 0.5° (run 45912780873): mean −0.03, from −1.56 (sequence_4_11) to +1.90 (2_12). The gate
stays at 1°.

**No stereo matches.** The two SLAM cameras' optical axes are 75.2° apart and the matching skips pairs whose
axes differ by more than 75° (`--max-axis-angle`), so cam0 and cam1 of the same keyframe were never matched, and
cross-camera pairs only when the head turns. The batch pass so had almost nothing of the rig's 13.8 cm baseline
at one instant, the direct hold on the scale. SLAM Dunk matches camera 0 with camera 1 (Table 5). `match
--stereo` adds the pair of each keyframe within the rig's epipolar band (on a synthetic scene with the training
calibration: 1,294 of 1,294 matches right); the pass with it on the thirteen: run 45945971578.

**The paper's other front-end settings, one at a time** (the pass only, paired against the RootSIFT default
chain on the thirteen; low light runs the default chain there):

| Change | R_11 | R_12 | R_13 | 1_19 | 1_20 | 2_11 | 2_12 | 3_17 | 3_18 | 5_11 | 5_12 | Mean of 13 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SIFT contrast threshold 0.006, edge threshold 12 (run 45930831921) | −2.82 | −1.82 | −0.29 | +1.04 | +2.84 | +0.05 | +4.32 | −2.08 | +0.17 | +2.13 | −0.08 | +0.27 |
| Revisits within 25 m (run 45930840980) | −0.25 | −1.76 | +0.14 | −0.08 | +0.14 | +0.10 | 0 | −0.08 | −0.01 | 0 | 0 | −0.14 |
| Same-keyframe stereo matches, 2 px band (run 45945971578) | −0.64 | +1.19 | −0.59 | +2.16 | −2.47 | +1.18 | +0.25 | +0.78 | −1.24 | −0.03 | +0.16 | +0.06 |
| The same and cross-camera pairs up to 100° apart (run 45962473835) | +0.85 | −1.43 | +0.69 | +0.37 | −2.49 | +0.31 | −0.98 | +1.57 | +0.36 | −1.79 | −0.08 | −0.20 |

None is kept. The stereo pairs add 52,000 matches on sequence_1_20 (26 a keyframe): the rectified crops of the
two cameras overlap by about 40°, against about 77° on the raw fisheye images SLAM Dunk matches, and the
sequence_1_20 scale profile against SLAM Dunk stays as it was (1.0136 / 1.0060 / … / 0.9984 per eighth, against
1.0126 / 1.0055 / … / 0.9989). The same small changes move single recordings by ±2–3, so only the mean over the
thirteen decides.

The scale drift is the same whatever the front end, so it is in the model. Without real stereo the scale rests on
the accelerometer, and on sequence_1_20 the pass's accelerometer bias moves from (−0.013, 0.006, −0.010) to
(0.011, 0.007, −0.021) m/s² over the first half, where the scale drifts, while the device warms up. The pass
loosens the gyroscope's bias walk tenfold over the first 300 s (`--gyro-rw-warmup`) but not the
accelerometer's; `solve --accel-rw-warmup` does it for the accelerometer: runs 45983348355 (×10) and
45983360728 (×30).

**Neither warm-up is it.** The accelerometer's bias walk ×10 over the first 300 s (run 45983348355): mean −0.11,
4 gain; ×30 (run 45983360728): +0.27, carried by sequence_2_12 (+7.0), 4 gain. On sequence_1_20 the first eighth's
scale stays 1.0138 and 1.0148 against SLAM Dunk; the walk lets the first bias run to 0.1–0.3 m/s² instead. Without
the gyroscope's warm-up walk (run 46008754071, `--gyro-rw-warmup 1`) it is 1.0123. The scale profile moves with
neither the front end nor the IMU's walks: the pass keeps the scale it starts from. (SLAM Dunk's full and baseline
runs differ by 0.5 % over the same eighth.)

**The stereo band was too narrow.** The pass turns cam0 by 0.46°, 0.32° and 0.19° about its axes from the factory
rig on sequence_1_20 and cam1 by under 0.07°: the factory stereo rotation is about 0.6° off, 2.5 px at the pinhole
focal length, beyond the 2 px band of the stereo pairs above. `match --stereo-tau 8` (run 46035882190).

**The raw fisheye would not bring the stereo.** On R_11_5cp (frame 1100033591250), SIFT on the raw fisheye
images (the SLAM streams of a sparse VRS copy, 0.94 GB) mapped to the pinhole images by inverting the radial
model lands within 0.35 px (median) of the same keypoints in the ASL pinhole images, and 23–31 % of the raw
keypoints lie beyond the pinhole crop (more than 57.5° off axis). But cam0–cam1 matches within the rig's epipolar
band stay few: 61 on the pinhole images and 95 on the raw ones (2 px; 31 and 75 at 8 px, where more candidates fail
the ratio test). The overlap is at the two images' edges, where the views differ most. With `--stereo-tau 8` the
pass gets 122,000 stereo matches on sequence_1_20 (60 a keyframe; run 46035882190).

**Where the scale drift starts.** The chain's stages on sequence_1_20 (run 46043552632, which keeps the VIO and
online-window trajectories), local scale per eighth against SLAM Dunk's baseline:

| Stage | CP | First eighth | Second | … | Last |
|---|---:|---:|---:|---|---:|
| VIO (the seed) | 33.55 | 0.9994 | 0.9678 | … | 0.9699 |
| Online windows | 81.62 | **1.0153** | 1.0012 | … | 0.9900 |
| Pass with the revisits (ba2) | 86.21 | 1.0114 | 1.0063 | … | 0.9988 |
| Chain (after the rematch) | 87.38 | 1.0126 | 1.0054 | … | 0.9988 |

The VIO has the first eighth's scale right; the online windows put it 1.5 % high and the pass keeps it. The first
240 s get their online estimate from short windows (0:60, 0:120, … 0:480 keyframes) solved while the gyroscope's
bias walk is ten times looser (`--gyro-rw-warmup`). The experiments above all shared the default chain's online
windows; `--ba-experiment-online-args` gives an experiment its own (run 46053914300: without the warm-up walk).

**Stereo pairs in an 8 px band** (run 46035882190): R_11 −0.98, R_12 +1.41, R_13 −1.18, sequence_1_19 +3.18,
1_20 −0.35, 2_11 +0.13, 2_12 +2.37, 3_17 +0.49, 3_18 −0.77, 4_10 0, 4_11 0, 5_11 0.00, 5_12 +0.49: mean +0.37,
6 of 13 gain, just under the rule; repeated in run 46076486039. **The online windows without the gyroscope's
warm-up walk** (run 46053914300, four recordings): R_11 −0.84, R_12 −1.12, sequence_1_19 +1.00, 1_20 −0.36, and
the online first eighth of sequence_1_20 stays 1.0148: not the warm-up.

The repeat of the 8 px stereo pairs (run 46076486039, stopped after four recordings) reproduced the first run
(R_11 −0.78, sequence_1_19 +3.18, 1_20 −0.35): +0.37, not kept. **The pass's matches by essential-matrix RANSAC**
on unguided ratio-test matches (`match --verify essential` for SIFT, the paper's verification; run 46063184158,
stopped with eleven done): R_11 −0.38, R_12 +1.06, R_13 +0.96, sequence_1_19 −0.40, 1_20 −4.39, 2_11 +1.58, 2_12
+5.29, 3_17 −12.53, 3_18 −5.48, 4_10 0, 4_11 0; fewer matches (1.8 M against 2.4 M on R_11) at twenty times the
time. Not kept. **The online windows starting with 480 keyframes at once** (run 46076673577, four recordings):
the online first eighth of sequence_1_20 comes to 1.0090 instead of 1.0153, but R_11 −0.71, R_12 −10.42,
sequence_1_19 −12.94, 1_20 −23.06: from the VIO with zero biases a four-minute window does not settle. Next: the
two small gains together, the paper's SIFT thresholds and the 8 px stereo pairs (run 46094318543).

**The paper's SIFT thresholds and the 8 px stereo pairs together** (run 46094318543):

| Recording | Default CP | Both | Change | Recall at 1 m, default → both (%) |
|---|---:|---:|---:|---:|
| R_11_5cp | 87.75 | 84.95 | −2.79 | 100.0 → 100.0 |
| R_12_10cp | 75.64 | 76.34 | +0.70 | 90.0 → 90.0 |
| R_13_15cp | 76.18 | 76.66 | +0.48 | 100.0 → 100.0 |
| sequence_1_19 | 87.28 | 92.58 | +5.30 | 100.0 → 100.0 |
| sequence_1_20 | 87.38 | 83.54 | −3.84 | 100.0 → 100.0 |
| sequence_2_11 | 85.29 | 85.79 | +0.50 | 100.0 → 100.0 |
| sequence_2_12 | 45.49 | 54.39 | +8.91 | 20.0 → 40.0 |
| sequence_3_17 | 82.36 | 83.53 | +1.18 | 96.3 → 96.3 |
| sequence_3_18 | 64.57 | 62.61 | −1.96 | 50.0 → 45.8 |
| sequence_4_10, 4_11 | low light: the default chain | | 0 | |
| sequence_5_11 | 64.72 | 67.34 | +2.62 | 85.7 → 85.7 |
| sequence_5_12 | 6.98 | 7.13 | +0.15 | 0.0 → 0.0 |

Mean 69.84 → 70.70 (**+0.86**), 8 of 13 gain: kept, the driver's default since (`--ba-pass-keypoint-args`,
`--ba-pass-keypoint-match-args`). The two single changes gained +0.27 and +0.37; sequence_2_12 carries much of
the sum (without it, +0.19 over the other twelve), and sequence_1_20 and R_11_5cp lose. Track 2, the one track the
RootSIFT pass lost, gains 4.7.

The new default chain on its own (run 46120446210, commit 9c22a67): mean of the thirteen **71.14** (70.18 before
the thresholds and the stereo pairs), sequence_1_19 92.58, 2_12 54.39, 5_11 73.52.

## One run is one draw: the keyframe phase

The default chain repeats within 0.7 CP between runs on the training runners (eleven runs, all recordings but
sequence_5_11, which spans 10.8), but on the test set two runs of the same chain on other runners differ by up to
1.7 m (the low-light estimates of submissions 13 and 14). `--ba-kf-phase` starts the keyframes (every 10th stereo
frame) at another frame: the same chain on other images of the same recording (runs 46231630085, phase 3, and
46231638762, phase 6; phase 0 is run 46120446210).

| Recording | Phase 0 | Phase 3 | Phase 6 | The three averaged |
|---|---:|---:|---:|---:|
| R_11_5cp | 84.95 | 93.16 | 93.75 | 91.62 |
| R_12_10cp | 76.34 | 82.22 | 81.47 | 83.77 |
| sequence_1_19 | 92.58 | 83.52 | 83.24 | 88.02 |
| sequence_1_20 | 83.43 | 88.32 | 89.54 | 89.75 |
| sequence_2_11 | 85.79 | 85.21 | 84.11 | 86.82 |
| sequence_2_12 | 54.39 | 28.03 | 34.66 | 37.62 |
| sequence_3_17 | 83.33 | 67.57 | 72.08 | 76.61 |
| sequence_3_18 | 62.61 | 62.42 | 69.49 | 65.02 |
| sequence_4_10 | 68.18 | 62.77 | 43.50 | 62.13 |
| sequence_4_11 | 76.05 | 63.60 | 65.39 | 69.92 |
| sequence_5_11 | 73.52 | 73.36 | 66.08 | 74.01 |
| sequence_5_12 | 6.83 | 6.50 | 6.52 | 6.91 |
| **Mean of these twelve** | **70.67** | 66.39 | 65.82 | 69.35 |

(R_13_15cp: 76.86, 79.41, 77.23; its ground truth is not kept locally for the average.)

- **A single run is a draw of ±10 on a recording.** The phase moves R_11_5cp by 8.8, sequence_3_17 by 15.8,
  sequence_2_12 by 26.4 and sequence_4_10 by 24.7.
- **Phase 0 is the tuned draw.** It scores 4.3 and 4.9 above the other two phases on the mean: every setting of
  the chain was chosen against phase 0's runs, on those very keyframes, which is why gains measured there carry
  over to the test set only in part (submission 14: +0.96 on training, 0.0 on the test set).
- **Averaging the three** (`lamaria_average_estimates.py`: rigidly aligned onto the first, positions and
  quaternions averaged) scores 69.35, 1.7 above the mean of the three single runs (67.63), and above it on 11 of
  12 recordings; no criterion is needed. On the test set, where phase 0 is not tuned, a single run is worth the
  67.63 kind, so the average should gain about 1.7 there. The test split at phases 3 and 6: runs 46255578800 and
  46255587345 (phase 0 is submission 14).
- **Measure on more than one phase.** A change judged at phase 0 alone can fit its keyframes; the rule should
  compare the averages over phases.

**Five phases** (phases 5 and 8 added: runs 46365632082, 46365646336). Mean over the twelve of the five single runs:
phase 0 70.67, 3 66.39, 5 about 63.4, 6 65.82, 8 about 63.4 (65.92 in all). Averages:

| Phases averaged | Mean of twelve | Mean of the same single runs | Gain |
|---|---:|---:|---:|
| 0, 3, 6 | 69.35 | 67.63 | +1.72 |
| 0, 5, 8 | 66.76 | 65.80 | +0.96 |
| 3, 5, 8 | 65.03 | 64.37 | +0.66 |
| 0, 3, 5, 6, 8 | 67.50 | 65.92 | +1.58 |

Averaging gains over its own single runs in every combination, by +0.7 to +1.7 with three runs and +1.6 with five;
the five-run average does not beat the 0, 3, 6 one (2 of 12), whose phase 0 is the tuned draw. On the test set,
where no phase is tuned, five runs would steady the gain rather than raise it much, at two more test runs.

**The pass from the VIO** (SLAM Dunk's order without the online windows; `--ba-experiment-pass-from-vio`, runs
46409662149 and, with 200 iterations a solve, 46409695632, stopped early): R_11_5cp +2.84 (both), sequence_1_19
−32.27 (−23.88 with 200 iterations), sequence_1_20 −45.75. The first eighth's scale comes out right (1.0029
against SLAM Dunk's), but from the VIO (CP 33 on sequence_1_20) the pass does not settle: the online windows are
what brings it into reach. SLAM Dunk's seed VIO is good enough to start a whole-recording solve from; this one is not.

**Online windows of 960 keyframes** (run 46430084802, stopped with four done): R_11_5cp +0.19, R_12_10cp −0.72,
sequence_1_19 −5.20, 1_20 −12.94; the online first eighth of sequence_1_20 stays 1.0148. Not the window length.
Neither the warm-up walk, nor a long first window, nor longer windows, nor starting the pass from the VIO moves the
early scale without breaking the rest: where it comes from in the online windows is still open.

**Where in the online windows** (run 46502368724, `online --snapshot-s 600`: the first 600 s after each window).
Local scale against SLAM Dunk's baseline on sequence_1_20, over 0–125 s and 125–250 s:

| After window | 0–125 s | 125–250 s |
|---|---:|---:|
| (the VIO) | 1.0045 | 0.9731 |
| 0:60 | 1.0046 | 0.9732 |
| 0:120 | 1.0095 | 0.9732 |
| 0:240 | 1.0125 | 0.9732 |
| 0:300 | 1.0151 | 0.9726 |
| 0:480 | 1.0189 | 0.9997 |
| 60:540 and after | 1.0162 | 1.000–1.002 |

The start is not set wrong by a short first window: it grows as each window adds data, and the window that sets
the second segment right (0.973 → 1.000) pushes the first one up (1.005 → 1.019); from 60:540 on, each window's
first keyframe stays at its estimate and the start no longer moves. The solve trades scale between the two
segments: with almost no stereo, the per-segment focal scale (`--est-focal`, also in the online windows) is the
first suspect. On R_12_10cp the start's scale stays at 0.99–1.00 and the windows remove a heading error of the VIO
step by step (+5° to +9° against SLAM Dunk at 250–600 s). Next: the online windows without the focal estimate
(`--no-est-focal`).

**The online windows without the focal estimate** (run 46527694361): the start of sequence_1_20 grows less —
1.0121 after 0:480 instead of 1.0189, 1.0095 after 60:540 instead of 1.0162 — but it still grows, and CP moves by
R_11_5cp +0.72, R_12_10cp −1.19, sequence_1_19 +1.06, 1_20 −2.22. The focal estimate carries part of the trade,
not all of it; next suspects are the per-segment camera rotations and the IMU's bias walk in the online windows.

**The camera rotations hold the scale.** The online windows without the focal estimate and without the camera
rotations (`--no-est-focal --est-extrinsic=`, run 46639523152, stopped): sequence_1_20's start falls to 0.94 and
then 0.93 against SLAM Dunk and its CP from 87.52 to 45.88 (R_11_5cp +2.43, R_12_10cp −0.21): the factory
IMU-camera rotations, about 0.5° off, set the scale, and the estimated rotations correct it. Each solve estimates
them in 8 time segments (`--ext-segments`), which in a 480-keyframe online window means a rotation every 30 s:
room to trade scale between parts of the window. Next: one rotation per camera a window (`--ext-segments 1`), in
the online windows, and in the pass too.

**Three online-window variants on four recordings** (paired against the default chain; the jobs that lost the ETH
server at scoring were scored locally):

| Online windows | sequence_1_20 | R_12_10cp | sequence_1_19 | R_11_5cp | Start of 1_20 after 0:480 |
|---|---:|---:|---:|---:|---:|
| Accelerometer bias walk ×0.3 (run 46639560368) | +3.91 | +0.12 | +0.22 | +0.92 | 1.0192 |
| One camera rotation a window (`--ext-segments 1`, run 46665949980) | +0.74 | +0.45 | +0.38 | +0.23 | 1.0165 |
| The same, and one rotation in the pass too (run 46665993084) | +1.40 | −0.67 | −6.36 | −1.28 | 1.0165 |

Neither stops the start from growing, but the first two gain on all four. The tighter accelerometer walk in the
online windows goes to all thirteen at keyframe phases 0, 3 and 6, to be judged on the averaged phases.

**The tighter accelerometer walk on the thirteen** (online windows `--accel-rw-scale 0.3`, phase 0, run
47405655423, after the ETH data server's outage of 1–4 December and its rate limiting): R_11 +0.89, R_12 +0.12,
R_13 −0.17, sequence_1_19 −0.11, 1_20 +3.96, 2_11 +0.21, 2_12 −2.89, 3_17 −0.93, 3_18 +0.19, 4_10 +0.15, 4_11 −3.73,
5_11 −0.32, 5_12 −0.93: mean −0.27, 6 of 13 gain. The four-recording gain does not hold (the online windows' options
reach the low-light chain too, where 4_11 loses 3.7). Not kept, and not run at the other phases. Next: one camera
rotation per online window (`--ext-segments 1`, +0.45 on four) on the thirteen.

**One camera rotation per online window on the thirteen, at three phases** (`--ext-segments 1` in the online
windows; runs 47479729111, 47530352016, 47530366464). Per phase, mean change over the thirteen: phase 0 −0.47
(sequence_2_12 −10.89), phase 3 −0.51 (4_10 −4.07, 4_11 −3.52), phase 6 −0.23 (1_20 −4.44). The three phases
averaged against the three baselines averaged, on the twelve with local ground truth: R_11 +0.19, R_12 +0.76,
sequence_1_19 +0.47, 1_20 −1.29, 2_11 −0.36, 2_12 −3.25, 3_17 +2.41, 3_18 −0.11, 4_10 −4.18, 4_11 −1.75, 5_11
+0.12, 5_12 +0.16: mean −0.57, 6 of 12 gain. Not kept: the four-recording gain (+0.45, 4 of 4) was the four's.
Both online-window changes that gained on four recordings lose on the thirteen; the start's scale on
sequence_1_20 stays unexplained by a single knob of the online windows.

## Started from SLAM Dunk's trajectory: the cost or the start?

Which of the two holds visloc-rs back, the cost its batch pass minimises or where the pass starts? The pass was
started from SLAM Dunk's baseline trajectory (`--ba-experiment-pass-init`: `init-from` aligns it rigidly onto the
online windows' result, on their timestamps; SLAM Dunk's output from the reference run, only executed), everything
else as the default chain (run 48067999811; sequence_1_20 and 3_17 failed on the data server's 429s).

| R_12_10cp | CP | Pass cost (first solve: initial → after 60 iterations) |
|---|---:|---|
| SLAM Dunk baseline, the start | 81.09 | |
| online windows, the default start | 60.75 | |
| pass from the online windows (ba2) | 65.34 | 587,612 → 140,862 |
| pass from SLAM Dunk (ba2) | 66.64 | 470,236 → 143,310 |
| default chain (ba3, after the rematch) | 77.59 | |
| pass from SLAM Dunk (ba3) | 72.18 | |

The two starts are 3.2 m rms apart. Started from SLAM Dunk's trajectory, the pass leaves it: 81.09 → 66.64 after
the first two solves, next to the 65.34 it reaches from its own start, and it ends at a slightly higher cost than
from its own start. SLAM Dunk's trajectory is not a minimum of visloc-rs's cost: the gap is in the cost (the
residuals, their weights, the calibration it fits or the tracks), not in the start. The next step reruns the pass
locally on the same inputs with one term at a time changed, to find which one pulls the trajectory away.

### One term at a time (R_12_10cp, local)

The ba3 solve (`solve --loops` on the rematch's matches, the default pass options) rerun locally from a given start
with one option changed. "SLAM Dunk" starts from its baseline aligned onto ba2 (81.09 as it is); "ours" from ba2.
Cost: reprojection + IMU at the end.

| Start | Change | CP | Reprojection | IMU |
|---|---|---:|---:|---:|
| ours | none (the default ba3) | 78.41 | 147,624 | 6,654 |
| SLAM Dunk | none | 70.07 | 150,998 | 6,568 |
| SLAM Dunk | IMU noise × 30 (`--imu-noise-scale 30`) | **82.38** | 141,545 | 154 |
| SLAM Dunk | gyroscope noise × 30 only | 80.00 | 142,253 | 659 |
| SLAM Dunk | accelerometer noise × 30 only | 71.30 | 149,726 | 4,939 |
| SLAM Dunk | gyroscope bias walk × 30 | 69.93 | 150,705 | 5,534 |
| SLAM Dunk | `--est-gyro-m` | 72.10 | 149,499 | 3,954 |
| SLAM Dunk | `--est-time-offsets` | 72.90 | 147,408 | 5,119 |
| ours | IMU noise × 30 | 66.94 | 138,193 | 170 |
| ours | gyroscope noise × 10 / × 3 | 67.58 / 72.91 | | |
| ours (78.41 result) | IMU noise × 30 / gyroscope noise × 30 / × 10 | 78.77 / 78.62 / 78.57 | | |
| ours | `--band 128` / `--band 256` | 65.87 / 78.20 | 147,719 / 147,643 | 6,658 / 6,654 |

What pulls SLAM Dunk's trajectory away is the gyroscope's white noise: at the calibration's density the gyroscope
fixes each half-second rotation to about 0.01°, and SLAM Dunk's trajectory disagrees with the integrated gyroscope
by about 0.05° per half second (about 0.03° once a response matrix and a clock offset are fitted), visloc-rs's by
about 0.02°. Loosening it does not help visloc-rs's own start, though, and the reprojection cost cannot tell the
two apart: both solutions' states saved and every common observation reprojected with each, the costs differ by
0.15 % (SLAM Dunk's slightly lower). The two trajectories differ by a slow heading bend, about 2° over the
recording's 1,000 s (up to 4.8 m at the ends), and R_12 has no revisit more than 64 s apart (none within 15 m;
`loops --max-dist 40` finds 441 keyframe pairs instead of 384, none more than 148 keyframes apart). Only 35 of
262,000 landmarks span more than 256 keyframes. Solutions whose costs differ by 0.1 % score 65.9, 78.2 and 78.4
(`--band`), and averaging them scores below the best (73.9). On an open path the CP Score is decided along a
direction the data barely constrain; no single term of the cost moves visloc-rs to SLAM Dunk's trajectory.

### sequence_1_20: the start, then the same flat direction

The same local reruns on sequence_1_20 (thermal terms on, as the chain runs it by day; run 48089621879's work
directory, the rematch's matches regenerated). SLAM Dunk's baseline scores 95.12 on its own and 95.12 aligned
onto ba2 (0.39 m rms from it); the default chain's ba1 / ba2 / ba3 score 88.25 / 87.09 / 87.52.

| Start | Change | CP | Reprojection | IMU | Total |
|---|---|---:|---:|---:|---:|
| ours (ba2) | none (ba3) | 87.52 | 143,863 | 8,916 | 152,907 |
| SLAM Dunk | none | 95.65 | 146,842 | 3,456 | 150,434 |
| SLAM Dunk | gyroscope noise × 30 | 95.87 | 144,624 | 465 | 145,092 |
| SLAM Dunk | IMU noise × 30 | 95.56 | 144,397 | 53 | 144,454 |
| ours (ba2) | `--prior-rot-sigma 0.1` / `1.0` | 85.13 / 85.13 | 142,762 | 3,525 | 146,416 |

Here SLAM Dunk's trajectory stays where it is under visloc-rs's cost, at a lower cost than visloc-rs's own
solution: the default solve sits in a worse minimum. Most of that is the first seconds: the default solution's
tilt is 5° off SLAM Dunk's at the first keyframe, 0.8° after 5 s, 0.3° after 10 s, and the first keyframe's
rotation is pinned at the start's (1e-4 rad). Loosening the pin frees the tilt (0.7° left at the first
keyframe), halves the IMU cost and ends below SLAM Dunk's cost, but scores 85.13. Rigidly aligned over windows,
the solutions differ from SLAM Dunk's by 0.03 m over 30 s, 0.10 m over 120 s, 0.18 m over 300 s and 0.35 m over
the recording (0.21 m over 300 s with the pin loosened; SLAM Dunk's start under gyroscope noise × 30: 0.02 m over
300 s): a slow drift, which the cost again prefers slightly on visloc-rs's side.

### sequence_1_20's local scale, and piecewise scale modes

Per 120 s window (Sim(3) scale of visloc-rs's trajectory against SLAM Dunk's baseline), the default ba3 on
sequence_1_20 runs +1.18, +0.84, +0.45, +0.38, −0.22 … −0.40 %: 1.5 % too large in the first two minutes, while
the cameras warm from 8 to 20 °C. Stretching ba3's displacements by SLAM Dunk's window scales alone (nothing
else changed; diagnosis only) scores 94.24 against 87.52; on R_12 the same correction moves 78.41 to 78.71 (its
gap is the heading). The profile is already in the online windows' result (+1.61 % in the first window) and no
solve option moves it: accelerometer bias walk ×10 or ×10 / ×30 at the start (`--accel-rw-warmup`), or
`--est-accel-m`, all score 87.37–87.51 with the same profile. SLAM Dunk's own ablations that start 0.3–0.6 %
larger than its baseline score 89.2–91.2, those within 0.25 % 94.3–95.5.

`--modes scaleN` (new) adds N piecewise scale modes, each stretching the displacements over its own time piece,
to the undamped border of the solve, as `yawN` does for the heading. They do not combine with the thermal gyro
terms, so these runs drop them (sequence_1_20's default without them: 87.39):

| Run (from ba2) | sequence_1_20 | R_12_10cp |
|---|---:|---:|
| Default | 87.39 | 78.41 |
| `--modes scale4` | 91.10 | 72.01 |
| `--modes scale8` | **91.71** | 71.79 |
| `--modes scale16` | 90.07 | |

The modes' steps alternate in sign between neighbouring pieces, the final costs move by less than 0.02 %, and
sequence_1_20's first-window excess stays (+1.18 %); the gains come from its later windows. R_12 loses 6.4–6.6
points. The scale modes stay off.

### sequence_1_20's online windows

The online windows rerun locally on sequence_1_20 (the first match regenerated with the chain's options, 6,646,683
matches as in CI; the rerun reproduces CI's online result, 81.77, to the digit). Scale per 120 s window against
SLAM Dunk's baseline, first three windows:

| Online windows | CP | Scale per 120 s window (%) |
|---|---:|---|
| Default | 81.77 | +1.61 +0.63 +0.28 |
| Thermal gyroscope terms (`--imu-temp`, as the pass by day) | 74.59 | +1.56 +0.66 +0.17 |
| First window 240 keyframes (`--first-window 240`) | 82.03 | +1.27 +0.45 +0.24 |
| Accelerometer bias walk ×10 at the start (`--accel-rw-warmup 10`) | 82.36 | +1.59 +0.70 +0.26 |

Over 20 s windows the excess sits in the first 20 s: the path is 9.4 % longer than SLAM Dunk's there in the online
result and 8.1 % in ba3, where the VIO is within 0.5 %; from 20 s on the 20 s windows are within ±2.3 %. That
start does not reach the CPs, though: ba3 with its first 5, 10, 20 or 30 s replaced by the VIO's (rigidly attached
at the seam) scores 87.50–87.52. No option of the online windows moves the profile; the gap to SLAM Dunk on
sequence_1_20 is the slow drift of the later windows, as on R_12.

### The online windows' start on the thirteen

Online windows with the accelerometer's bias walk ten times looser at the start (`--accel-rw-warmup 10`) and a
240-keyframe first window (`--first-window 240`), against the default chain from the same VIO and first matching
(run 48217744594; sequence_5_12's scoring failed on the data server's 429s):

| Recording | Default | Changed | Change |
|---|---:|---:|---:|
| R_11_5cp | 84.92 | 86.09 | +1.17 |
| R_12_10cp | 78.78 | 79.57 | +0.79 |
| R_13_15cp | 76.90 | 76.94 | +0.04 |
| sequence_1_19 | 92.58 | 92.55 | −0.03 |
| sequence_1_20 | 88.37 | 88.25 | −0.12 |
| sequence_2_11 | 86.96 | 87.17 | +0.21 |
| sequence_2_12 | 47.23 | 51.34 | +4.11 |
| sequence_3_17 | 82.50 | 81.78 | −0.72 |
| sequence_3_18 | 60.81 | 61.32 | +0.51 |
| sequence_4_10 | 68.18 | 70.11 | +1.93 |
| sequence_4_11 | 76.05 | 73.39 | −2.66 |
| sequence_5_11 | 72.79 | 72.74 | −0.05 |
| **Mean of the twelve** | | | **+0.43** (7 gain) |

Without sequence_2_12, whose start moves it by several points either way, the mean is +0.10, and the two
low-light recordings split by +1.93 and −2.66. Not kept.

### 250 iterations instead of 60 (the paper's iteration cap)

The ba3 solve rerun locally from ba2 with `--iterations 250`: sequence_1_20 (thermal terms on) runs all 250 and
ends at 152,845 against 152,907 after 60 (SLAM Dunk's start reaches 150,434 under the same cost), scoring 87.86
against 87.52; its scale per 120 s window against SLAM Dunk stays +1.32, +0.82, +0.38 … −0.37 %. R_12_10cp stops
on the relative tolerance after 178 iterations at 154,201 against 154,288, scoring 76.52 against 78.41. More
iterations do not reach the lower minimum SLAM Dunk's start shows: it lies beyond the start's basin, not at the
end of a slow descent. Not kept.

### sequence_2_12 and sequence_4_11: SLAM Dunk's terms pay there, visloc-rs's do not, from either start

SLAM Dunk run as published on two more recordings (run 48494911750), against visloc-rs's default chain:

| Recording | visloc-rs default | SLAM Dunk baseline | SLAM Dunk full |
|---|---:|---:|---:|
| sequence_2_12 | 47.23–54.38 | 43.22 | **73.39** |
| sequence_4_11 | 76.05 | 60.92 | **93.27** |

As on sequence_3_17, SLAM Dunk's baseline is below visloc-rs's and its full model 30 points above it. Against
SLAM Dunk's full trajectory per 200 s window, visloc-rs's heading turns by 1.9° over sequence_2_12's 28 minutes
and 0.8° over sequence_4_11's 19; neither recording revisits a place more
than 300 s later.

Whether visloc-rs's implementation of the paper's terms would do the same from a whole-recording start: the pass
started from SLAM Dunk's baseline (`--ba-experiment-pass-init`, 2.2 m and 1.8 m rms from the online windows),
with the default terms (run 48624303485) and with all of the paper's terms visloc-rs has (fisheye model, cam1 per
5 s against cam0 with the paper's priors, gyroscope and accelerometer matrices, clock offsets; run 48624432389):

| Recording | Default chain | From SLAM Dunk's baseline | The same with the paper's terms | SLAM Dunk full |
|---|---:|---:|---:|---:|
| sequence_2_12 | 54.38 | 43.66 | 46.03 | 73.39 |
| sequence_4_11 | 76.05 | 76.13 | 70.19 | 93.27 |

From SLAM Dunk's own start the paper's terms in visloc-rs's pass still do not reach SLAM Dunk's full result
(+2.4 and −5.9 against the same start without them). The start is not what keeps the terms from paying: their
gain in SLAM Dunk comes from something in its objective or its data that visloc-rs's pass does not have. Candidates are the parts of SLAM Dunk's objective the paper
describes and visloc-rs reproduces only in part (whitening floors, per-chunk biases, the robust passes) and its
fisheye front end.

Term by term on sequence_4_11 (the pass's work kept, run 48867651610; the solves rerun locally with the same
inputs, the rematch matches rebuilt locally to the same 2,967,612). Scores per stage of the two chains:

| Stage | From SLAM Dunk's baseline, the paper's terms | From the online windows, default terms |
|---|---:|---:|
| Start | 60.92 | 71.07 |
| ba1 | 69.85 | 75.19 |
| ba2 (revisits) | 70.03 | 75.71 |
| ba3 (rematch) | 70.19 | 76.05 |

The last solve rerun from the pass's ba2 with each term left out, with the fisheye model alone and with nothing
gives 70.19–70.34 every time: the drop is not made there. The first solve rerun from SLAM Dunk's start:

| ba1 from SLAM Dunk's baseline | Score | Final cost |
|---|---:|---:|
| Every term (the run's ba1: 69.85) | 71.99 | 60,534 |
| Without cam1 per 5 s | 71.10 | 60,815 |
| Without the gyroscope's matrix | 70.48 | 65,261 |
| Without the accelerometer's matrix | 72.95 | 61,628 |
| Without the clock offsets | 72.23 | 60,615 |
| The fisheye model alone | 67.30 | 62,015 |
| None of them (pinhole, default) | 72.57 | 54,389 |

The same solve reproduces 2 points apart locally and on Actions (71.99 against 69.85), and no term moves the
result by more than that except the fisheye model alone (−5.3 against none, which the other terms take back).
No single term makes the paper's terms lose from SLAM Dunk's start. What does is the start: the same objective
ends 6 points lower from SLAM Dunk's baseline (60.9) than from the online windows (71.1), and no start reaches
SLAM Dunk's full 93.3. visloc-rs's objective does not pull a trajectory far from where it starts.

From SLAM Dunk's full trajectory instead (run 48918616177, `SD_INIT_CONFIG: "full"`, the default terms): if
visloc-rs's objective agreed with that solution, the pass would keep it.

| Recording | SLAM Dunk full (the start) | visloc-rs's pass from it | visloc-rs's default chain |
|---|---:|---:|---:|
| sequence_2_12 | 73.39 | 62.48 | 54.39 |
| sequence_4_11 | 93.27 | 78.91 | 76.05 |

It does not: the pass takes 11 and 14 points off SLAM Dunk's result and ends near its own. From the worse start
(SLAM Dunk's baseline) it climbs only partway, from the better one it falls back: visloc-rs's objective has its
minimum elsewhere than SLAM Dunk's solution, and is flat enough that the start still shows. What remains to find
is which of its residuals (the reprojections, their weights, the IMU's terms, the priors) prefers its own
trajectory over SLAM Dunk's.

#### Where the pass leaves SLAM Dunk's solution, and why it does not reach it

The reruns above used the daytime pass's settings; sequence_4_11 is a low-light recording, whose pass solves 30
iterations to a relative tolerance of 1e-5 and estimates the gyroscope's matrix (`--est-gyro-m`). With those
settings, locally on the kept work of run 48867651610 (`--fix-poses` / `--fix-positions`: the trajectory held, the
rest solved):

| sequence_4_11, the trajectory held | Total cost | Reprojection | IMU | Median px |
|---|---:|---:|---:|---:|
| visloc-rs's ba3 (76.05), poses held | 65,038 | 62,788 | 2,229 | 0.428 |
| SLAM Dunk full (93.27), poses held | 83,185 | 69,150 | 13,981 | 0.451 |
| visloc-rs's ba3, positions held | 64,981 | 62,756 | 2,203 | 0.428 |
| SLAM Dunk full, positions held | 68,349 | 66,384 | 1,920 | 0.440 |

SLAM Dunk's rotations differ from visloc-rs's by 0.06° per keyframe (0.26° over 10 s), which visloc-rs's gyroscope
term rejects; with the rotations solved its positions cost less IMU than visloc-rs's (position residual 0.065
against 0.264 per factor, velocity 0.36 against 1.12) and 6 % more reprojection. Solved freely with the rematch
matches and the revisits, though, SLAM Dunk's trajectory stays where it is and ends below visloc-rs's cost:

| sequence_4_11, ba3 (rematch, revisits) from | Score | Final cost |
|---|---:|---:|
| visloc-rs's ba2 (the chain) | 76.05 | 64,460 |
| SLAM Dunk full | 92.66 | 62,880 |
| SLAM Dunk full, IMU noise × 0.3 / × 0.1 | 92.78 / 92.95 | 65,057 / 68,907 |
| visloc-rs's ba2, IMU noise × 0.3 / × 0.1 | 75.56 / 75.86 | 66,505 / 68,842 |
| visloc-rs's ba2, outlier gates 10 px / 30 px | 76.08 / 76.08 | 79,091 |

From SLAM Dunk's full trajectory the chain's own stages give ba1 79.01, loop-correct 78.74, ba2 78.82: the first
solve, which has no revisit matches, is where it is lost. With the revisits it is kept (ba1's matches with the
revisits 91.82; the rematch without them 78.65). The 63 revisits are all 34–48 s apart, where visloc-rs's and SLAM
Dunk's trajectories agree within 0.1–0.5 m.

Between the two solutions (keyframe-wise blends of visloc-rs's ba3 and SLAM Dunk's full, solved freely):

| Share of SLAM Dunk's trajectory | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---:|---:|---:|---:|---:|
| Start's score | 76.05 | 80.82 | 86.46 | 91.61 | 93.27 |
| Solved: score | 76.05 | 80.63 | 86.42 | 91.32 | 92.66 |
| Solved: cost | 64,460 | 64,164 | 63,932 | 63,392 | 62,880 |

No barrier: the solved cost falls steadily toward SLAM Dunk's solution, and every start stays where it is. The
objective points the right way; the solver does not follow a slope that shallow (17 points for 2.5 % of the
cost). From the chain's ba2 with a relative tolerance of 1e-8 and 100 iterations it creeps: 76.20 at a cost of
64,202, the damping staying at 1e-5–1e-4 instead of falling. The gap to SLAM Dunk on this recording is a
convergence problem along the slow, low-frequency directions of the trajectory, not the objective's minimum.

Undamped low-frequency modes along that slope (`--modes`, now combined with `--est-gyro-m`; sequence_4_11's ba3
from the chain's ba2): the whole recording's heading and scale 64.25 (cost 64,508), four pieces of each 63.76
(64,485), eight 61.86 (64,517), against 76.05 (64,460). The modes move the trajectory by 12–14 points at no
change of cost: the objective is flat along many slow directions, and the one toward SLAM Dunk's solution is not a
generic heading or scale deformation. Per 120 s window SLAM Dunk's trajectory differs from visloc-rs's by −0.9 to
+1.8 % in scale and up to 1.1° in heading. Not kept (the option combination stays).

How much the data ties distant times together, on sequence_4_11's pass (ba1's active observations): a landmark is
seen in 2 keyframes (median, 2.76 mean; keyframes 0.5 s apart), 13.9 % of them over 5 s or more, 1.7 % over 20 s,
none over 60 s; a keyframe sees 109 landmarks (median). The matching already pairs keyframes up to 256 apart
(128 s): the tracks are short because few matches hold, not because few pairs are tried. Looser matching for the
rematch (ratio 0.85 instead of 0.78, the band to 20 and 30 px) adds 11–16 % matches and merges some tracks
(121,435 and 112,784 landmarks against 131,588) but not the score: ba3 from the chain's ba2 75.89 and 75.85
against 76.05. The wider view of the raw fisheye was tried once
([The raw fisheye images](lamaria_batch_ba.md#the-raw-fisheye-images)): +10.2 on sequence_4_11 against the same
pixels on the fisheye path, but that path loses 4.2 on the mean of nine on its own, for a reason not found.

#### The raw fisheye images, keypoints mapped instead of images resampled

`scripts/lamaria_raw_fisheye_features.py`: SIFT on the raw fisheye SLAM images of the same keyframes (a sparse
copy of the `.vrs` with only those records: 0.26 GB for sequence_4_11's 2,255 keyframes, 4,510 images), each
keypoint unprojected with the device's factory model (Fisheye624, projectaria_tools) and projected with the pinhole
K, so that every later step reads it as a pinhole keypoint; its sigma is scaled by the mapping's local
magnification (`sigma_mult`, median 1.47). Keypoints more than 80° off the axis are dropped (1.3 %). No image is
resampled, unlike the earlier fisheye path ([The raw fisheye images](lamaria_batch_ba.md#the-raw-fisheye-images)).
The low-light pass of sequence_4_11, locally from the chain's online windows (CLAHE and denoising as for the
pinhole images; 755 keypoints an image, 22.7 % of them outside the pinhole image):

| sequence_4_11 | Matches | Revisit pairs | ba1 | ba2 | ba3 |
|---|---:|---:|---:|---:|---:|
| The chain (pinhole images, run 48867651610) | 2,713,438 | 63 | 75.19 | 75.71 | 76.05 |
| Raw fisheye keypoints inside the pinhole image only | 2,528,460 | 78 | 77.69 | 77.90 | **77.90** |
| Raw fisheye keypoints, the whole view | 3,194,244 | 84 | 78.45 | 79.08 | **78.80** |

The path costs nothing here (+1.85 with the pinhole image's view), the wider view adds +0.90. Wired into the
chain as `--ba-experiment-raw-fisheye` (the pass's keypoints only; by day RootSIFT with the pass's options) for the
thirteen training recordings.

On the thirteen (training-eval run 48949039359; each recording's chain against its default chain in the same job):

| Recording | Track | Raw fisheye keypoints | Default | Δ |
|---|---:|---:|---:|---:|
| R_11_5cp | 1 | 83.25 | 84.92 | −1.67 |
| R_12_10cp | 1 | 69.48 | 76.34 | −6.86 |
| R_13_15cp | 1 | 84.74 | 76.66 | +8.08 |
| sequence_1_19 | 1 | 92.65 | 92.47 | +0.17 |
| sequence_1_20 | 1 | 83.42 | 87.52 | −4.09 |
| sequence_2_11 | 2 | 86.86 | 85.74 | +1.12 |
| sequence_2_12 | 2 | 47.76 | 54.39 | −6.63 |
| sequence_3_17 | 3 | 70.04 | 83.53 | −13.49 |
| sequence_3_18 | 3 | 62.28 | 62.61 | −0.33 |
| sequence_4_10 | 4 (daylit options) | 73.08 | 68.18 | **+4.90** |
| sequence_4_11 | 4 (low light) | 79.89 | 76.06 | **+3.84** |
| sequence_5_11 | 5 | 68.92 | 74.02 | −5.10 |
| sequence_5_12 | 5 | 6.90 | 7.01 | −0.11 |

Mean −1.55 on the thirteen; the Low light track's two gain (+4.37), the other eleven lose 2.63 on average. By day
the raw keypoints match more, not less (sequence_3_17: 10.28 M matches against 8.58 M, 132 verified revisit
keyframe pairs against 80), so the loss is not a lack of data. Their sigma is 1.55 px at the median against
1.12 px for the pinhole keypoints, which halves the images' weight against the IMU; dividing `sigma_mult` by its
median (`--sigma-norm`) makes it worse where it was measured (run 48994031302, stopped after four: R_11_5cp −4.43,
R_12_10cp −10.90, R_13_15cp +6.37, sequence_1_19 −0.42, against −1.67, −6.86, +8.08, +0.17), so by day the
mapped keypoints seem to carry an error of their own that more weight only spreads (the factory model against the
calibration the pinhole images were made with, a guess not checked). Kept for the Low light track only
(`--ba-raw-fisheye-tracks`, default 4), with the default and the low-light options as before, the test's
recordings' `.vrs` being on the same server (`raw_data/test/`).
With the default so (training-eval run 49019032953, the two recordings only): sequence_4_10 73.08 (the same as in
run 48949039359), sequence_4_11 78.79 (79.89 there; 76.06 for the chain before).

The guess checked, and the day's loss is not that. The device's factory calibration in the `.vrs` is the one in
`aria_calibrations/` (sequence_4_11, identical), and SIFT on the same frame raw and mapped lands where SIFT on the
pinhole image does (about 0.15 px at the centre, 0.2–0.5 px mid-field, about 1.6 px past radius 300 with few
points). What the pinhole model does not hold is a focal change: a fisheye focal error e moves a mapped keypoint
by about 2θ/sin 2θ · e against the r·e a pinhole focal scale models (2.4× at 60°, 5× at 75°: about 15 px at 75°
for 0.4 %), and the raw keypoints reach 80°. So the raw keypoints solved on the fisheye radial model
(`--ba-fisheye-model`, the sigma left in fisheye pixels: median 1.12 px as the pinhole keypoints'); on
sequence_4_11's last solve alone, 78.89 against 78.80.
On the thirteen (training-eval run 49161670896, the five that the data server's rate limit stopped there rerun in
49259367747; against the default chain in the same job, which for the Low light track is the raw keypoints
without the fisheye model):

| Recording | Raw keypoints + fisheye model | Default | Δ | Δ raw keypoints alone (above) |
|---|---:|---:|---:|---:|
| R_11_5cp | 82.03 | 84.95 | −2.93 | −1.67 |
| R_12_10cp | 71.64 | 76.96 | −5.32 | −6.86 |
| R_13_15cp | 85.01 | 76.66 | +8.36 | +8.08 |
| sequence_1_19 | 92.39 | 92.47 | −0.08 | +0.17 |
| sequence_1_20 | 91.88 | 87.52 | +4.37 | −4.09 |
| sequence_2_11 | 75.08 | 85.79 | −10.71 | +1.12 |
| sequence_2_12 | 48.91 | 54.38 | −5.46 | −6.63 |
| sequence_3_17 | 79.28 | 83.53 | −4.25 | −13.49 |
| sequence_3_18 | 63.22 | 64.92 | −1.70 | −0.33 |
| sequence_4_10 | 70.57 | 73.08 | −2.51 | (the default) |
| sequence_4_11 | 77.17 | 78.79 | −1.62 | (the default) |
| sequence_5_11 | 66.25 | 74.11 | −7.86 | −5.10 |
| sequence_5_12 | 6.26 | 6.25 | +0.01 | −0.11 |

By day −2.32 on average over the eleven (−2.63 without the fisheye model), two gaining; single recordings move by
up to 12 either way, so the change is the recordings' spread, not a fix; on the Low light track the fisheye model
costs 2.07. Not taken: the raw keypoints stay on the Low light track, on the pinhole model. The day's loss stays
unexplained (not the calibration, not the weight, not the focal model). The data server answered 429 for hours
while three jobs fetched; `lamaria_vrs_fetch.http_get` now asks again for about an hour.

## sequence_2_12: what the gap to SLAM Dunk is made of

The default chain (training-eval run 49161670896's baseline, 54.38) against SLAM Dunk's full run (73.39) on
sequence_2_12, the largest gap on the training recordings. Horizontal error per control point after the
evaluator's alignment: SLAM Dunk 0.09–1.51 m, visloc-rs 0.28–3.57 m, growing from the walk's first third on.
The two trajectories after one similarity (28 min, 2.1 km, 61 m of height): 1.40 m rms horizontally, 0.12 m
vertically. Per 120 s window:

| From (s) | Local scale | Heading of the positions (°) | Heading of the rotations (°) | After the global fit (m) | After a local fit (m) |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.0091 | +0.77 | +0.35 | 1.38 | 0.38 |
| 240 | 0.9937 | −0.30 | −0.51 | 0.95 | 0.06 |
| 360 | 1.0174 | −0.07 | −0.33 | 1.17 | 0.12 |
| 600 | 1.0145 | +0.52 | +0.26 | 0.99 | 0.12 |
| 840 | 1.0149 | −0.32 | −1.10 | 1.19 | 0.34 |
| 960 | 0.9891 | −1.02 | −1.40 | 1.66 | 0.05 |
| 1440 | 0.9895 | −0.79 | −1.10 | 1.02 | 0.04 |
| 1560 | 0.9967 | −1.06 | −1.24 | 2.58 | 0.07 |

Within two minutes the two agree to 0.04–0.38 m; what separates them is a local scale that wanders by ±1.5 %
from window to window and a heading that bends by about 2° over the walk, the same kind of drift as on
R_12_10cp. The scale shows no direction of its own (fitted against the direction of travel per 60 s: 0.8 %
anisotropy, the spread 1.5 % either way), and the height agrees (0.12 m rms, the vertical scale within 0.3 %).
The chain's first second jumps 1.9 m where SLAM Dunk moves 0.5 m, but scoring without the first 1, 3 or 5 s
changes nothing (54.38). Which part of the objective holds a local scale is the accelerometer's; the paper fuses
both IMUs' accelerometers, and visloc-rs's fusion (`--ba-fuse-accelerometers`, lever arm compensated, the right
gyroscope kept) had not been scored on the thirteen: training-eval run 49385401376.

### Both accelerometers fused (run 49385401376)

`--ba-fuse-accelerometers` against the default chain, each recording on its own, CP score:

| recording | fused | default | Δ |
|---|---:|---:|---:|
| R_11_5cp | 84.60 | 84.95 | −0.35 |
| R_12_10cp | 73.91 | 76.96 | −3.05 |
| R_13_15cp | 76.71 | 77.02 | −0.31 |
| sequence_1_19 | 91.68 | 92.58 | −0.90 |
| sequence_1_20 | 82.87 | 87.52 | −4.64 |
| sequence_2_11 | 85.94 | 85.79 | +0.15 |
| sequence_2_12 | 46.73 | 54.39 | −7.66 |
| sequence_3_17 | 83.19 | 83.44 | −0.25 |
| sequence_3_18 | 64.04 | 62.61 | +1.44 |
| sequence_4_10 | 72.66 | 73.08 | −0.42 |
| sequence_4_11 | 74.74 | 78.80 | −4.06 |
| sequence_5_11 | 73.99 | 73.39 | +0.59 |
| sequence_5_12 | 6.48 | 6.47 | +0.01 |

Mean −1.50 over the thirteen (day −1.36, track 4 −2.24); four gain, three of them by under 0.6. The recording it
was meant for, sequence_2_12, loses the most. Not taken: the scale wander is not the single accelerometer's.

### Heading or scale: which one costs the control points (sequence_2_12, sequence_3_18)

Both recordings have a pseudo-GT (`ground_truth/pseudo_dense`). Against it, per 120 s window after one Sim(3),
the default chain (run 49385401376's baseline) keeps the local shape within 0.10–0.21 m and wanders in scale
by about ±1.3 % and in heading by about ±2°, as against SLAM Dunk. Taking one of the two out of the estimate
(diagnosis only: the per-window scale or yaw seen against the pseudo-GT, interpolated and applied to the
increments) and scoring the result:

| Recording | Default chain | Heading drift removed | Scale wander removed | Both removed |
|---|---:|---:|---:|---:|
| sequence_3_18 | 62.61 (1.40 m rms) | **77.98** (0.55 m) | 62.90 (1.27 m) | 84.52 (0.41 m) |
| sequence_2_12 | 54.39 (1.63 m) | **63.32** | 54.08 | 74.22 |

The heading is what costs the points; the scale only pays once the heading is right. The heading error per
60 s window grows linearly in time (sequence_2_12 −0.10°/min, sequence_3_18 +0.095°/min, opposite signs), not
with the angle turned (slopes 0.001–0.013 %): a world-vertical rate of about 0.03 mrad/s, not a gyroscope
scale. The same check on SLAM Dunk's sequence_2_12 runs (run 48494911750): its baseline drifts −0.082°/min
(2.18 m rms), as visloc-rs does, and its full config −0.034°/min (0.71 m rms). What the full config adds over
its baseline is the camera path and the gyroscope matrix G ([config by config](#slam-dunk-itself-config-by-config)).
SLAM Dunk's full config on sequence_3_18 (run 49523301629; its apt lock had to be built unpinned, the pinned
versions being gone from the Ubuntu archive) scores **88.77** against the default chain's 62.61. Against the
pseudo-GT, per 120 s window:

| sequence_3_18 | rms h after one Sim(3) | heading per window | scale per window | heading trend |
|---|---:|---|---|---:|
| visloc-rs, default chain | 1.40 m | −1.97° … +0.88° | 0.991 … 1.013 | +0.095°/min |
| SLAM Dunk full | 0.35 m | −0.40° … +0.28° | 0.997 … 1.007 | 0.000°/min |

SLAM Dunk's full config has no heading trend on sequence_3_18, and the scale wander is half of visloc-rs's.

### SLAM Dunk's terms one at a time against the pseudo-GT (run 49633319987)

SLAM Dunk's configs on both recordings, each scored locally against the control points and checked against
the pseudo-GT (rms after one Sim(3); heading trend = slope in time of the per-60 s yaw error). `full` on
sequence_2_12 is run 48494911750's, on sequence_3_18 run 49523301629's.

| Config | 2_12 heading trend | 2_12 rms h | 2_12 CP | 3_18 heading trend | 3_18 rms h | 3_18 CP |
|---|---:|---:|---:|---:|---:|---:|
| baseline | −0.082°/min | 2.18 m | 43.22 | +0.005°/min | 1.21 m | 63.11 |
| gyro_only | −0.050 | 1.78 m | 52.36 | −0.018 | 1.13 m | 65.11 |
| camera_only | −0.052 | 1.11 m | 58.64 | +0.018 | 0.38 m | 85.25 |
| full | −0.034 | 0.71 m | 73.39 | −0.000 | 0.35 m | 88.77 |
| full without the clock | −0.029 | 0.83 m | 68.53 | +0.032 | 0.47 m | 83.55 |
| full without the accelerometer model | −0.015 | 0.77 m | 70.64 | +0.011 | 0.37 m | 86.06 |
| full without the thermal term | −0.033 | 0.71 m | 73.45 | −0.007 | 0.45 m | 85.07 |
| visloc-rs default chain | −0.10 | 1.63 m | 54.39 | +0.095 | 1.40 m | 62.61 |

- sequence_2_12: SLAM Dunk's baseline drifts in heading as visloc-rs does. The gyroscope matrix and the camera
  path each take away about 40 % of the trend, both together about 60 %; the clock and the thermal term do
  nothing for the heading, and dropping the accelerometer model lowers the trend further but costs 3 points.
- sequence_3_18: SLAM Dunk's baseline has **no** heading trend, and still scores only 63.11, like visloc-rs.
  Its loss is a different one: the first 240 s run 5.0 %, 3.8 % and 1.3 % long in scale (per 120 s window),
  and the camera path alone takes that out (1.002, 1.001, 1.000) and gives 85.25. visloc-rs's default chain
  has the scale right at the start (1.013, 0.996) but the heading off by −1.97° at the start, +0.88° at the
  end.

So the heading trend visloc-rs shows on sequence_3_18 is not a term SLAM Dunk adds: SLAM Dunk's plain
baseline (no G, no camera path, no clock, no thermal term) does not have it. It comes from something in
visloc-rs's own chain that SLAM Dunk's baseline does differently. On sequence_2_12 the trend is shared, and
it is the gyroscope matrix together with the camera path that halves it.

### visloc-rs's pass from SLAM Dunk's baseline: the heading comes from the start (runs 49662252299, 49682797490)

The default chain's pass started from SLAM Dunk's baseline trajectory (`--ba-experiment-pass-init sdinit`,
`SD_INIT_RUN` 49633319987, config `baseline`: no G, no camera path, no clock, no thermal term; diagnosis on the
training recordings only). `init-from` read sequence_3_18's nanosecond timestamps as seconds, since the
recording starts at 83 s; fixed (the threshold is now 1e7). Heading trend against the pseudo-GT as above:

| sequence_3_18 | heading trend | rms h | CP |
|---|---:|---:|---:|
| VIO | +1.069°/min | 14.21 m | |
| online windows (the default start) | +0.149 | 1.93 m | |
| → visloc-rs's pass (default chain) | +0.095 | 1.40 m | 62.61 |
| SLAM Dunk baseline (the other start) | +0.005 | 1.21 m | 63.11 |
| → visloc-rs's pass | +0.022 | **0.50 m** | **81.79** |
| SLAM Dunk full, for reference | −0.000 | 0.35 m | 88.77 |

| sequence_2_12 | heading trend | rms h | CP |
|---|---:|---:|---:|
| online windows | −0.084°/min | 1.51 m | |
| → visloc-rs's pass (default chain) | −0.102 | 1.63 m | 54.39 |
| SLAM Dunk baseline | −0.082 | 2.18 m | 43.22 |
| → visloc-rs's pass | −0.121 | 2.38 m | 43.69 |

The pass hardly moves the heading trend it is given: it keeps about what the start has (+0.149 → +0.095,
+0.005 → +0.022, −0.084 → −0.102, −0.082 → −0.121), and on sequence_2_12 adds about −0.02°/min from either
start. What it does fix is the rest: from SLAM Dunk's baseline on sequence_3_18 it takes out the 5 % / 3.8 %
scale of the first 240 s (as SLAM Dunk's camera path does) and reaches 81.79, 19 points above the default chain
and 7 below SLAM Dunk's full config. On sequence_3_18, then, the default chain loses its points to the heading
its online windows hand the pass (+0.149°/min, from a VIO at +1.07°/min); the pass's cost does not constrain
that direction (as on R_12_10cp above). The place to fix it is the start, not the pass's terms.

### The online windows with the temperature terms (run 49796016868; not kept)

The pass by day estimates the gyroscope bias's and scale's change per degree of the SLAM cameras' temperature;
the online windows did not. The experiment gave them the same terms
(`--ba-experiment-online-args=--imu-temp,{temperature},--est-gyro-bias-temp,--est-gyro-scale-temp`, `{temperature}`
standing for the recording's temperature CSV), on the nine day recordings:

| Recording | Default | Online with temperature | Δ |
|---|---:|---:|---:|
| R_11_5cp | 84.92 | 84.58 | −0.34 |
| R_12_10cp | 77.45 | 77.80 | +0.35 |
| R_13_15cp | 76.81 | 77.38 | +0.57 |
| sequence_1_19 | 92.58 | 85.12 | −7.46 |
| sequence_1_20 | 87.52 | 90.68 | +3.16 |
| sequence_2_11 | 85.74 | 86.96 | +1.23 |
| sequence_2_12 | 54.39 | 53.14 | −1.25 |
| sequence_3_17 | 83.53 | 81.57 | −1.96 |
| sequence_3_18 | 62.61 | 57.03 | −5.58 |

Mean −1.25; not kept. Heading trend against the pseudo-GT: sequence_2_12's online windows go from −0.084 to
−0.048°/min and the final result from −0.102 to −0.055°/min, with no gain in rms (1.67 m against 1.63 m) or
score; sequence_3_18's online windows get worse, +0.149 → +0.181°/min (final +0.095 → +0.122). The heading the
online windows hand the pass on sequence_3_18 is not the gyroscope's thermal drift left unmodelled.

### Where sequence_3_18's heading comes from: the online windows' own solves (local reruns)

The online windows rerun locally on run 49682797490's work directory (`online --save-windows`, a diagnostic that
keeps each window's span as that window solved it; the rerun matches the run's online result to 0.35 mm). Yaw
error per 60 s piece against the pseudo-GT, after one rotation of the whole trajectory (`yawseries.py`):

| sequence_3_18 | yaw error std | range | trend |
|---|---:|---|---:|
| VIO | 8.71° | −16.5° … +9.8° | +1.069°/min |
| online windows (default) | 1.32° | −2.6° … +2.0° | +0.149 |
| online windows from the VIO with its yaw error taken out (diagnosis) | 0.96° | −1.8° … +1.7° | +0.103 |
| online windows, gyroscope bias walk × 0.1 | 1.21° | +1.9° … −1.9° | −0.109 |
| online windows, gyroscope bias walk × 10 | 1.43° | −2.9° … +2.0° | +0.162 |
| online windows, gyroscope bias walk × 100 | 1.53° | −3.0° … +2.2° | +0.172 |
| online windows, biases constant per 5 s chunk (SLAM Dunk's model, `--bias-chunk-seconds 5`) | 1.07° | −1.7° … +2.0° | +0.110 |
| online windows, gyroscope matrix (`--est-gyro-m`) | 1.68° | −3.3° … +2.4° | +0.197 |
| default chain (after the pass) | 0.92° | −2.0° … +1.6° | +0.095 |
| visloc-rs's pass from SLAM Dunk's baseline | 0.40° | −0.6° … +1.2° | +0.022 |
| SLAM Dunk baseline | 0.36° | −0.6° … +0.8° | +0.005 |

- The heading is not put in where the windows join: each window as solved already has it (in-window trend
  +0.192°/min on average, the final result over the same spans +0.181°/min).
- Started from a VIO whose heading is right, the windows make the same shape again (same bumps at 810 s and
  1,470 s): the windows' own data and IMU model produce it, not the VIO they start from.
- The gyroscope bias walk moves it (×0.1 reverses the trend, ×10 and ×100 make it slightly worse) but no
  setting removes it.
- sequence_3_18 is an open path: no two pseudo-GT positions within 5 m are more than 60 s apart, and all 180
  revisit pairs are 34–58 s apart. Nothing visual ties the heading over more than a minute; the pass's cost is
  flat along it (it keeps SLAM Dunk's heading as it keeps the windows'), and the heading the pass ends with is
  the one the online windows' IMU model gives it.

### The online windows with 5 s bias chunks on the training set (run 49943738121; not kept)

`--ba-experiment-online-args=--bias-chunk-seconds,5` (the online windows' biases constant per 5 s chunk; the
pass unchanged). Cancelled after seven recordings, already clearly worse:

| recording | baseline | 5 s chunks | Δ |
|---|---:|---:|---:|
| R_11_5cp | 84.95 | 85.13 | +0.17 |
| R_12_10cp | 76.96 | 75.18 | −1.78 |
| R_13_15cp | 77.02 | 76.73 | −0.29 |
| sequence_1_19 | 92.58 | 83.96 | −8.62 |
| sequence_1_20 | 87.52 | 75.89 | −11.63 |
| sequence_2_11 | 85.79 | 86.19 | +0.41 |
| sequence_2_12 | 54.39 | 21.64 | −32.75 |
| mean of the seven | | | −7.78 |

The local 3_18 improvement (yaw std 1.32° → 1.07°) does not carry over. A likely reason (not checked): without the
per-sample bias walk the windows lose the bias's in-window changes, which the day recordings may need.
