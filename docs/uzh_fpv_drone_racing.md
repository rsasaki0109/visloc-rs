# Stereo-inertial VIO on a racing drone (UZH-FPV)

Measured 2026-11-28 on [UZH-FPV](https://fpv.ifi.uzh.ch) (Delmerico et al.,
ICRA 2019): a quadrotor flown by a racing pilot, indoors through a hangar
and outdoors over a field, at up to 9 m/s and 20 rad/s. The 16 sequences
with a public ground truth (Leica laser tracker) were run: 12 indoor, 4
outdoor, 3.1 km in total. Sensors: the Snapdragon Flight's
fisheye stereo pair (640x480, 30 Hz) and IMU (500 Hz). "forward" and "45" are the
camera mounting angles.

## Results

VIO only (`basalt_euroc_vio_demo`). ATE is the RMSE of IMU positions after
an SE(3) fit to the ground truth. All runs cover > 99.5% of the ground
truth. Runs are deterministic.

| Sequence | Length | Baseline | **FPV config** | FPV config + **stereo self-calibration** | Mono-inertial |
|---|---:|---:|---:|---:|---:|
| indoor_forward_3 | 278 m | 0.42 | 0.24 | 0.37 | 0.20 |
| indoor_forward_5 | 53 m | 1.05 | 1.01 | 0.24 | 0.09 |
| indoor_forward_6 | 209 m | 1.01 | 0.63 | 0.38 | 0.20 |
| indoor_forward_7 | 315 m | 0.84 | 0.56 | 0.17 | diverged |
| indoor_forward_9 | 124 m | 1.33 | 1.06 | 0.29 | 0.24 |
| indoor_forward_10 | 130 m | 1.34 | 1.12 | 0.35 | 0.32 |
| indoor_45_2 | 208 m | 0.58 | 0.70 | 0.63 | 0.50 |
| indoor_45_4 | 165 m | 0.61 | 0.57 | 0.50 | 0.43 |
| indoor_45_9 | 128 m | 0.64 | 0.58 | 0.36 | 1.98 |
| indoor_45_12 | 111 m | 1.15 | 0.98 | 0.31 | diverged |
| indoor_45_13 | 161 m | 1.22 | 0.99 | 0.41 | 0.64 |
| indoor_45_14 | 216 m | 1.38 | 1.17 | 0.53 | 3.09 |
| **indoor mean** | | 0.96 | 0.80 | **0.38** | (2 diverged) |
| outdoor_forward_1 | 230 m | 0.69 | **0.70** | 1.09 | 1.05 |
| outdoor_forward_3 | 677 m | 1.11 | **0.85** | 1.21 | 1.08 |
| outdoor_forward_5 | 141 m | 1.84 | **1.29** | 1.10 | diverged |
| outdoor_45_1 | 131 m | diverged | **0.39** | 2.17 | diverged |
| **outdoor mean** | | (1 diverged) | **0.81** | 1.39 | (2 diverged) |

- **Baseline:** Basalt's EuRoC config. The converter's IMU noise was twice
  the final defaults (accel 0.05, gyro 0.005).
- **FPV config:** `configs/basalt/variants/uzhfpv/fpv_config.json` (KLT
  pyramid 3 -> 4 levels). The IMU noise defaults of
  `scripts/uzhfpv_to_euroc.py` are now accel 0.025 and gyro 0.0025. The
  extra pyramid level is what stops the outdoor_45_1 divergence. Lower IMU
  noise gains 0.1 m indoors.
- **Stereo self-calibration:** the same, but with the right camera's
  rotation re-estimated from the sequence's own images
  (`scripts/stereo_rotation_selfcal.py`, below). The ground truth is not
  used.
- **Mono-inertial** (`--mono`, left camera, baseline settings): the most
  accurate on 7 of 16 sequences, but it diverges on 4. It was
  the diagnostic, not the recommendation.

**Recommended:** use the **static start** settings
(`configs/basalt/variants/uzhfpv/fpv_static_start_config.json`: FPV config,
`vio_init_accel_average_s` 0.5, `vio_init_static_bias`) together with
`--static-hold`. Two variants are equally good:
- **Monocular-inertial:** mean **0.35 m**.
- **Stereo, with the IMU-chosen stereo yaw:** mean **0.35 m**, best
  outdoors.

Both have a worst run of 0.65 m and never diverge. The FPV config alone
gives 0.80 m, and the baseline diverges once.

| Setup (16 sequences) | Indoor | Outdoor | Mean ATE | Worst | Diverged |
|---|---:|---:|---:|---:|---:|
| Stereo, baseline | | | - | - | 1 |
| Stereo, FPV config | 0.80 | 0.81 | 0.80 m | 1.29 m | 0 |
| Stereo, FPV config + full self-calibration | 0.38 | 1.39 | 0.63 m | 2.17 m | 0 |
| Stereo, FPV config + IMU-chosen yaw fraction | 0.34 | 0.67 | 0.42 m | 1.43 m | 0 |
| Stereo, static start + `--static-hold` | 0.81 | 0.81 | 0.81 m | 1.34 m | 0 |
| **Stereo, static start + `--static-hold` + IMU-chosen yaw fraction** | 0.34 | **0.40** | **0.35 m** | **0.65 m** | **0** |
| Mono-inertial, baseline | | | - | - | 4 |
| Mono, FPV config + 0.5 s init mean + static bias | | | - | - | 2 |
| Mono, FPV config + `--static-hold` | 0.31 | 0.48 | 0.35 m | 0.66 m | 0 |
| **Mono, static start + `--static-hold`** | **0.30** | 0.49 | **0.35 m** | **0.65 m** | **0** |

## The finding: the stereo calibration's yaw sets the scale

With the published Kalibr calibration, stereo VIO came out too **short**
on 14 of the 15 sequences that did not diverge. The Sim(3) scale was 1.06-1.22 on the indoor
forward and 45 degree flights. The ratio of estimated to true distance was
the same over the whole flight and at every speed (indoor_forward_9: 0.81
from 0 to 9 m/s). So the cause is not motion blur, IMU saturation (the
accelerometer readings reach 21 g, so they do not clip at 16 g), or timing. Three checks
located it:

1. **Mono-inertial gets the scale right:** 0.997 on indoor_forward_9, where
   stereo gives 1.22. The IMU is fine, and the stereo depth is wrong.
2. **Epipolar fit of the stereo images:** with the baseline fixed, the
   best rotation correction is 0.33-0.44 deg of yaw (about the cameras'
   vertical axis) on indoor_forward_5/6/7/9/10. On indoor_forward_3, the
   one flight whose scale was already right (0.97), it is 0.05 deg. A yaw
   error moves every point along its epipolar line, so it shifts the
   disparity by a near-constant amount. The calibration file is shared by
   all indoor forward flights, so the rig must have moved between flights.
3. **Applying the correction** fixes the scale (indoor_forward_9: 1.22 ->
   0.98) and the error (1.33 -> 0.30 m).

This is the same failure as FoMo's published stereo rotation
(`docs/fomo_forest.md`): a fraction of a degree of stereo yaw, and the
metric scale is wrong by 10-40%.

**Outdoors the self-calibration overshoots.** There it estimates about
0.2 deg of yaw, but the scale moves from 4% short to 7% long, and the error
grows (mean 0.81 -> 1.39 m). Applying only the correction about the other
two axes (`--axes xz`) leaves the result unchanged (0.83 m). So the
outdoor yaw estimate is the faulty part. With yaw only weakly observable
from the epipolar constraint (it needs points far from the image centre
both horizontally and vertically) and outdoor depths large, a small bias
in that estimate becomes a large scale error. Indoors, the hangar puts
near structure all around the fisheye, and the estimate holds.

## Monocular-inertial: what made it diverge, and the fix

Mono-inertial had the right scale everywhere (it takes it from the IMU),
but 4 of 16 runs diverged. The ground truth showed why. Every flight starts
with the drone standing on the ground, for 1-2 s or, on indoor_forward_5
and 7, for about 31 s. While nothing moves there is no parallax, and the
monocular VIO cannot see its velocity:

- **Bias at start-up:** the accelerometer reads 9.98 m/s^2 at rest on
  indoor_45_12 (9.79-9.98 across sequences). Basalt starts both biases at
  zero, so the estimate climbs 8 cm in the first second while the drone is
  on the ground, and later fails. New opt-in
  `config.vio_init_static_bias` (with `config.vio_init_accel_average_s`)
  starts the gyro bias at the mean gyro and the accelerometer bias at the
  reading's excess over gravity, over the static averaging span. With it
  (and the FPV config) 2 runs diverge instead of 4: indoor_45_12,
  outdoor_45_1 and outdoor_forward_5 recover, but indoor_forward_5 now
  diverges.
- **Long static starts:** on indoor_forward_5 and 7 the estimate still
  drifts to 20 m/s after 13-22 s at rest. New `basalt_euroc_vio_demo
  --static-hold` wires the existing `visloc_basalt::vio::StaticHold`
  (until the IMU first shows motion, a 0.01 m/s zero-velocity factor per
  frame) into the VIO replay. With it no run diverges, alone or with the
  bias start.

| Sequence | Mono, baseline | + init mean + static bias | + `--static-hold` (both) |
|---|---:|---:|---:|
| indoor_forward_3 | 0.20 | 0.14 | 0.16 |
| indoor_forward_5 | 0.09 | diverged | 0.09 |
| indoor_forward_6 | 0.20 | 0.14 | 0.13 |
| indoor_forward_7 | diverged | diverged | 0.20 |
| indoor_forward_9 | 0.24 | 0.19 | 0.20 |
| indoor_forward_10 | 0.32 | 0.26 | 0.26 |
| indoor_45_2 | 0.50 | 0.62 | 0.64 |
| indoor_45_4 | 0.43 | 0.56 | 0.37 |
| indoor_45_9 | 1.98 | 0.32 | 0.35 |
| indoor_45_12 | diverged | 0.95 | 0.40 |
| indoor_45_13 | 0.64 | 0.37 | 0.37 |
| indoor_45_14 | 3.09 | 0.44 | 0.41 |
| outdoor_forward_1 | 1.05 | 0.35 | 0.40 |
| outdoor_forward_3 | 1.08 | 0.66 | 0.65 |
| outdoor_forward_5 | diverged | 0.47 | 0.50 |
| outdoor_45_1 | diverged | 0.57 | 0.40 |

(The "init mean + static bias" and "static-hold" columns also use the
FPV config and the lower IMU noise.) `vio_init_accel_average_s` 1.0 fails
on every sequence with `ImuInputFull`: a second of 500 Hz IMU before the
first frame overflows the estimator's input queue. 0.5 s works.

## Stereo: choosing the yaw with the IMU

The image-only yaw estimate is right indoors and overshoots outdoors (see
above). `scripts/vio_imu_scale_check.py` measures a VIO trajectory's scale
against its own IMU, with no ground truth. Over 0.5 s windows it fits
`s * dv_trajectory = integral(R (f - b_a) + g)` for the scale `s` and a
constant accelerometer bias. Its scale follows the ground-truth Sim(3)
scale, on the same side of 1, on 31 of 32 runs (e.g. indoor_forward_9: 1.13
vs 1.17 with the published calibration, 0.99 vs 0.98 after
self-calibration). It reads large errors 20-50% smaller.

So the yaw fraction is chosen per sequence:
1. Run stereo with the published calibration (A) and with the full
   self-calibration (B).
2. Measure `s_A` and `s_B` with the IMU check.
3. Apply `--fraction (s_A - 1) / (s_A - s_B)`, clipped to [0, 1], and run
   again.

The chosen fractions were 0.49-1.0 indoors (0 on indoor_forward_3, whose
calibration was right) and 0.09-0.44 outdoors.

| | Indoor mean | Outdoor mean | All |
|---|---:|---:|---:|
| Published calibration | 0.80 | 0.81 | 0.80 |
| Full self-calibration | 0.38 | 1.39 | 0.63 |
| **IMU-chosen fraction** | **0.34** | **0.67** | **0.42** |

Outdoors it gains on three of four (outdoor_forward_1 0.70 -> 0.27,
outdoor_forward_5 1.29 -> 0.35). The exception is outdoor_45_1 (0.39 ->
1.43), where the fraction is only 0.09, a 0.01 deg change.

**Why outdoor_45_1 jumped: the static start, not the yaw.** Sweeping the
fraction on outdoor_45_1 gives ATE 0.39, 0.79, 0.83, 0.82, 1.43, 0.37,
0.44, 0.52 m for fractions 0, 0.01, 0.03, 0.06, 0.09, 0.15, 0.3, 0.6.
That is not a trend: a 0.01 deg change decides between two outcomes. The
bad runs are already off at the first second. With the static-start
settings and `--static-hold`, the same sweep is smooth and monotonic,
0.32, 0.32, 0.33, 0.34, 0.35, 0.37, 0.44, 0.56 m. Redone that way on all 16
sequences (published and fully self-calibrated runs, then the IMU-chosen
fraction), outdoor_45_1 gets fraction 0 and the outdoor mean drops to
0.40 m:

| | Indoor mean | Outdoor mean | All | Worst |
|---|---:|---:|---:|---:|
| Static start, published calibration | 0.81 | 0.81 | 0.81 | 1.34 |
| Static start, full self-calibration | 0.38 | 1.03 | 0.54 | 1.21 |
| **Static start, IMU-chosen fraction** | **0.34** | **0.40** | **0.35** | **0.65** |

## Other things measured (indoor_forward_3, ATE SE(3), baseline 0.42 m)

| Variant | ATE |
|---|---:|
| Pyramid 4 levels | 0.33 |
| Pyramid 4 + KLT check 0.25 (the FoMo forest config) | 0.38 |
| Accel noise 2x / 0.5x | 0.48 / 0.35 |
| Gyro noise 2x / 0.5x | 0.48 / 0.35 |
| Bigger window (`vio_max_states` 5, `vio_max_kfs` 10) | 0.49 |

Across the 16 sequences the FoMo forest config (mean 0.86 m) and pyramid 4 alone (0.95 m) both trail the FPV config (0.80 m).

## Converter notes

`scripts/uzhfpv_to_euroc.py`:
- **Fisheyes:** the equidistant (Kannala-Brandt) fisheyes are resampled to
  the closest Double Sphere model (fit RMS 0.03-0.06 px within 60 deg).
  This port reads Double Sphere only.
- **Image timestamps:** moved onto the IMU clock with Kalibr's
  `timeshift_cam_imu` (about -17 ms).
- **Ground-truth timestamps:** the published ground truth lags the IMU by
  9-17 ms indoors (within 6 ms outdoors), which is 5-10 cm at these speeds.
  The converter finds the lag by matching ground-truth and gyro angular
  rates and removes it.
- **Ground-truth frame:** the ground truth is the IMU's pose. Its angular
  rates agree with the gyro to 0.25 deg in rotation, so no extrinsic is
  applied.

## Reproduce

```bash
B=http://rpg.ifi.uzh.ch/datasets/uzh-fpv-newer-versions/v3
curl -LO $B/indoor_forward_9_snapdragon_with_gt.zip            # ~0.8 GB each
curl -LO http://rpg.ifi.uzh.ch/datasets/uzh-fpv/calib/indoor_forward_calib_snapdragon.zip
unzip -q indoor_forward_9_snapdragon_with_gt.zip -d indoor_forward_9
unzip -q indoor_forward_calib_snapdragon.zip
python3 scripts/uzhfpv_to_euroc.py --sequence indoor_forward_9 \
  --calib indoor_forward_calib_snapdragon --out /data/fpv/indoor_forward_9
python3 scripts/stereo_rotation_selfcal.py --sequence /data/fpv/indoor_forward_9   # indoors only

S=/data/fpv/indoor_forward_9
target/release/examples/basalt_euroc_vio_demo --euroc-dir $S --calibration $S/calibration_selfcal.json \
  --config configs/basalt/variants/uzhfpv/fpv_config.json --out-dir target/fpv_if9 --no-trace --no-marg-data
python3 scripts/fomo_eval.py --sequence $S --estimate target/fpv_if9/trajectory.tum
```

Monocular-inertial with the static hold (the recommended setup) takes the
same converted sequence. Its config (`configs/basalt/variants/uzhfpv/fpv_static_start_config.json`) is the FPV config plus
`"config.vio_init_accel_average_s": 0.5` and `"config.vio_init_static_bias": true`:

```bash
target/release/examples/basalt_euroc_vio_demo --euroc-dir $S --calibration $S/calibration.json \
  --config configs/basalt/variants/uzhfpv/fpv_static_start_config.json --mono --static-hold --out-dir target/fpv_if9_mono --no-trace --no-marg-data
```

Stereo with the IMU-chosen yaw: run A (published) and B (full
self-calibration), measure both scales, and run the fraction:

```bash
C=configs/basalt/variants/uzhfpv/fpv_static_start_config.json
python3 scripts/stereo_rotation_selfcal.py --sequence $S        # writes calibration_selfcal.json
for cal in calibration calibration_selfcal; do
  target/release/examples/basalt_euroc_vio_demo --euroc-dir $S --calibration $S/$cal.json --config $C \
    --static-hold --out-dir target/fpv_$cal --no-trace --no-marg-data
  python3 scripts/vio_imu_scale_check.py --sequence $S --estimate target/fpv_$cal/trajectory.tum
done
# fraction = clip((s_A - 1) / (s_A - s_B), 0, 1)
python3 scripts/stereo_rotation_selfcal.py --sequence $S --fraction 0.92 --out $S/calibration_auto.json
```

A run takes 30-60 s on 4 cores (faster than real time). UZH-FPV is
released for research use; the data stays outside the repository.

## Open

- **Online extrinsic estimation:** estimating the right camera's rotation
  inside the VIO would replace the two extra stereo runs.
- **`vio_init_accel_average_s` with a fast IMU:** spans over about 0.5 s
  overflow the input queue at 500 Hz.
