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

**Recommended:** use the FPV config everywhere, and add stereo
self-calibration indoors. Over the 16 sequences that gives a mean of
0.49 m, against 0.80 m with the FPV config alone; the baseline diverges once.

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

A run takes 30-60 s on 4 cores (faster than real time). UZH-FPV is
released for research use; the data stays outside the repository.

## Open

- **A yaw estimate that holds outdoors:** for example, choose the stereo
  yaw that makes the stereo and mono-inertial scales agree over the
  first seconds of flight, or estimate the right camera's extrinsic
  online in the VIO.
- **Mono divergence:** mono-inertial is the most accurate on 7 of 16
  sequences, but its four divergences all start in the first
  frames, before or at take-off. A static or
  stereo-assisted initialisation would make it usable.
