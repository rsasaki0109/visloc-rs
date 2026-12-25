# visloc doctor

Visual-inertial SLAM on one's own sensor fails the same way for many reasons:
it drifts off within seconds, or resets over and over. The SLAM cannot say
why. Most of the reasons are in the recording or its calibration, though, and
can be measured without running any SLAM. `visloc doctor` measures them and
says what to change. The findings hold for any SLAM, not only visloc-rs.

```bash
# From a checkout
cargo run --release -p visloc-doctor -- doctor RECORDING [options]

# Or install the `visloc` command
cargo install --git https://github.com/rsasaki0109/visloc-rs visloc-doctor
visloc doctor RECORDING --calib camchain-imucam.yaml --imu imu.yaml
```

`RECORDING` is a directory in the
[EuRoC layout](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets):
`cam0/data.csv`, `cam0/data/*.png` and `imu0/data.csv`, in it or in its
`mav0/`. `cam1` and `imu0` are optional.

| Option | |
| --- | --- |
| `--calib FILE` | Kalibr's `camchain-imucam.yaml`. Default: the recording's `sensor.yaml` files |
| `--imu FILE` | Kalibr's `imu.yaml`, for the noise values |
| `--chunks N` | Pieces of the recording to read images from, spread evenly (default 40, of 1.2 s) |
| `--json` | Findings as JSON, with stable identifiers |

The exit status is 0 without errors, 1 with errors, 2 when the input cannot be
read, so it can guard a recording script. A two- to five-minute stereo
recording takes about 15 seconds on four cores.

## What it checks

| Finding | Meaning |
| --- | --- |
| `timestamps-unit`, `timestamps-order` | Not nanoseconds; going back in time or repeating |
| `clocks-disjoint`, `clocks-overlap` | Camera and IMU on different clocks, or only partly recorded together |
| `camera-gaps`, `camera-rate`, `imu-gaps`, `imu-rate` | Lost images or samples, low rates |
| `stereo-sync` | `cam0` and `cam1` not taken together |
| `accel-unit`, `accel-no-gravity`, `accel-scale` | g or mg instead of m/s²; "linear" acceleration; wrong range |
| `gyro-unit`, `gyro-scale`, `gyro-mirrored` | deg/s; wrong range; an axis with the wrong sign |
| `imu-repeated`, `imu-saturated`, `imu-not-finite` | Held values, a range that is too small, NaN |
| `noise-invalid`, `noise-rate`, `noise-too-low`, `noise-too-high` | Noise values against the recording's quietest second |
| `images-unreadable`, `images-repeated`, `images-exposure`, `images-few-points` | The images themselves |
| `image-size-mismatch`, `intrinsics-invalid`, `focal-length` | Intrinsics for another size, or wrong |
| `extrinsics-inverted`, `extrinsics-axes`, `extrinsics-rotation`, `extrinsics-invalid` | Camera-IMU rotation the wrong way round, for other IMU axes, off, or not a rotation |
| `time-offset` | Image timestamps against the gyroscope |
| `stereo-swapped`, `stereo-inverted`, `stereo-mismatch` | The two cameras against each other |
| `camera-imu-mismatch` | Images and gyroscope that no rotation, offset or focal length reconciles |

A check that the recording cannot settle is printed with `?`, never as passed:
for example, a camera that only turns about one axis does not reveal its
rotation to the IMU.

## How it works

Points are tracked through short pieces of the recording, and every 0.15 s the
camera's rotation is solved from them. Over the same time the gyroscope is
integrated. Both saw the same turn, so

```text
camera turn = s · R · (gyroscope turn(t + d) − bias · dt)
```

A robust fit over a few hundred turns gives the camera-IMU rotation `R`, the
time offset `d`, the scale `s` and the bias. It needs no scale of the scene, no
gravity and no initial guess. Then the result is compared with the
calibration, its inverse and permuted axes; a reflection that fits better
means left-handed gyroscope axes, and refitting with other focal lengths tells
a wrong focal length from a wrong gyroscope scale.

## How well it works

Measured 2026-12-25 on two public rigs: EuRoC (a drone, `radtan` lenses) and
TUM-VI 512x512 (hand-held, fisheye lenses), each with the calibration it ships
with.

**Good recordings raise no alarm.** 0 errors and 0 warnings on EuRoC V1_01_easy
and TUM-VI room1, corridor1 and slides1. The recovered rotations are within
0.2° of the shipped calibrations and the time offsets within 1 ms.

**Broken ones are named.** `examples/fault_injection.rs` breaks a good recording
in 28 ways and looks for the finding that names the fault:

| Recording | Faults named |
| --- | --- |
| EuRoC V1_01_easy | 28 of 28 |
| TUM-VI room1 | 25 of 28 |
| TUM-VI corridor1 | 25 of 28 |

The faults: gyroscope in deg/s, 10% too large, with one axis negated, with two
axes swapped; IMU turned by 90°; accelerometer in g, without gravity; extrinsics
inverted, 5° off; images 8 ms, 30 ms, 400 ms and 1 h off; focal length +20% and
-10%; distortion left out; calibrated at half the size; IMU gaps, 10% loss,
50 Hz, held values, out of order; µs timestamps; noise values 100 times too low;
images lost; cameras swapped; one camera an image late; extrinsics inverted and
images 30 ms late together.

The three misses on TUM-VI are two faults that hardly exist on that rig. Its
camera-IMU rotation is nearly a half turn, so the inverse is nearly the same
rotation (this is two of the 28), and its distortion coefficients are about
0.003, so leaving them out moves points by a fraction of a pixel. Of the faults
that were named, some raised a second finding that follows from the first, such
as `stereo-mismatch` with a wrong focal length.

The thresholds were set while looking at V1_01 and room1, and one rule was
corrected after a run on corridor1. slides1 was only run once at the end.

To repeat this on any good recording:

```bash
cargo run --release -p visloc-doctor --example fault_injection -- \
  RECORDING [--calib camchain.yaml --imu imu.yaml]
```

## What it cannot see

- **The translation between camera and IMU.** Only the rotation is compared.
- **An inverted matrix whose rotation is its own inverse** (a half turn, as on
  the TUM-VI rig). The doctor says so when that is the case.
- **Small errors of the lens distortion**, and which of focal length and
  distortion is wrong when both could be.
- **Accelerometer axes that differ from the gyroscope's.** Only the
  accelerometer's size is checked, not its direction.
- **Rolling shutter.** It is not detected; expect a few milliseconds of time
  offset from it.
- Kalibr's `omni` and `eucm` camera models, and ROS bags: export those to the
  EuRoC layout first.

The faults above were injected one or two at a time into good recordings from
two rigs. Real failures can combine more, and the thresholds have not been
tried on many low-cost sensors yet. If the doctor misses or misjudges a
recording of yours, please
[open an issue](https://github.com/rsasaki0109/visloc-rs/issues) with its
`--json` output.
