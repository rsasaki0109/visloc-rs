# visloc doctor

It answers two questions: why SLAM fails on a recording (below), and
[why COLMAP left photos out](#why-colmap-left-photos-out).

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

`RECORDING` is a ROS 2 bag (its directory, or one `.mcap` or `.db3` file; ROS is
not needed) or a directory in the
[EuRoC layout](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets):
`cam0/data.csv`, `cam0/data/*.png` and `imu0/data.csv`, in it or in its
`mav0/`. `cam1` and `imu0` are optional.

| Option | |
| --- | --- |
| `--calib FILE` | Kalibr's `camchain-imucam.yaml`. Default: the bag's `camera_info` topics, or the recording's `sensor.yaml` files |
| `--image-topic T` | An image topic of the bag; twice for stereo, `cam0` first |
| `--imu-topic T` | Its IMU topic; twice for a gyroscope and an accelerometer with topics of their own |
| `--imu FILE` | Kalibr's `imu.yaml`, for the noise values |
| `--chunks N` | Pieces of the recording to read images from, spread evenly (default 40, of 1.2 s) |
| `--json` | Findings as JSON, with stable identifiers |

The exit status is 0 without errors, 1 with errors, 2 when the input cannot be
read, so it can guard a recording script. A two- to five-minute stereo
recording takes about 15 seconds on four cores at 752x480, and one to two
minutes at 960x960.

### ROS 2 bags

MCAP files (uncompressed, lz4, zstd) and sqlite3 files are read directly, and
split bags as one recording. A bag whose recorder was killed is read as far as
it goes. Images may be `Image` (mono, RGB, Bayer, YUV 4:2:2, NV12) or
`CompressedImage` (JPEG, PNG).

Without `--image-topic` and `--imu-topic` the topics are those that the Kalibr
file names, else the only camera or left/right pair and the only IMU. When that
is not clear, the error lists the topics to choose from. RealSense cameras
publish gyroscope and accelerometer apart; both are found, and the
accelerometer is interpolated at the gyroscope's times.

`camera_info` has no camera-IMU transform, so without `--calib` the doctor
prints the rotation that the recording shows instead of checking one.

ROS 1 bags have to be converted first:
`pip install rosbags && rosbags-convert --src FILE --dst DIRECTORY`. Bags in
rosbag2's own file or message compression (`--compression-mode`) have to be
unpacked.

## What it checks

| Finding | Meaning |
| --- | --- |
| `timestamps-unit`, `timestamps-order` | Not nanoseconds; going back in time or repeating |
| `clocks-disjoint`, `clocks-overlap` | Camera and IMU on different clocks, or only partly recorded together |
| `camera-gaps`, `camera-rate`, `imu-gaps`, `imu-rate` | Lost images or samples, low rates |
| `stereo-sync`, `stereo-unpaired` | `cam0` and `cam1` not taken together; images without a partner |
| `stamps-missing`, `bag-truncated` | Messages without a capture time; a bag cut short |
| `accel-unit`, `accel-no-gravity`, `accel-scale` | g or mg instead of m/s²; "linear" acceleration; wrong range |
| `accel-calibration` | Gravity off by 5% to 15%: an uncalibrated accelerometer |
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

**Bags give the same answer.** 40 s of V1_01_easy written as sqlite3 and as
MCAP (uncompressed, lz4, zstd) with the Python packages `rosbags` and `mcap`
give the same findings as the EuRoC directory.

**Bags from the field.** Three public ones, without ground truth for the
faults, so these are the doctor's findings and not a score:

| Bag | Findings |
| --- | --- |
| [RealSense D435i on a G1 humanoid](https://huggingface.co/datasets/UniflexAI/rosbag2_d435i_g1_indoor) (first 4 GB) | 2.5% of the gyroscope samples lost in 170 gaps, 60% of the `cam0` images without a `cam1` image |
| [RealSense on a Go2 quadruped](https://huggingface.co/datasets/UniflexAI/rosbag2_go2_exposure_1k) | images 5.8 ms and 5.5 ms off |
| [FAST-LIVO hku2](https://huggingface.co/datasets/DapengFeng/MCAP) (Livox IMU) | accelerometer in g |

**Real time offsets are measured.** The
[Monado SLAM datasets](https://huggingface.co/datasets/collabora/monado-slam-datasets)
come from VR headsets and hold both the clocks of the sensors and the offsets
that their authors calibrated. Neither the headsets nor these recordings were
used to set the time offset check. "USB arrival" stamps every message when the
computer got it, as a driver without sensor clocks would. In ms, `cam0` / `cam1`:

| Recording | Timestamps | Published | Doctor |
| --- | --- | --- | --- |
| Valve Index, MIO08 | corrected | 0 | -0.1 / +0.4 |
| | sensor clocks | -22.5 | -22.6 / -22.1 |
| | USB arrival | -19.6 | -19.6 / -19.1 |
| Odyssey+, MOO07 | corrected | 0 | -0.2 / -0.1 |
| | sensor clocks | -2.1 | -2.4 / -2.3 |
| | USB arrival | -11.4 | -11.6 / -11.5 |
| Odyssey+, MOO08 | corrected | 0 | +2.4 / +1.3 |
| | sensor clocks | -4.3 | -1.9 / -3.0 |
| | USB arrival | -13.5 | -11.1 / -12.2 |
| Reverb G2, MGO08 | corrected | 0 | -2.2 / not settled |
| | sensor clocks | +0.3 | -2.1 / not settled |
| | USB arrival | -8.9 | -11.2 / -11.0 |
| Reverb G2, MGO07 | corrected | 0 | -2.5 / -2.3 |
| | sensor clocks | +0.2 | -2.3 / -2.1 |
| | USB arrival | -9.0 | -11.5 / -11.2 |

So the offset is good to about 2.5 ms on these headsets, and offsets below 5 ms
are not reported as a problem. Between the versions of one recording the doctor
finds the published difference within 0.3 ms. The cameras of these headsets
look too far apart for the stereo check, which says so.

These recordings also brought out a false alarm: hard head turns made a good
accelerometer read 11% too much, and walking made the Go2's read 6% too little.
Gravity is now taken from the quietest tenth
of a recording.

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
corrected after a run on corridor1. slides1 was only run once at the end. The faults have been run again on V1_01
since the gravity check changed, not on TUM-VI.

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
- Kalibr's `omni` and `eucm` camera models.

The faults above were injected one or two at a time into good recordings from
two rigs. Real failures can combine more, and the thresholds have not been
tried on many low-cost sensors yet. If the doctor misses or misjudges a
recording of yours, please
[open an issue](https://github.com/rsasaki0109/visloc-rs/issues) with its
`--json` output.

## Why COLMAP left photos out

COLMAP, and the 3D Gaussian Splatting tools built on it, may pose only some of
the photos and not say why. `visloc doctor` reads what COLMAP leaves behind and
says it for each photo: in milliseconds, without COLMAP and without the photos.

```bash
visloc doctor my_project/          # or its database.db
```

```text
✗ Of 2 models, the first is not the one to use  [model-choice]
    sparse/1 has 20 photos, sparse/0 has 12 photos
    → Use sparse/1. Many tools take sparse/0 without looking, ...
✗ 6 photos overlap the others too little  [photos-weak-overlap]
    DSC_0236.JPG to DSC_0241.JPG (6): at most 26 features on 3D points of sparse/1, and a pose takes 30
    → ...
```

The project is a directory with `database.db` and `sparse/`, or with them in
`colmap/` (nerfstudio) or `distorted/` (the 3DGS reference code). A database
inside `sparse/` or `sparse/0` is found as well. With only one
of the two, the checks that need the other are left out. `--json` lists the
photos of each finding.

| Finding | Meaning |
| --- | --- |
| `model-choice` | COLMAP built several models and `sparse/0`, which many tools take, is not the largest |
| `models-split` | Several models, `sparse/0` is the largest |
| `photos-not-compared` | Photos without a match in the model, and the matcher skipped pairs: match again before taking new ones |
| `photos-disconnected` | The same, with every pair compared: the scene has a gap, and the names say where |
| `photos-weak-overlap` | They match, but fewer than 30 features lie on the model's 3D points, which is what COLMAP needs for a pose |
| `photos-not-posed` | They match well and were left out all the same |
| `sequence-broken` | At least 50 photos taken one after the other, such as the frames of a video, fell into three or more pieces with fewer than 100 matches across, and most have no pose: names the places instead of judging each photo |
| `focal-length` | The largest model's usual focal length is one that hardly any lens has: under 0.3 or over 10 times the longer side of the photo. Its shape is suspect, even if every photo has a pose |
| `mapper-stopped-early` | The largest model has fewer than 10 photos, although many more match each other |
| `photos-few-features` | Blurred, dark, blank or masked |
| `photos-not-read` | On disk, but not in the database |
| `no-parallax` | The camera only turned, or saw one flat surface. COLMAP may pose all the photos then, at made-up places |
| `camera-per-photo` | Every photo has its own focal length to estimate |
| `features-missing`, `matches-missing`, `matches-unverified`, `model-missing` | A step was not run, or gave nothing |
| `database-unfinished`, `model-other-database` | COLMAP was killed or still runs; model and database of different runs |

Where to take more photos is told by file names, so it assumes that they follow
the order in which the photos were taken.

### How well it finds the reason

#### The scenes it was made with

Measured 2026-12-27 with COLMAP 4.2.1 on four ETH3D scenes (office, relief,
courtyard and electro: 26 to 45 photos, shrunk to 1200 px, every pair matched).

**Good projects raise no alarm.** relief and courtyard, where COLMAP posed every
photo, have no errors and no warnings.

**Two real failures.** COLMAP left out 6 of 26 photos of office and 5 of 45 of
electro. The doctor blames too little overlap: at most 26 and 20 features on
3D points, where a pose takes 30. Counting them with pycolmap gives the same
numbers. What the doctor then suggests, features from larger photos (2400 px),
brought back all 6 in office and 1 of the 5 in electro. In office COLMAP then
wrote a `sparse/0` of 6 photos and a `sparse/1` of all 26, which is what
`model-choice` is for.

**Broken ones are named.** Each scene was broken in 13 ways, and the finding that
names the fault came out in all 52: three photos darkened; three blurred;
photos of another scene mixed in; the first and the largest model swapped; a
third of the photos never compared with the rest; no matches; matches without
the geometric check; no features; a photo added later; no model; another
scene's database; COLMAP still writing; a camera that only turned.

The checks were corrected while looking at these four scenes: the turning
camera was missed at first, because COLMAP posed all of its photos, and the
limit for too few features was lowered.

#### Scenes it had not seen

Then the checks were frozen and run on 12 more ETH3D scenes, 11 phone videos
filmed around objects for 3DGS (Zenodo 10848124) and 5 walks with a phone from
ADVIO, 120 frames of each video.

- **Broken on purpose:** 150 faults in the 12 scenes. 148 got the finding set
  down beforehand. For the other 2 that expectation was wrong, and the finding
  was right.
- **False alarms:** 1 in 26 runs in which COLMAP had posed every photo.
  `no-parallax` warned about a good video with 88% flat pairs. Its limit is
  now 95%; a camera that only turns gives 100%.
- **`sparse/0` was not the largest model** in 6 of the first 28 runs, one
  matcher each. The doctor said so in all 6.
- **Features from larger photos** (2400 px) help when still photos are missing:

  | Scene | Posed at 1200 px | Posed at 2400 px |
  | --- | --- | --- |
  | living_room | 57 of 65 | 65 of 65 |
  | meadow | 8 of 15 | 14 of 15 |
  | pipes | 8 of 14 | 11 of 14 |
  | lecture_room | 22 of 23 | 22 of 23 |
  | lounge | 6 of 10 | 6 of 10 |

- **Matching every pair hardly helped walks,** and it was the first thing the
  doctor suggested, up to seven times in one report. Four times as many frames
  did not help more. The share of the frames in the largest model:

  | Walk | 120 frames, neighbours matched | Every pair matched | 480 frames, neighbours matched |
  | --- | --- | --- | --- |
  | advio05 | 2% | 22% | 23% |
  | advio07 | 23% | 29% | 22% |
  | advio12 | 28% | 30% | 30% |
  | advio20 | 26% | 28% | 30% |

  The fifth walk, advio15, was posed whole.

`sequence-broken` and `mapper-stopped-early` come from these walks, so they
needed videos of their own: with the checks frozen again, 6 more ADVIO walks
and 4 videos spliced from three clips each.

- **All 6 walks fell apart,** and each got one list of 5 to 15 breaks. Of the
  40 breaks named, 31 have no match across. The other 9 have 18 to 127 matches,
  and COLMAP still did not join the pieces.
- **Splices:** in 2 videos the doctor named both cuts to the frame and nothing
  else. In the other 2 the same picture hangs behind different tables; COLMAP
  joined all 120 frames into one model, and the doctor saw nothing wrong.
- **`--Mapper.init_min_tri_angle 8`,** which `mapper-stopped-early` suggests,
  took the largest model of 120 frames from 2 to 20 (advio05), 9 to 15
  (advio02), 4 to 50 (advio11) and 2 to 2 (advio06). It did not help where the
  photos themselves were blurred or dark (3 to 4 of 15).
- **Matching every pair** took the 6 walks from 9, 2, 35, 4, 11 and 19 frames
  to 16, 10, 44, 64, 11 and 24. It helped much in one, advio11.

Filming the places again, which `sequence-broken` suggests, could not be tested
on recorded videos. None of these projects comes from a user's failed run.

#### Projects that users published

74 COLMAP projects from Hugging Face with their `database.db`, as uploaded; about
20 of them lack photos. Most are short shots from YouTube videos by one uploader,
with a camera for every frame.

- **`sparse/0` was not the model to use** in 5: in one it has 7 photos, and
  another model all 912.
- **`sequence-broken` was wrong.** It told five of them to film again where up to
  3173 matches lie across the "break". Three of those were posed whole when
  mapped again from the same matches. Places with 100 matches or more no longer
  count. On the ADVIO walks, 10 that did fall apart are still told so.
- **`focal-length` is new.** 12 have a focal length of 0.25 times the longer side
  or less, or 15 times and more. Three of these have every photo posed, so
  nothing else showed it. It raised no alarm on the ETH3D scenes, the ADVIO walks
  and the 11 phone videos.
- **An emptied database** was called an error in 2 in which every photo has a pose.

16 of the YouTube shots were mapped again with COLMAP 4.2.1 from the same matches,
for up to 28 minutes each. Photos in the largest model:

| Shot | Photos | Published | Mapped again | One camera for all |
| --- | --- | --- | --- | --- |
| 1_10 | 118 | 18 * | 100 † | 118 |
| 1_17 | 119 | 3 * | 81 † | 106 † |
| 3_5 | 112 | 13 * | 19 * † | 83 † |
| 3_7 | 104 | 3 | 95 | 104 |
| 3_22 | 123 | 87 * | 81 | 123 * |
| 3_30 | 122 | 10 * | 54 * † | none † |
| 4_8 | 107 | 107 * | 107 | 107 |
| 4_10 | 110 | 110 * | 53 † | 110 |
| 4_18 | 110 | 4 * | 110 | 110 |
| 4_19 | 110 | 61 | 85 † | 16 |
| 5_31 | 110 | 3 * | 72 * † | 4 † |
| 5_53 | 111 | 23 * | 111 * | 111 * |
| 7_18 | 101 | 101 * | 101 | 101 |
| 7_20 | 126 | 59 * | 126 * | 126 * |
| 7_22 | 128 | 74 | 128 | 128 |
| 7_24 | 136 | 102 | 93 | 104 |

\* a focal length that `focal-length` reports. † stopped by the time limit.

One camera for all posed 10 of 16 whole, 7 of them with a likely focal length, and
did worse than mapping again as it was in 3. That is why the doctor now names it
first, then a newer COLMAP, and `--Mapper.init_min_tri_angle 8` last: that option
changed nothing in the 3 projects where it was suggested and tried. Each was mapped once, and
nobody knows the true poses: a posed photo may still be in the wrong place.

### What it cannot see

- **Wrong poses.** A photo that has a pose counts as good, except for
  `no-parallax` and `focal-length`. That includes two places joined because the same thing stands
  in both.
- **Repeated structure and moving things.** `photos-not-posed` names them as
  causes to look for; it does not tell them apart.
- **The photos themselves.** It counts their features and does not open them,
  so blur, darkness and blank walls get the same finding.
- Mapper settings other than COLMAP's defaults: the limits of 15 and 30
  matches are the defaults of the incremental mapper.
