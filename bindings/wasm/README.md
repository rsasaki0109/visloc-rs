# visloc-wasm: live VIO in a phone browser

The Basalt port's monocular-inertial VIO (`pipelines/basalt`), compiled to
WebAssembly and driven by a phone's camera and motion sensors in a web page.
It runs on iPhone (Safari) and Android (Chrome; Firefox in a lighter
setting). Everything runs on the phone.

- `src/vio.rs`: the session. IMU samples and grey frames go in as they
  arrive, a pose per frame comes out. It also undistorts frames when the rig
  has lens distortion, and runs a watchdog that restarts a diverged estimate
  and re-anchors it to the last good pose.
- `src/gpu_flow.rs`, `src/flow.wgsl`: the frontend on the GPU (WebGPU in the
  browser, Vulkan or Metal natively); see "The frontend on the GPU".
- `src/sync.rs`: online camera-IMU time offset (and focal length) estimate:
  visual frame-to-frame rotation from the tracked points against the
  gyroscope.
- `src/loops.rs`: loop closure on the VIO's keyframes (see "Loop
  closure").
- `src/recording.rs`: the `.vrec` format the page records (frames, IMU,
  rig).
- `src/web.rs`: the wasm-bindgen API (`Vio`), used by `web/worker.js`.
- `web/`: the page. `app.js` handles the sensors, the AR overlay and the
  map. `profiles.js` is the per-phone calibration table. `worker.js` owns
  the session. `splat.js` and `splat-worker.js` are the live splat (below).
- `examples/advio.rs`: replays an [ADVIO](https://github.com/AaltoVision/ADVIO)
  iPhone recording the way a browser feeds it (30 fps, 360 px, IMU resampled
  to 60 Hz) and scores it against ground truth and ARKit.
- `examples/replay.rs`: replays a `.vrec`, for example a phone capture
  uploaded from the page.
- `examples/gpu_check.rs`: compares the GPU frontend with the CPU one on a
  `.vrec`, point by point.

## The live splat

**Splat** turns what the camera films into a Gaussian splat; `?splat` starts
it with the session, the demo included. `splat.js` takes a keyframe every
12 cm or 9 degrees (the sharpest frame in between), with the VIO's pose,
tracks and landmarks, and hands it to `splat-worker.js`: a second worker with
its own wasm (`../sfm-web`'s `Live`, in `web/pkg-splat`) and GPU device, so
that tracking does not wait for training. While filming, a preview trains on
the keyframes so far. **Finish** stops the camera, refines the path (ORB
matches between keyframes that see the same place, then a bundle adjustment
of poses, focal length and points; no SfM) and trains a fresh splat, which can
be looked round in and saved as `.splat`. The training takes each photo about
20 times, but lasts at least 30 s and at most 90 s; **Enough** ends it early.
It needs WebGPU.
With fewer than 20 keyframes the first tap on **Finish** asks for more, and
losing the tracking starts the splat over; with more, it can be finished.
**Train more** goes on with the finished splat for as long again, as often as
wanted. **Result card** makes one picture of the splat, the device and what it
took, to share, copy or save (`result-card.js`, also on the `sfm/` page). The
browser does not tell a device's exact name, so the card has a field for it.
A phone may unload the page behind another app, so the last finished splat is
kept in the browser (`splat-store.js`) until the next one: **Open the last
splat** on the start sheet shows it again. It can be saved, not trained on.
`?splat-size=`, `?splat-max=` and `?splat-seconds=` set the training images'
long side (480; no larger than the tracker's frames, 360 pixels wide), the
most gaussians (60000) and the final training's length in seconds.
Measurements: `docs/web-wasm-sfm_plan.md` §9. `web/card.jpg` is the picture
of links to the page, a drawing.

## Build and serve

```bash
../sfm-web/build.sh    # the live splat's trainer, copied by the next (optional)
./build.sh             # web/pkg (1 thread) and web/pkg-mt (wasm threads, nightly)
python3 serve.py       # http://127.0.0.1:8787 with COOP/COEP, byte ranges, /upload
cloudflared tunnel --url http://127.0.0.1:8787   # https for the phone
```

`build.sh` needs the `wasm32-unknown-unknown` target on the pinned toolchain
and on the nightly (with `rust-src`), and `wasm-bindgen-cli` at Cargo.lock's
version. `wasm-opt` is used if it is on PATH. Camera and motion sensors
need https (or localhost). Threads need the page cross-origin isolated,
which `serve.py`'s headers provide; without them the page falls back to the
single-threaded build. A tab the phone resumes keeps the code it loaded, so
when the page comes back to the foreground with the served files changed,
it reloads itself.

The page also works as a static site: `./deploy_pages.sh <remote>` pushes
it, with both builds and the demo if `web/demo` exists, to a `gh-pages`
branch for GitHub Pages. Static hosts cannot send COOP/COEP, so a service
worker (`web/coi-sw.js`) adds them in the browser, after one reload on the
first visit. Telemetry and uploads need `serve.py` and are off elsewhere:
the page looks for the `X-Visloc-Server` header that `serve.py` sends.

The repository's GitHub Pages site carries it at
<https://rsasaki0109.github.io/visloc-rs/slam/>: `.github/workflows/pages.yml`
builds it on every push to `main` and publishes it next to `docs/`
(`./deploy_pages.sh --dir <directory>` writes the site without pushing),
with the sensor-free demo, so a visitor without a phone can press "Watch a
demo".

## The map

The map view shows the path and the points mapped so far: "follow" keeps
the phone in view close up, "whole map" frames all of it from above (and
keeps it framed as it grows). The VIO keeps
only a short window of landmarks, so the page keeps the rest: a landmark
joins the map once it has been in two of the window's snapshots (one per
keyframe, or every 15 frames) and lies within 12 m of the camera, and stays
where the window last put it after it drops out. The window's own points
are drawn bright, the rest grey. A restarted estimator numbers its
landmarks afresh (`Vio.landmarkIds`), but the watchdog re-anchors it to
the last good pose, so its points join the same map. Points are not
merged when the phone comes back to a place, but loop closure (below)
moves them, with the path, onto the loop. On the demo
(advio-02's first 60 s), in headless Chromium emulating a Pixel 7, the map
held about 3,600 points.

## Loop closure

`src/loops.rs` closes loops the way VINS-Mono does, on what the VIO
already has. It is on by default (the settings' "Close loops"; `enableLoops`
in the wasm API, `--loops` in `examples/advio.rs`).

- **Keyframes.** Every 0.5 s of tracking, a VIO keyframe is kept: its pose,
  a hashed bag of words of 1000 ORB corners (the Basalt mapper's frontend),
  and an ORB descriptor at each tracked point the VIO has a landmark for,
  with that landmark in the keyframe's camera frame. No pixels are kept.
- **Candidates.** A new keyframe's bag of words is scored against the
  keyframes older than 20 s that the map puts within 8 m (plus 10 % of the
  path walked since); the best three are verified.
- **Verification.** Its corners are matched to a candidate's landmarks
  (Hamming distance at most 80, ratio test 0.9) and placed by P3P RANSAC
  (Lambda Twist), refined by Gauss-Newton: at least 12 inliers within
  3 px, and the gravity the loop implies within 5 degrees of the VIO's.
- **Confirmation.** A loop is taken once the next keyframe also closes one
  on the same old place (within 6 keyframes) and puts the new keyframe
  within 0.3 m and 3 degrees of where the first did.
- **Correction.** The loops and the keyframe chain go to the Basalt port's
  4-DoF pose graph (`mapper_pose_graph`: position and yaw, since gravity
  fixes roll and pitch), which drops loops that disagree with the rest.
  Each keyframe's correction then moves the path and the map points seen
  from it; the window's points, the phone and the cube take the newest.
  The AR view stays in the VIO's frame.

Replayed natively on the ADVIO sequences that come back to places (with
`--td-ms -300`, `-312` for advio-13, `--noise-scale 3 --bias-scale 0.1`),
where the ground truth comes back within 2 m of a place passed 30 s or more
before, how far apart the path puts the two:

| Sequence | Loops kept | Ground truth | VIO | After the loops | ATE SE(3), VIO → loops |
| --- | ---: | ---: | ---: | ---: | --- |
| advio-02 | 0 | 1.05 m | 4.43 m | 4.43 m | 2.33 → 2.33 m |
| advio-03 | 20 | 0.47 m | 4.21 m | 1.62 m | 2.99 → 2.02 m |
| advio-05 | 2 | 0.51 m | 1.42 m | 1.49 m | 1.48 → 1.85 m |
| advio-06 | 10 | 0.38 m | 2.80 m | 1.58 m | 6.06 → 6.41 m |
| advio-13 | 2 | 0.30 m | 1.57 m | 0.57 m | 1.81 → 1.86 m |
| advio-23 | 0 | 0.71 m | 3.61 m | 3.61 m | 4.68 → 4.68 m |

Every loop taken joined keyframes at most 2.1 m apart in the ground truth.
Where it finds loops, the map comes back together at the revisit, but
the whole path's error does not always drop: the graph cannot undo the
VIO's scale drift (Sim(3) scales of 0.985 to 1.088 here), so pulling one
place together bends the rest. advio-02 comes back to its place 12 to 60
degrees off; neither it nor advio-23 found a loop.
Natively it added 2.2 ms to the mean frame (22.9 to 25.1 ms on advio-13).
In headless Chromium, advio-06 played as a demo closed 12 loops at 210 to
230 s, as the native replay does.

## The simulator

The simulator that ran this VIO on a virtual camera now lives in Robot
Native Engine, with the scenes and sensor models: source in
[`web/vio_sim/`](https://github.com/rsasaki0109/RobotNativeEngine/tree/main/web/vio_sim),
on Pages at <https://rsasaki0109.github.io/RobotNativeEngine/vio_sim/>. It
builds this crate's single-threaded wasm from the visloc-rs commit pinned in
its `VISLOC_REV`, so a change to the `Vio` API in `src/web.rs` needs that
page updated when the pin moves. `web/sim/` here only redirects there.

The sensor-free demo (`web/demo/`: advio-02's first 60 s, a few MB; ADVIO is
CC BY-NC 4.0, see `web/demo/README.md`) is built from an ADVIO sequence:

```bash
python3 tools/make_advio_demo.py ~/datasets/advio/advio-02 web/demo/advio-02 --seconds 60
```

`web/vendor/three.js` is three.js r186 plus `OrbitControls`, bundled with
esbuild (only the classes the page uses).

## Calibration per phone

`profiles.js` identifies the phone and loads its numbers.

- **Android:** Chrome reports the exact model through User-Agent Client
  Hints (e.g. `Pixel 8`, `SM-N986U` for a Galaxy Note20 Ultra, `A069P` for
  a Nothing Phone (4a) Pro). The UA string itself no longer names it
  (Chrome says `K`, Firefox `Mobile`), so Firefox phones are unmatched.
- **iPhone:** iOS hides the model, so the phone is matched to a family by
  its screen size and pixel ratio.

The page needs the main camera, the lens the profile describes. On an
iPhone it takes "Back Camera" over the virtual multi-camera devices. On
Android, back cameras are named "camera <id>, facing back" (Chrome) or
"Facing back:<id>" (Firefox), and the page takes the lowest id: Chrome's
default on a Galaxy Note20 Ultra was "camera 2", the 13 mm ultra-wide
(the profile says 26 mm), and that phone never tracked.

The camera intrinsics come from the main camera's 35 mm-equivalent focal
length. A saved calibration's focal length gives way to a newer profile
unless it was set by hand. getUserMedia streams span the sensor width, so
`f_px = f35 / 43.27 x 1.25 x long side`. The camera-IMU rotation follows
from the screen orientation (W3C device frame).

Two values are measured on the phone instead:

- **Accelerometer sign:** checked against the device orientation. iOS
  reports gravity instead of specific force (the opposite sign).
- **Camera-IMU time offset:** estimated online (`src/sync.rs`). Until a
  phone has been measured, the page assumes −25 ms (a saved offset that was
  only the earlier 0 ms default gives way to it). Once the sync has seen
  enough rotation, the page shifts the frame timestamps, saves the
  offset for that phone, and restarts tracking. On ADVIO it recovers
  injected ±60 ms errors to within 3–6 ms (correlation 0.96–0.99). That
  matters: an offset 30 ms off doubles the error, and 60 ms off resets
  tracking 8–30 times per walk. The page only corrects by 15 ms or more:
  on an iPhone, solid estimates read ±8 ms off depending on the motion,
  and each correction restarts tracking.

The gyroscope's axis order depends on the browser engine. The W3C spec has
`rotationRate.alpha / beta / gamma` about the device's z / x / y axes, as
Chrome on Android reports them. WebKit (Safari, and every browser on iOS)
reports them about x / y / z, and so does Chrome 155 on Android (on a
Nothing Phone (4a) Pro the camera check switched to it within 12 s;
Firefox on Android keeps the spec's order). An iPhone 17-class phone on
iOS 26 showed it: with the spec's order, the camera-IMU rotation measured from the video
was 113–124° off the true one (a 120° turn about the (1, −1, 1) diagonal,
which is what this permutation does). The default follows the platform. If
a solid sync estimate finds the rotation more than 45° off and the other
order explains it to within 30°, the page switches order and saves it for
the phone.

The same estimate also reports a focal scale and the camera-IMU rotation,
but both assume pure rotation, and a hand-held phone always translates a
little. On iPhone recordings they read 7–13% and 7–18° off (on the
Nothing phone the focal scale read 0.92 against the generic 26 mm: its
main camera is 24 mm), where a
bundle adjustment with the gyroscope's rotations (camera positions and
point depths free) found the 24 mm profile right within 2% and the
rotation within 1°. They catch gross errors only (a wrong lens, swapped
axes). Settings are stored per phone model.

Measured on three iPhone recordings with that bundle adjustment (validated
on synthetic data and on ADVIO, where it recovered the known calibration):
focal 24.0 ± 0.4 mm, time offset within 5 ms of the saved one, camera-IMU
rotation within 1°, rolling-shutter readout 3–4 ms, lens distortion and
principal point offset negligible, accelerometer and gyroscope axes
consistent (the best of all 48 signed axis permutations), gyroscope scale
within 0.6%, frames at 29.99 fps with about 1 ms of jitter, and motion
samples at 60.00 Hz with no gaps.

## Phone defaults for the estimator

The estimator starts from Basalt's EuRoC configuration (a stereo rig on a
drone), with these changes for a hand-held phone (`src/vio.rs`, and the
page's `IMU_DEFAULT` in `web/profiles.js`).

- **Feature grid:** 13 cells across the frame's short side (28 px at
  360 px) instead of 50 px. The frontend keeps at most one new point per
  cell, so 50 px capped a phone's frames at about 60 points.
- **Triangulation baseline:** 1 cm instead of 5 cm
  (`vio_min_triangulation_dist`). A phone that mostly turns rarely moves
  5 cm between keyframes, so few tracks became landmarks.
- **Keyframes:** one allowed every 2 frames instead of 5
  (`vio_min_frames_after_kf`), with 2 non-keyframe states in the window
  instead of 3 (`vio_max_states`). A monocular window only gets new
  landmarks at keyframes, and a phone that turns loses most of its tracks
  within 5 frames. The smaller window pays for the extra keyframes.
- **Outlier filter:** on, at 0.7 px (`vio_filter_outliers`,
  `vio_outlier_threshold`), with a robust loss that starts at a third of the
  EuRoC file's error (`vio_obs_huber_thresh` 0.35). Where a near edge crosses a far
  line (a tree trunk before a roof), the crossing looks like a corner and
  tracks well, but is no point of the scene: it moves with the trunk
  sideways and with the roof up and down. In the browser simulator's street,
  5 % of such observations made the estimate 12 % too fast. 2 px left it 7 %
  too fast, as many crossings miss by less; 1 px left 4 %.

  Points under 1 px off still did harm. In that street, where a near trunk
  hides much of the view, the estimate was 10-60 % too fast for 1.5 s, and
  exact with the tracks replaced by the true projections. The bad ones sat
  on such crossings, along the road's line and on window frames. Mean ATE at
  1 px, 0.7 px and 0.5 px, the robust loss tightened alike:

  | | 1 px | 0.7 px | 0.5 px |
  |---|---:|---:|---:|
  | Simulator, street with people, swaying hand, 28 starts (median) | 0.61 m | 0.32 m | 0.17 m |
  | ADVIO, 42 stretches of 40 s, 7 walks | 0.91 m | 0.87 m | 0.93 m |
  | ADVIO, better / worse by over 3 cm | | 22 / 5 | 22 / 12 |

  0.5 px drops good points too: it took one start of advio-16 from 0.39 m to
  1.64 m.

  At a keyframe the new points also used to enter the solve before the filter
  had tested them. The bad ones moved the pose by up to 10 cm there and back
  in the next frame. Now the state is solved without them first, the filter
  tests them against it, and those that fit join the re-solve
  (`vio_screen_new_landmarks`). That needs points to stand on: with fewer
  than 40 older ones in view, the new ones take part from the start.

  | | From the start | Tested, always | Tested, from 40 on |
  |---|---:|---:|---:|
  | Simulator, street with people, swaying hand, 6 walks, 3 starts each: mean ATE | 0.19 m | 0.16 m | 0.17 m |
  | The same: path length, estimated / true | 1.16 | 1.05 | 1.04 |
  | Simulator, 24 other recordings, 2 starts each | 0.084 m | 0.082 m | 0.078 m |
  | ADVIO, 42 stretches of 40 s, 7 walks (resets) | 0.88 m (0) | 1.00 m (1) | 0.88 m (0) |
  | ADVIO, 14 stretches of 30 s, `--td-ms` 30 ms too high (resets) | 0.90 m (0) | 1.01 m (3) | 0.87 m (0) |

  A strict threshold also drops good points while the state itself is off,
  so it is 2 px in two cases (chosen when the threshold was 1 px, as in the
  table): while a frame sees fewer than 40 landmarks
  (`vio_outlier_sparse_landmarks`, `vio_outlier_sparse_threshold`), and for
  4 s after a still hold during tracking, where the robust loss is the EuRoC
  file's too.

  | Mean ATE (resets) | 2 px | 1 px |
  |---|---|---|
  | Simulator, street, 3 walks of 25 s | 0.32 m | 0.16 m |
  | Simulator, orbits, 3 | 0.22 m | 0.15 m |
  | Simulator, walk after a stop, 2 | 0.29 m | 0.28 m |
  | ADVIO, 21 stretches of 40 s, 7 walks | 1.03 m (1) | 0.96 m (0) |
  | advio-01, 5 more starts | 0.91 m (0) | 1.21 m (1) |
  | advio-16, clock 10 ms off, 6 starts, 20 s | 1.76 m (0) | 1.72 m (0) |
  | 5 other stretches, clock ±10 ms, 20 s | 0.89 m (0) | 0.91 m (0) |

  Of the 21 stretches 16 improved and 4 got worse. advio-01 is worse from
  most starts. The 40 landmarks were chosen on the advio-16 row, where 1 px
  throughout lost track from one start and 60 landmarks went 2.6 m off from
  another. After a stop the estimated scale reads 0.86 instead of 0.93-1.00,
  though the trajectory is slightly better. Left out of the 21: advio-23,
  whose ground truth has a steady walk (1.7 to 1.9 steps/s) take 0.35 to
  1.7 m a step, and a stretch of advio-01 that starts on a moving escalator,
  which at constant speed no IMU can tell from standing. The filter itself
  (2 px against none) costs up to 5 ms on a 30 ms frame (one native thread).
- **Gyroscope noise:** 0.0072 rad/s/√Hz while the phone shakes, less while it
  turns smoothly. That density is far above the sensor's own: it covers what
  a small timing error makes of a shaking phone's rotation, which grows with
  the angular acceleration. When the RMS of that over the last 0.3 s (between
  means over 15 ms, so that a faster sensor's noise does not count) is under
  4 rad/s², the density shrinks with its cube, down to a tenth. Walking has a
  median of 4 to 15 rad/s² on ADVIO, a smooth turn 1 to 2. In such a turn on
  advio-01, blurred and with people crossing, the landmarks fell from about
  200 to a few, and those outweighed the gyroscope: the estimate tilted by
  2-4° in a quarter of a second, took gravity for motion and ran away, where
  the gyroscope alone stayed within about 1° over 2.5 s.

  | | Fixed | By the shaking |
  |---|---|---|
  | advio-01, 35 starts (clock 0 or ±10 ms off): ran away | 12 | 1 |
  | of those, 27 not used to choose it | 6 | 1 |
  | ADVIO, 16 stretches of 40 s, 7 walks: mean ATE | 0.976 m | 0.989 m |
  | ADVIO, 8 stretches of 30 s, clock ±30 ms: mean ATE | 0.90 m | 0.91 m |
  | Simulator, 21 recordings with this density: mean ATE | 0.36 m | 0.25 m |

  Of the 16 stretches 4 got more than 2 % worse and 1 better. A third of the
  density throughout gave 1.02 m there, and a tenth lost track. The simulator
  uses its sensor's density, below the tenth, and is not affected.
  With this density its slow flight high in the warehouse got worse (medians
  over three starts of 0.73, 0.51 and 0.15 m became 1.06, 0.81 and 0.22 m):
  the shaking stays under the limit there throughout.

  The table was measured with the density in proportion to the shaking. That
  left it at 0.4 while a hand sways the phone (1.5 rad/s² in the simulator),
  and points slightly off in a crowded street still tilted the estimate.
  Mean ATE with the shaking's first, second and third power:

  | | 1 | 2 | 3 |
  |---|---:|---:|---:|
  | Simulator, street with people, swaying hand, 6 walks not used to choose it, 3 starts each | 0.45 m | 0.24 m | 0.19 m |
  | Simulator, 14 other recordings, 2 starts each | 0.099 m | 0.096 m | 0.097 m |
  | ADVIO, 42 stretches of 40 s, 7 walks | 0.877 m | 0.877 m | 0.875 m |
  | advio-01, 42 starts (clock 0 or ±10 ms off): ran away | 1 | 0 | 0 |
  | ADVIO, 14 stretches of 30 s, `--td-ms` 30 ms too low | 0.68 m | 0.68 m | 0.69 m |
  | The same, 30 ms too high | 0.81 m | 1.01 m | 0.90 m |

  The last row is the price: with a clock that far off, a slow walk on
  advio-01 went from 0.28 m to 0.64 m and from 0.36 m to 0.98 m.
- **Bias random walks:** 30x stiffer than the white noise's ADVIO x3
  scaling (accelerometer 2.1e-5 m/s²/√s, gyroscope 5.1e-6 rad/s/√s). A
  looser bias lets the window absorb disagreements between the camera and
  the gyroscope (blur, fast pans) into the gyroscope bias. On an iPhone
  that bias ran to 15 mrad/s, where the bundle adjustment above measured at
  most 2.6 mrad/s (iOS corrects the gyroscope's bias itself).
- **First attitude:** roll and pitch come from the specific force averaged
  over the last 0.5 s of motion samples (after a [still start](#still-start),
  over the still stretch), each rotated to the first frame by the gyroscope. Basalt takes the one sample after the first frame, which
  suits a still drone; a hand-held phone accelerates by 0.5–1 m/s², a tilt
  error of 3–6°. The page hands the session the motion samples it already
  has when tracking starts.

On a 15 s iPhone recording (360 x 480, no ground truth):

| Grid, baseline | Points tracked | Landmarks in view | Frames with < 10 | Frames tracking |
| --- | ---: | ---: | ---: | ---: |
| 50 px, 5 cm (EuRoC) | 60 | 13 | 44% | 82% |
| 28 px, 5 cm | 231 | 31 | 33% | 85% |
| 28 px, 1 cm | 231 | 84 | 13% | 95% |

Both cost time: about 2.5x the EuRoC settings' time per frame (13.7 ms
instead of 5.4 ms natively on one thread, on that recording).

The keyframe and bias changes, on three iPhone recordings (each replayed
at five frame time offsets from −10 to +10 ms, 15 runs) and ADVIO's four
walks:

| Keyframes, bias walk | Phone resets | Landmarks in view | Frames tracking | ADVIO ATE | ADVIO scale error | ADVIO resets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 frames, 3 states; ADVIO x3 | 9 | 81 | 89% | 3.9 m | 12% | 1 |
| 5 frames, 3 states; 30x stiffer | 3 | 85 | 90% | 3.8 m | 13% | 2 |
| 2 frames, 2 states; 30x stiffer | 4 | 93 | 94% | 2.6 m | 4% | 2 |

All the phone resets are on one recording of fast sweeps (up to 2.6 rad/s).
Either keyframe value alone did worse than both: 2 states alone cut the
landmarks in view to 71 and left ADVIO at 3.9 m; 2 frames alone cost 13%
more time per frame and left ADVIO at 3.2 m. These came out of about 100
configurations on these seven sequences, so treat them as tuned on them:
advio-01 alone moves the mean ATE by more than 0.4 m on small changes.

### Still start

Basalt starts a window at rest: zero velocity, and roll and pitch from the
specific force. Starting each recording every 0.5 s and tracking 3 s (60
starts over four iPhone recordings, the phone moving throughout as the page
used to ask), 27% of the starts reset, nearly all on speed within 0.5–2.5 s.
The window got no landmarks for its first second or so, integrated the
wrong velocity, triangulated its first landmarks against the drifted poses,
and diverged. By the whole recording's estimate of the speed at the start
(on the two recordings that replay in full without a reset), one start in
eight under 0.2 m/s reset, and five in seven above 0.5 m/s. No setting changed that rate (23–28% for the triangulation
baseline, keyframes, window and frontend thresholds).

So the session waits for the phone to be held still before each start and
restart (`StillStart` in `src/vio.rs`; ⚙ → "Wait for the phone to be held
still"), and the page says "Hold still". The motion sensors cannot tell a
steady pan from rest, so it judges from the tracked points' motion left
after the gyroscope's rotation, which only moving through space produces:
its median was 0.5–0.7 px a frame below 0.05 m/s, 1 px at 0.1–0.2 m/s and
2.5 px at 0.3–0.5 m/s. It judges that motion over at least 25 ms (every
frame at 30 Hz, every other at 60). After 1 s under 1.2 px it restarts the
estimator with its attitude from those motion samples alone. Points far away hardly move in the image of someone walking,
so the specific force must also be calm: an RMS about its mean under
0.8 m/s² over 0.5 s (on seven ADVIO walks 95% of standing still was under it,
95% of walking over 0.9). After 2 s without stillness it starts in motion.

The estimator also gets that roll and pitch as a prior of 2°
(`StillStart::tilt_sigma_deg`). It used to start after 0.18 s and without the
prior. A hand's slow sway then left the first tilt 0.7–1.5° off, and the
estimator turned it further to explain the sway: even started from the true
attitude it was 1.7° off within 0.4 s. Gravity leaked into the
velocity, and on a street, where the points are far, nothing contradicted it
until the watchdog reset at 3 m/s. Before and after (mean ATE; 13–18 s, three
starts each, the rest at two):

| | 0.18 s | 1 s and prior |
| --- | ---: | ---: |
| Simulator, street and crowds with and without a swaying hand, 8 recordings, phone's settings | 1.53 m (12 resets) | 0.14 m (0) |
| The same, the simulated sensor's own noise | 0.67 m (2 resets) | 0.06 m (0) |
| Simulator, 14 other walks and turns, phone's settings | 0.065 m | 0.065 m |
| Simulator, 21 recordings of 7 scenes, phone's settings | 0.116 m | 0.120 m |
| The same, the simulated sensor's own noise | 0.099 m | 0.129 m |
| ADVIO, 34 stretches of 16–25 s, 8 walks (one start each) | 0.798 m | 0.794 m |

Neither does it alone: with 1 s but no prior the swaying hand still ran away
in two starts out of three, and with the prior but 0.18 s in most. A prior of
1° took one ADVIO start from 0.30 to 0.86 m. Tracking starts about 0.8 s
later, and a phone not still for 1 s starts in motion after the same 2 s as
before. The numbers further down were measured with the 0.18 s start.

The phone may set off before that second is over. Its first tenths of a
second pass for stillness frame by frame, and the estimator then started at
zero velocity in a phone already moving at up to 0.3 m/s. So from 0.4 s of
stillness on (`StillStart::early_still_s`), each judgement starts an
estimator from the still stretch so far, until the points have moved 0.001 rad
since it began (`StillStart::max_drift_rad`). The last of these estimators, which
started at rest, then goes on. Before and after (mean ATE):

| | Before | Now |
| --- | ---: | ---: |
| Simulator, 15 recordings, the simulated sensor's own noise, 0.8 s of rest left | 0.076 m | 0.076 m |
| The same, 0.6 s left | 0.109 m | 0.078 m |
| The same, 0.3 s left | 0.178 m | 0.079 m |
| Simulator, 13 recordings, phone's settings, the same three starts | 0.071 m | 0.072 m |
| ADVIO, the 34 stretches above | 0.794 m | 0.794 m |
| ADVIO, 7 set-offs, from 0.5, 0.7 and 0.9 s before | 0.849 m | 0.848 m |

The recordings show no gain on a real phone: held in a hand it was hardly ever
at rest there, 19 of the 21 starts before a set-off began in motion, and none
of the 34 stretches changed. Treating a phone that set off as not still, for it
to start in motion, was worse (0.071 to 0.15-0.21 m with the phone's settings),
as was starting after 0.25 s (0.32 m).

**Starting in motion** (`src/moving_start.rs`, `MovingStartGate`). Started at
zero velocity in mid-walk, the estimator triangulates its first points from
the wrong motion; on ADVIO it took about 5 s to recover, and once ran away to
the speed limit. So the points tracked during the 2 s wait, with the
gyroscope's rotations and the accelerometer's double integral, are solved for
the velocity and gravity: in closed form from random samples of 8 tracks,
then by minimizing the reprojection errors with the gyroscope's bias. The
estimator starts from that state, with the velocity as a 0.2 m/s prior. If
under 60% of the tracks fit within 2 px, it tries again every 0.5 s, and
after 1.5 s starts at zero velocity as before. The frame that solves
took 28–40 ms in WebAssembly under Node on a PC, no more than a tracked frame
(34–52 ms). The page shows how tracking last started, the solve's frame time
and the tries under the metrics (`started at 1.0 m/s · solved in 61 ms, 1
try`), as phones have not been measured.

On the 21 ADVIO stretches of 40 s above, the ten that start in motion went
from a mean ATE of 1.38 m to 1.16 m (ARKit: 0.92 m, but it had been running
since the recording began) and from 1 reset to none; one of them, on an
escalator at constant speed, still reads as rest. The eleven that start still
stayed at 0.9 m, ten of them with the same error.

The solve needs the camera and IMU clocks aligned: a walk's shaking turns a
clock 30 ms off into degrees of rotation, and no tracks fit. So when they do
not, it tries the closed form at offsets of up to ±60 ms in 10 ms steps, and
starts at the best one if 60% of the tracks fit there
(`MovingStartGate::find_clock_offset`; `advio --no-clock-search`). The
session then takes the offset off the IMU's timestamps until `reset`
(`Session::clock_offset_ns`, `clockOffsetMs` in a frame's result), so its
poses stay on the camera's clock. `Vio.timeSync` still measures from the
timestamps as given, so the page still saves the whole offset for the phone.
On the ADVIO stretches that start in motion, or did not start well, with the
images shifted on purpose (40 s each; ±30 ms were used to develop it, the
others were not):

| Shift | Runs | Mean ATE (resets) at zero velocity | Offset searched | Clock right |
|---|---|---|---|---|
| +30 ms | 17 | 1.84 m (7) | 1.00 m (1) | 1.00 m |
| −30 ms | 11 | 1.33 m (2) | 1.00 m (1) | 1.06 m |
| +45 ms | 9 | 3.34 m (8) | 1.01 m (0) | 1.02 m |
| −15 ms | 9 | 1.33 m (0) | 1.00 m (0) | 1.02 m |

It was right within 10 ms every time, in 0.09–0.37 s natively with four runs
at once; that frame alone is late. The 21 stretches with the clock right do not
change, as the solve fits without a search. The two resets left are both of
advio-01, after a still start, which this does not touch.

The recordings cannot show what this does for someone who holds still when
asked: their phones never stop. Replaying them in full (four recordings at
five time offsets), it cut the resets from 15 to 9, and the frames tracking
from 91% to 75% (the waits count as not tracking); ADVIO stayed within its
runs' spread (2.97 to 2.65 m).

### Losing the view

When the camera sees nothing for over 2 s (dark, or covered), the watchdog
starts a new estimate once 20 points are tracked again. It goes on at the
speed and attitude from 1 s before the reset, carried on by the motion
sensors (`Watchdog::carry_over`; `advio --no-carry-over`). It used to wait
for stillness, or solve for the start in motion. At a steady speed neither can
tell the speed: started in mid-drive, the simulator's car passed for a still
phone 16 times out of 16, and then kept a speed near zero. With the picture
black for 3 s:

| Mean ATE | As a first start | Carried over |
|---|---|---|
| ADVIO, 21 stretches of 30 s, black from 15 s | 2.15 m | 0.95 m |
| Simulator, 5 walks of 25 s, black from 8 s | 2.02 m | 0.09 m |
| Simulator, car at 6 m/s (speed limit raised) | 29.1 m | 1.1 m |

All 21 stretches improved. The other resets follow a divergence and still
start as if for the first time: by 1 s before the reset the speed was often
already twice too high, and carrying it over raised the mean ATE of nine such
runs from 2.6 m to 3.0 m. An error in the speed carried over mostly stays at
a steady speed.

Until 20 points are back the motion sensors carry the estimate on alone, in a
long blank stretch for metres. The floor plan's page, whose user stays in a
room, sets a limit (`Watchdog::max_blind_s`, 1 s, without carrying over;
`replay --max-blind 1`): the position then stays where something was last seen,
until the phone is held still or moves with points in view
([floor_plan.md](../../docs/floor_plan.md#nothing-in-view)). In every restart
the new estimate faces where the gyroscope says the phone has turned to since.

### Holding still among people

With the phone held still, a monocular-inertial window barely observes its
velocity: the accelerometer measures gravity alone and the landmarks give
no parallax. Tracks on people walking through the view then pull the
window, and the displayed position creeps while the phone stays put
(issue #614, in a shopping mall). So while the phone is held still, each
frame gets a zero-velocity factor of 0.02 m/s per axis (`StillHold` in
`src/vio.rs`; ⚙ → "Hold the position while the phone is held still", on
by default; the status line then reads "held still").

Still means, judged as for the still start (at least every 25 ms):

- the median motion of the tracked points left after the gyroscope's
  rotation is under 0.8 px. A median, so points on people crossing less
  than half of the view do not count;
- that motion over the last 0.5 s, with or without the gyroscope's rotation,
  is under 5 mrad (1.3 cm at 2.5 m). Frame by frame a walk at 0.3 m/s past a
  wall 3 m away stays under 0.8 px too, but it adds up;
- the angular rate stays under 0.3 rad/s;
- the specific force, turned to one frame by the gyroscope, varies by at
  most 0.4 m/s² RMS over the last 0.3 s. This catches what the camera
  misses, such as a walk past a far wall: walking on advio-02 it never went
  under 0.51 m/s² (1% of the windows under 0.67), where the sequence's
  first, slow seconds read 0.18–0.3;
- to start a hold, the last estimate's speed is under 0.3 m/s. Gliding at a
  constant 1.2 m/s past points 7 m away passes the three tests above, and in
  the browser simulator one to three frames held there collapsed the scale.

The hold starts after 0.5 s of stillness and ends at the first judgement
that is not still. It waits until the window has tracked for 1 s: on a
synthetic scene, holding through a slow first move right after the first
landmarks collapsed the scale.

The rest before the first move is held apart, from the still start's first
frame on. Unheld, the accelerometer's bias passes for motion there: in the
browser simulator the estimate was 9 cm off at 0.3 m/s before the camera had
moved 1 mm, and points triangulated from that false baseline kept the scale
wrong. This hold compares each frame with the first one, so that a slow move
adds up, and ends for good once the points moved 0.25 px (median). On twelve
40 s stretches of advio-02, -13 and -16 it changes little (mean ATE 1.07 m
with and without): a hand's sway soon ends it.

A swaying hand then still has not set off. Over the next second it moves a
centimetre or two, less than the accelerometer's error adds up to, and points
triangulated from that false motion lay 30-100 m off instead of 11 m in the
simulator's street: too far to hold the velocity, which then ran away. How
long the phone had rested made no difference. So when the points moved more
than 3 mrad during the wait (`StillHold::sway_rad`; at rest they stayed under
1, in a swaying hand over 7), each frame gets a zero-velocity factor of
0.2 m/s until they moved 16 mrad from the start.

| Simulator, phone's settings, swaying hand | Without | With |
|---|---:|---:|
| Street with people, 32 starts: over 0.3 m off within 9 s | 13 | 2 |
| Room, corridor and warehouse, 24 starts: mean ATE | 0.087 m | 0.089 m |
| ADVIO, 42 stretches of 40 s: mean ATE | 0.865 m | 0.877 m |

On ADVIO it changes few starts; the mean rises mostly by one of advio-16,
from 0.34 m to 0.70 m. At 0.1 m/s none ran away, but the second row went to 0.15 m. Without the
condition on the sway it slowed the first move of a camera at rest.

No phone recording with people walking past a still phone is at hand, so it
was measured on synthetic recordings (360 x 480, 30 fps, IMU at 60 Hz with
noise and biases). A hand-held phone moves side to side for 6 s, then is
held still with about 1 mm and 0.2° of tremor for 17 s, while 4 to 8
textured people (boards 0.56 m wide) walk to and fro across the view at
1.0–1.4 m/s, 1.3–7 m from the camera. The drift is the farthest the
estimate moves from its position 1 s into the still stretch; the path is
how far it wanders in all.

| Scene | Drift, hold | Drift, no hold | Path, hold | Path, no hold | Resets (hold / none) |
| --- | ---: | ---: | ---: | ---: | ---: |
| nobody | 0.8 cm | 1.3 cm | 16 cm | 17 cm | 0 / 2 |
| 4 people, 2–5 m | 0.3 cm | 1.1 cm | 16 cm | 33 cm | 0 / 0 |
| 8 people, 2–7 m | 0.8 cm | 1.4 cm | 16 cm | 25 cm | 0 / 0 |
| 6 people, 1.8–4.3 m | 0.6 cm | 1.5 cm | 19 cm | 35 cm | 0 / 0 |
| 6 people, 1.3–3.1 m | 1.1 cm | 2.5 cm | 16 cm | 31 cm | 0 / 0 |
| 6 people, 1.3–3.1 m (another seed) | 0.4 cm | 0.7 cm | 11 cm | 14 cm | 0 / 0 |

The hold halves the drift and the wandering. On these scenes the people
did not drag the estimate far even without it, so the scenes are milder
than the mall in the issue. With an earlier, rougher tremor (2 mm up to
4 Hz), the window without the hold diverged under 4 people (5 resets,
4 m off) and held within 1.1 cm with it.

Before the 0.5 s test, slow walks were taken for rest and held (mean ATE;
the hand in the crowd sways by 3 cm, six people pass 2–4 m away):

| | Frame by frame | With the 0.5 s test |
| --- | ---: | ---: |
| Simulator, slow walk with quick turns, phone's settings, 5 recordings | 0.48 m | 0.09 m |
| The same walk, ideal sensors, 1 recording | 0.47 m | 0.02 m |
| Simulator, walk, 7 s stop, walk, 2 recordings | 0.28 m | 0.06 m |
| Simulator, 7 s stop in a crowd, 4 recordings, 4 replays each | 0.62 m | 0.61 m |
| ADVIO, 10 stretches of 30 s, 8 walks | 0.987 m | 0.981 m |

On ADVIO 8 stretches did not change, one improved (0.90 to 0.81 m) and one
got worse (0.85 to 0.88 m). Limits of 4 to 6 mrad did about as well, 7
worse. A hand's sway passes 5 mrad at times, so a phone held still is held
for less of the time; standing at the end of five ADVIO walks, the estimate
moved as much as before or less. The crowd's mean is that high because of a
city street with the phone's settings, which failed either way until the
[still start](#still-start) took 1 s.

What it costs (both measured before the 0.5 s test, which ends a hold
sooner):

- **A slow move after a still stretch is held at first:** when the phone
  slowly starts moving again (0.1–0.3 m/s past a wall 7 m away), the hold
  lasted 1.8 s into the move. Against ground truth (SE(3)-aligned) the
  error during the 6 s move was 2.8 cm RMSE (max 6.6) against 2.0 (5.5)
  without the hold. While still, it was 0.3 cm against 0.8. The estimate
  catches up as soon as the hold ends.
- **Walking:** never held. On the demo's 60 s of advio-02 no frame was
  held, and the trajectory is identical.

The estimator's box-free moving-track filter (`MovingTrackFilter`) is not
used. On a moving robot it did not help, because the VIO had already moved
with the people
(`docs/dynamic_obstacle_localization.md`, "Without wheels").

### What drops tracks

`replay` reports why the frontend dropped tracks. On the iPhone recordings
the forward-backward check (`optical_flow_max_recovered_dist2`: a point
tracked back must land within 0.2 px of where it started) drops 10–27% of
the tracks each frame, against 5% on ADVIO, and more the faster the phone
turns. Even near still, 15% of the points are lost from one frame to the
next (4% on ADVIO). A 0.3 px check kept a third more landmarks and cut the
phone resets from 15 to 9, but doubled ADVIO's scale error (7% to 12%), so
it stays at 0.2 px.

### Fast motion

When the camera loses all its landmarks (blur, or the points leave the
view in a fast turn), the estimator keeps integrating the IMU. After
landmarks have been seen, a frame with none connected (two in a row) is
reported as `"coast"`, and the page shows "Coasting on IMU" and keeps
drawing the AR view (it used to say "Initializing" and stop it). The
watchdog still resets after 2 s of them while 20 points are tracked, or
when the speed passes 3 m/s (and re-anchors to the pose 1 s back). The
session's timings are in seconds, so they hold at 60 Hz too. In a 70 s phone session with the still
start there were no resets at all; the three dropouts the page showed as
"Initializing" were coasting, the longest for 14 frames (half a second).
On the recordings 0–2% of the frames coast, at most 3 in a row.

Seeding each point's search with the gyroscope's rotation
(`config.optical_flow_imu_seed_rotation`, and a version that integrates
the whole frame interval and seeds the backward search too) does not
help: it removes the drops of points searched out of the image (2% to
0.1% a frame) but not the forward-backward ones, and the resets and ADVIO
did not change. The
points are lost to blur and to leaving the view, not to moving too far
for the pyramid.

iOS offers no exposure control to the page (the camera's capabilities list
frame rate, zoom, focus distance, torch and white balance only). A frame's
exposure cannot outlast the frame, so ⚙ → "Film at 60 fps" (on by
default) halves the longest exposure, and with it the blur of a fast move,
at the cost of more noise. One A/B on an iPhone, two recordings with
similar motion (median 0.25 and 0.23 rad/s), tracking every other frame:
at 60 fps the forward-backward check dropped 5.9% of the points a frame
against 19.2% at 30 fps, leaving 187 landmarks in view against 73, and 2%
of the frames coasting against 16%. A second pair agreed (14.8% against
27.4%). ⚙ → "…and track every frame at 60 Hz" (also on by default) tracks
them all; see "60 Hz".

## 60 Hz

Tracking every frame of a 60 fps camera first made things worse: on
ADVIO (filmed at 60 fps) the mean ATE went from 2.65 m to 7.0 m with 13
resets against 2, and a phone's 60 fps recording reset three times where
the same frames at 30 Hz did not. Neither spacing keyframes in time nor
larger visual noise explained it. Starving 30 fps of IMU samples did: with
a 30 Hz IMU, one sample per frame interval, advio-16 went from 2.0 m to
18.3 m and 9 resets; with a 240 Hz IMU, 60 fps recovered most of the way
(advio-16 3.6 m against 7.1, advio-02 4.0 m against 9.4).

The cause is Basalt's IMU noise model. It injects the IMU's per-sample
noise (density² × rate) into every preintegration step and scales it by
dt², which is right only for steps one sample period long. The steps at
the start and end of each frame interval are shorter, so an interval's
covariance falls short of the continuous model: by about 17% with two
samples per interval (a 60 Hz IMU at 30 fps), and by about a third with
one (60 Hz at 60 fps), swinging with where the samples land. The IMU then
claims more certainty than it has, more so at 60 Hz. Upstream rarely sees
it: its 200 Hz IMU against 20 Hz cameras gives ten steps an interval.
`config.vio_imu_noise_per_step` (on in the phone defaults, off in the
crate) keeps the densities continuous and gives each step variance for
its own length, density² × dt; a test in `pipelines/basalt` checks that an
interval's covariance no longer depends on where its samples fall.

| ADVIO (mean ATE, resets) | 30 Hz | 60 Hz | 60 Hz, estimating every other frame |
| --- | ---: | ---: | ---: |
| pinned noise | 2.65 m, 2 | 6.97 m, 13 | 3.16 m, 4 |
| per-step noise | 2.59 m, 3 | 4.29 m, 2 | 3.12 m, 2 |

At 30 Hz it is neutral (on six phone recordings at five offsets: 15
resets against 17, 67 landmarks in view against 62). On the phone's 60 fps
recordings it is what makes 60 Hz work: no resets at three offsets (three
before), 80–89% of frames tracking against 75–84% for the same frames at
30 Hz, and on a second recording 172 landmarks in view against 94.
ADVIO's 60 fps frames carry the 30 fps frames' exposure, so it shows only
the costs of 60 Hz (more frames for the forward-backward check to fail;
its walks stay 1.7 m behind 30 Hz), not the halved blur.

`Session::estimate_every` (`--estimate-every 2`, `vio.setEstimateEvery`)
tracks every frame but runs the estimator on every other one and carries
the pose to the rest with the IMU. It costs about a quarter less, but on the
phone it reset once in three offsets and its carried poses jump at each
estimate, so 60 Hz estimates every frame.

## The GPU wait and the estimator, overlapped

With the frontend on the GPU, a frame's GPU round trip (about 4 ms on an
iPhone) and the estimator would add up. The worker runs the frontend one
frame ahead instead: when a frame's tracks are back, the next waiting
frame goes to the GPU before the estimator runs on the first
(`vio.submit`, `vio.takeGpu`, `vio.estimateGpu`). The next frame's
tracking depends only on the frame before, so this gives the same poses
(`examples/gpu_check.rs` compares a pipelined and a frame-by-frame session:
identical on 300 frames). A restart cancels the frame on the GPU, which is
dropped. With a fake session in Node at 60 Hz (4 ms GPU): with a 14 ms
estimator it kept 119 of 120 frames (one after another, about 111), at 20
ms 97 (the estimator alone allows 100), at 30 ms 66 (67).

## The frontend on the GPU

Basalt's frontend (the pyramid, the frame-to-frame KLT with its
forward-backward check, and the grid FAST) also runs on the GPU, with wgpu:
WebGPU in the browser, Vulkan or Metal natively (`src/gpu_flow.rs`,
`src/flow.wgsl`). It is on where the browser has WebGPU (⚙ → "Track points
on the GPU"); the estimator stays on the CPU. A frame is one submission
(the pyramid; one workgroup per tracked point, a thread per patch sample,
forward then back; the grid cells that still hold a point; one workgroup
per empty cell for FAST) and one readback. In the worker that is
`vio.submit(t, frame)`, await the promise, then `vio.takeGpu()` and
`vio.estimateGpu()` (see "The GPU wait and the estimator, overlapped");
natively `replay --gpu` and `advio --gpu`.

Against the CPU frontend, each frame starting from the CPU's tracks
(`examples/gpu_check.rs`, 120 frames of an iPhone recording): of 28,356
tracked points, both kept 22,648 and both lost 5,704 (5,703 for the same
reason), and the GPU alone kept 4. Kept points differ by 0.00001 px
(median), 0.002 px at most. 5,859 of 5,873 new corners are the same pixel;
the others are ties. The arithmetic is plain f32, where the CPU code
reproduces Eigen's rounding order, so it agrees to rounding, not bit for
bit. End to end (six iPhone recordings at five time offsets, and ADVIO's
four walks), the GPU frontend left 19 resets on the phones against 17 and
60 landmarks in view against 62; on ADVIO 2.65 m mean ATE both (4.03, 2.68,
1.85 and 2.02 m against 4.07, 2.65, 1.85 and 2.01), 3 resets against 2:
the spread any small change shows.

On one native thread the frontend was 7.4 ms of a 16 ms frame. On the GPU
a frame costs 0.3 ms to submit and about 1 ms of waiting. In Chrome the
wait was 4–8 ms: WebGPU hands a buffer back through the GPU process and a
promise, however little the work. This machine was too loaded during the
browser tests to compare frame times there; the page reports the split
(`gpuSubmitAvg`, `gpuWaitAvg`, `finishAvg` in the telemetry). With the
frontend off the CPU, the wasm threads only serve the estimator, so the
single-threaded build (⚙ → "Use wasm threads" off, no thread pool at all)
is worth comparing on a phone.

Browsers compile WGSL more strictly than wgpu does natively. Chrome
rejected a branch on a workgroup variable read outside
`workgroupUniformLoad` (barriers must stay in uniform control flow), a
`let` declared twice in one scope, and an f32 literal at the edge of the
range; all three ran natively. A device error now goes to the page's log,
and the session falls back to the CPU frontend.

Not on the GPU yet: the main thread still draws each frame to a canvas,
reads it back and greys it (2.4–5 ms a frame on an iPhone, `grabMsAvg`).
WebGPU could take the video frame directly in the worker.

## Firefox and slower phones

Firefox on Android has no WebGPU, so it tracks on the CPU frontend. It
was slow there: on an 8-core Android phone with wasm threads (4 workers),
a frame took 13 ms before the first landmarks but 68–120 ms once
tracking, 7–10 fps. The estimator was the cost, not the frontend. Chrome on a Nothing
Phone (4a) Pro, a mid-range phone, took 17–45 ms with its frontend on the
GPU. Desktop Firefox was no guide: Playwright's Firefox build ran wasm on
its baseline compiler only (a float loop 14x slower than in Chromium, while
its JavaScript was faster), so neither the SIMD build nor other
optimization levels could be judged there. The phone's telemetry is the
measure.

⚙ → "Lighter tracking for slower phones" (Auto: on in Firefox) trades
accuracy for speed. It sets a coarser feature grid (a tenth of the frame's
short side: 36 px at 360 px, against 28), at most 3 solver iterations
(against 7), and the estimator on every other frame (`estimate_every` 2:
the IMU carries the pose to the frames between). Natively, on six iPhone
recordings at five time offsets (30 Hz) and ADVIO's four walks:

| | phone resets | landmarks in view | ms a frame | ADVIO mean ATE | resets | ms a frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| phone defaults | 15 | 67 | 9.3 | 2.59 m | 3 | 19.1 |
| grid 36 px | 20 | 39 | 6.2 | 2.69 m | 3 | 14.4 |
| grid 36 px, 3 iterations | 16 | 41 | 4.9 | 4.21 m | 5 | 11.8 |
| estimating every other frame | 14 | 51 | 5.8 | 4.23 m | 1 | 13.0 |
| grid 36 px, every other frame | 13 | 36 | 5.3 | 3.37 m | 0 | 13.6 |
| **light: grid 36 px, 3 iterations, every other frame** | 10 | 35 | 3.8 | 3.72 m | 4 | 8.8 |

The light setting costs 2.4x less a frame on the phone recordings (2.2x on
ADVIO), with fewer resets but fewer landmarks, and its walks end further
off (scale error 11% against 5%). The timings are from a shared, loaded
machine, so they are rough. Where the phone cannot keep up, frames are
dropped and the KLT has to bridge larger motions, so speed matters more
there than the solver's last iterations. If Firefox's 68–120 ms falls in
proportion, that is about 30–50 ms a frame: 20–30 fps while tracking, not
yet a steady 30. Firefox reports no phone model, so the page uses the
default 26 mm profile there.

## Results on ADVIO (iPhone 6s, browser-like input)

Full sequences, IMU white noise at 3x ADVIO's Kalibr values and bias
walks 10x below them (the phone defaults' noise), with the watchdog, the
phone defaults above, and each sequence's measured frame time offset
(`--td-ms`: -300, -300, -312, -328 ms). ATE is SE(3)-aligned to ADVIO's
ground truth. ARKit's own estimate over the same frames is shown for
reference. In parentheses: the EuRoC file's grid, baseline and keyframe
values, with the bias walks at 3x Kalibr like the white noise.

| Sequence | Path | Resets | Frames tracking | ATE | Scale | ARKit ATE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| advio-01 | 244 m | 1 (6) | 99% (97%) | 4.1 m (5.6 m) | 0.98 (0.76) | 2.5 m |
| advio-02 | 221 m | 0 (0) | 99% (92%) | 2.7 m (6.8 m) | 1.01 (1.14) | 2.6 m |
| advio-13 | 142 m | 1 (1) | 99% (98%) | 1.9 m (2.2 m) | 1.05 (1.07) | 1.3 m |
| advio-16 | 151 m | 0 (1) | 98% (94%) | 2.0 m (4.0 m) | 1.07 (1.04) | 1.2 m |

The mean ATE drops from 4.7 to 2.6 m, and advio-02 matches ARKit. Runs
are deterministic for a given thread count: the table is single-threaded.
advio-01 is chaotic: without the still start it ends at 5.4 m, or 3.8 m
with rayon's default threads, while the other three move by under 0.1 m.

Without the watchdog, three of the four diverge for good within 150 s. The
triggers were a near-static, low-parallax start, or a stretch with few
landmarks. After that, a runaway gyroscope or accelerometer bias absorbs
the visual residuals and the speed grows without bound. ADVIO's frame
timestamps run about 300 ms behind its IMU clock (`--td-ms`).

```bash
cargo run --release --example advio -- ~/datasets/advio/advio-02 --td-ms -300 --noise-scale 3 --bias-scale 0.1
```

Time per frame with the phone defaults, measured before upstream's faster
KLT frontend (#354):

| Build | ADVIO, 360 x 640 | iPhone recording, 360 x 480 |
| --- | ---: | ---: |
| Native, 1 thread (Ryzen 9 9950X) | 14–17 ms | 13–15 ms |
| wasm in Node, 1 thread | 37 ms | 26 ms |
| Chrome, 4 wasm threads | ~22 ms | |
| iPhone 16 Pro / 17 class, 3 wasm threads (28 px, 5 cm) | | 18 ms median |

#354 takes 20–26% off a frame in wasm (Node, three iPhone recordings:
24.2 → 18.0, 29.7 → 22.4 and 19.0 → 15.2 ms) and about 19% natively, with
the same poses to the last digit.

The Chrome figure is for the demo, which tracks every frame of its 30 fps
video. `web/node_replay.mjs` checks the wasm build against the native
replay: they end 1 mm apart after 4.6 m of advio-13, and 0.3 m apart after
12.5 m of the demo. They are not bit-identical because wasm uses Rust's
libm, and the difference grows with the number of landmarks.

Where the time went before #354, natively on one thread on two iPhone
recordings: the frontend took 7.4 ms a frame whatever the scene (temporal
KLT 3–5 ms, FAST replenishment 2.4–4.5 ms, the pyramid 0.1 ms), and the
estimator 3–9 ms, growing with the landmarks in view (most of it the per-landmark
reduction inside its 7 Levenberg-Marquardt iterations; up to 21 ms on a
keyframe with marginalization). On the phone a frame took 7–42 ms over a
70 s session, 18 ms typically, more with more landmarks; in its last
third frames were skipped. Three threads instead of one are 1.7x faster
natively.

For tracking at 60 fps:

- **Exact FAST rejection** from the four compass pixels took 9–18% off
  natively and 11% in wasm; upstream's faster frontend (#354) does the same
  and more.
- **Fewer iterations:** `vio_max_iterations` 3 instead of 7 takes 27% off
  and left 4 resets on the phone recordings instead of 9, but advio-02
  went from 2.65 m to 5.3 m (mean 3.4 m), so it stays at 7.
- **Not every frame:** on ADVIO, which is filmed at 60 fps, tracking every
  frame gave a mean ATE of 7.0 m and 13 resets against 2.65 m and 2 at
  30 fps; with the keyframe spacing and the window doubled to span the
  same time, 6.4 m and 6 resets. The cause was the IMU noise model (see
  "60 Hz"); with `vio_imu_noise_per_step` the page films and tracks every
  frame at 60 fps by default.
- **WebGPU** suits the frontend (pyramid, KLT and FAST are per-pixel and
  per-point work), not the estimator (small dense solves in a sequential
  loop). The frontend now runs there; see "The frontend on the GPU".

Five changes in `pipelines/basalt`. All are identical natively with the
pinned configuration, and the crate's tests pass unchanged.

- **Hash buckets:** the 64-bit libstdc++ bucket arithmetic is now width
  independent.
- **No environment:** wasm32 has no environment or process id, so the
  diagnostic probes skip them.
- **`fused_mul_add` (`src/fma.rs`):** WebAssembly has no scalar FMA, so
  each `f32::mul_add` was an out-of-line software `fmaf`, 40% of a frame.
  On wasm it is now an inline f64 multiply-add.
- **`vio_min_triangulation_dist`:** the VIO's landmark baseline gate was
  hard-coded at 5 cm. It now reads the configuration value, as upstream
  does (the pinned EuRoC file says 5 cm).
- **`vio_obs_std_dev`, `vio_obs_huber_thresh`:** the visual residuals'
  0.5 px standard deviation and 1 px Huber threshold were hard-coded. They
  now read the configuration (the pinned EuRoC file has the same values).

## The overlay, matched to the image

The tracker finishes a frame a frame or two after it is on screen, and
the video shows camera frames as they come, ahead of anything the page
draws: on an iPhone a frame reaches the page about 14 ms after capture,
and WebKit's frame callbacks give no display time (their
`expectedDisplayTime` is the capture time). So each overlay is drawn for
the image that will be on screen when it appears: captured one display
refresh after the draw, less the camera's latency to the page (both
measured as the page runs; ⚙ → "Overlay timing" shifts it by eye). The
pose is the last estimate carried to that time by the gyroscope
(bias-corrected; past the newest motion sample, its rate held) and by the
velocity, with the camera's offset from the IMU turned by the new
attitude. Drawing for the newest frame the page had seen left the overlay
a frame behind the video. The telemetry reports the latency, the refresh
and how far the overlay runs past the newest motion sample and estimate
(`overlay`). The tracked points come
from the older frame, so they are hidden by default; ⚙ → "Show tracked
points" draws them turned onto the frame on screen by the rotation in
between.

## Telemetry

The page reports what it sees to the server hosting it (`web/telemetry.js`,
`POST /telemetry`). `serve.py` appends each page load's events to
`telemetry/<session>.jsonl` and prints the important ones to its log. No
images are sent. The session id is shown on the start sheet, and
`?telemetry=0` turns reporting off. `?debug=1` shows the same snapshot on
screen.

- **Device:** the browser, phone model, cores and cross-origin isolation,
  whether it has WebGPU (and the adapter), the camera list and the chosen
  camera's settings, and whether points are tracked on the GPU.
- **Clocks:** the first motion event and video frames with their raw
  timestamps, and which clock each one ended up on.
- **Flow:** every 2 s, counters of frames grabbed, skipped, posted,
  processed and dropped. Also motion events received and accepted, how far
  the frames run ahead of the IMU, and the worker's own state (pending frame
  vs. newest IMU sample, last frame, queue). Also a recent frame's
  brightness and contrast (`frameLevel`: a blank or dark view tracks no
  points, which is not a tracking failure), the main thread's time to
  read a frame back, and on the GPU frontend the time to submit a frame,
  to wait for its points and to finish it.
- **Tracking:** status changes and watchdog resets (with the reason), and
  the time-sync estimate. That includes the measured camera-IMU rotation
  against the rig's.
- **Failures:** errors from the page and the worker (including wasm panics),
  and stalls: no result for 3 s, with the likely cause. A threaded worker
  that stops answering is replaced by the single-threaded build.

This found the first phone bug. WebKit (Safari, and Chrome on iOS) reports
`mediaTime` 0 for every camera frame, and the page skipped frames whose
`mediaTime` repeated, so it tracked only the first one. Frames are now
told apart by `presentedFrames`.

## IMU only

The **IMU only** button ignores the camera. The map (landmarks, cube)
freezes, and the camera pose comes from integrating the motion samples
from the last tracked state: the gyroscope for the attitude, and the
accelerometer less gravity for velocity and position, both with the
estimated biases removed. If the frozen points stay on their scene
features while the phone turns, the gyroscope axes, the camera-IMU
rotation, the focal length and the time offset all agree. Position drifts
within seconds, as a double-integrated phone accelerometer does (about
10 m in 5 s on the walking demo). The VIO keeps tracking in the
background. The status line shows how far the integrated pose has drifted
from it, and the telemetry logs that drift every second
(`imu-only-drift`).

## Recording and replaying a phone session

⚙ → Record captures what the page feeds the VIO: grey frames (every
camera frame, also those not tracked when filming at 60 fps), motion
samples, rig, device details and calibration, up to about 210 MB (40 s at
30 fps, 20 s at 60). The recording can be
downloaded, or uploaded to the server hosting the page (`recordings/`). The
upload goes in 4 MiB chunks. A failed chunk is retried, and a retry resumes
where the server's copy ends. The file stores the motion samples before
the frames, so a recording cut short still replays up to its last whole
frame. Replay it natively:

```bash
cargo run --release --example replay -- recordings/<id>.vrec [--td-ms 20] [--fx 300] [--noise-scale 2] \
    [--set config.vio_min_triangulation_dist=0.02]
```

Besides resets and timing, the replay reports how many landmarks stayed in
view, how often tracking held and why the frontend dropped tracks: with no
ground truth, those are what to tune a phone recording by. `--skip-s` and
`--max-s` replay a slice (a fresh start at any point),
`--no-still-start` starts without waiting for a still phone (in `advio`,
`--no-moving-start` starts at zero velocity when it never is),
`--no-still-hold` replays without the still hold, `--gpu`
tracks on the GPU, `--every 2` replays every other frame (a 60 fps
recording at 30 Hz) and `--estimate-every 2` runs the estimator on every
other frame.

## Limits

- **Experimental:** monocular-inertial is the port's experimental mode, and
  it is not upstream-tuned for phones.
- **Hold still, then move:** the estimator starts at rest, then needs
  sideways motion to triangulate landmarks and observe scale. Waving the
  phone through the start is the commonest failure (see "Still start").
- **Loops, not relocalization:** loop closure (above) corrects the map
  and the path drawn on it, not the pose the AR view and the VIO use, and
  only where a place is seen again from a similar angle. After a watchdog
  reset the trajectory continues from the last good pose; a lost phone is
  not relocalized against the map.
- **Browser IMU:** motion events arrive at about 60 Hz with jittery
  timestamps, one or two per frame (see "60 Hz"). Rolling shutter is not
  modelled.
- **No depth:** iPhone browsers expose neither ARKit's tracking nor the
  LiDAR or TrueDepth depth (no WebXR AR on iOS; the camera gives colour
  only). Android Chrome's WebXR does expose ARCore's pose and depth.
- **Phone profiles are approximate:** they are not per-unit calibrations.
  Lens distortion is assumed corrected by the phone's video pipeline.
