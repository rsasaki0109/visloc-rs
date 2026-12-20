# Detect, verify, measure: a four-stage object pipeline (plan)

**Status:**
- Phase 0 done: the current pipeline scored as a 3D detector on seven KITTI
  raw drives ([Phase 0 result](#phase-0-result)).
- Phase 1 in part: full boxes on the ground (`visloc_objects::ground_box`),
  with a stereo distance far away, are good for cars within 20 m and usable
  beyond ([Phase 1 result](#phase-1-result)); length is still short.
- Phase 2 tried, on hold: the verifier ties a score threshold on KITTI,
  because the tracks KITTI does not label are almost all real objects
  ([Phase 2 result](#phase-2-result)). On the way, riders are merged into
  cyclists and the evaluation runs on 19 drives
  ([Labels and riders](#labels-and-riders-19-drives)).
- Phases 3–6 not started.

## Goal

Find the objects along a camera's path, decide which are real and what they
are, and measure each one in metres, in four stages:

1. **Trajectory:** where the camera was, in metres.
2. **Candidates:** where there may be an object.
3. **Verification:** which candidates are real objects, and of which class.
4. **Structure:** each object's size, position, heading and speed.

The stages are the same for any class; only stage 4's measurements depend
on it. The first classes are road users (cars, vans, pedestrians,
cyclists), because KITTI raw has 3D ground truth for them. Trees come later
as one more class ([Phase 6](#phase-6-trees)).

## What exists

Most of stages 1 and 2, and part of stage 4, are in place
([`object_metric_slam_plan.md`](object_metric_slam_plan.md),
[`object_tracking.md`](object_tracking.md)):

| Stage | In the repository | Missing |
| --- | --- | --- |
| 1. Trajectory | Basalt VIO, mono or stereo + IMU, metric (KITTI: stereo + IMU ATE 0.16–1.9 m over 51–645 m) | – |
| 2. Candidates | YOLOX (ONNX) + ByteTrack, tracks placed on the ground or triangulated (`visloc_objects::{ground, metric}`); SAM 3 classes and instances voted into a splat (`docs/semantic_splat.md`) | Candidates scored as 3D detections |
| 3. Verification | – (a YOLOX track is taken at its class and score) | All of it |
| 4. Structure | Height (cars 6 %, pedestrians 4 % off with stereo + IMU), distance, speed; triangulated cars 10–25 % off in length and width | Length, width and heading of objects on the ground; a full 3D box |

## Data

- **KITTI raw** (CC BY-NC-SA 3.0): `scripts/run_kitti_objects_eval.sh`
  fetches a drive, converts it to EuRoC, runs YOLOX, the VIO and the object
  stage, and scores against the tracklets. Drives scored so far: 0084, 0022,
  0059, 0018, 0029, 0070, 0091, with about 130 matched objects (111 cars
  and vans, 18 pedestrians, stereo + IMU).
- **More drives for training:** the verifier needs more objects than that.
  KITTI raw has tracklets for most of its city and residential drives, and
  Phase 2 adds as many as it takes to reach a few thousand objects.
- **Licence:** a model trained on KITTI is non-commercial, as KITTI is.
  Fine for research and the published numbers; a commercial model needs
  other data. The detector stays Apache-2.0 (YOLOX); no Ultralytics models
  (AGPL-3.0).

## Phases

### Phase 0: score the pipeline as a 3D detector

Today's score covers only matched tracks. Before changing anything, score
the current pipeline as a 3D detector, so every later phase has a baseline.

- `scripts/evaluate_kitti_objects.py` gains, per class:
  - **precision:** tracks that match no tracklet are false positives;
  - **recall:** tracklets in view for at least N frames that no track
    matches are misses;
  - for matches: centre error, length, width and height error, heading
    error, and bird's-eye-view IoU.
- Run it on the seven drives, for stereo + IMU and the OXTS poses.
- CPU only.

#### Phase 0 result

`scripts/run_kitti_objects_eval.sh` on 0084, 0022, 0059 (from frame 245),
0018 (170), 0029 (255), 0070 and 0091, then
`scripts/summarize_kitti_objects.py WORK/summary_{mono,stereo,gt}.csv`. The
whole run takes about ten minutes on four CPU cores (YOLOX-S on the CPU
included). "Seen well" is at least 5 frames with a box 25 px tall or more,
40 m away at most, occlusion 0 or 1. Mono + IMU leaves out 0091, whose
moving start breaks its scale.

| Poses | Class | Objects | Precision | Tracklets seen well | Recall | 2D recall | Position error: median / p90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stereo + IMU | car | 112 | 99 % | 122 | 86 % | 93 % | 1.58 / 8.14 m |
| | pedestrian | 26 | 69 % | 54 | 33 % | 52 % | 0.83 / 1.97 m |
| | cyclist | 2 | 0 % | 11 | 0 % | 36 % | – |
| OXTS | car | 112 | 99 % | 122 | 86 % | 93 % | 1.41 / 7.24 m |
| | pedestrian | 26 | 69 % | 54 | 33 % | 52 % | 0.56 / 1.03 m |
| Mono + IMU | car | 111 | 99 % | 120 | 86 % | 94 % | 2.95 / 8.65 m |

- **Position** is measured where ground contact looks: in each frame, the
  contact point against the point of the tracklet's footprint nearest the
  camera. The run's trajectory is aligned to the ground truth over the
  object's frames and 5 s around them (SE(3)), so drift since the start
  does not count.
- **Precision is already high for cars (99 %).** The ground stage keeps
  only tracks that hold up, so the losses are in **recall**:
  - **Cars:** 86 %. The 2D tracker finds 93 %; the ground stage drops the
    rest.
  - **Pedestrians:** 33 %. The detector and tracker find only 52 %, and the
    ground stage keeps two thirds of those.
  - **Cyclists:** none. YOLOX boxes the bicycle, KITTI the rider and the
    bicycle, so the boxes do not overlap enough to match.
- **Trucks** are left out of the table: two tracklets in all seven drives.
  YOLOX's "truck" boxes mostly match KITTI's vans.
- **The triangulated (static) boxes** have a median bird's-eye-view IoU of
  0.40 (stereo + IMU, 25 boxes; 8 at 0.5 or more) and 0.44 (OXTS, 13), and a
  heading error of 12–18 degrees. Only the faces the camera sees are
  tracked, so the boxes come out short.

**What it changes in the plan:**
- Phase 2's verifier has few false positives to remove at today's
  thresholds. Its use is to let the earlier stages keep more: a lower
  detector score and a looser ground stage raise recall, and the verifier
  holds precision.
- Cyclists need a person and a bicycle merged into one rider box before
  they can be scored.
- Phase 1's target for cars: a near-edge position error below today's
  1.4 m median with the OXTS poses, and a BEV IoU above 0.44.

### Phase 1: full boxes on the ground

Ground contact gives height and distance, not length, width or heading.
Fit an upright box (`UprightBox`) to each track on the ground:

- the box stands on the ground found along the path (`PathGround`);
- projected into each frame, it should fit that frame's 2D box; the fit
  over all frames gives length, width and heading;
- the heading is also constrained by the track's motion when it moves, and
  the size by the class's priors (`plausible_size`) when the views are too
  few.
- **Measure:** length, width, heading and BEV IoU against Phase 0, on the
  same drives. **Done when** cars' length and width are within 10 %
  (today's triangulated boxes: 10–25 %).

#### Phase 1 result

`fit_ground_box` (`pipelines/objects/src/ground_box.rs`) fits an upright box
standing on the ground found for the track:

- **The fit:** each frame's 2D box gives four planes through the camera, one
  per edge. The box is moved until its outermost corner lies on each plane,
  in angles, with Huber weights (Levenberg-Marquardt, numerical Jacobian).
  The fitted values are the centre, heading and size, and for a moving
  track a constant velocity. A still track is started at four headings and
  keeps the best fit.
- **The size prior** (log-normal per side) decides the sides the views do
  not show, such as a car's length seen only from behind.
- **The outline:** YOLOX's boxes hug a car's silhouette, which is smaller
  than KITTI's cuboid. With the whole cuboid projected, near cars came out
  0.70–0.84 of their length (per drive), 0.95 of their width and 0.9 of
  their height. The fit therefore projects a car's cuboid at (0.78, 0.95,
  0.90) of its size and reports the full box. These constants were measured
  on the same drives they are scored on.

`objects_metric_offline` writes the box in `ground_objects.csv` (`box_*`),
and `evaluate_kitti_objects.py` scores it against the tracklet at the box's
time. Cars, by their distance (near edge, at the box's time):

| Poses | Cars | BEV IoU: median | IoU >= 0.5 | Centre error | Length (signed) / width / height error | Heading error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stereo + IMU | within 20 m (73) | 0.47 | 32 | 0.60 m | −17 % / 0 % / +2 % | 11 deg |
| | beyond 20 m (41) | 0.00 | 7 | 4.05 m | −3 % / +1 % / −7 % | 18 deg |
| OXTS | within 20 m (73) | 0.50 | 37 | 0.60 m | −12 % / 0 % / +1 % | 11 deg |
| | beyond 20 m (41) | 0.00 | 5 | 3.58 m | +4 % / +4 % / −3 % | 9 deg |

For comparison, the triangulated (static) boxes of Phase 0: median IoU 0.40
(stereo + IMU, 25 boxes) and 0.44 (OXTS, 13).

- **Within 20 m** the boxes meet the target: median IoU 0.47–0.50 against
  0.44, half of them at 0.5 or more, for almost every car rather than the
  few that can be triangulated. Width and height are right to a few
  percent; length is still 12–17 % short.
- **Beyond 20 m** they do not. The distance comes from where the box's
  bottom edge meets the ground, and there a pixel moves the foot by about
  `d² / (f h)`: 0.8 m at 30 m for KITTI's camera (f = 721 px, h = 1.65 m).
  The centres land 3.6–4 m off, and the boxes miss.
- **Pedestrians:** centre 0.7 m off, height within 5 %, but a heading error
  of 40–50 degrees. A person's footprint is nearly square, so its heading
  is not defined by a 2D box. With footprints 0.6–0.8 m across, IoU is
  near 0.

#### Stereo distance

KITTI is stereo, so the box's distance can be measured on the object
itself (`visloc_objects::stereo`, `objects_metric_offline --stereo`):

- **Disparity:** points on a 2 px grid in the middle of the 2D box (25–75 %
  of its width, 40–85 % of its height: the body, away from the outline and
  below a car's windows) are matched along the epipolar line. Matching is
  9 x 9 SAD, with a texture floor, a uniqueness test (best below 0.85 of
  the next best) and a sub-pixel parabola. The box's disparity is the
  median, given 12 matches or more.
- **In the fit:** each frame with a disparity adds one residual. It is the
  distance along the ray through the sampled point to where it first meets
  the box, minus `f b / d` along that ray, over
  `σ = z² / (f b) · 0.25 px + 0.2 m` (Huber, like the edges). The fit also
  starts from the measured surface instead of the ground contact.

The same drives and boxes as above (the mono run has no stereo pair):

| Poses | Cars | BEV IoU: median | IoU >= 0.5 | Centre error | Length (signed) | Heading error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stereo + IMU | within 20 m (73) | 0.49 | 34 | 0.49 m | −14 % | 11 deg |
| | beyond 20 m (41) | 0.23 | 7 | 1.22 m | −8 % | 18 deg |
| OXTS | within 20 m (73) | 0.55 | 42 | 0.46 m | −6 % | 11 deg |
| | beyond 20 m (41) | 0.36 | 16 | 0.97 m | +3 % | 15 deg |

- **Beyond 20 m** the centre error falls from about 4 m to about 1 m, and
  the boxes overlap the tracklets (median IoU 0.23–0.36 against 0).
- **Within 20 m** it helps too: centre 0.6 m → 0.5 m.
- Over all cars (stereo + IMU, 114): median IoU 0.34 → 0.44, centre error
  0.82 m → 0.59 m. Pedestrians: centre 0.72 m → 0.44 m; heading is still
  undefined.
- What is left: OXTS poses beat the VIO's beyond 20 m (IoU 0.36 against
  0.23), so part of the far error is the trajectory. And the length is
  still short for near cars.

### Phase 2: the verifier

A small MLP that takes one 3D track and returns "real object of class c" or
"not an object".

- **Features**, per track: the detector's scores (mean, max), class, number
  of frames, distance, height above the ground, the Phase 1 box's size and
  its fit residual against the 2D boxes, speed and the still test.
  Appearance (an image embedding of the crops) later.
- **Labels:** from the Phase 0 matching: matched tracks take the tracklet's
  class, the rest are negatives.
- **Training:** in Rust, no new dependencies (a two-layer MLP is small
  enough to write and test here). Split by drive (leave one drive out),
  never by frame, so the test drives are unseen.
- **Measure:** precision and recall against the baseline of a threshold on
  the YOLOX score. **Done when** it beats that baseline's F1 on held-out
  drives.

#### Phase 2 result

What was built:
- `visloc_objects::verifier`: the MLP. It has one `tanh` hidden layer and
  a sigmoid output, trained with full-batch Adam, balanced classes and
  seeded weights.
- `objects_verifier_eval`: leave one drive out. On the other drives, the
  baseline picks its score threshold and the verifier its network and
  threshold, each for the best F1; both are then scored on the drive left
  out.
- Candidates that include false ones:
  - `yolox_track_demo --track-score 0.2` starts tracks from weaker
    detections;
  - `objects_metric_offline --min-ground-score 0.1` places them;
  - `evaluate_kitti_objects.py --candidates` writes each one's features and
    label.

On ten drives (291 candidates, 51 matching no tracklet), stereo + IMU:

| | Precision / recall / F1 |
| --- | ---: |
| Score threshold | 85 % / 97 % / 0.90 |
| Verifier (16 hidden, 2000 steps) | 88 % / 83 % / 0.85 |
| Verifier (2–8 hidden, 300 steps, more weight decay) | 87 % / 93 % / 0.90 |

The verifier ties the baseline at best. The reason is in the "negatives":
**looked at, nearly all of them are real objects** that the evaluation does
not count. They fall into these kinds:
- parked cars in rows, and cars more than 70 m away, that KITTI did not
  label;
- people on bicycles, boxed by YOLOX as "person", while KITTI calls them
  cyclists;
- people sitting down: KITTI's type `Person_(sitting)` never matched,
  because of a bug in the evaluation, now fixed;
- a few boxes over two cars at once.

So YOLOX, the tracker and the ground stage leave almost no false objects
on KITTI, and the labels cannot teach a verifier what one looks like.
Phase 2 waits for candidates that do make mistakes. Two sources would:
- a detector-free candidate search (clusters of 3D points, as the tree
  pipeline does);
- scenes the detector was not trained for.

#### Labels and riders (19 drives)

Fixes from looking at the "negatives":
- **Riders:** `visloc_objects::riders` pairs a person's track with a
  bicycle's or motorcycle's track when the vehicle's box sits under the
  person's. That has to hold in half the frames of the shorter track, and
  in three at least. `objects_metric_offline` replaces the pair by one
  track of the vehicle's class, with the union of the boxes, so the
  cyclist stands on its wheels. It writes the boxes it used to
  `boxes_merged.csv`, and the evaluation matches those.
- **Seated people** match KITTI's `Person (sitting)`.
- **Short tracks:** of the cars found in 2D but not placed, 118 of 122 had
  less than a second of usable boxes. The minimum is now 0.5 s
  (`--min-ground-seconds`).

The evaluation now runs on 19 drives: the seven above and 0001, 0005, 0009,
0011, 0014, 0015, 0019, 0020, 0035, 0036, 0039 and 0051 (from frame 207).
0093 has no tracklets. Stereo + IMU, before → after the fixes:

| Class | Objects | Precision | Recall | 2D recall | Position error: median |
| --- | ---: | ---: | ---: | ---: | ---: |
| car | 377 → 438 | 95 % → 95 % | 75 % → 83 % | 89 % | 1.94 → 2.04 m |
| pedestrian | 33 → 41 | 64 % → 71 % | 30 % → 39 % | 54 % → 52 % | 0.97 m |
| cyclist | 10 → 22 | 10 % → 36 % | 4 % → 29 % | 36 % → 39 % | 2.95 m |

Over the 19 drives, the cars' ground boxes have a median BEV IoU of 0.37
(stereo + IMU, 431 boxes, 113 at 0.5 or more) and 0.45 (OXTS, 428), with a
centre error of 0.84 m and 0.67 m.
- The cars' 5 % "false" objects are real cars that KITTI leaves out (see
  above).
- The remaining losses are in 2D: the detector and tracker find 52 % of
  the pedestrians and 39 % of the cyclists.

#### Tiled detection

The remaining losses are in 2D, and the reason is the input size. YOLOX-S
takes 640 x 640, so a KITTI frame (1242 x 375) goes in at about half size,
and 70 % of the input is padding. `visloc_objects::TiledDetector`
(`yolox_track_demo --tiles 2`) also runs the detector on two vertical
strips, which overlap by 20 % and each go in at nearly full size. The
boxes are then merged:
- a strip's box that touches a cut between strips is dropped;
- the rest go through per-class NMS together with the whole image's boxes.

19 drives, stereo + IMU, one pass → with two strips:

| Class | Precision (as scored) | Recall | 2D recall |
| --- | ---: | ---: | ---: |
| car | 95 % → 79 % | 83 % → 87 % | 89 % → 91 % |
| pedestrian | 71 % → 55 % | 39 % → 51 % | 52 % → 61 % |
| cyclist | 36 % → 35 % | 29 % → 46 % | 39 % → 46 % |

- **Recall** rises most where it was lowest: pedestrians +12 points,
  cyclists +17.
- **The fall in precision is mostly unlabelled objects.** Most of the new
  "false" cars are more than 40 m away (75 of 146 beyond 40 m, against 7 of
  35 with one pass), where KITTI stops labelling. A sample of 24 "false"
  objects within 40 m, looked at, are mostly real: parked rows and people
  on the pavement. A few are true errors:
  - a box over two cars;
  - a dark patch;
  - riders whose bicycle or scooter was not detected, so they stay
    "person".
- **Cost:** three detector runs per frame. Detection takes 213 ms per frame
  against 83 ms on four CPU cores.
- The cars' box IoU falls (median 0.37 → 0.29), probably because more
  far cars are matched.

`--tiles` stays off by default; it suits offline runs that want recall.

#### Where the people are lost

After the riders, the 0.5 s floor and the tiles, pedestrians and cyclists
are still found less than half the time without tiles. Each tracklet seen
well that the pipeline misses (OXTS poses, no tiles) was put down to the
first stage that loses it:

| Cause | Cyclists (20 missed) | Pedestrians (42 missed) |
| --- | ---: | ---: |
| No YOLOX box over it in any frame | 10 | 14 |
| Boxed in only a few of its frames (1–4 of 6–48) | 3 | 27 |
| Placed on the ground as "person": a class error | 5 | 0 |
| Other | 2 | 1 |

- The losses are in detection, not in the stages after it. Linking broken
  2D tracks would recover one pedestrian. A rider's footprint does not
  tell a cyclist from a walker (median 1.04 m against 0.88 m, widely
  overlapping); speed does better (3.6 m/s against at most about 2 m/s),
  but would fix about two cyclists.
- Most of the missed pedestrians are in drive 0091, a crowded street:
  people in groups, partly hidden or small.

So the detector's settings were compared on the per-frame coverage: the
share of tracklet frames (box 25 px or taller, within 40 m, occlusion at
most 1) that a box of a compatible class covers with IoU 0.5 or more.
Then the full pipeline was scored on each (19 drives, stereo + IMU).

| Detector | Per-frame coverage: car / pedestrian / cyclist | Unmatched road-user boxes per frame | Precision (as scored): car / pedestrian / cyclist | Recall: car / pedestrian / cyclist |
| --- | ---: | ---: | ---: | ---: |
| One pass | 68 / 35 / 16 % | 0.43 | 95 / 71 / 36 % | 83 / 39 / 29 % |
| `--tiles 2` | 76 / 61 / 35 % | 1.32 | 79 / 55 / 35 % | 87 / 51 / 46 % |
| `--tiles 2 --track-score 0.3` | 77 / 64 / 38 % | 2.11 | 72 / 47 / 32 % | 88 / 46 / 43 % |
| `--tiles 3` | 77 / 68 / 38 % | 1.96 | 70 / 51 / 29 % | 88 / 58 / 50 % |

- Three strips find the most: pedestrians 58 %, cyclists 50 %. Each strip
  goes in at about 1.5 times the size.
- Lowering the tracker's score threshold adds boxes, but not found
  objects, and the pipeline loses recall: the extra low-score tracks
  break or take over the good ones.
- The precision falls with every step, and not only far away. Within 20 m,
  the cars' precision goes 97 → 90 → 88 % and the pedestrians' 70 → 60
  → 54 % (one pass → two strips → three).
- So the detector is the limit, and YOLOX-S on a CPU is near the end of
  what its settings give. A larger model is the next step, on a GPU.
  `scripts/run_kitti_objects_eval.sh` now takes `TILES=N` to pick the
  trade-off.

#### Speed from stereo

A pedestrian's speed was as likely wrong as right. Against the tracklets,
the median error was about 1 m/s, and "moving" agreed with the truth for
half the people. The OXTS poses did no better, so the noise was in the
feet, not the trajectory: a person's box changes at every step, and the
foot moves with its bottom edge.
`summarize_ground_track_with_ranges` therefore fits the velocity to the
stereo points of the box (`RangeSample`, the same distances as the box
fit) when there are three or more over `min_seconds`. Each point counts
with its range noise along the ray. The size and the path still come from
the feet.

19 drives, matched objects, error against the tracklet's speed:

| Poses | Class | Speed error: median / p90 | "Moving" right |
| --- | --- | ---: | ---: |
| Stereo + IMU | pedestrian (28) | 0.97 → 0.14 / 2.55 → 1.22 m/s | 14 → 17 of 28 |
| | car (414) | 0.31 → 0.15 / 5.59 → 2.43 m/s | 294 → 349 of 414 |
| OXTS | pedestrian (28) | 1.04 → 0.15 / 2.29 → 1.22 m/s | 9 → 17 of 28 |
| | car (412) | 0.36 → 0.15 / 4.88 → 2.32 m/s | 288 → 339 of 412 |

("Moving" right: estimated moving where the tracklet moves faster than
0.5 m/s, still where it does not.)
- The boxes gain a little: for cars, centre error 0.84 → 0.80 m and BEV
  IoU at 0.5 or more 113 → 121. For pedestrians with the OXTS poses, the
  centre error falls 0.32 → 0.22 m.
- Telling a rider from a walker by speed does not work yet. Two of the
  five people over KITTI cyclists move at 3.5–3.9 m/s, but a few people
  over pedestrians still come out at 6–17 m/s: tracks that jumped to a
  vehicle, or boxes of a passer-by.

#### Candidates without a detector

The tree pipeline finds candidates in the geometry alone and leaves the
naming to a verifier. `visloc_objects::obstacles` does the same for road
users. Stereo disparity on a 4-pixel grid (SAD, uniqueness, subpixel)
gives 3D points out to 30 m. RANSAC fits the ground plane under the
camera. The points 0.3–3 m above it go into a 0.25 m bird's-eye grid,
whose 8-connected cells become clusters. Each cluster gets a box on the
ground from PCA (5–95 % percentiles). `obstacles_offline` writes them per
frame; `evaluate_kitti_obstacles.py` matches them to the tracklets in
the same frame (a centre inside the other footprint grown by 0.5 m,
within 25 m, occlusion at most 1).

18 drives with OXTS poses, every second frame (2,924 frames), per-frame
recall of the tracklets:

| Car | Van | Truck | Cyclist | Pedestrian | Person (sitting) | Misc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 84 % | 89 % | 86 % | 88 % | 70 % | 68 % | 65 % |

There are 9.8 candidates a frame, of which 16 % lie on a tracklet; the
rest are walls, poles, parked rows KITTI leaves unlabelled, and trees.
It takes 172 ms a frame on 4 threads.

`objects_verifier_eval --obstacles` trains the Phase 2 verifier on them,
leaving one drive out (29,064 candidates, 4,538 real). The baseline
thresholds the number of points.

| Features | P / R / F1 |
| --- | ---: |
| Points threshold (baseline) | 22 % / 63 % / 0.33 |
| Verifier, geometry (size, points, distance, density, shape) | 54 % / 64 % / 0.58 |
| Verifier, geometry + YOLOX overlap (IoU, score, class) | 65 % / 74 % / 0.69 |
| YOLOX overlap alone (IoU > 0.24, tuned on all drives) | 64 % / 74 % / 0.69 |

- Unlike on YOLOX's own candidates, the verifier beats its baseline here:
  geometry alone separates road users from the background at F1 0.58.
- With the detector's overlap (`obstacles_offline --boxes`, each box
  projected into the image), the verifier reaches F1 0.69, but the
  overlap alone does as well. Once the detector has spoken, size and
  point count add nothing on top of it.
- So the two searches share their mistakes rather than cancel them. Of
  the real candidates, 92 % touch a YOLOX box (IoU > 0); of the others,
  33 %. The unlabelled objects that limit the precision are seen by both.
  What the detector-free search adds is recall where the detector is
  blind (8 % of the real candidates have no box at all) and a class-free
  path for objects YOLOX does not name, which is the Phase 3 and Phase 6
  case.

#### Tracking the candidates

A wall seen from a moving car changes shape from frame to frame; a car
does not. `track_obstacles` links the boxes on the ground: each track
predicts its centre at constant velocity, and boxes take the nearest
prediction within 2 m, closest pairs first. A track ends after 0.6 s
unseen. `obstacles_offline` writes the `track_id`, and the verifier adds
features of the whole track to each candidate: its length in frames and
seconds, the spread of ln length, width and height, its speed, and how
often and how well YOLOX overlapped it. (They use the track's later
frames, so this is an offline verifier.)

The 29,064 candidates form 7,129 tracks, 4.1 frames long on average (6.1
for tracks that touch a tracklet); 89 % of the tracks are all real or all
not.

| Features | P / R / F1 |
| --- | ---: |
| Geometry | 54 % / 64 % / 0.58 |
| Geometry + track | 59 % / 64 % / 0.61 |
| Geometry + YOLOX overlap | 65 % / 74 % / 0.69 |
| Geometry + YOLOX overlap + track | 66 % / 76 % / 0.71 |
| Track-mean YOLOX IoU alone (> 0.22, tuned on all drives) | 60 % / 80 % / 0.69 |

- The track lifts both verifiers a little, and with it the verifier now
  beats the detector overlap alone, frame or track.
- The tracks are short, because every second frame is used and the
  clusters split and merge; longer tracks are where more is to be had.
- Where YOLOX saw nothing (IoU 0: 16,905 candidates, 363 real), the
  verifier keeps 173, of which 94 are real: 43 cyclists, 20 pedestrians,
  18 vans and 12 cars. These are the classes YOLOX misses most, so the
  detector-free search adds recall where the detector is weakest, at
  about one wrong box for each right one.
  (`objects_verifier_eval --predictions` writes the held-out verdicts.)

#### Adding the obstacle tracks to the pipeline

Does that recall reach the end of the pipeline?
`scripts/evaluate_kitti_obstacle_fusion.py` adds to the YOLOX pipeline's objects (OXTS poses, no tiles) each obstacle
track that the verifier accepts in half its frames and that is not within
3 m of one of the pipeline's own objects. Its class is the detector class
it overlaps most (a "person" 1.2 m long or more is a cyclist), or else a
size rule. It is scored like the pipeline's objects: right if it lies on a
tracklet of a compatible type in half its frames, and recall over the
tracklets seen well (19 drives; the obstacles cover 18).

| Class | Tracklets | Pipeline: P / R | Added, tracks ≥ 2 frames (right) | Fused: P / R | Added, ≥ 4 frames (right) | Fused: P / R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| car | 458 | 94 % / 82 % | 198 (98) | 80 % / 85 % | 116 (64) | 86 % / 84 % |
| pedestrian | 69 | 71 % / 39 % | 7 (1) | 62 % / 41 % | 7 (1) | 62 % / 41 % |
| cyclist | 28 | 36 % / 29 % | 5 (1) | 33 % / 29 % | 2 (1) | 38 % / 29 % |
| truck | 9 | 65 % / 67 % | 19 (6) | 55 % / 67 % | 13 (5) | 59 % / 67 % |

- It does not pay. Cars gain 2–3 points of recall for 8–14 points of
  precision, and pedestrians and cyclists gain next to nothing. Tiled
  detection (car 87 %, pedestrian 51 %, cyclist 46 % recall) remains the
  better way to recall more.
- The people the pipeline misses are mostly not people YOLOX failed to
  see. Accepted obstacle tracks lie on only 2 of the 42 pedestrians it
  misses. On the missed cyclists, the obstacle track sits on a YOLOX
  "person" whose rider was not merged with a bike, so it is dropped as a
  duplicate: the error is the class, not the detection.
- Many "right" additions repeat a tracklet the pipeline already found,
  from a split track or a box whose foot is more than 3 m from the centre.
- So the detector-free search stays a candidate source for what YOLOX does
  not name (Phase 3, Phase 6), not a patch for its road users.

### Phase 3: more classes

YOLOX's 80 COCO classes, and SAM 3's open vocabulary through the splat
voting, give candidates for poles, signs, benches and the like. KITTI has
no 3D ground truth for them, so these are checked by eye. Their structure
is the Phase 1 box, or a class-specific measurement where one matters.

### Phase 4: real time

Run the four stages as the frames come: the VIO already does; the detector
and tracker per frame; the box fit and the verifier per track, updated as
it grows. Needs a GPU for the detector. **Measure:** latency per frame and
the same scores as offline.

**First step, done: the CPU stages.** `obstacles_offline` now prints the
mean milliseconds per frame of each stage. On KITTI 06 (every 10th frame,
one thread, release build) the stereo matching took most of the time:

| Stage | Before | After |
| --- | ---: | ---: |
| disparity | 149.1 ms | 29.3 ms |
| trunk width | 66.8 ms | 19.7 ms |
| look | 6.1 ms | 6.1 ms |
| load | 3.7 ms | 3.7 ms |
| all | 227 ms | 59 ms |

The window cost was summed one disparity at a time; now each window pixel
is compared with a run of the other row for all disparities at once, which
the compiler vectorises, in 16-bit sums when the window is small enough
(`stereo::sad_costs`). The same costs come out: the `obstacles.csv` written
is byte for byte the one written before. With `--scan-candidates` the frame
goes from 582 to 167 ms (the breast-height scan now 99 ms). At 59 ms one
thread keeps up with KITTI's 10 Hz camera; the detector still needs a GPU.

**Second step, done: the breast-height scan.** The scan matches every
column of a band of rows, so the window costs are now built once per row
(`stereo::RowCosts`: column sums, then sums of shifted column sums, in
16-bit lanes) rather than per point, and the texture test reads rows
instead of single pixels. Same machine, same settings, before and after
(the machine was faster than the one of the first step):

| Stage | Before | After |
| --- | ---: | ---: |
| disparity | 29.0 ms | 21.0 ms |
| breast-height scan | 98.1 ms | 42.3 ms |
| trunk width (with the scan's candidates) | 28.2 ms | 17.2 ms |
| all, without `--scan-candidates` | 59 ms | 43 ms |
| all, with `--scan-candidates` | 166 ms | 91 ms |

Both `obstacles.csv` files are byte for byte the ones written before, and a
test checks the row costs against the point costs. With the scan, one
thread now keeps up with the 10 Hz camera too. The disparity grid samples
every few pixels, where per-row costs would not save work, so it keeps the
point costs.

**Third step, done: the verifier while the track grows.** Offline, a
candidate's track features (length, size spread, speed, canopy, trunk
widths along the track) use the whole track, later frames too.
`objects_verifier_eval --causal` gives each candidate only the track up to
its own frame, as a verifier that runs as the frames come would see it,
and trains on the same. SemanticKITTI, `lm7` candidates (trunk width and
appearance, no HOG), leave one drive out, 3 seeds, drives 06, 07 and 09;
the candidates come every 0.2 s:

| Real type | Verifier | F1 | Landmark-frame recall | Precision | Landmarks ever accepted | First accepted after first seen: median, 75th percentile |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| tree | offline | 0.62 | 60 % | 65 % | 75 % | 0.0 s, 0.6 s |
| tree | online | 0.61 | 61 % | 62 % | 78 % | 0.2 s, 0.6 s |
| pole | offline | 0.50 | 38 % | 50 % | 64 % | 0.0 s, 0.6 s |
| pole | online | 0.47 | 35 % | 48 % | 67 % | 0.2 s, 0.6 s |

Run online, the verifier loses little: a tree is accepted one frame later
at the median, and half of them on first sight (58 % offline). The
tracker (`track_obstacles`) already links each frame to the ones before it
only, so with the stereo stages above at 43-91 ms a frame, the obstacle
chain has no part that waits for later frames. The detector still needs a
GPU; these obstacle candidates do not use it.

### Phase 5: demo

The KITTI GIF of `object_tracking.md`, with the verified objects' boxes,
their class and measurements, and the rejected candidates greyed out.

**Done for trees and poles.** `scripts/render_landmarks_gif.py` draws one
SemanticKITTI drive with the stereo obstacle candidates and the online
verifier's verdicts (`objects_verifier_eval --causal`, one run per type):

- **Top:** cam0 with every candidate box. An accepted one is coloured by
  its type (the trunk's width at breast height on a tree, when found); a
  rejected one is thin and grey.
- **Bottom left:** a top view that follows the camera, heading up: the
  labelled landmarks as hollow rings, this frame's candidates as dots.
- **Bottom right:** the stretch of the drive, with every candidate accepted
  so far over the labelled landmarks.

```bash
python3 scripts/render_landmarks_gif.py --euroc WORK/06/euroc \
    --candidates lm7_candidates.csv --drive 06 \
    --verdicts tree=tree_causal.csv pole=pole_causal.csv \
    --landmarks WORK/06/landmarks.csv --width 720 --seconds 24 \
    --out landmarks_06.gif
```

On drive 06 (the first 24 s, 116 frames, 8.9 MB; one seed) the street
trees along the verge are accepted frame after frame: 210 tree candidates
accepted right, 89 wrong (71 on no landmark, 16 on poles) and 56 missed.
Poles fare worse: 89 right, 104 wrong (92 on no landmark, such as the
scaffolding at 4 s) and 60 missed. The GIF is not in the
repository: the labels are SemanticKITTI's (CC BY-NC-SA 4.0).

### Phase 6: trees

The same stages on FoMo's forest loops (`docs/fomo_forest.md`), where the
VIO already runs in four seasons. Stage 4 for a tree: trunk diameter at
breast height (a circle fitted to the trunk's points at 1.3 m), height and
crown. Needs ground truth for trees, which FoMo does not have.

#### Ground truth from SemanticKITTI

SemanticKITTI labels every velodyne point of the KITTI odometry sequences,
with classes for tree trunks, poles and traffic signs, and the sequences
are cut from KITTI raw drives, so the stereo pair, the OXTS poses and
`kitti_raw_to_euroc.py` all apply. `scripts/semantic_kitti_landmarks.py`
turns the labels into landmarks in `gt_imu.tum`'s frame:
- the points of each class, from every fifth scan within 30 m, go to the
  world frame and are grouped in a 0.3 m bird's-eye grid;
- a group of 30 points or more, seen in two scans or more, is a landmark;
- a tree also gets a trunk diameter at breast height (a circle fitted to
  the trunk points 1.0–1.6 m above the ground), a height and a crown width
  from the vegetation points around it.

The height is a lower bound: the HDL-64 looks at most 2 degrees up, so it
misses the tops of near trees (median 3.2 m on sequence 07). The crown
width takes in hedges and neighbouring crowns. The trunk diameter is
fitted to the one side the scanner sees (median 0.34 m where the fit
holds, 26 of 49 trees).

`scripts/evaluate_kitti_landmarks.py` scores the detector-free candidates
of `obstacles_offline` against them, frame by frame. A landmark 3–25 m
ahead, within 38 degrees of the heading, is found when a candidate's
footprint, grown by 0.5 m, holds it. Each candidate takes the kind of the
landmark it holds, as labels for the verifier. Three sequences, OXTS poses,
every second frame:

| Sequence (raw drive) | Trees: frames found / landmarks found | Poles | Signs | Candidates per frame, on a landmark |
| --- | ---: | ---: | ---: | ---: |
| 06 (`2011_09_30_drive_0020`) | 90 % / 81 of 82 | 74 % / 82 of 95 | 71 % / 31 of 34 | 12.1, 32 % |
| 07 (`2011_09_30_drive_0027`) | 70 % / 27 of 37 | 79 % / 44 of 57 | 79 % / 17 of 22 | 17.3, 12 % |
| 09 (`2011_09_30_drive_0033`) | 56 % / 77 of 152 | 65 % / 97 of 131 | 66 % / 27 of 40 | 13.0, 14 % |

(A landmark is found when it is found in half the frames it is seen.)
Sequence 09 is hilly and wooded; its trees stand in rows and thickets.

The Phase 2 verifier, trained on two sequences and tested on the third
(`objects_verifier_eval --obstacles --real-type tree`), against a
threshold on the number of points:

| Real type | Candidates real | Points threshold: P / R / F1 | Verifier: P / R / F1 |
| --- | ---: | ---: | ---: |
| tree | 2,217 of 26,413 | 12 % / 56 % / 0.20 | 48 % / 46 % / 0.47 |
| pole | 2,112 | 9 % / 74 % / 0.16 | 36 % / 32 % / 0.34 |
| sign | 406 | 2 % / 27 % / 0.04 | 3 % / 8 % / 0.04 |

- The search finds most trees and poles, and the verifier picks out trees
  at more than twice the baseline's F1, with the road users' features
  alone.
- Those features stop at 3 m: the clustering keeps the points 0.3–3 m
  above the ground, so a trunk and a pole look alike, and a sign on its
  pole is the pole. The canopy above a trunk is the next feature.

#### The canopy

`visloc_objects::canopy` sums up the stereo points 3–12 m above the ground
whose ground position falls within 1.5 m of a candidate's footprint: how
many, the highest, and how far they spread from the centre.
`obstacles_offline` writes them (`canopy_points`, `canopy_top`,
`canopy_radius`), and the verifier takes them, with the track's mean and
largest ln(1 + points).

The camera sees little of a near tree's crown: its view ends about 14.6
degrees up, 2.6 m above the camera at 10 m. Still, 97 % of the tree
candidates have points over them (median 215), against 79–91 % of the
others (median 29–54).

Verifier F1, leave one sequence out, mean of five seeds (the seed alone
moves it by up to 0.04):

| Real type | Without canopy | With canopy |
| --- | ---: | ---: |
| tree | 0.45 (0.44–0.46) | 0.50 (0.48–0.52) |
| pole | 0.32 (0.30–0.33) | 0.42 (0.41–0.44) |
| sign | 0.02 | 0.05 |

- The canopy helps, poles most: it tells a bare pole from a trunk.
- Trees gain less than the medians promise. Many unlabelled candidates
  stand under trees too: bushes and hedges below a crown, and trunks
  SemanticKITTI labels as vegetation.
- Signs stay out of reach: a sign's candidate is the pole under it.

#### Trunk width from stereo

The structure stage for a tree starts with the trunk's width at breast
height. `visloc_objects::trunk_width` measures it on the rectified pair,
and `obstacles_offline` writes it (`trunk_width`, m) for every candidate
at least 1.6 m tall.
- The rows run 1.0–1.6 m above the candidate's ground point. The columns
  span its footprint at 1.3 m.
- In each row, every pixel is matched (5 x 5 window). Pixels within 15 %
  of the disparity the candidate's centre should have, which pass a
  left-right check, form runs.
- The longest run that reaches into the columns is the trunk. A run that
  reaches the end of the search is a wall, not a trunk.
- The median run over the rows, times the baseline over the run's
  disparity, is the width in metres.

The left-right check matters: next to a trunk, a band of background is seen
by the left camera only, and its pixels otherwise match the trunk.

The LiDAR's trunk diameter changed with this. A circle fitted to the one
side the scanner sees was unstable (up to 1.5 m for street trees).
`semantic_kitti_landmarks.py` now takes the trunk points' spread across
the line of sight in each scan, the silhouette a camera sees too, and the
median over the scans: 307 trees, median 0.23 m.

Against it, tree candidates of sequences 06, 07 and 09 (a width for 94 %):

| Distance | Frames | Median error | Median abs. error | Correlation |
| --- | ---: | ---: | ---: | ---: |
| 3–8 m | 140 | -0.07 m | 0.07 m | 0.17 |
| 8–12 m | 266 | -0.06 m | 0.06 m | 0.28 |
| 12–18 m | 557 | -0.03 m | 0.06 m | 0.27 |
| 18–26 m | 756 | +0.02 m | 0.09 m | 0.16 |

- The width is about right: 6–9 cm off in the median, for trunks of
  0.1–0.4 m.
- It hardly tells a thick trunk from a thin one. Per tree, over frames
  within 12 m, the correlation is 0.34 and the median relative error 48 %.
  A 0.2 m trunk at 15 m is 10 pixels wide, so a pixel or two is 10–20 %.
  The reference is no better: the HDL-64's points are 2–4 cm apart at
  those distances.
- Near trunks come out too thin: in pixels, the width levels off at 5–8 px
  while the reference grows to 25 px. Part of it is the matcher (smooth
  bark fails the texture and uniqueness tests, which splits the run), part
  is the reference and the candidate (below).
- It costs about 60 ms a frame on four cores (150 → 210 ms).

#### Widths over a track

A tree is seen in many frames, so the track's widths can be combined. Tree
candidates of sequences 06, 07 and 09 against the LiDAR silhouette, per
track (three frames or more):

| Width | Widths | Median abs. error | Median relative error | Correlation |
| --- | ---: | ---: | ---: | ---: |
| Each frame | 2,015 | 0.079 m | 50 % | 0.17 |
| Track median | 269 | 0.065 m | 43 % | 0.20 |
| Track median, frames within 20 m, away from the image edge | 150 | 0.055 m | 38 % | 0.38 |

- The median over the track helps a little. Weighting the near frames
  (1/d, 1/d², the nearest three, the nearest one) does worse, as the near
  frames are the thin ones.
- The widest misses, looked at in the images, are seldom the matcher's:
  - the reference takes in the stakes and ties of a young street tree (a
    0.61 m "trunk" that the image shows 0.18 m wide, as the stereo
    measured);
  - the candidate's box holds the bushes beside the trunk, not the trunk;
  - the trunk is cut off by the image's edge.
- So the reference sets the ceiling. A better one would keep only the
  densest group of trunk points in each scan, without the stakes.

#### Where the tree stages stand

| Stage | Result on SemanticKITTI 06, 07, 09 |
| --- | --- |
| Search: detector-free candidates | 56–90 % of tree frames; 185 of 271 trees |
| Verification: verifier with the canopy | F1 0.50 for trees, 0.42 for poles; signs out of reach |
| Structure: trunk width | 6–9 cm off in the median; does not rank trunk sizes |
| Structure: height, crown | Not measured: the camera sees 2.6 m above itself at 10 m |

The stages run end to end on the stereo pair alone. What would move them
most looked like data, not method: more labelled sequences for the
verifier, and a cleaner trunk reference for the width. The first of these
was tried next.

#### Two more sequences

Sequences 00 (`2011_10_03_drive_0027`) and 05 (`2011_09_30_drive_0018`),
suburban streets with trees and hedges, through the same steps (every
second frame, every fifth labelled scan):

| Sequence (raw drive) | Trees: frames found / landmarks found | Poles | Signs | Candidates per frame, on a landmark |
| --- | ---: | ---: | ---: | ---: |
| 00 (`2011_10_03_drive_0027`) | 65 % / 136 of 216 | 70 % / 172 of 223 | 73 % / 50 of 58 | 17.0, 12 % |
| 05 (`2011_09_30_drive_0018`) | 58 % / 63 of 120 | 76 % / 74 of 96 | 72 % / 23 of 31 | 16.4, 8 % |

With them the verifier has 4,803 tree candidates to learn from instead of
2,217. Trained on four sequences and tested on the fifth, mean of five
seeds, scored on 06, 07 and 09 so that the two runs compare:

| Real type | Three sequences | Five sequences |
| --- | ---: | ---: |
| tree | 0.50 (P 49 %, R 51 %) | 0.53 (P 60 %, R 48 %) |
| pole | 0.42 (P 43 %, R 41 %) | 0.45 (P 45 %, R 45 %) |
| sign | 0.04 | 0.09 |

- More data helps every class. For trees it is precision (49 → 60 %):
  the verifier turns down more of the bushes and hedges.
- The new sequences themselves are harder. Over all five, tree F1 is 0.36:
  0.29 on 00 and 0.11 on 05, against 0.69 on 06. A sequence's F1 follows
  how many of its candidates are trees (18 % on 06, 3–5 % on 00 and 05),
  so F1s of different sequences do not compare.
- Gains of 0.03 per doubling of the data are slow. The features, not the
  amount of data, are what limit the verifier now.

#### The trunk and the look of the box

Two kinds of feature that the shape in the point cloud lacks:
- **The trunk.** Whether `trunk_width` found one (92 % of the tree
  candidates, 58 % of the others), its width, and over the track the share
  of frames with a width and their median.
- **The look.** `visloc_objects::appearance` sums up the grey levels inside
  the box in camera 0's image, and `obstacles_offline` writes them
  (`look_*`): the mean absolute difference between horizontal and between
  vertical neighbours, the share of the edges that are vertical, the share
  of the variance that the column means explain, the mean and the standard
  deviation. A trunk or a pole is a band of vertical edges, a bush a
  tangle. It costs nothing measurable per frame.

Verifier F1, trained on four of the five sequences and tested on the
fifth, mean of five seeds; scored on 06, 07 and 09 (on all five in
brackets):

| Features | Tree | Pole |
| --- | ---: | ---: |
| Shape, track, canopy | 0.53 (0.37) | 0.46 (0.40) |
| + trunk | 0.55 (0.40) | 0.46 (0.40) |
| + look | 0.59 (0.42) | 0.51 (0.45) |
| + trunk + look | 0.62 (0.45) | 0.50 (0.44) |

- Both help trees and add up: 0.53 → 0.62, with precision 59 → 65 % and
  recall 49 → 59 %. This is the largest step since the canopy.
- Poles gain from the look alone. Their trunk width says little: a pole
  is as thin as a young tree.
- Signs rise from 0.09 to 0.12, still out of reach.
- Each of these grey-level statistics alone tells a tree or a pole from
  the rest only weakly (AUC 0.52–0.69); together, and with the shape,
  they count. Features learnt from the image patch would be the next step.

#### Oriented gradients

The look's six numbers sum up the whole box. A histogram of oriented
gradients keeps where the edges are: `visloc_objects::oriented_gradients`
cuts the box into 2 x 4 cells and adds each pixel's gradient magnitude to
its cell's bin for the direction (8 bins over 180 degrees), normalised as
in Dalal and Triggs' HOG. `obstacles_offline` writes the 64 values
(`hog_*`; about 10 ms a frame), and `objects_verifier_eval --gradients`
takes them.

Same runs as above, all features and the gradients:

| Real type | Without | With `--gradients` |
| --- | ---: | ---: |
| tree | 0.62 (0.45) | 0.65 (0.49) |
| pole | 0.50 (0.44) | 0.49 (0.42) |
| sign | 0.12 (0.12) | 0.08 (0.11) |

- Trees gain again, in precision (65 → 69 %) and recall (59 → 61 %): the
  verifier sees a trunk's vertical band under a crown's tangle.
- Poles and signs do not: with 64 more inputs and few examples, the
  verifier fits the training sequences. So the gradients are optional,
  for trees.

#### In the forest

On FoMo's forest trail the same stages, trained on KITTI, accept 7 of
2,857 candidates. The search is what fails: the trail's edges are walls
of trees that cluster into one long box, the crowns are out of the
camera's view, and the ZED X's 0.12 m baseline gives 4.4 px of disparity
at 10 m (`docs/fomo_forest.md`, "Trees").

#### A scan at breast height

A forestry LiDAR finds stems without clustering: it takes the points at
breast height and looks for the short arcs that stand in front of what is
behind them. `visloc_objects::scan` does the same from the stereo pair:
- `breast_height_scan`: for each image column, the nearest pixel (5 x 5
  window, left-right check, the second nearest of the column's matches)
  whose point lies 1.0–1.6 m above the ground;
- `scan_trunks`: the scan is cut where the depth jumps (0.3 m or 5 %), and
  a piece is a trunk when what is beside it on both sides is at least
  0.3 m further (or nothing) and it is 0.05–1.0 m wide;
- `obstacles_offline --trunk-scan` writes them, with `rises`: the share of
  the trunk's columns with something at its depth 2–3 m up (`band_scan`).

Scored on SemanticKITTI 06, 07 and 09 within 20 m (a trunk is on a
landmark within 1 m of it), and by the LiDAR points' labels where the
trunk stands (frames with a labelled scan):

| Trunks | Per frame | On a tree / pole / any landmark | Trees found | Poles found | What they stand on, by the LiDAR labels |
| --- | ---: | ---: | ---: | ---: | --- |
| All | 8.1 | 5 / 6 / 13 % | 41 % | 41 % | car 29 %, vegetation 21 %, trunk 2 % |
| `rises` ≥ 0.3 | 1.4 | 20 / 26 / 49 % | 27 % | 32 % | vegetation 27 %, pole 22 %, trunk 8 %, car 3 % |
| `rises` ≥ 0.7 | 0.8 | 23 / 31 / 57 % | 18 % | 22 % | pole 29 %, vegetation 21 %, trunk 10 % |

- Without the check above, the scan finds the edges of parked cars: they
  stand in front of what is behind them at breast height too.
- With it, half the trunks stand on a tree, a pole or a sign, against
  12–32 % of the clustered candidates, but only a quarter of the trees are
  found (the clustering: 56–90 % of the tree frames). It is a candidate
  source of its own, sure and sparse, not a replacement.
- The widths are 7 cm off in the median, as `trunk_width`'s.
- On FoMo's trail, the scan cuts the wall of trees into pieces; with
  `rises` ≥ 0.3, 0.55 a frame remain (6–28 cm wide, 6–22 m away), on the
  trees of the trail's edge. There is no ground truth there to score
  them.

#### The scan's trunks as candidates

`obstacles_offline --scan-candidates` adds the scan's trunks within 20 m to
the clustered candidates (as boxes as wide as the trunk, `source` = 1),
and the verifier takes `source` and `rises` as features. Trees, five
sequences, all features and `--gradients`, mean of five seeds; a tree is
found in a frame when an accepted candidate holds it:

| Candidates | Per frame | Tree frames found by the search | Found after the verifier | Accepted that are trees |
| --- | ---: | ---: | ---: | ---: |
| Clustered | 15.8 | 56–90 % | 62 % (42 %) | 69 % (49 %) |
| + scan's trunks | 24.7 | 57–90 % | 63 % (43 %) | 66 % (48 %) |

(On 06, 07 and 09; all five in brackets.)

- The scan finds the trees the clustering already finds: the search's
  recall moves by a point at most, and 17 % of the accepted candidates
  come from the scan without adding trees.
- On a street the clustering does not miss trees for the scan to catch;
  the trees it misses are lost to occlusion and distance, which the scan
  shares. The scan is for where the clustering fails, a forest's wall,
  where there is no ground truth yet.

#### Width at several heights (for poles)

In the demo (Phase 5) poles are accepted wrongly as often as rightly, so
`obstacles_offline --width-profile` measures each box's width as at
breast height but also 0.3-0.8, 1.8-2.4 and 2.6-3.2 m above the ground
(`width_low,width_upper,width_top`; the boxes stop at 3 m, so above
breast height a box 1.6 m tall is enough). The idea: a pole stays as thin
all the way up, a wall or a crown does not. The verifier takes, per
height, whether a width was found and the width. Same candidates (`lm7`
plus the three columns, all others identical), leave one drive out,
mean of three seeds, offline:

| Real type | Without: P / R / F1 | With the widths: P / R / F1 |
| --- | ---: | ---: |
| pole (06/07/09) | 52 % / 52 % / 0.52 | 49 % / 54 % / 0.51 |
| pole (all five) | 46 % / 45 % / 0.46 | 45 % / 46 % / 0.46 |
| tree (06/07/09) | 65 % / 59 % / 0.62 | 65 % / 60 % / 0.62 |
| tree (all five) | 46 % / 43 % / 0.45 | 46 % / 44 % / 0.45 |

No gain. The widths do not tell the types apart: on the candidates on no
landmark a width is found 52-68 % of the time with a median of 0.21-0.23 m
at every height, against 0.14-0.23 m on poles. A likely reason (not
checked frame by frame): on a wall or a hedge, the matches at the expected
disparity break into short runs too, and only a run that fills the whole
search is taken for a wall. It also costs: the trunk-width stage goes from 17 to 64 ms a frame
(KITTI 06, one thread). It stays opt-in.

#### What the false poles are

Before more features, a look at them. Drives 06, 07 and 09, the offline
verifier for poles (one seed): 1,114 accepted candidates on a pole, 1,084
not, of which 161 lie on a tree, 101 on a sign and 822 on no landmark. Of
those 822, 152 are within 2 m of a labelled pole (outside the 0.5 m margin
the scoring allows) and 348 more than 5 m from any landmark. One candidate
per track, 40 drawn at random from the 379 tracks, sorted by eye from the
crops of camera 0:

| What the box holds | Of 40 | Labelled |
| --- | ---: | --- |
| A post: a sign's or a lamp's post, a bollard, a fence post | 11 | 2 as signs, 9 as nothing |
| A sign's board | 2 | 1 as a sign |
| A hedge, a bush or a tree | 13 | 4 as trees |
| A wall, a fence, a stair, a bin | 8 | nothing |
| A car or a van | 5 | nothing |
| Unclear (far, small) | 1 | nothing |

- A quarter look like posts to the eye; 9 of the 11 have no landmark.
- A third are vegetation, mostly hedges in wide boxes, and a fifth walls
  and fences.
- 12 % are vehicles, which a detector (Phase 4, GPU) would name.

**The labels are not the gap.** Two checks on the landmarks:

- Rebuilt with `--min-points` 10 and 3 instead of 30, the drives gain 0-13
  poles (06: 105 to 108, 07: 61 to 62, 09: 146 to 159), and the pole
  verifier's score does not rise: P / R / F1 50 % / 51 % / 0.50 with the
  usual landmarks, 48 % / 50 % / 0.49 with either (offline, three seeds,
  06/07/09). Poles and signs scored together: 55 % / 46 % / 0.50 in all
  three.
- The SemanticKITTI classes of the LiDAR points inside each accepted
  candidate's footprint (grown 0.3 m), from every labelled scan read:

| Accepted pole candidates | Count | Most of the points are | With 5 or more pole points |
| --- | ---: | --- | ---: |
| On a pole landmark | 1,114 | pole 66 %, vegetation 21 %, fence 7 %, other object 5 % | 100 % |
| On no landmark | 822 | vegetation 37 %, building 24 %, fence 17 %, vehicle 7 %, other structure 6 %, other object 3 %, pole 2 % | 5 % |

So only about 5 % of the false poles stand on pole points the landmarks
missed. Of the 11 "posts" of the crops, 4 hold 5 or more pole points (2
of them on a sign's landmark); the others are labelled otherwise: other
structure, fence, other object, vegetation, or nothing at all. The false poles are the verifier's own errors: vegetation,
buildings and fences, as with trees. What tells them apart is still to be
found; two geometric tries (the breast-height scan, the width profile)
did not.

#### What the box shows: a small CNN on the crop

The false trees and poles are vegetation, buildings, fences and vehicles,
which geometry did not tell apart; the camera might. The LiDAR classes
inside each candidate's footprint (as above) give every candidate an
answer, 87,675 in the five drives: vegetation 27,871, building 23,243,
vehicle 15,962, fence 7,555, other 4,273, none 3,736, pole 2,574, trunk
2,095, sign 313, person 53. `scripts/train_crop_classifier.py` trains a
small CNN (four blocks of two 3 x 3 convolutions, 16 to 96 channels) from
the box's 64 x 64 grey crop to that class, leave one drive out on the CPU
(8 epochs, about 20 minutes a drive on 4 cores), and adds each candidate's
held-out probabilities as `crop_*` columns, which `objects_verifier_eval
--obstacles` takes as features.

The CNN alone, held out: 69-76 % of the candidates right per drive;
vehicle 0.84 recall / 0.84 precision, building 0.84 / 0.80, vegetation
0.78 / 0.79, pole 0.54 / 0.50, trunk 0.51 / 0.51, fence 0.49 / 0.51, sign
0.06 / 0.09. With its probabilities, the verifier (offline, three seeds,
`lm7` candidates):

| Real type | Without: P / R / F1 | With the CNN: P / R / F1 |
| --- | ---: | ---: |
| tree (06/07/09) | 65 % / 59 % / 0.62 | 75 % / 61 % / 0.68 |
| tree (all five) | 46 % / 43 % / 0.44 | 58 % / 51 % / 0.55 |
| pole (06/07/09) | 50 % / 51 % / 0.50 | 51 % / 59 % / 0.55 |
| pole (all five) | 44 % / 44 % / 0.44 | 48 % / 50 % / 0.49 |

The best so far for both (trees with HOG were 0.65, 0.49 on all five).
Two cautions:

- The verifier's training drives carry probabilities from networks that
  saw the held-out drive's crops (with their LiDAR answers). The held-out
  drive's own probabilities come from a network that did not see it.
  Nested folds remove the leak; see "Without the leak" below.
- The network costs 60 ms a frame of 18 crops on one thread (PyTorch,
  CPU), more than the stereo stages; see "In Rust" below for it in the
  pipeline.

The network is trained on SemanticKITTI (CC BY-NC-SA 4.0); its weights and
probabilities stay out of the repository.

**Averaged over the track.** One frame's crop can be cut by an occluder or
the image's edge, so `objects_verifier_eval` also averages the `crop_*`
probabilities over the track (with `--causal`, over the frames up to the
candidate's). Three seeds each:

| Real type | Verifier | CNN of the frame: F1 06/07/09 (all five) | + track mean |
| --- | --- | ---: | ---: |
| tree | offline | 0.68 (0.55) | 0.68 (0.58) |
| tree | online (`--causal`) | 0.67 (0.54) | 0.67 (0.54) |
| pole | offline | 0.55 (0.49) | 0.56 (0.50) |
| pole | online (`--causal`) | 0.55 (0.49) | 0.53 (0.49) |

The mean helps only offline, where it sees the frames to come (trees on
all five drives 0.55 to 0.58); online, the frames before add nothing to
the frame's own crop. Online with the CNN loses little against offline
(trees 0.67 against 0.68), and half the trees are accepted on first sight
either way.

**Without the leak.** `train_crop_classifier.py --nested` also trains one
network per pair of drives on the other three (ten networks, 8 epochs,
about 2.3 hours on 4 cores). It writes one table per held drive H. In
that table, every other drive's probabilities come from the network that
saw neither it nor H. The verifier runs once per table, and only drive H's
predictions are kept. The pair networks score like the first ones on the
drives they did not see: 53-76 % right against 58-76 %. With the track
mean, three seeds each, F1 on 06/07/09 (all five):

| Real type | Verifier | No CNN | CNN, leaky | CNN, nested |
| --- | --- | ---: | ---: | ---: |
| tree | offline | 0.62 (0.44) | 0.68 (0.58) | 0.65 (0.56) |
| tree | online (`--causal`) | 0.61 (0.44) | 0.67 (0.54) | 0.59 (0.51) |
| pole | offline | 0.50 (0.44) | 0.56 (0.50) | 0.58 (0.52) |
| pole | online (`--causal`) | 0.47 (0.43) | 0.53 (0.49) | 0.53 (0.49) |

The leak flattered the trees. Their gain over no CNN roughly halves
offline (0.62 to 0.65 on 06/07/09, seeds 0.62-0.68). Online on 06/07/09
it is gone (0.61 to 0.59, seeds 0.58-0.61), from recall: 59 % to 51 %.
Only on all five drives does it hold (0.44 to 0.51). The poles keep
their gain, slightly larger without the leak (0.50 to 0.58 offline). For
the poles, then, the CNN's gain is real. For the trees, it is real only
over all five drives.

**Staked young trees.** Online, against no CNN, the nested CNN loses
trees mostly in drive 06: 420 of the 701 it loses, against 82 it gains
there (seed 1). Most of
06's trees are young trees on tripod stakes. In 1,226 tree candidates
of 06, the LiDAR class of the footprint is `other` 922 times (the
stakes), against 19 trunk. In the other four drives it is mostly trunk
or vegetation. The CNN, not trained on 06, also calls 643 of them
`other`. The verifier, trained on drives where `other` is never a tree,
learns to reject `other`, and with it 06's young trees. The leaky run hid
this: its training drives' probabilities came from networks that had seen
06's stakes.

`objects_verifier_eval --crop-skip other` leaves that class's column out.
Nested, three seeds each, F1 on 06/07/09 (all five; drive 06 alone):

| Real type | Verifier | All `crop_*` | Without `other` |
| --- | --- | ---: | ---: |
| tree | offline | 0.646 (0.560; 0.723) | 0.681 (0.581; 0.785) |
| tree | online (`--causal`) | 0.589 (0.514; 0.626) | 0.663 (0.555; 0.765) |
| pole | offline | 0.578 (0.519; 0.625) | 0.544 (0.503; 0.594) |
| pole | online (`--causal`) | 0.529 (0.489; 0.534) | 0.519 (0.486; 0.535) |

Without `other`, trees online come back to where the leaky run had them
(0.67, 0.54). Keeping only the pole, trunk and vegetation columns does a
little less (online: 0.64, 0.55). For the poles, `other` helps offline (0.578 against 0.544); keep it.
One caution: `other` was chosen after looking at these held-out drives,
so the trees' numbers flatter it somewhat. A drive with a kind of tree
unseen in training will still be missed; the stakes are one example.

**In Rust.** `visloc_objects::CropClassifier` runs the network in the
pipeline. `train_crop_classifier.py --save-weights DIR` writes each
leave-one-out network (`held_<drive>.bin`) and one trained on every drive
(`all.bin`), with the batch normalisation folded into the convolutions.
`obstacles_offline --crop-classifier WEIGHTS` then writes the `crop_*`
columns itself. The crop copies Pillow's bilinear resize with a box,
down to its single-precision box and fixed-point weights, from the box as
the CSV writes it (two decimals). Each detail mattered: without them, a
pixel of the 64 x 64 crop is off by one here and there, and a probability
by up to 0.06.

Run with each held-out network on its own drive, the Rust columns match
the training script's on all 87,675 candidates of the five drives: the
same crops, every probability within 1e-4 (the CSV's four decimals), the
same most likely class everywhere. The network costs about 2.8 ms a crop
on one thread (PyTorch: 3.3 ms): 34 ms a frame on drive 06 (12 boxes),
47-50 ms on drives 00, 05 and 07 (16-17 boxes). On one thread, drive 06
goes from 52 to 84 ms a frame. The network is then the costliest stage,
ahead of the disparity (25 ms). The weights are trained on SemanticKITTI
(CC BY-NC-SA 4.0) and stay out of the repository; train them with the
script.

**Smaller.** `--size` and `--channels` change the crop and the network.
A 32 x 32 crop with the same channels is right on 52-73 % of a held-out
drive's candidates (64 x 64: 58-77 %). In the verifier it gives up little.
The table below is nested, three seeds each; trees use `--crop-skip
other`. It shows F1 on 06/07/09 (all five; drive 06 alone):

| Real type | Verifier | No CNN | 64 x 64 | 32 x 32 |
| --- | --- | ---: | ---: | ---: |
| tree | offline | 0.615 (0.444) | 0.681 (0.581; 0.785) | 0.672 (0.597; 0.746) |
| tree | online (`--causal`) | 0.606 (0.439) | 0.663 (0.555; 0.765) | 0.632 (0.555; 0.707) |
| pole | offline | 0.503 (0.438) | 0.578 (0.519; 0.625) | 0.574 (0.509; 0.634) |
| pole | online (`--causal`) | 0.474 (0.427) | 0.529 (0.489; 0.534) | 0.558 (0.502; 0.616) |

Online, trees lose 0.03 on 06/07/09 (seeds 0.617-0.640, all below the
64 x 64 mean), most of it on drive 06; on all five drives they tie
(0.555). Poles online gain 0.03 (seeds 0.555-0.560). Offline both stay
within 0.01. In `obstacles_offline` on one thread, drive 06,
the network takes 16 ms a frame against 38 ms in the same run of the
64 x 64 one: about 1.3 ms a crop. That is less than the disparity
(28 ms).

**The verifier in the pipeline.** The features of a row and of its track
are now `visloc_objects::ObstacleFeatures` and `track_features`, which
`objects_verifier_eval` uses too, with byte-identical predictions.
`objects_verifier_eval --obstacles --save DIR` writes each held-out
drive's verifier (`held_<drive>.txt`) and one trained on every drive
(`all.txt`). Each file holds the network, its threshold, whether it is
causal, and the columns it reads. `obstacles_offline --verifier FILE`
(repeatable) adds `<type>_probability,<type>_accepted` to each row. It
reads the row's columns as written, rounding included, as the training
read them. It refuses a verifier whose columns the run does not write. A
causal verifier sees each track only up to the row's frame, so its
verdicts are those it would give online. It runs after the frames are
done.

As a check, `obstacles_offline` ran on each drive with the 32 x 32 CNN
and the causal tree and pole verifiers held out on that drive (nested,
seed 1). Its verdicts match `objects_verifier_eval`'s on all 87,675
candidates; the probabilities differ by up to 0.0008, from the
CNN's probabilities as Python wrote them against Rust's. F1 on 06/07/09
from `obstacles_offline`'s own columns: trees 0.617, poles 0.555, the
same as the evaluation's seed 1. The two verifiers cost 0.2 ms a frame.

**A map of trees and poles.** `obstacles_offline --map FILE` turns what
the verifiers accepted into landmarks (`visloc_objects::landmark_map`).
Each track accepted at least `--map-min-sightings` times (3) becomes one
landmark at the median of its accepted positions. Tracks within
`--map-merge` m (1) are merged, weighted by sightings, the best-seen
first: the tracker loses a tree and finds it again as a new track.
`scripts/evaluate_kitti_landmark_map.py` scores the map against the
SemanticKITTI landmarks seen from the trajectory (3-25 m ahead, within
38 degrees of the heading). The two are paired one to one, nearest first,
up to 1.5 m apart on the ground.

With the same runs as above (32 x 32 CNN, causal verifiers held out on
each drive, seed 1):

| Kind | Drives | Map | Seen | Matched | Precision | Recall | Mean error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tree | 06/07/09 | 186 | 271 | 128 | 0.69 | 0.47 | 0.46 m |
| tree | all five | 431 | 607 | 249 | 0.58 | 0.41 | 0.43 m |
| pole | 06/07/09 | 260 | 283 | 149 | 0.57 | 0.53 | 0.40 m |
| pole | all five | 548 | 602 | 308 | 0.56 | 0.51 | 0.41 m |

Per drive, trees range from precision 0.29 and recall 0.25 (05) to 0.75
and 0.83 (06). Of the unmatched landmarks, 40 trees and 63 poles stand
within 1.5 m of a true landmark of another kind. Many of the poles are
signs, which stand on poles. The minimum of sightings trades precision
for recall (all five drives; it was chosen looking at them):

| Min sightings | Tree: P / R | Pole: P / R |
| ---: | ---: | ---: |
| 1 | 0.32 / 0.52 | 0.29 / 0.68 |
| 2 | 0.48 / 0.47 | 0.45 / 0.57 |
| 3 | 0.58 / 0.41 | 0.56 / 0.51 |
| 5 | 0.72 / 0.30 | 0.67 / 0.36 |

Merging matters: without it, at 3 sightings, the trees' precision is
0.45 instead of 0.58. The candidates themselves cap the recall. A map of
every track, unverified, would reach 75 % of the seen trees and 91 % of
the poles. The verifier keeps about half of what the candidates reach.
The matched positions are off by about 0.4 m on average. Whether that is
good enough to localise against is tested below.

**Localising against the map.** Most of these drives come back to places
they have seen. `scripts/evaluate_kitti_landmark_localization.py` takes
each frame within 5 m of the trajectory more than 60 s earlier: 401
frames in 00, 222 in 05, 136 in 06, 30 in 07, 11 in 09. The map is built
from the rows older than 60 s, as `landmark_map` builds it. The last 10
frames' rows are the observations, put in the vehicle's frame. From the
true pose moved 2 m in a random direction and turned 5 degrees, 2D ICP
pairs each observation with the nearest landmark of its layer and solves
the rigid motion. A frame succeeds within 0.5 m and 2 degrees. Three
layers are compared:

- `tree,pole`: what the verifiers accepted, as above.
- `static`: every row the CNN does not call a vehicle or a person
  (`obstacles_offline --map-static`): walls, fences and bushes too.
- `all`: every row.

Same runs as above, seed 0, share of the revisits that succeed (median
error):

| Layers | 00 | 05 | 06 | 07 | 09 | All 800 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tree,pole` | 35 % (0.65 m) | 40 % (0.46 m) | 92 % (0.08 m) | 0 % | 0 % | 44 % |
| `static` | 59 % (0.43 m) | 92 % (0.16 m) | 92 % (0.08 m) | 63 % (0.26 m) | 0 % | 73 % |
| `all` | 60 % (0.43 m) | 87 % (0.17 m) | 90 % (0.08 m) | 60 % (0.32 m) | 0 % | 72 % |

Trees and poles alone are too few: only in 06, with its rows of young
trees, do they pin the pose. Everything that stands pins it far more
often. Dropping vehicles and people costs nothing: 73 % against 72 %,
better on 05. On 09 every layer fails, and 00 fails 40 % of the time;
why is not yet known. Two cautions. The revisits come back within
minutes, so parked cars have not moved: dropping them should matter more
between days, which these drives cannot show. And the map and the short
window of observations both use the true trajectory, so neither the
map's drift nor the odometry's error is in these numbers.

## Decisions

- **Road users first,** because they are the classes with 3D ground truth.
  Trees and other classes follow once the stages are measured.
- **Score before changing** (Phase 0), so each phase reports a difference.
- **Split by drive** for any learned stage.
- **No AGPL or GPL code or models.** Ideas and published methods only.

## Risks

- **Few objects per drive.** Seven drives gave about 130 matches; the
  verifier needs tens of times more. More drives cost only download time.
- **Tracklets cover only some classes** and miss some objects, so a few
  "false positives" are real objects. Phase 0 counts how often, by eye, on
  a sample.
- **CPU detector speed.** YOLOX-S on CPU is far from real time. Offline
  phases are not affected; Phase 4 needs a GPU.
