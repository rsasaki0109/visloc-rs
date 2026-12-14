# Detect, verify, measure: a four-stage object pipeline (plan)

**Status:** Phase 0 done: the current pipeline scored as a 3D detector on
seven KITTI raw drives ([Phase 0 result](#phase-0-result)). Phases 1–6 not
started.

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

### Phase 5: demo

The KITTI GIF of `object_tracking.md`, with the verified objects' boxes,
their class and measurements, and the rejected candidates greyed out.

### Phase 6: trees

The same stages on FoMo's forest loops (`docs/fomo_forest.md`), where the
VIO already runs in four seasons. Stage 4 for a tree: trunk diameter at
breast height (a circle fitted to the trunk's points at 1.3 m), height and
crown. Needs ground truth for trees, which FoMo does not have.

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
