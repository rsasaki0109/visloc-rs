# Room map: what stands where in a room, and how many of each

Walk through a room or an office with a phone and get a list of the furniture
and things in it, each with its place in 3D, its size and a picture.

```text
phone video + IMU -> mono-inertial VIO -> poses, feature tracks --+
      |                                                           +-> things, each once
      +-----------> object detector --> named boxes, now and then -+
```

- **Poses and points**: as for the [store map](store_map.md); here nothing is
  taken to stand on a shelf.
- **Boxes**: D-FINE-S trained on Objects365, of whose 365 classes 63 kinds are
  used (`bindings/room-web/web/things.json`).
- **Things** (`visloc_objects::room_map`): a box is as far away as the points in
  its middle. Boxes that fall on one another in space are one thing, even if
  the detector wavers between, say, a tablet and a laptop; two that were seen
  side by side in a picture are two. What is impossibly large or small for its
  name, or was seldom found where it should have been seen, is left out. A
  thing seen again after a walk may be a little off, as the poses drift.

The map is rebuilt from everything seen so far whenever boxes come in; nothing
uses later frames.

## On a phone

<https://rsasaki0109.github.io/visloc-rs/room/> does this in the browser of a
phone, with an example that needs no camera
([bindings/room-web](../bindings/room-web/README.md)).

## Run

```bash
# 1. poses and tracks (from bindings/wasm)
cargo run --release --example replay -- phone.vrec --out traj.csv --tracks-out tracks.csv
# as the map reads them: numbered frames, and only poses with something in view
awk -F, 'NR==FNR { if (FNR > 1) f[$2] = $1; next } FNR == 1 { print "frame,x,y,z,qw,qx,qy,qz"; next }
  $22 == "track" && ($1 in f) { print f[$1] "," $2 "," $3 "," $4 "," $5 "," $6 "," $7 "," $8 }' \
    tracks.csv traj.csv > poses.csv
cut -d, -f1,3-5 tracks.csv > points.csv
# 2. named boxes (pip install onnxruntime opencv-python-headless)
python3 scripts/room_map/detect_things.py --frames frames --width 360 \
    --model model_quantized.onnx --out boxes.csv
# 3. the map
cargo run --release --example objects_room_map -- \
    --poses poses.csv --tracks points.csv --boxes boxes.csv \
    --things bindings/room-web/web/things.json \
    --camera 398.8,398.8,180.7,240.6 --size 360,480 --out room.json
```

`--camera` and `--size` are those of the tracked frames. `--every 15 --delay 15` maps as a live run would.

## How good it is

Counted by eye on the pictures of what the map holds: right means a thing with
its right name, counted once. What is missing from the map was not counted.

| Recording | Poses | Right |
|---|---|---|
| Five homes of [ARKitScenes](https://github.com/apple/ARKitScenes), 27 to 70 s each, not used to tune anything | this VIO, from the tablet's video and motion sensors | 109 of 155 (70 %) |

- The five homes: 12 of 18, 22 of 28, 16 of 25, 29 of 39 and 30 of 45. The most
  frequent mistakes are the backs of sofas taken for cushions, and doors,
  mirrors and radiators taken for furniture; a few things are counted twice.
- An earlier version was tuned on three desks and offices of
  [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) with poses
  from motion capture and the full-size detector: 102 of 123 (83 %) there.
- One of the homes, played into the page in headless Chromium with its video
  and motion sensors at half speed: 30 things (28 natively), tracking not lost.
- A map takes 1 to 7 ms in those homes, and up to 50 ms with the most boxes,
  on a computer.

**It has not been tried on a phone yet.** Expect it to miss small things, things
of other kinds, and whatever was only seen from one spot: things get a place
only when the phone moves sideways.
