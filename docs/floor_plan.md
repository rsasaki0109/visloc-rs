# Floor plan: a home's rooms from a phone's walk

Look around in every room with a phone and walk through the doors: out come the
rooms' outlines in metres, their areas, the ceiling's height and the doors.
`visloc_objects::FloorPlanner` does it while you walk.

White walls have too little texture for a point cloud, so a depth network
([Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small),
Apache-2.0) fills in. Its maps have no scale of their own; the visual-inertial
odometry (VIO) gives it, with the poses:

1. Every map is fitted (a scale and an offset) to the VIO's triangulated
   points, to one floor and one ceiling that all maps share, and to the walls
   found so far. Both heights are solved together with all fits.
2. Up to 33 cm below the ceiling, above most furniture, windows and door
   openings, what is upright is a wall. These points vote on a grid along the
   walls' main direction.
3. Lines with enough votes cut the grid into cells; a minimum cut tells inside
   from outside; lines that a wall fills part the rooms. Where the phone walked
   through such a wall there is a door.

## On a phone

<https://rsasaki0109.github.io/visloc-rs/plan/>, with a demo that needs no
camera ([bindings/plan-web](../bindings/plan-web/README.md)).

While you walk, the page says what is still missing: ticks for the floor and
the ceiling (one after the other is enough) once their heights stay the same,
and how much of the room's walls was looked at. Walls that no picture showed
yet are orange, in the plan and over the video, with the way to turn. A room is
done when 90 % of its walls were seen, with no gap over 0.8 m, the phone has
looked in every direction from inside it, and its area stays within 4 %. That
says enough was seen, not that the sizes are right. Walls still missing at the
end stay orange: they are guesses.

## Run

On the virtual home (Node with Playwright, ffmpeg, three.js, onnxruntime,
opencv, scipy):

```bash
python3 scripts/floor_plan/make_test_home.py --three three.module.js --out home
(cd bindings/wasm && cargo run --release --example replay -- ../../home/phone.vrec \
    --out ../../home/traj.csv --tracks-out ../../home/tracks.csv)
python3 scripts/floor_plan/estimate_depth.py --model model_fp16.onnx --frames home/frames --out home/depth.bin
cargo run --release --example objects_floor_plan -- --poses home/traj.csv --tracks home/tracks.csv \
    --camera 465.5,465.5,179.5,319.5,360 --depth home/depth.bin --out plan.svg
```

## Measured

On that home (26 s, two furnished rooms, one L-shaped; rendered, with a
simulated IMU), with a map every 10th frame and after the final pass:

| | Found | True |
|---|---|---|
| Living room | 19.3 m², 5.31 x 3.82 m, 6 corners | 19.0 m², 5.40 x 3.80 m, 6 corners |
| Bedroom | 9.8 m², 3.03 x 3.22 m | 10.2 m², 3.08 x 3.30 m |
| Ceiling | 2.40 m | 2.40 m |
| Door | 0.75 m | 0.80 m |

With a map every 25th or 30th frame, as on a slow phone, areas were off by up
to 13 % and one run lost the L's corner. Played live in the page (a slow
computer, once), the second home came out 19 % too large in all, its living
room 25 %.

The method was made on that home. On a second one (`--home corridor`, 36 s)
that it had not seen, it found all three rooms and both doors:

| | Found | With the true poses | True |
|---|---|---|---|
| Living room | 22.3 m² | 19.8 m² | 19.7 m² |
| Bedroom | 9.0 m² | 8.4 m² | 8.6 m² |
| Corridor | 4.6 m² | 4.4 m² | 4.4 m² |
| Ceiling | 2.60 m | 2.50 m | 2.50 m |

So there the VIO's scale makes most of the error. Dropping the first 3 to 5
seconds of a walk broke 3 of 6 plans of the two homes: the first look
around matters.

### Real rooms

18 rooms of [ARKitScenes](https://github.com/apple/ARKitScenes) (walks through
real homes with an iPad, 30 to 74 s), replayed on a desktop from the video and
the motion sensors alone, against ARKit's path and its LiDAR mesh.
`scripts/floor_plan/arkit_home.py` makes the recordings. How far the walked
distances were off, as the median over the rooms:

| The VIO's IMU noise | 11 rooms used to choose it | 7 rooms kept aside | all 18, motion as a browser gives it |
|---|---|---|---|
| As in the SLAM demo | 6.7 % | 3.7 % | 10.2 % |
| A third (what the iPhone of ADVIO measures) | 2.8 % | 2.4 % | 4.8 % |

Too much noise lets distances shrink, so the plan page takes a third. Longer
walks lose by it (ADVIO's four, 142 to 244 m: 2.7 m off on average with the
demo's noise, 3.6 m with a third), so the other pages keep theirs. In 1 of the
18 rooms, with a browser's motion, it made things much worse (40 % off after a
restart of the tracker; 3 % before), against 2 rooms over 30 % off without it.
There the estimate had run away, and was only given up at 3 m/s. The plan page
gives up at 2 m/s (the iPads never went over 1.9): that room is then 1 % off,
and no other got worse. This limit was chosen on all 18 rooms, so it has not
been checked on others.

The VIO trusts the gyroscope more, the less the phone shakes. How fast was
chosen on longer walks with their noise (the cube of the shaking); with a third
of it, two of the 18 rooms ran away (0.83 and 0.48 m off). In proportion to the
shaking, which the page takes, one of them did not (0.16 m; the other 0.52 m).
The mean was 0.16 m, not 0.20 m. This too was chosen on all 18.

### Nothing in view

A curtain or a bare wall from nearby gives the tracker no points. The motion
sensors then carried the estimate on alone, up to 2 m/s, and the page drew rooms
where it went: seen with the first plan on an iPhone. Now, after a second
without a landmark, the position stays where something was last seen, and the page
asks to go back there and hold still; no map is taken without landmarks. With
the picture blank for 8 s in six of the rooms, whose filming went on meanwhile
(the place held is then off by as much as the person walked, 0.4 to 1.9 m):

| Position off, 3 to 8 s after the blank | Mean | Range |
|---|---|---|
| Motion sensors go on | 3.2 m | 1.6 to 4.9 m |
| Held | 0.9 m | 0.2 to 2.2 m |

Without a blank, the plans of the 18 rooms with a third and with half of the
maps stayed as good: 12 of 36 with an overlap under 0.7, 13 before.


`scripts/floor_plan/score_plan.py` lays a plan over the mesh and gives the
overlap with the real room (common area over that of both, 1 at best). The
planner used to look for the floor at least 0.8 m below where the walk
*started*; many of these start with the iPad held low, one of them at 0.5 m,
which then gave no plan. Now the phone's usual height counts, and until both
the floor and the ceiling are known a picture of either is used. Over 16 rooms
(in two small bathrooms the real outline could not be told from the mesh):

| Overlap with the real room | iPad's motion, before | after | browser's motion, before | after |
|---|---|---|---|---|
| Mean | 0.753 | 0.779 | 0.696 | 0.724 |
| Rooms over 0.8 | 7 | 9 | 7 | 9 |
| Rooms under 0.5 | 3 | 1 | 2 | 2 |

The changes were made looking at these rooms, so expect somewhat less in
others. With a browser's motion one small bathroom gives no plan (it did
before): hardly a point is tracked on its ceiling. Notches and small extra
rooms that are not there remain, and slanted walls and bays come out as steps.

Next, each room was planned from four inputs: the browser's motion with the
camera taken to be at the sensor (as the page does) and at its real place, the
iPad's motion, and ARKit's poses. The mean overlap was 0.72, 0.73, 0.78 and 0.77:
better poses alone do not make better plans.

- **Ceilings came out too low** (median 3.4 % over the 72 plans), floors
  within a centimetre or two. Against the mesh, the network sees a ceiling at a
  flat angle too near: by 2 to 4 % where the ray rises 0.3 to 0.45 m per metre
  of depth, by 5 to 14 % below, and right where it is steeper, in the rooms used
  for tuning and in those kept aside. Heights now count only pixels steeper than
  0.45, if there are any: 2.2 %. The rooms' shapes got no better, perhaps a
  little worse: 0.79 before and 0.77 after, mostly by the small bathroom above,
  which now gives no usable plan with the iPad's motion either.
- **A plan can tell when it is probably wrong.** Shapes jump when settings
  change a little, most where they are wrong. `FloorPlanner::agreement` makes the
  plan again with four slightly other settings and gives the mean overlap with
  them. With the tracker as it is now, 12 of the 72 plans were badly wrong
  (overlap under 0.7). An agreement under 0.8 found 10 of them, and also 10 of
  the 60 others, 3 of those good ones (over 0.8). Of the 52 plans that pass, 2
  are badly wrong. The limit was chosen on these plans. The page then asks to
  film again.
- **One wall measured with a tape helps, two are better.** Distances between
  facing walls were compared with the mesh's wall faces themselves, in the plans
  that pass the check above and lie over 0.8 on the real room (browser's and
  iPad's motion). In the middle they are 3 % off, 2 of 5 of them over 5 %, and
  2 % too short. With the longest one taken as measured:

  | Median error | as estimated | longest wall measured |
  |---|---|---|
  | Distance across it | 4.1 % | 3.2 % |
  | The two multiplied (area) | 6.2 % | 3.2 % |

  A second wall, across the first, sets the other direction too, but not
  recesses: the few other distances got no better. The ceiling keeps its
  height: scaled along, its error grew from 3 to 4 %. This was computed with
  exact lengths; nobody has measured a room for it yet.

An earlier version of this page said that walls come out 5 % too far apart, and
gave a larger gain. That was wrong: it was measured against the outlines used
for the overlap, which are drawn a little inside the real walls. The overlaps
here are therefore a little low, for all versions alike. With the true
depth, the distances are right in the middle (0.0 %), and 2 % off either way.

For the overlaps in the points above, the outlines of six rooms, which the
mesh gave wrongly, were drawn again by hand from the mesh's walls, and of
several rooms in a plan the one that fits best counts. The numbers further up are
older and without that. The numbers for the warning are from before the tracker
began to drop observations over 1 px: since then, over 54 plans, 11 were badly
wrong and the warning found 7.

Tried and left out: the true depth instead of the network's (an overlap of
0.78 instead of 0.76, so a better network would hardly give better shapes), the ceiling's height that all
pictures agree with best (often far too low), and an assumed height where no
ceiling is found (no better).

An update takes about 55 ms on a desktop core, the final pass 1.1 s,
and the agreement about 5 s more, after the plan is shown.

## Limits

- **No phone has finished a plan live in a real home yet**, only recordings of
  real rooms were used. An iPhone got as far as a first room. A bare ceiling filling the picture cannot be measured: show
  where it meets a wall, and move while doing so. The sizes are estimates, not for contracts or
  building work.
- Walls stand at right angles, and the ceiling is level and one height.
- Windows are not found, nor doors that nobody walked through; rooms not
  entered are left out.
- Cupboards up to the ceiling count as walls. What was not seen is guessed.
