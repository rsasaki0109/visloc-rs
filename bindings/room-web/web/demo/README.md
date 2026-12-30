# The example

A walk around two desks: the first 80 s of
`rgbd_dataset_freiburg3_long_office_household` of the
[TUM RGB-D dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
(J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers; IROS 2012;
CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>). Only its colour
pictures are used, compressed as `office.mp4`.

`office.json` has the camera and its poses, which the dataset measured with
motion capture, and the boxes that the page's detector found beforehand;
`office.bin` the feature tracks (`../replay.js` says how they are laid out).
`tools/make_demo.py` writes these.

`result.json` is what the page made of it, with a small picture of every thing,
kept by `tools/record_result.mjs`.
