# Demo without a phone

`store.mp4` and `store.json` are a walk through a virtual store made by
`scripts/store_map/make_test_store.py`, as `tools/make_demo.py` writes them:
the video, its simulated IMU, the camera rig and the product boxes of every
frame (found beforehand, so that the demo needs no detector).

`result.json` and `result.jpg` are what the page made of that walk, kept by
`tools/record_result.mjs`: the map, the phone's path and the products' pictures.

The product pictures are cut out of
[SKUs_on_shelves_PL](https://huggingface.co/datasets/shelfwise-by-form/SKUs_on_shelves_PL)
(CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>), resized and placed
on drawn shelves. The brands on them belong to their owners.

`check.jpg` is a frame of the same video, to try the detector on.
