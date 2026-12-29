#!/usr/bin/env python3
"""Product boxes in every frame of a store video, as the CSV that
`objects_store_map` reads (`frame,score,x_min,y_min,x_max,y_max`, pixels of the
frames given).

    python3 scripts/store_map/detect_products.py --frames frames --model sku110k-yolo11-s640.onnx \
        --out boxes.csv

The model is any one-class YOLOv8/YOLO11 ONNX export with a fixed square input
and an output of [1, 5, N] (cx, cy, w, h, score), such as the SKU-110K ones at
https://huggingface.co/chistopat/sku110k-yolo11-object-detector. Check a
model's licence before using it: SKU-110K is for non-commercial use.

A frame is cut into overlapping square tiles, because shelf products are small
in a frame shrunk to the model's input.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def tiles(width, height, count):
    """`count` tiles along the long side, as wide as the short side."""
    side = min(width, height)
    if count == 1:
        return [(0, 0, max(width, height))]
    starts = np.linspace(0, max(width, height) - side, count).round().astype(int)
    return [(s, 0, side) if width > height else (0, s, side) for s in starts]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tiles", type=int, default=2)
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.5)
    ap.add_argument("--max-side", type=float, default=0.45, help="largest box, as a share of the frame's side")
    ap.add_argument("--every", type=int, default=1, help="look at every n-th frame only")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: all)")
    args = ap.parse_args()

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    entry = session.get_inputs()[0]
    size = entry.shape[2]
    rows, spent = [], []
    files = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[::args.every]
    for path in files:
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        started = time.perf_counter()
        boxes, scores = [], []
        for x0, y0, side in tiles(width, height, args.tiles):
            crop = image[y0:y0 + side, x0:x0 + side]
            scale = size / side
            small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            canvas = np.full((size, size, 3), 114, np.uint8)
            canvas[:small.shape[0], :small.shape[1]] = small[:size, :size]
            blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
            out = session.run(None, {entry.name: blob})[0][0].T
            out = out[out[:, 4] > args.score]
            for cx, cy, w, h, score in out:
                x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                # A box cut by a tile's inner edge is whole in the next tile.
                inner = [x0 > 0 and x1 < 3, y0 > 0 and y1 < 3,
                         x0 + side < width and x2 > size - 3, y0 + side < height and y2 > size - 3]
                if any(inner) or w > args.max_side * size or h > args.max_side * size:
                    continue
                boxes.append([x0 + x1 / scale, y0 + y1 / scale, w / scale, h / scale])
                scores.append(float(score))
        keep = cv2.dnn.NMSBoxes(boxes, scores, args.score, args.nms) if boxes else []
        spent.append(time.perf_counter() - started)
        for i in np.array(keep).flatten():
            x, y, w, h = boxes[i]
            rows.append(f"{path.name},{scores[i]:.3f},{x:.1f},{y:.1f},{x + w:.1f},{y + h:.1f}")
    args.out.write_text("frame,score,x_min,y_min,x_max,y_max\n" + "\n".join(rows) + "\n")
    print(f"{len(files)} frames, {len(rows)} boxes, {1e3 * np.mean(spent):.0f} ms per frame -> {args.out}")


if __name__ == "__main__":
    main()
