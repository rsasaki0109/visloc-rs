#!/usr/bin/env python3
"""Named boxes in the frames of a room's video, as the CSV that
`examples/objects_room_map.rs` reads
(`frame,class,score,x_min,y_min,x_max,y_max`, pixels of the tracked frames,
classes numbered as in `things.json`).

    python3 scripts/room_map/detect_things.py --frames frames --width 360 \
        --model model_quantized.onnx --out boxes.csv

The model is D-FINE-S trained on Objects365 as
https://huggingface.co/onnx-community/dfine_s_obj365-ONNX has it (Apache-2.0).
Needs numpy, onnxruntime and opencv-python-headless.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

SIZE = 640
THINGS = Path(__file__).parents[2] / "bindings/room-web/web/things.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True, help="pictures, in the order of their names")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=float, help="of the tracked frames, if the pictures are larger")
    ap.add_argument("--things", type=Path, default=THINGS)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--score", type=float, default=0.4)
    args = ap.parse_args()

    own = {i: k for k, c in enumerate(json.loads(args.things.read_text())) for i in c["ids"]}
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    pictures = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    boxes = 0
    with args.out.open("w") as out:
        out.write("frame,class,score,x_min,y_min,x_max,y_max\n")
        for i in range(0, len(pictures), args.every):
            picture = cv2.imread(str(pictures[i]))
            height, width = picture.shape[:2]
            k = args.width / width if args.width else 1.0
            square = cv2.resize(picture, (SIZE, SIZE))[:, :, ::-1].transpose(2, 0, 1)[None]
            logits, places = session.run(["logits", "pred_boxes"], {name: square.astype(np.float32) / 255})
            classes, best = logits[0].argmax(1), logits[0].max(1)
            for n in np.flatnonzero(best > np.log(args.score / (1 - args.score))):
                if int(classes[n]) not in own:
                    continue
                x, y, w, h = places[0, n] * np.array([width, height, width, height]) * k
                score = 1 / (1 + np.exp(-best[n]))
                out.write(f"{i},{own[int(classes[n])]},{score:.4f},{x - w / 2:.2f},{y - h / 2:.2f},{x + w / 2:.2f},{y + h / 2:.2f}\n")
                boxes += 1
    print(f"{boxes} boxes in {len(range(0, len(pictures), args.every))} pictures")


if __name__ == "__main__":
    main()
