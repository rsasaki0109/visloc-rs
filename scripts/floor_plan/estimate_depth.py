#!/usr/bin/env python3
"""Disparity maps of a video's frames with Depth Anything V2 Small, for
examples/objects_floor_plan.rs and the demo of bindings/plan-web.

    python3 scripts/floor_plan/estimate_depth.py --model model_fp16.onnx --frames home/frames --out depth.bin

The model is onnx/model_fp16.onnx of
https://huggingface.co/onnx-community/depth-anything-v2-small (Apache-2.0).
Needs onnxruntime, opencv and numpy. The file: `DEPTH1\\0\\0`, width, height
and count (u32), then per map its frame (u32) and the disparity, stretched to
0..65535 (u16), all little-endian: every fourth pixel of the network's map.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

SHORT = 252  # px, short side of the network's picture
MEAN, SPREAD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=10)
    args = ap.parse_args()
    session = onnxruntime.InferenceSession(str(args.model))
    names = sorted(p for p in args.frames.iterdir() if p.suffix in (".jpg", ".png"))
    chosen = list(range(args.every // 2, len(names), args.every))
    data = b""
    for i in chosen:
        image = cv2.cvtColor(cv2.imread(str(names[i])), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        size = [round(v * SHORT / min(h, w) / 14) * 14 for v in (w, h)]
        x = (cv2.resize(image, size, interpolation=cv2.INTER_AREA) / 255 - MEAN) / SPREAD
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        z = session.run(None, {session.get_inputs()[0].name: x})[0][0][2::4, 2::4].astype(np.float64)
        z = (z - z.min()) / max(np.ptp(z), 1e-9)
        if not data:
            data = b"DEPTH1\0\0" + np.array([z.shape[1], z.shape[0], len(chosen)], "<u4").tobytes()
        data += np.array([i], "<u4").tobytes() + np.round(z * 65535).astype("<u2").tobytes()
    args.out.write_bytes(data)


if __name__ == "__main__":
    main()
