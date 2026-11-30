#!/usr/bin/env python3
"""Tile the per-environment field GIFs (scripts/make_field_vio_gif.py) into
one looping montage for the README.

  python3 scripts/make_field_montage.py --out docs/assets/hero_field_vislam.gif \\
      docs/assets/field/fomo_winter.gif docs/assets/field/fomo_night.gif ...

Each input is scaled to the cell width and padded to a common cell height;
inputs with fewer frames loop. A title cell fills an odd last slot.
Asset-generation tool, not part of CI.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageSequence

BG = (22, 24, 28)
TEXT = (230, 233, 237)
SUB = (160, 167, 176)


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gifs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cols", type=int, default=2)
    p.add_argument("--cell-width", type=int, default=400)
    p.add_argument("--frames", type=int, default=80)
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--colors", type=int, default=96)
    p.add_argument("--title", default="One VI-SLAM config,\nseven environments")
    p.add_argument("--subtitle", default="forest · night rain · racing drone\nindoor drone · parking garage\nharbor · 390 m deep wreck\n\nblue: VIO   magenta: + loop closure")
    args = p.parse_args()

    gap = 4
    cw = args.cell_width
    clips = []
    for g in args.gifs:
        im = Image.open(g)
        frames = [f.convert("RGB") for f in ImageSequence.Iterator(im)]
        s = cw / frames[0].width
        clips.append([f.resize((cw, round(f.height * s)), Image.LANCZOS) for f in frames])
    ch = max(c[0].height for c in clips)
    n = len(clips) + (len(clips) % args.cols != 0)
    rows = math.ceil(n / args.cols)
    W = args.cols * cw + (args.cols + 1) * gap
    H = rows * ch + (rows + 1) * gap

    title = Image.new("RGB", (cw, ch), BG)
    d = ImageDraw.Draw(title)
    d.multiline_text((18, 22), args.title, fill=TEXT, font=font(24), spacing=6)
    d.multiline_text((18, 100), args.subtitle, fill=SUB, font=font(14), spacing=5)

    def compose(k):
        canvas = Image.new("RGB", (W, H), BG)
        for i in range(n):
            x = gap + (i % args.cols) * (cw + gap)
            y = gap + (i // args.cols) * (ch + gap)
            if i < len(clips):
                f = clips[i][k % len(clips[i])]
                canvas.paste(f, (x, y + (ch - f.height) // 2))
            else:
                canvas.paste(title, (x, y))
        return canvas

    # One fixed palette for all frames: a grey ramp plus the overlay colours
    # of make_field_vio_gif.py at full and half strength (downscaling blends
    # thin lines into the background), so the blue estimate stays blue.
    base = [BG, TEXT, SUB, (32, 35, 41), (140, 146, 156), (70, 150, 240), (255, 255, 255),
            (245, 140, 60), (40, 200, 180), (142, 170, 120)]
    swatches = base + [tuple((a + b) // 2 for a, b in zip(c, (32, 35, 41))) for c in base[5:]]
    entries = [(v, v, v) for v in range(0, 256, max(1, 256 // (args.colors - len(swatches))))]
    entries = (entries + swatches)[:256]
    palette = Image.new("P", (1, 1))
    palette.putpalette([c for rgb in entries for c in rgb] + [0] * (768 - 3 * len(entries)))
    out = [compose(k).quantize(palette=palette, dither=Image.Dither.NONE) for k in range(args.frames)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(args.out, save_all=True, append_images=out[1:], duration=int(1000 / args.fps), loop=0,
                optimize=True)
    print(json.dumps({"out": str(args.out), "size": [W, H], "frames": len(out),
                      "bytes": args.out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
