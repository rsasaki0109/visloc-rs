#!/usr/bin/env python3
"""The store map as a video: the phone's picture with its product boxes on the
left, the map growing around the walker on the right.

    python3 scripts/store_map/render_store_map.py --map store_map.json --frames frames \
        --three three.module.js --out store_map.mp4 [--boxes boxes.csv] [--note "..."]

`--map` is `objects_store_map`'s output. A map is drawn from the frame on at
which its boxes had come in, and stays until the next, so nothing is drawn
before it was known. The boxes on the phone's picture are the map's products
as the current pose sees them, or with `--boxes` that file's boxes of the
frame. Shelf depth and the walker are drawn for looks: the map holds neither.
"""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from browser import render

HEIGHT, RIGHT = 1080, 1312
FOV = 26.0
ELEVATION = math.radians(42)
BLUE = (47, 123, 255)


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Map:
    """The map file, with a pose for every video frame."""

    def __init__(self, path, names):
        d = json.loads(Path(path).read_text())
        self.frames = d["frames"]
        self.f, self.c, self.scale = d["focal"], d["principalPoint"], d["boxScale"]
        index = {n: i for i, n in enumerate(names)}
        self.ready = [index[f["ready"]] for f in self.frames]
        self.at = np.array([index[f["name"]] for f in d["path"]])
        self.position = np.array([f["position"] for f in d["path"]])
        q = np.array([f["rotation"] for f in d["path"]])
        for i in range(1, len(q)):
            if q[i] @ q[i - 1] < 0:
                q[i] = -q[i]
        self.q = q

    def pose(self, i):
        p = np.array([np.interp(i, self.at, self.position[:, k]) for k in range(3)])
        q = np.array([np.interp(i, self.at, self.q[:, k]) for k in range(4)])
        return rotation(q / np.linalg.norm(q)), p

    def project(self, r, p, points):
        """Pixels of the video's frames, and depths."""
        c = (np.asarray(points) - p) @ r
        z = np.maximum(c[:, 2], 1e-6)
        uv = np.stack([self.f[0] * c[:, 0] / z + self.c[0], self.f[1] * c[:, 1] / z + self.c[1]], 1)
        return uv / self.scale, c[:, 2]


def corners(face, u0, u1, v0, v1):
    o, a = np.array(face["origin"]), np.array(face["along"])
    return np.array([o + a * u + [0, 0, v] for u, v in ((u0, v1), (u1, v1), (u1, v0), (u0, v0))])


def visible(store, r, p, face_list, items, size):
    """Which map products the phone sees, and their corners in its picture."""
    quads, seen = [], []
    for t in items:
        a = np.array([math.cos(t["yaw"]), math.sin(t["yaw"]), 0])
        (w, h), at = t["size_to"], t["to"]
        quad = np.array([at + a * u + [0, 0, v] for u, v in ((-w / 2, h), (w / 2, h), (w / 2, 0), (-w / 2, 0))])
        uv, z = store.project(r, p, quad)
        middle, ray = uv.mean(0), quad.mean(0) - p
        # `along` is to the right of someone in front, so this is into the shelf.
        into = ray @ np.array([-a[1], a[0], 0]) / np.linalg.norm(ray)
        ok = z.min() > 0.1 and np.all((middle > 0) & (middle < size)) and into > 0.2 and np.linalg.norm(ray) < 5
        for f in face_list if ok else []:
            # Hidden by a face that the ray crosses on its way.
            o, b = np.array(f["origin"]), np.array(f["along"])
            n = np.array([-b[1], b[0], 0])
            if abs(ray @ n) > 1e-6:
                s = (o - p) @ n / (ray @ n)
                hit = p + s * ray - o
                ok = ok and not (0 < s < 0.93 and f["u"][0] < hit @ b < f["u"][1] and hit[2] < f["top"])
        quads.append(uv)
        seen.append(bool(ok))
    return quads, seen


class Tracks:
    """The map is rebuilt from scratch at each update. This carries its
    products from one update to the next (the same place is the same product),
    so that they appear once and move smoothly."""

    def __init__(self, store, frames_dir, names, work):
        self.store, self.dir, self.names, self.work = store, frames_dir, names, work
        self.items, self.textures, self.colors = [], [], []

    def texture(self, face, product):
        """The product's picture from its best view, seen from the front."""
        _, u0, u1, v0, v1, _, view, _ = product
        f = self.store.frames[view]
        uv, _ = self.store.project(rotation(f["rotation"]), np.array(f["position"]), corners(face, u0, u1, v0, v1))
        h = 192
        w = int(np.clip(h * (u1 - u0) / (v1 - v0), 32, 384))
        image = cv2.imread(str(self.dir / f["name"]))
        m = cv2.getPerspectiveTransform(uv.astype(np.float32), np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
        crop = cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        name = f"textures/{len(self.textures):05d}.jpg"
        cv2.imwrite(str(self.work / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        b, g, r = crop.reshape(-1, 3).mean(0) * 0.75
        self.textures.append(name)
        self.colors.append(f"rgb({r:.0f},{g:.0f},{b:.0f})")
        side = np.linalg.norm(uv[0] - uv[3]) * np.linalg.norm(uv[0] - uv[1])
        return len(self.textures) - 1, side

    def update(self, frame, now, boards):
        left = list(self.items)
        self.items = []
        for p in frame["products"]:
            face = frame["faces"][p[0]]
            _, u0, u1, v0, v1 = p[:5]
            v0 = min(boards[p[0]], key=lambda b: abs(b - v0)) if boards[p[0]] else v0
            at = np.array(face["origin"]) + np.array(face["along"]) * (u0 + u1) / 2 + [0, 0, v0]
            size = np.array([u1 - u0, v1 - v0])
            old = min(left, key=lambda t: np.linalg.norm(t["to"] - at), default=None)
            if old is not None and np.linalg.norm(old["to"] - at) < 0.5 * min(size):
                left = [t for t in left if t is not old]
                old.update(to=at, size_to=size, yaw=math.atan2(face["along"][1], face["along"][0]))
                f = self.store.frames[p[6]]
                box = f["boxes"][p[7]]
                if (box[2] - box[0]) * (box[3] - box[1]) > 1.7 * old["area"]:
                    old["texture"], _ = self.texture(face, p)
                    old["area"] = (box[2] - box[0]) * (box[3] - box[1])
                self.items.append(old)
                continue
            texture, _ = self.texture(face, p)
            box = self.store.frames[p[6]]["boxes"][p[7]]
            self.items.append({
                "to": at, "at": at, "size_to": size, "size": size, "texture": texture,
                "area": (box[2] - box[0]) * (box[3] - box[1]), "born": now + len(self.items) % 5,
                "yaw": math.atan2(face["along"][1], face["along"][0])})


def shelf_boards(frame, index):
    """Heights the products of a face stand at, one per row."""
    v = sorted(p[3] for p in frame["products"] if p[0] == index)
    rows = []
    for b in v:
        if rows and b - rows[-1][0] < 0.12:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [float(np.median(r)) for r in rows if len(r) >= 3]


def dashes(path, step=0.3, on=0.17):
    """Dashes along a polyline."""
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(d) > 1e-6])
    d, path = d[keep], path[keep]
    point = lambda s: [float(np.interp(s, d, path[:, k])) for k in range(2)]
    return [[point(s), point(min(s + on, d[-1]))] for s in np.arange(0, d[-1] - 0.05, step)]


def smooth(values, sigma):
    """Gaussian smoothing along the frames, ends held."""
    n = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    padded = np.pad(values, ((n, n), (0, 0)), "edge")
    return np.stack([np.convolve(padded[:, k], kernel / kernel.sum(), "valid") for k in range(values.shape[1])], 1)


def face_extent(frame, index):
    """Along a face: what its points and its products cover."""
    face = frame["faces"][index]
    u = [*face["u"], *(v for p in frame["products"] if p[0] == index for v in p[1:3])]
    return [min(u), max(u)]


def fit_distance(points, target, azimuth, elevation, aspect, margin=0.92):
    """How far the camera stands to keep `points` in view."""
    back = np.array([math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
    side = np.array([-math.sin(azimuth), math.cos(azimuth), 0])
    up = np.cross(back, side)
    tan = math.tan(math.radians(FOV / 2)) * margin
    d = points - target
    return max(np.max(np.abs(d @ side) / (tan * aspect) + d @ back), np.max(np.abs(d @ up) / tan + d @ back))


def build_scene(store, boxes, frames_dir, names, work, hold, size):
    """`names` are the video's frames; the last one is held for `hold` more
    while the view goes around the map."""
    count = len(names) + hold
    names = names + names[-1:] * hold
    poses = [store.pose(i) for i in range(count)]
    walker = np.array([p - 0.38 * np.array([r[0, 2], r[1, 2], 0]) / np.hypot(r[0, 2], r[1, 2]) for r, p in poses])
    walker = smooth(walker, 3)
    speed = np.concatenate([[0], np.linalg.norm(np.diff(walker[:, :2], axis=0), axis=1)])
    walked = np.cumsum(speed)

    # The final map only frames the view, and lines the floor up with the shelves.
    last = store.frames[-1]
    yaw = 0.0
    if last["faces"]:
        a = last["faces"][0]["along"]
        yaw = math.atan2(a[1], a[0]) % (math.pi / 2)
        yaw = yaw - math.pi / 2 if yaw > math.pi / 4 else yaw
    around = [[*w[:2], 0.0] for w in walker] + [c for f in last["faces"] for c in corners(f, *f["u"], 0, f["v"][1])]
    around = np.array(around)
    turn = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    flat = around[:, :2] @ turn.T
    low, high = flat.min(0) - 0.9, flat.max(0) + 0.9
    base = np.array([[x, y] for x in (low[0], high[0]) for y in (low[1], high[1])]) @ turn

    # The view follows the phone's direction from behind the walker, and
    # widens with the map.
    heading = np.unwrap([math.atan2(r[1, 2], r[0, 2]) for r, _ in poses])[:, None]
    azimuths = smooth(heading, 40)[:, 0] + math.pi + math.radians(28)
    t = np.clip((np.arange(count) - (count - hold)) / max(hold, 1), 0, 1)
    azimuths = azimuths + math.radians(150) * t * t * (3 - 2 * t)
    targets, seen, k = [], [], -1
    for i in range(count):
        while k + 1 < len(store.ready) and store.ready[k + 1] <= i:
            k += 1
            f = store.frames[k]
            seen = [c for j, face in enumerate(f["faces"]) for c in corners(face, *face_extent(f, j), 0, face["v"][1])]
        points = np.array([[*walker[i][:2] + [dx, dy], 0] for dx in (-1.6, 1.6) for dy in (-1.6, 1.6)] + seen)
        targets.append([*(points[:, :2].min(0) + points[:, :2].max(0)) / 2, 0.7])
        targets[-1] += [fit_distance(np.vstack([points, points + [0, 0, 0.15], [*walker[i][:2], 1.8]]), np.array(targets[-1][:3]),
                                     azimuths[i], ELEVATION, RIGHT / HEIGHT, 0.8)]
    targets = smooth(np.array(targets), 25)

    tracks = Tracks(store, frames_dir, names, work)
    frames, counts, overlays = [], [], []
    k = -1
    faces, boards = [], []
    for i in range(count):
        while k + 1 < len(store.ready) and store.ready[k + 1] <= i:
            k += 1
            current = store.frames[k]
            boards = [shelf_boards(current, j) for j in range(len(current["faces"]))]
            tracks.update(current, i, boards)
            faces = [{"origin": f["origin"], "along": f["along"], "u": face_extent(current, j), "depth": 0.45,
                      "top": f["v"][1] + 0.05, "boards": boards[j]} for j, f in enumerate(current["faces"])]
        r, p = poses[i]
        items, overlay = [], []
        quads, in_view = visible(store, r, p, faces, tracks.items, size)
        if boxes is not None:
            seen_boxes = np.array(boxes.get(names[i], [])).reshape(-1, 4)
            overlay = [[(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])] for b in seen_boxes]
        for t, quad, seen in zip(tracks.items, quads, in_view):
            t["at"] = t["at"] + (t["to"] - t["at"]) * 0.25
            t["size"] = t["size"] + (t["size_to"] - t["size"]) * 0.25
            grow = np.clip((i - t["born"]) / 7, 0, 1)
            if grow <= 0:
                continue
            grow = 1 - (1 - grow) ** 3
            if boxes is None and seen:
                overlay.append([tuple(c) for c in quad])
            elif seen:
                x, y = quad.mean(0)
                seen = len(seen_boxes) and bool(np.any(
                    (np.abs(x - seen_boxes[:, [0, 2]].mean(1)) < 0.3 * (seen_boxes[:, 2] - seen_boxes[:, 0]))
                    & (np.abs(y - seen_boxes[:, [1, 3]].mean(1)) < 0.3 * (seen_boxes[:, 3] - seen_boxes[:, 1]))))
            items.append([t["texture"], *(round(float(v), 4) for v in (*t["at"], t["yaw"], *t["size"], 0.1, grow)), int(seen)])
        frames.append({
            "faces": faces, "products": items, "phone": p.tolist(),
            "person": {"x": walker[i][0], "y": walker[i][1], "yaw": heading[i][0], "walk": walked[i], "phone": p[2],
                       "reach": float(np.hypot(*(p[:2] - walker[i][:2]))), "pitch": -math.asin(r[2, 2]),
                       "stride": float(min(1, speed[max(0, i - 4):i + 5].mean() * 30 / 0.6))},
            "trail": dashes(walker[:i + 1, :2]) if i > 1 else [],
            "camera": [azimuths[i], ELEVATION, targets[i][3], *targets[i][:3]]})
        counts.append((len(faces), len(items)))
        overlays.append(overlay)
    scene = {"bounds": [*low, *high], "yaw": yaw, "textures": tracks.textures, "colors": tracks.colors, "frames": frames}
    (work / "scene.json").write_text(json.dumps(scene, default=float))
    return counts, overlays


def font(size, bold=False):
    for name in (["NotoSansCJK-Bold.ttc", "NotoSansCJK-Regular.ttc"] if bold else ["NotoSansCJK-Regular.ttc"]) + ["ipagp.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--boxes", type=Path)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--note", default="", help="small print under the phone's picture")
    ap.add_argument("--labels", default="棚,商品", help="what the two counters are called")
    ap.add_argument("--hold", type=float, default=3.5, help="seconds that the view goes around the finished map")
    ap.add_argument("--only", type=int, nargs="*", help="write these frames as pictures instead")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    names = sorted(p.name for p in args.frames.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    boxes = None
    if args.boxes:
        boxes = {}
        with open(args.boxes) as f:
            for row in csv.DictReader(f):
                boxes.setdefault(row["frame"], []).append([float(row[k]) for k in ("x_min", "y_min", "x_max", "y_max")])
    size = np.array(cv2.imread(str(args.frames / names[0])).shape[1::-1])
    work = args.out.with_suffix("")
    (work / "textures").mkdir(parents=True, exist_ok=True)
    (work / "drawn").mkdir(exist_ok=True)
    hold = round(args.hold * args.fps)
    counts, overlays = build_scene(Map(args.map, names), boxes, args.frames, names, work, hold, size)
    names += names[-1:] * hold
    small, big, unit = font(20), font(46, True), font(24)
    labels = args.labels.split(",")

    def save(i, png):
        right = Image.fromarray(cv2.cvtColor(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        left = Image.open(args.frames / names[i]).convert("RGB")
        s = HEIGHT / left.height
        width = round(left.width * s / 2) * 2
        left = left.resize((width, HEIGHT), Image.LANCZOS)
        d = ImageDraw.Draw(left)
        for q in overlays[i]:
            d.line([(x * s, y * s) for x, y in [*q, q[0]]], fill=BLUE, width=2)
        if args.note:
            w = d.textlength(args.note, font=small)
            d.rectangle([12, HEIGHT - 46, 28 + w, HEIGHT - 12], fill=(20, 22, 26))
            d.text((20, HEIGHT - 42), args.note, font=small, fill="white")
        frame = Image.new("RGB", (width + RIGHT, HEIGHT))
        frame.paste(left, (0, 0))
        frame.paste(right, (width, 0))
        d = ImageDraw.Draw(frame)
        x = width + 36
        for label, value in zip(labels, counts[i]):
            d.text((x, 28), label, font=unit, fill="#62666e")
            d.text((x, 56), str(value), font=big, fill="#202226")
            x += 130
        frame.save(work / "drawn" / f"{i:06d}.jpg", quality=95)

    render(Path(__file__).with_name("scene.html"), work, args.three, (RIGHT, HEIGHT),
           args.only or range(len(names)), save, args.workers)
    if not args.only:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(args.fps), "-i", str(work / "drawn/%06d.jpg"),
                        "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)], check=True)
        print(args.out)


if __name__ == "__main__":
    main()
