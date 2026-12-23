#!/usr/bin/env python3
"""How well a plan of an ARKitScenes room covers the real one.

    python3 scripts/floor_plan/score_plan.py --video 43828402 --room room \\
        --poses room/traj.csv --plan room/plan.svg [--picture over.png]

`room` was made by arkit_home.py, `traj.csv` by bindings/wasm's replay and
`plan.svg` by examples/objects_floor_plan.rs. Prints the overlap of the plan
with the real room: their common area over that of both together, 1 at best.

The real room is what can be seen from ARKit's path between the walls of the
LiDAR mesh (downloaded, up to some 60 MB), cut off at doors unless a fifth of the
walk was behind them. The plan is laid on it by the two paths, then moved by
less than about a metre and 10 degrees to fit best; its size stays. In small
rooms full of glass and cupboards the real room itself can come out wrong:
look at the picture. Needs numpy, scipy and opencv.
"""
import argparse
import csv
import io
import re
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

URL = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw"
CELLS = 20  # per metre


def read_mesh(path):
    """Corners of the triangles, from a binary little-endian .ply."""
    types = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4"}
    header, body = path.read_bytes().split(b"end_header\n", 1)
    vertex, count, element, face = [], {}, None, None
    for word in map(str.split, header.decode().splitlines()):
        if word[0] == "element":
            element = word[1]
            count[element] = int(word[2])
        elif word[0] == "property" and element == "vertex":
            vertex.append((word[2], "<" + types[word[1]]))
        elif word[0] == "property" and word[1] == "list":
            face = np.dtype([("n", "<" + types[word[2]]), ("i", "<" + types[word[3]], 3)])
    v = np.frombuffer(body, np.dtype(vertex), count["vertex"])
    f = np.frombuffer(body, face, count["face"], v.nbytes)
    return np.column_stack([v["x"], v["y"], v["z"]]).astype(float)[f["i"]]


def real_room(triangles, path):
    """Grids (row: y) of the room and of the walls, and their corner."""
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    up, middle = normal[:, 2] / (2 * area + 1e-12), triangles.mean(1)
    z = middle[:, 2]

    def peak(which):
        n, edges = np.histogram(z[which], np.arange(z.min() - 0.1, z.max() + 0.1, 0.02), weights=area[which])
        return edges[np.convolve(n, [1, 1, 1], "same").argmax()] + 0.01

    floor = peak(up > 0.9)
    ceiling = peak((abs(up) > 0.9) & (z > floor + 1.9))
    flat = triangles[:, :, :2]
    low = np.minimum(flat.min((0, 1)), path.min(0)) - 1.5
    high = np.maximum(flat.max((0, 1)), path.max(0)) + 1.5
    width, height = ((high - low) * CELLS).astype(int)
    wall = np.zeros((height, width), np.uint8)
    at = ((middle[(abs(up) < 0.25) & (z > ceiling - 0.6) & (z < ceiling - 0.05), :2] - low) * CELLS).astype(int)
    wall[at[:, 1], at[:, 0]] = 1
    wall = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, np.ones((5, 5)))
    mesh = np.zeros_like(wall)
    for t in ((flat - low) * CELLS).astype(np.int32):
        cv2.fillConvexPoly(mesh, t, 1)
    mesh = cv2.morphologyEx(mesh, cv2.MORPH_CLOSE, np.ones((13, 13)))

    seen, along = np.zeros_like(wall), np.arange(0, 9 * CELLS, 0.7)
    for p in (path[::5] - low) * CELLS:
        for angle in np.linspace(0, 2 * np.pi, 720, endpoint=False):
            x, y = (p[0] + along * np.cos(angle)).astype(int), (p[1] + along * np.sin(angle)).astype(int)
            inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
            x, y = x[inside], y[inside]
            hit = np.flatnonzero(wall[y, x])
            end = hit[0] if len(hit) else len(x)
            seen[y[:end], x[:end]] = 1
    room = cv2.morphologyEx(seen & mesh, cv2.MORPH_OPEN, np.ones((9, 9)))
    door = int(0.9 * CELLS)
    wide = cv2.morphologyEx(room, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (door, door)))
    _, parts = cv2.connectedComponents(wide)
    at = ((path - low) * CELLS).astype(int)
    visits = np.bincount(parts[at[:, 1], at[:, 0]], minlength=parts.max() + 1)
    visits[0] = 0
    kept = np.isin(parts, np.flatnonzero(visits > 0.2 * visits.sum())).astype(np.uint8)
    room &= cv2.dilate(kept, np.ones((9, 9)))
    outlines, _ = cv2.findContours(room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(room, outlines, -1, 1, -1)
    return room, wall, low


def read_plan(path):
    """The rooms' outlines in the poses' world."""
    svg = path.read_text()
    outlines = re.findall(r'<polygon points="([^"]+)"', svg)
    if not outlines:
        return []
    yaw, left, top = map(float, re.search(r"turned by (\S+) rad; .* at (\S+),(\S+) m", svg).groups())
    points = (np.array(re.findall(r"-?\d+\.?\d*", o), float).reshape(-1, 2) for o in outlines)
    return [(p * [0.01, -0.01] + [left, top]) @ turn(yaw).T for p in points]


def turn(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def read_room(video, room):
    """real_room() of a folder of arkit_home.py, and ARKit's path in it."""
    mesh = room / "mesh.ply"
    if not mesh.exists():
        with urllib.request.urlopen(f"{URL}/metadata.csv") as f:
            rows = csv.DictReader(io.TextIOWrapper(f))
            fold = next(r["fold"] for r in rows if r["video_id"] == video)
        part = mesh.with_suffix(".part")
        urllib.request.urlretrieve(f"{URL}/{fold}/{video}/{video}_3dod_mesh.ply", part)
        part.rename(mesh)
    arkit = np.load(room / "arkit.npz")
    path = arkit["place"][:, :2]
    return real_room(read_mesh(mesh), path), arkit["t"], path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--room", type=Path, required=True, help="arkit_home.py's --out")
    ap.add_argument("--poses", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--picture", type=Path)
    args = ap.parse_args()

    (room, wall, low), times, path = read_room(args.video, args.room)
    plan = read_plan(args.plan)
    if not plan:
        print("overlap 0.000 (no room in the plan)")
        return

    with open(args.poses) as f:
        rows = [r for r in csv.DictReader(f) if r["status"] not in ("wait", "init")]
    t = np.array([float(r["t"]) for r in rows])
    both = (times >= t[0]) & (times <= t[-1])
    ours = np.column_stack([np.interp(times[both], t, [float(r[k]) for r in rows]) for k in "xy"])
    from_, to = ours.mean(0), path[both].mean(0)
    u, _, v = np.linalg.svd((path[both] - to).T @ (ours - from_))
    start = u @ np.diag([1, np.linalg.det(u @ v)]) @ v

    def place(p, x):
        return (p - from_) @ turn(x[0]).T + to + x[1:]

    def grid(x):
        g = np.zeros_like(room)
        for p in plan:
            cv2.fillPoly(g, [np.round((place(p, x) - low) * CELLS * 16).astype(np.int32)], 1, shift=4)
        return g

    def overlap(x):
        g = grid(x)
        return (g & room).sum() / max(1, (g | room).sum())

    angle, steps = np.arctan2(start[1, 0], start[0, 0]), np.arange(-0.6, 0.61, 0.2)
    tries = [np.array([angle + a, x, y]) for a in np.radians(np.arange(-9, 9.1, 3)) for x in steps for y in steps]
    best = max(tries, key=overlap)
    simplex = best + np.vstack([np.zeros(3), np.diag([0.06, 0.25, 0.25])])
    best = minimize(lambda x: -overlap(x), best, method="Nelder-Mead", options={"initial_simplex": simplex}).x
    size = [g.sum() / CELLS**2 for g in (room, grid(best))]
    print(f"overlap {overlap(best):.3f} (real {size[0]:.1f} m2, plan {size[1]:.1f} m2)")
    if args.picture:
        picture = np.full((*room.shape, 3), 255, np.uint8)
        picture[room > 0], picture[wall > 0] = (225, 240, 225), (60, 60, 60)
        picture = cv2.resize(picture[::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)

        def pixels(p):
            return [np.round((p - low) * CELLS * 3 * [1, -1] + [0, 3 * room.shape[0]]).astype(np.int32)]

        for p in plan:
            cv2.polylines(picture, pixels(place(p, best)), True, (230, 110, 30), 4, cv2.LINE_AA)
        cv2.polylines(picture, pixels(path), False, (60, 160, 60), 2, cv2.LINE_AA)
        cv2.imwrite(str(args.picture), picture)


if __name__ == "__main__":
    main()
