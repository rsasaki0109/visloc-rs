#!/usr/bin/env python3
"""Score a store map against the virtual store it was made from.

    python3 scripts/store_map/evaluate_store_map.py --map store_map.json --truth store/truth.json

The map is aligned to the truth by the camera path (similarity transform), so
its scale is judged apart: the scale error of the map as it is comes first.
A product counts as found when a map product's centre lies within half its
width and height of it, one to one; products never well in view (centre in the
picture, nearer than 4 m, 20 degrees or more off the shelf's plane, in at
least 10 frames) are not asked for.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def similarity(a, b):
    """s, R, t with b ~ s R a + t (Umeyama)."""
    ma, mb = a.mean(0), b.mean(0)
    u, d, vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    e = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ e @ vt
    s = np.trace(np.diag(d) @ e) / ((a - ma) ** 2).sum(1).mean()
    return s, r, mb - s * r @ ma


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--truth", type=Path, required=True)
    args = ap.parse_args()
    store, truth = json.loads(args.map.read_text()), json.loads(args.truth.read_text())
    poses = np.array(truth["poses"])
    index = [int(Path(f["name"]).stem) for f in store["frames"]]
    path = np.array([f["position"] for f in store["frames"]])
    s, r, t = similarity(path, poses[index][:, :, 3])
    error = np.linalg.norm(s * path @ r.T + t - poses[index][:, :, 3], axis=1)
    length = np.linalg.norm(np.diff(poses[:, :, 3], axis=0), axis=1).sum()
    print(f"focal {store['focal'][0] / store['boxScale']:.1f} px (true {truth['focal']:.1f})")
    print(f"scale as mapped: {100 * (1 / s - 1):+.1f} %; up is off by {np.degrees(np.arccos(np.clip(r[2, 2], -1, 1))):.2f} deg")
    print(f"path {length:.1f} m, {len(path)} poses: error rms {100 * np.sqrt((error ** 2).mean()):.1f} cm, largest {100 * error.max():.1f} cm")

    last = store["frames"][-1]
    place = lambda p: s * r @ np.asarray(p) + t
    print(f"shelves: {len(last['faces'])} mapped, {len(truth['shelves'])} in the store")
    for f in last["faces"]:
        ends = [place(np.array(f["origin"]) + np.array(f["along"]) * u + [0, 0, 1]) for u in f["u"]]
        n = r @ np.array(f["normal"])
        best = max(truth["shelves"], key=lambda k: np.dot(k["normal"], n[:2]) - np.abs((np.mean(ends, 0)[:2] - k["start"]) @ k["normal"]))
        off = [(e[:2] - np.array(best["start"])) @ best["normal"] for e in ends]
        angle = np.degrees(np.arccos(np.clip(np.dot(best["normal"], n[:2]), -1, 1)))
        print(f"  {best['name']:13s} {np.linalg.norm(ends[1] - ends[0]):.2f} m of {best['length']:.2f} m, "
              f"off by {100 * np.mean(off):+.1f} cm and {angle:.1f} deg")

    center = np.array([[*p["at"][:2], p["at"][2] + p["h"] / 2] for p in truth["products"]])
    size = np.array([[p["w"], p["h"]] for p in truth["products"]])
    normal = np.array([[*truth["shelves"][p["shelf"]]["normal"], 0] for p in truth["products"]])
    views = np.zeros(len(center), int)
    for m in poses:
        c = (center - m[:, 3]) @ m[:, :3]
        z = np.maximum(c[:, 2], 1e-6)
        x, y = truth["focal"] * c[:, 0] / z, truth["focal"] * c[:, 1] / z
        ray = m[:, 3] - center
        d = np.linalg.norm(ray, axis=1)
        views += ((c[:, 2] > 0.1) & (abs(x) < truth["width"] / 2) & (abs(y) < truth["height"] / 2) & (d < 4)
                  & ((ray * normal).sum(1) / d > np.sin(np.radians(20))))
    asked = views >= 10
    mapped, sizes = [], []
    for face, u0, u1, v0, v1, *_ in last["products"]:
        f = last["faces"][face]
        mapped.append(place(np.array(f["origin"]) + np.array(f["along"]) * (u0 + u1) / 2 + [0, 0, (v0 + v1) / 2]))
        sizes.append([s * (u1 - u0), s * (v1 - v0)])
    mapped, sizes = np.array(mapped), np.array(sizes)
    pairs = []
    for j, m in enumerate(mapped):
        d = m - center
        flat = np.hypot(d[:, 0], d[:, 1])
        ok = (flat < size[:, 0] / 2 + 0.03) & (abs(d[:, 2]) < size[:, 1] / 2)
        pairs += [(np.linalg.norm(d[i]), i, j) for i in np.flatnonzero(ok)]
    used_i, used_j, found = set(), set(), []
    for d, i, j in sorted(pairs):
        if i not in used_i and j not in used_j:
            used_i.add(i), used_j.add(j), found.append((d, i, j))
    hit = sum(asked[i] for _, i, _ in found)
    d = np.array([f[0] for f in found])
    w = np.array([abs(sizes[j] - size[i]) for _, i, j in found])
    print(f"products: {hit} of {asked.sum()} well-seen ones found ({100 * hit / asked.sum():.0f} %), "
          f"{len(found)} of {len(mapped)} mapped ones are right ({100 * len(found) / len(mapped):.0f} %)")
    print(f"  placed within {100 * np.median(d):.1f} cm (median), {100 * np.quantile(d, .9):.1f} cm (90 %); "
          f"width and height off by {100 * np.median(w[:, 0]):.1f} and {100 * np.median(w[:, 1]):.1f} cm (median)")


if __name__ == "__main__":
    main()
