#!/usr/bin/env python3
"""Photos to camera poses without a GPU: total time of visloc-rs and COLMAP.

    benchmark_cpu_total.py WORK_DIR [scene ...]

For each ETH3D DSLR training scene: downloads it (0.2-1.3 GB), shrinks the
photos to 1,600 px once for both tools, and times, one after the other,

- ``visloc-rs``: the whole ``gsplat_photos --cpu --steps 0`` process;
- ``colmap-incremental`` / ``colmap-global``: SIFT extraction and exhaustive
  matching (run once, counted in both) and the mapper, through pycolmap.

Both get the ground-truth focal length, held fixed, and at most 8,192 SIFT
features per photo. Scores are ``benchmark_eth3d_auc.py``'s. Appends one JSON
line per method to ``WORK_DIR/results.jsonl``. ``VISLOC_ARGS`` adds
``gsplat_photos`` flags, e.g. ``--exact-match``. Needs a release build of
``gsplat_photos``, pycolmap >= 4.2 (the PyPI wheel has no CUDA), numpy, Pillow
and py7zr. ``VISLOC_BENCH_THREADS`` caps COLMAP's threads and
``RAYON_NUM_THREADS`` visloc-rs's (default: every CPU).
Results: docs/eth3d_auc_benchmark.md, "Without a GPU".
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_eth3d_auc as auc

SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow",
          "office", "pipes", "terrace"]
PHOTOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "target", "release",
                      "examples", "gsplat_photos")


def prepare(scene, work):
    """The shrunk photos, their ground truth, and (focal, width, height)."""
    from PIL import Image

    out = os.path.join(work, scene)
    if not os.path.isdir(os.path.join(out, "photos")):
        import py7zr

        raw, archive = os.path.join(work, "raw"), os.path.join(work, "scene.7z")
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", archive,
                        f"https://www.eth3d.net/data/{scene}_dslr_undistorted.7z"], check=True)
        py7zr.SevenZipFile(archive).extractall(raw)
        os.remove(archive)
        calibration = os.path.join(raw, scene, "dslr_calibration_undistorted")
        with open(os.path.join(calibration, "cameras.txt")) as f:
            camera = next(line.split() for line in f if not line.startswith("#"))
        width, height, focal = int(camera[2]), int(camera[3]), float(camera[4])
        k = 1600 / max(width, height)
        size = (round(width * k), round(height * k))
        source = os.path.join(raw, scene, "images", "dslr_images_undistorted")
        partial = os.path.join(out, "partial")
        os.makedirs(partial, exist_ok=True)
        for name in sorted(os.listdir(source)):
            Image.open(os.path.join(source, name)).convert("RGB").resize(
                size, Image.LANCZOS).save(os.path.join(partial, name), quality=95)
        with open(os.path.join(out, "camera.json"), "w") as f:
            json.dump([focal * k, *size], f)
        shutil.copy(os.path.join(calibration, "images.txt"), os.path.join(out, "truth.txt"))
        shutil.rmtree(raw)
        os.rename(partial, os.path.join(out, "photos"))
    with open(os.path.join(out, "camera.json")) as f:
        return out, auc.read_images_txt(os.path.join(out, "truth.txt")), json.load(f)


def visloc(out, truth, camera):
    run = os.path.join(out, "visloc")
    shutil.rmtree(run, ignore_errors=True)
    command = [PHOTOS, "--images", os.path.join(out, "photos"), "--out", run, "--cpu",
               "--steps", "0", "--no-mesh", "--max-size", "1600", "--max-keypoints", "8192",
               "--focal", str(camera[0]), "--no-refine-intrinsics",
               *os.environ.get("VISLOC_ARGS", "").split()]
    with open(os.path.join(out, "visloc.log"), "w") as log:
        t0 = time.time()
        subprocess.run(command, check=True, stdout=log, stderr=log)
        seconds = time.time() - t0
    with open(os.path.join(run, "image_names.txt")) as f:
        names = dict(line.split() for line in f if line.strip())
    model = next(os.path.join(d, "images.txt") for d, _, files in os.walk(run)
                 if "images.txt" in files)
    poses = {os.path.basename(names.get(n, n)): p for n, p in auc.read_images_txt(model).items()}
    yield auc.score(truth, poses, seconds, "visloc-rs")


def colmap(out, truth, camera):
    import pycolmap

    work, photos = os.path.join(out, "colmap"), os.path.join(out, "photos")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    db = os.path.join(work, "database.db")
    focal, width, height = camera
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{focal},{focal},{width / 2},{height / 2}"
    extraction = pycolmap.FeatureExtractionOptions()
    matching = pycolmap.FeatureMatchingOptions()
    extraction.num_threads = matching.num_threads = auc.THREADS
    t0 = time.time()
    pycolmap.extract_features(db, photos, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extraction,
                              device=pycolmap.Device.cpu)
    t1 = time.time()
    pycolmap.match_exhaustive(db, matching_options=matching, device=pycolmap.Device.cpu)
    t2 = time.time()
    for method, run, options in (
            ("colmap-incremental", pycolmap.incremental_mapping, auc.incremental_options),
            ("colmap-global", pycolmap.global_mapping, auc.global_options)):
        models = os.path.join(work, method)
        os.makedirs(models)
        t = time.time()
        recs = run(db, photos, models, options(pycolmap, auc.THREADS))
        mapper = time.time() - t
        yield {**auc.score(truth, auc.from_recs(recs, lambda n: n), t2 - t0 + mapper, method),
               "extract": round(t1 - t0, 1), "match": round(t2 - t1, 1), "map": round(mapper, 1)}


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    work = sys.argv[1]
    os.makedirs(work, exist_ok=True)
    for scene in sys.argv[2:] or SCENES:
        out, truth, camera = prepare(scene, work)
        for tool in (visloc, colmap):
            for row in tool(out, truth, camera):
                line = json.dumps({"scene": scene, **row})
                print(line, flush=True)
                with open(os.path.join(work, "results.jsonl"), "a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    main()
