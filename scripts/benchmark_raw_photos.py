#!/usr/bin/env python3
"""Photos as the camera wrote them to camera poses, without a GPU.

    benchmark_raw_photos.py WORK_DIR [scene ...]

For each ETH3D DSLR training scene: downloads the original, distorted JPEGs
(0.1-0.4 GB), shrinks them to 1,600 px once for both tools (EXIF kept), and
times, one after the other, from photos to poses:

- ``visloc-rs``: ``gsplat_photos --cpu --steps 0`` at its defaults;
- ``colmap-SIMPLE_RADIAL``: COLMAP's incremental mapper at its defaults;
- ``colmap-RADIAL``: with a second distortion coefficient, and a final bundle
  adjustment that also refines the principal point.

Scores are ``benchmark_eth3d_auc.py``'s. Appends one JSON line per method to
``WORK_DIR/results.jsonl``. ``VISLOC_ARGS`` adds ``gsplat_photos`` flags, e.g.
``--no-lens-distortion``. Needs a release build of ``gsplat_photos``, pycolmap
>= 4.2, numpy, Pillow and py7zr.
Results: docs/eth3d_auc_benchmark.md, "Photos as the camera wrote them".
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
from benchmark_cpu_total import PHOTOS

SCENES = ["pipes", "office", "kicker", "terrace", "meadow", "courtyard", "electro",
          "delivery_area"]


def prepare(scene, work):
    """The folder with the shrunk photos, and their ground truth."""
    from PIL import Image

    out = os.path.join(work, scene)
    if not os.path.isdir(os.path.join(out, "photos")):
        import py7zr

        raw, archive = os.path.join(work, "raw"), os.path.join(work, "scene.7z")
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", archive,
                        f"https://www.eth3d.net/data/{scene}_dslr_jpg.7z"], check=True)
        py7zr.SevenZipFile(archive).extractall(raw)
        os.remove(archive)
        partial = os.path.join(out, "partial")
        os.makedirs(partial, exist_ok=True)
        for folder, _, names in os.walk(raw):
            for name in names:
                path = os.path.join(folder, name)
                if name == "images.txt":
                    shutil.copy(path, os.path.join(out, "truth.txt"))
                elif name.lower().endswith(".jpg"):
                    photo = Image.open(path)
                    k = 1600 / max(photo.size)
                    exif = photo.info.get("exif")
                    photo.convert("RGB").resize(
                        (round(photo.width * k), round(photo.height * k)), Image.LANCZOS
                    ).save(os.path.join(partial, name), quality=95,
                           **({"exif": exif} if exif else {}))
        shutil.rmtree(raw)
        os.rename(partial, os.path.join(out, "photos"))
    truth = auc.read_images_txt(os.path.join(out, "truth.txt"))
    return out, {os.path.basename(n): p for n, p in truth.items()}


def visloc(out, truth):
    run = os.path.join(out, "visloc")
    shutil.rmtree(run, ignore_errors=True)
    with open(os.path.join(out, "visloc.log"), "w") as log:
        t0 = time.time()
        subprocess.run([PHOTOS, "--images", os.path.join(out, "photos"), "--out", run, "--cpu",
                        "--steps", "0", "--no-mesh", "--max-size", "1600", "--max-keypoints",
                        "8192", *os.environ.get("VISLOC_ARGS", "").split()],
                       check=True, stdout=log, stderr=log)
        seconds = time.time() - t0
    with open(os.path.join(run, "image_names.txt")) as f:
        names = dict(line.split() for line in f if line.strip())
    poses = auc.read_images_txt(os.path.join(run, "sparse", "0", "images.txt"))
    poses = {os.path.basename(names.get(n, n)): p for n, p in poses.items()}
    return auc.score(truth, poses, seconds, "visloc-rs")


def colmap(out, truth, model):
    import pycolmap

    work, photos = os.path.join(out, "colmap"), os.path.join(out, "photos")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.join(work, "models"))
    db = os.path.join(work, "database.db")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = model
    extraction = pycolmap.FeatureExtractionOptions()
    matching = pycolmap.FeatureMatchingOptions()
    mapping = pycolmap.IncrementalPipelineOptions()
    extraction.num_threads = matching.num_threads = mapping.num_threads = auc.THREADS
    t0 = time.time()
    pycolmap.extract_features(db, photos, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extraction,
                              device=pycolmap.Device.cpu)
    pycolmap.match_exhaustive(db, matching_options=matching, device=pycolmap.Device.cpu)
    recs = pycolmap.incremental_mapping(db, photos, os.path.join(work, "models"), mapping)
    if model == "RADIAL":
        final = pycolmap.BundleAdjustmentOptions()
        final.refine_principal_point = True
        for rec in recs.values():
            pycolmap.bundle_adjustment(rec, final)
    seconds = time.time() - t0
    return auc.score(truth, auc.from_recs(recs, lambda n: n), seconds, f"colmap-{model}")


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    work = sys.argv[1]
    os.makedirs(work, exist_ok=True)
    for scene in sys.argv[2:] or SCENES:
        out, truth = prepare(scene, work)
        for run in (lambda: visloc(out, truth), lambda: colmap(out, truth, "SIMPLE_RADIAL"),
                    lambda: colmap(out, truth, "RADIAL")):
            line = json.dumps({"scene": scene, **run()})
            print(line, flush=True)
            with open(os.path.join(work, "results.jsonl"), "a") as f:
                f.write(line + "\n")


if __name__ == "__main__":
    main()
