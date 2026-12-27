"""Writes the small COLMAP project that tests/photos.rs reads.

pip install pycolmap==4.2.1 numpy
python make_colmap.py

Ten photos with 300 features each, but IMG_10 with 20. sparse/1 has poses for
IMG_1 to IMG_5, sparse/0 for IMG_7 to IMG_9. IMG_6 matches IMG_5, but only 12
of its features match one that a 3D point was made from. IMG_7 to IMG_9 match
each other and were compared with IMG_1 only.
"""

import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pycolmap

ROOT = Path(__file__).parent / "colmap"
FEATURES = 300


def main():
    shutil.rmtree(ROOT, ignore_errors=True)
    ROOT.mkdir()
    path = ROOT / "database.db"
    db = pycolmap.Database.open(str(path))
    camera = pycolmap.Camera.create_from_model_name(0, "SIMPLE_RADIAL", 500.0, 640, 480)
    camera.camera_id = db.write_camera(camera)
    ids = {}
    # Written out of order: a photo's id does not follow its name.
    for n in [10, 3, 1, 2, 9, 8, 7, 4, 6, 5]:
        name = f"IMG_{n}.jpg"
        ids[n] = db.write_image(pycolmap.Image(name=name, camera_id=camera.camera_id))
        count = 20 if n == 10 else FEATURES
        xy = np.random.default_rng(n).uniform(0, 480, (count, 2)).astype(np.float32)
        db.write_keypoints(ids[n], xy)

    def pair(a, b, matches):
        """`matches` pairs of features, feature i of a and i + 5 of b."""
        number = np.arange(matches, dtype=np.uint32)
        table = np.stack([number, number + 5], axis=1).reshape(-1, 2)
        db.write_matches(ids[a], ids[b], table)
        geometry = pycolmap.TwoViewGeometry()
        geometry.config = pycolmap.TwoViewGeometryConfiguration(3 if matches else 1)
        geometry.inlier_matches = table
        db.write_two_view_geometry(ids[a], ids[b], geometry)

    for a in range(1, 6):
        for b in range(a + 1, 6):
            pair(a, b, 290)
    for b in range(1, 6):
        pair(6, b, 60 if b == 5 else 0)
        pair(10, b, 0)
    pair(7, 8, 150)
    pair(8, 9, 150)
    pair(7, 1, 0)
    db.close()
    c = sqlite3.connect(path)
    c.execute("pragma journal_mode=delete")
    c.execute("vacuum")
    c.close()

    # Features 53 and up have a 3D point in sparse/1.
    model(ROOT / "sparse/1", camera, ids, [1, 2, 3, 4, 5], range(53, FEATURES))
    model(ROOT / "sparse/0", camera, ids, [7, 8, 9], range(0, 100))


def model(path, camera, ids, photos, features):
    path.mkdir(parents=True)
    r = pycolmap.Reconstruction()
    r.add_camera_with_trivial_rig(camera)
    for n in photos:
        image = pycolmap.Image(
            name=f"IMG_{n}.jpg", camera_id=camera.camera_id, image_id=ids[n]
        )
        image.points2D = pycolmap.Point2DList(
            [pycolmap.Point2D(np.array([i, i], float)) for i in range(FEATURES)]
        )
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([n, 0.0, 0.0]))
        r.add_image_with_trivial_frame(image, pose)
    for i in features:
        track = pycolmap.Track([pycolmap.TrackElement(ids[n], i) for n in photos])
        r.add_point3D(np.array([i, 0.0, 5.0]), track)
    r.write_binary(str(path))


if __name__ == "__main__":
    main()
