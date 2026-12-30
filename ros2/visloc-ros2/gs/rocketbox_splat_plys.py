#!/usr/bin/env python3
"""Write Microsoft Rocketbox avatars, walking and standing, as Gaussian-splat PLYs.

Like walker_splat_plys.py, for the same simulators (Robot Native Engine's
RNE_WALKERS), but textured, skinned people with captured motion instead of
figures made of tapered tubes. Needs Blender's Python module (`pip install
bpy`) to read the FBX files, and a checkout of
https://github.com/microsoft/Microsoft-Rocketbox (MIT licence; nothing of it
is kept here).

  python3 rocketbox_splat_plys.py --rocketbox DIR --out walkers

writes, for each avatar i:
  walker_<i>_phase_<k>.ply   one walking cycle, phase k of --phases
  walker_<i>_stand_<k>.ply   standing, talking or listening, --stand-hz a second
and walkers.json (stride_m: each avatar's travel per cycle, stand_hz, the avatars).
Frame: x forward, z up, feet at z = 0, metres; every file of an avatar has the
same number of gaussians, each on the same patch of skin or cloth, so a
simulator can swap them in place.

Gaussians are spread over the mesh evenly (about --count of them, three times
as close together on the head) and take the texture's mean colour over their own size, with soft light
from above. Hair cards keep only their opaque parts.
"""
import argparse
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.kdtree import KDTree

SH_C0 = 0.28209479177387814
AVATARS = [
    "Adults/Male_Adult_01", "Adults/Female_Adult_01", "Adults/Male_Adult_04", "Adults/Female_Adult_03",
    "Professions/Business_Male_02", "Adults/Female_Adult_06", "Adults/Male_Adult_08", "Adults/Female_Adult_09",
    "Adults/Male_Adult_11", "Professions/Business_Female_01", "Adults/Male_Adult_14", "Adults/Female_Adult_12",
    "Adults/Male_Adult_17", "Adults/Female_Adult_15", "Adults/Male_Adult_20", "Adults/Female_Party_01",
]
WALK = ("walk_neutral", "walk_neutral_01", "walk_neutral_02", "walk_neutral_03")
STAND = ("gestic_talk_neutral_01", "gestic_listen_neutral_01", "idle_neutral_01", "gestic_talk_relaxed_01",
         "gestic_listen_relaxed_01", "gestic_talk_neutral_02", "idle_neutral_03", "gestic_listen_neutral_02")


def motion_path(root, name, walking):
    folder = "all_animations_max_motextr_xy" if walking else "all_animations_max_motextr_static"
    return root / "Assets/Animations" / folder / f"{name}.max.fbx"


def import_fbx(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(path))
    return [o for o in bpy.data.objects if o not in before]


class Motion:
    """A captured motion, on its own skeleton, copied bone by bone to an avatar's.

    The motion's rest pose is not the avatar's (arms down, not out), so its
    curves cannot simply be played on the avatar: each bone takes the direction
    the motion's has. Lengths stay the avatar's."""

    def __init__(self, path):
        self.objects = import_fbx(path)
        self.source = next(o for o in self.objects if o.type == "ARMATURE")
        self.first, self.last = self.source.animation_data.action.frame_range

    def pose(self, arm, frame):
        scene = bpy.context.scene
        scene.frame_set(int(np.floor(frame)), subframe=float(frame - np.floor(frame)))
        arm.animation_data_clear()
        arm.matrix_world = self.source.matrix_world.copy()
        posed = {}
        for bone in arm.pose.bones:             # parents come before children
            rest = bone.bone.matrix_local
            if bone.parent:
                rest = posed[bone.parent.name] @ bone.parent.bone.matrix_local.inverted() @ rest
            like = self.source.pose.bones.get(bone.name)
            turn = rest.to_quaternion()
            if like is not None:
                turn = like.matrix.to_quaternion()
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = rest.to_quaternion().inverted() @ turn
            bone.location = (0, 0, 0)
            bone.scale = (1, 1, 1)
            posed[bone.name] = Matrix.Translation(rest.to_translation()) @ turn.to_matrix().to_4x4()
        bpy.context.view_layer.update()

    def remove(self):
        for o in self.objects:
            bpy.data.objects.remove(o, do_unlink=True)


def vertices(meshes):
    """World positions of all meshes' vertices as posed now."""
    graph = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in meshes:
        posed = o.evaluated_get(graph)
        mesh = posed.to_mesh()
        co = np.empty(3 * len(mesh.vertices), np.float32)
        mesh.vertices.foreach_get("co", co)
        m = np.array(posed.matrix_world)
        out.append(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
        posed.to_mesh_clear()
    return np.concatenate(out)


def triangles(meshes):
    """Vertex indices, texture coordinates and material name of each triangle."""
    tri, uv, mat, base = [], [], [], 0
    for o in meshes:
        mesh = o.data
        mesh.calc_loop_triangles()
        n = len(mesh.loop_triangles)
        v, loops, m = np.empty(3 * n, np.int32), np.empty(3 * n, np.int32), np.empty(n, np.int32)
        mesh.loop_triangles.foreach_get("vertices", v)
        mesh.loop_triangles.foreach_get("loops", loops)
        mesh.loop_triangles.foreach_get("material_index", m)
        layer = np.empty(2 * len(mesh.loops), np.float32)
        mesh.uv_layers[0].data.foreach_get("uv", layer)
        tri.append(v.reshape(-1, 3) + base)
        uv.append(layer.reshape(-1, 2)[loops].reshape(-1, 3, 2))
        mat += [mesh.materials[k].name.split(".")[0] for k in m]
        base += len(mesh.vertices)
    return np.concatenate(tri), np.concatenate(uv), np.array(mat)


def read_texture(path):
    image = bpy.data.images.load(str(path))
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    bpy.data.images.remove(image)
    return px.reshape(h, w, 4)              # row 0 at v = 0


def pyramid(image):
    """The texture and its halvings, colour weighted by opacity."""
    levels = [np.concatenate([image[..., :3] * image[..., 3:], image[..., 3:]], 2)]
    while min(levels[-1].shape[:2]) > 8:
        a = levels[-1]
        a = a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2]
        levels.append((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4)
    return levels


def sample(levels, uv, texels):
    """Mean colour and opacity over about `texels` texels round `uv`."""
    level = np.clip(np.round(np.log2(np.maximum(texels, 1.0))), 0, len(levels) - 1).astype(int)
    out = np.empty((len(uv), 4), np.float32)
    for k in np.unique(level):
        a, m = levels[k], level == k
        h, w = a.shape[:2]
        x = np.floor((uv[m, 0] % 1.0) * w).astype(int).clip(0, w - 1)
        y = np.floor((uv[m, 1] % 1.0) * h).astype(int).clip(0, h - 1)
        out[m] = a[y, x]
    out[:, :3] /= np.maximum(out[:, 3:], 1e-3)
    return out


def quaternions(r):
    """(w, x, y, z) of rotation matrices, by the largest of the four."""
    m = r.reshape(-1, 9).T
    q2 = np.stack([1 + m[0] + m[4] + m[8], 1 + m[0] - m[4] - m[8],
                   1 - m[0] + m[4] - m[8], 1 - m[0] - m[4] + m[8]], 1)
    k = q2.argmax(1)
    s = np.sqrt(np.maximum(q2[np.arange(len(k)), k], 1e-12)) * 2
    rows = {0: (None, m[7] - m[5], m[2] - m[6], m[3] - m[1]),
            1: (m[7] - m[5], None, m[1] + m[3], m[2] + m[6]),
            2: (m[2] - m[6], m[1] + m[3], None, m[5] + m[7]),
            3: (m[3] - m[1], m[2] + m[6], m[5] + m[7], None)}
    q = np.empty((len(k), 4), np.float32)
    for c, terms in rows.items():
        i = k == c
        for j, term in enumerate(terms):
            q[i, j] = s[i] / 4 if term is None else term[i] / s[i]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


class Skin:
    """Where an avatar's gaussians sit on its mesh, and their colours."""

    def __init__(self, folder, meshes, rest, count, rng):
        tri, uv, mat = triangles(meshes)
        p = rest[tri]
        area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
        e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        uv_area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
        per_metre = np.sqrt(uv_area / np.maximum(area, 1e-12))
        fine = np.where([("head" in m) or ("opacity" in m) for m in mat], 1 / 3, 1.0)
        textures = {}
        files = sorted((folder / "Textures").glob("*_color.tga"))
        for m in np.unique(mat):
            image = read_texture(next(f for f in files if f.name.lower().startswith(m.lower())))
            if "opacity" not in m:
                image[..., 3] = 1.0
            textures[m] = pyramid(image)

        def colours(t, at, spacing):
            out = np.zeros((len(t), 4), np.float32)
            for m, levels in textures.items():
                i = mat[t] == m
                side = np.sqrt(levels[0].shape[0] * levels[0].shape[1])
                out[i] = sample(levels, at[i], per_metre[t[i]] * fine[t[i]] * spacing * side)
            return out

        # Ten candidates for each gaussian wanted, without those on the clear
        # parts of hair cards.
        share = area / fine ** 2
        spacing = np.sqrt(share.sum() / count)
        t = np.sort(rng.choice(len(tri), 10 * count, p=share / share.sum()))
        x, y = rng.random((2, len(t)))
        flip = x + y > 1
        x[flip], y[flip] = 1 - x[flip], 1 - y[flip]
        w = np.stack([1 - x - y, x, y], 1)
        at = np.einsum("nk,nkj->nj", w, uv[t])
        keep = colours(t, at, spacing)[:, 3] > 0.45
        spacing *= np.sqrt(keep.mean())
        t, w, at = t[keep], w[keep], at[keep]

        # Then no two closer than a radius on the same piece of cloth or skin
        # (near in the texture too): even, so no gaps show what is behind.
        centre = np.einsum("nk,nkj->nj", w, p[t])
        tree = KDTree(len(t))
        for k, c in enumerate(centre):
            tree.insert(c, k)
        tree.balance()
        free = np.ones(len(t), bool)
        # (Spread out like this, 0.6 of them fit per square radius.)
        radius = np.sqrt(0.6) * spacing * fine[t]
        reach = (3 * radius * per_metre[t]) ** 2
        chosen = []
        for k in rng.permutation(len(t)):
            if not free[k]:
                continue
            chosen.append(k)
            near = np.array([i for _, i, _ in tree.find_range(centre[k], radius[k])])
            d = at[near] - at[k]
            free[near[(d * d).sum(1) < reach[k]]] = False
        chosen = np.sort(chosen)
        self.sigma = (radius[chosen] * 0.95).astype(np.float32)
        t, w, at = t[chosen], w[chosen], at[chosen]
        self.tri, self.w = tri[t], w.astype(np.float32)
        self.rgb = colours(t, at, spacing)[:, :3]

    def rows(self, v):
        p = v[self.tri]
        centre = np.einsum("nk,nkj->nj", self.w, p)
        e = p[:, 1] - p[:, 0]
        n = np.cross(e, p[:, 2] - p[:, 0])
        # Lit by the smooth surface, not facet by facet: vertex normals.
        smooth = np.zeros_like(v)
        for k in range(3):
            np.add.at(smooth, self.tri[:, k], n)
        smooth = np.einsum("nk,nkj->nj", self.w, smooth[self.tri])
        smooth /= np.linalg.norm(smooth, axis=1, keepdims=True) + 1e-12
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
        # Soft light from the ceiling, a little from the front left.
        light = 0.74 + 0.26 * smooth[:, 2] + 0.12 * (smooth @ np.array([0.7, 0.5, 0.5]))
        rows = np.zeros((len(p), 14), np.float32)
        rows[:, :3] = centre
        rows[:, 3:6] = (np.clip(self.rgb * light[:, None], 0, 1) - 0.5) / SH_C0
        rows[:, 6] = 4.0
        rows[:, 7:9] = np.log(self.sigma)[:, None]
        rows[:, 9] = np.log(0.002)
        rows[:, 10:14] = quaternions(np.stack([e, np.cross(n, e), n], 2))
        return rows


def write_ply(path, rows):
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\n"
    header += "".join(f"property float {n}\n" for n in names) + "end_header\n"
    path.write_bytes(header.encode() + rows.astype("<f4").tobytes())


def forward(v):
    """Rocketbox faces -y; the simulators' walkers face +x."""
    return np.stack([-v[:, 1], v[:, 0], v[:, 2]], 1)


def bake(args, i, name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    folder = args.rocketbox / "Assets/Avatars" / name
    new = import_fbx(folder / "Export" / f"{name.split('/')[1]}.fbx")
    arm = next(o for o in new if o.type == "ARMATURE")
    meshes = [o for o in new if o.type == "MESH"]
    skin = Skin(folder, meshes, vertices(meshes), args.count, np.random.default_rng(i))
    sex = "f" if "Female" in name else "m"

    # A walking cycle, on the spot: without its even advance.
    motion = Motion(motion_path(args.rocketbox, f"{sex}_{WALK[i // 2 % len(WALK)]}", True))
    ends = []
    for f in (motion.first, motion.last):
        motion.pose(arm, f)
        ends.append(forward(np.array(arm.matrix_world.translation)[None])[0])
    stride = float(ends[1][0] - ends[0][0])
    walk = []
    for k in range(args.phases):
        f = k / args.phases
        motion.pose(arm, motion.first + f * (motion.last - motion.first))
        v = forward(vertices(meshes))
        v[:, :2] -= (ends[0] + f * (ends[1] - ends[0]))[:2]
        walk.append(v)
    ground = min(np.percentile(v[:, 2], 0.2) for v in walk)
    for k, v in enumerate(walk):
        write_ply(args.out / f"walker_{i}_phase_{k}.ply", skin.rows(v - [0, 0, ground]))

    motion.remove()

    motion = Motion(motion_path(args.rocketbox, f"{sex}_{STAND[i // 2 % len(STAND)]}", False))
    fps = bpy.context.scene.render.fps
    stand = []
    for k in range(args.stands):
        motion.pose(arm, min(motion.first + k * fps / args.stand_hz, motion.last))
        stand.append(forward(vertices(meshes)))
    middle = np.mean([(v.max(0) + v.min(0)) / 2 for v in stand], 0)
    ground = min(np.percentile(v[:, 2], 0.2) for v in stand)
    for k, v in enumerate(stand):
        write_ply(args.out / f"walker_{i}_stand_{k}.ply", skin.rows(v - [middle[0], middle[1], ground]))
    height = float(np.ptp(walk[0][:, 2]))
    print(f"{i} {name}: {len(skin.rgb)} gaussians, stride {stride:.2f} m, {height:.2f} m tall", flush=True)
    return stride


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rocketbox", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--avatars", nargs="*", default=AVATARS, help="folders under Assets/Avatars")
    ap.add_argument("--only", type=int, nargs="*", help="bake only these indices")
    ap.add_argument("--phases", type=int, default=16)
    ap.add_argument("--stands", type=int, default=16)
    ap.add_argument("--stand-hz", type=float, default=8.0)
    ap.add_argument("--count", type=int, default=32000, help="gaussians per person, roughly")
    ap.add_argument("--list-files", action="store_true", help="print the Rocketbox files needed, and stop")
    args = ap.parse_args()
    if args.list_files:
        for name in args.avatars:
            print(f"Assets/Avatars/{name}/Export/{name.split('/')[1]}.fbx")
            print(f"Assets/Avatars/{name}/Textures/*_color.tga")
        for names, walking in ((WALK, True), (STAND, False)):
            for n in names:
                for sex in "mf":
                    print(motion_path(Path(), f"{sex}_{n}", walking))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    strides = {}
    for i, name in enumerate(args.avatars):
        if args.only is None or i in args.only:
            strides[i] = bake(args, i, name)
    (args.out / "walkers.json").write_text(json.dumps(
        {"phases": args.phases, "stride_m": [round(strides[i], 3) for i in sorted(strides)],
         "stands": args.stands, "stand_hz": args.stand_hz, "avatars": args.avatars,
         "source": "Microsoft Rocketbox (MIT)"}, indent=1))


if __name__ == "__main__":
    main()
