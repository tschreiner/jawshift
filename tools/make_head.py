"""Step 1 of the example scene: an artificial head from simple shapes, no patient data.

    python tools/make_head.py FOLDER                            # writes PLY files
    blender --python tools/make_scene.py -- FOLDER
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
import trimesh.smoothing

from jawshift.meshes import field_to_mesh

H = 1.8
axes = [np.arange(-80, 80, H), np.arange(-112, 100, H), np.arange(-150, 112, H)]
X, Y, Z = np.meshgrid(*axes, indexing="ij")
A = np.abs(X)


def ball(c, r):
    x, y, z = X - c[0], Y - c[1], Z - c[2]
    k = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2)
    return (1 - k) * min(r)


def pair(c, r):
    return np.maximum(ball(c, r), ball((-c[0], c[1], c[2]), r))


def rod(a, b, r, r2=None):
    a, b = np.array(a, float), np.array(b, float)
    d, r2 = b - a, r if r2 is None else r2
    px, py, pz = A - a[0], Y - a[1], Z - a[2]
    t = np.clip((px * d[0] + py * d[1] + pz * d[2]) / (d @ d), 0, 1)
    return r + (r2 - r) * t - np.sqrt((px - t * d[0]) ** 2 + (py - t * d[1]) ** 2 + (pz - t * d[2]) ** 2)


def blend(a, b, k):  # smooth union
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return b + (a - b) * h + k * h * (1 - h)


def union(parts, k):
    out = parts[0]
    for p in parts[1:]:
        out = blend(p, out, k)
    return out


skin = union([
    ball((0, 6, 38), (69, 88, 68)), ball((0, -28, -24), (56, 52, 62)), ball((0, -48, -66), (34, 33, 26)),
    rod((0, 28, -40), (0, 34, -190), 50, 52)], 22)
skin = union([skin, pair((37, -62, -14), (20, 16, 17)), ball((0, -74, 24), (40, 14, 13))], 14)
skin = union([skin, rod((0, -78, 14), (0, -98, -16), 6.5, 9.5), pair((10, -88, -20), (8, 9, 7))], 7)
skin = union([skin, ball((0, -83, -40), (20, 8, 6.5)), ball((0, -80.5, -51), (18, 8, 6.5)), ball((0, -77, -72), (17, 11, 13))], 6)
skin = np.minimum(skin, -pair((29, -88, 5), (13, 11, 8)) + 1)
skin = np.maximum(skin, pair((70, 12, 0), (7, 14, 25)))

skull = np.minimum(ball((0, 8, 40), (62, 80, 60)), -ball((0, 8, 41), (56, 74, 54)))
skull = union([skull, rod((44, -52, -8), (60, 0, -2), 6, 5), rod((14, -66, 16), (40, -58, 22), 6),
               rod((44, -52, 16), (44, -52, -10), 6), rod((9, -70, 16), (6, -74, 4), 3.5), ball((0, 10, -10), (30, 26, 14))], 5)
skull = np.minimum(skull, -ball((0, -40, -25), (34, 34, 16)))

teeth = lambda z, r: np.maximum.reduce([rod((x, y, z), (x2, y2, z), r) for (x, y), (x2, y2) in
                                        zip([(0, -69), (12, -66), (21, -54), (25, -38)], [(12, -66), (21, -54), (25, -38), (26, -26)])])
maxilla = union([teeth(-33, 6.5), teeth(-22, 7), rod((12, -62, -20), (18, -56, -10), 6), ball((0, -44, -24), (22, 22, 5))], 5)
mandible = union([teeth(-52, 5.5), np.maximum.reduce([
    rod((0, -66, -70), (14, -63, -70), 9.5, 8.5), rod((14, -63, -70), (28, -44, -68), 8.5, 7.5),
    rod((28, -44, -68), (42, -12, -58), 7.5, 7), rod((42, -12, -58), (50, 0, -14), 7.5, 5)]),
    teeth(-60, 6)], 5)
spine = union([rod((0, 34, -30), (0, 40, -190), 11, 12)] + [rod((0, 46, z), (14, 42, z), 6) for z in range(-140, -30, 18)], 4)

inside = skin - 3.0
bone = {"Skull": skull, "Maxilla": maxilla, "Mandible": mandible, "Cervical spine": spine}
parts = {"Skin": skin} | {name: np.minimum(field, inside) for name, field in bone.items()}
parts["Maxilla"] = np.minimum(parts["Maxilla"], -parts["Skull"] - 0.5)
parts["Cervical spine"] = np.minimum(parts["Cervical spine"], np.minimum(skin - 6, -parts["Skull"] - 3))

origin = np.array([a[0] for a in axes])
folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
for name, field in parts.items():
    v, f = field_to_mesh(field)
    mesh = trimesh.Trimesh(origin + v * H, f, process=False)
    if name == "Skin":
        trimesh.smoothing.filter_taubin(mesh, iterations=10)  # removes tiny dents from the voxels
    mesh.vertices = mesh.vertices.round(2)
    mesh.export(folder / f"{name}.ply")
