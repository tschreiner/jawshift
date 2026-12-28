"""Checks and small repairs of triangle meshes; needs nothing but numpy and scipy.

Shared by the Python package and the Blender add-on. A mesh is (vertices, faces).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def is_closed(mesh):
    f = mesh[1]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    n = int(f.max()) + 1
    a, b = np.sort(e[:, 0] * n + e[:, 1]), np.sort(e[:, 1] * n + e[:, 0])
    return np.array_equal(a, b)  # every edge has its opposite partner


def close_holes(v, f):
    """Connect every rim with a new point in its middle."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    rim = e[~np.isin(e @ [len(v), 1], e @ [1, len(v)])]  # edges without an opposite partner
    if not len(rim):
        return v, f
    ends, rim_index = np.unique(rim, return_inverse=True)
    a, b = rim_index.reshape(-1, 2).T
    count, hole = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(ends),) * 2), directed=False)
    middle = np.stack([np.bincount(hole, v[ends, k]) for k in range(3)], 1) / np.bincount(hole)[:, None]
    lids = np.column_stack([rim[:, 1], rim[:, 0], len(v) + hole[a]])
    return np.vstack([v, middle]), np.vstack([f, lids])


def shells(mesh):
    """Unconnected surfaces of a mesh, also inner ones: [(mesh, signed volume in mm³), ...]."""
    v, f = mesh
    e = np.concatenate([f[:, :2], f[:, 1:]])
    _, label = connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(len(v),) * 2), directed=False)
    order = np.argsort(label[f[:, 0]], kind="stable")
    out = []
    for rows in np.split(order, np.nonzero(np.diff(label[f[order, 0]]))[0] + 1):
        used, faces = np.unique(f[rows], return_inverse=True)
        part = v[used], faces.reshape(-1, 3)
        out.append((part, signed_volume(part)))
    return out


def outer_shell(mesh):
    """Only the outermost surface: drops cavities, enclosed bones and floating crumbs."""
    return max(shells(mesh), key=lambda s: np.prod(np.ptp(s[0][0], axis=0)))[0]


def drop_crumbs(mesh, smallest=20.0):
    """Remove closed noise particles below ``smallest`` mm³ (a simulation voxel has 64 mm³)."""
    found = shells(mesh)
    keep = [part for part, size in found if abs(size) >= smallest]
    if not keep or len(keep) == len(found):
        return mesh
    offset = np.cumsum([0, *(len(v) for v, _ in keep[:-1])])
    return np.vstack([v for v, _ in keep]), np.vstack([f + o for (_, f), o in zip(keep, offset)])


def signed_volume(mesh):
    a, b, c = np.moveaxis(mesh[0][mesh[1]] - mesh[0].mean(0), 1, 0)
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)


def volume(mesh):
    return abs(signed_volume(mesh))
