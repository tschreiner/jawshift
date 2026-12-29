"""Fill the space between skin and bones with tetrahedra whose surface follows both.

"Isosurface stuffing" (Labelle and Shewchuk 2007): a regular lattice whose corners near a surface are moved
onto it; tetrahedra that still cross the surface are cut. All lengths are millimetres.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .fem import centers_inside
from .solver import Grid

LONG, SHORT = 0.25, 0.41  # corners closer to a surface than this part of an edge are moved onto it


class Surface:
    """Distance to a triangle mesh: nearest of many points on it, then exactly to that triangle."""

    def __init__(self, mesh, spacing=1.0):
        t = mesh[0][mesh[1]]
        longest = np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1)
        steps = np.maximum(np.ceil(longest / spacing), 1).astype(int)
        points, owner = [], []
        for n in np.unique(steps):  # n * n small triangles, their centres
            i, j = np.indices((n, n)).reshape(2, -1)
            w = np.stack([i + 1 / 3, j + 1 / 3], 1)
            folded = i + j >= n
            w[folded] = n - w[folded]
            w = np.column_stack([w, n - w.sum(1)]) / n
            rows = np.nonzero(steps == n)[0]
            points.append(np.einsum("pc,tcx->tpx", w, t[rows]).reshape(-1, 3))
            owner.append(np.repeat(rows, len(w)))
        self.triangles, self.owner = t, np.concatenate(owner)
        self.tree = cKDTree(np.concatenate(points))

    def distance(self, points, limit=np.inf):
        """Distances, infinite beyond ``limit``."""
        d, i = self.tree.query(points, distance_upper_bound=limit, workers=-1)
        near = np.isfinite(d)
        d[near] = np.minimum(d[near], _to_triangle(points[near], self.triangles[self.owner[i[near]]]))
        return d


def _to_triangle(p, t):
    """Distance from every point to its triangle."""
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.maximum(np.linalg.norm(normal, axis=1), 1e-30)
    inside, border = np.ones(len(p), bool), np.full(len(p), np.inf)
    for k in range(3):
        a, edge = t[:, k], t[:, (k + 1) % 3] - t[:, k]
        inside &= np.einsum("ij,ij->i", np.cross(edge, p - a), normal) >= 0
        s = np.einsum("ij,ij->i", p - a, edge) / np.maximum(np.einsum("ij,ij->i", edge, edge), 1e-30)
        border = np.minimum(border, np.linalg.norm(p - a - np.clip(s, 0, 1)[:, None] * edge, axis=1))
    return np.where(inside, np.abs(np.einsum("ij,ij->i", p - t[:, 0], normal)) / size, border)


def _depth(tissue, bones, points, grids, limit):
    """Distance to the next surface at the corners and centres of the grid, negative outside the tissue."""
    inside = np.concatenate([centers_inside(tissue, g).ravel() for g in grids])
    for bone in bones:
        inside &= ~np.concatenate([centers_inside(bone, g).ravel() for g in grids])
    depth = np.full(len(points), limit)
    for mesh in (tissue, *bones):
        depth = np.minimum(depth, Surface(mesh).distance(points, limit))
    return np.where(inside, depth, -depth)


def _lattice(shape):
    """Tetrahedra of a body-centred cubic lattice: corners are numbered first, then the centres of the cubes."""
    cells = np.array(shape) - 1
    first = int(np.prod(shape))
    out = []
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        many = cells - np.eye(3, dtype=int)[axis]
        low = np.indices(many).reshape(3, -1)  # cube below the shared face
        high = low + np.eye(3, dtype=int)[:, axis:axis + 1]
        centres = [first + np.ravel_multi_index(tuple(c), cells) for c in (low, high)]
        ring = []
        for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):  # corners of the shared face
            c = high.copy()
            c[a] += da
            c[b] += db
            ring.append(np.ravel_multi_index(tuple(c), shape))
        out += [np.stack([*centres, ring[k], ring[(k + 1) % 4]], 1) for k in range(4)]
    return np.concatenate(out)


def fill(tissue, bones, size):
    """(points, corners of every tetrahedron) of the largest connected part, no edge inside longer than ``size``."""
    corners = Grid.around([tissue], size, margin=2)
    centres = Grid(corners.origin + size / 2, size, tuple(n - 1 for n in corners.shape))
    x = np.concatenate([g.centers(np.indices(g.shape).reshape(3, -1).T) for g in (corners, centres)])
    depth = _depth(tissue, bones, x, (corners, centres), 2 * size)
    tets = _lattice(corners.shape)
    tets = tets[(depth[tets] > 0).any(1)]

    edges = tets[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]].reshape(-1, 2)
    edges = np.unique(np.sort(edges, 1), axis=0)
    first = np.prod(corners.shape)
    is_long = (edges < first).all(1) | (edges >= first).all(1)
    for group in (np.arange(len(x)) < first, np.arange(len(x)) >= first):  # neighbours must not move at once
        cut = edges[depth[edges[:, 0]] * depth[edges[:, 1]] < 0]
        far = is_long[depth[edges[:, 0]] * depth[edges[:, 1]] < 0]
        at = np.concatenate([cut, cut[:, ::-1]])
        t = depth[at[:, 0]] / (depth[at[:, 0]] - depth[at[:, 1]])
        ok = group[at[:, 0]] & (t < np.where(np.tile(far, 2), LONG, SHORT))
        at, t = at[ok], t[ok]
        order = np.argsort(t, kind="stable")
        at, t = at[order], t[order]
        node, which = np.unique(at[:, 0], return_index=True)
        x[node] += t[which, None] * (x[at[which, 1]] - x[node])
        depth[node] = 0

    x, tets = _cut(x, depth, tets[(depth[tets] > 0).any(1)])
    p = x[tets]
    volume = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6
    tets[volume < 0] = tets[volume < 0][:, [1, 0, 2, 3]]
    tets = tets[np.abs(volume) > 1e-6 * size**3]
    if not len(tets):
        return np.empty((0, 3)), np.empty((0, 4), int)
    links = np.concatenate([tets[:, [0, k]] for k in (1, 2, 3)])
    _, piece = connected_components(sparse.coo_matrix((np.ones(len(links)), links.T), (len(x),) * 2), directed=False)
    tets = tets[piece[tets[:, 0]] == np.bincount(piece[tets[:, 0]]).argmax()]
    used, tets = np.unique(tets, return_inverse=True)
    return x[used], tets.reshape(-1, 4)


def _cut(x, depth, tets):
    """Keep the part of every tetrahedron where the depth is positive."""
    sign = np.sign(depth[tets]).astype(int)
    order = np.lexsort((tets, -sign), axis=1)  # positive corners first, each group by number
    tets, sign = np.take_along_axis(tets, order, 1), np.take_along_axis(sign, order, 1)
    plus, minus = (sign > 0).sum(1), (sign < 0).sum(1)
    out = [tets[minus == 0]]
    keys, points = [], []

    def between(p, q):
        """Numbers of the points where edges p-q meet the surface; made unique below."""
        t = depth[p] / (depth[p] - depth[q])
        keys.append(p * len(x) + q)
        points.append(x[p] + t[:, None] * (x[q] - x[p]))
        return len(x) + sum(map(len, keys[:-1])) + np.arange(len(p))

    def stack(*corners):
        out.append(np.stack(corners, 1))

    # Faces with four corners are split from their lower positive corner, so that neighbours fit together.
    a, *rest = tets[(plus == 1) & (minus > 0)].T
    s = sign[(plus == 1) & (minus > 0)].T[1:]
    replaced = []
    for q, side in zip(rest, s):
        new = q.copy()
        new[side < 0] = between(a[side < 0], q[side < 0])
        replaced.append(new)
    stack(a, *replaced)

    a, b, z, d = tets[(plus == 2) & (minus == 1)].T
    ad, bd = between(a, d), between(b, d)
    stack(a, b, z, bd)
    stack(a, ad, bd, z)

    a, b, c, d = tets[(plus == 2) & (minus == 2)].T
    ac, ad, bc, bd = between(a, c), between(a, d), between(b, c), between(b, d)
    stack(a, b, bc, bd)
    stack(a, ac, ad, bd)
    stack(a, ac, bd, bc)

    a, b, c, d = tets[(plus == 3) & (minus == 1)].T
    ad, bd, cd = between(a, d), between(b, d), between(c, d)
    stack(a, b, c, cd)
    stack(a, b, bd, cd)
    stack(a, ad, bd, cd)

    _, where, number = np.unique(np.concatenate(keys), return_index=True, return_inverse=True)
    out = np.concatenate(out)
    new = out >= len(x)
    out[new] = len(x) + number.ravel()[out[new] - len(x)]
    return np.concatenate([x, np.concatenate(points)[where]]), out


def outer_faces(tets):
    """Triangles that belong to one tetrahedron only."""
    f = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, first, count = np.unique(np.sort(f, 1), axis=0, return_index=True, return_counts=True)
    return f[first[count == 1]]
