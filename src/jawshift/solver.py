"""Facial soft-tissue prediction for planned bone movements.

Voxel finite differences for the Navier equation, see docs/how-it-works.md.

All lengths are millimetres. A mesh is a tuple ``(vertices, faces)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import LinearOperator, bicgstab

AIR, TISSUE, FIRST_BONE = 0, 1, 2
FACE_CONNECTED = ndimage.generate_binary_structure(3, 1)


@dataclass(frozen=True)
class Params:
    """Settings of the calculation; the defaults are meant to be kept."""

    voxel_size: float = 4.0
    poisson_ratio: float = 0.4
    tolerance: float = 1e-3  # |r| / |b|
    max_iterations: int = 1000
    iterations_per_restart: int = 5
    spline_order: int = 3  # smoothness between voxel centres: 3 cubic, 1 linear
    band_only: bool = True  # True: zero away from the skin; False: extended to every point

    def __post_init__(self):
        if not self.voxel_size > 0:
            raise ValueError("voxel_size must be positive")
        if not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must be in [0, 0.5)")


@dataclass(frozen=True)
class Grid:
    origin: np.ndarray  # centre of voxel (0, 0, 0)
    h: float
    shape: tuple[int, int, int]

    @classmethod
    def around(cls, meshes, h, margin=4):
        lo = np.min([v.min(0) for v, _ in meshes], axis=0) - margin * h
        hi = np.max([v.max(0) for v, _ in meshes], axis=0) + margin * h
        # A size that is a whole number of voxels must not get one more through rounding errors.
        shape = np.maximum(np.ceil((hi - lo) / h - 1e-3), 1).astype(int)
        return cls((lo + hi) / 2 - shape * h / 2 + h / 2, h, tuple(int(n) for n in shape))

    def index(self, points):
        return (np.asarray(points, float) - self.origin) / self.h

    def centers(self, ijk):
        return self.origin + np.asarray(ijk) * self.h


def as_mesh(mesh):
    v, f = np.asarray(mesh[0], float), np.asarray(mesh[1], np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or not len(f):
        raise ValueError("a mesh needs (n, 3) vertices and at least one triangle")
    if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError("mesh has non-finite vertices or invalid face indices")
    return v, f


def surface_voxels(mesh, grid, chunk=2_000_000):
    """Mark every voxel touched by a triangle (separating axis test)."""
    v, f = mesh
    tri = grid.index(v)[f]
    lo = np.clip(np.floor(tri.min(1) + 0.5), 0, np.array(grid.shape) - 1).astype(np.int64)
    hi = np.clip(np.floor(tri.max(1) + 0.5), 0, np.array(grid.shape) - 1).astype(np.int64)
    size = hi - lo + 1
    count = size.prod(1)
    out = np.zeros(grid.shape, bool)
    block = (np.cumsum(count) - 1) // chunk
    for b in np.unique(block):
        rows = np.nonzero(block == b)[0]
        t = np.repeat(rows, count[rows])
        k = np.arange(len(t)) - np.repeat(np.cumsum(count[rows]) - count[rows], count[rows])
        s = size[t]
        ijk = lo[t] + np.stack([k // (s[:, 1] * s[:, 2]), k // s[:, 2] % s[:, 1], k % s[:, 2]], 1)
        hit = ijk[_triangle_hits_unit_box(tri[t] - ijk[:, None])]
        out[tuple(hit.T)] = True
    return out


def _triangle_hits_unit_box(t, eps=1e-9):
    """t: (n, 3, 3) triangles relative to the centre of a unit box."""
    edges = np.roll(t, -1, 1) - t
    axes = [np.cross(edges[:, 0], edges[:, 1])]
    axes += [np.cross(np.eye(3)[a], edges[:, e]) for a in range(3) for e in range(3)]
    hit = np.ones(len(t), bool)
    for axis in axes:  # the three box axes are covered by the candidate range
        p = np.einsum("nvc,nc->nv", t, axis)
        r = 0.5 * np.abs(axis).sum(1) + eps
        hit &= (p.min(1) <= r) & (p.max(1) >= -r)
    return hit


def contains(mesh, point):
    """Inside test: signed ray crossings along the three axes, majority vote.

    Exact for closed meshes; the vote keeps a small gap from flipping the answer.
    """
    v, f = mesh
    votes = 0
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        above = v[:, i] > point[i]
        a, b, c = above[f[:, 0]], above[f[:, 1]], above[f[:, 2]]
        t = v[f[(a != b) | (a != c)]]
        x, y, z = t[..., i] - point[i], t[..., j] - point[j], t[..., axis] - point[axis]
        hit = np.zeros(len(t), bool)
        for k in range(3):  # even-odd rule, consistent on shared edges
            m = (k + 1) % 3
            cross = (x[:, k] > 0) != (x[:, m] > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                hit ^= cross & (0 < y[:, k] - x[:, k] * (y[:, m] - y[:, k]) / (x[:, m] - x[:, k]))
        x, y, z = x[hit], y[hit], z[hit]
        w = np.stack([x[:, (k + 1) % 3] * y[:, (k + 2) % 3] - x[:, (k + 2) % 3] * y[:, (k + 1) % 3]
                      for k in range(3)], 1)
        area = w.sum(1)
        depth = np.divide((w * z).sum(1), area, out=np.full(len(area), -1.0), where=area != 0)
        votes += np.sign(area[depth > 0]).sum() != 0
    return votes >= 2


def label_voxels(tissue, bones, grid):
    """Return (labels, skin surface): 0 air, 1 soft tissue, 2 + i bone i."""
    skin = surface_voxels(tissue, grid)
    labels = np.where(skin, TISSUE, -1).astype(np.int32)
    for i, bone in enumerate(bones):
        labels[surface_voxels(bone, grid)] = FIRST_BONE + i
    # Surfaces separate the rest into regions; one inside test decides each region.
    regions, _ = ndimage.label(labels < 0, FACE_CONNECTED)
    ids, first = np.unique(regions, return_index=True)
    value = np.zeros(len(ids), np.int32)
    order = [(FIRST_BONE + i, m) for i, m in enumerate(bones)][::-1] + [(TISSUE, tissue)]
    order = [(k, m, m[0].min(0), m[0].max(0)) for k, m in order]
    for r, start in zip(ids, first):
        if r:
            p = grid.centers(np.unravel_index(start, grid.shape))
            value[r] = next((k for k, mesh, lo, hi in order
                             if (p > lo).all() and (p < hi).all() and contains(mesh, p)), AIR)
    return np.where(labels < 0, value[regions], labels), skin


def assemble(labels, index, poisson_ratio):
    """Matrix rows for all numbered voxels; bone rows stay empty (prescribed)."""
    n = int(index.max()) + 1
    a = 1.0 / (1.0 - 2.0 * poisson_ratio)
    rows, cols, vals = [], [], []

    def add(r, c, value):
        rows.append(r)
        cols.append(c)
        vals.append(np.broadcast_to(np.asarray(value, float), r.shape))

    def neighbour(cells, offset):
        q = cells + offset
        ok = ((q >= 0) & (q < labels.shape)).all(1)
        out = np.full(len(q), -1, np.int64)
        out[ok] = index[tuple(q[ok].T)]
        return out

    unit = np.eye(3, dtype=int)

    # Air next to the skin: average of the known neighbours, i.e. a free surface.
    cells = np.argwhere((labels == AIR) & (index >= 0))
    me = index[tuple(cells.T)]
    degree = np.zeros(len(cells))
    for axis in range(3):
        for s in (-1, 1):
            nb = neighbour(cells, s * unit[axis])
            ok = nb >= 0
            degree += ok
            for c in range(3):
                add(3 * me[ok] + c, 3 * nb[ok] + c, 1.0)
    for c in range(3):
        add(3 * me + c, 3 * me + c, -degree)

    # Soft tissue: laplace(u) + a * grad(div(u)) = 0 with central differences.
    cells = np.argwhere((labels == TISSUE) & (index >= 0))
    me = index[tuple(cells.T)]
    for c in range(3):
        add(3 * me + c, 3 * me + c, -(6 + 2 * a))
        for axis in range(3):
            for s in (-1, 1):
                add(3 * me + c, 3 * neighbour(cells, s * unit[axis]) + c, 1 + a * (axis == c))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for s in (-1, 1):
            for t in (-1, 1):
                nb = neighbour(cells, s * unit[i] + t * unit[j])
                add(3 * me + i, 3 * nb + j, 0.25 * a * s * t)
                add(3 * me + j, 3 * nb + i, 0.25 * a * s * t)

    r, c, v = (np.concatenate(x) for x in (rows, cols, vals))
    if len(c) and c.min() < 0:
        raise ValueError("soft tissue reaches the border of the grid")
    return sparse.csr_matrix((v, (r, c)), shape=(3 * n, 3 * n))


def bone_motion(transforms, count, label, points):
    """Displacement of all points that carry the number of a bone, zero for the others."""
    transforms = [np.asarray(t, float) for t in transforms]
    if len(transforms) != count or any(t.shape != (4, 4) for t in transforms):
        raise ValueError(f"expected {count} matrices of shape 4x4")
    u = np.zeros((len(points), 3))
    for i, t in enumerate(transforms):
        x = points[label == i]
        u[label == i] = x @ t[:3, :3].T + t[:3, 3] - x
    return u


def sample(grid, cells, values, points, order, extend=True):
    """Interpolate values known at some cells; ``extend``: outside take the nearest known cell, else 0."""
    known = np.zeros(grid.shape, bool)
    known[tuple(cells.T)] = True
    nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True) if extend else None
    at = grid.index(points).T
    out = np.empty((at.shape[1], 3))
    for c in range(3):
        field = np.zeros(grid.shape)
        field[tuple(cells.T)] = values[:, c]
        if extend:
            field = field[tuple(nearest)]
        out[:, c] = ndimage.map_coordinates(field, at, order=order, mode="mirror")
    return out


@dataclass
class Solution:
    model: SoftTissueModel
    u: np.ndarray  # displacement of every numbered voxel, mm
    iterations: int
    residual: float
    converged: bool

    def displacement(self, points):
        """Displacement in mm at arbitrary points, meant for points on the skin."""
        m, p = self.model, self.model.params
        n = m.band_size if p.band_only else len(m.cells)
        return sample(m.grid, m.cells[:n], self.u[:n], points, p.spline_order, extend=not p.band_only)


class SoftTissueModel:
    """Geometry and matrix for one patient; ``solve`` can be called for many plans."""

    def __init__(self, tissue, bones, params=Params(), photo=None):
        self.params = params
        tissue, self.bones = as_mesh(tissue), [as_mesh(b) for b in bones]
        if not self.bones:
            raise ValueError("at least one bone is required")
        extra = [as_mesh(photo)] if photo is not None else []
        self.grid = Grid.around([tissue, *self.bones, *extra], params.voxel_size)
        self.labels, skin = label_voxels(tissue, self.bones, self.grid)

        band = ndimage.binary_dilation(skin, np.ones((5, 5, 5), bool))
        core = ndimage.binary_dilation(self.labels == TISSUE, np.ones((3, 3, 3), bool)) & ~band
        self.cells = np.concatenate([np.argwhere(band), np.argwhere(core)])
        self.band_size = int(band.sum())
        index = np.full(self.grid.shape, -1, np.int64)
        index[tuple(self.cells.T)] = np.arange(len(self.cells))

        self.cell_label = self.labels[tuple(self.cells.T)]
        if not (self.cell_label >= FIRST_BONE).any():
            raise ValueError("no bone touches the soft tissue, nothing can move it")
        matrix = assemble(self.labels, index, params.poisson_ratio)
        self._fixed = np.repeat(self.cell_label >= FIRST_BONE, 3)
        self._a_ff = matrix[~self._fixed][:, ~self._fixed]
        self._a_fb = matrix[~self._fixed][:, self._fixed]
        d = self._a_ff.diagonal()
        inverse = np.divide(1.0, d, out=np.ones_like(d), where=np.abs(d) > np.finfo(float).eps)
        self._jacobi = LinearOperator(self._a_ff.shape, matvec=lambda x: inverse * x.ravel())

    def solve(self, transforms, start=None):
        """transforms: one 4x4 matrix (mm, column vectors) per bone, in the order given."""
        u = bone_motion(transforms, len(self.bones), self.cell_label - FIRST_BONE, self.grid.centers(self.cells))
        if start is not None:
            u = np.where(self._fixed.reshape(-1, 3), u, start.u)

        p, flat = self.params, u.ravel()
        known = flat[self._fixed]
        rhs, scale = -self._a_fb @ known, np.linalg.norm(known) or 1.0
        x, done = flat[~self._fixed], 0
        if not known.any():
            x = np.zeros_like(x)
        residual = np.linalg.norm(rhs - self._a_ff @ x) / scale
        while residual >= p.tolerance and done < p.max_iterations:
            steps = min(p.iterations_per_restart, p.max_iterations - done)
            x, _ = bicgstab(self._a_ff, rhs, x0=x, rtol=0.0, atol=p.tolerance * scale,
                            maxiter=steps, M=self._jacobi)
            done += steps
            residual = np.linalg.norm(rhs - self._a_ff @ x) / scale
            if not np.isfinite(residual):
                raise ArithmeticError("the equation solver broke down")
        flat[~self._fixed] = x
        return Solution(self, flat.reshape(-1, 3), done, float(residual), residual < p.tolerance)
