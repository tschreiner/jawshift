"""Finite elements: slower than ``solver``, but exact for large turns of the bones.

The head is a block of small cubes, each an elastic element with eight corners. Corners inside a bone
move with that bone, all others settle until the forces are in balance. Every element is compared with
its own turned rest shape ("corotational" elements), so turning tissue does not swell it.
See docs/how-it-works.md. All lengths are millimetres, a mesh is a tuple ``(vertices, faces)``.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage, sparse

from .solver import FACE_CONNECTED, Grid, as_mesh, bone_motion, sample, surface_voxels

CORNERS = np.indices((2, 2, 2)).reshape(3, 8).T  # of one element, in units of its edge
CHUNK = 4096  # elements that one thread handles at a time; fits into the processor cache


@dataclass(frozen=True)
class FemParams:
    """Settings of the finite element method; the defaults are meant to be kept."""

    voxel_size: float = 3.0  # edge of an element
    poisson_ratio: float = 0.45
    tolerance: float = 1e-3  # |forces that are left| / |forces of the bone movement|
    max_iterations: int = 5000
    large_turns: bool = True  # False: treat turns as small, faster
    spline_order: int = 1  # smoothness between the corners: 1 linear, 3 cubic

    def __post_init__(self):
        if not self.voxel_size > 0:
            raise ValueError("voxel_size must be positive")
        if not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must be in [0, 0.5)")


def element_stiffness(nu):
    """24x24 matrix of a unit cube with Young's modulus 1 (2x2x2 Gauss points)."""
    d = np.zeros((6, 6))
    d[:3, :3] = nu
    d[range(6), range(6)] = [1 - nu] * 3 + [(1 - 2 * nu) / 2] * 3
    d /= (1 + nu) * (1 - 2 * nu)
    k = np.zeros((24, 24))
    for point in 0.5 + (CORNERS - 0.5) / np.sqrt(3):
        w = np.where(CORNERS, point, 1 - point)
        slope = np.where(CORNERS, 1.0, -1.0)
        grad = np.stack([slope[:, a] * w[:, (a + 1) % 3] * w[:, (a + 2) % 3] for a in range(3)], 1)
        b = np.zeros((6, 24))
        for a in range(3):
            b[a, a::3] = grad[:, a]
        for row, (i, j) in enumerate(((0, 1), (1, 2), (0, 2)), 3):
            b[row, i::3], b[row, j::3] = grad[:, j], grad[:, i]
        k += b.T @ d @ b / 8
    return k


def centers_inside(mesh, grid):
    """Mark every voxel whose centre is inside the closed mesh; two of three directions decide."""
    votes = np.zeros(grid.shape, np.int8)
    v, f = mesh
    tri = grid.index(v)[f] + 1e-6 * np.array([1.0, 1.7, 2.3])  # keeps the rays off vertices and edges
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        t = tri[:, :, [i, j, axis]]
        shape = grid.shape[i], grid.shape[j], grid.shape[axis]
        lo = np.maximum(np.ceil(t[..., :2].min(1)), 0).astype(np.int64)
        size = np.maximum(np.minimum(np.floor(t[..., :2].max(1)).astype(np.int64) + 1, shape[:2]) - lo, 0)
        count = size.prod(1)
        t = np.repeat(np.arange(len(t)), count), t
        k = np.arange(len(t[0])) - np.repeat(np.cumsum(count) - count, count)
        ray = lo[t[0]] + np.stack([k // np.maximum(size[t[0], 1], 1), k % np.maximum(size[t[0], 1], 1)], 1)
        corner = t[1][t[0]]
        x, y = corner[..., 0] - ray[:, :1], corner[..., 1] - ray[:, 1:]
        w = np.stack([x[:, (c + 1) % 3] * y[:, (c + 2) % 3] - x[:, (c + 2) % 3] * y[:, (c + 1) % 3]
                      for c in range(3)], 1)
        hit = (w > 0).all(1) | (w < 0).all(1)
        ray, w = ray[hit], w[hit]
        depth = (w * corner[hit, :, 2]).sum(1) / w.sum(1)
        first = np.clip(np.ceil(depth), 0, shape[2]).astype(np.int64)
        turns = np.zeros((*shape[:2], shape[2] + 1), np.int32)
        np.add.at(turns, (ray[:, 0], ray[:, 1], first), np.sign(w[:, 0]).astype(np.int32))
        votes += (np.cumsum(turns, 2)[..., :-1] != 0).transpose([(a - i) % 3 for a in range(3)])
    return votes >= 2


class _Elements:
    """Forces of all elements, computed in threads without building the large matrix."""

    def __init__(self, nodes, n, stiffness):
        self.nodes, self.n = nodes, n
        order = np.arange(24).reshape(8, 3).T.ravel()  # all x, then all y, then all z
        self.k = stiffness[np.ix_(order, order)]
        self.parts = []
        for start in range(0, len(nodes), CHUNK):
            part = slice(start, min(start + CHUNK, len(nodes)))
            c = nodes[part]
            lo, hi = int(c.min()), int(c.max()) + 1
            scatter = sparse.csr_matrix((np.ones(c.size), (c.ravel() - lo, np.arange(c.size))), (hi - lo, c.size))
            self.parts.append((part, lo, hi, scatter))
        self.pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1))
        self.diagonal = np.bincount(nodes.ravel(), np.tile(np.diag(stiffness)[::3], len(nodes)), n)[:, None]

    def forces(self, u, turn=None, whole=False):
        """K u, with ``turn`` R K R'u; ``whole`` compares with the turned rest shape instead."""
        rest = CORNERS.T - 0.5

        def one(job):
            part, lo, hi, scatter = job
            corners = self.nodes[part]
            v = [u[:, c][corners] for c in range(3)]
            if turn is not None:
                r = turn[part][..., None]
                if whole:
                    v = [v[c] + rest[c] for c in range(3)]
                v = [v[0] * r[:, 0, c] + v[1] * r[:, 1, c] + v[2] * r[:, 2, c] for c in range(3)]
                if whole:
                    v = [v[c] - rest[c] for c in range(3)]
            f = np.concatenate(v, 1) @ self.k
            v = [f[:, 8 * c:8 * c + 8] for c in range(3)]
            if turn is not None:
                v = [v[0] * r[:, c, 0] + v[1] * r[:, c, 1] + v[2] * r[:, c, 2] for c in range(3)]
            return lo, hi, scatter @ np.stack([x.ravel() for x in v], 1)

        out = np.zeros((self.n, 3))
        for lo, hi, f in self.pool.map(one, self.parts):
            out[lo:hi] += f
        return out

    def turns(self, u):
        """Rotation of every element, from its mean deformation."""
        def one(job):
            f = np.einsum("eci,cj->eij", u[self.nodes[job[0]]], (CORNERS - 0.5) / 2) + np.eye(3)
            a, _, b = np.linalg.svd(f)
            a[:, :, 2] *= np.sign(np.linalg.det(a @ b))[:, None]
            return a @ b

        return np.concatenate(list(self.pool.map(one, self.parts)))


@dataclass
class FemSolution:
    model: FemModel
    u: np.ndarray  # displacement of every corner in use, mm
    iterations: int
    residual: float
    converged: bool

    def displacement(self, points):
        """Displacement in mm at arbitrary points, meant for points on the skin."""
        m = self.model
        return sample(m.corners, m.cells, self.u, points, m.params.spline_order)


class FemModel:
    """Geometry and elements for one patient; ``solve`` can be called for many plans.

    tissue  closed mesh of the skin
    bones   closed meshes
    gaps    closed meshes, soft tissue inside them is taken out, for example between the lips
    loose   closed meshes, soft tissue inside them does not stick to the bone, for example at the teeth
    """

    def __init__(self, tissue, bones, params=FemParams(), gaps=(), loose=()):
        self.params, h = params, params.voxel_size
        tissue, self.bones = as_mesh(tissue), [as_mesh(b) for b in bones]
        gaps, loose = [as_mesh(m) for m in gaps], [as_mesh(m) for m in loose]
        if not self.bones:
            raise ValueError("at least one bone is required")
        self.grid = grid = Grid.around([tissue, *self.bones], h, margin=2)
        self.corners = corners = Grid(grid.origin - h / 2, h, tuple(n + 1 for n in grid.shape))

        label = np.full(corners.shape, -1, np.int32)
        for i, bone in enumerate(self.bones):
            label[surface_voxels(bone, corners) | centers_inside(bone, corners)] = i
        for mesh in loose:  # the outermost layer of the bone becomes soft
            label[ndimage.binary_dilation(label < 0) & centers_inside(mesh, corners)] = -1

        solid = centers_inside(tissue, grid)
        for mesh in gaps:
            solid &= ~centers_inside(mesh, grid)
        pieces, _ = ndimage.label(solid, FACE_CONNECTED)
        size = np.bincount(pieces.ravel())
        size[0] = 0
        elements = np.argwhere(pieces == size.argmax()) if size.any() else np.empty((0, 3), int)
        nodes = np.ravel_multi_index(tuple(np.moveaxis(elements[:, None] + CORNERS, 2, 0)), corners.shape)
        nodes = nodes[(label.ravel()[nodes] < 0).any(1)]  # the rest is inside a bone
        used, nodes = np.unique(nodes, return_inverse=True)
        self.cells = np.stack(np.unravel_index(used, corners.shape), 1)
        self.cell_label = label.ravel()[used]
        if not (self.cell_label >= 0).any():
            raise ValueError("no bone touches the soft tissue, nothing can move it")
        self._free = (self.cell_label < 0)[:, None]
        self._elements = _Elements(nodes.reshape(-1, 8), len(used), element_stiffness(params.poisson_ratio))
        # A solution with larger elements is a good first guess and costs little.
        self._coarse = None
        if h < 4:
            self._coarse = FemModel(tissue, self.bones, replace(params, voxel_size=2 * h, tolerance=0.01), gaps, loose)

    def solve(self, transforms, start=None):
        """transforms: one 4x4 matrix (mm, column vectors) per bone, in the order given."""
        h, p, free = self.params.voxel_size, self.params, self._free
        x = self.corners.centers(self.cells)
        bone = bone_motion(transforms, len(self.bones), self.cell_label, x) / h
        total = 0
        if start is None and self._coarse is not None and bone.any():
            start = self._coarse.solve(transforms)
            total = start.iterations
        u = bone if start is None else np.where(free, start.displacement(x) / h, bone)
        scale = np.linalg.norm(self._elements.forces(bone) * free) or 1.0
        if not bone.any():
            u = np.zeros_like(u)
        turn, residual = None, np.inf
        for step in range(50):
            if p.large_turns:
                turn = self._turns(u, turn, step)
            r = -self._elements.forces(u, turn, whole=True) * free
            residual = np.linalg.norm(r) / scale
            if residual < p.tolerance or total >= p.max_iterations:
                break
            goal = max(0.1 * residual, 0.5 * p.tolerance) * scale
            du, done = self._descend(r, turn, goal, p.max_iterations - total)
            u, total = u + du, total + done
            if not np.isfinite(u).all():
                raise ArithmeticError("the equation solver broke down")
        return FemSolution(self, u * h, total, float(residual), bool(residual < p.tolerance))

    def _turns(self, u, before, step):
        turn = self._elements.turns(u)
        if step >= 10:  # crushed elements may flip back and forth for ever: keep what they had
            jump = np.einsum("eij,eij->e", turn, before) < 3 - 0.01  # about 6 degrees
            turn[jump] = before[jump]
        return turn

    def _descend(self, r, turn, goal, limit):
        """Conjugate gradients with Jacobi preconditioner for K_turned du = r."""
        inverse = self._free / self._elements.diagonal
        du, z, done = np.zeros_like(r), inverse * r, 0
        p, rz = z.copy(), np.vdot(r, z)
        while done < limit:
            done += 1
            q = self._elements.forces(p, turn) * self._free
            step = rz / np.vdot(p, q)
            du += step * p
            r = r - step * q
            if np.linalg.norm(r) < goal:
                break
            z = inverse * r
            rz, last = np.vdot(r, z), rz
            p = z + rz / last * p
        return du, done
