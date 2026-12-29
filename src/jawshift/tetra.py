"""Mass tensors: tetrahedra whose surface follows skin and bones, instead of cubes.

The soft tissue between skin and bones is filled with tetrahedra. Corners at a bone move with it. Every
other corner is set to the place where the forces of its neighbours cancel, one after the other,
until no step is long enough to matter. The skin then follows the surface of the tetrahedra around it.
See docs/how-it-works.md. All lengths are millimetres, a mesh is a tuple ``(vertices, faces)``.

Needs ``pip install "jawshift[tetra]"``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .solver import as_mesh, bone_motion
from .tetra_mesh import fill, outer_faces

SPACING = 2.0  # longer edges of skin and bones are divided, because distances are taken between vertices


@dataclass(frozen=True)
class TetraParams:
    """Settings of the mass tensor method; the defaults are meant to be kept."""

    size: float = 6.0  # longest edge of the tetrahedra inside the tissue
    young: float = 3000.0  # cancels out, apart from rounding
    poisson_ratio: float = 0.46
    attach: float = 2.5  # tissue closer to a bone than this sticks to it
    top: float = 2.0  # closer than this to the upper end of the tissue it always sticks to the nearest bone
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)  # direction to the upper end of the head
    pair: float = 3.5  # largest distance between a corner of the tissue surface and the skin vertex it moves
    reach: float = 10.0  # radius in which such a vertex takes the skin along
    tolerance: float = 1e-5  # mm², squared length of a step that no longer matters
    max_iterations: int = 3000

    def __post_init__(self):
        if not self.size > 0:
            raise ValueError("size must be positive")
        if not 0 <= self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must be in [0, 0.5)")


def _loops():
    try:
        from . import tetra_loops
    except ModuleNotFoundError as e:
        raise ImportError('method="tetra" needs: pip install "jawshift[tetra]"') from e
    return tetra_loops


def refine(mesh, longest=SPACING):
    """Divide edges until none is longer than ``longest``. The old vertices keep their numbers."""
    v, f = mesh
    while True:
        edges = np.sort(np.stack([f, np.roll(f, -1, 1)], 2), 2).reshape(-1, 2)
        key, where = np.unique(edges @ [len(v), 1], return_inverse=True)
        a, b = key // len(v), key % len(v)
        far = np.linalg.norm(v[a] - v[b], axis=1) > longest
        if not far.any():
            return v, f
        middle = np.where(far, len(v) + np.cumsum(far) - 1, -1)[where].reshape(-1, 3)  # of the edges 01, 12, 20
        v = np.concatenate([v, (v[a[far]] + v[b[far]]) / 2])
        count = (middle >= 0).sum(1)
        first = np.where(count == 1, np.argmax(middle >= 0, 1), np.where(count == 2, np.argmin(middle, 1) + 1, 0))
        turn = (first[:, None] + np.arange(3)) % 3  # divided edges come first
        (a, b, c), (ab, bc, ca) = np.take_along_axis(f, turn, 1).T, np.take_along_axis(middle, turn, 1).T
        f = np.concatenate([np.stack(corners, 1)[count == n] for n, corners in (
            (0, (a, b, c)), (1, (a, ab, c)), (1, (ab, b, c)), (2, (a, ab, c)), (2, (ab, b, bc)), (2, (ab, bc, c)),
            (3, (a, ab, ca)), (3, (ab, b, bc)), (3, (ca, bc, c)), (3, (ab, bc, ca)))])


@dataclass
class TetraSolution:
    model: TetraModel
    u: np.ndarray  # displacement of every corner of the tetrahedra, mm
    iterations: int
    converged: bool

    def displacement(self, points):
        """Displacement in mm at arbitrary points, meant for points on the skin.

        Weighted mean of the skin vertices that are moved by the tissue, weight ``(1 - distance / reach)²``.
        """
        m, points = self.model, np.asarray(points, float)
        _, vertex = m.skin_tree.query(points, workers=-1)
        return m.loops.warp(points, vertex, *m.regions, m.skin[m.anchors], self.u[m.partners], m.params.reach)


class TetraModel:
    """Tetrahedra and mass tensors for one patient; ``solve`` can be called for many plans.

    tissue  closed mesh of the skin
    bones   closed meshes
    """

    def __init__(self, tissue, bones, params=TetraParams()):
        self.params, self.loops = params, _loops()
        tissue, self.bones = as_mesh(tissue), [as_mesh(b) for b in bones]
        if not self.bones:
            raise ValueError("at least one bone is required")
        self.points, self.tets = x, tets = fill(tissue, self.bones, params.size)
        if not len(tets):
            raise ValueError("no soft tissue between skin and bones")
        self.surface = np.unique(outer_faces(tets))
        self.label = self._attach()
        lame = (params.young * params.poisson_ratio / ((1 - 2 * params.poisson_ratio) * (1 + params.poisson_ratio)),
                params.young / (2 * (1 + params.poisson_ratio)))
        self.tensors = self.loops.tensors(x.astype(np.float32), tets, *map(np.float32, lame))
        self._pair(tissue)

    def _attach(self):
        """Number of the bone that every corner sticks to, -1 for none.

        Also inside the tissue: bone walls thinner than the tetrahedra leave no surface of their own.
        """
        x, p = self.points, self.params
        height = x @ np.asarray(p.up, float) / np.linalg.norm(p.up)
        top = height.max() - height < p.top
        nearest, label = np.where(top, np.inf, p.attach), np.full(len(x), -1)
        touched = False
        for i, bone in enumerate(self.bones):
            d, _ = cKDTree(refine(bone)[0]).query(x, workers=-1)
            touched |= (d < p.attach).any()
            label[d < nearest] = i
            nearest = np.minimum(nearest, d)
        if not touched:
            raise ValueError("no bone touches the soft tissue, nothing can move it")
        return label

    def _pair(self, tissue):
        """Skin vertices and corners of the tissue surface that are each other's nearest."""
        self.skin, faces = refine(tissue)
        self.skin_tree, x = cKDTree(self.skin), self.points[self.surface]
        d, vertex = self.skin_tree.query(x, workers=-1)
        _, back = cKDTree(x).query(self.skin[vertex], workers=-1)
        ok = (d <= self.params.pair) & (back == np.arange(len(x)))
        self.anchors, self.partners = vertex[ok], self.surface[ok]
        ends = np.concatenate([faces, np.roll(faces, -1, 1)], 1).reshape(-1, 2, 3).transpose(0, 2, 1).reshape(-1, 2)
        ends = np.concatenate([ends, ends[:, ::-1]])
        links = sparse.csr_matrix((np.ones(len(ends)), ends.T), (len(self.skin),) * 2)
        # Over the surface, so that the upper lip does not pull the lower one although they are near.
        self.regions = self.loops.regions(self.skin, links.indptr, links.indices, self.anchors, self.params.reach)

    def solve(self, transforms):
        """transforms: one 4x4 matrix (mm, column vectors) per bone, in the order given."""
        p, x = self.params, self.points.astype(np.float32)
        u = bone_motion(transforms, len(self.bones), self.label, x).astype(np.float32)
        sweeps, converged = self.loops.relax(*self.tensors, self.label >= 0, u, np.float32(p.tolerance),
                                             p.max_iterations)
        return TetraSolution(self, u, sweeps, converged)
