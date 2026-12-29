import sys

import numpy as np
import pytest
from test_solver import box, join, move

from jawshift import FemModel, TetraModel, TetraParams, tetra, tetra_mesh
from jawshift.solver import as_mesh
from jawshift.surfaces import is_closed, volume

loops = pytest.importorskip("jawshift.tetra_loops")
COARSE = TetraParams(size=8.0)
SLOW = [move((0, -5, 0)), move()]


@pytest.fixture(scope="module")
def head():
    tissue = box((-31, -29, -41), (31, 29, 41))
    return tissue, [box((-13, -11, 9), (13, 11, 29)), box((-13, -11, -29), (13, 11, -9))]


@pytest.fixture(scope="module")
def model(head):
    return TetraModel(*head, COARSE)


def volumes(x, tets):
    p = x[tets]
    return np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6


def test_long_edges_are_divided_without_cracks():
    v, f = as_mesh(box((0, 0, 0), (3, 7, 20)))
    fine = tetra.refine((v, f), 2.0)
    edges = fine[0][fine[1]] - fine[0][np.roll(fine[1], 1, 1)]
    assert np.linalg.norm(edges, axis=2).max() <= 2.0 and is_closed(fine)
    assert volume(fine) == pytest.approx(3 * 7 * 20)
    np.testing.assert_array_equal(fine[0][:8], v)
    np.testing.assert_array_equal(tetra.refine(fine, 2.0)[1], fine[1])


def test_distance_to_a_surface():
    s = tetra_mesh.Surface(as_mesh(box(-10, 10)))
    points = np.random.default_rng(1).uniform(-25, 25, size=(500, 3))
    outside = np.linalg.norm(np.maximum(np.abs(points) - 10, 0), axis=1)
    expected = np.where(outside > 0, outside, 10 - np.abs(points).max(1))
    # near an edge the nearest sample may lie on the neighbouring triangle
    np.testing.assert_allclose(s.distance(points), expected, atol=0.05)
    limited = s.distance(points, 5.0)
    assert np.isinf(limited[expected > 6]).all() and np.isfinite(limited[expected < 4]).all()


def test_tetrahedra_fill_the_space_between_two_balls():
    trimesh = pytest.importorskip("trimesh")
    outer, inner = (trimesh.creation.icosphere(4, r) for r in (50.0, 25.0))
    a, b = (as_mesh((m.vertices, m.faces)) for m in (outer, inner))
    x, tets = tetra_mesh.fill(a, [b], 6.0)
    volume = volumes(x, tets)
    assert volume.min() > 0 and volume.sum() == pytest.approx(outer.volume - inner.volume, rel=0.01)
    faces = tetra_mesh.outer_faces(tets)
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()  # closed, no cracks
    r = np.linalg.norm(x[np.unique(faces)], axis=1)
    assert np.minimum(np.abs(r - 50), np.abs(r - 25)).max() < 0.3
    slope = np.linalg.inv(np.concatenate([np.ones((len(tets), 4, 1)), x[tets]], 2))[:, 1:].swapaxes(1, 2)
    slope /= np.linalg.norm(slope, axis=2, keepdims=True)
    angles = [180 - np.degrees(np.arccos((slope[:, i] * slope[:, j]).sum(1))) for i in range(4) for j in range(i)]
    assert np.min(angles) > 15 and np.max(angles) < 150  # between two faces: no slivers


def test_only_the_largest_part_is_filled():
    x, tets = tetra_mesh.fill(join(box(-15, 15), box((30, -8, -8), (46, 8, 8))), [], 3.0)
    assert np.abs(x).max() < 15.01 and volumes(x, tets).sum() == pytest.approx(30**3, rel=0.03)


def test_tensors_are_the_stiffness_of_linear_finite_elements():
    x, nu = (np.random.default_rng(2).normal(size=(4, 3)) * 5).astype(np.float32), 0.3
    slope = np.linalg.inv(np.column_stack([np.ones(4), x]))[1:].T
    lam, mu = nu / (1 + nu) / (1 - 2 * nu), 1 / 2 / (1 + nu)
    d = np.diag([2 * mu] * 3 + [mu] * 3)
    d[:3, :3] += lam
    b = np.zeros((6, 12))
    for a in range(3):
        b[a, a::3] = slope[:, a]
    for row, (i, j) in enumerate(((0, 1), (1, 2), (0, 2)), 3):
        b[row, i::3], b[row, j::3] = slope[:, j], slope[:, i]
    tets = np.array([[0, 1, 2, 3]])
    k = (b.T @ d @ b * abs(volumes(x, tets)[0])).reshape(4, 3, 4, 3).swapaxes(1, 2)
    start, count, near, block, inverse = loops.tensors(x, tets, np.float32(lam), np.float32(mu))
    for j in range(4):
        rows = slice(start[j], start[j] + count[j])
        assert sorted(near[rows]) == [i for i in range(4) if i != j]
        np.testing.assert_allclose(block[rows], k[j, near[rows]], atol=1e-5 * np.abs(k).max())
        np.testing.assert_allclose(inverse[j] @ k[j, j], np.eye(3), atol=1e-4)


def by_hand(tensors, fixed, u, tolerance):
    """The relaxation once more in plain Python."""
    start, count, near, block, inverse = tensors
    rows = [slice(a, a + n) for a, n in zip(start, count)]
    u, sweeps, awake = u.copy(), 0, np.zeros(len(u), bool)
    for j in np.nonzero(fixed)[0]:
        awake[near[rows[j]]] = True

    def settle(j):
        old = u[j].copy()
        if not fixed[j]:
            u[j] = -inverse[j] @ sum(k @ u[i] for k, i in zip(block[rows[j]], near[rows[j]]))
        return ((u[j] - old) ** 2).sum()

    while True:
        after, sweeps, changed = np.zeros(len(u), bool), sweeps + 1, False
        for j in np.nonzero(awake)[0]:
            if settle(j) > tolerance:
                changed = after[j] = True
                for i in near[rows[j]]:
                    after[i] = True
                    settle(i)
        awake = after
        if not changed:
            return u, sweeps


def test_compiled_loop_does_what_plain_python_does(head):
    model = TetraModel(*head, TetraParams(size=14.0))
    s, fixed = model.solve(SLOW), model.label >= 0
    start = np.where(model.label[:, None] == 0, np.float32([0, -5, 0]), np.float32(0))
    u, sweeps = by_hand(model.tensors, fixed, start, 1e-5)
    assert s.converged and s.iterations == sweeps > 5
    np.testing.assert_allclose(s.u, u, atol=2e-5)
    assert (s.u.dtype, s.iterations) == (np.float32, model.solve(SLOW).iterations)


def test_an_even_stretch_is_reproduced(head):
    shell = join(box(-30, 30), box(-20, 20), flip=True)  # all of the tissue surface sticks to it
    m = TetraModel(box(-26, 26), [shell], TetraParams(tolerance=1e-12))
    a = np.eye(3) + np.random.default_rng(3).normal(scale=0.05, size=(3, 3))
    s = m.solve([move((1, -2, 3), a)])
    assert (m.label < 0).sum() > 100 and s.converged
    np.testing.assert_allclose(s.u, m.points @ a.T + [1, -2, 3] - m.points, atol=1e-3)


def test_tissue_sticks_to_near_bones_and_to_the_upper_end(head, model):
    x, gaps = model.points, []
    for bone in head[1]:
        lo, hi = bone[0].min(0), bone[0].max(0)
        gaps.append(np.linalg.norm(np.maximum(np.maximum(lo - x, x - hi), 0), axis=1))
    gaps, label = np.min(gaps, 0), model.label
    top = x[:, 2] > x[:, 2].max() - 2
    assert (label[top] == 0).all() and top.sum() > 20
    assert (label[~top & (gaps > 2.5)] == -1).all() and (label[~top & (gaps < 2)] >= 0).all()
    assert ((label == 0) == (x[:, 2] > 0))[label >= 0].all()
    turned = TetraModel(*head, TetraParams(size=8.0, up=(0, 0, -1)))
    z = turned.points[:, 2]
    assert (turned.label[z < z.min() + 1.9] == 1).all()


def test_tissue_sticks_to_a_bone_too_thin_for_the_tetrahedra():
    sheet = box((-12, -12, -0.2), (12, 12, 0.2))
    m = TetraModel(box(-20, 20), [sheet], TetraParams(up=(0, 1, 0)))
    middle, height = (np.abs(m.points[:, :2]) < 10).all(1), np.abs(m.points[:, 2])
    near = middle & (height < 2)
    assert near.sum() >= 3 * 3 and (m.label[near] == 0).all()  # a whole layer, corners are 6 mm apart
    assert (m.label[middle & (height > 2.8)] == -1).all()


def test_skin_is_not_pulled_across_a_gap():
    n = 9  # two sheets, 4 mm apart and not connected
    ij = np.indices((n, n)).reshape(2, -1).T
    x = np.concatenate([np.column_stack([ij * 3.0, np.full(n * n, z)]) for z in (0.0, 4.0)])
    linked = (np.abs(x[:, None] - x[None]).sum(2) == 3)
    start, near = np.concatenate([[0], np.cumsum(linked.sum(1))]), np.nonzero(linked)[1]
    anchors = np.array([0, 40, n * n + 40])
    first, found = loops.regions(x, start, near, anchors, 10.0)
    regions = np.zeros((len(x), 3), bool)
    regions[np.repeat(np.arange(len(x)), np.diff(first)), found] = True
    close = np.linalg.norm(x[:, None] - x[anchors][None], axis=2) <= 10
    np.testing.assert_array_equal(regions, close & (x[:, None, 2] == x[anchors][None, :, 2]))


def test_skin_moves_by_the_weighted_mean_around_it(head, model):
    s = model.solve(SLOW)
    vertex = np.argmin(np.linalg.norm(model.skin - [3.0, -29.0, 19.0], axis=1))
    point = model.skin[vertex]
    d = np.linalg.norm(model.skin[model.anchors] - point, axis=1)
    w = np.maximum(1 - d / 10, 0) ** 2  # flat skin, everything within reach is connected
    np.testing.assert_allclose(s.displacement([point])[0], w @ s.u[model.partners] / w.sum(), atol=1e-6)
    assert not s.displacement([[0, -100, 0]]).any()  # nothing within reach
    pairs = np.linalg.norm(model.skin[model.anchors] - model.points[model.partners], axis=1)
    assert pairs.max() <= 3.5 and len(np.unique(model.anchors)) == len(model.anchors) > 200


def test_moved_half_follows_and_other_half_stays(model):
    upper, lower = model.solve(SLOW).displacement([[0, -29, 15], [0, -29, -19]])
    assert -5 < upper[1] < -2 and -1.2 < lower[1] <= 0


def test_agrees_with_cubes_where_the_top_does_not_matter(head):
    plan = [move(), move((0, -3, 0))]  # the lower bone moves, the attached upper end stays in both
    front = np.array([[x, -29, z] for x in (-10, 0, 10) for z in (-25, -15, 0, 15)], float)
    cubes = FemModel(*head).solve(plan).displacement(front)
    usual, patient = (np.abs(TetraModel(*head, TetraParams(tolerance=t)).solve(plan).displacement(front)
                             - cubes).max() for t in (1e-5, 1e-9))
    assert patient < 0.4 and patient < usual < 1  # the usual tolerance stops before everything is in balance


def test_no_motion_gives_no_displacement(model):
    s = model.solve([np.eye(4)] * 2)
    assert not s.u.any() and s.converged


def test_too_few_sweeps_are_reported(head):
    assert not TetraModel(*head, TetraParams(size=8.0, max_iterations=3)).solve(SLOW).converged


def test_bad_input_is_rejected(head, model):
    tissue, bones = head
    with pytest.raises(ValueError, match="no bone touches"):
        TetraModel(tissue, [box(100, 120)], COARSE)
    with pytest.raises(ValueError, match="no soft tissue"):
        TetraModel(tissue, [box(-60, 60)], COARSE)
    with pytest.raises(ValueError, match="expected 2 matrices"):
        model.solve([np.eye(4)])
    with pytest.raises(ValueError, match="poisson_ratio"):
        TetraParams(poisson_ratio=0.5)
    with pytest.raises(ValueError, match="must be positive"):
        TetraParams(size=0)
    with pytest.raises(ValueError, match="at least one bone"):
        TetraModel(tissue, [])


def test_missing_packages_are_named(head, monkeypatch):
    monkeypatch.delitem(sys.modules, "jawshift.tetra_loops")
    monkeypatch.delattr("jawshift.tetra_loops")
    monkeypatch.setitem(sys.modules, "numba", None)
    with pytest.raises(ImportError, match=r"jawshift\[tetra\]"):
        TetraModel(*head)
