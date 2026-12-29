from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from jawshift import solver as st

CUBE_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                   [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
EXACT = st.Params(tolerance=1e-10, max_iterations=5000, iterations_per_restart=200)


def box(lo, hi):
    lo, hi = np.broadcast_to(lo, 3), np.broadcast_to(hi, 3)
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    return lo + c * (hi - lo), CUBE_F


def join(a, b, flip=False):
    return np.vstack([a[0], b[0]]), np.vstack([a[1], (b[1][:, ::-1] if flip else b[1]) + len(a[0])])


def simulate(tissue, bones, transforms, params=st.Params()):
    solution = st.SoftTissueModel(tissue, bones, params).solve(transforms)
    return tissue[0] + solution.displacement(tissue[0]), solution


def move(t=(0, 0, 0), linear=None):
    m = np.eye(4)
    m[:3, 3] = t
    if linear is not None:
        m[:3, :3] = linear
    return m


@pytest.fixture(scope="module")
def head():
    """Soft block with a bone in the middle of its upper and of its lower half."""
    tissue = box((-31, -29, -41), (31, 29, 41))
    return tissue, [box((-13, -11, 9), (13, 11, 29)), box((-13, -11, -29), (13, 11, -9))]


def test_surface_voxels_against_dense_sampling():
    rng = np.random.default_rng(1)
    mesh = rng.uniform(0, 40, (30, 3)), rng.integers(0, 30, (25, 3))
    mesh = mesh[0], mesh[1][[len(set(f)) == 3 for f in mesh[1]]]
    grid = st.Grid.around([mesh], 4.0)
    i, j = np.mgrid[0:301, 0:301]
    w = np.stack([i, j, 300 - i - j], -1)[i + j <= 300] / 300
    points = grid.index(np.einsum("kc,tcx->tkx", w, mesh[0][mesh[1]]).reshape(-1, 3))
    sampled = np.zeros(grid.shape, bool)
    sampled[tuple(np.rint(points).astype(int).T)] = True
    got = st.surface_voxels(mesh, grid)
    assert not (sampled & ~got).any()  # never misses a touched voxel
    for v in np.argwhere(got & ~sampled):  # extras are only grazed
        assert np.abs(points - v).max(1).min() < 0.5 + 0.1
    assert np.array_equal(got, st.surface_voxels(mesh, grid, chunk=50))


def test_grid_is_centred_with_margin():
    grid = st.Grid.around([box(0, (10, 20, 30))], 4.0)
    assert grid.shape == (11, 13, 16)
    np.testing.assert_allclose(grid.centers((np.array(grid.shape) - 1) / 2), [5, 10, 15])


def test_rounding_errors_do_not_change_the_grid():
    corners = np.array([[-60.0, -60, -60], [60, 60, 60]])  # exactly 30 voxels wide
    exact = st.Grid.around([(corners, None)], 4.0)
    for noise in (-1e-5, 1e-5):  # mm, about what the float32 coordinates of Blender lose
        grid = st.Grid.around([(corners * (1 + noise / 60), None)], 4.0)
        assert grid.shape == exact.shape and np.allclose(grid.origin, exact.origin, atol=1e-3)


def test_inside_test_on_a_sphere_and_with_a_gap():
    trimesh = pytest.importorskip("trimesh")
    ball = trimesh.creation.icosphere(3, 10.0)
    p = np.random.default_rng(4).uniform(-11, 11, (300, 3))
    p = np.vstack([p, [[0, 0, 0], [0, 0, 5], [0, 9, 0], [0, 0, 10.5]]])  # rays through vertices
    r = np.linalg.norm(p, axis=1)
    p, r = p[abs(r - 10) > 0.2], r[abs(r - 10) > 0.2]
    for faces in (ball.faces, ball.faces[:, ::-1], ball.faces[1:]):
        assert [st.contains((ball.vertices, faces), q) for q in p] == list(r < 10)


def test_labels(head):
    tissue, bones = head
    grid = st.Grid.around([tissue, *bones], 4.0)
    labels, skin = st.label_voxels(tissue, bones, grid)
    at = lambda *p: labels[tuple(np.rint(grid.index(p)).astype(int))]
    assert [at(0, 0, 19), at(0, 0, -19), at(0, 0, 0), at(0, 0, 50)] == [2, 3, 1, 0]
    assert (labels[skin] == st.TISSUE).all()
    # later bones win where surfaces share a voxel, bones win over tissue
    twice, _ = st.label_voxels(tissue, [bones[0], bones[0]], grid)
    assert not (twice == 2).any() and (twice == 3).any()


def test_stencil_is_exact_for_quadratic_fields(head):
    model = st.SoftTissueModel(*head)
    index = np.full(model.grid.shape, -1)
    index[tuple(model.cells.T)] = np.arange(len(model.cells))
    nu = 0.4
    matrix = st.assemble(model.labels, index, nu)
    rng = np.random.default_rng(2)
    q = rng.normal(size=(3, 3, 3))
    q = q + q.transpose(0, 2, 1)  # u_c = x' q_c x / 2 + linear part
    x = model.cells.astype(float)
    u = 0.5 * np.einsum("ni,cij,nj->nc", x, q, x) + x @ rng.normal(size=(3, 3))
    expected = np.einsum("cii->c", q) + np.einsum("iic->c", q) / (1 - 2 * nu)
    tissue = model.cell_label == st.TISSUE
    got = (matrix @ u.ravel()).reshape(-1, 3)[tissue]
    np.testing.assert_allclose(got, np.broadcast_to(expected, got.shape), atol=1e-7)


def test_enclosed_tissue_follows_affine_motion_exactly():
    shell = join(box(-30, 30), box(-20, 20), flip=True)
    model = st.SoftTissueModel(box(-22, 22), [shell], EXACT)
    a = np.eye(3) + np.random.default_rng(3).normal(scale=0.05, size=(3, 3))
    s = model.solve([move((1, -2, 3), a)])
    inside = model.cell_label == st.TISSUE
    assert inside.sum() > 300 and s.converged
    x = model.grid.centers(model.cells[inside])
    np.testing.assert_allclose(s.u[inside], x @ a.T + [1, -2, 3] - x, atol=1e-6)


def test_common_translation_moves_the_whole_skin(head):
    params = replace(EXACT, band_only=False)
    v, s = simulate(*head, [move((1, -2, 3))] * 2, params)
    np.testing.assert_allclose(v - head[0][0], np.tile([1.0, -2, 3], (8, 1)), atol=1e-6)


def test_no_motion_gives_no_displacement(head):
    v, s = simulate(*head, [np.eye(4)] * 2)
    assert np.array_equal(v, head[0][0]) and s.converged and s.iterations == 0


def test_iterative_solution_matches_direct_solver(head):
    model = st.SoftTissueModel(*head, replace(EXACT, voxel_size=7.0))
    s = model.solve([move((0, -5, 0)), move()])
    free = ~model._fixed
    direct = spsolve(model._a_ff.tocsc(), -model._a_fb @ s.u.ravel()[model._fixed])
    np.testing.assert_allclose(s.u.ravel()[free], direct, atol=1e-6)


def test_moved_half_follows_and_other_half_stays(head):
    model = st.SoftTissueModel(*head, EXACT)
    s = model.solve([move((0, -5, 0)), move()])
    upper, lower = s.displacement([[0, -29, 19], [0, -29, -19]])
    assert -5 < upper[1] < -2.5 and -1.2 < lower[1] < 0
    mirrored = s.displacement([[9, -29, 19], [-9, -29, 19]])
    np.testing.assert_allclose(mirrored[0], mirrored[1] * [-1, 1, 1], atol=1e-6)


def test_warm_start_reaches_the_same_result(head):
    model = st.SoftTissueModel(*head, EXACT)
    first = model.solve([move((0, -5, 0)), move()])
    plan = [move((0, -6, 1)), move((1, 0, 0))]
    np.testing.assert_allclose(model.solve(plan, first).u, model.solve(plan).u, atol=1e-6)


def test_bad_input_is_rejected(head):
    tissue, bones = head
    with pytest.raises(ValueError, match="no bone touches"):
        st.SoftTissueModel(tissue, [box(100, 120)])
    with pytest.raises(ValueError, match="expected 2 matrices"):
        st.SoftTissueModel(tissue, bones).solve([np.eye(4)])
    with pytest.raises(ValueError, match="poisson_ratio"):
        st.Params(poisson_ratio=0.5)
    with pytest.raises(ValueError, match="invalid face"):
        st.SoftTissueModel((tissue[0], tissue[1] + 1), bones)
