import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator, gmres
from test_solver import box, join, move

from jawshift import FemModel, FemParams, SoftTissueModel, fem
from jawshift import solver as st

EXACT = FemParams(voxel_size=4.0, tolerance=1e-9)
SMALL = FemParams(voxel_size=4.0, tolerance=1e-9, large_turns=False)


def turn(degrees, axis=0, t=(0, 0, 0)):
    a, (i, j) = np.radians(degrees), [k for k in range(3) if k != axis]
    r = np.eye(3)
    r[[i, i, j, j], [i, j, i, j]] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
    return move(t, r)


@pytest.fixture(scope="module")
def head():
    tissue = box((-31, -29, -41), (31, 29, 41))
    return tissue, [box((-13, -11, 9), (13, 11, 29)), box((-13, -11, -29), (13, 11, -9))]


def test_stiffness_of_one_element():
    nu = 0.3
    k, x = fem.element_stiffness(nu), fem.CORNERS.astype(float)
    np.testing.assert_allclose(k, k.T, atol=1e-14)
    assert (np.linalg.eigvalsh(k) > 1e-9).sum() == 24 - 6  # only the rigid movements cost nothing
    stretch = np.array([0.02, 0.0, 0.0])
    lame, shear = nu / (1 + nu) / (1 - 2 * nu), 1 / 2 / (1 + nu)
    energy = 0.5 * (lame + 2 * shear) * 0.02**2
    u = (x * stretch).ravel()
    assert 0.5 * u @ k @ u == pytest.approx(energy)


def test_inside_test_agrees_with_the_one_for_single_points():
    trimesh = pytest.importorskip("trimesh")
    ball = trimesh.creation.icosphere(3, 10.0)
    for faces in (ball.faces, ball.faces[:, ::-1]):
        mesh = np.array(ball.vertices), np.array(faces)
        grid = st.Grid.around([mesh], 2.5, margin=1)
        inside = fem.centers_inside(mesh, grid)
        cells = np.argwhere(np.ones(grid.shape, bool))
        assert inside.ravel().tolist() == [st.contains(mesh, p) for p in grid.centers(cells)]


@pytest.mark.parametrize("degrees", [5, 40])
def test_a_common_turn_moves_everything_like_a_rigid_body(head, degrees):
    tissue, bones = head
    m = turn(degrees, t=(1, -2, 3))
    model = FemModel(tissue, bones, EXACT)
    s = model.solve([m, m])
    x = model.corners.centers(model.cells)
    assert s.converged
    np.testing.assert_allclose(s.u, x @ m[:3, :3].T + m[:3, 3] - x, atol=1e-5)


def test_small_turns_reproduce_an_even_stretch_exactly():
    shell = join(box(-30, 30), box(-20, 20), flip=True)
    model = FemModel(box(-26, 26), [shell], SMALL)
    a = np.eye(3) + np.random.default_rng(3).normal(scale=0.05, size=(3, 3))
    s = model.solve([move((1, -2, 3), a)])
    x = model.corners.centers(model.cells)
    assert (model.cell_label < 0).sum() > 300 and s.converged
    np.testing.assert_allclose(s.u, x @ a.T + [1, -2, 3] - x, atol=1e-6)


def test_solution_matches_another_solver(head):
    model = FemModel(*head, FemParams(voxel_size=7.0, tolerance=1e-9, large_turns=False))
    s = model.solve([move((0, -5, 0)), move()])
    free, elements = np.repeat(model.cell_label < 0, 3), model._elements

    def forces(x):
        full = np.zeros(3 * elements.n)
        full[free] = x.ravel()
        return elements.forces(full.reshape(-1, 3)).ravel()[free]

    bones = np.where(free, 0, s.u.ravel()).reshape(-1, 3)
    operator = LinearOperator((free.sum(),) * 2, matvec=forces)
    other, failed = gmres(operator, -elements.forces(bones).ravel()[free], rtol=1e-10, restart=200)
    assert not failed
    np.testing.assert_allclose(s.u.ravel()[free], other, atol=1e-6)


def test_moved_half_follows_and_other_half_stays(head):
    s = FemModel(*head, EXACT).solve([move((0, -5, 0)), move()])
    upper, lower = s.displacement([[0, -29, 19], [0, -29, -19]])
    assert -5 < upper[1] < -2.5 and -1.2 < lower[1] < 0
    mirrored = s.displacement([[9, -29, 19], [-9, -29, 19]])
    np.testing.assert_allclose(mirrored[0], mirrored[1] * [-1, 1, 1], atol=1e-4)


def test_both_methods_agree_for_a_small_movement(head):
    plan = [move((0, -3, 0)), move()]
    front = np.array([[x, -29, z] for x in (-10, 0, 10) for z in (-25, -15, 0, 15, 25)], float)
    a = FemModel(*head).solve(plan).displacement(front)
    b = SoftTissueModel(*head).solve(plan).displacement(front)
    # up and down they differ more: only finite elements treat the skin as an exactly free surface
    assert np.abs(a - b)[:, 1].max() < 0.6


def test_element_size_changes_little(head):
    plan = [turn(8, t=(0, -4, 0)), move()]
    front = np.array([[x, -29, z] for x in (-10, 0, 10) for z in (-15, 0, 15)], float)
    a, b = (FemModel(*head, FemParams(voxel_size=h)).solve(plan).displacement(front) for h in (2.0, 3.0))
    assert np.abs(a - b).max() < 0.4


def test_no_motion_gives_no_displacement(head):
    s = FemModel(*head).solve([np.eye(4)] * 2)
    assert not s.u.any() and s.converged and s.iterations == 0


def test_warm_start_reaches_the_same_result(head):
    model = FemModel(*head, EXACT)
    first = model.solve([move((0, -5, 0)), move()])
    plan = [move((0, -6, 1)), move((1, 0, 0))]
    np.testing.assert_allclose(model.solve(plan, first).u, model.solve(plan).u, atol=1e-5)


def test_a_gap_lets_the_halves_move_apart(head):
    tissue, bones = head
    slit = box((-40, -40, -3), (40, 5, 3))
    plan = [move((0, -6, 0)), move()]
    below = [[0, -29, -6]]
    joined, parted = (FemModel(tissue, bones, gaps=g).solve(plan).displacement(below)[0, 1] for g in ((), [slit]))
    assert joined < -1.2 and parted > 0.6 * joined


def test_loose_tissue_does_not_stick_to_the_bone(head):
    tissue, bones = head
    front = box((-20, -20, 5), (20, -8, 33))
    model, loose = FemModel(tissue, bones), FemModel(tissue, bones, loose=[front])
    assert (loose.cell_label >= 0).sum() < (model.cell_label >= 0).sum()
    plan = [move((0, 0, 6)), move()]
    a, b = (m.solve(plan).displacement([[0, -29, 19]])[0, 2] for m in (model, loose))
    assert 0 < b < 0.9 * a


def test_bad_input_is_rejected(head):
    tissue, bones = head
    with pytest.raises(ValueError, match="no bone touches"):
        FemModel(tissue, [box(100, 120)])
    with pytest.raises(ValueError, match="expected 2 matrices"):
        FemModel(tissue, bones).solve([np.eye(4)])
    with pytest.raises(ValueError, match="poisson_ratio"):
        FemParams(poisson_ratio=0.5)
    with pytest.raises(ValueError, match="at least one bone"):
        FemModel(tissue, [])
