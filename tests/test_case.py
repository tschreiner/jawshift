"""Real-world files: holes, units, axes, planned positions, teeth, segmentations, archives."""
import zipfile
from importlib.util import find_spec

import nibabel
import nrrd
import numpy as np
import pytest
import trimesh

import jawshift
from jawshift import meshes, names
from jawshift.errors import CaseError


def ball(radius, centre=(0, 0, 0), scale=(1, 1, 1), detail=3):
    m = trimesh.creation.icosphere(subdivisions=detail, radius=radius)
    return m.vertices * scale + centre, m.faces.astype(np.int64)


SKIN = ball(60, scale=(1, 1.2, 1.3))
UPPER = ball(18, (0, -30, 15), (1.5, 1, 0.7))
LOWER = ball(18, (0, -30, -25), (1.5, 1, 0.6))
TEETH = ball(5, (0, -47, -20), (2, 1, 1))
SPINE = ball(12, (0, 40, -20), (1, 1, 2))
SHIFT = meshes.movement(LOWER[0], forward=6, front_up=4)


def moved(mesh, m):
    return mesh[0] @ m[:3, :3].T + m[:3, 3], mesh[1]


@pytest.fixture
def folder(tmp_path):
    def make(name="Fälle", **parts):
        target = tmp_path / name
        target.mkdir(exist_ok=True)
        for file, mesh in parts.items():
            meshes.save_mesh(target / f"{file}.stl", mesh)
        return target
    return make


def codes(case):
    return [n.code for n in case.notes]


def test_whole_way_from_folder_to_saved_face(folder, tmp_path):
    case = jawshift.load(folder(Haut=SKIN, Oberkiefer=UPPER, Unterkiefer=LOWER, HWS=SPINE))
    assert case.skin.name == "Haut" and len(case.bones) == 3 and not case.notes
    case.move("Unterkiefer", forward=5)
    result = case.calculate()
    v = result.before
    chin = (np.abs(v[:, 0]) < 15) & (v[:, 1] < -40) & (abs(v[:, 2] + 25) < 15)
    back = v[:, 1] > 50
    assert -5 < result.displacement[chin, 1].mean() < -2
    assert np.abs(result.displacement[back]).max() < 1.5
    for method in ("fem", "tetra") if find_spec("numba") else ("fem",):
        other = case.calculate(method=method)
        assert np.abs(other.displacement - result.displacement)[chin, 1].mean() < 1
    with pytest.raises(ValueError, match="unknown method"):
        case.calculate(method="magic")
    result.save(tmp_path / "nachher.stl")
    assert len(meshes.load_meshes(tmp_path / "nachher.stl")[0][1][1]) == len(SKIN[1])


def test_planned_positions_are_taken_from_the_files(folder):
    case = jawshift.load(folder(skin=SKIN, skull=UPPER, mandible=LOWER, spine=SPINE,
                                  **{"mandible planned": moved(LOWER, SHIFT), "skull planned": UPPER}))
    assert len(case.parts) == 4 and codes(case) == ["planned"]
    np.testing.assert_allclose(case.movement(case["mandible"]), SHIFT, atol=1e-4)
    np.testing.assert_allclose(case.movement(case["skull"]), np.eye(4), atol=1e-4)


def test_planned_positions_in_a_folder_of_their_own(folder, tmp_path):
    (tmp_path / "fall").mkdir()
    folder("fall/vorher", Haut=SKIN, Kiefer=LOWER)
    folder("fall/geplant", Kiefer=moved(LOWER, SHIFT))
    case = jawshift.load(tmp_path / "fall")
    assert [p.name for p in case.parts] == ["Haut", "Kiefer"]
    np.testing.assert_allclose(case["Kiefer"].planned, SHIFT, atol=1e-4)


def test_same_shape_without_a_telling_name_is_reported(folder):
    case = jawshift.load(folder(skin=SKIN, jaw=LOWER, jaw_b=moved(LOWER, SHIFT)))
    assert codes(case) == ["same_shape"] and "jaw, jaw_b" in case.notes[0]
    np.testing.assert_allclose(case["jaw"].planned, SHIFT, atol=1e-4)


def test_plan_that_fits_no_part_is_left_out_and_reported(folder):
    case = jawshift.load(folder(skin=SKIN, mandible=LOWER, spine=SPINE, **{"mandible planned": ball(18, detail=2)}))
    assert "mandible planned" not in [p.name for p in case.parts] and "unmatched" in codes(case)


def test_teeth_go_with_the_nearest_jaw_also_after_cutting(folder):
    case = jawshift.load(folder(skin=SKIN, maxilla=UPPER, mandible=LOWER, spine=SPINE, lower_teeth=TEETH))
    assert case["lower_teeth"].follows is case["mandible"]
    case.move("mandible", forward=5)
    np.testing.assert_allclose(case.movement(case["lower_teeth"]), case.movement(case["mandible"]))
    front = min(case.cut("mandible", (0, -30, -25), (0, 1, 0)), key=lambda p: p.mesh[0][:, 1].min())
    assert case["lower_teeth"].follows is front
    case.join(front.id)
    assert case["lower_teeth"].follows is case["mandible"]


def test_holes_are_closed_without_losing_shape(folder):
    keep = SKIN[0][SKIN[1]].mean(1)[:, 2] > -55  # neck cut open
    bone = LOWER[0], np.delete(LOWER[1], [3, 4, 5, 200], axis=0)
    case = jawshift.load(folder(skin=(SKIN[0], SKIN[1][keep]), mandible=bone, spine=SPINE))
    assert codes(case) == ["repaired"]
    assert all(meshes.is_closed(p.mesh) for p in case.parts)
    assert meshes.volume(case.skin.mesh) == pytest.approx(0.94 * meshes.volume(SKIN), rel=0.01)  # cut part
    assert meshes.volume(case["mandible"].mesh) == pytest.approx(meshes.volume(LOWER), rel=0.01)


def test_badly_damaged_surface_is_rebuilt():
    v, f = ball(20)
    broken = v, np.vstack([f[: len(f) // 2], f[len(f) // 2:][:, ::-1], f[:9], f[:5][:, [0, 0, 1]]])
    fixed = meshes.repair(broken)
    assert meshes.is_closed(fixed) and meshes.volume(fixed) == pytest.approx(meshes.volume((v, f)), rel=0.1)


def test_bone_shaped_hollows_and_crumbs_are_removed(folder):
    """Soft tissue segmented without bone has hollows, the handbook warns about them."""
    crumb = ball(1, (0, 0, 40))
    skin = (np.vstack([SKIN[0], LOWER[0], crumb[0] * 3]),
            np.vstack([SKIN[1], LOWER[1][:, ::-1] + len(SKIN[0]), crumb[1] + len(SKIN[0]) + len(LOWER[0])]))
    bone = np.vstack([LOWER[0], crumb[0]]), np.vstack([LOWER[1], crumb[1] + len(LOWER[0])])
    case = jawshift.load(folder(skin=skin, mandible=bone, spine=SPINE))
    assert codes(case) == ["cleaned"]
    assert len(case.skin.mesh[1]) == len(SKIN[1]) and len(case["mandible"].mesh[1]) == len(LOWER[1])


@pytest.mark.parametrize("factor, code", [(0.001, "metres"), (0.1, "centimetres")])
def test_units_are_corrected(folder, factor, code):
    case = jawshift.load(folder(skin=(SKIN[0] * factor, SKIN[1]), skull=(UPPER[0] * factor, UPPER[1])))
    assert set(codes(case)) == {code}
    assert np.ptp(case.skin.mesh[0], axis=0).max() == pytest.approx(156, abs=1)
    np.testing.assert_allclose(case["skull"].mesh[0].mean(0), UPPER[0].mean(0), atol=0.1)


def test_different_axes_are_aligned(folder):
    away = np.array([0, 100, 0])
    case = jawshift.load(folder(skin=(SKIN[0] + away, SKIN[1]), skull=((UPPER[0] + away) * [-1, -1, 1], UPPER[1])))
    assert codes(case) == ["mirrored"]
    np.testing.assert_allclose(case["skull"].mesh[0].mean(0), UPPER[0].mean(0) + away, atol=0.1)


def test_unnamed_parts_the_largest_is_the_skin(folder):
    case = jawshift.load(folder(a1=UPPER, a2=SKIN, a3=LOWER))
    assert case.skin.name == "a2"


def test_wrong_patient_is_refused(folder):
    case = jawshift.load(folder(skin=SKIN, skull=(UPPER[0] + [0, 0, 300], UPPER[1])))
    with pytest.raises(CaseError) as e:
        case.calculate()
    assert e.value.code == "apart"


# segmentations -------------------------------------------------------------------------------
def labelmap(path, spacing=(1.5, 1.5, 2.0), named=False, dtype=np.uint8, flip=(1, 1, 1), ras=False):
    """Skin and two bones as voxels; positions are left/back/up unless the file says otherwise."""
    axes = [np.arange(-90, 90, s)[::t] for s, t in zip(spacing, flip)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    labels = np.zeros(grid.shape[:3], dtype)
    for value, (centre, radii) in enumerate((((0, 0, 0), (60, 72, 78)), ((0, -30, 15), (27, 18, 12.6)),
                                             ((0, -30, -25), (27, 18, 12.6))), 1):
        labels[(((grid - centre) / radii) ** 2).sum(-1) < 1] = value
    affine = np.diag([*np.multiply(spacing, flip), 1.0])
    affine[:3, 3] = grid[0, 0, 0]
    to_file = np.diag([-1, -1, 1, 1]) @ affine if ras else affine
    path.parent.mkdir(exist_ok=True)
    if path.suffix == ".nrrd":
        header = {"space": "RAS" if ras else "left-posterior-superior", "space directions": to_file[:3, :3].T,
                  "space origin": to_file[:3, 3]}
        for n, name in enumerate(["Haut", "Oberkiefer", "Unterkiefer"] if named else []):
            header |= {f"Segment{n}_Name": name, f"Segment{n}_LabelValue": str(n + 1), f"Segment{n}_Layer": "0"}
        nrrd.write(str(path), labels, header)
    else:
        nibabel.save(nibabel.Nifti1Image(labels, np.diag([-1, -1, 1, 1]) @ affine), path)
    return path


@pytest.mark.parametrize("file, options", [
    ("Fälle/fall.seg.nrrd", dict(named=True)), ("Fälle/fall.nii.gz", dict(dtype=np.float32)),
    ("a/fall.nii", dict(flip=(-1, 1, 1))), ("a/fall.nrrd", dict(flip=(-1, -1, 1), spacing=(0.5, 0.5, 1.0))),
    ("a/ras.nrrd", dict(ras=True))])
def test_segmentations_become_closed_parts_in_the_right_place(tmp_path, file, options):
    case = jawshift.load(labelmap(tmp_path / file, **options))
    assert len(case.parts) == 3 and not {"repaired", "mirrored"} & set(codes(case))
    skin_volume = 4 / 3 * np.pi * 60 * 72 * 78
    assert meshes.volume(case.skin.mesh) == pytest.approx(skin_volume, rel=0.02)  # without the bone hollows
    lower = min(case.bones, key=lambda p: p.mesh[0][:, 2].mean())
    np.testing.assert_allclose(sum(lower.bounds) / 2, [0, -30, -25], atol=0.6)
    assert meshes.volume(lower.mesh) == pytest.approx(4 / 3 * np.pi * 27 * 18 * 12.6, rel=0.05)
    assert all(meshes.signed_volume(p.mesh) > 0 for p in case.parts)
    if options.get("named"):
        assert [p.name for p in case.parts] == ["Haut", "Oberkiefer", "Unterkiefer"]


def test_overlapping_slicer_segments(tmp_path):
    a = np.zeros((2, 40, 40, 40), np.uint8)
    a[0, 5:35, 5:35, 5:35], a[1, 10:20, 10:30, 10:30] = 1, 1
    header = {"space": "left-posterior-superior", "space origin": np.zeros(3), "kinds": ["list"] + ["domain"] * 3,
              "space directions": np.vstack([np.full(3, np.nan), np.eye(3) * 2])}
    for n, name in enumerate(["skin", "bone"]):
        header |= {f"Segment{n}_Name": name, f"Segment{n}_LabelValue": "1", f"Segment{n}_Layer": str(n)}
    nrrd.write(str(tmp_path / "x.seg.nrrd"), a, header)
    case = jawshift.load(tmp_path / "x.seg.nrrd")
    assert case.skin.name == "skin" and [b.name for b in case.bones] == ["bone"]
    np.testing.assert_allclose(sum(case["bone"].bounds) / 2, [29, 39, 39], atol=0.1)


def test_saved_folder_opens_again_and_voxels_keep_names(folder, tmp_path):
    case = jawshift.load(folder(Haut=SKIN, Unterkiefer=LOWER, Halswirbelsäule=SPINE))
    out = case.save(tmp_path / "Export ä")
    assert sorted(p.name for p in jawshift.load(out).parts) == ["Halswirbelsäule", "Haut", "Unterkiefer"]
    voxels = jawshift.load(out / "voxels.seg.nrrd")
    assert {p.name for p in voxels.parts} == {"soft tissue", "Unterkiefer", "Halswirbelsäule"}
    assert nrrd.read(str(out / "voxels.seg.nrrd"))[0].max() == 3  # readable for other programs
    assert meshes.volume(voxels["Unterkiefer"].mesh) == pytest.approx(meshes.volume(LOWER), rel=0.3)  # every touched voxel counts


# archives and wrong files ----------------------------------------------------------------------
def test_nested_zip(folder, tmp_path):
    source = folder(skin=SKIN, skull=UPPER)
    with zipfile.ZipFile(tmp_path / "innen.zip", "w") as z:
        for f in source.iterdir():
            z.write(f, f"Teile/{f.name}")
    with zipfile.ZipFile(tmp_path / "aussen.zip", "w") as z:
        z.write(tmp_path / "innen.zip", "innen.zip")
    before = sorted(tmp_path.rglob("*"))
    assert len(jawshift.load(tmp_path / "aussen.zip").parts) == 2
    assert sorted(tmp_path.rglob("*")) == before  # nothing is unpacked next to the user's files


def test_raw_scans_are_refused_with_the_right_reason(tmp_path):
    (tmp_path / "ct").mkdir()
    (tmp_path / "ct" / "IM0001").write_bytes(bytes(128) + b"DICM" + bytes(50))
    noise = np.random.default_rng(1).normal(0, 300, (30, 30, 30)).astype(np.int16)
    nibabel.save(nibabel.Nifti1Image(noise, np.eye(4)), tmp_path / "ct.nii.gz")
    for source in ("ct", "ct.nii.gz"):
        with pytest.raises(CaseError) as e:
            jawshift.load(tmp_path / source)
        assert e.value.code == "raw_scan"


@pytest.mark.parametrize("file, content, code", [
    ("a.txt", b"x", "unknown"), ("a.stl", b"solid\nkaputt", "unreadable"), ("a.zip", b"PK kaputt", "bad_zip"),
    ("a.xyz", b"x", "unknown"), ("a.nrrd", b"x", "unreadable")])
def test_other_files(tmp_path, file, content, code):
    (tmp_path / file).write_bytes(content)
    with pytest.raises(CaseError) as e:
        jawshift.load(tmp_path / file)
    assert e.value.code == code


@pytest.mark.parametrize("name, kind", [
    ("Segment_Upper Teeth", "teeth"), ("Mandibular canal", "canal"), ("softTissue", "skin"), ("Unterkiefer_1", "mandible"),
    ("Maxilla & Upper Skull", "bone"), ("C2", "spine"), ("Zähne oben", "teeth"), ("interface plate", "bone"),
    ("Pele", "skin"), ("tecido mole", "skin"), ("Mandíbula", "mandible"), ("Dentes inferiores", "teeth"),
    ("Nervo alveolar", "canal"), ("Coluna cervical", "spine"), ("Queixo", "mandible"), ("Maxila", "bone")])
def test_kind_from_name(name, kind):
    assert names.kind(name) == kind


@pytest.mark.parametrize("name, planned", [
    ("Mandible planned", True), ("Unterkiefer geplant", True), ("Mandíbula planejada", True), ("maxila pós-op", True),
    ("post-op", True), ("postop/jaw", True), ("maxilla", False), ("planum", False), ("before", False)])
def test_planned_from_name(name, planned):
    assert names.is_planned(name) is planned


def test_cut_out_piece_and_rest_make_up_the_whole_bone(folder):
    case = jawshift.load(folder(skin=SKIN, mandible=LOWER, spine=SPINE))
    whole = meshes.volume(case["mandible"].mesh)
    box = trimesh.creation.box(bounds=[(-10, -60, -40), (10, -35, -10)])
    rest, inside = case.cut_out("mandible", box)
    assert [len(rest), len(inside)] == [1, 1]
    lo, hi = inside[0].bounds
    assert (lo > (-10.01, -60, -40.01)).all() and (hi < (10.01, -34.99, -9.99)).all()
    assert sum(meshes.volume(p.mesh) for p in rest + inside) == pytest.approx(whole, rel=1e-3)
    assert all(meshes.is_closed(p.mesh) for p in rest + inside)
    case.move(inside[0].id, forward=5)
    assert np.abs(case.calculate().displacement).max() > 1


def test_small_splinters_stay_with_their_side():
    """A comb: cutting off the tips gives many small pieces that belong together."""
    boxes = [trimesh.creation.box(bounds=[(-30, 0, 0), (30, 10, 10)])]
    boxes += [trimesh.creation.box(bounds=[(x, 2, 9), (x + 3, 8, 22)]) for x in (-25, -10, 5, 20)]
    union = trimesh.boolean.union(boxes, engine="manifold")
    comb = union.vertices.view(np.ndarray), union.faces.view(np.ndarray)
    pieces = meshes.cut(comb, (0, 0, 18), (0, 0, 1))
    assert len(pieces) == 2


@pytest.mark.parametrize("region", [((40, 40, 40), (50, 50, 50)), ((-90, -90, -90), (90, 90, 90))])
def test_cut_that_divides_nothing_is_refused(folder, region):
    case = jawshift.load(folder(skin=SKIN, mandible=LOWER, spine=SPINE))
    with pytest.raises(CaseError) as e:
        case.cut_out("mandible", trimesh.creation.box(bounds=region))
    assert e.value.code == "missed" and len(case.parts) == 3


def test_outline_may_cross_itself():
    eight = [(-1, -1), (1, 1), (1, -1), (-1, 1)]
    cone = meshes.view_cone(eight, (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 10, 20)
    assert meshes.volume(cone) == pytest.approx(2 * (20**3 - 10**3) / 3, rel=1e-3)
    with pytest.raises(CaseError):
        meshes.view_cone([(0, 0), (1, 1), (0, 0)], (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 10, 20)
