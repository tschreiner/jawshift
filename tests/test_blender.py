"""Runs only where ``bpy`` exists: in Blender (tools/test_in_blender.py) or with ``pip install bpy``."""
import math
import threading

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")
from mathutils import Euler, Matrix, Vector  # noqa: E402

from jawshift import blender as jb  # noqa: E402
from jawshift.blender import CaseError, Simulation  # noqa: E402

FORWARD = Vector((0, -5, 0))


def ball(name, radius, at=(0, 0, 0), scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=radius, location=at)
    obj = bpy.context.object
    obj.name = name
    obj.data.transform(Matrix.Diagonal((*scale, 1)))
    return obj


@pytest.fixture
def head():
    """A ball of skin with an upper and a lower jaw, in millimetres."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    jb._models.clear()
    return ball("Skin", 60), ball("Upper", 20, (0, -25, 14), (1, 1, 0.55)), ball("Lower", 20, (0, -25, -14), (1, 1, 0.55))


def moved(obj):
    """World movement of every skin vertex as Blender displays it."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    shown = np.array([obj.matrix_world @ v.co for v in obj.evaluated_get(depsgraph).data.vertices])
    return shown - np.array([obj.matrix_world @ v.co for v in obj.data.vertices])


def nearest(obj, point):
    return int(np.argmin([(obj.matrix_world @ v.co - Vector(point)).length for v in obj.data.vertices]))


def test_moving_a_bone_moves_the_skin_in_front_of_it(head):
    skin, upper, lower = head
    sim = Simulation(skin, [upper, lower])
    lower.location += FORWARD
    prediction = sim.update()
    change = moved(skin)
    chin, lip = change[nearest(skin, (0, -58, -14))], change[nearest(skin, (0, -58, 14))]
    assert -5 < chin[1] < -3 and abs(lip[1]) < abs(chin[1]) / 2
    assert np.allclose(change, prediction.offsets(), atol=1e-3)
    assert "Lower: moved 5.0 mm" in repr(sim) and "Upper: moved" not in repr(sim)


def test_all_bones_together_carry_the_skin_along(head):
    skin, *bones = head
    sim = Simulation(skin, bones)
    for bone in bones:
        bone.location += FORWARD
    front = nearest(skin, (0, -60, 0))
    assert sim.predict().offsets()[front] == pytest.approx([0, -5, 0], abs=1.5)
    key = sim.update()
    assert key.skin.data.shape_keys.key_blocks["Predicted face"].value == 1


def test_a_second_update_replaces_the_first_and_keeps_the_slider(head):
    skin, upper, lower = head
    sim = Simulation(skin, [upper, lower])
    lower.location += FORWARD
    sim.update()
    key = skin.data.shape_keys.key_blocks["Predicted face"]
    key.value = 0.5
    sim.reset()
    sim.update()
    assert len(skin.data.shape_keys.key_blocks) == 2 and key.value == 0.5
    key.value = 1
    assert np.abs(moved(skin)).max() < 1e-4


@pytest.mark.parametrize("change", ["apply", "origin", "parent", "delta"])
def test_movement_survives_what_people_do_in_blender(head, change):
    skin, upper, lower = head
    sim = Simulation(skin, [upper, lower])
    turn = Matrix.Translation((1, -5, 2)) @ Euler((math.radians(4), 0, math.radians(-3))).to_matrix().to_4x4()
    if change == "parent":
        lower.parent = upper
        lower.matrix_parent_inverse = upper.matrix_world.inverted()
        upper.matrix_world = turn @ upper.matrix_world
    elif change == "delta":
        lower.delta_location = (0, -5, 0)
        turn = Matrix.Translation((0, -5, 0))
    else:
        lower.matrix_world = turn @ lower.matrix_world
        bpy.ops.object.select_all(action="DESELECT")
        lower.select_set(True)
        bpy.context.view_layer.objects.active = lower
        if change == "apply":
            bpy.ops.object.transform_apply()
        else:
            bpy.context.scene.cursor.location = (30, 0, 0)
            bpy.ops.object.origin_set(type="ORIGIN_CURSOR")
    bpy.context.view_layer.update()
    assert np.allclose(sim.movement(lower), turn, atol=2e-3)
    assert isinstance(sim.movement(lower), Matrix) and isinstance(sim.shift(lower), Vector)
    before = Simulation(skin, [upper, lower])  # a new session finds the stored position
    before.reset()
    assert before.shift(lower).length < 1e-3


@pytest.mark.parametrize("size, unit", [(0.001, 1000), (0.1, 10), (1, 1)])
def test_scene_may_use_metres_centimetres_or_millimetres(head, size, unit):
    for obj in head:
        obj.data.transform(Matrix.Scale(size, 4))
        obj.location *= size
    bpy.context.view_layer.update()
    skin, upper, lower = head
    sim = Simulation(skin, [upper, lower])
    lower.location += FORWARD * size
    prediction = sim.update()
    assert sim.mm_per_unit == unit and sim.shift(lower).length == pytest.approx(5, abs=1e-3)
    point = Vector((0, -58, -14)) * size
    assert 1.5 < prediction.offset(point).length / size < 5
    assert np.linalg.norm(moved(skin), axis=1).max() / size == pytest.approx(
        np.linalg.norm(prediction.offsets(), axis=1).max(), rel=1e-3)


def test_skin_object_may_be_rotated_and_scaled(head):
    skin, upper, lower = head
    lower_only = Simulation(skin, [upper, lower])
    straight = lower_only.predict({lower: Matrix.Translation(FORWARD)}).offsets()
    twist = Matrix.Rotation(0.7, 4, "X") @ Matrix.Diagonal((2, 0.5, 1.5, 1))
    skin.data.transform(twist.inverted())
    skin.matrix_world = twist
    bpy.context.view_layer.update()
    lower.location += FORWARD
    lower_only.update()
    assert np.allclose(moved(skin), straight, atol=0.1)


def test_plans_can_be_compared_without_moving_objects(head):
    skin, upper, lower = head
    sim = Simulation(skin, [upper, lower])
    small, large = (sim.predict({lower: Matrix.Translation(FORWARD * f)}) for f in (0.5, 1))
    assert np.allclose(large.offsets(), 2 * small.offsets(), atol=0.05)
    assert lower.location.y == -25 and skin.data.shape_keys is None
    assert small.solution.model is large.solution.model  # built only once
    small.apply(name="Plan A")
    large.apply(name="Plan B")
    assert [k.name for k in skin.data.shape_keys.key_blocks] == ["Basis", "Plan A", "Plan B"]


def test_task_runs_in_a_thread(head):
    skin, upper, lower = head
    sim = Simulation(skin, [upper, lower])
    lower.location += FORWARD
    task, out = sim.task(), []
    thread = threading.Thread(target=lambda: out.append(task.run()))
    thread.start()
    thread.join()
    assert out[0].apply().name == "Predicted face"


def test_cut_makes_a_new_bone_in_place(head):
    skin, upper, lower = head
    sim = Simulation(skin, [upper, lower])
    lower.location += FORWARD  # cutting after moving must not lose the movement
    bpy.ops.mesh.primitive_cube_add(size=40, location=(0, -50, -14))
    chin = sim.cut(lower, bpy.context.object, name="Chin")
    assert [b.name for b in sim.bones] == ["Upper", "Lower", "Chin"]
    assert all(np.allclose(sim.shift(b), FORWARD, atol=1e-2) for b in (lower, chin))
    assert chin.location.y == pytest.approx(-40, abs=1)  # origin in the middle of the piece
    chin.location.y -= 3
    bpy.context.view_layer.update()
    assert sim.shift(chin).y == pytest.approx(-8, abs=1e-2)
    assert sim.update().offset((0, -58, -14)).length > 1
    bpy.ops.mesh.primitive_cube_add(size=5, location=(200, 0, 0))
    with pytest.raises(CaseError) as e:
        sim.cut(lower, bpy.context.object)
    assert e.value.code == "missed" and len(sim.bones) == 3 and not lower.modifiers


def test_other_objects_can_follow(head):
    skin, upper, lower = head
    sim = Simulation(skin, [upper, lower])
    scan = ball("Face scan", 60.5)
    lower.location += FORWARD
    prediction = sim.predict()
    prediction.apply(scan)
    assert scan.data.shape_keys and skin.data.shape_keys is None
    assert np.allclose(moved(scan), prediction.offsets(scan), atol=1e-3)


def test_colors(head):
    skin, upper, lower = head
    sim = Simulation(skin, [upper, lower])
    lower.location += FORWARD
    prediction = sim.predict()
    for _ in range(2):  # a second time replaces the first
        attribute = prediction.color(maximum=5)
    assert attribute.name == "Movement" and skin.data.color_attributes.active_color == attribute
    stored = [v.value for v in skin.data.attributes["Movement mm"].data]
    assert np.allclose(stored, np.linalg.norm(prediction.offsets(), axis=1), atol=1e-4)
    back, front = (attribute.data[nearest(skin, p)].color for p in ((0, 60, 0), (0, -58, -14)))
    assert back[1] > front[1]


def test_modifiers_and_open_necks_are_fine(head):
    skin, upper, lower = head
    import bmesh
    mesh = bmesh.new()
    mesh.from_mesh(skin.data)
    bmesh.ops.delete(mesh, geom=[f for f in mesh.faces if f.calc_center_median().z < -45], context="FACES")
    mesh.to_mesh(skin.data)
    lower.modifiers.new("Smooth", "SMOOTH").iterations = 2
    sim = Simulation(skin, [upper, lower])
    lower.location += FORWARD
    assert np.linalg.norm(sim.predict().offsets(), axis=1).max() > 2


def test_finite_elements_with_a_gap(head):
    skin, *bones = head
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -45, 0), scale=(100, 50, 5))
    slit = bpy.context.object
    move = {bones[1]: Matrix.Translation(FORWARD)}
    fast, joined, parted = (Simulation(skin, bones, **options).predict(move).offsets()[:, 1] for options in (
        {}, {"method": "fem"}, {"method": "fem", "gaps": [slit]}))
    chin, lip = nearest(skin, (0, -58, -14)), nearest(skin, (0, -58, 12))
    assert -5 < joined[chin] < -3 and abs(joined[chin] - fast[chin]) < 1
    assert abs(parted[lip]) < 0.8 * abs(joined[lip])
    with pytest.raises(ValueError, match="gaps and loose need"):
        Simulation(skin, bones, gaps=[slit])
    with pytest.raises(ValueError, match="unknown method"):
        Simulation(skin, bones, method="magic")


def test_tetrahedra(head):
    pytest.importorskip("numba")
    skin, *bones = head
    move = {bones[1]: Matrix.Translation(FORWARD)}
    cubes, tetra = (Simulation(skin, bones, method=m).predict(move).offsets()[:, 1] for m in ("fem", "tetra"))
    chin = nearest(skin, (0, -58, -14))
    assert -5 < tetra[chin] < -3 and abs(tetra[chin] - cubes[chin]) < 1


def problem(code, call):
    with pytest.raises(CaseError) as e:
        call()
    assert e.value.code == code


def test_mistakes_are_explained(head):
    skin, upper, lower = head
    problem("need_bone", lambda: Simulation(skin, []))
    problem("need_skin", lambda: Simulation(bpy.data.objects.new("Empty", None), [upper]))
    sim = Simulation(skin, bpy.context.scene.collection)  # a collection works as well, the skin is left out
    assert sim.bones == [upper, lower]
    lower.scale = (1.1, 1.1, 1.1)
    bpy.context.view_layer.update()
    problem("edited", sim.predict)
    lower.scale = (1, 1, 1)
    lower.modifiers.new("More", "SUBSURF").levels = 1
    bpy.context.view_layer.update()
    problem("edited", sim.predict)
    lower.modifiers.clear()
    sim.bones.append(ball("Added", 5))
    problem("new", sim.predict)
    sim.bones.pop()
    for bone in (upper, lower):
        bone.location.x += 300
    bpy.context.view_layer.update()
    sim.remember()
    problem("apart", sim.predict)
    skin.data.transform(Matrix.Scale(20, 4))
    bpy.context.view_layer.update()
    problem("units", lambda: Simulation(skin, [upper]))
