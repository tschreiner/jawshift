"""Soft-tissue prediction for Blender objects.

    import bpy
    from jawshift.blender import Simulation

    parts = bpy.data.objects
    sim = Simulation(parts["Skin"], [parts["Skull"], parts["Maxilla"], parts["Mandible"]])

    parts["Maxilla"].location.y -= 5     # move bones by hand or by script
    sim.update()                         # the skin now has a shape key "Predicted face"

Takes and returns ``bpy.types.Object``, ``mathutils.Matrix`` and ``mathutils.Vector``. The skin keeps
its mesh, the prediction is a shape key. Nothing here needs a window, everything also works in
``blender --background``.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .errors import CaseError
from .methods import build, settings
from .solver import contains
from .surfaces import close_holes, drop_crumbs, is_closed, outer_shell

__all__ = ["Simulation", "Task", "Prediction", "CaseError"]

REST = "jawshift_rest"  # custom property of a bone: sample points of its original position
SAMPLES = 64
COLORS = np.array([(0.80, 0.80, 0.78), (0.98, 0.86, 0.45), (0.96, 0.55, 0.22), (0.78, 0.15, 0.24), (0.40, 0.03, 0.30)])
_models: dict = {}  # the last few, so that running a script again is fast


class Simulation:
    """The skin, the bones below it and how far each bone was moved.

    skin        mesh object, the face with its skin
    bones       mesh objects or a collection; include the bones that stay where they are
    voxel_size  edge of the calculation cubes in mm; each method has its own default
    mm_per_unit length of one Blender unit in mm; found from the size of the skin if left out
    method      "voxel" is fast, "fem" (finite elements) is slower and exact for large turns,
                "tetra" uses tetrahedra that follow skin and bones, needs jawshift[tetra]
    gaps        only for "fem": closed mesh objects, soft tissue inside is taken out (between the lips)
    loose       only for "fem": closed mesh objects, inside them nothing sticks to the bone (at the teeth)

    Create it while all bones are in their original position. That position is stored in each bone
    object and in the .blend file, so later calls and later sessions still know it.
    """

    def __init__(self, skin: bpy.types.Object, bones: Iterable[bpy.types.Object] | bpy.types.Collection,
                 voxel_size: float | None = None, mm_per_unit: float | None = None, method: str = "voxel",
                 gaps: Iterable[bpy.types.Object] = (), loose: Iterable[bpy.types.Object] = ()):
        if isinstance(bones, bpy.types.Collection):
            bones = bones.all_objects
        self.skin = skin
        self.bones = [b for b in bones if b.type == "MESH" and b != skin]
        self.params = settings(method, voxel_size, band_only=False)
        self.gaps, self.loose = list(gaps), list(loose)
        if method != "fem" and (self.gaps or self.loose):
            raise ValueError('gaps and loose need method="fem"')
        if skin.type != "MESH" or not len(skin.data.polygons):
            raise CaseError("need_skin", f"{skin.name!r} has no surface")
        if not self.bones:
            raise CaseError("need_bone", "at least one bone is needed")
        self.mm_per_unit = mm_per_unit or _guess_unit(skin)
        for bone in self.bones:
            if REST not in bone:
                self.remember(bone)

    def __repr__(self):
        lines = [f"Simulation of {self.skin.name}"]
        for bone in self.bones:
            shift = self.shift(bone)
            lines.append(f"  {bone.name}: moved {shift.length:.1f} mm" if shift.length > 0.05 else f"  {bone.name}")
        return "\n".join(lines)

    # positions ---------------------------------------------------------------------------
    def remember(self, bone: bpy.types.Object | None = None):
        """The present position becomes the original position of one bone or of all bones."""
        for b in [bone] if bone else self.bones:
            b[REST] = _samples(b).ravel().tolist()

    def movement(self, bone: bpy.types.Object) -> Matrix:
        """World matrix that takes the bone from its original to its present position.

        Compares the shape itself, so applying transforms or changing the origin does no harm.
        """
        rest, now = _rest(bone), _samples(bone)
        if len(rest) != len(now):
            raise CaseError("edited", f"the mesh of {bone.name!r} was changed, call remember() again")
        matrix, error = _rigid(rest, now)
        if error * self.mm_per_unit > 0.2:
            raise CaseError("edited", f"{bone.name!r} was scaled or edited, bones can only be moved and rotated")
        return Matrix(matrix)

    def shift(self, bone: bpy.types.Object) -> Vector:
        """How far the middle of the bone moved, in mm along the world axes."""
        rest = Vector(_rest(bone).mean(0))
        return (self.movement(bone) @ rest - rest) * self.mm_per_unit

    def reset(self, bone: bpy.types.Object | None = None):
        """Put one bone or all bones back to the original position."""
        for b in [bone] if bone else self.bones:
            b.matrix_world = self.movement(b).inverted() @ _evaluated(b).matrix_world
            bpy.context.view_layer.update()  # children follow

    # cutting -----------------------------------------------------------------------------
    def cut(self, bone: bpy.types.Object, cutter: bpy.types.Object, name: str | None = None) -> bpy.types.Object:
        """Separate what lies inside ``cutter``, a closed mesh such as a cube.

        ``bone`` keeps the rest. The piece becomes a new object with its origin in the middle and
        belongs to the simulation from then on.
        """
        movement = self.movement(bone)
        inside, rest = (_boolean(bone, cutter, how) for how in ("INTERSECT", "DIFFERENCE"))
        if not len(inside.polygons) or not len(rest.polygons):
            bpy.data.meshes.remove(inside)
            bpy.data.meshes.remove(rest)
            raise CaseError("missed", f"{cutter.name!r} does not divide {bone.name!r}")
        world = _evaluated(bone).matrix_world.copy()
        piece = bpy.data.objects.new(name or f"{bone.name} piece", inside)
        for collection in bone.users_collection:
            collection.objects.link(piece)
        middle = _bounds_center(inside)
        inside.transform(Matrix.Translation(-middle))
        piece.matrix_world = world @ Matrix.Translation(middle)
        piece.color = bone.color
        for modifier in list(bone.modifiers):  # already part of the new mesh
            bone.modifiers.remove(modifier)
        bone.data = rest
        self.bones.insert(self.bones.index(bone) + 1, piece)
        bpy.context.view_layer.update()
        for b in (bone, piece):
            points = _samples(b) @ np.array(movement.inverted())[:3, :3].T + np.array(movement.inverted())[:3, 3]
            b[REST] = points.ravel().tolist()
        return piece

    # calculating -------------------------------------------------------------------------
    def task(self, movements: Mapping[bpy.types.Object, Matrix] | None = None) -> Task:
        """Read everything from Blender. ``task.run()`` then works without bpy, also in a thread.

        movements  world matrices for some bones, to try plans without moving any object
        """
        unit, movements = self.mm_per_unit, dict(movements or {})
        plan = [np.array(movements.get(b) or self.movement(b), float) for b in self.bones]
        digest = hashlib.blake2b(repr((self.params, unit, len(plan))).encode())
        skin = _world_mesh(self.skin, basis=True)
        digest.update(skin[0].tobytes() + skin[1].tobytes())
        bones = []
        for b in self.bones:
            local, faces = _local_mesh(b)
            digest.update(local.tobytes() + faces.tobytes() + np.array(b[REST]).tobytes())
            back = np.array(self.movement(b).inverted() @ _evaluated(b).matrix_world)
            bones.append((_transform(back, local) * unit, faces))
        regions = []
        for objects in (self.gaps, self.loose):
            digest.update(b"regions")
            regions.append([])
            for obj in objects:
                points, faces = _world_mesh(obj)
                digest.update(points.tobytes() + faces.tobytes())
                regions[-1].append((points * unit, faces))
        for m in plan:
            m[:3, 3] *= unit
        return Task(self.skin, (skin[0] * unit, skin[1]), bones, regions, plan, self.params, unit, digest.digest())

    def predict(self, movements: Mapping[bpy.types.Object, Matrix] | None = None) -> Prediction:
        """Calculate, but change nothing in the file. The first call takes some seconds, further ones are faster."""
        return self.task(movements).run()

    def update(self, name: str = "Predicted face") -> Prediction:
        """Calculate for the present bone positions and show the result on the skin."""
        prediction = self.predict()
        prediction.apply(name=name)
        return prediction


class Task:
    """One calculation without any access to Blender data, made by ``Simulation.task``."""

    def __init__(self, skin, mesh, bones, regions, plan, params, unit, digest):
        self._skin, self._mesh, self._bones, self._regions, self._plan = skin, mesh, bones, regions, plan
        self._params, self._unit, self._digest = params, unit, digest

    def run(self) -> Prediction:
        model = _models.pop(self._digest, None) or self._build()
        _models[self._digest] = model
        while len(_models) > 3:
            del _models[next(iter(_models))]
        solution = model.solve(self._plan)
        if not solution.converged:
            raise CaseError("not_converged", "the calculation did not converge, do not use this result")
        return Prediction(self._skin, solution, self._unit)

    def _build(self):
        skin = outer_shell(_closed(self._mesh))
        bones = [drop_crumbs(_closed(b)) for b in self._bones]
        points = np.concatenate([v[:: len(v) // 10 + 1] for v, _ in bones])
        if np.mean([contains(skin, p) for p in points]) < 0.3:
            raise CaseError("apart", "the bones do not lie inside the skin, do they belong together?")
        try:
            return build(skin, bones, self._params, *self._regions)
        except ValueError as e:
            raise CaseError("apart", "skin and bones do not touch, do they belong together?") from e


class Prediction:
    """The calculated movement of the soft tissue. ``solution`` holds the raw result in mm."""

    def __init__(self, skin, solution, mm_per_unit):
        self.skin, self.solution, self.mm_per_unit = skin, solution, mm_per_unit

    def offset(self, point: Vector) -> Vector:
        """Movement of one point near the skin, for example a landmark. World coordinates, Blender units."""
        return Vector(self._world_offsets(np.array([point], float))[0])

    def offsets(self, obj: bpy.types.Object | None = None) -> np.ndarray:
        """Movement of every vertex in mm along the world axes, shape (n, 3)."""
        return self._world_offsets(_world_mesh(obj or self.skin, basis=True)[0]) * self.mm_per_unit

    @property
    def largest(self) -> float:
        """Largest movement of the skin in mm."""
        return float(np.linalg.norm(self.offsets(), axis=1).max())

    def _world_offsets(self, points):
        return self.solution.displacement(points * self.mm_per_unit) / self.mm_per_unit

    def apply(self, obj: bpy.types.Object | None = None, name: str = "Predicted face") -> bpy.types.ShapeKey:
        """Write the result as a shape key: value 0 shows the face before, 1 after the operation.

        obj  another mesh in the same place, for example a coloured face scan; the skin if left out
        """
        obj = obj or self.skin
        matrix = np.array(_evaluated(obj).matrix_world)[:3, :3]
        change = self.offsets(obj) / self.mm_per_unit @ np.linalg.inv(matrix).T
        if obj.data.shape_keys is None:
            obj.shape_key_add(name="Basis", from_mix=False)
        key = obj.data.shape_keys.key_blocks.get(name)
        if key is None:
            key = obj.shape_key_add(name=name, from_mix=False)
            key.value = 1.0
            obj.active_shape_key_index = len(obj.data.shape_keys.key_blocks) - 1  # shows its slider
        key.data.foreach_set("co", (_basis(obj) + change).astype(np.float32).ravel())
        obj.data.update()
        return key

    def color(self, obj: bpy.types.Object | None = None, name: str = "Movement",
              maximum: float | None = None) -> bpy.types.Attribute:
        """Colour the vertices by the length of their movement, light grey (0) to dark red (``maximum`` in mm).

        Visible in Solid view with Color: Attribute. The length in mm is stored as "<name> mm".
        """
        mesh = (obj or self.skin).data
        length = np.linalg.norm(self.offsets(obj), axis=1)
        x = np.clip(length / (maximum or max(length.max(), 1e-6)), 0, 1) * (len(COLORS) - 1)
        rgba = np.ones((len(length), 4), np.float32)
        for c in range(3):
            rgba[:, c] = np.interp(x, np.arange(len(COLORS)), COLORS[:, c])
        for old in (name, f"{name} mm"):
            if old in mesh.attributes:
                mesh.attributes.remove(mesh.attributes[old])
        mesh.attributes.new(f"{name} mm", "FLOAT", "POINT").data.foreach_set("value", length.astype(np.float32))
        colors = mesh.color_attributes.new(name, "BYTE_COLOR", "POINT")
        colors.data.foreach_set("color_srgb", rgba.ravel())
        mesh.color_attributes.active_color = colors
        return colors


# reading Blender data ------------------------------------------------------------------------
def _evaluated(obj):
    """The object with modifiers, constraints and parents taken into account."""
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


def _transform(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _vertices(data):
    out = np.empty(3 * len(data), np.float32)
    data.foreach_get("co", out)
    return out.reshape(-1, 3).astype(float)


def _basis(obj):
    keys = obj.data.shape_keys
    return _vertices(keys.reference_key.data if keys else obj.data.vertices)


def _faces(mesh):
    mesh.calc_loop_triangles()
    out = np.empty(3 * len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("vertices", out)
    return out.reshape(-1, 3).astype(np.int64)


def _local_mesh(obj):
    mesh = _evaluated(obj).data
    return _vertices(mesh.vertices), _faces(mesh)


def _world_mesh(obj, basis=False):
    """(vertices, faces); with ``basis`` the bare mesh without shape keys and modifiers."""
    v, f = (_basis(obj), _faces(obj.data)) if basis else _local_mesh(obj)
    return _transform(np.array(_evaluated(obj).matrix_world), v), f


def _samples(obj):
    """Some vertices spread over the bone, in world coordinates."""
    obj = _evaluated(obj)
    vertices = obj.data.vertices
    if len(vertices) < 4:
        raise CaseError("need_bone", f"{obj.name!r} has no surface")
    chosen = np.linspace(0, len(vertices) - 1, min(SAMPLES, len(vertices))).astype(int)
    points = np.array([vertices[i].co for i in chosen.tolist()], float)
    return _transform(np.array(obj.matrix_world), points)


def _rest(bone):
    if REST not in bone:
        raise CaseError("new", f"the original position of {bone.name!r} is unknown, call remember() for it")
    return np.reshape(bone[REST], (-1, 3))


def _rigid(p, q):
    """Best rotation and shift from points p to q, and the largest remaining distance."""
    a, b = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p - a).T @ (q - b))
    turn = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = turn, b - turn @ a
    return m, np.linalg.norm(_transform(m, p) - q, axis=1).max()


def _guess_unit(skin):
    size = np.ptp(_world_mesh(skin, basis=True)[0], axis=0).max()
    for factor in (1.0, 10.0, 1000.0):  # mm, cm, m
        if 80 <= size * factor <= 600:
            return factor
    raise CaseError("units", f"{skin.name!r} is {size:.3g} units large, give mm_per_unit")


def _bounds_center(mesh):
    v = _vertices(mesh.vertices)
    return Vector((v.min(0) + v.max(0)) / 2)


def _boolean(bone, cutter, operation):
    """New mesh in the coordinates of the bone."""
    modifier = bone.modifiers.new("jawshift cut", "BOOLEAN")
    modifier.object, modifier.operation, modifier.solver = cutter, operation, "EXACT"
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(bone.evaluated_get(depsgraph), depsgraph=depsgraph)
    finally:
        bone.modifiers.remove(modifier)


def _closed(mesh):
    """Merge double vertices and put lids on holes, for example the cut through the neck.

    Small remaining defects do no harm, the calculation only asks which 4 mm cubes a part fills.
    """
    v, f = mesh
    if is_closed((v, f)):
        return v, f
    _, first, index = np.unique(np.round(v, 3), axis=0, return_index=True, return_inverse=True)
    v, f = v[first], index.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return close_holes(v, f)
