"""Loading, repairing, cutting and moving meshes. A mesh is (vertices, faces) in mm."""
from __future__ import annotations

import warnings
from pathlib import Path

import manifold3d
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial.transform import Rotation

from .errors import CaseError
from .solver import Grid, as_mesh, surface_voxels
from .surfaces import close_holes, drop_crumbs, is_closed, outer_shell, shells, signed_volume, volume  # noqa: F401

SUFFIXES = (".stl", ".ply", ".obj", ".off", ".3mf", ".glb", ".gltf")


def load_meshes(path):
    """Read a 3D file. Returns [(name, mesh), ...], several if the file has several parts."""
    path = Path(path)
    try:
        scene = trimesh.load_scene(path)
        parts = [(name, g) for name, g in _placed(scene) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
        out = []
        for name, g in parts:
            g.merge_vertices(merge_tex=True, merge_norm=True)
            out.append((path.stem if len(parts) == 1 else name, as_mesh((g.vertices, g.faces))))
    except Exception as e:
        raise CaseError("unreadable", f"{path.name} contains no readable 3D surface", name=path.name) from e
    if not out:
        raise CaseError("unreadable", f"{path.name} contains no surface", name=path.name)
    return out


def _placed(scene):
    for node in scene.graph.nodes_geometry:
        matrix, geometry = scene.graph[node]
        part = scene.geometry[geometry].copy()
        part.apply_transform(matrix)
        yield node, part


def save_mesh(path, mesh):
    trimesh.Trimesh(*mesh, process=False).export(str(path))


def repair(mesh, voxel_size=1.0):
    """Return a closed mesh. Closed input is returned unchanged.

    Holes of any size get a lid, for example the cut through the neck. If the mesh is damaged in
    other ways it is rebuilt from voxels, which limits detail to about one voxel.
    """
    v, f = as_mesh(mesh)
    if is_closed((v, f)):
        return v, f
    m = trimesh.Trimesh(v, f)
    m.update_faces(m.unique_faces() & m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(m)
    fixed = close_holes(np.asarray(m.vertices), np.asarray(m.faces))
    if is_closed(fixed) and volume(fixed) > 0:
        return fixed
    return _rebuild((v, f), voxel_size)


def rigid_motion(before, after, tolerance=0.05):
    """4x4 matrix if both triangle lists (n, 3, 3) are the same object in two places, else None."""
    if len(before) != len(after):
        return None
    p, q = before.reshape(-1, 3), after.reshape(-1, 3)
    a, b = p.mean(0), q.mean(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # flat objects: any solution is fine
        turn, _ = Rotation.align_vectors(q - b, p - a)
    if np.abs(turn.apply(p - a) + b - q).max() > tolerance:
        return None
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = turn.as_matrix(), b - turn.apply(a)
    return m


def _rebuild(mesh, h):
    size = np.ptp(mesh[0], axis=0) / h
    h *= max(1.0, (np.prod(size + 6) / 6e7) ** (1 / 3))  # keep memory bounded
    grid = Grid.around([mesh], h, margin=3)
    surface = surface_voxels(mesh, grid)
    # close gaps of up to about 6 voxels before filling, but only keep what lies inside
    reach = 3
    grown = ndimage.distance_transform_edt(~surface) <= reach
    solid = ndimage.binary_fill_holes(np.pad(grown, reach + 1))
    solid = ndimage.distance_transform_edt(solid)[(slice(reach + 1, -reach - 1),) * 3] > reach
    solid |= surface
    # the surface runs through the middle of the outermost voxel layer
    field = ndimage.distance_transform_edt(np.pad(solid, 1)) - 1.0
    v, f = field_to_mesh(field)
    return grid.origin + (v - 1) * h, f


def field_to_mesh(field):
    """Closed surface of field > 0 in voxel coordinates; axes of the array are x, y, z."""
    from skimage.measure import marching_cubes

    field = np.pad(np.asarray(field, np.float32), 1, constant_values=-1.0)
    field[field == 0] = -1e-6  # a value of exactly zero would create degenerate triangles
    v, f, _, _ = marching_cubes(field, 0.0)
    return v - 1.0, f[:, ::-1].astype(np.int64)


def split_shells(mesh):
    """Unconnected parts of a mesh as separate closed meshes, largest first."""
    out = [_from_manifold(p) for p in _manifold(mesh).decompose()]
    return sorted((m for m in out if volume(m) > 100), key=volume, reverse=True)


def cut(mesh, point, normal):
    """Cut with a plane. Returns closed pieces, largest first."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    below_above = _divide(mesh, lambda solid: solid.split_by_plane(normal, float(np.dot(normal, point))))
    return sorted((p for side in below_above for p in side), key=volume, reverse=True)


def cut_out(mesh, region):
    """Separate what lies inside a closed surface. Returns (pieces that stay, pieces inside)."""
    tool = _manifold(region)
    inside, rest = _divide(mesh, lambda solid: solid.split(tool))
    return rest, inside


def _divide(mesh, split, smallest=300.0):
    """Pieces on both sides of a cut. Crumbs (mm³) and islands that are not hit go with their side."""
    pieces, extras = ([], []), ([], [])
    for solid in _manifold(mesh).decompose():
        sides = [[p for p in side.decompose() if p.volume() > 0] for side in split(solid)]
        divided = all(sum(p.volume() for p in side) > 1 for side in sides)
        for side, big, small in zip(sides, pieces, extras, strict=True):
            for p in side:
                (big if divided and p.volume() >= smallest else small).append(p)
    out = []
    for big, small in zip(pieces, extras, strict=True):
        if not big and sum(p.volume() for p in small) < 1:
            raise CaseError("missed", "the cut does not divide the bone")
        big.sort(key=lambda p: -p.volume())
        first = manifold3d.Manifold.batch_boolean([*big[:1], *small], manifold3d.OpType.Add)
        out.append([_from_manifold(p) for p in (first, *big[1:])])
    return out


def view_cone(outline, eye, right, down, forward, near, far):
    """Everything seen inside an outline drawn on the picture, between two distances from the eye.

    ``outline`` holds (x, y) slopes: how far a line of sight goes right and down per mm forward.
    """
    loop = np.asarray(outline, float) * near
    # only counterclockwise parts count as filled: add both directions, a line drawn by hand may cross itself
    drawn = manifold3d.CrossSection([loop]) + manifold3d.CrossSection([loop[::-1]])
    if drawn.area() < 1 or far <= near:
        raise CaseError("missed", "the outline is empty")
    shape = drawn.extrude(far - near, scale_top=(far / near,) * 2)
    axes = np.column_stack([right, down, forward])
    return _from_manifold(shape.transform(np.column_stack([axes, np.asarray(eye) + axes[:, 2] * near])))


def _from_manifold(solid):
    m = solid.to_mesh()
    return np.asarray(m.vert_properties[:, :3], float), np.asarray(m.tri_verts, np.int64)


def _manifold(mesh):
    for candidate in (lambda: mesh, lambda: repair(mesh), lambda: _rebuild(mesh, 0.7)):
        v, f = candidate()
        for faces in (f, f[:, ::-1]):
            m = manifold3d.Manifold(manifold3d.Mesh(v.astype(np.float32), faces.astype(np.uint32)))
            if m.status() == manifold3d.Error.NoError and m.volume() > 0:
                return m
    raise CaseError("damaged", "this bone cannot be cut, its surface is damaged")


def movement(vertices, forward=0.0, up=0.0, left=0.0, front_up=0.0, front_left=0.0, left_up=0.0):
    """4x4 matrix: turn around the middle of the bone (degrees), then shift (mm)."""
    centre = (vertices.min(0) + vertices.max(0)) / 2
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", [-front_up, -left_up, front_left], degrees=True).as_matrix()
    m[:3, 3] = centre - m[:3, :3] @ centre + [left, -forward, up]
    return m
