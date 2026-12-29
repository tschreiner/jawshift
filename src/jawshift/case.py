"""One patient: skin, bones, their planned movements and the calculated result."""
from __future__ import annotations

import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import labelmaps, meshes, names
from .errors import CaseError, Note
from .methods import build, settings
from .solver import Grid, Solution, as_mesh, contains, label_voxels

VOXELS = "voxels.seg.nrrd"
_ids = count(1)


@dataclass(eq=False)
class Part:
    name: str
    mesh: tuple[np.ndarray, np.ndarray]
    role: str = "bone"  # "skin" or "bone"
    source: str = ""  # path below the opened folder
    cut_from: Part | None = None
    planned: np.ndarray | None = None  # 4x4, new position found in the files
    follows: Part | None = None  # teeth and nerves go with this bone
    raw: np.ndarray | None = None  # triangles as in the file, to recognise the same object elsewhere
    id: str = field(default_factory=lambda: str(next(_ids)))

    @property
    def kind(self):
        """skin, teeth, canal, spine, mandible or bone, as far as the name tells."""
        return names.kind(self.name)

    @property
    def is_planned(self):
        """Whether file, folder or part name say that this is a position after the operation."""
        return names.is_planned(f"{self.source} {self.name}")

    @property
    def bounds(self):
        return self.mesh[0].min(0), self.mesh[0].max(0)

    def scale(self, factor):
        self.mesh = self.mesh[0] * factor, self.mesh[1]
        self.raw = self.raw * factor


@dataclass
class Result:
    before: np.ndarray
    after: np.ndarray
    faces: np.ndarray
    solution: Solution

    @property
    def displacement(self):
        return self.after - self.before

    def save(self, path):
        meshes.save_mesh(path, (self.after, self.faces))


class Case:
    def __init__(self):
        self.parts: list[Part] = []
        self.moves: dict[str, np.ndarray] = {}  # part id -> 4x4, from move()
        self.notes: list[Note] = []
        self._model = None

    # looking up --------------------------------------------------------------------------
    def __repr__(self):
        lines = [f"  {p.role:5} {p.name}" + (" (moves as in the files)" if p.planned is not None else "")
                 + (f" (goes with {p.follows.name})" if p.follows else "") for p in self.parts]
        return "\n".join(["Case", *lines, *(f"  note: {n}" for n in self.notes)])

    def __getitem__(self, key):
        """Part by name or id."""
        for p in self.parts:
            if key in (p.id, p.name):
                return p
        raise CaseError("gone", f"no part called {key!r}, there are: {', '.join(p.name for p in self.parts)}")

    @property
    def skin(self):
        return next((p for p in self.parts if p.role == "skin"), None)

    @property
    def bones(self):
        return [p for p in self.parts if p.role == "bone"]

    # filling -----------------------------------------------------------------------------
    def add(self, *paths):
        """Add segmented parts: 3D files, label maps, folders or ZIP archives of them."""
        found = []
        for path in map(Path, paths):
            if not path.exists():
                raise CaseError("missing", f"{path} not found", name=path.name)
            if path.suffix.lower() == ".zip":
                with tempfile.TemporaryDirectory(prefix="jawshift-") as tmp:
                    _unzip(path, tmp)
                    found += _read(Path(tmp), path.name)
            else:
                found += _read(path, path.name)
        self._tidy([Part(name, mesh, source=source, raw=mesh[0][mesh[1]]) for name, mesh, source in found])
        return self

    def _note(self, code, message, parts=()):
        shown = ", ".join(p.name for p in parts)
        self.notes.append(Note(code, message.format(names=shown), names=shown))

    def _tidy(self, new):
        """Undo typical export mistakes and find out what the parts are."""
        for p in new:
            if np.ptp(p.mesh[0], axis=0).max() < 1:
                p.scale(1000.0)
                self._note("metres", "{names} was stored in metres", [p])
        if not self.skin:
            candidates = [p for p in self.parts + new if not p.is_planned] or self.parts + new
            named = [p for p in candidates if p.kind == "skin"]
            if named or len(candidates) > 1:
                max(named or candidates, key=lambda p: np.prod(np.ptp(p.mesh[0], axis=0))).role = "skin"
        skin = next((p for p in self.parts + new if p.role == "skin"), None)
        if skin in new and 8 < np.ptp(skin.mesh[0], axis=0).max() < 45:  # a face of 8 to 45 mm
            for p in self.parts + new:
                p.scale(10.0)
            self._note("centimetres", "the files were stored in centimetres")
        # Programs disagree whether x and y point left/back or right/front.
        bones, flip = [p for p in new if p is not skin], np.array([-1.0, -1.0, 1.0])
        if skin and bones and _inside(skin, bones) < 0.5 and _inside(skin, bones, flip) > 0.9:
            for p in bones:
                p.scale(flip)
            self._note("mirrored", "skin and bones used different axes, this was corrected")
        new = self._take_planned(new)
        closed, cleaned = [], []
        for p in new:
            if not meshes.is_closed(p.mesh):
                p.mesh = meshes.repair(p.mesh)
                closed.append(p)
            clean = meshes.outer_shell(p.mesh) if p is skin else meshes.drop_crumbs(p.mesh)
            if len(clean[1]) < len(p.mesh[1]):
                p.mesh = clean
                cleaned.append(p)
        if closed:
            self._note("repaired", "closed holes in: {names}", closed)
        if cleaned:
            self._note("cleaned", "removed cavities or loose particles from: {names}", cleaned)
        used = {p.name for p in self.parts}
        for p in new:
            name, n = p.name, 1
            while p.name in used:
                n += 1
                p.name = f"{name} {n}"
            used.add(p.name)
        self.parts += new
        self._changed()
        kinds = {p.kind for p in self.bones}
        if self.skin and "mandible" in kinds and "spine" not in kinds:
            self._note("no_spine", "without the cervical spine the neck is predicted less well")

    def _take_planned(self, new):
        """The same bone twice in different places: the second one is its planned position."""
        rest, moved, unknown = [], [], []  # moved: original and planned part
        for p in sorted(new, key=lambda p: p.is_planned):
            matrix, twin = None, None
            for twin in self.parts + rest:
                if p.source == twin.source and not p.is_planned:
                    continue  # one segmentation shows every part once
                if twin.role == "bone" and (matrix := meshes.rigid_motion(twin.raw, p.raw)) is not None:
                    break
            if matrix is not None:
                twin.planned = matrix
                moved.append((twin, p))
            elif p.is_planned and any(not q.is_planned for q in self.parts + rest):
                unknown.append(p)
            else:
                rest.append(p)
        named, guessed = [a for a, b in moved if b.is_planned], [p for ab in moved if not ab[1].is_planned for p in ab]
        if named:
            self._note("planned", "planned position found for: {names}", named)
        if guessed:
            self._note("same_shape", "same shape in two places, the second one counts as planned: {names}", guessed)
        if unknown:
            self._note("unmatched", "left out, looks like a plan but fits no part: {names}", unknown)
        return rest

    def _changed(self):
        """Parts were added, removed or cut."""
        self._model = None
        carriers = [p for p in self.bones if p.kind not in ("teeth", "canal")]
        trees = [cKDTree(p.mesh[0]) for p in carriers] if len(carriers) < len(self.bones) else []
        for p in self.parts:
            p.follows = None
            if trees and p.role == "bone" and p not in carriers:
                points = p.mesh[0][:: len(p.mesh[0]) // 500 + 1]
                p.follows = carriers[np.argmin([np.median(t.query(points)[0]) for t in trees])]

    # editing -----------------------------------------------------------------------------
    def remove(self, key):
        self.parts.remove(part := self[key])
        self.moves.pop(part.id, None)
        self._changed()

    def rename(self, key, name):
        """The name decides whether a part counts as teeth, nerve or spine."""
        self[key].name = name
        self._changed()

    def set_skin(self, key):
        chosen = self[key]
        for p in self.parts:
            p.role = "skin" if p is chosen else "bone"
        self._changed()

    def cut(self, key, point, normal=(0, 0, 1)):
        """Cut a bone with a plane; returns the new parts, largest first."""
        return self._replace(self[key], meshes.cut(self[key].mesh, point, normal))

    def cut_out(self, key, region):
        """Separate what lies inside a closed surface, a trimesh object or (vertices, faces).

        Returns (parts that stay, parts inside).
        """
        mesh = (region.vertices, region.faces) if hasattr(region, "faces") else region
        rest, inside = meshes.cut_out(self[key].mesh, as_mesh(mesh))
        new = self._replace(self[key], rest + inside)
        return new[:len(rest)], new[len(rest):]

    def split(self, key):
        """Separate the unconnected pieces of one file."""
        pieces = meshes.split_shells(self[key].mesh)
        if len(pieces) < 2:
            raise CaseError("one_piece", "this part is a single piece")
        return self._replace(self[key], pieces)

    def _replace(self, old, pieces):
        new = [Part(f"{old.name} {n}", m, "bone", cut_from=old, raw=m[0][m[1]]) for n, m in enumerate(pieces, 1)]
        at = self.parts.index(old)
        self.parts[at:at + 1] = new
        self._changed()
        return new

    def join(self, key):
        """Undo the last cut of this piece."""
        whole = self[key].cut_from
        if whole is None:
            raise CaseError("not_cut", "this part was not cut")

        def descends(p):
            return p is not None and (p.cut_from is whole or descends(p.cut_from))

        at = next(i for i, p in enumerate(self.parts) if descends(p))
        self.parts = [p for p in self.parts if not descends(p)]
        self.parts.insert(at, whole)
        self._changed()
        return whole

    def move(self, key, matrix=None, **amount):
        """forward, up, left in mm; front_up, front_left, left_up in degrees. Or a finished 4x4 matrix."""
        part = self[key]
        self.moves[part.id] = meshes.movement(part.mesh[0], **amount) if matrix is None else np.asarray(matrix, float)

    def movement(self, part):
        """4x4 matrix used for this bone: own move, else the plan from the files, else that of its carrier."""
        if part.id in self.moves:
            return self.moves[part.id]
        if part.planned is not None:
            return part.planned
        return self.movement(part.follows) if part.follows else np.eye(4)

    # calculating and saving --------------------------------------------------------------
    def calculate(self, voxel_size=None, method="voxel"):
        """``method``: "voxel" is fast, "fem" (finite elements) is slower and exact for large turns.

        "tetra" uses tetrahedra that follow skin and bones and needs ``jawshift[tetra]``.
        """
        if not self.skin:
            raise CaseError("need_skin", "no part is marked as skin")
        if not self.bones:
            raise CaseError("need_bone", "at least one bone is needed")
        if np.ptp(self.skin.mesh[0], axis=0).max() > 600:
            raise CaseError("too_large", "the skin is larger than 60 cm, wrong units?")
        points = np.concatenate([b.mesh[0][:: len(b.mesh[0]) // 10 + 1] for b in self.bones])
        if np.mean([contains(self.skin.mesh, p) for p in points]) < 0.3:
            raise CaseError("apart", "the bones do not lie inside the skin, do they belong together?")
        params = settings(method, voxel_size)
        if self._model is None or self._model.params != params:
            try:
                self._model = build(self.skin.mesh, [b.mesh for b in self.bones], params)
            except ValueError as e:
                raise CaseError("apart", "skin and bones do not touch, do they belong together?") from e
        solution = self._model.solve([self.movement(b) for b in self.bones])
        if not solution.converged:
            raise CaseError("not_converged", "the calculation did not converge, do not use this result")
        v, f = self.skin.mesh
        return Result(v, v + solution.displacement(v), f, solution)

    def save(self, folder, voxel_size=2.0):
        """Write every part as STL plus the voxel model for other programs.

        The voxels are a label map (0 air, 1 soft tissue, 2... bones) that 3D Slicer opens as segmentation.

        ``jawshift.load(folder)`` opens it again.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for p in self.parts:
            safe = "".join("_" if c in '<>:"/\\|?*' else c for c in p.name).strip(" .") or "part"
            prefix = "" if p.role == "bone" or names.kind(safe) == "skin" else "skin "
            meshes.save_mesh(folder / f"{prefix}{safe}.stl", p.mesh)
        if self.skin and self.bones:
            grid = Grid.around([p.mesh for p in self.parts], voxel_size)
            labels, _ = label_voxels(self.skin.mesh, [b.mesh for b in self.bones], grid)
            labelmaps.write_labelmap(folder / VOXELS, labels, grid.origin, voxel_size,
                                     ["soft tissue", *(b.name for b in self.bones)])
        return folder


def _inside(skin, bones, factor=1.0):
    """Share of bone points within the box of the skin."""
    lo, hi = skin.bounds
    points = np.concatenate([p.mesh[0][::20] for p in bones]) * factor
    return ((points > lo - 5) & (points < hi + 5)).all(1).mean()


def _read(path, shown):
    """[(name, mesh, path below the opened folder), ...]"""
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    surfaces = [f for f in files if f.name.lower().endswith(meshes.SUFFIXES)]
    voxels = [f for f in files if f.name.lower().endswith(labelmaps.SUFFIXES)
              and not (surfaces and f.name == VOXELS)]  # own export: the same parts once more
    found = [(name, mesh, f"{shown}/{f.relative_to(path)}" if path.is_dir() else f.name)
             for read, group in ((meshes.load_meshes, surfaces), (labelmaps.load_labelmap, voxels))
             for f in group for name, mesh in read(f)]
    if found:
        return found
    if any(map(_is_dicom, files)):
        raise CaseError("raw_scan", f"{shown} is a scan, segment it first", name=shown)
    raise CaseError("unknown", f"{shown}: no 3D parts and no segmentation found, export the parts as STL", name=shown)


def _is_dicom(path):
    try:
        with open(path, "rb") as f:
            return f.read(132)[128:] == b"DICM"
    except OSError:
        return False


def _unzip(path, target):
    try:
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > 0.8 * shutil.disk_usage(tempfile.gettempdir()).free:
                raise CaseError("disk_full", "not enough disk space to unpack the archive")
            z.extractall(target)
        for inner in list(Path(target).rglob("*.zip"))[:20]:  # hospital downloads are often nested
            with zipfile.ZipFile(inner) as z:
                z.extractall(inner.with_name(inner.name + " unpacked"))
    except (zipfile.BadZipFile, RuntimeError) as e:
        raise CaseError("bad_zip", f"{Path(path).name} is damaged or password protected", name=Path(path).name) from e


def load(*paths):
    """Open segmented parts: STL, PLY, OBJ, OFF, 3MF, GLB, .seg.nrrd, NRRD, NIfTI, folders, ZIP."""
    return Case().add(*paths)
