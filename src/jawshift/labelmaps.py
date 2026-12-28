"""Finished segmentations stored as voxels (3D Slicer .seg.nrrd, NRRD, NIfTI) -> closed surfaces."""
from __future__ import annotations

import gzip
import re
from itertools import takewhile
from pathlib import Path

import nibabel
import nrrd
import numpy as np
from scipy import ndimage
from skimage.measure import block_reduce

from .errors import CaseError
from .meshes import field_to_mesh

SUFFIXES = (".nrrd", ".nii", ".nii.gz")
MAX_LABELS = 200  # more different values: grey values of a scan, not labels
RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def load_labelmap(path, detail=0.8):
    """[(name, mesh), ...], surfaces with a resolution of about ``detail`` mm."""
    path = Path(path)
    try:
        layers, affine, names = (_read_nrrd if path.suffix.lower() == ".nrrd" else _read_nifti)(path)
    except CaseError:
        raise
    except Exception as e:
        raise CaseError("unreadable", f"{path.name} cannot be read", name=path.name) from e
    stem, out = path.name.split(".")[0], []
    for n, data in enumerate(layers):
        labels = _labels(data, path)
        boxes = ndimage.find_objects(labels)
        values = [v for v, box in enumerate(boxes, 1) if box]
        for v in values:
            mesh = _surface(labels[boxes[v - 1]] == v, affine @ _shift([s.start for s in boxes[v - 1]]), detail)
            if mesh:
                out.append((names.get((n, v)) or (stem if len(values) == 1 else f"{stem} {v}"), mesh))
    if not out:
        raise CaseError("empty", f"{path.name} contains no segments", name=path.name)
    return out


def _read_nifti(path):
    image = nibabel.load(path)
    return _layers(np.asanyarray(image.dataobj), path), RAS_TO_LPS @ image.affine, {}


def _read_nrrd(path):
    data, header = nrrd.read(str(path))
    directions = np.asarray(header.get("space directions", np.diag(header.get("spacings", np.ones(3))[-3:])), float)
    if data.ndim == 4:  # 3D Slicer stores overlapping segments in layers, first axis
        data, directions = np.moveaxis(data, 0, -1), directions[-3:]
    affine = np.eye(4)
    affine[:3, :3], affine[:3, 3] = directions.T, header.get("space origin", np.zeros(3))
    space = str(header.get("space", "")).lower()
    if space in ("right-anterior-superior", "ras"):
        affine = RAS_TO_LPS @ affine
    with open(path, "rb") as file:  # pynrrd drops umlauts from the names
        lines = [line.decode("utf8", "replace").strip() for line in takewhile(bytes.strip, file)]
    fields = dict(line.split(":=", 1) for line in lines if ":=" in line)
    names = {}
    for key, value in fields.items():
        if m := re.fullmatch(r"(Segment\d+)_LabelValue", key):
            names[int(fields.get(f"{m[1]}_Layer", 0)), int(value)] = fields.get(f"{m[1]}_Name", m[1])
    return _layers(data, path), affine, names


def _layers(data, path):
    if data.ndim == 3 and min(data.shape) > 1:
        return [data]
    if data.ndim == 4 and data.shape[3] < 50:
        return list(np.moveaxis(data, 3, 0))
    raise CaseError("not_3d", f"{path.name} is not three-dimensional", name=path.name)


def _labels(data, path):
    """The array as integers; refuses grey values."""
    whole = data.dtype.kind in "uib" or not (data != np.round(data)).any()
    if whole and data.min() >= 0 and data.max() < 2**16:
        labels = data.astype(np.int32)
        if np.count_nonzero(np.bincount(labels.ravel())) <= MAX_LABELS:
            return labels
    raise CaseError("raw_scan", f"{path.name} is a scan, not a segmentation", name=path.name)


def write_labelmap(path, labels, origin, spacing, names):
    """.seg.nrrd that 3D Slicer opens as segmentation; label n + 1 is called names[n].

    Written directly because pynrrd only allows ASCII names.
    """
    size, axes = " ".join(map(str, labels.shape)), " ".join(f"({','.join(map(str, a))})" for a in np.eye(3) * spacing)
    header = ["NRRD0004", "type: uint8", "dimension: 3", "space: left-posterior-superior", f"sizes: {size}",
              f"space directions: {axes}", "kinds: domain domain domain", "encoding: gzip",
              f"space origin: ({','.join(str(float(x)) for x in origin)})"]
    for n, name in enumerate(names):
        for key, value in dict(ID=f"Segment_{n + 1}", Name=name, LabelValue=n + 1, Layer=0).items():
            header.append(f"Segment{n}_{key}:={value}")
    data = gzip.compress(labels.astype(np.uint8).tobytes(order="F"), 6)
    Path(path).write_bytes("\n".join([*header, "", ""]).encode() + data)


def _surface(mask, affine, detail):
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    step = np.maximum(np.round(detail / spacing), 1).astype(int)
    pad = 2 * step
    soft = ndimage.gaussian_filter(np.pad(mask, [(p, p) for p in pad]).astype(np.float32), 0.6 * step)
    if (step > 1).any():
        soft = block_reduce(soft, tuple(step), np.mean)
    if soft.max() <= 0.5:
        return None  # a few single voxels
    v, f = field_to_mesh(soft - 0.5)
    affine = affine @ _shift((step - 1) / 2 - pad) @ np.diag([*step, 1.0])
    return v @ affine[:3, :3].T + affine[:3, 3], f if np.linalg.det(affine[:3, :3]) > 0 else f[:, ::-1]


def _shift(by):
    m = np.eye(4)
    m[:3, 3] = by
    return m
