"""The calculation methods by name, for the classes that take ``method=...``."""
from __future__ import annotations

from .fem import FemModel, FemParams
from .solver import Params, SoftTissueModel
from .tetra import TetraModel, TetraParams


def settings(method="voxel", voxel_size=None, band_only=True):
    """Parameters of a method; each has its own default size of the cubes or tetrahedra."""
    size = {} if voxel_size is None else {"voxel_size": voxel_size}
    if method == "voxel":
        return Params(**size, band_only=band_only)
    if method == "fem":
        return FemParams(**size)
    if method == "tetra":
        return TetraParams() if voxel_size is None else TetraParams(size=voxel_size)
    raise ValueError(f'unknown method {method!r}, use "voxel", "fem" or "tetra"')


def build(skin, bones, params, gaps=(), loose=()):
    if isinstance(params, FemParams):
        return FemModel(skin, bones, params, gaps, loose)
    if gaps or loose:
        raise ValueError('gaps and loose need method="fem"')
    if isinstance(params, TetraParams):
        return TetraModel(skin, bones, params)
    return SoftTissueModel(skin, bones, params)
