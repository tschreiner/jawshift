"""Predict how the face changes when jaw bones are moved.

In Blender, with objects of the scene:

    from jawshift.blender import Simulation

    sim = Simulation(skin, [skull, maxilla, mandible])
    maxilla.location.y -= 5
    sim.update()

With files, after ``pip install "jawshift[files]"``:

    import jawshift

    case = jawshift.load("segmented parts")
    case.move("mandible", forward=5, up=1)
    case.calculate().save("face after.stl")

With plain numpy arrays: ``SoftTissueModel`` (voxels, fast), ``FemModel`` (finite elements) and
``TetraModel`` (tetrahedra that follow skin and bones, needs ``jawshift[tetra]``).
"""
from .errors import CaseError
from .fem import FemModel, FemParams, FemSolution
from .solver import Params, SoftTissueModel, Solution
from .tetra import TetraModel, TetraParams, TetraSolution

__version__ = "0.1.0"
__all__ = ["Case", "CaseError", "FemModel", "FemParams", "FemSolution", "Params", "Part", "Result", "SoftTissueModel",
           "Solution", "TetraModel", "TetraParams", "TetraSolution", "load"]


def __getattr__(name):
    if name not in ("Case", "Part", "Result", "load"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from . import case
    except ModuleNotFoundError as e:
        raise ImportError(f'jawshift.{name} works with files and needs: pip install "jawshift[files]"') from e
    return getattr(case, name)
