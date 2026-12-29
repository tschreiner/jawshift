# Working with files

You do not need Blender. With `pip install "jawshift[files]"` you can go from segmented files to a finished face in a few lines:

```python
import jawshift

case = jawshift.load("folder with STL files")
print(case)                                   # what was found, repaired and assumed
case.move("Mandible", forward=5, up=1)        # mm
case.calculate().save("face after.stl")
```

`case.calculate(method="fem")` calculates with finite elements instead, see [Three methods](how-it-works.md#three-methods).

Movements are named from the patient's view: `forward`, `up`, `left` in mm, and the turns `front_up`, `front_left`, `left_up` in degrees.

## What it reads

- STL, PLY, OBJ, OFF, 3MF, GLB
- segmentations from 3D Slicer (`.seg.nrrd`), NRRD and NIfTI
- single files, folders and ZIP archives

It does not read raw scans (DICOM). Segment them first.

It recognises the skin by its name or its size. If it chose the wrong part: `case.set_skin("name")`.

## What it repairs

Holes, damaged surfaces, cavities and loose crumbs, metres or centimetres instead of millimetres, and swapped axes between skin and bones. `print(case)` lists everything it did. Your files are not changed.

## Plans from another program

Load every bone twice, in its old and its new position. jawshift recognises the same shape and takes over the movement:

```
before/Mandible.stl        or        Mandible.stl
planned/Mandible.stl                 Mandible planned.stl
```

It understands the words planned, after, postop, planejado, depois, pós-op, geplant, soll and nachher.

## Cutting

```python
upper, lower = case.cut("Skull", point=(0, 0, -20), normal=(0, 0, 1))   # with a plane
rest, pieces = case.cut_out("Mandible", region)                         # with a closed mesh
```

The pieces come largest first.

## Only the calculation

For your own program, with NumPy arrays in mm:

```python
from jawshift import SoftTissueModel

model = SoftTissueModel((skin_vertices, skin_faces), [(bone_vertices, bone_faces), ...])
solution = model.solve([matrix_4x4, ...])     # one matrix for each bone, also for fixed ones
new_vertices = skin_vertices + solution.displacement(skin_vertices)
```

`FemModel` and `TetraModel` are used in the same way, `TetraModel` needs [one more package](install.md#for-methodtetra). [How it works](how-it-works.md#three-methods) compares them.

Building the model takes much of the time. You can call `solve` for as many plans as you like.
