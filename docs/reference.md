# Reference

## jawshift.blender

### `Simulation(skin, bones, voxel_size=None, mm_per_unit=None, method="voxel", gaps=(), loose=())`

The skin, the bones and how far each bone was moved.

| Argument | Type | Meaning |
|---|---|---|
| `skin` | `bpy.types.Object` | mesh object with the skin |
| `bones` | list of objects, or `bpy.types.Collection` | all bones, also those that stay in place |
| `voxel_size` | float | edge of the cubes in mm, 4 for `"voxel"` and 3 for `"fem"` if left out; for `"tetra"` the longest edge of the tetrahedra inside the tissue, 6 if left out; smaller is slower, not necessarily better |
| `mm_per_unit` | float | length of one Blender unit in mm; found automatically if left out |
| `method` | str | `"voxel"` is fast, `"fem"` (finite elements) is slower and exact for large turns, `"tetra"` uses tetrahedra that follow skin and bones and needs `jawshift[tetra]`, see [Three methods](how-it-works.md#three-methods) |
| `gaps` | list of objects | only `"fem"`: closed meshes, soft tissue inside is taken out |
| `loose` | list of objects | only `"fem"`: closed meshes, soft tissue inside does not stick to the bone |

| Method | Returns | Meaning |
|---|---|---|
| `update(name="Predicted face")` | `Prediction` | calculate for the present positions and write the shape key |
| `predict(movements=None)` | `Prediction` | calculate without changing the file; `movements` is a dict from object to world `Matrix` |
| `task(movements=None)` | `Task` | read the scene now, calculate later with `Task.run()`, also in a thread |
| `movement(bone)` | `Matrix` | movement from the original to the present position, in world space |
| `shift(bone)` | `Vector` | how far the middle of the bone moved, in mm along the world axes |
| `reset(bone=None)` | | put one bone or all bones back |
| `remember(bone=None)` | | the present position becomes the original one |
| `cut(bone, cutter, name=None)` | `Object` | separate what lies inside the cutter; returns the new object |

`sim.bones` is a normal list, you can add and remove objects. Call `sim.remember(bone)` for a bone you add while it is in its original position.

### `Prediction`

| Member | Returns | Meaning |
|---|---|---|
| `apply(obj=None, name="Predicted face")` | `ShapeKey` | write the shape key; `obj` is another mesh in the same place |
| `color(obj=None, name="Movement", maximum=None)` | `Attribute` | colour the vertices by their movement |
| `offset(point)` | `Vector` | movement of one point in world space, in Blender units |
| `offsets(obj=None)` | array (n, 3) | movement of every vertex in mm along the world axes |
| `largest` | float | largest movement of the skin in mm |

### `CaseError`

Problems you can solve yourself. `error.code` is a short fixed word (`"apart"`, `"units"`, `"edited"`, `"new"`, `"missed"`, `"need_skin"`, `"need_bone"`, `"not_converged"`), useful if your add-on shows its own text.

## jawshift

| Name | Meaning |
|---|---|
| `load(*paths)` | read segmented files into a `Case`, see [Working with files](files.md) |
| `Case` | parts, movements and calculation for files |
| `SoftTissueModel(skin, bones, params)` | the voxel method with NumPy arrays |
| `Params` | its cube size, Poisson's ratio, tolerance |
| `FemModel(skin, bones, params, gaps=(), loose=())` | the finite element method with NumPy arrays |
| `FemParams` | its cube size, Poisson's ratio, tolerance; `large_turns=False` treats turns as small and is faster |
| `TetraModel(skin, bones, params)` | the mass tensor method with NumPy arrays, needs `jawshift[tetra]` |
| `TetraParams` | its size of the tetrahedra, Poisson's ratio, tolerance; `up` is the direction to the top of the head |
