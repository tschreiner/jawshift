# How it works

## In plain words

1. **The head becomes cubes.** jawshift fills the space with small cubes. Each one is air, soft tissue or one of the bones.
2. **Bone cubes move as you planned.** They are the driving force. Bones that stay in place hold everything else.
3. **Soft tissue follows like rubber.** Every tissue cube is pulled by its neighbours until everything is in balance.
4. **The skin goes along.** Every point of your skin mesh gets the movement of the cubes around it, smoothly blended. The fine shape of your skin stays, only its position changes.

This is why the result does not look like cubes although the calculation uses them.

## Two methods

You choose with one word: `Simulation(skin, bones, method="fem")`.

| | `"voxel"` (default) | `"fem"` |
|---|---|---|
| Idea | balance between neighbouring cubes | finite elements: every cube is an elastic block |
| Time for a head | 1 to 5 seconds | 10 to 20 seconds |
| Large turns of a bone | treated as small, tissue swells a little | exact |
| Skin as a free surface | simplified | exact |
| Lips can be separated, tissue can be loose at the teeth | no | yes, see [Lips and teeth](blender.md#lips-and-teeth) |
| Good for | trying plans, live update | the final look at a plan, plans with large turns |

Both solve for the final state directly instead of following the movement step by step. That is why they take seconds and not hours. Nothing collides, and there is only one kind of tissue. That is the price for the speed.

## How accurate is it?

Tested with **one** real operation in which both jaws were moved. The test starts with the scan after the operation, moves the bones back to where they were, and compares the calculated face with the real face before. The table shows the average distance in mm:

| Region | not simulated | `"voxel"` | `"fem"` | `"fem"` with lips and teeth separated |
|---|---|---|---|---|
| Lips | 7.8 | 1.5 | 1.3 | 1.1 |
| Fold below the lower lip | 3.4 | 0.4 | 0.5 | 0.5 |
| Sides of the nose | 4.3 | 1.0 | 0.7 | 0.7 |
| Nose | 1.9 | 0.9 | 1.2 | 1.1 |
| Front edge of the lower jaw | 8.6 | 1.2 | 0.9 | 0.9 |
| Angle of the jaw | 2.8 | 3.1 | 3.0 | 3.0 |

At the angle of the jaw the simulation did not help. Fat had also been removed there. The chin is not listed because it leaned on a chin rest in one of the scans.

Please read the table with care:

- One case is not a clinical study. Another patient can look different.
- The settings of `"fem"` were chosen with the same case, so its numbers may be a little too good.
- The differences between the methods are small compared with that uncertainty.
- The result has not been compared with other planning software.

## What the models leave out

- There is no contact. If you move a bone through the skin or through another bone, nothing stops it.
- No muscles, no gravity, no swelling, no healing, no fat that is removed.
- Skin, muscle and fat are equally soft.
- Openings thinner than a cube are closed, for example between the lips, unless you separate them yourself.
- `"voxel"` treats turns as small. Up to about 10 degrees this hardly matters.

So the prediction shows the tendency well where the skin lies over bone that moves, and less well at the lips, below the chin and at the neck.

## The equations

For readers who want to rebuild it. Both methods describe an elastic body without load, whose bone parts have a given movement. The stiffness cancels out because there is only one material.

### Voxel method, [solver.py](../src/jawshift/solver.py)

- **Grid:** cubes of 4 mm around all parts plus 4 cubes on each side. Every cube touched by a surface gets the label of that part. Bones win over tissue.
- **Soft tissue:** the Navier equation `Δu + a ∇(∇·u) = 0` with `a = 1 / (1 - 2ν)` and Poisson's ratio `ν = 0.4`, with central differences.
- **Air next to tissue:** the average of the known neighbours, which acts as a simple free surface.
- **Solver:** BiCGSTAB with a Jacobi preconditioner, until the residual is below 0.1 percent.
- **Result:** cubic B-splines between the cube centres.

### Finite elements, [fem.py](../src/jawshift/fem.py)

- **Elements:** cubes of 3 mm with eight corners, linear shape functions and 2x2x2 integration points. A cube belongs to the tissue if its centre is inside the skin. A corner belongs to a bone if it is inside the bone or a bone surface passes within half a cube.
- **Material:** linear elastic, `ν = 0.45`.
- **Large turns:** corotational. The rotation of each element is taken from its mean deformation by polar decomposition, and the element is compared with its turned rest shape: `f = R K (Rᵀ(x + u) - x)`. The rotations are updated until the remaining forces are below 0.1 percent.
- **Solver:** conjugate gradients with a Jacobi preconditioner. The matrix is never built, the elements are processed in threads. A solution with cubes of twice the size is the first guess.
- **Checks in the tests:** a common turn by 40 degrees comes back as an exact rigid movement, an even stretch is reproduced exactly, and an independent solver gives the same result.

`Params` and `FemParams` let you change the cube size, Poisson's ratio and the tolerance. With cubes of 2 mm instead of 3 mm, `"fem"` gave the same accuracy in the test above and took about three times as long.
