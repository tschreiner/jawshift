# How it works

## In plain words

1. **The head becomes cubes.** jawshift fills the space with small cubes. Each one is air, soft tissue or one of the bones.
2. **Bone cubes move as you planned.** They are the driving force. Bones that stay in place hold everything else.
3. **Soft tissue follows like rubber.** Every tissue cube is pulled by its neighbours until everything is in balance.
4. **The skin goes along.** Every point of your skin mesh gets the movement of the cubes around it, smoothly blended. The fine shape of your skin stays, only its position changes.

This is why the result does not look like cubes although the calculation uses them. The method `"tetra"` works the same way with small tetrahedra instead of cubes.

## Three methods

You choose with one word: `Simulation(skin, bones, method="fem")`.

| | `"voxel"` (default) | `"fem"` | `"tetra"` |
|---|---|---|---|
| Idea | balance between neighbouring cubes | finite elements: every cube is an elastic block | elastic tetrahedra whose surface follows skin and bones |
| Time for a head | 1 to 5 seconds | 10 to 20 seconds | 10 to 20 seconds, further plans 2 to 5 seconds |
| Large turns of a bone | treated as small, tissue swells a little | exact | treated as small, tissue swells a little |
| Skin as a free surface | simplified | exact | exact, but the calculation stops early |
| Lips can be separated, tissue can be loose at the teeth | no | yes, see [Lips and teeth](blender.md#lips-and-teeth) | no |
| Good for | trying plans, live update | the final look at a plan, plans with large turns | a second opinion that does not depend on cubes |

All solve for the final state directly instead of following the movement step by step. That is why they take seconds and not hours. Nothing collides, and there is only one kind of tissue. That is the price for the speed.

## How accurate is it?

Tested with **one** real operation in which both jaws were moved. The movement of the bones was measured in the scans before and after it. All tables show the average distance between the calculated and the real face in mm, "not simulated" means that the skin stays where it was.

**Backward:** start with the face after the operation, move the bones back to where they were, compare with the real face before.

| Region | not simulated | `"voxel"` | `"tetra"` | `"fem"` | `"fem"` with lips and teeth separated |
|---|---|---|---|---|---|
| Lips | 7.8 | 1.5 | 1.5 | 1.3 | 1.1 |
| Fold below the lower lip | 3.4 | 0.4 | 0.6 | 0.5 | 0.5 |
| Sides of the nose | 4.3 | 1.0 | 0.8 | 0.7 | 0.7 |
| Nose | 1.9 | 0.9 | 1.0 | 1.2 | 1.1 |
| Front edge of the lower jaw | 8.6 | 1.2 | 1.0 | 0.9 | 0.9 |
| Angle of the jaw | 2.8 | 3.1 | 2.9 | 3.0 | 3.0 |

**Forward:** start with the face before the operation, move the bones as in the operation, compare with the real result. This is what planning is about. The last column is the cloth simulation of Blender, [see below](#why-not-the-simulation-of-blender).

| Region | not simulated | `"voxel"` | `"tetra"` | `"fem"` | Blender Cloth |
|---|---|---|---|---|---|
| Lips | 7.7 | 1.8 | 1.6 | 1.6 | 1.8 |
| Fold below the lower lip | 3.5 | 0.5 | 0.5 | 0.6 | 0.9 |
| Sides of the nose | 4.3 | 1.2 | 0.8 | 0.9 | 1.0 |
| Nose | 1.9 | 0.7 | 0.8 | 1.1 | 1.0 |
| Front edge of the lower jaw | 8.7 | 1.4 | 1.0 | 1.0 | 1.0 |

At the angle of the jaw the simulation did not help. Fat had also been removed there. The chin is not listed because it leaned on a chin rest in the scan before the operation.

Please read the numbers with care:

- One case is not a clinical study. Another patient can look different.
- The settings of `"fem"` were chosen with the same case, so its numbers may be a little too good.
- The movement of the bones was measured after the operation. A plan is never carried out that exactly.
- The differences between the methods are small compared with that uncertainty, and the order changes with the direction.
- The result has not been compared with other planning software.

### Why not the simulation of Blender?

Cloth and Soft Body calculate with springs, not with a material that keeps its volume. For the table above, Cloth got the tetrahedra, the corners at the bones and the transfer to the skin from `"tetra"`. With this help it comes close, but it took one and a half to two and a half minutes instead of a quarter of one. Soft Body gave the same forward, but kept swinging backward, so there is no result for that direction.

## What the models leave out

- There is no contact. If you move a bone through the skin or through another bone, nothing stops it.
- No muscles, no gravity, no swelling, no healing, no fat that is removed.
- Skin, muscle and fat are equally soft.
- Openings thinner than a cube are closed, for example between the lips. With `"fem"` you can separate them yourself.
- `"voxel"` and `"tetra"` treat turns as small. Up to about 10 degrees this hardly matters.

So the prediction shows the tendency well where the skin lies over bone that moves, and less well at the lips, below the chin and at the neck.

## The equations

For readers who want to rebuild it. All methods describe an elastic body without load, whose bone parts have a given movement. The stiffness cancels out because there is only one material.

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

### Mass tensors, [tetra.py](../src/jawshift/tetra.py)

Needs `pip install "jawshift[tetra]"`, which adds [Numba](https://numba.pydata.org) for the solver.

- **Tetrahedra, [tetra_mesh.py](../src/jawshift/tetra_mesh.py):** "isosurface stuffing" by [Labelle and Shewchuk](https://people.eecs.berkeley.edu/~jrs/papers/stuffing.pdf). A regular lattice of tetrahedra with edges of at most 6 mm covers the head. Its corners near skin or bones are moved onto that surface. Tetrahedra that still cross it are cut there, and only the part inside the soft tissue is kept, the largest connected part of it.
- **Material:** linear elastic, `ν = 0.46`.
- **Bones:** corners closer than 2.5 mm to a bone move with it. This includes corners inside the tissue, because thin walls of bone slip through the lattice. Corners in the uppermost 2 mm always stick to the nearest bone, because the head is cut off there in most scans. `up` says where the top is.
- **Forces:** with the area vectors `m` of the faces opposite to two corners `j` and `k` and the volume `V`, each tetrahedron adds `K_jk = (λ m_j m_kᵀ + μ m_k m_jᵀ + μ (m_j · m_k) I) / 36V`. The force at corner `j` is the sum of `K_jk u_k`. These 3x3 blocks are the mass tensors.
- **Solver:** one corner after the other is moved to `u_j = -K_jj⁻¹ Σ K_jk u_k`. If that step was longer than 0.003 mm, all its neighbours are moved again at once, and the corner and its neighbours have their turn again in the next round. It ends when all steps are shorter. That is before everything is in balance: soft parts far away from moving bones, such as the neck, lag behind. A smaller `tolerance` continues longer.
- **Skin:** a corner of the tissue surface and a skin vertex form a pair if each is the nearest to the other and they are at most 3.5 mm apart. Every point of the skin takes the weighted mean movement of the pairs within 10 mm, with the weight `(1 - d / 10 mm)²`. Only pairs that are connected over the skin within this distance count, so the upper lip does not pull the lower one. Skin without any pair stays where it is.
- **Checks in the tests:** the blocks equal the usual stiffness matrix of finite elements, an even stretch is reproduced, the compiled loop does the same as plain Python, and with a small `tolerance` the result agrees with `"fem"`.

`Params`, `FemParams` and `TetraParams` let you change the size of the cubes or tetrahedra, Poisson's ratio and the tolerance. With cubes of 2 mm instead of 3 mm, `"fem"` gave the same accuracy in the test above and took about three times as long.
