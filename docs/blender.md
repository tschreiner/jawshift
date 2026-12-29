# Blender guide

## The idea in four steps

1. Your scene has one object for the skin and one object for each bone.
2. You create a `Simulation` while everything is in its original position.
3. You move bones, by hand or by script.
4. You call `update()`. The skin gets a shape key that shows the new face.

![Blender with the code on the left, the head in the middle and the shape key on the right](images/blender.png)

## Prepare your parts

jawshift starts where segmentation ends. It does not read CT scans. Segment the scan first, for example with [3D Slicer](https://www.slicer.org) or OrtogOnBlender, and import the parts into Blender.

| Part | Needed? | Good to know |
|---|---|---|
| Skin | yes | the outer surface of head and neck as one object |
| Every bone in the picture | yes | also those that stay in place, they hold the skin |
| Cervical spine | recommended | otherwise the neck follows the jaw too much |
| Teeth | no | parent them to their jaw, then they move along |

- **All parts must come from the same scan** and lie in the right place relative to each other.
- **Units:** 1 Blender unit may be a millimetre, a centimetre or a metre. jawshift finds out from the size of the skin. If that fails, say it yourself: `Simulation(skin, bones, mm_per_unit=1)`.
- **Holes are fine.** An open neck gets a lid for the calculation. Your mesh is not changed.
- **Direction:** the examples assume a patient who looks along -Y, with the head up along +Z. The calculation itself works in any direction.

## First prediction

```python
import bpy
from jawshift.blender import Simulation

parts = bpy.data.objects
skin = parts["Skin"]
bones = [parts["Skull"], parts["Maxilla"], parts["Mandible"]]

sim = Simulation(skin, bones)
parts["Mandible"].location.y -= 8
result = sim.update()

print(f"the skin moved up to {result.largest:.1f} mm")
```

Instead of a list you can pass a collection: `Simulation(skin, bpy.data.collections["Bones"])`.

The result is in **Object Data > Shape Keys > Predicted face**. Value 0 is the face before, 1 is the face after.

## Moving bones

Move and rotate bones any way you like: with the mouse, with numbers, by parenting, with constraints, with keyframes. You may also apply transforms or change the origin. jawshift compares the shape of the bone with its original position and works out the movement.

```python
sim.shift(mandible)       # how far its middle moved, in mm
sim.movement(mandible)    # the full movement as a matrix
sim.reset(mandible)       # back to the original position
sim.reset()               # all bones back
```

**Where is the original position stored?** In the bone objects, and with them in your .blend file. You can close Blender, come back next week, create the `Simulation` again and go on.

**Did you move a bone before creating the simulation?** Put it back first. If the present position should be the original one, call `sim.remember(bone)`.

Bones can only be moved and rotated. If you scale or edit a bone, jawshift tells you. Call `sim.remember(bone)` once the bone is in its original position with its new shape.

## Cutting bones

In surgery the front of the lower jaw moves while the joints stay in place. `cut` separates a piece with any closed mesh, for example a cube you have placed around the front of the jaw:

```python
front = sim.cut(mandible, parts["Cutter"], name="Jaw front")
front.location.y -= 6
sim.update()
```

What lies inside the cutter becomes a new object. The rest stays in the old one. Both belong to the simulation from then on.

Did you already cut the bones, by hand or with an add-on? Then just pass all pieces to `Simulation`.

## Comparing plans

`predict` calculates without changing anything in your file. Give it the movements you want to try:

```python
from mathutils import Matrix

plan_a = sim.predict({mandible: Matrix.Translation((0, -5, 0))})
plan_b = sim.predict({mandible: Matrix.Translation((0, -8, 0))})

plan_a.apply(name="5 mm")
plan_b.apply(name="8 mm")     # two shape keys, compare them with their sliders
```

Bones you leave out keep their present movement.

To measure a point, ask for its movement:

```python
plan_a.offset(chin_point)     # Vector, in Blender units
```

## Three calculation methods

```python
sim = Simulation(skin, bones)                  # fast, for trying plans
sim = Simulation(skin, bones, method="fem")    # finite elements, 10 to 20 seconds
sim = Simulation(skin, bones, method="tetra")  # tetrahedra that follow skin and bones, 10 to 20 seconds
```

`"fem"` is the better choice when bones turn by more than about 10 degrees, or for a final look at a plan. Everything else stays the same: `update`, `predict`, `cut` and so on. `"tetra"` is a second opinion that does not depend on cubes. It needs [one more package](install.md#for-methodtetra). [How it works](how-it-works.md#three-methods) compares them.

### Lips and teeth

In most segmentations the lips are one closed block that is glued to the teeth. With `"fem"` you can change that. Add two simple closed meshes, for example cubes, and place them on the face:

```python
sim = Simulation(skin, bones, method="fem",
                 gaps=[parts["Between the lips"]],
                 loose=[parts["Around the teeth"]])
```

- **`gaps`:** soft tissue inside is taken out. Use a flat cube between the lips, from the front of the face to the teeth, 3 to 4 mm high. A thinner one may fall between the calculation cubes.
- **`loose`:** soft tissue inside does not stick to the bone. Use a cube around all teeth, from gum to gum.

Neither changes your meshes. In the real case we tested, this improved the lower lip from 1.0 to 0.6 mm average distance.

## Colours

```python
result.color()                # light grey: no movement, dark red: the largest
result.color(maximum=10)      # the same scale for several plans, dark red is 10 mm
```

To see them, set **Solid view > Viewport Shading > Color** to **Attribute**. The exact values in mm are stored as the attribute "Movement mm".

## A coloured face scan

A face scan or a photogrammetry model in the same place can follow the prediction:

```python
result.apply(parts["Face scan"])
```

## Without freezing Blender

`update()` blocks Blender while it calculates. In your own add-on you can do the slow part in a thread:

```python
task = sim.task()             # reads the scene, in the main thread
result = task.run()           # slow, does not touch Blender, may run in a thread
result.apply()                # writes the shape key, in the main thread again
```

[5_live_update.py](../examples/5_live_update.py) is a complete example. After an undo Blender may replace its objects, so create a new `Simulation` for each calculation. That is cheap, the slow preparation is remembered.

## When something goes wrong

Every problem you can solve yourself is a `CaseError` with a plain message.

| Message | Meaning and solution |
|---|---|
| `... is 0.3 units large, give mm_per_unit` | The size of the skin fits no usual unit. Pass `mm_per_unit`. |
| `the bones do not lie inside the skin` | Parts from different scans, or one of them was moved. Check the positions. |
| `the mesh of ... was changed, call remember() again` | You edited a bone or added a modifier. Put it in its original position and call `sim.remember(bone)`. |
| `... was scaled or edited` | Bones can only be moved and rotated. Undo the scaling, or see above. |
| `... does not divide ...` | The cutter misses the bone or contains all of it. |
| `the calculation did not converge` | Rare. Look for bones that overlap strongly after your movement. |

**The face hardly moves.** Is the bone you moved in the list? `print(sim)` shows every bone and how far it moved.

**The lips stick to the wrong bone.** Teeth that are not parented to their jaw stay in place. Leave them out of the list or parent them.
