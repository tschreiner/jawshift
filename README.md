# jawshift

**English** | [Português](README.pt.md) | [Deutsch](README.de.md)

Move jaw bones in Blender and see how the face changes.

![The face before, the face after the lower jaw moved 10 mm forward, and the movement as colours](docs/images/before-after.png)

jawshift is a Python package. You give it the skin and the bones as ordinary Blender objects, move a bone, and it calculates how the soft tissue follows. The result is a shape key on your skin object, so one slider takes you from before to after.

```python
import bpy
from jawshift.blender import Simulation

parts = bpy.data.objects
sim = Simulation(parts["Skin"], [parts["Skull"], parts["Maxilla"], parts["Mandible"]])

parts["Mandible"].location.y -= 8    # move a bone like any other object
sim.update()                         # the face follows
```

The first calculation takes about 5 seconds, every further plan 1 to 2 seconds. For a closer look there is a second method with finite elements, `Simulation(..., method="fem")`, which takes 10 to 20 seconds. A third one, `"tetra"`, is a second opinion and needs one more package. [Which one should I use?](docs/how-it-works.md#three-methods)

> **This is a simulation, not a medical product.** Do not base treatment decisions on it. [How accurate is it?](docs/how-it-works.md#how-accurate-is-it)

## Watch it

[Demo video, 89 seconds](docs/media/demo-en.mp4): first prediction, before and after, colours, cutting a bone, live update, animation, both calculation methods.

## Install

You need Blender 4.2 or newer.

1. Download [install_in_blender.py](tools/install_in_blender.py).
2. In Blender, switch to the **Scripting** workspace, open the file and press **Run Script** (the triangle). This takes about a minute and needs the internet once.

Prefer the command line, or want to use jawshift without Blender? See [Installation](docs/install.md).

## Try it

1. Open [examples/artificial_head.blend](examples/artificial_head.blend). It contains a head made of simple shapes, no patient data.
2. The first example is already open on the left. Press **Run Script**.
3. On the right, drag the **Value** slider of the shape key "Predicted face".

The other examples are in the drop-down list of the text editor:

| Example | Shows |
|---|---|
| [1_first_prediction.py](examples/1_first_prediction.py) | move a bone, see the face follow, colour the movement |
| [2_cut_a_bone.py](examples/2_cut_a_bone.py) | cut the lower jaw and move only the front |
| [3_compare_plans.py](examples/3_compare_plans.py) | try several plans and measure lips and chin |
| [4_animation.py](examples/4_animation.py) | animate bones and face together |
| [5_live_update.py](examples/5_live_update.py) | the face follows while you move bones with the mouse |
| [6_finite_elements.py](examples/6_finite_elements.py) | calculate one plan with both methods and compare |

## Use it with your own data

You need finished 3D parts from **one** scan: the skin and all bones in the picture, each as its own object. [The Blender guide](docs/blender.md) shows how to prepare them, how to move and cut bones, and what to do when something goes wrong.

Working with OrtogOnBlender? The objects it creates are ordinary Blender objects, so you can pass them in directly. jawshift does not depend on it.

## Documentation

- [Installation](docs/install.md)
- [Blender guide](docs/blender.md): start here
- [Working with files instead of Blender](docs/files.md): STL, PLY, 3D Slicer segmentations
- [How it works and how accurate it is](docs/how-it-works.md)
- [All classes and functions](docs/reference.md)

## Contributing

Bug reports and ideas are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md). Please never upload patient data.

## License

[MIT](LICENSE)
