# Installation

## In Blender

You need Blender 4.2 or newer. Tested with 4.2 LTS and 5.2 LTS on Windows.

Blender has its own Python, so `pip install` in a normal terminal does not reach it. Use the small helper instead:

1. Download [install_in_blender.py](../tools/install_in_blender.py).
2. In Blender, open the **Scripting** workspace.
3. **Text > Open**, choose the file, then press **Run Script** (the triangle).

It installs jawshift and [SciPy](https://scipy.org) into your personal Blender scripts folder. Blender itself is not changed, and administrator rights are not needed. If Blender seems to hang for a minute, it is downloading.

The same from a terminal:

```
blender --background --python install_in_blender.py
```

To check, type this into Blender's Python Console:

```python
import jawshift.blender
```

No message means it works.

**Update:** run the helper again and restart Blender.

**Remove:** delete the folders `jawshift`, `scipy`, `scipy.libs`, `numpy` and `numpy.libs` in the scripts folder. This prints where it is:

```python
bpy.utils.user_resource("SCRIPTS", path="modules")
```

Every Blender version has its own folder, so install once per version.

## Without Blender

For [working with files](files.md) in Python 3.10 or newer:

```
pip install "jawshift[files]"
```

Only the calculation, with NumPy arrays:

```
pip install jawshift
```

## For `method="tetra"`

The [third method](how-it-works.md#three-methods) needs [Numba](https://numba.pydata.org), which compiles its solver:

```
pip install "jawshift[tetra]"
blender --background --python install_in_blender.py -- "jawshift[tetra]"
```

The second line is for Blender. To remove it there, also delete the folders `numba`, `llvmlite` and `llvmlite.libs`.

## Problems

| Message | What to do |
|---|---|
| `No module named 'jawshift'` | Run the helper in the same Blender version you are using, then restart Blender. Blender started with `--factory-startup` ignores personal scripts. |
| `No module named pip` | Some Linux distributions remove pip from Blender. Use the Blender from [blender.org](https://www.blender.org/download/). |
| Nothing happens on **Run Script** | Messages go to the system console. On Windows: **Window > Toggle System Console**. On macOS and Linux: start Blender from a terminal. |
