# Contributing

Thank you for helping. Questions, bug reports and ideas are welcome as [issues](https://github.com/tschreiner/jawshift/issues).

**Never upload patient data**, not even without a name. A face can be recognised from its scan. Show problems with [the artificial head](examples/artificial_head.blend) if possible.

## Set up

With [uv](https://docs.astral.sh/uv/):

```
uv venv
uv pip install -e ".[files,tetra]" pytest ruff
```

## Test

```
uv run --no-sync pytest
uv run --no-sync ruff check .
```

The tests for `jawshift.blender` are skipped there, because they need Blender. Install jawshift and pytest once into your Blender, then run them inside it:

```
blender --background --python tools/install_in_blender.py -- "jawshift[tetra]" pytest
blender --background --python tools/test_in_blender.py
```

They test the code in `src`, not the installed version.

## Where things are

| File | Content |
|---|---|
| `src/jawshift/solver.py` | the voxel method, only NumPy and SciPy |
| `src/jawshift/fem.py` | the finite element method, only NumPy and SciPy |
| `src/jawshift/tetra.py`, `tetra_mesh.py`, `tetra_loops.py` | the mass tensor method: model, tetrahedra, compiled solver; needs the extra `tetra` |
| `src/jawshift/methods.py` | picks the method by its name |
| `src/jawshift/surfaces.py` | checks and small repairs of meshes, only NumPy and SciPy |
| `src/jawshift/blender.py` | everything that touches `bpy` |
| `src/jawshift/case.py`, `meshes.py`, `labelmaps.py`, `names.py` | working with files, needs the extra `files` |
| `tools/make_head.py`, `make_scene.py` | build the example scene |

Rules that keep the package easy to use:

- `jawshift.blender` needs nothing but SciPy on top of Blender.
- The calculation never imports `bpy`, so it can run in a thread.
- A change in the results needs a test and a line in the [changelog](CHANGELOG.md).

## Release

1. Set the version in `pyproject.toml` and `src/jawshift/__init__.py`, and date the entry in `CHANGELOG.md`.
2. Create a GitHub release with the tag `v` plus version, for example `v0.1.0`.
3. The workflow `release.yml` tests, builds and uploads to PyPI.

Once before the first release, on [pypi.org](https://pypi.org/manage/account/publishing/): add a pending publisher with project `jawshift`, your GitHub account, repository `jawshift`, workflow `release.yml` and environment `pypi`. No password or token is needed.
