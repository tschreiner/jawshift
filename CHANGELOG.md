# Changelog

## 0.2.0 (2026-12-29)

- third calculation method `"tetra"`: tetrahedra whose surface follows skin and bones, solved with mass tensors; needs `jawshift[tetra]`
- accuracy: also tested forward, from the face before an operation to the real result, and compared with the cloth simulation of Blender
- fixed: rounding errors could shift the calculation grid by half a voxel when the size of the head was a whole number of voxels

## 0.1.0 (2026-12-28)

First version.

- `jawshift.blender`: predict the face for Blender objects, as shape key and as colours
- cut bones with any closed mesh
- `jawshift.load`: the same with files, for example STL and 3D Slicer segmentations
- two calculation methods: `"voxel"` is fast, `"fem"` uses finite elements and is exact for large turns
- six Blender examples with an artificial head
