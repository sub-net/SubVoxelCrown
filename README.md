# SubVoxelCrown

**SubVoxelCrown** is a pure-Rust `#![no_std]` + `alloc` sparse `8×8×8` bitmask canopy voxelizer for porosity-aware effective crown volume, Leaf Area Index (LAI) estimation, and fast 3D DDA raycasting.

- **Canonical repository:** <https://git.exil.es/algo/SubVoxelCrown>

## Overview

Dense 3D grids waste memory on empty air around vegetation canopies, while convex hulls overestimate foliage volume by ignoring internal gaps and porosity. SubVoxelCrown represents canopy geometry as sparse `8×8×8` (512-bit) occupancy bricks:

- **Compact 64-byte leaf bricks** (`[u64; 8]` bitmasks) enabling cache-friendly storage and popcount-based occupancy queries.
- **Porosity-aware effective canopy volume and LAI metrics** derived directly from occupied voxels, gap fractions, and Beer-Lambert transmission paths.
- **Fast hierarchical 3D DDA raycasting** for LiDAR visibility, ray-canopy intersection, and solar/spray attenuation modeling.
- **Pure-Rust `#![no_std]` + `alloc` core** targeting embedded systems, native processing, and WebAssembly.

## Target Crate Structure

- **`sub-voxelcrown-core`** (`sub_voxelcrown_core`): `#![no_std]` + `alloc` sparse `8×8×8` bitmask voxel grid, point-cloud voxelizer, porosity/LAI estimators, and 3D DDA raycaster.
- **`sub-voxelcrown-cli`** (`sub-voxelcrown`): command-line tool for point-cloud voxelization, canopy metric summaries, and raycast benchmarking.
- **`sub-voxelcrown-ffi`** (`libsub_voxelcrown`): panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`) with C header and `pkg-config` metadata.
- **`sub-voxelcrown-wasm`** (`sub_voxelcrown_wasm`): `wasm-bindgen` bindings for browser-side canopy inspection and raycasting.

## Status

Initial repository bootstrap. Data structure specification and crate implementation are in progress.

## License

MIT — see [LICENSE](LICENSE).
