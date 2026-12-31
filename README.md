# SubVoxelCrown

**SubVoxelCrown** is a pure-Rust `#![no_std]` + `alloc` sparse `8×8×8` bitmask (`[u64; 8]`) 3D canopy voxelizer, adaptive effective-volume and porosity estimator, Fast GICP trunk-caliper fitter, two-level 3D Amanatides-Woo DDA raycaster (scalar and 4-ray packet), optional SIMD + `rayon` batch engine, and portable baseline WGSL GPU compute crate for Sky-View Factor (SVF) and variable-rate spray penetration analysis.

- **Canonical repository:** <https://git.exil.es/algo/SubVoxelCrown>
- **GitHub mirror:** <https://github.com/sub-net/SubVoxelCrown> · **All Sub-Net OSS:** <https://github.com/sub-net>
- **License:** MITNC-1.1 — see [LICENSE](LICENSE)

## Workspace Crates

| Crate | Artifact | Purpose |
|---|---|---|
| `sub-voxelcrown-core` | `sub_voxelcrown_core` | `#![no_std]` + `alloc` sparse `8×8×8` bitmask voxel grid, `SVC1` wire codec, adaptive Canopy Effective Volume (`EV`) estimator, Fast GICP registration, trunk caliper fitter, 3D DDA raycaster (`raycast_dda`, `raycast_dda_packet4`), variable-rate `L/ha` spray mapper, optional `simd` acceleration, and optional `parallel` (`rayon`) batch APIs. |
| `sub-voxelcrown-cli` | `sub-voxelcrown` | Command-line interface (`voxelize`, `metrics`, `caliper`, `raycast`, `spray-map`, `bench`) with `simd` and `parallel` enabled by default (lean binary with zero GPU runtime dependency) plus optional `gpu` feature (`--features gpu`) for `bench --gpu`. |
| `sub-voxelcrown-ffi` | `libsub_voxelcrown` | Panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`), header `include/sub_voxelcrown.h`, ELF SONAME `libsub_voxelcrown.so.0`, and `sub-voxelcrown.pc` pkg-config metadata (`simd` enabled by default). |
| `sub-voxelcrown-wasm` | `sub_voxelcrown_wasm` | `wasm-bindgen` bindings for browser-side `SVC1` brick decoding, encoding, and canopy metrics inspection (optional `simd` feature for WebAssembly `simd128`). |
| `sub-voxelcrown-wgpu` | `sub_voxelcrown_wgpu` | Portable `#![forbid(unsafe_code)]` WGSL GPU compute engine (`wgpu` 24) with 5 baseline compute shaders and zero-reallocation `GpuWorkspace` buffer/bind-group reuse, validating all shaders under `naga::valid::Capabilities::empty()` for Vulkan, Metal, DX12, and WebGPU (`wasm32-unknown-unknown`). |

## Feature Matrix (`sub-voxelcrown-core`)

`sub-voxelcrown-core` defaults to strict `#![no_std]` + `alloc` with zero `unsafe` code (`#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]`), compiling cleanly for bare-metal (`x86_64-unknown-none`) and WebAssembly (`wasm32-unknown-unknown`).

| Feature | Default | `no_std` | `unsafe_code` | What it enables |
|---|---|---|---|---|
| *(none / default)* | Yes | Yes (`alloc`) | `forbid` | Pure safe scalar engine across all algorithms and sequential batch helpers. |
| `std` | No | No | `forbid` | Standard library support, `std::error::Error`, and runtime CPU feature detection when combined with `simd`. |
| `simd` | No | Yes | Scoped to `simd.rs`, `crc.rs`, and `dda.rs` (`deny(unsafe_op_in_unsafe_fn)`) | Bit-exact SIMD acceleration for bounds, 8-point voxel quantization, and SoA nearest-neighbor scans: runtime AVX2 (`x86_64` with `std`) / compile-time AVX2 / SSE4.1 / SSE2 (`x86_64`), NEON (`aarch64`), `simd128` (`wasm32`), with scalar fallback. Inspect active backend via `simd_backend_name()`. |
| `parallel` | No | No (`std`) | `forbid` (unless `simd`) | Deterministic `rayon` multi-core execution for `voxelize_batch`, `compute_metrics_batch`, `raycast_batch`, `compute_svf_batch`, and `align_gicp_batch`. |

## Coordinate System & Sparse `8×8×8` Brick Layout

All geometry uses a right-handed metric **Z-up** coordinate frame (`+X` East, `+Y` North, `+Z` Up; metric SI units: `m`, `m²`, `m³`, `mm`, `L/ha`).

Dense 3D grids waste memory on empty air around vegetation crowns, while convex hulls overestimate foliage volume by enclosing internal voids. SubVoxelCrown stores occupied canopy geometry as a sparse collection of **64-byte `8×8×8` bitmask bricks** (`Brick64 { pub slices: [u64; 8] }`), indexed in 3D Morton order:

- World point `(px, py, pz)` maps to integer voxel coordinates:
  `(vx, vy, vz) = floor((p - origin_xyz_m) / voxel_size_m)`
- Brick coordinate (arithmetic shift):
  `(bx, by, bz) = (vx >> 3, vy >> 3, vz >> 3)`
- Local voxel offset inside the brick (`0..8` per axis):
  `(lx, ly, lz) = (vx & 7, vy & 7, vz & 7)`
- Bit addressing inside `Brick64`:
  - `word_idx = lz` (`0..8`, horizontal Z-slice)
  - `bit_idx = ly * 8 + lx` (`0..64`)
  - Occupied test: `((brick.slices[lz] >> (ly * 8 + lx)) & 1) != 0`
  - Occupied voxel count: sum of `POPCNT` across all 8 `u64` slices
- Portable 32-bit GPU view (`sub-voxelcrown-wgpu`):
  - Each little-endian `Brick64` (`[u64; 8]`, 64 bytes) maps directly to `[u32; 16]`: `u32_idx = lz * 2 + (bit_idx >> 5)`, `u32_bit = bit_idx & 31`, requiring no 64-bit integer shader extensions in baseline WGSL.

Because `Brick64` is `#[repr(C)]` (`[u64; 8]`, 64 bytes per brick) with Morton-sorted `BrickCoord` entries, brick buffers interoperate zero-copy with external 64-byte sparse voxel engines and GPU compute shaders.

## `SVC1` Compact Wire Format

All multi-byte integers and IEEE 754 floats are **little-endian**.

```text
Header (48 bytes fixed, little-endian):
  [0..4]   magic:           [u8; 4] = "SVC1"
  [4]      version:         u8      = 1
  [5]      flags:           u8      // bit0 = COMPRESSED, bit1 = HAS_METRICS
  [6..8]   reserved:        u16     = 0
  [8..12]  voxel_size_m:    f32     // > 0.0, finite
  [12..24] origin_xyz_m:    [f32; 3]
  [24..28] brick_count:     u32
  [28..32] occupied_voxels: u32
  [32..44] bbox_bricks:     [i16; 6] // [min_bx, min_by, min_bz, max_bx, max_by, max_bz]
  [44..48] header_crc32:    u32      // CRC32C over header bytes [0..44]

Payload (brick_count entries):
  Brick Coords: [i16; 3] * brick_count (Morton-sorted; delta-coded when compressed)
  Brick Masks:  [[u64; 8]] * brick_count (64 B/brick raw, or context-coded rANS when compressed)
```

The decoder strictly validates magic, version, CRC32C, positive finite `voxel_size_m`, finite origin, buffer length bounds against `brick_count`, strict Morton ordering (rejecting unsorted or duplicate coordinates), and exact `occupied_voxels` parity.

## Algorithms, Performance Architecture & Scientific References

1. **Adaptive Canopy Effective Volume (`EV`) & Porosity Coefficient**
   - **Reference:** Ma, Wang, Ma & Jiang (2025), *Calculation method of canopy effective volume for fruit tree based on LiDAR point cloud data*, *Frontiers in Plant Science*, DOI `10.3389/fpls.2025.1679027` (`PMC12670177`).
   - **Method:** Boundary-weighted `PMC12670177`-inspired effective volume estimator. Estimates adaptive voxel edge length `voxel_size_m = clamp(d_nn, 0.02, 0.15)` m from canopy nearest-neighbor spacing using an L1-resident SIMD-quantized 3D cell grid, classifies occupied `8×8×8` bitmask voxels into interior (all 6 orthogonal neighbors occupied) and boundary (`< 6` occupied 6-neighbors) via zero-branch SWAR bitwise ops, and computes effective solid volume as `EV = (n_interior + w_boundary * n_boundary) * voxel_size_m^3` (`w_boundary = 0.5` by default). Integrates the outer canopy envelope via horizontal slice-wise 2D alpha-shapes (`P = 5 * voxel_size_m`, `alpha = 2.5 * P`, radial sweep-hull Delaunay triangulation with 2D convex hull fallback for `< 4` points per slice) to derive `porosity_ratio = clamp(1 - EV / hull_volume_m3, 0, 1)`.
   - **Outputs:** `voxel_volume_m3` (effective solid volume), `hull_volume_m3`, `porosity_ratio`, `leaf_wall_area_m2`, `canopy_height_m`, `crown_diameter_m`.

2. **Fast GICP Multi-Temporal Registration & Cylindrical Trunk Caliper**
   - **Reference:** Fast Generalized ICP dormant-to-canopy LiDAR fusion & trunk caliper estimation (`arXiv:2507.01912`, 2025).
   - **Method:** Isolates the stem band (`z in [z_ground + 0.15 m, z_ground + 0.90 m]` by default), indexes points in a tight-AABB 32-byte BVH with warm-started nearest-neighbor search and SIMD SoA leaf distance kernels, computes regularized per-point `3×3` local covariances with eigenvalues clamped to `(epsilon, 1.0, 1.0)` along the surface normal, and solves Gauss-Newton `SE(3)` updates in pure `#![no_std]` Rust (`6×6` damped Cholesky / LDL^T). Horizontal stem slices (every `0.05 m`) are fitted via deterministic RANSAC + Pratt/Taubin algebraic circle fitting, taking the median diameter across valid slices.

3. **Two-Level 3D Bitmask DDA Raycaster (Single-Ray, 4-Ray Packet, SVF & Spray Penetration)**
   - Traverses coarse brick coordinates `(bx, by, bz)` via dense brick LUT (or hash fallback for ultra-sparse worlds) and steps local `8×8×8` bitmasks with empty Z-slice fast-skip (`brick.slices[lz] == 0`), allocating zero heap memory per ray.
   - **4-Ray Coherent Packet DDA (`raycast_dda_packet4`):** Amortizes grid/LUT setup and AABB slab clipping across 4 rays per batch with bit-exact parity against scalar `raycast_dda`.
   - **Sky-View Factor (`compute_svf`):** Casts deterministic Fibonacci-hemisphere rays upward from a query point to compute visible sky fraction in `[0.0, 1.0]`.
   - **Nozzle Spray Penetration & Variable-Rate Prescription (`compute_spray_penetration`, `compute_spray_map`):** Models side-row nozzle fan attenuation (Beer-Lambert optical depth, first-hit depth, exit transmission) and maps tree effective volume and porosity to variable-rate dosage in `L/ha` with automatic `0.0 L/ha` shutoff over empty canopy gaps:
     `dose_l_ha = clamp(base_l_ha * (effective_volume_m3 / ref_volume_m3) * (1.0 - alpha_void * porosity_ratio), min_l_ha, max_l_ha)`.

4. **Multi-Core `rayon` Batching & Portable WGSL GPU Compute**
   - **CPU multi-core (`--features parallel`):** Deterministic `rayon` batch APIs (`voxelize_batch`, `compute_metrics_batch`, `raycast_batch`, `compute_svf_batch`, `align_gicp_batch`) scale orchard-row processing across all CPU cores while matching sequential output bit-for-bit.
   - **Portable GPU compute (`sub-voxelcrown-wgpu`):** Five baseline WGSL compute shaders (`dda_raycast.wgsl`, workgroup-parallel `svf_hemisphere.wgsl`, `voxelize.wgsl`, `canopy_neighbors.wgsl`, `spray_penetration.wgsl`) with 1-bit brick occupancy pre-filtering (`occ_words`) and zero-reallocation `GpuWorkspace` buffer/bind-group reuse, validated offline against `naga::valid::Capabilities::empty()` (no subgroups, `<= 5` storage buffers per shader, `<= 4 KiB` workgroup memory, no 64-bit atomics) for portable execution on Vulkan, Metal, DX12, and WebGPU. `svf_hemisphere.wgsl` dispatches one `@workgroup_size(64, 1, 1)` workgroup per query origin, striding hemisphere rays across 64 lanes and combining visibility via a uniform shared-memory binary tree reduction (`512 B` workgroup memory) for high GPU occupancy even on small sensor batches.

## Usage

### Rust (`sub-voxelcrown-core`)

`sub-voxelcrown-core` compiles with `#![no_std]` + `alloc` by default, or with `--features "std,simd,parallel"` for full workstation/server throughput.

```rust
use sub_voxelcrown_core::parallel::{compute_metrics_batch, compute_svf_batch};
use sub_voxelcrown_core::{
    adaptive_voxel_size, compute_canopy_metrics, compute_svf, decode_svc1, encode_svc1,
    fit_trunk_caliper, raycast_dda, raycast_dda_packet4, simd_backend_name, SparseBrickGrid,
};

let voxel_size_m = adaptive_voxel_size(&points);
let grid = SparseBrickGrid::from_points(&points, voxel_size_m)?;
let metrics = compute_canopy_metrics(&grid, &points);
let caliper = fit_trunk_caliper(&points, 0.15, 0.90)?;

// Zero-copy 64-byte [u64; 8] brick slice access
let bricks = grid.bricks();
let backend = simd_backend_name(); // e.g. "avx2", "sse4.1", "sse2", "neon", "simd128", "scalar"

// Compact SVC1 wire round-trip
let bytes = encode_svc1(&grid, true)?;
let restored = decode_svc1(&bytes)?;

// 3D bitmask DDA raycast (single ray, 4-ray packet, and hemispherical SVF)
let hit = raycast_dda(&restored, [-2.5, 0.0, 1.8], [1.0, 0.0, 0.0], 10.0);
let hits4 = raycast_dda_packet4(
    &restored,
    [[-2.5, 0.0, 1.8]; 4],
    [[1.0, 0.0, 0.0], [1.0, 0.05, 0.0], [1.0, -0.05, 0.0], [1.0, 0.0, 0.05]],
    10.0,
);
let svf = compute_svf(&restored, [0.0, 0.0, 0.5], 256);

// Multi-core rayon batching (deterministic sequential fallback without `parallel` feature)
let batch_metrics = compute_metrics_batch(&[&points], voxel_size_m)?;
let batch_svf = compute_svf_batch(&restored, &[[0.0, 0.0, 0.5], [0.2, 0.0, 0.5]], 256);
```

### Portable GPU Compute (`sub-voxelcrown-wgpu`)

`sub-voxelcrown-wgpu` compiles with `#![forbid(unsafe_code)]` on both native platforms and `wasm32-unknown-unknown`, and all 5 WGSL shaders (`dda_raycast`, workgroup-parallel `svf_hemisphere`, `voxelize`, `canopy_neighbors`, `spray_penetration`) are verified offline with `naga::valid::Capabilities::empty()` during `cargo test -p sub-voxelcrown-wgpu`.

```rust
use sub_voxelcrown_core::{NozzleConfig, SparseBrickGrid};
use sub_voxelcrown_wgpu::{GpuBrickGrid, GpuContext, GpuRay, GpuWorkspace};

let ctx = GpuContext::new_blocking()?; // or GpuContext::from_device_queue(device, queue) on native/WebGPU
let gpu_grid = GpuBrickGrid::upload(&ctx, &grid)?;
let mut ws = GpuWorkspace::new(); // reusable grow-only buffers & cached bind groups

// Batch 3D bitmask DDA raycasting on GPU (zero per-call buffer reallocation)
let rays = [GpuRay::new([-2.5, 0.0, 1.8], [1.0, 0.0, 0.0], 10.0)];
let hits = gpu_grid.raycast_batch_with(&ctx, &rays, &mut ws)?;

// Workgroup-parallel hemispherical SVF (64 lanes/origin), side-row spray penetration, and SWAR voxel stats
let svfs = gpu_grid.compute_svf_batch_with(&ctx, &[[0.0, 0.0, 0.5]], 256, &mut ws)?;
let spray = gpu_grid.compute_spray_penetration_with(&ctx, &NozzleConfig::default(), &mut ws)?;
let stats = gpu_grid.compute_voxel_stats_with(&ctx, &mut ws)?;
```

For zero-readback render or compute pipelines (including WebGPU in browsers), use `encode_raycast_pass`, `encode_svf_pass`, `encode_spray_penetration_pass`, `encode_voxel_stats_pass`, and `encode_voxelize_pass` (or their `*_into` workspace variants) directly on a `wgpu::CommandEncoder`.

### CLI (`sub-voxelcrown`)

```bash
cargo build --release -p sub-voxelcrown-cli

# Voxelize a synthetic or XYZ/CSV point cloud to compact SVC1
sub-voxelcrown voxelize --synthetic --compressed --voxel-size 0.05 --output tree.svc1
sub-voxelcrown voxelize --input scan.xyz --compressed --output tree.svc1

# Compute porosity-aware CanopyMetrics (human-readable or JSON)
sub-voxelcrown metrics --synthetic --voxel-size 0.05 --json

# Run Fast GICP alignment + cylindrical trunk caliper fit
sub-voxelcrown caliper --synthetic --json
sub-voxelcrown caliper --dormant dormant.xyz --leafed leafed.xyz --json

# Cast a single 3D DDA ray or compute hemispherical SVF
sub-voxelcrown raycast --input tree.svc1 --svf --rays 256
sub-voxelcrown raycast --input tree.svc1 --origin -3,0,1.5 --dir 1,0,0 --max-dist 20

# Generate variable-rate L/ha spray prescription cells
sub-voxelcrown spray-map --synthetic --trees 8 --json

# Run deterministic CPU performance benchmarks (reports active SIMD backend, packet DDA, and rayon batching)
sub-voxelcrown bench
sub-voxelcrown bench --json

# Optional GPU compute benchmark (requires rebuilding with `--features gpu`; default builds omit wgpu)
cargo build --release -p sub-voxelcrown-cli --features gpu
sub-voxelcrown bench --gpu
sub-voxelcrown bench --gpu --json
```

### C99 FFI (`libsub_voxelcrown`)

Build the shared and static libraries:

```bash
cargo build --release -p sub-voxelcrown-ffi
```

Link via `pkg-config` or direct flags with strict C99 (`-std=c99 -Wall -Wextra -Werror -pedantic`):

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic \
    my_app.c $(pkg-config --cflags --libs sub-voxelcrown) -lm -o my_app
```

Minimal C99 flow (see [packaging/smoke_c_ffi.c](packaging/smoke_c_ffi.c) for the complete self-contained example):

```c
#include "sub_voxelcrown.h"

SubVoxelGrid *grid = NULL;
SubCanopyMetrics metrics;
SubCaliperEstimate caliper;
uint8_t *svc = NULL;
size_t svc_len = 0;

if (sub_voxelcrown_grid_from_points(points_xyz, point_count, 0.05f, &grid) == SUB_VOXELCROWN_OK) {
    size_t brick_count = 0;
    const uint64_t *raw_words = sub_voxelcrown_grid_brick_words(grid, &brick_count);
    sub_voxelcrown_compute_metrics(grid, points_xyz, point_count, &metrics);
    sub_voxelcrown_fit_caliper(points_xyz, point_count, 0.15f, 0.90f, &caliper);
    sub_voxelcrown_encode_svc1(grid, true, &svc, &svc_len);

    /* ... use raw_words[brick_idx * 8 + lz], metrics, caliper, svc ... */
    sub_voxelcrown_bytes_free(svc, svc_len);
    sub_voxelcrown_grid_free(grid);
}
```

### WebAssembly (`sub-voxelcrown-wasm`)

```bash
cargo check -p sub-voxelcrown-wasm --target wasm32-unknown-unknown
cargo check -p sub-voxelcrown-wgpu --target wasm32-unknown-unknown
```

Exported functions from `sub-voxelcrown-wasm`:

- `version() -> string`
- `decode_svc1_bricks(bytes: Uint8Array)` — returns `{ voxelSizeM, originXyzM, brickCount, occupiedVoxels, bboxBricks, brickCoords, brickCoordsU32, brickMasksU64, brickMasksU32 }` for instanced WebGL/WebGPU crown inspection
- `encode_svc1_from_xyz(points_xyz: Float32Array, voxel_size_m: number, compressed: boolean) -> Uint8Array`
- `compute_metrics_from_xyz(points_xyz: Float32Array, voxel_size_m: number)` — returns canopy effective volume, outer hull volume, porosity ratio, leaf wall area, canopy height, crown diameter, voxel size, and occupied voxel count (pass `0.0` for adaptive voxel size)

## Debian Packaging

`packaging/build-debs.sh` packages release build outputs into three Debian packages plus `SHA256SUMS` and verifies the ELF SONAME (`libsub_voxelcrown.so.0`):

- **`sub-voxelcrown`**: `/usr/bin/sub-voxelcrown`
- **`libsubvoxelcrown0`**: `/usr/lib/<multiarch>/libsub_voxelcrown.so.0` runtime shared library
- **`libsubvoxelcrown-dev`**: `/usr/include/sub_voxelcrown.h`, `libsub_voxelcrown.a`, unversioned `.so` symlink, and `sub-voxelcrown.pc`

```bash
cargo build --locked --release -p sub-voxelcrown-cli --bin sub-voxelcrown
cargo build --locked --release -p sub-voxelcrown-ffi
packaging/build-debs.sh --out-dir dist
```

## Accuracy & Performance Targets

Validated by `cargo test --locked --workspace` and `sub-voxelcrown bench` in CI:

| Metric | Target | Reference / Method |
|---|---|---|
| Effective Volume accuracy (`EV`) | `R² >= 0.96`, `RMSE <= 0.03 m³`, `>= 50%` over-estimation reduction vs convex hull | `PMC12670177` porous crown benchmark |
| Fast GICP registration | `< 3 mm` translation error (`<= 20` iterations) | `arXiv:2507.01912` dual-pass stem fusion |
| Trunk caliper fit | `<= 5.5 mm` RMSE across `0.06–0.18 m` trunks | `arXiv:2507.01912` RANSAC + Pratt/Taubin |
| Sky-View Factor (`SVF`) | `1.0` empty, `0.0` enclosed box, `0.48–0.52` half-wall | Fibonacci-hemisphere 3D DDA |
| Voxelization + `EV` throughput | `< 4 ms` per `25,000`-point tree (`0.05 m` voxels, single-core release) | `sub-voxelcrown bench` |
| 3D DDA raycast throughput | `>= 2M rays/s` single-ray; `>= 4M rays/s` 4-ray packet with bit-exact hit parity | `sub-voxelcrown bench` |
| Brick memory / wire footprint | `64 B/brick` raw; `<= 25 B/brick` compressed `SVC1` on porous foliage | `SVC1` bit-packed/rANS codec |
| WGSL GPU shader portability | 5/5 compute shaders pass `naga::valid::Capabilities::empty()` | `cargo test -p sub-voxelcrown-wgpu` |

### Verified `v0.4.0` Release Benchmarks (`linux-amd64`, `x86-64-v3` + PGO, AVX2 + `rayon`)

Measured via `sub-voxelcrown bench` in CI on `linux-amd64` (`v0.4.0` built with `target-cpu=x86-64-v3` and profile-guided optimization):

| Benchmark | `v0.1.0` | `v0.2.0` | `v0.3.0` | `v0.4.0` (PGO+v3) | Notes |
|---|---|---|---|---|---|
| Voxelization + `EV` median (25k pts, 0.05 m) | `1.726 ms` | `0.438 ms` | `0.384 ms` | `0.368 ms` | `2,717 trees/s`; `0.261 ms` vox, `0.100 ms` metrics, `0.650–0.741 ms` adaptive voxel |
| 3D DDA scalar (190 bricks) | `3.803 M rays/s` | `5.039 M rays/s` | `4.926 M rays/s` | `6.328 M rays/s` | Zero-allocation two-level bitmask DDA (up to `7.92 M rays/s` unloaded) |
| 3D DDA 4-ray packet (`raycast_dda_packet4`) | — | `5.577 M rays/s` | `6.636 M rays/s` | `7.020 M rays/s` | Bit-exact hit parity (`75,270 / 75,270`) with scalar DDA |
| Hemispherical SVF (`256` rays) | `0.0711 ms` | `0.0341 ms` | `0.0230 ms` | `0.0232 ms` | Fibonacci hemisphere |
| Side-row spray penetration (`64` rays) | — | `0.0449 ms` | `0.0349 ms` | `0.0307 ms` | Beer-Lambert attenuation + exit transmission |
| `SVC1` compressed footprint (190 bricks) | `3,730 B` (`19.63 B/brick`) | `3,730 B` (`19.63 B/brick`) | `3,730 B` (`19.63 B/brick`) | `3,730 B` (`19.63 B/brick`) | `0.575 ms` encode / `0.461 ms` decode (100% bit-exact) |
| Fast GICP registration | `37.753 ms` (13 iters) | `7.547 ms` (10 iters) | `5.385 ms` (10 iters) | `4.285 ms` (8 iters) | `0.272 mm` translation error (`< 3 mm` gate) |
| Cylindrical trunk caliper fit | `4.319 ms` | `0.242 ms` | `0.177 ms` | `0.182 ms` | `1.457 mm` RMSE (`<= 5.5 mm` gate) |
| Large plot (200k pts, 1,332 bricks) | — | `1.354 / 1.547 ms` | `1.983 / 1.409 ms` | `1.954 / 1.326 ms` | `20.14 B/brick` (`3.866 / 3.085 ms` enc/dec), `3.396 M rays/s` DDA |
| Parallel batch (`rayon`, 16-tree metrics) | — | `1.079 ms` | `1.359 ms` | `1.143 ms` | `13,994 trees/s`, deterministic output order |
| Parallel batch (`rayon`, `64×256` SVF) | — | `0.389 ms` (`42.1 M rays/s`) | `0.354 ms` (`46.3 M rays/s`) | `0.292 ms` (`56.1 M rays/s`) | Deterministic output order |

### Verified `v0.4.0` Portable GPU Compute Benchmarks (`sub-voxelcrown bench --gpu`)

Measured in headless `linux-amd64` CI on a Vulkan software rasterizer (`Mesa llvmpipe`, CPU device) via `--features gpu` with a single reused `GpuWorkspace` (discrete GPUs achieve substantially higher throughput):

| GPU Kernel | Workload | Median Latency | Throughput / Verification |
|---|---|---|---|
| `voxelize.wgsl` | 25k / 200k pts | `0.939 ms` / `4.470 ms` | `26.6 M pts/s` / `44.7 M pts/s` |
| `dda_raycast.wgsl` | 200k rays, 190 bricks | `15.907 ms` | `12.57 M rays/s` (`75,270 / 75,270` exact CPU hit parity) |
| `svf_hemisphere.wgsl` (64-lane WG) | `1×256` / `64×256` rays | `0.299 ms` / `1.030 ms` | `0.85 M rays/s` / `15.91 M rays/s` (`svf = 0.3811`) |
| `spray_penetration.wgsl` | `64` / `1,024` rays | `0.298 ms` / `0.360 ms` | Interception `0.717` / `0.718` |
| `canopy_neighbors.wgsl` | 190 / 1,332 bricks | `0.299 ms` / `0.344 ms` | `25,262` / `154,659` occupied voxels |

## License

MITNC-1.1. See [LICENSE](LICENSE).
