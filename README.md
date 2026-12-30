# SubVoxelCrown

**SubVoxelCrown** is a pure-Rust `#![no_std]` + `alloc` sparse `8×8×8` bitmask (`[u64; 8]`) 3D canopy voxelizer, adaptive effective-volume and porosity estimator, Fast GICP trunk-caliper fitter, and two-level 3D Amanatides-Woo DDA raycaster for Sky-View Factor (SVF) and variable-rate spray penetration analysis.

- **Canonical repository:** <https://git.exil.es/algo/SubVoxelCrown>
- **License:** MIT — see [LICENSE](LICENSE)

## Crates

| Crate | Artifact | Purpose |
|---|---|---|
| `sub-voxelcrown-core` | `sub_voxelcrown_core` | `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` sparse `8×8×8` bitmask voxel grid, `SVC1` wire codec, adaptive Canopy Effective Volume (`EV`) estimator, Fast GICP registration, trunk caliper fitter, 3D DDA raycaster, and variable-rate `L/ha` spray mapper. |
| `sub-voxelcrown-cli` | `sub-voxelcrown` | Command-line interface (`voxelize`, `metrics`, `caliper`, `raycast`, `spray-map`, `bench`). |
| `sub-voxelcrown-ffi` | `libsub_voxelcrown` | Panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`), header `include/sub_voxelcrown.h`, ELF SONAME `libsub_voxelcrown.so.0`, and `sub-voxelcrown.pc` pkg-config metadata. |
| `sub-voxelcrown-wasm` | `sub_voxelcrown_wasm` | `wasm-bindgen` bindings for browser-side `SVC1` brick decoding and canopy metrics inspection. |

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
  Brick Masks:  [[u64; 8]] * brick_count (64 B/brick raw, or entropy-coded when compressed)
```

The decoder strictly validates magic, version, CRC32C, positive finite `voxel_size_m`, finite origin, buffer length bounds against `brick_count`, strict Morton ordering (rejecting unsorted or duplicate coordinates), and exact `occupied_voxels` parity.

## Algorithms & Scientific References

1. **Adaptive Canopy Effective Volume (`EV`) & Porosity Coefficient**
   - **Reference:** Ma, Wang, Ma & Jiang (2025), *Calculation method of canopy effective volume for fruit tree based on LiDAR point cloud data*, *Frontiers in Plant Science*, DOI `10.3389/fpls.2025.1679027` (`PMC12670177`).
   - **Method:** Estimates adaptive voxel edge length `voxel_size_m = clamp(d_nn, 0.02, 0.15)` m from canopy nearest-neighbor spacing, sets macro-partition scale `P = 5 * voxel_size_m`, integrates horizontal slice-wise 2D alpha-shape outer envelopes (`alpha = 2.5 * P`, falling back to 2D convex hull for `< 4` points per slice), and removes internal air voids via sparse `8×8×8` occupancy with boundary-voxel partial occupancy weighting (`0.5` weight for surface voxels with `< 6` occupied 6-neighbors).
   - **Outputs:** `voxel_volume_m3` (effective solid volume), `hull_volume_m3`, `porosity_ratio`, `leaf_wall_area_m2`, `canopy_height_m`, `crown_diameter_m`.

2. **Fast GICP Multi-Temporal Registration & Cylindrical Trunk Caliper**
   - **Reference:** Fast Generalized ICP dormant-to-canopy LiDAR fusion & trunk caliper estimation (`arXiv:2507.01912`, 2025).
   - **Method:** Isolates the stem band (`z in [z_ground + 0.15 m, z_ground + 0.90 m]` by default), computes regularized per-point `3×3` local covariances with eigenvalues clamped to `(epsilon, 1.0, 1.0)` along the surface normal, and solves Gauss-Newton `SE(3)` updates in pure `#![no_std]` Rust (`6×6` damped Cholesky / LDL^T). Horizontal stem slices (every `0.05 m`) are fitted via deterministic RANSAC + Pratt/Taubin algebraic circle fitting, taking the median diameter across valid slices.

3. **Two-Level 3D Bitmask DDA Raycaster (SVF & Spray Penetration)**
   - Traverses coarse brick coordinates `(bx, by, bz)` via hash/Morton lookup and steps local `8×8×8` bitmasks with empty Z-slice fast-skip (`brick.slices[lz] == 0`), allocating zero heap memory per ray.
   - **Sky-View Factor (`compute_svf`):** Casts deterministic Fibonacci-hemisphere rays upward from a query point to compute visible sky fraction in `[0.0, 1.0]`.
   - **Nozzle Spray Penetration & Variable-Rate Prescription (`compute_spray_penetration`, `compute_spray_map`):** Models side-row nozzle fan attenuation (Beer-Lambert optical depth, first-hit depth, exit transmission) and maps tree effective volume and porosity to variable-rate dosage in `L/ha` with automatic `0.0 L/ha` shutoff over empty canopy gaps:
     `dose_l_ha = clamp(base_l_ha * (effective_volume_m3 / ref_volume_m3) * (1.0 - alpha_void * porosity_ratio), min_l_ha, max_l_ha)`.

## Usage

### Rust (`sub-voxelcrown-core`)

`sub-voxelcrown-core` compiles with `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`, including on `wasm32-unknown-unknown` and `x86_64-unknown-none`.

```rust
use sub_voxelcrown_core::{
    adaptive_voxel_size, compute_canopy_metrics, compute_svf, decode_svc1, encode_svc1,
    fit_trunk_caliper, raycast_dda, SparseBrickGrid,
};

let voxel_size_m = adaptive_voxel_size(&points);
let grid = SparseBrickGrid::from_points(&points, voxel_size_m)?;
let metrics = compute_canopy_metrics(&grid, &points);
let caliper = fit_trunk_caliper(&points, 0.15, 0.90)?;

// Zero-copy 64-byte [u64; 8] brick slice access
let bricks = grid.bricks();

// Compact SVC1 wire round-trip
let bytes = encode_svc1(&grid, true)?;
let restored = decode_svc1(&bytes)?;

// 3D bitmask DDA raycast & hemispherical Sky-View Factor
let hit = raycast_dda(&restored, [-2.5, 0.0, 1.8], [1.0, 0.0, 0.0], 10.0);
let svf = compute_svf(&restored, [0.0, 0.0, 0.5], 256);
```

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

# Run deterministic performance benchmarks
sub-voxelcrown bench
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
```

Exported functions:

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
| 3D DDA raycast throughput | `>= 2M rays/s` through a `200`-brick crown (single-core release) | `sub-voxelcrown bench` |
| Brick memory / wire footprint | `64 B/brick` raw; `<= 25 B/brick` compressed `SVC1` on porous foliage | `SVC1` bit-packed/entropy codec |

## License

MIT. See [LICENSE](LICENSE).
