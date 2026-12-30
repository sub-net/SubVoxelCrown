//! Adaptive Canopy Effective Volume (`EV`) & Porosity estimator (`europepmc:PMC12670177`).
//!
//! Pure `#![no_std]` + `alloc` implementation:
//! - Spatial-hash accelerated mean nearest-neighbor adaptive voxel scale (`[0.02, 0.15]` m)
//! - Horizontal slice-wise 2D alpha-shape outer envelope derived directly from sparse `8x8x8`
//!   bitmask bricks (`P = 5 * voxel_size_m`, `alpha = 2.5 * P`, convex hull fallback for `< 4`
//!   points per slice)
//! - SWAR bitmask 6-neighbor interior vs boundary voxel classification with
//!   partial boundary occupancy weighting (`0.5` default)
//! - Projected Leaf Wall Area (`LWA`) onto a configurable vertical row plane

use alloc::vec;
use alloc::vec::Vec;

use crate::grid::SparseBrickGrid;

/// Minimum clamped adaptive voxel edge length in metres.
pub const MIN_ADAPTIVE_VOXEL_M: f32 = 0.02;

/// Maximum clamped adaptive voxel edge length in metres.
pub const MAX_ADAPTIVE_VOXEL_M: f32 = 0.15;

/// Default fallback voxel edge length in metres when fewer than 2 points are given.
pub const DEFAULT_VOXEL_SIZE_M: f32 = 0.05;

/// Partition edge multiplier relative to voxel size (`P = 5 * voxel_size_m`, PMC12670177).
pub const PARTITION_SCALE_MULT: f32 = 5.0;

const PARTITION_VOXELS: i32 = 5;
const COL_0_MASK: u64 = 0x0101_0101_0101_0101;
const COL_7_MASK: u64 = 0x8080_8080_8080_8080;

/// Exact local centroid `(dx, dy)` in `[0.5, 1.5]` for each non-empty `2x2` bitmask nibble:
/// bit0=(0,0), bit1=(1,0), bit2=(0,1), bit3=(1,1).
const NIBBLE_CENTROID_X: [f64; 16] = [
    0.0, 0.5, 1.5, 1.0, 0.5, 0.5, 1.0, 0.833_333_333_333_333_4, 1.5, 1.0, 1.5,
    1.166_666_666_666_666_7, 1.0, 0.833_333_333_333_333_4, 1.166_666_666_666_666_7, 1.0,
];
const NIBBLE_CENTROID_Y: [f64; 16] = [
    0.0, 0.5, 0.5, 0.5, 1.5, 1.0, 1.0, 0.833_333_333_333_333_4, 1.5, 1.0, 1.0,
    0.833_333_333_333_333_4, 1.5, 1.166_666_666_666_666_7, 1.166_666_666_666_666_7, 1.0,
];

/// Configuration for canopy effective volume and leaf wall area estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanopyConfig {
    /// Row azimuth angle in radians (`0.0` = row aligned along `+X` East axis).
    pub row_azimuth_rad: f32,
    /// Occupancy weight applied to boundary voxels (`< 6` occupied 6-neighbors),
    /// clamped to `[0.0, 1.0]` (`0.5` per PMC12670177).
    pub boundary_weight: f32,
    /// Alpha-shape radius multiplier relative to partition scale `P = 5 * voxel_size_m`
    /// (`2.5` by default).
    pub alpha_multiplier: f32,
}

impl Default for CanopyConfig {
    fn default() -> Self {
        Self {
            row_azimuth_rad: 0.0,
            boundary_weight: 0.5,
            alpha_multiplier: 2.5,
        }
    }
}

/// Adaptive canopy effective volume (`EV`), porosity, and geometric metrics (`PMC12670177`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CanopyMetrics {
    /// Effective solid canopy volume in `m^3` (porosity-adjusted and boundary-weighted).
    pub voxel_volume_m3: f32,
    /// Outer canopy envelope volume in `m^3` (slice-wise 2D alpha-shape / concave hull).
    pub hull_volume_m3: f32,
    /// Internal canopy porosity ratio in `0.0..=1.0`.
    pub porosity_ratio: f32,
    /// Projected leaf wall area in `m^2` onto the vertical row plane.
    pub leaf_wall_area_m2: f32,
    /// Total vertical canopy height in `m` (`z_max - z_min`).
    pub canopy_height_m: f32,
    /// Mean horizontal crown diameter in `m`.
    pub crown_diameter_m: f32,
    /// Voxel edge length in `m` used for the grid.
    pub voxel_size_m: f32,
    /// Total number of occupied voxels in the grid.
    pub occupied_voxels: u32,
}

#[inline(always)]
fn fast_floor_i32(x: f32) -> i32 {
    let i = x as i32;
    i - i32::from(x < (i as f32))
}

/// Estimate adaptive voxel size from the mean nearest-neighbor point distance `d_nn`,
/// clamped to `[0.02, 0.15]` m.
///
/// Uses an open-addressed 3D spatial hash grid so 25,000 points run in under 1 ms.
pub fn adaptive_voxel_size(points: &[[f32; 3]]) -> f32 {
    if points.len() < 2 {
        return DEFAULT_VOXEL_SIZE_M;
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut finite_count = 0usize;

    for p in points {
        if !(p[0] + p[1] + p[2]).is_finite() {
            continue;
        }
        finite_count += 1;
        if p[0] < min_x {
            min_x = p[0];
        }
        if p[1] < min_y {
            min_y = p[1];
        }
        if p[2] < min_z {
            min_z = p[2];
        }
        if p[0] > max_x {
            max_x = p[0];
        }
        if p[1] > max_y {
            max_y = p[1];
        }
        if p[2] > max_z {
            max_z = p[2];
        }
    }

    if finite_count < 2 {
        return DEFAULT_VOXEL_SIZE_M;
    }

    let dx = (max_x - min_x).max(1e-3);
    let dy = (max_y - min_y).max(1e-3);
    let dz = (max_z - min_z).max(1e-3);
    let approx_spacing = libm::cbrtf((dx * dy * dz) / (finite_count as f32));
    let cell = (approx_spacing * 0.75).clamp(MIN_ADAPTIVE_VOXEL_M, 0.16);
    let inv_cell = 1.0 / cell;

    // Open-addressed hash table mapping packed 3D cell key -> linked list head in `points`.
    let table_cap = (finite_count * 2).next_power_of_two().max(64);
    let mask = table_cap - 1;
    let mut keys = vec![u64::MAX; table_cap];
    let mut heads = vec![u32::MAX; table_cap];
    let mut next = vec![u32::MAX; points.len()];

    for (idx, p) in points.iter().enumerate() {
        if !(p[0] + p[1] + p[2]).is_finite() {
            continue;
        }
        let cx = fast_floor_i32((p[0] - min_x) * inv_cell);
        let cy = fast_floor_i32((p[1] - min_y) * inv_cell);
        let cz = fast_floor_i32((p[2] - min_z) * inv_cell);
        let key = pack_cell_key(cx, cy, cz);
        let mut slot = hash_u64(key) & mask;
        loop {
            let cur = keys[slot];
            if cur == u64::MAX {
                keys[slot] = key;
                heads[slot] = idx as u32;
                break;
            }
            if cur == key {
                next[idx] = heads[slot];
                heads[slot] = idx as u32;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }

    // Deterministically stride up to 2,048 query points across the full cloud.
    const MAX_QUERIES: usize = 2_048;
    let stride = (points.len() / MAX_QUERIES).max(1);
    let mut sum_dist = 0.0f64;
    let mut measured = 0usize;

    let mut q_idx = 0usize;
    while q_idx < points.len() {
        let p = points[q_idx];
        let origin_idx = q_idx;
        q_idx += stride;
        if !(p[0] + p[1] + p[2]).is_finite() {
            continue;
        }
        let cx = fast_floor_i32((p[0] - min_x) * inv_cell);
        let cy = fast_floor_i32((p[1] - min_y) * inv_cell);
        let cz = fast_floor_i32((p[2] - min_z) * inv_cell);

        let (mut best_d2, mut saw_dup) = search_neighbor_shell(
            points,
            &keys,
            &heads,
            &next,
            mask,
            origin_idx,
            p,
            cx,
            cy,
            cz,
            1,
        );

        if !best_d2.is_finite() && !saw_dup {
            let (d2_ring2, dup2) = search_neighbor_shell(
                points,
                &keys,
                &heads,
                &next,
                mask,
                origin_idx,
                p,
                cx,
                cy,
                cz,
                2,
            );
            best_d2 = d2_ring2;
            saw_dup = dup2;
        }

        if best_d2.is_finite() {
            sum_dist += f64::from(libm::sqrtf(best_d2));
            measured += 1;
        } else if saw_dup {
            sum_dist += f64::from(MIN_ADAPTIVE_VOXEL_M);
            measured += 1;
        } else {
            sum_dist += f64::from(MAX_ADAPTIVE_VOXEL_M);
            measured += 1;
        }
    }

    if measured == 0 {
        return DEFAULT_VOXEL_SIZE_M;
    }
    ((sum_dist / (measured as f64)) as f32).clamp(MIN_ADAPTIVE_VOXEL_M, MAX_ADAPTIVE_VOXEL_M)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn search_neighbor_shell(
    points: &[[f32; 3]],
    keys: &[u64],
    heads: &[u32],
    next: &[u32],
    mask: usize,
    origin_idx: usize,
    p: [f32; 3],
    cx: i32,
    cy: i32,
    cz: i32,
    radius: i32,
) -> (f32, bool) {
    let mut best_d2 = f32::INFINITY;
    let mut saw_dup = false;

    for oz in -radius..=radius {
        for oy in -radius..=radius {
            for ox in -radius..=radius {
                if radius > 1 && ox.abs().max(oy.abs()).max(oz.abs()) != radius {
                    continue;
                }
                let key = pack_cell_key(cx + ox, cy + oy, cz + oz);
                let mut slot = hash_u64(key) & mask;
                let mut head = u32::MAX;
                loop {
                    let cur = keys[slot];
                    if cur == u64::MAX {
                        break;
                    }
                    if cur == key {
                        head = heads[slot];
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
                let mut j = head;
                while j != u32::MAX {
                    let ju = j as usize;
                    if ju != origin_idx {
                        let q = points[ju];
                        let dx = p[0] - q[0];
                        let dy = p[1] - q[1];
                        let dz = p[2] - q[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 > 1e-12 {
                            if d2 < best_d2 {
                                best_d2 = d2;
                            }
                        } else {
                            saw_dup = true;
                        }
                    }
                    j = next[ju];
                }
            }
        }
    }

    (best_d2, saw_dup)
}

#[inline(always)]
fn pack_cell_key(cx: i32, cy: i32, cz: i32) -> u64 {
    const BIAS: i64 = 0x10_0000;
    const MASK21: u64 = 0x1F_FFFF;
    let ux = ((i64::from(cx) + BIAS) as u64) & MASK21;
    let uy = ((i64::from(cy) + BIAS) as u64) & MASK21;
    let uz = ((i64::from(cz) + BIAS) as u64) & MASK21;
    (ux << 42) | (uy << 21) | uz
}

#[inline(always)]
fn hash_u64(mut k: u64) -> usize {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    (k ^ (k >> 33)) as usize
}

/// Compute adaptive canopy effective volume and porosity metrics (`PMC12670177`)
/// using [`CanopyConfig::default`].
pub fn compute_canopy_metrics(grid: &SparseBrickGrid, points: &[[f32; 3]]) -> CanopyMetrics {
    compute_canopy_metrics_with_config(grid, points, &CanopyConfig::default())
}

/// Compute adaptive canopy effective volume and porosity metrics (`PMC12670177`)
/// with explicit configuration (row azimuth, boundary weight, alpha factor).
pub fn compute_canopy_metrics_with_config(
    grid: &SparseBrickGrid,
    points: &[[f32; 3]],
    cfg: &CanopyConfig,
) -> CanopyMetrics {
    let voxel_size_m = grid.voxel_size_m();
    let occupied_voxels = grid.occupied_voxels();

    if occupied_voxels == 0 {
        return CanopyMetrics {
            voxel_size_m,
            ..CanopyMetrics::default()
        };
    }

    // 1. SWAR 6-neighbor classification across all 8x8x8 bitmask bricks.
    let (interior_voxels, boundary_voxels) = count_interior_and_boundary_voxels(grid);
    let bw = f64::from(cfg.boundary_weight.clamp(0.0, 1.0));
    let v_f64 = f64::from(voxel_size_m);
    let voxel_vol_f64 = v_f64 * v_f64 * v_f64;
    let weighted_voxels = f64::from(interior_voxels) + bw * f64::from(boundary_voxels);
    let voxel_volume_m3 = (weighted_voxels * voxel_vol_f64) as f32;

    // 2. Canopy geometric extents (prefer raw finite points; fallback to occupied voxel centers).
    let (min_xyz, max_xyz) = compute_extents(grid, points);
    let canopy_height_m = (max_xyz[2] - min_xyz[2]).max(0.0);
    let crown_diameter_m =
        0.5 * ((max_xyz[0] - min_xyz[0]).max(0.0) + (max_xyz[1] - min_xyz[1]).max(0.0));

    // 3. Slice-wise 2D alpha-shape outer envelope directly from sparse 8x8x8 bitmask bricks
    //    (P = 5 * voxel_size_m, alpha = alpha_multiplier * P).
    let partition_m = PARTITION_SCALE_MULT * voxel_size_m;
    let alpha_m = cfg.alpha_multiplier.max(0.5) * partition_m;
    let raw_hull_m3 = slice_alpha_hull_volume_from_grid(grid, canopy_height_m, alpha_m);

    let hull_volume_m3 = raw_hull_m3.max(voxel_volume_m3);
    let porosity_ratio = if hull_volume_m3 > 1e-9 {
        (1.0 - voxel_volume_m3 / hull_volume_m3).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 4. Projected Leaf Wall Area (LWA) onto the row vertical plane.
    let leaf_wall_area_m2 = compute_leaf_wall_area(grid, cfg.row_azimuth_rad);

    CanopyMetrics {
        voxel_volume_m3,
        hull_volume_m3,
        porosity_ratio,
        leaf_wall_area_m2,
        canopy_height_m,
        crown_diameter_m,
        voxel_size_m,
        occupied_voxels,
    }
}

/// Compute horizontal slice-wise 2D convex hull volume of a point cloud in `m^3`.
///
/// Useful as the unadjusted convex-hull baseline when evaluating porosity-driven
/// volume over-estimation reduction (`PMC12670177`).
pub fn slice_convex_hull_volume(points: &[[f32; 3]], slice_thickness_m: f32) -> f32 {
    if points.len() < 3 || !slice_thickness_m.is_finite() || slice_thickness_m <= 0.0 {
        return 0.0;
    }

    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut valid = 0usize;
    for p in points {
        if (p[0] + p[1] + p[2]).is_finite() {
            valid += 1;
            if p[2] < min_z {
                min_z = p[2];
            }
            if p[2] > max_z {
                max_z = p[2];
            }
        }
    }
    if valid < 3 {
        return 0.0;
    }

    let height = (max_z - min_z).max(0.0);
    let n_slices = if height > 1e-6 {
        (libm::ceilf(height / slice_thickness_m) as usize).clamp(1, 2_048)
    } else {
        1
    };
    let dz = if height > 1e-6 {
        height / (n_slices as f32)
    } else {
        slice_thickness_m
    };

    let mut slices: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_slices];
    let inv_dz = 1.0 / dz;
    for p in points {
        if !(p[0] + p[1] + p[2]).is_finite() {
            continue;
        }
        let s = fast_floor_i32((p[2] - min_z) * inv_dz).clamp(0, (n_slices - 1) as i32) as usize;
        slices[s].push((f64::from(p[0]), f64::from(p[1])));
    }

    let mut vol = 0.0f64;
    for slice_pts in &mut slices {
        if slice_pts.len() >= 3 {
            vol += convex_hull_area_2d(slice_pts) * f64::from(dz);
        }
    }
    vol as f32
}

/// Bitwise SWAR classification of occupied voxels into interior (`6` occupied 6-neighbors)
/// and boundary (`< 6` occupied 6-neighbors), including exact cross-brick boundaries.
fn count_interior_and_boundary_voxels(grid: &SparseBrickGrid) -> (u32, u32) {
    let mut interior = 0u32;
    let mut boundary = 0u32;

    for (&coord, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
        let neg_x = coord
            .x
            .checked_sub(1)
            .and_then(|x| grid.get_brick_xyz(x, coord.y, coord.z));
        let pos_x = coord
            .x
            .checked_add(1)
            .and_then(|x| grid.get_brick_xyz(x, coord.y, coord.z));
        let neg_y = coord
            .y
            .checked_sub(1)
            .and_then(|y| grid.get_brick_xyz(coord.x, y, coord.z));
        let pos_y = coord
            .y
            .checked_add(1)
            .and_then(|y| grid.get_brick_xyz(coord.x, y, coord.z));
        let neg_z = coord
            .z
            .checked_sub(1)
            .and_then(|z| grid.get_brick_xyz(coord.x, coord.y, z));
        let pos_z = coord
            .z
            .checked_add(1)
            .and_then(|z| grid.get_brick_xyz(coord.x, coord.y, z));

        for lz in 0..8 {
            let s = brick.slices[lz];
            if s == 0 {
                continue;
            }
            let nx_ext = neg_x.map_or(0, |b| (b.slices[lz] >> 7) & COL_0_MASK);
            let has_nx = ((s << 1) & !COL_0_MASK) | nx_ext;

            let px_ext = pos_x.map_or(0, |b| (b.slices[lz] << 7) & COL_7_MASK);
            let has_px = ((s >> 1) & !COL_7_MASK) | px_ext;

            let ny_ext = neg_y.map_or(0, |b| b.slices[lz] >> 56);
            let has_ny = (s << 8) | ny_ext;

            let py_ext = pos_y.map_or(0, |b| b.slices[lz] << 56);
            let has_py = (s >> 8) | py_ext;

            let has_nz = if lz > 0 {
                brick.slices[lz - 1]
            } else {
                neg_z.map_or(0, |b| b.slices[7])
            };
            let has_pz = if lz < 7 {
                brick.slices[lz + 1]
            } else {
                pos_z.map_or(0, |b| b.slices[0])
            };

            let intr_mask = s & has_nx & has_px & has_ny & has_py & has_nz & has_pz;
            let occ = s.count_ones();
            let intr = intr_mask.count_ones();
            interior += intr;
            boundary += occ - intr;
        }
    }

    (interior, boundary)
}

fn compute_extents(grid: &SparseBrickGrid, points: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut found = false;

    for p in points {
        if !(p[0] + p[1] + p[2]).is_finite() {
            continue;
        }
        found = true;
        if p[0] < min_x {
            min_x = p[0];
        }
        if p[0] > max_x {
            max_x = p[0];
        }
        if p[1] < min_y {
            min_y = p[1];
        }
        if p[1] > max_y {
            max_y = p[1];
        }
        if p[2] < min_z {
            min_z = p[2];
        }
        if p[2] > max_z {
            max_z = p[2];
        }
    }

    if found {
        return ([min_x, min_y, min_z], [max_x, max_y, max_z]);
    }

    for [vx, vy, vz] in grid.iter_occupied_voxels() {
        let p = grid.voxel_to_world_center(vx, vy, vz);
        if p[0] < min_x {
            min_x = p[0];
        }
        if p[0] > max_x {
            max_x = p[0];
        }
        if p[1] < min_y {
            min_y = p[1];
        }
        if p[1] > max_y {
            max_y = p[1];
        }
        if p[2] < min_z {
            min_z = p[2];
        }
        if p[2] > max_z {
            max_z = p[2];
        }
    }
    ([min_x, min_y, min_z], [max_x, max_y, max_z])
}

fn compute_leaf_wall_area(grid: &SparseBrickGrid, row_azimuth_rad: f32) -> f32 {
    if grid.is_empty() {
        return 0.0;
    }
    let v = grid.voxel_size_m();
    let v2 = v * v;

    if row_azimuth_rad.abs() < 1e-5 {
        // Fast bitmask projection onto the (X, Z) vertical plane (collapsing Y within each brick).
        let mut cols: Vec<(i16, i16, [u8; 8])> = Vec::with_capacity(grid.brick_count());
        for (&c, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
            let mut x_masks = [0u8; 8];
            for (lz, slot) in x_masks.iter_mut().enumerate() {
                let mut m = brick.slices[lz];
                m |= m >> 32;
                m |= m >> 16;
                m |= m >> 8;
                *slot = (m & 0xFF) as u8;
            }
            cols.push((c.x, c.z, x_masks));
        }
        cols.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut total_cells = 0u32;
        let mut i = 0usize;
        while i < cols.len() {
            let (bx, bz, mut merged) = cols[i];
            i += 1;
            while i < cols.len() && cols[i].0 == bx && cols[i].1 == bz {
                for lz in 0..8 {
                    merged[lz] |= cols[i].2[lz];
                }
                i += 1;
            }
            for byte in merged {
                total_cells += byte.count_ones();
            }
        }
        return (total_cells as f32) * v2;
    }

    // General row azimuth: project occupied voxel centers onto (u = x*cos + y*sin, z).
    let cos_a = libm::cosf(row_azimuth_rad);
    let sin_a = libm::sinf(row_azimuth_rad);
    let inv_v = grid.inv_voxel_size();
    let mut cells: Vec<(i32, i32)> = Vec::with_capacity(grid.occupied_voxels() as usize);
    for [vx, vy, vz] in grid.iter_occupied_voxels() {
        let p = grid.voxel_to_world_center(vx, vy, vz);
        let u_idx = fast_floor_i32((p[0] * cos_a + p[1] * sin_a) * inv_v);
        cells.push((u_idx, vz));
    }
    cells.sort_unstable();
    cells.dedup();
    (cells.len() as f32) * v2
}

/// Integrate horizontal slice-wise 2D alpha-shape areas directly from `SparseBrickGrid`
/// `8x8x8` bitmasks (O(bricks) instead of O(points)).
fn slice_alpha_hull_volume_from_grid(
    grid: &SparseBrickGrid,
    canopy_height_m: f32,
    alpha_m: f32,
) -> f32 {
    if grid.is_empty() || grid.occupied_voxels() < 3 {
        return 0.0;
    }

    // Exact occupied Z voxel range from the sparse brick array.
    let mut min_vz = i32::MAX;
    let mut max_vz = i32::MIN;
    for (&c, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
        let base_z = i32::from(c.z) * 8;
        for (lz, &m) in brick.slices.iter().enumerate() {
            if m != 0 {
                let vz = base_z + lz as i32;
                if vz < min_vz {
                    min_vz = vz;
                }
                if vz > max_vz {
                    max_vz = vz;
                }
            }
        }
    }
    if min_vz > max_vz {
        return 0.0;
    }

    let z_span = max_vz - min_vz + 1;
    let n_slices = ((z_span + PARTITION_VOXELS - 1) / PARTITION_VOXELS).clamp(1, 2_048) as usize;
    let v = grid.voxel_size_m();
    let v_f64 = f64::from(v);
    let height_m = if canopy_height_m > 1e-6 {
        canopy_height_m
    } else {
        (z_span as f32) * v
    };
    let dz = f64::from(height_m) / (n_slices as f64);

    let bb = grid.bbox_bricks();
    let min_bx = i32::from(bb[0]);
    let min_by = i32::from(bb[1]);
    let nx_b = (i32::from(bb[3]) - min_bx + 1).max(1) as usize;
    let ny_b = (i32::from(bb[4]) - min_by + 1).max(1) as usize;
    let plane_bricks = nx_b.saturating_mul(ny_b);

    let alpha_vox = f64::from(alpha_m) / v_f64;
    let mut scratch = DelaunayScratch::new();
    let mut pts_2d: Vec<(f64, f64)> = Vec::with_capacity(128);
    let mut total_area_vox2 = 0.0f64;

    if plane_bricks <= 1_024 && n_slices.saturating_mul(plane_bricks) <= 65_536 {
        // Fast L1-resident dense 2D brick-mask projection per horizontal slice.
        let mut slice_masks = vec![0u64; n_slices * plane_bricks];
        for (&c, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
            let col_idx =
                ((i32::from(c.y) - min_by) as usize) * nx_b + ((i32::from(c.x) - min_bx) as usize);
            let base_z = i32::from(c.z) * 8;
            for (lz, &m) in brick.slices.iter().enumerate() {
                if m != 0 {
                    let s = (((base_z + lz as i32) - min_vz) / PARTITION_VOXELS)
                        .clamp(0, (n_slices - 1) as i32) as usize;
                    slice_masks[s * plane_bricks + col_idx] |= m;
                }
            }
        }

        // Coarse 4x4 (2x2-voxel) grid buffer for fast 2D boundary extraction when slice is dense.
        let coarse_w = nx_b * 4;
        let coarse_h = ny_b * 4;
        let mut coarse_occ: Vec<u8> = Vec::new();
        let use_coarse_4x4 = plane_bricks <= 64; // <= 8x8 bricks -> <= 32x32 = 1024 coarse cells

        for s in 0..n_slices {
            let plane = &slice_masks[s * plane_bricks..(s + 1) * plane_bricks];
            pts_2d.clear();
            extract_slice_points_dense(
                plane,
                nx_b,
                ny_b,
                use_coarse_4x4,
                coarse_w,
                coarse_h,
                &mut coarse_occ,
                &mut pts_2d,
            );

            let area_vox2 = if pts_2d.len() < 3 {
                0.0
            } else if pts_2d.len() < 4 {
                convex_hull_area_2d(&mut pts_2d)
            } else {
                alpha_shape_area_2d(&pts_2d, alpha_vox, 1e-5, &mut scratch)
            };
            total_area_vox2 += area_vox2;
        }
    } else {
        // Fallback for very wide sparse grids: collect per-slice occupied brick columns.
        let mut slice_cols: Vec<Vec<(i16, i16, u64)>> = vec![Vec::new(); n_slices];
        for (&c, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
            let base_z = i32::from(c.z) * 8;
            for (lz, &m) in brick.slices.iter().enumerate() {
                if m != 0 {
                    let s = (((base_z + lz as i32) - min_vz) / PARTITION_VOXELS)
                        .clamp(0, (n_slices - 1) as i32) as usize;
                    slice_cols[s].push((c.x, c.y, m));
                }
            }
        }
        for cols in &mut slice_cols {
            if cols.is_empty() {
                continue;
            }
            cols.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            pts_2d.clear();
            let mut i = 0usize;
            while i < cols.len() {
                let (bx, by, mut m) = cols[i];
                i += 1;
                while i < cols.len() && cols[i].0 == bx && cols[i].1 == by {
                    m |= cols[i].2;
                    i += 1;
                }
                if m != 0 {
                    let ox = f64::from(i32::from(bx) - min_bx) * 8.0;
                    let oy = f64::from(i32::from(by) - min_by) * 8.0;
                    push_quadrant_centroids(m, ox, oy, &mut pts_2d);
                }
            }
            let area_vox2 = if pts_2d.len() < 3 {
                0.0
            } else if pts_2d.len() < 4 {
                convex_hull_area_2d(&mut pts_2d)
            } else {
                alpha_shape_area_2d(&pts_2d, alpha_vox, 1e-5, &mut scratch)
            };
            total_area_vox2 += area_vox2;
        }
    }

    (total_area_vox2 * v_f64 * v_f64 * dz) as f32
}

/// Extract compact representative 2D points (in local voxel units) from a slice's dense
/// `nx_b x ny_b` array of `u64` (`8x8`) brick XY occupancy masks.
#[allow(clippy::too_many_arguments)]
fn extract_slice_points_dense(
    plane: &[u64],
    nx_b: usize,
    ny_b: usize,
    use_coarse_4x4: bool,
    coarse_w: usize,
    coarse_h: usize,
    coarse_occ: &mut Vec<u8>,
    out_pts: &mut Vec<(f64, f64)>,
) {
    let mut total_bits = 0u32;
    for &m in plane {
        total_bits += m.count_ones();
    }
    if total_bits < 3 {
        return;
    }

    // Small/sparse slice: emit exact individual occupied voxel centers.
    if total_bits <= 24 {
        for by in 0..ny_b {
            let oy = (by * 8) as f64;
            for bx in 0..nx_b {
                let mut m = plane[by * nx_b + bx];
                if m == 0 {
                    continue;
                }
                let ox = (bx * 8) as f64;
                while m != 0 {
                    let bit = m.trailing_zeros();
                    m &= m - 1;
                    let lx = (bit & 7) as f64;
                    let ly = (bit >> 3) as f64;
                    out_pts.push((ox + lx + 0.5, oy + ly + 0.5));
                }
            }
        }
        return;
    }

    if use_coarse_4x4 {
        // Fill 2x2-voxel coarse occupancy nibble map (4x4 cells per 8x8 brick),
        // then emit only coarse 2D boundary cells plus sparse interior anchors so
        // Delaunay input stays ~40-90 points per slice while keeping exact outer shape.
        coarse_occ.clear();
        coarse_occ.resize(coarse_w * coarse_h, 0);

        for by in 0..ny_b {
            for bx in 0..nx_b {
                let m = plane[by * nx_b + bx];
                if m == 0 {
                    continue;
                }
                for cy in 0..4usize {
                    let row_pair = m >> (cy * 16);
                    if (row_pair & 0xFFFF) == 0 {
                        continue;
                    }
                    let gy = by * 4 + cy;
                    let row_off = gy * coarse_w + bx * 4;
                    for cx in 0..4usize {
                        let sh = cx * 2;
                        let nibble =
                            (((row_pair >> sh) & 3) | (((row_pair >> (sh + 8)) & 3) << 2)) as u8;
                        coarse_occ[row_off + cx] = nibble;
                    }
                }
            }
        }

        for gy in 0..coarse_h {
            let row_off = gy * coarse_w;
            for gx in 0..coarse_w {
                let nibble = coarse_occ[row_off + gx];
                if nibble == 0 {
                    continue;
                }
                let is_interior = gx > 0
                    && gx + 1 < coarse_w
                    && gy > 0
                    && gy + 1 < coarse_h
                    && coarse_occ[row_off + gx - 1] != 0
                    && coarse_occ[row_off + gx + 1] != 0
                    && coarse_occ[row_off - coarse_w + gx] != 0
                    && coarse_occ[row_off + coarse_w + gx] != 0;

                // Keep every 2D boundary cell plus a sparse 4-cell checkerboard of interior
                // anchors so large solid interiors cannot exceed alpha radius.
                if !is_interior || ((gx & 3) == 1 && (gy & 3) == 1) {
                    let x = (gx * 2) as f64 + NIBBLE_CENTROID_X[nibble as usize];
                    let y = (gy * 2) as f64 + NIBBLE_CENTROID_Y[nibble as usize];
                    out_pts.push((x, y));
                }
            }
        }
    } else {
        // Larger horizontal footprints (> 64 bricks): 4x4-voxel quadrant centroids (<= 4 pts/brick).
        for by in 0..ny_b {
            let oy = (by * 8) as f64;
            for bx in 0..nx_b {
                let m = plane[by * nx_b + bx];
                if m != 0 {
                    push_quadrant_centroids(m, (bx * 8) as f64, oy, out_pts);
                }
            }
        }
    }
}

/// Emit up to 4 quadrant (`4x4` voxel) centroids for an `8x8` bitmask `m`.
fn push_quadrant_centroids(m: u64, ox: f64, oy: f64, out_pts: &mut Vec<(f64, f64)>) {
    const QUAD_MASKS: [(u64, f64, f64); 4] = [
        (0x0000_0000_0F0F_0F0F, 2.0, 2.0),
        (0x0000_0000_F0F0_F0F0, 6.0, 2.0),
        (0x0F0F_0F0F_0000_0000, 2.0, 6.0),
        (0xF0F0_F0F0_0000_0000, 6.0, 6.0),
    ];
    for &(qmask, cx, cy) in &QUAD_MASKS {
        if (m & qmask) != 0 {
            out_pts.push((ox + cx, oy + cy));
        }
    }
}

/// 2D convex hull area via Andrew's monotone chain + shoelace formula.
fn convex_hull_area_2d(pts: &mut [(f64, f64)]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut hull: Vec<(f64, f64)> = Vec::with_capacity(pts.len() * 2);
    for &p in pts.iter() {
        while hull.len() >= 2 && cross_2d(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower_len = hull.len();
    for &p in pts.iter().rev().skip(1) {
        while hull.len() > lower_len
            && cross_2d(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
        {
            hull.pop();
        }
        hull.push(p);
    }
    if hull.len() < 4 {
        return 0.0;
    }
    let mut area2 = 0.0f64;
    for w in hull.windows(2) {
        area2 += w[0].0 * w[1].1 - w[1].0 * w[0].1;
    }
    0.5 * area2.abs()
}

#[inline(always)]
fn cross_2d(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

#[derive(Clone, Copy)]
struct DelTri {
    a: usize,
    b: usize,
    c: usize,
    cx: f64,
    cy: f64,
    r_sq: f64,
}

/// Reusable scratch buffers for multi-slice 2D Delaunay triangulation (zero per-slice heap churn).
struct DelaunayScratch {
    pts: Vec<(f64, f64)>,
    open: Vec<DelTri>,
    complete: Vec<DelTri>,
    edges: Vec<(usize, usize)>,
}

impl DelaunayScratch {
    fn new() -> Self {
        Self {
            pts: Vec::with_capacity(128),
            open: Vec::with_capacity(64),
            complete: Vec::with_capacity(256),
            edges: Vec::with_capacity(64),
        }
    }
}

#[inline]
fn circumcircle_2d(p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)) -> Option<(f64, f64, f64)> {
    let ax = p1.0 - p0.0;
    let ay = p1.1 - p0.1;
    let bx = p2.0 - p0.0;
    let by = p2.1 - p0.1;
    let d = 2.0 * (ax * by - ay * bx);
    if d.abs() < 1e-18 {
        return None;
    }
    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let ux = (by * a2 - ay * b2) / d;
    let uy = (ax * b2 - bx * a2) / d;
    Some((p0.0 + ux, p0.1 + uy, ux * ux + uy * uy))
}

/// Exact 2D alpha-complex area via X-sorted sweepline Bowyer-Watson Delaunay triangulation.
///
/// Triangles with circumradius `<= alpha` form the 2D alpha-shape; falls back to the
/// full Delaunay (convex hull) area if `alpha` excludes all triangles.
fn alpha_shape_area_2d(
    raw_pts: &[(f64, f64)],
    alpha: f64,
    jitter_eps: f64,
    scratch: &mut DelaunayScratch,
) -> f64 {
    let n = raw_pts.len();
    if n < 3 {
        return 0.0;
    }

    scratch.pts.clear();
    scratch.open.clear();
    scratch.complete.clear();

    // Apply tiny deterministic perturbation to break grid cocircularities cleanly.
    for (i, &(x, y)) in raw_pts.iter().enumerate() {
        let h1 = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / 16_777_216.0 - 0.5;
        let h2 = ((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f64 / 16_777_216.0 - 0.5;
        scratch.pts.push((x + h1 * jitter_eps, y + h2 * jitter_eps));
    }
    scratch
        .pts
        .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in &scratch.pts {
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    }

    let dmax = (max_x - min_x).max(max_y - min_y);
    if dmax < 1e-9 {
        return 0.0;
    }
    let mid_x = 0.5 * (min_x + max_x);
    let mid_y = 0.5 * (min_y + max_y);

    // Super-triangle vertices at indices n, n+1, n+2.
    scratch.pts.push((mid_x - 20.0 * dmax, mid_y - dmax));
    scratch.pts.push((mid_x, mid_y + 20.0 * dmax));
    scratch.pts.push((mid_x + 20.0 * dmax, mid_y - dmax));

    let Some((scx, scy, sr2)) =
        circumcircle_2d(scratch.pts[n], scratch.pts[n + 1], scratch.pts[n + 2])
    else {
        return 0.0;
    };

    scratch.open.push(DelTri {
        a: n,
        b: n + 1,
        c: n + 2,
        cx: scx,
        cy: scy,
        r_sq: sr2,
    });

    for i in 0..n {
        let (px, py) = scratch.pts[i];
        scratch.edges.clear();

        let mut k = scratch.open.len();
        while k > 0 {
            k -= 1;
            let tri = scratch.open[k];
            let dx = px - tri.cx;
            if dx > 0.0 && dx * dx > tri.r_sq + 1e-12 {
                scratch.complete.push(tri);
                scratch.open.swap_remove(k);
                continue;
            }
            let dy = py - tri.cy;
            if dx * dx + dy * dy <= tri.r_sq + 1e-12 {
                scratch.edges.push(ordered_edge(tri.a, tri.b));
                scratch.edges.push(ordered_edge(tri.b, tri.c));
                scratch.edges.push(ordered_edge(tri.c, tri.a));
                scratch.open.swap_remove(k);
            }
        }

        scratch.edges.sort_unstable();
        let edge_len = scratch.edges.len();
        let mut e = 0usize;
        while e < edge_len {
            let cur = scratch.edges[e];
            if e + 1 < edge_len && scratch.edges[e + 1] == cur {
                e += 2;
                while e < edge_len && scratch.edges[e] == cur {
                    e += 1;
                }
            } else {
                if let Some((cx, cy, r_sq)) =
                    circumcircle_2d(scratch.pts[cur.0], scratch.pts[cur.1], scratch.pts[i])
                {
                    scratch.open.push(DelTri {
                        a: cur.0,
                        b: cur.1,
                        c: i,
                        cx,
                        cy,
                        r_sq,
                    });
                }
                e += 1;
            }
        }
    }

    scratch.complete.extend_from_slice(&scratch.open);

    let alpha_sq = alpha * alpha;
    let mut alpha_area = 0.0f64;
    let mut hull_area = 0.0f64;

    for tri in &scratch.complete {
        if tri.a >= n || tri.b >= n || tri.c >= n {
            continue;
        }
        let area = 0.5
            * cross_2d(scratch.pts[tri.a], scratch.pts[tri.b], scratch.pts[tri.c]).abs();
        hull_area += area;
        if tri.r_sq <= alpha_sq {
            alpha_area += area;
        }
    }

    if alpha_area > 0.0 {
        alpha_area
    } else {
        hull_area
    }
}

#[inline(always)]
fn ordered_edge(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}
