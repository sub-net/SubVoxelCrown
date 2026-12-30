//! Adaptive Canopy Effective Volume (`EV`) & Porosity estimator (`europepmc:PMC12670177`).
//!
//! Pure `#![no_std]` + `alloc` implementation:
//! - Spatial-hash accelerated mean nearest-neighbor adaptive voxel scale (`[0.02, 0.15]` m)
//! - Horizontal slice-wise 2D alpha-shape outer envelope (`P = 5 * voxel_size_m`,
//!   `alpha = 2.5 * P`, convex hull fallback for `< 4` points per slice)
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

const COL_0_MASK: u64 = 0x0101_0101_0101_0101;
const COL_7_MASK: u64 = 0x8080_8080_8080_8080;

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
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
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
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        let cx = libm::floorf((p[0] - min_x) * inv_cell) as i32;
        let cy = libm::floorf((p[1] - min_y) * inv_cell) as i32;
        let cz = libm::floorf((p[2] - min_z) * inv_cell) as i32;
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
        q_idx += stride;
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        let cx = libm::floorf((p[0] - min_x) * inv_cell) as i32;
        let cy = libm::floorf((p[1] - min_y) * inv_cell) as i32;
        let cz = libm::floorf((p[2] - min_z) * inv_cell) as i32;
        let origin_idx = q_idx - stride;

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
    let (min_xyz, max_xyz, has_points) = compute_extents(grid, points);
    let canopy_height_m = (max_xyz[2] - min_xyz[2]).max(0.0);
    let crown_diameter_m =
        0.5 * ((max_xyz[0] - min_xyz[0]).max(0.0) + (max_xyz[1] - min_xyz[1]).max(0.0));

    // 3. Slice-wise 2D alpha-shape outer envelope volume (P = 5 * voxel_size_m, alpha = 2.5 * P).
    let partition_m = PARTITION_SCALE_MULT * voxel_size_m;
    let alpha_m = cfg.alpha_multiplier.max(0.5) * partition_m;
    let raw_hull_m3 = if has_points {
        slice_alpha_hull_volume_from_points(points, min_xyz, max_xyz, partition_m, alpha_m, voxel_size_m)
    } else {
        let centers: Vec<[f32; 3]> = grid
            .iter_occupied_voxels()
            .map(|[vx, vy, vz]| grid.voxel_to_world_center(vx, vy, vz))
            .collect();
        slice_alpha_hull_volume_from_points(
            &centers,
            min_xyz,
            max_xyz,
            partition_m,
            alpha_m,
            voxel_size_m,
        )
    };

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
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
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
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        let s = (libm::floorf((p[2] - min_z) * inv_dz) as isize).clamp(0, (n_slices - 1) as isize)
            as usize;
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

fn compute_extents(grid: &SparseBrickGrid, points: &[[f32; 3]]) -> ([f32; 3], [f32; 3], bool) {
    let mut min_xyz = [f32::INFINITY; 3];
    let mut max_xyz = [f32::NEG_INFINITY; 3];
    let mut found = false;

    for p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        found = true;
        for a in 0..3 {
            if p[a] < min_xyz[a] {
                min_xyz[a] = p[a];
            }
            if p[a] > max_xyz[a] {
                max_xyz[a] = p[a];
            }
        }
    }

    if found {
        return (min_xyz, max_xyz, true);
    }

    for [vx, vy, vz] in grid.iter_occupied_voxels() {
        let p = grid.voxel_to_world_center(vx, vy, vz);
        for a in 0..3 {
            if p[a] < min_xyz[a] {
                min_xyz[a] = p[a];
            }
            if p[a] > max_xyz[a] {
                max_xyz[a] = p[a];
            }
        }
    }
    (min_xyz, max_xyz, false)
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
        let u_idx = libm::floorf((p[0] * cos_a + p[1] * sin_a) * inv_v) as i32;
        cells.push((u_idx, vz));
    }
    cells.sort_unstable();
    cells.dedup();
    (cells.len() as f32) * v2
}

/// Integrate horizontal slice-wise 2D alpha-shape areas across canopy height.
fn slice_alpha_hull_volume_from_points(
    points: &[[f32; 3]],
    min_xyz: [f32; 3],
    max_xyz: [f32; 3],
    slice_thickness_m: f32,
    alpha_m: f32,
    voxel_size_m: f32,
) -> f32 {
    let height = (max_xyz[2] - min_xyz[2]).max(0.0);
    if height <= 1e-6 || points.len() < 3 {
        return 0.0;
    }

    let n_slices = (libm::ceilf(height / slice_thickness_m) as usize).clamp(1, 2_048);
    let dz = height / (n_slices as f32);
    let inv_dz = 1.0 / dz;

    let span_xy = (max_xyz[0] - min_xyz[0]).max(max_xyz[1] - min_xyz[1]).max(voxel_size_m);
    // Bound 2D deduplication cell so each slice stays <= ~600 unique points even on large trees.
    let quant = (voxel_size_m * 1.5).max(span_xy / 32.0);
    let inv_quant = 1.0 / quant;

    let mut slice_cells: Vec<Vec<(i32, i32, f32, f32)>> = vec![Vec::new(); n_slices];
    for p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        let s = (libm::floorf((p[2] - min_xyz[2]) * inv_dz) as isize)
            .clamp(0, (n_slices - 1) as isize) as usize;
        let qx = libm::floorf((p[0] - min_xyz[0]) * inv_quant) as i32;
        let qy = libm::floorf((p[1] - min_xyz[1]) * inv_quant) as i32;
        slice_cells[s].push((qx, qy, p[0], p[1]));
    }

    let mut total_vol = 0.0f64;
    let mut pts_2d: Vec<(f64, f64)> = Vec::new();
    let alpha_f64 = f64::from(alpha_m);
    let eps = f64::from(voxel_size_m) * 1e-5;

    for raw in &mut slice_cells {
        if raw.len() < 3 {
            continue;
        }
        raw.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        pts_2d.clear();
        let mut i = 0usize;
        while i < raw.len() {
            let (qx, qy, mut sx, mut sy) = (raw[i].0, raw[i].1, f64::from(raw[i].2), f64::from(raw[i].3));
            let mut cnt = 1.0f64;
            i += 1;
            while i < raw.len() && raw[i].0 == qx && raw[i].1 == qy {
                sx += f64::from(raw[i].2);
                sy += f64::from(raw[i].3);
                cnt += 1.0;
                i += 1;
            }
            pts_2d.push((sx / cnt, sy / cnt));
        }

        let area = if pts_2d.len() < 4 {
            convex_hull_area_2d(&mut pts_2d)
        } else {
            alpha_shape_area_2d(&pts_2d, alpha_f64, eps)
        };
        total_vol += area * f64::from(dz);
    }

    total_vol as f32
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
fn alpha_shape_area_2d(raw_pts: &[(f64, f64)], alpha: f64, jitter_eps: f64) -> f64 {
    let n = raw_pts.len();
    if n < 3 {
        return 0.0;
    }

    // Apply tiny deterministic perturbation to break grid cocircularities cleanly.
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n + 3);
    for (i, &(x, y)) in raw_pts.iter().enumerate() {
        let h1 = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / 16_777_216.0 - 0.5;
        let h2 = ((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f64 / 16_777_216.0 - 0.5;
        pts.push((x + h1 * jitter_eps, y + h2 * jitter_eps));
    }
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in &pts {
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
    pts.push((mid_x - 20.0 * dmax, mid_y - dmax));
    pts.push((mid_x, mid_y + 20.0 * dmax));
    pts.push((mid_x + 20.0 * dmax, mid_y - dmax));

    let Some((scx, scy, sr2)) = circumcircle_2d(pts[n], pts[n + 1], pts[n + 2]) else {
        return 0.0;
    };

    let mut open: Vec<DelTri> = Vec::with_capacity(64);
    let mut complete: Vec<DelTri> = Vec::with_capacity(n * 2);
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(64);

    open.push(DelTri {
        a: n,
        b: n + 1,
        c: n + 2,
        cx: scx,
        cy: scy,
        r_sq: sr2,
    });

    for i in 0..n {
        let (px, py) = pts[i];
        edges.clear();

        let mut k = open.len();
        while k > 0 {
            k -= 1;
            let tri = open[k];
            let dx = px - tri.cx;
            if dx > 0.0 && dx * dx > tri.r_sq + 1e-12 {
                complete.push(tri);
                open.swap_remove(k);
                continue;
            }
            let dy = py - tri.cy;
            if dx * dx + dy * dy <= tri.r_sq + 1e-12 {
                edges.push(ordered_edge(tri.a, tri.b));
                edges.push(ordered_edge(tri.b, tri.c));
                edges.push(ordered_edge(tri.c, tri.a));
                open.swap_remove(k);
            }
        }

        edges.sort_unstable();
        let mut e = 0usize;
        while e < edges.len() {
            let cur = edges[e];
            if e + 1 < edges.len() && edges[e + 1] == cur {
                e += 2;
                while e < edges.len() && edges[e] == cur {
                    e += 1;
                }
            } else {
                if let Some((cx, cy, r_sq)) = circumcircle_2d(pts[cur.0], pts[cur.1], pts[i]) {
                    open.push(DelTri {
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

    complete.extend_from_slice(&open);

    let alpha_sq = alpha * alpha;
    let mut alpha_area = 0.0f64;
    let mut hull_area = 0.0f64;

    for tri in &complete {
        if tri.a >= n || tri.b >= n || tri.c >= n {
            continue;
        }
        let area = 0.5 * cross_2d(pts[tri.a], pts[tri.b], pts[tri.c]).abs();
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
