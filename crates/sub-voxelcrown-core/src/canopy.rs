//! Adaptive Canopy Effective Volume (`EV`) & Porosity estimator (`europepmc:PMC12670177`).
//!
//! Pure `#![no_std]` + `alloc` implementation:
//! - SIMD-accelerated dense local 3D cell grid (CSR + SoA) / spatial-hash mean nearest-neighbor
//!   adaptive voxel scale (`[0.02, 0.15]` m) with exact 0-shell -> 1-shell cell-face pruning
//! - Horizontal slice-wise 2D alpha-shape outer envelope derived directly from sparse `8x8x8`
//!   bitmask bricks (`P = 5 * voxel_size_m`, `alpha = 2.5 * P`, convex hull fallback for `< 4`
//!   points per slice) with SoA 4-wide Bowyer-Watson circumcircle scanning
//! - Zero-branch SWAR bitmask 6-neighbor interior vs boundary voxel classification with
//!   partial boundary occupancy weighting (`0.5` default)
//! - Zero-alloc bitwise projected Leaf Wall Area (`LWA`) onto a configurable vertical row plane

use alloc::vec;
use alloc::vec::Vec;

use crate::brick::Brick64;
use crate::grid::{DenseLutRef, SparseBrickGrid};
use crate::math::{cbrt_f32, ceil_f32, sin_cos_f32, sqrt_f32};
use crate::simd::{
    min_dist_sq_soa, min_dist_sq_soa_excluding, minmax_bounds_f32, quantize_chunk8_f32,
};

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
const ZERO_SLICES: [u64; 8] = [0u64; 8];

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

/// Fast SIMD-backed min/max scan over `points` returning `(min_xyz, max_xyz, finite_count, all_finite)`.
#[inline]
fn scan_points_bounds(points: &[[f32; 3]]) -> ([f32; 3], [f32; 3], usize, bool) {
    if points.is_empty() {
        return ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0, true);
    }

    if let Some((min_xyz, max_xyz)) = minmax_bounds_f32(points) {
        return (min_xyz, max_xyz, points.len(), true);
    }

    // Exact fallback when at least one coordinate is NaN or ±Inf.
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut cnt = 0usize;
    for p in points {
        if !(p[0] + p[1] + p[2]).is_finite() {
            continue;
        }
        cnt += 1;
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
    ([min_x, min_y, min_z], [max_x, max_y, max_z], cnt, false)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn update_nn_from_cell(
    px: f32,
    py: f32,
    pz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    skip: Option<usize>,
    best_d2: &mut f32,
    saw_dup: &mut bool,
) {
    let (d2, _) = match skip {
        Some(s) => min_dist_sq_soa_excluding(px, py, pz, xs, ys, zs, s),
        None => min_dist_sq_soa(px, py, pz, xs, ys, zs),
    };
    if d2 > 1e-12 {
        if d2 < *best_d2 {
            *best_d2 = d2;
        }
    } else if d2.is_finite() {
        // Exact or near-duplicate point in cell: fallback scalar scan to preserve strict d2 > 1e-12.
        *saw_dup = true;
        let mut local_best = *best_d2;
        for idx in 0..xs.len() {
            if Some(idx) == skip {
                continue;
            }
            let dx = px - xs[idx];
            let dy = py - ys[idx];
            let dz = pz - zs[idx];
            let cand = dx * dx + dy * dy + dz * dz;
            if cand > 1e-12 && cand < local_best {
                local_best = cand;
            }
        }
        *best_d2 = local_best;
    }
}

/// Estimate adaptive voxel size from the mean nearest-neighbor point distance `d_nn`,
/// clamped to `[0.02, 0.15]` m.
///
/// Uses a SIMD-quantized dense 3D CSR + SoA cell grid when `ncx * ncy * ncz <= 65_534`,
/// with exact 0-shell -> 1-shell cell-face lower-bound pruning and SIMD leaf scans,
/// falling back to an open-addressed 3D spatial hash grid for very wide point clouds.
pub fn adaptive_voxel_size(points: &[[f32; 3]]) -> f32 {
    if points.len() < 2 {
        return DEFAULT_VOXEL_SIZE_M;
    }

    let ([min_x, min_y, min_z], [max_x, max_y, max_z], finite_count, all_finite) =
        scan_points_bounds(points);

    if finite_count < 2 {
        return DEFAULT_VOXEL_SIZE_M;
    }

    let dx = (max_x - min_x).max(1e-3);
    let dy = (max_y - min_y).max(1e-3);
    let dz = (max_z - min_z).max(1e-3);
    let approx_spacing = cbrt_f32((dx * dy * dz) / (finite_count as f32));
    let cell = (approx_spacing * 1.25).clamp(MIN_ADAPTIVE_VOXEL_M, 0.20);
    let inv_cell = 1.0 / cell;

    // For large clouds (> 2,048 pts), sample 1,024 deterministic stratified query points
    // against the FULL point cloud (< 0.5% standard error on mean d_nn).
    const LARGE_CLOUD_THRESHOLD: usize = 2_048;
    const LARGE_CLOUD_QUERIES: usize = 1_024;
    const MAX_DENSE_CELLS: usize = 65_534; // Reserve u16::MAX as skipped-point sentinel.

    let stride = if points.len() > LARGE_CLOUD_THRESHOLD {
        (points.len() / LARGE_CLOUD_QUERIES).max(1)
    } else {
        1
    };

    let ncx = (fast_floor_i32((max_x - min_x) * inv_cell) + 1).max(1) as usize;
    let ncy = (fast_floor_i32((max_y - min_y) * inv_cell) + 1).max(1) as usize;
    let ncz = (fast_floor_i32((max_z - min_z) * inv_cell) + 1).max(1) as usize;

    if let Some(dense_len) = ncx
        .checked_mul(ncy)
        .and_then(|xy| xy.checked_mul(ncz))
        .filter(|&len| len <= MAX_DENSE_CELLS)
    {
        let stride_z = ncx * ncy;
        let max_cx = (ncx - 1) as i32;
        let max_cy = (ncy - 1) as i32;
        let max_cz = (ncz - 1) as i32;
        let mut counts = vec![0u32; dense_len + 1];
        let mut cell_of = vec![u16::MAX; points.len()];

        if all_finite {
            let origin = [min_x, min_y, min_z];
            let chunks = points.chunks_exact(8);
            let rem = chunks.remainder();
            let mut base = 0usize;
            for chunk in chunks {
                let arr: &[[f32; 3]; 8] = chunk.try_into().expect("chunks_exact(8)");
                let (cxs, cys, czs) = quantize_chunk8_f32(arr, origin, inv_cell);
                for k in 0..8 {
                    let cx = cxs[k].clamp(0, max_cx) as usize;
                    let cy = cys[k].clamp(0, max_cy) as usize;
                    let cz = czs[k].clamp(0, max_cz) as usize;
                    let slot = cz * stride_z + cy * ncx + cx;
                    cell_of[base + k] = slot as u16;
                    counts[slot + 1] += 1;
                }
                base += 8;
            }
            for (k, p) in rem.iter().enumerate() {
                let cx = fast_floor_i32((p[0] - min_x) * inv_cell).clamp(0, max_cx) as usize;
                let cy = fast_floor_i32((p[1] - min_y) * inv_cell).clamp(0, max_cy) as usize;
                let cz = fast_floor_i32((p[2] - min_z) * inv_cell).clamp(0, max_cz) as usize;
                let slot = cz * stride_z + cy * ncx + cx;
                cell_of[base + k] = slot as u16;
                counts[slot + 1] += 1;
            }
        } else {
            for (idx, p) in points.iter().enumerate() {
                if !(p[0] + p[1] + p[2]).is_finite() {
                    continue;
                }
                let cx = fast_floor_i32((p[0] - min_x) * inv_cell).clamp(0, max_cx) as usize;
                let cy = fast_floor_i32((p[1] - min_y) * inv_cell).clamp(0, max_cy) as usize;
                let cz = fast_floor_i32((p[2] - min_z) * inv_cell).clamp(0, max_cz) as usize;
                let slot = cz * stride_z + cy * ncx + cx;
                cell_of[idx] = slot as u16;
                counts[slot + 1] += 1;
            }
        }

        // Prefix sum -> CSR cell offsets.
        for s in 1..=dense_len {
            counts[s] += counts[s - 1];
        }
        let offsets = counts;
        let mut write_pos = offsets[..dense_len].to_vec();

        let mut xs = vec![0.0f32; finite_count];
        let mut ys = vec![0.0f32; finite_count];
        let mut zs = vec![0.0f32; finite_count];
        let mut queries: Vec<(u32, u16)> = Vec::with_capacity((points.len() / stride) + 2);
        let mut next_q = 0usize;

        for (idx, (&p, &slot_u16)) in points.iter().zip(cell_of.iter()).enumerate() {
            let is_q = idx == next_q;
            if is_q {
                next_q += stride;
            }
            if slot_u16 == u16::MAX {
                continue;
            }
            let slot = usize::from(slot_u16);
            let dst = write_pos[slot] as usize;
            write_pos[slot] = (dst + 1) as u32;
            xs[dst] = p[0];
            ys[dst] = p[1];
            zs[dst] = p[2];
            if is_q {
                queries.push((dst as u32, slot_u16));
            }
        }

        let face_eps = 1e-4 * cell;
        let mut sum_dist = 0.0f64;
        let mut measured = 0usize;

        for &(self_pos_u32, slot_u16) in &queries {
            let self_pos = self_pos_u32 as usize;
            let slot = usize::from(slot_u16);
            let px = xs[self_pos];
            let py = ys[self_pos];
            let pz = zs[self_pos];

            let cz = slot / stride_z;
            let rem = slot - cz * stride_z;
            let cy = rem / ncx;
            let cx = rem - cy * ncx;

            let mut best_d2 = f32::INFINITY;
            let mut saw_dup = false;

            // 0-shell (own cell): establishes tight upper bound for exact neighbor-cell pruning.
            let c_start = offsets[slot] as usize;
            let c_end = offsets[slot + 1] as usize;
            if c_end - c_start > 1 {
                update_nn_from_cell(
                    px,
                    py,
                    pz,
                    &xs[c_start..c_end],
                    &ys[c_start..c_end],
                    &zs[c_start..c_end],
                    Some(self_pos - c_start),
                    &mut best_d2,
                    &mut saw_dup,
                );
            }

            // 1-shell with exact conservative cell-face distance lower-bound pruning.
            let cell_x0 = min_x + (cx as f32) * cell;
            let cell_y0 = min_y + (cy as f32) * cell;
            let cell_z0 = min_z + (cz as f32) * cell;
            let dx_lo = (px - cell_x0 - face_eps).max(0.0);
            let dx_hi = ((cell_x0 + cell) - px - face_eps).max(0.0);
            let dy_lo = (py - cell_y0 - face_eps).max(0.0);
            let dy_hi = ((cell_y0 + cell) - py - face_eps).max(0.0);
            let dz_lo = (pz - cell_z0 - face_eps).max(0.0);
            let dz_hi = ((cell_z0 + cell) - pz - face_eps).max(0.0);

            let z_lo = cz.saturating_sub(1);
            let z_hi = (cz + 1).min(ncz - 1);
            let y_lo = cy.saturating_sub(1);
            let y_hi = (cy + 1).min(ncy - 1);
            let x_lo = cx.saturating_sub(1);
            let x_hi = (cx + 1).min(ncx - 1);

            for z in z_lo..=z_hi {
                let lb_z = if z < cz {
                    dz_lo
                } else if z > cz {
                    dz_hi
                } else {
                    0.0
                };
                let lb_z2 = lb_z * lb_z;
                if lb_z2 >= best_d2 {
                    continue;
                }
                let z_off = z * stride_z;
                for y in y_lo..=y_hi {
                    let lb_y = if y < cy {
                        dy_lo
                    } else if y > cy {
                        dy_hi
                    } else {
                        0.0
                    };
                    let lb_yz2 = lb_z2 + lb_y * lb_y;
                    if lb_yz2 >= best_d2 {
                        continue;
                    }
                    let row_off = z_off + y * ncx;
                    for x in x_lo..=x_hi {
                        if x == cx && y == cy && z == cz {
                            continue;
                        }
                        let lb_x = if x < cx {
                            dx_lo
                        } else if x > cx {
                            dx_hi
                        } else {
                            0.0
                        };
                        if lb_yz2 + lb_x * lb_x >= best_d2 {
                            continue;
                        }
                        let nslot = row_off + x;
                        let nstart = offsets[nslot] as usize;
                        let nend = offsets[nslot + 1] as usize;
                        if nstart == nend {
                            continue;
                        }
                        update_nn_from_cell(
                            px,
                            py,
                            pz,
                            &xs[nstart..nend],
                            &ys[nstart..nend],
                            &zs[nstart..nend],
                            None,
                            &mut best_d2,
                            &mut saw_dup,
                        );
                    }
                }
            }

            // Ring-2 fallback only when 0-shell + 1-shell found no distinct neighbor.
            if !best_d2.is_finite() {
                let z2_lo = cz.saturating_sub(2);
                let z2_hi = (cz + 2).min(ncz - 1);
                let y2_lo = cy.saturating_sub(2);
                let y2_hi = (cy + 2).min(ncy - 1);
                let x2_lo = cx.saturating_sub(2);
                let x2_hi = (cx + 2).min(ncx - 1);
                for z in z2_lo..=z2_hi {
                    let dz_c = z.abs_diff(cz);
                    let z_off = z * stride_z;
                    for y in y2_lo..=y2_hi {
                        let dzy_c = dz_c.max(y.abs_diff(cy));
                        let row_off = z_off + y * ncx;
                        for x in x2_lo..=x2_hi {
                            if dzy_c.max(x.abs_diff(cx)) != 2 {
                                continue;
                            }
                            let nslot = row_off + x;
                            let nstart = offsets[nslot] as usize;
                            let nend = offsets[nslot + 1] as usize;
                            if nstart == nend {
                                continue;
                            }
                            update_nn_from_cell(
                                px,
                                py,
                                pz,
                                &xs[nstart..nend],
                                &ys[nstart..nend],
                                &zs[nstart..nend],
                                None,
                                &mut best_d2,
                                &mut saw_dup,
                            );
                        }
                    }
                }
            }

            if best_d2.is_finite() {
                sum_dist += f64::from(sqrt_f32(best_d2));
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
        return ((sum_dist / (measured as f64)) as f32)
            .clamp(MIN_ADAPTIVE_VOXEL_M, MAX_ADAPTIVE_VOXEL_M);
    }

    // Fallback: open-addressed hash table for very wide sparse clouds.
    let table_cap = (finite_count * 2).next_power_of_two().max(64);
    let mask = table_cap - 1;
    let mut keys = vec![u64::MAX; table_cap];
    let mut heads = vec![u32::MAX; table_cap];
    let mut next = vec![u32::MAX; points.len()];

    for (idx, p) in points.iter().enumerate() {
        if !all_finite && !(p[0] + p[1] + p[2]).is_finite() {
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

    let mut sum_dist = 0.0f64;
    let mut measured = 0usize;

    let mut q_idx = 0usize;
    while q_idx < points.len() {
        let p = points[q_idx];
        let origin_idx = q_idx;
        q_idx += stride;
        if !all_finite && !(p[0] + p[1] + p[2]).is_finite() {
            continue;
        }
        let cx = fast_floor_i32((p[0] - min_x) * inv_cell);
        let cy = fast_floor_i32((p[1] - min_y) * inv_cell);
        let cz = fast_floor_i32((p[2] - min_z) * inv_cell);

        let (mut best_d2, mut saw_dup) = search_neighbor_shell_hash(
            points, &keys, &heads, &next, mask, origin_idx, p, cx, cy, cz, 1,
        );

        if !best_d2.is_finite() {
            let (d2_ring2, dup2) = search_neighbor_shell_hash(
                points, &keys, &heads, &next, mask, origin_idx, p, cx, cy, cz, 2,
            );
            best_d2 = d2_ring2;
            saw_dup |= dup2;
        }

        if best_d2.is_finite() {
            sum_dist += f64::from(sqrt_f32(best_d2));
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
fn search_neighbor_shell_hash(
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

    // 1. Branchless SWAR 6-neighbor classification across all 8x8x8 bitmask bricks.
    let (interior_voxels, boundary_voxels) = count_interior_and_boundary_voxels(grid);
    let bw = f64::from(cfg.boundary_weight.clamp(0.0, 1.0));
    let v_f64 = f64::from(voxel_size_m);
    let voxel_vol_f64 = v_f64 * v_f64 * v_f64;
    let weighted_voxels = f64::from(interior_voxels) + bw * f64::from(boundary_voxels);
    let voxel_volume_m3 = (weighted_voxels * voxel_vol_f64) as f32;

    // 2. Canopy geometric extents (SIMD bounds on finite points; fallback to occupied voxel centers).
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

    let ([_, _, min_z], [_, _, max_z], valid, all_finite) = scan_points_bounds(points);
    if valid < 3 {
        return 0.0;
    }

    let height = (max_z - min_z).max(0.0);
    let n_slices = if height > 1e-6 {
        (ceil_f32(height / slice_thickness_m) as usize).clamp(1, 2_048)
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
        if !all_finite && !(p[0] + p[1] + p[2]).is_finite() {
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

#[inline(always)]
fn slices_from_lut(bricks: &[Brick64], slot: u32) -> &[u64; 8] {
    if slot != DenseLutRef::EMPTY {
        bricks.get(slot as usize).map_or(&ZERO_SLICES, |b| &b.slices)
    } else {
        &ZERO_SLICES
    }
}

/// Branchless SWAR 6-neighbor interior voxel count for one `8x8x8` brick (~12 bitwise ops/slice).
#[inline(always)]
fn count_brick_interior_swar(
    cur: &[u64; 8],
    neg_x: &[u64; 8],
    pos_x: &[u64; 8],
    neg_y: &[u64; 8],
    pos_y: &[u64; 8],
    neg_z_top: u64,
    pos_z_bot: u64,
) -> u32 {
    #[inline(always)]
    fn slice_interior(s: u64, nx: u64, px: u64, ny: u64, py: u64, nz: u64, pz: u64) -> u32 {
        let has_nx = ((s << 1) & !COL_0_MASK) | ((nx >> 7) & COL_0_MASK);
        let has_px = ((s >> 1) & !COL_7_MASK) | ((px << 7) & COL_7_MASK);
        let has_ny = (s << 8) | (ny >> 56);
        let has_py = (s >> 8) | (py << 56);
        (s & has_nx & has_px & has_ny & has_py & nz & pz).count_ones()
    }

    let mut interior = slice_interior(
        cur[0], neg_x[0], pos_x[0], neg_y[0], pos_y[0], neg_z_top, cur[1],
    );
    for lz in 1..7 {
        let s = cur[lz];
        if s != 0 {
            interior += slice_interior(
                s,
                neg_x[lz],
                pos_x[lz],
                neg_y[lz],
                pos_y[lz],
                cur[lz - 1],
                cur[lz + 1],
            );
        }
    }
    interior
        + slice_interior(
            cur[7], neg_x[7], pos_x[7], neg_y[7], pos_y[7], cur[6], pos_z_bot,
        )
}

/// Bitwise SWAR classification of occupied voxels into interior (`6` occupied 6-neighbors)
/// and boundary (`< 6` occupied 6-neighbors), including exact cross-brick boundaries.
fn count_interior_and_boundary_voxels(grid: &SparseBrickGrid) -> (u32, u32) {
    let mut interior = 0u32;

    if let Some(lut) = grid.dense_lut() {
        let bricks = grid.bricks();
        let slots = lut.slots;
        let min_x = i32::from(lut.min_b[0]);
        let min_y = i32::from(lut.min_b[1]);
        let min_z = i32::from(lut.min_b[2]);
        let [nx, ny, nz] = lut.dims;
        let stride_z = nx * ny;

        for (&coord, brick) in grid.coords().iter().zip(bricks.iter()) {
            let bx = (i32::from(coord.x) - min_x) as usize;
            let by = (i32::from(coord.y) - min_y) as usize;
            let bz = (i32::from(coord.z) - min_z) as usize;
            let idx = bz * stride_z + by * nx + bx;

            let neg_x = if bx > 0 {
                slices_from_lut(bricks, slots[idx - 1])
            } else {
                &ZERO_SLICES
            };
            let pos_x = if bx + 1 < nx {
                slices_from_lut(bricks, slots[idx + 1])
            } else {
                &ZERO_SLICES
            };
            let neg_y = if by > 0 {
                slices_from_lut(bricks, slots[idx - nx])
            } else {
                &ZERO_SLICES
            };
            let pos_y = if by + 1 < ny {
                slices_from_lut(bricks, slots[idx + nx])
            } else {
                &ZERO_SLICES
            };
            let neg_z_top = if bz > 0 {
                slices_from_lut(bricks, slots[idx - stride_z])[7]
            } else {
                0
            };
            let pos_z_bot = if bz + 1 < nz {
                slices_from_lut(bricks, slots[idx + stride_z])[0]
            } else {
                0
            };

            interior += count_brick_interior_swar(
                &brick.slices,
                neg_x,
                pos_x,
                neg_y,
                pos_y,
                neg_z_top,
                pos_z_bot,
            );
        }
        return (interior, grid.occupied_voxels() - interior);
    }

    for (&coord, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
        let neg_x = coord
            .x
            .checked_sub(1)
            .and_then(|x| grid.get_brick_xyz(x, coord.y, coord.z))
            .map_or(&ZERO_SLICES, |b| &b.slices);
        let pos_x = coord
            .x
            .checked_add(1)
            .and_then(|x| grid.get_brick_xyz(x, coord.y, coord.z))
            .map_or(&ZERO_SLICES, |b| &b.slices);
        let neg_y = coord
            .y
            .checked_sub(1)
            .and_then(|y| grid.get_brick_xyz(coord.x, y, coord.z))
            .map_or(&ZERO_SLICES, |b| &b.slices);
        let pos_y = coord
            .y
            .checked_add(1)
            .and_then(|y| grid.get_brick_xyz(coord.x, y, coord.z))
            .map_or(&ZERO_SLICES, |b| &b.slices);
        let neg_z_top = coord
            .z
            .checked_sub(1)
            .and_then(|z| grid.get_brick_xyz(coord.x, coord.y, z))
            .map_or(0, |b| b.slices[7]);
        let pos_z_bot = coord
            .z
            .checked_add(1)
            .and_then(|z| grid.get_brick_xyz(coord.x, coord.y, z))
            .map_or(0, |b| b.slices[0]);

        interior += count_brick_interior_swar(
            &brick.slices,
            neg_x,
            pos_x,
            neg_y,
            pos_y,
            neg_z_top,
            pos_z_bot,
        );
    }

    (interior, grid.occupied_voxels() - interior)
}

fn compute_extents(grid: &SparseBrickGrid, points: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    if !points.is_empty() {
        let (min_xyz, max_xyz, finite_count, _) = scan_points_bounds(points);
        if finite_count > 0 {
            return (min_xyz, max_xyz);
        }
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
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

/// Collapse an `8x8x8` brick along the Y axis into a single `u64` where byte `lz`
/// holds the 8-bit X-projection mask for slice `lz`.
#[inline(always)]
fn collapse_brick_xz(brick: &Brick64) -> u64 {
    let mut col_bits = 0u64;
    for (lz, &slice) in brick.slices.iter().enumerate() {
        let mut m = slice;
        m |= m >> 32;
        m |= m >> 16;
        m |= m >> 8;
        col_bits |= (m & 0xFF) << (lz * 8);
    }
    col_bits
}

fn compute_leaf_wall_area(grid: &SparseBrickGrid, row_azimuth_rad: f32) -> f32 {
    if grid.is_empty() {
        return 0.0;
    }
    let v = grid.voxel_size_m();
    let v2 = v * v;

    if row_azimuth_rad.abs() < 1e-5 {
        let bb = grid.bbox_bricks();
        let min_bx = i32::from(bb[0]);
        let min_bz = i32::from(bb[2]);
        let nx_b = (i32::from(bb[3]) - min_bx + 1).max(1) as usize;
        let nz_b = (i32::from(bb[5]) - min_bz + 1).max(1) as usize;
        let col_count = nx_b.saturating_mul(nz_b);

        if col_count <= 256 {
            // Zero-alloc stack projection onto the (X, Z) vertical plane (1 u64 per (bx, bz)).
            let mut cols = [0u64; 256];
            for (&c, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
                let idx = ((i32::from(c.z) - min_bz) as usize) * nx_b
                    + ((i32::from(c.x) - min_bx) as usize);
                cols[idx] |= collapse_brick_xz(brick);
            }
            let mut total_cells = 0u32;
            for &w in &cols[..col_count] {
                total_cells += w.count_ones();
            }
            return (total_cells as f32) * v2;
        }

        if col_count <= 4_096 {
            let mut cols = vec![0u64; col_count];
            for (&c, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
                let idx = ((i32::from(c.z) - min_bz) as usize) * nx_b
                    + ((i32::from(c.x) - min_bx) as usize);
                cols[idx] |= collapse_brick_xz(brick);
            }
            let mut total_cells = 0u32;
            for &w in &cols {
                total_cells += w.count_ones();
            }
            return (total_cells as f32) * v2;
        }

        // Very wide sparse fallback: sort-merge packed u64 columns.
        let mut cols: Vec<(i16, i16, u64)> = Vec::with_capacity(grid.brick_count());
        for (&c, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
            cols.push((c.x, c.z, collapse_brick_xz(brick)));
        }
        cols.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut total_cells = 0u32;
        let mut i = 0usize;
        while i < cols.len() {
            let (bx, bz, mut merged) = cols[i];
            i += 1;
            while i < cols.len() && cols[i].0 == bx && cols[i].1 == bz {
                merged |= cols[i].2;
                i += 1;
            }
            total_cells += merged.count_ones();
        }
        return (total_cells as f32) * v2;
    }

    // General row azimuth: project occupied voxel centers onto (u = x*cos + y*sin, z).
    let (sin_a, cos_a) = sin_cos_f32(row_azimuth_rad);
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

    let total_masks = n_slices.saturating_mul(plane_bricks);
    if plane_bricks <= 1_024 && total_masks <= 65_536 {
        if total_masks <= 512 {
            let mut stack_masks = [0u64; 512];
            total_area_vox2 = integrate_dense_slices(
                grid,
                &mut stack_masks[..total_masks],
                n_slices,
                min_bx,
                min_by,
                min_vz,
                nx_b,
                ny_b,
                alpha_vox,
                &mut scratch,
                &mut pts_2d,
            );
        } else {
            let mut slice_masks = vec![0u64; total_masks];
            total_area_vox2 = integrate_dense_slices(
                grid,
                &mut slice_masks,
                n_slices,
                min_bx,
                min_by,
                min_vz,
                nx_b,
                ny_b,
                alpha_vox,
                &mut scratch,
                &mut pts_2d,
            );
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

#[allow(clippy::too_many_arguments)]
fn integrate_dense_slices(
    grid: &SparseBrickGrid,
    slice_masks: &mut [u64],
    n_slices: usize,
    min_bx: i32,
    min_by: i32,
    min_vz: i32,
    nx_b: usize,
    ny_b: usize,
    alpha_vox: f64,
    scratch: &mut DelaunayScratch,
    pts_2d: &mut Vec<(f64, f64)>,
) -> f64 {
    let plane_bricks = nx_b * ny_b;
    let max_slice = (n_slices - 1) as i32;

    for (&c, brick) in grid.coords().iter().zip(grid.bricks().iter()) {
        let col_idx =
            ((i32::from(c.y) - min_by) as usize) * nx_b + ((i32::from(c.x) - min_bx) as usize);
        let base_z = i32::from(c.z) * 8;
        for (lz, &m) in brick.slices.iter().enumerate() {
            if m != 0 {
                let s = (((base_z + lz as i32) - min_vz) / PARTITION_VOXELS).clamp(0, max_slice)
                    as usize;
                slice_masks[s * plane_bricks + col_idx] |= m;
            }
        }
    }

    let mut total_area_vox2 = 0.0f64;
    for s in 0..n_slices {
        let plane = &slice_masks[s * plane_bricks..(s + 1) * plane_bricks];
        pts_2d.clear();
        extract_slice_points_dense(plane, nx_b, ny_b, pts_2d);

        let area_vox2 = if pts_2d.len() < 3 {
            0.0
        } else if pts_2d.len() < 4 {
            convex_hull_area_2d(pts_2d)
        } else {
            alpha_shape_area_2d(pts_2d, alpha_vox, 1e-5, scratch)
        };
        total_area_vox2 += area_vox2;
    }
    total_area_vox2
}

/// Collapse an `8x8` bitmask (`u64`) into its `4x4` (`2x2`-voxel cell) coarse occupancy mask (`u16`).
/// Bit `cy * 4 + cx` is `1` iff the `2x2` cell `(cx, cy)` has at least one occupied voxel.
#[inline(always)]
fn brick_mask_to_coarse_4x4(m: u64) -> u16 {
    let x2 = (m | (m >> 1)) & 0x5555_5555_5555_5555;
    let xy2 = (x2 | (x2 >> 8)) & 0x0055_0055_0055_0055;
    let a = (xy2 | (xy2 >> 1)) & 0x0033_0033_0033_0033;
    let b = (a | (a >> 2)) & 0x000F_000F_000F_000F;
    let c = b | (b >> 12);
    (c | (c >> 24)) as u16
}

#[inline(always)]
fn coarse_4x4_neighbors(
    grid: &[u16],
    bx: usize,
    by: usize,
    nx_b: usize,
    ny_b: usize,
) -> (u16, u16, u16, u16) {
    const COL0_4: u16 = 0x1111;
    const COL3_4: u16 = 0x8888;
    let idx = by * nx_b + bx;
    let occ = grid[idx];
    let nx_ext = if bx > 0 { (grid[idx - 1] >> 3) & COL0_4 } else { 0 };
    let px_ext = if bx + 1 < nx_b { (grid[idx + 1] << 3) & COL3_4 } else { 0 };
    let ny_ext = if by > 0 { grid[idx - nx_b] >> 12 } else { 0 };
    let py_ext = if by + 1 < ny_b { grid[idx + nx_b] << 12 } else { 0 };
    (
        ((occ << 1) & !COL0_4) | nx_ext,
        ((occ >> 1) & !COL3_4) | px_ext,
        (occ << 4) | ny_ext,
        (occ >> 4) | py_ext,
    )
}

#[inline(always)]
fn dilate_4x4(src: &[u16], dst: &mut [u16], nx_b: usize, ny_b: usize) {
    for by in 0..ny_b {
        let row_off = by * nx_b;
        for bx in 0..nx_b {
            let idx = row_off + bx;
            let (hnx, hpx, hny, hpy) = coarse_4x4_neighbors(src, bx, by, nx_b, ny_b);
            dst[idx] = src[idx] | hnx | hpx | hny | hpy;
        }
    }
}

#[inline(always)]
fn erode_4x4(src: &[u16], dst: &mut [u16], nx_b: usize, ny_b: usize) {
    for by in 0..ny_b {
        let row_off = by * nx_b;
        for bx in 0..nx_b {
            let idx = row_off + bx;
            let (hnx, hpx, hny, hpy) = coarse_4x4_neighbors(src, bx, by, nx_b, ny_b);
            dst[idx] = src[idx] & hnx & hpx & hny & hpy;
        }
    }
}

/// 4-connected neighbors of a `2x2` quadrant mask (`u8`, bits `0..4`: `(0,0),(1,0),(0,1),(1,1)`).
#[inline(always)]
fn quad_2x2_neighbors(
    grid: &[u8],
    bx: usize,
    by: usize,
    nx_b: usize,
    ny_b: usize,
) -> (u8, u8, u8, u8) {
    // col0 = bits 0,2 (0b0101 = 0x5); col1 = bits 1,3 (0b1010 = 0xA)
    let idx = by * nx_b + bx;
    let q = grid[idx];
    let nx_ext = if bx > 0 { (grid[idx - 1] >> 1) & 0x5 } else { 0 };
    let px_ext = if bx + 1 < nx_b { (grid[idx + 1] << 1) & 0xA } else { 0 };
    let ny_ext = if by > 0 { (grid[idx - nx_b] >> 2) & 0x3 } else { 0 };
    let py_ext = if by + 1 < ny_b { (grid[idx + nx_b] << 2) & 0xC } else { 0 };
    (
        ((q << 1) & 0xA) | nx_ext,
        ((q >> 1) & 0x5) | px_ext,
        ((q << 2) & 0xC) | ny_ext,
        ((q >> 2) & 0x3) | py_ext,
    )
}

/// Extract compact representative 2D outer-envelope points (in local voxel units) from a slice's
/// dense `nx_b x ny_b` array of `u64` (`8x8`) brick XY occupancy masks.
fn extract_slice_points_dense(
    plane: &[u64],
    nx_b: usize,
    ny_b: usize,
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

    let plane_bricks = nx_b * ny_b;
    if plane_bricks <= 64 {
        // Zero-alloc SWAR 4x4 coarse occupancy bitmask (1 u16 per 8x8 brick).
        // Checkerboard interior anchor at (cx == 1 && cy == 1) -> bit 5.
        const ANCHOR_MASK: u16 = 1 << 5;

        let mut coarse = [0u16; 64];
        for (slot, &m) in coarse[..plane_bricks].iter_mut().zip(plane.iter()) {
            if m != 0 {
                *slot = brick_mask_to_coarse_4x4(m);
            }
        }

        // 2-step bitwise morphological closing (dilate-2 then erode-2) fills small internal
        // canopy porosity voids (<= 4 coarse cells = 8 voxels << 2*alpha) so Bowyer-Watson
        // triangulates only the exact outer contour + sparse interior anchors.
        let mut tmp_a = [0u16; 64];
        let mut tmp_b = [0u16; 64];
        dilate_4x4(&coarse[..plane_bricks], &mut tmp_a[..plane_bricks], nx_b, ny_b);
        dilate_4x4(&tmp_a[..plane_bricks], &mut tmp_b[..plane_bricks], nx_b, ny_b);
        erode_4x4(&tmp_b[..plane_bricks], &mut tmp_a[..plane_bricks], nx_b, ny_b);
        erode_4x4(&tmp_a[..plane_bricks], &mut tmp_b[..plane_bricks], nx_b, ny_b);
        for i in 0..plane_bricks {
            tmp_b[i] |= coarse[i];
        }

        for by in 0..ny_b {
            let row_off = by * nx_b;
            let base_gy = (by * 8) as f64;
            for bx in 0..nx_b {
                let idx = row_off + bx;
                let occ = coarse[idx];
                if occ == 0 {
                    continue;
                }

                let (has_nx, has_px, has_ny, has_py) =
                    coarse_4x4_neighbors(&tmp_b[..plane_bricks], bx, by, nx_b, ny_b);
                let interior = tmp_b[idx] & has_nx & has_px & has_ny & has_py;
                // Keep every outer contour cell at its exact original centroid plus sparse anchor.
                let mut emit = (occ & !interior) | (occ & ANCHOR_MASK);
                if emit == 0 {
                    continue;
                }

                let m = plane[idx];
                let base_gx = (bx * 8) as f64;
                while emit != 0 {
                    let bit = emit.trailing_zeros() as usize;
                    emit &= emit - 1;
                    let cx = bit & 3;
                    let cy = bit >> 2;
                    let row_pair = m >> (cy * 16);
                    let sh = cx * 2;
                    let nibble =
                        (((row_pair >> sh) & 3) | (((row_pair >> (sh + 8)) & 3) << 2)) as usize;
                    out_pts.push((
                        base_gx + (cx * 2) as f64 + NIBBLE_CENTROID_X[nibble],
                        base_gy + (cy * 2) as f64 + NIBBLE_CENTROID_Y[nibble],
                    ));
                }
            }
        }
    } else if plane_bricks <= 1_024 {
        // Larger footprints (65..=1024 bricks, e.g. multi-tree plots): 2x2 quadrant outer contour
        // with 1-step bitwise closing (fills <= 8-voxel internal crown voids while preserving
        // inter-tree gaps).
        const Q0: u64 = 0x0000_0000_0F0F_0F0F;
        const Q1: u64 = 0x0000_0000_F0F0_F0F0;
        const Q2: u64 = 0x0F0F_0F0F_0000_0000;
        const Q3: u64 = 0xF0F0_F0F0_0000_0000;
        const QUAD_OFFSETS: [(f64, f64); 4] = [(2.0, 2.0), (6.0, 2.0), (2.0, 6.0), (6.0, 6.0)];

        let mut quad = [0u8; 1_024];
        for (slot, &m) in quad[..plane_bricks].iter_mut().zip(plane.iter()) {
            if m != 0 {
                *slot = u8::from((m & Q0) != 0)
                    | (u8::from((m & Q1) != 0) << 1)
                    | (u8::from((m & Q2) != 0) << 2)
                    | (u8::from((m & Q3) != 0) << 3);
            }
        }

        let mut dil = [0u8; 1_024];
        for by in 0..ny_b {
            let row_off = by * nx_b;
            for bx in 0..nx_b {
                let idx = row_off + bx;
                let (hnx, hpx, hny, hpy) =
                    quad_2x2_neighbors(&quad[..plane_bricks], bx, by, nx_b, ny_b);
                dil[idx] = (quad[idx] | hnx | hpx | hny | hpy) & 0xF;
            }
        }

        let mut closed = [0u8; 1_024];
        for by in 0..ny_b {
            let row_off = by * nx_b;
            for bx in 0..nx_b {
                let idx = row_off + bx;
                let (hnx, hpx, hny, hpy) =
                    quad_2x2_neighbors(&dil[..plane_bricks], bx, by, nx_b, ny_b);
                closed[idx] = quad[idx] | (dil[idx] & hnx & hpx & hny & hpy);
            }
        }

        for by in 0..ny_b {
            let row_off = by * nx_b;
            let oy = (by * 8) as f64;
            for bx in 0..nx_b {
                let idx = row_off + bx;
                let q = quad[idx];
                if q == 0 {
                    continue;
                }
                let (hnx, hpx, hny, hpy) =
                    quad_2x2_neighbors(&closed[..plane_bricks], bx, by, nx_b, ny_b);
                let interior = closed[idx] & hnx & hpx & hny & hpy;
                let anchor = if ((bx | by) & 1) == 0 { 1u8 } else { 0u8 };
                let mut emit = (q & !interior) | (q & anchor);
                if emit == 0 {
                    continue;
                }
                let ox = (bx * 8) as f64;
                while emit != 0 {
                    let bit = emit.trailing_zeros() as usize;
                    emit &= emit - 1;
                    let (cx, cy) = QUAD_OFFSETS[bit];
                    out_pts.push((ox + cx, oy + cy));
                }
            }
        }
    } else {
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

/// Reusable SoA scratch buffers for multi-slice 2D Delaunay triangulation.
///
/// Storing `tri_cx`, `tri_cy`, `tri_r_sq` contiguously enables 4-wide read-only SIMD
/// circumcircle sweeps without touching vertex indices until a triangle is hit or retired.
struct DelaunayScratch {
    pts: Vec<(f64, f64)>,
    tri_cx: Vec<f64>,
    tri_cy: Vec<f64>,
    tri_r_sq: Vec<f64>,
    tri_verts: Vec<[u16; 3]>,
    events: Vec<u32>,
    edges_overflow: Vec<u32>,
}

impl DelaunayScratch {
    fn new() -> Self {
        Self {
            pts: Vec::with_capacity(128),
            tri_cx: Vec::with_capacity(128),
            tri_cy: Vec::with_capacity(128),
            tri_r_sq: Vec::with_capacity(128),
            tri_verts: Vec::with_capacity(128),
            events: Vec::with_capacity(64),
            edges_overflow: Vec::new(),
        }
    }

    #[inline(always)]
    fn clear_open(&mut self) {
        self.tri_cx.clear();
        self.tri_cy.clear();
        self.tri_r_sq.clear();
        self.tri_verts.clear();
    }

    #[inline(always)]
    fn push_tri(&mut self, cx: f64, cy: f64, r_sq: f64, a: u16, b: u16, c: u16) {
        self.tri_cx.push(cx);
        self.tri_cy.push(cy);
        self.tri_r_sq.push(r_sq);
        self.tri_verts.push([a, b, c]);
    }

    #[inline(always)]
    fn swap_remove_tri(&mut self, k: usize) {
        self.tri_cx.swap_remove(k);
        self.tri_cy.swap_remove(k);
        self.tri_r_sq.swap_remove(k);
        self.tri_verts.swap_remove(k);
    }
}

#[inline(always)]
fn circumcircle_2d(p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)) -> Option<(f64, f64, f64)> {
    let ax = p1.0 - p0.0;
    let ay = p1.1 - p0.1;
    let bx = p2.0 - p0.0;
    let by = p2.1 - p0.1;
    let d = 2.0 * (ax * by - ay * bx);
    if d.abs() < 1e-18 {
        return None;
    }
    let inv_d = 1.0 / d;
    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let ux = (by * a2 - ay * b2) * inv_d;
    let uy = (ax * b2 - bx * a2) * inv_d;
    Some((p0.0 + ux, p0.1 + uy, ux * ux + uy * uy))
}

#[inline(always)]
fn pack_edge(u: u16, v: u16) -> u32 {
    if u < v {
        (u32::from(u) << 16) | u32::from(v)
    } else {
        (u32::from(v) << 16) | u32::from(u)
    }
}

#[inline(always)]
fn toggle_edge_stack(
    stack: &mut [u32; 64],
    len: &mut usize,
    overflow: &mut Vec<u32>,
    using_overflow: &mut bool,
    edge: u32,
) {
    if !*using_overflow {
        let cur_len = *len;
        let mut idx = 0usize;
        while idx < cur_len {
            if stack[idx] == edge {
                let last = cur_len - 1;
                stack[idx] = stack[last];
                *len = last;
                return;
            }
            idx += 1;
        }
        if cur_len < 64 {
            stack[cur_len] = edge;
            *len = cur_len + 1;
            return;
        }
        overflow.clear();
        overflow.extend_from_slice(&stack[..cur_len]);
        overflow.push(edge);
        *using_overflow = true;
    } else if let Some(pos) = overflow.iter().position(|&x| x == edge) {
        overflow.swap_remove(pos);
    } else {
        overflow.push(edge);
    }
}

/// Exact 2D alpha-complex area via X-sorted sweepline Bowyer-Watson Delaunay triangulation
/// with 4-wide read-only SoA circumcircle scanning.
///
/// Triangles with circumradius `<= alpha` form the 2D alpha-shape; falls back to the
/// convex hull area if `alpha` excludes all triangles.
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
    if n + 3 > usize::from(u16::MAX) {
        scratch.pts.clear();
        scratch.pts.extend_from_slice(raw_pts);
        return convex_hull_area_2d(&mut scratch.pts);
    }

    scratch.pts.clear();
    scratch.clear_open();

    // Apply tiny deterministic perturbation to break grid cocircularities cleanly.
    for (i, &(x, y)) in raw_pts.iter().enumerate() {
        let h1 =
            ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / 16_777_216.0 - 0.5;
        let h2 =
            ((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f64 / 16_777_216.0 - 0.5;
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

    let n_u16 = n as u16;
    scratch.push_tri(scx, scy, sr2, n_u16, n_u16 + 1, n_u16 + 2);

    let alpha_sq = alpha * alpha;
    let mut alpha_area = 0.0f64;
    let mut stack_edges = [0u32; 64];

    for i in 0..n {
        let p_i = scratch.pts[i];
        let (px, py) = p_i;
        let i_u16 = i as u16;
        let mut edge_len = 0usize;
        let mut using_overflow = false;

        // Pass 1: 4-wide read-only forward sweep over contiguous SoA circumcircles.
        // Encodes (k << 1) | 1 for circumcircle hit, (k << 1) for retired triangle.
        scratch.events.clear();
        let open_len = scratch.tri_cx.len();
        let cx_s = &scratch.tri_cx[..open_len];
        let cy_s = &scratch.tri_cy[..open_len];
        let r2_s = &scratch.tri_r_sq[..open_len];

        let mut idx = 0usize;
        while idx + 4 <= open_len {
            let mut hit_mask = 0u8;
            let mut ret_mask = 0u8;
            for j in 0..4 {
                let k = idx + j;
                let dx = px - cx_s[k];
                let dy = py - cy_s[k];
                let dx2 = dx * dx;
                let r2 = r2_s[k] + 1e-12;
                hit_mask |= u8::from(dx2 + dy * dy <= r2) << j;
                ret_mask |= u8::from((dx > 0.0) & (dx2 > r2)) << j;
            }
            if (hit_mask | ret_mask) != 0 {
                for j in 0..4 {
                    let bit = 1u8 << j;
                    if (hit_mask & bit) != 0 {
                        scratch.events.push((((idx + j) as u32) << 1) | 1);
                    } else if (ret_mask & bit) != 0 {
                        scratch.events.push(((idx + j) as u32) << 1);
                    }
                }
            }
            idx += 4;
        }
        while idx < open_len {
            let dx = px - cx_s[idx];
            let dy = py - cy_s[idx];
            let dx2 = dx * dx;
            let r2 = r2_s[idx] + 1e-12;
            if dx2 + dy * dy <= r2 {
                scratch.events.push(((idx as u32) << 1) | 1);
            } else if dx > 0.0 && dx2 > r2 {
                scratch.events.push((idx as u32) << 1);
            }
            idx += 1;
        }

        // Pass 2: process events in strictly descending index order so swap_remove is exact.
        let mut e_idx = scratch.events.len();
        while e_idx > 0 {
            e_idx -= 1;
            let ev = scratch.events[e_idx];
            let k = (ev >> 1) as usize;
            let [a, b, c] = scratch.tri_verts[k];
            if (ev & 1) != 0 {
                toggle_edge_stack(
                    &mut stack_edges,
                    &mut edge_len,
                    &mut scratch.edges_overflow,
                    &mut using_overflow,
                    pack_edge(a, b),
                );
                toggle_edge_stack(
                    &mut stack_edges,
                    &mut edge_len,
                    &mut scratch.edges_overflow,
                    &mut using_overflow,
                    pack_edge(b, c),
                );
                toggle_edge_stack(
                    &mut stack_edges,
                    &mut edge_len,
                    &mut scratch.edges_overflow,
                    &mut using_overflow,
                    pack_edge(c, a),
                );
            } else if scratch.tri_r_sq[k] <= alpha_sq && a.max(b).max(c) < n_u16 {
                alpha_area += 0.5
                    * cross_2d(
                        scratch.pts[usize::from(a)],
                        scratch.pts[usize::from(b)],
                        scratch.pts[usize::from(c)],
                    )
                    .abs();
            }
            scratch.swap_remove_tri(k);
        }

        let boundary_edges: &[u32] = if using_overflow {
            &scratch.edges_overflow
        } else {
            &stack_edges[..edge_len]
        };

        for &edge in boundary_edges {
            let u = (edge >> 16) as u16;
            let v = (edge & 0xFFFF) as u16;
            if let Some((cx, cy, r_sq)) =
                circumcircle_2d(scratch.pts[usize::from(u)], scratch.pts[usize::from(v)], p_i)
            {
                scratch.tri_cx.push(cx);
                scratch.tri_cy.push(cy);
                scratch.tri_r_sq.push(r_sq);
                scratch.tri_verts.push([u, v, i_u16]);
            }
        }
    }

    for k in 0..scratch.tri_verts.len() {
        if scratch.tri_r_sq[k] <= alpha_sq {
            let [a, b, c] = scratch.tri_verts[k];
            if a.max(b).max(c) < n_u16 {
                alpha_area += 0.5
                    * cross_2d(
                        scratch.pts[usize::from(a)],
                        scratch.pts[usize::from(b)],
                        scratch.pts[usize::from(c)],
                    )
                    .abs();
            }
        }
    }

    if alpha_area > 0.0 {
        alpha_area
    } else {
        // Rare fallback when alpha excludes all Delaunay triangles: convex hull area.
        scratch.pts.truncate(n);
        convex_hull_area_2d(&mut scratch.pts)
    }
}
