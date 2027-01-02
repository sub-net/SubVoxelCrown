//! Adaptive Canopy Effective Volume (`EV`) & Porosity estimator
//! (`europepmc:PMC12670177`-inspired boundary-weighted sparse-voxel formulation).
//!
//! Pure `#![no_std]` + `alloc` implementation:
//! - Heap-backed power-of-two / dense 3D CSR cell grid with exact 6-face AABB distance
//!   lower-bound pruning and exact linear-scan fallback for sparse queries
//!   (`adaptive_voxel_size` clamped to `[0.02, 0.15]` m)
//! - Horizontal slice-wise 2D alpha-shape outer envelope derived directly from sparse `8x8x8`
//!   bitmask bricks (`P = 5 * voxel_size_m`, `alpha = 2.5 * P`, convex hull fallback for `< 4`
//!   points per slice) via `O(N log N)` radial sweep-hull Delaunay triangulation
//! - Zero-branch SWAR bitmask 6-neighbor interior vs boundary voxel classification with
//!   partial boundary occupancy weighting (`EV = (interior + w_b * boundary) * v^3`, `w_b = 0.5`)
//! - Zero-alloc bitwise projected Leaf Wall Area (`LWA`) onto a configurable vertical row plane

use alloc::vec;
use alloc::vec::Vec;

use crate::brick::Brick64;
use crate::grid::{DenseLutRef, SparseBrickGrid};
use crate::math::{cbrt_f32, ceil_f32, sin_cos_f32, sqrt_f32};
use crate::simd::{minmax_bounds_f32, quantize_chunk8_f32};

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
    0.0,
    0.5,
    1.5,
    1.0,
    0.5,
    0.5,
    1.0,
    0.833_333_333_333_333_4,
    1.5,
    1.0,
    1.5,
    1.166_666_666_666_666_7,
    1.0,
    0.833_333_333_333_333_4,
    1.166_666_666_666_666_7,
    1.0,
];
const NIBBLE_CENTROID_Y: [f64; 16] = [
    0.0,
    0.5,
    0.5,
    0.5,
    1.5,
    1.0,
    1.0,
    0.833_333_333_333_333_4,
    1.5,
    1.0,
    1.0,
    0.833_333_333_333_333_4,
    1.5,
    1.166_666_666_666_666_7,
    1.166_666_666_666_666_7,
    1.0,
];

/// Configuration for canopy effective volume and leaf wall area estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanopyConfig {
    /// Row azimuth angle in radians (`0.0` = row aligned along `+X` East axis).
    pub row_azimuth_rad: f32,
    /// Occupancy weight applied to boundary voxels (`< 6` occupied 6-neighbors),
    /// clamped to `[0.0, 1.0]` (`0.5` default for boundary-weighted `EV`).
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
    i.saturating_sub(i32::from(x < (i as f32)))
}

#[inline(always)]
fn pt_finite(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn checked_grid_dim(span: f64, inv_cell: f64, max_dim: usize) -> Option<usize> {
    if !span.is_finite() || span < 0.0 {
        return None;
    }
    let raw = span * inv_cell;
    if !raw.is_finite() || raw >= (max_dim as f64) {
        return None;
    }
    let n = (raw as usize).checked_add(1)?;
    if n <= max_dim {
        Some(n)
    } else {
        None
    }
}

#[inline]
fn checked_dense_dims(
    span_x: f64,
    span_y: f64,
    span_z: f64,
    inv_cell: f64,
    max_cells: usize,
) -> Option<(usize, usize, usize, usize)> {
    let nx = checked_grid_dim(span_x, inv_cell, max_cells)?;
    let ny = checked_grid_dim(span_y, inv_cell, max_cells)?;
    let nz = checked_grid_dim(span_z, inv_cell, max_cells)?;
    let len = nx.checked_mul(ny)?.checked_mul(nz)?;
    if len <= max_cells {
        Some((nx, ny, nz, len))
    } else {
        None
    }
}

#[inline(always)]
fn stratified_query_index(next_k: usize, n_pts: usize, max_queries: usize) -> usize {
    if next_k < max_queries {
        (((next_k as u64) * (n_pts as u64)) / (max_queries as u64)) as usize
    } else {
        usize::MAX
    }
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
        if !pt_finite(*p) {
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

/// Scan a bucket of point indices in `points` for the nearest distinct neighbor (`d2 > 1e-12`).
#[inline(always)]
fn scan_cell_indexed(
    p: [f32; 3],
    points: &[[f32; 3]],
    indices: &[u32],
    skip_pt_idx: u32,
    best_d2: &mut f32,
    saw_dup: &mut bool,
) {
    let [px, py, pz] = p;
    let mut local_best = *best_d2;
    let mut dup = *saw_dup;
    for &idx in indices {
        let [qx, qy, qz] = points[idx as usize];
        let dx = px - qx;
        let dy = py - qy;
        let dz = pz - qz;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 > 1e-12 {
            local_best = local_best.min(d2);
        } else if idx != skip_pt_idx {
            dup = true;
        }
    }
    *best_d2 = local_best;
    *saw_dup = dup;
}

/// Scan a neighbor cell's point indices (no self-point) for the nearest distinct neighbor (`d2 > 1e-12`).
#[inline(always)]
fn scan_neighbor_cell_indexed(
    px: f32,
    py: f32,
    pz: f32,
    points: &[[f32; 3]],
    indices: &[u32],
    best_d2: &mut f32,
    saw_dup: &mut bool,
) {
    let mut local_best = *best_d2;
    let mut dup = *saw_dup;
    for &idx in indices {
        let [qx, qy, qz] = points[idx as usize];
        let dx = px - qx;
        let dy = py - qy;
        let dz = pz - qz;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 > 1e-12 {
            local_best = local_best.min(d2);
        } else {
            dup = true;
        }
    }
    *best_d2 = local_best;
    *saw_dup = dup;
}

/// Estimate adaptive voxel size from the mean nearest-neighbor point distance `d_nn`,
/// clamped to `[0.02, 0.15]` m.
///
/// Uses a compact heap-backed dense 3D CSR cell grid (`<= 16,384` cells, single in-place
/// `offsets: Vec<u32>` with backward-fill scatter into `sorted_idx: Vec<u32>`, exact 6-face
/// cell-wall early exit and axis-bounded neighbor pruning, deterministic stratified queries on
/// clouds `> 1,024` points), falling back to an open-addressed 3D spatial hash for very wide
/// clouds, with exact linear-scan fallback whenever rings `0..=2` do not certify the nearest
/// neighbor.
pub fn adaptive_voxel_size(points: &[[f32; 3]]) -> f32 {
    if points.len() < 2 {
        return DEFAULT_VOXEL_SIZE_M;
    }

    let ([min_x, min_y, min_z], [max_x, max_y, max_z], finite_count, all_finite) =
        scan_points_bounds(points);

    if finite_count < 2 {
        return DEFAULT_VOXEL_SIZE_M;
    }

    let span_x = (f64::from(max_x) - f64::from(min_x)).max(0.0);
    let span_y = (f64::from(max_y) - f64::from(min_y)).max(0.0);
    let span_z = (f64::from(max_z) - f64::from(min_z)).max(0.0);
    let dx = span_x.max(1e-3);
    let dy = span_y.max(1e-3);
    let dz = span_z.max(1e-3);
    let vol_per_pt = (dx * dy * dz) / (finite_count as f64);
    let approx_spacing = if vol_per_pt.is_finite() && vol_per_pt > 0.0 {
        cbrt_f32(vol_per_pt.min(f64::from(f32::MAX)) as f32)
    } else {
        0.22
    };
    let mut cell = (approx_spacing * 1.35).clamp(MIN_ADAPTIVE_VOXEL_M, 0.22);

    const LARGE_CLOUD_THRESHOLD: usize = 1_024;
    const LARGE_CLOUD_QUERIES: usize = 256;
    const HEAP_GRID_MAX: usize = 16_384;

    let max_abs_coord = min_x
        .abs()
        .max(max_x.abs())
        .max(min_y.abs())
        .max(max_y.abs())
        .max(min_z.abs())
        .max(max_z.abs());

    let mut inv_cell = 1.0 / cell;
    let mut dense_dims =
        checked_dense_dims(span_x, span_y, span_z, f64::from(inv_cell), HEAP_GRID_MAX);

    // Gently widen `cell` up to 0.22 m when doing so fits the compact L1-friendly
    // dense grid (`<= 16,384` cells).
    if dense_dims.is_none() && cell < 0.22 {
        let max_span = span_x.max(span_y).max(span_z);
        if max_span.is_finite() && max_span / 24.0 <= 0.22 {
            let fit_cell = ((max_span / 24.0) as f32).max(cell);
            if fit_cell <= 0.22 {
                let w_inv = 1.0 / fit_cell;
                if let Some(w_dense) =
                    checked_dense_dims(span_x, span_y, span_z, f64::from(w_inv), HEAP_GRID_MAX)
                {
                    cell = fit_cell;
                    inv_cell = w_inv;
                    dense_dims = Some(w_dense);
                }
            }
        }
    }

    // Fast Path A (large clouds `> 1,024` pts): Query-inverted L1-resident single-pass streaming!
    // Indexes ONLY the `<= 256` stratified query points into their 3x3x3 cell neighborhoods
    // (`cell_offsets: Vec<u16>` ~21 KB + `query_list: Vec<u8>` <= 6.9 KB, zero point scatter,
    // zero `cell_of`/`sorted_idx` buffers), streams `points` ONCE sequentially via SIMD
    // `quantize_chunk8_f32`, then runs exact ring-1 cell-wall certification with a single-pass
    // exact fallback for any uncertified outlier query.
    if let (Some((ncx, ncy, ncz, dense_len)), true) =
        (dense_dims, points.len() > LARGE_CLOUD_THRESHOLD)
    {
        let stride_z = ncx * ncy;
        let max_cx = ncx - 1;
        let max_cy = ncy - 1;
        let max_cz = ncz - 1;
        let max_cx_i = max_cx as i32;
        let max_cy_i = max_cy as i32;
        let max_cz_i = max_cz as i32;

        let n_pts = points.len();
        let mut q_pts = [[0.0f32; 3]; LARGE_CLOUD_QUERIES];
        let mut q_origin_idx = [0usize; LARGE_CLOUD_QUERIES];
        let mut q_coords = [[0u16; 3]; LARGE_CLOUD_QUERIES];
        let mut n_queries = 0usize;

        for k in 0..LARGE_CLOUD_QUERIES {
            let idx = stratified_query_index(k, n_pts, LARGE_CLOUD_QUERIES);
            let p = points[idx];
            if !all_finite && !pt_finite(p) {
                continue;
            }
            let cx = fast_floor_i32((p[0] - min_x) * inv_cell).clamp(0, max_cx_i) as usize;
            let cy = fast_floor_i32((p[1] - min_y) * inv_cell).clamp(0, max_cy_i) as usize;
            let cz = fast_floor_i32((p[2] - min_z) * inv_cell).clamp(0, max_cz_i) as usize;
            q_pts[n_queries] = p;
            q_origin_idx[n_queries] = idx;
            q_coords[n_queries] = [cx as u16, cy as u16, cz as u16];
            n_queries += 1;
        }

        if n_queries == 0 {
            return DEFAULT_VOXEL_SIZE_M;
        }

        // Count how many queries cover each cell via their 3x3x3 neighborhood (max 256 * 27 = 6,912).
        let mut cell_offsets = vec![0u16; dense_len + 1];
        for &[qcx, qcy, qcz] in &q_coords[..n_queries] {
            let cx = usize::from(qcx);
            let cy = usize::from(qcy);
            let cz = usize::from(qcz);
            let z_lo = cz.saturating_sub(1);
            let z_hi = (cz + 1).min(max_cz);
            let y_lo = cy.saturating_sub(1);
            let y_hi = (cy + 1).min(max_cy);
            let x_lo = cx.saturating_sub(1);
            let x_hi = (cx + 1).min(max_cx);
            for z in z_lo..=z_hi {
                let z_off = z * stride_z;
                for y in y_lo..=y_hi {
                    let row_off = z_off + y * ncx;
                    for x in x_lo..=x_hi {
                        cell_offsets[row_off + x] += 1;
                    }
                }
            }
        }

        let mut total_entries = 0u16;
        for o in &mut cell_offsets[..dense_len] {
            total_entries += *o;
            *o = total_entries;
        }
        cell_offsets[dense_len] = total_entries;

        let mut query_list = vec![0u8; usize::from(total_entries)];
        for (k, &[qcx, qcy, qcz]) in q_coords[..n_queries].iter().enumerate() {
            let cx = usize::from(qcx);
            let cy = usize::from(qcy);
            let cz = usize::from(qcz);
            let z_lo = cz.saturating_sub(1);
            let z_hi = (cz + 1).min(max_cz);
            let y_lo = cy.saturating_sub(1);
            let y_hi = (cy + 1).min(max_cy);
            let x_lo = cx.saturating_sub(1);
            let x_hi = (cx + 1).min(max_cx);
            let qk = k as u8;
            for z in z_lo..=z_hi {
                let z_off = z * stride_z;
                for y in y_lo..=y_hi {
                    let row_off = z_off + y * ncx;
                    for x in x_lo..=x_hi {
                        let slot = row_off + x;
                        let dst = cell_offsets[slot] - 1;
                        cell_offsets[slot] = dst;
                        query_list[usize::from(dst)] = qk;
                    }
                }
            }
        }

        let mut best_d2 = [f32::INFINITY; LARGE_CLOUD_QUERIES];
        let mut saw_dup = [0u8; LARGE_CLOUD_QUERIES];

        if all_finite {
            let origin = [min_x, min_y, min_z];
            let mut chunks = points.chunks_exact(8);
            let mut base = 0usize;
            for chunk in chunks.by_ref() {
                let arr: &[[f32; 3]; 8] = chunk.try_into().unwrap();
                let (cxs, cys, czs) = quantize_chunk8_f32(arr, origin, inv_cell);
                for lane in 0..8usize {
                    let cx = cxs[lane].clamp(0, max_cx_i) as usize;
                    let cy = cys[lane].clamp(0, max_cy_i) as usize;
                    let cz = czs[lane].clamp(0, max_cz_i) as usize;
                    let slot = cz * stride_z + cy * ncx + cx;
                    let start = usize::from(cell_offsets[slot]);
                    let end = usize::from(cell_offsets[slot + 1]);
                    if start == end {
                        continue;
                    }
                    let [px, py, pz] = arr[lane];
                    let pt_idx = base + lane;
                    for &qk_u8 in &query_list[start..end] {
                        let k = usize::from(qk_u8);
                        let [qx, qy, qz] = q_pts[k];
                        let dx = px - qx;
                        let dy = py - qy;
                        let dz = pz - qz;
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 > 1e-12 {
                            best_d2[k] = best_d2[k].min(d2);
                        } else if pt_idx != q_origin_idx[k] {
                            saw_dup[k] = 1;
                        }
                    }
                }
                base += 8;
            }
            for (rem_i, &[px, py, pz]) in chunks.remainder().iter().enumerate() {
                let cx = fast_floor_i32((px - min_x) * inv_cell).clamp(0, max_cx_i) as usize;
                let cy = fast_floor_i32((py - min_y) * inv_cell).clamp(0, max_cy_i) as usize;
                let cz = fast_floor_i32((pz - min_z) * inv_cell).clamp(0, max_cz_i) as usize;
                let slot = cz * stride_z + cy * ncx + cx;
                let start = usize::from(cell_offsets[slot]);
                let end = usize::from(cell_offsets[slot + 1]);
                if start == end {
                    continue;
                }
                let pt_idx = base + rem_i;
                for &qk_u8 in &query_list[start..end] {
                    let k = usize::from(qk_u8);
                    let [qx, qy, qz] = q_pts[k];
                    let dx = px - qx;
                    let dy = py - qy;
                    let dz = pz - qz;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 > 1e-12 {
                        best_d2[k] = best_d2[k].min(d2);
                    } else if pt_idx != q_origin_idx[k] {
                        saw_dup[k] = 1;
                    }
                }
            }
        } else {
            for (pt_idx, &[px, py, pz]) in points.iter().enumerate() {
                if !pt_finite([px, py, pz]) {
                    continue;
                }
                let cx = fast_floor_i32((px - min_x) * inv_cell).clamp(0, max_cx_i) as usize;
                let cy = fast_floor_i32((py - min_y) * inv_cell).clamp(0, max_cy_i) as usize;
                let cz = fast_floor_i32((pz - min_z) * inv_cell).clamp(0, max_cz_i) as usize;
                let slot = cz * stride_z + cy * ncx + cx;
                let start = usize::from(cell_offsets[slot]);
                let end = usize::from(cell_offsets[slot + 1]);
                if start == end {
                    continue;
                }
                for &qk_u8 in &query_list[start..end] {
                    let k = usize::from(qk_u8);
                    let [qx, qy, qz] = q_pts[k];
                    let dx = px - qx;
                    let dy = py - qy;
                    let dz = pz - qz;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 > 1e-12 {
                        best_d2[k] = best_d2[k].min(d2);
                    } else if pt_idx != q_origin_idx[k] {
                        saw_dup[k] = 1;
                    }
                }
            }
        }

        // Exact ring-1 certification: every query whose nearest neighbor is not certified
        // within its 3x3x3 cell box gets resolved in a single exact linear pass.
        let face_eps = (1e-4 * cell).max(4.0 * f32::EPSILON * max_abs_coord);
        let mut uncertified = [0usize; LARGE_CLOUD_QUERIES];
        let mut n_uncert = 0usize;
        for k in 0..n_queries {
            let cx = usize::from(q_coords[k][0]);
            let cy = usize::from(q_coords[k][1]);
            let cz = usize::from(q_coords[k][2]);
            let has_ring2 = cx >= 2
                || cx + 2 <= max_cx
                || cy >= 2
                || cy + 2 <= max_cy
                || cz >= 2
                || cz + 2 <= max_cz;
            if !has_ring2 {
                continue;
            }
            let [qx, qy, qz] = q_pts[k];
            let cell_x0 = min_x + (cx as f32) * cell;
            let cell_y0 = min_y + (cy as f32) * cell;
            let cell_z0 = min_z + (cz as f32) * cell;
            let dx_lo = (qx - cell_x0 - face_eps).max(0.0);
            let dx_hi = ((cell_x0 + cell) - qx - face_eps).max(0.0);
            let dy_lo = (qy - cell_y0 - face_eps).max(0.0);
            let dy_hi = ((cell_y0 + cell) - qy - face_eps).max(0.0);
            let dz_lo = (qz - cell_z0 - face_eps).max(0.0);
            let dz_hi = ((cell_z0 + cell) - qz - face_eps).max(0.0);
            let min_face_d = dx_lo.min(dx_hi).min(dy_lo).min(dy_hi).min(dz_lo).min(dz_hi);
            let ring1_lb = (min_face_d + cell - 2.0 * face_eps).max(0.0);
            if !best_d2[k].is_finite() || best_d2[k] > ring1_lb * ring1_lb {
                uncertified[n_uncert] = k;
                n_uncert += 1;
            }
        }

        if n_uncert > 0 {
            for (pt_idx, &[px, py, pz]) in points.iter().enumerate() {
                if !all_finite && !pt_finite([px, py, pz]) {
                    continue;
                }
                for &k in &uncertified[..n_uncert] {
                    let [qx, qy, qz] = q_pts[k];
                    let dx = px - qx;
                    let dy = py - qy;
                    let dz = pz - qz;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 > 1e-12 {
                        best_d2[k] = best_d2[k].min(d2);
                    } else if pt_idx != q_origin_idx[k] {
                        saw_dup[k] = 1;
                    }
                }
            }
        }

        let mut sum_dist = 0.0f64;
        for k in 0..n_queries {
            let d2 = best_d2[k];
            if d2.is_finite() {
                sum_dist += f64::from(sqrt_f32(d2));
            } else if saw_dup[k] != 0 {
                sum_dist += f64::from(MIN_ADAPTIVE_VOXEL_M);
            } else {
                sum_dist += f64::from(MAX_ADAPTIVE_VOXEL_M);
            }
        }

        return ((sum_dist / (n_queries as f64)) as f32)
            .clamp(MIN_ADAPTIVE_VOXEL_M, MAX_ADAPTIVE_VOXEL_M);
    }

    // Fast Path B (small clouds `<= 1,024` pts): compact heap-backed dense 3D CSR (`<= 16,384` cells)
    // with single in-place `offsets: Vec<u32>`, backward-fill scatter into `sorted_idx: Vec<u32>`,
    // immediate 6-face cell-wall early exit, and axis-bounded ring-1 / ring-2 neighbor scans.
    if let (Some((ncx, ncy, ncz, dense_len)), true) =
        (dense_dims, points.len() <= u32::MAX as usize)
    {
        let stride_z = ncx * ncy;
        let max_cx = ncx - 1;
        let max_cy = ncy - 1;
        let max_cz = ncz - 1;
        let max_cx_f = max_cx as f32;
        let max_cy_f = max_cy as f32;
        let max_cz_f = max_cz as f32;

        let mut offsets = vec![0u32; dense_len + 1];
        let mut cell_of = if all_finite {
            vec![0u16; points.len()]
        } else {
            vec![u16::MAX; points.len()]
        };

        if all_finite {
            let mut dst_chunks = cell_of.chunks_exact_mut(4);
            let mut src_chunks = points.chunks_exact(4);
            for (dc, sc) in dst_chunks.by_ref().zip(src_chunks.by_ref()) {
                let [x0, y0, z0] = sc[0];
                let [x1, y1, z1] = sc[1];
                let [x2, y2, z2] = sc[2];
                let [x3, y3, z3] = sc[3];

                let s0 = (((z0 - min_z) * inv_cell).max(0.0).min(max_cz_f) as u32 as usize)
                    * stride_z
                    + (((y0 - min_y) * inv_cell).max(0.0).min(max_cy_f) as u32 as usize) * ncx
                    + (((x0 - min_x) * inv_cell).max(0.0).min(max_cx_f) as u32 as usize);
                let s1 = (((z1 - min_z) * inv_cell).max(0.0).min(max_cz_f) as u32 as usize)
                    * stride_z
                    + (((y1 - min_y) * inv_cell).max(0.0).min(max_cy_f) as u32 as usize) * ncx
                    + (((x1 - min_x) * inv_cell).max(0.0).min(max_cx_f) as u32 as usize);
                let s2 = (((z2 - min_z) * inv_cell).max(0.0).min(max_cz_f) as u32 as usize)
                    * stride_z
                    + (((y2 - min_y) * inv_cell).max(0.0).min(max_cy_f) as u32 as usize) * ncx
                    + (((x2 - min_x) * inv_cell).max(0.0).min(max_cx_f) as u32 as usize);
                let s3 = (((z3 - min_z) * inv_cell).max(0.0).min(max_cz_f) as u32 as usize)
                    * stride_z
                    + (((y3 - min_y) * inv_cell).max(0.0).min(max_cy_f) as u32 as usize) * ncx
                    + (((x3 - min_x) * inv_cell).max(0.0).min(max_cx_f) as u32 as usize);

                dc[0] = s0 as u16;
                dc[1] = s1 as u16;
                dc[2] = s2 as u16;
                dc[3] = s3 as u16;
                offsets[s0] += 1;
                offsets[s1] += 1;
                offsets[s2] += 1;
                offsets[s3] += 1;
            }
            for (dst_slot, &[px, py, pz]) in dst_chunks
                .into_remainder()
                .iter_mut()
                .zip(src_chunks.remainder().iter())
            {
                let cx = ((px - min_x) * inv_cell).max(0.0).min(max_cx_f) as u32 as usize;
                let cy = ((py - min_y) * inv_cell).max(0.0).min(max_cy_f) as u32 as usize;
                let cz = ((pz - min_z) * inv_cell).max(0.0).min(max_cz_f) as u32 as usize;
                let slot = cz * stride_z + cy * ncx + cx;
                *dst_slot = slot as u16;
                offsets[slot] += 1;
            }
        } else {
            for (dst_slot, &[px, py, pz]) in cell_of.iter_mut().zip(points.iter()) {
                if !pt_finite([px, py, pz]) {
                    continue;
                }
                let cx = ((px - min_x) * inv_cell).max(0.0).min(max_cx_f) as u32 as usize;
                let cy = ((py - min_y) * inv_cell).max(0.0).min(max_cy_f) as u32 as usize;
                let cz = ((pz - min_z) * inv_cell).max(0.0).min(max_cz_f) as u32 as usize;
                let slot = cz * stride_z + cy * ncx + cx;
                *dst_slot = slot as u16;
                offsets[slot] += 1;
            }
        }

        // In-place prefix sum: after this loop `offsets[s]` holds bucket `s`'s exclusive end,
        // and `offsets[dense_len]` holds `finite_count`. Backward-fill scatter decrements each
        // `offsets[s]` back down to bucket `s`'s inclusive start, eliminating `write_pos`.
        let mut sum = 0u32;
        for o in &mut offsets[..dense_len] {
            sum += *o;
            *o = sum;
        }
        offsets[dense_len] = sum;

        let mut sorted_idx = vec![0u32; finite_count];
        let n_pts = points.len();
        let sample_all = n_pts <= LARGE_CLOUD_THRESHOLD;
        let mut queries: Vec<(u32, u16)> = Vec::with_capacity(if sample_all {
            finite_count
        } else {
            LARGE_CLOUD_QUERIES
        });

        if sample_all {
            for (idx, &slot_u16) in cell_of.iter().enumerate() {
                if !all_finite && slot_u16 == u16::MAX {
                    continue;
                }
                let slot = usize::from(slot_u16);
                let dst = (offsets[slot] - 1) as usize;
                offsets[slot] = dst as u32;
                sorted_idx[dst] = idx as u32;
                queries.push((idx as u32, slot_u16));
            }
        } else if all_finite {
            for (idx, &slot_u16) in cell_of.iter().enumerate() {
                let slot = usize::from(slot_u16);
                let dst = (offsets[slot] - 1) as usize;
                offsets[slot] = dst as u32;
                sorted_idx[dst] = idx as u32;
            }
            for k in 0..LARGE_CLOUD_QUERIES {
                let q_idx = stratified_query_index(k, n_pts, LARGE_CLOUD_QUERIES);
                queries.push((q_idx as u32, cell_of[q_idx]));
            }
        } else {
            let mut next_k = 0usize;
            let mut next_q_idx = 0usize;
            for (idx, &slot_u16) in cell_of.iter().enumerate() {
                let is_q = idx == next_q_idx;
                if is_q {
                    next_k += 1;
                    next_q_idx = stratified_query_index(next_k, n_pts, LARGE_CLOUD_QUERIES);
                }
                if slot_u16 == u16::MAX {
                    continue;
                }
                let slot = usize::from(slot_u16);
                let dst = (offsets[slot] - 1) as usize;
                offsets[slot] = dst as u32;
                sorted_idx[dst] = idx as u32;
                if is_q {
                    queries.push((idx as u32, slot_u16));
                }
            }
        }

        if queries.is_empty() {
            return DEFAULT_VOXEL_SIZE_M;
        }

        let face_eps = (1e-4 * cell).max(4.0 * f32::EPSILON * max_abs_coord);
        let mut sum_dist = 0.0f64;

        for &(pt_idx, slot_u16) in &queries {
            let slot = usize::from(slot_u16);
            let [px, py, pz] = points[pt_idx as usize];

            let cz = slot / stride_z;
            let rem = slot - cz * stride_z;
            let cy = rem / ncx;
            let cx = rem - cy * ncx;

            let mut best_d2 = f32::INFINITY;
            let mut saw_dup = false;

            // 0-shell (own cell): establishes tight upper bound for 6-face early exit.
            let c_start = offsets[slot] as usize;
            let c_end = offsets[slot + 1] as usize;
            if c_end - c_start > 1 {
                scan_cell_indexed(
                    [px, py, pz],
                    points,
                    &sorted_idx[c_start..c_end],
                    pt_idx,
                    &mut best_d2,
                    &mut saw_dup,
                );
            }

            let cell_x0 = min_x + (cx as f32) * cell;
            let cell_y0 = min_y + (cy as f32) * cell;
            let cell_z0 = min_z + (cz as f32) * cell;
            let dx_lo = (px - cell_x0 - face_eps).max(0.0);
            let dx_hi = ((cell_x0 + cell) - px - face_eps).max(0.0);
            let dy_lo = (py - cell_y0 - face_eps).max(0.0);
            let dy_hi = ((cell_y0 + cell) - py - face_eps).max(0.0);
            let dz_lo = (pz - cell_z0 - face_eps).max(0.0);
            let dz_hi = ((cell_z0 + cell) - pz - face_eps).max(0.0);
            let min_face_d = dx_lo.min(dx_hi).min(dy_lo).min(dy_hi).min(dz_lo).min(dz_hi);

            // Immediate 6-face cell-wall certification: skip ALL 26 ring-1, ring-2, and fallback scans!
            if best_d2 <= min_face_d * min_face_d {
                sum_dist += f64::from(sqrt_f32(best_d2));
                continue;
            }

            // Axis-bounded 1-shell scan: only visit faces/edges/corners whose lower bound < best_d2.
            let z_lo = if cz > 0 && dz_lo * dz_lo < best_d2 {
                cz - 1
            } else {
                cz
            };
            let z_hi = if cz < max_cz && dz_hi * dz_hi < best_d2 {
                cz + 1
            } else {
                cz
            };
            let y_lo = if cy > 0 && dy_lo * dy_lo < best_d2 {
                cy - 1
            } else {
                cy
            };
            let y_hi = if cy < max_cy && dy_hi * dy_hi < best_d2 {
                cy + 1
            } else {
                cy
            };
            let x_lo = if cx > 0 && dx_lo * dx_lo < best_d2 {
                cx - 1
            } else {
                cx
            };
            let x_hi = if cx < max_cx && dx_hi * dx_hi < best_d2 {
                cx + 1
            } else {
                cx
            };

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
                        scan_neighbor_cell_indexed(
                            px,
                            py,
                            pz,
                            points,
                            &sorted_idx[nstart..nend],
                            &mut best_d2,
                            &mut saw_dup,
                        );
                    }
                }
            }

            let ring1_lb = (min_face_d + cell - 2.0 * face_eps).max(0.0);
            let has_ring2 = cx >= 2
                || cx + 2 <= max_cx
                || cy >= 2
                || cy + 2 <= max_cy
                || cz >= 2
                || cz + 2 <= max_cz;

            if has_ring2 && (!best_d2.is_finite() || best_d2 > ring1_lb * ring1_lb) {
                let z2_lo = cz.saturating_sub(2);
                let z2_hi = (cz + 2).min(max_cz);
                let y2_lo = cy.saturating_sub(2);
                let y2_hi = (cy + 2).min(max_cy);
                let x2_lo = cx.saturating_sub(2);
                let x2_hi = (cx + 2).min(max_cx);
                let dx_lo2 = (dx_lo + cell - face_eps).max(0.0);
                let dx_hi2 = (dx_hi + cell - face_eps).max(0.0);
                let dy_lo2 = (dy_lo + cell - face_eps).max(0.0);
                let dy_hi2 = (dy_hi + cell - face_eps).max(0.0);
                let dz_lo2 = (dz_lo + cell - face_eps).max(0.0);
                let dz_hi2 = (dz_hi + cell - face_eps).max(0.0);

                for z in z2_lo..=z2_hi {
                    let dz_c = z.abs_diff(cz);
                    let lb_z = if z < cz {
                        if dz_c == 2 {
                            dz_lo2
                        } else {
                            dz_lo
                        }
                    } else if z > cz {
                        if dz_c == 2 {
                            dz_hi2
                        } else {
                            dz_hi
                        }
                    } else {
                        0.0
                    };
                    let lb_z2 = lb_z * lb_z;
                    if lb_z2 >= best_d2 {
                        continue;
                    }
                    let z_off = z * stride_z;
                    for y in y2_lo..=y2_hi {
                        let dy_c = y.abs_diff(cy);
                        let lb_y = if y < cy {
                            if dy_c == 2 {
                                dy_lo2
                            } else {
                                dy_lo
                            }
                        } else if y > cy {
                            if dy_c == 2 {
                                dy_hi2
                            } else {
                                dy_hi
                            }
                        } else {
                            0.0
                        };
                        let lb_yz2 = lb_z2 + lb_y * lb_y;
                        if lb_yz2 >= best_d2 {
                            continue;
                        }
                        let dzy_c = dz_c.max(dy_c);
                        let row_off = z_off + y * ncx;
                        for x in x2_lo..=x2_hi {
                            let dx_c = x.abs_diff(cx);
                            if dzy_c.max(dx_c) != 2 {
                                continue;
                            }
                            let lb_x = if x < cx {
                                if dx_c == 2 {
                                    dx_lo2
                                } else {
                                    dx_lo
                                }
                            } else if x > cx {
                                if dx_c == 2 {
                                    dx_hi2
                                } else {
                                    dx_hi
                                }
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
                            scan_neighbor_cell_indexed(
                                px,
                                py,
                                pz,
                                points,
                                &sorted_idx[nstart..nend],
                                &mut best_d2,
                                &mut saw_dup,
                            );
                        }
                    }
                }
            }

            let ring2_lb = (min_face_d + 2.0 * cell - 3.0 * face_eps).max(0.0);
            let has_outside_ring2 = cx >= 3
                || cx + 3 <= max_cx
                || cy >= 3
                || cy + 3 <= max_cy
                || cz >= 3
                || cz + 3 <= max_cz;
            if has_outside_ring2 && (!best_d2.is_finite() || best_d2 > ring2_lb * ring2_lb) {
                scan_cell_indexed(
                    [px, py, pz],
                    points,
                    &sorted_idx,
                    pt_idx,
                    &mut best_d2,
                    &mut saw_dup,
                );
            }

            if best_d2.is_finite() {
                sum_dist += f64::from(sqrt_f32(best_d2));
            } else if saw_dup {
                sum_dist += f64::from(MIN_ADAPTIVE_VOXEL_M);
            } else {
                sum_dist += f64::from(MAX_ADAPTIVE_VOXEL_M);
            }
        }

        return ((sum_dist / (queries.len() as f64)) as f32)
            .clamp(MIN_ADAPTIVE_VOXEL_M, MAX_ADAPTIVE_VOXEL_M);
    }

    // Fallback: open-addressed hash table for very wide sparse clouds.
    let stride = if points.len() > LARGE_CLOUD_THRESHOLD {
        (points.len() / LARGE_CLOUD_QUERIES).max(1)
    } else {
        1
    };
    let table_cap = finite_count
        .checked_mul(2)
        .and_then(usize::checked_next_power_of_two)
        .unwrap_or(64)
        .max(64);
    let mask = table_cap - 1;
    let mut keys = vec![u64::MAX; table_cap];
    let mut heads = vec![u32::MAX; table_cap];
    let mut next = vec![u32::MAX; points.len()];

    for (idx, p) in points.iter().enumerate() {
        if !all_finite && !pt_finite(*p) {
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

    let face_eps = (1e-4 * cell).max(4.0 * f32::EPSILON * max_abs_coord);
    let mut sum_dist = 0.0f64;
    let mut measured = 0usize;

    let mut q_idx = 0usize;
    while q_idx < points.len() {
        let p = points[q_idx];
        let origin_idx = q_idx;
        q_idx += stride;
        if !all_finite && !pt_finite(p) {
            continue;
        }
        let cx = fast_floor_i32((p[0] - min_x) * inv_cell);
        let cy = fast_floor_i32((p[1] - min_y) * inv_cell);
        let cz = fast_floor_i32((p[2] - min_z) * inv_cell);

        let (mut best_d2, mut saw_dup) = search_neighbor_shell_hash(
            points, &keys, &heads, &next, mask, origin_idx, p, cx, cy, cz, 1,
        );

        let cell_x0 = min_x + (cx as f32) * cell;
        let cell_y0 = min_y + (cy as f32) * cell;
        let cell_z0 = min_z + (cz as f32) * cell;
        let in_cell_bounds = (p[0] - cell_x0) >= -face_eps
            && (p[0] - cell_x0) <= cell + face_eps
            && (p[1] - cell_y0) >= -face_eps
            && (p[1] - cell_y0) <= cell + face_eps
            && (p[2] - cell_z0) >= -face_eps
            && (p[2] - cell_z0) <= cell + face_eps;
        let (ring1_lb, ring2_lb) = if in_cell_bounds {
            let dx_lo = (p[0] - cell_x0 - face_eps).max(0.0);
            let dx_hi = ((cell_x0 + cell) - p[0] - face_eps).max(0.0);
            let dy_lo = (p[1] - cell_y0 - face_eps).max(0.0);
            let dy_hi = ((cell_y0 + cell) - p[1] - face_eps).max(0.0);
            let dz_lo = (p[2] - cell_z0 - face_eps).max(0.0);
            let dz_hi = ((cell_z0 + cell) - p[2] - face_eps).max(0.0);
            let min_face_d = dx_lo.min(dx_hi).min(dy_lo).min(dy_hi).min(dz_lo).min(dz_hi);
            (
                (min_face_d + cell - 2.0 * face_eps).max(0.0),
                (min_face_d + 2.0 * cell - 3.0 * face_eps).max(0.0),
            )
        } else {
            (0.0, 0.0)
        };

        if !best_d2.is_finite() || best_d2 > ring1_lb * ring1_lb {
            let (d2_ring2, dup2) = search_neighbor_shell_hash(
                points, &keys, &heads, &next, mask, origin_idx, p, cx, cy, cz, 2,
            );
            if d2_ring2 < best_d2 {
                best_d2 = d2_ring2;
            }
            saw_dup |= dup2;
        }

        if !best_d2.is_finite() || best_d2 > ring2_lb * ring2_lb {
            for (j, &q) in points.iter().enumerate() {
                if j == origin_idx || (!all_finite && !pt_finite(q)) {
                    continue;
                }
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
                let (Some(nx), Some(ny), Some(nz)) =
                    (cx.checked_add(ox), cy.checked_add(oy), cz.checked_add(oz))
                else {
                    continue;
                };
                let key = pack_cell_key(nx, ny, nz);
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
    let bw = if cfg.boundary_weight.is_finite() {
        f64::from(cfg.boundary_weight.clamp(0.0, 1.0))
    } else {
        0.5
    };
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

    let height_f64 = (f64::from(max_z) - f64::from(min_z)).max(0.0);
    if !height_f64.is_finite() || height_f64 > f64::from(f32::MAX) {
        return 0.0;
    }
    let height = height_f64 as f32;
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
        if !all_finite && !pt_finite(*p) {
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
        bricks
            .get(slot as usize)
            .map_or(&ZERO_SLICES, |b| &b.slices)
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

    let mut interior = if cur[0] != 0 {
        slice_interior(
            cur[0], neg_x[0], pos_x[0], neg_y[0], pos_y[0], neg_z_top, cur[1],
        )
    } else {
        0
    };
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
    if cur[7] != 0 {
        interior += slice_interior(
            cur[7], neg_x[7], pos_x[7], neg_y[7], pos_y[7], cur[6], pos_z_bot,
        );
    }
    interior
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
    let nx_ext = if bx > 0 {
        (grid[idx - 1] >> 3) & COL0_4
    } else {
        0
    };
    let px_ext = if bx + 1 < nx_b {
        (grid[idx + 1] << 3) & COL3_4
    } else {
        0
    };
    let ny_ext = if by > 0 { grid[idx - nx_b] >> 12 } else { 0 };
    let py_ext = if by + 1 < ny_b {
        grid[idx + nx_b] << 12
    } else {
        0
    };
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
    let nx_ext = if bx > 0 {
        (grid[idx - 1] >> 1) & 0x5
    } else {
        0
    };
    let px_ext = if bx + 1 < nx_b {
        (grid[idx + 1] << 1) & 0xA
    } else {
        0
    };
    let ny_ext = if by > 0 {
        (grid[idx - nx_b] >> 2) & 0x3
    } else {
        0
    };
    let py_ext = if by + 1 < ny_b {
        (grid[idx + nx_b] << 2) & 0xC
    } else {
        0
    };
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
        dilate_4x4(
            &coarse[..plane_bricks],
            &mut tmp_a[..plane_bricks],
            nx_b,
            ny_b,
        );
        dilate_4x4(
            &tmp_a[..plane_bricks],
            &mut tmp_b[..plane_bricks],
            nx_b,
            ny_b,
        );
        erode_4x4(
            &tmp_b[..plane_bricks],
            &mut tmp_a[..plane_bricks],
            nx_b,
            ny_b,
        );
        erode_4x4(
            &tmp_a[..plane_bricks],
            &mut tmp_b[..plane_bricks],
            nx_b,
            ny_b,
        );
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

const DELAUNAY_EMPTY: usize = usize::MAX;

/// Reusable scratch buffers for multi-slice `O(N log N)` radial sweep-hull 2D Delaunay
/// triangulation (zero per-slice heap reallocations after warm-up).
struct DelaunayScratch {
    pts: Vec<(f64, f64)>,
    order: Vec<(f64, usize)>,
    triangles: Vec<usize>,
    halfedges: Vec<usize>,
    hull_prev: Vec<usize>,
    hull_next: Vec<usize>,
    hull_tri: Vec<usize>,
    hull_hash: Vec<usize>,
    edge_stack: Vec<usize>,
}

impl DelaunayScratch {
    fn new() -> Self {
        Self {
            pts: Vec::with_capacity(256),
            order: Vec::with_capacity(256),
            triangles: Vec::with_capacity(1024),
            halfedges: Vec::with_capacity(1024),
            hull_prev: Vec::with_capacity(256),
            hull_next: Vec::with_capacity(256),
            hull_tri: Vec::with_capacity(256),
            hull_hash: Vec::with_capacity(64),
            edge_stack: Vec::with_capacity(64),
        }
    }

    #[inline(always)]
    fn link(&mut self, a: usize, b: usize) {
        self.halfedges[a] = b;
        if b != DELAUNAY_EMPTY {
            self.halfedges[b] = a;
        }
    }

    #[inline(always)]
    fn add_triangle(
        &mut self,
        i0: usize,
        i1: usize,
        i2: usize,
        a: usize,
        b: usize,
        c: usize,
    ) -> usize {
        let t = self.triangles.len();
        self.triangles.push(i0);
        self.triangles.push(i1);
        self.triangles.push(i2);
        self.halfedges.push(DELAUNAY_EMPTY);
        self.halfedges.push(DELAUNAY_EMPTY);
        self.halfedges.push(DELAUNAY_EMPTY);
        self.link(t, a);
        self.link(t + 1, b);
        self.link(t + 2, c);
        t
    }

    /// Flip non-Delaunay interior diagonals iteratively starting from half-edge `start_a`.
    fn legalize(&mut self, start_a: usize) {
        self.edge_stack.clear();
        let mut a = start_a;
        let max_flips = self.triangles.len().saturating_mul(4).saturating_add(64);
        let mut flips = 0usize;

        loop {
            let b = self.halfedges[a];
            if b == DELAUNAY_EMPTY {
                let Some(next) = self.edge_stack.pop() else {
                    break;
                };
                a = next;
                continue;
            }

            let a_rem = a % 3;
            let a0 = a - a_rem;
            let al = if a_rem == 2 { a0 } else { a + 1 };
            let ar = if a_rem == 0 { a0 + 2 } else { a - 1 };
            let b_rem = b % 3;
            let b0 = b - b_rem;
            let br = if b_rem == 2 { b0 } else { b + 1 };
            let bl = if b_rem == 0 { b0 + 2 } else { b - 1 };

            let v0 = self.triangles[al];
            let p = self.triangles[ar];
            let v2 = self.triangles[a];
            let pl = self.triangles[bl];

            if in_circle_ccw(self.pts[v0], self.pts[v2], self.pts[pl], self.pts[p]) {
                if flips >= max_flips {
                    break;
                }
                flips += 1;
                self.triangles[al] = pl;
                self.triangles[br] = p;

                let hbr = self.halfedges[br];
                let hal = self.halfedges[al];

                self.link(a, hbr);
                if hbr == DELAUNAY_EMPTY {
                    self.hull_tri[v2] = a;
                }
                self.link(b, hal);
                if hal == DELAUNAY_EMPTY {
                    self.hull_tri[v0] = b;
                }
                self.link(al, br);

                self.edge_stack.push(bl);
            } else {
                let Some(next) = self.edge_stack.pop() else {
                    break;
                };
                a = next;
            }
        }
    }
}

#[inline(always)]
fn dist_sq_2d(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    dx * dx + dy * dy
}

/// Strictly positive iff `p` lies strictly inside the circumcircle of CCW triangle `(a, b, c)`.
#[inline(always)]
fn in_circle_ccw(a: (f64, f64), b: (f64, f64), c: (f64, f64), p: (f64, f64)) -> bool {
    let dx = a.0 - p.0;
    let dy = a.1 - p.1;
    let ex = b.0 - p.0;
    let ey = b.1 - p.1;
    let fx = c.0 - p.0;
    let fy = c.1 - p.1;

    let ap = dx * dx + dy * dy;
    let bp = ex * ex + ey * ey;
    let cp = fx * fx + fy * fy;

    dx * (ey * cp - bp * fy) - dy * (ex * cp - bp * fx) + ap * (ex * fy - ey * fx) > 0.0
}

#[inline(always)]
fn circumradius_sq_2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let ex = c.0 - a.0;
    let ey = c.1 - a.1;
    let bl = dx * dx + dy * dy;
    let cl = ex * ex + ey * ey;
    let d = dx * ey - dy * ex;
    if d.abs() < 1e-18 {
        return f64::INFINITY;
    }
    let inv_2d = 0.5 / d;
    let x = (ey * bl - dy * cl) * inv_2d;
    let y = (dx * cl - ex * bl) * inv_2d;
    x * x + y * y
}

#[inline(always)]
fn circumcenter_2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> (f64, f64) {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let ex = c.0 - a.0;
    let ey = c.1 - a.1;
    let bl = dx * dx + dy * dy;
    let cl = ex * ex + ey * ey;
    let inv_2d = 0.5 / (dx * ey - dy * ex);
    let x = (ey * bl - dy * cl) * inv_2d;
    let y = (dx * cl - ex * bl) * inv_2d;
    (a.0 + x, a.1 + y)
}

/// Monotonic CCW pseudo-angle in `[0.0, 1.0)` for `O(1)` advancing-hull hash lookup.
#[inline(always)]
fn hash_angle_key(dx: f64, dy: f64, hash_size: usize) -> usize {
    let denom = dx.abs() + dy.abs();
    if denom <= 0.0 {
        return 0;
    }
    let p = dx / denom;
    let angle = if dy > 0.0 {
        0.25 * (1.0 - p)
    } else {
        0.25 * (3.0 + p)
    };
    let idx = (angle * (hash_size as f64)) as usize;
    if idx >= hash_size {
        0
    } else {
        idx
    }
}

/// Exact 2D alpha-complex area via `O(N log N)` radial sweep-hull Delaunay triangulation
/// with division-free `R^2 <= alpha^2` triangle filtering.
///
/// Deduplicates input points before applying deterministic tie-break perturbation,
/// uses exact `f64::total_cmp` radial ordering, falls back to the 2D convex hull only
/// when fewer than 4 unique points exist, and returns `0.0` when `n >= 4` and every
/// triangle circumradius exceeds `alpha`.
fn alpha_shape_area_2d(
    raw_pts: &[(f64, f64)],
    alpha: f64,
    jitter_eps: f64,
    scratch: &mut DelaunayScratch,
) -> f64 {
    if raw_pts.len() < 3 {
        return 0.0;
    }

    // 0. Filter non-finite inputs and deduplicate BEFORE any deterministic perturbation.
    scratch.pts.clear();
    for &(x, y) in raw_pts {
        if x.is_finite() && y.is_finite() {
            scratch.pts.push((x, y));
        }
    }
    if scratch.pts.len() < 3 {
        return 0.0;
    }
    scratch
        .pts
        .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut unique_len = 1usize;
    for i in 1..scratch.pts.len() {
        let cur = scratch.pts[i];
        let mut is_dup = false;
        let mut j = unique_len;
        while j > 0 {
            j -= 1;
            let prev = scratch.pts[j];
            if cur.0 - prev.0 > 1e-12 {
                break;
            }
            if (cur.1 - prev.1).abs() <= 1e-12 {
                is_dup = true;
                break;
            }
        }
        if !is_dup {
            scratch.pts[unique_len] = cur;
            unique_len += 1;
        }
    }
    scratch.pts.truncate(unique_len);

    let n = scratch.pts.len();
    if n < 3 {
        return 0.0;
    }
    if n < 4 {
        return convex_hull_area_2d(&mut scratch.pts);
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    // Apply tiny deterministic perturbation to unique points to break grid cocircularities.
    for (i, p) in scratch.pts.iter_mut().enumerate() {
        let h1 = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / 16_777_216.0 - 0.5;
        let h2 = ((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f64 / 16_777_216.0 - 0.5;
        let px = p.0 + h1 * jitter_eps;
        let py = p.1 + h2 * jitter_eps;
        *p = (px, py);
        if px < min_x {
            min_x = px;
        }
        if px > max_x {
            max_x = px;
        }
        if py < min_y {
            min_y = py;
        }
        if py > max_y {
            max_y = py;
        }
    }

    let dmax = (max_x - min_x).max(max_y - min_y);
    if dmax < 1e-9 {
        return 0.0;
    }

    let mid = (0.5 * (min_x + max_x), 0.5 * (min_y + max_y));

    // 1. Seed triangle: i0 closest to bbox center, i1 closest to i0, i2 minimizing circumradius.
    let mut i0 = 0usize;
    let mut min_dist = f64::INFINITY;
    for (i, &p) in scratch.pts.iter().enumerate() {
        let d = dist_sq_2d(mid, p);
        if d < min_dist {
            min_dist = d;
            i0 = i;
        }
    }
    let p0 = scratch.pts[i0];

    let mut i1 = 0usize;
    min_dist = f64::INFINITY;
    for (i, &p) in scratch.pts.iter().enumerate() {
        if i == i0 {
            continue;
        }
        let d = dist_sq_2d(p0, p);
        if d < min_dist && d > 0.0 {
            min_dist = d;
            i1 = i;
        }
    }
    if !min_dist.is_finite() {
        return 0.0;
    }
    let p1 = scratch.pts[i1];

    let mut i2 = 0usize;
    let mut min_r2 = f64::INFINITY;
    for (i, &p) in scratch.pts.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let r2 = circumradius_sq_2d(p0, p1, p);
        if r2 < min_r2 {
            min_r2 = r2;
            i2 = i;
        }
    }
    if !min_r2.is_finite() {
        return 0.0;
    }

    if cross_2d(scratch.pts[i0], scratch.pts[i1], scratch.pts[i2]) < 0.0 {
        core::mem::swap(&mut i1, &mut i2);
    }

    let cc = circumcenter_2d(scratch.pts[i0], scratch.pts[i1], scratch.pts[i2]);

    // 2. Sort all point indices by exact `f64` radial squared distance from seed circumcenter.
    scratch.order.clear();
    for (i, &p) in scratch.pts.iter().enumerate() {
        scratch.order.push((dist_sq_2d(p, cc), i));
    }
    scratch
        .order
        .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // 3. Initialize advancing CCW convex hull and power-of-two angular hash table.
    scratch.triangles.clear();
    scratch.halfedges.clear();
    scratch.hull_prev.clear();
    scratch.hull_prev.resize(n, 0);
    scratch.hull_next.clear();
    scratch.hull_next.resize(n, 0);
    scratch.hull_tri.clear();
    scratch.hull_tri.resize(n, 0);

    let hash_size = (ceil_f32(sqrt_f32(n as f32)) as usize)
        .next_power_of_two()
        .max(8);
    let hash_mask = hash_size - 1;
    scratch.hull_hash.clear();
    scratch.hull_hash.resize(hash_size, DELAUNAY_EMPTY);

    let mut hull_start = i0;
    scratch.hull_next[i0] = i1;
    scratch.hull_prev[i1] = i0;
    scratch.hull_next[i1] = i2;
    scratch.hull_prev[i2] = i1;
    scratch.hull_next[i2] = i0;
    scratch.hull_prev[i0] = i2;

    scratch.hull_tri[i0] = 0;
    scratch.hull_tri[i1] = 1;
    scratch.hull_tri[i2] = 2;

    let k0 = hash_angle_key(
        scratch.pts[i0].0 - cc.0,
        scratch.pts[i0].1 - cc.1,
        hash_size,
    );
    let k1 = hash_angle_key(
        scratch.pts[i1].0 - cc.0,
        scratch.pts[i1].1 - cc.1,
        hash_size,
    );
    let k2 = hash_angle_key(
        scratch.pts[i2].0 - cc.0,
        scratch.pts[i2].1 - cc.1,
        hash_size,
    );
    scratch.hull_hash[k0] = i0;
    scratch.hull_hash[k1] = i1;
    scratch.hull_hash[k2] = i2;

    scratch.add_triangle(i0, i1, i2, DELAUNAY_EMPTY, DELAUNAY_EMPTY, DELAUNAY_EMPTY);

    // 4. Incremental radial insertion with O(1) angular hull lookup & local Lawson edge flips.
    let mut prev_p = (f64::NAN, f64::NAN);
    for k in 0..n {
        let i = scratch.order[k].1;
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let p = scratch.pts[i];
        if (p.0 - prev_p.0).abs() <= 1e-12 && (p.1 - prev_p.1).abs() <= 1e-12 {
            continue;
        }
        prev_p = p;

        // Scan backward (CW) in the CCW angle table so `start` lands just BEFORE `p` in CCW
        // order, letting the forward CCW walk hit the visible hull arc in 1-2 steps.
        let key = hash_angle_key(p.0 - cc.0, p.1 - cc.1, hash_size);
        let mut start = DELAUNAY_EMPTY;
        for j in 0..hash_size {
            let h_idx = key.wrapping_sub(j) & hash_mask;
            let cand = scratch.hull_hash[h_idx];
            if cand != DELAUNAY_EMPTY && scratch.hull_next[cand] != cand {
                start = cand;
                break;
            }
        }
        if start == DELAUNAY_EMPTY {
            start = hull_start;
        }

        // Locate a visible CCW hull edge e -> q where orient(p, e, q) < 0.
        start = scratch.hull_prev[start];
        let mut e = start;
        let mut found = true;
        loop {
            let q = scratch.hull_next[e];
            if cross_2d(p, scratch.pts[e], scratch.pts[q]) < 0.0 {
                break;
            }
            e = q;
            if e == start {
                found = false;
                break;
            }
        }
        if !found {
            continue;
        }

        // Walk backward to the earliest visible hull vertex so the entire visible arc is covered
        // in a single forward sweep.
        let walk_guard = e;
        loop {
            let prev = scratch.hull_prev[e];
            if cross_2d(p, scratch.pts[prev], scratch.pts[e]) < 0.0 {
                e = prev;
                if e == walk_guard {
                    break;
                }
            } else {
                break;
            }
        }

        // Add first triangle (e, i, q) and legalize its interior edge.
        let mut q = scratch.hull_next[e];
        let t0 = scratch.add_triangle(e, i, q, DELAUNAY_EMPTY, DELAUNAY_EMPTY, scratch.hull_tri[e]);
        scratch.hull_tri[e] = t0;
        scratch.hull_tri[i] = t0 + 1;
        scratch.legalize(t0 + 2);

        // Walk forward along the remaining visible hull edges.
        loop {
            let next = scratch.hull_next[q];
            if cross_2d(p, scratch.pts[q], scratch.pts[next]) >= 0.0 {
                break;
            }
            let t = scratch.add_triangle(
                q,
                i,
                next,
                scratch.hull_tri[i],
                DELAUNAY_EMPTY,
                scratch.hull_tri[q],
            );
            scratch.hull_tri[i] = t + 1;
            scratch.hull_next[q] = q; // mark removed from advancing hull
            scratch.legalize(t + 2);
            q = next;
        }

        // Splice vertex `i` into the CCW hull between `e` and `q`.
        scratch.hull_next[e] = i;
        scratch.hull_prev[i] = e;
        scratch.hull_next[i] = q;
        scratch.hull_prev[q] = i;
        hull_start = e;

        scratch.hull_hash[key] = i;
        let ke = hash_angle_key(scratch.pts[e].0 - cc.0, scratch.pts[e].1 - cc.1, hash_size);
        scratch.hull_hash[ke] = e;
    }

    // 5. Division-free alpha-complex area sum:
    //    R^2 = (ab^2 * bc^2 * ca^2) / (4 * cross^2) <= alpha^2
    //    <=> ab^2 * bc^2 * ca^2 <= (4 * alpha^2) * cross^2.
    let four_alpha_sq = 4.0 * alpha * alpha;
    let mut alpha_area = 0.0f64;
    let tris = &scratch.triangles;
    let pts = &scratch.pts;

    let mut t = 0usize;
    while t + 3 <= tris.len() {
        let a = pts[tris[t]];
        let b = pts[tris[t + 1]];
        let c = pts[tris[t + 2]];
        let abx = b.0 - a.0;
        let aby = b.1 - a.1;
        let ab2 = abx * abx + aby * aby;
        if ab2 <= four_alpha_sq {
            let bcx = c.0 - b.0;
            let bcy = c.1 - b.1;
            let bc2 = bcx * bcx + bcy * bcy;
            if bc2 <= four_alpha_sq {
                let cax = a.0 - c.0;
                let cay = a.1 - c.1;
                let ca2 = cax * cax + cay * cay;
                if ca2 <= four_alpha_sq {
                    let cross = abx * (-cay) - aby * (-cax);
                    let cross2 = cross * cross;
                    if ab2 * bc2 * ca2 <= four_alpha_sq * cross2 + 1e-18 {
                        alpha_area += 0.5 * cross.abs();
                    }
                }
            }
        }
        t += 3;
    }

    alpha_area
}
