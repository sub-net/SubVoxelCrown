//! Two-level Amanatides-Woo 3D Bitmask DDA Raycaster, 4-Ray Packet DDA,
//! Sky-View Factor (SVF), Nozzle Spray Penetration, and Variable-Rate `L/ha` Spray Mapping.
//!
//! Pure `#![no_std]` + `alloc` implementation with zero heap allocations per ray:
//! - Coarse DDA tests a cache-line-compact 1-bit brick occupancy bitset (`occ_bits`) before
//!   touching `slots: &[u32]`, and on large grids (`>= 512` slots) skips empty `2x2x2`
//!   super-bricks in a single jump via `macro_bits`, with `#[cold]` O(1) hash fallback
//! - Fine DDA steps local voxels `(lx, ly, lz)` with register-resident Z-slice caching,
//!   incremental bit-position stepping, and empty-Z fast-skip
//! - 4-ray packet DDA (`raycast_dda_packet4`) amortizes grid metadata 4x, runs a 4-wide
//!   SIMD-friendly AABB slab clip, and dispatches active lanes via register-resident static
//!   unrolling directly into dense brick traversal

use alloc::vec::Vec;

use crate::brick::Brick64;
use crate::grid::{DenseLutRef, SparseBrickGrid};
use crate::math::{exp_f64, sin_cos_f32, sqrt_f32};

/// Minimum dense LUT slot count to enable `2x2x2` `macro_bits` super-brick skipping.
const MACRO_SKIP_MIN_SLOTS: usize = 512;

/// `cos(pi * (3 - sqrt(5)))` for trig-free Fibonacci hemisphere stepping.
const COS_GOLDEN_ANGLE: f64 = -0.737_368_878_078_319_7;
/// `sin(pi * (3 - sqrt(5)))` for trig-free Fibonacci hemisphere stepping.
const SIN_GOLDEN_ANGLE: f64 = 0.675_490_294_261_523_8;

/// `cos(2 * golden_angle)` and `sin(2 * golden_angle)` for 4-lane Fibonacci initialization.
const COS_2_GOLDEN: f64 = 0.087_425_724_716_960_12;
const SIN_2_GOLDEN: f64 = -0.996_171_040_864_827_8;

/// `cos(3 * golden_angle)` and `sin(3 * golden_angle)` for 4-lane Fibonacci initialization.
const COS_3_GOLDEN: f64 = 0.608_438_860_978_862_6;
const SIN_3_GOLDEN: f64 = 0.793_600_751_291_696;

/// `cos(4 * golden_angle)` and `sin(4 * golden_angle)` for 4-lane Fibonacci packet stepping.
const COS_4_GOLDEN: f64 = -0.984_713_485_315_430_3;
const SIN_4_GOLDEN: f64 = -0.174_181_950_379_305_66;

/// Result of a 3D bitmask DDA ray intersection with an occupied voxel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Distance along the unit ray direction from `origin` to the hit point in metres.
    pub distance_m: f32,
    /// World-space intersection point `[x, y, z]` in metres.
    pub position_m: [f32; 3],
    /// Global integer voxel coordinates `[vx, vy, vz]` of the hit voxel.
    pub voxel: [i32; 3],
    /// Outward face normal `[-1|0|1; 3]` of the entered voxel face (`[0, 0, 0]` if ray originated inside).
    pub normal: [i8; 3],
}

/// Configuration for side-row sprayer nozzle penetration raycasting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NozzleConfig {
    /// Nozzle world position `[x, y, z]` in metres.
    pub origin_m: [f32; 3],
    /// Aim direction `[dx, dy, dz]` toward the canopy row (normalized internally).
    pub aim_dir: [f32; 3],
    /// Fan half-angle in radians (e.g., `0.5236` rad ≈ 30 deg).
    pub fan_half_angle_rad: f32,
    /// Number of fan rays to cast across `[-fan_half_angle_rad, +fan_half_angle_rad]`.
    pub n_rays: usize,
    /// Maximum spray travel distance in metres.
    pub max_dist_m: f32,
    /// Beer-Lambert optical extinction coefficient per metre of occupied canopy path (`1/m`).
    pub extinction_coeff: f32,
}

impl Default for NozzleConfig {
    fn default() -> Self {
        Self {
            origin_m: [0.0, -1.5, 1.2],
            aim_dir: [0.0, 1.0, 0.0],
            fan_half_angle_rad: core::f32::consts::FRAC_PI_6,
            n_rays: 64,
            max_dist_m: 4.5,
            extinction_coeff: 1.8,
        }
    }
}

/// Nozzle spray penetration and Beer-Lambert optical interception statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SprayPenetration {
    /// Fraction of fan rays that hit at least one occupied voxel (`0.0..=1.0`).
    pub hit_fraction: f32,
    /// Mean distance from nozzle to first occupied voxel in metres (among hitting rays).
    pub mean_first_hit_m: f32,
    /// Mean occupied optical path length through the canopy in metres (among hitting rays).
    pub mean_optical_depth_m: f32,
    /// Mean Beer-Lambert exit transmission ratio `exp(-k * L_occ)` across all fan rays (`0.0..=1.0`).
    pub exit_transmission: f32,
    /// Mean Beer-Lambert interception ratio `1.0 - exit_transmission` (`0.0..=1.0`).
    pub interception_ratio: f32,
    /// Total number of fan rays cast.
    pub rays_cast: u32,
}

/// Per-tree canopy summary input for variable-rate spray dosage mapping.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TreeSprayInput {
    /// Tree or planting slot identifier.
    pub tree_id: u32,
    /// Tree center X coordinate in metres.
    pub x_m: f32,
    /// Tree center Y coordinate in metres.
    pub y_m: f32,
    /// Effective solid canopy volume in `m^3` (`CanopyMetrics::voxel_volume_m3`).
    pub effective_volume_m3: f32,
    /// Internal canopy porosity ratio in `0.0..=1.0` (`CanopyMetrics::porosity_ratio`).
    pub porosity_ratio: f32,
}

/// Configuration for variable-rate spray application dosage (`L/ha`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SprayMapConfig {
    /// Nominal reference spray volume rate in `L/ha`.
    pub base_l_ha: f32,
    /// Reference full-canopy effective volume in `m^3`.
    pub ref_volume_m3: f32,
    /// Porosity discount factor `alpha_void` in `[0.0, 1.0]`.
    pub alpha_void: f32,
    /// Minimum active dosage in `L/ha` for non-gap trees.
    pub min_l_ha: f32,
    /// Maximum active dosage in `L/ha`.
    pub max_l_ha: f32,
    /// Effective volume threshold in `m^3` at or below which nozzles shut off (`0.0 L/ha`).
    pub gap_threshold_m3: f32,
}

impl Default for SprayMapConfig {
    fn default() -> Self {
        Self {
            base_l_ha: 500.0,
            ref_volume_m3: 1.0,
            alpha_void: 0.35,
            min_l_ha: 100.0,
            max_l_ha: 1000.0,
            gap_threshold_m3: 0.02,
        }
    }
}

/// Variable-rate spray prescription cell output.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SprayCell {
    /// Tree or planting slot identifier.
    pub tree_id: u32,
    /// Cell center X coordinate in metres.
    pub x_m: f32,
    /// Cell center Y coordinate in metres.
    pub y_m: f32,
    /// Prescribed spray volume rate in `L/ha` (`0.0` when shut off over gaps).
    pub dose_l_ha: f32,
    /// `true` when nozzle shutoff is active over an empty canopy gap.
    pub shutoff: bool,
}

enum FineHitRaw {
    Miss,
    Hit {
        t_cur: f32,
        lx: i32,
        ly: i32,
        lz: i32,
        axis: i8,
    },
}

/// Inline 2-instruction integer floor for bounded voxel coordinates.
#[inline(always)]
fn fast_floor_i32(x: f32) -> i32 {
    let i = x as i32;
    i - i32::from(x < (i as f32))
}

/// Compute slab `(t_near, t_far, inv_d, step)` along one axis without swap branches.
#[inline(always)]
fn slab_axis(ro: f32, d: f32, bmin: f32, bmax: f32) -> (f32, f32, f32, i32) {
    if d.abs() > 1e-9 {
        let id = 1.0 / d;
        let t0 = (bmin - ro) * id;
        let t1 = (bmax - ro) * id;
        let step = if d > 0.0 { 1 } else { -1 };
        (t0.min(t1), t0.max(t1), id, step)
    } else if ro >= bmin && ro < bmax {
        (f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY, 0)
    } else {
        (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, 0)
    }
}

/// Compute 3-axis AABB slab intersection `(t_enter, t_exit, enter_axis, inv_d, step)`
/// with a branchless 3-division fast path when all direction components exceed `1e-9`.
#[inline(always)]
fn slab_aabb_3d(
    ro: [f32; 3],
    rd: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
    max_t_vox: f32,
) -> (f32, f32, i8, [f32; 3], [i32; 3]) {
    let (tx_near, tx_far, inv_x, sx, ty_near, ty_far, inv_y, sy, tz_near, tz_far, inv_z, sz) =
        if rd[0].abs() > 1e-9 && rd[1].abs() > 1e-9 && rd[2].abs() > 1e-9 {
            let ix = 1.0 / rd[0];
            let iy = 1.0 / rd[1];
            let iz = 1.0 / rd[2];
            let tx0 = (bmin[0] - ro[0]) * ix;
            let tx1 = (bmax[0] - ro[0]) * ix;
            let ty0 = (bmin[1] - ro[1]) * iy;
            let ty1 = (bmax[1] - ro[1]) * iy;
            let tz0 = (bmin[2] - ro[2]) * iz;
            let tz1 = (bmax[2] - ro[2]) * iz;
            (
                tx0.min(tx1),
                tx0.max(tx1),
                ix,
                if rd[0] > 0.0 { 1 } else { -1 },
                ty0.min(ty1),
                ty0.max(ty1),
                iy,
                if rd[1] > 0.0 { 1 } else { -1 },
                tz0.min(tz1),
                tz0.max(tz1),
                iz,
                if rd[2] > 0.0 { 1 } else { -1 },
            )
        } else {
            let (txn, txf, ix, sx) = slab_axis(ro[0], rd[0], bmin[0], bmax[0]);
            let (tyn, tyf, iy, sy) = slab_axis(ro[1], rd[1], bmin[1], bmax[1]);
            let (tzn, tzf, iz, sz) = slab_axis(ro[2], rd[2], bmin[2], bmax[2]);
            (txn, txf, ix, sx, tyn, tyf, iy, sy, tzn, tzf, iz, sz)
        };

    let t_enter = 0.0f32.max(tx_near).max(ty_near).max(tz_near);
    let t_exit = max_t_vox.min(tx_far).min(ty_far).min(tz_far);
    let enter_axis = if t_enter == 0.0 {
        -1
    } else if tx_near >= ty_near && tx_near >= tz_near {
        0
    } else if ty_near >= tz_near {
        1
    } else {
        2
    };
    (t_enter, t_exit, enter_axis, [inv_x, inv_y, inv_z], [sx, sy, sz])
}

/// Compute initial global voxel coordinate on one axis at `t_enter`, clamping inside `[min_b*8, (max_b+1)*8-1]`
/// and breaking exact-boundary ties symmetrically for negative ray directions.
#[inline(always)]
fn initial_voxel(
    ro: f32,
    rd: f32,
    t_enter: f32,
    is_enter_axis: bool,
    step: i32,
    min_b: i32,
    max_b: i32,
) -> i32 {
    let min_v = min_b * 8;
    let max_v = (max_b + 1) * 8 - 1;
    if is_enter_axis && t_enter > 0.0 {
        return if step > 0 { min_v } else { max_v };
    }
    let coord = ro + rd * t_enter;
    let mut v = fast_floor_i32(coord);
    if step < 0 && coord == (v as f32) {
        v -= 1;
    }
    v.clamp(min_v, max_v)
}

#[inline(always)]
fn local_entry(ro: f32, rd: f32, t: f32, brick_base_v: i32, step: i32) -> i32 {
    let coord = ro + rd * t - (brick_base_v as f32);
    let c = coord.clamp(0.0, 8.0);
    let mut l = c as i32;
    if step < 0 && coord == (l as f32) {
        l -= 1;
    }
    l.clamp(0, 7)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn finish_ray_hit(
    t_cur: f32,
    t_exit: f32,
    origin: [f32; 3],
    rd: [f32; 3],
    step: [i32; 3],
    voxel_size_m: f32,
    max_dist_m: f32,
    bx: i32,
    by: i32,
    bz: i32,
    lx: i32,
    ly: i32,
    lz: i32,
    axis: i8,
) -> Option<RayHit> {
    if t_cur > t_exit {
        return None;
    }
    let dist_m = t_cur.max(0.0) * voxel_size_m;
    if dist_m <= max_dist_m + 1e-5 {
        let clamped_dist = dist_m.min(max_dist_m);
        let normal = match axis {
            0 => [(-step[0]) as i8, 0, 0],
            1 => [0, (-step[1]) as i8, 0],
            2 => [0, 0, (-step[2]) as i8],
            _ => [0, 0, 0],
        };
        Some(RayHit {
            distance_m: clamped_dist,
            position_m: [
                origin[0] + rd[0] * clamped_dist,
                origin[1] + rd[1] * clamped_dist,
                origin[2] + rd[2] * clamped_dist,
            ],
            voxel: [bx * 8 + lx, by * 8 + ly, bz * 8 + lz],
            normal,
        })
    } else {
        None
    }
}

/// Fast single-axis fine DDA inside one `8x8x8` bitmask brick with register-resident
/// Z-slice caching (X and Y steps perform zero slice memory loads or empty-slice tests).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn traverse_brick_hit_core(
    brick: &Brick64,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    step: [i32; 3],
    bx: i32,
    by: i32,
    bz: i32,
    t_brick_enter: f32,
    t_brick_exit: f32,
    last_axis: i8,
    t_delta_v: [f32; 3],
) -> FineHitRaw {
    let [sx, sy, sz] = step;
    let vx0 = bx * 8;
    let vy0 = by * 8;
    let vz0 = bz * 8;

    let mut lx = if last_axis == 0 && t_brick_enter > 0.0 {
        if sx > 0 { 0 } else { 7 }
    } else {
        local_entry(ro[0], rd[0], t_brick_enter, vx0, sx)
    };
    let mut ly = if last_axis == 1 && t_brick_enter > 0.0 {
        if sy > 0 { 0 } else { 7 }
    } else {
        local_entry(ro[1], rd[1], t_brick_enter, vy0, sy)
    };
    let mut lz = if last_axis == 2 && t_brick_enter > 0.0 {
        if sz > 0 { 0 } else { 7 }
    } else {
        local_entry(ro[2], rd[2], t_brick_enter, vz0, sz)
    };

    let mut t_max_vx = if sx != 0 {
        ((vx0 + lx + i32::from(sx > 0)) as f32 - ro[0]) * inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_vy = if sy != 0 {
        ((vy0 + ly + i32::from(sy > 0)) as f32 - ro[1]) * inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_vz = if sz != 0 {
        ((vz0 + lz + i32::from(sz > 0)) as f32 - ro[2]) * inv_d[2]
    } else {
        f32::INFINITY
    };

    let [t_delta_vx, t_delta_vy, t_delta_vz] = t_delta_v;
    let mut t_cur = t_brick_enter;
    let mut fine_axis = last_axis;
    let mut slice = brick.slices[(lz & 7) as usize];

    // Skip leading empty Z-slices before entering the tight X/Y hot loop.
    while slice == 0 {
        if t_max_vz >= t_brick_exit {
            return FineHitRaw::Miss;
        }
        while t_max_vx < t_max_vz {
            t_max_vx += t_delta_vx;
            lx += sx;
        }
        while t_max_vy < t_max_vz {
            t_max_vy += t_delta_vy;
            ly += sy;
        }
        t_cur = t_max_vz;
        t_max_vz += t_delta_vz;
        lz += sz;
        if ((lx | ly | lz) & !7) != 0 {
            return FineHitRaw::Miss;
        }
        fine_axis = 2;
        slice = brick.slices[(lz & 7) as usize];
    }

    let step_bit_x = sx as u32;
    let step_bit_y = (sy << 3) as u32;
    let mut bit_pos = ((ly << 3) | lx) as u32;

    loop {
        if ((slice >> (bit_pos & 63)) & 1) != 0 {
            return FineHitRaw::Hit {
                t_cur,
                lx,
                ly,
                lz,
                axis: fine_axis,
            };
        }

        if t_max_vx <= t_max_vy && t_max_vx <= t_max_vz {
            t_cur = t_max_vx;
            t_max_vx += t_delta_vx;
            lx += sx;
            if (lx & !7) != 0 {
                break;
            }
            bit_pos = bit_pos.wrapping_add(step_bit_x);
            fine_axis = 0;
        } else if t_max_vy <= t_max_vz {
            t_cur = t_max_vy;
            t_max_vy += t_delta_vy;
            ly += sy;
            if (ly & !7) != 0 {
                break;
            }
            bit_pos = bit_pos.wrapping_add(step_bit_y);
            fine_axis = 1;
        } else {
            t_cur = t_max_vz;
            t_max_vz += t_delta_vz;
            lz += sz;
            if (lz & !7) != 0 {
                break;
            }
            fine_axis = 2;
            slice = brick.slices[(lz & 7) as usize];
            if slice == 0 {
                loop {
                    if t_max_vz >= t_brick_exit {
                        return FineHitRaw::Miss;
                    }
                    while t_max_vx < t_max_vz {
                        t_max_vx += t_delta_vx;
                        lx += sx;
                    }
                    while t_max_vy < t_max_vz {
                        t_max_vy += t_delta_vy;
                        ly += sy;
                    }
                    t_cur = t_max_vz;
                    t_max_vz += t_delta_vz;
                    lz += sz;
                    if ((lx | ly | lz) & !7) != 0 {
                        return FineHitRaw::Miss;
                    }
                    slice = brick.slices[(lz & 7) as usize];
                    if slice != 0 {
                        break;
                    }
                }
                bit_pos = ((ly << 3) | lx) as u32;
            }
        }
    }

    FineHitRaw::Miss
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn raycast_dda_dense_small(
    bricks: &[Brick64],
    lut: &DenseLutRef<'_>,
    voxel_size_m: f32,
    origin: [f32; 3],
    max_dist_m: f32,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    step: [i32; 3],
    t_enter: f32,
    t_exit: f32,
    enter_axis: i8,
    bx0: i32,
    by0: i32,
    bz0: i32,
    t_delta_v: [f32; 3],
    mut t_max_bx: f32,
    mut t_max_by: f32,
    mut t_max_bz: f32,
) -> Option<RayHit> {
    let [sx, sy, sz] = step;
    let t_delta_bx = 8.0 * t_delta_v[0];
    let t_delta_by = 8.0 * t_delta_v[1];
    let t_delta_bz = 8.0 * t_delta_v[2];

    let min_bx = i32::from(lut.min_b[0]);
    let min_by = i32::from(lut.min_b[1]);
    let min_bz = i32::from(lut.min_b[2]);
    let [nx, ny, nz] = lut.dims;
    let nx_u32 = nx as u32;
    let ny_u32 = ny as u32;
    let nz_u32 = nz as u32;

    let mut rx = (bx0 - min_bx) as u32;
    let mut ry = (by0 - min_by) as u32;
    let mut rz = (bz0 - min_bz) as u32;
    if rx >= nx_u32 || ry >= ny_u32 || rz >= nz_u32 {
        return None;
    }

    let usx = sx as u32;
    let usy = sy as u32;
    let usz = sz as u32;
    let stride_x = (sx as isize) as usize;
    let stride_y = ((sy as isize) * (nx as isize)) as usize;
    let stride_z = ((sz as isize) * ((nx * ny) as isize)) as usize;
    let mut lut_idx = ((rz as usize) * ny + (ry as usize)) * nx + (rx as usize);
    let slots = lut.slots;
    let occ_bits = lut.occ_bits;

    let mut t_brick_enter = t_enter;
    let mut last_axis = enter_axis;

    while let Some(&occ_word) = occ_bits.get(lut_idx >> 6) {
        if ((occ_word >> (lut_idx & 63)) & 1) != 0 {
            if let Some(&slot) = slots.get(lut_idx) {
                if let Some(brick) = bricks.get(slot as usize) {
                    let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(t_exit);
                    let bx = min_bx + rx as i32;
                    let by = min_by + ry as i32;
                    let bz = min_bz + rz as i32;
                    if let FineHitRaw::Hit {
                        t_cur,
                        lx,
                        ly,
                        lz,
                        axis,
                    } = traverse_brick_hit_core(
                        brick,
                        ro,
                        rd,
                        inv_d,
                        step,
                        bx,
                        by,
                        bz,
                        t_brick_enter,
                        t_brick_exit,
                        last_axis,
                        t_delta_v,
                    ) {
                        return finish_ray_hit(
                            t_cur,
                            t_exit,
                            origin,
                            rd,
                            step,
                            voxel_size_m,
                            max_dist_m,
                            bx,
                            by,
                            bz,
                            lx,
                            ly,
                            lz,
                            axis,
                        );
                    }
                }
            }
        }

        if t_max_bx <= t_max_by && t_max_bx <= t_max_bz {
            t_brick_enter = t_max_bx;
            if t_brick_enter > t_exit {
                break;
            }
            t_max_bx += t_delta_bx;
            rx = rx.wrapping_add(usx);
            if rx >= nx_u32 {
                break;
            }
            lut_idx = lut_idx.wrapping_add(stride_x);
            last_axis = 0;
        } else if t_max_by <= t_max_bz {
            t_brick_enter = t_max_by;
            if t_brick_enter > t_exit {
                break;
            }
            t_max_by += t_delta_by;
            ry = ry.wrapping_add(usy);
            if ry >= ny_u32 {
                break;
            }
            lut_idx = lut_idx.wrapping_add(stride_y);
            last_axis = 1;
        } else {
            t_brick_enter = t_max_bz;
            if t_brick_enter > t_exit {
                break;
            }
            t_max_bz += t_delta_bz;
            rz = rz.wrapping_add(usz);
            if rz >= nz_u32 {
                break;
            }
            lut_idx = lut_idx.wrapping_add(stride_z);
            last_axis = 2;
        }
    }

    None
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn raycast_dda_dense_macro(
    bricks: &[Brick64],
    lut: &DenseLutRef<'_>,
    voxel_size_m: f32,
    origin: [f32; 3],
    max_dist_m: f32,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    step: [i32; 3],
    t_enter: f32,
    t_exit: f32,
    enter_axis: i8,
    bx0: i32,
    by0: i32,
    bz0: i32,
    t_delta_v: [f32; 3],
    mut t_max_bx: f32,
    mut t_max_by: f32,
    mut t_max_bz: f32,
) -> Option<RayHit> {
    let [sx, sy, sz] = step;
    let t_delta_bx = 8.0 * t_delta_v[0];
    let t_delta_by = 8.0 * t_delta_v[1];
    let t_delta_bz = 8.0 * t_delta_v[2];

    let min_bx = i32::from(lut.min_b[0]);
    let min_by = i32::from(lut.min_b[1]);
    let min_bz = i32::from(lut.min_b[2]);
    let [nx, ny, nz] = lut.dims;
    let nx_u32 = nx as u32;
    let ny_u32 = ny as u32;
    let nz_u32 = nz as u32;

    let mut rx = (bx0 - min_bx) as u32;
    let mut ry = (by0 - min_by) as u32;
    let mut rz = (bz0 - min_bz) as u32;
    if rx >= nx_u32 || ry >= ny_u32 || rz >= nz_u32 {
        return None;
    }

    let usx = sx as u32;
    let usy = sy as u32;
    let usz = sz as u32;
    let sx_pos = u32::from(sx > 0);
    let sy_pos = u32::from(sy > 0);
    let sz_pos = u32::from(sz > 0);
    let stride_x = (sx as isize) as usize;
    let stride_y = ((sy as isize) * (nx as isize)) as usize;
    let stride_z = ((sz as isize) * ((nx * ny) as isize)) as usize;
    let mut lut_idx = ((rz as usize) * ny + (ry as usize)) * nx + (rx as usize);

    let slots = lut.slots;
    let occ_bits = lut.occ_bits;
    let macro_bits = lut.macro_bits;
    let [mx_dim, my_dim, _] = lut.macro_dims;
    let m_stride_z = mx_dim * my_dim;

    let mut t_brick_enter = t_enter;
    let mut last_axis = enter_axis;

    loop {
        let midx =
            ((rz >> 1) as usize) * m_stride_z + ((ry >> 1) as usize) * mx_dim + ((rx >> 1) as usize);
        let Some(&mword) = macro_bits.get(midx >> 6) else {
            break;
        };
        if ((mword >> (midx & 63)) & 1) == 0 {
            // Entire 2x2x2 super-brick is empty: advance directly to its exit face.
            let extra_x = sx != 0 && ((rx & 1) ^ sx_pos) == 1 && rx.wrapping_add(usx) < nx_u32;
            let extra_y = sy != 0 && ((ry & 1) ^ sy_pos) == 1 && ry.wrapping_add(usy) < ny_u32;
            let extra_z = sz != 0 && ((rz & 1) ^ sz_pos) == 1 && rz.wrapping_add(usz) < nz_u32;

            let t_exit_mx = if extra_x { t_max_bx + t_delta_bx } else { t_max_bx };
            let t_exit_my = if extra_y { t_max_by + t_delta_by } else { t_max_by };
            let t_exit_mz = if extra_z { t_max_bz + t_delta_bz } else { t_max_bz };

            if t_exit_mx <= t_exit_my && t_exit_mx <= t_exit_mz {
                t_brick_enter = t_exit_mx;
                if t_brick_enter > t_exit {
                    break;
                }
                if t_max_by < t_exit_mx {
                    t_max_by += t_delta_by;
                    ry = ry.wrapping_add(usy);
                    lut_idx = lut_idx.wrapping_add(stride_y);
                }
                if t_max_bz < t_exit_mx {
                    t_max_bz += t_delta_bz;
                    rz = rz.wrapping_add(usz);
                    lut_idx = lut_idx.wrapping_add(stride_z);
                }
                t_max_bx = t_exit_mx + t_delta_bx;
                if extra_x {
                    rx = rx.wrapping_add(usx).wrapping_add(usx);
                    lut_idx = lut_idx.wrapping_add(stride_x).wrapping_add(stride_x);
                } else {
                    rx = rx.wrapping_add(usx);
                    lut_idx = lut_idx.wrapping_add(stride_x);
                }
                if rx >= nx_u32 {
                    break;
                }
                last_axis = 0;
            } else if t_exit_my <= t_exit_mz {
                t_brick_enter = t_exit_my;
                if t_brick_enter > t_exit {
                    break;
                }
                if t_max_bx <= t_exit_my {
                    t_max_bx += t_delta_bx;
                    rx = rx.wrapping_add(usx);
                    lut_idx = lut_idx.wrapping_add(stride_x);
                }
                if t_max_bz < t_exit_my {
                    t_max_bz += t_delta_bz;
                    rz = rz.wrapping_add(usz);
                    lut_idx = lut_idx.wrapping_add(stride_z);
                }
                t_max_by = t_exit_my + t_delta_by;
                if extra_y {
                    ry = ry.wrapping_add(usy).wrapping_add(usy);
                    lut_idx = lut_idx.wrapping_add(stride_y).wrapping_add(stride_y);
                } else {
                    ry = ry.wrapping_add(usy);
                    lut_idx = lut_idx.wrapping_add(stride_y);
                }
                if ry >= ny_u32 {
                    break;
                }
                last_axis = 1;
            } else {
                t_brick_enter = t_exit_mz;
                if t_brick_enter > t_exit {
                    break;
                }
                if t_max_bx <= t_exit_mz {
                    t_max_bx += t_delta_bx;
                    rx = rx.wrapping_add(usx);
                    lut_idx = lut_idx.wrapping_add(stride_x);
                }
                if t_max_by <= t_exit_mz {
                    t_max_by += t_delta_by;
                    ry = ry.wrapping_add(usy);
                    lut_idx = lut_idx.wrapping_add(stride_y);
                }
                t_max_bz = t_exit_mz + t_delta_bz;
                if extra_z {
                    rz = rz.wrapping_add(usz).wrapping_add(usz);
                    lut_idx = lut_idx.wrapping_add(stride_z).wrapping_add(stride_z);
                } else {
                    rz = rz.wrapping_add(usz);
                    lut_idx = lut_idx.wrapping_add(stride_z);
                }
                if rz >= nz_u32 {
                    break;
                }
                last_axis = 2;
            }
            continue;
        }

        let Some(&occ_word) = occ_bits.get(lut_idx >> 6) else {
            break;
        };
        if ((occ_word >> (lut_idx & 63)) & 1) != 0 {
            if let Some(&slot) = slots.get(lut_idx) {
                if let Some(brick) = bricks.get(slot as usize) {
                    let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(t_exit);
                    let bx = min_bx + rx as i32;
                    let by = min_by + ry as i32;
                    let bz = min_bz + rz as i32;
                    if let FineHitRaw::Hit {
                        t_cur,
                        lx,
                        ly,
                        lz,
                        axis,
                    } = traverse_brick_hit_core(
                        brick,
                        ro,
                        rd,
                        inv_d,
                        step,
                        bx,
                        by,
                        bz,
                        t_brick_enter,
                        t_brick_exit,
                        last_axis,
                        t_delta_v,
                    ) {
                        return finish_ray_hit(
                            t_cur,
                            t_exit,
                            origin,
                            rd,
                            step,
                            voxel_size_m,
                            max_dist_m,
                            bx,
                            by,
                            bz,
                            lx,
                            ly,
                            lz,
                            axis,
                        );
                    }
                }
            }
        }

        if t_max_bx <= t_max_by && t_max_bx <= t_max_bz {
            t_brick_enter = t_max_bx;
            if t_brick_enter > t_exit {
                break;
            }
            t_max_bx += t_delta_bx;
            rx = rx.wrapping_add(usx);
            if rx >= nx_u32 {
                break;
            }
            lut_idx = lut_idx.wrapping_add(stride_x);
            last_axis = 0;
        } else if t_max_by <= t_max_bz {
            t_brick_enter = t_max_by;
            if t_brick_enter > t_exit {
                break;
            }
            t_max_by += t_delta_by;
            ry = ry.wrapping_add(usy);
            if ry >= ny_u32 {
                break;
            }
            lut_idx = lut_idx.wrapping_add(stride_y);
            last_axis = 1;
        } else {
            t_brick_enter = t_max_bz;
            if t_brick_enter > t_exit {
                break;
            }
            t_max_bz += t_delta_bz;
            rz = rz.wrapping_add(usz);
            if rz >= nz_u32 {
                break;
            }
            lut_idx = lut_idx.wrapping_add(stride_z);
            last_axis = 2;
        }
    }

    None
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn raycast_dda_dense(
    bricks: &[Brick64],
    lut: &DenseLutRef<'_>,
    voxel_size_m: f32,
    min_b: [i32; 3],
    max_b: [i32; 3],
    origin: [f32; 3],
    max_dist_m: f32,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    step: [i32; 3],
    t_enter: f32,
    t_exit: f32,
    enter_axis: i8,
) -> Option<RayHit> {
    let [sx, sy, sz] = step;

    let bx0 = initial_voxel(ro[0], rd[0], t_enter, enter_axis == 0, sx, min_b[0], max_b[0]) >> 3;
    let by0 = initial_voxel(ro[1], rd[1], t_enter, enter_axis == 1, sy, min_b[1], max_b[1]) >> 3;
    let bz0 = initial_voxel(ro[2], rd[2], t_enter, enter_axis == 2, sz, min_b[2], max_b[2]) >> 3;

    let t_delta_vx = if sx != 0 { inv_d[0].abs() } else { f32::INFINITY };
    let t_delta_vy = if sy != 0 { inv_d[1].abs() } else { f32::INFINITY };
    let t_delta_vz = if sz != 0 { inv_d[2].abs() } else { f32::INFINITY };

    let t_max_bx = if sx != 0 {
        (((bx0 + i32::from(sx > 0)) * 8) as f32 - ro[0]) * inv_d[0]
    } else {
        f32::INFINITY
    };
    let t_max_by = if sy != 0 {
        (((by0 + i32::from(sy > 0)) * 8) as f32 - ro[1]) * inv_d[1]
    } else {
        f32::INFINITY
    };
    let t_max_bz = if sz != 0 {
        (((bz0 + i32::from(sz > 0)) * 8) as f32 - ro[2]) * inv_d[2]
    } else {
        f32::INFINITY
    };
    let t_delta_v = [t_delta_vx, t_delta_vy, t_delta_vz];

    if lut.slots.len() >= MACRO_SKIP_MIN_SLOTS {
        raycast_dda_dense_macro(
            bricks,
            lut,
            voxel_size_m,
            origin,
            max_dist_m,
            ro,
            rd,
            inv_d,
            step,
            t_enter,
            t_exit,
            enter_axis,
            bx0,
            by0,
            bz0,
            t_delta_v,
            t_max_bx,
            t_max_by,
            t_max_bz,
        )
    } else {
        raycast_dda_dense_small(
            bricks,
            lut,
            voxel_size_m,
            origin,
            max_dist_m,
            ro,
            rd,
            inv_d,
            step,
            t_enter,
            t_exit,
            enter_axis,
            bx0,
            by0,
            bz0,
            t_delta_v,
            t_max_bx,
            t_max_by,
            t_max_bz,
        )
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn raycast_dda_hash(
    grid: &SparseBrickGrid,
    origin: [f32; 3],
    max_dist_m: f32,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    step: [i32; 3],
    t_enter: f32,
    t_exit: f32,
    enter_axis: i8,
    min_b: [i32; 3],
    max_b: [i32; 3],
) -> Option<RayHit> {
    let [sx, sy, sz] = step;

    let mut bx = initial_voxel(ro[0], rd[0], t_enter, enter_axis == 0, sx, min_b[0], max_b[0]) >> 3;
    let mut by = initial_voxel(ro[1], rd[1], t_enter, enter_axis == 1, sy, min_b[1], max_b[1]) >> 3;
    let mut bz = initial_voxel(ro[2], rd[2], t_enter, enter_axis == 2, sz, min_b[2], max_b[2]) >> 3;

    let t_delta_vx = if sx != 0 { inv_d[0].abs() } else { f32::INFINITY };
    let t_delta_vy = if sy != 0 { inv_d[1].abs() } else { f32::INFINITY };
    let t_delta_vz = if sz != 0 { inv_d[2].abs() } else { f32::INFINITY };
    let t_delta_bx = 8.0 * t_delta_vx;
    let t_delta_by = 8.0 * t_delta_vy;
    let t_delta_bz = 8.0 * t_delta_vz;

    let mut t_max_bx = if sx != 0 {
        (((bx + i32::from(sx > 0)) * 8) as f32 - ro[0]) * inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_by = if sy != 0 {
        (((by + i32::from(sy > 0)) * 8) as f32 - ro[1]) * inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_bz = if sz != 0 {
        (((bz + i32::from(sz > 0)) * 8) as f32 - ro[2]) * inv_d[2]
    } else {
        f32::INFINITY
    };

    let t_delta_v = [t_delta_vx, t_delta_vy, t_delta_vz];
    let voxel_size_m = grid.voxel_size_m();
    let mut t_brick_enter = t_enter;
    let mut last_axis = enter_axis;

    while bx >= min_b[0]
        && bx <= max_b[0]
        && by >= min_b[1]
        && by <= max_b[1]
        && bz >= min_b[2]
        && bz <= max_b[2]
        && t_brick_enter <= t_exit
    {
        if let Some(brick) = grid.get_brick_xyz(bx as i16, by as i16, bz as i16) {
            let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(t_exit);
            if let FineHitRaw::Hit {
                t_cur,
                lx,
                ly,
                lz,
                axis,
            } = traverse_brick_hit_core(
                brick,
                ro,
                rd,
                inv_d,
                step,
                bx,
                by,
                bz,
                t_brick_enter,
                t_brick_exit,
                last_axis,
                t_delta_v,
            ) {
                return finish_ray_hit(
                    t_cur,
                    t_exit,
                    origin,
                    rd,
                    step,
                    voxel_size_m,
                    max_dist_m,
                    bx,
                    by,
                    bz,
                    lx,
                    ly,
                    lz,
                    axis,
                );
            }
        }

        if t_max_bx <= t_max_by && t_max_bx <= t_max_bz {
            t_brick_enter = t_max_bx;
            t_max_bx += t_delta_bx;
            bx += sx;
            last_axis = 0;
        } else if t_max_by <= t_max_bz {
            t_brick_enter = t_max_by;
            t_max_by += t_delta_by;
            by += sy;
            last_axis = 1;
        } else {
            t_brick_enter = t_max_bz;
            t_max_bz += t_delta_bz;
            bz += sz;
            last_axis = 2;
        }
    }

    None
}

/// Two-level Amanatides-Woo 3D bitmask DDA raycast returning the closest occupied voxel hit.
///
/// Performs zero heap allocations. Fast-rejects AABB misses before entering coarse `8x8x8`
/// brick traversal via linear L1 `DenseLutRef` indexing (or `#[cold]` O(1) hash fallback).
#[inline]
pub fn raycast_dda(
    grid: &SparseBrickGrid,
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist_m: f32,
) -> Option<RayHit> {
    if grid.is_empty() || max_dist_m < 0.0 {
        return None;
    }
    let len2 = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if !len2.is_finite() || len2 <= 1e-24 {
        return None;
    }
    if !(origin[0] + origin[1] + origin[2] + max_dist_m).is_finite() {
        return None;
    }

    let rd = if (len2 - 1.0).abs() < 1e-5 {
        dir
    } else {
        let inv_len = 1.0 / sqrt_f32(len2);
        [dir[0] * inv_len, dir[1] * inv_len, dir[2] * inv_len]
    };

    let o = grid.origin_xyz_m();
    let inv_v = grid.inv_voxel_size();
    let ro = [
        (origin[0] - o[0]) * inv_v,
        (origin[1] - o[1]) * inv_v,
        (origin[2] - o[2]) * inv_v,
    ];
    let max_t_vox = max_dist_m * inv_v;

    let bb = grid.bbox_bricks();
    let min_b = [i32::from(bb[0]), i32::from(bb[1]), i32::from(bb[2])];
    let max_b = [i32::from(bb[3]), i32::from(bb[4]), i32::from(bb[5])];
    let bmin = [(min_b[0] * 8) as f32, (min_b[1] * 8) as f32, (min_b[2] * 8) as f32];
    let bmax = [
        ((max_b[0] + 1) * 8) as f32,
        ((max_b[1] + 1) * 8) as f32,
        ((max_b[2] + 1) * 8) as f32,
    ];

    let (t_enter, t_exit, enter_axis, inv_d, step) = slab_aabb_3d(ro, rd, bmin, bmax, max_t_vox);
    if t_enter > t_exit {
        return None;
    }

    if let Some(lut) = grid.dense_lut() {
        raycast_dda_dense(
            grid.bricks(),
            &lut,
            grid.voxel_size_m(),
            min_b,
            max_b,
            origin,
            max_dist_m,
            ro,
            rd,
            inv_d,
            step,
            t_enter,
            t_exit,
            enter_axis,
        )
    } else {
        raycast_dda_hash(
            grid, origin, max_dist_m, ro, rd, inv_d, step, t_enter, t_exit, enter_axis, min_b,
            max_b,
        )
    }
}

/// 4-ray packet 3D bitmask DDA raycast returning results bit-exact with four calls
/// to [`raycast_dda`].
///
/// Amortizes grid metadata and dense-LUT lookups 4x, runs a 4-wide SIMD-friendly AABB slab clip
/// to reject missed rays immediately, and dispatches each active lane via statically unrolled
/// register-resident calls directly into dense brick traversal. Performs zero heap allocations.
#[inline]
pub fn raycast_dda_packet4(
    grid: &SparseBrickGrid,
    origins: [[f32; 3]; 4],
    dirs: [[f32; 3]; 4],
    max_dist_m: f32,
) -> [Option<RayHit>; 4] {
    if grid.is_empty() || !max_dist_m.is_finite() || max_dist_m < 0.0 {
        return [None; 4];
    }

    let o = grid.origin_xyz_m();
    let inv_v = grid.inv_voxel_size();
    let voxel_size_m = grid.voxel_size_m();
    let max_t_vox = max_dist_m * inv_v;

    let bb = grid.bbox_bricks();
    let min_b = [i32::from(bb[0]), i32::from(bb[1]), i32::from(bb[2])];
    let max_b = [i32::from(bb[3]), i32::from(bb[4]), i32::from(bb[5])];
    let bmin_x = (min_b[0] * 8) as f32;
    let bmin_y = (min_b[1] * 8) as f32;
    let bmin_z = (min_b[2] * 8) as f32;
    let bmax_x = ((max_b[0] + 1) * 8) as f32;
    let bmax_y = ((max_b[1] + 1) * 8) as f32;
    let bmax_z = ((max_b[2] + 1) * 8) as f32;

    // 4-wide SoA ray setup (auto-vectorizes to 128-bit SSE/NEON/SIMD128).
    let mut rdx = [dirs[0][0], dirs[1][0], dirs[2][0], dirs[3][0]];
    let mut rdy = [dirs[0][1], dirs[1][1], dirs[2][1], dirs[3][1]];
    let mut rdz = [dirs[0][2], dirs[1][2], dirs[2][2], dirs[3][2]];

    let mut len2 = [0.0f32; 4];
    let mut rox = [0.0f32; 4];
    let mut roy = [0.0f32; 4];
    let mut roz = [0.0f32; 4];
    let mut valid = [false; 4];
    let mut all_unit = true;
    let mut all_valid = true;

    for j in 0..4 {
        let [oxj, oyj, ozj] = origins[j];
        len2[j] = rdx[j] * rdx[j] + rdy[j] * rdy[j] + rdz[j] * rdz[j];
        rox[j] = (oxj - o[0]) * inv_v;
        roy[j] = (oyj - o[1]) * inv_v;
        roz[j] = (ozj - o[2]) * inv_v;
        let ok = len2[j].is_finite()
            && len2[j] > 1e-24
            && (oxj + oyj + ozj).is_finite();
        valid[j] = ok;
        all_unit &= (len2[j] - 1.0).abs() < 1e-5;
        all_valid &= ok;
    }

    if !all_unit {
        for j in 0..4 {
            if valid[j] && (len2[j] - 1.0).abs() >= 1e-5 {
                let inv_len = 1.0 / sqrt_f32(len2[j]);
                rdx[j] *= inv_len;
                rdy[j] *= inv_len;
                rdz[j] *= inv_len;
            }
        }
    }

    let mut all_regular = all_valid;
    for j in 0..4 {
        all_regular &= rdx[j].abs() > 1e-9 && rdy[j].abs() > 1e-9 && rdz[j].abs() > 1e-9;
    }

    let mut inv_dx = [0.0f32; 4];
    let mut inv_dy = [0.0f32; 4];
    let mut inv_dz = [0.0f32; 4];
    let mut sx = [0i32; 4];
    let mut sy = [0i32; 4];
    let mut sz = [0i32; 4];
    let mut t_enter = [0.0f32; 4];
    let mut t_exit = [0.0f32; 4];
    let mut enter_axis = [-1i8; 4];
    let mut active_mask = 0u8;

    if all_regular {
        // Branchless 4-wide SIMD AABB slab clip (3 `divps` for all 4 rays).
        for j in 0..4 {
            let ix = 1.0 / rdx[j];
            let iy = 1.0 / rdy[j];
            let iz = 1.0 / rdz[j];
            inv_dx[j] = ix;
            inv_dy[j] = iy;
            inv_dz[j] = iz;
            sx[j] = if rdx[j] > 0.0 { 1 } else { -1 };
            sy[j] = if rdy[j] > 0.0 { 1 } else { -1 };
            sz[j] = if rdz[j] > 0.0 { 1 } else { -1 };

            let tx0 = (bmin_x - rox[j]) * ix;
            let tx1 = (bmax_x - rox[j]) * ix;
            let ty0 = (bmin_y - roy[j]) * iy;
            let ty1 = (bmax_y - roy[j]) * iy;
            let tz0 = (bmin_z - roz[j]) * iz;
            let tz1 = (bmax_z - roz[j]) * iz;

            let tx_near = tx0.min(tx1);
            let tx_far = tx0.max(tx1);
            let ty_near = ty0.min(ty1);
            let ty_far = ty0.max(ty1);
            let tz_near = tz0.min(tz1);
            let tz_far = tz0.max(tz1);

            let te = 0.0f32.max(tx_near).max(ty_near).max(tz_near);
            let tx = max_t_vox.min(tx_far).min(ty_far).min(tz_far);
            t_enter[j] = te;
            t_exit[j] = tx;
            enter_axis[j] = if te == 0.0 {
                -1
            } else if tx_near >= ty_near && tx_near >= tz_near {
                0
            } else if ty_near >= tz_near {
                1
            } else {
                2
            };
            if te <= tx {
                active_mask |= 1u8 << j;
            }
        }
    } else {
        let bmin = [bmin_x, bmin_y, bmin_z];
        let bmax = [bmax_x, bmax_y, bmax_z];
        for j in 0..4 {
            if !valid[j] {
                continue;
            }
            let (te, tx, axis, inv_d, st) = slab_aabb_3d(
                [rox[j], roy[j], roz[j]],
                [rdx[j], rdy[j], rdz[j]],
                bmin,
                bmax,
                max_t_vox,
            );
            inv_dx[j] = inv_d[0];
            inv_dy[j] = inv_d[1];
            inv_dz[j] = inv_d[2];
            sx[j] = st[0];
            sy[j] = st[1];
            sz[j] = st[2];
            t_enter[j] = te;
            t_exit[j] = tx;
            enter_axis[j] = axis;
            if te <= tx {
                active_mask |= 1u8 << j;
            }
        }
    }

    if active_mask == 0 {
        return [None; 4];
    }

    if let Some(lut) = grid.dense_lut() {
        let bricks = grid.bricks();
        macro_rules! trace_dense_lane {
            ($j:expr) => {
                if (active_mask & (1u8 << $j)) != 0 {
                    raycast_dda_dense(
                        bricks,
                        &lut,
                        voxel_size_m,
                        min_b,
                        max_b,
                        origins[$j],
                        max_dist_m,
                        [rox[$j], roy[$j], roz[$j]],
                        [rdx[$j], rdy[$j], rdz[$j]],
                        [inv_dx[$j], inv_dy[$j], inv_dz[$j]],
                        [sx[$j], sy[$j], sz[$j]],
                        t_enter[$j],
                        t_exit[$j],
                        enter_axis[$j],
                    )
                } else {
                    None
                }
            };
        }
        [
            trace_dense_lane!(0),
            trace_dense_lane!(1),
            trace_dense_lane!(2),
            trace_dense_lane!(3),
        ]
    } else {
        macro_rules! trace_hash_lane {
            ($j:expr) => {
                if (active_mask & (1u8 << $j)) != 0 {
                    raycast_dda_hash(
                        grid,
                        origins[$j],
                        max_dist_m,
                        [rox[$j], roy[$j], roz[$j]],
                        [rdx[$j], rdy[$j], rdz[$j]],
                        [inv_dx[$j], inv_dy[$j], inv_dz[$j]],
                        [sx[$j], sy[$j], sz[$j]],
                        t_enter[$j],
                        t_exit[$j],
                        enter_axis[$j],
                        min_b,
                        max_b,
                    )
                } else {
                    None
                }
            };
        }
        [
            trace_hash_lane!(0),
            trace_hash_lane!(1),
            trace_hash_lane!(2),
            trace_hash_lane!(3),
        ]
    }
}

/// Fine brick any-hit test for SVF upward hemisphere rays (`rd[2] > 0`, `sz == 1`, `max_t_vox`
/// exceeds the grid AABB so any hit inside the AABB is in range).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn traverse_brick_any_hit_upward(
    brick: &Brick64,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    sx: i32,
    sy: i32,
    bx: i32,
    by: i32,
    bz: i32,
    t_brick_enter: f32,
    t_brick_exit: f32,
    last_axis: i8,
    t_delta_v: [f32; 3],
) -> bool {
    let vx0 = bx * 8;
    let vy0 = by * 8;
    let vz0 = bz * 8;

    let mut lx = if last_axis == 0 && t_brick_enter > 0.0 {
        if sx > 0 { 0 } else { 7 }
    } else {
        local_entry(ro[0], rd[0], t_brick_enter, vx0, sx)
    };
    let mut ly = if last_axis == 1 && t_brick_enter > 0.0 {
        if sy > 0 { 0 } else { 7 }
    } else {
        local_entry(ro[1], rd[1], t_brick_enter, vy0, sy)
    };
    let mut lz = if last_axis == 2 && t_brick_enter > 0.0 {
        0
    } else {
        local_entry(ro[2], rd[2], t_brick_enter, vz0, 1)
    };

    let mut t_max_vx = if sx != 0 {
        ((vx0 + lx + i32::from(sx > 0)) as f32 - ro[0]) * inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_vy = if sy != 0 {
        ((vy0 + ly + i32::from(sy > 0)) as f32 - ro[1]) * inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_vz = ((vz0 + lz + 1) as f32 - ro[2]) * inv_d[2];

    let [t_delta_vx, t_delta_vy, t_delta_vz] = t_delta_v;
    let mut slice = brick.slices[(lz & 7) as usize];

    while slice == 0 {
        if t_max_vz >= t_brick_exit {
            return false;
        }
        while t_max_vx < t_max_vz {
            t_max_vx += t_delta_vx;
            lx += sx;
        }
        while t_max_vy < t_max_vz {
            t_max_vy += t_delta_vy;
            ly += sy;
        }
        t_max_vz += t_delta_vz;
        lz += 1;
        if ((lx | ly | lz) & !7) != 0 {
            return false;
        }
        slice = brick.slices[(lz & 7) as usize];
    }

    let step_bit_x = sx as u32;
    let step_bit_y = (sy << 3) as u32;
    let mut bit_pos = ((ly << 3) | lx) as u32;

    loop {
        if ((slice >> (bit_pos & 63)) & 1) != 0 {
            return true;
        }

        if t_max_vx <= t_max_vy && t_max_vx <= t_max_vz {
            t_max_vx += t_delta_vx;
            lx += sx;
            if (lx & !7) != 0 {
                break;
            }
            bit_pos = bit_pos.wrapping_add(step_bit_x);
        } else if t_max_vy <= t_max_vz {
            t_max_vy += t_delta_vy;
            ly += sy;
            if (ly & !7) != 0 {
                break;
            }
            bit_pos = bit_pos.wrapping_add(step_bit_y);
        } else {
            t_max_vz += t_delta_vz;
            lz += 1;
            if lz > 7 {
                break;
            }
            slice = brick.slices[(lz & 7) as usize];
            if slice == 0 {
                loop {
                    if t_max_vz >= t_brick_exit {
                        return false;
                    }
                    while t_max_vx < t_max_vz {
                        t_max_vx += t_delta_vx;
                        lx += sx;
                    }
                    while t_max_vy < t_max_vz {
                        t_max_vy += t_delta_vy;
                        ly += sy;
                    }
                    t_max_vz += t_delta_vz;
                    lz += 1;
                    if ((lx | ly | lz) & !7) != 0 {
                        return false;
                    }
                    slice = brick.slices[(lz & 7) as usize];
                    if slice != 0 {
                        break;
                    }
                }
                bit_pos = ((ly << 3) | lx) as u32;
            }
        }
    }

    false
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn raycast_any_hit_dense_upward(
    bricks: &[Brick64],
    lut: &DenseLutRef<'_>,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    sx: i32,
    sy: i32,
    t_enter: f32,
    t_exit: f32,
    enter_axis: i8,
    min_b: [i32; 3],
    max_b: [i32; 3],
) -> bool {
    let bx0 = initial_voxel(ro[0], rd[0], t_enter, enter_axis == 0, sx, min_b[0], max_b[0]) >> 3;
    let by0 = initial_voxel(ro[1], rd[1], t_enter, enter_axis == 1, sy, min_b[1], max_b[1]) >> 3;
    let bz0 = initial_voxel(ro[2], rd[2], t_enter, enter_axis == 2, 1, min_b[2], max_b[2]) >> 3;

    let t_delta_vx = if sx != 0 { inv_d[0].abs() } else { f32::INFINITY };
    let t_delta_vy = if sy != 0 { inv_d[1].abs() } else { f32::INFINITY };
    let t_delta_vz = inv_d[2]; // rd[2] > 0 always
    let t_delta_bx = 8.0 * t_delta_vx;
    let t_delta_by = 8.0 * t_delta_vy;
    let t_delta_bz = 8.0 * t_delta_vz;

    let mut t_max_bx = if sx != 0 {
        (((bx0 + i32::from(sx > 0)) * 8) as f32 - ro[0]) * inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_by = if sy != 0 {
        (((by0 + i32::from(sy > 0)) * 8) as f32 - ro[1]) * inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_bz = (((bz0 + 1) * 8) as f32 - ro[2]) * inv_d[2];

    let t_delta_v = [t_delta_vx, t_delta_vy, t_delta_vz];
    let min_bx = i32::from(lut.min_b[0]);
    let min_by = i32::from(lut.min_b[1]);
    let min_bz = i32::from(lut.min_b[2]);
    let [nx, ny, nz] = lut.dims;
    let nx_u32 = nx as u32;
    let ny_u32 = ny as u32;
    let nz_u32 = nz as u32;

    let mut rx = (bx0 - min_bx) as u32;
    let mut ry = (by0 - min_by) as u32;
    let mut rz = (bz0 - min_bz) as u32;
    if rx >= nx_u32 || ry >= ny_u32 || rz >= nz_u32 {
        return false;
    }

    let usx = sx as u32;
    let usy = sy as u32;
    let stride_x = (sx as isize) as usize;
    let stride_y = ((sy as isize) * (nx as isize)) as usize;
    let stride_z = nx * ny;
    let mut lut_idx = ((rz as usize) * ny + (ry as usize)) * nx + (rx as usize);
    let slots = lut.slots;
    let occ_bits = lut.occ_bits;

    let mut t_brick_enter = t_enter;
    let mut last_axis = enter_axis;

    if slots.len() >= MACRO_SKIP_MIN_SLOTS {
        let macro_bits = lut.macro_bits;
        let [mx_dim, my_dim, _] = lut.macro_dims;
        let m_stride_z = mx_dim * my_dim;
        let sx_pos = u32::from(sx > 0);
        let sy_pos = u32::from(sy > 0);

        loop {
            let midx = ((rz >> 1) as usize) * m_stride_z
                + ((ry >> 1) as usize) * mx_dim
                + ((rx >> 1) as usize);
            let Some(&mword) = macro_bits.get(midx >> 6) else {
                break;
            };
            if ((mword >> (midx & 63)) & 1) == 0 {
                let extra_x = sx != 0 && ((rx & 1) ^ sx_pos) == 1 && rx.wrapping_add(usx) < nx_u32;
                let extra_y = sy != 0 && ((ry & 1) ^ sy_pos) == 1 && ry.wrapping_add(usy) < ny_u32;
                let extra_z = (rz & 1) == 0 && (rz + 1) < nz_u32;

                let t_exit_mx = if extra_x { t_max_bx + t_delta_bx } else { t_max_bx };
                let t_exit_my = if extra_y { t_max_by + t_delta_by } else { t_max_by };
                let t_exit_mz = if extra_z { t_max_bz + t_delta_bz } else { t_max_bz };

                if t_exit_mx <= t_exit_my && t_exit_mx <= t_exit_mz {
                    t_brick_enter = t_exit_mx;
                    if t_brick_enter > t_exit {
                        break;
                    }
                    if t_max_by < t_exit_mx {
                        t_max_by += t_delta_by;
                        ry = ry.wrapping_add(usy);
                        lut_idx = lut_idx.wrapping_add(stride_y);
                    }
                    if t_max_bz < t_exit_mx {
                        t_max_bz += t_delta_bz;
                        rz += 1;
                        lut_idx += stride_z;
                    }
                    t_max_bx = t_exit_mx + t_delta_bx;
                    if extra_x {
                        rx = rx.wrapping_add(usx).wrapping_add(usx);
                        lut_idx = lut_idx.wrapping_add(stride_x).wrapping_add(stride_x);
                    } else {
                        rx = rx.wrapping_add(usx);
                        lut_idx = lut_idx.wrapping_add(stride_x);
                    }
                    if rx >= nx_u32 {
                        break;
                    }
                    last_axis = 0;
                } else if t_exit_my <= t_exit_mz {
                    t_brick_enter = t_exit_my;
                    if t_brick_enter > t_exit {
                        break;
                    }
                    if t_max_bx <= t_exit_my {
                        t_max_bx += t_delta_bx;
                        rx = rx.wrapping_add(usx);
                        lut_idx = lut_idx.wrapping_add(stride_x);
                    }
                    if t_max_bz < t_exit_my {
                        t_max_bz += t_delta_bz;
                        rz += 1;
                        lut_idx += stride_z;
                    }
                    t_max_by = t_exit_my + t_delta_by;
                    if extra_y {
                        ry = ry.wrapping_add(usy).wrapping_add(usy);
                        lut_idx = lut_idx.wrapping_add(stride_y).wrapping_add(stride_y);
                    } else {
                        ry = ry.wrapping_add(usy);
                        lut_idx = lut_idx.wrapping_add(stride_y);
                    }
                    if ry >= ny_u32 {
                        break;
                    }
                    last_axis = 1;
                } else {
                    t_brick_enter = t_exit_mz;
                    if t_brick_enter > t_exit {
                        break;
                    }
                    if t_max_bx <= t_exit_mz {
                        t_max_bx += t_delta_bx;
                        rx = rx.wrapping_add(usx);
                        lut_idx = lut_idx.wrapping_add(stride_x);
                    }
                    if t_max_by <= t_exit_mz {
                        t_max_by += t_delta_by;
                        ry = ry.wrapping_add(usy);
                        lut_idx = lut_idx.wrapping_add(stride_y);
                    }
                    t_max_bz = t_exit_mz + t_delta_bz;
                    if extra_z {
                        rz += 2;
                        lut_idx += stride_z + stride_z;
                    } else {
                        rz += 1;
                        lut_idx += stride_z;
                    }
                    if rz >= nz_u32 {
                        break;
                    }
                    last_axis = 2;
                }
                continue;
            }

            let Some(&occ_word) = occ_bits.get(lut_idx >> 6) else {
                break;
            };
            if ((occ_word >> (lut_idx & 63)) & 1) != 0 {
                if let Some(&slot) = slots.get(lut_idx) {
                    if let Some(brick) = bricks.get(slot as usize) {
                        let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(t_exit);
                        if traverse_brick_any_hit_upward(
                            brick,
                            ro,
                            rd,
                            inv_d,
                            sx,
                            sy,
                            min_bx + rx as i32,
                            min_by + ry as i32,
                            min_bz + rz as i32,
                            t_brick_enter,
                            t_brick_exit,
                            last_axis,
                            t_delta_v,
                        ) {
                            return true;
                        }
                    }
                }
            }

            if t_max_bx <= t_max_by && t_max_bx <= t_max_bz {
                t_brick_enter = t_max_bx;
                if t_brick_enter > t_exit {
                    break;
                }
                t_max_bx += t_delta_bx;
                rx = rx.wrapping_add(usx);
                if rx >= nx_u32 {
                    break;
                }
                lut_idx = lut_idx.wrapping_add(stride_x);
                last_axis = 0;
            } else if t_max_by <= t_max_bz {
                t_brick_enter = t_max_by;
                if t_brick_enter > t_exit {
                    break;
                }
                t_max_by += t_delta_by;
                ry = ry.wrapping_add(usy);
                if ry >= ny_u32 {
                    break;
                }
                lut_idx = lut_idx.wrapping_add(stride_y);
                last_axis = 1;
            } else {
                t_brick_enter = t_max_bz;
                if t_brick_enter > t_exit {
                    break;
                }
                t_max_bz += t_delta_bz;
                rz += 1;
                if rz >= nz_u32 {
                    break;
                }
                lut_idx += stride_z;
                last_axis = 2;
            }
        }
        return false;
    }

    while let Some(&occ_word) = occ_bits.get(lut_idx >> 6) {
        if ((occ_word >> (lut_idx & 63)) & 1) != 0 {
            if let Some(&slot) = slots.get(lut_idx) {
                if let Some(brick) = bricks.get(slot as usize) {
                    let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(t_exit);
                    if traverse_brick_any_hit_upward(
                        brick,
                        ro,
                        rd,
                        inv_d,
                        sx,
                        sy,
                        min_bx + rx as i32,
                        min_by + ry as i32,
                        min_bz + rz as i32,
                        t_brick_enter,
                        t_brick_exit,
                        last_axis,
                        t_delta_v,
                    ) {
                        return true;
                    }
                }
            }
        }

        if t_max_bx <= t_max_by && t_max_bx <= t_max_bz {
            t_brick_enter = t_max_bx;
            if t_brick_enter > t_exit {
                break;
            }
            t_max_bx += t_delta_bx;
            rx = rx.wrapping_add(usx);
            if rx >= nx_u32 {
                break;
            }
            lut_idx = lut_idx.wrapping_add(stride_x);
            last_axis = 0;
        } else if t_max_by <= t_max_bz {
            t_brick_enter = t_max_by;
            if t_brick_enter > t_exit {
                break;
            }
            t_max_by += t_delta_by;
            ry = ry.wrapping_add(usy);
            if ry >= ny_u32 {
                break;
            }
            lut_idx = lut_idx.wrapping_add(stride_y);
            last_axis = 1;
        } else {
            t_brick_enter = t_max_bz;
            if t_brick_enter > t_exit {
                break;
            }
            t_max_bz += t_delta_bz;
            rz += 1;
            if rz >= nz_u32 {
                break;
            }
            lut_idx += stride_z;
            last_axis = 2;
        }
    }

    false
}

/// 4-ray packet upward any-hit DDA for `compute_svf` (shared voxel-space origin `ro`,
/// all 4 lanes have `rdz[j] > 0`): 4-wide SIMD AABB slab rejection followed by zero-spill
/// dense brick traversal for active lanes.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn raycast_any_hit_packet4_upward(
    bricks: &[Brick64],
    lut: &DenseLutRef<'_>,
    ro: [f32; 3],
    rdx: [f32; 4],
    rdy: [f32; 4],
    rdz: [f32; 4],
    bmin: [f32; 3],
    bmax: [f32; 3],
    max_t_vox: f32,
    min_b: [i32; 3],
    max_b: [i32; 3],
) -> [bool; 4] {
    let mut inv_dx = [0.0f32; 4];
    let mut inv_dy = [0.0f32; 4];
    let mut inv_dz = [0.0f32; 4];
    let mut sx = [0i32; 4];
    let mut sy = [0i32; 4];
    let mut t_enter = [0.0f32; 4];
    let mut t_exit = [0.0f32; 4];
    let mut enter_axis = [-1i8; 4];
    let mut active_mask = 0u8;

    let mut all_xy_nonzero = true;
    for j in 0..4 {
        all_xy_nonzero &= rdx[j].abs() > 1e-9 && rdy[j].abs() > 1e-9;
    }

    if all_xy_nonzero {
        for j in 0..4 {
            let ix = 1.0 / rdx[j];
            let iy = 1.0 / rdy[j];
            let iz = 1.0 / rdz[j];
            inv_dx[j] = ix;
            inv_dy[j] = iy;
            inv_dz[j] = iz;
            sx[j] = if rdx[j] > 0.0 { 1 } else { -1 };
            sy[j] = if rdy[j] > 0.0 { 1 } else { -1 };

            let tx0 = (bmin[0] - ro[0]) * ix;
            let tx1 = (bmax[0] - ro[0]) * ix;
            let ty0 = (bmin[1] - ro[1]) * iy;
            let ty1 = (bmax[1] - ro[1]) * iy;
            let tz_near = (bmin[2] - ro[2]) * iz;
            let tz_far = (bmax[2] - ro[2]) * iz;

            let tx_near = tx0.min(tx1);
            let tx_far = tx0.max(tx1);
            let ty_near = ty0.min(ty1);
            let ty_far = ty0.max(ty1);

            let te = 0.0f32.max(tx_near).max(ty_near).max(tz_near);
            let tx = max_t_vox.min(tx_far).min(ty_far).min(tz_far);
            t_enter[j] = te;
            t_exit[j] = tx;
            enter_axis[j] = if te == 0.0 {
                -1
            } else if tx_near >= ty_near && tx_near >= tz_near {
                0
            } else if ty_near >= tz_near {
                1
            } else {
                2
            };
            if te <= tx {
                active_mask |= 1u8 << j;
            }
        }
    } else {
        for j in 0..4 {
            let (tx_near, tx_far, ix, sxj) = slab_axis(ro[0], rdx[j], bmin[0], bmax[0]);
            let (ty_near, ty_far, iy, syj) = slab_axis(ro[1], rdy[j], bmin[1], bmax[1]);
            let iz = 1.0 / rdz[j];
            let tz_near = (bmin[2] - ro[2]) * iz;
            let tz_far = (bmax[2] - ro[2]) * iz;

            let te = 0.0f32.max(tx_near).max(ty_near).max(tz_near);
            let tx = max_t_vox.min(tx_far).min(ty_far).min(tz_far);
            inv_dx[j] = ix;
            inv_dy[j] = iy;
            inv_dz[j] = iz;
            sx[j] = sxj;
            sy[j] = syj;
            t_enter[j] = te;
            t_exit[j] = tx;
            enter_axis[j] = if te == 0.0 {
                -1
            } else if tx_near >= ty_near && tx_near >= tz_near {
                0
            } else if ty_near >= tz_near {
                1
            } else {
                2
            };
            if te <= tx {
                active_mask |= 1u8 << j;
            }
        }
    }

    macro_rules! trace_upward_lane {
        ($j:expr) => {
            if (active_mask & (1u8 << $j)) != 0 {
                raycast_any_hit_dense_upward(
                    bricks,
                    lut,
                    ro,
                    [rdx[$j], rdy[$j], rdz[$j]],
                    [inv_dx[$j], inv_dy[$j], inv_dz[$j]],
                    sx[$j],
                    sy[$j],
                    t_enter[$j],
                    t_exit[$j],
                    enter_axis[$j],
                    min_b,
                    max_b,
                )
            } else {
                false
            }
        };
    }

    [
        trace_upward_lane!(0),
        trace_upward_lane!(1),
        trace_upward_lane!(2),
        trace_upward_lane!(3),
    ]
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn raycast_any_hit_hash_upward(
    grid: &SparseBrickGrid,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    sx: i32,
    sy: i32,
    t_enter: f32,
    t_exit: f32,
    enter_axis: i8,
    min_b: [i32; 3],
    max_b: [i32; 3],
) -> bool {
    let mut bx = initial_voxel(ro[0], rd[0], t_enter, enter_axis == 0, sx, min_b[0], max_b[0]) >> 3;
    let mut by = initial_voxel(ro[1], rd[1], t_enter, enter_axis == 1, sy, min_b[1], max_b[1]) >> 3;
    let mut bz = initial_voxel(ro[2], rd[2], t_enter, enter_axis == 2, 1, min_b[2], max_b[2]) >> 3;

    let t_delta_vx = if sx != 0 { inv_d[0].abs() } else { f32::INFINITY };
    let t_delta_vy = if sy != 0 { inv_d[1].abs() } else { f32::INFINITY };
    let t_delta_vz = inv_d[2];
    let t_delta_bx = 8.0 * t_delta_vx;
    let t_delta_by = 8.0 * t_delta_vy;
    let t_delta_bz = 8.0 * t_delta_vz;

    let mut t_max_bx = if sx != 0 {
        (((bx + i32::from(sx > 0)) * 8) as f32 - ro[0]) * inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_by = if sy != 0 {
        (((by + i32::from(sy > 0)) * 8) as f32 - ro[1]) * inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_bz = (((bz + 1) * 8) as f32 - ro[2]) * inv_d[2];

    let t_delta_v = [t_delta_vx, t_delta_vy, t_delta_vz];
    let mut t_brick_enter = t_enter;
    let mut last_axis = enter_axis;

    while bx >= min_b[0]
        && bx <= max_b[0]
        && by >= min_b[1]
        && by <= max_b[1]
        && bz >= min_b[2]
        && bz <= max_b[2]
        && t_brick_enter <= t_exit
    {
        if let Some(brick) = grid.get_brick_xyz(bx as i16, by as i16, bz as i16) {
            let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(t_exit);
            if traverse_brick_any_hit_upward(
                brick,
                ro,
                rd,
                inv_d,
                sx,
                sy,
                bx,
                by,
                bz,
                t_brick_enter,
                t_brick_exit,
                last_axis,
                t_delta_v,
            ) {
                return true;
            }
        }

        if t_max_bx <= t_max_by && t_max_bx <= t_max_bz {
            t_brick_enter = t_max_bx;
            t_max_bx += t_delta_bx;
            bx += sx;
            last_axis = 0;
        } else if t_max_by <= t_max_bz {
            t_brick_enter = t_max_by;
            t_max_by += t_delta_by;
            by += sy;
            last_axis = 1;
        } else {
            t_brick_enter = t_max_bz;
            t_max_bz += t_delta_bz;
            bz += 1;
            last_axis = 2;
        }
    }

    false
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn traverse_brick_optical(
    brick: &Brick64,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    step: [i32; 3],
    t_exit: f32,
    bx: i32,
    by: i32,
    bz: i32,
    t_brick_enter: f32,
    t_brick_exit: f32,
    last_axis: i8,
    t_delta_v: [f32; 3],
    first_hit_vox: &mut Option<f32>,
    occupied_vox_len: &mut f32,
) {
    let [sx, sy, sz] = step;
    let vx0 = bx * 8;
    let vy0 = by * 8;
    let vz0 = bz * 8;

    let mut lx = if last_axis == 0 && t_brick_enter > 0.0 {
        if sx > 0 { 0 } else { 7 }
    } else {
        local_entry(ro[0], rd[0], t_brick_enter, vx0, sx)
    };
    let mut ly = if last_axis == 1 && t_brick_enter > 0.0 {
        if sy > 0 { 0 } else { 7 }
    } else {
        local_entry(ro[1], rd[1], t_brick_enter, vy0, sy)
    };
    let mut lz = if last_axis == 2 && t_brick_enter > 0.0 {
        if sz > 0 { 0 } else { 7 }
    } else {
        local_entry(ro[2], rd[2], t_brick_enter, vz0, sz)
    };

    let mut t_max_vx = if sx != 0 {
        ((vx0 + lx + i32::from(sx > 0)) as f32 - ro[0]) * inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_vy = if sy != 0 {
        ((vy0 + ly + i32::from(sy > 0)) as f32 - ro[1]) * inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_vz = if sz != 0 {
        ((vz0 + lz + i32::from(sz > 0)) as f32 - ro[2]) * inv_d[2]
    } else {
        f32::INFINITY
    };

    let [t_delta_vx, t_delta_vy, t_delta_vz] = t_delta_v;
    let mut t_cur = t_brick_enter;
    let mut slice = brick.slices[(lz & 7) as usize];

    while t_cur < t_exit {
        if slice == 0 {
            if t_max_vz >= t_brick_exit {
                break;
            }
            while t_max_vx < t_max_vz {
                t_max_vx += t_delta_vx;
                lx += sx;
            }
            while t_max_vy < t_max_vz {
                t_max_vy += t_delta_vy;
                ly += sy;
            }
            t_cur = t_max_vz;
            t_max_vz += t_delta_vz;
            lz += sz;
            if ((lx | ly | lz) & !7) != 0 {
                break;
            }
            slice = brick.slices[(lz & 7) as usize];
            continue;
        }

        let t_next = t_max_vx.min(t_max_vy).min(t_max_vz).min(t_exit);
        if ((slice >> (((ly & 7) << 3) | (lx & 7))) & 1) != 0 {
            if first_hit_vox.is_none() {
                *first_hit_vox = Some(t_cur.max(0.0));
            }
            *occupied_vox_len += (t_next - t_cur).max(0.0);
        }

        if t_max_vx <= t_max_vy && t_max_vx <= t_max_vz {
            t_cur = t_max_vx;
            t_max_vx += t_delta_vx;
            lx += sx;
            if (lx & !7) != 0 {
                break;
            }
        } else if t_max_vy <= t_max_vz {
            t_cur = t_max_vy;
            t_max_vy += t_delta_vy;
            ly += sy;
            if (ly & !7) != 0 {
                break;
            }
        } else {
            t_cur = t_max_vz;
            t_max_vz += t_delta_vz;
            lz += sz;
            if (lz & !7) != 0 {
                break;
            }
            slice = brick.slices[(lz & 7) as usize];
        }
    }
}

/// Trace a single pre-clipped ray through the dense LUT or hash fallback,
/// returning `(first_hit_m, occupied_path_m)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn trace_optical_depth_clipped(
    grid: &SparseBrickGrid,
    bricks: &[Brick64],
    dense_lut: Option<DenseLutRef<'_>>,
    voxel_size_m: f32,
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    step: [i32; 3],
    t_enter: f32,
    t_exit: f32,
    enter_axis: i8,
    min_b: [i32; 3],
    max_b: [i32; 3],
) -> (Option<f32>, f32) {
    let [sx, sy, sz] = step;

    let bx0 = initial_voxel(ro[0], rd[0], t_enter, enter_axis == 0, sx, min_b[0], max_b[0]) >> 3;
    let by0 = initial_voxel(ro[1], rd[1], t_enter, enter_axis == 1, sy, min_b[1], max_b[1]) >> 3;
    let bz0 = initial_voxel(ro[2], rd[2], t_enter, enter_axis == 2, sz, min_b[2], max_b[2]) >> 3;

    let t_delta_vx = if sx != 0 { inv_d[0].abs() } else { f32::INFINITY };
    let t_delta_vy = if sy != 0 { inv_d[1].abs() } else { f32::INFINITY };
    let t_delta_vz = if sz != 0 { inv_d[2].abs() } else { f32::INFINITY };
    let t_delta_bx = 8.0 * t_delta_vx;
    let t_delta_by = 8.0 * t_delta_vy;
    let t_delta_bz = 8.0 * t_delta_vz;

    let mut t_max_bx = if sx != 0 {
        (((bx0 + i32::from(sx > 0)) * 8) as f32 - ro[0]) * inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_by = if sy != 0 {
        (((by0 + i32::from(sy > 0)) * 8) as f32 - ro[1]) * inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_bz = if sz != 0 {
        (((bz0 + i32::from(sz > 0)) * 8) as f32 - ro[2]) * inv_d[2]
    } else {
        f32::INFINITY
    };

    let t_delta_v = [t_delta_vx, t_delta_vy, t_delta_vz];
    let mut t_brick_enter = t_enter;
    let mut last_axis = enter_axis;
    let mut first_hit_vox: Option<f32> = None;
    let mut occupied_vox_len = 0.0f32;

    if let Some(lut) = dense_lut {
        let slots = lut.slots;
        let occ_bits = lut.occ_bits;
        let min_bx = i32::from(lut.min_b[0]);
        let min_by = i32::from(lut.min_b[1]);
        let min_bz = i32::from(lut.min_b[2]);
        let [nx, ny, nz] = lut.dims;
        let nx_u32 = nx as u32;
        let ny_u32 = ny as u32;
        let nz_u32 = nz as u32;

        let mut rx = (bx0 - min_bx) as u32;
        let mut ry = (by0 - min_by) as u32;
        let mut rz = (bz0 - min_bz) as u32;
        if rx < nx_u32 && ry < ny_u32 && rz < nz_u32 {
            let usx = sx as u32;
            let usy = sy as u32;
            let usz = sz as u32;
            let stride_x = (sx as isize) as usize;
            let stride_y = ((sy as isize) * (nx as isize)) as usize;
            let stride_z = ((sz as isize) * ((nx * ny) as isize)) as usize;
            let mut lut_idx = ((rz as usize) * ny + (ry as usize)) * nx + (rx as usize);

            if slots.len() >= MACRO_SKIP_MIN_SLOTS {
                let macro_bits = lut.macro_bits;
                let [mx_dim, my_dim, _] = lut.macro_dims;
                let m_stride_z = mx_dim * my_dim;
                let sx_pos = u32::from(sx > 0);
                let sy_pos = u32::from(sy > 0);
                let sz_pos = u32::from(sz > 0);

                loop {
                    let midx = ((rz >> 1) as usize) * m_stride_z
                        + ((ry >> 1) as usize) * mx_dim
                        + ((rx >> 1) as usize);
                    let Some(&mword) = macro_bits.get(midx >> 6) else {
                        break;
                    };
                    if ((mword >> (midx & 63)) & 1) == 0 {
                        let extra_x =
                            sx != 0 && ((rx & 1) ^ sx_pos) == 1 && rx.wrapping_add(usx) < nx_u32;
                        let extra_y =
                            sy != 0 && ((ry & 1) ^ sy_pos) == 1 && ry.wrapping_add(usy) < ny_u32;
                        let extra_z =
                            sz != 0 && ((rz & 1) ^ sz_pos) == 1 && rz.wrapping_add(usz) < nz_u32;

                        let t_exit_mx = if extra_x { t_max_bx + t_delta_bx } else { t_max_bx };
                        let t_exit_my = if extra_y { t_max_by + t_delta_by } else { t_max_by };
                        let t_exit_mz = if extra_z { t_max_bz + t_delta_bz } else { t_max_bz };

                        if t_exit_mx <= t_exit_my && t_exit_mx <= t_exit_mz {
                            t_brick_enter = t_exit_mx;
                            if t_brick_enter > t_exit {
                                break;
                            }
                            if t_max_by < t_exit_mx {
                                t_max_by += t_delta_by;
                                ry = ry.wrapping_add(usy);
                                lut_idx = lut_idx.wrapping_add(stride_y);
                            }
                            if t_max_bz < t_exit_mx {
                                t_max_bz += t_delta_bz;
                                rz = rz.wrapping_add(usz);
                                lut_idx = lut_idx.wrapping_add(stride_z);
                            }
                            t_max_bx = t_exit_mx + t_delta_bx;
                            if extra_x {
                                rx = rx.wrapping_add(usx).wrapping_add(usx);
                                lut_idx = lut_idx.wrapping_add(stride_x).wrapping_add(stride_x);
                            } else {
                                rx = rx.wrapping_add(usx);
                                lut_idx = lut_idx.wrapping_add(stride_x);
                            }
                            if rx >= nx_u32 {
                                break;
                            }
                            last_axis = 0;
                        } else if t_exit_my <= t_exit_mz {
                            t_brick_enter = t_exit_my;
                            if t_brick_enter > t_exit {
                                break;
                            }
                            if t_max_bx <= t_exit_my {
                                t_max_bx += t_delta_bx;
                                rx = rx.wrapping_add(usx);
                                lut_idx = lut_idx.wrapping_add(stride_x);
                            }
                            if t_max_bz < t_exit_my {
                                t_max_bz += t_delta_bz;
                                rz = rz.wrapping_add(usz);
                                lut_idx = lut_idx.wrapping_add(stride_z);
                            }
                            t_max_by = t_exit_my + t_delta_by;
                            if extra_y {
                                ry = ry.wrapping_add(usy).wrapping_add(usy);
                                lut_idx = lut_idx.wrapping_add(stride_y).wrapping_add(stride_y);
                            } else {
                                ry = ry.wrapping_add(usy);
                                lut_idx = lut_idx.wrapping_add(stride_y);
                            }
                            if ry >= ny_u32 {
                                break;
                            }
                            last_axis = 1;
                        } else {
                            t_brick_enter = t_exit_mz;
                            if t_brick_enter > t_exit {
                                break;
                            }
                            if t_max_bx <= t_exit_mz {
                                t_max_bx += t_delta_bx;
                                rx = rx.wrapping_add(usx);
                                lut_idx = lut_idx.wrapping_add(stride_x);
                            }
                            if t_max_by <= t_exit_mz {
                                t_max_by += t_delta_by;
                                ry = ry.wrapping_add(usy);
                                lut_idx = lut_idx.wrapping_add(stride_y);
                            }
                            t_max_bz = t_exit_mz + t_delta_bz;
                            if extra_z {
                                rz = rz.wrapping_add(usz).wrapping_add(usz);
                                lut_idx = lut_idx.wrapping_add(stride_z).wrapping_add(stride_z);
                            } else {
                                rz = rz.wrapping_add(usz);
                                lut_idx = lut_idx.wrapping_add(stride_z);
                            }
                            if rz >= nz_u32 {
                                break;
                            }
                            last_axis = 2;
                        }
                        continue;
                    }

                    let Some(&occ_word) = occ_bits.get(lut_idx >> 6) else {
                        break;
                    };
                    if ((occ_word >> (lut_idx & 63)) & 1) != 0 {
                        if let Some(&slot) = slots.get(lut_idx) {
                            if let Some(brick) = bricks.get(slot as usize) {
                                let t_brick_exit =
                                    t_max_bx.min(t_max_by).min(t_max_bz).min(t_exit);
                                traverse_brick_optical(
                                    brick,
                                    ro,
                                    rd,
                                    inv_d,
                                    step,
                                    t_exit,
                                    min_bx + rx as i32,
                                    min_by + ry as i32,
                                    min_bz + rz as i32,
                                    t_brick_enter,
                                    t_brick_exit,
                                    last_axis,
                                    t_delta_v,
                                    &mut first_hit_vox,
                                    &mut occupied_vox_len,
                                );
                            }
                        }
                    }

                    if t_max_bx <= t_max_by && t_max_bx <= t_max_bz {
                        t_brick_enter = t_max_bx;
                        if t_brick_enter > t_exit {
                            break;
                        }
                        t_max_bx += t_delta_bx;
                        rx = rx.wrapping_add(usx);
                        if rx >= nx_u32 {
                            break;
                        }
                        lut_idx = lut_idx.wrapping_add(stride_x);
                        last_axis = 0;
                    } else if t_max_by <= t_max_bz {
                        t_brick_enter = t_max_by;
                        if t_brick_enter > t_exit {
                            break;
                        }
                        t_max_by += t_delta_by;
                        ry = ry.wrapping_add(usy);
                        if ry >= ny_u32 {
                            break;
                        }
                        lut_idx = lut_idx.wrapping_add(stride_y);
                        last_axis = 1;
                    } else {
                        t_brick_enter = t_max_bz;
                        if t_brick_enter > t_exit {
                            break;
                        }
                        t_max_bz += t_delta_bz;
                        rz = rz.wrapping_add(usz);
                        if rz >= nz_u32 {
                            break;
                        }
                        lut_idx = lut_idx.wrapping_add(stride_z);
                        last_axis = 2;
                    }
                }
            } else {
                while let Some(&occ_word) = occ_bits.get(lut_idx >> 6) {
                    if ((occ_word >> (lut_idx & 63)) & 1) != 0 {
                        if let Some(&slot) = slots.get(lut_idx) {
                            if let Some(brick) = bricks.get(slot as usize) {
                                let t_brick_exit =
                                    t_max_bx.min(t_max_by).min(t_max_bz).min(t_exit);
                                traverse_brick_optical(
                                    brick,
                                    ro,
                                    rd,
                                    inv_d,
                                    step,
                                    t_exit,
                                    min_bx + rx as i32,
                                    min_by + ry as i32,
                                    min_bz + rz as i32,
                                    t_brick_enter,
                                    t_brick_exit,
                                    last_axis,
                                    t_delta_v,
                                    &mut first_hit_vox,
                                    &mut occupied_vox_len,
                                );
                            }
                        }
                    }

                    if t_max_bx <= t_max_by && t_max_bx <= t_max_bz {
                        t_brick_enter = t_max_bx;
                        if t_brick_enter > t_exit {
                            break;
                        }
                        t_max_bx += t_delta_bx;
                        rx = rx.wrapping_add(usx);
                        if rx >= nx_u32 {
                            break;
                        }
                        lut_idx = lut_idx.wrapping_add(stride_x);
                        last_axis = 0;
                    } else if t_max_by <= t_max_bz {
                        t_brick_enter = t_max_by;
                        if t_brick_enter > t_exit {
                            break;
                        }
                        t_max_by += t_delta_by;
                        ry = ry.wrapping_add(usy);
                        if ry >= ny_u32 {
                            break;
                        }
                        lut_idx = lut_idx.wrapping_add(stride_y);
                        last_axis = 1;
                    } else {
                        t_brick_enter = t_max_bz;
                        if t_brick_enter > t_exit {
                            break;
                        }
                        t_max_bz += t_delta_bz;
                        rz = rz.wrapping_add(usz);
                        if rz >= nz_u32 {
                            break;
                        }
                        lut_idx = lut_idx.wrapping_add(stride_z);
                        last_axis = 2;
                    }
                }
            }
        }
    } else {
        let mut bx = bx0;
        let mut by = by0;
        let mut bz = bz0;

        while bx >= min_b[0]
            && bx <= max_b[0]
            && by >= min_b[1]
            && by <= max_b[1]
            && bz >= min_b[2]
            && bz <= max_b[2]
            && t_brick_enter <= t_exit
        {
            if let Some(brick) = grid.get_brick_xyz(bx as i16, by as i16, bz as i16) {
                let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(t_exit);
                traverse_brick_optical(
                    brick,
                    ro,
                    rd,
                    inv_d,
                    step,
                    t_exit,
                    bx,
                    by,
                    bz,
                    t_brick_enter,
                    t_brick_exit,
                    last_axis,
                    t_delta_v,
                    &mut first_hit_vox,
                    &mut occupied_vox_len,
                );
            }

            if t_max_bx <= t_max_by && t_max_bx <= t_max_bz {
                t_brick_enter = t_max_bx;
                t_max_bx += t_delta_bx;
                bx += sx;
                last_axis = 0;
            } else if t_max_by <= t_max_bz {
                t_brick_enter = t_max_by;
                t_max_by += t_delta_by;
                by += sy;
                last_axis = 1;
            } else {
                t_brick_enter = t_max_bz;
                t_max_bz += t_delta_bz;
                bz += sz;
                last_axis = 2;
            }
        }
    }

    (first_hit_vox.map(|t| t * voxel_size_m), occupied_vox_len * voxel_size_m)
}

/// Compute local hemispherical Sky-View Factor (`0.0..=1.0`) from `origin` using
/// deterministic Fibonacci-hemisphere upward rays (cosine-weighted hemisphere fraction).
///
/// Uses 4-ray packet DDA (`raycast_any_hit_packet4_upward`) with 4-lane golden-angle
/// rotation recurrences when the grid has a dense LUT.
/// Returns `1.0` in unobstructed sky / empty grids and `0.0` inside an enclosed box.
pub fn compute_svf(grid: &SparseBrickGrid, origin: [f32; 3], n_rays: usize) -> f32 {
    if grid.is_empty() || n_rays == 0 {
        return 1.0;
    }
    if !(origin[0] + origin[1] + origin[2]).is_finite() {
        return 1.0;
    }

    let (bmin_w, bmax_w) = grid.bbox_world_m();
    let dx = (bmax_w[0] - bmin_w[0])
        .max((origin[0] - bmin_w[0]).abs())
        .max((bmax_w[0] - origin[0]).abs());
    let dy = (bmax_w[1] - bmin_w[1])
        .max((origin[1] - bmin_w[1]).abs())
        .max((bmax_w[1] - origin[1]).abs());
    let dz = (bmax_w[2] - bmin_w[2])
        .max((origin[2] - bmin_w[2]).abs())
        .max((bmax_w[2] - origin[2]).abs());
    let max_dist_m = sqrt_f32(dx * dx + dy * dy + dz * dz) + grid.voxel_size_m() * 4.0 + 1.0;

    // Hoist voxel-space origin, AABB, and dense LUT lookup once outside the ray loop.
    let o = grid.origin_xyz_m();
    let inv_v = grid.inv_voxel_size();
    let ro = [
        (origin[0] - o[0]) * inv_v,
        (origin[1] - o[1]) * inv_v,
        (origin[2] - o[2]) * inv_v,
    ];
    let max_t_vox = max_dist_m * inv_v;
    let bb = grid.bbox_bricks();
    let min_b = [i32::from(bb[0]), i32::from(bb[1]), i32::from(bb[2])];
    let max_b = [i32::from(bb[3]), i32::from(bb[4]), i32::from(bb[5])];
    let bmin = [(min_b[0] * 8) as f32, (min_b[1] * 8) as f32, (min_b[2] * 8) as f32];
    let bmax = [
        ((max_b[0] + 1) * 8) as f32,
        ((max_b[1] + 1) * 8) as f32,
        ((max_b[2] + 1) * 8) as f32,
    ];
    let dense_lut = grid.dense_lut();
    let bricks = grid.bricks();

    let mut visible_weight = 0.0f64;
    let mut total_weight = 0.0f64;
    let inv_n = 1.0 / (n_rays as f64);

    let mut i = 0usize;
    let mut cos_phi = 1.0f64;
    let mut sin_phi = 0.0f64;

    if let Some(lut) = dense_lut {
        let mut c4 = [1.0f64, COS_GOLDEN_ANGLE, COS_2_GOLDEN, COS_3_GOLDEN];
        let mut s4 = [0.0f64, SIN_GOLDEN_ANGLE, SIN_2_GOLDEN, SIN_3_GOLDEN];
        let n_packets = n_rays / 4;

        for pkt in 0..n_packets {
            let base = pkt * 4;
            let mut ct64 = [0.0f64; 4];
            let mut rdx = [0.0f32; 4];
            let mut rdy = [0.0f32; 4];
            let mut rdz = [0.0f32; 4];

            for j in 0..4 {
                let ct = ((base + j) as f64 + 0.5) * inv_n;
                ct64[j] = ct;
                let ct_f32 = ct as f32;
                let st_f32 = sqrt_f32((1.0 - ct_f32 * ct_f32).max(0.0));
                rdx[j] = st_f32 * (c4[j] as f32);
                rdy[j] = st_f32 * (s4[j] as f32);
                rdz[j] = ct_f32;
                total_weight += ct;
            }

            let hit4 = raycast_any_hit_packet4_upward(
                bricks, &lut, ro, rdx, rdy, rdz, bmin, bmax, max_t_vox, min_b, max_b,
            );
            for j in 0..4 {
                if !hit4[j] {
                    visible_weight += ct64[j];
                }
            }

            for j in 0..4 {
                let nc = c4[j] * COS_4_GOLDEN - s4[j] * SIN_4_GOLDEN;
                let ns = s4[j] * COS_4_GOLDEN + c4[j] * SIN_4_GOLDEN;
                c4[j] = nc;
                s4[j] = ns;
            }
            if (pkt & 255) == 255 {
                for j in 0..4 {
                    let r2 = c4[j] * c4[j] + s4[j] * s4[j];
                    let inv = 1.5 - 0.5 * r2;
                    c4[j] *= inv;
                    s4[j] *= inv;
                }
            }
        }

        i = n_packets * 4;
        cos_phi = c4[0];
        sin_phi = s4[0];
    }

    // Remainder rays (or hash-fallback grids).
    while i < n_rays {
        let cos_theta = ((i as f64) + 0.5) * inv_n;
        let ct_f32 = cos_theta as f32;
        let st_f32 = sqrt_f32((1.0 - ct_f32 * ct_f32).max(0.0));
        let rd = [
            st_f32 * (cos_phi as f32),
            st_f32 * (sin_phi as f32),
            ct_f32,
        ];
        total_weight += cos_theta;

        let (tx_near, tx_far, inv_x, sx) = slab_axis(ro[0], rd[0], bmin[0], bmax[0]);
        let (ty_near, ty_far, inv_y, sy) = slab_axis(ro[1], rd[1], bmin[1], bmax[1]);
        let inv_z = 1.0 / rd[2];
        let tz_near = (bmin[2] - ro[2]) * inv_z;
        let tz_far = (bmax[2] - ro[2]) * inv_z;

        let t_enter = 0.0f32.max(tx_near).max(ty_near).max(tz_near);
        let t_exit = max_t_vox.min(tx_far).min(ty_far).min(tz_far);

        let hit = if t_enter <= t_exit {
            let enter_axis = if t_enter == 0.0 {
                -1
            } else if tx_near >= ty_near && tx_near >= tz_near {
                0
            } else if ty_near >= tz_near {
                1
            } else {
                2
            };
            let inv_d = [inv_x, inv_y, inv_z];
            if let Some(lut) = dense_lut {
                raycast_any_hit_dense_upward(
                    bricks, &lut, ro, rd, inv_d, sx, sy, t_enter, t_exit, enter_axis, min_b, max_b,
                )
            } else {
                raycast_any_hit_hash_upward(
                    grid, ro, rd, inv_d, sx, sy, t_enter, t_exit, enter_axis, min_b, max_b,
                )
            }
        } else {
            false
        };

        if !hit {
            visible_weight += cos_theta;
        }

        let next_c = cos_phi * COS_GOLDEN_ANGLE - sin_phi * SIN_GOLDEN_ANGLE;
        let next_s = sin_phi * COS_GOLDEN_ANGLE + cos_phi * SIN_GOLDEN_ANGLE;
        cos_phi = next_c;
        sin_phi = next_s;
        if (i & 1023) == 1023 {
            let r2 = cos_phi * cos_phi + sin_phi * sin_phi;
            let inv = 1.5 - 0.5 * r2;
            cos_phi *= inv;
            sin_phi *= inv;
        }
        i += 1;
    }

    if total_weight <= 0.0 {
        1.0
    } else {
        (visible_weight / total_weight).clamp(0.0, 1.0) as f32
    }
}

/// Cast a side-row sprayer nozzle ray fan through the sparse canopy grid,
/// recording Beer-Lambert optical interception depth, first-hit depth, and exit transmission.
pub fn compute_spray_penetration(
    grid: &SparseBrickGrid,
    cfg: &NozzleConfig,
) -> SprayPenetration {
    let n_rays = cfg.n_rays;
    if n_rays == 0 || !cfg.max_dist_m.is_finite() || cfg.max_dist_m <= 0.0 {
        return SprayPenetration::default();
    }

    let aim_len2 = cfg.aim_dir[0] * cfg.aim_dir[0]
        + cfg.aim_dir[1] * cfg.aim_dir[1]
        + cfg.aim_dir[2] * cfg.aim_dir[2];
    if !aim_len2.is_finite() || aim_len2 <= 1e-24 {
        return SprayPenetration::default();
    }
    if !(cfg.origin_m[0] + cfg.origin_m[1] + cfg.origin_m[2]).is_finite() || grid.is_empty() {
        return SprayPenetration {
            hit_fraction: 0.0,
            mean_first_hit_m: 0.0,
            mean_optical_depth_m: 0.0,
            exit_transmission: 1.0,
            interception_ratio: 0.0,
            rays_cast: n_rays as u32,
        };
    }

    let inv_aim = 1.0 / sqrt_f32(aim_len2);
    let forward = [
        cfg.aim_dir[0] * inv_aim,
        cfg.aim_dir[1] * inv_aim,
        cfg.aim_dir[2] * inv_aim,
    ];

    // Construct vertical fan basis `up_fan` orthogonal to `forward` (aligned with +Z when possible).
    let ref_up = if forward[2].abs() < 0.95 {
        [0.0f32, 0.0, 1.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    let dot_up = forward[0] * ref_up[0] + forward[1] * ref_up[1] + forward[2] * ref_up[2];
    let ux = ref_up[0] - dot_up * forward[0];
    let uy = ref_up[1] - dot_up * forward[1];
    let uz = ref_up[2] - dot_up * forward[2];
    let inv_u = 1.0 / sqrt_f32((ux * ux + uy * uy + uz * uz).max(1e-24));
    let up_fan = [ux * inv_u, uy * inv_u, uz * inv_u];

    let half_angle = cfg.fan_half_angle_rad.abs().min(core::f32::consts::FRAC_PI_2);
    let k_ext = cfg.extinction_coeff.max(0.0);

    // Hoist grid metadata once across the entire fan.
    let o = grid.origin_xyz_m();
    let inv_v = grid.inv_voxel_size();
    let voxel_size_m = grid.voxel_size_m();
    let ro = [
        (cfg.origin_m[0] - o[0]) * inv_v,
        (cfg.origin_m[1] - o[1]) * inv_v,
        (cfg.origin_m[2] - o[2]) * inv_v,
    ];
    let max_t_vox = cfg.max_dist_m * inv_v;
    let bb = grid.bbox_bricks();
    let min_b = [i32::from(bb[0]), i32::from(bb[1]), i32::from(bb[2])];
    let max_b = [i32::from(bb[3]), i32::from(bb[4]), i32::from(bb[5])];
    let bmin = [(min_b[0] * 8) as f32, (min_b[1] * 8) as f32, (min_b[2] * 8) as f32];
    let bmax = [
        ((max_b[0] + 1) * 8) as f32,
        ((max_b[1] + 1) * 8) as f32,
        ((max_b[2] + 1) * 8) as f32,
    ];
    let dense_lut = grid.dense_lut();
    let bricks = grid.bricks();

    // Trig-free constant-angle rotation recurrence across the vertical fan.
    let (start_sa, start_ca) = if n_rays == 1 {
        (0.0f32, 1.0f32)
    } else {
        sin_cos_f32(-half_angle)
    };
    let delta_angle = if n_rays > 1 {
        (2.0 * half_angle) / ((n_rays - 1) as f32)
    } else {
        0.0f32
    };
    let (step_s, step_c) = sin_cos_f32(delta_angle);

    let mut cur_c = f64::from(start_ca);
    let mut cur_s = f64::from(start_sa);
    let sc64 = f64::from(step_c);
    let ss64 = f64::from(step_s);

    let mut hits = 0u32;
    let mut sum_first_hit = 0.0f64;
    let mut sum_optical_depth = 0.0f64;
    let mut sum_transmission = 0.0f64;

    for _ in 0..n_rays {
        let ca = cur_c as f32;
        let sa = cur_s as f32;
        let rd = [
            forward[0] * ca + up_fan[0] * sa,
            forward[1] * ca + up_fan[1] * sa,
            forward[2] * ca + up_fan[2] * sa,
        ];
        let nc = cur_c * sc64 - cur_s * ss64;
        let ns = cur_s * sc64 + cur_c * ss64;
        cur_c = nc;
        cur_s = ns;

        let (t_enter, t_exit, enter_axis, inv_d, step) =
            slab_aabb_3d(ro, rd, bmin, bmax, max_t_vox);
        if t_enter <= t_exit {
            let (first_hit, occ_len_m) = trace_optical_depth_clipped(
                grid,
                bricks,
                dense_lut,
                voxel_size_m,
                ro,
                rd,
                inv_d,
                step,
                t_enter,
                t_exit,
                enter_axis,
                min_b,
                max_b,
            );
            if let Some(hit_d) = first_hit {
                hits += 1;
                sum_first_hit += f64::from(hit_d);
                sum_optical_depth += f64::from(occ_len_m);
                sum_transmission += exp_f64(-f64::from(k_ext) * f64::from(occ_len_m));
            } else {
                sum_transmission += 1.0;
            }
        } else {
            sum_transmission += 1.0;
        }
    }

    let n_f64 = n_rays as f64;
    let exit_transmission = (sum_transmission / n_f64).clamp(0.0, 1.0) as f32;
    let hit_fraction = (f64::from(hits) / n_f64).clamp(0.0, 1.0) as f32;
    let mean_first_hit_m = if hits > 0 {
        (sum_first_hit / f64::from(hits)) as f32
    } else {
        0.0
    };
    let mean_optical_depth_m = if hits > 0 {
        (sum_optical_depth / f64::from(hits)) as f32
    } else {
        0.0
    };

    SprayPenetration {
        hit_fraction,
        mean_first_hit_m,
        mean_optical_depth_m,
        exit_transmission,
        interception_ratio: (1.0 - exit_transmission).clamp(0.0, 1.0),
        rays_cast: n_rays as u32,
    }
}

/// Compute variable-rate spray application dosage (`L/ha`) per tree/slot with automatic
/// `0.0 L/ha` nozzle shutoff over empty canopy gaps.
///
/// Formula:
/// `dose_l_ha = clamp(base_l_ha * (effective_volume_m3 / ref_volume_m3) * (1.0 - alpha_void * porosity_ratio), min_l_ha, max_l_ha)`
/// when `effective_volume_m3 > gap_threshold_m3`, else `0.0 L/ha`.
pub fn compute_spray_map(trees: &[TreeSprayInput], cfg: &SprayMapConfig) -> Vec<SprayCell> {
    let mut cells = Vec::with_capacity(trees.len());
    let ref_ok = cfg.ref_volume_m3.is_finite() && cfg.ref_volume_m3 > 0.0;
    let alpha_void = cfg.alpha_void.clamp(0.0, 1.0);
    let min_dose = cfg.min_l_ha.max(0.0);
    let max_dose = cfg.max_l_ha.max(min_dose);
    let base_l_ha = cfg.base_l_ha.max(0.0);

    for t in trees {
        let is_gap = !ref_ok
            || !t.effective_volume_m3.is_finite()
            || t.effective_volume_m3 <= cfg.gap_threshold_m3;
        if is_gap {
            cells.push(SprayCell {
                tree_id: t.tree_id,
                x_m: t.x_m,
                y_m: t.y_m,
                dose_l_ha: 0.0,
                shutoff: true,
            });
        } else {
            let porosity = if t.porosity_ratio.is_finite() {
                t.porosity_ratio.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let raw = base_l_ha
                * (t.effective_volume_m3 / cfg.ref_volume_m3)
                * (1.0 - alpha_void * porosity);
            let dose_l_ha = raw.clamp(min_dose, max_dose);
            cells.push(SprayCell {
                tree_id: t.tree_id,
                x_m: t.x_m,
                y_m: t.y_m,
                dose_l_ha,
                shutoff: dose_l_ha <= 0.0,
            });
        }
    }

    cells
}
