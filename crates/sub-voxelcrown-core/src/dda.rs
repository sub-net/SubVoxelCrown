//! Two-level Amanatides-Woo 3D Bitmask DDA Raycaster, Sky-View Factor (SVF),
//! Nozzle Spray Penetration, and Variable-Rate `L/ha` Spray Mapping.
//!
//! Pure `#![no_std]` + `alloc` implementation with zero heap allocations per ray:
//! - Coarse DDA steps `8x8x8` brick coordinates `(bx, by, bz)` via linear L1 `DenseLutRef`
//!   stepping (1 array load per brick, zero hashing), with O(1) hash fallback for huge grids
//! - Fine DDA steps local voxels `(lx, ly, lz)` with bitmask tests, branchless 3-axis stepping,
//!   and empty Z-slice fast-skip

use alloc::vec::Vec;

use crate::brick::Brick64;
use crate::grid::{DenseLutRef, SparseBrickGrid};
use crate::math::{exp_f64, sin_cos_f32, sqrt_f32, sqrt_f64};

/// `cos(pi * (3 - sqrt(5)))` for trig-free Fibonacci hemisphere stepping.
const COS_GOLDEN_ANGLE: f64 = -0.737_368_878_078_319_7;
/// `sin(pi * (3 - sqrt(5)))` for trig-free Fibonacci hemisphere stepping.
const SIN_GOLDEN_ANGLE: f64 = 0.675_490_294_261_523_8;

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

/// Prepared voxel-space DDA ray state clipped to the grid brick AABB.
struct PreparedRay {
    ro: [f32; 3],
    rd: [f32; 3],
    inv_d: [f32; 3],
    step: [i32; 3],
    step_off: [i32; 3],
    enter_local: [i32; 3],
    t_enter: f32,
    t_exit: f32,
    enter_axis: i8,
    min_b: [i32; 3],
    max_b: [i32; 3],
}

enum FineHit {
    Miss,
    OutOfRange,
    Hit(RayHit),
}

/// Inline 2-instruction integer floor for bounded voxel coordinates.
#[inline(always)]
fn fast_floor_i32(x: f32) -> i32 {
    let i = x as i32;
    i - i32::from(x < (i as f32))
}

#[inline(always)]
fn clip_ray_to_aabb(
    ro: [f32; 3],
    rd: [f32; 3],
    bmin_vox: [f32; 3],
    bmax_vox: [f32; 3],
    min_b: [i32; 3],
    max_b: [i32; 3],
    max_t_vox: f32,
) -> Option<PreparedRay> {
    let mut t_enter = 0.0f32;
    let mut t_exit = max_t_vox;
    let mut enter_axis: i8 = -1;
    let mut inv_d = [0.0f32; 3];
    let mut step = [0i32; 3];
    let mut step_off = [0i32; 3];
    let mut enter_local = [0i32; 3];

    for a in 0..3 {
        let bmin = bmin_vox[a];
        let bmax = bmax_vox[a];
        let d = rd[a];
        if d.abs() <= 1e-9 {
            if ro[a] < bmin || ro[a] >= bmax {
                return None;
            }
            inv_d[a] = f32::INFINITY;
            step[a] = 0;
            step_off[a] = 0;
            enter_local[a] = 7;
        } else {
            let id = 1.0 / d;
            let pos = d > 0.0;
            inv_d[a] = id;
            step[a] = if pos { 1 } else { -1 };
            step_off[a] = i32::from(pos);
            enter_local[a] = if pos { 0 } else { 7 };
            let mut t0 = (bmin - ro[a]) * id;
            let mut t1 = (bmax - ro[a]) * id;
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            if t0 > t_enter {
                t_enter = t0;
                enter_axis = a as i8;
            }
            if t1 < t_exit {
                t_exit = t1;
            }
            if t_enter > t_exit {
                return None;
            }
        }
    }

    Some(PreparedRay {
        ro,
        rd,
        inv_d,
        step,
        step_off,
        enter_local,
        t_enter,
        t_exit,
        enter_axis,
        min_b,
        max_b,
    })
}

#[inline(always)]
fn prepare_ray(
    grid: &SparseBrickGrid,
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist_m: f32,
) -> Option<PreparedRay> {
    if grid.is_empty() || max_dist_m < 0.0 {
        return None;
    }
    if !(origin[0] + origin[1] + origin[2] + dir[0] + dir[1] + dir[2] + max_dist_m).is_finite() {
        return None;
    }

    let len2 = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if len2 <= 1e-24 {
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
    let bmin_vox = [(min_b[0] * 8) as f32, (min_b[1] * 8) as f32, (min_b[2] * 8) as f32];
    let bmax_vox = [
        ((max_b[0] + 1) * 8) as f32,
        ((max_b[1] + 1) * 8) as f32,
        ((max_b[2] + 1) * 8) as f32,
    ];

    clip_ray_to_aabb(ro, rd, bmin_vox, bmax_vox, min_b, max_b, max_t_vox)
}

/// Compute initial global voxel coordinate on axis `a` at `t_enter`, clamping inside the AABB
/// and breaking exact-boundary ties symmetrically for negative ray directions.
#[inline(always)]
fn initial_voxel_axis(ray: &PreparedRay, a: usize) -> i32 {
    let min_v = ray.min_b[a] * 8;
    let max_v = (ray.max_b[a] + 1) * 8 - 1;
    if ray.enter_axis == a as i8 && ray.t_enter > 0.0 {
        return if ray.step[a] > 0 { min_v } else { max_v };
    }
    let coord = ray.ro[a] + ray.rd[a] * ray.t_enter;
    let mut v = fast_floor_i32(coord);
    if ray.step[a] < 0 && coord == (v as f32) {
        v -= 1;
    }
    v.clamp(min_v, max_v)
}

#[inline(always)]
fn local_entry(ro: f32, rd: f32, t: f32, brick_coord: i32, step: i32) -> i32 {
    let coord = ro + rd * t - (brick_coord * 8) as f32;
    let mut l = fast_floor_i32(coord);
    if step < 0 && coord == (l as f32) {
        l -= 1;
    }
    l.clamp(0, 7)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn traverse_brick_hit(
    brick: &Brick64,
    ray: &PreparedRay,
    origin: [f32; 3],
    voxel_size_m: f32,
    max_dist_m: f32,
    bx: i32,
    by: i32,
    bz: i32,
    t_brick_enter: f32,
    t_brick_exit: f32,
    last_axis: i8,
    t_delta_v: [f32; 3],
) -> FineHit {
    let [sx, sy, sz] = ray.step;
    let [ox, oy, oz] = ray.step_off;

    let mut lx = if last_axis == 0 && t_brick_enter > 0.0 {
        ray.enter_local[0]
    } else {
        local_entry(ray.ro[0], ray.rd[0], t_brick_enter, bx, sx)
    };
    let mut ly = if last_axis == 1 && t_brick_enter > 0.0 {
        ray.enter_local[1]
    } else {
        local_entry(ray.ro[1], ray.rd[1], t_brick_enter, by, sy)
    };
    let mut lz = if last_axis == 2 && t_brick_enter > 0.0 {
        ray.enter_local[2]
    } else {
        local_entry(ray.ro[2], ray.rd[2], t_brick_enter, bz, sz)
    };

    let mut t_max_vx = if sx != 0 {
        ((bx * 8 + lx + ox) as f32 - ray.ro[0]) * ray.inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_vy = if sy != 0 {
        ((by * 8 + ly + oy) as f32 - ray.ro[1]) * ray.inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_vz = if sz != 0 {
        ((bz * 8 + lz + oz) as f32 - ray.ro[2]) * ray.inv_d[2]
    } else {
        f32::INFINITY
    };

    let [t_delta_vx, t_delta_vy, t_delta_vz] = t_delta_v;
    let mut t_cur = t_brick_enter;
    let mut fine_axis = last_axis;

    while ((lx | ly | lz) & !7) == 0 && t_cur <= ray.t_exit {
        let slice = brick.slices[(lz & 7) as usize];
        if slice != 0 {
            if ((slice >> (((ly & 7) << 3) | (lx & 7))) & 1) != 0 {
                let dist_m = t_cur.max(0.0) * voxel_size_m;
                if dist_m <= max_dist_m + 1e-5 {
                    let clamped_dist = dist_m.min(max_dist_m);
                    let normal = match fine_axis {
                        0 => [(-sx) as i8, 0, 0],
                        1 => [0, (-sy) as i8, 0],
                        2 => [0, 0, (-sz) as i8],
                        _ => [0, 0, 0],
                    };
                    return FineHit::Hit(RayHit {
                        distance_m: clamped_dist,
                        position_m: [
                            origin[0] + ray.rd[0] * clamped_dist,
                            origin[1] + ray.rd[1] * clamped_dist,
                            origin[2] + ray.rd[2] * clamped_dist,
                        ],
                        voxel: [bx * 8 + lx, by * 8 + ly, bz * 8 + lz],
                        normal,
                    });
                }
                return FineHit::OutOfRange;
            }
        } else if t_max_vz >= t_brick_exit {
            // Empty Z-slice spans the remainder of this brick along the ray.
            break;
        } else {
            // Fast-skip empty Z-slice directly to the next Z-slice boundary.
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
            fine_axis = 2;
            continue;
        }

        let step_x = t_max_vx <= t_max_vy && t_max_vx <= t_max_vz;
        let step_y = !step_x && t_max_vy <= t_max_vz;
        let step_z = !step_x && !step_y;
        t_cur = if step_x {
            t_max_vx
        } else if step_y {
            t_max_vy
        } else {
            t_max_vz
        };
        t_max_vx += if step_x { t_delta_vx } else { 0.0 };
        t_max_vy += if step_y { t_delta_vy } else { 0.0 };
        t_max_vz += if step_z { t_delta_vz } else { 0.0 };
        lx += if step_x { sx } else { 0 };
        ly += if step_y { sy } else { 0 };
        lz += if step_z { sz } else { 0 };
        fine_axis = if step_x {
            0
        } else if step_y {
            1
        } else {
            2
        };
    }

    FineHit::Miss
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn traverse_brick_any_hit(
    brick: &Brick64,
    ray: &PreparedRay,
    bx: i32,
    by: i32,
    bz: i32,
    t_brick_enter: f32,
    t_brick_exit: f32,
    last_axis: i8,
    t_delta_v: [f32; 3],
) -> bool {
    let [sx, sy, sz] = ray.step;
    let [ox, oy, oz] = ray.step_off;

    let mut lx = if last_axis == 0 && t_brick_enter > 0.0 {
        ray.enter_local[0]
    } else {
        local_entry(ray.ro[0], ray.rd[0], t_brick_enter, bx, sx)
    };
    let mut ly = if last_axis == 1 && t_brick_enter > 0.0 {
        ray.enter_local[1]
    } else {
        local_entry(ray.ro[1], ray.rd[1], t_brick_enter, by, sy)
    };
    let mut lz = if last_axis == 2 && t_brick_enter > 0.0 {
        ray.enter_local[2]
    } else {
        local_entry(ray.ro[2], ray.rd[2], t_brick_enter, bz, sz)
    };

    let mut t_max_vx = if sx != 0 {
        ((bx * 8 + lx + ox) as f32 - ray.ro[0]) * ray.inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_vy = if sy != 0 {
        ((by * 8 + ly + oy) as f32 - ray.ro[1]) * ray.inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_vz = if sz != 0 {
        ((bz * 8 + lz + oz) as f32 - ray.ro[2]) * ray.inv_d[2]
    } else {
        f32::INFINITY
    };

    let [t_delta_vx, t_delta_vy, t_delta_vz] = t_delta_v;
    let mut t_cur = t_brick_enter;

    while ((lx | ly | lz) & !7) == 0 && t_cur <= ray.t_exit {
        let slice = brick.slices[(lz & 7) as usize];
        if slice != 0 {
            if ((slice >> (((ly & 7) << 3) | (lx & 7))) & 1) != 0 {
                return true;
            }
        } else if t_max_vz >= t_brick_exit {
            break;
        } else {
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
            continue;
        }

        let step_x = t_max_vx <= t_max_vy && t_max_vx <= t_max_vz;
        let step_y = !step_x && t_max_vy <= t_max_vz;
        let step_z = !step_x && !step_y;
        t_cur = if step_x {
            t_max_vx
        } else if step_y {
            t_max_vy
        } else {
            t_max_vz
        };
        t_max_vx += if step_x { t_delta_vx } else { 0.0 };
        t_max_vy += if step_y { t_delta_vy } else { 0.0 };
        t_max_vz += if step_z { t_delta_vz } else { 0.0 };
        lx += if step_x { sx } else { 0 };
        ly += if step_y { sy } else { 0 };
        lz += if step_z { sz } else { 0 };
    }

    false
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn traverse_brick_optical(
    brick: &Brick64,
    ray: &PreparedRay,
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
    let [sx, sy, sz] = ray.step;
    let [ox, oy, oz] = ray.step_off;

    let mut lx = if last_axis == 0 && t_brick_enter > 0.0 {
        ray.enter_local[0]
    } else {
        local_entry(ray.ro[0], ray.rd[0], t_brick_enter, bx, sx)
    };
    let mut ly = if last_axis == 1 && t_brick_enter > 0.0 {
        ray.enter_local[1]
    } else {
        local_entry(ray.ro[1], ray.rd[1], t_brick_enter, by, sy)
    };
    let mut lz = if last_axis == 2 && t_brick_enter > 0.0 {
        ray.enter_local[2]
    } else {
        local_entry(ray.ro[2], ray.rd[2], t_brick_enter, bz, sz)
    };

    let mut t_max_vx = if sx != 0 {
        ((bx * 8 + lx + ox) as f32 - ray.ro[0]) * ray.inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_vy = if sy != 0 {
        ((by * 8 + ly + oy) as f32 - ray.ro[1]) * ray.inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_vz = if sz != 0 {
        ((bz * 8 + lz + oz) as f32 - ray.ro[2]) * ray.inv_d[2]
    } else {
        f32::INFINITY
    };

    let [t_delta_vx, t_delta_vy, t_delta_vz] = t_delta_v;
    let mut t_cur = t_brick_enter;

    while ((lx | ly | lz) & !7) == 0 && t_cur < ray.t_exit {
        let slice = brick.slices[(lz & 7) as usize];
        if slice == 0 && t_max_vz >= t_brick_exit {
            break;
        }

        let step_x = t_max_vx <= t_max_vy && t_max_vx <= t_max_vz;
        let step_y = !step_x && t_max_vy <= t_max_vz;
        let step_z = !step_x && !step_y;
        let t_step = if step_x {
            t_max_vx
        } else if step_y {
            t_max_vy
        } else {
            t_max_vz
        };
        let t_next = t_step.min(ray.t_exit);

        if slice != 0 && ((slice >> (((ly & 7) << 3) | (lx & 7))) & 1) != 0 {
            if first_hit_vox.is_none() {
                *first_hit_vox = Some(t_cur.max(0.0));
            }
            *occupied_vox_len += (t_next - t_cur).max(0.0);
        }

        t_cur = t_step;
        t_max_vx += if step_x { t_delta_vx } else { 0.0 };
        t_max_vy += if step_y { t_delta_vy } else { 0.0 };
        t_max_vz += if step_z { t_delta_vz } else { 0.0 };
        lx += if step_x { sx } else { 0 };
        ly += if step_y { sy } else { 0 };
        lz += if step_z { sz } else { 0 };
    }
}

/// Two-level Amanatides-Woo 3D bitmask DDA raycast returning the closest occupied voxel hit.
///
/// Performs zero heap allocations. Steps coarse `8x8x8` bricks via linear L1 `DenseLutRef`
/// indexing (or O(1) hash fallback for sparse wide grids), entering fine bitmask traversal
/// with empty Z-slice fast-skip only for allocated bricks.
pub fn raycast_dda(
    grid: &SparseBrickGrid,
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist_m: f32,
) -> Option<RayHit> {
    let ray = prepare_ray(grid, origin, dir, max_dist_m)?;

    let vx0 = initial_voxel_axis(&ray, 0);
    let vy0 = initial_voxel_axis(&ray, 1);
    let vz0 = initial_voxel_axis(&ray, 2);

    let bx0 = vx0 >> 3;
    let by0 = vy0 >> 3;
    let bz0 = vz0 >> 3;

    let [sx, sy, sz] = ray.step;
    let [ox, oy, oz] = ray.step_off;
    let t_delta_vx = if sx != 0 { ray.inv_d[0].abs() } else { f32::INFINITY };
    let t_delta_vy = if sy != 0 { ray.inv_d[1].abs() } else { f32::INFINITY };
    let t_delta_vz = if sz != 0 { ray.inv_d[2].abs() } else { f32::INFINITY };
    let t_delta_bx = 8.0 * t_delta_vx;
    let t_delta_by = 8.0 * t_delta_vy;
    let t_delta_bz = 8.0 * t_delta_vz;

    let mut t_max_bx = if sx != 0 {
        (((bx0 + ox) * 8) as f32 - ray.ro[0]) * ray.inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_by = if sy != 0 {
        (((by0 + oy) * 8) as f32 - ray.ro[1]) * ray.inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_bz = if sz != 0 {
        (((bz0 + oz) * 8) as f32 - ray.ro[2]) * ray.inv_d[2]
    } else {
        f32::INFINITY
    };

    let t_delta_v = [t_delta_vx, t_delta_vy, t_delta_vz];
    let mut t_brick_enter = ray.t_enter;
    let mut last_axis = ray.enter_axis;
    let voxel_size_m = grid.voxel_size_m();

    if let Some(lut) = grid.dense_lut() {
        let bricks = grid.bricks();
        let slots = lut.slots;
        let min_bx = i32::from(lut.min_b[0]);
        let min_by = i32::from(lut.min_b[1]);
        let min_bz = i32::from(lut.min_b[2]);
        let [nx, ny, nz] = lut.dims;
        let nx_u32 = nx as u32;
        let ny_u32 = ny as u32;
        let nz_u32 = nz as u32;

        let usx = sx as u32;
        let usy = sy as u32;
        let usz = sz as u32;
        let ustride_x = (sx as isize) as usize;
        let ustride_y = ((sy as isize) * (nx as isize)) as usize;
        let ustride_z = ((sz as isize) * ((nx * ny) as isize)) as usize;

        let mut rx = (bx0 - min_bx) as u32;
        let mut ry = (by0 - min_by) as u32;
        let mut rz = (bz0 - min_bz) as u32;
        let mut lut_idx = ((rz as usize) * ny + (ry as usize)) * nx + (rx as usize);

        while rx < nx_u32 && ry < ny_u32 && rz < nz_u32 && t_brick_enter <= ray.t_exit {
            let Some(&slot) = slots.get(lut_idx) else {
                break;
            };
            if slot != DenseLutRef::EMPTY {
                if let Some(brick) = bricks.get(slot as usize) {
                    let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(ray.t_exit);
                    match traverse_brick_hit(
                        brick,
                        &ray,
                        origin,
                        voxel_size_m,
                        max_dist_m,
                        min_bx + rx as i32,
                        min_by + ry as i32,
                        min_bz + rz as i32,
                        t_brick_enter,
                        t_brick_exit,
                        last_axis,
                        t_delta_v,
                    ) {
                        FineHit::Hit(hit) => return Some(hit),
                        FineHit::OutOfRange => return None,
                        FineHit::Miss => {}
                    }
                }
            }

            let step_x = t_max_bx <= t_max_by && t_max_bx <= t_max_bz;
            let step_y = !step_x && t_max_by <= t_max_bz;
            let step_z = !step_x && !step_y;
            t_brick_enter = if step_x {
                t_max_bx
            } else if step_y {
                t_max_by
            } else {
                t_max_bz
            };
            t_max_bx += if step_x { t_delta_bx } else { 0.0 };
            t_max_by += if step_y { t_delta_by } else { 0.0 };
            t_max_bz += if step_z { t_delta_bz } else { 0.0 };
            rx = rx.wrapping_add(if step_x { usx } else { 0 });
            ry = ry.wrapping_add(if step_y { usy } else { 0 });
            rz = rz.wrapping_add(if step_z { usz } else { 0 });
            lut_idx = lut_idx.wrapping_add(if step_x {
                ustride_x
            } else if step_y {
                ustride_y
            } else {
                ustride_z
            });
            last_axis = if step_x {
                0
            } else if step_y {
                1
            } else {
                2
            };
        }

        return None;
    }

    // Hash fallback when grid exceeds dense LUT limit.
    let mut bx = bx0;
    let mut by = by0;
    let mut bz = bz0;

    while bx >= ray.min_b[0]
        && bx <= ray.max_b[0]
        && by >= ray.min_b[1]
        && by <= ray.max_b[1]
        && bz >= ray.min_b[2]
        && bz <= ray.max_b[2]
        && t_brick_enter <= ray.t_exit
    {
        if let Some(brick) = grid.get_brick_xyz(bx as i16, by as i16, bz as i16) {
            let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(ray.t_exit);
            match traverse_brick_hit(
                brick,
                &ray,
                origin,
                voxel_size_m,
                max_dist_m,
                bx,
                by,
                bz,
                t_brick_enter,
                t_brick_exit,
                last_axis,
                t_delta_v,
            ) {
                FineHit::Hit(hit) => return Some(hit),
                FineHit::OutOfRange => return None,
                FineHit::Miss => {}
            }
        }

        let step_x = t_max_bx <= t_max_by && t_max_bx <= t_max_bz;
        let step_y = !step_x && t_max_by <= t_max_bz;
        let step_z = !step_x && !step_y;
        t_brick_enter = if step_x {
            t_max_bx
        } else if step_y {
            t_max_by
        } else {
            t_max_bz
        };
        t_max_bx += if step_x { t_delta_bx } else { 0.0 };
        t_max_by += if step_y { t_delta_by } else { 0.0 };
        t_max_bz += if step_z { t_delta_bz } else { 0.0 };
        bx += if step_x { sx } else { 0 };
        by += if step_y { sy } else { 0 };
        bz += if step_z { sz } else { 0 };
        last_axis = if step_x {
            0
        } else if step_y {
            1
        } else {
            2
        };
    }

    None
}

/// Internal unit-direction any-hit shadow raycast for `compute_svf`, skipping `RayHit`
/// construction and reusing hoisted voxel-space origin/bbox/LUT state.
#[inline(always)]
fn raycast_any_hit_prepared(
    grid: &SparseBrickGrid,
    dense_lut: Option<DenseLutRef<'_>>,
    ray: &PreparedRay,
) -> bool {
    let vx0 = initial_voxel_axis(ray, 0);
    let vy0 = initial_voxel_axis(ray, 1);
    let vz0 = initial_voxel_axis(ray, 2);

    let bx0 = vx0 >> 3;
    let by0 = vy0 >> 3;
    let bz0 = vz0 >> 3;

    let [sx, sy, sz] = ray.step;
    let [ox, oy, oz] = ray.step_off;
    let t_delta_vx = if sx != 0 { ray.inv_d[0].abs() } else { f32::INFINITY };
    let t_delta_vy = if sy != 0 { ray.inv_d[1].abs() } else { f32::INFINITY };
    let t_delta_vz = if sz != 0 { ray.inv_d[2].abs() } else { f32::INFINITY };
    let t_delta_bx = 8.0 * t_delta_vx;
    let t_delta_by = 8.0 * t_delta_vy;
    let t_delta_bz = 8.0 * t_delta_vz;

    let mut t_max_bx = if sx != 0 {
        (((bx0 + ox) * 8) as f32 - ray.ro[0]) * ray.inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_by = if sy != 0 {
        (((by0 + oy) * 8) as f32 - ray.ro[1]) * ray.inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_bz = if sz != 0 {
        (((bz0 + oz) * 8) as f32 - ray.ro[2]) * ray.inv_d[2]
    } else {
        f32::INFINITY
    };

    let t_delta_v = [t_delta_vx, t_delta_vy, t_delta_vz];
    let mut t_brick_enter = ray.t_enter;
    let mut last_axis = ray.enter_axis;

    if let Some(lut) = dense_lut {
        let bricks = grid.bricks();
        let slots = lut.slots;
        let min_bx = i32::from(lut.min_b[0]);
        let min_by = i32::from(lut.min_b[1]);
        let min_bz = i32::from(lut.min_b[2]);
        let [nx, ny, nz] = lut.dims;
        let nx_u32 = nx as u32;
        let ny_u32 = ny as u32;
        let nz_u32 = nz as u32;

        let usx = sx as u32;
        let usy = sy as u32;
        let usz = sz as u32;
        let ustride_x = (sx as isize) as usize;
        let ustride_y = ((sy as isize) * (nx as isize)) as usize;
        let ustride_z = ((sz as isize) * ((nx * ny) as isize)) as usize;

        let mut rx = (bx0 - min_bx) as u32;
        let mut ry = (by0 - min_by) as u32;
        let mut rz = (bz0 - min_bz) as u32;
        let mut lut_idx = ((rz as usize) * ny + (ry as usize)) * nx + (rx as usize);

        while rx < nx_u32 && ry < ny_u32 && rz < nz_u32 && t_brick_enter <= ray.t_exit {
            let Some(&slot) = slots.get(lut_idx) else {
                break;
            };
            if slot != DenseLutRef::EMPTY {
                if let Some(brick) = bricks.get(slot as usize) {
                    let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(ray.t_exit);
                    if traverse_brick_any_hit(
                        brick,
                        ray,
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

            let step_x = t_max_bx <= t_max_by && t_max_bx <= t_max_bz;
            let step_y = !step_x && t_max_by <= t_max_bz;
            let step_z = !step_x && !step_y;
            t_brick_enter = if step_x {
                t_max_bx
            } else if step_y {
                t_max_by
            } else {
                t_max_bz
            };
            t_max_bx += if step_x { t_delta_bx } else { 0.0 };
            t_max_by += if step_y { t_delta_by } else { 0.0 };
            t_max_bz += if step_z { t_delta_bz } else { 0.0 };
            rx = rx.wrapping_add(if step_x { usx } else { 0 });
            ry = ry.wrapping_add(if step_y { usy } else { 0 });
            rz = rz.wrapping_add(if step_z { usz } else { 0 });
            lut_idx = lut_idx.wrapping_add(if step_x {
                ustride_x
            } else if step_y {
                ustride_y
            } else {
                ustride_z
            });
            last_axis = if step_x {
                0
            } else if step_y {
                1
            } else {
                2
            };
        }

        return false;
    }

    let mut bx = bx0;
    let mut by = by0;
    let mut bz = bz0;

    while bx >= ray.min_b[0]
        && bx <= ray.max_b[0]
        && by >= ray.min_b[1]
        && by <= ray.max_b[1]
        && bz >= ray.min_b[2]
        && bz <= ray.max_b[2]
        && t_brick_enter <= ray.t_exit
    {
        if let Some(brick) = grid.get_brick_xyz(bx as i16, by as i16, bz as i16) {
            let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(ray.t_exit);
            if traverse_brick_any_hit(
                brick,
                ray,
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

        let step_x = t_max_bx <= t_max_by && t_max_bx <= t_max_bz;
        let step_y = !step_x && t_max_by <= t_max_bz;
        let step_z = !step_x && !step_y;
        t_brick_enter = if step_x {
            t_max_bx
        } else if step_y {
            t_max_by
        } else {
            t_max_bz
        };
        t_max_bx += if step_x { t_delta_bx } else { 0.0 };
        t_max_by += if step_y { t_delta_by } else { 0.0 };
        t_max_bz += if step_z { t_delta_bz } else { 0.0 };
        bx += if step_x { sx } else { 0 };
        by += if step_y { sy } else { 0 };
        bz += if step_z { sz } else { 0 };
        last_axis = if step_x {
            0
        } else if step_y {
            1
        } else {
            2
        };
    }

    false
}

/// Trace a single ray through the entire sparse grid, returning `(first_hit_m, occupied_path_m)`.
///
/// Accumulates the exact metric path length spent inside all occupied voxels along the ray
/// for Beer-Lambert optical interception modeling. Zero heap allocations.
fn trace_optical_depth(
    grid: &SparseBrickGrid,
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist_m: f32,
) -> (Option<f32>, f32) {
    let Some(ray) = prepare_ray(grid, origin, dir, max_dist_m) else {
        return (None, 0.0);
    };

    let vx0 = initial_voxel_axis(&ray, 0);
    let vy0 = initial_voxel_axis(&ray, 1);
    let vz0 = initial_voxel_axis(&ray, 2);

    let bx0 = vx0 >> 3;
    let by0 = vy0 >> 3;
    let bz0 = vz0 >> 3;

    let [sx, sy, sz] = ray.step;
    let [ox, oy, oz] = ray.step_off;
    let t_delta_vx = if sx != 0 { ray.inv_d[0].abs() } else { f32::INFINITY };
    let t_delta_vy = if sy != 0 { ray.inv_d[1].abs() } else { f32::INFINITY };
    let t_delta_vz = if sz != 0 { ray.inv_d[2].abs() } else { f32::INFINITY };
    let t_delta_bx = 8.0 * t_delta_vx;
    let t_delta_by = 8.0 * t_delta_vy;
    let t_delta_bz = 8.0 * t_delta_vz;

    let mut t_max_bx = if sx != 0 {
        (((bx0 + ox) * 8) as f32 - ray.ro[0]) * ray.inv_d[0]
    } else {
        f32::INFINITY
    };
    let mut t_max_by = if sy != 0 {
        (((by0 + oy) * 8) as f32 - ray.ro[1]) * ray.inv_d[1]
    } else {
        f32::INFINITY
    };
    let mut t_max_bz = if sz != 0 {
        (((bz0 + oz) * 8) as f32 - ray.ro[2]) * ray.inv_d[2]
    } else {
        f32::INFINITY
    };

    let t_delta_v = [t_delta_vx, t_delta_vy, t_delta_vz];
    let mut t_brick_enter = ray.t_enter;
    let mut last_axis = ray.enter_axis;
    let mut first_hit_vox: Option<f32> = None;
    let mut occupied_vox_len = 0.0f32;

    if let Some(lut) = grid.dense_lut() {
        let bricks = grid.bricks();
        let slots = lut.slots;
        let min_bx = i32::from(lut.min_b[0]);
        let min_by = i32::from(lut.min_b[1]);
        let min_bz = i32::from(lut.min_b[2]);
        let [nx, ny, nz] = lut.dims;
        let nx_u32 = nx as u32;
        let ny_u32 = ny as u32;
        let nz_u32 = nz as u32;

        let usx = sx as u32;
        let usy = sy as u32;
        let usz = sz as u32;
        let ustride_x = (sx as isize) as usize;
        let ustride_y = ((sy as isize) * (nx as isize)) as usize;
        let ustride_z = ((sz as isize) * ((nx * ny) as isize)) as usize;

        let mut rx = (bx0 - min_bx) as u32;
        let mut ry = (by0 - min_by) as u32;
        let mut rz = (bz0 - min_bz) as u32;
        let mut lut_idx = ((rz as usize) * ny + (ry as usize)) * nx + (rx as usize);

        while rx < nx_u32 && ry < ny_u32 && rz < nz_u32 && t_brick_enter <= ray.t_exit {
            let Some(&slot) = slots.get(lut_idx) else {
                break;
            };
            if slot != DenseLutRef::EMPTY {
                if let Some(brick) = bricks.get(slot as usize) {
                    let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(ray.t_exit);
                    traverse_brick_optical(
                        brick,
                        &ray,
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

            let step_x = t_max_bx <= t_max_by && t_max_bx <= t_max_bz;
            let step_y = !step_x && t_max_by <= t_max_bz;
            let step_z = !step_x && !step_y;
            t_brick_enter = if step_x {
                t_max_bx
            } else if step_y {
                t_max_by
            } else {
                t_max_bz
            };
            t_max_bx += if step_x { t_delta_bx } else { 0.0 };
            t_max_by += if step_y { t_delta_by } else { 0.0 };
            t_max_bz += if step_z { t_delta_bz } else { 0.0 };
            rx = rx.wrapping_add(if step_x { usx } else { 0 });
            ry = ry.wrapping_add(if step_y { usy } else { 0 });
            rz = rz.wrapping_add(if step_z { usz } else { 0 });
            lut_idx = lut_idx.wrapping_add(if step_x {
                ustride_x
            } else if step_y {
                ustride_y
            } else {
                ustride_z
            });
            last_axis = if step_x {
                0
            } else if step_y {
                1
            } else {
                2
            };
        }

        let v = grid.voxel_size_m();
        return (first_hit_vox.map(|t| t * v), occupied_vox_len * v);
    }

    let mut bx = bx0;
    let mut by = by0;
    let mut bz = bz0;

    while bx >= ray.min_b[0]
        && bx <= ray.max_b[0]
        && by >= ray.min_b[1]
        && by <= ray.max_b[1]
        && bz >= ray.min_b[2]
        && bz <= ray.max_b[2]
        && t_brick_enter <= ray.t_exit
    {
        if let Some(brick) = grid.get_brick_xyz(bx as i16, by as i16, bz as i16) {
            let t_brick_exit = t_max_bx.min(t_max_by).min(t_max_bz).min(ray.t_exit);
            traverse_brick_optical(
                brick,
                &ray,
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

        let step_x = t_max_bx <= t_max_by && t_max_bx <= t_max_bz;
        let step_y = !step_x && t_max_by <= t_max_bz;
        let step_z = !step_x && !step_y;
        t_brick_enter = if step_x {
            t_max_bx
        } else if step_y {
            t_max_by
        } else {
            t_max_bz
        };
        t_max_bx += if step_x { t_delta_bx } else { 0.0 };
        t_max_by += if step_y { t_delta_by } else { 0.0 };
        t_max_bz += if step_z { t_delta_bz } else { 0.0 };
        bx += if step_x { sx } else { 0 };
        by += if step_y { sy } else { 0 };
        bz += if step_z { sz } else { 0 };
        last_axis = if step_x {
            0
        } else if step_y {
            1
        } else {
            2
        };
    }

    let v = grid.voxel_size_m();
    (first_hit_vox.map(|t| t * v), occupied_vox_len * v)
}

/// Compute local hemispherical Sky-View Factor (`0.0..=1.0`) from `origin` using
/// deterministic Fibonacci-hemisphere upward rays (cosine-weighted hemisphere fraction).
///
/// Returns `1.0` in unobstructed sky / empty grids and `0.0` inside an enclosed box.
pub fn compute_svf(grid: &SparseBrickGrid, origin: [f32; 3], n_rays: usize) -> f32 {
    if grid.is_empty() || n_rays == 0 {
        return 1.0;
    }
    if !(origin[0] + origin[1] + origin[2]).is_finite() {
        return 1.0;
    }

    let (bmin, bmax) = grid.bbox_world_m();
    let dx = (bmax[0] - bmin[0])
        .max((origin[0] - bmin[0]).abs())
        .max((bmax[0] - origin[0]).abs());
    let dy = (bmax[1] - bmin[1])
        .max((origin[1] - bmin[1]).abs())
        .max((bmax[1] - origin[1]).abs());
    let dz = (bmax[2] - bmin[2])
        .max((origin[2] - bmin[2]).abs())
        .max((bmax[2] - origin[2]).abs());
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
    let bmin_vox = [(min_b[0] * 8) as f32, (min_b[1] * 8) as f32, (min_b[2] * 8) as f32];
    let bmax_vox = [
        ((max_b[0] + 1) * 8) as f32,
        ((max_b[1] + 1) * 8) as f32,
        ((max_b[2] + 1) * 8) as f32,
    ];
    let dense_lut = grid.dense_lut();

    let mut visible_weight = 0.0f64;
    let mut total_weight = 0.0f64;
    let inv_n = 1.0 / (n_rays as f64);

    // Golden-angle rotation recurrence avoids `cos`/`sin` per ray.
    let mut cos_phi = 1.0f64;
    let mut sin_phi = 0.0f64;

    for i in 0..n_rays {
        let cos_theta = ((i as f64) + 0.5) * inv_n;
        let sin_theta = sqrt_f64((1.0 - cos_theta * cos_theta).max(0.0));
        let rd = [
            (sin_theta * cos_phi) as f32,
            (sin_theta * sin_phi) as f32,
            cos_theta as f32,
        ];
        total_weight += cos_theta;

        let hit = match clip_ray_to_aabb(ro, rd, bmin_vox, bmax_vox, min_b, max_b, max_t_vox) {
            Some(ray) => raycast_any_hit_prepared(grid, dense_lut, &ray),
            None => false,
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

    let mut hits = 0u32;
    let mut sum_first_hit = 0.0f64;
    let mut sum_optical_depth = 0.0f64;
    let mut sum_transmission = 0.0f64;

    for i in 0..n_rays {
        let frac = if n_rays == 1 {
            0.0f32
        } else {
            (i as f32) / ((n_rays - 1) as f32) * 2.0 - 1.0
        };
        let angle = frac * half_angle;
        let (sa, ca) = sin_cos_f32(angle);
        let dir = [
            forward[0] * ca + up_fan[0] * sa,
            forward[1] * ca + up_fan[1] * sa,
            forward[2] * ca + up_fan[2] * sa,
        ];

        let (first_hit, occ_len_m) = trace_optical_depth(grid, cfg.origin_m, dir, cfg.max_dist_m);
        if let Some(hit_d) = first_hit {
            hits += 1;
            sum_first_hit += f64::from(hit_d);
            sum_optical_depth += f64::from(occ_len_m);
            sum_transmission += exp_f64(-f64::from(k_ext) * f64::from(occ_len_m));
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
