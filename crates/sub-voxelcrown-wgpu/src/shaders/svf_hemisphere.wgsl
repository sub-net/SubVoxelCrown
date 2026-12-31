// Portable baseline WGSL compute shader: workgroup-parallel hemispherical Sky-View Factor (SVF).
//
// Dispatches 1 workgroup (`@workgroup_size(64, 1, 1)`) per query origin (`wg_id.y * stride + wg_id.x`).
// All 64 lanes stride across `dispatch.param_a` (`n_rays`) deterministic Fibonacci-hemisphere upward
// rays (`i = lid.x; i < n_rays; i += 64u`) and combine cosine-weighted visibility via a 64-lane
// workgroup shared-memory binary tree reduction (512 B workgroup memory << 4 KiB).
// Validates under `naga::valid::Capabilities::empty()` + `ValidationFlags::all()`.

const EMPTY_BRICK_SLOT: u32 = 0xFFFFFFFFu;
const BIG_T: f32 = 1e30;
const NEG_BIG_T: f32 = -1e30;
const TAU: f32 = 6.28318530718;
// Fixed-point 32-bit wrapping golden turn `(3 - sqrt(5)) / 2 = 0.3819660112501051`:
// `GOLDEN_TURN_U32 = floor(g * 2^32)` plus f32 remainder `g - GOLDEN_TURN_U32 * 2^-32`.
// Reduces `i * g mod 1` before multiplying by `TAU`, holding angular error < 1e-6 rad
// across all `i` up to >10^6 rays in pure baseline WGSL.
const GOLDEN_TURN_U32: u32 = 0x61C88646u;
const INV_TWO_POW_32: f32 = 2.3283064365386963e-10;
const GOLDEN_TURN_REM: f32 = 1.1706013936e-10;

struct GridParams {
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    voxel_size_m: f32,
    inv_voxel_size: f32,
    min_brick_x: i32,
    min_brick_y: i32,
    min_brick_z: i32,
    lut_dim_x: u32,
    lut_dim_y: u32,
    lut_dim_z: u32,
    brick_count: u32,
};

struct DispatchParams {
    count: u32,
    param_a: u32,
    dispatch_row_stride: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(1) var<uniform> dispatch: DispatchParams;
@group(0) @binding(2) var<storage, read> bricks: array<u32>;
@group(0) @binding(3) var<storage, read> dense_lut: array<u32>;
@group(0) @binding(4) var<storage, read> occ_words: array<u32>;
@group(0) @binding(5) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> out_svf: array<f32>;

var<workgroup> shared_vis: array<f32, 64>;
var<workgroup> shared_tot: array<f32, 64>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;
}

fn slab_axis(ro: f32, d: f32, bmin: f32, bmax: f32) -> vec3<f32> {
    if (abs(d) > 1e-9) {
        let id = 1.0 / d;
        let t0 = (bmin - ro) * id;
        let t1 = (bmax - ro) * id;
        return vec3<f32>(min(t0, t1), max(t0, t1), id);
    } else if (ro >= bmin && ro < bmax) {
        return vec3<f32>(NEG_BIG_T, BIG_T, BIG_T);
    } else {
        return vec3<f32>(BIG_T, NEG_BIG_T, BIG_T);
    }
}

fn axis_step(d: f32) -> i32 {
    if (abs(d) <= 1e-9) {
        return 0;
    } else if (d > 0.0) {
        return 1;
    } else {
        return -1;
    }
}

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
    if (is_enter_axis && t_enter > 0.0) {
        if (step > 0) {
            return min_v;
        } else {
            return max_v;
        }
    }
    let coord = ro + rd * t_enter;
    var v = i32(floor(coord));
    if (step < 0 && coord == f32(v)) {
        v = v - 1;
    }
    return clamp(v, min_v, max_v);
}

fn local_entry(ro: f32, rd: f32, t: f32, brick_coord: i32, step: i32) -> i32 {
    let coord = ro + rd * t - f32(brick_coord * 8);
    var l = i32(floor(coord));
    if (step < 0 && coord == f32(l)) {
        l = l - 1;
    }
    return clamp(l, 0, 7);
}

fn ray_any_hit_upward(
    ro: vec3<f32>,
    rd: vec3<f32>,
    inv_d: vec3<f32>,
    t_enter: f32,
    t_exit: f32,
    enter_axis: i32,
    min_b: vec3<i32>,
    max_b: vec3<i32>,
) -> bool {
    let sx = axis_step(rd.x);
    let sy = axis_step(rd.y);
    let sz: i32 = 1;

    var bx = initial_voxel(ro.x, rd.x, t_enter, enter_axis == 0, sx, min_b.x, max_b.x) >> 3u;
    var by = initial_voxel(ro.y, rd.y, t_enter, enter_axis == 1, sy, min_b.y, max_b.y) >> 3u;
    var bz = initial_voxel(ro.z, rd.z, t_enter, enter_axis == 2, sz, min_b.z, max_b.z) >> 3u;

    let t_delta_vx = select(BIG_T, abs(inv_d.x), sx != 0);
    let t_delta_vy = select(BIG_T, abs(inv_d.y), sy != 0);
    let t_delta_vz = inv_d.z;
    let t_delta_bx = 8.0 * t_delta_vx;
    let t_delta_by = 8.0 * t_delta_vy;
    let t_delta_bz = 8.0 * t_delta_vz;

    let ox_step = select(0, 1, sx > 0);
    let oy_step = select(0, 1, sy > 0);

    var t_max_bx = select(BIG_T, (f32((bx + ox_step) * 8) - ro.x) * inv_d.x, sx != 0);
    var t_max_by = select(BIG_T, (f32((by + oy_step) * 8) - ro.y) * inv_d.y, sy != 0);
    var t_max_bz = (f32((bz + 1) * 8) - ro.z) * inv_d.z;

    var t_brick_enter = t_enter;
    var last_axis = enter_axis;

    let nx_dim = grid.lut_dim_x;
    let ny_dim = grid.lut_dim_y;
    let nz_dim = grid.lut_dim_z;
    let max_coarse_steps = nx_dim + ny_dim + nz_dim + 4u;

    for (var coarse_step: u32 = 0u; coarse_step < max_coarse_steps; coarse_step = coarse_step + 1u) {
        if (bx < min_b.x || bx > max_b.x || by < min_b.y || by > max_b.y || bz < min_b.z || bz > max_b.z) {
            break;
        }
        if (t_brick_enter > t_exit) {
            break;
        }

        let rx = u32(bx - min_b.x);
        let ry = u32(by - min_b.y);
        let rz = u32(bz - min_b.z);
        let lut_idx = (rz * ny_dim + ry) * nx_dim + rx;
        let occ_bit = (occ_words[lut_idx >> 5u] >> (lut_idx & 31u)) & 1u;

        if (occ_bit != 0u) {
            let slot = dense_lut[lut_idx];
            if (slot != EMPTY_BRICK_SLOT) {
            var lx: i32;
            if (last_axis == 0 && t_brick_enter > 0.0) {
                lx = select(7, 0, sx > 0);
            } else {
                lx = local_entry(ro.x, rd.x, t_brick_enter, bx, sx);
            }
            var ly: i32;
            if (last_axis == 1 && t_brick_enter > 0.0) {
                ly = select(7, 0, sy > 0);
            } else {
                ly = local_entry(ro.y, rd.y, t_brick_enter, by, sy);
            }
            var lz: i32;
            if (last_axis == 2 && t_brick_enter > 0.0) {
                lz = 0;
            } else {
                lz = local_entry(ro.z, rd.z, t_brick_enter, bz, 1);
            }

            var t_max_vx = select(BIG_T, (f32(bx * 8 + lx + ox_step) - ro.x) * inv_d.x, sx != 0);
            var t_max_vy = select(BIG_T, (f32(by * 8 + ly + oy_step) - ro.y) * inv_d.y, sy != 0);
            var t_max_vz = (f32(bz * 8 + lz + 1) - ro.z) * inv_d.z;
            let brick_base = slot * 16u;
            var slice_word_base = brick_base + u32(lz & 7) * 2u;
            var w_lo = bricks[slice_word_base];
            var w_hi = bricks[slice_word_base + 1u];

            for (var fine_step: u32 = 0u; fine_step < 32u; fine_step = fine_step + 1u) {
                if ((w_lo | w_hi) != 0u) {
                    let bit = u32((ly & 7) * 8 + (lx & 7));
                    let word = select(w_lo, w_hi, bit >= 32u);
                    if (((word >> (bit & 31u)) & 1u) != 0u) {
                        return true;
                    }
                } else {
                    if (t_max_vz > t_exit) {
                        break;
                    }
                    if (sx != 0) {
                        var gx: u32 = 0u;
                        while (t_max_vx <= t_max_vz && (lx & ~7) == 0 && gx < 8u) {
                            t_max_vx = t_max_vx + t_delta_vx;
                            lx = lx + sx;
                            gx = gx + 1u;
                        }
                        if ((lx & ~7) != 0) {
                            break;
                        }
                    }
                    if (sy != 0) {
                        var gy: u32 = 0u;
                        while (t_max_vy <= t_max_vz && (ly & ~7) == 0 && gy < 8u) {
                            t_max_vy = t_max_vy + t_delta_vy;
                            ly = ly + sy;
                            gy = gy + 1u;
                        }
                        if ((ly & ~7) != 0) {
                            break;
                        }
                    }
                    t_max_vz = t_max_vz + t_delta_vz;
                    lz = lz + 1;
                    if (lz > 7) {
                        break;
                    }
                    slice_word_base = brick_base + u32(lz & 7) * 2u;
                    w_lo = bricks[slice_word_base];
                    w_hi = bricks[slice_word_base + 1u];
                    continue;
                }

                if (t_max_vx <= t_max_vy && t_max_vx <= t_max_vz) {
                    t_max_vx = t_max_vx + t_delta_vx;
                    lx = lx + sx;
                    if ((lx & ~7) != 0) {
                        break;
                    }
                } else if (t_max_vy <= t_max_vz) {
                    t_max_vy = t_max_vy + t_delta_vy;
                    ly = ly + sy;
                    if ((ly & ~7) != 0) {
                        break;
                    }
                } else {
                    t_max_vz = t_max_vz + t_delta_vz;
                    lz = lz + 1;
                    if (lz > 7) {
                        break;
                    }
                    slice_word_base = brick_base + u32(lz & 7) * 2u;
                    w_lo = bricks[slice_word_base];
                    w_hi = bricks[slice_word_base + 1u];
                }
            }
            }
        }

        if (t_max_bx <= t_max_by && t_max_bx <= t_max_bz) {
            t_brick_enter = t_max_bx;
            t_max_bx = t_max_bx + t_delta_bx;
            bx = bx + sx;
            last_axis = 0;
        } else if (t_max_by <= t_max_bz) {
            t_brick_enter = t_max_by;
            t_max_by = t_max_by + t_delta_by;
            by = by + sy;
            last_axis = 1;
        } else {
            t_brick_enter = t_max_bz;
            t_max_bz = t_max_bz + t_delta_bz;
            bz = bz + 1;
            last_axis = 2;
        }
    }

    return false;
}

@compute @workgroup_size(64, 1, 1)
fn svf_hemisphere(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Workgroup-uniform origin index: 1 workgroup (64 lanes) per query origin.
    let idx = wg_id.y * dispatch.dispatch_row_stride + wg_id.x;
    if (idx >= dispatch.count) {
        return;
    }

    let lane = lid.x;
    let n_rays = dispatch.param_a;
    if (n_rays == 0u) {
        if (lane == 0u) {
            out_svf[idx] = 0.0;
        }
        return;
    }

    // All loads from `queries` (storage buffer) are statically non-uniform in WGSL,
    // so never early-return on origin/ro validation before `workgroupBarrier()`.
    let origin = queries[idx].xyz;
    let origin_finite = is_finite_f32(origin.x) && is_finite_f32(origin.y) && is_finite_f32(origin.z);
    let grid_empty = grid.brick_count == 0u || grid.lut_dim_x == 0u || grid.lut_dim_y == 0u || grid.lut_dim_z == 0u;

    let min_b = vec3<i32>(grid.min_brick_x, grid.min_brick_y, grid.min_brick_z);
    let max_b = vec3<i32>(
        grid.min_brick_x + i32(grid.lut_dim_x) - 1,
        grid.min_brick_y + i32(grid.lut_dim_y) - 1,
        grid.min_brick_z + i32(grid.lut_dim_z) - 1,
    );

    let brick_edge = grid.voxel_size_m * 8.0;
    let grid_origin = vec3<f32>(grid.origin_x, grid.origin_y, grid.origin_z);
    let bmin_w = grid_origin + vec3<f32>(min_b) * brick_edge;
    let bmax_w = grid_origin + vec3<f32>(max_b + vec3<i32>(1, 1, 1)) * brick_edge;

    let d_span = max(max(bmax_w - bmin_w, abs(origin - bmin_w)), abs(bmax_w - origin));
    let max_dist_m = min(length(d_span) + grid.voxel_size_m * 4.0 + 1.0, BIG_T);

    let ro = (origin - grid_origin) * grid.inv_voxel_size;
    let max_t_vox = min(max_dist_m * grid.inv_voxel_size, BIG_T);
    let ro_valid = is_finite_f32(ro.x) && is_finite_f32(ro.y) && is_finite_f32(ro.z) && is_finite_f32(max_t_vox);

    var lane_vis: f32 = 0.0;
    var lane_tot: f32 = 0.0;

    if (origin_finite && !grid_empty && ro_valid) {
        let bmin_v = vec3<f32>(min_b * 8);
        let bmax_v = vec3<f32>((max_b + vec3<i32>(1, 1, 1)) * 8);
        let inv_n = 1.0 / f32(n_rays);

        for (var i: u32 = lane; i < n_rays; i = i + 64u) {
            let fi = f32(i);
            let cos_theta = (fi + 0.5) * inv_n;
            let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
            let turn_hi = f32(i * GOLDEN_TURN_U32) * INV_TWO_POW_32;
            let frac = fract(turn_hi + fi * GOLDEN_TURN_REM);
            let phi = frac * TAU;
            let rd = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);

            lane_tot = lane_tot + cos_theta;

            let sx_slab = slab_axis(ro.x, rd.x, bmin_v.x, bmax_v.x);
            let sy_slab = slab_axis(ro.y, rd.y, bmin_v.y, bmax_v.y);
            let inv_z = 1.0 / rd.z;
            let tz_near = (bmin_v.z - ro.z) * inv_z;
            let tz_far = (bmax_v.z - ro.z) * inv_z;

            let t_enter = max(max(0.0, sx_slab.x), max(sy_slab.x, tz_near));
            let t_exit = min(min(max_t_vox, sx_slab.y), min(sy_slab.y, tz_far));

            var hit = false;
            if (is_finite_f32(t_enter) && is_finite_f32(t_exit) && t_enter <= t_exit) {
                var enter_axis: i32 = -1;
                if (t_enter > 0.0) {
                    if (sx_slab.x >= sy_slab.x && sx_slab.x >= tz_near) {
                        enter_axis = 0;
                    } else if (sy_slab.x >= tz_near) {
                        enter_axis = 1;
                    } else {
                        enter_axis = 2;
                    }
                }
                let inv_d = vec3<f32>(sx_slab.z, sy_slab.z, inv_z);
                hit = ray_any_hit_upward(ro, rd, inv_d, t_enter, t_exit, enter_axis, min_b, max_b);
            }

            if (!hit) {
                lane_vis = lane_vis + cos_theta;
            }
        }
    }

    shared_vis[lane] = lane_vis;
    shared_tot[lane] = lane_tot;
    workgroupBarrier();

    // Standard 64-lane binary tree reduction (`stride = 32, 16, 8, 4, 2, 1`).
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (lane < stride) {
            shared_vis[lane] = shared_vis[lane] + shared_vis[lane + stride];
            shared_tot[lane] = shared_tot[lane] + shared_tot[lane + stride];
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        if (!origin_finite) {
            out_svf[idx] = 0.0;
        } else if (grid_empty || !ro_valid) {
            out_svf[idx] = 1.0;
        } else {
            let total_weight = shared_tot[0];
            if (total_weight <= 0.0) {
                out_svf[idx] = 1.0;
            } else {
                out_svf[idx] = clamp(shared_vis[0] / total_weight, 0.0, 1.0);
            }
        }
    }
}
