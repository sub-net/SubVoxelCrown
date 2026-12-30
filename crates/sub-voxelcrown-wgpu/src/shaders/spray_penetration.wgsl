// Portable baseline WGSL compute shader: side-row sprayer nozzle fan penetration raycaster.
//
// Casts `spray.n_rays` vertical fan rays across `[-half_angle_rad, +half_angle_rad]` from
// the nozzle origin through the sparse 8x8x8 bitmask brick grid (with 1-bit per-brick
// `occ_words` fast-skip), recording per-ray `(hit, first_hit_m, optical_depth_m)` for
// Beer-Lambert canopy interception statistics matching `sub_voxelcrown_core::compute_spray_penetration`.
//
// Validates under `naga::valid::Capabilities::empty()` (no subgroups, no 64-bit integer
// extensions, 4 storage buffers, bounded loops).

const EMPTY_BRICK_SLOT: u32 = 0xFFFFFFFFu;
const BIG_T: f32 = 1e30;
const NEG_BIG_T: f32 = -1e30;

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

struct SprayParams {
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    max_dist_m: f32,
    forward_x: f32,
    forward_y: f32,
    forward_z: f32,
    half_angle_rad: f32,
    up_x: f32,
    up_y: f32,
    up_z: f32,
    extinction_coeff: f32,
    n_rays: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
};

struct GpuSprayRayResult {
    hit: u32,
    first_hit_m: f32,
    optical_depth_m: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(1) var<uniform> spray: SprayParams;
@group(0) @binding(2) var<storage, read> bricks: array<u32>;
@group(0) @binding(3) var<storage, read> dense_lut: array<u32>;
@group(0) @binding(4) var<storage, read> occ_words: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_rays: array<GpuSprayRayResult>;

fn write_miss(idx: u32) {
    out_rays[idx] = GpuSprayRayResult(0u, 0.0, 0.0, 0u);
}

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

@compute @workgroup_size(64)
fn spray_penetration(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * spray.dispatch_row_stride + gid.x;
    if (idx >= spray.n_rays) {
        return;
    }

    if (grid.brick_count == 0u || grid.lut_dim_x == 0u || grid.lut_dim_y == 0u || grid.lut_dim_z == 0u) {
        write_miss(idx);
        return;
    }
    if (!is_finite_f32(spray.origin_x) || !is_finite_f32(spray.origin_y) || !is_finite_f32(spray.origin_z)
        || !is_finite_f32(spray.forward_x) || !is_finite_f32(spray.forward_y) || !is_finite_f32(spray.forward_z)
        || !is_finite_f32(spray.up_x) || !is_finite_f32(spray.up_y) || !is_finite_f32(spray.up_z)
        || !is_finite_f32(spray.half_angle_rad)
        || !is_finite_f32(spray.max_dist_m)
        || !(spray.max_dist_m > 0.0)) {
        write_miss(idx);
        return;
    }

    var angle: f32 = 0.0;
    if (spray.n_rays > 1u) {
        angle = -spray.half_angle_rad
            + (2.0 * spray.half_angle_rad) * (f32(idx) / f32(spray.n_rays - 1u));
    }
    let ca = cos(angle);
    let sa = sin(angle);
    let rdx = spray.forward_x * ca + spray.up_x * sa;
    let rdy = spray.forward_y * ca + spray.up_y * sa;
    let rdz = spray.forward_z * ca + spray.up_z * sa;
    let rlen2 = rdx * rdx + rdy * rdy + rdz * rdz;
    if (!is_finite_f32(rlen2) || !(rlen2 > 1e-24)) {
        write_miss(idx);
        return;
    }

    let rox = (spray.origin_x - grid.origin_x) * grid.inv_voxel_size;
    let roy = (spray.origin_y - grid.origin_y) * grid.inv_voxel_size;
    let roz = (spray.origin_z - grid.origin_z) * grid.inv_voxel_size;
    let max_t_vox = min(spray.max_dist_m * grid.inv_voxel_size, BIG_T);
    if (!is_finite_f32(rox) || !is_finite_f32(roy) || !is_finite_f32(roz) || !is_finite_f32(max_t_vox)) {
        write_miss(idx);
        return;
    }

    let min_bx = grid.min_brick_x;
    let min_by = grid.min_brick_y;
    let min_bz = grid.min_brick_z;
    let max_bx = min_bx + i32(grid.lut_dim_x) - 1;
    let max_by = min_by + i32(grid.lut_dim_y) - 1;
    let max_bz = min_bz + i32(grid.lut_dim_z) - 1;

    let sx_slab = slab_axis(rox, rdx, f32(min_bx * 8), f32((max_bx + 1) * 8));
    let sy_slab = slab_axis(roy, rdy, f32(min_by * 8), f32((max_by + 1) * 8));
    let sz_slab = slab_axis(roz, rdz, f32(min_bz * 8), f32((max_bz + 1) * 8));

    let t_enter = max(max(0.0, sx_slab.x), max(sy_slab.x, sz_slab.x));
    let t_exit = min(min(max_t_vox, sx_slab.y), min(sy_slab.y, sz_slab.y));
    if (!is_finite_f32(t_enter) || !is_finite_f32(t_exit) || !(t_enter <= t_exit)) {
        write_miss(idx);
        return;
    }

    var enter_axis: i32 = -1;
    if (t_enter > 0.0) {
        if (sx_slab.x >= sy_slab.x && sx_slab.x >= sz_slab.x) {
            enter_axis = 0;
        } else if (sy_slab.x >= sz_slab.x) {
            enter_axis = 1;
        } else {
            enter_axis = 2;
        }
    }

    let inv_dx = sx_slab.z;
    let inv_dy = sy_slab.z;
    let inv_dz = sz_slab.z;

    let sx = axis_step(rdx);
    let sy = axis_step(rdy);
    let sz = axis_step(rdz);

    let bx0 = initial_voxel(rox, rdx, t_enter, enter_axis == 0, sx, min_bx, max_bx) >> 3u;
    let by0 = initial_voxel(roy, rdy, t_enter, enter_axis == 1, sy, min_by, max_by) >> 3u;
    let bz0 = initial_voxel(roz, rdz, t_enter, enter_axis == 2, sz, min_bz, max_bz) >> 3u;

    let t_delta_vx = select(BIG_T, abs(inv_dx), sx != 0);
    let t_delta_vy = select(BIG_T, abs(inv_dy), sy != 0);
    let t_delta_vz = select(BIG_T, abs(inv_dz), sz != 0);
    let t_delta_bx = 8.0 * t_delta_vx;
    let t_delta_by = 8.0 * t_delta_vy;
    let t_delta_bz = 8.0 * t_delta_vz;

    let ox_step = select(0, 1, sx > 0);
    let oy_step = select(0, 1, sy > 0);
    let oz_step = select(0, 1, sz > 0);

    var t_max_bx = select(BIG_T, (f32((bx0 + ox_step) * 8) - rox) * inv_dx, sx != 0);
    var t_max_by = select(BIG_T, (f32((by0 + oy_step) * 8) - roy) * inv_dy, sy != 0);
    var t_max_bz = select(BIG_T, (f32((bz0 + oz_step) * 8) - roz) * inv_dz, sz != 0);

    var bx = bx0;
    var by = by0;
    var bz = bz0;
    var t_brick_enter = t_enter;
    var last_axis = enter_axis;

    var has_hit: u32 = 0u;
    var first_hit_vox: f32 = 0.0;
    var occupied_vox_len: f32 = 0.0;

    let nx_dim = grid.lut_dim_x;
    let ny_dim = grid.lut_dim_y;
    let nz_dim = grid.lut_dim_z;
    let max_coarse_steps = nx_dim + ny_dim + nz_dim + 4u;

    for (var coarse_step: u32 = 0u; coarse_step < max_coarse_steps; coarse_step = coarse_step + 1u) {
        if (bx < min_bx || bx > max_bx || by < min_by || by > max_by || bz < min_bz || bz > max_bz) {
            break;
        }
        if (t_brick_enter > t_exit) {
            break;
        }

        let rx = u32(bx - min_bx);
        let ry = u32(by - min_by);
        let rz = u32(bz - min_bz);
        let lut_idx = (rz * ny_dim + ry) * nx_dim + rx;
        let occ_bit = (occ_words[lut_idx >> 5u] >> (lut_idx & 31u)) & 1u;

        if (occ_bit != 0u) {
            let slot = dense_lut[lut_idx];
            if (slot != EMPTY_BRICK_SLOT) {
                let t_brick_exit = min(min(t_max_bx, t_max_by), min(t_max_bz, t_exit));

                var lx: i32;
                if (last_axis == 0 && t_brick_enter > 0.0) {
                    lx = select(7, 0, sx > 0);
                } else {
                    lx = local_entry(rox, rdx, t_brick_enter, bx, sx);
                }
                var ly: i32;
                if (last_axis == 1 && t_brick_enter > 0.0) {
                    ly = select(7, 0, sy > 0);
                } else {
                    ly = local_entry(roy, rdy, t_brick_enter, by, sy);
                }
                var lz: i32;
                if (last_axis == 2 && t_brick_enter > 0.0) {
                    lz = select(7, 0, sz > 0);
                } else {
                    lz = local_entry(roz, rdz, t_brick_enter, bz, sz);
                }

                var t_max_vx = select(BIG_T, (f32(bx * 8 + lx + ox_step) - rox) * inv_dx, sx != 0);
                var t_max_vy = select(BIG_T, (f32(by * 8 + ly + oy_step) - roy) * inv_dy, sy != 0);
                var t_max_vz = select(BIG_T, (f32(bz * 8 + lz + oz_step) - roz) * inv_dz, sz != 0);

                var t_cur = t_brick_enter;
                let brick_base = slot * 16u;
                var slice_word_base = brick_base + u32(lz & 7) * 2u;
                var w_lo = bricks[slice_word_base];
                var w_hi = bricks[slice_word_base + 1u];

                for (var fine_step: u32 = 0u; fine_step < 32u; fine_step = fine_step + 1u) {
                    if (t_cur >= t_exit) {
                        break;
                    }

                    if ((w_lo | w_hi) == 0u) {
                        if (t_max_vz > t_brick_exit || sz == 0) {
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
                        t_cur = t_max_vz;
                        t_max_vz = t_max_vz + t_delta_vz;
                        lz = lz + sz;
                        if ((lz & ~7) != 0) {
                            break;
                        }
                        slice_word_base = brick_base + u32(lz & 7) * 2u;
                        w_lo = bricks[slice_word_base];
                        w_hi = bricks[slice_word_base + 1u];
                        continue;
                    }

                    let t_next = min(min(t_max_vx, t_max_vy), min(t_max_vz, t_exit));
                    let bit = u32((ly & 7) * 8 + (lx & 7));
                    let word = select(w_lo, w_hi, bit >= 32u);
                    if (((word >> (bit & 31u)) & 1u) != 0u) {
                        if (has_hit == 0u) {
                            has_hit = 1u;
                            first_hit_vox = max(t_cur, 0.0);
                        }
                        occupied_vox_len = occupied_vox_len + max(t_next - t_cur, 0.0);
                    }

                    if (t_max_vx <= t_max_vy && t_max_vx <= t_max_vz) {
                        t_cur = t_max_vx;
                        t_max_vx = t_max_vx + t_delta_vx;
                        lx = lx + sx;
                        if ((lx & ~7) != 0) {
                            break;
                        }
                    } else if (t_max_vy <= t_max_vz) {
                        t_cur = t_max_vy;
                        t_max_vy = t_max_vy + t_delta_vy;
                        ly = ly + sy;
                        if ((ly & ~7) != 0) {
                            break;
                        }
                    } else {
                        t_cur = t_max_vz;
                        t_max_vz = t_max_vz + t_delta_vz;
                        lz = lz + sz;
                        if ((lz & ~7) != 0) {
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
            bz = bz + sz;
            last_axis = 2;
        }
    }

    if (has_hit != 0u) {
        out_rays[idx] = GpuSprayRayResult(
            1u,
            first_hit_vox * grid.voxel_size_m,
            occupied_vox_len * grid.voxel_size_m,
            0u,
        );
    } else {
        write_miss(idx);
    }
}
