// Portable baseline WGSL compute shader: GPU point-cloud dense brick voxelizer.
//
// Scatters `array<vec4<f32>>` XYZ metric points into a dense 3D grid of `Brick64`
// (`16 u32` words per brick) via `atomicOr`, matching exact CPU `Brick64` bit layout:
//   local (lx, ly, lz) -> bit = ly * 8u + lx, word = lz * 2u + (bit >> 5u), mask = 1u << (bit & 31u).
// Uses direct division by `voxel_size_m` followed by an exact 96-bit integer sign check
// of `(p - origin) - q * voxel_size_m`, immune to GPU fast-math reassociation so decimal
// boundaries (e.g. `x = 0.5, voxel_size_m = 0.1`) match CPU `f64` floor semantics bit-exact.
// Validates under `naga::valid::Capabilities::empty()`.

struct VoxelizeParams {
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    voxel_size_m: f32,
    lut_dim_x: u32,
    lut_dim_y: u32,
    lut_dim_z: u32,
    point_count: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: VoxelizeParams;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bricks: array<atomic<u32>>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;
}

struct DecodedF32 {
    sign: u32,
    exp: i32,
    mant: u32,
};

fn decode_f32(x: f32) -> DecodedF32 {
    let b = bitcast<u32>(x);
    let sign = (b >> 31u) & 1u;
    let exp_bits = (b >> 23u) & 0xFFu;
    let frac = b & 0x7FFFFFu;
    if (exp_bits == 0u) {
        if (frac == 0u) {
            return DecodedF32(0u, 0, 0u);
        }
        return DecodedF32(sign, -149, frac);
    }
    return DecodedF32(sign, i32(exp_bits) - 150, frac | 0x800000u);
}

fn mul_u32_to_u64(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let lo = (p0 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
    return vec2<u32>(hi, lo);
}

fn u96_add(a: vec3<u32>, b: vec3<u32>) -> vec3<u32> {
    let w0 = a.z + b.z;
    let c0 = select(0u, 1u, w0 < a.z);
    let t1 = a.y + b.y;
    let c1a = select(0u, 1u, t1 < a.y);
    let w1 = t1 + c0;
    let c1b = select(0u, 1u, w1 < t1);
    let w2 = a.x + b.x + c1a + c1b;
    return vec3<u32>(w2, w1, w0);
}

fn u96_neg(a: vec3<u32>) -> vec3<u32> {
    return u96_add(vec3<u32>(~a.x, ~a.y, ~a.z), vec3<u32>(0u, 0u, 1u));
}

fn shl96(hi: u32, lo: u32, s: u32) -> vec3<u32> {
    if (s >= 96u) {
        return vec3<u32>(0u, 0u, 0u);
    }
    if (s >= 64u) {
        let k = s - 64u;
        return vec3<u32>(lo << k, 0u, 0u);
    }
    if (s >= 32u) {
        let k = s - 32u;
        let w1 = lo << k;
        var w2 = hi << k;
        if (k > 0u) {
            w2 = w2 | (lo >> (32u - k));
        }
        return vec3<u32>(w2, w1, 0u);
    }
    if (s == 0u) {
        return vec3<u32>(0u, hi, lo);
    }
    let w0 = lo << s;
    let w1 = (hi << s) | (lo >> (32u - s));
    let w2 = hi >> (32u - s);
    return vec3<u32>(w2, w1, w0);
}

fn top_exp_64(m_hi: u32, m_lo: u32, exp: i32) -> i32 {
    if (m_hi != 0u) {
        return exp + 32 + i32(31u - countLeadingZeros(m_hi));
    }
    if (m_lo != 0u) {
        return exp + i32(31u - countLeadingZeros(m_lo));
    }
    return -10000;
}

struct Acc96 {
    sum: vec3<u32>,
    tiny: i32,
};

fn add_term_96(acc: Acc96, sign: u32, m_hi: u32, m_lo: u32, exp: i32, e_base: i32) -> Acc96 {
    if (m_hi == 0u && m_lo == 0u) {
        return acc;
    }
    let shift = exp - e_base;
    let term_sign = select(1, -1, sign != 0u);
    if (shift < 0) {
        let rs = u32(-shift);
        if (rs >= 64u) {
            return Acc96(acc.sum, term_sign);
        }
        var q_hi: u32 = 0u;
        var q_lo: u32 = 0u;
        var dropped: bool = false;
        if (rs >= 32u) {
            let k = rs - 32u;
            q_lo = m_hi >> k;
            if (m_lo != 0u) {
                dropped = true;
            } else if (k > 0u && (m_hi & ((1u << k) - 1u)) != 0u) {
                dropped = true;
            }
        } else {
            q_lo = (m_lo >> rs) | (m_hi << (32u - rs));
            q_hi = m_hi >> rs;
            if ((m_lo & ((1u << rs) - 1u)) != 0u) {
                dropped = true;
            }
        }
        var v = vec3<u32>(0u, q_hi, q_lo);
        if (sign != 0u) {
            v = u96_neg(v);
        }
        let next_tiny = select(acc.tiny, term_sign, dropped);
        return Acc96(u96_add(acc.sum, v), next_tiny);
    }
    var v = shl96(m_hi, m_lo, u32(shift));
    if (sign != 0u) {
        v = u96_neg(v);
    }
    return Acc96(u96_add(acc.sum, v), acc.tiny);
}

// Exact mathematical sign (-1, 0, +1) of `(p - origin) - q * voxel_size`.
fn exact_sign_residual(p: f32, origin: f32, q: i32, voxel_size: f32) -> i32 {
    let dp = decode_f32(p);
    let do_ = decode_f32(origin);
    let dv = decode_f32(voxel_size);

    let so_neg = select(0u, 1u - do_.sign, do_.mant != 0u);

    var sqv: u32 = 0u;
    var eqv: i32 = -10000;
    var mqv_hi: u32 = 0u;
    var mqv_lo: u32 = 0u;
    if (q != 0 && dv.mant != 0u) {
        let q_abs = u32(abs(q));
        let q_neg = select(0u, 1u, q > 0);
        sqv = q_neg ^ dv.sign;
        let prod = mul_u32_to_u64(q_abs, dv.mant);
        mqv_hi = prod.x;
        mqv_lo = prod.y;
        eqv = dv.exp;
    }

    let e_top = max(
        max(top_exp_64(0u, dp.mant, dp.exp), top_exp_64(0u, do_.mant, do_.exp)),
        top_exp_64(mqv_hi, mqv_lo, eqv),
    );
    if (e_top <= -10000) {
        return 0;
    }

    let e_base = e_top - 90;
    var acc = Acc96(vec3<u32>(0u, 0u, 0u), 0);
    acc = add_term_96(acc, dp.sign, 0u, dp.mant, dp.exp, e_base);
    acc = add_term_96(acc, so_neg, 0u, do_.mant, do_.exp, e_base);
    acc = add_term_96(acc, sqv, mqv_hi, mqv_lo, eqv, e_base);

    if (acc.sum.x == 0u && acc.sum.y == 0u && acc.sum.z == 0u) {
        return acc.tiny;
    }
    if ((acc.sum.x & 0x80000000u) != 0u) {
        return -1;
    }
    return 1;
}

fn voxel_coord_in_bounds(p: f32, origin: f32, voxel_size: f32, max_voxels: u32) -> i32 {
    if (!is_finite_f32(p)) {
        return -1;
    }
    let d = p - origin;
    if (!is_finite_f32(d)) {
        return -1;
    }
    let q_raw = d / voxel_size;
    let qf = floor(q_raw);
    let max_f = f32(max_voxels);
    if (!is_finite_f32(qf) || qf < -1.0 || qf > max_f + 1.0) {
        return -1;
    }
    var qi = i32(qf);
    let frac = q_raw - qf;
    let tol = 1e-5 * (1.0 + max(abs(p), abs(origin)) / voxel_size);
    if (frac < tol || frac > 1.0 - tol) {
        if (exact_sign_residual(p, origin, qi, voxel_size) < 0) {
            qi = qi - 1;
        } else if (exact_sign_residual(p, origin, qi + 1, voxel_size) >= 0) {
            qi = qi + 1;
        }
    }
    if (qi < 0 || u32(qi) >= max_voxels) {
        return -1;
    }
    return qi;
}

@compute @workgroup_size(256)
fn voxelize_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * params.dispatch_row_stride + gid.x;
    if (idx >= params.point_count) {
        return;
    }
    if (!is_finite_f32(params.voxel_size_m) || !(params.voxel_size_m > 0.0)) {
        return;
    }

    let p = points[idx];
    let vx = voxel_coord_in_bounds(p.x, params.origin_x, params.voxel_size_m, params.lut_dim_x * 8u);
    let vy = voxel_coord_in_bounds(p.y, params.origin_y, params.voxel_size_m, params.lut_dim_y * 8u);
    let vz = voxel_coord_in_bounds(p.z, params.origin_z, params.voxel_size_m, params.lut_dim_z * 8u);
    if (vx < 0 || vy < 0 || vz < 0) {
        return;
    }

    let ubx = u32(vx) >> 3u;
    let uby = u32(vy) >> 3u;
    let ubz = u32(vz) >> 3u;
    if (ubx >= params.lut_dim_x || uby >= params.lut_dim_y || ubz >= params.lut_dim_z) {
        return;
    }

    let lx = u32(vx & 7);
    let ly = u32(vy & 7);
    let lz = u32(vz & 7);

    let brick_idx = (ubz * params.lut_dim_y + uby) * params.lut_dim_x + ubx;
    let bit = ly * 8u + lx;
    let word_idx = brick_idx * 16u + lz * 2u + (bit >> 5u);
    let mask = 1u << (bit & 31u);

    atomicOr(&bricks[word_idx], mask);
}
