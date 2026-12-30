//! Fast GICP rigid registration and cylindrical trunk caliper estimation (`arxiv:2507.01912`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` implementation using
//! right-handed metric Z-up coordinates (`+X` East, `+Y` North, `+Z` Up, units in metres).

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use crate::error::Error;
use crate::math::{atan2_f64, cbrt_f32, floor_f64, sin_cos_f64, sqrt_f32, sqrt_f64};
use crate::simd::{dist_sq_soa, min_dist_sq_soa};

#[inline(always)]
fn acos_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.acos()
    }
    #[cfg(not(feature = "std"))]
    {
        libm::acos(x)
    }
}

#[inline(always)]
fn cos_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.cos()
    }
    #[cfg(not(feature = "std"))]
    {
        libm::cos(x)
    }
}

/// Default lower offset above ground plane for stem band isolation (metres).
pub const DEFAULT_TRUNK_Z_MIN_OFFSET_M: f32 = 0.15;
/// Default upper offset above ground plane for stem band isolation (metres).
pub const DEFAULT_TRUNK_Z_MAX_OFFSET_M: f32 = 0.90;

/// Configuration for Fast Generalized ICP (`align_gicp`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GicpConfig {
    /// Maximum number of Gauss-Newton / Levenberg-Marquardt iterations.
    pub max_iterations: usize,
    /// Maximum Euclidean nearest-neighbor correspondence distance in metres.
    pub max_correspondence_dist_m: f32,
    /// Surface-normal covariance regularization eigenvalue (`(epsilon, 1.0, 1.0)`).
    pub epsilon: f32,
    /// Convergence threshold on `se(3)` twist norm (radians / metres).
    pub convergence_tol: f32,
    /// Number of nearest neighbors used to estimate local per-point surface covariance.
    pub k_neighbors: usize,
}

impl Default for GicpConfig {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            max_correspondence_dist_m: 0.50,
            epsilon: 1e-3,
            convergence_tol: 1e-5,
            k_neighbors: 12,
        }
    }
}

/// Rigid 3D `SE(3)` transformation mapping source points `p` to `R * p + t`.
///
/// `rotation` is stored in row-major order (`rotation[row][col]`) with
/// `R^T R = I` and `det(R) = +1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Se3Transform {
    /// Row-major `3x3` proper orthogonal rotation matrix `R`.
    pub rotation: [[f32; 3]; 3],
    /// Translation vector `t` in metres.
    pub translation: [f32; 3],
    /// Final Euclidean correspondence RMSE in metres.
    pub rmse_m: f32,
    /// Number of solver iterations executed.
    pub iterations: usize,
    /// Whether the twist step norm met `convergence_tol`.
    pub converged: bool,
}

impl Se3Transform {
    /// Identity `SE(3)` transform (`R = I`, `t = 0`).
    #[inline]
    pub const fn identity() -> Self {
        Self {
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0, 0.0, 0.0],
            rmse_m: 0.0,
            iterations: 0,
            converged: true,
        }
    }

    /// Transform a 3D point `p` in metres via `R * p + t`.
    #[inline]
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        let r = &self.rotation;
        let t = &self.translation;
        [
            r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0],
            r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1],
            r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2],
        ]
    }

    /// Compose two rigid transforms (`self ∘ other`), applying `other` first then `self`.
    #[inline]
    pub fn compose(&self, other: &Self) -> Self {
        let r1 = mat3_f32_to_f64(&self.rotation);
        let r2 = mat3_f32_to_f64(&other.rotation);
        let t1 = vec3_f32_to_f64(self.translation);
        let t2 = vec3_f32_to_f64(other.translation);

        let r = orthonormalize_rotation(&mat3_mul(&r1, &r2));
        let rt2 = mat3_vec(&r1, t2);
        let t = [rt2[0] + t1[0], rt2[1] + t1[1], rt2[2] + t1[2]];
        Self {
            rotation: mat3_f64_to_f32(&r),
            translation: [t[0] as f32, t[1] as f32, t[2] as f32],
            rmse_m: 0.0,
            iterations: 0,
            converged: self.converged && other.converged,
        }
    }

    /// Rigid inverse transform `(R^T, -R^T t)`.
    #[inline]
    pub fn inverse(&self) -> Self {
        let r = mat3_f32_to_f64(&self.rotation);
        let rt = mat3_transpose(&r);
        let t = vec3_f32_to_f64(self.translation);
        let rtt = mat3_vec(&rt, t);
        Self {
            rotation: mat3_f64_to_f32(&rt),
            translation: [(-rtt[0]) as f32, (-rtt[1]) as f32, (-rtt[2]) as f32],
            rmse_m: self.rmse_m,
            iterations: self.iterations,
            converged: self.converged,
        }
    }
}

/// Cylindrical trunk caliper fit estimate in metric SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaliperEstimate {
    /// Median fitted trunk diameter across valid horizontal slices in metres.
    pub caliper_m: f32,
    /// Radial residual RMSE across accepted slice inliers in metres.
    pub caliper_rmse_m: f32,
    /// Median estimated trunk center `(x, y)` in metres.
    pub center_xy_m: [f32; 2],
    /// Number of horizontal stem slices that passed validation.
    pub valid_slices: u32,
}

/// Isolate stem points within vertical band `[z_min_m, z_max_m]` and optional radial cylinder.
///
/// Non-finite points are excluded. When `max_radius_m` is `Some(r)`, points whose horizontal
/// distance from `anchor_xy.unwrap_or([0.0, 0.0])` exceeds `r` are excluded.
pub fn extract_trunk_band(
    points: &[[f32; 3]],
    z_min_m: f32,
    z_max_m: f32,
    anchor_xy: Option<[f32; 2]>,
    max_radius_m: Option<f32>,
) -> Vec<[f32; 3]> {
    if !z_min_m.is_finite() || !z_max_m.is_finite() || z_max_m < z_min_m {
        return Vec::new();
    }
    let radius_filter = match max_radius_m {
        Some(r) if r.is_finite() && r >= 0.0 => {
            let anchor = anchor_xy.unwrap_or([0.0, 0.0]);
            if !anchor[0].is_finite() || !anchor[1].is_finite() {
                return Vec::new();
            }
            Some((anchor[0] as f64, anchor[1] as f64, (r as f64) * (r as f64)))
        }
        Some(_) => return Vec::new(),
        None => None,
    };

    let mut out = Vec::new();
    for &p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        if p[2] < z_min_m || p[2] > z_max_m {
            continue;
        }
        if let Some((ax, ay, r2)) = radius_filter {
            let dx = (p[0] as f64) - ax;
            let dy = (p[1] as f64) - ay;
            if dx * dx + dy * dy > r2 {
                continue;
            }
        }
        out.push(p);
    }
    out
}

/// Align `src` onto `dst` using Fast Generalized ICP (`arxiv:2507.01912`) starting from identity.
///
/// Estimates regularized per-point `3x3` local surface covariances with eigenvalues
/// `(epsilon, 1.0, 1.0)` along each point's local normal and minimizes the Mahalanobis
/// distribution-to-distribution objective using damped Gauss-Newton `SE(3)` updates.
pub fn align_gicp(
    src: &[[f32; 3]],
    dst: &[[f32; 3]],
    cfg: &GicpConfig,
) -> Result<Se3Transform, Error> {
    align_gicp_internal(src, dst, &Se3Transform::identity(), cfg, true)
}

/// Align `src` onto `dst` using Fast Generalized ICP starting from an initial `SE(3)` guess.
pub fn align_gicp_with_init(
    src: &[[f32; 3]],
    dst: &[[f32; 3]],
    initial: &Se3Transform,
    cfg: &GicpConfig,
) -> Result<Se3Transform, Error> {
    align_gicp_internal(src, dst, initial, cfg, false)
}

#[derive(Clone, Copy)]
struct PointNormal {
    p: [f32; 3],
    n: [f32; 3],
}

struct GicpRunResult {
    rot: [[f64; 3]; 3],
    trans: [f64; 3],
    rmse_m: f64,
    median_dist_m: f64,
    median_p2pl_m: f64,
    iterations: usize,
    converged: bool,
    matched_count: usize,
}

struct GicpScratch {
    /// `(src_idx, dst_idx, transformed_q, dist_sq_f64)` used only on 2-pass Huber iterations.
    raw_pairs: Vec<(u32, u32, [f64; 3], f64)>,
    /// Compact `(src_idx, dst_idx, packed_sym_wM_f32)` — 32 bytes/match.
    matches: Vec<(u32, u32, [f32; 6])>,
    /// Scratch buffer for median squared distance calculation.
    d2_scratch: Vec<f64>,
    /// Scratch buffer for final point-to-plane residuals.
    p2pl_scratch: Vec<f64>,
    /// Previous iteration's nearest neighbor in `dst` per source point for warm-started BVH search.
    prev_nn: Vec<u32>,
}

impl GicpScratch {
    fn with_capacity(n: usize) -> Self {
        Self {
            raw_pairs: Vec::with_capacity(n),
            matches: Vec::with_capacity(n),
            d2_scratch: Vec::with_capacity(n),
            p2pl_scratch: Vec::with_capacity(n),
            prev_nn: vec![BVH_NONE; n],
        }
    }
}

fn align_gicp_internal(
    src: &[[f32; 3]],
    dst: &[[f32; 3]],
    initial: &Se3Transform,
    cfg: &GicpConfig,
    allow_centroid_fallback: bool,
) -> Result<Se3Transform, Error> {
    validate_gicp_inputs(src, dst, initial, cfg)?;

    // Center both clouds around the destination centroid for optimal Hessian conditioning
    // without introducing any centroid-alignment assumption between src and dst.
    let mut dst_mean = [0.0f64; 3];
    for p in dst {
        dst_mean[0] += p[0] as f64;
        dst_mean[1] += p[1] as f64;
        dst_mean[2] += p[2] as f64;
    }
    let inv_dst_n = 1.0 / (dst.len() as f64);
    dst_mean[0] *= inv_dst_n;
    dst_mean[1] *= inv_dst_n;
    dst_mean[2] *= inv_dst_n;

    // Center source cloud into f32 relative to dst_mean while computing exact f64 src_c_mean
    // and tight f32 bounding box for the uniform 3D spatial grid (no BVH needed for src).
    let mut src_c_mean = [0.0f64; 3];
    let mut src_centered = Vec::with_capacity(src.len());
    let mut src_bmin = [f32::INFINITY; 3];
    let mut src_bmax = [f32::NEG_INFINITY; 3];
    for p in src {
        let qx = (p[0] as f64) - dst_mean[0];
        let qy = (p[1] as f64) - dst_mean[1];
        let qz = (p[2] as f64) - dst_mean[2];
        src_c_mean[0] += qx;
        src_c_mean[1] += qy;
        src_c_mean[2] += qz;
        let fx = qx as f32;
        let fy = qy as f32;
        let fz = qz as f32;
        if fx < src_bmin[0] {
            src_bmin[0] = fx;
        }
        if fx > src_bmax[0] {
            src_bmax[0] = fx;
        }
        if fy < src_bmin[1] {
            src_bmin[1] = fy;
        }
        if fy > src_bmax[1] {
            src_bmax[1] = fy;
        }
        if fz < src_bmin[2] {
            src_bmin[2] = fz;
        }
        if fz > src_bmax[2] {
            src_bmax[2] = fz;
        }
        src_centered.push([fx, fy, fz]);
    }
    let inv_src_n = 1.0 / (src.len() as f64);
    src_c_mean[0] *= inv_src_n;
    src_c_mean[1] *= inv_src_n;
    src_c_mean[2] *= inv_src_n;

    let eps = cfg.epsilon as f64;
    let k_src = cfg.k_neighbors.min(src.len());
    let k_dst = cfg.k_neighbors.min(dst.len());

    // Build spatial grid on src (which also produces spatially ordered src points + normals)
    // without building a BVH for src.
    let src_pn = build_src_point_normals(&src_centered, src_bmin, src_bmax, k_src, eps);
    drop(src_centered);

    // Build tight-AABB SoA f32 BVH on dst for SIMD-accelerated 1-NN queries, and compute
    // dst normals via uniform 3D spatial grid mapped back to dst BVH leaf order.
    let dst_tree = Bvh3::build_centered(dst, dst_mean);
    let dst_pn = build_dst_point_normals(&dst_tree, k_dst, eps);

    let rot0 = orthonormalize_rotation(&mat3_f32_to_f64(&initial.rotation));
    let t_world0 = vec3_f32_to_f64(initial.translation);
    // Transform initial translation to centered frame: R (p - c) + t_c = (R p + t_0) - c
    let r_mean = mat3_vec(&rot0, dst_mean);
    let trans0 = [
        r_mean[0] + t_world0[0] - dst_mean[0],
        r_mean[1] + t_world0[1] - dst_mean[1],
        r_mean[2] + t_world0[2] - dst_mean[2],
    ];

    let mut scratch = GicpScratch::with_capacity(src_pn.len());

    let primary = run_gicp_centered(
        &src_pn,
        &dst_pn,
        &dst_tree,
        rot0,
        trans0,
        cfg,
        &mut scratch,
    );

    // When starting from identity on thin cylindrical structures shifted by more than one
    // diameter, unoriented plane-to-plane GICP can hit an external-tangency local minimum.
    // Gate fallback on convergence, median point-to-plane distance (> 5 mm catches tangency
    // traps cleanly while staying ~2.5 mm on converged partial-overlap scans), and median
    // Euclidean distance (> 20 mm), reusing the already-built BVH, normals, and scratch.
    let need_fallback = allow_centroid_fallback
        && match &primary {
            Ok(res) => !res.converged || res.median_p2pl_m > 0.005 || res.median_dist_m > 0.020,
            Err(_) => true,
        };

    let best = if need_fallback {
        let shift = [-src_c_mean[0], -src_c_mean[1], -src_c_mean[2]];
        let shift_norm = sqrt_f64(vec3_dot(shift, shift));
        let max_shift = 2.5 * (cfg.max_correspondence_dist_m as f64);
        if shift_norm > 0.01 && shift_norm <= max_shift {
            let candidate = run_gicp_centered(
                &src_pn,
                &dst_pn,
                &dst_tree,
                MAT3_IDENTITY,
                shift,
                cfg,
                &mut scratch,
            );
            match (primary, candidate) {
                (Ok(a), Ok(b)) => {
                    if b.rmse_m < a.rmse_m && b.matched_count * 2 >= a.matched_count {
                        Ok(b)
                    } else {
                        Ok(a)
                    }
                }
                (Ok(a), Err(_)) => Ok(a),
                (Err(_), Ok(b)) => Ok(b),
                (Err(e), Err(_)) => Err(e),
            }
        } else {
            primary
        }
    } else {
        primary
    }?;

    // Map centered translation back to world coordinates: t_world = t_c + c - R * c.
    let rot_final = orthonormalize_rotation(&best.rot);
    let r_c = mat3_vec(&rot_final, dst_mean);
    let t_world = [
        (best.trans[0] + dst_mean[0] - r_c[0]) as f32,
        (best.trans[1] + dst_mean[1] - r_c[1]) as f32,
        (best.trans[2] + dst_mean[2] - r_c[2]) as f32,
    ];

    Ok(Se3Transform {
        rotation: mat3_f64_to_f32(&rot_final),
        translation: t_world,
        rmse_m: best.rmse_m as f32,
        iterations: best.iterations,
        converged: best.converged,
    })
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_gicp_pair(
    i: u32,
    j: u32,
    q: [f64; 3],
    rx: f64,
    ry: f64,
    rz: f64,
    d2: f64,
    huber_delta: f64,
    huber_delta_sq: f64,
    src_n: [f32; 3],
    dst_n: [f32; 3],
    rot: &[[f64; 3]; 3],
    rot_f32: &[[f32; 3]; 3],
    use_f32_cov: bool,
    h: &mut [[f64; 6]; 6],
    g: &mut [f64; 6],
    cost_before: &mut f64,
    matches: &mut Vec<(u32, u32, [f32; 6])>,
) {
    let (wm00, wm01, wm02, wm11, wm12, wm22) = if use_f32_cov {
        let ux = rot_f32[0][0] * src_n[0] + rot_f32[0][1] * src_n[1] + rot_f32[0][2] * src_n[2];
        let uy = rot_f32[1][0] * src_n[0] + rot_f32[1][1] * src_n[1] + rot_f32[1][2] * src_n[2];
        let uz = rot_f32[2][0] * src_n[0] + rot_f32[2][1] * src_n[1] + rot_f32[2][2] * src_n[2];

        let c00 = 2.0f32 - (dst_n[0] * dst_n[0] + ux * ux);
        let c01 = -(dst_n[0] * dst_n[1] + ux * uy);
        let c02 = -(dst_n[0] * dst_n[2] + ux * uz);
        let c11 = 2.0f32 - (dst_n[1] * dst_n[1] + uy * uy);
        let c12 = -(dst_n[1] * dst_n[2] + uy * uz);
        let c22 = 2.0f32 - (dst_n[2] * dst_n[2] + uz * uz);

        let Some(m) = invert_sym_3x3_packed_f32(c00, c01, c02, c11, c12, c22) else {
            return;
        };
        let w = if d2 > huber_delta_sq {
            (huber_delta / sqrt_f64(d2)) as f32
        } else {
            1.0f32
        };
        let wm_f32 = [
            w * m[0],
            w * m[1],
            w * m[2],
            w * m[3],
            w * m[4],
            w * m[5],
        ];
        matches.push((i, j, wm_f32));
        (
            wm_f32[0] as f64,
            wm_f32[1] as f64,
            wm_f32[2] as f64,
            wm_f32[3] as f64,
            wm_f32[4] as f64,
            wm_f32[5] as f64,
        )
    } else {
        let u = mat3_vec(rot, vec3_f32_to_f64(src_n));
        let nb = vec3_f32_to_f64(dst_n);
        let c00 = 2.0 - (nb[0] * nb[0] + u[0] * u[0]);
        let c01 = -(nb[0] * nb[1] + u[0] * u[1]);
        let c02 = -(nb[0] * nb[2] + u[0] * u[2]);
        let c11 = 2.0 - (nb[1] * nb[1] + u[1] * u[1]);
        let c12 = -(nb[1] * nb[2] + u[1] * u[2]);
        let c22 = 2.0 - (nb[2] * nb[2] + u[2] * u[2]);

        let Some(m) = invert_sym_3x3_packed(c00, c01, c02, c11, c12, c22) else {
            return;
        };
        let w = if d2 > huber_delta_sq {
            huber_delta / sqrt_f64(d2)
        } else {
            1.0
        };
        let wm00 = w * m[0];
        let wm01 = w * m[1];
        let wm02 = w * m[2];
        let wm11 = w * m[3];
        let wm12 = w * m[4];
        let wm22 = w * m[5];
        matches.push((
            i,
            j,
            [
                wm00 as f32,
                wm01 as f32,
                wm02 as f32,
                wm11 as f32,
                wm12 as f32,
                wm22 as f32,
            ],
        ));
        (wm00, wm01, wm02, wm11, wm12, wm22)
    };

    // wMr = (w * M) * r
    let ux = wm00 * rx + wm01 * ry + wm02 * rz;
    let uy = wm01 * rx + wm11 * ry + wm12 * rz;
    let uz = wm02 * rx + wm12 * ry + wm22 * rz;

    let qx = q[0];
    let qy = q[1];
    let qz = q[2];

    // g = J^T * wMr = [q x wMr, wMr]
    g[0] += qy * uz - qz * uy;
    g[1] += qz * ux - qx * uz;
    g[2] += qx * uy - qy * ux;
    g[3] += ux;
    g[4] += uy;
    g[5] += uz;

    // Cost = r^T (w * M) r (factor 0.5 omitted consistently across before/after).
    *cost_before += rx * ux + ry * uy + rz * uz;

    // Lower-right 3x3 block: H_vv += wM
    h[3][3] += wm00;
    h[3][4] += wm01;
    h[3][5] += wm02;
    h[4][4] += wm11;
    h[4][5] += wm12;
    h[5][5] += wm22;

    // Upper-right 3x3 block: B = H_wv = [q]_x * wM
    let b00 = qy * wm02 - qz * wm01;
    let b01 = qy * wm12 - qz * wm11;
    let b02 = qy * wm22 - qz * wm12;
    let b10 = qz * wm00 - qx * wm02;
    let b11 = qz * wm01 - qx * wm12;
    let b12 = qz * wm02 - qx * wm22;
    let b20 = qx * wm01 - qy * wm00;
    let b21 = qx * wm11 - qy * wm01;
    let b22 = qx * wm12 - qy * wm02;

    h[0][3] += b00;
    h[0][4] += b01;
    h[0][5] += b02;
    h[1][3] += b10;
    h[1][4] += b11;
    h[1][5] += b12;
    h[2][3] += b20;
    h[2][4] += b21;
    h[2][5] += b22;

    // Upper-left 3x3 symmetric block: H_ww = B * (-[q]_x)
    h[0][0] += b02 * qy - b01 * qz;
    h[0][1] += b00 * qz - b02 * qx;
    h[0][2] += b01 * qx - b00 * qy;
    h[1][1] += b10 * qz - b12 * qx;
    h[1][2] += b11 * qx - b10 * qy;
    h[2][2] += b21 * qx - b20 * qy;
}

#[allow(clippy::too_many_arguments)]
fn run_gicp_centered(
    src_pn: &[PointNormal],
    dst_pn: &[PointNormal],
    dst_tree: &Bvh3,
    mut rot: [[f64; 3]; 3],
    mut trans: [f64; 3],
    cfg: &GicpConfig,
    scratch: &mut GicpScratch,
) -> Result<GicpRunResult, Error> {
    const HUBER_FLOOR_M: f64 = 0.05;
    const HUBER_FLOOR_SQ: f64 = HUBER_FLOOR_M * HUBER_FLOOR_M;
    const HUBER_MED_THRESHOLD_SQ: f64 = (0.5 * HUBER_FLOOR_M) * (0.5 * HUBER_FLOOR_M);

    let max_dist = cfg.max_correspondence_dist_m as f64;
    let max_dist_sq = max_dist * max_dist;
    let max_dist_sq_f32 = {
        let m = (max_dist_sq as f32) * (1.0 + 1e-4) + 1e-12;
        if m.is_finite() {
            m
        } else {
            f32::INFINITY
        }
    };
    let tol = cfg.convergence_tol as f64;
    let use_f32_cov = cfg.epsilon >= 1e-4;

    let mut lambda = 1e-4_f64;
    let mut converged = false;
    let mut iterations = 0usize;
    let mut prev_huber_clamped = false;
    scratch.prev_nn.fill(BVH_NONE);
    let mut bvh_stack = [(0u32, 0.0f32); 32];

    for iter in 0..cfg.max_iterations {
        iterations = iter + 1;
        scratch.matches.clear();

        let rot_f32 = mat3_f64_to_f32(&rot);
        let mut h = [[0.0f64; 6]; 6];
        let mut g = [0.0f64; 6];
        let mut cost_before = 0.0f64;

        // When the previous iteration's median distance was <= 0.025 m (so Huber delta was
        // clamped at the 0.05 m floor), fuse NN lookup + normal-equation accumulation into a
        // single pass with zero `raw_pairs` writes and zero `select_nth_unstable` median pass.
        if prev_huber_clamped {
            let mut spatial_hint = BVH_NONE;
            let mut matched_pairs = 0usize;
            let mut above_half_floor = 0usize;

            for (i, spn) in src_pn.iter().enumerate() {
                let p = vec3_f32_to_f64(spn.p);
                let q = vec3_add(mat3_vec(&rot, p), trans);
                let hint = {
                    let prev = scratch.prev_nn[i];
                    if prev != BVH_NONE {
                        prev
                    } else {
                        spatial_hint
                    }
                };
                if let Some(j) = dst_tree.nearest_hinted(
                    q[0] as f32,
                    q[1] as f32,
                    q[2] as f32,
                    max_dist_sq_f32,
                    hint,
                    &mut bvh_stack,
                ) {
                    spatial_hint = j;
                    let dpn = dst_pn[j as usize];
                    let rx = (dpn.p[0] as f64) - q[0];
                    let ry = (dpn.p[1] as f64) - q[1];
                    let rz = (dpn.p[2] as f64) - q[2];
                    let d2 = rx * rx + ry * ry + rz * rz;
                    if d2 <= max_dist_sq {
                        scratch.prev_nn[i] = j;
                        matched_pairs += 1;
                        if d2 > HUBER_MED_THRESHOLD_SQ {
                            above_half_floor += 1;
                        }
                        accumulate_gicp_pair(
                            i as u32,
                            j,
                            q,
                            rx,
                            ry,
                            rz,
                            d2,
                            HUBER_FLOOR_M,
                            HUBER_FLOOR_SQ,
                            spn.n,
                            dpn.n,
                            &rot,
                            &rot_f32,
                            use_f32_cov,
                            &mut h,
                            &mut g,
                            &mut cost_before,
                            &mut scratch.matches,
                        );
                    } else {
                        scratch.prev_nn[i] = BVH_NONE;
                    }
                } else {
                    scratch.prev_nn[i] = BVH_NONE;
                }
            }

            if matched_pairs < 3 {
                return Err(Error::ConvergenceFailed);
            }
            prev_huber_clamped = above_half_floor * 2 <= matched_pairs;
        } else {
            scratch.raw_pairs.clear();
            scratch.d2_scratch.clear();

            // 1. Transform source points and find bounded nearest-neighbor correspondences.
            let mut spatial_hint = BVH_NONE;
            for (i, spn) in src_pn.iter().enumerate() {
                let p = vec3_f32_to_f64(spn.p);
                let q = vec3_add(mat3_vec(&rot, p), trans);
                let hint = {
                    let prev = scratch.prev_nn[i];
                    if prev != BVH_NONE {
                        prev
                    } else {
                        spatial_hint
                    }
                };
                if let Some(j) = dst_tree.nearest_hinted(
                    q[0] as f32,
                    q[1] as f32,
                    q[2] as f32,
                    max_dist_sq_f32,
                    hint,
                    &mut bvh_stack,
                ) {
                    spatial_hint = j;
                    let d = dst_pn[j as usize].p;
                    let rx = (d[0] as f64) - q[0];
                    let ry = (d[1] as f64) - q[1];
                    let rz = (d[2] as f64) - q[2];
                    let d2 = rx * rx + ry * ry + rz * rz;
                    if d2 <= max_dist_sq {
                        scratch.prev_nn[i] = j;
                        scratch.raw_pairs.push((i as u32, j, q, d2));
                        scratch.d2_scratch.push(d2);
                    } else {
                        scratch.prev_nn[i] = BVH_NONE;
                    }
                } else {
                    scratch.prev_nn[i] = BVH_NONE;
                }
            }

            if scratch.raw_pairs.len() < 3 {
                return Err(Error::ConvergenceFailed);
            }

            let med_d = median_sqrt_f64_inplace(&mut scratch.d2_scratch);
            let huber_delta = (2.0 * med_d).max(HUBER_FLOOR_M);
            let huber_delta_sq = huber_delta * huber_delta;
            prev_huber_clamped = 2.0 * med_d <= HUBER_FLOOR_M;

            // 2. Build 6x6 Gauss-Newton normal equations H * xi = g.
            for &(i, j, q, d2) in &scratch.raw_pairs {
                let dpn = dst_pn[j as usize];
                let rx = (dpn.p[0] as f64) - q[0];
                let ry = (dpn.p[1] as f64) - q[1];
                let rz = (dpn.p[2] as f64) - q[2];
                accumulate_gicp_pair(
                    i,
                    j,
                    q,
                    rx,
                    ry,
                    rz,
                    d2,
                    huber_delta,
                    huber_delta_sq,
                    src_pn[i as usize].n,
                    dpn.n,
                    &rot,
                    &rot_f32,
                    use_f32_cov,
                    &mut h,
                    &mut g,
                    &mut cost_before,
                    &mut scratch.matches,
                );
            }
        }

        if scratch.matches.len() < 3 {
            return Err(Error::DegenerateGeometry);
        }

        // Mirror upper triangle of H to lower triangle.
        for a in 0..6 {
            for b in 0..a {
                h[a][b] = h[b][a];
            }
        }

        // 3. Levenberg-Marquardt damped 6x6 Cholesky solve with backtracking.
        let mut accepted = false;
        let mut step_xi = [0.0f64; 6];

        for _ in 0..6 {
            let mut h_damped = h;
            for k in 0..6 {
                let diag_scale = h[k][k].abs().max(1e-6);
                h_damped[k][k] += lambda * diag_scale;
            }

            let Some(xi) = solve_cholesky_6x6(&h_damped, &g) else {
                lambda = (lambda * 10.0).min(1e8);
                continue;
            };

            let (r_delta, t_delta) = exp_se3(&xi);
            let r_cand = orthonormalize_rotation(&mat3_mul(&r_delta, &rot));
            let t_cand = vec3_add(mat3_vec(&r_delta, trans), t_delta);

            let mut cost_after = 0.0f64;
            for &(i, j, wm) in &scratch.matches {
                let sp = src_pn[i as usize].p;
                let dp = dst_pn[j as usize].p;
                let q = vec3_add(mat3_vec(&r_cand, vec3_f32_to_f64(sp)), t_cand);
                let rx = (dp[0] as f64) - q[0];
                let ry = (dp[1] as f64) - q[1];
                let rz = (dp[2] as f64) - q[2];
                cost_after += (wm[0] as f64) * rx * rx
                    + (wm[3] as f64) * ry * ry
                    + (wm[5] as f64) * rz * rz
                    + 2.0
                        * ((wm[1] as f64) * rx * ry
                            + (wm[2] as f64) * rx * rz
                            + (wm[4] as f64) * ry * rz);
            }

            if cost_after.is_finite() && cost_after <= cost_before * (1.0 + 1e-12) {
                rot = r_cand;
                trans = t_cand;
                step_xi = xi;
                lambda = (lambda * 0.3).max(1e-7);
                accepted = true;
                break;
            }
            lambda = (lambda * 10.0).min(1e8);
        }

        if !accepted {
            // Local minimum reached on current correspondence set; pose did not change.
            converged = true;
            break;
        }

        let rot_step =
            sqrt_f64(step_xi[0] * step_xi[0] + step_xi[1] * step_xi[1] + step_xi[2] * step_xi[2]);
        let trans_step =
            sqrt_f64(step_xi[3] * step_xi[3] + step_xi[4] * step_xi[4] + step_xi[5] * step_xi[5]);
        if rot_step < tol && trans_step < tol {
            converged = true;
            break;
        }
    }

    // Compute final Euclidean correspondence RMSE, median distance, and median point-to-plane residual.
    // When converged (either pose did not move or step < convergence_tol), reuse `prev_nn` directly
    // to avoid a redundant full-cloud BVH pass.
    scratch.d2_scratch.clear();
    scratch.p2pl_scratch.clear();
    let mut sq_sum = 0.0f64;
    let mut count = 0usize;
    if converged {
        for (i, spn) in src_pn.iter().enumerate() {
            let j = scratch.prev_nn[i];
            if j == BVH_NONE {
                continue;
            }
            let q = vec3_add(mat3_vec(&rot, vec3_f32_to_f64(spn.p)), trans);
            let dpn = dst_pn[j as usize];
            let rx = (dpn.p[0] as f64) - q[0];
            let ry = (dpn.p[1] as f64) - q[1];
            let rz = (dpn.p[2] as f64) - q[2];
            let d2 = rx * rx + ry * ry + rz * rz;
            if d2 <= max_dist_sq {
                let p2pl = (rx * (dpn.n[0] as f64)
                    + ry * (dpn.n[1] as f64)
                    + rz * (dpn.n[2] as f64))
                .abs();
                sq_sum += d2;
                scratch.d2_scratch.push(d2);
                scratch.p2pl_scratch.push(p2pl);
                count += 1;
            }
        }
    } else {
        let mut spatial_hint = BVH_NONE;
        for (i, spn) in src_pn.iter().enumerate() {
            let q = vec3_add(mat3_vec(&rot, vec3_f32_to_f64(spn.p)), trans);
            let hint = {
                let prev = scratch.prev_nn[i];
                if prev != BVH_NONE {
                    prev
                } else {
                    spatial_hint
                }
            };
            if let Some(j) = dst_tree.nearest_hinted(
                q[0] as f32,
                q[1] as f32,
                q[2] as f32,
                max_dist_sq_f32,
                hint,
                &mut bvh_stack,
            ) {
                spatial_hint = j;
                let dpn = dst_pn[j as usize];
                let rx = (dpn.p[0] as f64) - q[0];
                let ry = (dpn.p[1] as f64) - q[1];
                let rz = (dpn.p[2] as f64) - q[2];
                let d2 = rx * rx + ry * ry + rz * rz;
                if d2 <= max_dist_sq {
                    let p2pl = (rx * (dpn.n[0] as f64)
                        + ry * (dpn.n[1] as f64)
                        + rz * (dpn.n[2] as f64))
                    .abs();
                    sq_sum += d2;
                    scratch.d2_scratch.push(d2);
                    scratch.p2pl_scratch.push(p2pl);
                    count += 1;
                }
            }
        }
    }
    if count == 0 {
        return Err(Error::ConvergenceFailed);
    }

    let median_dist_m = median_sqrt_f64_inplace(&mut scratch.d2_scratch);
    let median_p2pl_m = median_f64_inplace(&mut scratch.p2pl_scratch);

    Ok(GicpRunResult {
        rot,
        trans,
        rmse_m: sqrt_f64(sq_sum / (count as f64)),
        median_dist_m,
        median_p2pl_m,
        iterations,
        converged,
        matched_count: count,
    })
}

/// Estimate cylindrical trunk caliper from horizontal stem slices (`0.05 m` step)
/// between `z_min_m` and `z_max_m`.
///
/// Each slice runs deterministic 3-point MSAC/RANSAC outlier rejection followed by
/// an exact `f64` Taubin algebraic circle fit with damped geometric refinement.
/// Degenerate slices are rejected; the returned `caliper_m` is the median diameter
/// across consistent valid slices.
pub fn fit_trunk_caliper(
    points: &[[f32; 3]],
    z_min_m: f32,
    z_max_m: f32,
) -> Result<CaliperEstimate, Error> {
    if points.is_empty() {
        return Err(Error::EmptyPointCloud);
    }
    if !z_min_m.is_finite() || !z_max_m.is_finite() || z_max_m <= z_min_m {
        return Err(Error::InvalidParameter(
            "z_min_m and z_max_m must be finite with z_max_m > z_min_m",
        ));
    }

    const SLICE_STEP_M: f64 = 0.05;
    const MIN_SLICE_INLIERS: usize = 6;
    const MIN_RADIUS_M: f64 = 0.005;
    const MAX_RADIUS_M: f64 = 1.50;
    const RANSAC_INLIER_TOL_M: f64 = 0.012;
    const MAX_SLICE_RMSE_M: f64 = 0.025;
    const MIN_ARC_SPAN_RAD: f64 = 0.60;

    let z_lo = z_min_m as f64;
    let z_hi = z_max_m as f64;
    let span = z_hi - z_lo;
    let n_slices = (floor_f64(span / SLICE_STEP_M) as usize).max(1);
    let actual_step = if n_slices == 1 && span < SLICE_STEP_M {
        span
    } else {
        SLICE_STEP_M
    };
    let inv_step = 1.0 / actual_step;

    // Pass 1: count valid stem-band points per slice in a single flat counting buffer.
    let mut counts = vec![0usize; n_slices];
    let mut total_band = 0usize;
    for &p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        if p[2] < z_min_m || p[2] > z_max_m {
            continue;
        }
        total_band += 1;
        let z = p[2] as f64;
        let mut idx = ((z - z_lo) * inv_step) as usize;
        if idx >= n_slices {
            if z <= z_hi + 1e-6 {
                idx = n_slices - 1;
            } else {
                continue;
            }
        }
        counts[idx] += 1;
    }

    if total_band < 6 {
        return Err(Error::InsufficientPoints);
    }

    // Build prefix-sum slice offsets and populate a single flat point buffer.
    let mut offsets = Vec::with_capacity(n_slices + 1);
    let mut running = 0usize;
    offsets.push(0);
    for &c in &counts {
        running += c;
        offsets.push(running);
    }

    let mut flat_pts = vec![[0.0f64; 2]; running];
    let mut cursors = offsets[..n_slices].to_vec();
    for &p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        if p[2] < z_min_m || p[2] > z_max_m {
            continue;
        }
        let z = p[2] as f64;
        let mut idx = ((z - z_lo) * inv_step) as usize;
        if idx >= n_slices {
            if z <= z_hi + 1e-6 {
                idx = n_slices - 1;
            } else {
                continue;
            }
        }
        let dst_pos = cursors[idx];
        flat_pts[dst_pos] = [p[0] as f64, p[1] as f64];
        cursors[idx] = dst_pos + 1;
    }

    struct SliceFit {
        cx: f64,
        cy: f64,
        radius: f64,
        sq_residual_sum: f64,
        inlier_count: usize,
    }

    let mut fits: Vec<SliceFit> = Vec::with_capacity(n_slices);
    let mut inliers_buf: Vec<[f64; 2]> = Vec::new();
    let mut angles_buf: Vec<f64> = Vec::new();

    for slice_idx in 0..n_slices {
        let pts = &flat_pts[offsets[slice_idx]..offsets[slice_idx + 1]];
        if pts.len() < MIN_SLICE_INLIERS {
            continue;
        }

        let Some((rcx, rcy, rr)) = ransac_circle_2d(
            pts,
            slice_idx as u64,
            RANSAC_INLIER_TOL_M,
            MIN_RADIUS_M,
            MAX_RADIUS_M,
        ) else {
            continue;
        };

        let r_lo = (rr - RANSAC_INLIER_TOL_M).max(0.0);
        let r_lo2 = r_lo * r_lo;
        let r_hi = rr + RANSAC_INLIER_TOL_M;
        let r_hi2 = r_hi * r_hi;

        inliers_buf.clear();
        let mut hash1 = 0u64;
        for (pi, &p) in pts.iter().enumerate() {
            let dx = p[0] - rcx;
            let dy = p[1] - rcy;
            let d2 = dx * dx + dy * dy;
            if d2 >= r_lo2 && d2 <= r_hi2 {
                inliers_buf.push(p);
                hash1 ^= (pi as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left((pi & 63) as u32);
            }
        }
        let count1 = inliers_buf.len();
        if count1 < MIN_SLICE_INLIERS {
            continue;
        }

        let Some((mut cx, mut cy, mut radius)) = taubin_circle_fit(&inliers_buf) else {
            continue;
        };
        if !cx.is_finite()
            || !cy.is_finite()
            || !radius.is_finite()
            || !(MIN_RADIUS_M..=MAX_RADIUS_M).contains(&radius)
        {
            continue;
        }

        // Refine algebraically fitted circle with a few damped geometric Gauss-Newton steps.
        (cx, cy, radius) = refine_circle_geometric(&inliers_buf, cx, cy, radius);

        // Re-collect inliers against the refined circle using squared-radius rejection first.
        let r2_lo = (radius - RANSAC_INLIER_TOL_M).max(0.0);
        let r2_lo2 = r2_lo * r2_lo;
        let r2_hi = radius + RANSAC_INLIER_TOL_M;
        let r2_hi2 = r2_hi * r2_hi;

        inliers_buf.clear();
        let mut sq_sum = 0.0f64;
        let mut hash2 = 0u64;
        let mut min_dx = f64::INFINITY;
        let mut max_dx = f64::NEG_INFINITY;
        let mut min_dy = f64::INFINITY;
        let mut max_dy = f64::NEG_INFINITY;
        for (pi, &p) in pts.iter().enumerate() {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            let d2 = dx * dx + dy * dy;
            if d2 >= r2_lo2 && d2 <= r2_hi2 {
                let d = sqrt_f64(d2);
                let res = d - radius;
                inliers_buf.push(p);
                sq_sum += res * res;
                if dx < min_dx {
                    min_dx = dx;
                }
                if dx > max_dx {
                    max_dx = dx;
                }
                if dy < min_dy {
                    min_dy = dy;
                }
                if dy > max_dy {
                    max_dy = dy;
                }
                hash2 ^= (pi as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left((pi & 63) as u32);
            }
        }
        if inliers_buf.len() < MIN_SLICE_INLIERS {
            continue;
        }

        let slice_rmse = sqrt_f64(sq_sum / (inliers_buf.len() as f64));
        if slice_rmse > MAX_SLICE_RMSE_M {
            continue;
        }

        // Exact chord lower-bound fast path: any arc of span < 0.60 rad inside annulus
        // [r - tol, r + tol] has max Euclidean extent <= 2*(r + tol)*sin(0.30) + 2*tol
        // < 0.60*r + 2.6*tol. Exceeding this in X or Y proves arc_span >= 0.60 rad with
        // zero atan2 calls and zero sorting; borderline slices run exact compute_arc_span.
        let guaranteed_span = 0.60 * radius + 2.6 * RANSAC_INLIER_TOL_M;
        if (max_dx - min_dx) <= guaranteed_span && (max_dy - min_dy) <= guaranteed_span {
            angles_buf.clear();
            for &p in &inliers_buf {
                angles_buf.push(atan2_f64(p[1] - cy, p[0] - cx));
            }
            let arc_span = compute_arc_span(&mut angles_buf);
            if arc_span < MIN_ARC_SPAN_RAD {
                continue;
            }
        }

        // Second Taubin + geometric pass only when the inlier set actually changed.
        if inliers_buf.len() != count1 || hash2 != hash1 {
            if let Some((cx2, cy2, r2)) = taubin_circle_fit(&inliers_buf) {
                if cx2.is_finite()
                    && cy2.is_finite()
                    && r2.is_finite()
                    && (MIN_RADIUS_M..=MAX_RADIUS_M).contains(&r2)
                {
                    let (fcx, fcy, fr) = refine_circle_geometric(&inliers_buf, cx2, cy2, r2);
                    let mut sq_sum2 = 0.0f64;
                    for &p in &inliers_buf {
                        let dx = p[0] - fcx;
                        let dy = p[1] - fcy;
                        let res = sqrt_f64(dx * dx + dy * dy) - fr;
                        sq_sum2 += res * res;
                    }
                    if sq_sum2 <= sq_sum * 1.05 {
                        cx = fcx;
                        cy = fcy;
                        radius = fr;
                        sq_sum = sq_sum2;
                    }
                }
            }
        }

        fits.push(SliceFit {
            cx,
            cy,
            radius,
            sq_residual_sum: sq_sum,
            inlier_count: inliers_buf.len(),
        });
    }

    if fits.is_empty() {
        return Err(Error::DegenerateGeometry);
    }

    // Cross-slice consistency filter to reject isolated foliage-ring false positives.
    let kept: Vec<&SliceFit> = if fits.len() >= 3 {
        let mut cxs: Vec<f64> = fits.iter().map(|f| f.cx).collect();
        let mut cys: Vec<f64> = fits.iter().map(|f| f.cy).collect();
        let mut rads: Vec<f64> = fits.iter().map(|f| f.radius).collect();
        let med_cx = median_f64_inplace(&mut cxs);
        let med_cy = median_f64_inplace(&mut cys);
        let med_r = median_f64_inplace(&mut rads);
        let center_tol = (0.75 * med_r).max(0.06);
        let center_tol2 = center_tol * center_tol;

        let consistent: Vec<&SliceFit> = fits
            .iter()
            .filter(|f| {
                let dcx = f.cx - med_cx;
                let dcy = f.cy - med_cy;
                dcx * dcx + dcy * dcy <= center_tol2
                    && f.radius >= 0.5 * med_r
                    && f.radius <= 1.5 * med_r
            })
            .collect();
        if consistent.is_empty() {
            fits.iter().collect()
        } else {
            consistent
        }
    } else {
        fits.iter().collect()
    };

    let mut diams: Vec<f64> = kept.iter().map(|f| 2.0 * f.radius).collect();
    let mut cxs: Vec<f64> = kept.iter().map(|f| f.cx).collect();
    let mut cys: Vec<f64> = kept.iter().map(|f| f.cy).collect();

    let caliper_m = median_f64_inplace(&mut diams) as f32;
    let center_x = median_f64_inplace(&mut cxs) as f32;
    let center_y = median_f64_inplace(&mut cys) as f32;

    let mut total_sq = 0.0f64;
    let mut total_n = 0usize;
    for f in &kept {
        total_sq += f.sq_residual_sum;
        total_n += f.inlier_count;
    }
    let caliper_rmse_m = if total_n > 0 {
        sqrt_f64(total_sq / (total_n as f64)) as f32
    } else {
        return Err(Error::DegenerateGeometry);
    };

    Ok(CaliperEstimate {
        caliper_m,
        caliper_rmse_m,
        center_xy_m: [center_x, center_y],
        valid_slices: kept.len() as u32,
    })
}

// ---------------------------------------------------------------------------
// Input validation
// ---------------------------------------------------------------------------

fn validate_gicp_inputs(
    src: &[[f32; 3]],
    dst: &[[f32; 3]],
    initial: &Se3Transform,
    cfg: &GicpConfig,
) -> Result<(), Error> {
    if src.is_empty() || dst.is_empty() {
        return Err(Error::EmptyPointCloud);
    }
    if src.len() < 3 || dst.len() < 3 {
        return Err(Error::InsufficientPoints);
    }
    if cfg.max_iterations == 0 {
        return Err(Error::InvalidParameter("max_iterations must be > 0"));
    }
    if !cfg.max_correspondence_dist_m.is_finite() || cfg.max_correspondence_dist_m <= 0.0 {
        return Err(Error::InvalidParameter(
            "max_correspondence_dist_m must be finite and > 0",
        ));
    }
    if !cfg.epsilon.is_finite() || cfg.epsilon <= 0.0 || cfg.epsilon > 1.0 {
        return Err(Error::InvalidParameter(
            "epsilon must be finite and in (0, 1]",
        ));
    }
    if !cfg.convergence_tol.is_finite() || cfg.convergence_tol < 0.0 {
        return Err(Error::InvalidParameter(
            "convergence_tol must be finite and >= 0",
        ));
    }
    if cfg.k_neighbors < 3 {
        return Err(Error::InvalidParameter("k_neighbors must be >= 3"));
    }

    for p in src {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(Error::NonFinitePoint);
        }
    }
    for p in dst {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(Error::NonFinitePoint);
        }
    }
    for row in &initial.rotation {
        for &v in row {
            if !v.is_finite() {
                return Err(Error::InvalidParameter(
                    "initial rotation contains non-finite entry",
                ));
            }
        }
    }
    for &v in &initial.translation {
        if !v.is_finite() {
            return Err(Error::InvalidParameter(
                "initial translation contains non-finite entry",
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tight-AABB SoA f32 3D BVH (pure #![no_std], zero unsafe, 32 B preorder nodes)
// ---------------------------------------------------------------------------

const BVH_LEAF_SIZE: usize = 16;
const BVH_NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct BvhNode {
    /// Tight 3D minimum corner of all points in this subtree.
    bmin: [f32; 3],
    /// Tight 3D maximum corner of all points in this subtree.
    bmax: [f32; 3],
    /// Internal: index of right child (left child is `cur + 1`).
    /// Leaf: start index into SoA `xs`/`ys`/`zs`.
    offset: u32,
    /// `0` for internal node; `> 0` for leaf point count.
    count: u32,
}

#[inline(always)]
fn aabb_dist_sq(qx: f32, qy: f32, qz: f32, bmin: &[f32; 3], bmax: &[f32; 3]) -> f32 {
    let dx0 = bmin[0] - qx;
    let dx1 = qx - bmax[0];
    let dx = if dx0 > 0.0 {
        dx0
    } else if dx1 > 0.0 {
        dx1
    } else {
        0.0
    };
    let dy0 = bmin[1] - qy;
    let dy1 = qy - bmax[1];
    let dy = if dy0 > 0.0 {
        dy0
    } else if dy1 > 0.0 {
        dy1
    } else {
        0.0
    };
    let dz0 = bmin[2] - qz;
    let dz1 = qz - bmax[2];
    let dz = if dz0 > 0.0 {
        dz0
    } else if dz1 > 0.0 {
        dz1
    } else {
        0.0
    };
    dx * dx + dy * dy + dz * dz
}

struct Bvh3 {
    nodes: Vec<BvhNode>,
    xs: Vec<f32>,
    ys: Vec<f32>,
    zs: Vec<f32>,
}

impl Bvh3 {
    /// Build a tight-AABB SoA `f32` BVH shifted by `origin` for optimal `f32` precision
    /// and SIMD leaf scanning.
    fn build_centered(points: &[[f32; 3]], origin: [f64; 3]) -> Self {
        let n = points.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                xs: Vec::new(),
                ys: Vec::new(),
                zs: Vec::new(),
            };
        }

        let mut entries: Vec<[f32; 3]> = Vec::with_capacity(n);
        for &p in points {
            entries.push([
                ((p[0] as f64) - origin[0]) as f32,
                ((p[1] as f64) - origin[1]) as f32,
                ((p[2] as f64) - origin[2]) as f32,
            ]);
        }

        let est_nodes = (2 * (n / BVH_LEAF_SIZE.max(1)) + 8).max(4);
        let mut nodes = Vec::with_capacity(est_nodes);
        Self::build_rec(&mut entries, 0, 0, &mut nodes);

        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        let mut zs = Vec::with_capacity(n);
        for p in entries {
            xs.push(p[0]);
            ys.push(p[1]);
            zs.push(p[2]);
        }

        Self { nodes, xs, ys, zs }
    }

    fn build_rec(
        entries: &mut [[f32; 3]],
        base_offset: u32,
        depth: usize,
        nodes: &mut Vec<BvhNode>,
    ) {
        let len = entries.len();
        let first = entries[0];
        let mut min_p = first;
        let mut max_p = first;
        for &p in &entries[1..] {
            if p[0] < min_p[0] {
                min_p[0] = p[0];
            } else if p[0] > max_p[0] {
                max_p[0] = p[0];
            }
            if p[1] < min_p[1] {
                min_p[1] = p[1];
            } else if p[1] > max_p[1] {
                max_p[1] = p[1];
            }
            if p[2] < min_p[2] {
                min_p[2] = p[2];
            } else if p[2] > max_p[2] {
                max_p[2] = p[2];
            }
        }

        if len <= BVH_LEAF_SIZE || depth >= 26 {
            nodes.push(BvhNode {
                bmin: min_p,
                bmax: max_p,
                offset: base_offset,
                count: len as u32,
            });
            return;
        }

        let ex = max_p[0] - min_p[0];
        let ey = max_p[1] - min_p[1];
        let ez = max_p[2] - min_p[2];
        let (axis, extent) = if ex >= ey && ex >= ez {
            (0usize, ex)
        } else if ey >= ez {
            (1usize, ey)
        } else {
            (2usize, ez)
        };

        if extent <= 1e-12 {
            nodes.push(BvhNode {
                bmin: min_p,
                bmax: max_p,
                offset: base_offset,
                count: len as u32,
            });
            return;
        }

        // Fast linear O(N) sliding-midpoint Hoare partition, with median fallback if
        // depth is high or split is empty.
        let mid = if depth < 20 {
            let pivot = 0.5 * (min_p[axis] + max_p[axis]);
            let mut left = 0usize;
            let mut right = len;
            while left < right {
                if entries[left][axis] <= pivot {
                    left += 1;
                } else {
                    right -= 1;
                    entries.swap(left, right);
                }
            }
            if left == 0 || left == len {
                let m = len / 2;
                entries.select_nth_unstable_by(m, |a, b| a[axis].total_cmp(&b[axis]));
                m
            } else {
                left
            }
        } else {
            let m = len / 2;
            entries.select_nth_unstable_by(m, |a, b| a[axis].total_cmp(&b[axis]));
            m
        };

        let node_idx = nodes.len();
        nodes.push(BvhNode {
            bmin: min_p,
            bmax: max_p,
            offset: 0,
            count: 0,
        });

        let (left_slice, right_slice) = entries.split_at_mut(mid);
        Self::build_rec(left_slice, base_offset, depth + 1, nodes);
        let right_node_idx = nodes.len() as u32;
        nodes[node_idx].offset = right_node_idx;
        Self::build_rec(right_slice, base_offset + (mid as u32), depth + 1, nodes);
    }

    /// Bounded 1-NN search warm-started from `hint_pos` using tight 3D AABB pruning
    /// and SIMD SoA leaf scans (`BVH_LEAF_SIZE = 16`).
    #[inline]
    fn nearest_hinted(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        max_dist_sq: f32,
        hint_pos: u32,
        stack: &mut [(u32, f32); 32],
    ) -> Option<u32> {
        if self.nodes.is_empty() {
            return None;
        }

        let mut best_pos = BVH_NONE;
        let mut best_d2 = max_dist_sq;
        if hint_pos != BVH_NONE {
            let hp = hint_pos as usize;
            let dx = qx - self.xs[hp];
            let dy = qy - self.ys[hp];
            let dz = qz - self.zs[hp];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_pos = hint_pos;
            }
        }

        let root = &self.nodes[0];
        if aabb_dist_sq(qx, qy, qz, &root.bmin, &root.bmax) >= best_d2 {
            return if best_pos == BVH_NONE {
                None
            } else {
                Some(best_pos)
            };
        }

        let mut sp = 0usize;
        let mut cur = 0u32;

        loop {
            let node = &self.nodes[cur as usize];
            if node.count != 0 {
                let start = node.offset as usize;
                let end = start + (node.count as usize);
                let (leaf_d2, local_idx) = min_dist_sq_soa(
                    qx,
                    qy,
                    qz,
                    &self.xs[start..end],
                    &self.ys[start..end],
                    &self.zs[start..end],
                );
                if leaf_d2 < best_d2 {
                    best_d2 = leaf_d2;
                    best_pos = (start + local_idx) as u32;
                }
            } else {
                let left_idx = cur + 1;
                let right_idx = node.offset;
                let ln = &self.nodes[left_idx as usize];
                let rn = &self.nodes[right_idx as usize];
                let dl = aabb_dist_sq(qx, qy, qz, &ln.bmin, &ln.bmax);
                let dr = aabb_dist_sq(qx, qy, qz, &rn.bmin, &rn.bmax);

                if dl <= dr {
                    if dl < best_d2 {
                        if dr < best_d2 && sp < stack.len() {
                            stack[sp] = (right_idx, dr);
                            sp += 1;
                        }
                        cur = left_idx;
                        continue;
                    }
                } else if dr < best_d2 {
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = (left_idx, dl);
                        sp += 1;
                    }
                    cur = right_idx;
                    continue;
                }
            }

            loop {
                if sp == 0 {
                    return if best_pos == BVH_NONE {
                        None
                    } else {
                        Some(best_pos)
                    };
                }
                sp -= 1;
                let (next_idx, min_d2) = stack[sp];
                if min_d2 < best_d2 {
                    cur = next_idx;
                    break;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Uniform 3D Spatial Grid for SIMD-Accelerated Exact k-NN Normal Estimation
// ---------------------------------------------------------------------------

struct SpatialGrid3 {
    bmin: [f32; 3],
    h: f32,
    nx: usize,
    ny: usize,
    nz: usize,
    offsets: Vec<u32>,
    xs: Vec<f32>,
    ys: Vec<f32>,
    zs: Vec<f32>,
    orig_idx: Vec<u32>,
}

fn choose_spatial_grid_dims(
    bmin: [f32; 3],
    bmax: [f32; 3],
    n: usize,
    k: usize,
) -> (f32, usize, usize, usize) {
    let ex = (bmax[0] - bmin[0]).max(0.0);
    let ey = (bmax[1] - bmin[1]).max(0.0);
    let ez = (bmax[2] - bmin[2]).max(0.0);

    let mut dims = [ex, ey, ez];
    if dims[0] < dims[1] {
        dims.swap(0, 1);
    }
    if dims[1] < dims[2] {
        dims.swap(1, 2);
    }
    if dims[0] < dims[1] {
        dims.swap(0, 1);
    }
    let e_max = dims[0];
    let e_mid = dims[1];

    let target_pts = ((k as f32) * 0.55).max(6.0);
    let nf = (n.max(1)) as f32;
    let h_surf = if e_mid > 1e-4 * e_max {
        sqrt_f32((e_max * e_mid) * target_pts / nf)
    } else {
        e_max * target_pts / nf
    };
    let vol = ex * ey * ez;
    let h_vol = if vol > 1e-12 {
        cbrt_f32(vol / 12_000.0)
    } else {
        0.0
    };

    let mut h = h_surf.max(h_vol).max(e_max / 64.0).max(1e-4);
    loop {
        let inv_h = 1.0 / h;
        let nx = (((ex * inv_h) as usize) + 1).clamp(1, 64);
        let ny = (((ey * inv_h) as usize) + 1).clamp(1, 64);
        let nz = (((ez * inv_h) as usize) + 1).clamp(1, 64);
        if nx * ny * nz <= 32_768 {
            return (h, nx, ny, nz);
        }
        h *= 1.5;
    }
}

impl SpatialGrid3 {
    fn build_from_aos(pts: &[[f32; 3]], bmin: [f32; 3], bmax: [f32; 3], k: usize) -> Self {
        let n = pts.len();
        let (h, nx, ny, nz) = choose_spatial_grid_dims(bmin, bmax, n, k);
        let inv_h = 1.0 / h;
        let total_cells = nx * ny * nz;

        let mut counts = vec![0u32; total_cells];
        for &p in pts {
            let cx = (((p[0] - bmin[0]) * inv_h).max(0.0) as usize).min(nx - 1);
            let cy = (((p[1] - bmin[1]) * inv_h).max(0.0) as usize).min(ny - 1);
            let cz = (((p[2] - bmin[2]) * inv_h).max(0.0) as usize).min(nz - 1);
            counts[(cz * ny + cy) * nx + cx] += 1;
        }

        let mut offsets = Vec::with_capacity(total_cells + 1);
        let mut running = 0u32;
        offsets.push(0);
        for c in counts {
            running += c;
            offsets.push(running);
        }

        let mut cursors = offsets[..total_cells].to_vec();
        let mut xs = vec![0.0f32; n];
        let mut ys = vec![0.0f32; n];
        let mut zs = vec![0.0f32; n];
        let mut orig_idx = vec![0u32; n];

        for (i, &p) in pts.iter().enumerate() {
            let cx = (((p[0] - bmin[0]) * inv_h).max(0.0) as usize).min(nx - 1);
            let cy = (((p[1] - bmin[1]) * inv_h).max(0.0) as usize).min(ny - 1);
            let cz = (((p[2] - bmin[2]) * inv_h).max(0.0) as usize).min(nz - 1);
            let cell = (cz * ny + cy) * nx + cx;
            let dst = cursors[cell] as usize;
            cursors[cell] = (dst + 1) as u32;
            xs[dst] = p[0];
            ys[dst] = p[1];
            zs[dst] = p[2];
            orig_idx[dst] = i as u32;
        }

        Self {
            bmin,
            h,
            nx,
            ny,
            nz,
            offsets,
            xs,
            ys,
            zs,
            orig_idx,
        }
    }

    fn build_from_soa(
        src_xs: &[f32],
        src_ys: &[f32],
        src_zs: &[f32],
        bmin: [f32; 3],
        bmax: [f32; 3],
        k: usize,
    ) -> Self {
        let n = src_xs.len();
        let (h, nx, ny, nz) = choose_spatial_grid_dims(bmin, bmax, n, k);
        let inv_h = 1.0 / h;
        let total_cells = nx * ny * nz;

        let mut counts = vec![0u32; total_cells];
        for i in 0..n {
            let cx = (((src_xs[i] - bmin[0]) * inv_h).max(0.0) as usize).min(nx - 1);
            let cy = (((src_ys[i] - bmin[1]) * inv_h).max(0.0) as usize).min(ny - 1);
            let cz = (((src_zs[i] - bmin[2]) * inv_h).max(0.0) as usize).min(nz - 1);
            counts[(cz * ny + cy) * nx + cx] += 1;
        }

        let mut offsets = Vec::with_capacity(total_cells + 1);
        let mut running = 0u32;
        offsets.push(0);
        for c in counts {
            running += c;
            offsets.push(running);
        }

        let mut cursors = offsets[..total_cells].to_vec();
        let mut xs = vec![0.0f32; n];
        let mut ys = vec![0.0f32; n];
        let mut zs = vec![0.0f32; n];
        let mut orig_idx = vec![0u32; n];

        for i in 0..n {
            let x = src_xs[i];
            let y = src_ys[i];
            let z = src_zs[i];
            let cx = (((x - bmin[0]) * inv_h).max(0.0) as usize).min(nx - 1);
            let cy = (((y - bmin[1]) * inv_h).max(0.0) as usize).min(ny - 1);
            let cz = (((z - bmin[2]) * inv_h).max(0.0) as usize).min(nz - 1);
            let cell = (cz * ny + cy) * nx + cx;
            let dst = cursors[cell] as usize;
            cursors[cell] = (dst + 1) as u32;
            xs[dst] = x;
            ys[dst] = y;
            zs[dst] = z;
            orig_idx[dst] = i as u32;
        }

        Self {
            bmin,
            h,
            nx,
            ny,
            nz,
            offsets,
            xs,
            ys,
            zs,
            orig_idx,
        }
    }

    /// Compute exact k-NN surface normals pre-scaled by `sqrt(1 - epsilon)` in grid order.
    fn compute_scaled_normals(&self, k: usize, epsilon: f64) -> Vec<[f32; 3]> {
        let n = self.xs.len();
        let mut normals = vec![[0.0f32; 3]; n];
        if n < 3 || k < 3 {
            return normals;
        }
        let scale = sqrt_f64((1.0 - epsilon).max(0.0));

        if n <= k {
            let all_idxs: Vec<u32> = (0..n as u32).collect();
            let norm = normal_from_neighbors_soa(&self.xs, &self.ys, &self.zs, &all_idxs, scale);
            normals.fill(norm);
            return normals;
        }

        let mut stack_idxs = [0u32; 64];
        let mut stack_dists = [0.0f32; 64];
        let mut heap_idxs_vec: Vec<u32> = if k > 64 { vec![0u32; k] } else { Vec::new() };
        let mut heap_dists_vec: Vec<f32> = if k > 64 { vec![0.0f32; k] } else { Vec::new() };

        let (idxs_buf, dists_buf): (&mut [u32], &mut [f32]) = if k <= 64 {
            (&mut stack_idxs[..k], &mut stack_dists[..k])
        } else {
            (&mut heap_idxs_vec[..k], &mut heap_dists_vec[..k])
        };

        let mut d2_buf = [0.0f32; 64];
        // `(start, end, dy_rel, dz_rel)` where `dy_rel, dz_rel` are in `{-1, 0, +1}`.
        let mut spans1 = [(0usize, 0usize, 0i8, 0i8); 9];

        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let h = self.h;
        let bmin = self.bmin;

        for cz in 0..nz {
            let z_lo1 = cz.saturating_sub(1);
            let z_hi1 = (cz + 1).min(nz - 1);
            let z_cell_lo = bmin[2] + (cz as f32) * h;
            let z_cell_hi = bmin[2] + ((cz + 1) as f32) * h;
            let z_min1 = if cz <= 1 {
                f32::NEG_INFINITY
            } else {
                bmin[2] + ((cz - 1) as f32) * h
            };
            let z_max1 = if cz + 2 >= nz {
                f32::INFINITY
            } else {
                bmin[2] + ((cz + 2) as f32) * h
            };

            for cy in 0..ny {
                let y_lo1 = cy.saturating_sub(1);
                let y_hi1 = (cy + 1).min(ny - 1);
                let y_cell_lo = bmin[1] + (cy as f32) * h;
                let y_cell_hi = bmin[1] + ((cy + 1) as f32) * h;
                let y_min1 = if cy <= 1 {
                    f32::NEG_INFINITY
                } else {
                    bmin[1] + ((cy - 1) as f32) * h
                };
                let y_max1 = if cy + 2 >= ny {
                    f32::INFINITY
                } else {
                    bmin[1] + ((cy + 2) as f32) * h
                };

                let row_base = (cz * ny + cy) * nx;
                for cx in 0..nx {
                    let cell = row_base + cx;
                    let c_start = self.offsets[cell] as usize;
                    let c_end = self.offsets[cell + 1] as usize;
                    if c_start == c_end {
                        continue;
                    }

                    let x_lo1 = cx.saturating_sub(1);
                    let x_hi1 = (cx + 1).min(nx - 1);
                    let x_min1 = if cx <= 1 {
                        f32::NEG_INFINITY
                    } else {
                        bmin[0] + ((cx - 1) as f32) * h
                    };
                    let x_max1 = if cx + 2 >= nx {
                        f32::INFINITY
                    } else {
                        bmin[0] + ((cx + 2) as f32) * h
                    };

                    // Pre-collect non-empty 3x3x3 X-contiguous row-spans ONCE per occupied cell,
                    // putting the center row (cz, cy) first so the k-heap seeds tightly at once.
                    let mut n_spans1 = 0usize;
                    let cs = self.offsets[row_base + x_lo1] as usize;
                    let ce = self.offsets[row_base + x_hi1 + 1] as usize;
                    if cs < ce {
                        spans1[n_spans1] = (cs, ce, 0, 0);
                        n_spans1 += 1;
                    }
                    for zz in z_lo1..=z_hi1 {
                        let dz_rel = (zz as isize - cz as isize) as i8;
                        let z_off = zz * ny;
                        for yy in y_lo1..=y_hi1 {
                            if zz == cz && yy == cy {
                                continue;
                            }
                            let rb = (z_off + yy) * nx;
                            let s = self.offsets[rb + x_lo1] as usize;
                            let e = self.offsets[rb + x_hi1 + 1] as usize;
                            if s < e {
                                let dy_rel = (yy as isize - cy as isize) as i8;
                                spans1[n_spans1] = (s, e, dy_rel, dz_rel);
                                n_spans1 += 1;
                            }
                        }
                    }

                    for i in c_start..c_end {
                        let qx = self.xs[i];
                        let qy = self.ys[i];
                        let qz = self.zs[i];

                        // Exact conservative lower bounds from q to neighboring Y/Z cell slabs.
                        let dy_neg = ((qy - y_cell_lo) * 0.999).max(0.0);
                        let dy_pos = ((y_cell_hi - qy) * 0.999).max(0.0);
                        let dz_neg = ((qz - z_cell_lo) * 0.999).max(0.0);
                        let dz_pos = ((z_cell_hi - qz) * 0.999).max(0.0);
                        let dy_neg2 = dy_neg * dy_neg;
                        let dy_pos2 = dy_pos * dy_pos;
                        let dz_neg2 = dz_neg * dz_neg;
                        let dz_pos2 = dz_pos * dz_pos;

                        let mut filled = 0usize;
                        let mut worst_d2 = f32::INFINITY;

                        for &(s, e, dy_rel, dz_rel) in &spans1[..n_spans1] {
                            if filled == k {
                                let lb_y2 = if dy_rel < 0 {
                                    dy_neg2
                                } else if dy_rel > 0 {
                                    dy_pos2
                                } else {
                                    0.0
                                };
                                let lb_z2 = if dz_rel < 0 {
                                    dz_neg2
                                } else if dz_rel > 0 {
                                    dz_pos2
                                } else {
                                    0.0
                                };
                                if lb_y2 + lb_z2 >= worst_d2 {
                                    continue;
                                }
                            }
                            self.scan_span_into_heap(
                                qx,
                                qy,
                                qz,
                                s,
                                e,
                                k,
                                &mut filled,
                                &mut worst_d2,
                                idxs_buf,
                                dists_buf,
                                &mut d2_buf,
                            );
                        }

                        // Certify exactness of 3x3x3 k-NN against the exact exterior distance.
                        let r_safe1 = (qx - x_min1)
                            .min(x_max1 - qx)
                            .min(qy - y_min1)
                            .min(y_max1 - qy)
                            .min(qz - z_min1)
                            .min(z_max1 - qz);
                        let r_safe1_sq = if r_safe1.is_finite() {
                            let s = (r_safe1 * 0.999).max(0.0);
                            s * s
                        } else {
                            f32::INFINITY
                        };

                        if !(filled == k && worst_d2 <= r_safe1_sq) {
                            // Expand to Ring 2 (5x5x5 minus 3x3x3) with slab lower-bound pruning.
                            let x_lo2 = cx.saturating_sub(2);
                            let x_hi2 = (cx + 2).min(nx - 1);
                            let y_lo2 = cy.saturating_sub(2);
                            let y_hi2 = (cy + 2).min(ny - 1);
                            let z_lo2 = cz.saturating_sub(2);
                            let z_hi2 = (cz + 2).min(nz - 1);
                            let dx_left2 = if x_lo2 < x_lo1 {
                                let d = ((qx - (bmin[0] + (x_lo1 as f32) * h)) * 0.999).max(0.0);
                                d * d
                            } else {
                                f32::INFINITY
                            };
                            let dx_right2 = if x_hi2 > x_hi1 {
                                let d =
                                    (((bmin[0] + ((x_hi1 + 1) as f32) * h) - qx) * 0.999).max(0.0);
                                d * d
                            } else {
                                f32::INFINITY
                            };

                            for zz in z_lo2..=z_hi2 {
                                let lb_z2 = if zz < cz {
                                    let d = ((qz - (bmin[2] + ((zz + 1) as f32) * h)) * 0.999)
                                        .max(0.0);
                                    d * d
                                } else if zz > cz {
                                    let d = (((bmin[2] + (zz as f32) * h) - qz) * 0.999).max(0.0);
                                    d * d
                                } else {
                                    0.0
                                };
                                if filled == k && lb_z2 >= worst_d2 {
                                    continue;
                                }
                                let z_off = zz * ny;
                                let z_in1 = zz >= z_lo1 && zz <= z_hi1;
                                for yy in y_lo2..=y_hi2 {
                                    let lb_y2 = if yy < cy {
                                        let d = ((qy - (bmin[1] + ((yy + 1) as f32) * h)) * 0.999)
                                            .max(0.0);
                                        d * d
                                    } else if yy > cy {
                                        let d =
                                            (((bmin[1] + (yy as f32) * h) - qy) * 0.999).max(0.0);
                                        d * d
                                    } else {
                                        0.0
                                    };
                                    let lb_yz2 = lb_y2 + lb_z2;
                                    if filled == k && lb_yz2 >= worst_d2 {
                                        continue;
                                    }
                                    let rb = (z_off + yy) * nx;
                                    if !z_in1 || yy < y_lo1 || yy > y_hi1 {
                                        let s = self.offsets[rb + x_lo2] as usize;
                                        let e = self.offsets[rb + x_hi2 + 1] as usize;
                                        if s < e {
                                            self.scan_span_into_heap(
                                                qx,
                                                qy,
                                                qz,
                                                s,
                                                e,
                                                k,
                                                &mut filled,
                                                &mut worst_d2,
                                                idxs_buf,
                                                dists_buf,
                                                &mut d2_buf,
                                            );
                                        }
                                    } else {
                                        if x_lo2 < x_lo1 && !(filled == k && lb_yz2 + dx_left2 >= worst_d2) {
                                            let s = self.offsets[rb + x_lo2] as usize;
                                            let e = self.offsets[rb + x_lo1] as usize;
                                            if s < e {
                                                self.scan_span_into_heap(
                                                    qx,
                                                    qy,
                                                    qz,
                                                    s,
                                                    e,
                                                    k,
                                                    &mut filled,
                                                    &mut worst_d2,
                                                    idxs_buf,
                                                    dists_buf,
                                                    &mut d2_buf,
                                                );
                                            }
                                        }
                                        if x_hi2 > x_hi1 && !(filled == k && lb_yz2 + dx_right2 >= worst_d2) {
                                            let s = self.offsets[rb + x_hi1 + 1] as usize;
                                            let e = self.offsets[rb + x_hi2 + 1] as usize;
                                            if s < e {
                                                self.scan_span_into_heap(
                                                    qx,
                                                    qy,
                                                    qz,
                                                    s,
                                                    e,
                                                    k,
                                                    &mut filled,
                                                    &mut worst_d2,
                                                    idxs_buf,
                                                    dists_buf,
                                                    &mut d2_buf,
                                                );
                                            }
                                        }
                                    }
                                }
                            }

                            let x_min2 = if cx <= 2 {
                                f32::NEG_INFINITY
                            } else {
                                bmin[0] + ((cx - 2) as f32) * h
                            };
                            let x_max2 = if cx + 3 >= nx {
                                f32::INFINITY
                            } else {
                                bmin[0] + ((cx + 3) as f32) * h
                            };
                            let y_min2 = if cy <= 2 {
                                f32::NEG_INFINITY
                            } else {
                                bmin[1] + ((cy - 2) as f32) * h
                            };
                            let y_max2 = if cy + 3 >= ny {
                                f32::INFINITY
                            } else {
                                bmin[1] + ((cy + 3) as f32) * h
                            };
                            let z_min2 = if cz <= 2 {
                                f32::NEG_INFINITY
                            } else {
                                bmin[2] + ((cz - 2) as f32) * h
                            };
                            let z_max2 = if cz + 3 >= nz {
                                f32::INFINITY
                            } else {
                                bmin[2] + ((cz + 3) as f32) * h
                            };
                            let r_safe2 = (qx - x_min2)
                                .min(x_max2 - qx)
                                .min(qy - y_min2)
                                .min(y_max2 - qy)
                                .min(qz - z_min2)
                                .min(z_max2 - qz);
                            let r_safe2_sq = if r_safe2.is_finite() {
                                let s = (r_safe2 * 0.999).max(0.0);
                                s * s
                            } else {
                                f32::INFINITY
                            };

                            if !(filled == k && worst_d2 <= r_safe2_sq) {
                                // Rare isolated outlier: exact SIMD full-cloud fallback.
                                filled = 0;
                                worst_d2 = f32::INFINITY;
                                self.scan_span_into_heap(
                                    qx,
                                    qy,
                                    qz,
                                    0,
                                    n,
                                    k,
                                    &mut filled,
                                    &mut worst_d2,
                                    idxs_buf,
                                    dists_buf,
                                    &mut d2_buf,
                                );
                            }
                        }

                        normals[i] = normal_from_neighbors_soa(
                            &self.xs,
                            &self.ys,
                            &self.zs,
                            &idxs_buf[..filled],
                            scale,
                        );
                    }
                }
            }
        }

        normals
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn scan_span_into_heap(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        mut start: usize,
        end: usize,
        k: usize,
        filled: &mut usize,
        worst_d2: &mut f32,
        idxs: &mut [u32],
        dists: &mut [f32],
        d2_buf: &mut [f32; 64],
    ) {
        while start < end {
            let chunk = (end - start).min(64);
            let ce = start + chunk;
            dist_sq_soa(
                qx,
                qy,
                qz,
                &self.xs[start..ce],
                &self.ys[start..ce],
                &self.zs[start..ce],
                &mut d2_buf[..chunk],
            );

            let mut off = 0usize;
            if *filled < k {
                let take = (k - *filled).min(chunk);
                for (o, &d2) in d2_buf.iter().enumerate().take(take) {
                    let slot = *filled;
                    dists[slot] = d2;
                    idxs[slot] = (start + o) as u32;
                    *filled = slot + 1;
                }
                off = take;
                if *filled == k {
                    heapify_max_slice(dists, idxs, k);
                    *worst_d2 = dists[0];
                }
            }

            if *filled == k {
                let mut w = *worst_d2;
                for (o, &d2) in d2_buf[off..chunk].iter().enumerate() {
                    if d2 < w {
                        dists[0] = d2;
                        idxs[0] = (start + off + o) as u32;
                        sift_down_max_slice(dists, idxs, k, 0);
                        w = dists[0];
                    }
                }
                *worst_d2 = w;
            }

            start = ce;
        }
    }
}

fn build_src_point_normals(
    src_centered: &[[f32; 3]],
    bmin: [f32; 3],
    bmax: [f32; 3],
    k: usize,
    eps: f64,
) -> Vec<PointNormal> {
    let grid = SpatialGrid3::build_from_aos(src_centered, bmin, bmax, k);
    let normals = grid.compute_scaled_normals(k, eps);
    let n = grid.xs.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(PointNormal {
            p: [grid.xs[i], grid.ys[i], grid.zs[i]],
            n: normals[i],
        });
    }
    out
}

fn build_dst_point_normals(dst_tree: &Bvh3, k: usize, eps: f64) -> Vec<PointNormal> {
    let n = dst_tree.xs.len();
    if n == 0 || dst_tree.nodes.is_empty() {
        return Vec::new();
    }
    let root = &dst_tree.nodes[0];
    let grid = SpatialGrid3::build_from_soa(
        &dst_tree.xs,
        &dst_tree.ys,
        &dst_tree.zs,
        root.bmin,
        root.bmax,
        k,
    );
    let normals_grid = grid.compute_scaled_normals(k, eps);
    let mut out = vec![
        PointNormal {
            p: [0.0; 3],
            n: [0.0; 3],
        };
        n
    ];
    for (slot, &orig) in grid.orig_idx.iter().enumerate() {
        let j = orig as usize;
        out[j] = PointNormal {
            p: [dst_tree.xs[j], dst_tree.ys[j], dst_tree.zs[j]],
            n: normals_grid[slot],
        };
    }
    out
}

#[inline(always)]
fn sift_down_max_slice(dists: &mut [f32], idxs: &mut [u32], k: usize, mut i: usize) {
    let val = dists[i];
    let idx = idxs[i];
    loop {
        let left = 2 * i + 1;
        if left >= k {
            break;
        }
        let right = left + 1;
        let child = if right < k && dists[right] > dists[left] {
            right
        } else {
            left
        };
        if dists[child] <= val {
            break;
        }
        dists[i] = dists[child];
        idxs[i] = idxs[child];
        i = child;
    }
    dists[i] = val;
    idxs[i] = idx;
}

#[inline(always)]
fn heapify_max_slice(dists: &mut [f32], idxs: &mut [u32], k: usize) {
    let mut i = k / 2;
    while i > 0 {
        i -= 1;
        sift_down_max_slice(dists, idxs, k, i);
    }
}

// ---------------------------------------------------------------------------
// Exact Rank-1 Regularized Surface Normals: C_reg = I - (1 - eps) * n * n^T
// ---------------------------------------------------------------------------

#[inline]
fn normal_from_neighbors_soa(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    neighbors: &[u32],
    scale: f64,
) -> [f32; 3] {
    let n = neighbors.len();
    if n < 3 {
        return [0.0, 0.0, 0.0];
    }

    let mut mx = 0.0f32;
    let mut my = 0.0f32;
    let mut mz = 0.0f32;
    for &idx in neighbors {
        let i = idx as usize;
        mx += xs[i];
        my += ys[i];
        mz += zs[i];
    }
    let inv_n = 1.0f32 / (n as f32);
    mx *= inv_n;
    my *= inv_n;
    mz *= inv_n;

    let mut s00 = 0.0f32;
    let mut s01 = 0.0f32;
    let mut s02 = 0.0f32;
    let mut s11 = 0.0f32;
    let mut s12 = 0.0f32;
    let mut s22 = 0.0f32;
    for &idx in neighbors {
        let i = idx as usize;
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        let dz = zs[i] - mz;
        s00 += dx * dx;
        s01 += dx * dy;
        s02 += dx * dz;
        s11 += dy * dy;
        s12 += dy * dz;
        s22 += dz * dz;
    }

    let Some(normal) = smallest_eigenvector_sym3(
        s00 as f64,
        s01 as f64,
        s02 as f64,
        s11 as f64,
        s12 as f64,
        s22 as f64,
    ) else {
        return [0.0, 0.0, 0.0];
    };

    [
        (normal[0] * scale) as f32,
        (normal[1] * scale) as f32,
        (normal[2] * scale) as f32,
    ]
}

/// Fast analytical Cardano + row cross-product smallest eigenvector for symmetric
/// positive-semidefinite `3x3` matrices, with exact Jacobi fallback for degenerate
/// repeated smallest eigenvalues.
#[inline]
fn smallest_eigenvector_sym3(
    a00: f64,
    a01: f64,
    a02: f64,
    a11: f64,
    a12: f64,
    a22: f64,
) -> Option<[f64; 3]> {
    let trace = a00 + a11 + a22;
    if !trace.is_finite() || trace < 1e-11 {
        return None;
    }
    let p1 = a01 * a01 + a02 * a02 + a12 * a12;
    if p1 <= 1e-24 * trace * trace {
        return if a00 <= a11 && a00 <= a22 {
            Some([1.0, 0.0, 0.0])
        } else if a11 <= a22 {
            Some([0.0, 1.0, 0.0])
        } else {
            Some([0.0, 0.0, 1.0])
        };
    }

    let q = trace * (1.0 / 3.0);
    let d0 = a00 - q;
    let d1 = a11 - q;
    let d2 = a22 - q;
    let p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
    let p = sqrt_f64(p2 * (1.0 / 6.0));
    if !p.is_finite() || p <= 1e-15 {
        return None;
    }
    let inv_p = 1.0 / p;
    let b00 = d0 * inv_p;
    let b11 = d1 * inv_p;
    let b22 = d2 * inv_p;
    let b01 = a01 * inv_p;
    let b02 = a02 * inv_p;
    let b12 = a12 * inv_p;

    let det_b = b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02);
    let r = (0.5 * det_b).clamp(-1.0, 1.0);
    let phi = acos_f64(r) * (1.0 / 3.0);
    let eval_min = q + 2.0 * p * cos_f64(phi + (2.0 * PI / 3.0));

    let r0 = [a00 - eval_min, a01, a02];
    let r1 = [a01, a11 - eval_min, a12];
    let r2 = [a02, a12, a22 - eval_min];

    let c0 = vec3_cross(r0, r1);
    let c1 = vec3_cross(r0, r2);
    let c2 = vec3_cross(r1, r2);
    let n0 = vec3_dot(c0, c0);
    let n1 = vec3_dot(c1, c1);
    let n2 = vec3_dot(c2, c2);

    let (best_c, best_n) = if n0 >= n1 && n0 >= n2 {
        (c0, n0)
    } else if n1 >= n2 {
        (c1, n1)
    } else {
        (c2, n2)
    };

    if best_n > 1e-22 * trace * trace {
        let inv_norm = 1.0 / sqrt_f64(best_n);
        return Some([
            best_c[0] * inv_norm,
            best_c[1] * inv_norm,
            best_c[2] * inv_norm,
        ]);
    }

    jacobi_smallest_eigenvector(a00, a01, a02, a11, a12, a22)
}

/// Cold fallback symmetric `3x3` Jacobi for degenerate / repeated smallest eigenvalues.
#[cold]
fn jacobi_smallest_eigenvector(
    mut a00: f64,
    mut a01: f64,
    mut a02: f64,
    mut a11: f64,
    mut a12: f64,
    mut a22: f64,
) -> Option<[f64; 3]> {
    let trace = a00 + a11 + a22;
    if !trace.is_finite() || trace < 1e-12 {
        return None;
    }
    let eps_off = 1e-8 * trace;
    let mut v = MAT3_IDENTITY;

    for _ in 0..8 {
        let mut max_off = 0.0f64;

        let abs01 = a01.abs();
        if abs01 > max_off {
            max_off = abs01;
        }
        if abs01 > eps_off {
            let tau = (a11 - a00) / (2.0 * a01);
            let t = if tau >= 0.0 {
                1.0 / (tau + sqrt_f64(1.0 + tau * tau))
            } else {
                -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
            };
            let c = 1.0 / sqrt_f64(1.0 + t * t);
            let s = t * c;

            a00 -= t * a01;
            a11 += t * a01;
            a01 = 0.0;

            let n02 = c * a02 - s * a12;
            let n12 = s * a02 + c * a12;
            a02 = n02;
            a12 = n12;

            for row in &mut v {
                let vp = row[0];
                let vq = row[1];
                row[0] = c * vp - s * vq;
                row[1] = s * vp + c * vq;
            }
        }

        let abs02 = a02.abs();
        if abs02 > max_off {
            max_off = abs02;
        }
        if abs02 > eps_off {
            let tau = (a22 - a00) / (2.0 * a02);
            let t = if tau >= 0.0 {
                1.0 / (tau + sqrt_f64(1.0 + tau * tau))
            } else {
                -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
            };
            let c = 1.0 / sqrt_f64(1.0 + t * t);
            let s = t * c;

            a00 -= t * a02;
            a22 += t * a02;
            a02 = 0.0;

            let n01 = c * a01 - s * a12;
            let n12 = s * a01 + c * a12;
            a01 = n01;
            a12 = n12;

            for row in &mut v {
                let vp = row[0];
                let vq = row[2];
                row[0] = c * vp - s * vq;
                row[2] = s * vp + c * vq;
            }
        }

        let abs12 = a12.abs();
        if abs12 > max_off {
            max_off = abs12;
        }
        if abs12 > eps_off {
            let tau = (a22 - a11) / (2.0 * a12);
            let t = if tau >= 0.0 {
                1.0 / (tau + sqrt_f64(1.0 + tau * tau))
            } else {
                -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
            };
            let c = 1.0 / sqrt_f64(1.0 + t * t);
            let s = t * c;

            a11 -= t * a12;
            a22 += t * a12;
            a12 = 0.0;

            let n01 = c * a01 - s * a02;
            let n02 = s * a01 + c * a02;
            a01 = n01;
            a02 = n02;

            for row in &mut v {
                let vp = row[1];
                let vq = row[2];
                row[1] = c * vp - s * vq;
                row[2] = s * vp + c * vq;
            }
        }

        if max_off <= eps_off {
            break;
        }
    }

    let max_eval = a00.max(a11).max(a22);
    if !max_eval.is_finite()
        || max_eval < 1e-12
        || !a00.is_finite()
        || !a11.is_finite()
        || !a22.is_finite()
    {
        return None;
    }

    let min_col = if a00 <= a11 && a00 <= a22 {
        0
    } else if a11 <= a22 {
        1
    } else {
        2
    };
    Some([v[0][min_col], v[1][min_col], v[2][min_col]])
}

// ---------------------------------------------------------------------------
// SE(3) Lie Algebra Exponential Map, 3x3 & 6x6 Linear Algebra
// ---------------------------------------------------------------------------

const MAT3_IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Exact `se(3) -> SE(3)` exponential map for twist `xi = [wx, wy, wz, vx, vy, vz]`.
fn exp_se3(xi: &[f64; 6]) -> ([[f64; 3]; 3], [f64; 3]) {
    let w = [xi[0], xi[1], xi[2]];
    let v = [xi[3], xi[4], xi[5]];
    let theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let theta = sqrt_f64(theta2);

    let (a, b, c) = if theta > 1e-6 {
        let (sin_t, cos_t) = sin_cos_f64(theta);
        (
            sin_t / theta,
            (1.0 - cos_t) / theta2,
            (theta - sin_t) / (theta2 * theta),
        )
    } else {
        (
            1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0,
            0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0,
            (1.0 / 6.0) - theta2 / 120.0 + (theta2 * theta2) / 5040.0,
        )
    };

    let wx = [
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ];
    let wx2 = mat3_mul(&wx, &wx);

    let mut rot = MAT3_IDENTITY;
    let mut left_jac = MAT3_IDENTITY;
    for r in 0..3 {
        for col in 0..3 {
            rot[r][col] += a * wx[r][col] + b * wx2[r][col];
            left_jac[r][col] += b * wx[r][col] + c * wx2[r][col];
        }
    }

    let trans = mat3_vec(&left_jac, v);
    (rot, trans)
}

/// Closed-form inverse of a symmetric positive-definite `3x3` matrix in packed upper form
/// `[m00, m01, m02, m11, m12, m22]`.
#[inline]
fn invert_sym_3x3_packed(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> Option<[f64; 6]> {
    let c00 = d * f - e * e;
    let c01 = c * e - b * f;
    let c02 = b * e - c * d;
    let c11 = a * f - c * c;
    let c12 = b * c - a * e;
    let c22 = a * d - b * b;

    let det = a * c00 + b * c01 + c * c02;
    if !det.is_finite() || det <= 1e-18 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        c00 * inv,
        c01 * inv,
        c02 * inv,
        c11 * inv,
        c12 * inv,
        c22 * inv,
    ])
}

/// Fast `f32` closed-form inverse of a well-conditioned symmetric SPD `3x3` matrix
/// (`epsilon >= 1e-4`, condition number `<= 1e4`).
#[inline(always)]
fn invert_sym_3x3_packed_f32(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> Option<[f32; 6]> {
    let c00 = d * f - e * e;
    let c01 = c * e - b * f;
    let c02 = b * e - c * d;
    let c11 = a * f - c * c;
    let c12 = b * c - a * e;
    let c22 = a * d - b * b;

    let det = a * c00 + b * c01 + c * c02;
    if !det.is_finite() || det <= 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        c00 * inv,
        c01 * inv,
        c02 * inv,
        c11 * inv,
        c12 * inv,
        c22 * inv,
    ])
}

/// Pure `#![no_std]` Cholesky (`L L^T`) solver for symmetric positive-definite `6x6` systems.
fn solve_cholesky_6x6(a: &[[f64; 6]; 6], b: &[f64; 6]) -> Option<[f64; 6]> {
    let mut l = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                l[i][i] = sqrt_f64(sum);
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }

    let mut y = [0.0f64; 6];
    for i in 0..6 {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }

    let mut x = [0.0f64; 6];
    for i in (0..6).rev() {
        let mut sum = y[i];
        for k in (i + 1)..6 {
            sum -= l[k][i] * x[k];
        }
        let val = sum / l[i][i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}

/// Re-orthonormalize a `3x3` matrix onto `SO(3)` (`R^T R = I`, `det(R) = +1`).
fn orthonormalize_rotation(r: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c0 = [r[0][0], r[1][0], r[2][0]];
    let c1 = [r[0][1], r[1][1], r[2][1]];

    let u0 = vec3_normalize(c0).unwrap_or([1.0, 0.0, 0.0]);
    let proj = vec3_dot(u0, c1);
    let c1_orth = [
        c1[0] - proj * u0[0],
        c1[1] - proj * u0[1],
        c1[2] - proj * u0[2],
    ];
    let u1 = vec3_normalize(c1_orth).unwrap_or_else(|| {
        let fallback = if u0[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let p = vec3_dot(u0, fallback);
        let f_orth = [
            fallback[0] - p * u0[0],
            fallback[1] - p * u0[1],
            fallback[2] - p * u0[2],
        ];
        vec3_normalize(f_orth).unwrap_or([0.0, 1.0, 0.0])
    });
    let u2 = vec3_cross(u0, u1);

    [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ]
}

// ---------------------------------------------------------------------------
// 2D RANSAC + Taubin Algebraic Circle Fit + Geometric Refinement
// ---------------------------------------------------------------------------

fn ransac_circle_2d(
    pts: &[[f64; 2]],
    slice_seed: u64,
    inlier_tol: f64,
    min_r: f64,
    max_r: f64,
) -> Option<(f64, f64, f64)> {
    let n = pts.len();
    if n < 3 {
        return None;
    }

    const MAX_ITERS: usize = 120;
    const MIN_ITERS: usize = 16;
    // ln(1 - 0.999) for 99.9% Fischler-Bolles adaptive confidence.
    const LOG_ONE_MINUS_P: f64 = -6.907755278982137;

    let tol2 = inlier_tol * inlier_tol;
    let mut best_score = f64::INFINITY;
    let mut best_inliers = 0usize;
    let mut max_inliers_seen = 0usize;
    let mut max_iters = MAX_ITERS;
    let mut best_model: Option<(f64, f64, f64)> = None;

    let mut eval_triplet = |i0: usize, i1: usize, i2: usize| -> Option<usize> {
        let (cx, cy, r) = circumcircle_2d(pts[i0], pts[i1], pts[i2])?;
        if !cx.is_finite() || !cy.is_finite() || !r.is_finite() || r < min_r || r > max_r {
            return None;
        }
        let r_lo = (r - inlier_tol).max(0.0);
        let r_lo2 = r_lo * r_lo;
        let r_hi = r + inlier_tol;
        let r_hi2 = r_hi * r_hi;
        let inv_r = 1.0 / r;
        let score_cutoff = best_score + 1e-12;

        let mut score = 0.0f64;
        let mut inliers = 0usize;
        for &p in pts {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            let d2 = dx * dx + dy * dy;
            if d2 >= r_lo2 && d2 <= r_hi2 {
                // Single Newton step from initial guess r: d ~= 0.5 * (r + d2 / r).
                let err = 0.5 * (d2 * inv_r - r);
                inliers += 1;
                score += err * err;
            } else {
                score += tol2;
            }
            if score > score_cutoff {
                return None;
            }
        }
        if score < best_score || ((score - best_score).abs() < 1e-12 && inliers > best_inliers) {
            best_score = score;
            best_inliers = inliers;
            best_model = Some((cx, cy, r));
            return Some(inliers);
        }
        None
    };

    if n <= 10 {
        for i in 0..n {
            for j in (i + 1)..n {
                for k in (j + 1)..n {
                    eval_triplet(i, j, k);
                }
            }
        }
    } else {
        let mut state =
            0x51A7_C14C_1E5E_ED01_u64 ^ slice_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let inv_n = 1.0 / (n as f64);
        let mut iter = 0usize;
        while iter < max_iters {
            iter += 1;
            let i0 = (splitmix_next(&mut state) as usize) % n;
            let mut i1 = (splitmix_next(&mut state) as usize) % n;
            if i1 == i0 {
                i1 = (i1 + 1) % n;
            }
            let mut i2 = (splitmix_next(&mut state) as usize) % n;
            while i2 == i0 || i2 == i1 {
                i2 = (i2 + 1) % n;
            }
            if let Some(inliers) = eval_triplet(i0, i1, i2) {
                if inliers > max_inliers_seen {
                    max_inliers_seen = inliers;
                    let w = (max_inliers_seen as f64) * inv_n;
                    let w3 = w * w * w;
                    if w3 >= 0.9999 {
                        max_iters = MIN_ITERS;
                    } else if w3 > 1e-6 {
                        let denom = libm::log(1.0 - w3);
                        if denom < -1e-12 {
                            let needed = (LOG_ONE_MINUS_P / denom) as usize + 1;
                            max_iters = max_iters.min(needed.clamp(MIN_ITERS, MAX_ITERS));
                        }
                    }
                }
            }
        }
    }

    best_model
}

#[inline]
fn circumcircle_2d(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> Option<(f64, f64, f64)> {
    let bx = p1[0] - p0[0];
    let by = p1[1] - p0[1];
    let cx = p2[0] - p0[0];
    let cy = p2[1] - p0[1];
    let denom = 2.0 * (bx * cy - by * cx);
    if denom.abs() < 1e-10 {
        return None;
    }
    let inv_denom = 1.0 / denom;
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let ux = (cy * b2 - by * c2) * inv_denom;
    let uy = (bx * c2 - cx * b2) * inv_denom;
    let r = sqrt_f64(ux * ux + uy * uy);
    Some((p0[0] + ux, p0[1] + uy, r))
}

/// Exact `f64` Taubin (1991) algebraic circle fit via Newton root-finding.
fn taubin_circle_fit(pts: &[[f64; 2]]) -> Option<(f64, f64, f64)> {
    let n = pts.len();
    if n < 3 {
        return None;
    }
    let inv_n = 1.0 / (n as f64);

    let mut mean_x = 0.0f64;
    let mut mean_y = 0.0f64;
    for &p in pts {
        mean_x += p[0];
        mean_y += p[1];
    }
    mean_x *= inv_n;
    mean_y *= inv_n;

    let mut mxx = 0.0f64;
    let mut myy = 0.0f64;
    let mut mxy = 0.0f64;
    let mut mxz = 0.0f64;
    let mut myz = 0.0f64;
    let mut mzz = 0.0f64;

    for &p in pts {
        let u = p[0] - mean_x;
        let v = p[1] - mean_y;
        let z = u * u + v * v;
        mxx += u * u;
        myy += v * v;
        mxy += u * v;
        mxz += u * z;
        myz += v * z;
        mzz += z * z;
    }

    mxx *= inv_n;
    myy *= inv_n;
    mxy *= inv_n;
    mxz *= inv_n;
    myz *= inv_n;
    mzz *= inv_n;

    let mz = mxx + myy;
    let cov_xy = mxx * myy - mxy * mxy;
    let var_z = mzz - mz * mz;

    let a3 = 4.0 * mz;
    let a2 = -3.0 * mz * mz - mzz;
    let a1 = var_z * mz + 4.0 * cov_xy * mz - mxz * mxz - myz * myz;
    let a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var_z * cov_xy;
    let a22 = a2 + a2;
    let a33 = a3 + a3 + a3;

    let mut x = 0.0f64;
    let mut y = a0;
    for _ in 0..20 {
        let dy = a1 + x * (a22 + a33 * x);
        if dy.abs() < 1e-30 {
            break;
        }
        let x_new = x - y / dy;
        if !x_new.is_finite() {
            break;
        }
        let y_new = a0 + x_new * (a1 + x_new * (a2 + x_new * a3));
        if y_new.abs() >= y.abs() {
            break;
        }
        let delta = (x_new - x).abs();
        x = x_new;
        y = y_new;
        if delta < 1e-14 {
            break;
        }
    }

    let det = x * x - x * mz + cov_xy;
    if det.abs() < 1e-20 || !det.is_finite() {
        return None;
    }
    let uc = (mxz * (myy - x) - myz * mxy) / (2.0 * det);
    let vc = (myz * (mxx - x) - mxz * mxy) / (2.0 * det);
    let r2 = uc * uc + vc * vc + mz;
    if r2 <= 0.0 || !r2.is_finite() {
        return None;
    }
    Some((uc + mean_x, vc + mean_y, sqrt_f64(r2)))
}

/// Damped geometric Gauss-Newton refinement minimizing radial SSE `sum (||p_i - c|| - r)^2`.
fn refine_circle_geometric(
    pts: &[[f64; 2]],
    mut cx: f64,
    mut cy: f64,
    mut r: f64,
) -> (f64, f64, f64) {
    let mut sse = circle_radial_sse(pts, cx, cy, r);
    let mut lambda = 1e-4_f64;

    for _ in 0..6 {
        let mut h00 = 0.0f64;
        let mut h01 = 0.0f64;
        let mut h02 = 0.0f64;
        let mut h11 = 0.0f64;
        let mut h12 = 0.0f64;
        let mut h22 = 0.0f64;
        let mut g0 = 0.0f64;
        let mut g1 = 0.0f64;
        let mut g2 = 0.0f64;

        for &p in pts {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            let d = sqrt_f64(dx * dx + dy * dy);
            if d < 1e-12 {
                continue;
            }
            let inv_d = 1.0 / d;
            // Residual e_i = d - r; Jacobian de_i/d(cx, cy, r) = [-dx/d, -dy/d, -1]
            let j0 = -dx * inv_d;
            let j1 = -dy * inv_d;
            let res = d - r;
            h00 += j0 * j0;
            h01 += j0 * j1;
            h02 -= j0;
            h11 += j1 * j1;
            h12 -= j1;
            h22 += 1.0;
            g0 -= j0 * res;
            g1 -= j1 * res;
            g2 += res;
        }

        h00 += lambda * h00.abs().max(1e-6);
        h11 += lambda * h11.abs().max(1e-6);
        h22 += lambda * h22.abs().max(1e-6);

        let Some(inv_h) = invert_sym_3x3_packed(h00, h01, h02, h11, h12, h22) else {
            break;
        };
        let step0 = inv_h[0] * g0 + inv_h[1] * g1 + inv_h[2] * g2;
        let step1 = inv_h[1] * g0 + inv_h[3] * g1 + inv_h[4] * g2;
        let step2 = inv_h[2] * g0 + inv_h[4] * g1 + inv_h[5] * g2;

        let ncx = cx + step0;
        let ncy = cy + step1;
        let nr = r + step2;
        if !ncx.is_finite() || !ncy.is_finite() || !nr.is_finite() || nr <= 1e-4 {
            lambda *= 10.0;
            continue;
        }

        let new_sse = circle_radial_sse(pts, ncx, ncy, nr);
        if new_sse <= sse {
            cx = ncx;
            cy = ncy;
            r = nr;
            sse = new_sse;
            lambda = (lambda * 0.3).max(1e-7);
            if step0 * step0 + step1 * step1 + step2 * step2 < 1e-18 {
                break;
            }
        } else {
            lambda *= 10.0;
        }
    }

    (cx, cy, r)
}

#[inline]
fn circle_radial_sse(pts: &[[f64; 2]], cx: f64, cy: f64, r: f64) -> f64 {
    let mut sse = 0.0f64;
    for &p in pts {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let e = sqrt_f64(dx * dx + dy * dy) - r;
        sse += e * e;
    }
    sse
}

fn compute_arc_span(angles: &mut [f64]) -> f64 {
    if angles.len() < 2 {
        return 0.0;
    }
    angles.sort_unstable_by(f64::total_cmp);
    let mut max_gap = 0.0f64;
    for w in angles.windows(2) {
        let gap = w[1] - w[0];
        if gap > max_gap {
            max_gap = gap;
        }
    }
    let wrap_gap = TAU - (angles[angles.len() - 1] - angles[0]);
    if wrap_gap > max_gap {
        max_gap = wrap_gap;
    }
    (TAU - max_gap).clamp(0.0, TAU)
}

// ---------------------------------------------------------------------------
// Small pure-Rust linear algebra & utility helpers
// ---------------------------------------------------------------------------

#[inline]
fn splitmix_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn median_f64_inplace(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    debug_assert!(n > 0);
    let mid = n / 2;
    vals.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        vals[mid]
    } else {
        let upper = vals[mid];
        let lower = vals[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |acc, v| if v > acc { v } else { acc });
        0.5 * (lower + upper)
    }
}

/// Compute `median(sqrt(vals))` with only 1–2 `sqrt` calls instead of `N`.
fn median_sqrt_f64_inplace(vals_sq: &mut [f64]) -> f64 {
    let n = vals_sq.len();
    debug_assert!(n > 0);
    let mid = n / 2;
    vals_sq.select_nth_unstable_by(mid, f64::total_cmp);
    if n % 2 == 1 {
        sqrt_f64(vals_sq[mid])
    } else {
        let upper = sqrt_f64(vals_sq[mid]);
        let lower_sq = vals_sq[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, |acc, v| if v > acc { v } else { acc });
        0.5 * (sqrt_f64(lower_sq) + upper)
    }
}

#[inline]
fn vec3_f32_to_f64(v: [f32; 3]) -> [f64; 3] {
    [v[0] as f64, v[1] as f64, v[2] as f64]
}

#[inline]
fn mat3_f32_to_f64(m: &[[f32; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0] as f64, m[0][1] as f64, m[0][2] as f64],
        [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64],
        [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64],
    ]
}

#[inline]
fn mat3_f64_to_f32(m: &[[f64; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ]
}

#[inline]
fn vec3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_normalize(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = sqrt_f64(vec3_dot(a, a));
    if !n.is_finite() || n < 1e-15 {
        None
    } else {
        Some([a[0] / n, a[1] / n, a[2] / n])
    }
}

#[inline]
fn mat3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn mat3_transpose(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline]
fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}
