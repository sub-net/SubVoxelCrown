//! Fast GICP rigid registration and cylindrical trunk caliper estimation (`arxiv:2507.01912`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` implementation using
//! right-handed metric Z-up coordinates (`+X` East, `+Y` North, `+Z` Up, units in metres).

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use crate::error::Error;
use crate::math::{atan2_f64, cbrt_f32, floor_f64, sin_cos_f64, sqrt_f32, sqrt_f64};
use crate::simd::{dist_sq_soa, min_dist_sq_soa};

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
    /// Unit surface normal (or `[0.0; 3]` for degenerate local neighborhoods).
    n: [f32; 3],
}

/// Compact L1-resident match record for LM backtracking (`20` bytes/match).
///
/// Stores the strictly non-negative orthogonal-basis weights `(alpha, kp, km)` of
/// `w * M = alpha * I + kp * (u + v)(u + v)^T + km * (u - v)(u - v)^T`, avoiding
/// both 3x3 matrix storage and catastrophic cancellation in `f32`.
#[derive(Clone, Copy)]
struct GicpMatch {
    src_idx: u32,
    dst_idx: u32,
    alpha: f32,
    kp: f32,
    km: f32,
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
    /// Compact Rank-2 correspondence records (`20` bytes/match, L1-resident).
    matches: Vec<GicpMatch>,
    /// Rotated source unit normals `v = R * n_A` cached per source point for LM cost evaluation.
    src_rot_n: Vec<[f32; 3]>,
    /// Scratch buffer for median squared distance calculation.
    d2_scratch: Vec<f64>,
    /// Scratch buffer for final point-to-plane residuals.
    p2pl_scratch: Vec<f64>,
    /// Previous iteration's nearest neighbor in `dst` per source point for warm-started NN search.
    prev_nn: Vec<u32>,
}

impl GicpScratch {
    fn with_capacity(n: usize) -> Self {
        Self {
            raw_pairs: Vec::with_capacity(n),
            matches: Vec::with_capacity(n),
            src_rot_n: vec![[0.0f32; 3]; n],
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

    // Center destination cloud into f32 relative to dst_mean with tight f32 bounding box.
    let mut dst_centered = Vec::with_capacity(dst.len());
    let mut dst_bmin = [f32::INFINITY; 3];
    let mut dst_bmax = [f32::NEG_INFINITY; 3];
    for p in dst {
        let fx = ((p[0] as f64) - dst_mean[0]) as f32;
        let fy = ((p[1] as f64) - dst_mean[1]) as f32;
        let fz = ((p[2] as f64) - dst_mean[2]) as f32;
        if fx < dst_bmin[0] {
            dst_bmin[0] = fx;
        }
        if fx > dst_bmax[0] {
            dst_bmax[0] = fx;
        }
        if fy < dst_bmin[1] {
            dst_bmin[1] = fy;
        }
        if fy > dst_bmax[1] {
            dst_bmax[1] = fy;
        }
        if fz < dst_bmin[2] {
            dst_bmin[2] = fz;
        }
        if fz > dst_bmax[2] {
            dst_bmax[2] = fz;
        }
        dst_centered.push([fx, fy, fz]);
    }

    let k_src = cfg.k_neighbors.min(src.len());
    let k_dst = cfg.k_neighbors.min(dst.len());

    // Build spatial grid on src (produces spatially ordered src points + unit normals)
    // without building any BVH for src.
    let src_pn = build_point_normals_from_grid(&src_centered, src_bmin, src_bmax, k_src);
    drop(src_centered);

    // Build spatial grid on dst and retain it for O(1) cell + pruned 3x3x3 1-NN queries.
    // A fallback SoA BVH is built lazily only if any query exceeds the 3x3x3 safe radius.
    let dst_grid = SpatialGrid3::build_from_aos(&dst_centered, dst_bmin, dst_bmax, k_dst);
    drop(dst_centered);
    let dst_normals = dst_grid.compute_unit_normals(k_dst);
    let mut dst_pn = Vec::with_capacity(dst_grid.xs.len());
    for i in 0..dst_grid.xs.len() {
        dst_pn.push(PointNormal {
            p: [dst_grid.xs[i], dst_grid.ys[i], dst_grid.zs[i]],
            n: dst_normals[i],
        });
    }
    drop(dst_normals);
    let mut dst_tree: Option<Bvh3> = None;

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
        &dst_grid,
        &mut dst_tree,
        rot0,
        trans0,
        cfg,
        &mut scratch,
    );

    // When starting from identity on thin cylindrical structures shifted by more than one
    // diameter, unoriented plane-to-plane GICP can hit an external-tangency local minimum.
    // Gate fallback on convergence, median point-to-plane distance (> 5 mm catches tangency
    // traps cleanly while staying ~2.5 mm on converged partial-overlap scans), and median
    // Euclidean distance (> 20 mm), reusing the already-built grid, lazy BVH, normals, and scratch.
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
                &dst_grid,
                &mut dst_tree,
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

/// Exact Sherman-Morrison-Woodbury Rank-2 inverse coefficients for
/// `C_comb = 2I - s(u u^T + v v^T)`, where `s = 1 - eps` and `||u||, ||v|| in {0, 1}`.
///
/// Returns `(alpha, kp, km)` for `w * C_comb^{-1}` in its orthogonal eigenbasis:
/// `w * M = alpha * I + kp * (u + v)(u + v)^T + km * (u - v)(u - v)^T`,
/// equivalently `0.5 * w * I + w * a * (u u^T + v v^T) + w * b * (u v^T + v u^T)`
/// with `a = (kp + km) / w = 0.5 * s * (2 - s) / ((2 - s)^2 - (s * c)^2)` and
/// `b = (kp - km) / w = 0.5 * s^2 * c / ((2 - s)^2 - (s * c)^2)`.
///
/// Automatically exact when either or both normals are degenerate (`[0, 0, 0]`, so `c = 0`),
/// and guarantees `kp >= 0, km >= 0` with zero catastrophic cancellation for any `eps in (0, 1]`.
#[inline(always)]
fn smw_rank2_weights(c: f64, eps: f64, quarter_s: f64, w: f64) -> (f64, f64, f64) {
    let cc = c.clamp(-1.0, 1.0);
    // Cancellation-free identities:
    //   (1 + eps) - (1 - eps) * c = (1 - c) + eps * (1 + c)
    //   (1 + eps) + (1 - eps) * c = (1 + c) + eps * (1 - c)
    let one_m_c = 1.0 - cc;
    let one_p_c = 1.0 + cc;
    let d_plus = one_m_c + eps * one_p_c;
    let d_minus = one_p_c + eps * one_m_c;
    let inv_prod = (quarter_s * w) / (d_plus * d_minus);
    (0.5 * w, inv_prod * d_minus, inv_prod * d_plus)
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
    eps: f64,
    quarter_s: f64,
    h: &mut [[f64; 6]; 6],
    g: &mut [f64; 6],
    cost_before: &mut f64,
    matches: &mut Vec<GicpMatch>,
    src_rot_n: &mut [[f32; 3]],
) {
    // u = n_B (unit or zero), v = R * n_A (unit or zero).
    let ux = dst_n[0] as f64;
    let uy = dst_n[1] as f64;
    let uz = dst_n[2] as f64;

    let snx = src_n[0] as f64;
    let sny = src_n[1] as f64;
    let snz = src_n[2] as f64;
    let vx = rot[0][0] * snx + rot[0][1] * sny + rot[0][2] * snz;
    let vy = rot[1][0] * snx + rot[1][1] * sny + rot[1][2] * snz;
    let vz = rot[2][0] * snx + rot[2][1] * sny + rot[2][2] * snz;
    src_rot_n[i as usize] = [vx as f32, vy as f32, vz as f32];

    let c = ux * vx + uy * vy + uz * vz;
    let w = if d2 > huber_delta_sq {
        huber_delta / sqrt_f64(d2)
    } else {
        1.0
    };
    let (alpha, kp, km) = smw_rank2_weights(c, eps, quarter_s, w);

    matches.push(GicpMatch {
        src_idx: i,
        dst_idx: j,
        alpha: alpha as f32,
        kp: kp as f32,
        km: km as f32,
    });

    // Orthogonal basis ep = u + v, em = u - v.
    let epx = ux + vx;
    let epy = uy + vy;
    let epz = uz + vz;
    let emx = ux - vx;
    let emy = uy - vy;
    let emz = uz - vz;

    // wMr = (w * M) * r = alpha * r + (kp * (ep . r)) * ep + (km * (em . r)) * em.
    let epr = epx * rx + epy * ry + epz * rz;
    let emr = emx * rx + emy * ry + emz * rz;
    let kp_epr = kp * epr;
    let km_emr = km * emr;
    let wmr_x = alpha * rx + kp_epr * epx + km_emr * emx;
    let wmr_y = alpha * ry + kp_epr * epy + km_emr * emy;
    let wmr_z = alpha * rz + kp_epr * epz + km_emr * emz;

    // Cost = r^T (w * M) r (all terms strictly non-negative).
    *cost_before += alpha * d2 + kp_epr * epr + km_emr * emr;

    let qx = q[0];
    let qy = q[1];
    let qz = q[2];

    // g = J^T * wMr = [q x wMr, wMr].
    g[0] += qy * wmr_z - qz * wmr_y;
    g[1] += qz * wmr_x - qx * wmr_z;
    g[2] += qx * wmr_y - qy * wmr_x;
    g[3] += wmr_x;
    g[4] += wmr_y;
    g[5] += wmr_z;

    // Reconstruct symmetric wM = alpha * I + (kp * ep) * ep^T + (km * em) * em^T.
    let kpx = kp * epx;
    let kpy = kp * epy;
    let kpz = kp * epz;
    let kmx = km * emx;
    let kmy = km * emy;
    let kmz = km * emz;

    let wm00 = alpha + epx * kpx + emx * kmx;
    let wm01 = epx * kpy + emx * kmy;
    let wm02 = epx * kpz + emx * kmz;
    let wm11 = alpha + epy * kpy + emy * kmy;
    let wm12 = epy * kpz + emy * kmz;
    let wm22 = alpha + epz * kpz + emz * kmz;

    // Lower-right 3x3 block: H_vv += wM.
    h[3][3] += wm00;
    h[3][4] += wm01;
    h[3][5] += wm02;
    h[4][4] += wm11;
    h[4][5] += wm12;
    h[5][5] += wm22;

    // Upper-right 3x3 block: B = H_wv = [q]_x * wM.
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

    // Upper-left 3x3 symmetric block: H_ww = B * (-[q]_x).
    h[0][0] += b02 * qy - b01 * qz;
    h[0][1] += b00 * qz - b02 * qx;
    h[0][2] += b01 * qx - b00 * qy;
    h[1][1] += b10 * qz - b12 * qx;
    h[1][2] += b11 * qx - b10 * qy;
    h[2][2] += b21 * qx - b20 * qy;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn query_dst_nearest(
    dst_grid: &SpatialGrid3,
    dst_tree: &mut Option<Bvh3>,
    qx: f32,
    qy: f32,
    qz: f32,
    max_dist_sq: f32,
    hint: u32,
    bvh_stack: &mut [(u32, f32); 32],
) -> Option<u32> {
    match dst_grid.nearest_hinted(qx, qy, qz, max_dist_sq, hint) {
        GridNearest::Exact(res) => res,
        GridNearest::NeedFallback { best_pos, best_d2 } => {
            let tree = dst_tree.get_or_insert_with(|| {
                Bvh3::build_from_soa(&dst_grid.xs, &dst_grid.ys, &dst_grid.zs)
            });
            tree.nearest_with_bound(qx, qy, qz, best_d2, best_pos, bvh_stack)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gicp_centered(
    src_pn: &[PointNormal],
    dst_pn: &[PointNormal],
    dst_grid: &SpatialGrid3,
    dst_tree: &mut Option<Bvh3>,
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
    let eps = cfg.epsilon as f64;
    let quarter_s = 0.25 * (1.0 - eps).max(0.0);

    let mut lambda = 1e-4_f64;
    let mut converged = false;
    let mut iterations = 0usize;
    let mut prev_huber_clamped = false;
    scratch.prev_nn.fill(BVH_NONE);
    let mut bvh_stack = [(0u32, 0.0f32); 32];

    for iter in 0..cfg.max_iterations {
        iterations = iter + 1;
        scratch.matches.clear();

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
                if let Some(j) = query_dst_nearest(
                    dst_grid,
                    dst_tree,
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
                            eps,
                            quarter_s,
                            &mut h,
                            &mut g,
                            &mut cost_before,
                            &mut scratch.matches,
                            &mut scratch.src_rot_n,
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
                if let Some(j) = query_dst_nearest(
                    dst_grid,
                    dst_tree,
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
                    eps,
                    quarter_s,
                    &mut h,
                    &mut g,
                    &mut cost_before,
                    &mut scratch.matches,
                    &mut scratch.src_rot_n,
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
            for m in &scratch.matches {
                let si = m.src_idx as usize;
                let sp = src_pn[si].p;
                let dpn = dst_pn[m.dst_idx as usize];
                let q = vec3_add(mat3_vec(&r_cand, vec3_f32_to_f64(sp)), t_cand);
                let rx = (dpn.p[0] as f64) - q[0];
                let ry = (dpn.p[1] as f64) - q[1];
                let rz = (dpn.p[2] as f64) - q[2];
                let v = scratch.src_rot_n[si];
                let u = dpn.n;
                let ur = (u[0] as f64) * rx + (u[1] as f64) * ry + (u[2] as f64) * rz;
                let vr = (v[0] as f64) * rx + (v[1] as f64) * ry + (v[2] as f64) * rz;
                let epr = ur + vr;
                let emr = ur - vr;
                let d2 = rx * rx + ry * ry + rz * rz;
                cost_after += (m.alpha as f64) * d2
                    + (m.kp as f64) * epr * epr
                    + (m.km as f64) * emr * emr;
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
    // to avoid a redundant full-cloud NN pass.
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
            if let Some(j) = query_dst_nearest(
                dst_grid,
                dst_tree,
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
    /// Index of each leaf point back into the owning `SpatialGrid3` / `dst_pn` order.
    grid_idx: Vec<u32>,
}

impl Bvh3 {
    /// Lazily build a tight-AABB SoA `f32` fallback BVH over already-centered `SpatialGrid3`
    /// coordinates, carrying each point's original grid index.
    fn build_from_soa(src_xs: &[f32], src_ys: &[f32], src_zs: &[f32]) -> Self {
        let n = src_xs.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                xs: Vec::new(),
                ys: Vec::new(),
                zs: Vec::new(),
                grid_idx: Vec::new(),
            };
        }

        let mut entries: Vec<([f32; 3], u32)> = Vec::with_capacity(n);
        for i in 0..n {
            entries.push(([src_xs[i], src_ys[i], src_zs[i]], i as u32));
        }

        let est_nodes = (2 * (n / BVH_LEAF_SIZE.max(1)) + 8).max(4);
        let mut nodes = Vec::with_capacity(est_nodes);
        Self::build_rec(&mut entries, 0, 0, &mut nodes);

        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        let mut zs = Vec::with_capacity(n);
        let mut grid_idx = Vec::with_capacity(n);
        for (p, idx) in entries {
            xs.push(p[0]);
            ys.push(p[1]);
            zs.push(p[2]);
            grid_idx.push(idx);
        }

        Self {
            nodes,
            xs,
            ys,
            zs,
            grid_idx,
        }
    }

    fn build_rec(
        entries: &mut [([f32; 3], u32)],
        base_offset: u32,
        depth: usize,
        nodes: &mut Vec<BvhNode>,
    ) {
        let len = entries.len();
        let first = entries[0].0;
        let mut min_p = first;
        let mut max_p = first;
        for &(p, _) in &entries[1..] {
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

        let mid = if depth < 20 {
            let pivot = 0.5 * (min_p[axis] + max_p[axis]);
            let mut left = 0usize;
            let mut right = len;
            while left < right {
                if entries[left].0[axis] <= pivot {
                    left += 1;
                } else {
                    right -= 1;
                    entries.swap(left, right);
                }
            }
            if left == 0 || left == len {
                let m = len / 2;
                entries.select_nth_unstable_by(m, |a, b| a.0[axis].total_cmp(&b.0[axis]));
                m
            } else {
                left
            }
        } else {
            let m = len / 2;
            entries.select_nth_unstable_by(m, |a, b| a.0[axis].total_cmp(&b.0[axis]));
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

    /// Bounded 1-NN fallback search pre-seeded with `(init_best_pos, init_best_d2)` from
    /// `SpatialGrid3`, returning the exact `dst_grid` index.
    #[inline]
    fn nearest_with_bound(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        init_best_d2: f32,
        init_best_pos: u32,
        stack: &mut [(u32, f32); 32],
    ) -> Option<u32> {
        if self.nodes.is_empty() {
            return if init_best_pos == BVH_NONE {
                None
            } else {
                Some(init_best_pos)
            };
        }

        let mut best_pos = init_best_pos;
        let mut best_d2 = init_best_d2;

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
                let count = node.count as usize;
                let end = start + count;
                if count >= 8 {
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
                        best_pos = self.grid_idx[start + local_idx];
                    }
                } else {
                    for idx in start..end {
                        let dx = self.xs[idx] - qx;
                        let dy = self.ys[idx] - qy;
                        let dz = self.zs[idx] - qz;
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_pos = self.grid_idx[idx];
                        }
                    }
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
// Uniform 3D Spatial Grid for Exact k-NN Normals and O(1)+3x3x3 1-NN Search
// ---------------------------------------------------------------------------

/// 26 neighbor offsets in a 3x3x3 grid ordered by Manhattan distance:
/// 6 faces first, then 12 edges, then 8 corners.
const NBR_OFFSETS_26: [(i8, i8, i8); 26] = [
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
    (-1, -1, 0),
    (1, -1, 0),
    (-1, 1, 0),
    (1, 1, 0),
    (-1, 0, -1),
    (1, 0, -1),
    (-1, 0, 1),
    (1, 0, 1),
    (0, -1, -1),
    (0, 1, -1),
    (0, -1, 1),
    (0, 1, 1),
    (-1, -1, -1),
    (1, -1, -1),
    (-1, 1, -1),
    (1, 1, -1),
    (-1, -1, 1),
    (1, -1, 1),
    (-1, 1, 1),
    (1, 1, 1),
];

enum GridNearest {
    Exact(Option<u32>),
    NeedFallback { best_pos: u32, best_d2: f32 },
}

struct SpatialGrid3 {
    bmin: [f32; 3],
    bmax: [f32; 3],
    h: f32,
    inv_h: f32,
    nx: usize,
    ny: usize,
    nz: usize,
    offsets: Vec<u32>,
    xs: Vec<f32>,
    ys: Vec<f32>,
    zs: Vec<f32>,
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

        for &p in pts {
            let cx = (((p[0] - bmin[0]) * inv_h).max(0.0) as usize).min(nx - 1);
            let cy = (((p[1] - bmin[1]) * inv_h).max(0.0) as usize).min(ny - 1);
            let cz = (((p[2] - bmin[2]) * inv_h).max(0.0) as usize).min(nz - 1);
            let cell = (cz * ny + cy) * nx + cx;
            let dst = cursors[cell] as usize;
            cursors[cell] = (dst + 1) as u32;
            xs[dst] = p[0];
            ys[dst] = p[1];
            zs[dst] = p[2];
        }

        Self {
            bmin,
            bmax,
            h,
            inv_h,
            nx,
            ny,
            nz,
            offsets,
            xs,
            ys,
            zs,
        }
    }

    #[inline(always)]
    fn scan_cell_nearest(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        cell: usize,
        best_pos: &mut u32,
        best_d2: &mut f32,
    ) {
        let s = self.offsets[cell] as usize;
        let e = self.offsets[cell + 1] as usize;
        let len = e - s;
        if len == 0 {
            return;
        }
        if len >= 8 {
            let (d2, local_idx) = min_dist_sq_soa(
                qx,
                qy,
                qz,
                &self.xs[s..e],
                &self.ys[s..e],
                &self.zs[s..e],
            );
            if d2 < *best_d2 {
                *best_d2 = d2;
                *best_pos = (s + local_idx) as u32;
            }
        } else {
            let mut bd2 = *best_d2;
            let mut bp = *best_pos;
            for idx in s..e {
                let dx = self.xs[idx] - qx;
                let dy = self.ys[idx] - qy;
                let dz = self.zs[idx] - qz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < bd2 {
                    bd2 = d2;
                    bp = idx as u32;
                }
            }
            *best_d2 = bd2;
            *best_pos = bp;
        }
    }

    /// Hint-accelerated O(1) cell + wall-pruned 3x3x3 exact 1-NN search.
    ///
    /// Returns `GridNearest::Exact` whenever the global nearest neighbor is certified within
    /// the cell or 3x3x3 neighborhood (true for >98% of converged GICP queries), and
    /// `GridNearest::NeedFallback` with the tightened `(best_pos, best_d2)` otherwise.
    #[inline]
    fn nearest_hinted(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        max_dist_sq: f32,
        hint_pos: u32,
    ) -> GridNearest {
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

        if qx < self.bmin[0]
            || qx > self.bmax[0]
            || qy < self.bmin[1]
            || qy > self.bmax[1]
            || qz < self.bmin[2]
            || qz > self.bmax[2]
        {
            if aabb_dist_sq(qx, qy, qz, &self.bmin, &self.bmax) >= best_d2 {
                return GridNearest::Exact(if best_pos == BVH_NONE {
                    None
                } else {
                    Some(best_pos)
                });
            }
            return GridNearest::NeedFallback { best_pos, best_d2 };
        }

        let cx = (((qx - self.bmin[0]) * self.inv_h) as usize).min(self.nx - 1);
        let cy = (((qy - self.bmin[1]) * self.inv_h) as usize).min(self.ny - 1);
        let cz = (((qz - self.bmin[2]) * self.inv_h) as usize).min(self.nz - 1);

        // Scan query's own cell first.
        let own_cell = (cz * self.ny + cy) * self.nx + cx;
        self.scan_cell_nearest(qx, qy, qz, own_cell, &mut best_pos, &mut best_d2);

        // Conservative distances to own cell walls (guarding f32 cell-boundary rounding).
        let h = self.h;
        let eps_wall = 1e-5 * h;
        let dx_lo = if cx == 0 {
            f32::INFINITY
        } else {
            ((qx - (self.bmin[0] + (cx as f32) * h)) - eps_wall).max(0.0)
        };
        let dx_hi = if cx + 1 >= self.nx {
            f32::INFINITY
        } else {
            (((self.bmin[0] + ((cx + 1) as f32) * h) - qx) - eps_wall).max(0.0)
        };
        let dy_lo = if cy == 0 {
            f32::INFINITY
        } else {
            ((qy - (self.bmin[1] + (cy as f32) * h)) - eps_wall).max(0.0)
        };
        let dy_hi = if cy + 1 >= self.ny {
            f32::INFINITY
        } else {
            (((self.bmin[1] + ((cy + 1) as f32) * h) - qy) - eps_wall).max(0.0)
        };
        let dz_lo = if cz == 0 {
            f32::INFINITY
        } else {
            ((qz - (self.bmin[2] + (cz as f32) * h)) - eps_wall).max(0.0)
        };
        let dz_hi = if cz + 1 >= self.nz {
            f32::INFINITY
        } else {
            (((self.bmin[2] + ((cz + 1) as f32) * h) - qz) - eps_wall).max(0.0)
        };

        let min_own = dx_lo
            .min(dx_hi)
            .min(dy_lo)
            .min(dy_hi)
            .min(dz_lo)
            .min(dz_hi);
        if !min_own.is_finite() || best_d2 <= min_own * min_own {
            return GridNearest::Exact(if best_pos == BVH_NONE {
                None
            } else {
                Some(best_pos)
            });
        }

        // Wall-pruned 3x3x3 scan.
        let dx_lo2 = dx_lo * dx_lo;
        let dx_hi2 = dx_hi * dx_hi;
        let dy_lo2 = dy_lo * dy_lo;
        let dy_hi2 = dy_hi * dy_hi;
        let dz_lo2 = dz_lo * dz_lo;
        let dz_hi2 = dz_hi * dz_hi;

        let x_lo = cx.saturating_sub(1);
        let x_hi = (cx + 1).min(self.nx - 1);
        let y_lo = cy.saturating_sub(1);
        let y_hi = (cy + 1).min(self.ny - 1);
        let z_lo = cz.saturating_sub(1);
        let z_hi = (cz + 1).min(self.nz - 1);

        for zz in z_lo..=z_hi {
            let lbz = if zz < cz {
                dz_lo2
            } else if zz > cz {
                dz_hi2
            } else {
                0.0
            };
            if lbz >= best_d2 {
                continue;
            }
            let z_off = zz * self.ny;
            for yy in y_lo..=y_hi {
                let lbyz = lbz
                    + if yy < cy {
                        dy_lo2
                    } else if yy > cy {
                        dy_hi2
                    } else {
                        0.0
                    };
                if lbyz >= best_d2 {
                    continue;
                }
                let rb = (z_off + yy) * self.nx;
                for xx in x_lo..=x_hi {
                    if xx == cx && yy == cy && zz == cz {
                        continue;
                    }
                    let lb = lbyz
                        + if xx < cx {
                            dx_lo2
                        } else if xx > cx {
                            dx_hi2
                        } else {
                            0.0
                        };
                    if lb >= best_d2 {
                        continue;
                    }
                    self.scan_cell_nearest(qx, qy, qz, rb + xx, &mut best_pos, &mut best_d2);
                }
            }
        }

        // Certify against the outer 3x3x3 boundary.
        let h_safe = h - eps_wall;
        let rx_lo = if cx <= 1 { f32::INFINITY } else { dx_lo + h_safe };
        let rx_hi = if cx + 2 >= self.nx {
            f32::INFINITY
        } else {
            dx_hi + h_safe
        };
        let ry_lo = if cy <= 1 { f32::INFINITY } else { dy_lo + h_safe };
        let ry_hi = if cy + 2 >= self.ny {
            f32::INFINITY
        } else {
            dy_hi + h_safe
        };
        let rz_lo = if cz <= 1 { f32::INFINITY } else { dz_lo + h_safe };
        let rz_hi = if cz + 2 >= self.nz {
            f32::INFINITY
        } else {
            dz_hi + h_safe
        };
        let r_outer = rx_lo
            .min(rx_hi)
            .min(ry_lo)
            .min(ry_hi)
            .min(rz_lo)
            .min(rz_hi);
        if !r_outer.is_finite() || best_d2 <= r_outer * r_outer {
            GridNearest::Exact(if best_pos == BVH_NONE {
                None
            } else {
                Some(best_pos)
            })
        } else {
            GridNearest::NeedFallback { best_pos, best_d2 }
        }
    }

    /// Compute exact k-NN unit surface normals in grid order using per-cell 3D wall pruning
    /// (center cell first, then Manhattan-ordered non-empty neighbors) and fast `f32` eigen-solve.
    fn compute_unit_normals(&self, k: usize) -> Vec<[f32; 3]> {
        let n = self.xs.len();
        let mut normals = vec![[0.0f32; 3]; n];
        if n < 3 || k < 3 {
            return normals;
        }

        if n <= k {
            let all_idxs: Vec<u32> = (0..n as u32).collect();
            let norm = unit_normal_from_neighbors_soa(
                &self.xs,
                &self.ys,
                &self.zs,
                self.xs[0],
                self.ys[0],
                self.zs[0],
                &all_idxs,
            );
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
        // Pre-collected non-empty 3x3x3 neighbor cells: `(start, end, ix, iy, iz)` with `ix,iy,iz in 0..=2`.
        let mut nbrs1 = [(0u32, 0u32, 1u8, 1u8, 1u8); 26];

        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let h = self.h;
        let eps_wall = 1e-5 * h;
        let h_safe = h - eps_wall;
        let bmin = self.bmin;

        for cz in 0..nz {
            let z_cell_lo = bmin[2] + (cz as f32) * h;
            let z_cell_hi = bmin[2] + ((cz + 1) as f32) * h;

            for cy in 0..ny {
                let y_cell_lo = bmin[1] + (cy as f32) * h;
                let y_cell_hi = bmin[1] + ((cy + 1) as f32) * h;

                let row_base = (cz * ny + cy) * nx;
                for cx in 0..nx {
                    let cell = row_base + cx;
                    let c_start = self.offsets[cell] as usize;
                    let c_end = self.offsets[cell + 1] as usize;
                    if c_start == c_end {
                        continue;
                    }

                    let x_cell_lo = bmin[0] + (cx as f32) * h;
                    let x_cell_hi = bmin[0] + ((cx + 1) as f32) * h;

                    // Pre-collect non-empty 3x3x3 neighbor cells ONCE per occupied cell in
                    // Manhattan order (6 faces, then 12 edges, then 8 corners).
                    let mut n_nbrs1 = 0usize;
                    for &(ox, oy, oz) in &NBR_OFFSETS_26 {
                        let nx_i = (cx as isize) + (ox as isize);
                        let ny_i = (cy as isize) + (oy as isize);
                        let nz_i = (cz as isize) + (oz as isize);
                        if nx_i < 0
                            || nx_i >= (nx as isize)
                            || ny_i < 0
                            || ny_i >= (ny as isize)
                            || nz_i < 0
                            || nz_i >= (nz as isize)
                        {
                            continue;
                        }
                        let ncell = ((nz_i as usize) * ny + (ny_i as usize)) * nx + (nx_i as usize);
                        let s = self.offsets[ncell];
                        let e = self.offsets[ncell + 1];
                        if s < e {
                            nbrs1[n_nbrs1] = (s, e, (ox + 1) as u8, (oy + 1) as u8, (oz + 1) as u8);
                            n_nbrs1 += 1;
                        }
                    }

                    let x_lo1 = cx.saturating_sub(1);
                    let x_hi1 = (cx + 1).min(nx - 1);
                    let y_lo1 = cy.saturating_sub(1);
                    let y_hi1 = (cy + 1).min(ny - 1);
                    let z_lo1 = cz.saturating_sub(1);
                    let z_hi1 = (cz + 1).min(nz - 1);

                    for i in c_start..c_end {
                        let qx = self.xs[i];
                        let qy = self.ys[i];
                        let qz = self.zs[i];

                        // 1. Scan center cell first to tighten worst_d2 immediately.
                        let mut filled = 0usize;
                        let mut worst_d2 = f32::INFINITY;
                        self.scan_cell_into_heap(
                            qx,
                            qy,
                            qz,
                            c_start,
                            c_end,
                            k,
                            &mut filled,
                            &mut worst_d2,
                            idxs_buf,
                            dists_buf,
                            &mut d2_buf,
                        );

                        // Conservative distances to own cell walls (infinity on grid outer edges).
                        let dx_neg = if cx == 0 {
                            f32::INFINITY
                        } else {
                            ((qx - x_cell_lo) - eps_wall).max(0.0)
                        };
                        let dx_pos = if cx + 1 >= nx {
                            f32::INFINITY
                        } else {
                            ((x_cell_hi - qx) - eps_wall).max(0.0)
                        };
                        let dy_neg = if cy == 0 {
                            f32::INFINITY
                        } else {
                            ((qy - y_cell_lo) - eps_wall).max(0.0)
                        };
                        let dy_pos = if cy + 1 >= ny {
                            f32::INFINITY
                        } else {
                            ((y_cell_hi - qy) - eps_wall).max(0.0)
                        };
                        let dz_neg = if cz == 0 {
                            f32::INFINITY
                        } else {
                            ((qz - z_cell_lo) - eps_wall).max(0.0)
                        };
                        let dz_pos = if cz + 1 >= nz {
                            f32::INFINITY
                        } else {
                            ((z_cell_hi - qz) - eps_wall).max(0.0)
                        };

                        let min_own = dx_neg
                            .min(dx_pos)
                            .min(dy_neg)
                            .min(dy_pos)
                            .min(dz_neg)
                            .min(dz_pos);

                        // Own-cell certification fast path: zero neighbor cells touched!
                        if !(filled == k && (!min_own.is_finite() || worst_d2 <= min_own * min_own))
                        {
                            let lb_x = [dx_neg * dx_neg, 0.0, dx_pos * dx_pos];
                            let lb_y = [dy_neg * dy_neg, 0.0, dy_pos * dy_pos];
                            let lb_z = [dz_neg * dz_neg, 0.0, dz_pos * dz_pos];

                            for &(s, e, ix, iy, iz) in &nbrs1[..n_nbrs1] {
                                if filled == k
                                    && lb_x[ix as usize] + lb_y[iy as usize] + lb_z[iz as usize]
                                        >= worst_d2
                                {
                                    continue;
                                }
                                self.scan_cell_into_heap(
                                    qx,
                                    qy,
                                    qz,
                                    s as usize,
                                    e as usize,
                                    k,
                                    &mut filled,
                                    &mut worst_d2,
                                    idxs_buf,
                                    dists_buf,
                                    &mut d2_buf,
                                );
                            }

                            // Certify exactness of 3x3x3 k-NN against outer 3x3x3 boundary.
                            let rx_lo = if cx <= 1 { f32::INFINITY } else { dx_neg + h_safe };
                            let rx_hi = if cx + 2 >= nx {
                                f32::INFINITY
                            } else {
                                dx_pos + h_safe
                            };
                            let ry_lo = if cy <= 1 { f32::INFINITY } else { dy_neg + h_safe };
                            let ry_hi = if cy + 2 >= ny {
                                f32::INFINITY
                            } else {
                                dy_pos + h_safe
                            };
                            let rz_lo = if cz <= 1 { f32::INFINITY } else { dz_neg + h_safe };
                            let rz_hi = if cz + 2 >= nz {
                                f32::INFINITY
                            } else {
                                dz_pos + h_safe
                            };
                            let r_safe1 = rx_lo
                                .min(rx_hi)
                                .min(ry_lo)
                                .min(ry_hi)
                                .min(rz_lo)
                                .min(rz_hi);

                            if !(filled == k
                                && (!r_safe1.is_finite() || worst_d2 <= r_safe1 * r_safe1))
                            {
                                // Expand to Ring 2 (5x5x5 minus 3x3x3) with 3D cell lower-bound pruning.
                                let x_lo2 = cx.saturating_sub(2);
                                let x_hi2 = (cx + 2).min(nx - 1);
                                let y_lo2 = cy.saturating_sub(2);
                                let y_hi2 = (cy + 2).min(ny - 1);
                                let z_lo2 = cz.saturating_sub(2);
                                let z_hi2 = (cz + 2).min(nz - 1);

                                let rx_lo2 = rx_lo * rx_lo;
                                let rx_hi2 = rx_hi * rx_hi;
                                let ry_lo2 = ry_lo * ry_lo;
                                let ry_hi2 = ry_hi * ry_hi;
                                let rz_lo2 = rz_lo * rz_lo;
                                let rz_hi2 = rz_hi * rz_hi;

                                for zz in z_lo2..=z_hi2 {
                                    let lbz = if zz + 2 <= cz {
                                        rz_lo2
                                    } else if zz < cz {
                                        lb_z[0]
                                    } else if zz >= cz + 2 {
                                        rz_hi2
                                    } else if zz > cz {
                                        lb_z[2]
                                    } else {
                                        0.0
                                    };
                                    if filled == k && lbz >= worst_d2 {
                                        continue;
                                    }
                                    let z_off = zz * ny;
                                    let z_in1 = zz >= z_lo1 && zz <= z_hi1;
                                    for yy in y_lo2..=y_hi2 {
                                        let lby = if yy + 2 <= cy {
                                            ry_lo2
                                        } else if yy < cy {
                                            lb_y[0]
                                        } else if yy >= cy + 2 {
                                            ry_hi2
                                        } else if yy > cy {
                                            lb_y[2]
                                        } else {
                                            0.0
                                        };
                                        let lbyz = lbz + lby;
                                        if filled == k && lbyz >= worst_d2 {
                                            continue;
                                        }
                                        let rb = (z_off + yy) * nx;
                                        let y_in1 = yy >= y_lo1 && yy <= y_hi1;
                                        for xx in x_lo2..=x_hi2 {
                                            if z_in1 && y_in1 && xx >= x_lo1 && xx <= x_hi1 {
                                                continue;
                                            }
                                            let s = self.offsets[rb + xx] as usize;
                                            let e = self.offsets[rb + xx + 1] as usize;
                                            if s == e {
                                                continue;
                                            }
                                            if filled == k {
                                                let lbx = if xx + 2 <= cx {
                                                    rx_lo2
                                                } else if xx < cx {
                                                    lb_x[0]
                                                } else if xx >= cx + 2 {
                                                    rx_hi2
                                                } else if xx > cx {
                                                    lb_x[2]
                                                } else {
                                                    0.0
                                                };
                                                if lbyz + lbx >= worst_d2 {
                                                    continue;
                                                }
                                            }
                                            self.scan_cell_into_heap(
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

                                let r2x_lo = if cx <= 2 {
                                    f32::INFINITY
                                } else {
                                    rx_lo + h_safe
                                };
                                let r2x_hi = if cx + 3 >= nx {
                                    f32::INFINITY
                                } else {
                                    rx_hi + h_safe
                                };
                                let r2y_lo = if cy <= 2 {
                                    f32::INFINITY
                                } else {
                                    ry_lo + h_safe
                                };
                                let r2y_hi = if cy + 3 >= ny {
                                    f32::INFINITY
                                } else {
                                    ry_hi + h_safe
                                };
                                let r2z_lo = if cz <= 2 {
                                    f32::INFINITY
                                } else {
                                    rz_lo + h_safe
                                };
                                let r2z_hi = if cz + 3 >= nz {
                                    f32::INFINITY
                                } else {
                                    rz_hi + h_safe
                                };
                                let r_safe2 = r2x_lo
                                    .min(r2x_hi)
                                    .min(r2y_lo)
                                    .min(r2y_hi)
                                    .min(r2z_lo)
                                    .min(r2z_hi);

                                if !(filled == k
                                    && (!r_safe2.is_finite() || worst_d2 <= r_safe2 * r_safe2))
                                {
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
                        }

                        normals[i] = unit_normal_from_neighbors_soa(
                            &self.xs,
                            &self.ys,
                            &self.zs,
                            qx,
                            qy,
                            qz,
                            &idxs_buf[..filled],
                        );
                    }
                }
            }
        }

        normals
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn scan_cell_into_heap(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        start: usize,
        end: usize,
        k: usize,
        filled: &mut usize,
        worst_d2: &mut f32,
        idxs: &mut [u32],
        dists: &mut [f32],
        d2_buf: &mut [f32; 64],
    ) {
        if end - start < 8 {
            let mut f = *filled;
            let mut w = *worst_d2;
            for idx in start..end {
                let dx = self.xs[idx] - qx;
                let dy = self.ys[idx] - qy;
                let dz = self.zs[idx] - qz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if f < k {
                    dists[f] = d2;
                    idxs[f] = idx as u32;
                    f += 1;
                    if f == k {
                        heapify_max_slice(dists, idxs, k);
                        w = dists[0];
                    }
                } else if d2 < w {
                    dists[0] = d2;
                    idxs[0] = idx as u32;
                    sift_down_max_slice(dists, idxs, k, 0);
                    w = dists[0];
                }
            }
            *filled = f;
            *worst_d2 = w;
            return;
        }
        self.scan_span_into_heap(
            qx, qy, qz, start, end, k, filled, worst_d2, idxs, dists, d2_buf,
        );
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

fn build_point_normals_from_grid(
    pts_centered: &[[f32; 3]],
    bmin: [f32; 3],
    bmax: [f32; 3],
    k: usize,
) -> Vec<PointNormal> {
    let grid = SpatialGrid3::build_from_aos(pts_centered, bmin, bmax, k);
    let normals = grid.compute_unit_normals(k);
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
// Fast Single-Pass f32 Local Covariance & Trig-Free Smallest Eigenvector
// ---------------------------------------------------------------------------

/// Compute `cos((acos(r) + 2*PI) / 3) in [-1.0, -0.5]` for `r in [-1.0, 1.0]`
/// to full `f32` precision (`< 2e-7` error) using zero transcendental calls.
///
/// Substitutes `y = -0.5 - u` (`u in [0, 0.5]`) into `4y^3 - 3y = r`, yielding
/// `u * sqrt(3 + 2u) = t` where `t = sqrt(0.5 * (1 - r))`. Since `d/du [u*sqrt(3+2u)]`
/// is strictly bounded in `[sqrt(3), 2.25]`, a degree-3 initial guess followed by
/// one Newton step achieves `< 1e-7` accuracy across the entire domain `[-1, 1]`.
#[inline(always)]
fn fast_cardano_cos_min_f32(r: f32) -> f32 {
    let t = sqrt_f32((0.5 * (1.0 - r)).max(0.0));
    let u0 = t * (0.577_350_27_f32 + t * (-0.111_111_11_f32 + t * 0.033_760_84_f32));
    let s = sqrt_f32(3.0 + 2.0 * u0);
    let u = u0 - (u0 * s - t) * s / (3.0 + 3.0 * u0);
    -0.5 - u
}

#[inline]
fn unit_normal_from_neighbors_soa(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qx: f32,
    qy: f32,
    qz: f32,
    neighbors: &[u32],
) -> [f32; 3] {
    let n = neighbors.len();
    if n < 3 {
        return [0.0, 0.0, 0.0];
    }

    // Single-pass shifted covariance around `q` (which lies inside the k-NN ball,
    // eliminating catastrophic cancellation while halving indirect memory loads).
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let mut sz = 0.0f32;
    let mut sxx = 0.0f32;
    let mut sxy = 0.0f32;
    let mut sxz = 0.0f32;
    let mut syy = 0.0f32;
    let mut syz = 0.0f32;
    let mut szz = 0.0f32;
    for &idx in neighbors {
        let i = idx as usize;
        let dx = xs[i] - qx;
        let dy = ys[i] - qy;
        let dz = zs[i] - qz;
        sx += dx;
        sy += dy;
        sz += dz;
        sxx += dx * dx;
        sxy += dx * dy;
        sxz += dx * dz;
        syy += dy * dy;
        syz += dy * dz;
        szz += dz * dz;
    }

    let inv_n = 1.0f32 / (n as f32);
    let mx = sx * inv_n;
    let my = sy * inv_n;
    let mz = sz * inv_n;
    let a00 = (sxx - sx * mx).max(0.0);
    let a01 = sxy - sx * my;
    let a02 = sxz - sx * mz;
    let a11 = (syy - sy * my).max(0.0);
    let a12 = syz - sy * mz;
    let a22 = (szz - sz * mz).max(0.0);

    smallest_eigenvector_sym3_f32(a00, a01, a02, a11, a12, a22).unwrap_or([0.0, 0.0, 0.0])
}

/// Fast `f32` trig-free Cardano + row cross-product smallest eigenvector for symmetric
/// positive-semidefinite `3x3` matrices, with exact `f64` Jacobi fallback for degenerate
/// repeated smallest eigenvalues.
#[inline]
fn smallest_eigenvector_sym3_f32(
    a00: f32,
    a01: f32,
    a02: f32,
    a11: f32,
    a12: f32,
    a22: f32,
) -> Option<[f32; 3]> {
    let trace = a00 + a11 + a22;
    if !trace.is_finite() || trace < 1e-11 {
        return None;
    }
    let p1 = a01 * a01 + a02 * a02 + a12 * a12;
    if p1 <= 1e-12 * trace * trace {
        return if a00 <= a11 && a00 <= a22 {
            Some([1.0, 0.0, 0.0])
        } else if a11 <= a22 {
            Some([0.0, 1.0, 0.0])
        } else {
            Some([0.0, 0.0, 1.0])
        };
    }

    let q = trace * (1.0f32 / 3.0);
    let d0 = a00 - q;
    let d1 = a11 - q;
    let d2 = a22 - q;
    let p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
    let p = sqrt_f32(p2 * (1.0f32 / 6.0));
    if !p.is_finite() || p <= 1e-12 {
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
    let eval_min = q + 2.0 * p * fast_cardano_cos_min_f32(r);

    let r0 = [a00 - eval_min, a01, a02];
    let r1 = [a01, a11 - eval_min, a12];
    let r2 = [a02, a12, a22 - eval_min];

    let c0 = [
        r0[1] * r1[2] - r0[2] * r1[1],
        r0[2] * r1[0] - r0[0] * r1[2],
        r0[0] * r1[1] - r0[1] * r1[0],
    ];
    let c1 = [
        r0[1] * r2[2] - r0[2] * r2[1],
        r0[2] * r2[0] - r0[0] * r2[2],
        r0[0] * r2[1] - r0[1] * r2[0],
    ];
    let c2 = [
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0],
    ];
    let n0 = c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2];
    let n1 = c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2];
    let n2 = c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2];

    let (best_c, best_n) = if n0 >= n1 && n0 >= n2 {
        (c0, n0)
    } else if n1 >= n2 {
        (c1, n1)
    } else {
        (c2, n2)
    };

    if best_n > 1e-10 * trace * trace {
        let inv_norm = 1.0 / sqrt_f32(best_n);
        return Some([
            best_c[0] * inv_norm,
            best_c[1] * inv_norm,
            best_c[2] * inv_norm,
        ]);
    }

    jacobi_smallest_eigenvector(
        a00 as f64, a01 as f64, a02 as f64, a11 as f64, a12 as f64, a22 as f64,
    )
    .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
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
    let mut sse = f64::INFINITY;
    let mut lambda = 1e-4_f64;

    for iter in 0..6 {
        let mut h00 = 0.0f64;
        let mut h01 = 0.0f64;
        let mut h02 = 0.0f64;
        let mut h11 = 0.0f64;
        let mut h12 = 0.0f64;
        let mut h22 = 0.0f64;
        let mut g0 = 0.0f64;
        let mut g1 = 0.0f64;
        let mut g2 = 0.0f64;
        let mut cur_sse = 0.0f64;

        for &p in pts {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            let d = sqrt_f64(dx * dx + dy * dy);
            let res = d - r;
            if iter == 0 {
                cur_sse += res * res;
            }
            if d < 1e-12 {
                continue;
            }
            let inv_d = 1.0 / d;
            // Residual e_i = d - r; Jacobian de_i/d(cx, cy, r) = [-dx/d, -dy/d, -1]
            let j0 = -dx * inv_d;
            let j1 = -dy * inv_d;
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
        if iter == 0 {
            sse = cur_sse;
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

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;

    /// Build `C_comb = C_B + R C_A R^T = 2I - s(u u^T + v v^T)` explicitly in packed upper form
    /// and invert via brute-force 3x3 cofactor formula.
    fn brute_force_comb_inv(u: [f64; 3], v: [f64; 3], eps: f64) -> [f64; 6] {
        let s = 1.0 - eps;
        let c00 = 2.0 - s * (u[0] * u[0] + v[0] * v[0]);
        let c01 = -s * (u[0] * u[1] + v[0] * v[1]);
        let c02 = -s * (u[0] * u[2] + v[0] * v[2]);
        let c11 = 2.0 - s * (u[1] * u[1] + v[1] * v[1]);
        let c12 = -s * (u[1] * u[2] + v[1] * v[2]);
        let c22 = 2.0 - s * (u[2] * u[2] + v[2] * v[2]);
        invert_sym_3x3_packed(c00, c01, c02, c11, c12, c22).expect("SPD C_comb must invert")
    }

    #[test]
    fn smw_rank2_inverse_matches_bruteforce_general_and_degenerate() {
        let unit_vectors: &[[f64; 3]] = &[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.6, 0.8, 0.0],
            [-0.6, 0.8, 0.0],
            [1.0 / sqrt_f64(3.0), -1.0 / sqrt_f64(3.0), 1.0 / sqrt_f64(3.0)],
            [0.267_261_241_912_424_4, 0.534_522_483_824_848_8, -0.801_783_725_737_273_2],
            [-0.267_261_241_912_424_4, -0.534_522_483_824_848_8, 0.801_783_725_737_273_2],
            [0.0, 0.0, 0.0], // degenerate zero normal -> C_reg = I
        ];
        let epsilons = [1e-1_f64, 1e-3, 1e-5, 1e-7];
        let r = [0.13_f64, -0.27, 0.41];
        let d2 = vec3_dot(r, r);

        for &eps in &epsilons {
            let s = 1.0 - eps;
            let quarter_s = 0.25 * s;

            for &u in unit_vectors {
                for &v in unit_vectors {
                    let m_ref = brute_force_comb_inv(u, v, eps);
                    let c = vec3_dot(u, v);
                    let (alpha, kp, km) = smw_rank2_weights(c, eps, quarter_s, 1.0);

                    let ep = [u[0] + v[0], u[1] + v[1], u[2] + v[2]];
                    let em = [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
                    let m_smw = [
                        alpha + kp * ep[0] * ep[0] + km * em[0] * em[0],
                        kp * ep[0] * ep[1] + km * em[0] * em[1],
                        kp * ep[0] * ep[2] + km * em[0] * em[2],
                        alpha + kp * ep[1] * ep[1] + km * em[1] * em[1],
                        kp * ep[1] * ep[2] + km * em[1] * em[2],
                        alpha + kp * ep[2] * ep[2] + km * em[2] * em[2],
                    ];

                    // Verify closed-form matrix entries against brute-force 3x3 inverse
                    // (for eps >= 1e-5, < 1e-10 relative; at eps = 1e-7 brute-force 2 - s*2
                    // itself loses ~7 digits so verify exact C_comb * M_smw = I to < 1e-10).
                    let scale = m_ref
                        .iter()
                        .copied()
                        .fold(1.0f64, |acc, x| acc.max(x.abs()));
                    let ref_tol = if eps >= 1e-5 { 1e-10 } else { 1e-8 };
                    for k in 0..6 {
                        let err = (m_smw[k] - m_ref[k]).abs();
                        assert!(
                            err < ref_tol * scale,
                            "eps={eps} u={u:?} v={v:?} entry {k}: smw={} ref={} err={err} scale={scale}",
                            m_smw[k],
                            m_ref[k]
                        );
                    }

                    // Exact matrix-product check: C_comb * M_smw == I to < 1e-10 across all eps.
                    let c_mat = [
                        [
                            2.0 - s * (u[0] * u[0] + v[0] * v[0]),
                            -s * (u[0] * u[1] + v[0] * v[1]),
                            -s * (u[0] * u[2] + v[0] * v[2]),
                        ],
                        [
                            -s * (u[0] * u[1] + v[0] * v[1]),
                            2.0 - s * (u[1] * u[1] + v[1] * v[1]),
                            -s * (u[1] * u[2] + v[1] * v[2]),
                        ],
                        [
                            -s * (u[0] * u[2] + v[0] * v[2]),
                            -s * (u[1] * u[2] + v[1] * v[2]),
                            2.0 - s * (u[2] * u[2] + v[2] * v[2]),
                        ],
                    ];
                    let m_mat = [
                        [m_smw[0], m_smw[1], m_smw[2]],
                        [m_smw[1], m_smw[3], m_smw[4]],
                        [m_smw[2], m_smw[4], m_smw[5]],
                    ];
                    let prod = mat3_mul(&c_mat, &m_mat);
                    for (row, prod_row) in prod.iter().enumerate() {
                        for (col, &val) in prod_row.iter().enumerate() {
                            let expected = if row == col { 1.0 } else { 0.0 };
                            assert!(
                                (val - expected).abs() < 1e-9,
                                "C*M[{row}][{col}] = {val} (expected {expected}) eps={eps}"
                            );
                        }
                    }

                    // Verify M * r and r^T M r directly from Rank-2 formula.
                    let epr = vec3_dot(ep, r);
                    let emr = vec3_dot(em, r);
                    let mr_smw = [
                        alpha * r[0] + (kp * epr) * ep[0] + (km * emr) * em[0],
                        alpha * r[1] + (kp * epr) * ep[1] + (km * emr) * em[1],
                        alpha * r[2] + (kp * epr) * ep[2] + (km * emr) * em[2],
                    ];
                    let mr_ref = [
                        m_ref[0] * r[0] + m_ref[1] * r[1] + m_ref[2] * r[2],
                        m_ref[1] * r[0] + m_ref[3] * r[1] + m_ref[4] * r[2],
                        m_ref[2] * r[0] + m_ref[4] * r[1] + m_ref[5] * r[2],
                    ];
                    for a in 0..3 {
                        let err = (mr_smw[a] - mr_ref[a]).abs();
                        assert!(
                            err < ref_tol * scale,
                            "M*r mismatch eps={eps} axis {a}: err={err}"
                        );
                    }
                    let q_smw = alpha * d2 + kp * epr * epr + km * emr * emr;
                    let q_ref = vec3_dot(r, mr_ref);
                    assert!(
                        (q_smw - q_ref).abs() < ref_tol * scale,
                        "r^T M r mismatch eps={eps}: smw={q_smw} ref={q_ref}"
                    );
                }
            }
        }
    }

    #[test]
    fn fast_cardano_cos_min_f32_matches_exact_across_domain() {
        let samples = 10_000usize;
        let mut max_err = 0.0f64;
        for i in 0..=samples {
            let r = -1.0 + 2.0 * (i as f64) / (samples as f64);
            let exact = libm::cos((libm::acos(r) + 2.0 * PI) / 3.0);
            let approx = fast_cardano_cos_min_f32(r as f32) as f64;
            let err = (approx - exact).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(
                err < 1e-6,
                "r={r}: fast_cardano_cos_min_f32={approx}, exact={exact}, err={err}"
            );
        }
        // Explicitly test near the double-root boundary r -> +1.
        for &r in &[-1.0f32, -0.999999, 0.0, 0.999, 0.999999, 1.0] {
            let exact = libm::cos((libm::acos(r as f64) + 2.0 * PI) / 3.0);
            let approx = fast_cardano_cos_min_f32(r) as f64;
            assert!((approx - exact).abs() < 1e-6, "boundary r={r}");
        }
    }

    #[test]
    fn spatial_grid_nearest_with_lazy_bvh_matches_bruteforce() {
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        let mut pts = Vec::with_capacity(400);
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for _ in 0..400 {
            let x = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 1.2 - 0.6;
            let y = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 1.2 - 0.6;
            let z = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 1.5;
            let p = [x, y, z];
            for a in 0..3 {
                if p[a] < bmin[a] {
                    bmin[a] = p[a];
                }
                if p[a] > bmax[a] {
                    bmax[a] = p[a];
                }
            }
            pts.push(p);
        }

        let grid = SpatialGrid3::build_from_aos(&pts, bmin, bmax, 12);
        let mut tree: Option<Bvh3> = None;
        let mut stack = [(0u32, 0.0f32); 32];

        // Test queries inside, near boundaries, and outside AABB, with various hints & radii.
        for qi in 0..300usize {
            let qx = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
            let qy = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
            let qz = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 2.2 - 0.3;
            let max_d2 = if qi % 3 == 0 { 0.02 } else { 0.25 };
            let hint = if qi % 2 == 0 {
                (qi as u32) % (grid.xs.len() as u32)
            } else {
                BVH_NONE
            };

            let got = query_dst_nearest(&grid, &mut tree, qx, qy, qz, max_d2, hint, &mut stack);

            let mut best_d2 = max_d2;
            let mut best_idx = None;
            for i in 0..grid.xs.len() {
                let dx = grid.xs[i] - qx;
                let dy = grid.ys[i] - qy;
                let dz = grid.zs[i] - qz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = Some(i as u32);
                }
            }

            match (got, best_idx) {
                (Some(g), Some(_b)) => {
                    let g_d2 = {
                        let gi = g as usize;
                        let dx = grid.xs[gi] - qx;
                        let dy = grid.ys[gi] - qy;
                        let dz = grid.zs[gi] - qz;
                        dx * dx + dy * dy + dz * dz
                    };
                    assert!(
                        (g_d2 - best_d2).abs() <= 1e-6,
                        "query {qi}: grid+bvh d2={g_d2} vs brute d2={best_d2}"
                    );
                }
                (None, None) => {}
                (g, b) => panic!("query {qi}: mismatch got={g:?} brute={b:?}"),
            }
        }
    }
}
