//! Fast GICP rigid registration and cylindrical trunk caliper estimation (`arxiv:2507.01912`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` implementation using
//! right-handed metric Z-up coordinates (`+X` East, `+Y` North, `+Z` Up, units in metres).

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use crate::error::Error;
use crate::math::{atan2_f64, cbrt_f32, floor_f64, sin_cos_f64, sqrt_f32, sqrt_f64};
use crate::simd::{dist_sq_soa, min_dist_sq_soa, scan_cell_top12_full, scan_range_nearest_pair};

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

/// Compact match record for LM backtracking (`32` bytes/match).
///
/// Stores the strictly non-negative orthogonal-basis weights `(alpha, kp, km)` in `f64`
/// for `w * M = alpha * I + kp * (u + v)(u + v)^T + km * (u - v)(u - v)^T`, avoiding
/// both 3x3 matrix storage and `f32` overflow or cancellation at small `epsilon`.
#[derive(Clone, Copy)]
struct GicpMatch {
    src_idx: u32,
    dst_idx: u32,
    alpha: f64,
    kp: f64,
    km: f64,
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

/// Exact Elkan 2nd-NN triangle-inequality cache entry per source point (`20` bytes).
///
/// Whenever `||q - dst[idx]|| + ||q - anchor|| < second_d_lb`, `idx` is mathematically
/// guaranteed to remain the exact global 1-NN of `q` with zero grid or BVH search.
#[derive(Clone, Copy)]
struct NnCache {
    idx: u32,
    anchor: [f32; 3],
    second_d_lb: f32,
}

impl NnCache {
    const EMPTY: Self = Self {
        idx: BVH_NONE,
        anchor: [0.0; 3],
        second_d_lb: 0.0,
    };
}

struct GicpScratch {
    /// `(src_idx, dst_idx, transformed_q, dist_sq_f64)` used only on 2-pass Huber iterations.
    raw_pairs: Vec<(u32, u32, [f64; 3], f64)>,
    /// Compact Rank-2 correspondence records (`20` bytes/match, L1-resident).
    matches: Vec<GicpMatch>,
    /// Rotated source unit normals `v = R * n_A` cached per source point for LM cost evaluation.
    src_rot_n: Vec<[f64; 3]>,
    /// Scratch buffer for median squared distance calculation.
    d2_scratch: Vec<f64>,
    /// Scratch buffer for final point-to-plane residuals.
    p2pl_scratch: Vec<f64>,
    /// Exact per-point 1-NN cache with 2nd-NN triangle-inequality lower bound.
    nn_cache: Vec<NnCache>,
}

impl GicpScratch {
    fn with_capacity(n: usize) -> Self {
        Self {
            raw_pairs: Vec::with_capacity(n),
            matches: Vec::with_capacity(n),
            src_rot_n: vec![[0.0f64; 3]; n],
            d2_scratch: Vec::with_capacity(n),
            p2pl_scratch: Vec::with_capacity(n),
            nn_cache: vec![NnCache::EMPTY; n],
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

    // Center source cloud into f32 relative to dst_mean while computing tight f32 bounding
    // box for the uniform 3D spatial grid (no BVH needed for src unless oversized).
    let mut src_centered = Vec::with_capacity(src.len());
    let mut src_bmin = [f32::INFINITY; 3];
    let mut src_bmax = [f32::NEG_INFINITY; 3];
    for p in src {
        let fx = ((p[0] as f64) - dst_mean[0]) as f32;
        let fy = ((p[1] as f64) - dst_mean[1]) as f32;
        let fz = ((p[2] as f64) - dst_mean[2]) as f32;
        if !fx.is_finite() || !fy.is_finite() || !fz.is_finite() {
            return Err(Error::CoordinateOutOfRange);
        }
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

    // Center destination cloud into f32 relative to dst_mean with tight f32 bounding box.
    let mut dst_centered = Vec::with_capacity(dst.len());
    let mut dst_bmin = [f32::INFINITY; 3];
    let mut dst_bmax = [f32::NEG_INFINITY; 3];
    for p in dst {
        let fx = ((p[0] as f64) - dst_mean[0]) as f32;
        let fy = ((p[1] as f64) - dst_mean[1]) as f32;
        let fz = ((p[2] as f64) - dst_mean[2]) as f32;
        if !fx.is_finite() || !fy.is_finite() || !fz.is_finite() {
            return Err(Error::CoordinateOutOfRange);
        }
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
    // without building any BVH for src unless an oversized cell triggers the BVH fallback.
    let src_pn = build_point_normals_from_grid(&src_centered, src_bmin, src_bmax, k_src)?;
    drop(src_centered);

    // Build spatial grid on dst and retain its SoA positions + unit normals directly
    // (eliminating any AoS `PointNormal` copy). A fallback SoA BVH is built lazily only
    // if a cell collapses > MAX_GRID_CELL_POINTS or a query exceeds the 3x3x3 safe radius.
    let dst_grid = SpatialGrid3::build_from_aos(&dst_centered, dst_bmin, dst_bmax, k_dst)?;
    drop(dst_centered);
    let mut dst_tree: Option<Bvh3> = None;
    let dst_normals = dst_grid.compute_unit_normals(k_dst, &mut dst_tree);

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
        &dst_normals,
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
        // Use outlier-robust coordinate-wise median shift (cold path only) so a single far
        // outlier cannot corrupt the tangency-escape translation guess.
        let mut med_buf = Vec::with_capacity(src_pn.len().max(dst_grid.xs.len()));
        let dst_med = [
            median_f32_slice(&dst_grid.xs, &mut med_buf),
            median_f32_slice(&dst_grid.ys, &mut med_buf),
            median_f32_slice(&dst_grid.zs, &mut med_buf),
        ];
        let src_med_x = {
            med_buf.clear();
            med_buf.extend(src_pn.iter().map(|spn| spn.p[0]));
            median_f32_inplace(&mut med_buf)
        };
        let src_med_y = {
            med_buf.clear();
            med_buf.extend(src_pn.iter().map(|spn| spn.p[1]));
            median_f32_inplace(&mut med_buf)
        };
        let src_med_z = {
            med_buf.clear();
            med_buf.extend(src_pn.iter().map(|spn| spn.p[2]));
            median_f32_inplace(&mut med_buf)
        };
        let shift = [
            dst_med[0] - src_med_x,
            dst_med[1] - src_med_y,
            dst_med[2] - src_med_z,
        ];
        let shift_norm = sqrt_f64(vec3_dot(shift, shift));
        let max_shift = 2.5 * (cfg.max_correspondence_dist_m as f64);
        if shift_norm > 0.01 && shift_norm <= max_shift {
            let candidate = run_gicp_centered(
                &src_pn,
                &dst_normals,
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

#[derive(Default)]
struct NormalEq6 {
    h00: f64,
    h01: f64,
    h02: f64,
    h03: f64,
    h04: f64,
    h05: f64,
    h11: f64,
    h12: f64,
    h13: f64,
    h14: f64,
    h15: f64,
    h22: f64,
    h23: f64,
    h24: f64,
    h25: f64,
    h33: f64,
    h34: f64,
    h35: f64,
    h44: f64,
    h45: f64,
    h55: f64,
    g0: f64,
    g1: f64,
    g2: f64,
    g3: f64,
    g4: f64,
    g5: f64,
    cost: f64,
}

impl NormalEq6 {
    #[inline(always)]
    fn to_hessian_grad(&self) -> ([[f64; 6]; 6], [f64; 6]) {
        let h = [
            [self.h00, self.h01, self.h02, self.h03, self.h04, self.h05],
            [self.h01, self.h11, self.h12, self.h13, self.h14, self.h15],
            [self.h02, self.h12, self.h22, self.h23, self.h24, self.h25],
            [self.h03, self.h13, self.h23, self.h33, self.h34, self.h35],
            [self.h04, self.h14, self.h24, self.h34, self.h44, self.h45],
            [self.h05, self.h15, self.h25, self.h35, self.h45, self.h55],
        ];
        let g = [self.g0, self.g1, self.g2, self.g3, self.g4, self.g5];
        (h, g)
    }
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
    neq: &mut NormalEq6,
    matches: &mut Vec<GicpMatch>,
    src_rot_n: &mut [[f64; 3]],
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
    src_rot_n[i as usize] = [vx, vy, vz];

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
        alpha,
        kp,
        km,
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
    neq.cost += alpha * d2 + kp_epr * epr + km_emr * emr;

    let qx = q[0];
    let qy = q[1];
    let qz = q[2];

    // g = J^T * wMr = [q x wMr, wMr].
    neq.g0 += qy * wmr_z - qz * wmr_y;
    neq.g1 += qz * wmr_x - qx * wmr_z;
    neq.g2 += qx * wmr_y - qy * wmr_x;
    neq.g3 += wmr_x;
    neq.g4 += wmr_y;
    neq.g5 += wmr_z;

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
    neq.h33 += wm00;
    neq.h34 += wm01;
    neq.h35 += wm02;
    neq.h44 += wm11;
    neq.h45 += wm12;
    neq.h55 += wm22;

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

    neq.h03 += b00;
    neq.h04 += b01;
    neq.h05 += b02;
    neq.h13 += b10;
    neq.h14 += b11;
    neq.h15 += b12;
    neq.h23 += b20;
    neq.h24 += b21;
    neq.h25 += b22;

    // Upper-left 3x3 symmetric block: H_ww = B * (-[q]_x).
    neq.h00 += b02 * qy - b01 * qz;
    neq.h01 += b00 * qz - b02 * qx;
    neq.h02 += b01 * qx - b00 * qy;
    neq.h11 += b10 * qz - b12 * qx;
    neq.h12 += b11 * qx - b10 * qy;
    neq.h22 += b21 * qx - b20 * qy;
}

#[inline(always)]
fn eval_lm_cost(
    matches: &[GicpMatch],
    src_pn: &[PointNormal],
    dst_grid: &SpatialGrid3,
    dst_normals: &[[f32; 3]],
    src_rot_n: &[[f64; 3]],
    r_cand: &[[f64; 3]; 3],
    t_cand: [f64; 3],
) -> f64 {
    let r00 = r_cand[0][0];
    let r01 = r_cand[0][1];
    let r02 = r_cand[0][2];
    let r10 = r_cand[1][0];
    let r11 = r_cand[1][1];
    let r12 = r_cand[1][2];
    let r20 = r_cand[2][0];
    let r21 = r_cand[2][1];
    let r22 = r_cand[2][2];
    let t0 = t_cand[0];
    let t1 = t_cand[1];
    let t2 = t_cand[2];
    let dxs = &dst_grid.xs;
    let dys = &dst_grid.ys;
    let dzs = &dst_grid.zs;

    let mut cost_after = 0.0f64;
    for m in matches {
        let si = m.src_idx as usize;
        let dj = m.dst_idx as usize;
        let sp = src_pn[si].p;
        let px = sp[0] as f64;
        let py = sp[1] as f64;
        let pz = sp[2] as f64;
        let rx = (dxs[dj] as f64) - (r00 * px + r01 * py + r02 * pz + t0);
        let ry = (dys[dj] as f64) - (r10 * px + r11 * py + r12 * pz + t1);
        let rz = (dzs[dj] as f64) - (r20 * px + r21 * py + r22 * pz + t2);
        let v = src_rot_n[si];
        let u = dst_normals[dj];
        let ur = (u[0] as f64) * rx + (u[1] as f64) * ry + (u[2] as f64) * rz;
        let vr = v[0] * rx + v[1] * ry + v[2] * rz;
        let epr = ur + vr;
        let emr = ur - vr;
        let d2 = rx * rx + ry * ry + rz * rz;
        cost_after += m.alpha * d2 + m.kp * epr * epr + m.km * emr * emr;
    }
    cost_after
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn query_dst_nearest_cached<const TRACK_SECOND: bool>(
    dst_grid: &SpatialGrid3,
    dst_tree: &mut Option<Bvh3>,
    qx: f32,
    qy: f32,
    qz: f32,
    max_dist_sq: f32,
    cache: &mut NnCache,
    spatial_hint: u32,
    bvh_stack: &mut [(u32, f32); 32],
) -> Option<u32> {
    // 1. Exact Elkan 2nd-NN triangle-inequality fast path:
    //    if ||q - dst[idx]|| + ||q - anchor|| < second_d_lb, `idx` is mathematically
    //    guaranteed to remain the exact global 1-NN (zero grid/BVH work).
    let prev = cache.idx;
    if TRACK_SECOND && prev != BVH_NONE {
        let j = prev as usize;
        let dx = qx - dst_grid.xs[j];
        let dy = qy - dst_grid.ys[j];
        let dz = qz - dst_grid.zs[j];
        let d_cur2 = dx * dx + dy * dy + dz * dz;
        let mx = qx - cache.anchor[0];
        let my = qy - cache.anchor[1];
        let mz = qz - cache.anchor[2];
        let move2 = mx * mx + my * my + mz * mz;
        let lb = cache.second_d_lb;
        let lb2 = lb * lb;
        let sum2 = d_cur2 + move2;
        if 2.0 * sum2 < lb2 || (sum2 < lb2 && sqrt_f32(d_cur2) + sqrt_f32(move2) < lb) {
            return if d_cur2 < max_dist_sq {
                Some(prev)
            } else {
                None
            };
        }
    }

    let hint = if prev != BVH_NONE { prev } else { spatial_hint };
    let (res, second_d2) = query_dst_nearest_full::<TRACK_SECOND>(
        dst_grid,
        dst_tree,
        qx,
        qy,
        qz,
        max_dist_sq,
        hint,
        bvh_stack,
    );
    if let Some(j) = res {
        cache.idx = j;
        if TRACK_SECOND {
            cache.anchor = [qx, qy, qz];
            cache.second_d_lb = if second_d2.is_finite() && second_d2 > 0.0 {
                sqrt_f32(second_d2) * (1.0 - 1e-4)
            } else {
                0.0
            };
        } else {
            cache.second_d_lb = 0.0;
        }
    } else {
        cache.idx = BVH_NONE;
        cache.second_d_lb = 0.0;
    }
    res
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn query_dst_nearest_full<const TRACK_SECOND: bool>(
    dst_grid: &SpatialGrid3,
    dst_tree: &mut Option<Bvh3>,
    qx: f32,
    qy: f32,
    qz: f32,
    max_dist_sq: f32,
    hint: u32,
    bvh_stack: &mut [(u32, f32); 32],
) -> (Option<u32>, f32) {
    if dst_grid.max_cell_len > MAX_GRID_CELL_POINTS {
        let mut best_pos = BVH_NONE;
        let mut best_d2 = max_dist_sq;
        let second_d2 = f32::INFINITY;
        if hint != BVH_NONE {
            let hp = hint as usize;
            let dx = qx - dst_grid.xs[hp];
            let dy = qy - dst_grid.ys[hp];
            let dz = qz - dst_grid.zs[hp];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_pos = hint;
            }
        }
        let tree = dst_tree
            .get_or_insert_with(|| Bvh3::build_from_soa(&dst_grid.xs, &dst_grid.ys, &dst_grid.zs));
        return tree.nearest_with_bound(qx, qy, qz, best_d2, second_d2, best_pos, bvh_stack);
    }

    match dst_grid.nearest_hinted::<TRACK_SECOND>(qx, qy, qz, max_dist_sq, hint) {
        GridNearest::Exact { best, second_d2 } => (best, second_d2),
        GridNearest::NeedFallback {
            best_pos,
            best_d2,
            second_d2,
            skip_box,
        } => {
            // For small/medium occupied cell counts (<= 512, e.g. trunk scans with ~170
            // occupied cells), expand Z-slices outward over the L1-resident tight-AABB
            // `occ_cells` list with zero BVH construction and zero tree stack overhead.
            if dst_grid.occ_cells.len() <= 512 {
                dst_grid.fallback_nearest_occ_cells::<TRACK_SECOND>(
                    qx, qy, qz, best_pos, best_d2, second_d2, skip_box,
                )
            } else {
                let tree = dst_tree.get_or_insert_with(|| {
                    Bvh3::build_from_soa(&dst_grid.xs, &dst_grid.ys, &dst_grid.zs)
                });
                tree.nearest_with_bound(qx, qy, qz, best_d2, second_d2, best_pos, bvh_stack)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gicp_centered(
    src_pn: &[PointNormal],
    dst_normals: &[[f32; 3]],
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
    let mut last_step_moved = false;
    let mut iterations = 0usize;
    let mut prev_huber_clamped = false;
    let mut prev_trans_step = f64::INFINITY;
    let mut prev_xi = [0.0f64; 6];
    scratch.nn_cache.fill(NnCache::EMPTY);
    let mut bvh_stack = [(0u32, 0.0f32); 32];

    for iter in 0..cfg.max_iterations {
        iterations = iter + 1;
        scratch.matches.clear();
        last_step_moved = false;

        // Skip 2nd-NN Elkan certificate work on iter 0 and after large pose jumps (> 40 mm),
        // where next-iteration movement exceeds inter-point spacing; use SIMD 1-NN instead.
        let track_second = iter > 0 && prev_trans_step <= 0.04;
        let mut neq = NormalEq6::default();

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
                let nn = if track_second {
                    query_dst_nearest_cached::<true>(
                        dst_grid,
                        dst_tree,
                        q[0] as f32,
                        q[1] as f32,
                        q[2] as f32,
                        max_dist_sq_f32,
                        &mut scratch.nn_cache[i],
                        spatial_hint,
                        &mut bvh_stack,
                    )
                } else {
                    query_dst_nearest_cached::<false>(
                        dst_grid,
                        dst_tree,
                        q[0] as f32,
                        q[1] as f32,
                        q[2] as f32,
                        max_dist_sq_f32,
                        &mut scratch.nn_cache[i],
                        spatial_hint,
                        &mut bvh_stack,
                    )
                };
                if let Some(j) = nn {
                    spatial_hint = j;
                    let ju = j as usize;
                    let rx = (dst_grid.xs[ju] as f64) - q[0];
                    let ry = (dst_grid.ys[ju] as f64) - q[1];
                    let rz = (dst_grid.zs[ju] as f64) - q[2];
                    let d2 = rx * rx + ry * ry + rz * rz;
                    if d2 <= max_dist_sq {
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
                            dst_normals[ju],
                            &rot,
                            eps,
                            quarter_s,
                            &mut neq,
                            &mut scratch.matches,
                            &mut scratch.src_rot_n,
                        );
                    }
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
                let nn = if track_second {
                    query_dst_nearest_cached::<true>(
                        dst_grid,
                        dst_tree,
                        q[0] as f32,
                        q[1] as f32,
                        q[2] as f32,
                        max_dist_sq_f32,
                        &mut scratch.nn_cache[i],
                        spatial_hint,
                        &mut bvh_stack,
                    )
                } else {
                    query_dst_nearest_cached::<false>(
                        dst_grid,
                        dst_tree,
                        q[0] as f32,
                        q[1] as f32,
                        q[2] as f32,
                        max_dist_sq_f32,
                        &mut scratch.nn_cache[i],
                        spatial_hint,
                        &mut bvh_stack,
                    )
                };
                if let Some(j) = nn {
                    spatial_hint = j;
                    let ju = j as usize;
                    let rx = (dst_grid.xs[ju] as f64) - q[0];
                    let ry = (dst_grid.ys[ju] as f64) - q[1];
                    let rz = (dst_grid.zs[ju] as f64) - q[2];
                    let d2 = rx * rx + ry * ry + rz * rz;
                    if d2 <= max_dist_sq {
                        scratch.raw_pairs.push((i as u32, j, q, d2));
                        scratch.d2_scratch.push(d2);
                    }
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
                let ju = j as usize;
                let rx = (dst_grid.xs[ju] as f64) - q[0];
                let ry = (dst_grid.ys[ju] as f64) - q[1];
                let rz = (dst_grid.zs[ju] as f64) - q[2];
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
                    dst_normals[ju],
                    &rot,
                    eps,
                    quarter_s,
                    &mut neq,
                    &mut scratch.matches,
                    &mut scratch.src_rot_n,
                );
            }
        }

        if scratch.matches.len() < 3 {
            return Err(Error::DegenerateGeometry);
        }

        let cost_before = neq.cost;
        let (h, g) = neq.to_hessian_grad();

        // 3. Levenberg-Marquardt damped 6x6 Cholesky solve with backtracking and
        //    strictly cost-verified successive over-relaxation for linear ICP valleys.
        let mut accepted = false;
        let mut step_xi = [0.0f64; 6];

        if cost_before.is_finite() {
            for _attempt in 0..6 {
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

                let cost_after = eval_lm_cost(
                    &scratch.matches,
                    src_pn,
                    dst_grid,
                    dst_normals,
                    &scratch.src_rot_n,
                    &r_cand,
                    t_cand,
                );

                if cost_after.is_finite() && cost_after <= cost_before * (1.0 + 1e-12) {
                    let mut final_r = r_cand;
                    let mut final_t = t_cand;
                    let mut final_xi = xi;
                    let mut did_sor = false;

                    if iter >= 2 {
                        let mut dot = 0.0f64;
                        let mut n2 = 0.0f64;
                        let mut pn2 = 0.0f64;
                        for k in 0..6 {
                            dot += xi[k] * prev_xi[k];
                            n2 += xi[k] * xi[k];
                            pn2 += prev_xi[k] * prev_xi[k];
                        }
                        if pn2 > 1e-18
                            && n2 < pn2
                            && n2 > 0.08 * pn2
                            && dot > 0.85 * sqrt_f64(n2 * pn2)
                        {
                            let rho = (dot / pn2).clamp(0.1, 0.85);
                            let alpha = (1.0 / (1.0 - 0.85 * rho)).min(1.85);
                            let xi_sor = [
                                alpha * xi[0],
                                alpha * xi[1],
                                alpha * xi[2],
                                alpha * xi[3],
                                alpha * xi[4],
                                alpha * xi[5],
                            ];
                            let (r_sdelta, t_sdelta) = exp_se3(&xi_sor);
                            let r_sor = orthonormalize_rotation(&mat3_mul(&r_sdelta, &rot));
                            let t_sor = vec3_add(mat3_vec(&r_sdelta, trans), t_sdelta);
                            let cost_sor = eval_lm_cost(
                                &scratch.matches,
                                src_pn,
                                dst_grid,
                                dst_normals,
                                &scratch.src_rot_n,
                                &r_sor,
                                t_sor,
                            );
                            if cost_sor.is_finite() && cost_sor < cost_before {
                                final_r = r_sor;
                                final_t = t_sor;
                                final_xi = xi_sor;
                                did_sor = true;
                            }
                        }
                    }

                    rot = final_r;
                    trans = final_t;
                    step_xi = final_xi;
                    prev_xi = if did_sor { [0.0; 6] } else { xi };
                    lambda = (lambda * 0.3).max(1e-7);
                    accepted = true;
                    break;
                }
                lambda = (lambda * 10.0).min(1e8);
            }
        }

        if !accepted {
            // All LM proposals were rejected (worse cost, non-finite cost, or singular solve).
            converged = false;
            break;
        }

        let rot_step =
            sqrt_f64(step_xi[0] * step_xi[0] + step_xi[1] * step_xi[1] + step_xi[2] * step_xi[2]);
        let trans_step =
            sqrt_f64(step_xi[3] * step_xi[3] + step_xi[4] * step_xi[4] + step_xi[5] * step_xi[5]);
        prev_trans_step = trans_step;
        last_step_moved = rot_step > 0.0 || trans_step > 0.0;
        if rot_step < tol && trans_step < tol {
            converged = true;
            break;
        }
    }

    // Compute final Euclidean correspondence RMSE, median distance, and median point-to-plane residual.
    // Reuse `nn_cache` directly only if the final iteration left the pose unchanged; after any
    // accepted nonzero step, re-query via `query_dst_nearest_cached` (Elkan-certified O(1) for
    // nearly all points) so Voronoi bisector crossings never leave stale correspondences.
    scratch.d2_scratch.clear();
    scratch.p2pl_scratch.clear();
    let mut sq_sum = 0.0f64;
    let mut count = 0usize;
    if !last_step_moved {
        for (i, spn) in src_pn.iter().enumerate() {
            let j = scratch.nn_cache[i].idx;
            if j == BVH_NONE {
                continue;
            }
            let ju = j as usize;
            let q = vec3_add(mat3_vec(&rot, vec3_f32_to_f64(spn.p)), trans);
            let rx = (dst_grid.xs[ju] as f64) - q[0];
            let ry = (dst_grid.ys[ju] as f64) - q[1];
            let rz = (dst_grid.zs[ju] as f64) - q[2];
            let d2 = rx * rx + ry * ry + rz * rz;
            if d2 <= max_dist_sq {
                let dn = dst_normals[ju];
                let p2pl = (rx * (dn[0] as f64) + ry * (dn[1] as f64) + rz * (dn[2] as f64)).abs();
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
            if let Some(j) = query_dst_nearest_cached::<true>(
                dst_grid,
                dst_tree,
                q[0] as f32,
                q[1] as f32,
                q[2] as f32,
                max_dist_sq_f32,
                &mut scratch.nn_cache[i],
                spatial_hint,
                &mut bvh_stack,
            ) {
                spatial_hint = j;
                let ju = j as usize;
                let rx = (dst_grid.xs[ju] as f64) - q[0];
                let ry = (dst_grid.ys[ju] as f64) - q[1];
                let rz = (dst_grid.zs[ju] as f64) - q[2];
                let d2 = rx * rx + ry * ry + rz * rz;
                if d2 <= max_dist_sq {
                    let dn = dst_normals[ju];
                    let p2pl =
                        (rx * (dn[0] as f64) + ry * (dn[1] as f64) + rz * (dn[2] as f64)).abs();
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
    const MAX_CALIPER_SLICES: usize = 4_096;
    const MIN_SLICE_INLIERS: usize = 6;
    const MIN_RADIUS_M: f64 = 0.005;
    const MAX_RADIUS_M: f64 = 1.50;
    const RANSAC_INLIER_TOL_M: f64 = 0.012;
    const MAX_SLICE_RMSE_M: f64 = 0.025;
    const MIN_ARC_SPAN_RAD: f64 = 0.60;

    let z_lo = f64::from(z_min_m);
    let z_hi = f64::from(z_max_m);
    let span = z_hi - z_lo;
    if !span.is_finite() || span <= 0.0 {
        return Err(Error::InvalidParameter(
            "z_min_m and z_max_m must be finite with z_max_m > z_min_m",
        ));
    }
    // Scale the slice-count floor epsilon with f32 boundary rounding so decimal spans like
    // default 0.15..0.90 (`14.9999994`) yield all 15 slices cleanly without overshooting.
    let slice_eps = (4.0 * f64::from(f32::EPSILON) * z_lo.abs().max(z_hi.abs()).max(1.0)
        / SLICE_STEP_M)
        .clamp(1e-9, 1e-3);
    let n_slices_f = floor_f64(span / SLICE_STEP_M + slice_eps);
    if !n_slices_f.is_finite() || n_slices_f > (MAX_CALIPER_SLICES as f64) {
        return Err(Error::InvalidParameter(
            "trunk z span exceeds maximum supported range",
        ));
    }
    let n_slices = (n_slices_f as usize).max(1);
    let actual_step = if n_slices == 1 && span < SLICE_STEP_M {
        span
    } else {
        SLICE_STEP_M
    };
    let inv_step = 1.0 / actual_step;

    // Pass 1: count valid stem-band points per slice in a fallibly-reserved flat buffer.
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(n_slices)
        .map_err(|_| Error::AllocationLimitExceeded)?;
    counts.resize(n_slices, 0usize);
    let mut total_band = 0usize;
    for &p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        if p[2] < z_min_m || p[2] > z_max_m {
            continue;
        }
        total_band += 1;
        let z = f64::from(p[2]);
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
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(n_slices + 1)
        .map_err(|_| Error::AllocationLimitExceeded)?;
    let mut running = 0usize;
    offsets.push(0);
    for &c in &counts {
        running += c;
        offsets.push(running);
    }

    let mut flat_pts = Vec::new();
    flat_pts
        .try_reserve_exact(running)
        .map_err(|_| Error::AllocationLimitExceeded)?;
    flat_pts.resize(running, [0.0f64; 2]);
    let mut cursors = Vec::new();
    cursors
        .try_reserve_exact(n_slices)
        .map_err(|_| Error::AllocationLimitExceeded)?;
    cursors.extend_from_slice(&offsets[..n_slices]);
    for &p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        if p[2] < z_min_m || p[2] > z_max_m {
            continue;
        }
        let z = f64::from(p[2]);
        let mut idx = ((z - z_lo) * inv_step) as usize;
        if idx >= n_slices {
            if z <= z_hi + 1e-6 {
                idx = n_slices - 1;
            } else {
                continue;
            }
        }
        let dst_pos = cursors[idx];
        flat_pts[dst_pos] = [f64::from(p[0]), f64::from(p[1])];
        cursors[idx] = dst_pos + 1;
    }

    struct SliceFit {
        cx: f64,
        cy: f64,
        radius: f64,
        sq_residual_sum: f64,
        inlier_count: usize,
    }

    let max_slice_pts = counts.iter().copied().max().unwrap_or(0);
    let mut fits: Vec<SliceFit> = Vec::new();
    fits.try_reserve_exact(n_slices)
        .map_err(|_| Error::AllocationLimitExceeded)?;
    let mut inliers_buf: Vec<[f64; 2]> = Vec::new();
    inliers_buf
        .try_reserve_exact(max_slice_pts)
        .map_err(|_| Error::AllocationLimitExceeded)?;
    let mut angles_buf: Vec<f64> = Vec::new();
    angles_buf
        .try_reserve_exact(max_slice_pts)
        .map_err(|_| Error::AllocationLimitExceeded)?;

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

        // Refine algebraically fitted circle with a few damped geometric Gauss-Newton steps
        // and re-verify fitted radius bounds so a diverging GN step cannot emit an invalid caliper.
        (cx, cy, radius) =
            refine_circle_geometric(&inliers_buf, cx, cy, radius, MIN_RADIUS_M, MAX_RADIUS_M);
        if !cx.is_finite()
            || !cy.is_finite()
            || !radius.is_finite()
            || !(MIN_RADIUS_M..=MAX_RADIUS_M).contains(&radius)
        {
            continue;
        }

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
                    let (fcx, fcy, fr) = refine_circle_geometric(
                        &inliers_buf,
                        cx2,
                        cy2,
                        r2,
                        MIN_RADIUS_M,
                        MAX_RADIUS_M,
                    );
                    if fcx.is_finite()
                        && fcy.is_finite()
                        && fr.is_finite()
                        && (MIN_RADIUS_M..=MAX_RADIUS_M).contains(&fr)
                    {
                        let mut sq_sum2 = 0.0f64;
                        for &p in &inliers_buf {
                            let dx = p[0] - fcx;
                            let dy = p[1] - fcy;
                            let res = sqrt_f64(dx * dx + dy * dy) - fr;
                            sq_sum2 += res * res;
                        }
                        let max_sq_sum =
                            (MAX_SLICE_RMSE_M * MAX_SLICE_RMSE_M) * (inliers_buf.len() as f64);
                        if sq_sum2.is_finite() && sq_sum2 <= sq_sum * 1.05 && sq_sum2 <= max_sq_sum
                        {
                            cx = fcx;
                            cy = fcy;
                            radius = fr;
                            sq_sum = sq_sum2;
                        }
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
    if (src.len() as u64) >= (BVH_NONE as u64) || (dst.len() as u64) >= (BVH_NONE as u64) {
        return Err(Error::InvalidParameter(
            "point cloud exceeds u32 index limit",
        ));
    }
    if cfg.max_iterations == 0 {
        return Err(Error::InvalidParameter("max_iterations must be > 0"));
    }
    if !cfg.max_correspondence_dist_m.is_finite() || cfg.max_correspondence_dist_m <= 0.0 {
        return Err(Error::InvalidParameter(
            "max_correspondence_dist_m must be finite and > 0",
        ));
    }
    if !cfg.epsilon.is_finite() || !(1e-6..1.0).contains(&cfg.epsilon) {
        return Err(Error::InvalidParameter(
            "epsilon must be finite and in [1e-6, 1.0)",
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

/// Single-instruction NaN-free `f32` minimum (`vminss` / `fmin` without IEEE `minNum` guard).
#[inline(always)]
fn fmin_f32(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

/// Single-instruction NaN-free `f32` maximum (`vmaxss` / `fmax` without IEEE `maxNum` guard).
#[inline(always)]
fn fmax_f32(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn aabb_dist_sq(qx: f32, qy: f32, qz: f32, bmin: &[f32; 3], bmax: &[f32; 3]) -> f32 {
    let dx = fmax_f32(fmax_f32(bmin[0] - qx, qx - bmax[0]), 0.0);
    let dy = fmax_f32(fmax_f32(bmin[1] - qy, qy - bmax[1]), 0.0);
    let dz = fmax_f32(fmax_f32(bmin[2] - qz, qz - bmax[2]), 0.0);
    dx * dx + dy * dy + dz * dz
}

struct Bvh3 {
    nodes: Vec<BvhNode>,
    xs: Vec<f32>,
    ys: Vec<f32>,
    zs: Vec<f32>,
    /// Index of each leaf point back into the owning `SpatialGrid3` order.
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

    /// Bounded 1-NN fallback search pre-seeded with `(init_best_pos, init_best_d2, init_second_d2)`
    /// from `SpatialGrid3`, returning `(exact_dst_grid_idx, certified_second_d2_lb)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn nearest_with_bound(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        init_best_d2: f32,
        init_second_d2: f32,
        init_best_pos: u32,
        stack: &mut [(u32, f32); 32],
    ) -> (Option<u32>, f32) {
        if self.nodes.is_empty() {
            return (
                if init_best_pos == BVH_NONE {
                    None
                } else {
                    Some(init_best_pos)
                },
                init_second_d2,
            );
        }

        let mut best_pos = init_best_pos;
        let mut best_d2 = init_best_d2;
        let mut second_d2 = init_second_d2;

        let root = &self.nodes[0];
        let root_d2 = aabb_dist_sq(qx, qy, qz, &root.bmin, &root.bmax);
        if root_d2 >= best_d2 {
            if root_d2 < second_d2 {
                second_d2 = root_d2;
            }
            return (
                if best_pos == BVH_NONE {
                    None
                } else {
                    Some(best_pos)
                },
                second_d2,
            );
        }

        let mut sp = 0usize;
        let mut cur = 0u32;

        loop {
            let node = &self.nodes[cur as usize];
            if node.count != 0 {
                let start = node.offset as usize;
                let end = start + (node.count as usize);
                let xs = &self.xs[start..end];
                let ys = &self.ys[start..end];
                let zs = &self.zs[start..end];
                let gidx = &self.grid_idx[start..end];
                for off in 0..xs.len() {
                    let dx = xs[off] - qx;
                    let dy = ys[off] - qy;
                    let dz = zs[off] - qz;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < second_d2 {
                        let gi = gidx[off];
                        if d2 < best_d2 {
                            if best_pos != gi {
                                second_d2 = best_d2;
                                best_pos = gi;
                            }
                            best_d2 = d2;
                        } else if gi != best_pos {
                            second_d2 = d2;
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
                        } else if dr < second_d2 {
                            second_d2 = dr;
                        }
                        cur = left_idx;
                        continue;
                    }
                    if dl < second_d2 {
                        second_d2 = dl;
                    }
                } else if dr < best_d2 {
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = (left_idx, dl);
                        sp += 1;
                    } else if dl < second_d2 {
                        second_d2 = dl;
                    }
                    cur = right_idx;
                    continue;
                } else if dr < second_d2 {
                    second_d2 = dr;
                }
            }

            loop {
                if sp == 0 {
                    return (
                        if best_pos == BVH_NONE {
                            None
                        } else {
                            Some(best_pos)
                        },
                        second_d2,
                    );
                }
                sp -= 1;
                let (next_idx, min_d2) = stack[sp];
                if min_d2 < best_d2 {
                    cur = next_idx;
                    break;
                }
                if min_d2 < second_d2 {
                    second_d2 = min_d2;
                }
            }
        }
    }

    /// Exact k-NN search over BVH leaves for outlier-skewed clouds where a uniform grid cell
    /// collapses `> MAX_GRID_CELL_POINTS` points.
    #[allow(clippy::too_many_arguments)]
    fn knn(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        k: usize,
        idxs: &mut [u32],
        dists: &mut [f32],
        stack: &mut [(u32, f32); 32],
    ) -> usize {
        if self.nodes.is_empty() || k == 0 {
            return 0;
        }
        let mut filled = 0usize;
        let mut worst_d2 = f32::INFINITY;
        let mut sp = 0usize;
        let mut cur = 0u32;

        loop {
            let node = &self.nodes[cur as usize];
            if node.count != 0 {
                let start = node.offset as usize;
                let end = start + (node.count as usize);
                let xs = &self.xs[start..end];
                let ys = &self.ys[start..end];
                let zs = &self.zs[start..end];
                let mut off = 0usize;
                if filled < k {
                    let take = (k - filled).min(xs.len());
                    while off < take {
                        let dx = xs[off] - qx;
                        let dy = ys[off] - qy;
                        let dz = zs[off] - qz;
                        dists[filled] = dx * dx + dy * dy + dz * dz;
                        idxs[filled] = (start + off) as u32;
                        filled += 1;
                        off += 1;
                    }
                    if filled == k {
                        heapify_max_slice(dists, idxs, k);
                        worst_d2 = dists[0];
                    }
                }
                if filled == k {
                    if worst_d2 == 0.0 {
                        return k;
                    }
                    let mut w = worst_d2;
                    while off < xs.len() {
                        let dx = xs[off] - qx;
                        let dy = ys[off] - qy;
                        let dz = zs[off] - qz;
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 < w {
                            dists[0] = d2;
                            idxs[0] = (start + off) as u32;
                            sift_down_max_slice(dists, idxs, k, 0);
                            w = dists[0];
                            if w == 0.0 {
                                return k;
                            }
                        }
                        off += 1;
                    }
                    worst_d2 = w;
                }
            } else {
                let left_idx = cur + 1;
                let right_idx = node.offset;
                let ln = &self.nodes[left_idx as usize];
                let rn = &self.nodes[right_idx as usize];
                let dl = aabb_dist_sq(qx, qy, qz, &ln.bmin, &ln.bmax);
                let dr = aabb_dist_sq(qx, qy, qz, &rn.bmin, &rn.bmax);

                let (near_idx, near_d2, far_idx, far_d2) = if dl <= dr {
                    (left_idx, dl, right_idx, dr)
                } else {
                    (right_idx, dr, left_idx, dl)
                };

                if filled < k || near_d2 < worst_d2 {
                    if (filled < k || far_d2 < worst_d2) && sp < stack.len() {
                        stack[sp] = (far_idx, far_d2);
                        sp += 1;
                    }
                    cur = near_idx;
                    continue;
                }
            }

            loop {
                if sp == 0 {
                    return filled;
                }
                sp -= 1;
                let (next_idx, min_d2) = stack[sp];
                if filled < k || min_d2 < worst_d2 {
                    cur = next_idx;
                    break;
                }
            }
        }
    }
}

/// Maximum points in a single `SpatialGrid3` cell before falling back to `Bvh3`
/// for k-NN normal estimation and 1-NN queries (avoids quadratic scans under global outliers).
const MAX_GRID_CELL_POINTS: usize = 256;

// ---------------------------------------------------------------------------
// Uniform 3D Spatial Grid for Exact k-NN Normals and O(1)+Bitmask 1-NN Search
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

/// Pre-shifted `[ix, iy, iz]` LUT indices in `{0, 1, 2}` corresponding to `NBR_OFFSETS_26`.
const NBR_LUT_26: [(u8, u8, u8); 26] = [
    (0, 1, 1),
    (2, 1, 1),
    (1, 0, 1),
    (1, 2, 1),
    (1, 1, 0),
    (1, 1, 2),
    (0, 0, 1),
    (2, 0, 1),
    (0, 2, 1),
    (2, 2, 1),
    (0, 1, 0),
    (2, 1, 0),
    (0, 1, 2),
    (2, 1, 2),
    (1, 0, 0),
    (1, 2, 0),
    (1, 0, 2),
    (1, 2, 2),
    (0, 0, 0),
    (2, 0, 0),
    (0, 2, 0),
    (2, 2, 0),
    (0, 0, 2),
    (2, 0, 2),
    (0, 2, 2),
    (2, 2, 2),
];

const fn nbr_axis_mask(axis: usize, sign: i8) -> u32 {
    let mut mask = 0u32;
    let mut i = 0usize;
    while i < 26 {
        let (ox, oy, oz) = NBR_OFFSETS_26[i];
        let v = match axis {
            0 => ox,
            1 => oy,
            _ => oz,
        };
        if v == sign {
            mask |= 1u32 << i;
        }
        i += 1;
    }
    mask
}

/// 9-bit half-space masks for the 6 faces of the 3x3x3 neighborhood (`NBR_OFFSETS_26`).
const NBR_MASK_X_NEG: u32 = nbr_axis_mask(0, -1);
const NBR_MASK_X_POS: u32 = nbr_axis_mask(0, 1);
const NBR_MASK_Y_NEG: u32 = nbr_axis_mask(1, -1);
const NBR_MASK_Y_POS: u32 = nbr_axis_mask(1, 1);
const NBR_MASK_Z_NEG: u32 = nbr_axis_mask(2, -1);
const NBR_MASK_Z_POS: u32 = nbr_axis_mask(2, 1);

const OCC_NONE: u16 = u16::MAX;

/// Compact 32-byte occupied cell descriptor (2 per 64 B cache line, zero straddling).
#[derive(Clone, Copy)]
struct OccCell {
    bmin: [f32; 3],
    bmax: [f32; 3],
    start: u32,
    end: u32,
}

enum GridNearest {
    Exact {
        best: Option<u32>,
        second_d2: f32,
    },
    NeedFallback {
        best_pos: u32,
        best_d2: f32,
        second_d2: f32,
        /// Optional `(cx, cy, cz)` whose 3x3x3 neighborhood was already scanned.
        skip_box: Option<(usize, usize, usize)>,
    },
}

struct SpatialGrid3 {
    bmin: [f32; 3],
    bmax: [f32; 3],
    h: f32,
    inv_h: f32,
    eps_wall: f32,
    max_cell_len: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    offsets: Vec<u32>,
    /// Per-cell 26-bit mask of in-bounds non-empty neighbors in `NBR_OFFSETS_26` order.
    nbr_mask: Vec<u32>,
    /// Linear cell index -> index into `occ_cells` (`OCC_NONE` for empty cells; `<= 32_768` total).
    cell_to_occ: Vec<u16>,
    /// Per-Z-slice prefix-sum offsets into `occ_cells` (length `nz + 1`, sorted by `cz`).
    z_occ_offsets: Vec<u16>,
    /// Precomputed signed linear cell deltas for `NBR_OFFSETS_26`.
    cell_deltas: [isize; 26],
    /// Compact 32-byte list of non-empty cells with tight per-cell AABBs (L1-resident).
    occ_cells: Vec<OccCell>,
    /// Grid coordinates `[cx, cy, cz]` (`<= 63`) parallel to `occ_cells`, kept cold from AABB scans.
    occ_coords: Vec<[u8; 3]>,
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
    fn build_from_aos(
        pts: &[[f32; 3]],
        bmin: [f32; 3],
        bmax: [f32; 3],
        k: usize,
    ) -> Result<Self, Error> {
        let n = pts.len();
        if (n as u64) >= (BVH_NONE as u64) {
            return Err(Error::InvalidParameter(
                "point cloud exceeds u32 index limit",
            ));
        }
        let (h, nx, ny, nz) = choose_spatial_grid_dims(bmin, bmax, n, k);
        let inv_h = 1.0 / h;
        let max_abs_coord = bmin[0]
            .abs()
            .max(bmax[0].abs())
            .max(bmin[1].abs())
            .max(bmax[1].abs())
            .max(bmin[2].abs())
            .max(bmax[2].abs());
        let eps_wall = (1e-5 * h).max(4.0 * f32::EPSILON * max_abs_coord);
        let total_cells = nx * ny * nz;

        let mut counts = vec![0u32; total_cells];
        let mut pt_cells = Vec::with_capacity(n);
        let nx_m1 = nx - 1;
        let ny_m1 = ny - 1;
        let nz_m1 = nz - 1;
        for &p in pts {
            let cx = (((p[0] - bmin[0]) * inv_h).max(0.0) as usize).min(nx_m1);
            let cy = (((p[1] - bmin[1]) * inv_h).max(0.0) as usize).min(ny_m1);
            let cz = (((p[2] - bmin[2]) * inv_h).max(0.0) as usize).min(nz_m1);
            let cell = (cz * ny + cy) * nx + cx;
            counts[cell] += 1;
            pt_cells.push(cell as u16);
        }

        let mut offsets = Vec::with_capacity(total_cells + 1);
        let mut running = 0u32;
        offsets.push(0);
        for c in &mut counts {
            let start = running;
            running += *c;
            *c = start;
            offsets.push(running);
        }

        // Reuse `counts` as write cursors and cached `pt_cells` (zero second quantization pass).
        let cursors = &mut counts;
        let mut xs = vec![0.0f32; n];
        let mut ys = vec![0.0f32; n];
        let mut zs = vec![0.0f32; n];

        for (&p, &cell_u16) in pts.iter().zip(pt_cells.iter()) {
            let cell = cell_u16 as usize;
            let dst = cursors[cell] as usize;
            cursors[cell] = (dst + 1) as u32;
            xs[dst] = p[0];
            ys[dst] = p[1];
            zs[dst] = p[2];
        }
        drop(pt_cells);

        let mut cell_deltas = [0isize; 26];
        let stride_y = nx as isize;
        let stride_z = (nx * ny) as isize;
        for (b, &(ox, oy, oz)) in NBR_OFFSETS_26.iter().enumerate() {
            cell_deltas[b] = (ox as isize) + (oy as isize) * stride_y + (oz as isize) * stride_z;
        }

        // Build compact 32 B tight-AABB occupied cell list + per-cell 26-bit non-empty
        // neighbor mask + Z-slice prefix offsets in O(occ_cells + n).
        let mut occ_cells = Vec::new();
        let mut occ_coords = Vec::new();
        let mut nbr_mask = vec![0u32; total_cells];
        let mut cell_to_occ = vec![OCC_NONE; total_cells];
        let mut z_occ_offsets = Vec::with_capacity(nz + 1);
        let mut max_cell_len = 0usize;
        z_occ_offsets.push(0);
        for cz in 0..nz {
            let z_off = cz * ny;
            for cy in 0..ny {
                let rb = (z_off + cy) * nx;
                for cx in 0..nx {
                    let cell = rb + cx;
                    let s = offsets[cell] as usize;
                    let e = offsets[cell + 1] as usize;
                    if s == e {
                        continue;
                    }
                    let cell_len = e - s;
                    if cell_len > max_cell_len {
                        max_cell_len = cell_len;
                    }
                    let mut cmin = [xs[s], ys[s], zs[s]];
                    let mut cmax = cmin;
                    for i in (s + 1)..e {
                        let x = xs[i];
                        let y = ys[i];
                        let z = zs[i];
                        if x < cmin[0] {
                            cmin[0] = x;
                        } else if x > cmax[0] {
                            cmax[0] = x;
                        }
                        if y < cmin[1] {
                            cmin[1] = y;
                        } else if y > cmax[1] {
                            cmax[1] = y;
                        }
                        if z < cmin[2] {
                            cmin[2] = z;
                        } else if z > cmax[2] {
                            cmax[2] = z;
                        }
                    }
                    let occ_idx = occ_cells.len() as u16;
                    cell_to_occ[cell] = occ_idx;
                    occ_cells.push(OccCell {
                        bmin: cmin,
                        bmax: cmax,
                        start: s as u32,
                        end: e as u32,
                    });
                    occ_coords.push([cx as u8, cy as u8, cz as u8]);

                    // Mark this occupied cell in each of its 26 neighboring cells' `nbr_mask`.
                    // Neighbor at `(cx - ox, cy - oy, cz - oz)` sees `cell` at offset `+(ox, oy, oz)`.
                    for (b, &(ox, oy, oz)) in NBR_OFFSETS_26.iter().enumerate() {
                        let tx = (cx as isize) - (ox as isize);
                        let ty = (cy as isize) - (oy as isize);
                        let tz = (cz as isize) - (oz as isize);
                        if tx >= 0
                            && tx < (nx as isize)
                            && ty >= 0
                            && ty < (ny as isize)
                            && tz >= 0
                            && tz < (nz as isize)
                        {
                            let tcell = ((tz as usize) * ny + (ty as usize)) * nx + (tx as usize);
                            nbr_mask[tcell] |= 1u32 << b;
                        }
                    }
                }
            }
            z_occ_offsets.push(occ_cells.len() as u16);
        }

        Ok(Self {
            bmin,
            bmax,
            h,
            inv_h,
            eps_wall,
            max_cell_len,
            nx,
            ny,
            nz,
            offsets,
            nbr_mask,
            cell_to_occ,
            z_occ_offsets,
            cell_deltas,
            occ_cells,
            occ_coords,
            xs,
            ys,
            zs,
        })
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn scan_range_nearest<const TRACK_SECOND: bool>(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        s: usize,
        e: usize,
        best_pos: &mut u32,
        best_d2: &mut f32,
        second_d2: &mut f32,
    ) {
        if s >= e {
            return;
        }
        let xs = &self.xs[s..e];
        let ys = &self.ys[s..e];
        let zs = &self.zs[s..e];
        let mut bd2 = *best_d2;
        let mut bp = *best_pos;

        if !TRACK_SECOND {
            if xs.len() >= 8 {
                let (d2, rel) = min_dist_sq_soa(qx, qy, qz, xs, ys, zs);
                if d2 < bd2 {
                    *best_d2 = d2;
                    *best_pos = (s + rel) as u32;
                }
                return;
            }
            for off in 0..xs.len() {
                let dx = xs[off] - qx;
                let dy = ys[off] - qy;
                let dz = zs[off] - qz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < bd2 {
                    bd2 = d2;
                    bp = (s + off) as u32;
                }
            }
            *best_d2 = bd2;
            *best_pos = bp;
            return;
        }

        if xs.len() >= 4 {
            scan_range_nearest_pair(qx, qy, qz, xs, ys, zs, s, best_pos, best_d2, second_d2);
            return;
        }

        let mut sd2 = *second_d2;
        let s_u32 = s as u32;
        let e_u32 = e as u32;
        if bp < s_u32 || bp >= e_u32 {
            // Fast path: `best_pos` is outside `[s, e)`, so no point here can equal `bp`.
            for off in 0..xs.len() {
                let dx = xs[off] - qx;
                let dy = ys[off] - qy;
                let dz = zs[off] - qz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < sd2 {
                    if d2 < bd2 {
                        sd2 = bd2;
                        bd2 = d2;
                        bp = s_u32 + (off as u32);
                    } else {
                        sd2 = d2;
                    }
                }
            }
        } else {
            for off in 0..xs.len() {
                let dx = xs[off] - qx;
                let dy = ys[off] - qy;
                let dz = zs[off] - qz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < sd2 {
                    let idx = s_u32 + (off as u32);
                    if d2 < bd2 {
                        if bp != idx {
                            sd2 = bd2;
                            bp = idx;
                        }
                        bd2 = d2;
                    } else if idx != bp {
                        sd2 = d2;
                    }
                }
            }
        }
        *best_d2 = bd2;
        *second_d2 = sd2;
        *best_pos = bp;
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn scan_z_slice_nearest_all<const TRACK_SECOND: bool>(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        zz: usize,
        best_pos: &mut u32,
        best_d2: &mut f32,
        second_d2: &mut f32,
    ) {
        let zs = self.z_occ_offsets[zz] as usize;
        let ze = self.z_occ_offsets[zz + 1] as usize;
        for oc in &self.occ_cells[zs..ze] {
            let cell_d2 = aabb_dist_sq(qx, qy, qz, &oc.bmin, &oc.bmax);
            if cell_d2 < *best_d2 {
                self.scan_range_nearest::<TRACK_SECOND>(
                    qx,
                    qy,
                    qz,
                    oc.start as usize,
                    oc.end as usize,
                    best_pos,
                    best_d2,
                    second_d2,
                );
            } else if TRACK_SECOND && cell_d2 < *second_d2 {
                *second_d2 = cell_d2;
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn scan_z_slice_nearest_skip<const TRACK_SECOND: bool>(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        zz: usize,
        cx: usize,
        cy: usize,
        best_pos: &mut u32,
        best_d2: &mut f32,
        second_d2: &mut f32,
    ) {
        let zs = self.z_occ_offsets[zz] as usize;
        let ze = self.z_occ_offsets[zz + 1] as usize;
        let cells = &self.occ_cells[zs..ze];
        let coords = &self.occ_coords[zs..ze];
        for (oc, coord) in cells.iter().zip(coords.iter()) {
            if (coord[0] as usize).abs_diff(cx) <= 1 && (coord[1] as usize).abs_diff(cy) <= 1 {
                continue;
            }
            let cell_d2 = aabb_dist_sq(qx, qy, qz, &oc.bmin, &oc.bmax);
            if cell_d2 < *best_d2 {
                self.scan_range_nearest::<TRACK_SECOND>(
                    qx,
                    qy,
                    qz,
                    oc.start as usize,
                    oc.end as usize,
                    best_pos,
                    best_d2,
                    second_d2,
                );
            } else if TRACK_SECOND && cell_d2 < *second_d2 {
                *second_d2 = cell_d2;
            }
        }
    }

    /// Exact fallback 1-NN expanding Z-slices outward from `q.z`, terminating each Z direction
    /// as soon as the Z-slab squared distance exceeds `best_d2` (skipping ~75–85% of slices on
    /// vertical stems while remaining 100% exact).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn fallback_nearest_occ_cells<const TRACK_SECOND: bool>(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        mut best_pos: u32,
        mut best_d2: f32,
        mut second_d2: f32,
        skip_box: Option<(usize, usize, usize)>,
    ) -> (Option<u32>, f32) {
        let nz = self.nz;
        if nz == 0 {
            return (
                if best_pos == BVH_NONE {
                    None
                } else {
                    Some(best_pos)
                },
                second_d2,
            );
        }
        let h = self.h;
        let eps_wall = fmax_f32(self.eps_wall, 4.0 * f32::EPSILON * qz.abs());
        let cz0 = (fmax_f32((qz - self.bmin[2]) * self.inv_h, 0.0) as usize).min(nz - 1);

        // Scan query's own Z-slice first.
        match skip_box {
            Some((cx, cy, cz)) if cz0.abs_diff(cz) <= 1 => {
                self.scan_z_slice_nearest_skip::<TRACK_SECOND>(
                    qx,
                    qy,
                    qz,
                    cz0,
                    cx,
                    cy,
                    &mut best_pos,
                    &mut best_d2,
                    &mut second_d2,
                );
            }
            _ => {
                self.scan_z_slice_nearest_all::<TRACK_SECOND>(
                    qx,
                    qy,
                    qz,
                    cz0,
                    &mut best_pos,
                    &mut best_d2,
                    &mut second_d2,
                );
            }
        }

        // Expand outward in alternating -Z / +Z slices; stop each direction once dz^2 >= best_d2.
        let mut lo_active = cz0 > 0;
        let mut hi_active = cz0 + 1 < nz;
        let mut d = 1usize;
        while lo_active || hi_active {
            if lo_active {
                let zz = cz0 - d;
                let z_hi_slab = self.bmin[2] + ((zz + 1) as f32) * h;
                let dz = fmax_f32((qz - z_hi_slab) - eps_wall, 0.0);
                let dz2 = dz * dz;
                if dz2 < best_d2 {
                    match skip_box {
                        Some((cx, cy, cz)) if zz.abs_diff(cz) <= 1 => {
                            self.scan_z_slice_nearest_skip::<TRACK_SECOND>(
                                qx,
                                qy,
                                qz,
                                zz,
                                cx,
                                cy,
                                &mut best_pos,
                                &mut best_d2,
                                &mut second_d2,
                            );
                        }
                        _ => {
                            self.scan_z_slice_nearest_all::<TRACK_SECOND>(
                                qx,
                                qy,
                                qz,
                                zz,
                                &mut best_pos,
                                &mut best_d2,
                                &mut second_d2,
                            );
                        }
                    }
                    lo_active = zz > 0;
                } else {
                    if TRACK_SECOND && dz2 < second_d2 {
                        second_d2 = dz2;
                    }
                    lo_active = false;
                }
            }
            if hi_active {
                let zz = cz0 + d;
                let z_lo_slab = self.bmin[2] + (zz as f32) * h;
                let dz = fmax_f32((z_lo_slab - qz) - eps_wall, 0.0);
                let dz2 = dz * dz;
                if dz2 < best_d2 {
                    match skip_box {
                        Some((cx, cy, cz)) if zz.abs_diff(cz) <= 1 => {
                            self.scan_z_slice_nearest_skip::<TRACK_SECOND>(
                                qx,
                                qy,
                                qz,
                                zz,
                                cx,
                                cy,
                                &mut best_pos,
                                &mut best_d2,
                                &mut second_d2,
                            );
                        }
                        _ => {
                            self.scan_z_slice_nearest_all::<TRACK_SECOND>(
                                qx,
                                qy,
                                qz,
                                zz,
                                &mut best_pos,
                                &mut best_d2,
                                &mut second_d2,
                            );
                        }
                    }
                    hi_active = zz + 1 < nz;
                } else {
                    if TRACK_SECOND && dz2 < second_d2 {
                        second_d2 = dz2;
                    }
                    hi_active = false;
                }
            }
            d += 1;
        }

        (
            if best_pos == BVH_NONE {
                None
            } else {
                Some(best_pos)
            },
            second_d2,
        )
    }

    /// Hint-accelerated O(1) cell + bitmask-pruned 3x3x3 exact 1-NN search returning both
    /// the exact 1-NN and (when `TRACK_SECOND`) a certified lower bound on 2nd-NN distance.
    #[inline]
    fn nearest_hinted<const TRACK_SECOND: bool>(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        max_dist_sq: f32,
        hint_pos: u32,
    ) -> GridNearest {
        let mut best_pos = BVH_NONE;
        let mut best_d2 = max_dist_sq;
        let mut second_d2 = f32::INFINITY;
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
            let box_d2 = aabb_dist_sq(qx, qy, qz, &self.bmin, &self.bmax);
            if box_d2 >= best_d2 {
                if TRACK_SECOND && box_d2 < second_d2 {
                    second_d2 = box_d2;
                }
                return GridNearest::Exact {
                    best: if best_pos == BVH_NONE {
                        None
                    } else {
                        Some(best_pos)
                    },
                    second_d2,
                };
            }
            return GridNearest::NeedFallback {
                best_pos,
                best_d2,
                second_d2,
                skip_box: None,
            };
        }

        let cx = (((qx - self.bmin[0]) * self.inv_h) as usize).min(self.nx - 1);
        let cy = (((qy - self.bmin[1]) * self.inv_h) as usize).min(self.ny - 1);
        let cz = (((qz - self.bmin[2]) * self.inv_h) as usize).min(self.nz - 1);

        // Scan query's own cell first.
        let own_cell = (cz * self.ny + cy) * self.nx + cx;
        let own_s = self.offsets[own_cell] as usize;
        let own_e = self.offsets[own_cell + 1] as usize;
        let mask0 = self.nbr_mask[own_cell];
        if own_s == own_e && mask0 == 0 {
            // Entire 3x3x3 neighborhood is empty: jump straight to Z-outward fallback.
            return GridNearest::NeedFallback {
                best_pos,
                best_d2,
                second_d2,
                skip_box: Some((cx, cy, cz)),
            };
        }
        self.scan_range_nearest::<TRACK_SECOND>(
            qx,
            qy,
            qz,
            own_s,
            own_e,
            &mut best_pos,
            &mut best_d2,
            &mut second_d2,
        );

        // Conservative distances to own cell walls and outer 3x3x3 boundary.
        let h = self.h;
        let eps_wall = self.eps_wall;
        let h_safe = fmax_f32(h - eps_wall, 0.0);
        let dx_lo = if cx == 0 {
            f32::INFINITY
        } else {
            fmax_f32((qx - (self.bmin[0] + (cx as f32) * h)) - eps_wall, 0.0)
        };
        let dx_hi = if cx + 1 >= self.nx {
            f32::INFINITY
        } else {
            fmax_f32(
                ((self.bmin[0] + ((cx + 1) as f32) * h) - qx) - eps_wall,
                0.0,
            )
        };
        let dy_lo = if cy == 0 {
            f32::INFINITY
        } else {
            fmax_f32((qy - (self.bmin[1] + (cy as f32) * h)) - eps_wall, 0.0)
        };
        let dy_hi = if cy + 1 >= self.ny {
            f32::INFINITY
        } else {
            fmax_f32(
                ((self.bmin[1] + ((cy + 1) as f32) * h) - qy) - eps_wall,
                0.0,
            )
        };
        let dz_lo = if cz == 0 {
            f32::INFINITY
        } else {
            fmax_f32((qz - (self.bmin[2] + (cz as f32) * h)) - eps_wall, 0.0)
        };
        let dz_hi = if cz + 1 >= self.nz {
            f32::INFINITY
        } else {
            fmax_f32(
                ((self.bmin[2] + ((cz + 1) as f32) * h) - qz) - eps_wall,
                0.0,
            )
        };

        let rx_lo = if cx <= 1 {
            f32::INFINITY
        } else {
            dx_lo + h_safe
        };
        let rx_hi = if cx + 2 >= self.nx {
            f32::INFINITY
        } else {
            dx_hi + h_safe
        };
        let ry_lo = if cy <= 1 {
            f32::INFINITY
        } else {
            dy_lo + h_safe
        };
        let ry_hi = if cy + 2 >= self.ny {
            f32::INFINITY
        } else {
            dy_hi + h_safe
        };
        let rz_lo = if cz <= 1 {
            f32::INFINITY
        } else {
            dz_lo + h_safe
        };
        let rz_hi = if cz + 2 >= self.nz {
            f32::INFINITY
        } else {
            dz_hi + h_safe
        };
        let r_outer = fmin_f32(
            fmin_f32(fmin_f32(rx_lo, rx_hi), fmin_f32(ry_lo, ry_hi)),
            fmin_f32(rz_lo, rz_hi),
        );
        let r_outer_sq = if r_outer.is_finite() {
            r_outer * r_outer
        } else {
            f32::INFINITY
        };

        // Empty-slab-aware own-cell bound: when all 9 neighbors in a face half-space are
        // empty, any point past that wall must lie at least `d_wall + h_safe` away.
        let ex_lo = if (mask0 & NBR_MASK_X_NEG) != 0 {
            dx_lo
        } else {
            rx_lo
        };
        let ex_hi = if (mask0 & NBR_MASK_X_POS) != 0 {
            dx_hi
        } else {
            rx_hi
        };
        let ey_lo = if (mask0 & NBR_MASK_Y_NEG) != 0 {
            dy_lo
        } else {
            ry_lo
        };
        let ey_hi = if (mask0 & NBR_MASK_Y_POS) != 0 {
            dy_hi
        } else {
            ry_hi
        };
        let ez_lo = if (mask0 & NBR_MASK_Z_NEG) != 0 {
            dz_lo
        } else {
            rz_lo
        };
        let ez_hi = if (mask0 & NBR_MASK_Z_POS) != 0 {
            dz_hi
        } else {
            rz_hi
        };
        let min_own = fmin_f32(
            fmin_f32(fmin_f32(ex_lo, ex_hi), fmin_f32(ey_lo, ey_hi)),
            fmin_f32(ez_lo, ez_hi),
        );
        let min_own_sq = if min_own.is_finite() {
            min_own * min_own
        } else {
            f32::INFINITY
        };
        if best_d2 <= min_own_sq {
            if TRACK_SECOND && second_d2 > min_own_sq {
                // Tighten `second_d2` against occupied 3x3x3 neighbor tight AABBs (zero point
                // scans) + `r_outer_sq` so wall proximity does not clip the Elkan certificate.
                let mut mask = mask0;
                if mask != 0 {
                    let lb_x = [dx_lo * dx_lo, 0.0, dx_hi * dx_hi];
                    let lb_y = [dy_lo * dy_lo, 0.0, dy_hi * dy_hi];
                    let lb_z = [dz_lo * dz_lo, 0.0, dz_hi * dz_hi];
                    let own_i = own_cell as isize;
                    while mask != 0 {
                        let b = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let (ix, iy, iz) = NBR_LUT_26[b];
                        let lb = lb_x[ix as usize] + lb_y[iy as usize] + lb_z[iz as usize];
                        if lb < second_d2 {
                            let ncell = (own_i + self.cell_deltas[b]) as usize;
                            let occ = &self.occ_cells[self.cell_to_occ[ncell] as usize];
                            let cd2 = aabb_dist_sq(qx, qy, qz, &occ.bmin, &occ.bmax);
                            if cd2 < second_d2 {
                                second_d2 = cd2;
                            }
                        }
                    }
                }
                if r_outer_sq < second_d2 {
                    second_d2 = r_outer_sq;
                }
            }
            return GridNearest::Exact {
                best: if best_pos == BVH_NONE {
                    None
                } else {
                    Some(best_pos)
                },
                second_d2,
            };
        }

        // Visit ONLY in-bounds non-empty 3x3x3 neighbors via precomputed 26-bit mask,
        // pruning first by cell wall and then by exact tight per-cell AABB.
        let mut mask = mask0;
        if mask != 0 {
            let lb_x = [dx_lo * dx_lo, 0.0, dx_hi * dx_hi];
            let lb_y = [dy_lo * dy_lo, 0.0, dy_hi * dy_hi];
            let lb_z = [dz_lo * dz_lo, 0.0, dz_hi * dz_hi];
            let own_i = own_cell as isize;
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let (ix, iy, iz) = NBR_LUT_26[b];
                let lb = lb_x[ix as usize] + lb_y[iy as usize] + lb_z[iz as usize];
                if lb < best_d2 {
                    let ncell = (own_i + self.cell_deltas[b]) as usize;
                    let occ = &self.occ_cells[self.cell_to_occ[ncell] as usize];
                    let cd2 = aabb_dist_sq(qx, qy, qz, &occ.bmin, &occ.bmax);
                    if cd2 < best_d2 {
                        self.scan_range_nearest::<TRACK_SECOND>(
                            qx,
                            qy,
                            qz,
                            occ.start as usize,
                            occ.end as usize,
                            &mut best_pos,
                            &mut best_d2,
                            &mut second_d2,
                        );
                    } else if TRACK_SECOND && cd2 < second_d2 {
                        second_d2 = cd2;
                    }
                } else if TRACK_SECOND && lb < second_d2 {
                    let ncell = (own_i + self.cell_deltas[b]) as usize;
                    let occ = &self.occ_cells[self.cell_to_occ[ncell] as usize];
                    let cd2 = aabb_dist_sq(qx, qy, qz, &occ.bmin, &occ.bmax);
                    if cd2 < second_d2 {
                        second_d2 = cd2;
                    }
                }
            }
        }

        // Certify against the outer 3x3x3 boundary.
        if best_d2 <= r_outer_sq {
            if TRACK_SECOND && r_outer_sq < second_d2 {
                second_d2 = r_outer_sq;
            }
            GridNearest::Exact {
                best: if best_pos == BVH_NONE {
                    None
                } else {
                    Some(best_pos)
                },
                second_d2,
            }
        } else {
            GridNearest::NeedFallback {
                best_pos,
                best_d2,
                second_d2,
                skip_box: Some((cx, cy, cz)),
            }
        }
    }

    /// Specialized branchless top-12 k-NN normal estimator (default `k_neighbors = 12`).
    /// Eliminates binary max-heap `sift_down` branch mispredicts via a 4-way parallel
    /// fixed-size argmax over `[f32; 12]` and direct Manhattan-ordered 3x3x3 pruning.
    fn compute_unit_normals_k12(&self) -> Vec<[f32; 3]> {
        let n = self.xs.len();
        let mut normals = vec![[0.0f32; 3]; n];
        let mut idxs = [0u32; 12];
        let mut dists = [0.0f32; 12];
        let mut nbrs1 = [(0u32, 0u32, [0.0f32; 3], [0.0f32; 3]); 26];

        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let h = self.h;
        let eps_wall = self.eps_wall;
        let h_safe = fmax_f32(h - eps_wall, 0.0);
        let bmin = self.bmin;

        for (oc, coord) in self.occ_cells.iter().zip(self.occ_coords.iter()) {
            let cx = coord[0] as usize;
            let cy = coord[1] as usize;
            let cz = coord[2] as usize;
            let c_start = oc.start as usize;
            let c_end = oc.end as usize;
            let cell = (cz * ny + cy) * nx + cx;

            let x_cell_lo = bmin[0] + (cx as f32) * h;
            let x_cell_hi = bmin[0] + ((cx + 1) as f32) * h;
            let y_cell_lo = bmin[1] + (cy as f32) * h;
            let y_cell_hi = bmin[1] + ((cy + 1) as f32) * h;
            let z_cell_lo = bmin[2] + (cz as f32) * h;
            let z_cell_hi = bmin[2] + ((cz + 1) as f32) * h;

            let mask0 = self.nbr_mask[cell];
            let mut n_nbrs1 = 0usize;
            let mut mask = mask0;
            let cell_i = cell as isize;
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let ncell = (cell_i + self.cell_deltas[b]) as usize;
                let nocc = &self.occ_cells[self.cell_to_occ[ncell] as usize];
                nbrs1[n_nbrs1] = (nocc.start, nocc.end, nocc.bmin, nocc.bmax);
                n_nbrs1 += 1;
            }

            let has_xn = (mask0 & NBR_MASK_X_NEG) != 0;
            let has_xp = (mask0 & NBR_MASK_X_POS) != 0;
            let has_yn = (mask0 & NBR_MASK_Y_NEG) != 0;
            let has_yp = (mask0 & NBR_MASK_Y_POS) != 0;
            let has_zn = (mask0 & NBR_MASK_Z_NEG) != 0;
            let has_zp = (mask0 & NBR_MASK_Z_POS) != 0;

            for i in c_start..c_end {
                let qx = self.xs[i];
                let qy = self.ys[i];
                let qz = self.zs[i];

                let mut filled = 0usize;
                let mut worst_d2 = f32::INFINITY;
                let mut worst_slot = 0usize;
                self.scan_cell_top12(
                    qx,
                    qy,
                    qz,
                    c_start,
                    c_end,
                    &mut filled,
                    &mut worst_d2,
                    &mut worst_slot,
                    &mut idxs,
                    &mut dists,
                );

                let dx_neg = if cx == 0 {
                    f32::INFINITY
                } else {
                    fmax_f32((qx - x_cell_lo) - eps_wall, 0.0)
                };
                let dx_pos = if cx + 1 >= nx {
                    f32::INFINITY
                } else {
                    fmax_f32((x_cell_hi - qx) - eps_wall, 0.0)
                };
                let dy_neg = if cy == 0 {
                    f32::INFINITY
                } else {
                    fmax_f32((qy - y_cell_lo) - eps_wall, 0.0)
                };
                let dy_pos = if cy + 1 >= ny {
                    f32::INFINITY
                } else {
                    fmax_f32((y_cell_hi - qy) - eps_wall, 0.0)
                };
                let dz_neg = if cz == 0 {
                    f32::INFINITY
                } else {
                    fmax_f32((qz - z_cell_lo) - eps_wall, 0.0)
                };
                let dz_pos = if cz + 1 >= nz {
                    f32::INFINITY
                } else {
                    fmax_f32((z_cell_hi - qz) - eps_wall, 0.0)
                };

                let rx_lo = if cx <= 1 {
                    f32::INFINITY
                } else {
                    dx_neg + h_safe
                };
                let rx_hi = if cx + 2 >= nx {
                    f32::INFINITY
                } else {
                    dx_pos + h_safe
                };
                let ry_lo = if cy <= 1 {
                    f32::INFINITY
                } else {
                    dy_neg + h_safe
                };
                let ry_hi = if cy + 2 >= ny {
                    f32::INFINITY
                } else {
                    dy_pos + h_safe
                };
                let rz_lo = if cz <= 1 {
                    f32::INFINITY
                } else {
                    dz_neg + h_safe
                };
                let rz_hi = if cz + 2 >= nz {
                    f32::INFINITY
                } else {
                    dz_pos + h_safe
                };

                let min_own = fmin_f32(
                    fmin_f32(
                        fmin_f32(
                            if has_xn { dx_neg } else { rx_lo },
                            if has_xp { dx_pos } else { rx_hi },
                        ),
                        fmin_f32(
                            if has_yn { dy_neg } else { ry_lo },
                            if has_yp { dy_pos } else { ry_hi },
                        ),
                    ),
                    fmin_f32(
                        if has_zn { dz_neg } else { rz_lo },
                        if has_zp { dz_pos } else { rz_hi },
                    ),
                );

                if !(filled == 12 && (!min_own.is_finite() || worst_d2 <= min_own * min_own)) {
                    for &(s, e, nbmin, nbmax) in &nbrs1[..n_nbrs1] {
                        if filled == 12 && aabb_dist_sq(qx, qy, qz, &nbmin, &nbmax) >= worst_d2 {
                            continue;
                        }
                        self.scan_cell_top12(
                            qx,
                            qy,
                            qz,
                            s as usize,
                            e as usize,
                            &mut filled,
                            &mut worst_d2,
                            &mut worst_slot,
                            &mut idxs,
                            &mut dists,
                        );
                    }

                    let r_xy = fmin_f32(fmin_f32(rx_lo, rx_hi), fmin_f32(ry_lo, ry_hi));
                    let r_safe1 = fmin_f32(r_xy, fmin_f32(rz_lo, rz_hi));

                    if !(filled == 12 && (!r_safe1.is_finite() || worst_d2 <= r_safe1 * r_safe1)) {
                        let r_xy_sq = if r_xy.is_finite() {
                            r_xy * r_xy
                        } else {
                            f32::INFINITY
                        };

                        if filled < 12 || worst_d2 > r_xy_sq {
                            let zs0 = self.z_occ_offsets[cz] as usize;
                            let ze0 = self.z_occ_offsets[cz + 1] as usize;
                            let cells = &self.occ_cells[zs0..ze0];
                            let coords = &self.occ_coords[zs0..ze0];
                            for (other, ocoord) in cells.iter().zip(coords.iter()) {
                                if (ocoord[0] as usize).abs_diff(cx) <= 1
                                    && (ocoord[1] as usize).abs_diff(cy) <= 1
                                {
                                    continue;
                                }
                                if filled == 12
                                    && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                        >= worst_d2
                                {
                                    continue;
                                }
                                self.scan_cell_top12(
                                    qx,
                                    qy,
                                    qz,
                                    other.start as usize,
                                    other.end as usize,
                                    &mut filled,
                                    &mut worst_d2,
                                    &mut worst_slot,
                                    &mut idxs,
                                    &mut dists,
                                );
                            }
                        }

                        let mut lo_active = cz > 0;
                        let mut hi_active = cz + 1 < nz;
                        if lo_active {
                            let zz = cz - 1;
                            if filled < 12 || dz_neg * dz_neg + r_xy_sq < worst_d2 {
                                let zs = self.z_occ_offsets[zz] as usize;
                                let ze = self.z_occ_offsets[zz + 1] as usize;
                                let cells = &self.occ_cells[zs..ze];
                                let coords = &self.occ_coords[zs..ze];
                                for (other, ocoord) in cells.iter().zip(coords.iter()) {
                                    if (ocoord[0] as usize).abs_diff(cx) <= 1
                                        && (ocoord[1] as usize).abs_diff(cy) <= 1
                                    {
                                        continue;
                                    }
                                    if filled == 12
                                        && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                            >= worst_d2
                                    {
                                        continue;
                                    }
                                    self.scan_cell_top12(
                                        qx,
                                        qy,
                                        qz,
                                        other.start as usize,
                                        other.end as usize,
                                        &mut filled,
                                        &mut worst_d2,
                                        &mut worst_slot,
                                        &mut idxs,
                                        &mut dists,
                                    );
                                }
                            }
                            lo_active = zz > 0 && !(filled == 12 && rz_lo * rz_lo >= worst_d2);
                        }
                        if hi_active {
                            let zz = cz + 1;
                            if filled < 12 || dz_pos * dz_pos + r_xy_sq < worst_d2 {
                                let zs = self.z_occ_offsets[zz] as usize;
                                let ze = self.z_occ_offsets[zz + 1] as usize;
                                let cells = &self.occ_cells[zs..ze];
                                let coords = &self.occ_coords[zs..ze];
                                for (other, ocoord) in cells.iter().zip(coords.iter()) {
                                    if (ocoord[0] as usize).abs_diff(cx) <= 1
                                        && (ocoord[1] as usize).abs_diff(cy) <= 1
                                    {
                                        continue;
                                    }
                                    if filled == 12
                                        && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                            >= worst_d2
                                    {
                                        continue;
                                    }
                                    self.scan_cell_top12(
                                        qx,
                                        qy,
                                        qz,
                                        other.start as usize,
                                        other.end as usize,
                                        &mut filled,
                                        &mut worst_d2,
                                        &mut worst_slot,
                                        &mut idxs,
                                        &mut dists,
                                    );
                                }
                            }
                            hi_active = zz + 1 < nz && !(filled == 12 && rz_hi * rz_hi >= worst_d2);
                        }

                        let mut dz_step = 2usize;
                        while lo_active || hi_active {
                            if lo_active {
                                let zz = cz - dz_step;
                                let z_hi_slab = bmin[2] + ((zz + 1) as f32) * h;
                                let dz = fmax_f32((qz - z_hi_slab) - eps_wall, 0.0);
                                if filled == 12 && dz * dz >= worst_d2 {
                                    lo_active = false;
                                } else {
                                    let zs = self.z_occ_offsets[zz] as usize;
                                    let ze = self.z_occ_offsets[zz + 1] as usize;
                                    for other in &self.occ_cells[zs..ze] {
                                        if filled == 12
                                            && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                                >= worst_d2
                                        {
                                            continue;
                                        }
                                        self.scan_cell_top12(
                                            qx,
                                            qy,
                                            qz,
                                            other.start as usize,
                                            other.end as usize,
                                            &mut filled,
                                            &mut worst_d2,
                                            &mut worst_slot,
                                            &mut idxs,
                                            &mut dists,
                                        );
                                    }
                                    lo_active = zz > 0;
                                }
                            }
                            if hi_active {
                                let zz = cz + dz_step;
                                let z_lo_slab = bmin[2] + (zz as f32) * h;
                                let dz = fmax_f32((z_lo_slab - qz) - eps_wall, 0.0);
                                if filled == 12 && dz * dz >= worst_d2 {
                                    hi_active = false;
                                } else {
                                    let zs = self.z_occ_offsets[zz] as usize;
                                    let ze = self.z_occ_offsets[zz + 1] as usize;
                                    for other in &self.occ_cells[zs..ze] {
                                        if filled == 12
                                            && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                                >= worst_d2
                                        {
                                            continue;
                                        }
                                        self.scan_cell_top12(
                                            qx,
                                            qy,
                                            qz,
                                            other.start as usize,
                                            other.end as usize,
                                            &mut filled,
                                            &mut worst_d2,
                                            &mut worst_slot,
                                            &mut idxs,
                                            &mut dists,
                                        );
                                    }
                                    hi_active = zz + 1 < nz;
                                }
                            }
                            dz_step += 1;
                        }
                    }
                }

                normals[i] =
                    unit_normal_from_12_soa(&self.xs, &self.ys, &self.zs, qx, qy, qz, &idxs);
            }
        }

        normals
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn scan_cell_top12(
        &self,
        qx: f32,
        qy: f32,
        qz: f32,
        start: usize,
        end: usize,
        filled: &mut usize,
        worst_d2: &mut f32,
        worst_slot: &mut usize,
        idxs: &mut [u32; 12],
        dists: &mut [f32; 12],
    ) {
        let len = end - start;
        let xs = &self.xs[start..end];
        let ys = &self.ys[start..end];
        let zs = &self.zs[start..end];
        let s_u32 = start as u32;
        let mut off = 0usize;

        if *filled < 12 {
            let take = (12 - *filled).min(len);
            let mut f = *filled;
            while off < take {
                let dx = xs[off] - qx;
                let dy = ys[off] - qy;
                let dz = zs[off] - qz;
                dists[f] = dx * dx + dy * dy + dz * dz;
                idxs[f] = s_u32 + (off as u32);
                f += 1;
                off += 1;
            }
            *filled = f;
            if f == 12 {
                let (w, ws) = find_max_slot_12(dists);
                *worst_d2 = w;
                *worst_slot = ws;
            } else {
                return;
            }
        }

        let rem = len - off;
        if rem >= 4 {
            scan_cell_top12_full(
                qx,
                qy,
                qz,
                &xs[off..len],
                &ys[off..len],
                &zs[off..len],
                start + off,
                worst_d2,
                worst_slot,
                idxs,
                dists,
            );
            return;
        }

        let mut w = *worst_d2;
        let mut ws = *worst_slot;
        while off < len {
            let dx = xs[off] - qx;
            let dy = ys[off] - qy;
            let dz = zs[off] - qz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < w {
                dists[ws] = d2;
                idxs[ws] = s_u32 + (off as u32);
                let (nw, nws) = find_max_slot_12(dists);
                w = nw;
                ws = nws;
            }
            off += 1;
        }
        *worst_d2 = w;
        *worst_slot = ws;
    }

    /// Compute exact k-NN unit surface normals in grid order using per-cell 3D bitmask
    /// pruning (center cell first, then Manhattan-ordered non-empty neighbors), Z-outward
    /// `occ_cells` fallback for sparse/outlier points, `Bvh3` fallback when any cell
    /// collapses `> MAX_GRID_CELL_POINTS` points, and fast trig-free `f32` eigen-solve.
    fn compute_unit_normals(&self, k: usize, fallback_tree: &mut Option<Bvh3>) -> Vec<[f32; 3]> {
        let n = self.xs.len();
        let mut normals = vec![[0.0f32; 3]; n];
        if n < 3 || k < 3 {
            return normals;
        }

        if n <= k {
            let all_idxs: Vec<u32> = (0..n as u32).collect();
            let norm = unit_normal_from_neighbors_soa(
                &self.xs, &self.ys, &self.zs, self.xs[0], self.ys[0], self.zs[0], &all_idxs,
            );
            normals.fill(norm);
            return normals;
        }

        // Fast specialized branchless top-12 path for default `k_neighbors = 12`.
        if k == 12 && self.max_cell_len <= MAX_GRID_CELL_POINTS {
            return self.compute_unit_normals_k12();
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

        // Guard against outlier-skewed clouds where `max_extent / 64` collapses a dense cluster
        // into a single oversized cell: switch to O(N log N) exact BVH k-NN and retain the BVH.
        if self.max_cell_len > MAX_GRID_CELL_POINTS {
            let tree = fallback_tree
                .get_or_insert_with(|| Bvh3::build_from_soa(&self.xs, &self.ys, &self.zs));
            let mut bvh_stack = [(0u32, 0.0f32); 32];
            for leaf_i in 0..tree.xs.len() {
                let qx = tree.xs[leaf_i];
                let qy = tree.ys[leaf_i];
                let qz = tree.zs[leaf_i];
                let filled = tree.knn(qx, qy, qz, k, idxs_buf, dists_buf, &mut bvh_stack);
                normals[tree.grid_idx[leaf_i] as usize] = unit_normal_from_neighbors_soa(
                    &tree.xs,
                    &tree.ys,
                    &tree.zs,
                    qx,
                    qy,
                    qz,
                    &idxs_buf[..filled],
                );
            }
            return normals;
        }

        let mut d2_buf = [0.0f32; 64];
        // Pre-unpacked tight-AABB 3x3x3 non-empty neighbor cells for the current occupied cell.
        let mut nbrs1 = [(0u32, 0u32, [0.0f32; 3], [0.0f32; 3]); 26];

        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let h = self.h;
        let eps_wall = self.eps_wall;
        let h_safe = fmax_f32(h - eps_wall, 0.0);
        let bmin = self.bmin;

        for (oc, coord) in self.occ_cells.iter().zip(self.occ_coords.iter()) {
            let cx = coord[0] as usize;
            let cy = coord[1] as usize;
            let cz = coord[2] as usize;
            let c_start = oc.start as usize;
            let c_end = oc.end as usize;
            let cell = (cz * ny + cy) * nx + cx;

            let x_cell_lo = bmin[0] + (cx as f32) * h;
            let x_cell_hi = bmin[0] + ((cx + 1) as f32) * h;
            let y_cell_lo = bmin[1] + (cy as f32) * h;
            let y_cell_hi = bmin[1] + ((cy + 1) as f32) * h;
            let z_cell_lo = bmin[2] + (cz as f32) * h;
            let z_cell_hi = bmin[2] + ((cz + 1) as f32) * h;

            // Unpack precomputed 26-bit non-empty neighbor mask once per occupied cell
            // with each neighbor's exact tight AABB.
            let mask0 = self.nbr_mask[cell];
            let mut n_nbrs1 = 0usize;
            let mut mask = mask0;
            let cell_i = cell as isize;
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let ncell = (cell_i + self.cell_deltas[b]) as usize;
                let nocc = &self.occ_cells[self.cell_to_occ[ncell] as usize];
                nbrs1[n_nbrs1] = (nocc.start, nocc.end, nocc.bmin, nocc.bmax);
                n_nbrs1 += 1;
            }

            let has_xn = (mask0 & NBR_MASK_X_NEG) != 0;
            let has_xp = (mask0 & NBR_MASK_X_POS) != 0;
            let has_yn = (mask0 & NBR_MASK_Y_NEG) != 0;
            let has_yp = (mask0 & NBR_MASK_Y_POS) != 0;
            let has_zn = (mask0 & NBR_MASK_Z_NEG) != 0;
            let has_zp = (mask0 & NBR_MASK_Z_POS) != 0;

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

                // Conservative distances to own cell walls and outer 3x3x3 boundary.
                let dx_neg = if cx == 0 {
                    f32::INFINITY
                } else {
                    fmax_f32((qx - x_cell_lo) - eps_wall, 0.0)
                };
                let dx_pos = if cx + 1 >= nx {
                    f32::INFINITY
                } else {
                    fmax_f32((x_cell_hi - qx) - eps_wall, 0.0)
                };
                let dy_neg = if cy == 0 {
                    f32::INFINITY
                } else {
                    fmax_f32((qy - y_cell_lo) - eps_wall, 0.0)
                };
                let dy_pos = if cy + 1 >= ny {
                    f32::INFINITY
                } else {
                    fmax_f32((y_cell_hi - qy) - eps_wall, 0.0)
                };
                let dz_neg = if cz == 0 {
                    f32::INFINITY
                } else {
                    fmax_f32((qz - z_cell_lo) - eps_wall, 0.0)
                };
                let dz_pos = if cz + 1 >= nz {
                    f32::INFINITY
                } else {
                    fmax_f32((z_cell_hi - qz) - eps_wall, 0.0)
                };

                let rx_lo = if cx <= 1 {
                    f32::INFINITY
                } else {
                    dx_neg + h_safe
                };
                let rx_hi = if cx + 2 >= nx {
                    f32::INFINITY
                } else {
                    dx_pos + h_safe
                };
                let ry_lo = if cy <= 1 {
                    f32::INFINITY
                } else {
                    dy_neg + h_safe
                };
                let ry_hi = if cy + 2 >= ny {
                    f32::INFINITY
                } else {
                    dy_pos + h_safe
                };
                let rz_lo = if cz <= 1 {
                    f32::INFINITY
                } else {
                    dz_neg + h_safe
                };
                let rz_hi = if cz + 2 >= nz {
                    f32::INFINITY
                } else {
                    dz_pos + h_safe
                };

                let min_own = fmin_f32(
                    fmin_f32(
                        fmin_f32(
                            if has_xn { dx_neg } else { rx_lo },
                            if has_xp { dx_pos } else { rx_hi },
                        ),
                        fmin_f32(
                            if has_yn { dy_neg } else { ry_lo },
                            if has_yp { dy_pos } else { ry_hi },
                        ),
                    ),
                    fmin_f32(
                        if has_zn { dz_neg } else { rz_lo },
                        if has_zp { dz_pos } else { rz_hi },
                    ),
                );

                // Own-cell certification fast path: zero neighbor cells touched.
                if !(filled == k && (!min_own.is_finite() || worst_d2 <= min_own * min_own)) {
                    for &(s, e, nbmin, nbmax) in &nbrs1[..n_nbrs1] {
                        if filled == k && aabb_dist_sq(qx, qy, qz, &nbmin, &nbmax) >= worst_d2 {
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
                    let r_xy = fmin_f32(fmin_f32(rx_lo, rx_hi), fmin_f32(ry_lo, ry_hi));
                    let r_safe1 = fmin_f32(r_xy, fmin_f32(rz_lo, rz_hi));

                    if !(filled == k && (!r_safe1.is_finite() || worst_d2 <= r_safe1 * r_safe1)) {
                        let r_xy_sq = if r_xy.is_finite() {
                            r_xy * r_xy
                        } else {
                            f32::INFINITY
                        };

                        // Check query's own Z-slice outside 3x3x3 only when XY outer bound allows.
                        if filled < k || worst_d2 > r_xy_sq {
                            let zs0 = self.z_occ_offsets[cz] as usize;
                            let ze0 = self.z_occ_offsets[cz + 1] as usize;
                            let cells = &self.occ_cells[zs0..ze0];
                            let coords = &self.occ_coords[zs0..ze0];
                            for (other, ocoord) in cells.iter().zip(coords.iter()) {
                                if (ocoord[0] as usize).abs_diff(cx) <= 1
                                    && (ocoord[1] as usize).abs_diff(cy) <= 1
                                {
                                    continue;
                                }
                                if filled == k
                                    && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                        >= worst_d2
                                {
                                    continue;
                                }
                                self.scan_cell_into_heap(
                                    qx,
                                    qy,
                                    qz,
                                    other.start as usize,
                                    other.end as usize,
                                    k,
                                    &mut filled,
                                    &mut worst_d2,
                                    idxs_buf,
                                    dists_buf,
                                    &mut d2_buf,
                                );
                            }
                        }

                        // Step 1 (`cz - 1` and `cz + 1`): unvisited cells must lie outside 3x3 XY.
                        let mut lo_active = cz > 0;
                        let mut hi_active = cz + 1 < nz;
                        if lo_active {
                            let zz = cz - 1;
                            let dz_sq = dz_neg * dz_neg;
                            if filled < k || dz_sq + r_xy_sq < worst_d2 {
                                let zs = self.z_occ_offsets[zz] as usize;
                                let ze = self.z_occ_offsets[zz + 1] as usize;
                                let cells = &self.occ_cells[zs..ze];
                                let coords = &self.occ_coords[zs..ze];
                                for (other, ocoord) in cells.iter().zip(coords.iter()) {
                                    if (ocoord[0] as usize).abs_diff(cx) <= 1
                                        && (ocoord[1] as usize).abs_diff(cy) <= 1
                                    {
                                        continue;
                                    }
                                    if filled == k
                                        && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                            >= worst_d2
                                    {
                                        continue;
                                    }
                                    self.scan_cell_into_heap(
                                        qx,
                                        qy,
                                        qz,
                                        other.start as usize,
                                        other.end as usize,
                                        k,
                                        &mut filled,
                                        &mut worst_d2,
                                        idxs_buf,
                                        dists_buf,
                                        &mut d2_buf,
                                    );
                                }
                            }
                            lo_active = zz > 0 && !(filled == k && rz_lo * rz_lo >= worst_d2);
                        }
                        if hi_active {
                            let zz = cz + 1;
                            let dz_sq = dz_pos * dz_pos;
                            if filled < k || dz_sq + r_xy_sq < worst_d2 {
                                let zs = self.z_occ_offsets[zz] as usize;
                                let ze = self.z_occ_offsets[zz + 1] as usize;
                                let cells = &self.occ_cells[zs..ze];
                                let coords = &self.occ_coords[zs..ze];
                                for (other, ocoord) in cells.iter().zip(coords.iter()) {
                                    if (ocoord[0] as usize).abs_diff(cx) <= 1
                                        && (ocoord[1] as usize).abs_diff(cy) <= 1
                                    {
                                        continue;
                                    }
                                    if filled == k
                                        && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                            >= worst_d2
                                    {
                                        continue;
                                    }
                                    self.scan_cell_into_heap(
                                        qx,
                                        qy,
                                        qz,
                                        other.start as usize,
                                        other.end as usize,
                                        k,
                                        &mut filled,
                                        &mut worst_d2,
                                        idxs_buf,
                                        dists_buf,
                                        &mut d2_buf,
                                    );
                                }
                            }
                            hi_active = zz + 1 < nz && !(filled == k && rz_hi * rz_hi >= worst_d2);
                        }

                        // Steps >= 2: zero 3x3x3 overlap and zero `occ_coords` loads.
                        let mut dz_step = 2usize;
                        while lo_active || hi_active {
                            if lo_active {
                                let zz = cz - dz_step;
                                let z_hi_slab = bmin[2] + ((zz + 1) as f32) * h;
                                let dz = fmax_f32((qz - z_hi_slab) - eps_wall, 0.0);
                                if filled == k && dz * dz >= worst_d2 {
                                    lo_active = false;
                                } else {
                                    let zs = self.z_occ_offsets[zz] as usize;
                                    let ze = self.z_occ_offsets[zz + 1] as usize;
                                    for other in &self.occ_cells[zs..ze] {
                                        if filled == k
                                            && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                                >= worst_d2
                                        {
                                            continue;
                                        }
                                        self.scan_cell_into_heap(
                                            qx,
                                            qy,
                                            qz,
                                            other.start as usize,
                                            other.end as usize,
                                            k,
                                            &mut filled,
                                            &mut worst_d2,
                                            idxs_buf,
                                            dists_buf,
                                            &mut d2_buf,
                                        );
                                    }
                                    lo_active = zz > 0;
                                }
                            }
                            if hi_active {
                                let zz = cz + dz_step;
                                let z_lo_slab = bmin[2] + (zz as f32) * h;
                                let dz = fmax_f32((z_lo_slab - qz) - eps_wall, 0.0);
                                if filled == k && dz * dz >= worst_d2 {
                                    hi_active = false;
                                } else {
                                    let zs = self.z_occ_offsets[zz] as usize;
                                    let ze = self.z_occ_offsets[zz + 1] as usize;
                                    for other in &self.occ_cells[zs..ze] {
                                        if filled == k
                                            && aabb_dist_sq(qx, qy, qz, &other.bmin, &other.bmax)
                                                >= worst_d2
                                        {
                                            continue;
                                        }
                                        self.scan_cell_into_heap(
                                            qx,
                                            qy,
                                            qz,
                                            other.start as usize,
                                            other.end as usize,
                                            k,
                                            &mut filled,
                                            &mut worst_d2,
                                            idxs_buf,
                                            dists_buf,
                                            &mut d2_buf,
                                        );
                                    }
                                    hi_active = zz + 1 < nz;
                                }
                            }
                            dz_step += 1;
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
        let len = end - start;
        if *filled + len <= k {
            let xs = &self.xs[start..end];
            let ys = &self.ys[start..end];
            let zs = &self.zs[start..end];
            let f0 = *filled;
            let ds = &mut dists[f0..f0 + len];
            let is = &mut idxs[f0..f0 + len];
            let s_u32 = start as u32;
            for off in 0..len {
                let dx = xs[off] - qx;
                let dy = ys[off] - qy;
                let dz = zs[off] - qz;
                ds[off] = dx * dx + dy * dy + dz * dz;
                is[off] = s_u32 + (off as u32);
            }
            let f1 = f0 + len;
            *filled = f1;
            if f1 == k {
                heapify_max_slice(dists, idxs, k);
                *worst_d2 = dists[0];
            }
            return;
        }
        if len < 32 {
            let xs = &self.xs[start..end];
            let ys = &self.ys[start..end];
            let zs = &self.zs[start..end];
            let mut off = 0usize;
            if *filled < k {
                let take = (k - *filled).min(len);
                let mut f = *filled;
                while off < take {
                    let dx = xs[off] - qx;
                    let dy = ys[off] - qy;
                    let dz = zs[off] - qz;
                    dists[f] = dx * dx + dy * dy + dz * dz;
                    idxs[f] = (start + off) as u32;
                    f += 1;
                    off += 1;
                }
                *filled = f;
                if f == k {
                    heapify_max_slice(dists, idxs, k);
                    *worst_d2 = dists[0];
                } else {
                    return;
                }
            }
            let mut w = *worst_d2;
            while off < len {
                let dx = xs[off] - qx;
                let dy = ys[off] - qy;
                let dz = zs[off] - qz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < w {
                    dists[0] = d2;
                    idxs[0] = (start + off) as u32;
                    sift_down_max_exact(dists, idxs, 0);
                    w = dists[0];
                }
                off += 1;
            }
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
                        sift_down_max_exact(dists, idxs, 0);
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
) -> Result<Vec<PointNormal>, Error> {
    let grid = SpatialGrid3::build_from_aos(pts_centered, bmin, bmax, k)?;
    let mut src_tree: Option<Bvh3> = None;
    let normals = grid.compute_unit_normals(k, &mut src_tree);
    let n = grid.xs.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(PointNormal {
            p: [grid.xs[i], grid.ys[i], grid.zs[i]],
            n: normals[i],
        });
    }
    Ok(out)
}

#[inline(always)]
fn sift_down_max_exact(dists: &mut [f32], idxs: &mut [u32], mut i: usize) {
    let n = dists.len().min(idxs.len());
    let dists = &mut dists[..n];
    let idxs = &mut idxs[..n];
    let val = dists[i];
    let idx = idxs[i];
    loop {
        let left = 2 * i + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let child = if right < n && dists[right] > dists[left] {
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
fn sift_down_max_slice(dists: &mut [f32], idxs: &mut [u32], k: usize, i: usize) {
    let n = k.min(dists.len()).min(idxs.len());
    sift_down_max_exact(&mut dists[..n], &mut idxs[..n], i);
}

#[inline(always)]
fn heapify_max_slice(dists: &mut [f32], idxs: &mut [u32], k: usize) {
    let n = k.min(dists.len()).min(idxs.len());
    let dists = &mut dists[..n];
    let idxs = &mut idxs[..n];
    let mut i = n / 2;
    while i > 0 {
        i -= 1;
        sift_down_max_exact(dists, idxs, i);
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

/// Branchless 4-way parallel argmax over 12 squared distances (critical-path depth = 4,
/// zero branch mispredicts, zero heap swaps).
#[inline(always)]
pub(crate) fn find_max_slot_12(d: &[f32; 12]) -> (f32, usize) {
    let (v0, i0) = if d[1] > d[0] { (d[1], 1) } else { (d[0], 0) };
    let (v0, i0) = if d[2] > v0 { (d[2], 2) } else { (v0, i0) };

    let (v1, i1) = if d[4] > d[3] { (d[4], 4) } else { (d[3], 3) };
    let (v1, i1) = if d[5] > v1 { (d[5], 5) } else { (v1, i1) };

    let (v2, i2) = if d[7] > d[6] { (d[7], 7) } else { (d[6], 6) };
    let (v2, i2) = if d[8] > v2 { (d[8], 8) } else { (v2, i2) };

    let (v3, i3) = if d[10] > d[9] { (d[10], 10) } else { (d[9], 9) };
    let (v3, i3) = if d[11] > v3 { (d[11], 11) } else { (v3, i3) };

    let (va, ia) = if v1 > v0 { (v1, i1) } else { (v0, i0) };
    let (vb, ib) = if v3 > v2 { (v3, i3) } else { (v2, i2) };
    if vb > va {
        (vb, ib)
    } else {
        (va, ia)
    }
}

#[inline(always)]
fn unit_normal_from_12_soa(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    qx: f32,
    qy: f32,
    qz: f32,
    neighbors: &[u32; 12],
) -> [f32; 3] {
    let n_pts = xs.len().min(ys.len()).min(zs.len());
    let xs = &xs[..n_pts];
    let ys = &ys[..n_pts];
    let zs = &zs[..n_pts];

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

    const INV_12: f32 = 1.0 / 12.0;
    let mx = sx * INV_12;
    let my = sy * INV_12;
    let mz = sz * INV_12;
    let a00 = fmax_f32(sxx - sx * mx, 0.0);
    let a01 = sxy - sx * my;
    let a02 = sxz - sx * mz;
    let a11 = fmax_f32(syy - sy * my, 0.0);
    let a12 = syz - sy * mz;
    let a22 = fmax_f32(szz - sz * mz, 0.0);

    smallest_eigenvector_sym3_f32(a00, a01, a02, a11, a12, a22).unwrap_or([0.0, 0.0, 0.0])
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

    let n_pts = xs.len().min(ys.len()).min(zs.len());
    let xs = &xs[..n_pts];
    let ys = &ys[..n_pts];
    let zs = &zs[..n_pts];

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

    let det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02)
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

    let wx = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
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
        let mut state = 0x51A7_C14C_1E5E_ED01_u64 ^ slice_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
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
    min_r: f64,
    max_r: f64,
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
        if !ncx.is_finite() || !ncy.is_finite() || !nr.is_finite() || nr < min_r || nr > max_r {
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

fn median_f32_inplace(vals: &mut [f32]) -> f64 {
    let n = vals.len();
    debug_assert!(n > 0);
    let mid = n / 2;
    vals.select_nth_unstable_by(mid, f32::total_cmp);
    if n % 2 == 1 {
        f64::from(vals[mid])
    } else {
        let upper = f64::from(vals[mid]);
        let lower = f64::from(
            vals[..mid]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, |acc, v| if v > acc { v } else { acc }),
        );
        0.5 * (lower + upper)
    }
}

fn median_f32_slice(vals: &[f32], buf: &mut Vec<f32>) -> f64 {
    buf.clear();
    buf.extend_from_slice(vals);
    median_f32_inplace(buf)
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
            [
                1.0 / sqrt_f64(3.0),
                -1.0 / sqrt_f64(3.0),
                1.0 / sqrt_f64(3.0),
            ],
            [
                0.267_261_241_912_424_4,
                0.534_522_483_824_848_8,
                -0.801_783_725_737_273_2,
            ],
            [
                -0.267_261_241_912_424_4,
                -0.534_522_483_824_848_8,
                0.801_783_725_737_273_2,
            ],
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
    fn spatial_grid_nearest_and_elkan_cache_match_bruteforce() {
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

        let grid = SpatialGrid3::build_from_aos(&pts, bmin, bmax, 12).expect("grid build");
        let mut tree: Option<Bvh3> = None;
        let mut stack = [(0u32, 0.0f32); 32];

        // Test both direct full search and multi-step perturbed Elkan cache queries.
        let mut caches = vec![NnCache::EMPTY; 200];
        let base_queries: Vec<[f32; 3]> = (0..200)
            .map(|_| {
                [
                    ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0,
                    ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0,
                    ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 2.2 - 0.3,
                ]
            })
            .collect();

        for step in 0..5usize {
            let delta = (step as f32) * 0.004;
            let mut sh = BVH_NONE;
            for (qi, &bq) in base_queries.iter().enumerate() {
                let qx = bq[0] + delta;
                let qy = bq[1] - 0.5 * delta;
                let qz = bq[2] + 0.3 * delta;
                let max_d2 = if qi % 3 == 0 { 0.02 } else { 0.25 };

                let got = query_dst_nearest_cached::<true>(
                    &grid,
                    &mut tree,
                    qx,
                    qy,
                    qz,
                    max_d2,
                    &mut caches[qi],
                    sh,
                    &mut stack,
                );
                if let Some(j) = got {
                    sh = j;
                }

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
                    (Some(g), Some(_)) => {
                        let gi = g as usize;
                        let dx = grid.xs[gi] - qx;
                        let dy = grid.ys[gi] - qy;
                        let dz = grid.zs[gi] - qz;
                        let g_d2 = dx * dx + dy * dy + dz * dz;
                        assert!(
                            (g_d2 - best_d2).abs() <= 1e-6,
                            "step {step} query {qi}: cached d2={g_d2} vs brute d2={best_d2}"
                        );
                    }
                    (None, None) => {}
                    (g, b) => panic!("step {step} query {qi}: mismatch got={g:?} brute={b:?}"),
                }
            }
        }
    }

    #[test]
    fn bvh_knn_fallback_matches_bruteforce_on_outlier_skewed_cloud() {
        let mut state = 0xCAFE_BABE_1234_5678_u64;
        let mut pts = Vec::with_capacity(401);
        for _ in 0..400 {
            let theta = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * (TAU as f32);
            let z = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 0.8;
            pts.push([0.06 * libm::cosf(theta), 0.06 * libm::sinf(theta), z]);
        }
        // Extreme outlier collapses all 400 trunk points into a single cell (> MAX_GRID_CELL_POINTS).
        pts.push([10_000.0, -5_000.0, 2_000.0]);

        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for &p in &pts {
            for a in 0..3 {
                if p[a] < bmin[a] {
                    bmin[a] = p[a];
                }
                if p[a] > bmax[a] {
                    bmax[a] = p[a];
                }
            }
        }

        let grid = SpatialGrid3::build_from_aos(&pts, bmin, bmax, 12).expect("grid build");
        assert!(
            grid.max_cell_len > MAX_GRID_CELL_POINTS,
            "expected outlier to collapse cluster into > {MAX_GRID_CELL_POINTS} pts cell, got {}",
            grid.max_cell_len
        );

        let mut tree: Option<Bvh3> = None;
        let normals = grid.compute_unit_normals(12, &mut tree);
        assert!(tree.is_some(), "expected lazy Bvh3 build on oversized cell");

        // Verify BVH k-NN distances match brute-force k-NN for every 10th point.
        let bvh = tree.as_ref().unwrap();
        let mut idxs = [0u32; 12];
        let mut dists = [0.0f32; 12];
        let mut stack = [(0u32, 0.0f32); 32];
        for i in (0..bvh.xs.len()).step_by(10) {
            let qx = bvh.xs[i];
            let qy = bvh.ys[i];
            let qz = bvh.zs[i];
            let filled = bvh.knn(qx, qy, qz, 12, &mut idxs, &mut dists, &mut stack);
            assert_eq!(filled, 12);
            let mut got_d2: Vec<f32> = dists[..filled].to_vec();
            got_d2.sort_unstable_by(f32::total_cmp);

            let mut brute_d2: Vec<f32> = (0..bvh.xs.len())
                .map(|j| {
                    let dx = bvh.xs[j] - qx;
                    let dy = bvh.ys[j] - qy;
                    let dz = bvh.zs[j] - qz;
                    dx * dx + dy * dy + dz * dz
                })
                .collect();
            brute_d2.sort_unstable_by(f32::total_cmp);
            for k in 0..12 {
                assert!(
                    (got_d2[k] - brute_d2[k]).abs() <= 1e-5 * brute_d2[k].max(1.0),
                    "point {i} nbr {k}: got {} vs brute {}",
                    got_d2[k],
                    brute_d2[k]
                );
            }
            let n = normals[bvh.grid_idx[i] as usize];
            let n_norm = sqrt_f32(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            assert!(n_norm <= 1.0 + 1e-5);
        }
    }

    #[test]
    fn spatial_grid_large_coordinate_ulp_wall_guard_matches_bruteforce() {
        // Large orchard-scale coordinates where fixed 1e-5 * h could fall below f32 ULP error.
        let base = [100_000.0f32, -80_000.0f32, 1_500.0f32];
        let mut state = 0xFEED_FACE_0102_0304_u64;
        let mut pts = Vec::with_capacity(200);
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for _ in 0..200 {
            let p = [
                base[0] + ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 2.0,
                base[1] + ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 2.0,
                base[2] + ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 2.0,
            ];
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

        let grid = SpatialGrid3::build_from_aos(&pts, bmin, bmax, 12).expect("grid build");
        assert!(grid.eps_wall >= 4.0 * f32::EPSILON * 100_000.0);

        let mut tree: Option<Bvh3> = None;
        let mut stack = [(0u32, 0.0f32); 32];
        for qi in 0..100 {
            // Query right on cell wall boundaries.
            let qx = bmin[0] + ((qi % grid.nx) as f32) * grid.h;
            let qy = bmin[1] + (((qi / 3) % grid.ny) as f32) * grid.h;
            let qz = bmin[2] + (((qi / 7) % grid.nz) as f32) * grid.h;
            let (got, _) = query_dst_nearest_full::<true>(
                &grid, &mut tree, qx, qy, qz, 1.0, BVH_NONE, &mut stack,
            );
            let mut brute_d2 = 1.0f32;
            let mut brute_idx = None;
            for i in 0..grid.xs.len() {
                let dx = grid.xs[i] - qx;
                let dy = grid.ys[i] - qy;
                let dz = grid.zs[i] - qz;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < brute_d2 {
                    brute_d2 = d2;
                    brute_idx = Some(i as u32);
                }
            }
            match (got, brute_idx) {
                (Some(g), Some(_)) => {
                    let gi = g as usize;
                    let dx = grid.xs[gi] - qx;
                    let dy = grid.ys[gi] - qy;
                    let dz = grid.zs[gi] - qz;
                    let gd2 = dx * dx + dy * dy + dz * dz;
                    assert!(
                        (gd2 - brute_d2).abs() <= 1e-4,
                        "large-coord query {qi}: got d2={gd2} vs brute d2={brute_d2}"
                    );
                }
                (None, None) => {}
                (g, b) => panic!("large-coord query {qi}: mismatch got={g:?} brute={b:?}"),
            }
        }
    }

    #[test]
    fn nbr_axis_masks_and_occ_cell_layout() {
        assert_eq!(core::mem::size_of::<OccCell>(), 32);
        let masks = [
            (NBR_MASK_X_NEG, 0usize, -1i8),
            (NBR_MASK_X_POS, 0, 1),
            (NBR_MASK_Y_NEG, 1, -1),
            (NBR_MASK_Y_POS, 1, 1),
            (NBR_MASK_Z_NEG, 2, -1),
            (NBR_MASK_Z_POS, 2, 1),
        ];
        for &(mask, axis, sign) in &masks {
            assert_eq!(mask.count_ones(), 9);
            for (b, &(ox, oy, oz)) in NBR_OFFSETS_26.iter().enumerate() {
                let v = match axis {
                    0 => ox,
                    1 => oy,
                    _ => oz,
                };
                assert_eq!((mask & (1u32 << b)) != 0, v == sign);
            }
        }
    }

    #[test]
    fn smallest_eigenvector_sym3_matches_jacobi_across_regimes() {
        // Build rotated symmetric 3x3 covariances across planar, cylindrical, random SPD,
        // repeated-eigenvalue, isotropic, and near-degenerate regimes and verify parity against
        // the f64 Jacobi eigensolver.
        let mut state = 0xD1B5_4A32_D192_ED03_u64;
        let next_f64 = |s: &mut u64| -> f64 {
            ((splitmix_next(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        let spectra: &[[f64; 3]] = &[
            // Planar (tiny normal variance, distinct tangent variances)
            [1e-6, 0.04, 0.09],
            // Planar isotropic in tangent plane (repeated largest eigenvalues -> r near -1)
            [1e-5, 0.05, 0.05],
            // Cylindrical / stem patch (small normal, medium arc, large axial)
            [2e-5, 0.008, 0.06],
            // Well-separated general SPD
            [0.01, 0.07, 0.25],
            // Nearly isotropic with subtle unique smallest eigenvalue
            [0.98, 1.00, 1.02],
            // Very small scale (millimetre local patch)
            [1e-9, 5e-6, 1.2e-5],
        ];

        for &evals in spectra {
            for _ in 0..25 {
                // Random proper rotation via normalized quaternion -> SO(3).
                let q0 = next_f64(&mut state) * 2.0 - 1.0;
                let q1 = next_f64(&mut state) * 2.0 - 1.0;
                let q2 = next_f64(&mut state) * 2.0 - 1.0;
                let q3 = next_f64(&mut state) * 2.0 - 1.0;
                let inv_qn = 1.0 / sqrt_f64(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
                let (w, x, y, z) = (q0 * inv_qn, q1 * inv_qn, q2 * inv_qn, q3 * inv_qn);
                let r = [
                    [
                        1.0 - 2.0 * (y * y + z * z),
                        2.0 * (x * y - z * w),
                        2.0 * (x * z + y * w),
                    ],
                    [
                        2.0 * (x * y + z * w),
                        1.0 - 2.0 * (x * x + z * z),
                        2.0 * (y * z - x * w),
                    ],
                    [
                        2.0 * (x * z - y * w),
                        2.0 * (y * z + x * w),
                        1.0 - 2.0 * (x * x + y * y),
                    ],
                ];

                // A = R * diag(evals) * R^T
                let mut a = [[0.0f64; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        a[i][j] = r[i][0] * evals[0] * r[j][0]
                            + r[i][1] * evals[1] * r[j][1]
                            + r[i][2] * evals[2] * r[j][2];
                    }
                }
                let got = smallest_eigenvector_sym3_f32(
                    a[0][0] as f32,
                    a[0][1] as f32,
                    a[0][2] as f32,
                    a[1][1] as f32,
                    a[1][2] as f32,
                    a[2][2] as f32,
                )
                .expect("non-degenerate SPD must return eigenvector");
                let jac = jacobi_smallest_eigenvector(
                    a[0][0], a[0][1], a[0][2], a[1][1], a[1][2], a[2][2],
                )
                .expect("Jacobi must succeed");

                let norm = sqrt_f32(got[0] * got[0] + got[1] * got[1] + got[2] * got[2]);
                assert!(
                    (norm - 1.0).abs() < 1e-5,
                    "eigenvector not unit length: {norm}"
                );

                // Compare unsigned alignment |got . jac| (eigenvector sign is arbitrary).
                let dot = ((got[0] as f64) * jac[0]
                    + (got[1] as f64) * jac[1]
                    + (got[2] as f64) * jac[2])
                    .abs();
                assert!(
                    dot > 0.9999,
                    "evals={evals:?}: |got.jac|={dot} got={got:?} jac={jac:?}"
                );
            }
        }

        // Degenerate cases: zero matrix returns None; isotropic / repeated smallest returns unit
        // vector with minimum Rayleigh quotient matching Jacobi.
        assert!(smallest_eigenvector_sym3_f32(0.0, 0.0, 0.0, 0.0, 0.0, 0.0).is_none());
        let iso = smallest_eigenvector_sym3_f32(1.0, 0.0, 0.0, 1.0, 0.0, 1.0)
            .expect("isotropic diagonal returns unit axis");
        assert!((sqrt_f32(iso[0] * iso[0] + iso[1] * iso[1] + iso[2] * iso[2]) - 1.0).abs() < 1e-5);

        // Rank-1 collinear covariance (repeated smallest eigenvalue 0.0, triggers Jacobi fallback).
        let u = [0.6f32, -0.8, 0.0];
        let v = smallest_eigenvector_sym3_f32(
            u[0] * u[0],
            u[0] * u[1],
            u[0] * u[2],
            u[1] * u[1],
            u[1] * u[2],
            u[2] * u[2],
        )
        .expect("rank-1 covariance returns valid orthogonal eigenvector");
        let uv = (v[0] * u[0] + v[1] * u[1] + v[2] * u[2]).abs();
        assert!(
            uv < 1e-5,
            "smallest eigenvector not orthogonal to rank-1 axis: {uv}"
        );
    }

    #[test]
    fn spatial_grid_unit_normals_match_bruteforce_knn() {
        let mut state = 0x5EED_C0DE_1234_5678_u64;
        let mut pts = Vec::with_capacity(320);
        // Cylinder + sparse collar to exercise own-cell, 3x3x3 nearest-first, and Z-outward fallback.
        for _ in 0..240 {
            let th = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * (TAU as f32);
            let z = 0.05 + ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 0.90;
            pts.push([0.06 * libm::cosf(th), 0.06 * libm::sinf(th), z]);
        }
        for _ in 0..80 {
            let th = ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * (TAU as f32);
            let rad = 0.10 + ((splitmix_next(&mut state) & 0xFFFF) as f32 / 65535.0) * 0.30;
            pts.push([rad * libm::cosf(th), rad * libm::sinf(th), 0.0]);
        }

        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for &p in &pts {
            for a in 0..3 {
                if p[a] < bmin[a] {
                    bmin[a] = p[a];
                }
                if p[a] > bmax[a] {
                    bmax[a] = p[a];
                }
            }
        }

        let k = 12usize;
        let grid = SpatialGrid3::build_from_aos(&pts, bmin, bmax, k).expect("grid build");
        let mut tree: Option<Bvh3> = None;
        let got_normals = grid.compute_unit_normals(k, &mut tree);

        let n = grid.xs.len();
        let mut dist_idx: Vec<(f32, u32)> = Vec::with_capacity(n);
        let mut nbrs: Vec<u32> = Vec::with_capacity(k);
        for i in 0..n {
            let qx = grid.xs[i];
            let qy = grid.ys[i];
            let qz = grid.zs[i];
            dist_idx.clear();
            for j in 0..n {
                let dx = grid.xs[j] - qx;
                let dy = grid.ys[j] - qy;
                let dz = grid.zs[j] - qz;
                dist_idx.push((dx * dx + dy * dy + dz * dz, j as u32));
            }
            dist_idx.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            nbrs.clear();
            nbrs.extend(dist_idx.iter().take(k).map(|&(_, idx)| idx));
            let expected =
                unit_normal_from_neighbors_soa(&grid.xs, &grid.ys, &grid.zs, qx, qy, qz, &nbrs);
            let g = got_normals[i];
            let dot = (g[0] * expected[0] + g[1] * expected[1] + g[2] * expected[2]).abs();
            assert!(
                dot > 0.999,
                "point {i}: grid normal {g:?} disagrees with brute-force k-NN normal {expected:?} (|dot|={dot})"
            );
        }
    }
}
