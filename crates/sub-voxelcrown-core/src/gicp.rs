//! Fast GICP rigid registration and cylindrical trunk caliper estimation (`arxiv:2507.01912`).
//!
//! Pure `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` implementation using
//! right-handed metric Z-up coordinates (`+X` East, `+Y` North, `+Z` Up, units in metres).

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use crate::error::Error;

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

struct GicpRunResult {
    rot: [[f64; 3]; 3],
    trans: [f64; 3],
    rmse_m: f64,
    iterations: usize,
    converged: bool,
    matched_count: usize,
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

    let mut src_c = Vec::with_capacity(src.len());
    let mut src_c_mean = [0.0f64; 3];
    for p in src {
        let q = [
            (p[0] as f64) - dst_mean[0],
            (p[1] as f64) - dst_mean[1],
            (p[2] as f64) - dst_mean[2],
        ];
        src_c_mean[0] += q[0];
        src_c_mean[1] += q[1];
        src_c_mean[2] += q[2];
        src_c.push(q);
    }
    let inv_src_n = 1.0 / (src.len() as f64);
    src_c_mean[0] *= inv_src_n;
    src_c_mean[1] *= inv_src_n;
    src_c_mean[2] *= inv_src_n;

    let mut dst_c = Vec::with_capacity(dst.len());
    for p in dst {
        dst_c.push([
            (p[0] as f64) - dst_mean[0],
            (p[1] as f64) - dst_mean[1],
            (p[2] as f64) - dst_mean[2],
        ]);
    }

    let src_tree = KdTree3::build(&src_c);
    let dst_tree = KdTree3::build(&dst_c);

    let eps = cfg.epsilon as f64;
    let k_src = cfg.k_neighbors.min(src_c.len());
    let k_dst = cfg.k_neighbors.min(dst_c.len());
    let cov_src = compute_regularized_covariances(&src_c, &src_tree, k_src, eps);
    let cov_dst = compute_regularized_covariances(&dst_c, &dst_tree, k_dst, eps);

    let rot0 = orthonormalize_rotation(&mat3_f32_to_f64(&initial.rotation));
    let t_world0 = vec3_f32_to_f64(initial.translation);
    // Transform initial translation to centered frame: R (p - c) + t_c = (R p + t_0) - c
    let r_mean = mat3_vec(&rot0, dst_mean);
    let trans0 = [
        r_mean[0] + t_world0[0] - dst_mean[0],
        r_mean[1] + t_world0[1] - dst_mean[1],
        r_mean[2] + t_world0[2] - dst_mean[2],
    ];

    let primary = run_gicp_centered(
        &src_c, &dst_c, &dst_tree, &cov_src, &cov_dst, rot0, trans0, cfg,
    );

    // When starting from identity on thin cylindrical structures shifted by more than one
    // diameter, unoriented plane-to-plane GICP can hit an external-tangency local minimum.
    // Reusing the already-built KD-trees and covariances, evaluate a centroid-shifted start
    // whenever the primary run failed or settled with high residual RMSE, and keep it only
    // when it strictly improves alignment RMSE with comparable match coverage.
    let need_fallback = allow_centroid_fallback
        && match &primary {
            Ok(res) => !res.converged || res.rmse_m > 0.010,
            Err(_) => true,
        };

    let best = if need_fallback {
        let shift = [-src_c_mean[0], -src_c_mean[1], -src_c_mean[2]];
        let shift_norm = libm::sqrt(vec3_dot(shift, shift));
        let max_shift = 2.5 * (cfg.max_correspondence_dist_m as f64);
        if shift_norm > 0.01 && shift_norm <= max_shift {
            let candidate = run_gicp_centered(
                &src_c,
                &dst_c,
                &dst_tree,
                &cov_src,
                &cov_dst,
                MAT3_IDENTITY,
                shift,
                cfg,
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

type GicpMatch = (usize, usize, f64, [[f64; 3]; 3], f64);

#[allow(clippy::too_many_arguments)]
fn run_gicp_centered(
    src_c: &[[f64; 3]],
    dst_c: &[[f64; 3]],
    dst_tree: &KdTree3,
    cov_src: &[[[f64; 3]; 3]],
    cov_dst: &[[[f64; 3]; 3]],
    mut rot: [[f64; 3]; 3],
    mut trans: [f64; 3],
    cfg: &GicpConfig,
) -> Result<GicpRunResult, Error> {
    let max_dist = cfg.max_correspondence_dist_m as f64;
    let max_dist_sq = max_dist * max_dist;
    let tol = cfg.convergence_tol as f64;

    let mut matches: Vec<GicpMatch> = Vec::with_capacity(src_c.len());
    let mut dists_scratch: Vec<f64> = Vec::with_capacity(src_c.len());
    let mut lambda = 1e-4_f64;
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..cfg.max_iterations {
        iterations = iter + 1;
        matches.clear();
        dists_scratch.clear();

        // 1. Transform source points and find bounded nearest-neighbor correspondences.
        let mut raw_pairs: Vec<(usize, usize, f64)> = Vec::with_capacity(src_c.len());
        for (i, &p) in src_c.iter().enumerate() {
            let q = vec3_add(mat3_vec(&rot, p), trans);
            if let Some((j, d2)) = dst_tree.nearest(q, max_dist_sq) {
                raw_pairs.push((i, j, d2));
                dists_scratch.push(libm::sqrt(d2));
            }
        }

        if raw_pairs.len() < 3 {
            return Err(Error::ConvergenceFailed);
        }

        let med_d = median_f64_inplace(&mut dists_scratch);
        let huber_delta = (2.0 * med_d).max(0.05);

        // 2. Build 6x6 Gauss-Newton normal equations H * xi = g with Mahalanobis weights.
        let mut h = [[0.0f64; 6]; 6];
        let mut g = [0.0f64; 6];
        let mut cost_before = 0.0f64;

        for &(i, j, d2) in &raw_pairs {
            let q = vec3_add(mat3_vec(&rot, src_c[i]), trans);
            let r = vec3_sub(dst_c[j], q);

            // Combined covariance C_comb = C_B + R C_A R^T
            let rc = mat3_mul(&rot, &cov_src[i]);
            let rcrt = mat3_mul_transpose(&rc, &rot);
            let c_comb = mat3_add(&cov_dst[j], &rcrt);
            let Some(m) = invert_sym_3x3(&c_comb) else {
                continue;
            };

            let d = libm::sqrt(d2);
            let w = if d > huber_delta { huber_delta / d } else { 1.0 };

            // Jacobian of exp(xi^) * q w.r.t. xi = [omega, v]: J = [-[q]_x, I_3]
            let j_mat: [[f64; 6]; 3] = [
                [0.0, q[2], -q[1], 1.0, 0.0, 0.0],
                [-q[2], 0.0, q[0], 0.0, 1.0, 0.0],
                [q[1], -q[0], 0.0, 0.0, 0.0, 1.0],
            ];

            // MJ = w * M * J (3x6)
            let mut mj = [[0.0f64; 6]; 3];
            for row in 0..3 {
                for col in 0..6 {
                    let s = m[row][0] * j_mat[0][col]
                        + m[row][1] * j_mat[1][col]
                        + m[row][2] * j_mat[2][col];
                    mj[row][col] = w * s;
                }
            }

            // Accumulate symmetric H += J^T * (w * M * J)
            for a in 0..6 {
                for b in a..6 {
                    let v = j_mat[0][a] * mj[0][b]
                        + j_mat[1][a] * mj[1][b]
                        + j_mat[2][a] * mj[2][b];
                    h[a][b] += v;
                }
                g[a] += mj[0][a] * r[0] + mj[1][a] * r[1] + mj[2][a] * r[2];
            }

            let mr = mat3_vec(&m, r);
            cost_before += 0.5 * w * vec3_dot(r, mr);
            matches.push((i, j, d2, m, w));
        }

        if matches.len() < 3 {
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
            for &(i, j, _, ref m, w) in &matches {
                let q = vec3_add(mat3_vec(&r_cand, src_c[i]), t_cand);
                let r = vec3_sub(dst_c[j], q);
                let mr = mat3_vec(m, r);
                cost_after += 0.5 * w * vec3_dot(r, mr);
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
            // Local minimum reached on current correspondence set.
            converged = true;
            break;
        }

        let rot_step = libm::sqrt(
            step_xi[0] * step_xi[0] + step_xi[1] * step_xi[1] + step_xi[2] * step_xi[2],
        );
        let trans_step = libm::sqrt(
            step_xi[3] * step_xi[3] + step_xi[4] * step_xi[4] + step_xi[5] * step_xi[5],
        );
        if rot_step < tol && trans_step < tol {
            converged = true;
            break;
        }
    }

    // Compute final Euclidean correspondence RMSE.
    let mut sq_sum = 0.0f64;
    let mut count = 0usize;
    for &p in src_c {
        let q = vec3_add(mat3_vec(&rot, p), trans);
        if let Some((_, d2)) = dst_tree.nearest(q, max_dist_sq) {
            sq_sum += d2;
            count += 1;
        }
    }
    if count == 0 {
        return Err(Error::ConvergenceFailed);
    }

    Ok(GicpRunResult {
        rot,
        trans,
        rmse_m: libm::sqrt(sq_sum / (count as f64)),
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

    let band = extract_trunk_band(points, z_min_m, z_max_m, None, None);
    if band.len() < 6 {
        return Err(Error::InsufficientPoints);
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
    let n_slices = (libm::floor(span / SLICE_STEP_M) as usize).max(1);
    let actual_step = if n_slices == 1 && span < SLICE_STEP_M {
        span
    } else {
        SLICE_STEP_M
    };

    // Bucket band points into horizontal slices.
    let mut slices: Vec<Vec<[f64; 2]>> = vec![Vec::new(); n_slices];
    for p in &band {
        let z = p[2] as f64;
        let mut idx = libm::floor((z - z_lo) / actual_step) as isize;
        if idx < 0 {
            continue;
        }
        if (idx as usize) >= n_slices {
            if z <= z_hi + 1e-6 {
                idx = (n_slices - 1) as isize;
            } else {
                continue;
            }
        }
        slices[idx as usize].push([p[0] as f64, p[1] as f64]);
    }

    struct SliceFit {
        cx: f64,
        cy: f64,
        radius: f64,
        sq_residual_sum: f64,
        inlier_count: usize,
    }

    let mut fits: Vec<SliceFit> = Vec::new();
    let mut inliers_buf: Vec<[f64; 2]> = Vec::new();
    let mut angles_buf: Vec<f64> = Vec::new();

    for (slice_idx, pts) in slices.iter().enumerate() {
        if pts.len() < MIN_SLICE_INLIERS {
            continue;
        }

        let Some((rcx, rcy, rr)) =
            ransac_circle_2d(pts, slice_idx as u64, RANSAC_INLIER_TOL_M, MIN_RADIUS_M, MAX_RADIUS_M)
        else {
            continue;
        };

        inliers_buf.clear();
        for &p in pts {
            let d = libm::hypot(p[0] - rcx, p[1] - rcy);
            if (d - rr).abs() <= RANSAC_INLIER_TOL_M {
                inliers_buf.push(p);
            }
        }
        if inliers_buf.len() < MIN_SLICE_INLIERS {
            continue;
        }

        let Some((mut cx, mut cy, mut radius)) = taubin_circle_fit(&inliers_buf) else {
            continue;
        };
        if !cx.is_finite()
            || !cy.is_finite()
            || !radius.is_finite()
            || radius < MIN_RADIUS_M
            || radius > MAX_RADIUS_M
        {
            continue;
        }

        // Refine algebraically fitted circle with a few damped geometric Gauss-Newton steps.
        (cx, cy, radius) = refine_circle_geometric(&inliers_buf, cx, cy, radius);

        // Re-collect inliers against the refined circle and validate arc coverage & RMSE.
        inliers_buf.clear();
        angles_buf.clear();
        let mut sq_sum = 0.0f64;
        for &p in pts {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            let d = libm::hypot(dx, dy);
            let res = d - radius;
            if res.abs() <= RANSAC_INLIER_TOL_M {
                inliers_buf.push(p);
                angles_buf.push(libm::atan2(dy, dx));
                sq_sum += res * res;
            }
        }
        if inliers_buf.len() < MIN_SLICE_INLIERS {
            continue;
        }

        let slice_rmse = libm::sqrt(sq_sum / (inliers_buf.len() as f64));
        if slice_rmse > MAX_SLICE_RMSE_M {
            continue;
        }

        let arc_span = compute_arc_span(&mut angles_buf);
        if arc_span < MIN_ARC_SPAN_RAD {
            continue;
        }

        // Second Taubin + geometric pass on the refreshed inlier set for minimal bias.
        if let Some((cx2, cy2, r2)) = taubin_circle_fit(&inliers_buf) {
            if cx2.is_finite()
                && cy2.is_finite()
                && r2.is_finite()
                && (MIN_RADIUS_M..=MAX_RADIUS_M).contains(&r2)
            {
                let (fcx, fcy, fr) = refine_circle_geometric(&inliers_buf, cx2, cy2, r2);
                let mut sq_sum2 = 0.0f64;
                for &p in &inliers_buf {
                    let res = libm::hypot(p[0] - fcx, p[1] - fcy) - fr;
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

        let consistent: Vec<&SliceFit> = fits
            .iter()
            .filter(|f| {
                let cd = libm::hypot(f.cx - med_cx, f.cy - med_cy);
                cd <= center_tol && f.radius >= 0.5 * med_r && f.radius <= 1.5 * med_r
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
        libm::sqrt(total_sq / (total_n as f64)) as f32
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
// Balanced 3D KD-tree (pure #![no_std], zero unsafe, iterative queries)
// ---------------------------------------------------------------------------

const KD_NONE: u32 = u32::MAX;

struct KdNode {
    point: [f64; 3],
    orig_idx: usize,
    left: u32,
    right: u32,
    axis: u8,
}

struct KdTree3 {
    nodes: Vec<KdNode>,
    root: u32,
}

impl KdTree3 {
    fn build(points: &[[f64; 3]]) -> Self {
        let mut indices: Vec<usize> = (0..points.len()).collect();
        let mut nodes = Vec::with_capacity(points.len());
        let root = Self::build_rec(points, &mut indices, &mut nodes);
        Self { nodes, root }
    }

    fn build_rec(points: &[[f64; 3]], indices: &mut [usize], nodes: &mut Vec<KdNode>) -> u32 {
        if indices.is_empty() {
            return KD_NONE;
        }
        // Choose split axis with largest spatial extent for good aspect ratio on tall stems.
        let mut min_p = [f64::INFINITY; 3];
        let mut max_p = [f64::NEG_INFINITY; 3];
        for &idx in indices.iter() {
            let p = points[idx];
            for a in 0..3 {
                if p[a] < min_p[a] {
                    min_p[a] = p[a];
                }
                if p[a] > max_p[a] {
                    max_p[a] = p[a];
                }
            }
        }
        let ex = max_p[0] - min_p[0];
        let ey = max_p[1] - min_p[1];
        let ez = max_p[2] - min_p[2];
        let axis = if ex >= ey && ex >= ez {
            0usize
        } else if ey >= ez {
            1usize
        } else {
            2usize
        };

        let mid = indices.len() / 2;
        indices.select_nth_unstable_by(mid, |&a, &b| points[a][axis].total_cmp(&points[b][axis]));
        let orig_idx = indices[mid];
        let node_idx = nodes.len() as u32;
        nodes.push(KdNode {
            point: points[orig_idx],
            orig_idx,
            left: KD_NONE,
            right: KD_NONE,
            axis: axis as u8,
        });

        let (left_slice, rest) = indices.split_at_mut(mid);
        let right_slice = &mut rest[1..];
        let left = Self::build_rec(points, left_slice, nodes);
        let right = Self::build_rec(points, right_slice, nodes);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        node_idx
    }

    /// Bounded 1-NN search returning `(orig_idx, dist_sq)` if within `max_dist_sq`.
    fn nearest(&self, query: [f64; 3], max_dist_sq: f64) -> Option<(usize, f64)> {
        if self.root == KD_NONE {
            return None;
        }
        let mut best_idx = usize::MAX;
        let mut best_d2 = max_dist_sq;
        let mut stack = [(0u32, 0.0f64); 64];
        let mut sp = 0usize;
        stack[sp] = (self.root, 0.0);
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let (idx, min_axis_d2) = stack[sp];
            if min_axis_d2 > best_d2 {
                continue;
            }
            let node = &self.nodes[idx as usize];
            let dx = query[0] - node.point[0];
            let dy = query[1] - node.point[1];
            let dz = query[2] - node.point[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= best_d2 {
                best_d2 = d2;
                best_idx = node.orig_idx;
            }

            let axis = node.axis as usize;
            let diff = query[axis] - node.point[axis];
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            let diff2 = diff * diff;
            if far != KD_NONE && diff2 <= best_d2 && sp < stack.len() {
                stack[sp] = (far, diff2);
                sp += 1;
            }
            if near != KD_NONE && sp < stack.len() {
                stack[sp] = (near, 0.0);
                sp += 1;
            }
        }

        if best_idx == usize::MAX {
            None
        } else {
            Some((best_idx, best_d2))
        }
    }

    /// Exact k-NN search storing `(orig_idx, dist_sq)` sorted ascending in `out`.
    fn k_nearest(&self, query: [f64; 3], k: usize, out: &mut Vec<(usize, f64)>) {
        out.clear();
        if self.root == KD_NONE || k == 0 {
            return;
        }
        let mut stack = [(0u32, 0.0f64); 64];
        let mut sp = 0usize;
        stack[sp] = (self.root, 0.0);
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let (idx, min_axis_d2) = stack[sp];
            let worst_d2 = if out.len() == k {
                out[k - 1].1
            } else {
                f64::INFINITY
            };
            if min_axis_d2 > worst_d2 {
                continue;
            }

            let node = &self.nodes[idx as usize];
            let dx = query[0] - node.point[0];
            let dy = query[1] - node.point[1];
            let dz = query[2] - node.point[2];
            let d2 = dx * dx + dy * dy + dz * dz;

            if out.len() < k || d2 < out[k - 1].1 {
                let pos = out
                    .iter()
                    .position(|&(_, existing)| d2 < existing)
                    .unwrap_or(out.len());
                if out.len() < k {
                    out.insert(pos, (node.orig_idx, d2));
                } else {
                    out.pop();
                    out.insert(pos, (node.orig_idx, d2));
                }
            }

            let axis = node.axis as usize;
            let diff = query[axis] - node.point[axis];
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            let diff2 = diff * diff;
            let bound = if out.len() == k {
                out[k - 1].1
            } else {
                f64::INFINITY
            };
            if far != KD_NONE && diff2 <= bound && sp < stack.len() {
                stack[sp] = (far, diff2);
                sp += 1;
            }
            if near != KD_NONE && sp < stack.len() {
                stack[sp] = (near, 0.0);
                sp += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Local Regularized 3x3 Surface Covariance & Symmetric Jacobi Eigendecomposition
// ---------------------------------------------------------------------------

fn compute_regularized_covariances(
    points: &[[f64; 3]],
    tree: &KdTree3,
    k: usize,
    epsilon: f64,
) -> Vec<[[f64; 3]; 3]> {
    let mut covs = Vec::with_capacity(points.len());
    let mut neighbors = Vec::with_capacity(k);

    for &p in points {
        tree.k_nearest(p, k, &mut neighbors);
        if neighbors.len() < 3 {
            covs.push(MAT3_IDENTITY);
            continue;
        }

        let mut mean = [0.0f64; 3];
        for &(idx, _) in &neighbors {
            let np = points[idx];
            mean[0] += np[0];
            mean[1] += np[1];
            mean[2] += np[2];
        }
        let inv_n = 1.0 / (neighbors.len() as f64);
        mean[0] *= inv_n;
        mean[1] *= inv_n;
        mean[2] *= inv_n;

        let mut s = [[0.0f64; 3]; 3];
        for &(idx, _) in &neighbors {
            let np = points[idx];
            let d = [np[0] - mean[0], np[1] - mean[1], np[2] - mean[2]];
            for r in 0..3 {
                for c in r..3 {
                    s[r][c] += d[r] * d[c];
                }
            }
        }
        for r in 0..3 {
            for c in r..3 {
                s[r][c] *= inv_n;
                s[c][r] = s[r][c];
            }
        }

        let (evals, evecs) = jacobi_eigen_3x3(&s);
        if evals[2] < 1e-12 || !evals[0].is_finite() {
            covs.push(MAT3_IDENTITY);
            continue;
        }

        // Regularize eigenvalues to (epsilon, 1.0, 1.0): smallest eigenvector is surface normal.
        let reg = [epsilon, 1.0, 1.0];
        let mut c_reg = [[0.0f64; 3]; 3];
        for r in 0..3 {
            for c in r..3 {
                let mut sum = 0.0;
                for m in 0..3 {
                    sum += reg[m] * evecs[r][m] * evecs[c][m];
                }
                c_reg[r][c] = sum;
                c_reg[c][r] = sum;
            }
        }
        covs.push(c_reg);
    }

    covs
}

/// Cyclic Jacobi eigendecomposition of a symmetric `3x3` matrix.
///
/// Returns `(evals, evecs)` sorted ascending (`evals[0] <= evals[1] <= evals[2]`),
/// with eigenvector `j` stored in column `j` (`[evecs[0][j], evecs[1][j], evecs[2][j]]`).
fn jacobi_eigen_3x3(mat: &[[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = *mat;
    let mut v = MAT3_IDENTITY;

    for _ in 0..20 {
        let mut max_off = 0.0f64;
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            let abs_apq = apq.abs();
            if abs_apq > max_off {
                max_off = abs_apq;
            }
            if abs_apq < 1e-15 {
                continue;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + libm::sqrt(1.0 + tau * tau))
            } else {
                -1.0 / (-tau + libm::sqrt(1.0 + tau * tau))
            };
            let c = 1.0 / libm::sqrt(1.0 + t * t);
            let s = t * c;

            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for v_row in &mut v {
                let vrp = v_row[p];
                let vrq = v_row[q];
                v_row[p] = c * vrp - s * vrq;
                v_row[q] = s * vrp + c * vrq;
            }
        }
        if max_off < 1e-14 {
            break;
        }
    }

    let mut evals = [a[0][0], a[1][1], a[2][2]];
    let mut order = [0usize, 1, 2];
    if evals[order[0]] > evals[order[1]] {
        order.swap(0, 1);
    }
    if evals[order[1]] > evals[order[2]] {
        order.swap(1, 2);
    }
    if evals[order[0]] > evals[order[1]] {
        order.swap(0, 1);
    }

    let sorted_evals = [evals[order[0]], evals[order[1]], evals[order[2]]];
    let mut sorted_v = [[0.0f64; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            sorted_v[row][col] = v[row][order[col]];
        }
    }
    evals = sorted_evals;
    (evals, sorted_v)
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
    let theta = libm::sqrt(theta2);

    let (a, b, c) = if theta > 1e-6 {
        let sin_t = libm::sin(theta);
        let cos_t = libm::cos(theta);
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

/// Closed-form inverse of a symmetric positive-definite `3x3` matrix.
fn invert_sym_3x3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][1];
    let e = m[1][2];
    let f = m[2][2];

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
        [c00 * inv, c01 * inv, c02 * inv],
        [c01 * inv, c11 * inv, c12 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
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
                l[i][i] = libm::sqrt(sum);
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
    let c1_orth = [c1[0] - proj * u0[0], c1[1] - proj * u0[1], c1[2] - proj * u0[2]];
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

    let tol2 = inlier_tol * inlier_tol;
    let mut best_score = f64::INFINITY;
    let mut best_inliers = 0usize;
    let mut best_model: Option<(f64, f64, f64)> = None;

    let mut eval_triplet = |i0: usize, i1: usize, i2: usize| {
        let Some((cx, cy, r)) = circumcircle_2d(pts[i0], pts[i1], pts[i2]) else {
            return;
        };
        if !cx.is_finite() || !cy.is_finite() || !r.is_finite() || r < min_r || r > max_r {
            return;
        }
        let mut score = 0.0f64;
        let mut inliers = 0usize;
        for &p in pts {
            let err = libm::hypot(p[0] - cx, p[1] - cy) - r;
            let e2 = err * err;
            if e2 <= tol2 {
                inliers += 1;
                score += e2;
            } else {
                score += tol2;
            }
        }
        if score < best_score || ((score - best_score).abs() < 1e-12 && inliers > best_inliers) {
            best_score = score;
            best_inliers = inliers;
            best_model = Some((cx, cy, r));
        }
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
        let iterations = 120usize;
        for _ in 0..iterations {
            let i0 = (splitmix_next(&mut state) as usize) % n;
            let mut i1 = (splitmix_next(&mut state) as usize) % n;
            if i1 == i0 {
                i1 = (i1 + 1) % n;
            }
            let mut i2 = (splitmix_next(&mut state) as usize) % n;
            while i2 == i0 || i2 == i1 {
                i2 = (i2 + 1) % n;
            }
            eval_triplet(i0, i1, i2);
        }
    }

    best_model
}

fn circumcircle_2d(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> Option<(f64, f64, f64)> {
    let bx = p1[0] - p0[0];
    let by = p1[1] - p0[1];
    let cx = p2[0] - p0[0];
    let cy = p2[1] - p0[1];
    let denom = 2.0 * (bx * cy - by * cx);
    if denom.abs() < 1e-10 {
        return None;
    }
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let ux = (cy * b2 - by * c2) / denom;
    let uy = (bx * c2 - cx * b2) / denom;
    let r = libm::hypot(ux, uy);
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
    Some((uc + mean_x, vc + mean_y, libm::sqrt(r2)))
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
        let mut h = [[0.0f64; 3]; 3];
        let mut g = [0.0f64; 3];

        for &p in pts {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            let d = libm::hypot(dx, dy);
            if d < 1e-12 {
                continue;
            }
            // Residual e_i = d - r; Jacobian de_i/d(cx, cy, r) = [-dx/d, -dy/d, -1]
            let j = [-dx / d, -dy / d, -1.0];
            let res = d - r;
            for a in 0..3 {
                for b in a..3 {
                    h[a][b] += j[a] * j[b];
                }
                g[a] -= j[a] * res;
            }
        }
        h[1][0] = h[0][1];
        h[2][0] = h[0][2];
        h[2][1] = h[1][2];

        for (k, row) in h.iter_mut().enumerate() {
            row[k] += lambda * row[k].abs().max(1e-6);
        }

        let Some(inv_h) = invert_sym_3x3(&h) else {
            break;
        };
        let step = mat3_vec(&inv_h, g);
        let ncx = cx + step[0];
        let ncy = cy + step[1];
        let nr = r + step[2];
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
            if libm::sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]) < 1e-9 {
                break;
            }
        } else {
            lambda *= 10.0;
        }
    }

    (cx, cy, r)
}

fn circle_radial_sse(pts: &[[f64; 2]], cx: f64, cy: f64, r: f64) -> f64 {
    let mut sse = 0.0f64;
    for &p in pts {
        let e = libm::hypot(p[0] - cx, p[1] - cy) - r;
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
fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
    let n = libm::sqrt(vec3_dot(a, a));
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
fn mat3_add(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][c] + b[r][c];
        }
    }
    out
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

#[inline]
fn mat3_mul_transpose(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[c][0] + a[r][1] * b[c][1] + a[r][2] * b[c][2];
        }
    }
    out
}

