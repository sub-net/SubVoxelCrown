//! Integration tests for Fast GICP registration and cylindrical trunk caliper estimation
//! (`arxiv:2507.01912`).

use core::f32::consts::{PI, TAU};

use sub_voxelcrown_core::gicp::{
    align_gicp, align_gicp_with_init, extract_trunk_band, fit_trunk_caliper, GicpConfig,
    Se3Transform, DEFAULT_TRUNK_Z_MAX_OFFSET_M, DEFAULT_TRUNK_Z_MIN_OFFSET_M,
};
use sub_voxelcrown_core::synth::{generate_trunk_cloud, SplitMix64, SyntheticTrunkConfig};
use sub_voxelcrown_core::Error;

/// Build a rigid `SE(3)` transform applying ZYX Euler angles (degrees) around `pivot`
/// followed by translation `t` (metres): `p -> R * (p - pivot) + pivot + t`.
fn se3_around_pivot_deg(
    pivot: [f32; 3],
    roll_deg: f32,
    pitch_deg: f32,
    yaw_deg: f32,
    t: [f32; 3],
) -> Se3Transform {
    let base = se3_from_euler_deg(roll_deg, pitch_deg, yaw_deg, [0.0, 0.0, 0.0]);
    let rp = base.transform_point(pivot);
    Se3Transform {
        rotation: base.rotation,
        translation: [
            pivot[0] - rp[0] + t[0],
            pivot[1] - rp[1] + t[1],
            pivot[2] - rp[2] + t[2],
        ],
        rmse_m: 0.0,
        iterations: 0,
        converged: true,
    }
}

/// Build a rigid `SE(3)` transform from ZYX Euler angles (in degrees) and translation (in metres).
fn se3_from_euler_deg(roll_deg: f32, pitch_deg: f32, yaw_deg: f32, t: [f32; 3]) -> Se3Transform {
    let rx = roll_deg.to_radians();
    let ry = pitch_deg.to_radians();
    let rz = yaw_deg.to_radians();

    let (sx, cx) = (rx.sin(), rx.cos());
    let (sy, cy) = (ry.sin(), ry.cos());
    let (sz, cz) = (rz.sin(), rz.cos());

    // R = Rz(yaw) * Ry(pitch) * Rx(roll)
    let r = [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ];
    Se3Transform {
        rotation: r,
        translation: t,
        rmse_m: 0.0,
        iterations: 0,
        converged: true,
    }
}

/// Assert `R^T R = I` and `det(R) = +1` within tolerance.
fn assert_valid_so3(r: &[[f32; 3]; 3]) {
    for i in 0..3 {
        for j in 0..3 {
            let dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (dot - expected).abs() < 1e-5,
                "R^T R [{i}][{j}] = {dot}, expected {expected}"
            );
        }
    }
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    assert!((det - 1.0).abs() < 1e-5, "det(R) = {det}, expected +1.0");
}

/// Geodesic rotation angle error in degrees between two `3x3` rotation matrices.
fn rotation_error_deg(r_est: &[[f32; 3]; 3], r_true: &[[f32; 3]; 3]) -> f32 {
    // trace(R_est^T * R_true)
    let mut tr = 0.0f32;
    for i in 0..3 {
        for k in 0..3 {
            tr += r_est[k][i] * r_true[k][i];
        }
    }
    let cos_angle = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
    cos_angle.acos().to_degrees()
}

/// Generate a realistic tree stem scan with ground collar, cylindrical trunk (`0.15..0.90 m`),
/// and a primary lower scaffold stub so all 6 DOF are geometrically observable.
fn generate_stem_with_collar_and_fork(
    seed: u64,
    diameter_m: f32,
    center_xy: [f32; 2],
    arc_start_rad: f32,
    arc_span_rad: f32,
    noise_m: f32,
) -> Vec<[f32; 3]> {
    let mut rng = SplitMix64::new(seed);
    let mut pts = generate_trunk_cloud(&SyntheticTrunkConfig {
        seed,
        diameter_m,
        z_min_m: 0.05,
        z_max_m: 1.00,
        center_xy_m: center_xy,
        point_count: 900,
        range_noise_m: noise_m,
        arc_start_rad,
        arc_span_rad,
        outlier_count: 0,
    });

    // Ground collar ring around base (z ≈ 0.0 m) locking Z translation and roll/pitch.
    let r_trunk = 0.5 * diameter_m;
    for _ in 0..220 {
        let theta = rng.next_f32() * TAU;
        let rad = r_trunk + 0.03 + rng.next_f32() * 0.25;
        let z = rng.next_signed_f32() * noise_m;
        pts.push([
            center_xy[0] + rad * theta.cos(),
            center_xy[1] + rad * theta.sin(),
            z,
        ]);
    }

    // Asymmetric primary scaffold fork stubs near z = 1.00..1.45 m locking yaw around Z.
    for _ in 0..240 {
        let s = rng.next_f32() * 0.45;
        let phi = rng.next_f32() * TAU;
        let br = 0.025 + rng.next_signed_f32() * noise_m;
        let bx = center_xy[0] + s * 0.78 + br * 0.3 * phi.cos();
        let by = center_xy[1] + s * 0.22 + br * phi.sin();
        let bz = 1.00 + s * 0.58 + br * 0.8 * phi.cos();
        pts.push([bx, by, bz]);
    }
    for _ in 0..200 {
        let s = rng.next_f32() * 0.40;
        let phi = rng.next_f32() * TAU;
        let br = 0.022 + rng.next_signed_f32() * noise_m;
        let bx = center_xy[0] - s * 0.35 + br * phi.sin();
        let by = center_xy[1] + s * 0.72 + br * 0.3 * phi.cos();
        let bz = 1.05 + s * 0.60 + br * 0.8 * phi.cos();
        pts.push([bx, by, bz]);
    }

    pts
}

#[test]
fn trunk_band_extraction_filters_z_radius_and_non_finite() {
    let pts = vec![
        [0.0, 0.0, 0.10],          // below z_min
        [0.02, 0.01, 0.20],        // inside
        [0.04, -0.03, 0.55],       // inside
        [0.50, 0.0, 0.50],         // outside max_radius
        [0.01, 0.01, 0.95],        // above z_max
        [f32::NAN, 0.0, 0.40],     // non-finite
        [0.0, f32::INFINITY, 0.5], // non-finite
    ];
    let band = extract_trunk_band(
        &pts,
        DEFAULT_TRUNK_Z_MIN_OFFSET_M,
        DEFAULT_TRUNK_Z_MAX_OFFSET_M,
        Some([0.0, 0.0]),
        Some(0.20),
    );
    assert_eq!(band.len(), 2);
    assert_eq!(band[0], [0.02, 0.01, 0.20]);
    assert_eq!(band[1], [0.04, -0.03, 0.55]);
}

#[test]
fn se3_transform_invariants_and_asymmetric_landmarks() {
    // Explicit right-handed Z-up verification on >= 3 asymmetric landmarks.
    let tf = se3_from_euler_deg(4.0, -3.5, 5.0, [0.15, -0.12, 0.14]);
    assert_valid_so3(&tf.rotation);

    let inv = tf.inverse();
    assert_valid_so3(&inv.rotation);

    let landmarks = [
        [1.0f32, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
        [0.35, -0.70, 1.25],
    ];
    for p in landmarks {
        let q = tf.transform_point(p);
        let back = inv.transform_point(q);
        for a in 0..3 {
            assert!(
                (back[a] - p[a]).abs() < 1e-5,
                "round-trip mismatch axis {a}: got {}, expected {}",
                back[a],
                p[a]
            );
        }
    }

    let comp = tf.compose(&inv);
    assert_valid_so3(&comp.rotation);
    for &t in &comp.translation {
        assert!(t.abs() < 1e-5);
    }
}

#[test]
fn fast_gicp_aligns_misaligned_half_scans_within_3mm() {
    // Dual-sided overlapping half-scans (220 deg each) with ±3 mm range noise
    // and full 6-DOF misalignment up to ±0.15 m translation and ±5 deg rotation.
    let cases = [
        (
            0.06f32,
            4.5f32,
            -3.5f32,
            5.0f32,
            [0.14f32, -0.12, 0.13],
            101u64,
        ),
        (
            0.12f32,
            -5.0f32,
            4.0f32,
            -4.5f32,
            [-0.15f32, 0.11, -0.14],
            202u64,
        ),
        (
            0.18f32,
            3.0f32,
            5.0f32,
            4.0f32,
            [0.10f32, 0.15, -0.11],
            303u64,
        ),
    ];

    let cfg = GicpConfig::default();

    for &(diam, roll, pitch, yaw, trans, seed) in &cases {
        let center = [2.4f32, -1.7f32];
        // Dormant 360-deg reference trunk + misaligned 220-deg leafed partial pass (arxiv:2507.01912)
        let dst = generate_stem_with_collar_and_fork(seed, diam, center, 0.0, TAU, 0.003);
        let src_aligned = generate_stem_with_collar_and_fork(
            seed ^ 0xDEAD_BEEF,
            diam,
            center,
            120.0f32.to_radians(),
            220.0f32.to_radians(),
            0.003,
        );

        // Perturb src by T_misalign around the trunk anchor; true alignment src_perturbed -> dst
        // is T_misalign.inverse().
        let anchor = [center[0], center[1], 0.50];
        let t_misalign = se3_around_pivot_deg(anchor, roll, pitch, yaw, trans);
        let t_true = t_misalign.inverse();
        let src_perturbed: Vec<[f32; 3]> = src_aligned
            .iter()
            .map(|&p| t_misalign.transform_point(p))
            .collect();

        let est = align_gicp(&src_perturbed, &dst, &cfg).expect("GICP should converge");
        assert_valid_so3(&est.rotation);
        assert!(
            est.iterations <= cfg.max_iterations,
            "exceeded max_iterations: {}",
            est.iterations
        );

        // Measure rigid translation error at the trunk anchor (rotation + translation combined)
        // and pure rotation error.
        let anchor_perturbed = t_misalign.transform_point(anchor);
        let anchor_recovered = est.transform_point(anchor_perturbed);
        let dx = anchor_recovered[0] - anchor[0];
        let dy = anchor_recovered[1] - anchor[1];
        let dz = anchor_recovered[2] - anchor[2];
        let err_m = (dx * dx + dy * dy + dz * dz).sqrt();
        let rot_err = rotation_error_deg(&est.rotation, &t_true.rotation);

        assert!(
            err_m < 0.003,
            "diam={diam}m: trunk anchor alignment error = {:.4} m (>= 3 mm), rot_err = {:.3} deg, iters={}",
            err_m,
            rot_err,
            est.iterations
        );
        assert!(
            rot_err < 1.0,
            "diam={diam}m: rotation error = {:.3} deg (>= 1.0 deg)",
            rot_err
        );
    }
}

#[test]
fn trunk_caliper_accuracy_across_diameter_range_with_outliers() {
    // arxiv:2507.01912 target: <= 5.5 mm RMSE across 0.06 m ..= 0.18 m trunks
    // with ±3 mm deterministic range noise and foliage/twig outliers.
    let diameters = [0.06f32, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18];
    let mut sq_err_sum = 0.0f64;

    for (i, &true_d) in diameters.iter().enumerate() {
        let seed = 0xC411_0000_u64 + (i as u64) * 97;
        let center = [1.25 - 0.3 * (i as f32), -0.80 + 0.25 * (i as f32)];

        // Two overlapping half-scans merged + 25% stray foliage outliers.
        let mut pts = generate_trunk_cloud(&SyntheticTrunkConfig {
            seed,
            diameter_m: true_d,
            z_min_m: DEFAULT_TRUNK_Z_MIN_OFFSET_M,
            z_max_m: DEFAULT_TRUNK_Z_MAX_OFFSET_M,
            center_xy_m: center,
            point_count: 900,
            range_noise_m: 0.003,
            arc_start_rad: 0.0,
            arc_span_rad: PI * 1.15,
            outlier_count: 200,
        });
        let pass2 = generate_trunk_cloud(&SyntheticTrunkConfig {
            seed: seed ^ 0x55AA_33CC,
            diameter_m: true_d,
            z_min_m: DEFAULT_TRUNK_Z_MIN_OFFSET_M,
            z_max_m: DEFAULT_TRUNK_Z_MAX_OFFSET_M,
            center_xy_m: center,
            point_count: 900,
            range_noise_m: 0.003,
            arc_start_rad: PI * 0.90,
            arc_span_rad: PI * 1.15,
            outlier_count: 200,
        });
        pts.extend_from_slice(&pass2);

        let est = fit_trunk_caliper(
            &pts,
            DEFAULT_TRUNK_Z_MIN_OFFSET_M,
            DEFAULT_TRUNK_Z_MAX_OFFSET_M,
        )
        .expect("caliper fit should succeed");

        assert!(
            est.valid_slices >= 10,
            "diam={true_d}m: expected >= 10 valid slices, got {}",
            est.valid_slices
        );
        let err = (est.caliper_m - true_d) as f64;
        sq_err_sum += err * err;

        assert!(
            err.abs() <= 0.0055,
            "diam={true_d}m: estimated {:.5}m (error {:.2}mm > 5.5mm), rmse={:.4}m",
            est.caliper_m,
            err.abs() * 1000.0,
            est.caliper_rmse_m
        );
        assert!(
            est.caliper_rmse_m <= 0.0055,
            "diam={true_d}m: radial residual RMSE {:.4}m > 0.0055m",
            est.caliper_rmse_m
        );

        let center_err = ((est.center_xy_m[0] - center[0]).powi(2)
            + (est.center_xy_m[1] - center[1]).powi(2))
        .sqrt();
        assert!(
            center_err <= 0.004,
            "diam={true_d}m: center error {:.4}m > 4mm",
            center_err
        );
    }

    let overall_rmse = (sq_err_sum / (diameters.len() as f64)).sqrt();
    assert!(
        overall_rmse <= 0.0055,
        "overall caliper RMSE across 0.06..0.18m = {:.5}m (> 0.0055m)",
        overall_rmse
    );
}

#[test]
fn gicp_then_caliper_end_to_end_fusion() {
    // End-to-end dual-pass registration + trunk caliper estimation with outliers.
    let true_diam = 0.115f32;
    let center = [0.6f32, -0.4f32];
    let dormant = generate_stem_with_collar_and_fork(7001, true_diam, center, 0.0, TAU, 0.003);
    let leafed_aligned = generate_stem_with_collar_and_fork(
        7002,
        true_diam,
        center,
        150.0f32.to_radians(),
        220.0f32.to_radians(),
        0.003,
    );

    let anchor = [center[0], center[1], 0.50];
    let misalign = se3_around_pivot_deg(anchor, -4.0, 3.5, -5.0, [0.13, -0.14, 0.12]);
    let leafed_raw: Vec<[f32; 3]> = leafed_aligned
        .iter()
        .map(|&p| misalign.transform_point(p))
        .collect();

    let tf = align_gicp(&leafed_raw, &dormant, &GicpConfig::default())
        .expect("end-to-end GICP should converge");
    assert_valid_so3(&tf.rotation);
    let recovered = tf.transform_point(misalign.transform_point(anchor));
    let align_err = ((recovered[0] - anchor[0]).powi(2)
        + (recovered[1] - anchor[1]).powi(2)
        + (recovered[2] - anchor[2]).powi(2))
    .sqrt();
    assert!(
        align_err < 0.003,
        "end-to-end GICP alignment error {:.4}m >= 3mm",
        align_err
    );

    // Fuse aligned leafed scan with dormant reference + add foliage outliers.
    let mut fused = dormant;
    fused.extend(leafed_raw.iter().map(|&p| tf.transform_point(p)));
    let mut rng = SplitMix64::new(7003);
    for _ in 0..250 {
        let th = rng.next_f32() * TAU;
        let rad = 0.15 + rng.next_f32() * 0.30;
        let z = 0.15 + rng.next_f32() * 0.75;
        fused.push([center[0] + rad * th.cos(), center[1] + rad * th.sin(), z]);
    }

    let est = fit_trunk_caliper(
        &fused,
        DEFAULT_TRUNK_Z_MIN_OFFSET_M,
        DEFAULT_TRUNK_Z_MAX_OFFSET_M,
    )
    .expect("fused caliper fit should succeed");

    assert!(
        (est.caliper_m - true_diam).abs() <= 0.0055,
        "fused caliper {:.5}m vs true {:.5}m (err {:.2}mm)",
        est.caliper_m,
        true_diam,
        (est.caliper_m - true_diam).abs() * 1000.0
    );
    assert!(est.caliper_rmse_m <= 0.0055);
}

#[test]
fn handles_sparse_and_degenerate_inputs_cleanly() {
    let cfg = GicpConfig::default();
    assert_eq!(
        align_gicp(&[], &[[0.0, 0.0, 0.0]; 3], &cfg),
        Err(Error::EmptyPointCloud)
    );
    assert_eq!(
        align_gicp(&[[0.0, 0.0, 0.0]; 2], &[[0.0, 0.0, 0.0]; 3], &cfg),
        Err(Error::InsufficientPoints)
    );
    assert_eq!(
        align_gicp(
            &[[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &cfg
        ),
        Err(Error::NonFinitePoint)
    );

    assert_eq!(
        fit_trunk_caliper(&[], 0.15, 0.90),
        Err(Error::EmptyPointCloud)
    );
    assert_eq!(
        fit_trunk_caliper(&[[0.0, 0.0, 0.5]; 4], 0.15, 0.90),
        Err(Error::InsufficientPoints)
    );
    assert!(matches!(
        fit_trunk_caliper(&[[0.0, 0.0, 0.5]; 10], 0.90, 0.15),
        Err(Error::InvalidParameter(_))
    ));
    // Strictly collinear points should be rejected as degenerate geometry.
    let collinear: Vec<[f32; 3]> = (0..30)
        .map(|i| [(i as f32) * 0.01, 0.0, 0.20 + ((i % 3) as f32) * 0.01])
        .collect();
    assert_eq!(
        fit_trunk_caliper(&collinear, 0.15, 0.90),
        Err(Error::DegenerateGeometry)
    );
}

#[test]
fn partial_overlap_benchmark_pair_and_large_k_and_tangency_trap() {
    // 1. Partial-overlap dual-arc pair (1.4*PI each, shifted by 0.7*PI -> ~43% non-overlapping arc).
    //    Verifies accurate convergence without needing centroid-shift fallback to misfire.
    let diam = 0.12f32;
    let dst = generate_stem_with_collar_and_fork(
        0x4749_4350_0001,
        diam,
        [0.0, 0.0],
        0.0,
        PI * 1.4,
        0.0025,
    );
    let src_aligned = generate_stem_with_collar_and_fork(
        0x4749_4350_0002,
        diam,
        [0.0, 0.0],
        PI * 0.7,
        PI * 1.4,
        0.0025,
    );
    let shift = [0.08f32, -0.06, 0.03];
    let misalign = se3_from_euler_deg(0.0, 0.0, 4.0, shift);
    let src: Vec<[f32; 3]> = src_aligned
        .iter()
        .map(|&p| misalign.transform_point(p))
        .collect();

    let tf = align_gicp(&src, &dst, &GicpConfig::default())
        .expect("partial-overlap GICP should converge");
    assert_valid_so3(&tf.rotation);
    let origin_aligned = tf.transform_point(shift);
    let err_m = (origin_aligned[0] * origin_aligned[0]
        + origin_aligned[1] * origin_aligned[1]
        + origin_aligned[2] * origin_aligned[2])
        .sqrt();
    assert!(
        err_m < 0.002,
        "partial-overlap GICP error {:.4} m (>= 2 mm), iters={}",
        err_m,
        tf.iterations
    );

    // 2. Exercise k_neighbors > 32 fallback path + align_gicp_with_init.
    let cfg_large_k = GicpConfig {
        k_neighbors: 40,
        ..GicpConfig::default()
    };
    let tf_large_k = align_gicp_with_init(&src, &dst, &Se3Transform::identity(), &cfg_large_k)
        .expect("large-k GICP should converge");
    assert_valid_so3(&tf_large_k.rotation);
    let origin_large_k = tf_large_k.transform_point(shift);
    let err_large_k = (origin_large_k[0] * origin_large_k[0]
        + origin_large_k[1] * origin_large_k[1]
        + origin_large_k[2] * origin_large_k[2])
        .sqrt();
    assert!(
        err_large_k < 0.003,
        "large-k GICP error {:.4} m (>= 3 mm)",
        err_large_k
    );

    // 3. Explicit thin-cylinder tangency trap (> 4x diameter lateral shift).
    let thin_d = 0.05f32;
    let thin_center = [1.5f32, -1.2f32];
    let thin_dst = generate_stem_with_collar_and_fork(9001, thin_d, thin_center, 0.0, TAU, 0.0025);
    let thin_src_base = generate_stem_with_collar_and_fork(
        9002,
        thin_d,
        thin_center,
        90.0f32.to_radians(),
        220.0f32.to_radians(),
        0.0025,
    );
    let anchor = [thin_center[0], thin_center[1], 0.50];
    let trap = se3_around_pivot_deg(anchor, 3.0, -4.0, 4.5, [0.16, -0.14, 0.10]);
    let thin_src: Vec<[f32; 3]> = thin_src_base
        .iter()
        .map(|&p| trap.transform_point(p))
        .collect();

    let tf_trap = align_gicp(&thin_src, &thin_dst, &GicpConfig::default())
        .expect("tangency-trap fallback should converge");
    assert_valid_so3(&tf_trap.rotation);
    let rec = tf_trap.transform_point(trap.transform_point(anchor));
    let trap_err = ((rec[0] - anchor[0]).powi(2)
        + (rec[1] - anchor[1]).powi(2)
        + (rec[2] - anchor[2]).powi(2))
    .sqrt();
    assert!(
        trap_err < 0.003,
        "tangency-trap GICP error {:.4} m (>= 3 mm)",
        trap_err
    );
}

#[test]
fn gicp_edge_paths_small_epsilon_large_k_outliers_and_tiny_cloud() {
    // 1. Exact benchmark-shaped 1,260 vs 1,260 pair: verify < 1 mm accuracy and <= 15 iters.
    let diam = 0.12f32;
    let dst = generate_stem_with_collar_and_fork(
        0x4749_4350_0001,
        diam,
        [0.0, 0.0],
        0.0,
        PI * 1.4,
        0.0025,
    );
    let src_aligned = generate_stem_with_collar_and_fork(
        0x4749_4350_0002,
        diam,
        [0.0, 0.0],
        PI * 0.7,
        PI * 1.4,
        0.0025,
    );
    let shift = [0.08f32, -0.06, 0.03];
    let misalign = se3_from_euler_deg(0.0, 0.0, 4.0, shift);
    let src: Vec<[f32; 3]> = src_aligned
        .iter()
        .map(|&p| misalign.transform_point(p))
        .collect();

    let tf_std = align_gicp(&src, &dst, &GicpConfig::default()).expect("default GICP");
    assert_valid_so3(&tf_std.rotation);
    let p_std = tf_std.transform_point(shift);
    let err_std = (p_std[0] * p_std[0] + p_std[1] * p_std[1] + p_std[2] * p_std[2]).sqrt();
    assert!(
        err_std < 0.001,
        "fork-stem pair trans_err = {:.4} mm (>= 1.0 mm), iters={}",
        err_std * 1000.0,
        tf_std.iterations
    );

    // 1b. Exact 1,260 vs 1,260 benchmark-shaped stem+collar+stub pair: verify < 0.5 mm error.
    let gen_bench_stem = |seed: u64, arc_start_rad: f32, arc_span_rad: f32| -> Vec<[f32; 3]> {
        let noise_m = 0.0025f32;
        let mut rng = SplitMix64::new(seed);
        let mut pts = generate_trunk_cloud(&SyntheticTrunkConfig {
            seed,
            diameter_m: diam,
            z_min_m: 0.05,
            z_max_m: 1.00,
            center_xy_m: [0.0, 0.0],
            point_count: 900,
            range_noise_m: noise_m,
            arc_start_rad,
            arc_span_rad,
            outlier_count: 0,
        });
        let r_trunk = 0.5 * diam;
        for _ in 0..200 {
            let theta = rng.next_f32() * TAU;
            let rad = r_trunk + 0.03 + rng.next_f32() * 0.24;
            let z = rng.next_signed_f32() * noise_m;
            pts.push([rad * theta.cos(), rad * theta.sin(), z]);
        }
        for _ in 0..160 {
            let s = rng.next_f32() * 0.30;
            let phi = rng.next_f32() * TAU;
            let br = 0.025 + rng.next_signed_f32() * noise_m;
            pts.push([
                s * 0.75 + br * 0.3 * phi.cos(),
                s * 0.25 + br * phi.sin(),
                1.00 + s * 0.61 + br * 0.8 * phi.cos(),
            ]);
        }
        pts
    };
    let b_dst = gen_bench_stem(0x4749_4350_0000_0001, 0.0, PI * 1.4);
    let b_src_a = gen_bench_stem(0x4749_4350_0000_0002, PI * 0.7, PI * 1.4);
    let b_src: Vec<[f32; 3]> = b_src_a
        .iter()
        .map(|&p| misalign.transform_point(p))
        .collect();
    let tf_bench = align_gicp(&b_src, &b_dst, &GicpConfig::default()).expect("bench pair GICP");
    assert_valid_so3(&tf_bench.rotation);
    let p_bench = tf_bench.transform_point(shift);
    let err_bench =
        (p_bench[0] * p_bench[0] + p_bench[1] * p_bench[1] + p_bench[2] * p_bench[2]).sqrt();
    assert!(
        err_bench < 0.0005,
        "1260-pt bench pair trans_err = {:.4} mm (>= 0.5 mm), iters={}",
        err_bench * 1000.0,
        tf_bench.iterations
    );
    assert!(
        tf_bench.converged && tf_bench.iterations <= 9,
        "expected converged bench pair in <= 9 iters, got converged={} iters={}",
        tf_bench.converged,
        tf_bench.iterations
    );

    // 2. Small epsilon (< 1e-4) exercises f64 covariance inverse fallback path.
    let cfg_small_eps = GicpConfig {
        epsilon: 1e-5,
        ..GicpConfig::default()
    };
    let tf_eps = align_gicp(&src, &dst, &cfg_small_eps).expect("small-epsilon GICP");
    assert_valid_so3(&tf_eps.rotation);
    let p_eps = tf_eps.transform_point(shift);
    let err_eps = (p_eps[0] * p_eps[0] + p_eps[1] * p_eps[1] + p_eps[2] * p_eps[2]).sqrt();
    assert!(
        err_eps < 0.002,
        "small-epsilon GICP error {:.4} m (>= 2 mm)",
        err_eps
    );

    // 3. Isolated far outliers with default k=12 exercise Ring-2 / full-cloud fallback
    //    without hurting accuracy (< 1 mm).
    let mut dst_with_outlier = dst.clone();
    dst_with_outlier.push([3.5, -2.5, 4.0]);
    let mut src_with_outlier = src.clone();
    src_with_outlier.push([-3.5, 2.5, 4.0]);
    let tf_out = align_gicp(&src_with_outlier, &dst_with_outlier, &GicpConfig::default())
        .expect("isolated outlier GICP");
    assert_valid_so3(&tf_out.rotation);
    let p_out = tf_out.transform_point(shift);
    let err_out = (p_out[0] * p_out[0] + p_out[1] * p_out[1] + p_out[2] * p_out[2]).sqrt();
    assert!(
        err_out < 0.001,
        "isolated outlier GICP error {:.4} m (>= 1 mm)",
        err_out
    );

    // 4. Large k_neighbors > 64 exercises Vec-backed heap path cleanly.
    let cfg_k70 = GicpConfig {
        k_neighbors: 70,
        ..GicpConfig::default()
    };
    let tf_k70 = align_gicp(&src_with_outlier, &dst_with_outlier, &cfg_k70)
        .expect("k=70 with isolated outlier GICP");
    assert_valid_so3(&tf_k70.rotation);
    let p_k70 = tf_k70.transform_point(shift);
    let err_k70 = (p_k70[0] * p_k70[0] + p_k70[1] * p_k70[1] + p_k70[2] * p_k70[2]).sqrt();
    assert!(
        err_k70 < 0.010,
        "k=70 outlier GICP error {:.4} m (>= 10 mm)",
        err_k70
    );

    // 4. Tiny cloud (n = 6 <= k_neighbors) exercises n <= k fast path cleanly.
    let tiny_dst = [
        [0.0f32, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.1, 0.1, 0.0],
        [0.05, 0.05, 0.1],
        [0.0, 0.0, 0.1],
    ];
    let tiny_src: Vec<[f32; 3]> = tiny_dst
        .iter()
        .map(|&p| [p[0] + 0.01, p[1] - 0.01, p[2] + 0.005])
        .collect();
    let tf_tiny = align_gicp(&tiny_src, &tiny_dst, &GicpConfig::default()).expect("tiny cloud");
    assert_valid_so3(&tf_tiny.rotation);
}

#[test]
fn caliper_rejects_unbounded_z_spans_without_oom() {
    let pts = [[0.0f32, 0.0, 0.5]; 10];
    for &(z_min, z_max) in &[
        (0.0f32, 1e8_f32),
        (0.0f32, f32::MAX),
        (-f32::MAX, f32::MAX),
        (0.0f32, 205.0f32),
        (f32::NAN, 1.0f32),
        (0.0f32, f32::INFINITY),
    ] {
        assert!(
            matches!(
                fit_trunk_caliper(&pts, z_min, z_max),
                Err(Error::InvalidParameter(_))
            ),
            "expected InvalidParameter for z span ({z_min}, {z_max})"
        );
    }
}

#[test]
fn caliper_default_band_yields_all_15_slices_and_respects_radius_bounds() {
    // Default band 0.15..0.90 m has span 0.75 m = 15 x 0.05 m slices.
    let pts = generate_trunk_cloud(&SyntheticTrunkConfig {
        seed: 0x1515_1515,
        diameter_m: 0.12,
        z_min_m: DEFAULT_TRUNK_Z_MIN_OFFSET_M,
        z_max_m: DEFAULT_TRUNK_Z_MAX_OFFSET_M,
        center_xy_m: [0.35, -0.45],
        point_count: 3000,
        range_noise_m: 0.001,
        arc_start_rad: 0.0,
        arc_span_rad: TAU,
        outlier_count: 0,
    });

    let est = fit_trunk_caliper(
        &pts,
        DEFAULT_TRUNK_Z_MIN_OFFSET_M,
        DEFAULT_TRUNK_Z_MAX_OFFSET_M,
    )
    .expect("clean 15-slice trunk fit");
    assert_eq!(
        est.valid_slices, 15,
        "expected all 15 horizontal slices in default 0.15..0.90 m band, got {}",
        est.valid_slices
    );
    assert!(
        (est.caliper_m - 0.12).abs() < 0.002,
        "unexpected caliper {:.5} m",
        est.caliper_m
    );
    assert!(
        (0.01..=3.00).contains(&est.caliper_m),
        "caliper {:.5} m outside valid [0.01, 3.00] m diameter bounds",
        est.caliper_m
    );
}

#[test]
fn gicp_rejects_subnormal_epsilon_verifies_convergence_and_exact_final_rmse() {
    let dst = generate_stem_with_collar_and_fork(0xE001, 0.12, [0.0, 0.0], 0.0, TAU, 0.002);
    let src_aligned =
        generate_stem_with_collar_and_fork(0xE002, 0.12, [0.0, 0.0], 0.5, PI * 1.4, 0.002);
    let shift = [0.06f32, -0.05, 0.03];
    let misalign = se3_from_euler_deg(2.0, -1.5, 3.0, shift);
    let src: Vec<[f32; 3]> = src_aligned
        .iter()
        .map(|&p| misalign.transform_point(p))
        .collect();

    // 1. Subnormal, tiny, zero, >= 1.0, and non-finite epsilons must be rejected cleanly.
    for bad_eps in [
        f32::from_bits(1),
        1e-7_f32,
        0.0f32,
        -1e-3_f32,
        1.0f32,
        1.5f32,
        f32::NAN,
        f32::INFINITY,
    ] {
        let bad_cfg = GicpConfig {
            epsilon: bad_eps,
            ..GicpConfig::default()
        };
        assert!(
            matches!(
                align_gicp(&src, &dst, &bad_cfg),
                Err(Error::InvalidParameter(_))
            ),
            "expected InvalidParameter for epsilon={bad_eps:e}"
        );
    }

    // 2. Single-iteration misaligned run must report `converged == false`.
    let one_iter_cfg = GicpConfig {
        max_iterations: 1,
        convergence_tol: 1e-6,
        ..GicpConfig::default()
    };
    let tf_one = align_gicp_with_init(&src, &dst, &Se3Transform::identity(), &one_iter_cfg)
        .expect("single-iteration GICP should return valid intermediate transform");
    assert!(
        !tf_one.converged,
        "1-iteration GICP on large misalignment must not claim converged = true"
    );

    // 3. Converged run: verify `converged == true` AND final `rmse_m` matches exact brute-force
    //    Euclidean correspondence RMSE at the returned pose (no stale nn_cache correspondences).
    let cfg = GicpConfig::default();
    let tf = align_gicp(&src, &dst, &cfg).expect("default GICP should converge");
    assert!(tf.converged, "expected converged = true");

    let max_d2 = (cfg.max_correspondence_dist_m as f64).powi(2);
    let mut sq_sum = 0.0f64;
    let mut matched = 0usize;
    for &p in &src {
        let q = tf.transform_point(p);
        let mut best_d2 = f64::INFINITY;
        for &d in &dst {
            let dx = (d[0] as f64) - (q[0] as f64);
            let dy = (d[1] as f64) - (q[1] as f64);
            let dz = (d[2] as f64) - (q[2] as f64);
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        if best_d2 <= max_d2 {
            sq_sum += best_d2;
            matched += 1;
        }
    }
    let exact_rmse = (sq_sum / (matched as f64)).sqrt() as f32;
    assert!(
        (tf.rmse_m - exact_rmse).abs() < 1e-5,
        "reported rmse_m={} differs from exact final-pose RMSE={}",
        tf.rmse_m,
        exact_rmse
    );
}

#[test]
fn gicp_outlier_skewed_cloud_uses_bvh_fallback_and_stays_accurate() {
    // Extreme global outlier forces `max_extent / 64` cell size > trunk size, collapsing all
    // trunk points (> 256) into one cell and exercising the Bvh3 normal & 1-NN fallback.
    let mut dst = generate_stem_with_collar_and_fork(0xF001, 0.12, [0.0, 0.0], 0.0, TAU, 0.002);
    let src_aligned =
        generate_stem_with_collar_and_fork(0xF002, 0.12, [0.0, 0.0], 0.6, PI * 1.4, 0.002);
    let shift = [0.07f32, -0.05, 0.03];
    let misalign = se3_from_euler_deg(2.5, -2.0, 3.5, shift);
    let mut src: Vec<[f32; 3]> = src_aligned
        .iter()
        .map(|&p| misalign.transform_point(p))
        .collect();
    dst.push([10_000.0, -5_000.0, 2_000.0]);
    src.push([-10_000.0, 5_000.0, 2_000.0]);

    let tf = align_gicp(&src, &dst, &GicpConfig::default())
        .expect("outlier-skewed GICP should converge via BVH fallback");
    assert_valid_so3(&tf.rotation);
    assert!(tf.converged);
    let rec = tf.transform_point(shift);
    let err_m = (rec[0] * rec[0] + rec[1] * rec[1] + rec[2] * rec[2]).sqrt();
    assert!(
        err_m < 0.002,
        "outlier-skewed GICP error {:.4} m (>= 2 mm), iters={}, rmse={}, trans={:?}, rec={:?}",
        err_m,
        tf.iterations,
        tf.rmse_m,
        tf.translation,
        rec
    );
}

#[test]
fn gicp_identical_clouds_converge_and_unimproved_nonconvergent_does_not_claim_converged() {
    // Already-aligned identical stem clouds must converge on step 1 with exact zero residual.
    let cloud = generate_stem_with_collar_and_fork(0xA11A, 0.12, [0.0, 0.0], 0.0, TAU, 0.002);
    let tf_same = align_gicp(&cloud, &cloud, &GicpConfig::default()).expect("identical GICP");
    assert!(tf_same.converged);
    assert!(tf_same.rmse_m < 1e-6);

    // Strictly bounded 1-iteration run on a visibly misaligned pair must not falsely report
    // `converged = true`.
    let misalign = se3_from_euler_deg(4.0, -3.0, 5.0, [0.08, -0.06, 0.04]);
    let src: Vec<[f32; 3]> = cloud.iter().map(|&p| misalign.transform_point(p)).collect();
    let cfg_one = GicpConfig {
        max_iterations: 1,
        convergence_tol: 1e-6,
        ..GicpConfig::default()
    };
    let tf_one = align_gicp_with_init(&src, &cloud, &Se3Transform::identity(), &cfg_one)
        .expect("1-iter GICP");
    assert!(
        !tf_one.converged,
        "1-iter misaligned run must not claim converged"
    );
}
