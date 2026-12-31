//! Integration tests for `canopy` (`PMC12670177` EV & porosity) and `dda`
//! (two-level Amanatides-Woo 3D bitmask DDA, SVF, spray penetration, variable-rate `L/ha`).

use sub_voxelcrown_core::canopy::{
    adaptive_voxel_size, compute_canopy_metrics, compute_canopy_metrics_with_config,
    slice_convex_hull_volume, CanopyConfig,
};
use sub_voxelcrown_core::dda::{
    compute_spray_map, compute_spray_penetration, compute_svf, raycast_dda, raycast_dda_packet4,
    NozzleConfig, RayHit, SprayMapConfig, TreeSprayInput,
};
use sub_voxelcrown_core::grid::SparseBrickGrid;
use sub_voxelcrown_core::synth::{generate_porous_crown, SplitMix64, SyntheticTreeConfig};

/// Compute R^2 and RMSE (m^3) between predicted and ground-truth volumes.
fn regression_stats(pred: &[f64], truth: &[f64]) -> (f64, f64) {
    assert_eq!(pred.len(), truth.len());
    let n = pred.len() as f64;
    let mean_y = truth.iter().sum::<f64>() / n;
    let mut ss_res = 0.0f64;
    let mut ss_tot = 0.0f64;
    for (&yp, &yt) in pred.iter().zip(truth.iter()) {
        let e = yp - yt;
        ss_res += e * e;
        let d = yt - mean_y;
        ss_tot += d * d;
    }
    let r2 = if ss_tot > 0.0 {
        1.0 - ss_res / ss_tot
    } else {
        1.0
    };
    let rmse = (ss_res / n).sqrt();
    (r2, rmse)
}

/// Generate a continuous analytical porous tree crown: coherent disjoint solid foliage
/// lobes distributed inside a `~1.5–1.9 m` crown envelope with 40%–70% internal air voids.
///
/// Ground-truth solid volume is exact analytically (`sum_k (4/3) pi r_k^3`), with
/// stratified points sampled throughout each solid lobe so `PMC12670177` effective
/// volume & porosity can be validated against exact analytical ground truth.
fn generate_analytical_porous_crown(
    seed: u64,
    outer_radius_m: f32,
    target_porosity: f32,
) -> (Vec<[f32; 3]>, f64, f64) {
    let mut rng = SplitMix64::new(seed);
    let outer_vol = (4.0 / 3.0) * core::f64::consts::PI * f64::from(outer_radius_m).powi(3);
    let target_solid_vol = outer_vol * (1.0 - f64::from(target_porosity));

    // Place disjoint solid foliage lobes (radius 0.16..=0.22 m) inside the crown sphere
    // until total exact analytical lobe volume matches target_solid_vol.
    let mut spheres: Vec<([f32; 3], f32)> = Vec::new();
    let mut solid_vol = 0.0f64;

    for _ in 0..80_000 {
        if solid_vol >= target_solid_vol {
            break;
        }
        let r = 0.16 + rng.next_f32() * 0.06;
        let s_vol = (4.0 / 3.0) * core::f64::consts::PI * f64::from(r).powi(3);
        if solid_vol + s_vol > target_solid_vol * 1.04 && !spheres.is_empty() {
            continue;
        }
        let max_center_r = (outer_radius_m - r).max(0.01);
        // Bias toward outer-mid crown so the crown retains its realistic outer hull with internal voids.
        let u = (0.35 + 0.65 * rng.next_f32().sqrt()) * max_center_r;
        let cos_t = rng.next_signed_f32();
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let phi = rng.next_f32() * core::f32::consts::TAU;
        let c = [
            u * sin_t * phi.cos(),
            u * sin_t * phi.sin(),
            2.0 + u * cos_t,
        ];

        let mut overlaps = false;
        for &(oc, or) in &spheres {
            let dx = c[0] - oc[0];
            let dy = c[1] - oc[1];
            let dz = c[2] - oc[2];
            let min_dist = r + or + 0.015;
            if dx * dx + dy * dy + dz * dz < min_dist * min_dist {
                overlaps = true;
                break;
            }
        }
        if !overlaps {
            spheres.push((c, r));
            solid_vol += s_vol;
        }
    }

    // Dense stratified TLS-grade sampling inside each solid lobe (spacing 0.012 m with ±2.4 mm
    // range jitter) so `adaptive_voxel_size(&points)` clamps cleanly to `MIN_ADAPTIVE_VOXEL_M`
    // (`0.02 m`) and is passed directly to `SparseBrickGrid::from_points` (matching CLI & README
    // with zero `2x` scaling workaround).
    let step = 0.012_f32;
    let mut points = Vec::new();
    for &(c, r) in &spheres {
        let n = (r / step).ceil() as i32;
        let r2 = r * r;
        for iz in -n..=n {
            let dz = iz as f32 * step;
            for iy in -n..=n {
                let dy = iy as f32 * step;
                for ix in -n..=n {
                    let dx = ix as f32 * step;
                    let px = dx + rng.next_signed_f32() * (0.20 * step);
                    let py = dy + rng.next_signed_f32() * (0.20 * step);
                    let pz = dz + rng.next_signed_f32() * (0.20 * step);
                    if px * px + py * py + pz * pz <= r2 {
                        points.push([c[0] + px, c[1] + py, c[2] + pz]);
                    }
                }
            }
        }
    }

    (points, solid_vol, outer_vol)
}

#[test]
fn pmc12670177_effective_volume_accuracy_and_overestimation_reduction() {
    // Multi-size, multi-porosity synthetic porous tree crowns (40%..=70% internal air voids)
    // with exact analytical solid foliage volume, passing `adaptive_voxel_size(&points)`
    // directly to `SparseBrickGrid::from_points` (matching CLI & README usage).
    let cases: &[(u64, f32, f32)] = &[
        (101, 0.72, 0.45),
        (102, 0.75, 0.50),
        (103, 0.78, 0.55),
        (104, 0.80, 0.60),
        (105, 0.82, 0.48),
        (106, 0.85, 0.65),
        (107, 0.88, 0.58),
        (108, 0.90, 0.70),
        (109, 0.92, 0.52),
        (110, 0.95, 0.64),
    ];

    let mut ev_preds = Vec::with_capacity(cases.len());
    let mut hull_preds = Vec::with_capacity(cases.len());
    let mut truths = Vec::with_capacity(cases.len());

    for &(seed, radius_m, porosity) in cases {
        let (points, true_solid_m3, _outer_vol) =
            generate_analytical_porous_crown(seed, radius_m, porosity);
        let voxel_size = adaptive_voxel_size(&points);
        assert!(
            (0.02..=0.15).contains(&voxel_size),
            "adaptive voxel size out of clamp range: {voxel_size}"
        );
        let grid = SparseBrickGrid::from_points(&points, voxel_size).unwrap();
        let metrics = compute_canopy_metrics(&grid, &points);
        let ch_vol = slice_convex_hull_volume(&points, 5.0 * voxel_size);

        assert!(metrics.occupied_voxels > 0);
        assert!(metrics.porosity_ratio > 0.25 && metrics.porosity_ratio < 0.95);
        assert!(metrics.leaf_wall_area_m2 > 0.0);
        assert!(metrics.canopy_height_m > 0.5);
        assert!(metrics.crown_diameter_m > 0.5);

        ev_preds.push(f64::from(metrics.voxel_volume_m3));
        hull_preds.push(f64::from(ch_vol));
        truths.push(true_solid_m3);
    }

    let (r2, rmse) = regression_stats(&ev_preds, &truths);
    let mean_hull_overest: f64 = hull_preds
        .iter()
        .zip(truths.iter())
        .map(|(&h, &t)| (h - t).abs())
        .sum::<f64>()
        / (truths.len() as f64);
    let mean_ev_err: f64 = ev_preds
        .iter()
        .zip(truths.iter())
        .map(|(&e, &t)| (e - t).abs())
        .sum::<f64>()
        / (truths.len() as f64);
    let reduction = 1.0 - (mean_ev_err / mean_hull_overest);

    assert!(
        r2 >= 0.96,
        "PMC12670177 R^2 gate failed: got {r2:.4}, want >= 0.96 (RMSE={rmse:.4} m^3)"
    );
    assert!(
        rmse <= 0.03,
        "PMC12670177 RMSE gate failed: got {rmse:.4} m^3, want <= 0.03 m^3 (R^2={r2:.4})"
    );
    assert!(
        reduction >= 0.50,
        "over-estimation reduction vs convex hull failed: got {:.1}%, want >= 50%",
        reduction * 100.0
    );
}

#[test]
fn synth_porous_crown_reduces_hull_overestimation_and_matches_boundary_parity() {
    let cfg = SyntheticTreeConfig {
        seed: 0x1234_5678,
        point_count: 25_000,
        crown_center_m: [0.0, 0.0, 2.0],
        crown_radii_m: [0.75, 0.75, 0.85],
        target_porosity: 0.55,
        trunk_diameter_m: 0.0,
        trunk_height_m: 0.0,
        range_noise_m: 0.002,
    };
    let crown = generate_porous_crown(&cfg);
    let grid = SparseBrickGrid::from_points(&crown.points, 0.05).unwrap();
    let metrics = compute_canopy_metrics(&grid, &crown.points);
    let ch_vol = slice_convex_hull_volume(&crown.points, 0.25);

    // Effective volume must drastically reduce convex-hull over-estimation.
    assert!(
        metrics.voxel_volume_m3 < ch_vol * 0.65,
        "EV ({:.3}) should be well below convex hull ({:.3})",
        metrics.voxel_volume_m3,
        ch_vol
    );
    assert!(
        metrics.porosity_ratio >= 0.30 && metrics.porosity_ratio <= 0.85,
        "unexpected porosity ratio: {:.3}",
        metrics.porosity_ratio
    );

    // Verify SWAR 6-neighbor interior/boundary classification matches brute-force grid query.
    let mut brute_interior = 0u32;
    let mut brute_boundary = 0u32;
    for [vx, vy, vz] in grid.iter_occupied_voxels() {
        if grid.occupied_neighbor_count_6(vx, vy, vz) == 6 {
            brute_interior += 1;
        } else {
            brute_boundary += 1;
        }
    }
    let expected_vol = ((f64::from(brute_interior) + 0.5 * f64::from(brute_boundary))
        * f64::from(0.05f32).powi(3)) as f32;
    assert!(
        (metrics.voxel_volume_m3 - expected_vol).abs() < 1e-6,
        "SWAR boundary weighting mismatch: got {}, expected {}",
        metrics.voxel_volume_m3,
        expected_vol
    );
}

#[test]
fn spatial_orientation_asymmetric_landmarks_six_cardinal_dda_and_translation_invariance() {
    // >= 3 asymmetric landmarks at distinct (x, y, z) coordinates plus a cross-brick voxel.
    let voxels = [[1, 0, 0], [0, 2, 0], [0, 0, 3], [10, 1, 9]];
    let v = 0.25_f32;
    let origin = [1.0, -2.0, 0.5];
    let grid = SparseBrickGrid::from_voxels(&voxels, origin, v).unwrap();

    // Test all 6 cardinal directions (±X, ±Y, ±Z) against every asymmetric voxel!
    let cardinal_dirs: &[([f32; 3], [i8; 3], usize, f32)] = &[
        ([1.0, 0.0, 0.0], [-1, 0, 0], 0, 0.0), // shooting +X hits -X face
        ([-1.0, 0.0, 0.0], [1, 0, 0], 0, 1.0), // shooting -X hits +X face
        ([0.0, 1.0, 0.0], [0, -1, 0], 1, 0.0), // shooting +Y hits -Y face
        ([0.0, -1.0, 0.0], [0, 1, 0], 1, 1.0), // shooting -Y hits +Y face
        ([0.0, 0.0, 1.0], [0, 0, -1], 2, 0.0), // shooting +Z hits -Z face
        ([0.0, 0.0, -1.0], [0, 0, 1], 2, 1.0), // shooting -Z hits +Z face
    ];

    for &target in &voxels {
        let center = grid.voxel_to_world_center(target[0], target[1], target[2]);
        let vmin = grid.voxel_to_world_min(target[0], target[1], target[2]);

        for &(dir, expected_normal, axis, face_offset) in cardinal_dirs {
            let standoff = 5.0 * v;
            let mut ray_origin = center;
            ray_origin[axis] = if dir[axis] > 0.0 {
                vmin[axis] - standoff
            } else {
                vmin[axis] + v + standoff
            };

            let hit = raycast_dda(&grid, ray_origin, dir, 20.0)
                .unwrap_or_else(|| panic!("missed voxel {:?} along dir {:?}", target, dir));

            assert_eq!(hit.voxel, target, "wrong voxel for dir {:?}", dir);
            assert_eq!(
                hit.normal, expected_normal,
                "wrong normal for dir {:?}",
                dir
            );
            assert!(
                (hit.distance_m - standoff).abs() < 1e-4,
                "wrong distance for voxel {:?} dir {:?}: got {}, expected {}",
                target,
                dir,
                hit.distance_m,
                standoff
            );
            let expected_face_coord = vmin[axis] + face_offset * v;
            assert!(
                (hit.position_m[axis] - expected_face_coord).abs() < 1e-4,
                "wrong hit face coordinate"
            );
        }
    }

    // Volume and metrics invariance under arbitrary 3D translation.
    let mut base_pts = Vec::new();
    for &[vx, vy, vz] in &voxels {
        base_pts.push(grid.voxel_to_world_center(vx, vy, vz));
    }
    // Add a small cluster so slice hull is non-degenerate too.
    let crown = generate_porous_crown(&SyntheticTreeConfig {
        seed: 777,
        point_count: 4_000,
        crown_center_m: [0.0, 0.0, 2.0],
        crown_radii_m: [0.6, 0.6, 0.7],
        target_porosity: 0.5,
        ..SyntheticTreeConfig::default()
    });
    base_pts.extend_from_slice(&crown.points);

    let shift = [17.35_f32, -42.8_f32, 9.125_f32];
    let shifted_pts: Vec<[f32; 3]> = base_pts
        .iter()
        .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
        .collect();

    let g1 = SparseBrickGrid::from_points(&base_pts, 0.05).unwrap();
    let g2 = SparseBrickGrid::from_points(&shifted_pts, 0.05).unwrap();
    let m1 = compute_canopy_metrics(&g1, &base_pts);
    let m2 = compute_canopy_metrics(&g2, &shifted_pts);

    assert_eq!(m1.occupied_voxels, m2.occupied_voxels);
    assert!((m1.voxel_volume_m3 - m2.voxel_volume_m3).abs() < 1e-5);
    assert!((m1.hull_volume_m3 - m2.hull_volume_m3).abs() < 1e-3);
    assert!((m1.porosity_ratio - m2.porosity_ratio).abs() < 1e-3);
    assert!((m1.leaf_wall_area_m2 - m2.leaf_wall_area_m2).abs() < 1e-5);
    assert!((m1.canopy_height_m - m2.canopy_height_m).abs() < 1e-5);
    assert!((m1.crown_diameter_m - m2.crown_diameter_m).abs() < 1e-5);

    // Custom row azimuth config check (90 deg rotation along Y-axis).
    let cfg_y = CanopyConfig {
        row_azimuth_rad: core::f32::consts::FRAC_PI_2,
        ..CanopyConfig::default()
    };
    let my = compute_canopy_metrics_with_config(&g1, &base_pts, &cfg_y);
    assert!(my.leaf_wall_area_m2 > 0.0);
}

#[test]
fn svf_empty_enclosed_and_half_wall() {
    // 1. Empty space -> SVF == 1.0
    let empty_grid = SparseBrickGrid::empty([0.0, 0.0, 0.0], 0.1).unwrap();
    let svf_empty = compute_svf(&empty_grid, [0.0, 0.0, 0.0], 256);
    assert!(
        (svf_empty - 1.0).abs() < 1e-6,
        "empty SVF must be 1.0, got {svf_empty}"
    );

    // 2. Enclosed hollow brick box -> SVF == 0.0
    let mut box_voxels = Vec::new();
    for z in 0..16 {
        for y in 0..16 {
            for x in 0..16 {
                if x == 0 || x == 15 || y == 0 || y == 15 || z == 0 || z == 15 {
                    box_voxels.push([x, y, z]);
                }
            }
        }
    }
    let box_grid = SparseBrickGrid::from_voxels(&box_voxels, [0.0, 0.0, 0.0], 0.1).unwrap();
    let svf_box = compute_svf(&box_grid, [0.8, 0.8, 0.8], 256);
    assert!(
        (svf_box - 0.0).abs() < 1e-6,
        "enclosed box SVF must be 0.0, got {svf_box}"
    );

    // 3. Large vertical half-wall immediately to +X of origin -> SVF in 0.48..=0.52.
    // Wall at x = 0 (spans [0.0, 1.0]), y in [-64, 64), z in [0, 64), voxel size = 1.0 m.
    // Origin at [-0.01, 0.0, 0.5] sees completely open -X sky and fully blocked +X sky.
    let mut wall_voxels = Vec::new();
    for z in 0..64 {
        for y in -64..64 {
            wall_voxels.push([0, y, z]);
        }
    }
    let wall_grid = SparseBrickGrid::from_voxels(&wall_voxels, [0.0, 0.0, 0.0], 1.0).unwrap();
    let svf_wall = compute_svf(&wall_grid, [-0.01, 0.0, 0.5], 256);
    assert!(
        (0.48..=0.52).contains(&svf_wall),
        "half-wall SVF must be in 0.48..=0.52, got {svf_wall:.4}"
    );
}

#[test]
fn spray_penetration_and_variable_rate_map_with_gap_shutoff() {
    // 1. Empty grid -> full exit transmission, zero hits.
    let empty_grid = SparseBrickGrid::empty([0.0, 0.0, 0.0], 0.1).unwrap();
    let pen_empty = compute_spray_penetration(&empty_grid, &NozzleConfig::default());
    assert_eq!(pen_empty.hit_fraction, 0.0);
    assert!((pen_empty.exit_transmission - 1.0).abs() < 1e-6);
    assert_eq!(pen_empty.interception_ratio, 0.0);

    // 2. Solid vertical slab of thickness 0.4 m (4 voxels of 0.1 m) at y in [0.0, 0.4].
    let mut slab_voxels = Vec::new();
    for z in 0..24 {
        for y in 0..4 {
            for x in -8..8 {
                slab_voxels.push([x, y, z]);
            }
        }
    }
    let slab_grid = SparseBrickGrid::from_voxels(&slab_voxels, [0.0, 0.0, 0.0], 0.1).unwrap();
    let nozzle = NozzleConfig {
        origin_m: [0.0, -1.0, 1.2],
        aim_dir: [0.0, 1.0, 0.0],
        fan_half_angle_rad: 0.0, // straight horizontal rays
        n_rays: 16,
        max_dist_m: 4.0,
        extinction_coeff: 2.0,
    };
    let pen = compute_spray_penetration(&slab_grid, &nozzle);
    assert!((pen.hit_fraction - 1.0).abs() < 1e-6);
    assert!((pen.mean_first_hit_m - 1.0).abs() < 1e-4);
    assert!((pen.mean_optical_depth_m - 0.4).abs() < 1e-4);
    let expected_tx = (-2.0_f32 * 0.4_f32).exp();
    assert!((pen.exit_transmission - expected_tx).abs() < 1e-4);
    assert!((pen.interception_ratio - (1.0 - expected_tx)).abs() < 1e-4);

    // 3. Variable-rate L/ha spray map including automatic 0.0 L/ha gap shutoff & clamping.
    let spray_cfg = SprayMapConfig {
        base_l_ha: 500.0,
        ref_volume_m3: 1.0,
        alpha_void: 0.4,
        min_l_ha: 120.0,
        max_l_ha: 900.0,
        gap_threshold_m3: 0.03,
    };
    let trees = [
        // Empty gap -> automatic 0.0 L/ha shutoff
        TreeSprayInput {
            tree_id: 1,
            x_m: 0.0,
            y_m: 0.0,
            effective_volume_m3: 0.0,
            porosity_ratio: 1.0,
        },
        // At threshold -> shutoff
        TreeSprayInput {
            tree_id: 2,
            x_m: 2.0,
            y_m: 0.0,
            effective_volume_m3: 0.03,
            porosity_ratio: 0.8,
        },
        // Young replant -> clamped to min_l_ha
        TreeSprayInput {
            tree_id: 3,
            x_m: 4.0,
            y_m: 0.0,
            effective_volume_m3: 0.15,
            porosity_ratio: 0.6,
        },
        // Nominal porous canopy -> 500 * 1.0 * (1 - 0.4 * 0.5) = 400.0 L/ha
        TreeSprayInput {
            tree_id: 4,
            x_m: 6.0,
            y_m: 0.0,
            effective_volume_m3: 1.0,
            porosity_ratio: 0.5,
        },
        // Very dense oversized tree -> clamped to max_l_ha
        TreeSprayInput {
            tree_id: 5,
            x_m: 8.0,
            y_m: 0.0,
            effective_volume_m3: 3.0,
            porosity_ratio: 0.1,
        },
    ];
    let cells = compute_spray_map(&trees, &spray_cfg);
    assert_eq!(cells.len(), 5);
    assert_eq!(cells[0].dose_l_ha, 0.0);
    assert!(cells[0].shutoff);
    assert_eq!(cells[1].dose_l_ha, 0.0);
    assert!(cells[1].shutoff);
    assert!((cells[2].dose_l_ha - 120.0).abs() < 1e-4);
    assert!(!cells[2].shutoff);
    assert!((cells[3].dose_l_ha - 400.0).abs() < 1e-4);
    assert!(!cells[3].shutoff);
    assert!((cells[4].dose_l_ha - 900.0).abs() < 1e-4);
    assert!(!cells[4].shutoff);
}

#[test]
fn adaptive_voxel_size_accuracy_and_clamping() {
    // Empty and single point fall back to 0.05 m.
    assert!((adaptive_voxel_size(&[]) - 0.05).abs() < 1e-6);
    assert!((adaptive_voxel_size(&[[1.0, 2.0, 3.0]]) - 0.05).abs() < 1e-6);

    // Regular 3D lattice with spacing 0.06 m -> d_nn == 0.06 m.
    let mut lat = Vec::new();
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                lat.push([x as f32 * 0.06, y as f32 * 0.06, z as f32 * 0.06]);
            }
        }
    }
    let d_lat = adaptive_voxel_size(&lat);
    assert!(
        (d_lat - 0.06).abs() < 1e-3,
        "expected 0.06 m on 6 cm lattice, got {d_lat:.4}"
    );

    // Very dense cloud (0.004 m spacing) -> clamped to 0.02 m.
    let dense: Vec<[f32; 3]> = (0..64).map(|i| [i as f32 * 0.004, 0.0, 0.0]).collect();
    assert!((adaptive_voxel_size(&dense) - 0.02).abs() < 1e-6);

    // Very sparse cloud (0.50 m spacing) -> clamped to 0.15 m.
    let sparse: Vec<[f32; 3]> = (0..32).map(|i| [i as f32 * 0.50, 0.0, 0.0]).collect();
    assert!((adaptive_voxel_size(&sparse) - 0.15).abs() < 1e-6);

    // Wide two-cluster cloud forcing hash-table fallback (> 65,536 dense cells).
    let mut wide = Vec::new();
    for offset in [0.0_f32, 30.0_f32] {
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    wide.push([
                        offset + x as f32 * 0.05,
                        offset + y as f32 * 0.05,
                        offset + z as f32 * 0.05,
                    ]);
                }
            }
        }
    }
    let d_wide = adaptive_voxel_size(&wide);
    assert!(
        (d_wide - 0.05).abs() < 1e-3,
        "hash fallback adaptive_voxel_size expected 0.05 m, got {d_wide:.4}"
    );
}

#[test]
fn dda_hash_fallback_origin_inside_and_lwa_exact_parity() {
    // Wide sparse grid whose brick bbox exceeds the 32,768 dense LUT cap (40x40x40 = 64,000 bricks),
    // exercising the hash fallback path in raycast_dda, compute_svf, and compute_canopy_metrics.
    let mut voxels = Vec::new();
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                voxels.push([x, y, z]);
            }
        }
    }
    // Distant anchor voxel at brick (39, 39, 39) -> voxel (312, 312, 312).
    voxels.push([312, 312, 312]);
    let v = 0.25_f32;
    let wide_grid = SparseBrickGrid::from_voxels(&voxels, [0.0, 0.0, 0.0], v).unwrap();

    // Shooting +X into the near 4x4x4 block.
    let hit = raycast_dda(&wide_grid, [-1.0, 0.3, 0.3], [1.0, 0.0, 0.0], 5.0)
        .expect("hash-fallback DDA must hit near block");
    assert_eq!(hit.voxel, [0, 1, 1]);
    assert_eq!(hit.normal, [-1, 0, 0]);
    assert!((hit.distance_m - 1.0).abs() < 1e-4);

    // Shooting directly at the distant anchor voxel with non-unit direction.
    let target_center = wide_grid.voxel_to_world_center(312, 312, 312);
    let hit_far = raycast_dda(
        &wide_grid,
        [target_center[0] - 2.0, target_center[1], target_center[2]],
        [3.5, 0.0, 0.0],
        10.0,
    )
    .expect("hash-fallback DDA must hit distant voxel");
    assert_eq!(hit_far.voxel, [312, 312, 312]);
    assert_eq!(hit_far.normal, [-1, 0, 0]);

    // Ray originating inside an occupied voxel -> zero distance and zero normal.
    let inside = wide_grid.voxel_to_world_center(2, 2, 2);
    let hit_in = raycast_dda(&wide_grid, inside, [0.6, 0.8, 0.0], 5.0)
        .expect("ray starting inside occupied voxel must hit");
    assert_eq!(hit_in.voxel, [2, 2, 2]);
    assert_eq!(hit_in.normal, [0, 0, 0]);
    assert!(hit_in.distance_m.abs() < 1e-6);

    // SVF on hash-fallback grid directly above the open block must be ~1.0.
    let svf_open = compute_svf(&wide_grid, [0.5, 0.5, 2.0], 128);
    assert!(
        svf_open > 0.99,
        "hash-fallback SVF above grid should be ~1.0, got {svf_open}"
    );

    // Exact LWA parity vs brute-force unique (vx, vz) projection on both wide (> 256 cols)
    // and compact (<= 256 cols) grids.
    let mut xz_set = std::collections::BTreeSet::new();
    for &[vx, _vy, vz] in &voxels {
        xz_set.insert((vx, vz));
    }
    let expected_lwa = (xz_set.len() as f32) * v * v;
    let wide_metrics = compute_canopy_metrics(&wide_grid, &[]);
    assert!(
        (wide_metrics.leaf_wall_area_m2 - expected_lwa).abs() < 1e-5,
        "wide LWA mismatch: got {}, expected {}",
        wide_metrics.leaf_wall_area_m2,
        expected_lwa
    );
}

fn assert_ray_hit_bit_exact(a: Option<RayHit>, b: Option<RayHit>, ctx: &str) {
    match (a, b) {
        (None, None) => {}
        (Some(ha), Some(hb)) => {
            assert_eq!(
                ha.distance_m.to_bits(),
                hb.distance_m.to_bits(),
                "{ctx}: distance_m bit mismatch ({} vs {})",
                ha.distance_m,
                hb.distance_m
            );
            assert_eq!(
                [
                    ha.position_m[0].to_bits(),
                    ha.position_m[1].to_bits(),
                    ha.position_m[2].to_bits()
                ],
                [
                    hb.position_m[0].to_bits(),
                    hb.position_m[1].to_bits(),
                    hb.position_m[2].to_bits()
                ],
                "{ctx}: position_m bit mismatch ({:?} vs {:?})",
                ha.position_m,
                hb.position_m
            );
            assert_eq!(ha.voxel, hb.voxel, "{ctx}: voxel mismatch");
            assert_eq!(ha.normal, hb.normal, "{ctx}: normal mismatch");
        }
        (x, y) => panic!("{ctx}: hit presence mismatch ({x:?} vs {y:?})"),
    }
}

#[test]
fn raycast_dda_packet4_bit_exact_parity_dense_cardinal_and_hash() {
    // 1. Porous crown dense-LUT parity across 256 Fibonacci hemisphere rays (hits + misses + partial packets).
    let crown = generate_porous_crown(&SyntheticTreeConfig {
        seed: 0x4444_4100_0000_0200,
        point_count: 12_000,
        crown_center_m: [0.0, 0.0, 2.2],
        crown_radii_m: [1.1, 1.1, 1.2],
        target_porosity: 0.55,
        trunk_diameter_m: 0.0,
        trunk_height_m: 0.0,
        range_noise_m: 0.002,
    });
    let grid = SparseBrickGrid::from_points(&crown.points, 0.05).unwrap();
    let golden = core::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    let origin = [0.0f32, 0.0, 0.6];

    let mut packet_hits = 0usize;
    let mut scalar_hits = 0usize;
    for pkt in 0..64 {
        let mut origins = [origin; 4];
        let mut dirs = [[0.0f32; 3]; 4];
        for j in 0..4 {
            let k = pkt * 4 + j;
            let z = (k as f32 + 0.5) / 256.0;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let theta = golden * (k as f32);
            dirs[j] = [r * theta.cos(), r * theta.sin(), z];
            // Vary one origin slightly on odd packets to exercise multi-origin packets.
            if (pkt & 1) == 1 {
                origins[j][0] += (j as f32 - 1.5) * 0.15;
            }
        }
        let p4 = raycast_dda_packet4(&grid, origins, dirs, 12.0);
        for j in 0..4 {
            let s1 = raycast_dda(&grid, origins[j], dirs[j], 12.0);
            assert_ray_hit_bit_exact(p4[j], s1, "dense crown packet4");
            packet_hits += usize::from(p4[j].is_some());
            scalar_hits += usize::from(s1.is_some());
        }
    }
    assert_eq!(packet_hits, scalar_hits);
    assert!(packet_hits > 40 && packet_hits < 240);

    // 2. Mixed edge-case packet: non-unit hit, AABB miss, zero-dir invalid, NaN origin.
    let mixed_origins = [origin, [100.0, 100.0, 100.0], origin, [f32::NAN, 0.0, 0.0]];
    let mixed_dirs = [
        [0.0, 0.0, 3.5],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mixed_p4 = raycast_dda_packet4(&grid, mixed_origins, mixed_dirs, 12.0);
    for j in 0..4 {
        let s1 = raycast_dda(&grid, mixed_origins[j], mixed_dirs[j], 12.0);
        assert_ray_hit_bit_exact(mixed_p4[j], s1, "mixed edge packet4");
    }

    // 3. All 6 cardinal directions (±X, ±Y, ±Z) against asymmetric landmarks.
    let voxels = [[1, 0, 0], [0, 2, 0], [0, 0, 3], [10, 1, 9]];
    let v = 0.25_f32;
    let lgrid = SparseBrickGrid::from_voxels(&voxels, [1.0, -2.0, 0.5], v).unwrap();
    let cardinals: &[([f32; 3], usize)] = &[
        ([1.0, 0.0, 0.0], 0),
        ([-1.0, 0.0, 0.0], 0),
        ([0.0, 1.0, 0.0], 1),
        ([0.0, -1.0, 0.0], 1),
        ([0.0, 0.0, 1.0], 2),
        ([0.0, 0.0, -1.0], 2),
    ];
    for &(dir, axis) in cardinals {
        let mut origins = [[0.0f32; 3]; 4];
        let dirs = [dir; 4];
        for (j, &target) in voxels.iter().enumerate() {
            let center = lgrid.voxel_to_world_center(target[0], target[1], target[2]);
            let vmin = lgrid.voxel_to_world_min(target[0], target[1], target[2]);
            let mut ro = center;
            ro[axis] = if dir[axis] > 0.0 {
                vmin[axis] - 5.0 * v
            } else {
                vmin[axis] + v + 5.0 * v
            };
            origins[j] = ro;
        }
        let p4 = raycast_dda_packet4(&lgrid, origins, dirs, 20.0);
        for j in 0..4 {
            let s1 = raycast_dda(&lgrid, origins[j], dirs[j], 20.0);
            assert!(s1.is_some(), "expected cardinal hit for landmark {j}");
            assert_ray_hit_bit_exact(p4[j], s1, "6-cardinal packet4");
        }
    }

    // 4. Wide sparse hash-fallback grid (> 32,768 dense LUT cap).
    let mut wide_vox = Vec::new();
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                wide_vox.push([x, y, z]);
            }
        }
    }
    wide_vox.push([312, 312, 312]);
    let wide_grid = SparseBrickGrid::from_voxels(&wide_vox, [0.0, 0.0, 0.0], 0.25).unwrap();
    let far_c = wide_grid.voxel_to_world_center(312, 312, 312);
    let inside_c = wide_grid.voxel_to_world_center(2, 2, 2);
    let w_origins = [
        [-1.0, 0.3, 0.3],
        [far_c[0] - 2.0, far_c[1], far_c[2]],
        inside_c,
        [-5.0, -5.0, -5.0],
    ];
    let w_dirs = [
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.6, 0.8, 0.0],
        [-1.0, 0.0, 0.0],
    ];
    let w_p4 = raycast_dda_packet4(&wide_grid, w_origins, w_dirs, 10.0);
    for j in 0..4 {
        let s1 = raycast_dda(&wide_grid, w_origins[j], w_dirs[j], 10.0);
        assert_ray_hit_bit_exact(w_p4[j], s1, "hash-fallback packet4");
    }
}

#[test]
fn swar_six_neighbor_cross_brick_and_hash_exact_parity() {
    // Solid 10x10x10 block spanning 2x2x2 bricks (crosses x=7/8, y=7/8, z=7/8 brick faces).
    let mut dense_vox = Vec::with_capacity(1_000);
    for z in 0..10 {
        for y in 0..10 {
            for x in 0..10 {
                dense_vox.push([x, y, z]);
            }
        }
    }
    let dense_grid = SparseBrickGrid::from_voxels(&dense_vox, [0.0, 0.0, 0.0], 0.1).unwrap();
    let m_dense = compute_canopy_metrics(&dense_grid, &[]);
    // Interior is 8x8x8 = 512; boundary is 1000 - 512 = 488.
    let expected_dense = ((512.0 + 0.5 * 488.0) * 0.1_f64.powi(3)) as f32;
    assert!(
        (m_dense.voxel_volume_m3 - expected_dense).abs() < 1e-6,
        "cross-brick SWAR dense mismatch: got {}, expected {}",
        m_dense.voxel_volume_m3,
        expected_dense
    );

    // Same 10x10x10 cross-brick block plus distant voxel forcing hash-fallback path.
    dense_vox.push([312, 312, 312]);
    let hash_grid = SparseBrickGrid::from_voxels(&dense_vox, [0.0, 0.0, 0.0], 0.1).unwrap();
    let mut brute_interior = 0u32;
    let mut brute_boundary = 0u32;
    for [vx, vy, vz] in hash_grid.iter_occupied_voxels() {
        if hash_grid.occupied_neighbor_count_6(vx, vy, vz) == 6 {
            brute_interior += 1;
        } else {
            brute_boundary += 1;
        }
    }
    assert_eq!(brute_interior, 512);
    assert_eq!(brute_boundary, 489);
    let m_hash = compute_canopy_metrics(&hash_grid, &[]);
    let expected_hash =
        ((f64::from(brute_interior) + 0.5 * f64::from(brute_boundary)) * 0.1_f64.powi(3)) as f32;
    assert!(
        (m_hash.voxel_volume_m3 - expected_hash).abs() < 1e-6,
        "cross-brick SWAR hash mismatch: got {}, expected {}",
        m_hash.voxel_volume_m3,
        expected_hash
    );
}

#[test]
fn adaptive_voxel_size_large_cloud_duplicates_and_non_finite() {
    // 25k-point large cloud triggers 1,024-query stratified SIMD SoA path.
    let crown = generate_porous_crown(&SyntheticTreeConfig {
        seed: 0xABCD_1234,
        point_count: 25_000,
        crown_center_m: [0.0, 0.0, 2.0],
        crown_radii_m: [0.75, 0.75, 0.85],
        target_porosity: 0.55,
        trunk_diameter_m: 0.0,
        trunk_height_m: 0.0,
        range_noise_m: 0.002,
    });
    let d_large = adaptive_voxel_size(&crown.points);
    assert!(
        (0.02..=0.06).contains(&d_large),
        "unexpected large-cloud d_nn: {d_large:.5}"
    );

    // Exact duplicates + non-finite entries in a 3D cube should still return exact 0.06 m spacing.
    let mut with_dups = Vec::new();
    for z in 0..3 {
        for y in 0..3 {
            for x in 0..3 {
                let p = [x as f32 * 0.06, y as f32 * 0.06, z as f32 * 0.06];
                with_dups.push(p);
                with_dups.push(p); // exact duplicate
            }
        }
    }
    with_dups.push([f32::NAN, 1.0, 2.0]);
    with_dups.push([f32::INFINITY, 0.0, 0.0]);
    let d_dup = adaptive_voxel_size(&with_dups);
    assert!(
        (d_dup - 0.06).abs() < 1e-3,
        "expected 0.06 m ignoring exact duplicates and non-finite, got {d_dup:.5}"
    );

    // Pure duplicates -> MIN_ADAPTIVE_VOXEL_M (0.02 m).
    with_dups.clear();
    for _ in 0..16 {
        with_dups.push([1.0, 2.0, 3.0]);
    }
    assert!((adaptive_voxel_size(&with_dups) - 0.02).abs() < 1e-6);
}

#[test]
fn adaptive_voxel_size_512_sample_matches_exact_dnn_within_one_percent() {
    // 4,096-point porous crown (> 1,024 threshold so 512 stratified queries execute)
    // checked against exact brute-force all-points mean nearest-neighbor distance.
    let crown = generate_porous_crown(&SyntheticTreeConfig {
        seed: 0x0512_D00D,
        point_count: 4_096,
        crown_center_m: [0.0, 0.0, 2.0],
        crown_radii_m: [0.70, 0.70, 0.80],
        target_porosity: 0.55,
        trunk_diameter_m: 0.0,
        trunk_height_m: 0.0,
        range_noise_m: 0.002,
    });
    let pts = &crown.points;
    let est = adaptive_voxel_size(pts);

    // Exact all-points mean nearest-neighbor distance (brute force on 4,096 pts).
    let mut sum = 0.0f64;
    for (i, &p) in pts.iter().enumerate() {
        let mut best_d2 = f32::INFINITY;
        for (j, &q) in pts.iter().enumerate() {
            if i == j {
                continue;
            }
            let dx = p[0] - q[0];
            let dy = p[1] - q[1];
            let dz = p[2] - q[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > 1e-12 && d2 < best_d2 {
                best_d2 = d2;
            }
        }
        sum += f64::from(best_d2.sqrt());
    }
    let exact = ((sum / (pts.len() as f64)) as f32).clamp(0.02, 0.15);
    let rel_err = (est - exact).abs() / exact;
    assert!(
        rel_err < 0.025,
        "512-query adaptive_voxel_size drifted from exact d_nn: est={est:.5}, exact={exact:.5} (rel={:.2}%)",
        rel_err * 100.0
    );
}

#[test]
fn macro_brick_odd_dims_dda_packet4_svf_and_spray_bit_exact_vs_hash_oracle() {
    // Build an odd-dimensioned sparse grid spanning 11x9x7 = 693 dense LUT slots (>= 512)
    // with empty 2x2x2 aisles and scattered occupied clusters (including odd-edge bricks at rx=10, ry=8, rz=6).
    let mut voxels = Vec::new();
    let cluster_centers = [
        (0, 0, 0),
        (1, 0, 1),
        (2, 1, 2),
        (4, 3, 2),
        (5, 4, 3),
        (5, 3, 3),
        (8, 2, 1),
        (8, 2, 2),
        (9, 2, 2),
        (10, 8, 6), // odd maximum corners
        (10, 7, 5),
        (10, 0, 4),
        (0, 8, 5),
        (6, 7, 2),
        (6, 7, 3),
        (3, 6, 4),
        (4, 6, 4),
        (7, 5, 4),
    ];
    for &(bx, by, bz) in &cluster_centers {
        for dz in 0..8 {
            for dy in 0..8 {
                for dx in 0..8 {
                    if ((dx + dy + dz) & 1) == 0 {
                        voxels.push([bx * 8 + dx, by * 8 + dy, bz * 8 + dz]);
                    }
                }
            }
        }
    }
    let v = 0.1_f32;
    let macro_grid = SparseBrickGrid::from_voxels(&voxels, [0.0, 0.0, 0.0], v).unwrap();

    // Oracle grid with identical voxels plus a distant anchor at (400, 400, -400) so dense LUT
    // is disabled (`> 32_768` slots) and every ray exercises the brick-by-brick hash stepper.
    let mut oracle_voxels = voxels.clone();
    oracle_voxels.push([400, 400, -400]);
    let oracle_grid = SparseBrickGrid::from_voxels(&oracle_voxels, [0.0, 0.0, 0.0], v).unwrap();

    let mut rng = SplitMix64::new(0x0002_0202_5120_CAFE);
    let mut origins = [[0.0f32; 3]; 256];
    let mut dirs = [[0.0f32; 3]; 256];
    for i in 0..256 {
        // Origins inside the macro_grid AABB ([0, 8.8] x [0, 7.2] x [0, 5.6]) have identical
        // `t_enter == 0` and identical starting `(bx0, by0, bz0)` in both macro and oracle grids,
        // enabling strict 0-ULP bit-exact verification of every 2x2x2 macro jump.
        origins[i] = [
            0.05 + rng.next_f32() * 8.70,
            0.05 + rng.next_f32() * 7.10,
            0.05 + rng.next_f32() * 5.50,
        ];
        if i < 24 {
            // Include all 6 cardinal directions explicitly.
            let cardinals = [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ];
            dirs[i] = cardinals[i % 6];
        } else if (i & 1) == 0 {
            // Aim toward a scattered cluster center with slight jitter to exercise macro-skip + hit.
            let (cbx, cby, cbz) = cluster_centers[i % cluster_centers.len()];
            let tx = (cbx as f32 + 0.5) * 0.8 + rng.next_signed_f32() * 0.45;
            let ty = (cby as f32 + 0.5) * 0.8 + rng.next_signed_f32() * 0.45;
            let tz = (cbz as f32 + 0.5) * 0.8 + rng.next_signed_f32() * 0.45;
            dirs[i] = [tx - origins[i][0], ty - origins[i][1], tz - origins[i][2]];
        } else {
            let z = rng.next_signed_f32();
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = rng.next_f32() * core::f32::consts::TAU;
            dirs[i] = [r * phi.cos(), r * phi.sin(), z];
        }
    }

    let mut total_hits = 0usize;
    for pkt in 0..64 {
        let base = pkt * 4;
        let o4 = [
            origins[base],
            origins[base + 1],
            origins[base + 2],
            origins[base + 3],
        ];
        let d4 = [dirs[base], dirs[base + 1], dirs[base + 2], dirs[base + 3]];
        let max_d = if (pkt & 3) == 0 { 4.2 } else { 15.0 };

        let p4 = raycast_dda_packet4(&macro_grid, o4, d4, max_d);
        for j in 0..4 {
            let s_macro = raycast_dda(&macro_grid, o4[j], d4[j], max_d);
            let s_oracle = raycast_dda(&oracle_grid, o4[j], d4[j], max_d);
            assert_ray_hit_bit_exact(s_macro, s_oracle, "macro vs hash oracle");
            assert_ray_hit_bit_exact(p4[j], s_oracle, "macro packet4 vs hash oracle");
            total_hits += usize::from(s_macro.is_some());
        }
    }
    assert!(
        total_hits > 30 && total_hits < 240,
        "expected mixed hits and misses on odd-dim macro grid, got {total_hits}/256"
    );

    // SVF upward rays from z = 0.05 (above the z=-40 m oracle anchor, so anchor is never hit).
    let svf_macro = compute_svf(&macro_grid, [4.4, 3.6, 0.05], 256);
    let svf_oracle = compute_svf(&oracle_grid, [4.4, 3.6, 0.05], 256);
    assert!(
        (svf_macro - svf_oracle).abs() < 1e-6,
        "macro SVF mismatch vs hash oracle: {svf_macro} vs {svf_oracle}"
    );

    // Spray penetration across the empty aisles into the scattered clusters.
    let nozzle = NozzleConfig {
        origin_m: [4.4, -1.0, 2.8],
        aim_dir: [0.0, 1.0, 0.0],
        fan_half_angle_rad: 0.45,
        n_rays: 64,
        max_dist_m: 12.0,
        extinction_coeff: 1.8,
    };
    let pen_macro = compute_spray_penetration(&macro_grid, &nozzle);
    let pen_oracle = compute_spray_penetration(&oracle_grid, &nozzle);
    assert!((pen_macro.hit_fraction - pen_oracle.hit_fraction).abs() < 1e-6);
    assert!((pen_macro.mean_first_hit_m - pen_oracle.mean_first_hit_m).abs() < 1e-5);
    assert!((pen_macro.mean_optical_depth_m - pen_oracle.mean_optical_depth_m).abs() < 1e-5);
    assert!((pen_macro.exit_transmission - pen_oracle.exit_transmission).abs() < 1e-6);
}

#[test]
fn multi_tree_plot_delaunay_alpha_metrics_and_translation_invariance() {
    // 2x3 multi-tree plot exercising the > 64 plane_bricks contour + O(N log N) sweep-hull
    // Delaunay triangulation across wide multi-tree horizontal slices.
    let mut plot_pts = Vec::with_capacity(6 * 8_000);
    for row in 0..2 {
        for col in 0..3 {
            let idx = row * 3 + col;
            let crown = generate_porous_crown(&SyntheticTreeConfig {
                seed: 0x504C_4F54_1000 + idx as u64,
                point_count: 8_000,
                crown_center_m: [col as f32 * 2.8, row as f32 * 3.4, 2.0],
                crown_radii_m: [0.65, 0.65, 0.70],
                target_porosity: 0.55,
                trunk_diameter_m: 0.0,
                trunk_height_m: 0.0,
                range_noise_m: 0.002,
            });
            plot_pts.extend(crown.points);
        }
    }

    let shift = [-13.7_f32, 24.25_f32, 5.5_f32];
    let shifted_pts: Vec<[f32; 3]> = plot_pts
        .iter()
        .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
        .collect();

    let g1 = SparseBrickGrid::from_points(&plot_pts, 0.05).unwrap();
    let g2 = SparseBrickGrid::from_points(&shifted_pts, 0.05).unwrap();
    let m1 = compute_canopy_metrics(&g1, &plot_pts);
    let m2 = compute_canopy_metrics(&g2, &shifted_pts);

    // 6 disjoint ellipsoids of radii (0.65, 0.65, 0.70) have total analytical hull ~7.43 m^3;
    // alpha-shape must NOT bridge the wide inter-tree aisles.
    let expected_hull_m3 = 6.0 * (4.0 / 3.0) * core::f32::consts::PI * 0.65 * 0.65 * 0.70;
    assert!(m1.hull_volume_m3 > m1.voxel_volume_m3);
    assert!(
        m1.hull_volume_m3 > expected_hull_m3 * 0.65 && m1.hull_volume_m3 < expected_hull_m3 * 1.25,
        "multi-tree alpha hull out of expected bounds: got {:.3} m^3 vs analytical {:.3} m^3",
        m1.hull_volume_m3,
        expected_hull_m3
    );
    assert!(
        (0.35..=0.85).contains(&m1.porosity_ratio),
        "unexpected multi-tree plot porosity: {:.3}",
        m1.porosity_ratio
    );
    assert_eq!(m1.occupied_voxels, m2.occupied_voxels);
    assert!((m1.voxel_volume_m3 - m2.voxel_volume_m3).abs() < 1e-4);
    assert!(
        (m1.hull_volume_m3 - m2.hull_volume_m3).abs() / m1.hull_volume_m3.max(1e-6) < 1e-3,
        "multi-tree hull translation drift: {} vs {}",
        m1.hull_volume_m3,
        m2.hull_volume_m3
    );
}

#[test]
fn dda_large_finite_coordinates_terminate_immediately() {
    // Regression test for `f32` precision saturation (`t_max_vx + t_delta_vx == t_max_vx`)
    // inside empty-Z-slice skip inner loops on both dense LUT and hash fallback grids.
    let dense_grid = SparseBrickGrid::from_voxels(&[[0, 0, 7]], [0.0, 0.0, 0.0], 1.0).unwrap();
    let hash_grid =
        SparseBrickGrid::from_voxels(&[[0, 0, 7], [320, 320, 320]], [0.0, 0.0, 0.0], 1.0).unwrap();

    let cases: &[([f32; 3], [f32; 3], f32)] = &[
        ([-33_554_436.0, 0.5, -25_165_830.0], [0.8, 0.0, 0.6], 1.0e8),
        (
            [-33_554_436.0, 0.5, -25_165_830.0],
            [0.8, 0.0, 0.6],
            f32::MAX,
        ),
        ([0.5, -33_554_436.0, -25_165_830.0], [0.0, 0.8, 0.6], 1.0e8),
        ([33_554_436.0, 0.5, 25_165_830.0], [-0.8, 0.0, -0.6], 1.0e8),
    ];

    for grid in [&dense_grid, &hash_grid] {
        for &(origin, dir, max_dist) in cases {
            let s = raycast_dda(grid, origin, dir, max_dist);
            let p4 = raycast_dda_packet4(grid, [origin; 4], [dir; 4], max_dist);
            for lane in p4 {
                assert_ray_hit_bit_exact(lane, s, "large-coord packet4 vs scalar");
            }
            let pen = compute_spray_penetration(
                grid,
                &NozzleConfig {
                    origin_m: origin,
                    aim_dir: dir,
                    fan_half_angle_rad: 0.0,
                    n_rays: 4,
                    max_dist_m: max_dist,
                    extinction_coeff: 1.0,
                },
            );
            assert_eq!(pen.rays_cast, 4);
            let svf = compute_svf(grid, origin, 16);
            assert!((0.0..=1.0).contains(&svf));
        }
    }
}

#[test]
fn dda_empty_z_slice_skip_preserves_exact_hit_and_tie_semantics() {
    // 1. Exact max_dist boundary case: 1.0 m voxels, origin (0.5, 0.5, 0.5), dir +Z,
    //    max_dist = 0.5 must hit (0, 0, 1) identically with or without unrelated (7, 7, 0).
    let g_skip = SparseBrickGrid::from_voxels(&[[0, 0, 1]], [0.0, 0.0, 0.0], 1.0).unwrap();
    let g_noskip =
        SparseBrickGrid::from_voxels(&[[0, 0, 1], [7, 7, 0]], [0.0, 0.0, 0.0], 1.0).unwrap();

    let origin = [0.5, 0.5, 0.5];
    let dir_z = [0.0, 0.0, 1.0];
    let h_skip = raycast_dda(&g_skip, origin, dir_z, 0.5)
        .expect("empty-Z skip must hit (0, 0, 1) at exact max_dist = 0.5");
    let h_noskip = raycast_dda(&g_noskip, origin, dir_z, 0.5)
        .expect("non-skip must hit (0, 0, 1) at exact max_dist = 0.5");
    assert_eq!(h_skip.voxel, [0, 0, 1]);
    assert_eq!(h_skip.normal, [0, 0, -1]);
    assert!((h_skip.distance_m - 0.5).abs() < 1e-6);
    assert_ray_hit_bit_exact(Some(h_skip), Some(h_noskip), "exact max_dist empty-Z skip");
    let p4_skip = raycast_dda_packet4(&g_skip, [origin; 4], [dir_z; 4], 0.5);
    assert_ray_hit_bit_exact(p4_skip[0], Some(h_noskip), "packet4 empty-Z skip");

    // 2. Exact X/Z and Y/Z diagonal tie-break parity (`t_max_vx == t_max_vz`):
    //    Normal fine DDA steps X before Z (`<=`), so from (0.5,0.5,0.5) along (1,0,1):
    //    (0,0,0) -> (1,0,0) -> (1,0,1), missing (0,0,1) and entering (1,0,1) on -Z face.
    let dir_xz = [1.0, 0.0, 1.0];
    let tie_miss_skip = raycast_dda(&g_skip, origin, dir_xz, 5.0);
    let tie_miss_noskip = raycast_dda(&g_noskip, origin, dir_xz, 5.0);
    assert!(tie_miss_noskip.is_none());
    assert_ray_hit_bit_exact(tie_miss_skip, tie_miss_noskip, "X/Z tie miss parity");

    let g_diag_skip = SparseBrickGrid::from_voxels(&[[1, 0, 1]], [0.0, 0.0, 0.0], 1.0).unwrap();
    let g_diag_noskip =
        SparseBrickGrid::from_voxels(&[[1, 0, 1], [7, 7, 0]], [0.0, 0.0, 0.0], 1.0).unwrap();
    let diag_skip = raycast_dda(&g_diag_skip, origin, dir_xz, 5.0).expect("must hit (1,0,1)");
    let diag_noskip = raycast_dda(&g_diag_noskip, origin, dir_xz, 5.0).expect("must hit (1,0,1)");
    assert_eq!(diag_skip.normal, [0, 0, -1]);
    assert_ray_hit_bit_exact(Some(diag_skip), Some(diag_noskip), "X/Z tie hit parity");

    // Same for Y/Z diagonal tie-break along (0, 1, 1).
    let dir_yz = [0.0, 1.0, 1.0];
    let g_yz_skip = SparseBrickGrid::from_voxels(&[[0, 1, 1]], [0.0, 0.0, 0.0], 1.0).unwrap();
    let g_yz_noskip =
        SparseBrickGrid::from_voxels(&[[0, 1, 1], [7, 7, 0]], [0.0, 0.0, 0.0], 1.0).unwrap();
    let yz_skip = raycast_dda(&g_yz_skip, origin, dir_yz, 5.0).expect("must hit (0,1,1)");
    let yz_noskip = raycast_dda(&g_yz_noskip, origin, dir_yz, 5.0).expect("must hit (0,1,1)");
    assert_eq!(yz_skip.normal, [0, 0, -1]);
    assert_ray_hit_bit_exact(Some(yz_skip), Some(yz_noskip), "Y/Z tie hit parity");
    assert_ray_hit_bit_exact(
        raycast_dda(&g_skip, origin, dir_yz, 5.0),
        raycast_dda(&g_noskip, origin, dir_yz, 5.0),
        "Y/Z tie miss parity",
    );

    // Spray penetration optical depth must also match with vs without unrelated (7, 7, 0).
    let nozzle_xz = NozzleConfig {
        origin_m: origin,
        aim_dir: dir_xz,
        fan_half_angle_rad: 0.0,
        n_rays: 1,
        max_dist_m: 5.0,
        extinction_coeff: 1.5,
    };
    let pen_skip = compute_spray_penetration(&g_skip, &nozzle_xz);
    let pen_noskip = compute_spray_penetration(&g_noskip, &nozzle_xz);
    assert_eq!(pen_skip.hit_fraction, pen_noskip.hit_fraction);
    assert_eq!(
        pen_skip.mean_optical_depth_m,
        pen_noskip.mean_optical_depth_m
    );
}

#[test]
fn ray_validation_parity_svf_non_finite_and_spray_map_f64_guard() {
    let grid = SparseBrickGrid::from_voxels(&[[0, 0, 1]], [0.0, 0.0, 0.0], 1.0).unwrap();
    let empty_grid = SparseBrickGrid::empty([0.0, 0.0, 0.0], 1.0).unwrap();

    // Large finite max_dist_m where `origin + max_dist` would overflow `f32`:
    // scalar and packet4 must both hit bit-identically.
    let origin = [0.5, 0.5, 0.5];
    let dir = [0.0, 0.0, 1.0];
    let s_max = raycast_dda(&grid, origin, dir, f32::MAX);
    let p4_max = raycast_dda_packet4(&grid, [origin; 4], [dir; 4], f32::MAX);
    assert!(s_max.is_some());
    assert_ray_hit_bit_exact(p4_max[0], s_max, "f32::MAX max_dist parity");

    // Non-positive or non-finite max_dist_m, non-finite origin/dir, zero dir -> None in both.
    for &bad_dist in &[0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(raycast_dda(&grid, origin, dir, bad_dist).is_none());
        assert_eq!(
            raycast_dda_packet4(&grid, [origin; 4], [dir; 4], bad_dist),
            [None; 4]
        );
    }
    let bad_rays: &[([f32; 3], [f32; 3])] = &[
        ([f32::NAN, 0.5, 0.5], dir),
        ([f32::INFINITY, 0.5, 0.5], dir),
        ([0.5, f32::NEG_INFINITY, 0.5], dir),
        (origin, [f32::NAN, 0.0, 1.0]),
        (origin, [f32::INFINITY, 0.0, 0.0]),
        (origin, [0.0, 0.0, 0.0]),
        (origin, [1e-13, 0.0, 0.0]),
    ];
    for &(bo, bd) in bad_rays {
        assert!(raycast_dda(&grid, bo, bd, 5.0).is_none());
        assert_eq!(raycast_dda_packet4(&grid, [bo; 4], [bd; 4], 5.0), [None; 4]);
        let pen = compute_spray_penetration(
            &grid,
            &NozzleConfig {
                origin_m: bo,
                aim_dir: bd,
                fan_half_angle_rad: 0.2,
                n_rays: 8,
                max_dist_m: 5.0,
                extinction_coeff: 1.0,
            },
        );
        assert_eq!(pen.rays_cast, 0);
        assert_eq!(pen.hit_fraction, 0.0);
    }

    // SVF must return 0.0 (not 1.0 clear sky) on any non-finite origin or n_rays == 0.
    for g in [&grid, &empty_grid] {
        assert_eq!(compute_svf(g, [0.5, 0.5, 0.5], 0), 0.0);
        assert_eq!(compute_svf(g, [f32::NAN, 0.0, 0.0], 64), 0.0);
        assert_eq!(compute_svf(g, [0.0, f32::INFINITY, 0.0], 64), 0.0);
        assert_eq!(compute_svf(g, [0.0, 0.0, f32::NEG_INFINITY], 64), 0.0);
    }

    // `compute_spray_map` must evaluate in f64 and never produce `inf * 0 = NaN` or bogus shutoff.
    let extreme_cfg = SprayMapConfig {
        base_l_ha: 500.0,
        ref_volume_m3: 1e-38,
        alpha_void: 1.0,
        min_l_ha: 100.0,
        max_l_ha: 1000.0,
        gap_threshold_m3: 0.02,
    };
    let extreme_tree = [TreeSprayInput {
        tree_id: 42,
        x_m: 1.0,
        y_m: 2.0,
        effective_volume_m3: 1.0,
        porosity_ratio: 1.0,
    }];
    let out = compute_spray_map(&extreme_tree, &extreme_cfg);
    assert!(out[0].dose_l_ha.is_finite());
    assert!((out[0].dose_l_ha - 100.0).abs() < 1e-4);
    assert!(!out[0].shutoff);

    let zero_min_cfg = SprayMapConfig {
        min_l_ha: 0.0,
        ..extreme_cfg
    };
    let out_zero = compute_spray_map(&extreme_tree, &zero_min_cfg);
    assert!(out_zero[0].dose_l_ha.is_finite());
    assert_eq!(out_zero[0].dose_l_ha, 0.0);
    assert!(out_zero[0].shutoff);

    let overflow_cfg = SprayMapConfig {
        base_l_ha: f32::MAX,
        ref_volume_m3: 1e-38,
        alpha_void: 0.0,
        min_l_ha: 50.0,
        max_l_ha: 800.0,
        gap_threshold_m3: 0.02,
    };
    let out_ovf = compute_spray_map(&extreme_tree, &overflow_cfg);
    assert!((out_ovf[0].dose_l_ha - 800.0).abs() < 1e-4);
    assert!(!out_ovf[0].shutoff);

    let bad_cfg = SprayMapConfig {
        base_l_ha: f32::NAN,
        ..extreme_cfg
    };
    let out_bad = compute_spray_map(&extreme_tree, &bad_cfg);
    assert_eq!(out_bad[0].dose_l_ha, 0.0);
    assert!(out_bad[0].shutoff);
}

#[test]
fn adaptive_voxel_size_sparse_nn_exact_and_extreme_span_safety() {
    // Two sparse points 0.10 m apart (cell = 0.02 m -> 5 cells apart, beyond ring 2):
    // must return exact 0.10 m (not fall back to 0.15 m).
    let two_pts = [[0.0, 0.0, 0.0], [0.10, 0.0, 0.0]];
    let d_two = adaptive_voxel_size(&two_pts);
    assert!(
        (d_two - 0.10).abs() < 1e-5,
        "expected exact 0.10 m for 2-point sparse cloud, got {d_two:.6}"
    );

    // Wide hash-fallback cloud with two distant pairs spaced 0.08 m apart (> 2 cells apart
    // if cell is small, or wide enough to exercise hash fallback exact certification).
    let wide_pairs = [
        [0.0, 0.0, 0.0],
        [0.08, 0.0, 0.0],
        [100.0, 100.0, 100.0],
        [100.08, 100.0, 100.0],
    ];
    let d_pairs = adaptive_voxel_size(&wide_pairs);
    assert!(
        (d_pairs - 0.08).abs() < 1e-4,
        "expected exact 0.08 m on wide hash-fallback pairs, got {d_pairs:.6}"
    );

    // Huge finite spans must never panic on grid dim `+ 1` or `next_power_of_two()`.
    let huge = [[-1.0e30, 0.0, 0.0], [1.0e30, 0.0, 0.0]];
    assert!((adaptive_voxel_size(&huge) - 0.15).abs() < 1e-6);
}

#[test]
fn alpha_shape_no_hull_inflation_when_all_tris_exceed_alpha() {
    // Four isolated occupied voxels at corners of a 4 m x 4 m square (`v = 0.1 m`,
    // `P = 0.5 m`, `alpha = 2.5 * P = 1.25 m`). Any triangle has circumradius `2*sqrt(2) = 2.83 m > alpha`,
    // so alpha-shape must return 0 area instead of silently inflating to the 16 m^2 convex hull.
    let four_corners = [[0, 0, 0], [40, 0, 0], [0, 40, 0], [40, 40, 0]];
    let grid4 = SparseBrickGrid::from_voxels(&four_corners, [0.0, 0.0, 0.0], 0.1).unwrap();
    let m4 = compute_canopy_metrics(&grid4, &[]);
    assert!(
        (m4.hull_volume_m3 - m4.voxel_volume_m3).abs() < 1e-6,
        "n>=4 with all circumradii > alpha must not inflate hull: hull={}, ev={}",
        m4.hull_volume_m3,
        m4.voxel_volume_m3
    );
    assert!(m4.porosity_ratio.abs() < 1e-6);

    // With only 3 points (`< 4`), the `< 4` convex-hull fallback applies per spec.
    let three_corners = [[0, 0, 0], [40, 0, 0], [0, 40, 0]];
    let grid3 = SparseBrickGrid::from_voxels(&three_corners, [0.0, 0.0, 0.0], 0.1).unwrap();
    let m3 = compute_canopy_metrics(&grid3, &[]);
    assert!(
        m3.hull_volume_m3 > m3.voxel_volume_m3 * 100.0,
        "n<4 slice must keep convex-hull fallback: hull={}, ev={}",
        m3.hull_volume_m3,
        m3.voxel_volume_m3
    );
}

#[test]
fn dda_large_finite_ray_no_floor_underflow() {
    // Regression test: `origin = (0.5, 0.5, 2e38)`, `dir = (-1e-10, 0, -1)`, `range = 3e38`
    // computes `coord = -2e28_f32` in `initial_voxel`; `fast_floor_i32` must saturate to
    // `i32::MIN` instead of panicking or wrapping `i32::MIN - 1` to `i32::MAX`.
    let grid = SparseBrickGrid::from_voxels(&[[0, 0, 0], [7, 0, 0]], [0.0, 0.0, 0.0], 1.0).unwrap();
    let origin = [0.5_f32, 0.5, 2.0e38];
    let dir = [-1.0e-10_f32, 0.0, -1.0];
    let max_dist = 3.0e38_f32;
    let h_scalar = raycast_dda(&grid, origin, dir, max_dist);
    let h_pkt = raycast_dda_packet4(&grid, [origin; 4], [dir; 4], max_dist);
    assert_eq!(h_pkt[0], h_scalar);
    if let Some(hit) = h_scalar {
        assert_eq!(hit.voxel, [0, 0, 0]);
    }
}
