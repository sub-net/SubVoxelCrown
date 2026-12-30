//! Bit-exact SIMD/scalar and sequential/parallel parity tests for `sub-voxelcrown-core`.

use sub_voxelcrown_core::parallel::{
    align_gicp_batch, compute_metrics_batch, compute_svf_batch, raycast_batch, voxelize_batch,
};
use sub_voxelcrown_core::synth::{
    generate_porous_crown, generate_tree_point_cloud, generate_trunk_cloud, SyntheticTreeConfig,
    SyntheticTrunkConfig,
};
use sub_voxelcrown_core::{
    align_gicp, compute_canopy_metrics, compute_svf, decode_svc1, encode_svc1, raycast_dda,
    simd_backend_name, Error, GicpConfig, Se3Transform, SparseBrickGrid,
};

#[test]
fn simd_backend_name_is_known() {
    let name = simd_backend_name();
    assert!(
        matches!(
            name,
            "avx2" | "sse4.1" | "sse2" | "neon" | "wasm-simd128" | "scalar"
        ),
        "unexpected simd backend name: {name}"
    );
}

#[test]
fn grid_from_points_matches_scalar_origin_path_across_all_tiers() {
    // Tier 1: small dense (<= 8x8x8 bricks) — default 25k synthetic crown.
    let crown = generate_porous_crown(&SyntheticTreeConfig::default());
    let g_t1 = SparseBrickGrid::from_points(&crown.points, 0.05).expect("tier 1 grid");
    let g_t1_ref =
        SparseBrickGrid::from_points_with_origin(&crown.points, g_t1.origin_xyz_m(), 0.05)
            .expect("tier 1 ref");
    assert_eq!(g_t1, g_t1_ref);

    // Tier 2: medium dense (> 8 bricks on X, <= 4,096 slots).
    let mut pts_t2 = Vec::with_capacity(2_503);
    for i in 0..2_503u32 {
        let x = (i % 55) as f32 * 0.11 - 2.3;
        let y = ((i / 55) % 19) as f32 * 0.13 + 0.7;
        let z = (i / 1_045) as f32 * 0.45 - 1.1;
        pts_t2.push([x, y, z]);
    }
    let g_t2 = SparseBrickGrid::from_points(&pts_t2, 0.05).expect("tier 2 grid");
    let g_t2_ref =
        SparseBrickGrid::from_points_with_origin(&pts_t2, g_t2.origin_xyz_m(), 0.05)
            .expect("tier 2 ref");
    assert_eq!(g_t2, g_t2_ref);

    // Tier 3: sparse dense-LUT (4,097..=32,768 slots: e.g. 20 x 20 x 12 = 4,800 brick slots).
    let mut pts_t3 = Vec::with_capacity(1_507);
    for i in 0..1_507u32 {
        let x = (i % 40) as f32 * 0.20;
        let y = ((i / 40) % 40) as f32 * 0.20;
        let z = ((i * 7) % 24) as f32 * 0.20;
        pts_t3.push([x, y, z]);
    }
    let g_t3 = SparseBrickGrid::from_points(&pts_t3, 0.05).expect("tier 3 grid");
    let g_t3_ref =
        SparseBrickGrid::from_points_with_origin(&pts_t3, g_t3.origin_xyz_m(), 0.05)
            .expect("tier 3 ref");
    assert_eq!(g_t3, g_t3_ref);
}

#[test]
fn svc1_compressed_is_bit_exact_on_bench_tree() {
    let bench_cfg = SyntheticTreeConfig {
        seed: 0x4444_4100_0000_0200,
        point_count: 35_000,
        crown_center_m: [0.0, 0.0, 2.2],
        crown_radii_m: [1.18, 1.18, 1.25],
        target_porosity: 0.55,
        trunk_diameter_m: 0.0,
        trunk_height_m: 0.0,
        range_noise_m: 0.002,
    };
    let pts = generate_tree_point_cloud(&bench_cfg);
    let grid = SparseBrickGrid::from_points(&pts, 0.05).expect("bench grid");
    assert_eq!(grid.brick_count(), 190);

    let wire = encode_svc1(&grid, true).expect("encode svc1");
    assert_eq!(
        wire.len(),
        3_730,
        "SVC1 v1 compressed footprint must remain bit-exact at 3,730 B (19.63 B/brick)"
    );
    let decoded = decode_svc1(&wire).expect("decode svc1");
    assert_eq!(decoded, grid);
}

#[test]
fn parallel_batch_apis_match_sequential_bit_exact() {
    // 6 distinct synthetic crowns.
    let crowns: Vec<Vec<[f32; 3]>> = (0..6u64)
        .map(|i| {
            generate_porous_crown(&SyntheticTreeConfig {
                seed: 0x5643_524F_574E_0100 + i,
                point_count: 2_500 + (i as usize) * 250,
                target_porosity: 0.45 + (i as f32) * 0.04,
                ..SyntheticTreeConfig::default()
            })
            .points
        })
        .collect();
    let cloud_refs: Vec<&[[f32; 3]]> = crowns.iter().map(Vec::as_slice).collect();

    // 1. voxelize_batch
    let grids_batch = voxelize_batch(&cloud_refs, 0.05).expect("voxelize_batch");
    let grids_seq: Vec<SparseBrickGrid> = cloud_refs
        .iter()
        .map(|c| SparseBrickGrid::from_points(c, 0.05).unwrap())
        .collect();
    assert_eq!(grids_batch, grids_seq);

    // 2. compute_metrics_batch
    let metrics_batch = compute_metrics_batch(&cloud_refs, 0.05).expect("compute_metrics_batch");
    let metrics_seq: Vec<_> = grids_seq
        .iter()
        .zip(cloud_refs.iter())
        .map(|(g, c)| compute_canopy_metrics(g, c))
        .collect();
    assert_eq!(metrics_batch, metrics_seq);

    // 3. raycast_batch
    let grid = &grids_seq[0];
    let mut rays = Vec::with_capacity(64);
    for i in 0..64 {
        let ang = (i as f32) * 0.1;
        let origin = [-2.0, ang.sin() * 0.6, 1.4 + (i % 8) as f32 * 0.15];
        let dir = [1.0, ang.cos() * 0.25, ((i % 5) as f32 - 2.0) * 0.1];
        rays.push((origin, dir));
    }
    let hits_batch = raycast_batch(grid, &rays, 10.0);
    let hits_seq: Vec<_> = rays
        .iter()
        .map(|&(o, d)| raycast_dda(grid, o, d, 10.0))
        .collect();
    assert_eq!(hits_batch, hits_seq);

    // 4. compute_svf_batch
    let origins: Vec<[f32; 3]> = (0..16)
        .map(|i| {
            [
                -0.6 + (i % 4) as f32 * 0.4,
                -0.6 + (i / 4) as f32 * 0.4,
                1.0,
            ]
        })
        .collect();
    let svf_batch = compute_svf_batch(grid, &origins, 64);
    let svf_seq: Vec<f32> = origins.iter().map(|&o| compute_svf(grid, o, 64)).collect();
    assert_eq!(
        svf_batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        svf_seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // 5. align_gicp_batch
    let trunk_a = generate_trunk_cloud(&SyntheticTrunkConfig {
        seed: 0xA1,
        diameter_m: 0.16,
        z_min_m: 0.0,
        z_max_m: 1.0,
        point_count: 420,
        range_noise_m: 0.002,
        ..SyntheticTrunkConfig::default()
    });
    let shift = Se3Transform {
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.03, -0.02, 0.01],
        rmse_m: 0.0,
        iterations: 0,
        converged: true,
    };
    let trunk_b: Vec<[f32; 3]> = trunk_a.iter().map(|&p| shift.transform_point(p)).collect();
    let cfg = GicpConfig {
        max_iterations: 8,
        ..GicpConfig::default()
    };
    let pairs = [
        (trunk_a.as_slice(), trunk_b.as_slice()),
        (trunk_b.as_slice(), trunk_a.as_slice()),
    ];
    let gicp_batch = align_gicp_batch(&pairs, &cfg).expect("align_gicp_batch");
    let gicp_seq: Vec<Se3Transform> = pairs
        .iter()
        .map(|&(s, d)| align_gicp(s, d, &cfg).unwrap())
        .collect();
    assert_eq!(gicp_batch, gicp_seq);

    // 6. Empty inputs and deterministic error selection.
    assert!(voxelize_batch(&[], 0.05).unwrap().is_empty());
    assert_eq!(voxelize_batch(&[], 0.0).unwrap_err(), Error::InvalidVoxelSize);
    assert!(compute_metrics_batch(&[], 0.05).unwrap().is_empty());
    assert_eq!(
        compute_metrics_batch(&[], -0.1).unwrap_err(),
        Error::InvalidVoxelSize
    );
    assert!(raycast_batch(grid, &[], 5.0).is_empty());
    assert!(compute_svf_batch(grid, &[], 64).is_empty());
    assert!(align_gicp_batch(&[], &cfg).unwrap().is_empty());

    let bad_cloud = [[0.0_f32, f32::NAN, 0.0]];
    let mixed: [&[[f32; 3]]; 3] = [cloud_refs[0], &bad_cloud, cloud_refs[1]];
    assert_eq!(
        voxelize_batch(&mixed, 0.05).unwrap_err(),
        Error::NonFinitePoint
    );
}

#[test]
fn signed_zero_points_produce_canonical_origin_and_bit_exact_svc1() {
    let pos_zero_bits = 0.0_f32.to_bits();
    for n in [1usize, 4, 8, 9, 16, 17, 33] {
        let mut pts_neg_first = Vec::with_capacity(n);
        let mut pts_pos_first = Vec::with_capacity(n);
        for i in 0..n {
            let x = if i == 0 {
                -0.0_f32
            } else if i == n - 1 {
                0.0_f32
            } else {
                (i as f32) * 0.07
            };
            let y = if i == 0 {
                0.0_f32
            } else if i == n / 2 {
                -0.0_f32
            } else {
                (i as f32) * 0.09
            };
            let z = if i == n - 1 {
                -0.0_f32
            } else if i == 0 {
                0.0_f32
            } else {
                (i as f32) * 0.05
            };
            pts_neg_first.push([x, y, z]);
            pts_pos_first.push([
                if x == 0.0 { 0.0 } else { x },
                if y == 0.0 { 0.0 } else { y },
                if z == 0.0 { 0.0 } else { z },
            ]);
        }

        let g_neg = SparseBrickGrid::from_points(&pts_neg_first, 0.05).expect("neg zero grid");
        let g_pos = SparseBrickGrid::from_points(&pts_pos_first, 0.05).expect("pos zero grid");

        // Origin must canonicalize -0.0 -> +0.0 across scalar, SSE2, AVX2, NEON, and WASM128.
        assert_eq!(g_neg.origin_xyz_m().map(f32::to_bits), [pos_zero_bits; 3]);
        assert_eq!(g_pos.origin_xyz_m().map(f32::to_bits), [pos_zero_bits; 3]);
        assert_eq!(g_neg, g_pos);

        // Serialized SVC1 bytes and CRC32C must match bit-for-bit.
        let wire_neg = encode_svc1(&g_neg, true).expect("encode neg");
        let wire_pos = encode_svc1(&g_pos, true).expect("encode pos");
        assert_eq!(wire_neg, wire_pos);
    }
}
