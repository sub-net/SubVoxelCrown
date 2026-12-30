use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_voxelcrown_core::synth::{generate_porous_crown, SplitMix64, SyntheticTreeConfig};
use sub_voxelcrown_core::{
    compute_svf, raycast_dda, Brick64, BrickCoord, SparseBrickGrid,
};
use sub_voxelcrown_wgpu::{
    voxelize_points_gpu, GpuBrickGrid, GpuContext, GpuRay, CANOPY_NEIGHBORS_WGSL,
    DDA_RAYCAST_WGSL, SHADER_MODULES, SVF_HEMISPHERE_WGSL, VOXELIZE_WGSL,
};

#[test]
fn all_wgsl_modules_parse_and_validate_with_baseline_capabilities() {
    assert_eq!(SHADER_MODULES.len(), 4);
    for &(expected_name, expected_src) in &[
        ("dda_raycast.wgsl", DDA_RAYCAST_WGSL),
        ("svf_hemisphere.wgsl", SVF_HEMISPHERE_WGSL),
        ("voxelize.wgsl", VOXELIZE_WGSL),
        ("canopy_neighbors.wgsl", CANOPY_NEIGHBORS_WGSL),
    ] {
        assert!(
            SHADER_MODULES
                .iter()
                .any(|&(name, src)| name == expected_name && src == expected_src),
            "SHADER_MODULES missing {expected_name}"
        );
    }

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for &(name, src) in SHADER_MODULES {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|err| {
            panic!("WGSL parse failed for {name}:\n{}", err.emit_to_string(src))
        });
        let info = validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "WGSL validation failed for {name}:\n{}",
                err.emit_to_string(src)
            )
        });
        assert!(
            !module.entry_points.is_empty(),
            "{name} must define at least one compute entry point"
        );
        for (idx, ep) in module.entry_points.iter().enumerate() {
            assert_eq!(
                ep.stage,
                naga::ShaderStage::Compute,
                "{name}::{} must be a compute entry point",
                ep.name
            );
            let _ = info.get_entry_point(idx);
        }
    }
}

fn try_gpu_context(test_name: &str) -> Option<GpuContext> {
    match GpuContext::new_blocking() {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            eprintln!("[skip] {test_name}: no wgpu adapter available ({err})");
            None
        }
    }
}

fn cpu_count_voxel_stats(grid: &SparseBrickGrid) -> (u32, u32, u32) {
    let mut occupied = 0u32;
    let mut interior = 0u32;
    let mut boundary = 0u32;
    for [vx, vy, vz] in grid.iter_occupied_voxels() {
        occupied += 1;
        if grid.occupied_neighbor_count_6(vx, vy, vz) == 6 {
            interior += 1;
        } else {
            boundary += 1;
        }
    }
    (occupied, interior, boundary)
}

#[test]
fn gpu_dda_matches_cpu_bit_exact() {
    let Some(ctx) = try_gpu_context("gpu_dda_matches_cpu_bit_exact") else {
        return;
    };

    // Build an asymmetric multi-brick landmark scene with known coordinates across
    // positive and negative brick boundaries.
    let voxel_size = 0.1_f32;
    let mut pts = Vec::new();
    // Asymmetric cluster A near (+X, +Y, +Z)
    for ix in 2..6 {
        for iy in 3..7 {
            for iz in 1..5 {
                pts.push([
                    (ix as f32 + 0.5) * voxel_size,
                    (iy as f32 + 0.5) * voxel_size,
                    (iz as f32 + 0.5) * voxel_size,
                ]);
            }
        }
    }
    // Asymmetric pillar B in brick (1, 0, 1)
    for iz in 9..15 {
        pts.push([10.5 * voxel_size, 1.5 * voxel_size, (iz as f32 + 0.5) * voxel_size]);
        pts.push([11.5 * voxel_size, 1.5 * voxel_size, (iz as f32 + 0.5) * voxel_size]);
    }
    // Asymmetric slab C in brick (0, 2, 0)
    for ix in 1..5 {
        for iy in 17..20 {
            pts.push([(ix as f32 + 0.5) * voxel_size, (iy as f32 + 0.5) * voxel_size, 2.5 * voxel_size]);
        }
    }

    let grid = SparseBrickGrid::from_points_with_origin(&pts, [0.0, 0.0, 0.0], voxel_size).unwrap();
    let gpu_grid = GpuBrickGrid::upload(&ctx, &grid).unwrap();

    // 6 cardinal directions hitting asymmetric landmarks + misses + interior origin + diagonal rays.
    let mut rays = vec![
        // +X hit on cluster A
        GpuRay::new([-0.5, 0.45, 0.25], [1.0, 0.0, 0.0], 5.0),
        // -X hit on cluster A
        GpuRay::new([1.8, 0.45, 0.25], [-1.0, 0.0, 0.0], 5.0),
        // +Y hit on cluster A
        GpuRay::new([0.35, -0.5, 0.25], [0.0, 1.0, 0.0], 5.0),
        // -Y hit on slab C
        GpuRay::new([0.25, 2.6, 0.25], [0.0, -1.0, 0.0], 5.0),
        // +Z hit on pillar B
        GpuRay::new([1.05, 0.15, -0.5], [0.0, 0.0, 1.0], 5.0),
        // -Z hit on pillar B
        GpuRay::new([1.05, 0.15, 2.5], [0.0, 0.0, -1.0], 5.0),
        // Clear miss above everything
        GpuRay::new([-0.5, -0.5, 3.0], [1.0, 0.0, 0.0], 5.0),
        // Clear miss short max_dist_m
        GpuRay::new([-0.5, 0.45, 0.25], [1.0, 0.0, 0.0], 0.3),
        // Ray originating inside occupied voxel (normal = [0, 0, 0], dist = 0)
        GpuRay::new([0.35, 0.45, 0.25], [1.0, 0.2, -0.1], 5.0),
        // Non-unit direction hitting pillar B
        GpuRay::new([0.0, 0.15, 1.15], [3.0, 0.0, 0.0], 5.0),
    ];

    // Add 128 deterministic pseudo-random rays across the scene.
    let mut rng = SplitMix64::new(0xDDA0_CAFE_0001);
    for _ in 0..128 {
        let ox = rng.next_signed_f32() * 1.5 + 0.6;
        let oy = rng.next_signed_f32() * 1.5 + 0.9;
        let oz = rng.next_signed_f32() * 1.5 + 0.7;
        let dx = rng.next_signed_f32();
        let dy = rng.next_signed_f32();
        let dz = rng.next_signed_f32();
        if dx * dx + dy * dy + dz * dz > 1e-4 {
            rays.push(GpuRay::new([ox, oy, oz], [dx, dy, dz], 6.0));
        }
    }

    let gpu_hits = gpu_grid.raycast_batch(&ctx, &rays).unwrap();
    assert_eq!(gpu_hits.len(), rays.len());

    let mut hit_count = 0usize;
    for (i, (ray, gpu_hit)) in rays.iter().zip(gpu_hits.iter()).enumerate() {
        let cpu_hit = raycast_dda(&grid, ray.origin, ray.dir, ray.max_dist_m);
        match (cpu_hit, gpu_hit.to_ray_hit()) {
            (None, None) => {}
            (Some(c), Some(g)) => {
                hit_count += 1;
                assert_eq!(
                    g.voxel, c.voxel,
                    "ray {i}: voxel mismatch (gpu={:?}, cpu={:?})",
                    g.voxel, c.voxel
                );
                assert_eq!(
                    g.normal, c.normal,
                    "ray {i}: normal mismatch (gpu={:?}, cpu={:?})",
                    g.normal, c.normal
                );
                assert!(
                    (g.distance_m - c.distance_m).abs() < 1e-5,
                    "ray {i}: distance mismatch (gpu={}, cpu={})",
                    g.distance_m,
                    c.distance_m
                );
                for axis in 0..3 {
                    assert!(
                        (g.position_m[axis] - c.position_m[axis]).abs() < 1e-5,
                        "ray {i}: position[{axis}] mismatch (gpu={}, cpu={})",
                        g.position_m[axis],
                        c.position_m[axis]
                    );
                }
            }
            (c, g) => panic!("ray {i}: hit/miss mismatch (cpu={c:?}, gpu={g:?})"),
        }
    }
    assert!(hit_count >= 8, "expected multiple ray hits, got {hit_count}");
}

#[test]
fn gpu_svf_matches_cpu() {
    let Some(ctx) = try_gpu_context("gpu_svf_matches_cpu") else {
        return;
    };

    // 1. Empty grid -> SVF == 1.0
    let empty_grid = SparseBrickGrid::empty([0.0, 0.0, 0.0], 0.1).unwrap();
    let gpu_empty = GpuBrickGrid::upload(&ctx, &empty_grid).unwrap();
    let empty_svf = gpu_empty
        .compute_svf_batch(&ctx, &[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], 256)
        .unwrap();
    for &v in &empty_svf {
        assert!((v - 1.0).abs() < 1e-6, "empty SVF expected 1.0, got {v}");
    }

    // 2. Enclosed box -> SVF == 0.0 at center
    let vs = 0.1_f32;
    let mut box_pts = Vec::new();
    for ix in 0..10 {
        for iy in 0..10 {
            for iz in 0..10 {
                if ix == 0 || ix == 9 || iy == 0 || iy == 9 || iz == 0 || iz == 9 {
                    box_pts.push([
                        (ix as f32 + 0.5) * vs,
                        (iy as f32 + 0.5) * vs,
                        (iz as f32 + 0.5) * vs,
                    ]);
                }
            }
        }
    }
    let box_grid = SparseBrickGrid::from_points_with_origin(&box_pts, [0.0, 0.0, 0.0], vs).unwrap();
    let gpu_box = GpuBrickGrid::upload(&ctx, &box_grid).unwrap();
    let box_origins = [[0.5, 0.5, 0.5]];
    let gpu_box_svf = gpu_box.compute_svf_batch(&ctx, &box_origins, 256).unwrap();
    let cpu_box_svf = compute_svf(&box_grid, box_origins[0], 256);
    assert!(
        (gpu_box_svf[0] - cpu_box_svf).abs() < 1e-3 && gpu_box_svf[0] < 1e-3,
        "enclosed box SVF mismatch: gpu={}, cpu={}",
        gpu_box_svf[0],
        cpu_box_svf
    );

    // 3. Half-wall blocking +X hemisphere above origin
    let mut wall_pts = Vec::new();
    for iy in 0..16 {
        for iz in 0..16 {
            wall_pts.push([0.85, (iy as f32 + 0.5) * vs, (iz as f32 + 0.5) * vs]);
        }
    }
    let wall_grid =
        SparseBrickGrid::from_points_with_origin(&wall_pts, [0.0, 0.0, 0.0], vs).unwrap();
    let gpu_wall = GpuBrickGrid::upload(&ctx, &wall_grid).unwrap();
    let wall_origins = [[0.72, 0.8, 0.2], [0.5, 0.8, 0.5], [1.2, 0.8, 0.3]];
    let gpu_wall_svf = gpu_wall.compute_svf_batch(&ctx, &wall_origins, 512).unwrap();
    for (&o, &g) in wall_origins.iter().zip(gpu_wall_svf.iter()) {
        let c = compute_svf(&wall_grid, o, 512);
        assert!(
            (g - c).abs() < 1e-3,
            "half-wall SVF mismatch at {o:?}: gpu={g}, cpu={c}"
        );
    }

    // 4. Synthetic porous crown
    let crown = generate_porous_crown(&SyntheticTreeConfig {
        seed: 0x5643_5F53_5646_0001,
        point_count: 10_000,
        ..SyntheticTreeConfig::default()
    });
    let crown_grid = SparseBrickGrid::from_points(&crown.points, 0.05).unwrap();
    let gpu_crown = GpuBrickGrid::upload(&ctx, &crown_grid).unwrap();
    let crown_origins = [
        [0.0, 0.0, 0.5],
        [0.0, 0.0, 1.4],
        [0.35, -0.25, 1.1],
        [-0.4, 0.3, 1.8],
        [0.0, 0.0, 3.2],
    ];
    let gpu_crown_svf = gpu_crown
        .compute_svf_batch(&ctx, &crown_origins, 256)
        .unwrap();
    for (&o, &g) in crown_origins.iter().zip(gpu_crown_svf.iter()) {
        let c = compute_svf(&crown_grid, o, 256);
        assert!(
            (g - c).abs() < 1e-3,
            "porous crown SVF mismatch at {o:?}: gpu={g}, cpu={c}"
        );
    }
}

#[test]
fn gpu_voxelize_matches_cpu_brick64_bit_exact() {
    let Some(ctx) = try_gpu_context("gpu_voxelize_matches_cpu_brick64_bit_exact") else {
        return;
    };

    // Place points near voxel centers so f32/f64 floor boundaries never diverge,
    // exercising multiple bricks, duplicate points (atomicOr contention), and all 8 Z-slices.
    let origin = [-1.0_f32, -0.5, 0.25];
    let voxel_size = 0.0625_f32; // exact power-of-two (1/16 m) for bit-exact f32 arithmetic
    let lut_dims = [3u32, 2, 3];

    let mut rng = SplitMix64::new(0x564F_5845_4C36_0001);
    let mut points = Vec::with_capacity(4_096);
    for _ in 0..4_096 {
        let vx = (rng.next_u64() % (u64::from(lut_dims[0]) * 8)) as i32;
        let vy = (rng.next_u64() % (u64::from(lut_dims[1]) * 8)) as i32;
        let vz = (rng.next_u64() % (u64::from(lut_dims[2]) * 8)) as i32;
        let jx = 0.1 + rng.next_f32() * 0.8;
        let jy = 0.1 + rng.next_f32() * 0.8;
        let jz = 0.1 + rng.next_f32() * 0.8;
        points.push([
            origin[0] + (vx as f32 + jx) * voxel_size,
            origin[1] + (vy as f32 + jy) * voxel_size,
            origin[2] + (vz as f32 + jz) * voxel_size,
        ]);
    }

    let cpu_grid = SparseBrickGrid::from_points_with_origin(&points, origin, voxel_size).unwrap();
    let gpu_bricks = voxelize_points_gpu(&ctx, &points, origin, voxel_size, lut_dims).unwrap();

    let [nx, ny, nz] = lut_dims;
    assert_eq!(gpu_bricks.len(), (nx * ny * nz) as usize);

    for bz in 0..nz {
        for by in 0..ny {
            for bx in 0..nx {
                let slot = ((bz * ny + by) * nx + bx) as usize;
                let expected = cpu_grid
                    .get_brick(BrickCoord::new(bx as i16, by as i16, bz as i16))
                    .copied()
                    .unwrap_or(Brick64::EMPTY);
                assert_eq!(
                    gpu_bricks[slot].slices, expected.slices,
                    "Brick64.slices mismatch at ({bx}, {by}, {bz})"
                );
            }
        }
    }
}

#[test]
fn gpu_canopy_neighbors_matches_cpu_exact() {
    let Some(ctx) = try_gpu_context("gpu_canopy_neighbors_matches_cpu_exact") else {
        return;
    };

    // Case 1: Solid 10x10x10 cube crossing brick boundaries in X, Y, Z!
    // Interior must be exactly 8*8*8 = 512, occupied = 1000, boundary = 488.
    let vs = 0.1_f32;
    let mut cube_pts = Vec::with_capacity(1000);
    for ix in 0..10 {
        for iy in 0..10 {
            for iz in 0..10 {
                cube_pts.push([
                    (ix as f32 + 0.5) * vs,
                    (iy as f32 + 0.5) * vs,
                    (iz as f32 + 0.5) * vs,
                ]);
            }
        }
    }
    let cube_grid =
        SparseBrickGrid::from_points_with_origin(&cube_pts, [0.0, 0.0, 0.0], vs).unwrap();
    let gpu_cube = GpuBrickGrid::upload(&ctx, &cube_grid).unwrap();
    let cube_stats = gpu_cube.compute_voxel_stats(&ctx).unwrap();
    assert_eq!(cube_stats.occupied, 1000);
    assert_eq!(cube_stats.interior, 512);
    assert_eq!(cube_stats.boundary, 488);

    // Case 2: Synthetic porous crown (exercises sparse multi-brick cross-boundary seams).
    let crown = generate_porous_crown(&SyntheticTreeConfig {
        seed: 0x4E45_4947_4842_0001,
        point_count: 15_000,
        ..SyntheticTreeConfig::default()
    });
    let crown_grid = SparseBrickGrid::from_points(&crown.points, 0.05).unwrap();
    let (cpu_occ, cpu_intr, cpu_bnd) = cpu_count_voxel_stats(&crown_grid);

    let gpu_crown = GpuBrickGrid::upload(&ctx, &crown_grid).unwrap();
    let gpu_stats = gpu_crown.compute_voxel_stats(&ctx).unwrap();
    assert_eq!(gpu_stats.occupied, cpu_occ);
    assert_eq!(gpu_stats.interior, cpu_intr);
    assert_eq!(gpu_stats.boundary, cpu_bnd);
    assert_eq!(gpu_stats.occupied, gpu_stats.interior + gpu_stats.boundary);
}
