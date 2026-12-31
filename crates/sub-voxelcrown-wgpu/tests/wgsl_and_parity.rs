use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_voxelcrown_core::synth::{generate_porous_crown, SplitMix64, SyntheticTreeConfig};
use sub_voxelcrown_core::{
    compute_spray_penetration, compute_svf, raycast_dda, Brick64, BrickCoord, NozzleConfig,
    SparseBrickGrid,
};
use sub_voxelcrown_wgpu::{
    encode_voxelize_into, voxelize_points_gpu, voxelize_points_with, GpuBrickGrid, GpuContext,
    GpuRay, GpuWorkspace, WgpuError, CANOPY_NEIGHBORS_WGSL, DDA_RAYCAST_WGSL, SHADER_MODULES,
    SPRAY_PENETRATION_WGSL, SVF_HEMISPHERE_WGSL, VOXELIZE_WGSL,
};

#[test]
fn all_wgsl_modules_parse_and_validate_with_baseline_capabilities() {
    assert_eq!(SHADER_MODULES.len(), 5);
    for &(expected_name, expected_src) in &[
        ("dda_raycast.wgsl", DDA_RAYCAST_WGSL),
        ("svf_hemisphere.wgsl", SVF_HEMISPHERE_WGSL),
        ("voxelize.wgsl", VOXELIZE_WGSL),
        ("canopy_neighbors.wgsl", CANOPY_NEIGHBORS_WGSL),
        ("spray_penetration.wgsl", SPRAY_PENETRATION_WGSL),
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
        let storage_bindings = module
            .global_variables
            .iter()
            .filter(|(_, gv)| matches!(gv.space, naga::AddressSpace::Storage { .. }))
            .count();
        assert!(
            storage_bindings <= 6,
            "{name} uses {storage_bindings} storage buffers (must be <= 6 for baseline WebGPU)"
        );
        let mut layouter = naga::proc::Layouter::default();
        layouter
            .update(module.to_ctx())
            .unwrap_or_else(|err| panic!("layout failed for {name}: {err}"));
        let workgroup_bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(_, gv)| matches!(gv.space, naga::AddressSpace::WorkGroup))
            .map(|(_, gv)| layouter[gv.ty].size)
            .sum();
        assert!(
            workgroup_bytes <= 4096,
            "{name} uses {workgroup_bytes} B workgroup memory (must be <= 4096 B)"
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
        Err(WgpuError::NoAdapter) => {
            eprintln!("[skip] {test_name}: no wgpu adapter available");
            None
        }
        Err(err) => panic!("{test_name}: unexpected wgpu initialization error: {err}"),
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
        pts.push([
            10.5 * voxel_size,
            1.5 * voxel_size,
            (iz as f32 + 0.5) * voxel_size,
        ]);
        pts.push([
            11.5 * voxel_size,
            1.5 * voxel_size,
            (iz as f32 + 0.5) * voxel_size,
        ]);
    }
    // Asymmetric slab C in brick (0, 2, 0)
    for ix in 1..5 {
        for iy in 17..20 {
            pts.push([
                (ix as f32 + 0.5) * voxel_size,
                (iy as f32 + 0.5) * voxel_size,
                2.5 * voxel_size,
            ]);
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
    assert!(
        hit_count >= 8,
        "expected multiple ray hits, got {hit_count}"
    );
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
    let gpu_wall_svf = gpu_wall
        .compute_svf_batch(&ctx, &wall_origins, 512)
        .unwrap();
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

    // 5. High ray count (n_rays = 6000, covering i = 5363) verifies zero golden-angle drift.
    let hi_origin = [0.35_f32, -0.25, 1.1];
    let gpu_hi_svf = gpu_crown
        .compute_svf_batch(&ctx, &[hi_origin], 6_000)
        .unwrap()[0];
    let cpu_hi_svf = compute_svf(&crown_grid, hi_origin, 6_000);
    assert!(
        (gpu_hi_svf - cpu_hi_svf).abs() < 1e-3,
        "high-ray-count SVF mismatch (n_rays=6000): gpu={gpu_hi_svf}, cpu={cpu_hi_svf}"
    );
    // 6. Non-multiple-of-64 ray counts (including < 64) verify workgroup tree reduction.
    for n_rays in [1u32, 17, 63, 64, 65] {
        let gpu_vals = gpu_crown
            .compute_svf_batch(&ctx, &crown_origins, n_rays)
            .unwrap();
        for (&o, &g) in crown_origins.iter().zip(gpu_vals.iter()) {
            let c = compute_svf(&crown_grid, o, n_rays as usize);
            assert!(
                (g - c).abs() < 1e-3,
                "SVF mismatch (n_rays={n_rays}) at {o:?}: gpu={g}, cpu={c}"
            );
        }
    }

    // 7. Adapter info is populated cleanly for CLI benchmark reporting.
    let info = ctx.adapter_info();
    assert!(!info.name.is_empty(), "adapter name must be non-empty");
    assert!(
        !info.backend.is_empty(),
        "adapter backend must be non-empty"
    );
    assert!(
        !info.device_type.is_empty(),
        "adapter device_type must be non-empty"
    );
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

#[test]
fn gpu_spray_penetration_matches_cpu() {
    let Some(ctx) = try_gpu_context("gpu_spray_penetration_matches_cpu") else {
        return;
    };

    // 1. Empty grid -> unobstructed exit_transmission == 1.0, interception == 0.0
    let empty_grid = SparseBrickGrid::empty([0.0, 0.0, 0.0], 0.1).unwrap();
    let gpu_empty = GpuBrickGrid::upload(&ctx, &empty_grid).unwrap();
    let empty_cfg = NozzleConfig::default();
    let cpu_empty = compute_spray_penetration(&empty_grid, &empty_cfg);
    let gpu_empty_res = gpu_empty
        .compute_spray_penetration(&ctx, &empty_cfg)
        .unwrap();
    assert_eq!(gpu_empty_res.rays_cast, cpu_empty.rays_cast);
    assert!((gpu_empty_res.hit_fraction - cpu_empty.hit_fraction).abs() < 1e-6);
    assert!((gpu_empty_res.exit_transmission - 1.0).abs() < 1e-6);
    assert!(gpu_empty_res.interception_ratio.abs() < 1e-6);

    // 2. Solid vertical canopy wall slab across multiple bricks
    let vs = 0.1_f32;
    let mut slab_pts = Vec::new();
    for ix in -8..8 {
        for iy in 2..6 {
            for iz in 2..22 {
                slab_pts.push([
                    (ix as f32 + 0.5) * vs,
                    (iy as f32 + 0.5) * vs,
                    (iz as f32 + 0.5) * vs,
                ]);
            }
        }
    }
    let slab_grid =
        SparseBrickGrid::from_points_with_origin(&slab_pts, [0.0, 0.0, 0.0], vs).unwrap();
    let gpu_slab = GpuBrickGrid::upload(&ctx, &slab_grid).unwrap();

    for cfg in [
        NozzleConfig {
            origin_m: [0.0, -1.0, 1.2],
            aim_dir: [0.0, 1.0, 0.0],
            fan_half_angle_rad: std::f32::consts::FRAC_PI_6,
            n_rays: 1,
            max_dist_m: 4.0,
            extinction_coeff: 2.0,
        },
        NozzleConfig {
            origin_m: [0.0, -1.0, 1.2],
            aim_dir: [0.0, 1.0, 0.0],
            fan_half_angle_rad: std::f32::consts::FRAC_PI_4,
            n_rays: 129,
            max_dist_m: 4.0,
            extinction_coeff: 1.8,
        },
        // Aim nearly vertically (+Z) to exercise the alternate ref_up = [1, 0, 0] basis path
        NozzleConfig {
            origin_m: [0.0, 0.35, -0.5],
            aim_dir: [0.0, 0.0, 1.0],
            fan_half_angle_rad: 0.35,
            n_rays: 64,
            max_dist_m: 4.0,
            extinction_coeff: 1.2,
        },
    ] {
        let cpu = compute_spray_penetration(&slab_grid, &cfg);
        let gpu = gpu_slab.compute_spray_penetration(&ctx, &cfg).unwrap();
        assert_eq!(gpu.rays_cast, cpu.rays_cast);
        assert!(
            (gpu.hit_fraction - cpu.hit_fraction).abs() < 1e-4,
            "slab hit_fraction mismatch: gpu={}, cpu={}",
            gpu.hit_fraction,
            cpu.hit_fraction
        );
        assert!(
            (gpu.mean_first_hit_m - cpu.mean_first_hit_m).abs() < 1e-3,
            "slab mean_first_hit_m mismatch: gpu={}, cpu={}",
            gpu.mean_first_hit_m,
            cpu.mean_first_hit_m
        );
        assert!(
            (gpu.mean_optical_depth_m - cpu.mean_optical_depth_m).abs() < 1e-3,
            "slab mean_optical_depth_m mismatch: gpu={}, cpu={}",
            gpu.mean_optical_depth_m,
            cpu.mean_optical_depth_m
        );
        assert!(
            (gpu.exit_transmission - cpu.exit_transmission).abs() < 1e-3,
            "slab exit_transmission mismatch: gpu={}, cpu={}",
            gpu.exit_transmission,
            cpu.exit_transmission
        );
        assert!(
            (gpu.interception_ratio - cpu.interception_ratio).abs() < 1e-3,
            "slab interception_ratio mismatch: gpu={}, cpu={}",
            gpu.interception_ratio,
            cpu.interception_ratio
        );
    }

    // 3. Synthetic porous crown (exercises sparse gaps, 1-bit occ_words skips, and multi-brick depth)
    let crown = generate_porous_crown(&SyntheticTreeConfig {
        seed: 0x5350_5241_5900_0001,
        point_count: 14_000,
        ..SyntheticTreeConfig::default()
    });
    let crown_grid = SparseBrickGrid::from_points(&crown.points, 0.05).unwrap();
    let gpu_crown = GpuBrickGrid::upload(&ctx, &crown_grid).unwrap();

    for cfg in [
        NozzleConfig {
            origin_m: [0.0, -1.6, 1.4],
            aim_dir: [0.0, 1.0, 0.0],
            fan_half_angle_rad: std::f32::consts::FRAC_PI_6,
            n_rays: 128,
            max_dist_m: 4.5,
            extinction_coeff: 1.8,
        },
        NozzleConfig {
            origin_m: [1.5, 0.2, 1.6],
            aim_dir: [-1.0, -0.1, 0.05],
            fan_half_angle_rad: 0.6,
            n_rays: 256,
            max_dist_m: 5.0,
            extinction_coeff: 2.4,
        },
    ] {
        let cpu = compute_spray_penetration(&crown_grid, &cfg);
        let gpu = gpu_crown.compute_spray_penetration(&ctx, &cfg).unwrap();
        assert_eq!(gpu.rays_cast, cpu.rays_cast);
        assert!(
            (gpu.hit_fraction - cpu.hit_fraction).abs() < 1e-2,
            "crown hit_fraction mismatch: gpu={}, cpu={}",
            gpu.hit_fraction,
            cpu.hit_fraction
        );
        assert!(
            (gpu.mean_first_hit_m - cpu.mean_first_hit_m).abs() < 2e-2,
            "crown mean_first_hit_m mismatch: gpu={}, cpu={}",
            gpu.mean_first_hit_m,
            cpu.mean_first_hit_m
        );
        assert!(
            (gpu.mean_optical_depth_m - cpu.mean_optical_depth_m).abs() < 2e-2,
            "crown mean_optical_depth_m mismatch: gpu={}, cpu={}",
            gpu.mean_optical_depth_m,
            cpu.mean_optical_depth_m
        );
        assert!(
            (gpu.exit_transmission - cpu.exit_transmission).abs() < 1e-2,
            "crown exit_transmission mismatch: gpu={}, cpu={}",
            gpu.exit_transmission,
            cpu.exit_transmission
        );
        assert!(
            (gpu.interception_ratio - cpu.interception_ratio).abs() < 1e-2,
            "crown interception_ratio mismatch: gpu={}, cpu={}",
            gpu.interception_ratio,
            cpu.interception_ratio
        );
        assert!(cpu.hit_fraction > 0.1, "expected crown hits");
    }
}

#[test]
fn gpu_workspace_reuse_across_sizes_matches_cpu() {
    let Some(ctx) = try_gpu_context("gpu_workspace_reuse_across_sizes_matches_cpu") else {
        return;
    };

    let crown_a = generate_porous_crown(&SyntheticTreeConfig {
        seed: 0x5753_5F41_0000_0001,
        point_count: 8_000,
        ..SyntheticTreeConfig::default()
    });
    let grid_a = SparseBrickGrid::from_points(&crown_a.points, 0.05).unwrap();
    let gpu_a = GpuBrickGrid::upload(&ctx, &grid_a).unwrap();

    let crown_b = generate_porous_crown(&SyntheticTreeConfig {
        seed: 0x5753_5F42_0000_0002,
        point_count: 6_000,
        ..SyntheticTreeConfig::default()
    });
    let grid_b = SparseBrickGrid::from_points(&crown_b.points, 0.05).unwrap();
    let gpu_b = GpuBrickGrid::upload(&ctx, &grid_b).unwrap();

    let mut ws = GpuWorkspace::new();

    // 1. DDA raycast: small -> grow -> shrink (zero realloc & zero bind-group rebuild!) -> switch grid.
    let make_rays = |seed: u64, n: usize| -> Vec<GpuRay> {
        let mut rng = SplitMix64::new(seed);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let ox = rng.next_signed_f32() * 1.4;
            let oy = rng.next_signed_f32() * 1.4;
            let oz = 0.4 + rng.next_f32() * 2.2;
            let dx = rng.next_signed_f32();
            let dy = rng.next_signed_f32();
            let dz = rng.next_signed_f32();
            if dx * dx + dy * dy + dz * dz > 1e-4 {
                out.push(GpuRay::new([ox, oy, oz], [dx, dy, dz], 5.0));
            }
        }
        out
    };

    let rays_small = make_rays(0x11, 16);
    let rays_large = make_rays(0x22, 200);
    let rays_shrunk = make_rays(0x33, 12);

    let hits_small = gpu_a
        .raycast_batch_with(&ctx, &rays_small, &mut ws)
        .unwrap();
    assert_eq!(hits_small.len(), rays_small.len());
    let cap_small = ws.raycast_capacity();
    assert!(cap_small >= rays_small.len());

    let hits_large = gpu_a
        .raycast_batch_with(&ctx, &rays_large, &mut ws)
        .unwrap();
    assert_eq!(hits_large.len(), rays_large.len());
    let cap_large = ws.raycast_capacity();
    assert!(cap_large >= rays_large.len());
    let allocs_after_large = ws.allocation_count();
    let bgs_after_large = ws.bind_group_rebuilds();

    // Shrinking batch on same grid must NOT reallocate buffers or rebuild bind group!
    let hits_shrunk = gpu_a
        .raycast_batch_with(&ctx, &rays_shrunk, &mut ws)
        .unwrap();
    assert_eq!(hits_shrunk.len(), rays_shrunk.len());
    assert_eq!(ws.allocation_count(), allocs_after_large);
    assert_eq!(ws.bind_group_rebuilds(), bgs_after_large);

    for (i, (ray, ghit)) in rays_shrunk.iter().zip(hits_shrunk.iter()).enumerate() {
        let chit = raycast_dda(&grid_a, ray.origin, ray.dir, ray.max_dist_m);
        match (chit, ghit.to_ray_hit()) {
            (None, None) => {}
            (Some(c), Some(g)) => {
                assert_eq!(g.voxel, c.voxel, "shrunk ray {i} voxel mismatch");
                assert_eq!(g.normal, c.normal, "shrunk ray {i} normal mismatch");
                assert!((g.distance_m - c.distance_m).abs() < 1e-5);
            }
            (c, g) => panic!("shrunk ray {i} hit/miss mismatch: cpu={c:?}, gpu={g:?}"),
        }
    }

    // Switching to grid_b reuses buffers (0 buffer allocations) and rebuilds bind group once.
    let hits_b = gpu_b
        .raycast_batch_with(&ctx, &rays_shrunk, &mut ws)
        .unwrap();
    assert_eq!(ws.allocation_count(), allocs_after_large);
    assert_eq!(ws.bind_group_rebuilds(), bgs_after_large + 1);
    for (i, (ray, ghit)) in rays_shrunk.iter().zip(hits_b.iter()).enumerate() {
        let chit = raycast_dda(&grid_b, ray.origin, ray.dir, ray.max_dist_m);
        assert_eq!(
            ghit.to_ray_hit().map(|h| h.voxel),
            chit.map(|h| h.voxel),
            "grid_b ray {i} mismatch"
        );
    }

    // Zero-readback `encode_raycast_into` reuses existing grid_b buffers and bind group!
    let allocs_before_enc = ws.allocation_count();
    let bgs_before_enc = ws.bind_group_rebuilds();
    let mut enc = ctx
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-encode-raycast-into"),
        });
    gpu_b
        .encode_raycast_into(&ctx, &mut enc, &rays_shrunk, &mut ws)
        .unwrap();
    ctx.queue().submit(Some(enc.finish()));
    ctx.device().poll(wgpu::Maintain::Wait);
    assert!(ws.hits_buffer().is_some());
    assert_eq!(ws.allocation_count(), allocs_before_enc);
    assert_eq!(ws.bind_group_rebuilds(), bgs_before_enc);

    // 2. SVF: grow then shrink with zero reallocations on shrink.
    let svf_large_origins = [
        [0.0, 0.0, 0.5],
        [0.0, 0.0, 1.2],
        [0.3, -0.2, 1.0],
        [-0.3, 0.25, 1.5],
        [0.2, 0.2, 2.0],
        [0.0, 0.0, 3.0],
    ];
    let svf_large = gpu_a
        .compute_svf_batch_with(&ctx, &svf_large_origins, 128, &mut ws)
        .unwrap();
    assert_eq!(svf_large.len(), svf_large_origins.len());
    let allocs_svf = ws.allocation_count();
    let bgs_svf = ws.bind_group_rebuilds();

    let svf_small_origins = [[0.15, -0.1, 1.3], [-0.25, 0.1, 2.1]];
    let svf_small = gpu_a
        .compute_svf_batch_with(&ctx, &svf_small_origins, 128, &mut ws)
        .unwrap();
    assert_eq!(ws.allocation_count(), allocs_svf);
    assert_eq!(ws.bind_group_rebuilds(), bgs_svf);
    for (&o, &g) in svf_small_origins.iter().zip(svf_small.iter()) {
        let c = compute_svf(&grid_a, o, 128);
        assert!((g - c).abs() < 1e-3, "SVF reuse mismatch: gpu={g}, cpu={c}");
    }

    // 3. Spray penetration: grow then shrink with zero reallocations on shrink.
    let spray_cfg_large = NozzleConfig {
        origin_m: [0.0, -1.6, 1.4],
        aim_dir: [0.0, 1.0, 0.0],
        fan_half_angle_rad: 0.5,
        n_rays: 192,
        max_dist_m: 4.5,
        extinction_coeff: 1.8,
    };
    let sp_large = gpu_a
        .compute_spray_penetration_with(&ctx, &spray_cfg_large, &mut ws)
        .unwrap();
    let sp_large_cpu = compute_spray_penetration(&grid_a, &spray_cfg_large);
    assert!((sp_large.exit_transmission - sp_large_cpu.exit_transmission).abs() < 1e-2);
    let allocs_spray = ws.allocation_count();
    let bgs_spray = ws.bind_group_rebuilds();

    let spray_cfg_small = NozzleConfig {
        n_rays: 48,
        ..spray_cfg_large
    };
    let sp_small = gpu_a
        .compute_spray_penetration_with(&ctx, &spray_cfg_small, &mut ws)
        .unwrap();
    let sp_small_cpu = compute_spray_penetration(&grid_a, &spray_cfg_small);
    assert_eq!(ws.allocation_count(), allocs_spray);
    assert_eq!(ws.bind_group_rebuilds(), bgs_spray);
    assert_eq!(sp_small.rays_cast, 48);
    assert!((sp_small.exit_transmission - sp_small_cpu.exit_transmission).abs() < 1e-2);
    assert!((sp_small.hit_fraction - sp_small_cpu.hit_fraction).abs() < 1e-2);

    // 4. Voxelize: large dense brick volume -> shrunk disjoint volume (must NOT leak stale bits!).
    let origin = [0.0_f32, 0.0, 0.0];
    let vs = 0.0625_f32;
    let mut pts_big = Vec::new();
    for ix in 0..24 {
        for iy in 0..16 {
            pts_big.push([(ix as f32 + 0.5) * vs, (iy as f32 + 0.5) * vs, 0.5 * vs]);
        }
    }
    let big_bricks = voxelize_points_with(&ctx, &pts_big, origin, vs, [3, 2, 2], &mut ws).unwrap();
    assert_eq!(big_bricks.len(), 12);
    let allocs_vox = ws.allocation_count();
    let bgs_vox = ws.bind_group_rebuilds();

    // Disjoint single point in brick (1, 0, 0) at lz = 5 (never touched by pts_big at lz = 0!)
    let pts_small = vec![[10.5 * vs, 3.5 * vs, 5.5 * vs]];
    let small_bricks =
        voxelize_points_with(&ctx, &pts_small, origin, vs, [2, 1, 1], &mut ws).unwrap();
    assert_eq!(ws.allocation_count(), allocs_vox);
    assert_eq!(ws.bind_group_rebuilds(), bgs_vox);
    assert_eq!(small_bricks.len(), 2);

    let cpu_small_grid = SparseBrickGrid::from_points_with_origin(&pts_small, origin, vs).unwrap();
    for bx in 0..2u32 {
        let expected = cpu_small_grid
            .get_brick(BrickCoord::new(bx as i16, 0, 0))
            .copied()
            .unwrap_or(Brick64::EMPTY);
        assert_eq!(
            small_bricks[bx as usize].slices, expected.slices,
            "voxelize workspace leaked stale bits in brick ({bx}, 0, 0)"
        );
    }

    // 5. Voxel stats reuse across grid_a and grid_b.
    let stats_a = gpu_a.compute_voxel_stats_with(&ctx, &mut ws).unwrap();
    let (occ_a, intr_a, bnd_a) = cpu_count_voxel_stats(&grid_a);
    assert_eq!(
        (stats_a.occupied, stats_a.interior, stats_a.boundary),
        (occ_a, intr_a, bnd_a)
    );
    let allocs_stats = ws.allocation_count();

    let stats_b = gpu_b.compute_voxel_stats_with(&ctx, &mut ws).unwrap();
    let (occ_b, intr_b, bnd_b) = cpu_count_voxel_stats(&grid_b);
    assert_eq!(ws.allocation_count(), allocs_stats);
    assert_eq!(
        (stats_b.occupied, stats_b.interior, stats_b.boundary),
        (occ_b, intr_b, bnd_b)
    );
}

#[test]
fn svf_golden_angle_fixed_point_stays_sub_microradian() {
    // Mirrors `svf_hemisphere.wgsl` constants and fractional turn reduction.
    const GOLDEN_TURN_U32: u32 = 0x61C8_8646;
    const INV_TWO_POW_32: f32 = 2.328_306_4e-10;
    const GOLDEN_TURN_REM: f32 = 1.170_601_4e-10;
    const TAU32: f32 = std::f32::consts::TAU;

    let golden_frac_f64 = (3.0_f64 - 5.0_f64.sqrt()) * 0.5;
    let tau64 = std::f64::consts::TAU;
    let mut max_err = 0.0_f64;

    for i in (0u32..=65_535).chain([100_000, 500_000, 1_000_000]) {
        let turn_hi = (i.wrapping_mul(GOLDEN_TURN_U32) as f32) * INV_TWO_POW_32;
        let frac = (turn_hi + (i as f32) * GOLDEN_TURN_REM).fract();
        let phi = f64::from(frac * TAU32);
        let expected = ((f64::from(i) * golden_frac_f64).fract()) * tau64;
        let mut diff = (phi - expected).abs() % tau64;
        if diff > std::f64::consts::PI {
            diff = tau64 - diff;
        }
        if diff > max_err {
            max_err = diff;
        }
    }
    assert!(
        max_err < 1e-5,
        "golden angle drift exceeded 1e-5 rad: max_err={max_err:.3e}"
    );
}

#[test]
fn gpu_dda_empty_z_slice_skip_and_large_coords_match_cpu() {
    let Some(ctx) = try_gpu_context("gpu_dda_empty_z_slice_skip_and_large_coords_match_cpu") else {
        return;
    };

    // Counterexample 1: 1 m voxels, origin (0.5, 0.5, 0.5), dir +Z, max_dist = 0.5,
    // occupied (0, 0, 1) with and without unrelated (7, 7, 0) (triggers empty Z-slice skip
    // when (7, 7, 0) is absent vs normal stepping when present).
    let pts_skip = [[0.5_f32, 0.5, 1.5]];
    let pts_noskip = [[0.5_f32, 0.5, 1.5], [7.5, 7.5, 0.5]];
    let grid_skip =
        SparseBrickGrid::from_points_with_origin(&pts_skip, [0.0, 0.0, 0.0], 1.0).unwrap();
    let grid_noskip =
        SparseBrickGrid::from_points_with_origin(&pts_noskip, [0.0, 0.0, 0.0], 1.0).unwrap();
    let gpu_skip = GpuBrickGrid::upload(&ctx, &grid_skip).unwrap();
    let gpu_noskip = GpuBrickGrid::upload(&ctx, &grid_noskip).unwrap();

    let ray_z = GpuRay::new([0.5, 0.5, 0.5], [0.0, 0.0, 1.0], 0.5);
    // Large finite coordinates where f32 `t_max_vx + t_delta_vx == t_max_vx` must terminate cleanly.
    let ray_large = GpuRay::new([-33_554_436.0, 0.5, -25_165_830.0], [0.8, 0.0, 0.6], 1.0e8);
    let batch = [ray_z, ray_large];

    let hits_skip = gpu_skip.raycast_batch(&ctx, &batch).unwrap();
    let hits_noskip = gpu_noskip.raycast_batch(&ctx, &batch).unwrap();

    let g_skip = hits_skip[0]
        .to_ray_hit()
        .expect("empty-Z-slice skip must still hit (0, 0, 1) at exact max_dist = 0.5");
    let g_noskip = hits_noskip[0]
        .to_ray_hit()
        .expect("non-skip grid must hit (0, 0, 1) at exact max_dist = 0.5");
    let c_skip = raycast_dda(&grid_skip, ray_z.origin, ray_z.dir, ray_z.max_dist_m)
        .expect("CPU empty-Z-slice skip must hit (0, 0, 1)");
    let c_noskip = raycast_dda(&grid_noskip, ray_z.origin, ray_z.dir, ray_z.max_dist_m)
        .expect("CPU non-skip must hit (0, 0, 1)");

    assert_eq!(g_skip.voxel, [0, 0, 1]);
    assert_eq!(g_skip.normal, [0, 0, -1]);
    assert!((g_skip.distance_m - 0.5).abs() < 1e-5);
    assert_eq!(g_skip.voxel, g_noskip.voxel);
    assert_eq!(g_skip.normal, g_noskip.normal);
    assert_eq!(g_skip.voxel, c_skip.voxel);
    assert_eq!(g_noskip.voxel, c_noskip.voxel);

    // Counterexample 2: exact diagonal tie (`t_max_vx == t_max_vz`) through empty Z-slice 0.
    let pts_tie_skip = [[3.5_f32, 3.5, 1.5], [4.5, 3.5, 1.5]];
    let pts_tie_noskip = [[3.5_f32, 3.5, 1.5], [4.5, 3.5, 1.5], [7.5, 7.5, 0.5]];
    let grid_tie_skip =
        SparseBrickGrid::from_points_with_origin(&pts_tie_skip, [0.0, 0.0, 0.0], 1.0).unwrap();
    let grid_tie_noskip =
        SparseBrickGrid::from_points_with_origin(&pts_tie_noskip, [0.0, 0.0, 0.0], 1.0).unwrap();
    let gpu_tie_skip = GpuBrickGrid::upload(&ctx, &grid_tie_skip).unwrap();
    let gpu_tie_noskip = GpuBrickGrid::upload(&ctx, &grid_tie_noskip).unwrap();

    let ray_tie = GpuRay::new([3.5, 3.5, 0.5], [1.0, 0.0, 1.0], 5.0);
    let hit_tie_skip = gpu_tie_skip.raycast_batch(&ctx, &[ray_tie]).unwrap()[0]
        .to_ray_hit()
        .expect("tie skip hit");
    let hit_tie_noskip = gpu_tie_noskip.raycast_batch(&ctx, &[ray_tie]).unwrap()[0]
        .to_ray_hit()
        .expect("tie non-skip hit");
    let cpu_tie_skip = raycast_dda(
        &grid_tie_skip,
        ray_tie.origin,
        ray_tie.dir,
        ray_tie.max_dist_m,
    )
    .expect("CPU tie skip hit");
    let cpu_tie_noskip = raycast_dda(
        &grid_tie_noskip,
        ray_tie.origin,
        ray_tie.dir,
        ray_tie.max_dist_m,
    )
    .expect("CPU tie non-skip hit");

    assert_eq!(hit_tie_skip.voxel, hit_tie_noskip.voxel);
    assert_eq!(hit_tie_skip.normal, hit_tie_noskip.normal);
    assert_eq!(hit_tie_skip.voxel, cpu_tie_skip.voxel);
    assert_eq!(hit_tie_noskip.voxel, cpu_tie_noskip.voxel);
}

#[test]
fn gpu_dda_svf_spray_reject_non_finite_without_hang() {
    let Some(ctx) = try_gpu_context("gpu_dda_svf_spray_reject_non_finite_without_hang") else {
        return;
    };

    let pts = [[0.5_f32, 0.5, 0.5], [0.5, 0.5, 1.5]];
    let grid = SparseBrickGrid::from_points_with_origin(&pts, [0.0, 0.0, 0.0], 1.0).unwrap();
    let gpu_grid = GpuBrickGrid::upload(&ctx, &grid).unwrap();

    let rays = [
        GpuRay::new([f32::NAN, 0.5, 0.5], [1.0, 0.0, 0.0], 5.0),
        GpuRay::new([f32::INFINITY, 0.5, 0.5], [-1.0, 0.0, 0.0], 5.0),
        GpuRay::new([f32::NEG_INFINITY, 0.5, 0.5], [1.0, 0.0, 0.0], 5.0),
        GpuRay::new([-1.0, 0.5, 0.5], [f32::NAN, 0.0, 0.0], 5.0),
        GpuRay::new([-1.0, 0.5, 0.5], [f32::INFINITY, 0.0, 0.0], 5.0),
        GpuRay::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], f32::NAN),
        GpuRay::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], f32::INFINITY),
        GpuRay::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], 0.0),
        GpuRay::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], -2.0),
        GpuRay::new([-1.0, 0.5, 0.5], [0.0, 0.0, 0.0], 5.0),
        // Control valid hit in the same dispatch to prove clean completion.
        GpuRay::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], 5.0),
    ];

    let hits = gpu_grid.raycast_batch(&ctx, &rays).unwrap();
    for (i, h) in hits[..rays.len() - 1].iter().enumerate() {
        assert_eq!(h.hit, 0, "invalid ray {i} must return miss (hit == 0)");
    }
    let valid_hit = hits
        .last()
        .unwrap()
        .to_ray_hit()
        .expect("control ray must hit (0, 0, 0)");
    assert_eq!(valid_hit.voxel, [0, 0, 0]);

    // SVF non-finite origins and n_rays == 0 return 0.0 cleanly (matching CPU);
    // finite origin overflowing voxel-space `ro` returns 1.0 (unobstructed sky, matching CPU).
    let svf_vals = gpu_grid
        .compute_svf_batch(
            &ctx,
            &[
                [f32::NAN, 0.5, 0.5],
                [f32::INFINITY, 0.5, 0.5],
                [0.5, f32::NEG_INFINITY, 0.5],
                [0.5, 0.5, 5.0],
                [f32::MAX, 0.0, 0.0],
            ],
            64,
        )
        .unwrap();
    assert_eq!(svf_vals[0], 0.0);
    assert_eq!(svf_vals[1], 0.0);
    assert_eq!(svf_vals[2], 0.0);
    assert!((svf_vals[3] - 1.0).abs() < 1e-6);
    assert_eq!(
        svf_vals[4],
        compute_svf(&grid, [f32::MAX, 0.0, 0.0], 64),
        "finite origin far from canopy must match CPU (1.0)"
    );
    assert!((svf_vals[4] - 1.0).abs() < 1e-6);

    // Explicitly trigger `ro` overflow on a 0.5 m grid (`inv_voxel_size = 2.0`, `f32::MAX * 2 = +inf`).
    let half_grid = SparseBrickGrid::from_points_with_origin(&pts, [0.0, 0.0, 0.0], 0.5).unwrap();
    let half_gpu = GpuBrickGrid::upload(&ctx, &half_grid).unwrap();
    let svf_overflow = half_gpu
        .compute_svf_batch(&ctx, &[[f32::MAX, 0.0, 0.0]], 64)
        .unwrap();
    assert_eq!(
        svf_overflow[0],
        compute_svf(&half_grid, [f32::MAX, 0.0, 0.0], 64),
        "finite origin overflowing ro on 0.5 m grid must match CPU (1.0)"
    );
    assert!((svf_overflow[0] - 1.0).abs() < 1e-6);

    let svf_zero_rays = gpu_grid
        .compute_svf_batch(&ctx, &[[0.5, 0.5, 5.0]], 0)
        .unwrap();
    assert_eq!(svf_zero_rays[0], 0.0);

    // Spray non-finite configs return default (matching CPU) without hanging.
    let nan_origin_cfg = NozzleConfig {
        origin_m: [f32::NAN, 0.0, 0.5],
        aim_dir: [1.0, 0.0, 0.0],
        fan_half_angle_rad: 0.2,
        n_rays: 16,
        max_dist_m: 4.0,
        extinction_coeff: 1.5,
    };
    let sp_nan = gpu_grid
        .compute_spray_penetration(&ctx, &nan_origin_cfg)
        .unwrap();
    let sp_nan_cpu = compute_spray_penetration(&grid, &nan_origin_cfg);
    assert_eq!(sp_nan.rays_cast, sp_nan_cpu.rays_cast);
    assert_eq!(sp_nan.rays_cast, 0);
    assert_eq!(sp_nan.hit_fraction, 0.0);
    assert_eq!(sp_nan.exit_transmission, 0.0);

    let nan_dist_cfg = NozzleConfig {
        origin_m: [-1.0, 0.5, 0.5],
        max_dist_m: f32::NAN,
        ..nan_origin_cfg
    };
    let sp_nan_dist = gpu_grid
        .compute_spray_penetration(&ctx, &nan_dist_cfg)
        .unwrap();
    assert_eq!(sp_nan_dist.rays_cast, 0);
}

#[test]
fn gpu_voxelize_decimal_boundaries_and_non_finite_rejection() {
    let Some(ctx) = try_gpu_context("gpu_voxelize_decimal_boundaries_and_non_finite_rejection")
    else {
        return;
    };

    // Non-finite point rejection across all host entry points.
    let mut ws = GpuWorkspace::new();
    for bad_pt in [
        [f32::NAN, 0.5, 0.5],
        [0.5, f32::INFINITY, 0.5],
        [0.5, 0.5, f32::NEG_INFINITY],
    ] {
        let pts = [[0.15_f32, 0.15, 0.15], bad_pt];
        assert!(matches!(
            voxelize_points_gpu(&ctx, &pts, [0.0, 0.0, 0.0], 0.1, [2, 2, 2]),
            Err(WgpuError::InvalidInput(_))
        ));
        assert!(matches!(
            voxelize_points_with(&ctx, &pts, [0.0, 0.0, 0.0], 0.1, [2, 2, 2], &mut ws),
            Err(WgpuError::InvalidInput(_))
        ));
        let mut enc = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test-vox-non-finite"),
            });
        assert!(matches!(
            encode_voxelize_into(
                &ctx,
                &mut enc,
                &pts,
                [0.0, 0.0, 0.0],
                0.1,
                [2, 2, 2],
                &mut ws
            ),
            Err(WgpuError::InvalidInput(_))
        ));
    }

    // Decimal boundary parity against CPU `f64` voxelization, explicitly including
    // `x = 0.5, voxel_size_m = 0.1`, `x = 0.169, voxel_size_m = 0.169`, and other non-dyadic multiples.
    for &(origin, vs) in &[
        ([0.0_f32, 0.0, 0.0], 0.1_f32),
        ([0.0_f32, 0.0, 0.0], 0.05_f32),
        ([0.0_f32, 0.0, 0.0], 0.169_f32),
        ([0.0_f32, 0.0, 0.0], 0.2_f32),
        ([-0.3_f32, 0.1, -0.2], 0.1_f32),
        ([-0.3_f32, 0.1, -0.2], 0.15_f32),
    ] {
        let lut_dims = [3u32, 2, 2];
        let mut pts = vec![
            [origin[0] + 0.5, origin[1] + 0.5, origin[2] + 0.5],
            [origin[0] + 1.0, origin[1] + 0.7, origin[2] + 0.9],
            [origin[0] + 1.3, origin[1] + 1.4, origin[2] + 1.5],
        ];
        for k in 0..20 {
            let kf = k as f32;
            pts.push([
                origin[0] + kf * vs,
                origin[1] + (kf * 0.5) * vs,
                origin[2] + ((k % 12) as f32) * vs,
            ]);
        }

        let cpu_grid = SparseBrickGrid::from_points_with_origin(&pts, origin, vs).unwrap();
        let gpu_bricks = voxelize_points_with(&ctx, &pts, origin, vs, lut_dims, &mut ws).unwrap();

        let [nx, ny, nz] = lut_dims;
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
                        "decimal boundary mismatch for origin={origin:?}, vs={vs}, brick=({bx},{by},{bz})"
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_dda_empty_z_slice_skip_matches_cpu_on_corner_tie() {
    let Some(ctx) = try_gpu_context("gpu_dda_empty_z_slice_skip_matches_cpu_on_corner_tie") else {
        return;
    };

    // Regression test: at `lx=6, lz=5`, coarse `t_max_bx` can be 1 ULP smaller than `t_max_vz`;
    // WGSL must check `t_max_vz > t_exit` (not `t_brick_exit`) so it steps into `(7, 0, 6)` matching CPU.
    let grid = SparseBrickGrid::from_voxels(&[[7, 0, 6], [8, 7, 0]], [0.0, 0.0, 0.0], 1.0).unwrap();
    let gpu_grid = GpuBrickGrid::upload(&ctx, &grid).unwrap();

    let origin = [2.39_f32, 0.5, 0.39000028];
    let dir = [0.70710677_f32, 0.0, 0.70710677];
    let max_dist = 10.0_f32;

    let cpu_hit = raycast_dda(&grid, origin, dir, max_dist).expect("CPU must hit (7, 0, 6)");
    let gpu_hits = gpu_grid
        .raycast_batch(&ctx, &[GpuRay::new(origin, dir, max_dist)])
        .unwrap();
    let gpu_hit = gpu_hits[0].to_ray_hit().expect("GPU must hit (7, 0, 6)");
    assert_eq!(cpu_hit.voxel, [7, 0, 6]);
    assert_eq!(gpu_hit.voxel, cpu_hit.voxel);
    assert_eq!(gpu_hit.normal, cpu_hit.normal);
    assert!((gpu_hit.distance_m - cpu_hit.distance_m).abs() < 1e-5);
}
