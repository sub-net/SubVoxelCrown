//! Integration tests for `Brick64`, `SparseBrickGrid`, Morton ordering, and `SVC1` wire codec.

use sub_voxelcrown_core::rans::{decode_rans4, encode_rans4};
use sub_voxelcrown_core::synth::{generate_porous_crown, SyntheticTreeConfig};
use sub_voxelcrown_core::{
    crc32c, decode_svc1, decode_svc1_with_metrics, encode_svc1, encode_svc1_with_metrics,
    read_svc1_header, Brick64, BrickCoord, Error, SparseBrickGrid, Svc1Metrics,
    SVC1_FLAG_COMPRESSED_RANS, SVC1_FLAG_HAS_METRICS, SVC1_HEADER_LEN, SVC1_MAGIC,
};

fn recompute_header_crc(buf: &mut [u8]) {
    let crc = crc32c(&buf[0..44]);
    buf[44..48].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn crc32c_known_check_vector() {
    // Standard iSCSI Castagnoli check value for ASCII "123456789".
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    let mut long = vec![0u8; 1024];
    for (i, b) in long.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    let crc_a = crc32c(&long);
    let crc_b = crc32c(&long[..44]);
    // Castagnoli CRC32C of the 1024-byte pattern `b[i] = i * 37 + 11`.
    assert_eq!(crc_a, 0x43A5_56B3);
    assert_eq!(crc_b, 0x55D4_1D8C);
    assert_ne!(crc_a, crc_b);
    assert_eq!(crc32c(&long), crc_a);
}

#[test]
fn brick64_exact_bit_layout_and_asymmetric_landmarks() {
    assert_eq!(core::mem::size_of::<Brick64>(), 64);

    // Three asymmetric landmarks in right-handed Z-up: (1, 0, 0), (0, 2, 0), (0, 0, 3)
    // plus a negative-coordinate voxel (-1, -2, -3) spanning into negative brick (-1, -1, -1).
    let voxels = [[1, 0, 0], [0, 2, 0], [0, 0, 3], [-1, -2, -3]];
    let grid = SparseBrickGrid::from_voxels(&voxels, [0.0, 0.0, 0.0], 0.1).expect("build grid");

    assert_eq!(grid.brick_count(), 2);
    assert_eq!(grid.occupied_voxels(), 4);

    // Positive brick (0, 0, 0): verify exact bit positions (word = lz, bit = ly * 8 + lx).
    let b0 = grid
        .get_brick(BrickCoord::new(0, 0, 0))
        .expect("origin brick");
    assert_eq!(b0.slices[0], (1u64 << 1) | (1u64 << (2 * 8)));
    assert_eq!(b0.slices[1], 0);
    assert_eq!(b0.slices[2], 0);
    assert_eq!(b0.slices[3], 1u64 << 0);
    assert_eq!(b0.count_occupied(), 3);

    // Negative voxel (-1, -2, -3) -> brick (-1, -1, -1), local (7, 6, 5).
    let bn = grid
        .get_brick(BrickCoord::new(-1, -1, -1))
        .expect("negative brick");
    assert_eq!(bn.slices[5], 1u64 << (6 * 8 + 7));
    assert_eq!(bn.count_occupied(), 1);
    assert!(grid.is_occupied(-1, -2, -3));
    assert!(!grid.is_occupied(-1, -2, -2));

    // Verify zero-copy bricks slice & Morton-sorted coords match.
    assert_eq!(grid.bricks().len(), 2);
    assert_eq!(grid.coords().len(), 2);
    assert!(grid.coords()[0].morton_key() < grid.coords()[1].morton_key());

    // Verify occupied voxel iterator reproduces the exact set.
    let mut visited: Vec<[i32; 3]> = grid.iter_occupied_voxels().collect();
    visited.sort_unstable();
    let mut expected = voxels.to_vec();
    expected.sort_unstable();
    assert_eq!(visited, expected);
}

#[test]
fn morton_key_roundtrip_and_extremes() {
    let samples = [
        BrickCoord::new(0, 0, 0),
        BrickCoord::new(1, 0, 0),
        BrickCoord::new(0, 1, 0),
        BrickCoord::new(0, 0, 1),
        BrickCoord::new(-1, -1, -1),
        BrickCoord::new(i16::MIN, i16::MIN, i16::MIN),
        BrickCoord::new(i16::MAX, i16::MAX, i16::MAX),
        BrickCoord::new(i16::MIN, 0, i16::MAX),
        BrickCoord::new(12345, -23456, 789),
    ];
    for c in samples {
        let k = c.morton_key();
        assert!(k < (1u64 << 48));
        assert_eq!(BrickCoord::from_morton_key(k), c);
    }
    assert_eq!(
        BrickCoord::new(i16::MIN, i16::MIN, i16::MIN).morton_key(),
        0
    );
    assert_eq!(
        BrickCoord::new(i16::MAX, i16::MAX, i16::MAX).morton_key(),
        (1u64 << 48) - 1
    );
}

#[test]
fn translation_invariance_of_voxel_count() {
    let cfg = SyntheticTreeConfig {
        point_count: 5_000,
        ..SyntheticTreeConfig::default()
    };
    let crown = generate_porous_crown(&cfg);
    let g1 = SparseBrickGrid::from_points(&crown.points, 0.05).expect("g1");

    // Exact binary-representable translation preserves every bitmask identically.
    let exact_offset = [16.0_f32, -8.0_f32, 4.0_f32];
    let shifted_exact: Vec<[f32; 3]> = crown
        .points
        .iter()
        .map(|p| {
            [
                p[0] + exact_offset[0],
                p[1] + exact_offset[1],
                p[2] + exact_offset[2],
            ]
        })
        .collect();
    let g2 = SparseBrickGrid::from_points(&shifted_exact, 0.05).expect("g2");
    assert_eq!(g1.occupied_voxels(), g2.occupied_voxels());
    assert_eq!(g1.brick_count(), g2.brick_count());
    assert_eq!(g1.bricks(), g2.bricks());

    // Arbitrary metric translation of voxel centers preserves exact occupancy.
    let centers: Vec<[f32; 3]> = g1
        .iter_occupied_voxels()
        .map(|[vx, vy, vz]| g1.voxel_to_world_center(vx, vy, vz))
        .collect();
    let arb_offset = [12.35_f32, -7.80_f32, 3.15_f32];
    let shifted_arb: Vec<[f32; 3]> = centers
        .iter()
        .map(|p| {
            [
                p[0] + arb_offset[0],
                p[1] + arb_offset[1],
                p[2] + arb_offset[2],
            ]
        })
        .collect();
    let g3 = SparseBrickGrid::from_points_with_origin(
        &shifted_arb,
        [
            g1.origin_xyz_m()[0] + arb_offset[0],
            g1.origin_xyz_m()[1] + arb_offset[1],
            g1.origin_xyz_m()[2] + arb_offset[2],
        ],
        0.05,
    )
    .expect("g3");
    assert_eq!(g1.occupied_voxels(), g3.occupied_voxels());
    assert_eq!(g1.bricks(), g3.bricks());
}

#[test]
fn svc1_raw_and_compressed_roundtrip_and_footprint_gate() {
    // 25k-point porous crown at 0.05 m voxels: verify exact bit-level round-trip
    // AND compressed footprint <= 25 bytes/brick.
    let cfg = SyntheticTreeConfig::default();
    let crown = generate_porous_crown(&cfg);
    let grid = SparseBrickGrid::from_points(&crown.points, 0.05).expect("voxelize");
    assert!(grid.brick_count() >= 50, "expected >= 50 bricks");

    // Raw round-trip.
    let raw = encode_svc1(&grid, false).expect("encode raw");
    let raw_hdr = read_svc1_header(&raw).expect("read raw header");
    assert!(!raw_hdr.is_compressed());
    assert!(!raw_hdr.has_metrics());
    assert_eq!(raw_hdr.brick_count as usize, grid.brick_count());
    assert_eq!(raw_hdr.occupied_voxels, grid.occupied_voxels());
    assert_eq!(raw.len(), SVC1_HEADER_LEN + grid.brick_count() * 70);
    let dec_raw = decode_svc1(&raw).expect("decode raw");
    assert_eq!(dec_raw, grid);

    // Compressed round-trip + <= 25 bytes/brick gate.
    let comp = encode_svc1(&grid, true).expect("encode compressed");
    let comp_hdr = read_svc1_header(&comp).expect("read comp header");
    assert!(comp_hdr.is_compressed());
    let dec_comp = decode_svc1(&comp).expect("decode compressed");
    assert_eq!(dec_comp, grid);

    let bytes_per_brick = (comp.len() - SVC1_HEADER_LEN) as f64 / (grid.brick_count() as f64);
    assert!(
        bytes_per_brick <= 25.0,
        "compressed payload exceeded 25 B/brick gate: got {:.2} B/brick ({} bytes / {} bricks)",
        bytes_per_brick,
        comp.len() - SVC1_HEADER_LEN,
        grid.brick_count()
    );

    // Metrics trailer round-trip.
    let metrics = Svc1Metrics {
        voxel_volume_m3: crown.ground_truth_solid_volume_m3,
        hull_volume_m3: crown.ground_truth_hull_volume_m3,
        porosity_ratio: crown.ground_truth_porosity,
        leaf_wall_area_m2: 2.1,
        canopy_height_m: 1.7,
        crown_diameter_m: 1.5,
    };
    let with_m = encode_svc1_with_metrics(&grid, true, Some(metrics)).expect("encode with metrics");
    let (dec_m_grid, dec_m) = decode_svc1_with_metrics(&with_m).expect("decode with metrics");
    assert_eq!(dec_m_grid, grid);
    assert_eq!(dec_m, Some(metrics));
}

#[test]
fn svc1_empty_grid_roundtrip() {
    let empty = SparseBrickGrid::empty([1.0, 2.0, 3.0], 0.05).expect("empty");
    for compressed in [false, true] {
        let wire = encode_svc1(&empty, compressed).expect("encode empty");
        assert_eq!(wire.len(), SVC1_HEADER_LEN);
        let dec = decode_svc1(&wire).expect("decode empty");
        assert_eq!(dec, empty);
    }
}

#[test]
fn svc1_adversarial_rejection_suite() {
    let voxels = [[0, 0, 0], [8, 0, 0], [0, 8, 0], [0, 0, 8]];
    let grid = SparseBrickGrid::from_voxels(&voxels, [0.0, 0.0, 0.0], 0.05).expect("grid");
    let valid_raw = encode_svc1(&grid, false).expect("raw");
    let valid_comp = encode_svc1(&grid, true).expect("comp");

    // 1. Bad magic & short input.
    assert_eq!(decode_svc1(b"SV").unwrap_err(), Error::TruncatedInput);
    assert_eq!(decode_svc1(b"NOPE0000").unwrap_err(), Error::InvalidMagic);
    assert_eq!(
        decode_svc1(&valid_raw[..20]).unwrap_err(),
        Error::TruncatedInput
    );

    // 2. Corrupted header CRC32C.
    let mut bad_crc = valid_raw.clone();
    bad_crc[10] ^= 0x01;
    assert_eq!(decode_svc1(&bad_crc).unwrap_err(), Error::HeaderCrcMismatch);

    // 3. Unsupported version (with valid CRC).
    let mut bad_ver = valid_raw.clone();
    bad_ver[4] = 2;
    recompute_header_crc(&mut bad_ver);
    assert_eq!(
        decode_svc1(&bad_ver).unwrap_err(),
        Error::UnsupportedVersion(2)
    );

    // 4. Unsupported flags (with valid CRC).
    let mut bad_flags = valid_raw.clone();
    bad_flags[5] = 0x80;
    recompute_header_crc(&mut bad_flags);
    assert_eq!(
        decode_svc1(&bad_flags).unwrap_err(),
        Error::UnsupportedFlags(0x80)
    );

    // 5. Non-zero reserved field.
    let mut bad_res = valid_raw.clone();
    bad_res[6] = 1;
    recompute_header_crc(&mut bad_res);
    assert_eq!(decode_svc1(&bad_res).unwrap_err(), Error::NonZeroReserved);

    // 6. Non-positive and non-finite voxel_size_m.
    for bad_vs in [0.0f32, -0.05f32, f32::NAN, f32::INFINITY] {
        let mut buf = valid_raw.clone();
        buf[8..12].copy_from_slice(&bad_vs.to_le_bytes());
        recompute_header_crc(&mut buf);
        assert_eq!(decode_svc1(&buf).unwrap_err(), Error::InvalidVoxelSize);
    }

    // 7. Non-finite origin.
    let mut bad_orig = valid_raw.clone();
    bad_orig[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
    recompute_header_crc(&mut bad_orig);
    assert_eq!(decode_svc1(&bad_orig).unwrap_err(), Error::InvalidOrigin);

    // 8. Allocation bomb: brick_count = u32::MAX (and 1_000_000 with tiny payload).
    let mut bomb = vec![0u8; SVC1_HEADER_LEN];
    bomb[0..4].copy_from_slice(&SVC1_MAGIC);
    bomb[4] = 1;
    bomb[5] = SVC1_FLAG_COMPRESSED_RANS;
    bomb[8..12].copy_from_slice(&0.05f32.to_le_bytes());
    bomb[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    bomb[28..32].copy_from_slice(&1u32.to_le_bytes());
    recompute_header_crc(&mut bomb);
    assert_eq!(
        decode_svc1(&bomb).unwrap_err(),
        Error::AllocationLimitExceeded
    );

    // Raw mode brick_count = 100_000 on 48-byte buffer -> TruncatedInput before alloc.
    bomb[5] = 0;
    bomb[24..28].copy_from_slice(&100_000u32.to_le_bytes());
    recompute_header_crc(&mut bomb);
    assert_eq!(decode_svc1(&bomb).unwrap_err(), Error::TruncatedInput);

    // 9. Unsorted and duplicate brick coordinates in raw stream.
    let mut unsorted = valid_raw.clone();
    // Swap brick coord 0 and brick coord 1 (6 bytes each right after header).
    let c0: [u8; 6] = unsorted[48..54].try_into().unwrap();
    let c1: [u8; 6] = unsorted[54..60].try_into().unwrap();
    unsorted[48..54].copy_from_slice(&c1);
    unsorted[54..60].copy_from_slice(&c0);
    assert_eq!(
        decode_svc1(&unsorted).unwrap_err(),
        Error::UnsortedOrDuplicateBricks
    );

    let mut dup = valid_raw.clone();
    dup[54..60].copy_from_slice(&c0);
    assert_eq!(
        decode_svc1(&dup).unwrap_err(),
        Error::UnsortedOrDuplicateBricks
    );

    // 10. Mismatched occupied_voxels count.
    let mut bad_occ = valid_raw.clone();
    bad_occ[28..32].copy_from_slice(&(grid.occupied_voxels() + 1).to_le_bytes());
    recompute_header_crc(&mut bad_occ);
    assert_eq!(
        decode_svc1(&bad_occ).unwrap_err(),
        Error::OccupiedCountMismatch
    );

    // 11. Trailing bytes rejected in both raw and compressed modes.
    let mut extra_raw = valid_raw.clone();
    extra_raw.push(0xFF);
    assert_eq!(decode_svc1(&extra_raw).unwrap_err(), Error::TrailingBytes);

    let mut extra_comp = valid_comp.clone();
    extra_comp.push(0xFF);
    assert_eq!(decode_svc1(&extra_comp).unwrap_err(), Error::TrailingBytes);

    // 12. Truncated compressed stream rejected.
    assert!(decode_svc1(&valid_comp[..valid_comp.len() - 2]).is_err());

    // 13. HAS_METRICS flag without trailer bytes rejected.
    let mut missing_metrics = valid_raw.clone();
    missing_metrics[5] |= SVC1_FLAG_HAS_METRICS;
    recompute_header_crc(&mut missing_metrics);
    assert!(decode_svc1(&missing_metrics).is_err());

    // 14. Compressed memory-amplification bombs (single-symbol rANS coord stream claiming
    // huge brick_count with tiny/empty/padded mask payloads) must reject cleanly without
    // allocating huge buffers.
    let build_compressed_bomb = |brick_count: u32, occupied_voxels: u32, mask_stream: &[u8]| {
        let mut buf = vec![0u8; SVC1_HEADER_LEN];
        buf[0..4].copy_from_slice(&SVC1_MAGIC);
        buf[4] = 1;
        buf[5] = SVC1_FLAG_COMPRESSED_RANS;
        buf[8..12].copy_from_slice(&0.05f32.to_le_bytes());
        buf[24..28].copy_from_slice(&brick_count.to_le_bytes());
        buf[28..32].copy_from_slice(&occupied_voxels.to_le_bytes());
        // Valid non-inverted bbox.
        buf[32..34].copy_from_slice(&(-32768i16).to_le_bytes());
        buf[34..36].copy_from_slice(&(-32768i16).to_le_bytes());
        buf[36..38].copy_from_slice(&(-32768i16).to_le_bytes());
        buf[38..40].copy_from_slice(&32767i16.to_le_bytes());
        buf[40..42].copy_from_slice(&32767i16.to_le_bytes());
        buf[42..44].copy_from_slice(&32767i16.to_le_bytes());
        recompute_header_crc(&mut buf);

        // CODEC_MODE_CTX_BRANS (0x01)
        buf.push(0x01);
        // Single-symbol rANS4 coord substream repeating 0x01 (delta = 1 per brick).
        let uncomp_len = 6u32 + (brick_count - 1);
        let single_sym_rans = encode_rans4(&[0x01u8; 64]);
        assert_eq!(single_sym_rans.len(), 34);
        buf.push(1); // STREAM_MODE_RANS4
        buf.extend_from_slice(&uncomp_len.to_le_bytes());
        buf.extend_from_slice(&(single_sym_rans.len() as u32).to_le_bytes());
        buf.extend_from_slice(&single_sym_rans);

        buf.extend_from_slice(&(mask_stream.len() as u32).to_le_bytes());
        buf.extend_from_slice(mask_stream);
        buf
    };

    // 14a. Empty mask stream on 1.5M bricks rejected before coord/brick allocation.
    let bomb_empty_mask = build_compressed_bomb(1_500_000, 1_500_000, &[]);
    assert_eq!(
        decode_svc1(&bomb_empty_mask).unwrap_err(),
        Error::CorruptCompressedStream("brans state truncated")
    );

    // 14b. Minimal valid 4-byte rANS state claiming 1.5M bricks rejected by entropy lower bound.
    let bomb_tiny_mask = build_compressed_bomb(1_500_000, 1_500_000, &(1u32 << 16).to_le_bytes());
    assert_eq!(
        decode_svc1(&bomb_tiny_mask).unwrap_err(),
        Error::CorruptCompressedStream("mask stream too short for brick count")
    );

    // 14c. Brick count exceeding SVC1_MAX_BRICKS is rejected in header validation before allocation.
    let bomb_over_max = build_compressed_bomb(
        sub_voxelcrown_core::SVC1_MAX_BRICKS + 1,
        sub_voxelcrown_core::SVC1_MAX_BRICKS + 1,
        &(1u32 << 16).to_le_bytes(),
    );
    assert_eq!(
        decode_svc1(&bomb_over_max).unwrap_err(),
        Error::AllocationLimitExceeded
    );
}

#[test]
fn svc1_high_compression_32769_alternating_z_bricks_roundtrip() {
    // Regression test: 32,769 consecutive Morton bricks with alternating full/empty Z slices
    // compress to ~3.1 KB while decoding to ~4.26 MB (> 1,024x ratio) — must round-trip cleanly.
    let n = 32_769usize;
    let brick = Brick64 {
        slices: [u64::MAX, 0, u64::MAX, 0, u64::MAX, 0, u64::MAX, 0],
    };
    let mut coords = Vec::with_capacity(n);
    let mut bricks = Vec::with_capacity(n);
    for m in 0..n as u64 {
        coords.push(BrickCoord::from_morton_key(m));
        bricks.push(brick);
    }
    let grid = SparseBrickGrid::from_sorted_bricks([0.0, 0.0, 0.0], 0.05, coords, bricks)
        .expect("build 32,769-brick grid");
    let wire = encode_svc1(&grid, true).expect("compress 32,769-brick grid");
    let decoded = decode_svc1(&wire).expect("decode highly compressible valid SVC1 grid");
    assert_eq!(decoded.brick_count(), n);
    assert_eq!(decoded.occupied_voxels(), grid.occupied_voxels());
    assert_eq!(decoded.bricks(), grid.bricks());
}

#[test]
fn voxelization_exact_boundary_division_0169_across_all_paths() {
    // Regression test: `0.169_f32 / 0.169_f32 == 1.0_f64` must map to voxel 1, whereas
    // `0.169_f32 * (1.0_f64 / 0.169_f32)` rounds to `0.9999999999999999` (voxel 0).
    let vs = 0.169_f32;
    let pts = [
        [0.0_f32, 0.0, 0.0],
        [vs, vs, vs],
        [2.0 * vs, 4.0 * vs, 8.0 * vs],
        [3.0 * vs, 3.0 * vs, 3.0 * vs],
    ];
    let g_auto = SparseBrickGrid::from_points(&pts, vs).expect("from_points");
    let g_orig =
        SparseBrickGrid::from_points_with_origin(&pts, [0.0, 0.0, 0.0], vs).expect("with_origin");
    assert_eq!(g_auto, g_orig);
    assert_eq!(g_auto.world_to_voxel([vs, vs, vs]).unwrap(), [1, 1, 1]);
    assert!(g_auto.is_occupied(0, 0, 0));
    assert!(g_auto.is_occupied(1, 1, 1));
    assert!(g_auto.is_occupied(2, 4, 8));
    // `3.0_f32 * 0.169_f32` rounds down below exact `3 * 0.169_f32` in f32 -> exact voxel 2.
    assert!(g_auto.is_occupied(2, 2, 2));
}

#[test]
fn rans4_codec_edge_cases() {
    assert_eq!(
        decode_rans4(&encode_rans4(&[]), 0).unwrap(),
        Vec::<u8>::new()
    );
    let single = vec![0x5Au8; 1024];
    let enc_s = encode_rans4(&single);
    assert_eq!(enc_s.len(), 34);
    assert_eq!(decode_rans4(&enc_s, single.len()).unwrap(), single);

    for len in 1..=19usize {
        let data: Vec<u8> = (0..len).map(|i| ((i * 53 + 11) & 0xFF) as u8).collect();
        let enc = encode_rans4(&data);
        assert_eq!(decode_rans4(&enc, len).unwrap(), data);
    }
}

#[test]
fn svc1_v010_bit_exact_compressed_byte_lengths_on_bench_tree_and_large_plot() {
    // Bench 190-brick porous crown (exact CLI `dda_cfg` parameters -> 3,730 B).
    let dda_cfg = SyntheticTreeConfig {
        seed: 0x4444_4100_0000_0200,
        point_count: 35_000,
        crown_center_m: [0.0, 0.0, 2.2],
        crown_radii_m: [1.18, 1.18, 1.25],
        target_porosity: 0.55,
        trunk_diameter_m: 0.0,
        trunk_height_m: 0.0,
        range_noise_m: 0.002,
    };
    let dda_pts = generate_porous_crown(&dda_cfg).points;
    let dda_grid = SparseBrickGrid::from_points(&dda_pts, 0.05).unwrap();
    assert_eq!(dda_grid.brick_count(), 190);
    let svc_comp = encode_svc1(&dda_grid, true).unwrap();
    assert_eq!(
        svc_comp.len(),
        3_730,
        "SVC1 v0.1.0 bit-exact compressed byte length regressed on 190-brick bench tree"
    );
    assert_eq!(decode_svc1(&svc_comp).unwrap(), dda_grid);

    // Multi-tree large plot (exact CLI `generate_large_plot_points` parameters -> 26,830 B).
    let mut plot_pts = Vec::with_capacity(2 * 4 * 25_000);
    for row in 0..2usize {
        for col in 0..4usize {
            let idx = row * 4 + col;
            let scale = 0.95 + 0.05 * ((idx % 4) as f32);
            let cfg = SyntheticTreeConfig {
                seed: 0x504C_4F54_0000_0001 + idx as u64,
                point_count: 25_000,
                crown_center_m: [
                    (col as f32) * 2.8,
                    (row as f32) * 3.4,
                    2.0 + 0.1 * ((idx % 3) as f32),
                ],
                crown_radii_m: [1.05 * scale, 1.05 * scale, 1.15 * scale],
                target_porosity: 0.55,
                trunk_diameter_m: 0.0,
                trunk_height_m: 0.0,
                range_noise_m: 0.002,
            };
            plot_pts.extend(generate_porous_crown(&cfg).points);
        }
    }
    let plot_grid = SparseBrickGrid::from_points(&plot_pts, 0.05).unwrap();
    let plot_comp = encode_svc1(&plot_grid, true).unwrap();
    assert_eq!(
        plot_comp.len(),
        26_830,
        "SVC1 v0.1.0 bit-exact compressed byte length regressed on large_plot"
    );
    assert_eq!(decode_svc1(&plot_comp).unwrap(), plot_grid);
}
