//! `sub-voxelcrown` CLI: voxelize, metrics, caliper, raycast, spray-map, bench.

use std::env;
use std::f32::consts::{PI, TAU};
use std::fs;
use std::hint::black_box;
use std::io::{self, Write};
use std::path::Path;
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
const MAX_SYNTH_TREES: usize = 100_000;

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| "out".into());
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{name}.{}.tmp.{seq}", process::id()));
    let res = (|| -> io::Result<()> {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res.map_err(|e| format!("write '{}': {e}", path.display()))
}

use sub_voxelcrown_core::dda::raycast_dda_packet4;
use sub_voxelcrown_core::parallel::{compute_metrics_batch, compute_svf_batch};
use sub_voxelcrown_core::synth::{
    generate_tree_point_cloud, generate_trunk_cloud, SplitMix64, SyntheticTreeConfig,
    SyntheticTrunkConfig,
};
use sub_voxelcrown_core::{
    adaptive_voxel_size, align_gicp, compute_canopy_metrics, compute_spray_map,
    compute_spray_penetration, compute_svf, decode_svc1, encode_svc1, extract_trunk_band,
    fit_trunk_caliper, raycast_dda, simd_backend_name, GicpConfig, NozzleConfig, Se3Transform,
    SparseBrickGrid, SprayMapConfig, TreeSprayInput, BRICK_BYTES,
};
#[cfg(feature = "gpu")]
use sub_voxelcrown_wgpu::{
    voxelize_points_with, GpuBrickGrid, GpuContext, GpuRay, GpuWorkspace, WgpuError,
};

fn main() {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_usage();
        process::exit(2);
    };
    let rest: Vec<String> = args.collect();
    let result = match cmd.as_str() {
        "voxelize" => cmd_voxelize(&rest),
        "metrics" => cmd_metrics(&rest),
        "caliper" => cmd_caliper(&rest),
        "raycast" => cmd_raycast(&rest),
        "spray-map" => cmd_spray_map(&rest),
        "bench" => cmd_bench(&rest),
        "-V" | "--version" | "version" => {
            println!("sub-voxelcrown {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}' (run --help)")),
    };
    if let Err(e) = result {
        let _ = writeln!(io::stderr(), "sub-voxelcrown: {e}");
        process::exit(1);
    }
}

fn print_usage() {
    println!(
        "sub-voxelcrown {} - sparse 8x8x8 bitmask canopy voxelizer & forestry LiDAR CLI

USAGE:
  sub-voxelcrown voxelize  [--input <xyz|csv> | --synthetic] [--output <out.svc1>] [--voxel-size <m>] [--compressed] [--json]
  sub-voxelcrown metrics   [--input <xyz|csv> | --synthetic] [--voxel-size <m>] [--json]
  sub-voxelcrown caliper   [--input <xyz|csv> | --dormant <path> --leafed <path> | --synthetic] [--z-min <m>] [--z-max <m>] [--json]
  sub-voxelcrown raycast   [--input <in.svc1> | --synthetic] [--origin <x,y,z>] [--dir <x,y,z>] [--max-dist <m>] [--svf] [--rays <n>] [--json]
  sub-voxelcrown spray-map [--input <csv|xyz> | --synthetic] [--trees <n>] [--base-l-ha <v>] [--min-l-ha <v>] [--max-l-ha <v>] [--ref-volume <m3>] [--alpha-void <v>] [--gap-threshold <m3>] [--csv | --json]
  sub-voxelcrown bench     [--iters <n>] [--gpu] [--json]
  sub-voxelcrown --version | --help",
        env!("CARGO_PKG_VERSION")
    );
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_f32(val: &str, flag: &str) -> Result<f32, String> {
    let v: f32 = val
        .parse()
        .map_err(|_| format!("invalid float '{val}' for {flag}"))?;
    if !v.is_finite() {
        return Err(format!("non-finite float '{val}' for {flag}"));
    }
    Ok(v)
}

fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid integer '{val}' for {flag}"))
}

fn parse_vec3(val: &str, flag: &str) -> Result<[f32; 3], String> {
    let parts: Vec<&str> = val.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("expected x,y,z for {flag}, got '{val}'"));
    }
    Ok([
        parse_f32(parts[0].trim(), flag)?,
        parse_f32(parts[1].trim(), flag)?,
        parse_f32(parts[2].trim(), flag)?,
    ])
}

/// Load a whitespace-delimited XYZ or comma-delimited CSV point cloud.
/// Skips blank lines, `#` comments, and an optional header row.
fn load_points_file(path: &str) -> Result<Vec<[f32; 3]>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read '{path}': {e}"))?;
    parse_points_text(&text)
}

fn parse_points_text(text: &str) -> Result<Vec<[f32; 3]>, String> {
    let mut pts = Vec::new();
    let mut saw_header = false;
    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = if line.contains(',') {
            line.split(',').map(str::trim).collect()
        } else {
            line.split_whitespace().collect()
        };
        if tokens.len() < 3 {
            return Err(format!(
                "line {}: expected at least 3 columns (x y z)",
                line_no + 1
            ));
        }
        let parsed = (
            tokens[0].parse::<f32>(),
            tokens[1].parse::<f32>(),
            tokens[2].parse::<f32>(),
        );
        match parsed {
            (Ok(x), Ok(y), Ok(z)) if x.is_finite() && y.is_finite() && z.is_finite() => {
                pts.push([x, y, z]);
            }
            _ => {
                // Allow a single non-numeric header row before data begins.
                if pts.is_empty() && !saw_header {
                    saw_header = true;
                    continue;
                }
                return Err(format!(
                    "line {}: invalid XYZ coordinates '{line}'",
                    line_no + 1
                ));
            }
        }
    }
    if pts.is_empty() {
        return Err("point cloud file contains no valid points".into());
    }
    Ok(pts)
}

fn load_or_synth_points(input: Option<&str>, synthetic: bool) -> Result<Vec<[f32; 3]>, String> {
    match (input, synthetic) {
        (Some(path), false) => load_points_file(path),
        (None, true) => Ok(generate_tree_point_cloud(&SyntheticTreeConfig::default())),
        (Some(_), true) => Err("pass either --input or --synthetic, not both".into()),
        (None, false) => Err("specify --input <path> or --synthetic".into()),
    }
}

fn cmd_voxelize(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut synthetic = false;
    let mut compressed = false;
    let mut voxel_size: Option<f32> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => input = Some(next_arg(args, &mut i, "--input")?.to_string()),
            "--output" | "-o" => output = Some(next_arg(args, &mut i, "--output")?.to_string()),
            "--synthetic" => synthetic = true,
            "--compressed" => compressed = true,
            "--voxel-size" => {
                let v = parse_f32(next_arg(args, &mut i, "--voxel-size")?, "--voxel-size")?;
                if v <= 0.0 {
                    return Err("--voxel-size must be > 0".into());
                }
                voxel_size = Some(v);
            }
            "--json" => json = true,
            other => return Err(format!("voxelize: unknown argument '{other}'")),
        }
        i += 1;
    }

    let pts = load_or_synth_points(input.as_deref(), synthetic)?;
    let vs = voxel_size.unwrap_or_else(|| adaptive_voxel_size(&pts));
    let grid = SparseBrickGrid::from_points(&pts, vs).map_err(|e| e.to_string())?;
    let svc = encode_svc1(&grid, compressed).map_err(|e| e.to_string())?;

    if let Some(ref out_path) = output {
        write_file_atomic(Path::new(out_path), &svc)?;
    }

    let bricks = grid.brick_count();
    let raw_brick_bytes = bricks * BRICK_BYTES;
    let bytes_per_brick = if bricks > 0 {
        svc.len() as f64 / bricks as f64
    } else {
        0.0
    };
    let origin = grid.origin_xyz_m();

    if json {
        println!(
            "{{\"points\":{},\"voxel_size_m\":{:.6},\"origin_xyz_m\":[{:.6},{:.6},{:.6}],\"brick_count\":{},\"occupied_voxels\":{},\"compressed\":{},\"raw_brick_bytes\":{},\"svc1_bytes\":{},\"bytes_per_brick\":{:.3}}}",
            pts.len(),
            grid.voxel_size_m(),
            origin[0],
            origin[1],
            origin[2],
            bricks,
            grid.occupied_voxels(),
            compressed,
            raw_brick_bytes,
            svc.len(),
            bytes_per_brick
        );
    } else {
        println!("points          : {}", pts.len());
        println!("voxel_size_m    : {:.4}", grid.voxel_size_m());
        println!(
            "origin_xyz_m    : [{:.3}, {:.3}, {:.3}]",
            origin[0], origin[1], origin[2]
        );
        println!("brick_count     : {bricks}");
        println!("occupied_voxels : {}", grid.occupied_voxels());
        println!("compressed      : {compressed}");
        println!("raw_brick_bytes : {raw_brick_bytes}");
        println!("svc1_bytes      : {}", svc.len());
        println!("bytes_per_brick : {bytes_per_brick:.2}");
        if let Some(ref out_path) = output {
            println!("output          : {out_path}");
        }
    }
    Ok(())
}

fn cmd_metrics(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut synthetic = false;
    let mut voxel_size: Option<f32> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => input = Some(next_arg(args, &mut i, "--input")?.to_string()),
            "--synthetic" => synthetic = true,
            "--voxel-size" => {
                let v = parse_f32(next_arg(args, &mut i, "--voxel-size")?, "--voxel-size")?;
                if v <= 0.0 {
                    return Err("--voxel-size must be > 0".into());
                }
                voxel_size = Some(v);
            }
            "--json" => json = true,
            other => return Err(format!("metrics: unknown argument '{other}'")),
        }
        i += 1;
    }

    let pts = load_or_synth_points(input.as_deref(), synthetic)?;
    let vs = voxel_size.unwrap_or_else(|| adaptive_voxel_size(&pts));
    let grid = SparseBrickGrid::from_points(&pts, vs).map_err(|e| e.to_string())?;
    let m = compute_canopy_metrics(&grid, &pts);

    if json {
        println!(
            "{{\"voxel_volume_m3\":{:.6},\"hull_volume_m3\":{:.6},\"porosity_ratio\":{:.6},\"leaf_wall_area_m2\":{:.6},\"canopy_height_m\":{:.6},\"crown_diameter_m\":{:.6},\"voxel_size_m\":{:.6},\"occupied_voxels\":{},\"brick_count\":{}}}",
            m.voxel_volume_m3,
            m.hull_volume_m3,
            m.porosity_ratio,
            m.leaf_wall_area_m2,
            m.canopy_height_m,
            m.crown_diameter_m,
            m.voxel_size_m,
            m.occupied_voxels,
            grid.brick_count()
        );
    } else {
        println!("voxel_volume_m3  : {:.4} m^3", m.voxel_volume_m3);
        println!("hull_volume_m3   : {:.4} m^3", m.hull_volume_m3);
        println!("porosity_ratio   : {:.4}", m.porosity_ratio);
        println!("leaf_wall_area_m2: {:.4} m^2", m.leaf_wall_area_m2);
        println!("canopy_height_m  : {:.3} m", m.canopy_height_m);
        println!("crown_diameter_m : {:.3} m", m.crown_diameter_m);
        println!("voxel_size_m     : {:.4} m", m.voxel_size_m);
        println!("occupied_voxels  : {}", m.occupied_voxels);
        println!("brick_count      : {}", grid.brick_count());
    }
    Ok(())
}

struct SyntheticGicpPair {
    dormant: Vec<[f32; 3]>,
    leafed: Vec<[f32; 3]>,
    shift_m: [f32; 3],
    true_diameter_m: f32,
}

fn generate_stem_with_collar(
    seed: u64,
    diameter_m: f32,
    arc_start_rad: f32,
    arc_span_rad: f32,
) -> Vec<[f32; 3]> {
    let noise_m = 0.0025f32;
    let mut rng = SplitMix64::new(seed);
    let mut pts = generate_trunk_cloud(&SyntheticTrunkConfig {
        seed,
        diameter_m,
        z_min_m: 0.05,
        z_max_m: 1.00,
        center_xy_m: [0.0, 0.0],
        point_count: 900,
        range_noise_m: noise_m,
        arc_start_rad,
        arc_span_rad,
        outlier_count: 0,
    });

    // Ground collar ring around base (z ~= 0.0 m) locking Z translation and tilt.
    let r_trunk = 0.5 * diameter_m;
    for _ in 0..200 {
        let theta = rng.next_f32() * TAU;
        let rad = r_trunk + 0.03 + rng.next_f32() * 0.24;
        let z = rng.next_signed_f32() * noise_m;
        pts.push([rad * theta.cos(), rad * theta.sin(), z]);
    }

    // Asymmetric lower scaffold stub above z = 1.0 m locking yaw around Z.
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
}

fn generate_synthetic_gicp_pair() -> SyntheticGicpPair {
    let true_diameter_m = 0.12f32;
    let dormant = generate_stem_with_collar(0x4749_4350_0000_0001, true_diameter_m, 0.0, PI * 1.4);
    let leafed_aligned =
        generate_stem_with_collar(0x4749_4350_0000_0002, true_diameter_m, PI * 0.7, PI * 1.4);

    // Apply known misalignment: yaw = 4.0 deg, translation = (+0.08, -0.06, +0.03) m.
    let yaw = 4.0_f32.to_radians();
    let (s, c) = yaw.sin_cos();
    let shift = [0.08f32, -0.06, 0.03];
    let leafed_misaligned: Vec<[f32; 3]> = leafed_aligned
        .iter()
        .map(|p| {
            [
                c * p[0] - s * p[1] + shift[0],
                s * p[0] + c * p[1] + shift[1],
                p[2] + shift[2],
            ]
        })
        .collect();

    SyntheticGicpPair {
        dormant,
        leafed: leafed_misaligned,
        shift_m: shift,
        true_diameter_m,
    }
}

fn cmd_caliper(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut dormant: Option<String> = None;
    let mut leafed: Option<String> = None;
    let mut synthetic = false;
    let mut z_min = 0.15f32;
    let mut z_max = 0.90f32;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => input = Some(next_arg(args, &mut i, "--input")?.to_string()),
            "--dormant" => dormant = Some(next_arg(args, &mut i, "--dormant")?.to_string()),
            "--leafed" => leafed = Some(next_arg(args, &mut i, "--leafed")?.to_string()),
            "--synthetic" => synthetic = true,
            "--z-min" => z_min = parse_f32(next_arg(args, &mut i, "--z-min")?, "--z-min")?,
            "--z-max" => z_max = parse_f32(next_arg(args, &mut i, "--z-max")?, "--z-max")?,
            "--json" => json = true,
            other => return Err(format!("caliper: unknown argument '{other}'")),
        }
        i += 1;
    }

    if z_max <= z_min {
        return Err("--z-max must be greater than --z-min".into());
    }

    let (tf_opt, merged_pts): (Option<Se3Transform>, Vec<[f32; 3]>) = if synthetic {
        let pair = generate_synthetic_gicp_pair();
        let tf = align_gicp(&pair.leafed, &pair.dormant, &GicpConfig::default())
            .map_err(|e| e.to_string())?;
        let mut merged = pair.dormant;
        merged.extend(pair.leafed.iter().map(|&p| tf.transform_point(p)));
        (Some(tf), merged)
    } else if let (Some(d_path), Some(l_path)) = (dormant.as_deref(), leafed.as_deref()) {
        let dst_all = load_points_file(d_path)?;
        let src_all = load_points_file(l_path)?;
        let dst_band = extract_trunk_band(&dst_all, z_min, z_max, None, None);
        let src_band = extract_trunk_band(&src_all, z_min, z_max, None, None);
        let dst_ref = if dst_band.len() >= 20 {
            &dst_band
        } else {
            &dst_all
        };
        let src_ref = if src_band.len() >= 20 {
            &src_band
        } else {
            &src_all
        };
        let tf = align_gicp(src_ref, dst_ref, &GicpConfig::default()).map_err(|e| e.to_string())?;
        let mut merged = dst_ref.to_vec();
        merged.extend(src_ref.iter().map(|&p| tf.transform_point(p)));
        (Some(tf), merged)
    } else if let Some(path) = input.as_deref() {
        (None, load_points_file(path)?)
    } else {
        return Err("specify --synthetic, --input <path>, or both --dormant and --leafed".into());
    };

    let cal = fit_trunk_caliper(&merged_pts, z_min, z_max).map_err(|e| e.to_string())?;

    if json {
        match tf_opt {
            Some(tf) => println!(
                "{{\"caliper_m\":{:.6},\"caliper_mm\":{:.3},\"caliper_rmse_m\":{:.6},\"center_xy_m\":[{:.6},{:.6}],\"valid_slices\":{},\"gicp\":{{\"rmse_m\":{:.6},\"iterations\":{},\"converged\":{},\"translation_m\":[{:.6},{:.6},{:.6}]}}}}",
                cal.caliper_m,
                cal.caliper_m * 1000.0,
                cal.caliper_rmse_m,
                cal.center_xy_m[0],
                cal.center_xy_m[1],
                cal.valid_slices,
                tf.rmse_m,
                tf.iterations,
                tf.converged,
                tf.translation[0],
                tf.translation[1],
                tf.translation[2]
            ),
            None => println!(
                "{{\"caliper_m\":{:.6},\"caliper_mm\":{:.3},\"caliper_rmse_m\":{:.6},\"center_xy_m\":[{:.6},{:.6}],\"valid_slices\":{}}}",
                cal.caliper_m,
                cal.caliper_m * 1000.0,
                cal.caliper_rmse_m,
                cal.center_xy_m[0],
                cal.center_xy_m[1],
                cal.valid_slices
            ),
        }
    } else {
        println!(
            "caliper_m       : {:.4} m ({:.1} mm)",
            cal.caliper_m,
            cal.caliper_m * 1000.0
        );
        println!(
            "caliper_rmse_m  : {:.5} m ({:.2} mm)",
            cal.caliper_rmse_m,
            cal.caliper_rmse_m * 1000.0
        );
        println!(
            "center_xy_m     : [{:.4}, {:.4}]",
            cal.center_xy_m[0], cal.center_xy_m[1]
        );
        println!("valid_slices    : {}", cal.valid_slices);
        if let Some(tf) = tf_opt {
            println!("gicp_rmse_m     : {:.5} m", tf.rmse_m);
            println!("gicp_iterations : {}", tf.iterations);
            println!("gicp_converged  : {}", tf.converged);
            println!(
                "gicp_translation: [{:.4}, {:.4}, {:.4}] m",
                tf.translation[0], tf.translation[1], tf.translation[2]
            );
        }
    }
    Ok(())
}

fn cmd_raycast(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut synthetic = false;
    let mut voxel_size = 0.05f32;
    let mut origin: Option<[f32; 3]> = None;
    let mut dir: Option<[f32; 3]> = None;
    let mut max_dist = 50.0f32;
    let mut svf_mode = false;
    let mut n_rays = 256usize;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => input = Some(next_arg(args, &mut i, "--input")?.to_string()),
            "--synthetic" => synthetic = true,
            "--voxel-size" => {
                voxel_size = parse_f32(next_arg(args, &mut i, "--voxel-size")?, "--voxel-size")?;
                if voxel_size <= 0.0 {
                    return Err("--voxel-size must be > 0".into());
                }
            }
            "--origin" => {
                origin = Some(parse_vec3(next_arg(args, &mut i, "--origin")?, "--origin")?)
            }
            "--dir" => dir = Some(parse_vec3(next_arg(args, &mut i, "--dir")?, "--dir")?),
            "--max-dist" => {
                max_dist = parse_f32(next_arg(args, &mut i, "--max-dist")?, "--max-dist")?;
                if max_dist <= 0.0 {
                    return Err("--max-dist must be > 0".into());
                }
            }
            "--svf" => svf_mode = true,
            "--rays" => {
                n_rays = parse_usize(next_arg(args, &mut i, "--rays")?, "--rays")?;
                if n_rays == 0 {
                    return Err("--rays must be > 0".into());
                }
            }
            "--json" => json = true,
            other => return Err(format!("raycast: unknown argument '{other}'")),
        }
        i += 1;
    }

    let grid = match (input.as_deref(), synthetic) {
        (Some(path), false) => {
            let bytes = fs::read(path).map_err(|e| format!("read '{path}': {e}"))?;
            decode_svc1(&bytes).map_err(|e| e.to_string())?
        }
        (None, true) => {
            let pts = generate_tree_point_cloud(&SyntheticTreeConfig::default());
            SparseBrickGrid::from_points(&pts, voxel_size).map_err(|e| e.to_string())?
        }
        (Some(_), true) => return Err("pass either --input or --synthetic, not both".into()),
        (None, false) => return Err("specify --input <file.svc1> or --synthetic".into()),
    };

    let (bmin, bmax) = grid.bbox_world_m();
    let cx = 0.5 * (bmin[0] + bmax[0]);
    let cy = 0.5 * (bmin[1] + bmax[1]);
    let cz = 0.5 * (bmin[2] + bmax[2]);

    if svf_mode {
        let query = origin.unwrap_or([cx, cy, bmin[2] + 0.25 * (bmax[2] - bmin[2])]);
        let svf = compute_svf(&grid, query, n_rays);
        if json {
            println!(
                "{{\"mode\":\"svf\",\"origin_m\":[{:.6},{:.6},{:.6}],\"rays\":{},\"svf\":{:.6}}}",
                query[0], query[1], query[2], n_rays, svf
            );
        } else {
            println!("mode     : svf");
            println!(
                "origin_m : [{:.3}, {:.3}, {:.3}]",
                query[0], query[1], query[2]
            );
            println!("rays     : {n_rays}");
            println!("svf      : {svf:.4}");
        }
    } else {
        let ray_origin = origin.unwrap_or([bmin[0] - 2.0, cy, cz]);
        let ray_dir = dir.unwrap_or([1.0, 0.0, 0.0]);
        let len_sq = ray_dir[0] * ray_dir[0] + ray_dir[1] * ray_dir[1] + ray_dir[2] * ray_dir[2];
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return Err("--dir must be finite and non-zero".into());
        }
        let hit = raycast_dda(&grid, ray_origin, ray_dir, max_dist);
        if json {
            match hit {
                Some(h) => println!(
                    "{{\"mode\":\"ray\",\"hit\":true,\"distance_m\":{:.6},\"position_m\":[{:.6},{:.6},{:.6}],\"voxel\":[{},{},{}],\"normal\":[{},{},{}]}}",
                    h.distance_m,
                    h.position_m[0],
                    h.position_m[1],
                    h.position_m[2],
                    h.voxel[0],
                    h.voxel[1],
                    h.voxel[2],
                    h.normal[0],
                    h.normal[1],
                    h.normal[2]
                ),
                None => println!("{{\"mode\":\"ray\",\"hit\":false}}"),
            }
        } else {
            match hit {
                Some(h) => {
                    println!("hit        : true");
                    println!("distance_m : {:.4} m", h.distance_m);
                    println!(
                        "position_m : [{:.3}, {:.3}, {:.3}]",
                        h.position_m[0], h.position_m[1], h.position_m[2]
                    );
                    println!(
                        "voxel      : [{}, {}, {}]",
                        h.voxel[0], h.voxel[1], h.voxel[2]
                    );
                    println!(
                        "normal     : [{}, {}, {}]",
                        h.normal[0], h.normal[1], h.normal[2]
                    );
                }
                None => {
                    println!("hit        : false");
                }
            }
        }
    }
    Ok(())
}

fn load_spray_inputs_file(path: &str) -> Result<Vec<TreeSprayInput>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read '{path}': {e}"))?;
    let mut rows = Vec::new();
    let mut saw_header = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() >= 5 {
            match (
                cols[0].parse::<u32>(),
                cols[1].parse::<f32>(),
                cols[2].parse::<f32>(),
                cols[3].parse::<f32>(),
                cols[4].parse::<f32>(),
            ) {
                (Ok(id), Ok(x), Ok(y), Ok(ev), Ok(por))
                    if x.is_finite() && y.is_finite() && ev.is_finite() && por.is_finite() =>
                {
                    rows.push(TreeSprayInput {
                        tree_id: id,
                        x_m: x,
                        y_m: y,
                        effective_volume_m3: ev,
                        porosity_ratio: por,
                    });
                    continue;
                }
                (Ok(_), Ok(_), Ok(_), Ok(_), Ok(_)) => {
                    return Err(format!("non-finite float in spray-map row '{line}'"));
                }
                _ => {}
            }
            if rows.is_empty() && !saw_header {
                saw_header = true;
                continue;
            }
        }
        // Fallback: interpret as a single tree XYZ point cloud.
        let pts = parse_points_text(&text)?;
        let vs = adaptive_voxel_size(&pts);
        let grid = SparseBrickGrid::from_points(&pts, vs).map_err(|e| e.to_string())?;
        let m = compute_canopy_metrics(&grid, &pts);
        let (bmin, bmax) = grid.bbox_world_m();
        return Ok(vec![TreeSprayInput {
            tree_id: 1,
            x_m: 0.5 * (bmin[0] + bmax[0]),
            y_m: 0.5 * (bmin[1] + bmax[1]),
            effective_volume_m3: m.voxel_volume_m3,
            porosity_ratio: m.porosity_ratio,
        }]);
    }
    if rows.is_empty() {
        return Err("spray-map input file contained no records".into());
    }
    Ok(rows)
}

fn generate_synthetic_spray_row(tree_count: usize) -> Result<Vec<TreeSprayInput>, String> {
    let mut inputs = Vec::new();
    inputs
        .try_reserve_exact(tree_count)
        .map_err(|_| format!("cannot allocate {tree_count} synthetic trees"))?;
    let gap_slot = if tree_count >= 3 {
        Some(tree_count / 2)
    } else {
        None
    };

    for idx in 0..tree_count {
        let x_m = idx as f32 * 2.5;
        let y_m = 0.0;
        if gap_slot == Some(idx) {
            inputs.push(TreeSprayInput {
                tree_id: (idx + 1) as u32,
                x_m,
                y_m,
                effective_volume_m3: 0.0,
                porosity_ratio: 1.0,
            });
            continue;
        }
        let scale = 0.75 + 0.12 * ((idx % 4) as f32);
        let porosity = 0.45 + 0.06 * ((idx % 3) as f32);
        let cfg = SyntheticTreeConfig {
            seed: 0x5350_5241_5900_0000 + idx as u64,
            point_count: 2_000,
            crown_center_m: [x_m, y_m, 1.9],
            crown_radii_m: [0.65 * scale, 0.65 * scale, 0.75 * scale],
            target_porosity: porosity,
            trunk_diameter_m: 0.10,
            trunk_height_m: 1.0,
            range_noise_m: 0.002,
        };
        let pts = generate_tree_point_cloud(&cfg);
        let grid = SparseBrickGrid::from_points(&pts, 0.05).expect("synthetic grid");
        let m = compute_canopy_metrics(&grid, &pts);
        inputs.push(TreeSprayInput {
            tree_id: (idx + 1) as u32,
            x_m,
            y_m,
            effective_volume_m3: m.voxel_volume_m3,
            porosity_ratio: m.porosity_ratio,
        });
    }
    Ok(inputs)
}

fn cmd_spray_map(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut synthetic = false;
    let mut trees = 8usize;
    let mut cfg = SprayMapConfig::default();
    let mut as_csv = false;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => input = Some(next_arg(args, &mut i, "--input")?.to_string()),
            "--synthetic" => synthetic = true,
            "--trees" => {
                trees = parse_usize(next_arg(args, &mut i, "--trees")?, "--trees")?;
                if trees == 0 || trees > MAX_SYNTH_TREES {
                    return Err(format!("--trees must be in 1..={MAX_SYNTH_TREES}"));
                }
            }
            "--base-l-ha" => {
                cfg.base_l_ha = parse_f32(next_arg(args, &mut i, "--base-l-ha")?, "--base-l-ha")?
            }
            "--min-l-ha" => {
                cfg.min_l_ha = parse_f32(next_arg(args, &mut i, "--min-l-ha")?, "--min-l-ha")?
            }
            "--max-l-ha" => {
                cfg.max_l_ha = parse_f32(next_arg(args, &mut i, "--max-l-ha")?, "--max-l-ha")?
            }
            "--ref-volume" => {
                cfg.ref_volume_m3 =
                    parse_f32(next_arg(args, &mut i, "--ref-volume")?, "--ref-volume")?;
                if cfg.ref_volume_m3 <= 0.0 {
                    return Err("--ref-volume must be > 0".into());
                }
            }
            "--alpha-void" => {
                cfg.alpha_void = parse_f32(next_arg(args, &mut i, "--alpha-void")?, "--alpha-void")?
            }
            "--gap-threshold" => {
                cfg.gap_threshold_m3 = parse_f32(
                    next_arg(args, &mut i, "--gap-threshold")?,
                    "--gap-threshold",
                )?;
            }
            "--csv" => as_csv = true,
            "--json" => as_json = true,
            other => return Err(format!("spray-map: unknown argument '{other}'")),
        }
        i += 1;
    }

    if as_csv && as_json {
        return Err("pass either --csv or --json, not both".into());
    }

    if cfg.base_l_ha < 0.0 || cfg.min_l_ha < 0.0 || cfg.max_l_ha < 0.0 {
        return Err("spray rates must be >= 0".into());
    }
    if cfg.max_l_ha < cfg.min_l_ha {
        return Err("--max-l-ha must be >= --min-l-ha".into());
    }
    if cfg.gap_threshold_m3 < 0.0 {
        return Err("--gap-threshold must be >= 0".into());
    }

    let inputs = match (input.as_deref(), synthetic) {
        (Some(path), false) => load_spray_inputs_file(path)?,
        (None, true) => generate_synthetic_spray_row(trees)?,
        (Some(_), true) => return Err("pass either --input or --synthetic, not both".into()),
        (None, false) => return Err("specify --input <path> or --synthetic".into()),
    };

    let cells = compute_spray_map(&inputs, &cfg);

    if as_csv {
        println!("tree_id,x_m,y_m,effective_volume_m3,porosity_ratio,dose_l_ha,shutoff");
        for (inp, cell) in inputs.iter().zip(cells.iter()) {
            println!(
                "{},{:.3},{:.3},{:.5},{:.4},{:.2},{}",
                cell.tree_id,
                cell.x_m,
                cell.y_m,
                inp.effective_volume_m3,
                inp.porosity_ratio,
                cell.dose_l_ha,
                cell.shutoff
            );
        }
    } else if as_json {
        print!("[");
        for (idx, (inp, cell)) in inputs.iter().zip(cells.iter()).enumerate() {
            if idx > 0 {
                print!(",");
            }
            print!(
                "{{\"tree_id\":{},\"x_m\":{:.3},\"y_m\":{:.3},\"effective_volume_m3\":{:.6},\"porosity_ratio\":{:.6},\"dose_l_ha\":{:.3},\"shutoff\":{}}}",
                cell.tree_id,
                cell.x_m,
                cell.y_m,
                inp.effective_volume_m3,
                inp.porosity_ratio,
                cell.dose_l_ha,
                cell.shutoff
            );
        }
        println!("]");
    } else {
        println!("tree_id   x_m     y_m    ev_m3   porosity  dose_L/ha  shutoff");
        for (inp, cell) in inputs.iter().zip(cells.iter()) {
            println!(
                "{:>7} {:>6.2}  {:>6.2}  {:>6.3}  {:>8.3}  {:>9.2}  {}",
                cell.tree_id,
                cell.x_m,
                cell.y_m,
                inp.effective_volume_m3,
                inp.porosity_ratio,
                cell.dose_l_ha,
                cell.shutoff
            );
        }
    }
    Ok(())
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn generate_large_plot_points() -> Vec<[f32; 3]> {
    const ROWS: usize = 2;
    const COLS: usize = 4;
    const PTS_PER_TREE: usize = 25_000;
    let mut plot_pts = Vec::with_capacity(ROWS * COLS * PTS_PER_TREE);

    for row in 0..ROWS {
        for col in 0..COLS {
            let idx = row * COLS + col;
            let scale = 0.95 + 0.05 * ((idx % 4) as f32);
            let cfg = SyntheticTreeConfig {
                seed: 0x504C_4F54_0000_0001 + idx as u64,
                point_count: PTS_PER_TREE,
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
            plot_pts.extend(generate_tree_point_cloud(&cfg));
        }
    }
    plot_pts
}

struct BenchMetrics {
    simd_backend: &'static str,
    parallel_enabled: bool,
    tree_points: usize,
    tree_bricks: usize,
    last_ev: f32,
    ev_median_ms: f64,
    trees_per_sec: f64,
    voxelize_ms: f64,
    canopy_metrics_ms: f64,
    adaptive_voxel_ms: f64,
    adaptive_vs_m: f32,
    dda_bricks: usize,
    rays_per_batch: usize,
    hits_total: u64,
    dda_mrays_per_sec: f64,
    svf_256_ms: f64,
    svf_val: f32,
    spray_penetration_ms: f64,
    spray_rays: u32,
    spray_hit_fraction: f32,
    spray_interception: f32,
    pkt4_rays_per_batch: usize,
    pkt4_hits: u64,
    pkt4_parity_ok: bool,
    pkt4_mrays_per_sec: f64,
    par_trees: usize,
    par_metrics_ms: f64,
    par_metrics_trees_per_sec: f64,
    par_svf_origins: usize,
    par_svf_rays_per_origin: usize,
    par_svf_ms: f64,
    par_svf_mrays_per_sec: f64,
    svc_raw_bytes: usize,
    svc_comp_bytes: usize,
    raw_b_per_brick: f64,
    comp_b_per_brick: f64,
    raw_encode_ms: f64,
    raw_encode_kbricks_per_s: f64,
    raw_encode_mb_per_s: f64,
    raw_decode_ms: f64,
    raw_decode_kbricks_per_s: f64,
    raw_decode_mb_per_s: f64,
    comp_encode_ms: f64,
    comp_encode_kbricks_per_s: f64,
    comp_encode_mb_per_s: f64,
    comp_decode_ms: f64,
    comp_decode_kbricks_per_s: f64,
    comp_decode_mb_per_s: f64,
    gicp_ms: f64,
    caliper_ms: f64,
    gicp_iterations: usize,
    trans_err_mm: f32,
    final_cal_m: f32,
    caliper_err_mm: f32,
    caliper_rmse_mm: f32,
    plot_points: usize,
    plot_bricks: usize,
    plot_voxelize_ms: f64,
    plot_canopy_metrics_ms: f64,
    plot_svc1_compress_ms: f64,
    plot_svc1_decompress_ms: f64,
    plot_comp_bytes: usize,
    plot_bytes_per_brick: f64,
    plot_dda_mrays_per_s: f64,
}

impl BenchMetrics {
    fn format_json(&self) -> String {
        format!(
            "{{\"simd_backend\":\"{}\",\"parallel_enabled\":{},\"voxel_ev\":{{\"points\":{},\"bricks\":{},\"ev_m3\":{:.5},\"median_ms\":{:.3},\"trees_per_sec\":{:.1},\"voxelize_ms\":{:.3},\"canopy_metrics_ms\":{:.3},\"adaptive_voxel_ms\":{:.3},\"adaptive_voxel_size_m\":{:.5}}},\"dda\":{{\"bricks\":{},\"rays_per_batch\":{},\"hits\":{},\"mrays_per_sec\":{:.3},\"svf_256_ms\":{:.4},\"svf\":{:.4},\"spray_penetration_ms\":{:.4},\"spray_hit_fraction\":{:.4},\"spray_interception\":{:.4}}},\"dda_packet4\":{{\"bricks\":{},\"rays_per_batch\":{},\"hits\":{},\"scalar_hits\":{},\"parity_ok\":{},\"mrays_per_sec\":{:.3}}},\"parallel_batch\":{{\"trees\":{},\"metrics_ms\":{:.3},\"metrics_trees_per_sec\":{:.1},\"svf_origins\":{},\"svf_rays_per_origin\":{},\"svf_ms\":{:.3},\"svf_mrays_per_sec\":{:.3}}},\"svc1\":{{\"bricks\":{},\"raw_bytes\":{},\"compressed_bytes\":{},\"raw_bytes_per_brick\":{:.2},\"compressed_bytes_per_brick\":{:.2},\"raw_encode_ms\":{:.4},\"raw_encode_kbricks_per_s\":{:.1},\"raw_encode_mb_per_s\":{:.1},\"raw_decode_ms\":{:.4},\"raw_decode_kbricks_per_s\":{:.1},\"raw_decode_mb_per_s\":{:.1},\"compressed_encode_ms\":{:.3},\"compressed_encode_kbricks_per_s\":{:.1},\"compressed_encode_mb_per_s\":{:.1},\"compressed_decode_ms\":{:.3},\"compressed_decode_kbricks_per_s\":{:.1},\"compressed_decode_mb_per_s\":{:.1}}},\"gicp_caliper\":{{\"gicp_ms\":{:.3},\"caliper_ms\":{:.3},\"iterations\":{},\"translation_err_mm\":{:.3},\"caliper_m\":{:.5},\"caliper_err_mm\":{:.3},\"caliper_rmse_mm\":{:.3}}},\"large_plot\":{{\"points\":{},\"bricks\":{},\"voxelize_ms\":{:.3},\"canopy_metrics_ms\":{:.3},\"svc1_compress_ms\":{:.3},\"svc1_decompress_ms\":{:.3},\"compressed_bytes\":{},\"bytes_per_brick\":{:.2},\"dda_m_rays_per_s\":{:.3}}}}}",
            self.simd_backend,
            self.parallel_enabled,
            self.tree_points,
            self.tree_bricks,
            self.last_ev,
            self.ev_median_ms,
            self.trees_per_sec,
            self.voxelize_ms,
            self.canopy_metrics_ms,
            self.adaptive_voxel_ms,
            self.adaptive_vs_m,
            self.dda_bricks,
            self.rays_per_batch,
            self.hits_total,
            self.dda_mrays_per_sec,
            self.svf_256_ms,
            self.svf_val,
            self.spray_penetration_ms,
            self.spray_hit_fraction,
            self.spray_interception,
            self.dda_bricks,
            self.pkt4_rays_per_batch,
            self.pkt4_hits,
            self.hits_total,
            self.pkt4_parity_ok,
            self.pkt4_mrays_per_sec,
            self.par_trees,
            self.par_metrics_ms,
            self.par_metrics_trees_per_sec,
            self.par_svf_origins,
            self.par_svf_rays_per_origin,
            self.par_svf_ms,
            self.par_svf_mrays_per_sec,
            self.dda_bricks,
            self.svc_raw_bytes,
            self.svc_comp_bytes,
            self.raw_b_per_brick,
            self.comp_b_per_brick,
            self.raw_encode_ms,
            self.raw_encode_kbricks_per_s,
            self.raw_encode_mb_per_s,
            self.raw_decode_ms,
            self.raw_decode_kbricks_per_s,
            self.raw_decode_mb_per_s,
            self.comp_encode_ms,
            self.comp_encode_kbricks_per_s,
            self.comp_encode_mb_per_s,
            self.comp_decode_ms,
            self.comp_decode_kbricks_per_s,
            self.comp_decode_mb_per_s,
            self.gicp_ms,
            self.caliper_ms,
            self.gicp_iterations,
            self.trans_err_mm,
            self.final_cal_m,
            self.caliper_err_mm,
            self.caliper_rmse_mm,
            self.plot_points,
            self.plot_bricks,
            self.plot_voxelize_ms,
            self.plot_canopy_metrics_ms,
            self.plot_svc1_compress_ms,
            self.plot_svc1_decompress_ms,
            self.plot_comp_bytes,
            self.plot_bytes_per_brick,
            self.plot_dda_mrays_per_s
        )
    }
}

struct BenchArgs {
    json: bool,
    gpu: bool,
    iters_override: Option<usize>,
}

fn parse_bench_args(args: &[String]) -> Result<BenchArgs, String> {
    let mut json = false;
    let mut gpu = false;
    let mut iters_override: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--gpu" => gpu = true,
            "--iters" => {
                let n = parse_usize(next_arg(args, &mut i, "--iters")?, "--iters")?;
                if n == 0 {
                    return Err("--iters must be > 0".into());
                }
                iters_override = Some(n);
            }
            other => return Err(format!("bench: unknown argument '{other}'")),
        }
        i += 1;
    }

    Ok(BenchArgs {
        json,
        gpu,
        iters_override,
    })
}

fn build_bench_direction_table<const N: usize>() -> [[f32; 3]; N] {
    let mut dirs = [[0.0f32; 3]; N];
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    for (k, d) in dirs.iter_mut().enumerate() {
        let z = (k as f32 + 0.5) / (N as f32);
        let r = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden * (k as f32);
        *d = [r * theta.cos(), r * theta.sin(), z];
    }
    dirs
}

fn build_svf_grid_origins() -> Vec<[f32; 3]> {
    let mut origins = Vec::with_capacity(64);
    for gy in 0..8usize {
        for gx in 0..8usize {
            let ox = -0.7 + (gx as f32) * 0.2;
            let oy = -0.7 + (gy as f32) * 0.2;
            origins.push([ox, oy, 0.6]);
        }
    }
    origins
}

#[cfg(feature = "gpu")]
fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(feature = "gpu")]
fn dense_voxelize_bounds(grid: &SparseBrickGrid) -> ([f32; 3], [u32; 3]) {
    let origin = grid.origin_xyz_m();
    let vs = grid.voxel_size_m();
    let [min_bx, min_by, min_bz, max_bx, max_by, max_bz] = grid.bbox_bricks();
    let brick_m = 8.0 * vs;
    let dense_origin = [
        origin[0] + f32::from(min_bx) * brick_m,
        origin[1] + f32::from(min_by) * brick_m,
        origin[2] + f32::from(min_bz) * brick_m,
    ];
    let dims = [
        (i32::from(max_bx) - i32::from(min_bx) + 1).max(1) as u32,
        (i32::from(max_by) - i32::from(min_by) + 1).max(1) as u32,
        (i32::from(max_bz) - i32::from(min_bz) + 1).max(1) as u32,
    ];
    (dense_origin, dims)
}

#[cfg(feature = "gpu")]
struct GpuBenchMetrics {
    adapter_name: String,
    adapter_backend: String,
    adapter_device_type: String,
    tree_points: usize,
    tree_vox_ms: f64,
    tree_vox_mpts_per_s: f64,
    plot_points: usize,
    plot_vox_ms: f64,
    plot_vox_mpts_per_s: f64,
    dda_bricks: usize,
    dda_rays: usize,
    dda_ms: f64,
    dda_mrays_per_sec: f64,
    dda_hits: u64,
    dda_cpu_hits: u64,
    dda_parity_ok: bool,
    svf_rays_per_origin: u32,
    svf_single_ms: f64,
    svf_single_mrays_per_sec: f64,
    svf_single_val: f32,
    svf_batch_origins: usize,
    svf_batch_ms: f64,
    svf_batch_mrays_per_sec: f64,
    spray_64_ms: f64,
    spray_64_interception: f32,
    spray_1024_ms: f64,
    spray_1024_interception: f32,
    neighbors_small_bricks: usize,
    neighbors_small_ms: f64,
    neighbors_small_occupied: u32,
    neighbors_large_bricks: usize,
    neighbors_large_ms: f64,
    neighbors_large_occupied: u32,
}

#[cfg(feature = "gpu")]
impl GpuBenchMetrics {
    fn format_json(&self) -> String {
        format!(
            "{{\"gpu\":{{\"available\":true,\"adapter\":{{\"name\":\"{}\",\"backend\":\"{}\",\"device_type\":\"{}\"}},\"voxelize\":{{\"tree_points\":{},\"tree_ms\":{:.3},\"tree_mpts_per_s\":{:.2},\"plot_points\":{},\"plot_ms\":{:.3},\"plot_mpts_per_s\":{:.2}}},\"dda_raycast\":{{\"bricks\":{},\"rays_per_batch\":{},\"median_ms\":{:.3},\"mrays_per_sec\":{:.3},\"hits\":{},\"cpu_hits\":{},\"parity_ok\":{}}},\"svf_256\":{{\"rays_per_origin\":{},\"single_ms\":{:.4},\"single_mrays_per_sec\":{:.3},\"single_svf\":{:.4},\"batch_origins\":{},\"batch_ms\":{:.4},\"batch_mrays_per_sec\":{:.3}}},\"spray_penetration\":{{\"rays_64_ms\":{:.4},\"rays_64_interception\":{:.4},\"rays_1024_ms\":{:.4},\"rays_1024_interception\":{:.4}}},\"canopy_neighbors\":{{\"small_bricks\":{},\"small_ms\":{:.4},\"small_occupied\":{},\"large_bricks\":{},\"large_ms\":{:.4},\"large_occupied\":{}}}}}}}",
            escape_json_str(&self.adapter_name),
            escape_json_str(&self.adapter_backend),
            escape_json_str(&self.adapter_device_type),
            self.tree_points,
            self.tree_vox_ms,
            self.tree_vox_mpts_per_s,
            self.plot_points,
            self.plot_vox_ms,
            self.plot_vox_mpts_per_s,
            self.dda_bricks,
            self.dda_rays,
            self.dda_ms,
            self.dda_mrays_per_sec,
            self.dda_hits,
            self.dda_cpu_hits,
            self.dda_parity_ok,
            self.svf_rays_per_origin,
            self.svf_single_ms,
            self.svf_single_mrays_per_sec,
            self.svf_single_val,
            self.svf_batch_origins,
            self.svf_batch_ms,
            self.svf_batch_mrays_per_sec,
            self.spray_64_ms,
            self.spray_64_interception,
            self.spray_1024_ms,
            self.spray_1024_interception,
            self.neighbors_small_bricks,
            self.neighbors_small_ms,
            self.neighbors_small_occupied,
            self.neighbors_large_bricks,
            self.neighbors_large_ms,
            self.neighbors_large_occupied,
        )
    }
}

#[cfg(feature = "gpu")]
fn cmd_bench_gpu(json: bool, iters_override: Option<usize>) -> Result<(), String> {
    let ctx = match GpuContext::new_blocking() {
        Ok(ctx) => ctx,
        Err(WgpuError::NoAdapter) => {
            if json {
                println!(
                    "{{\"gpu\":{{\"available\":false,\"reason\":\"no GPU adapter available\"}}}}"
                );
            } else {
                println!("gpu         : no GPU adapter available");
            }
            return Ok(());
        }
        Err(e) => return Err(format!("GPU initialization failed: {e}")),
    };

    let info = ctx.adapter_info();
    let mut ws = GpuWorkspace::new();

    let is_debug = cfg!(debug_assertions);
    let iters = iters_override.unwrap_or(if is_debug { 3 } else { 7 });
    let warmup = if is_debug { 1 } else { 2 };
    let rays_per_batch = if is_debug { 20_000usize } else { 200_000usize };

    // Shared synthetic scenes matching the CPU benchmark.
    let tree_cfg = SyntheticTreeConfig {
        point_count: 25_000,
        crown_radii_m: [0.75, 0.75, 0.85],
        target_porosity: 0.55,
        trunk_diameter_m: 0.0,
        trunk_height_m: 0.0,
        ..SyntheticTreeConfig::default()
    };
    let tree_pts = generate_tree_point_cloud(&tree_cfg);
    let tree_grid = SparseBrickGrid::from_points(&tree_pts, 0.05).map_err(|e| e.to_string())?;
    let (tree_origin, tree_dims) = dense_voxelize_bounds(&tree_grid);

    let plot_pts = generate_large_plot_points();
    let plot_grid = SparseBrickGrid::from_points(&plot_pts, 0.05).map_err(|e| e.to_string())?;
    let (plot_origin, plot_dims) = dense_voxelize_bounds(&plot_grid);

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
    let dda_pts = generate_tree_point_cloud(&dda_cfg);
    let dda_grid = SparseBrickGrid::from_points(&dda_pts, 0.05).map_err(|e| e.to_string())?;
    let gpu_dda_grid = GpuBrickGrid::upload(&ctx, &dda_grid).map_err(|e| e.to_string())?;
    let gpu_plot_grid = GpuBrickGrid::upload(&ctx, &plot_grid).map_err(|e| e.to_string())?;

    // 1. GPU voxelize (25k pts & 200k pts)
    for _ in 0..warmup {
        let b = voxelize_points_with(&ctx, &tree_pts, tree_origin, 0.05, tree_dims, &mut ws)
            .map_err(|e| e.to_string())?;
        black_box(b.len());
    }
    let mut tree_vox_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let b = voxelize_points_with(&ctx, &tree_pts, tree_origin, 0.05, tree_dims, &mut ws)
            .map_err(|e| e.to_string())?;
        black_box(b.len());
        tree_vox_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let tree_vox_ms = median_f64(&mut tree_vox_samples);
    let tree_vox_mpts_per_s = (tree_pts.len() as f64) / (tree_vox_ms.max(1e-6) * 1_000.0);

    for _ in 0..warmup {
        let b = voxelize_points_with(&ctx, &plot_pts, plot_origin, 0.05, plot_dims, &mut ws)
            .map_err(|e| e.to_string())?;
        black_box(b.len());
    }
    let mut plot_vox_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let b = voxelize_points_with(&ctx, &plot_pts, plot_origin, 0.05, plot_dims, &mut ws)
            .map_err(|e| e.to_string())?;
        black_box(b.len());
        plot_vox_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let plot_vox_ms = median_f64(&mut plot_vox_samples);
    let plot_vox_mpts_per_s = (plot_pts.len() as f64) / (plot_vox_ms.max(1e-6) * 1_000.0);

    // 2. GPU dda_raycast (200k rays on 190-brick crown + exact CPU hit parity check)
    const DIR_TABLE: usize = 1024;
    let dirs = build_bench_direction_table::<DIR_TABLE>();
    let svf_origin = [0.0f32, 0.0, 0.6];
    let mut cpu_dir_hits = [false; DIR_TABLE];
    for (k, &d) in dirs.iter().enumerate() {
        cpu_dir_hits[k] = raycast_dda(&dda_grid, svf_origin, d, 12.0).is_some();
    }
    let mut gpu_rays = Vec::with_capacity(rays_per_batch);
    let mut dda_cpu_hits = 0u64;
    for r in 0..rays_per_batch {
        let k = r & (DIR_TABLE - 1);
        gpu_rays.push(GpuRay::new(svf_origin, dirs[k], 12.0));
        if cpu_dir_hits[k] {
            dda_cpu_hits += 1;
        }
    }

    for _ in 0..warmup {
        let hits = gpu_dda_grid
            .raycast_batch_with(&ctx, &gpu_rays, &mut ws)
            .map_err(|e| e.to_string())?;
        black_box(hits.len());
    }
    let mut dda_samples = Vec::with_capacity(iters);
    let mut dda_hits = 0u64;
    let mut dda_parity_ok = true;
    for _ in 0..iters {
        let t0 = Instant::now();
        let hits = gpu_dda_grid
            .raycast_batch_with(&ctx, &gpu_rays, &mut ws)
            .map_err(|e| e.to_string())?;
        dda_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        let mut h_count = 0u64;
        let mut all_match = hits.len() == rays_per_batch;
        for (r, h) in hits.iter().enumerate() {
            let is_hit = h.is_hit();
            if is_hit {
                h_count += 1;
            }
            if is_hit != cpu_dir_hits[r & (DIR_TABLE - 1)] {
                all_match = false;
            }
        }
        dda_hits = black_box(h_count);
        dda_parity_ok = all_match && dda_hits == dda_cpu_hits;
    }
    let dda_ms = median_f64(&mut dda_samples);
    let dda_mrays_per_sec = (rays_per_batch as f64) / (dda_ms.max(1e-6) * 1_000.0);

    // 3. GPU svf_256 (single origin & 64-origin batch using workgroup-parallel shader)
    const SVF_RAYS: u32 = 256;
    let single_origins = [svf_origin];
    let mut svf_single_val = 0.0f32;
    for _ in 0..warmup {
        let svfs = gpu_dda_grid
            .compute_svf_batch_with(&ctx, &single_origins, SVF_RAYS, &mut ws)
            .map_err(|e| e.to_string())?;
        svf_single_val = black_box(svfs[0]);
    }
    let mut svf_single_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let svfs = gpu_dda_grid
            .compute_svf_batch_with(&ctx, &single_origins, SVF_RAYS, &mut ws)
            .map_err(|e| e.to_string())?;
        svf_single_val = black_box(svfs[0]);
        svf_single_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let svf_single_ms = median_f64(&mut svf_single_samples);
    let svf_single_mrays_per_sec = f64::from(SVF_RAYS) / (svf_single_ms.max(1e-6) * 1_000.0);

    let batch_origins = build_svf_grid_origins();
    for _ in 0..warmup {
        let svfs = gpu_dda_grid
            .compute_svf_batch_with(&ctx, &batch_origins, SVF_RAYS, &mut ws)
            .map_err(|e| e.to_string())?;
        black_box(svfs.len());
    }
    let mut svf_batch_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let svfs = gpu_dda_grid
            .compute_svf_batch_with(&ctx, &batch_origins, SVF_RAYS, &mut ws)
            .map_err(|e| e.to_string())?;
        black_box(svfs.len());
        svf_batch_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let svf_batch_ms = median_f64(&mut svf_batch_samples);
    let svf_batch_mrays_per_sec =
        ((batch_origins.len() * SVF_RAYS as usize) as f64) / (svf_batch_ms.max(1e-6) * 1_000.0);

    // 4. GPU spray_penetration (64 & 1024 rays)
    let nozzle_64 = NozzleConfig {
        origin_m: [0.0, -2.0, 2.2],
        aim_dir: [0.0, 1.0, 0.0],
        max_dist_m: 5.0,
        n_rays: 64,
        ..NozzleConfig::default()
    };
    let nozzle_1024 = NozzleConfig {
        n_rays: 1024,
        ..nozzle_64
    };

    let mut spray_64_interception = 0.0f32;
    for _ in 0..warmup {
        let sp = gpu_dda_grid
            .compute_spray_penetration_with(&ctx, &nozzle_64, &mut ws)
            .map_err(|e| e.to_string())?;
        spray_64_interception = black_box(sp.interception_ratio);
    }
    let mut spray_64_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let sp = gpu_dda_grid
            .compute_spray_penetration_with(&ctx, &nozzle_64, &mut ws)
            .map_err(|e| e.to_string())?;
        spray_64_interception = black_box(sp.interception_ratio);
        spray_64_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let spray_64_ms = median_f64(&mut spray_64_samples);

    let mut spray_1024_interception = 0.0f32;
    for _ in 0..warmup {
        let sp = gpu_dda_grid
            .compute_spray_penetration_with(&ctx, &nozzle_1024, &mut ws)
            .map_err(|e| e.to_string())?;
        spray_1024_interception = black_box(sp.interception_ratio);
    }
    let mut spray_1024_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let sp = gpu_dda_grid
            .compute_spray_penetration_with(&ctx, &nozzle_1024, &mut ws)
            .map_err(|e| e.to_string())?;
        spray_1024_interception = black_box(sp.interception_ratio);
        spray_1024_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let spray_1024_ms = median_f64(&mut spray_1024_samples);

    // 5. GPU canopy_neighbors (190 & 1,332 bricks)
    let mut small_occupied = 0u32;
    for _ in 0..warmup {
        let st = gpu_dda_grid
            .compute_voxel_stats_with(&ctx, &mut ws)
            .map_err(|e| e.to_string())?;
        small_occupied = black_box(st.occupied);
    }
    let mut nb_small_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let st = gpu_dda_grid
            .compute_voxel_stats_with(&ctx, &mut ws)
            .map_err(|e| e.to_string())?;
        small_occupied = black_box(st.occupied);
        nb_small_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let neighbors_small_ms = median_f64(&mut nb_small_samples);

    let mut large_occupied = 0u32;
    for _ in 0..warmup {
        let st = gpu_plot_grid
            .compute_voxel_stats_with(&ctx, &mut ws)
            .map_err(|e| e.to_string())?;
        large_occupied = black_box(st.occupied);
    }
    let mut nb_large_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let st = gpu_plot_grid
            .compute_voxel_stats_with(&ctx, &mut ws)
            .map_err(|e| e.to_string())?;
        large_occupied = black_box(st.occupied);
        nb_large_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let neighbors_large_ms = median_f64(&mut nb_large_samples);

    let report = GpuBenchMetrics {
        adapter_name: info.name.clone(),
        adapter_backend: info.backend.clone(),
        adapter_device_type: info.device_type.clone(),
        tree_points: tree_pts.len(),
        tree_vox_ms,
        tree_vox_mpts_per_s,
        plot_points: plot_pts.len(),
        plot_vox_ms,
        plot_vox_mpts_per_s,
        dda_bricks: dda_grid.brick_count(),
        dda_rays: rays_per_batch,
        dda_ms,
        dda_mrays_per_sec,
        dda_hits,
        dda_cpu_hits,
        dda_parity_ok,
        svf_rays_per_origin: SVF_RAYS,
        svf_single_ms,
        svf_single_mrays_per_sec,
        svf_single_val,
        svf_batch_origins: batch_origins.len(),
        svf_batch_ms,
        svf_batch_mrays_per_sec,
        spray_64_ms,
        spray_64_interception,
        spray_1024_ms,
        spray_1024_interception,
        neighbors_small_bricks: dda_grid.brick_count(),
        neighbors_small_ms,
        neighbors_small_occupied: small_occupied,
        neighbors_large_bricks: plot_grid.brick_count(),
        neighbors_large_ms,
        neighbors_large_occupied: large_occupied,
    };

    if json {
        println!("{}", report.format_json());
    } else {
        println!("=== SubVoxelCrown GPU Benchmark ===");
        println!(
            "adapter     : {} ({}, {})",
            report.adapter_name, report.adapter_backend, report.adapter_device_type
        );
        println!(
            "voxelize    : {} pts={:.3} ms ({:.2} M pts/s) | {} pts={:.3} ms ({:.2} M pts/s)",
            report.tree_points,
            report.tree_vox_ms,
            report.tree_vox_mpts_per_s,
            report.plot_points,
            report.plot_vox_ms,
            report.plot_vox_mpts_per_s
        );
        println!(
            "dda_raycast : bricks={} rays={} median={:.3} ms ({:.3} M rays/s, hits={}/{}, parity_ok={})",
            report.dda_bricks,
            report.dda_rays,
            report.dda_ms,
            report.dda_mrays_per_sec,
            report.dda_hits,
            report.dda_cpu_hits,
            report.dda_parity_ok
        );
        println!(
            "svf_256     : 1x{}={:.4} ms ({:.3} M rays/s, svf={:.4}) | {}x{}={:.4} ms ({:.3} M rays/s)",
            report.svf_rays_per_origin,
            report.svf_single_ms,
            report.svf_single_mrays_per_sec,
            report.svf_single_val,
            report.svf_batch_origins,
            report.svf_rays_per_origin,
            report.svf_batch_ms,
            report.svf_batch_mrays_per_sec
        );
        println!(
            "spray_pen   : 64={:.4} ms (interception={:.4}) | 1024={:.4} ms (interception={:.4})",
            report.spray_64_ms,
            report.spray_64_interception,
            report.spray_1024_ms,
            report.spray_1024_interception
        );
        println!(
            "neighbors   : {} bricks={:.4} ms (occupied={}) | {} bricks={:.4} ms (occupied={})",
            report.neighbors_small_bricks,
            report.neighbors_small_ms,
            report.neighbors_small_occupied,
            report.neighbors_large_bricks,
            report.neighbors_large_ms,
            report.neighbors_large_occupied
        );
    }
    Ok(())
}

#[cfg(not(feature = "gpu"))]
fn cmd_bench_gpu(_json: bool, _iters_override: Option<usize>) -> Result<(), String> {
    Err(
        "bench --gpu requires the optional 'gpu' feature; rebuild with `cargo build -p sub-voxelcrown-cli --features gpu`"
            .into(),
    )
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let parsed = parse_bench_args(args)?;
    if parsed.gpu {
        return cmd_bench_gpu(parsed.json, parsed.iters_override);
    }
    let json = parsed.json;
    let iters_override = parsed.iters_override;

    let is_debug = cfg!(debug_assertions);
    let ev_iters = iters_override.unwrap_or(if is_debug { 3 } else { 15 });
    let ev_warmup = if ev_iters > 2 { 3 } else { 1 };
    let ray_batches = iters_override.unwrap_or(if is_debug { 3 } else { 7 });
    let ray_warmup = if is_debug { 1 } else { 2 };
    let rays_per_batch = if is_debug { 20_000usize } else { 200_000usize };
    let svf_iters = iters_override.unwrap_or(if is_debug { 3 } else { 15 });
    let svf_warmup = if is_debug { 1 } else { 3 };
    let svc_iters = iters_override.unwrap_or(if is_debug { 3 } else { 15 });
    let svc_warmup = if is_debug { 1 } else { 3 };
    let gicp_iters = iters_override.unwrap_or(if is_debug { 1 } else { 11 });
    let gicp_warmup = if is_debug { 1 } else { 2 };
    let plot_iters = iters_override.unwrap_or(if is_debug { 1 } else { 5 });
    let plot_warmup = 1usize;
    let plot_rays_per_batch = if is_debug { 10_000usize } else { 100_000usize };
    let par_iters = iters_override.unwrap_or(if is_debug { 1 } else { 7 });
    let par_warmup = 1usize;
    let simd_backend = simd_backend_name();
    let parallel_enabled = cfg!(feature = "parallel");

    // 1. 25,000-point synthetic porous tree: voxelization + EV metrics + granular breakdown
    let tree_cfg = SyntheticTreeConfig {
        point_count: 25_000,
        crown_radii_m: [0.75, 0.75, 0.85],
        target_porosity: 0.55,
        trunk_diameter_m: 0.0,
        trunk_height_m: 0.0,
        ..SyntheticTreeConfig::default()
    };
    let tree_pts = generate_tree_point_cloud(&tree_cfg);
    let mut last_ev = 0.0f32;
    let mut tree_grid = SparseBrickGrid::from_points(&tree_pts, 0.05).map_err(|e| e.to_string())?;
    for _ in 0..ev_warmup {
        let g =
            SparseBrickGrid::from_points(black_box(&tree_pts), 0.05).map_err(|e| e.to_string())?;
        let m = compute_canopy_metrics(&g, &tree_pts);
        last_ev = black_box(m.voxel_volume_m3);
        tree_grid = g;
    }
    let mut ev_times_ms = Vec::with_capacity(ev_iters);
    for _ in 0..ev_iters {
        let t0 = Instant::now();
        let g =
            SparseBrickGrid::from_points(black_box(&tree_pts), 0.05).map_err(|e| e.to_string())?;
        let m = compute_canopy_metrics(&g, &tree_pts);
        black_box(m.voxel_volume_m3);
        ev_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        tree_grid = g;
    }
    let ev_median_ms = median_f64(&mut ev_times_ms);
    let trees_per_sec = 1000.0 / ev_median_ms.max(1e-6);

    let mut voxelize_times_ms = Vec::with_capacity(ev_iters);
    for _ in 0..ev_iters {
        let t0 = Instant::now();
        let g =
            SparseBrickGrid::from_points(black_box(&tree_pts), 0.05).map_err(|e| e.to_string())?;
        black_box(g.brick_count());
        voxelize_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let voxelize_ms = median_f64(&mut voxelize_times_ms);

    let mut metrics_times_ms = Vec::with_capacity(ev_iters);
    for _ in 0..ev_iters {
        let t0 = Instant::now();
        let m = compute_canopy_metrics(black_box(&tree_grid), black_box(&tree_pts));
        black_box(m.voxel_volume_m3);
        metrics_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let canopy_metrics_ms = median_f64(&mut metrics_times_ms);

    let mut adaptive_vs_m = 0.05f32;
    for _ in 0..ev_warmup {
        adaptive_vs_m = black_box(adaptive_voxel_size(black_box(&tree_pts)));
    }
    let mut adaptive_times_ms = Vec::with_capacity(ev_iters);
    for _ in 0..ev_iters {
        let t0 = Instant::now();
        adaptive_vs_m = black_box(adaptive_voxel_size(black_box(&tree_pts)));
        adaptive_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let adaptive_voxel_ms = median_f64(&mut adaptive_times_ms);

    // 2. ~200-brick porous crown DDA raycasting throughput + 256-ray SVF + nozzle spray penetration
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
    let dda_pts = generate_tree_point_cloud(&dda_cfg);
    let dda_grid = SparseBrickGrid::from_points(&dda_pts, 0.05).map_err(|e| e.to_string())?;
    let dda_bricks = dda_grid.brick_count();

    // Deterministic precomputed direction fan so timing measures pure DDA traversal.
    const DIR_TABLE: usize = 1024;
    let dirs = build_bench_direction_table::<DIR_TABLE>();
    let svf_origin = [0.0f32, 0.0, 0.6];

    for _ in 0..ray_warmup {
        let mut hits = 0u64;
        for r in 0..(rays_per_batch / 4).max(1) {
            let d = dirs[r & (DIR_TABLE - 1)];
            if raycast_dda(&dda_grid, svf_origin, d, 12.0).is_some() {
                hits += 1;
            }
        }
        black_box(hits);
    }

    let mut dda_mrays_samples = Vec::with_capacity(ray_batches);
    let mut hits_total = 0u64;
    for _ in 0..ray_batches {
        let t0 = Instant::now();
        let mut hits = 0u64;
        for r in 0..rays_per_batch {
            let d = dirs[r & (DIR_TABLE - 1)];
            if raycast_dda(&dda_grid, svf_origin, d, 12.0).is_some() {
                hits += 1;
            }
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        hits_total = black_box(hits);
        dda_mrays_samples.push((rays_per_batch as f64 / secs) / 1_000_000.0);
    }
    let dda_mrays_per_sec = median_f64(&mut dda_mrays_samples);

    // 2b. 4-ray coherent packet DDA throughput + exact hit-count parity vs scalar
    let packet_count = rays_per_batch / 4;
    let pkt4_rays_per_batch = packet_count * 4;
    let pkt4_origins = [svf_origin; 4];
    for _ in 0..ray_warmup {
        let mut hits = 0u64;
        for p in 0..(packet_count / 4).max(1) {
            let base = (p * 4) & (DIR_TABLE - 1);
            let d4 = [dirs[base], dirs[base + 1], dirs[base + 2], dirs[base + 3]];
            let res = raycast_dda_packet4(&dda_grid, pkt4_origins, d4, 12.0);
            for h in res {
                if h.is_some() {
                    hits += 1;
                }
            }
        }
        black_box(hits);
    }

    let mut pkt4_mrays_samples = Vec::with_capacity(ray_batches);
    let mut pkt4_hits = 0u64;
    for _ in 0..ray_batches {
        let t0 = Instant::now();
        let mut hits = 0u64;
        for p in 0..packet_count {
            let base = (p * 4) & (DIR_TABLE - 1);
            let d4 = [dirs[base], dirs[base + 1], dirs[base + 2], dirs[base + 3]];
            let res = raycast_dda_packet4(&dda_grid, pkt4_origins, d4, 12.0);
            for h in res {
                if h.is_some() {
                    hits += 1;
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        pkt4_hits = black_box(hits);
        pkt4_mrays_samples.push((pkt4_rays_per_batch as f64 / secs) / 1_000_000.0);
    }
    let pkt4_mrays_per_sec = median_f64(&mut pkt4_mrays_samples);
    let pkt4_parity_ok = pkt4_hits == hits_total && pkt4_rays_per_batch == rays_per_batch;

    let mut svf_val = 0.0f32;
    for _ in 0..svf_warmup {
        svf_val = black_box(compute_svf(&dda_grid, svf_origin, 256));
    }
    let mut svf_times_ms = Vec::with_capacity(svf_iters);
    for _ in 0..svf_iters {
        let t0 = Instant::now();
        svf_val = black_box(compute_svf(&dda_grid, svf_origin, 256));
        svf_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let svf_256_ms = median_f64(&mut svf_times_ms);

    let nozzle_cfg = NozzleConfig {
        origin_m: [0.0, -2.0, 2.2],
        aim_dir: [0.0, 1.0, 0.0],
        max_dist_m: 5.0,
        ..NozzleConfig::default()
    };
    let mut spray_pen = compute_spray_penetration(&dda_grid, &nozzle_cfg);
    for _ in 0..svf_warmup {
        spray_pen = black_box(compute_spray_penetration(&dda_grid, &nozzle_cfg));
    }
    let mut spray_times_ms = Vec::with_capacity(svf_iters);
    for _ in 0..svf_iters {
        let t0 = Instant::now();
        spray_pen = black_box(compute_spray_penetration(&dda_grid, &nozzle_cfg));
        spray_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let spray_penetration_ms = median_f64(&mut spray_times_ms);

    // 3. SVC1 wire footprint + encode/decode throughput on porous foliage (raw vs compressed)
    let svc_raw = encode_svc1(&dda_grid, false).map_err(|e| e.to_string())?;
    let svc_comp = encode_svc1(&dda_grid, true).map_err(|e| e.to_string())?;
    let raw_b_per_brick = svc_raw.len() as f64 / dda_bricks.max(1) as f64;
    let comp_b_per_brick = svc_comp.len() as f64 / dda_bricks.max(1) as f64;
    let dda_raw_brick_bytes = (dda_bricks * BRICK_BYTES) as f64;

    for _ in 0..svc_warmup {
        let r = encode_svc1(black_box(&dda_grid), false).map_err(|e| e.to_string())?;
        black_box(r.len());
        let dr = decode_svc1(black_box(&svc_raw)).map_err(|e| e.to_string())?;
        black_box(dr.brick_count());
        let c = encode_svc1(black_box(&dda_grid), true).map_err(|e| e.to_string())?;
        black_box(c.len());
        let dc = decode_svc1(black_box(&svc_comp)).map_err(|e| e.to_string())?;
        black_box(dc.brick_count());
    }

    let mut raw_enc_times_ms = Vec::with_capacity(svc_iters);
    let mut raw_dec_times_ms = Vec::with_capacity(svc_iters);
    let mut comp_enc_times_ms = Vec::with_capacity(svc_iters);
    let mut comp_dec_times_ms = Vec::with_capacity(svc_iters);
    for _ in 0..svc_iters {
        let t0 = Instant::now();
        let buf = encode_svc1(black_box(&dda_grid), false).map_err(|e| e.to_string())?;
        black_box(buf.len());
        raw_enc_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        let dec = decode_svc1(black_box(&svc_raw)).map_err(|e| e.to_string())?;
        black_box(dec.brick_count());
        raw_dec_times_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

        let t2 = Instant::now();
        let buf = encode_svc1(black_box(&dda_grid), true).map_err(|e| e.to_string())?;
        black_box(buf.len());
        comp_enc_times_ms.push(t2.elapsed().as_secs_f64() * 1000.0);

        let t3 = Instant::now();
        let dec = decode_svc1(black_box(&svc_comp)).map_err(|e| e.to_string())?;
        black_box(dec.brick_count());
        comp_dec_times_ms.push(t3.elapsed().as_secs_f64() * 1000.0);
    }
    let raw_encode_ms = median_f64(&mut raw_enc_times_ms);
    let raw_decode_ms = median_f64(&mut raw_dec_times_ms);
    let comp_encode_ms = median_f64(&mut comp_enc_times_ms);
    let comp_decode_ms = median_f64(&mut comp_dec_times_ms);

    let raw_encode_kbricks_per_s = dda_bricks as f64 / raw_encode_ms.max(1e-6);
    let raw_encode_mb_per_s = dda_raw_brick_bytes / (raw_encode_ms.max(1e-6) * 1_000.0);
    let raw_decode_kbricks_per_s = dda_bricks as f64 / raw_decode_ms.max(1e-6);
    let raw_decode_mb_per_s = dda_raw_brick_bytes / (raw_decode_ms.max(1e-6) * 1_000.0);
    let comp_encode_kbricks_per_s = dda_bricks as f64 / comp_encode_ms.max(1e-6);
    let comp_encode_mb_per_s = dda_raw_brick_bytes / (comp_encode_ms.max(1e-6) * 1_000.0);
    let comp_decode_kbricks_per_s = dda_bricks as f64 / comp_decode_ms.max(1e-6);
    let comp_decode_mb_per_s = dda_raw_brick_bytes / (comp_decode_ms.max(1e-6) * 1_000.0);

    // 4. Fast GICP + trunk caliper fit
    let pair = generate_synthetic_gicp_pair();
    let dst_trunk = pair.dormant;
    let src_trunk = pair.leafed;
    let shift = pair.shift_m;
    let true_diam = pair.true_diameter_m;
    let gicp_cfg = GicpConfig::default();

    for _ in 0..gicp_warmup {
        let tf = align_gicp(black_box(&src_trunk), black_box(&dst_trunk), &gicp_cfg)
            .map_err(|e| e.to_string())?;
        let mut merged = dst_trunk.clone();
        merged.extend(src_trunk.iter().map(|&p| tf.transform_point(p)));
        let cal = fit_trunk_caliper(black_box(&merged), 0.15, 0.90).map_err(|e| e.to_string())?;
        black_box(cal.caliper_m);
    }

    let mut gicp_times_ms = Vec::with_capacity(gicp_iters);
    let mut cal_times_ms = Vec::with_capacity(gicp_iters);
    let mut final_tf = Se3Transform::identity();
    let mut final_cal_m = 0.0f32;
    let mut final_cal_rmse_m = 0.0f32;

    for _ in 0..gicp_iters {
        let t0 = Instant::now();
        let tf = align_gicp(black_box(&src_trunk), black_box(&dst_trunk), &gicp_cfg)
            .map_err(|e| e.to_string())?;
        gicp_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let mut merged = dst_trunk.clone();
        merged.extend(src_trunk.iter().map(|&p| tf.transform_point(p)));
        let t1 = Instant::now();
        let cal = fit_trunk_caliper(black_box(&merged), 0.15, 0.90).map_err(|e| e.to_string())?;
        cal_times_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

        final_tf = tf;
        final_cal_m = cal.caliper_m;
        final_cal_rmse_m = cal.caliper_rmse_m;
    }
    let gicp_ms = median_f64(&mut gicp_times_ms);
    let caliper_ms = median_f64(&mut cal_times_ms);

    // Measure residual translation error at trunk origin after applying GICP transform.
    let aligned_origin = final_tf.transform_point(shift);
    let trans_err_mm = ((aligned_origin[0] * aligned_origin[0]
        + aligned_origin[1] * aligned_origin[1]
        + aligned_origin[2] * aligned_origin[2])
        .sqrt())
        * 1000.0;
    let caliper_err_mm = (final_cal_m - true_diam).abs() * 1000.0;

    // 5. Large multi-scale orchard plot (200,000 pts / ~1,000+ bricks)
    let plot_pts = generate_large_plot_points();
    let mut plot_grid = SparseBrickGrid::from_points(&plot_pts, 0.05).map_err(|e| e.to_string())?;
    for _ in 0..plot_warmup {
        let g =
            SparseBrickGrid::from_points(black_box(&plot_pts), 0.05).map_err(|e| e.to_string())?;
        let m = compute_canopy_metrics(black_box(&g), black_box(&plot_pts));
        black_box(m.voxel_volume_m3);
        plot_grid = g;
    }

    let mut plot_vox_times_ms = Vec::with_capacity(plot_iters);
    for _ in 0..plot_iters {
        let t0 = Instant::now();
        let g =
            SparseBrickGrid::from_points(black_box(&plot_pts), 0.05).map_err(|e| e.to_string())?;
        black_box(g.brick_count());
        plot_vox_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        plot_grid = g;
    }
    let plot_voxelize_ms = median_f64(&mut plot_vox_times_ms);
    let plot_bricks = plot_grid.brick_count();

    let mut plot_metrics_times_ms = Vec::with_capacity(plot_iters);
    for _ in 0..plot_iters {
        let t0 = Instant::now();
        let m = compute_canopy_metrics(black_box(&plot_grid), black_box(&plot_pts));
        black_box(m.voxel_volume_m3);
        plot_metrics_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let plot_canopy_metrics_ms = median_f64(&mut plot_metrics_times_ms);

    let plot_svc_comp = encode_svc1(&plot_grid, true).map_err(|e| e.to_string())?;
    for _ in 0..plot_warmup {
        let c = encode_svc1(black_box(&plot_grid), true).map_err(|e| e.to_string())?;
        black_box(c.len());
        let dc = decode_svc1(black_box(&plot_svc_comp)).map_err(|e| e.to_string())?;
        black_box(dc.brick_count());
    }
    let mut plot_comp_times_ms = Vec::with_capacity(plot_iters);
    let mut plot_decomp_times_ms = Vec::with_capacity(plot_iters);
    for _ in 0..plot_iters {
        let t0 = Instant::now();
        let c = encode_svc1(black_box(&plot_grid), true).map_err(|e| e.to_string())?;
        black_box(c.len());
        plot_comp_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        let dc = decode_svc1(black_box(&plot_svc_comp)).map_err(|e| e.to_string())?;
        black_box(dc.brick_count());
        plot_decomp_times_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
    }
    let plot_svc1_compress_ms = median_f64(&mut plot_comp_times_ms);
    let plot_svc1_decompress_ms = median_f64(&mut plot_decomp_times_ms);
    let plot_bytes_per_brick = plot_svc_comp.len() as f64 / plot_bricks.max(1) as f64;

    let (pbmin, pbmax) = plot_grid.bbox_world_m();
    let plot_origin = [
        0.5 * (pbmin[0] + pbmax[0]),
        0.5 * (pbmin[1] + pbmax[1]),
        pbmin[2] + 0.15 * (pbmax[2] - pbmin[2]),
    ];
    for _ in 0..plot_warmup {
        let mut hits = 0u64;
        for r in 0..(plot_rays_per_batch / 4).max(1) {
            let d = dirs[r & (DIR_TABLE - 1)];
            if raycast_dda(&plot_grid, plot_origin, d, 18.0).is_some() {
                hits += 1;
            }
        }
        black_box(hits);
    }
    let mut plot_dda_samples = Vec::with_capacity(plot_iters);
    for _ in 0..plot_iters {
        let t0 = Instant::now();
        let mut hits = 0u64;
        for r in 0..plot_rays_per_batch {
            let d = dirs[r & (DIR_TABLE - 1)];
            if raycast_dda(&plot_grid, plot_origin, d, 18.0).is_some() {
                hits += 1;
            }
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        black_box(hits);
        plot_dda_samples.push((plot_rays_per_batch as f64 / secs) / 1_000_000.0);
    }
    let plot_dda_mrays_per_s = median_f64(&mut plot_dda_samples);

    // 6. Parallel rayon batch scaling: 16-tree compute_metrics_batch + 64-origin compute_svf_batch
    const PAR_TREES: usize = 16;
    const PAR_SVF_ORIGINS: usize = 64;
    const PAR_SVF_RAYS: usize = 256;
    let par_clouds_owned: Vec<Vec<[f32; 3]>> = (0..PAR_TREES)
        .map(|idx| {
            let scale = 0.90 + 0.05 * ((idx % 4) as f32);
            let cfg = SyntheticTreeConfig {
                seed: 0x5041_5242_4154_0001 + idx as u64,
                point_count: 25_000,
                crown_radii_m: [0.75 * scale, 0.75 * scale, 0.85 * scale],
                target_porosity: 0.55,
                trunk_diameter_m: 0.0,
                trunk_height_m: 0.0,
                ..SyntheticTreeConfig::default()
            };
            generate_tree_point_cloud(&cfg)
        })
        .collect();
    let par_clouds: Vec<&[[f32; 3]]> = par_clouds_owned.iter().map(Vec::as_slice).collect();

    for _ in 0..par_warmup {
        let batch =
            compute_metrics_batch(black_box(&par_clouds), 0.05).map_err(|e| e.to_string())?;
        black_box(batch.len());
    }
    let mut par_metrics_times_ms = Vec::with_capacity(par_iters);
    for _ in 0..par_iters {
        let t0 = Instant::now();
        let batch =
            compute_metrics_batch(black_box(&par_clouds), 0.05).map_err(|e| e.to_string())?;
        black_box(batch.len());
        par_metrics_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let par_metrics_ms = median_f64(&mut par_metrics_times_ms);
    let par_metrics_trees_per_sec = (PAR_TREES as f64) * 1000.0 / par_metrics_ms.max(1e-6);

    let par_svf_origins = build_svf_grid_origins();
    for _ in 0..par_warmup {
        let svfs = compute_svf_batch(
            black_box(&dda_grid),
            black_box(&par_svf_origins),
            PAR_SVF_RAYS,
        );
        black_box(svfs.len());
    }
    let mut par_svf_times_ms = Vec::with_capacity(par_iters);
    for _ in 0..par_iters {
        let t0 = Instant::now();
        let svfs = compute_svf_batch(
            black_box(&dda_grid),
            black_box(&par_svf_origins),
            PAR_SVF_RAYS,
        );
        black_box(svfs.len());
        par_svf_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let par_svf_ms = median_f64(&mut par_svf_times_ms);
    let par_svf_mrays_per_sec =
        ((PAR_SVF_ORIGINS * PAR_SVF_RAYS) as f64) / (par_svf_ms.max(1e-6) * 1_000.0);

    let report = BenchMetrics {
        simd_backend,
        parallel_enabled,
        tree_points: tree_pts.len(),
        tree_bricks: tree_grid.brick_count(),
        last_ev,
        ev_median_ms,
        trees_per_sec,
        voxelize_ms,
        canopy_metrics_ms,
        adaptive_voxel_ms,
        adaptive_vs_m,
        dda_bricks,
        rays_per_batch,
        hits_total,
        dda_mrays_per_sec,
        svf_256_ms,
        svf_val,
        spray_penetration_ms,
        spray_rays: spray_pen.rays_cast,
        spray_hit_fraction: spray_pen.hit_fraction,
        spray_interception: spray_pen.interception_ratio,
        pkt4_rays_per_batch,
        pkt4_hits,
        pkt4_parity_ok,
        pkt4_mrays_per_sec,
        par_trees: PAR_TREES,
        par_metrics_ms,
        par_metrics_trees_per_sec,
        par_svf_origins: PAR_SVF_ORIGINS,
        par_svf_rays_per_origin: PAR_SVF_RAYS,
        par_svf_ms,
        par_svf_mrays_per_sec,
        svc_raw_bytes: svc_raw.len(),
        svc_comp_bytes: svc_comp.len(),
        raw_b_per_brick,
        comp_b_per_brick,
        raw_encode_ms,
        raw_encode_kbricks_per_s,
        raw_encode_mb_per_s,
        raw_decode_ms,
        raw_decode_kbricks_per_s,
        raw_decode_mb_per_s,
        comp_encode_ms,
        comp_encode_kbricks_per_s,
        comp_encode_mb_per_s,
        comp_decode_ms,
        comp_decode_kbricks_per_s,
        comp_decode_mb_per_s,
        gicp_ms,
        caliper_ms,
        gicp_iterations: final_tf.iterations,
        trans_err_mm,
        final_cal_m,
        caliper_err_mm,
        caliper_rmse_mm: final_cal_rmse_m * 1000.0,
        plot_points: plot_pts.len(),
        plot_bricks,
        plot_voxelize_ms,
        plot_canopy_metrics_ms,
        plot_svc1_compress_ms,
        plot_svc1_decompress_ms,
        plot_comp_bytes: plot_svc_comp.len(),
        plot_bytes_per_brick,
        plot_dda_mrays_per_s,
    };

    if json {
        println!("{}", report.format_json());
    } else {
        println!(
            "=== SubVoxelCrown Benchmark (simd={}, parallel={}) ===",
            report.simd_backend, report.parallel_enabled
        );
        println!(
            "voxel_ev    : points={} bricks={} ev={:.4} m^3 median={:.3} ms ({:.1} trees/s)",
            report.tree_points,
            report.tree_bricks,
            report.last_ev,
            report.ev_median_ms,
            report.trees_per_sec
        );
        println!(
            "voxel_split : voxelize={:.3} ms canopy_metrics={:.3} ms adaptive_voxel={:.3} ms (adaptive_vs={:.4} m)",
            report.voxelize_ms,
            report.canopy_metrics_ms,
            report.adaptive_voxel_ms,
            report.adaptive_vs_m
        );
        println!(
            "dda_raycast : bricks={} throughput={:.3} M rays/s svf_256={:.4} ms (svf={:.3}, hits={}/{})",
            report.dda_bricks,
            report.dda_mrays_per_sec,
            report.svf_256_ms,
            report.svf_val,
            report.hits_total,
            report.rays_per_batch
        );
        println!(
            "dda_packet4 : bricks={} throughput={:.3} M rays/s (hits={}/{}, scalar_hits={}, parity_ok={})",
            report.dda_bricks,
            report.pkt4_mrays_per_sec,
            report.pkt4_hits,
            report.pkt4_rays_per_batch,
            report.hits_total,
            report.pkt4_parity_ok
        );
        println!(
            "spray_pen   : median={:.4} ms (rays={}, hit_frac={:.3}, interception={:.3})",
            report.spray_penetration_ms,
            report.spray_rays,
            report.spray_hit_fraction,
            report.spray_interception
        );
        println!(
            "parallel    : metrics_{}={:.3} ms ({:.1} trees/s) svf_{}x{}={:.3} ms ({:.3} M rays/s)",
            report.par_trees,
            report.par_metrics_ms,
            report.par_metrics_trees_per_sec,
            report.par_svf_origins,
            report.par_svf_rays_per_origin,
            report.par_svf_ms,
            report.par_svf_mrays_per_sec
        );
        println!(
            "svc1_wire   : bricks={} raw={} B ({:.2} B/brick) compressed={} B ({:.2} B/brick)",
            report.dda_bricks,
            report.svc_raw_bytes,
            report.raw_b_per_brick,
            report.svc_comp_bytes,
            report.comp_b_per_brick
        );
        println!(
            "svc1_encode : raw={:.4} ms ({:.1} kbricks/s, {:.1} MB/s) compressed={:.3} ms ({:.1} kbricks/s, {:.1} MB/s)",
            report.raw_encode_ms,
            report.raw_encode_kbricks_per_s,
            report.raw_encode_mb_per_s,
            report.comp_encode_ms,
            report.comp_encode_kbricks_per_s,
            report.comp_encode_mb_per_s
        );
        println!(
            "svc1_decode : raw={:.4} ms ({:.1} kbricks/s, {:.1} MB/s) compressed={:.3} ms ({:.1} kbricks/s, {:.1} MB/s)",
            report.raw_decode_ms,
            report.raw_decode_kbricks_per_s,
            report.raw_decode_mb_per_s,
            report.comp_decode_ms,
            report.comp_decode_kbricks_per_s,
            report.comp_decode_mb_per_s
        );
        println!(
            "gicp_caliper: gicp={:.3} ms ({} iters, trans_err={:.2} mm) caliper={:.3} ms (d={:.4} m, err={:.2} mm, rmse={:.2} mm)",
            report.gicp_ms,
            report.gicp_iterations,
            report.trans_err_mm,
            report.caliper_ms,
            report.final_cal_m,
            report.caliper_err_mm,
            report.caliper_rmse_mm
        );
        println!(
            "large_plot  : points={} bricks={} voxelize={:.3} ms metrics={:.3} ms svc1_comp={:.3} ms svc1_decomp={:.3} ms ({:.2} B/brick) dda={:.3} M rays/s",
            report.plot_points,
            report.plot_bricks,
            report.plot_voxelize_ms,
            report.plot_canopy_metrics_ms,
            report.plot_svc1_compress_ms,
            report.plot_svc1_decompress_ms,
            report.plot_bytes_per_brick,
            report.plot_dda_mrays_per_s
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xyz_and_csv_with_comments_and_headers() {
        let xyz = "# comment\n0.1 0.2 0.3\n-0.5 1.25 2.0\n";
        let p1 = parse_points_text(xyz).unwrap();
        assert_eq!(p1, vec![[0.1, 0.2, 0.3], [-0.5, 1.25, 2.0]]);

        let csv = "x,y,z\n0.0, 1.0, 2.0\n3.0, 4.0, 5.0\n";
        let p2 = parse_points_text(csv).unwrap();
        assert_eq!(p2, vec![[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]);
    }

    #[test]
    fn parses_negative_vec3_values() {
        assert_eq!(
            parse_vec3("-3,0,1.5", "--origin").unwrap(),
            [-3.0, 0.0, 1.5]
        );
    }

    #[test]
    fn synthetic_spray_row_includes_gap_shutoff() {
        let inputs = generate_synthetic_spray_row(4).expect("synthetic spray row");
        assert_eq!(inputs.len(), 4);
        let cells = compute_spray_map(&inputs, &SprayMapConfig::default());
        assert!(cells.iter().any(|c| c.shutoff && c.dose_l_ha == 0.0));
        assert!(cells.iter().any(|c| !c.shutoff && c.dose_l_ha > 0.0));
    }

    #[test]
    fn large_plot_reaches_multiscale_target() {
        let pts = generate_large_plot_points();
        assert_eq!(pts.len(), 200_000);
        let grid = SparseBrickGrid::from_points(&pts, 0.05).unwrap();
        assert!(
            grid.brick_count() >= 1_000,
            "expected >= 1000 bricks, got {}",
            grid.brick_count()
        );
    }

    #[test]
    fn parse_bench_args_supports_gpu_and_json_flags() {
        let def = parse_bench_args(&[]).unwrap();
        assert!(!def.gpu);
        assert!(!def.json);
        assert_eq!(def.iters_override, None);

        let gpu_only = parse_bench_args(&["--gpu".to_string()]).unwrap();
        assert!(gpu_only.gpu);
        assert!(!gpu_only.json);
        assert_eq!(gpu_only.iters_override, None);

        let all = parse_bench_args(&[
            "--gpu".to_string(),
            "--json".to_string(),
            "--iters".to_string(),
            "3".to_string(),
        ])
        .unwrap();
        assert!(all.gpu);
        assert!(all.json);
        assert_eq!(all.iters_override, Some(3));

        assert!(parse_bench_args(&["--iters".to_string(), "0".to_string()]).is_err());
        assert!(parse_bench_args(&["--nope".to_string()]).is_err());
    }

    #[cfg(not(feature = "gpu"))]
    #[test]
    fn bench_gpu_without_feature_returns_clear_error() {
        let err = cmd_bench(&["--gpu".to_string()]).unwrap_err();
        assert!(
            err.contains("--features gpu"),
            "expected --features gpu hint, got: {err}"
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_bench_json_contains_required_keys() {
        let sample = GpuBenchMetrics {
            adapter_name: "Test \"GPU\"\\0".to_string(),
            adapter_backend: "Vulkan".to_string(),
            adapter_device_type: "DiscreteGpu".to_string(),
            tree_points: 25_000,
            tree_vox_ms: 0.42,
            tree_vox_mpts_per_s: 59.52,
            plot_points: 200_000,
            plot_vox_ms: 1.85,
            plot_vox_mpts_per_s: 108.11,
            dda_bricks: 190,
            dda_rays: 200_000,
            dda_ms: 1.25,
            dda_mrays_per_sec: 160.0,
            dda_hits: 75_270,
            dda_cpu_hits: 75_270,
            dda_parity_ok: true,
            svf_rays_per_origin: 256,
            svf_single_ms: 0.08,
            svf_single_mrays_per_sec: 3.2,
            svf_single_val: 0.58,
            svf_batch_origins: 64,
            svf_batch_ms: 0.12,
            svf_batch_mrays_per_sec: 136.5,
            spray_64_ms: 0.05,
            spray_64_interception: 0.51,
            spray_1024_ms: 0.09,
            spray_1024_interception: 0.52,
            neighbors_small_bricks: 190,
            neighbors_small_ms: 0.04,
            neighbors_small_occupied: 12_345,
            neighbors_large_bricks: 1_332,
            neighbors_large_ms: 0.07,
            neighbors_large_occupied: 98_765,
        };
        let js = sample.format_json();
        assert!(js.contains("Test \\\"GPU\\\"\\\\0"));
        for key in [
            "\"gpu\"",
            "\"available\":true",
            "\"adapter\"",
            "\"backend\"",
            "\"device_type\"",
            "\"voxelize\"",
            "\"tree_ms\"",
            "\"plot_mpts_per_s\"",
            "\"dda_raycast\"",
            "\"cpu_hits\"",
            "\"parity_ok\":true",
            "\"svf_256\"",
            "\"batch_mrays_per_sec\"",
            "\"spray_penetration\"",
            "\"rays_1024_interception\"",
            "\"canopy_neighbors\"",
            "\"large_ms\"",
        ] {
            assert!(js.contains(key), "missing GPU JSON key {key} in {js}");
        }
    }

    #[test]
    fn bench_json_preserves_legacy_and_adds_new_keys() {
        let sample = BenchMetrics {
            simd_backend: "avx2",
            parallel_enabled: true,
            tree_points: 25_000,
            tree_bricks: 120,
            last_ev: 0.91234,
            ev_median_ms: 0.450,
            trees_per_sec: 2222.2,
            voxelize_ms: 0.210,
            canopy_metrics_ms: 0.230,
            adaptive_voxel_ms: 0.320,
            adaptive_vs_m: 0.048,
            dda_bricks: 205,
            rays_per_batch: 200_000,
            hits_total: 120_000,
            dda_mrays_per_sec: 18.5,
            svf_256_ms: 0.015,
            svf_val: 0.42,
            spray_penetration_ms: 0.012,
            spray_rays: 64,
            spray_hit_fraction: 0.85,
            spray_interception: 0.62,
            pkt4_rays_per_batch: 200_000,
            pkt4_hits: 120_000,
            pkt4_parity_ok: true,
            pkt4_mrays_per_sec: 24.0,
            par_trees: 16,
            par_metrics_ms: 1.800,
            par_metrics_trees_per_sec: 8888.9,
            par_svf_origins: 64,
            par_svf_rays_per_origin: 256,
            par_svf_ms: 0.140,
            par_svf_mrays_per_sec: 117.0,
            svc_raw_bytes: 14_350,
            svc_comp_bytes: 4_024,
            raw_b_per_brick: 70.0,
            comp_b_per_brick: 19.63,
            raw_encode_ms: 0.012,
            raw_encode_kbricks_per_s: 17083.3,
            raw_encode_mb_per_s: 1093.3,
            raw_decode_ms: 0.018,
            raw_decode_kbricks_per_s: 11388.9,
            raw_decode_mb_per_s: 728.9,
            comp_encode_ms: 0.250,
            comp_encode_kbricks_per_s: 820.0,
            comp_encode_mb_per_s: 52.5,
            comp_decode_ms: 0.210,
            comp_decode_kbricks_per_s: 976.2,
            comp_decode_mb_per_s: 62.5,
            gicp_ms: 2.150,
            caliper_ms: 0.180,
            gicp_iterations: 13,
            trans_err_mm: 0.27,
            final_cal_m: 0.1198,
            caliper_err_mm: 0.20,
            caliper_rmse_mm: 1.46,
            plot_points: 200_000,
            plot_bricks: 1_320,
            plot_voxelize_ms: 2.85,
            plot_canopy_metrics_ms: 3.10,
            plot_svc1_compress_ms: 1.95,
            plot_svc1_decompress_ms: 1.65,
            plot_comp_bytes: 25_900,
            plot_bytes_per_brick: 19.62,
            plot_dda_mrays_per_s: 14.2,
        };
        let js = sample.format_json();
        for key in [
            "\"simd_backend\"",
            "\"parallel_enabled\"",
            "\"voxel_ev\"",
            "\"median_ms\"",
            "\"trees_per_sec\"",
            "\"voxelize_ms\"",
            "\"canopy_metrics_ms\"",
            "\"adaptive_voxel_ms\"",
            "\"dda\"",
            "\"mrays_per_sec\"",
            "\"svf_256_ms\"",
            "\"spray_penetration_ms\"",
            "\"dda_packet4\"",
            "\"scalar_hits\"",
            "\"parity_ok\"",
            "\"parallel_batch\"",
            "\"metrics_trees_per_sec\"",
            "\"svf_mrays_per_sec\"",
            "\"svc1\"",
            "\"compressed_bytes_per_brick\"",
            "\"raw_encode_ms\"",
            "\"raw_decode_ms\"",
            "\"compressed_encode_ms\"",
            "\"compressed_decode_ms\"",
            "\"gicp_caliper\"",
            "\"translation_err_mm\"",
            "\"caliper_rmse_mm\"",
            "\"large_plot\"",
            "\"svc1_compress_ms\"",
            "\"svc1_decompress_ms\"",
            "\"dda_m_rays_per_s\"",
        ] {
            assert!(js.contains(key), "missing JSON key {key} in {js}");
        }
    }
}
