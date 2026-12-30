//! Pure-Rust WebAssembly (`wasm-bindgen`) bindings for `SubVoxelCrown`.
//!
//! Decodes `SVC1` bitmask brick streams into packed typed arrays suitable for
//! instanced WebGPU / Three.js crown inspection, and computes adaptive canopy
//! effective-volume metrics directly in the browser.

#![forbid(unsafe_code)]

use js_sys::{BigUint64Array, Float32Array, Int16Array, Object, Reflect, Uint32Array};
use sub_voxelcrown_core::{
    adaptive_voxel_size, compute_canopy_metrics, decode_svc1, encode_svc1, CanopyMetrics,
    SparseBrickGrid,
};
use wasm_bindgen::prelude::*;

/// Return the `sub-voxelcrown-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Decoded brick buffers packed for instanced WebGPU / Three.js crown preview.
#[derive(Debug, Clone)]
struct PackedBricks {
    voxel_size_m: f32,
    origin_xyz_m: [f32; 3],
    brick_count: u32,
    occupied_voxels: u32,
    bbox_bricks: [i16; 6],
    brick_coords: Vec<i16>,
    brick_coords_u32: Vec<u32>,
    brick_masks_u64: Vec<u64>,
    brick_masks_u32: Vec<u32>,
}

fn decode_svc1_packed_inner(bytes: &[u8]) -> Result<PackedBricks, String> {
    let grid = decode_svc1(bytes).map_err(|e| e.to_string())?;
    let coords = grid.coords();
    let bricks = grid.bricks();
    let bbox = grid.bbox_bricks();
    let count = bricks.len();

    let mut brick_coords = Vec::with_capacity(count * 3);
    let mut brick_coords_u32 = Vec::with_capacity(count * 3);
    for c in coords {
        brick_coords.push(c.x);
        brick_coords.push(c.y);
        brick_coords.push(c.z);
        brick_coords_u32.push((i32::from(c.x) - i32::from(bbox[0])).max(0) as u32);
        brick_coords_u32.push((i32::from(c.y) - i32::from(bbox[1])).max(0) as u32);
        brick_coords_u32.push((i32::from(c.z) - i32::from(bbox[2])).max(0) as u32);
    }

    let mut brick_masks_u64 = Vec::with_capacity(count * 8);
    let mut brick_masks_u32 = Vec::with_capacity(count * 16);
    for b in bricks {
        for &w in &b.slices {
            brick_masks_u64.push(w);
            brick_masks_u32.push((w & 0xFFFF_FFFF) as u32);
            brick_masks_u32.push((w >> 32) as u32);
        }
    }

    Ok(PackedBricks {
        voxel_size_m: grid.voxel_size_m(),
        origin_xyz_m: grid.origin_xyz_m(),
        brick_count: count as u32,
        occupied_voxels: grid.occupied_voxels(),
        bbox_bricks: bbox,
        brick_coords,
        brick_coords_u32,
        brick_masks_u64,
        brick_masks_u32,
    })
}

fn parse_flat_xyz(points_xyz: &[f32]) -> Result<Vec<[f32; 3]>, String> {
    if points_xyz.is_empty() {
        return Err("points_xyz must not be empty".into());
    }
    if !points_xyz.len().is_multiple_of(3) {
        return Err("points_xyz length must be a multiple of 3".into());
    }
    let mut pts = Vec::with_capacity(points_xyz.len() / 3);
    for chunk in points_xyz.chunks_exact(3) {
        if !chunk[0].is_finite() || !chunk[1].is_finite() || !chunk[2].is_finite() {
            return Err("points_xyz contains non-finite coordinates".into());
        }
        pts.push([chunk[0], chunk[1], chunk[2]]);
    }
    Ok(pts)
}

fn compute_metrics_inner(points_xyz: &[f32], voxel_size_m: f32) -> Result<CanopyMetrics, String> {
    if !voxel_size_m.is_finite() || voxel_size_m < 0.0 {
        return Err("voxel_size_m must be finite and >= 0".into());
    }
    let pts = parse_flat_xyz(points_xyz)?;
    let vs = if voxel_size_m == 0.0 {
        adaptive_voxel_size(&pts)
    } else {
        voxel_size_m
    };
    let grid = SparseBrickGrid::from_points(&pts, vs).map_err(|e| e.to_string())?;
    Ok(compute_canopy_metrics(&grid, &pts))
}

fn encode_svc1_inner(
    points_xyz: &[f32],
    voxel_size_m: f32,
    compressed: bool,
) -> Result<Vec<u8>, String> {
    if !voxel_size_m.is_finite() || voxel_size_m < 0.0 {
        return Err("voxel_size_m must be finite and >= 0".into());
    }
    let pts = parse_flat_xyz(points_xyz)?;
    let vs = if voxel_size_m == 0.0 {
        adaptive_voxel_size(&pts)
    } else {
        voxel_size_m
    };
    let grid = SparseBrickGrid::from_points(&pts, vs).map_err(|e| e.to_string())?;
    encode_svc1(&grid, compressed).map_err(|e| e.to_string())
}

fn set_prop(obj: &Object, key: &str, value: &JsValue) -> Result<(), JsValue> {
    let _ = Reflect::set(obj, &JsValue::from_str(key), value)?;
    Ok(())
}

/// Decode an `SVC1` byte buffer into packed typed arrays and metadata for
/// instanced WebGPU / Three.js crown preview.
///
/// Returns a JS object with fields:
/// - `voxelSizeM`: `number`
/// - `originXyzM`: `Float32Array` (length 3)
/// - `brickCount`: `number`
/// - `occupiedVoxels`: `number`
/// - `bboxBricks`: `Int16Array` (length 6)
/// - `brickCoords`: `Int16Array` (length `brickCount * 3`)
/// - `brickCoordsU32`: `Uint32Array` (length `brickCount * 3`, shifted by `bboxBricks[0..3]`)
/// - `brickMasksU64`: `BigUint64Array` (length `brickCount * 8`)
/// - `brickMasksU32`: `Uint32Array` (length `brickCount * 16`, `[lo, hi]` pairs per Z-slice)
#[wasm_bindgen]
pub fn decode_svc1_bricks(bytes: &[u8]) -> Result<JsValue, JsValue> {
    let packed = decode_svc1_packed_inner(bytes).map_err(|e| JsValue::from_str(&e))?;
    let obj = Object::new();

    set_prop(
        &obj,
        "voxelSizeM",
        &JsValue::from_f64(f64::from(packed.voxel_size_m)),
    )?;
    set_prop(
        &obj,
        "originXyzM",
        &Float32Array::from(packed.origin_xyz_m.as_slice()).into(),
    )?;
    set_prop(
        &obj,
        "brickCount",
        &JsValue::from_f64(f64::from(packed.brick_count)),
    )?;
    set_prop(
        &obj,
        "occupiedVoxels",
        &JsValue::from_f64(f64::from(packed.occupied_voxels)),
    )?;
    set_prop(
        &obj,
        "bboxBricks",
        &Int16Array::from(packed.bbox_bricks.as_slice()).into(),
    )?;
    set_prop(
        &obj,
        "brickCoords",
        &Int16Array::from(packed.brick_coords.as_slice()).into(),
    )?;
    set_prop(
        &obj,
        "brickCoordsU32",
        &Uint32Array::from(packed.brick_coords_u32.as_slice()).into(),
    )?;
    set_prop(
        &obj,
        "brickMasksU64",
        &BigUint64Array::from(packed.brick_masks_u64.as_slice()).into(),
    )?;
    set_prop(
        &obj,
        "brickMasksU32",
        &Uint32Array::from(packed.brick_masks_u32.as_slice()).into(),
    )?;

    Ok(obj.into())
}

/// Voxelize a flat `Float32Array` XYZ point cloud and encode it into `SVC1` bytes.
/// Pass `voxel_size_m == 0.0` to use the adaptive voxel size estimator.
#[wasm_bindgen]
pub fn encode_svc1_from_xyz(
    points_xyz: &[f32],
    voxel_size_m: f32,
    compressed: bool,
) -> Result<Vec<u8>, JsValue> {
    encode_svc1_inner(points_xyz, voxel_size_m, compressed).map_err(|e| JsValue::from_str(&e))
}

/// Compute adaptive canopy effective-volume and porosity metrics from a flat
/// `Float32Array` XYZ point cloud (`[x0, y0, z0, ...]`).
/// Pass `voxel_size_m == 0.0` to select the adaptive voxel size automatically.
#[wasm_bindgen]
pub fn compute_metrics_from_xyz(
    points_xyz: &[f32],
    voxel_size_m: f32,
) -> Result<JsValue, JsValue> {
    let m = compute_metrics_inner(points_xyz, voxel_size_m).map_err(|e| JsValue::from_str(&e))?;
    let obj = Object::new();

    set_prop(
        &obj,
        "voxelVolumeM3",
        &JsValue::from_f64(f64::from(m.voxel_volume_m3)),
    )?;
    set_prop(
        &obj,
        "hullVolumeM3",
        &JsValue::from_f64(f64::from(m.hull_volume_m3)),
    )?;
    set_prop(
        &obj,
        "porosityRatio",
        &JsValue::from_f64(f64::from(m.porosity_ratio)),
    )?;
    set_prop(
        &obj,
        "leafWallAreaM2",
        &JsValue::from_f64(f64::from(m.leaf_wall_area_m2)),
    )?;
    set_prop(
        &obj,
        "canopyHeightM",
        &JsValue::from_f64(f64::from(m.canopy_height_m)),
    )?;
    set_prop(
        &obj,
        "crownDiameterM",
        &JsValue::from_f64(f64::from(m.crown_diameter_m)),
    )?;
    set_prop(
        &obj,
        "voxelSizeM",
        &JsValue::from_f64(f64::from(m.voxel_size_m)),
    )?;
    set_prop(
        &obj,
        "occupiedVoxels",
        &JsValue::from_f64(f64::from(m.occupied_voxels)),
    )?;

    Ok(obj.into())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use sub_voxelcrown_core::synth::{generate_tree_point_cloud, SyntheticTreeConfig};

    #[test]
    fn wasm_inner_encode_decode_and_metrics_roundtrip() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
        let pts = generate_tree_point_cloud(&SyntheticTreeConfig {
            point_count: 2_000,
            ..SyntheticTreeConfig::default()
        });
        let mut flat = Vec::with_capacity(pts.len() * 3);
        for p in &pts {
            flat.extend_from_slice(p);
        }

        let svc = encode_svc1_inner(&flat, 0.05, true).unwrap();
        let packed = decode_svc1_packed_inner(&svc).unwrap();
        assert!(packed.brick_count > 0);
        assert!(packed.occupied_voxels > 0);
        assert_eq!(packed.brick_coords.len(), packed.brick_count as usize * 3);
        assert_eq!(
            packed.brick_coords_u32.len(),
            packed.brick_count as usize * 3
        );
        assert_eq!(
            packed.brick_masks_u64.len(),
            packed.brick_count as usize * 8
        );
        assert_eq!(
            packed.brick_masks_u32.len(),
            packed.brick_count as usize * 16
        );

        let pop_u64: u32 = packed.brick_masks_u64.iter().map(|w| w.count_ones()).sum();
        let pop_u32: u32 = packed.brick_masks_u32.iter().map(|w| w.count_ones()).sum();
        assert_eq!(pop_u64, packed.occupied_voxels);
        assert_eq!(pop_u32, packed.occupied_voxels);

        let metrics = compute_metrics_inner(&flat, 0.05).unwrap();
        assert!(metrics.voxel_volume_m3 > 0.0);
        assert!(metrics.hull_volume_m3 >= metrics.voxel_volume_m3);
        assert_eq!(metrics.occupied_voxels, packed.occupied_voxels);

        let adaptive_metrics = compute_metrics_inner(&flat, 0.0).unwrap();
        assert!(adaptive_metrics.voxel_size_m >= 0.02 && adaptive_metrics.voxel_size_m <= 0.15);
    }

    #[test]
    fn wasm_inner_rejects_bad_inputs() {
        assert!(parse_flat_xyz(&[]).is_err());
        assert!(parse_flat_xyz(&[1.0, 2.0]).is_err());
        assert!(parse_flat_xyz(&[1.0, f32::NAN, 0.0]).is_err());
        assert!(compute_metrics_inner(&[0.0, 0.0, 0.0], -0.05).is_err());
        assert!(decode_svc1_packed_inner(b"BAD!").is_err());
    }
}
