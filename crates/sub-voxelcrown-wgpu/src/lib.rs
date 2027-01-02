//! Portable `wgpu` WGSL GPU compute backend for `SubVoxelCrown`.
//!
//! Executes two-level Amanatides-Woo 3D bitmask DDA raycasting, hemispherical Sky-View
//! Factor (SVF) integration, side-row sprayer nozzle fan penetration (Beer-Lambert optical
//! depth), point-cloud dense brick voxelization, and SWAR 6-neighbor interior/boundary
//! voxel classification using baseline portable WGSL shaders validated under
//! `naga::valid::Capabilities::empty()` (no subgroups, no 64-bit integer shader
//! extensions, `<= 5` storage buffers per shader — runs identically across Vulkan, Metal,
//! DX12, and WebGPU).
//!
//! # Brick Memory Layout
//!
//! Each CPU [`Brick64`] (`[u64; 8]`, 64 bytes little-endian) is uploaded as 16 `u32` words:
//! for horizontal Z-slice `lz in 0..8`, `word[lz * 2]` holds the low 32 bits (`ly = 0..3`)
//! and `word[lz * 2 + 1]` holds the high 32 bits (`ly = 4..7`). Local voxel `(lx, ly, lz)`
//! sits at `bit = ly * 8 + lx`, word `lz * 2 + (bit >> 5)`, bit offset `bit & 31`.
//!
//! Alongside the dense 3D brick-index LUT (`dense_lut`), [`GpuBrickGrid`] uploads a
//! 1-bit-per-brick occupancy bitmask (`occ_words`, 32x smaller than `dense_lut`) so DDA,
//! SVF, and spray penetration kernels skip empty bricks from L1 cache before touching
//! `dense_lut`.
//!
//! # Zero-Reallocation Workspace Reuse
//!
//! Reuse a [`GpuWorkspace`] across sequential dispatches via
//! [`GpuBrickGrid::raycast_batch_with`], [`GpuBrickGrid::encode_raycast_into`],
//! [`GpuBrickGrid::compute_svf_batch_with`], [`GpuBrickGrid::compute_spray_penetration_with`],
//! [`GpuBrickGrid::compute_voxel_stats_with`], and [`voxelize_points_with`] to avoid
//! per-call GPU buffer and bind-group allocations.

#![forbid(unsafe_code)]

use std::fmt;
use std::mem::{align_of, size_of};
use std::num::NonZeroU64;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use sub_voxelcrown_core::{Brick64, NozzleConfig, RayHit, SparseBrickGrid, SprayPenetration};
use wgpu::util::DeviceExt;

/// Baseline WGSL source for batch two-level 3D bitmask DDA raycasting.
pub const DDA_RAYCAST_WGSL: &str = include_str!("shaders/dda_raycast.wgsl");
/// Baseline WGSL source for batch hemispherical Sky-View Factor (SVF) raycasting.
pub const SVF_HEMISPHERE_WGSL: &str = include_str!("shaders/svf_hemisphere.wgsl");
/// Baseline WGSL source for atomic GPU point-cloud dense brick voxelization.
pub const VOXELIZE_WGSL: &str = include_str!("shaders/voxelize.wgsl");
/// Baseline WGSL source for parallel SWAR 6-neighbor interior/boundary voxel popcount.
pub const CANOPY_NEIGHBORS_WGSL: &str = include_str!("shaders/canopy_neighbors.wgsl");
/// Baseline WGSL source for side-row sprayer nozzle fan optical-depth raycasting.
pub const SPRAY_PENETRATION_WGSL: &str = include_str!("shaders/spray_penetration.wgsl");

/// All WGSL compute shader modules bundled in this crate (`(filename, source)`).
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("dda_raycast.wgsl", DDA_RAYCAST_WGSL),
    ("svf_hemisphere.wgsl", SVF_HEMISPHERE_WGSL),
    ("voxelize.wgsl", VOXELIZE_WGSL),
    ("canopy_neighbors.wgsl", CANOPY_NEIGHBORS_WGSL),
    ("spray_penetration.wgsl", SPRAY_PENETRATION_WGSL),
];

/// Sentinel value stored in the GPU dense 3D brick LUT for empty brick coordinates.
pub const EMPTY_BRICK_SLOT: u32 = u32::MAX;

/// Maximum dense 3D LUT slot count (`16_777_216` slots = 64 MiB).
pub const MAX_GPU_LUT_SLOTS: usize = 16_777_216;

const WG_SIZE_64: u32 = 64;
const WG_SIZE_256: u32 = 256;
const MAX_WG_PER_DIM: u32 = 65_535;
const WORDS_PER_BRICK: usize = 16;

#[cfg(target_has_atomic = "64")]
fn next_unique_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

#[cfg(not(target_has_atomic = "64"))]
fn next_unique_id() -> u64 {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed) as u64
}

/// Error returned by [`GpuContext`], [`GpuBrickGrid`], [`GpuWorkspace`], and GPU compute helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WgpuError {
    /// No compatible `wgpu` adapter was found on this host.
    NoAdapter,
    /// Creating a `wgpu` logical device failed.
    DeviceRequest(String),
    /// Caller-supplied grid, ray, or voxelization parameters failed validation.
    InvalidInput(&'static str),
    /// Synchronous GPU staging buffer readback failed.
    ReadbackFailed(&'static str),
}

impl fmt::Display for WgpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no compatible wgpu adapter available"),
            Self::DeviceRequest(msg) => write!(f, "wgpu device request failed: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid GPU compute input: {msg}"),
            Self::ReadbackFailed(msg) => write!(f, "GPU readback failed: {msg}"),
        }
    }
}

impl std::error::Error for WgpuError {}

/// Uniform grid metadata uploaded alongside [`GpuBrickGrid`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuGridParams {
    /// Grid world-space origin `[x, y, z]` in metres.
    pub origin_xyz_m: [f32; 3],
    /// Voxel edge length in metres.
    pub voxel_size_m: f32,
    /// Inverse voxel edge length (`1.0 / voxel_size_m`).
    pub inv_voxel_size: f32,
    /// Minimum brick coordinate `[min_bx, min_by, min_bz]` of the dense LUT.
    pub min_brick_xyz: [i32; 3],
    /// Dense 3D LUT dimensions `[nx, ny, nz]` in bricks.
    pub lut_dims_xyz: [u32; 3],
    /// Number of allocated sparse bricks in the grid.
    pub brick_count: u32,
}

/// GPU ray input record (`32` bytes) for [`GpuBrickGrid::raycast_batch`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuRay {
    /// World-space ray origin `[x, y, z]` in metres.
    pub origin: [f32; 3],
    /// Maximum ray travel distance in metres.
    pub max_dist_m: f32,
    /// Ray direction `[dx, dy, dz]` (normalized in shader if non-unit).
    pub dir: [f32; 3],
    /// Padding for 16-byte alignment (set to `0.0`).
    pub _pad: f32,
}

impl GpuRay {
    /// Construct a new [`GpuRay`].
    #[inline]
    pub const fn new(origin: [f32; 3], dir: [f32; 3], max_dist_m: f32) -> Self {
        Self {
            origin,
            max_dist_m,
            dir,
            _pad: 0.0,
        }
    }
}

/// GPU raycast intersection output record (`48` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuRayHit {
    /// Non-zero (`1`) when the ray intersected an occupied voxel, `0` on miss.
    pub hit: u32,
    /// Distance along the unit ray direction from origin to hit point in metres.
    pub distance_m: f32,
    /// World-space hit position `[x, y, z]` in metres.
    pub position_m: [f32; 3],
    /// Global integer voxel coordinate `[vx, vy, vz]` of the intersected voxel.
    pub voxel: [i32; 3],
    /// Outward face normal `[-1|0|1; 3]` (`[0, 0, 0]` if ray originated inside).
    pub normal: [i32; 3],
    /// Padding for 16-byte alignment.
    pub _pad: u32,
}

impl GpuRayHit {
    /// Return `true` if this ray intersected an occupied voxel.
    #[inline]
    pub const fn is_hit(&self) -> bool {
        self.hit != 0
    }

    /// Convert to a core [`RayHit`] if this ray hit an occupied voxel.
    #[inline]
    pub fn to_ray_hit(&self) -> Option<RayHit> {
        if self.hit == 0 {
            return None;
        }
        Some(RayHit {
            distance_m: self.distance_m,
            position_m: self.position_m,
            voxel: self.voxel,
            normal: [
                self.normal[0] as i8,
                self.normal[1] as i8,
                self.normal[2] as i8,
            ],
        })
    }
}

/// GPU Sky-View Factor query origin record (`16` bytes, matches WGSL `vec4<f32>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSvfQuery {
    /// World-space query origin `[x, y, z]` in metres.
    pub origin: [f32; 3],
    /// Padding for 16-byte alignment.
    pub _pad: f32,
}

impl GpuSvfQuery {
    /// Construct a new [`GpuSvfQuery`].
    #[inline]
    pub const fn new(origin: [f32; 3]) -> Self {
        Self { origin, _pad: 0.0 }
    }
}

/// Per-ray GPU spray penetration output record (`16` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSprayRayResult {
    /// Non-zero (`1`) when the fan ray hit at least one occupied voxel, `0` on miss.
    pub hit: u32,
    /// Distance from nozzle origin to first occupied voxel in metres (`0.0` on miss).
    pub first_hit_m: f32,
    /// Accumulated occupied optical path length through the canopy in metres (`0.0` on miss).
    pub optical_depth_m: f32,
    /// Padding for 16-byte alignment.
    pub _pad: u32,
}

impl GpuSprayRayResult {
    /// Return `true` if this spray fan ray intersected an occupied voxel.
    #[inline]
    pub const fn is_hit(&self) -> bool {
        self.hit != 0
    }
}

/// Aggregate 6-neighbor voxel occupancy classification counts (`16` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuVoxelStats {
    /// Total occupied voxels across all bricks in the grid.
    pub occupied: u32,
    /// Occupied voxels with all 6 orthogonal neighbors occupied.
    pub interior: u32,
    /// Occupied voxels with fewer than 6 orthogonal neighbors occupied.
    pub boundary: u32,
    /// Padding for 16-byte alignment.
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct DispatchParams {
    count: u32,
    param_a: u32,
    dispatch_row_stride: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct SprayParams {
    origin_m: [f32; 3],
    max_dist_m: f32,
    forward: [f32; 3],
    half_angle_rad: f32,
    up_fan: [f32; 3],
    extinction_coeff: f32,
    n_rays: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct VoxelizeParams {
    origin_xyz_m: [f32; 3],
    voxel_size_m: f32,
    lut_dims_xyz: [u32; 3],
    point_count: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = {
    assert!(size_of::<GpuGridParams>() == 48);
    assert!(align_of::<GpuGridParams>() == 4);
    assert!(size_of::<GpuRay>() == 32);
    assert!(align_of::<GpuRay>() == 4);
    assert!(size_of::<GpuRayHit>() == 48);
    assert!(align_of::<GpuRayHit>() == 4);
    assert!(size_of::<GpuSvfQuery>() == 16);
    assert!(align_of::<GpuSvfQuery>() == 4);
    assert!(size_of::<GpuSprayRayResult>() == 16);
    assert!(align_of::<GpuSprayRayResult>() == 4);
    assert!(size_of::<GpuVoxelStats>() == 16);
    assert!(align_of::<GpuVoxelStats>() == 4);
    assert!(size_of::<DispatchParams>() == 16);
    assert!(size_of::<SprayParams>() == 64);
    assert!(size_of::<VoxelizeParams>() == 48);
};

/// Convert CPU [`Brick64`] bricks into little-endian `u32` words (`16` words per brick)
/// matching the GPU storage buffer layout.
pub fn bricks_to_u32_words(bricks: &[Brick64]) -> Vec<u32> {
    let mut words = Vec::with_capacity(bricks.len().saturating_mul(WORDS_PER_BRICK));
    for brick in bricks {
        for &slice in &brick.slices {
            words.push(slice as u32);
            words.push((slice >> 32) as u32);
        }
    }
    words
}

/// Reconstruct CPU [`Brick64`] bricks from little-endian `u32` words (`16` words per brick).
pub fn bricks_from_u32_words(words: &[u32]) -> Result<Vec<Brick64>, WgpuError> {
    if !words.len().is_multiple_of(WORDS_PER_BRICK) {
        return Err(WgpuError::InvalidInput(
            "u32 brick buffer length must be a multiple of 16",
        ));
    }
    let count = words.len() / WORDS_PER_BRICK;
    let mut out = Vec::with_capacity(count);
    for chunk in words.chunks_exact(WORDS_PER_BRICK) {
        let mut slices = [0u64; 8];
        for (lz, slot) in slices.iter_mut().enumerate() {
            let lo = u64::from(chunk[lz * 2]);
            let hi = u64::from(chunk[lz * 2 + 1]);
            *slot = lo | (hi << 32);
        }
        out.push(Brick64 { slices });
    }
    Ok(out)
}

/// Aggregate per-ray [`GpuSprayRayResult`] records into a [`SprayPenetration`] summary
/// matching `sub_voxelcrown_core::compute_spray_penetration`.
pub fn aggregate_spray_ray_results(
    results: &[GpuSprayRayResult],
    extinction_coeff: f32,
) -> SprayPenetration {
    let n_rays = results.len();
    if n_rays == 0 {
        return SprayPenetration::default();
    }
    let k_ext = if extinction_coeff.is_finite() {
        f64::from(extinction_coeff.max(0.0))
    } else {
        0.0
    };
    let mut hits = 0u32;
    let mut sum_first_hit = 0.0f64;
    let mut sum_optical_depth = 0.0f64;
    let mut sum_transmission = 0.0f64;

    for r in results {
        if r.hit != 0 {
            hits += 1;
            sum_first_hit += f64::from(r.first_hit_m);
            sum_optical_depth += f64::from(r.optical_depth_m);
            sum_transmission += (-k_ext * f64::from(r.optical_depth_m)).exp();
        } else {
            sum_transmission += 1.0;
        }
    }

    let n_f64 = n_rays as f64;
    let exit_transmission = (sum_transmission / n_f64).clamp(0.0, 1.0) as f32;
    let hit_fraction = (f64::from(hits) / n_f64).clamp(0.0, 1.0) as f32;
    let mean_first_hit_m = if hits > 0 {
        (sum_first_hit / f64::from(hits)) as f32
    } else {
        0.0
    };
    let mean_optical_depth_m = if hits > 0 {
        (sum_optical_depth / f64::from(hits)) as f32
    } else {
        0.0
    };

    SprayPenetration {
        hit_fraction,
        mean_first_hit_m,
        mean_optical_depth_m,
        exit_transmission,
        interception_ratio: (1.0 - exit_transmission).clamp(0.0, 1.0),
        rays_cast: n_rays as u32,
    }
}

#[inline]
fn compute_dispatch_grid(count: u32, wg_size: u32) -> (u32, u32, u32) {
    let total_wg = count.div_ceil(wg_size).max(1);
    let wg_x = total_wg.min(MAX_WG_PER_DIM);
    let wg_y = total_wg.div_ceil(wg_x);
    let row_stride = wg_x.saturating_mul(wg_size);
    (wg_x, wg_y, row_stride)
}

#[inline]
fn compute_workgroup_dispatch_grid(workgroup_count: u32) -> Result<(u32, u32, u32), WgpuError> {
    let total_wg = workgroup_count.max(1);
    let wg_x = total_wg.min(MAX_WG_PER_DIM);
    let wg_y = total_wg.div_ceil(wg_x);
    if wg_y > MAX_WG_PER_DIM {
        return Err(WgpuError::InvalidInput(
            "workgroup count exceeds 2D WebGPU dispatch limit",
        ));
    }
    Ok((wg_x, wg_y, wg_x))
}

#[inline]
fn next_grow_capacity(
    current: usize,
    needed: usize,
    elem_bytes: usize,
    max_binding_bytes: u64,
) -> Result<usize, WgpuError> {
    let max_elems = usize::try_from(max_binding_bytes / elem_bytes as u64).unwrap_or(usize::MAX);
    if needed > max_elems {
        return Err(WgpuError::InvalidInput(
            "requested GPU buffer size exceeds device storage buffer limit",
        ));
    }
    if needed <= current {
        return Ok(current);
    }
    let grown = needed
        .checked_next_power_of_two()
        .map_or(max_elems, |p| p.min(max_elems));
    Ok(grown.max(needed))
}

enum SprayPlan {
    EmptyDefault,
    Unobstructed {
        rays_cast: u32,
    },
    Dispatch {
        params: SprayParams,
        n_rays: u32,
        wg_x: u32,
        wg_y: u32,
    },
}

fn plan_spray_dispatch(grid_empty: bool, cfg: &NozzleConfig) -> Result<SprayPlan, WgpuError> {
    let n_rays = cfg.n_rays;
    if n_rays == 0 || !cfg.max_dist_m.is_finite() || cfg.max_dist_m <= 0.0 {
        return Ok(SprayPlan::EmptyDefault);
    }

    let aim_len2 = cfg.aim_dir[0] * cfg.aim_dir[0]
        + cfg.aim_dir[1] * cfg.aim_dir[1]
        + cfg.aim_dir[2] * cfg.aim_dir[2];
    if !aim_len2.is_finite() || aim_len2 <= 1e-24 {
        return Ok(SprayPlan::EmptyDefault);
    }

    let n_rays_u32 = u32::try_from(n_rays)
        .map_err(|_| WgpuError::InvalidInput("spray ray count exceeds u32::MAX"))?;

    if !cfg.origin_m[0].is_finite() || !cfg.origin_m[1].is_finite() || !cfg.origin_m[2].is_finite()
    {
        return Ok(SprayPlan::EmptyDefault);
    }
    if grid_empty {
        return Ok(SprayPlan::Unobstructed {
            rays_cast: n_rays_u32,
        });
    }

    if !cfg.fan_half_angle_rad.is_finite() || !cfg.extinction_coeff.is_finite() {
        return Err(WgpuError::InvalidInput(
            "spray fan_half_angle_rad and extinction_coeff must be finite",
        ));
    }

    let inv_aim = 1.0 / aim_len2.sqrt();
    let forward = [
        cfg.aim_dir[0] * inv_aim,
        cfg.aim_dir[1] * inv_aim,
        cfg.aim_dir[2] * inv_aim,
    ];

    let ref_up = if forward[2].abs() < 0.95 {
        [0.0f32, 0.0, 1.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    let dot_up = forward[0] * ref_up[0] + forward[1] * ref_up[1] + forward[2] * ref_up[2];
    let ux = ref_up[0] - dot_up * forward[0];
    let uy = ref_up[1] - dot_up * forward[1];
    let uz = ref_up[2] - dot_up * forward[2];
    let inv_u = 1.0 / (ux * ux + uy * uy + uz * uz).max(1e-24).sqrt();
    let up_fan = [ux * inv_u, uy * inv_u, uz * inv_u];

    let half_angle_rad = cfg
        .fan_half_angle_rad
        .abs()
        .min(std::f32::consts::FRAC_PI_2);
    let k_ext = cfg.extinction_coeff.max(0.0);
    let (wg_x, wg_y, row_stride) = compute_dispatch_grid(n_rays_u32, WG_SIZE_64);

    let params = SprayParams {
        origin_m: cfg.origin_m,
        max_dist_m: cfg.max_dist_m,
        forward,
        half_angle_rad,
        up_fan,
        extinction_coeff: k_ext,
        n_rays: n_rays_u32,
        dispatch_row_stride: row_stride,
        _pad0: 0,
        _pad1: 0,
    };

    Ok(SprayPlan::Dispatch {
        params,
        n_rays: n_rays_u32,
        wg_x,
        wg_y,
    })
}

fn validate_voxelize_args(
    origin: [f32; 3],
    voxel_size_m: f32,
    lut_dims: [u32; 3],
) -> Result<usize, WgpuError> {
    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(WgpuError::InvalidInput(
            "voxel_size_m must be finite and > 0",
        ));
    }
    if !origin[0].is_finite() || !origin[1].is_finite() || !origin[2].is_finite() {
        return Err(WgpuError::InvalidInput("origin coordinates must be finite"));
    }
    let total_bricks = (lut_dims[0] as usize)
        .checked_mul(lut_dims[1] as usize)
        .and_then(|xy| xy.checked_mul(lut_dims[2] as usize))
        .ok_or(WgpuError::InvalidInput("lut_dims brick count overflow"))?;
    if total_bricks == 0 || total_bricks > MAX_GPU_LUT_SLOTS {
        return Err(WgpuError::InvalidInput(
            "lut_dims product must be in 1..=MAX_GPU_LUT_SLOTS",
        ));
    }
    Ok(total_bricks)
}

fn uniform_entry(binding: u32, size: usize) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size as u64),
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

struct Pipelines {
    dda_bgl: wgpu::BindGroupLayout,
    dda_pipeline: wgpu::ComputePipeline,

    svf_bgl: wgpu::BindGroupLayout,
    svf_pipeline: wgpu::ComputePipeline,

    spray_bgl: wgpu::BindGroupLayout,
    spray_pipeline: wgpu::ComputePipeline,

    voxelize_bgl: wgpu::BindGroupLayout,
    voxelize_pipeline: wgpu::ComputePipeline,

    neighbors_bgl: wgpu::BindGroupLayout,
    neighbors_pipeline: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        // 5 storage buffers (<= 6 baseline WebGPU limit):
        // bricks, dense_lut, occ_words, input, output.
        let grid_occ_query_entries = [
            uniform_entry(0, size_of::<GpuGridParams>()),
            uniform_entry(1, size_of::<DispatchParams>()),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, false),
        ];

        let dda_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subvc-dda-bgl"),
            entries: &grid_occ_query_entries,
        });
        let dda_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subvc-dda-layout"),
            bind_group_layouts: &[&dda_bgl],
            push_constant_ranges: &[],
        });
        let dda_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subvc-dda-shader"),
            source: wgpu::ShaderSource::Wgsl(DDA_RAYCAST_WGSL.into()),
        });
        let dda_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subvc-dda-pipeline"),
            layout: Some(&dda_layout),
            module: &dda_module,
            entry_point: Some("dda_raycast"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let svf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subvc-svf-bgl"),
            entries: &grid_occ_query_entries,
        });
        let svf_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subvc-svf-layout"),
            bind_group_layouts: &[&svf_bgl],
            push_constant_ranges: &[],
        });
        let svf_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subvc-svf-shader"),
            source: wgpu::ShaderSource::Wgsl(SVF_HEMISPHERE_WGSL.into()),
        });
        let svf_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subvc-svf-pipeline"),
            layout: Some(&svf_layout),
            module: &svf_module,
            entry_point: Some("svf_hemisphere"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // 4 storage buffers: bricks, dense_lut, occ_words, out_rays.
        let spray_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subvc-spray-bgl"),
            entries: &[
                uniform_entry(0, size_of::<GpuGridParams>()),
                uniform_entry(1, size_of::<SprayParams>()),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        });
        let spray_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subvc-spray-layout"),
            bind_group_layouts: &[&spray_bgl],
            push_constant_ranges: &[],
        });
        let spray_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subvc-spray-shader"),
            source: wgpu::ShaderSource::Wgsl(SPRAY_PENETRATION_WGSL.into()),
        });
        let spray_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subvc-spray-pipeline"),
            layout: Some(&spray_layout),
            module: &spray_module,
            entry_point: Some("spray_penetration"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let voxelize_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subvc-voxelize-bgl"),
            entries: &[
                uniform_entry(0, size_of::<VoxelizeParams>()),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let voxelize_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subvc-voxelize-layout"),
            bind_group_layouts: &[&voxelize_bgl],
            push_constant_ranges: &[],
        });
        let voxelize_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subvc-voxelize-shader"),
            source: wgpu::ShaderSource::Wgsl(VOXELIZE_WGSL.into()),
        });
        let voxelize_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subvc-voxelize-pipeline"),
            layout: Some(&voxelize_layout),
            module: &voxelize_module,
            entry_point: Some("voxelize_points"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // 4 storage buffers: bricks, dense_lut, brick_coords, stats.
        let neighbors_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subvc-neighbors-bgl"),
            entries: &[
                uniform_entry(0, size_of::<GpuGridParams>()),
                uniform_entry(1, size_of::<DispatchParams>()),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
        });
        let neighbors_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subvc-neighbors-layout"),
            bind_group_layouts: &[&neighbors_bgl],
            push_constant_ranges: &[],
        });
        let neighbors_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subvc-neighbors-shader"),
            source: wgpu::ShaderSource::Wgsl(CANOPY_NEIGHBORS_WGSL.into()),
        });
        let neighbors_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subvc-neighbors-pipeline"),
            layout: Some(&neighbors_layout),
            module: &neighbors_module,
            entry_point: Some("canopy_neighbors"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            dda_bgl,
            dda_pipeline,
            svf_bgl,
            svf_pipeline,
            spray_bgl,
            spray_pipeline,
            voxelize_bgl,
            voxelize_pipeline,
            neighbors_bgl,
            neighbors_pipeline,
        }
    }
}

/// Portable metadata describing the `wgpu` adapter backing a [`GpuContext`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuAdapterInfo {
    /// Human-readable adapter name reported by the graphics backend.
    pub name: String,
    /// Graphics backend name (e.g. `"Vulkan"`, `"Metal"`, `"Dx12"`, `"Gl"`, `"BrowserWebGpu"`).
    pub backend: String,
    /// Adapter device class (e.g. `"DiscreteGpu"`, `"IntegratedGpu"`, `"VirtualGpu"`, `"Cpu"`).
    pub device_type: String,
}

impl GpuAdapterInfo {
    fn from_wgpu(info: &wgpu::AdapterInfo) -> Self {
        Self {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
        }
    }

    fn external_default() -> Self {
        Self {
            name: "external-device".to_string(),
            backend: "Unknown".to_string(),
            device_type: "Other".to_string(),
        }
    }
}

/// Shared `wgpu` device, queue, and pre-compiled baseline WGSL compute pipelines.
///
/// Construct once via [`Self::request_default`], [`Self::new_blocking`] (native), or
/// [`Self::from_device_queue`] (to share an existing host/WebGPU device), then reuse
/// across [`GpuBrickGrid`] uploads, [`GpuWorkspace`] scratch pools, and compute dispatches.
pub struct GpuContext {
    id: u64,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_info: GpuAdapterInfo,
    pipelines: Pipelines,
}

impl GpuContext {
    /// Wrap an existing `wgpu` device and queue, pre-compiling all compute pipelines.
    ///
    /// Portable across native backends (Vulkan, Metal, DX12) and `wasm32-unknown-unknown`.
    pub fn from_device_queue(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        Self::from_device_queue_with_info(device, queue, GpuAdapterInfo::external_default())
    }

    fn from_device_queue_with_info(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_info: GpuAdapterInfo,
    ) -> Self {
        let pipelines = Pipelines::new(&device);
        Self {
            id: next_unique_id(),
            device,
            queue,
            adapter_info,
            pipelines,
        }
    }

    /// Asynchronously request a default high-performance `wgpu` adapter and device.
    ///
    /// Portable across native backends and `wasm32-unknown-unknown`.
    pub async fn request_default() -> Result<Self, WgpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .ok_or(WgpuError::NoAdapter)?;

        let adapter_info = GpuAdapterInfo::from_wgpu(&adapter.get_info());

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("sub-voxelcrown-wgpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|err| WgpuError::DeviceRequest(err.to_string()))?;

        Ok(Self::from_device_queue_with_info(
            Arc::new(device),
            Arc::new(queue),
            adapter_info,
        ))
    }

    /// Synchronously request a default `wgpu` adapter and device on native platforms.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Self, WgpuError> {
        pollster::block_on(Self::request_default())
    }

    /// Borrow metadata describing the underlying `wgpu` adapter.
    #[inline]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.adapter_info
    }

    /// Borrow the underlying `wgpu::Device`.
    #[inline]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Borrow the underlying `wgpu::Queue`.
    #[inline]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Borrow the shared `Arc<wgpu::Device>`.
    #[inline]
    pub fn device_arc(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    /// Borrow the shared `Arc<wgpu::Queue>`.
    #[inline]
    pub fn queue_arc(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
}

/// Reusable grow-only GPU scratch buffer pool and bind-group cache.
///
/// Eliminates per-dispatch GPU storage/staging/uniform buffer allocations and bind-group
/// rebuilds when executing repeated DDA raycasts, SVF queries, spray penetration fans,
/// voxelization passes, or 6-neighbor voxel statistics against a [`GpuBrickGrid`].
///
/// Buffers grow monotonically using power-of-two capacity steps; shrinking batch sizes
/// reuse existing allocations with zero stale-data leakage.
///
/// # Single-Submit-Per-Workspace Contract
///
/// Every `encode_*_into` method stages uniform and input uploads via `wgpu::Queue::write_buffer`,
/// which executes *before* the next `queue.submit(...)`, and writes results into a single
/// workspace-owned output buffer per operation. Therefore:
/// - Encode **at most one** pass of a given operation (`raycast`, `svf`, `spray`, `voxelize`,
///   or `voxel_stats`) per `queue.submit(...)` on a given [`GpuWorkspace`]. Calling the same
///   `encode_*_into` twice before submitting overwrites the staged uniform/input buffer of the
///   first pass before it executes.
/// - Submit (and finish consuming any workspace output buffer) between sequential reuses of the
///   same operation on one workspace, or allocate separate [`GpuWorkspace`] instances (or use the
///   caller-owned `encode_*_pass` methods) for multi-encode command buffers and pipelined
///   in-flight submissions.
#[derive(Default)]
pub struct GpuWorkspace {
    context_id: u64,
    allocation_count: u64,
    bind_group_rebuilds: u64,

    // DDA raycast scratch pool
    ray_cap: usize,
    rays_buf: Option<wgpu::Buffer>,
    hits_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    hits_readback_cap: usize,
    #[cfg(not(target_arch = "wasm32"))]
    hits_readback_buf: Option<wgpu::Buffer>,
    dda_dispatch_buf: Option<wgpu::Buffer>,
    dda_bg: Option<(u64, wgpu::BindGroup)>,

    // SVF hemisphere scratch pool
    svf_cap: usize,
    svf_queries_buf: Option<wgpu::Buffer>,
    svf_out_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    svf_readback_cap: usize,
    #[cfg(not(target_arch = "wasm32"))]
    svf_readback_buf: Option<wgpu::Buffer>,
    svf_dispatch_buf: Option<wgpu::Buffer>,
    svf_bg: Option<(u64, wgpu::BindGroup)>,
    svf_queries_scratch: Vec<GpuSvfQuery>,

    // Spray penetration scratch pool
    spray_cap: usize,
    spray_out_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    spray_readback_cap: usize,
    #[cfg(not(target_arch = "wasm32"))]
    spray_readback_buf: Option<wgpu::Buffer>,
    spray_params_buf: Option<wgpu::Buffer>,
    spray_bg: Option<(u64, wgpu::BindGroup)>,

    // Voxelize scratch pool
    vox_point_cap: usize,
    vox_brick_cap: usize,
    vox_points_buf: Option<wgpu::Buffer>,
    vox_bricks_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    vox_readback_brick_cap: usize,
    #[cfg(not(target_arch = "wasm32"))]
    vox_readback_buf: Option<wgpu::Buffer>,
    vox_params_buf: Option<wgpu::Buffer>,
    vox_bg: Option<wgpu::BindGroup>,
    vox_points_scratch: Vec<[f32; 4]>,

    // Voxel stats scratch pool
    stats_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    stats_readback_buf: Option<wgpu::Buffer>,
    neighbors_dispatch_buf: Option<wgpu::Buffer>,
    neighbors_bg: Option<(u64, wgpu::BindGroup)>,
}

impl GpuWorkspace {
    /// Create an empty grow-only [`GpuWorkspace`]. Buffers are allocated lazily on first use.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Release all cached GPU buffers and bind groups while keeping counters reset.
    pub fn clear(&mut self) {
        self.context_id = 0;
        self.ray_cap = 0;
        self.rays_buf = None;
        self.hits_buf = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.hits_readback_cap = 0;
            self.hits_readback_buf = None;
        }
        self.dda_dispatch_buf = None;
        self.dda_bg = None;

        self.svf_cap = 0;
        self.svf_queries_buf = None;
        self.svf_out_buf = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.svf_readback_cap = 0;
            self.svf_readback_buf = None;
        }
        self.svf_dispatch_buf = None;
        self.svf_bg = None;
        self.svf_queries_scratch.clear();

        self.spray_cap = 0;
        self.spray_out_buf = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.spray_readback_cap = 0;
            self.spray_readback_buf = None;
        }
        self.spray_params_buf = None;
        self.spray_bg = None;

        self.vox_point_cap = 0;
        self.vox_brick_cap = 0;
        self.vox_points_buf = None;
        self.vox_bricks_buf = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.vox_readback_brick_cap = 0;
            self.vox_readback_buf = None;
        }
        self.vox_params_buf = None;
        self.vox_bg = None;
        self.vox_points_scratch.clear();

        self.stats_buf = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.stats_readback_buf = None;
        }
        self.neighbors_dispatch_buf = None;
        self.neighbors_bg = None;
    }

    #[inline]
    fn bind_context(&mut self, ctx: &GpuContext) {
        if self.context_id != ctx.id {
            if self.context_id != 0 {
                self.clear();
            }
            self.context_id = ctx.id;
        }
    }

    /// Current allocated ray capacity for DDA raycasts.
    #[inline]
    pub const fn raycast_capacity(&self) -> usize {
        self.ray_cap
    }

    /// Current allocated query capacity for SVF dispatches.
    #[inline]
    pub const fn svf_capacity(&self) -> usize {
        self.svf_cap
    }

    /// Current allocated fan-ray capacity for spray penetration dispatches.
    #[inline]
    pub const fn spray_capacity(&self) -> usize {
        self.spray_cap
    }

    /// Current allocated point capacity for GPU voxelization.
    #[inline]
    pub const fn voxelize_point_capacity(&self) -> usize {
        self.vox_point_cap
    }

    /// Current allocated dense brick capacity for GPU voxelization.
    #[inline]
    pub const fn voxelize_brick_capacity(&self) -> usize {
        self.vox_brick_cap
    }

    /// Cumulative number of GPU buffer allocations performed by this workspace.
    #[inline]
    pub const fn allocation_count(&self) -> u64 {
        self.allocation_count
    }

    /// Cumulative number of GPU bind-group constructions performed by this workspace.
    #[inline]
    pub const fn bind_group_rebuilds(&self) -> u64 {
        self.bind_group_rebuilds
    }

    /// Borrow the workspace's DDA rays input buffer (`STORAGE | COPY_DST`), if allocated.
    #[inline]
    pub fn rays_buffer(&self) -> Option<&wgpu::Buffer> {
        self.rays_buf.as_ref()
    }

    /// Borrow the workspace's DDA hits output buffer (`STORAGE | COPY_SRC`), if allocated.
    #[inline]
    pub fn hits_buffer(&self) -> Option<&wgpu::Buffer> {
        self.hits_buf.as_ref()
    }

    /// Borrow the workspace's SVF query input buffer (`STORAGE | COPY_DST`), if allocated.
    #[inline]
    pub fn svf_queries_buffer(&self) -> Option<&wgpu::Buffer> {
        self.svf_queries_buf.as_ref()
    }

    /// Borrow the workspace's SVF output buffer (`STORAGE | COPY_SRC`), if allocated.
    #[inline]
    pub fn svf_out_buffer(&self) -> Option<&wgpu::Buffer> {
        self.svf_out_buf.as_ref()
    }

    /// Borrow the workspace's spray per-ray output buffer (`STORAGE | COPY_SRC`), if allocated.
    #[inline]
    pub fn spray_rays_buffer(&self) -> Option<&wgpu::Buffer> {
        self.spray_out_buf.as_ref()
    }

    /// Borrow the workspace's voxelization points input buffer (`STORAGE | COPY_DST`), if allocated.
    #[inline]
    pub fn voxelize_points_buffer(&self) -> Option<&wgpu::Buffer> {
        self.vox_points_buf.as_ref()
    }

    /// Borrow the workspace's voxelization dense bricks output buffer (`STORAGE | COPY_SRC | COPY_DST`), if allocated.
    #[inline]
    pub fn voxelize_bricks_buffer(&self) -> Option<&wgpu::Buffer> {
        self.vox_bricks_buf.as_ref()
    }

    /// Borrow the workspace's 16-byte voxel stats buffer (`STORAGE | COPY_SRC | COPY_DST`), if allocated.
    #[inline]
    pub fn voxel_stats_buffer(&self) -> Option<&wgpu::Buffer> {
        self.stats_buf.as_ref()
    }

    fn ensure_raycast_buffers(&mut self, ctx: &GpuContext, needed: usize) -> Result<(), WgpuError> {
        self.bind_context(ctx);
        let max_binding = ctx.device.limits().max_storage_buffer_binding_size as u64;
        if self.dda_dispatch_buf.is_none() {
            self.dda_dispatch_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-dda-dispatch"),
                size: size_of::<DispatchParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.allocation_count += 1;
            self.dda_bg = None;
        }
        let new_cap =
            next_grow_capacity(self.ray_cap, needed, size_of::<GpuRayHit>(), max_binding)?;
        if new_cap > self.ray_cap || self.rays_buf.is_none() || self.hits_buf.is_none() {
            let rays_bytes = (new_cap as u64) * (size_of::<GpuRay>() as u64);
            let hits_bytes = (new_cap as u64) * (size_of::<GpuRayHit>() as u64);
            self.rays_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-rays"),
                size: rays_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.hits_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-hits"),
                size: hits_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.ray_cap = new_cap;
            self.allocation_count += 2;
            self.dda_bg = None;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_raycast_readback(&mut self, ctx: &GpuContext) {
        if self.hits_readback_cap < self.ray_cap || self.hits_readback_buf.is_none() {
            let hits_bytes = (self.ray_cap as u64) * (size_of::<GpuRayHit>() as u64);
            self.hits_readback_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-hits-readback"),
                size: hits_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.hits_readback_cap = self.ray_cap;
            self.allocation_count += 1;
        }
    }

    fn ensure_svf_buffers(&mut self, ctx: &GpuContext, needed: usize) -> Result<(), WgpuError> {
        self.bind_context(ctx);
        let max_binding = ctx.device.limits().max_storage_buffer_binding_size as u64;
        if self.svf_dispatch_buf.is_none() {
            self.svf_dispatch_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-svf-dispatch"),
                size: size_of::<DispatchParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.allocation_count += 1;
            self.svf_bg = None;
        }
        let new_cap =
            next_grow_capacity(self.svf_cap, needed, size_of::<GpuSvfQuery>(), max_binding)?;
        if new_cap > self.svf_cap || self.svf_queries_buf.is_none() || self.svf_out_buf.is_none() {
            let q_bytes = (new_cap as u64) * (size_of::<GpuSvfQuery>() as u64);
            let out_bytes = ((new_cap as u64) * (size_of::<f32>() as u64)).max(16);
            self.svf_queries_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-svf-queries"),
                size: q_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.svf_out_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-svf-out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.svf_cap = new_cap;
            self.allocation_count += 2;
            self.svf_bg = None;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_svf_readback(&mut self, ctx: &GpuContext) {
        if self.svf_readback_cap < self.svf_cap || self.svf_readback_buf.is_none() {
            let out_bytes = ((self.svf_cap as u64) * (size_of::<f32>() as u64)).max(16);
            self.svf_readback_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-svf-readback"),
                size: out_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.svf_readback_cap = self.svf_cap;
            self.allocation_count += 1;
        }
    }

    fn ensure_spray_buffers(&mut self, ctx: &GpuContext, needed: usize) -> Result<(), WgpuError> {
        self.bind_context(ctx);
        let max_binding = ctx.device.limits().max_storage_buffer_binding_size as u64;
        if self.spray_params_buf.is_none() {
            self.spray_params_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-spray-params"),
                size: size_of::<SprayParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.allocation_count += 1;
            self.spray_bg = None;
        }
        let new_cap = next_grow_capacity(
            self.spray_cap,
            needed,
            size_of::<GpuSprayRayResult>(),
            max_binding,
        )?;
        if new_cap > self.spray_cap || self.spray_out_buf.is_none() {
            let out_bytes = (new_cap as u64) * (size_of::<GpuSprayRayResult>() as u64);
            self.spray_out_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-spray-out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.spray_cap = new_cap;
            self.allocation_count += 1;
            self.spray_bg = None;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_spray_readback(&mut self, ctx: &GpuContext) {
        if self.spray_readback_cap < self.spray_cap || self.spray_readback_buf.is_none() {
            let out_bytes = (self.spray_cap as u64) * (size_of::<GpuSprayRayResult>() as u64);
            self.spray_readback_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-spray-readback"),
                size: out_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.spray_readback_cap = self.spray_cap;
            self.allocation_count += 1;
        }
    }

    fn ensure_voxelize_buffers(
        &mut self,
        ctx: &GpuContext,
        needed_points: usize,
        needed_bricks: usize,
    ) -> Result<(), WgpuError> {
        self.bind_context(ctx);
        let max_binding = ctx.device.limits().max_storage_buffer_binding_size as u64;
        if self.vox_params_buf.is_none() {
            self.vox_params_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-voxelize-params"),
                size: size_of::<VoxelizeParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.allocation_count += 1;
            self.vox_bg = None;
        }

        if needed_points > 0 {
            let new_pt_cap = next_grow_capacity(
                self.vox_point_cap,
                needed_points,
                size_of::<[f32; 4]>(),
                max_binding,
            )?;
            if new_pt_cap > self.vox_point_cap || self.vox_points_buf.is_none() {
                let pt_bytes = (new_pt_cap as u64) * (size_of::<[f32; 4]>() as u64);
                self.vox_points_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("subvc-ws-voxelize-points"),
                    size: pt_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.vox_point_cap = new_pt_cap;
                self.allocation_count += 1;
                self.vox_bg = None;
            }
        }

        let brick_stride = WORDS_PER_BRICK * size_of::<u32>();
        let new_brick_cap =
            next_grow_capacity(self.vox_brick_cap, needed_bricks, brick_stride, max_binding)?;
        if new_brick_cap > self.vox_brick_cap || self.vox_bricks_buf.is_none() {
            let brick_bytes = (new_brick_cap as u64) * (brick_stride as u64);
            self.vox_bricks_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-voxelize-bricks"),
                size: brick_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.vox_brick_cap = new_brick_cap;
            self.allocation_count += 1;
            self.vox_bg = None;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_voxelize_readback(&mut self, ctx: &GpuContext) {
        if self.vox_readback_brick_cap < self.vox_brick_cap || self.vox_readback_buf.is_none() {
            let brick_bytes =
                (self.vox_brick_cap as u64) * ((WORDS_PER_BRICK * size_of::<u32>()) as u64);
            self.vox_readback_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-voxelize-readback"),
                size: brick_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.vox_readback_brick_cap = self.vox_brick_cap;
            self.allocation_count += 1;
        }
    }

    fn ensure_voxel_stats_buffers(&mut self, ctx: &GpuContext) {
        self.bind_context(ctx);
        if self.neighbors_dispatch_buf.is_none() {
            self.neighbors_dispatch_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-neighbors-dispatch"),
                size: size_of::<DispatchParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.allocation_count += 1;
            self.neighbors_bg = None;
        }
        if self.stats_buf.is_none() {
            self.stats_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-voxel-stats"),
                size: size_of::<GpuVoxelStats>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.allocation_count += 1;
            self.neighbors_bg = None;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_voxel_stats_readback(&mut self, ctx: &GpuContext) {
        if self.stats_readback_buf.is_none() {
            self.stats_readback_buf = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subvc-ws-voxel-stats-readback"),
                size: size_of::<GpuVoxelStats>() as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.allocation_count += 1;
        }
    }
}

/// GPU-resident sparse `8x8x8` bitmask voxel grid with dense 3D brick LUT and 1-bit occupancy mask.
pub struct GpuBrickGrid {
    id: u64,
    params: GpuGridParams,
    occ_word_count: usize,
    params_buf: wgpu::Buffer,
    bricks_buf: wgpu::Buffer,
    dense_lut_buf: wgpu::Buffer,
    occ_words_buf: wgpu::Buffer,
    brick_coords_buf: wgpu::Buffer,
}

struct GridUploadData {
    params: GpuGridParams,
    bricks_u32: Vec<u32>,
    dense_lut: Vec<u32>,
    occ_words: Vec<u32>,
    brick_coords: Vec<[u32; 4]>,
}

fn build_grid_buffers_data(grid: &SparseBrickGrid) -> Result<GridUploadData, WgpuError> {
    let brick_count = u32::try_from(grid.brick_count())
        .map_err(|_| WgpuError::InvalidInput("brick count exceeds u32::MAX"))?;

    if grid.is_empty() {
        let params = GpuGridParams {
            origin_xyz_m: grid.origin_xyz_m(),
            voxel_size_m: grid.voxel_size_m(),
            inv_voxel_size: grid.inv_voxel_size(),
            min_brick_xyz: [0, 0, 0],
            lut_dims_xyz: [0, 0, 0],
            brick_count: 0,
        };
        return Ok(GridUploadData {
            params,
            bricks_u32: vec![0u32; WORDS_PER_BRICK],
            dense_lut: vec![EMPTY_BRICK_SLOT],
            occ_words: vec![0u32; 1],
            brick_coords: vec![[0u32; 4]],
        });
    }

    let bb = grid.bbox_bricks();
    let min_bx = i32::from(bb[0]);
    let min_by = i32::from(bb[1]);
    let min_bz = i32::from(bb[2]);
    let nx = (i32::from(bb[3]) - min_bx + 1) as usize;
    let ny = (i32::from(bb[4]) - min_by + 1) as usize;
    let nz = (i32::from(bb[5]) - min_bz + 1) as usize;
    let lut_len = nx
        .checked_mul(ny)
        .and_then(|xy| xy.checked_mul(nz))
        .ok_or(WgpuError::InvalidInput("dense brick LUT size overflow"))?;
    if lut_len > MAX_GPU_LUT_SLOTS {
        return Err(WgpuError::InvalidInput(
            "grid bounding box exceeds MAX_GPU_LUT_SLOTS",
        ));
    }

    let mut dense_lut = vec![EMPTY_BRICK_SLOT; lut_len];
    let mut occ_words = vec![0u32; lut_len.div_ceil(32).max(1)];
    let mut brick_coords = Vec::with_capacity(grid.brick_count());
    let stride_z = nx * ny;
    let bricks = grid.bricks();
    for (idx, &coord) in grid.coords().iter().enumerate() {
        let rx = (i32::from(coord.x) - min_bx) as usize;
        let ry = (i32::from(coord.y) - min_by) as usize;
        let rz = (i32::from(coord.z) - min_bz) as usize;
        let lut_idx = rz * stride_z + ry * nx + rx;
        dense_lut[lut_idx] = idx as u32;
        if bricks[idx].slices.iter().any(|&s| s != 0) {
            occ_words[lut_idx >> 5] |= 1u32 << (lut_idx & 31);
        }
        brick_coords.push([rx as u32, ry as u32, rz as u32, 0u32]);
    }

    let bricks_u32 = bricks_to_u32_words(bricks);
    let params = GpuGridParams {
        origin_xyz_m: grid.origin_xyz_m(),
        voxel_size_m: grid.voxel_size_m(),
        inv_voxel_size: grid.inv_voxel_size(),
        min_brick_xyz: [min_bx, min_by, min_bz],
        lut_dims_xyz: [nx as u32, ny as u32, nz as u32],
        brick_count,
    };
    Ok(GridUploadData {
        params,
        bricks_u32,
        dense_lut,
        occ_words,
        brick_coords,
    })
}

impl GpuBrickGrid {
    /// Upload a CPU [`SparseBrickGrid`] into GPU storage and uniform buffers.
    pub fn upload(ctx: &GpuContext, grid: &SparseBrickGrid) -> Result<Self, WgpuError> {
        let GridUploadData {
            params,
            bricks_u32,
            dense_lut,
            occ_words,
            brick_coords,
        } = build_grid_buffers_data(grid)?;

        let max_binding = ctx.device.limits().max_storage_buffer_binding_size as u64;
        if (bricks_u32.len() * size_of::<u32>()) as u64 > max_binding
            || (dense_lut.len() * size_of::<u32>()) as u64 > max_binding
            || (occ_words.len() * size_of::<u32>()) as u64 > max_binding
            || (brick_coords.len() * size_of::<[u32; 4]>()) as u64 > max_binding
        {
            return Err(WgpuError::InvalidInput(
                "grid buffer exceeds device max_storage_buffer_binding_size",
            ));
        }

        let occ_word_count = occ_words.len();
        let params_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-grid-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bricks_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-grid-bricks"),
                contents: bytemuck::cast_slice(&bricks_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let dense_lut_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-grid-dense-lut"),
                contents: bytemuck::cast_slice(&dense_lut),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let occ_words_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-grid-occ-words"),
                contents: bytemuck::cast_slice(&occ_words),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let brick_coords_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-grid-brick-coords"),
                contents: bytemuck::cast_slice(&brick_coords),
                usage: wgpu::BufferUsages::STORAGE,
            });

        Ok(Self {
            id: next_unique_id(),
            params,
            occ_word_count,
            params_buf,
            bricks_buf,
            dense_lut_buf,
            occ_words_buf,
            brick_coords_buf,
        })
    }

    /// Return uploaded grid metadata.
    #[inline]
    pub const fn params(&self) -> GpuGridParams {
        self.params
    }

    /// Number of sparse bricks uploaded to the GPU.
    #[inline]
    pub const fn brick_count(&self) -> u32 {
        self.params.brick_count
    }

    /// Number of `u32` words in the 1-bit-per-brick occupancy bitmask buffer.
    #[inline]
    pub const fn occ_word_count(&self) -> usize {
        self.occ_word_count
    }

    /// Return `true` if the uploaded grid contains zero bricks.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.params.brick_count == 0
    }

    /// Borrow the GPU storage buffer containing `16 * brick_count` little-endian `u32` brick words.
    #[inline]
    pub fn bricks_buffer(&self) -> &wgpu::Buffer {
        &self.bricks_buf
    }

    /// Borrow the GPU dense 3D brick-index LUT storage buffer (`EMPTY_BRICK_SLOT` sentinel).
    #[inline]
    pub fn dense_lut_buffer(&self) -> &wgpu::Buffer {
        &self.dense_lut_buf
    }

    /// Borrow the GPU 1-bit-per-brick dense occupancy bitmask storage buffer (`array<u32>`).
    #[inline]
    pub fn occ_words_buffer(&self) -> &wgpu::Buffer {
        &self.occ_words_buf
    }

    /// Borrow the GPU per-brick relative `(rx, ry, rz, 0)` coordinate storage buffer.
    #[inline]
    pub fn brick_coords_buffer(&self) -> &wgpu::Buffer {
        &self.brick_coords_buf
    }

    /// Borrow the GPU [`GpuGridParams`] uniform buffer.
    #[inline]
    pub fn params_buffer(&self) -> &wgpu::Buffer {
        &self.params_buf
    }

    /// Encode a zero-readback GPU DDA raycast compute pass into `encoder` using caller-owned buffers.
    ///
    /// `rays_buf` must hold at least `ray_count` [`GpuRay`] records (`STORAGE`), and
    /// `hits_buf` must have capacity for at least `ray_count` [`GpuRayHit`] records (`STORAGE`).
    /// Portable across native backends and `wasm32-unknown-unknown`.
    pub fn encode_raycast_pass(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        rays_buf: &wgpu::Buffer,
        hits_buf: &wgpu::Buffer,
        ray_count: u32,
    ) -> Result<(), WgpuError> {
        if ray_count == 0 {
            return Ok(());
        }
        let (wg_x, wg_y, row_stride) = compute_dispatch_grid(ray_count, WG_SIZE_64);
        let dispatch = DispatchParams {
            count: ray_count,
            param_a: 0,
            dispatch_row_stride: row_stride,
            _pad: 0,
        };
        let dispatch_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-dda-dispatch"),
                contents: bytemuck::bytes_of(&dispatch),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subvc-dda-bg"),
            layout: &ctx.pipelines.dda_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dispatch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.bricks_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.dense_lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.occ_words_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: rays_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: hits_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subvc-dda-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipelines.dda_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }

    /// Upload `rays` and encode a zero-readback GPU DDA raycast compute pass into `encoder`
    /// using reusable buffers and a cached bind group inside `ws`.
    ///
    /// After submission, the first `rays.len()` [`GpuRayHit`] records reside in
    /// [`GpuWorkspace::hits_buffer`]. Portable across native backends and `wasm32-unknown-unknown`.
    ///
    /// # Single-Submit Rule
    ///
    /// Uses `queue.write_buffer` into `ws`'s reusable buffers; callers **must** submit `encoder`
    /// before calling `encode_raycast_into` again on the same `ws`, or use separate
    /// [`GpuWorkspace`] instances / [`Self::encode_raycast_pass`] for multiple raycast passes in
    /// one submission.
    pub fn encode_raycast_into(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        rays: &[GpuRay],
        ws: &mut GpuWorkspace,
    ) -> Result<(), WgpuError> {
        if rays.is_empty() {
            return Ok(());
        }
        let ray_count = u32::try_from(rays.len())
            .map_err(|_| WgpuError::InvalidInput("ray count exceeds u32::MAX"))?;
        ws.ensure_raycast_buffers(ctx, rays.len())?;

        let (wg_x, wg_y, row_stride) = compute_dispatch_grid(ray_count, WG_SIZE_64);
        let dispatch = DispatchParams {
            count: ray_count,
            param_a: 0,
            dispatch_row_stride: row_stride,
            _pad: 0,
        };
        let dispatch_buf = ws.dda_dispatch_buf.as_ref().expect("allocated above");
        let rays_buf = ws.rays_buf.as_ref().expect("allocated above");
        let hits_buf = ws.hits_buf.as_ref().expect("allocated above");

        ctx.queue
            .write_buffer(dispatch_buf, 0, bytemuck::bytes_of(&dispatch));
        ctx.queue
            .write_buffer(rays_buf, 0, bytemuck::cast_slice(rays));

        let rebuild_bg = !matches!(ws.dda_bg, Some((gid, _)) if gid == self.id);
        if rebuild_bg {
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("subvc-ws-dda-bg"),
                layout: &ctx.pipelines.dda_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dispatch_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.bricks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.dense_lut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.occ_words_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: rays_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: hits_buf.as_entire_binding(),
                    },
                ],
            });
            ws.dda_bg = Some((self.id, bg));
            ws.bind_group_rebuilds += 1;
        }

        let (_, bg) = ws.dda_bg.as_ref().expect("cached above");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subvc-ws-dda-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipelines.dda_pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }

    /// Encode a zero-readback GPU hemispherical SVF compute pass into `encoder`.
    ///
    /// `queries_buf` must hold at least `query_count` [`GpuSvfQuery`] records (`STORAGE`),
    /// and `out_svf_buf` must have capacity for at least `query_count` `f32` values (`STORAGE`).
    /// Portable across native backends and `wasm32-unknown-unknown`.
    pub fn encode_svf_pass(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        queries_buf: &wgpu::Buffer,
        out_svf_buf: &wgpu::Buffer,
        query_count: u32,
        n_rays: u32,
    ) -> Result<(), WgpuError> {
        if query_count == 0 {
            return Ok(());
        }
        if n_rays > u32::MAX - WG_SIZE_64 {
            return Err(WgpuError::InvalidInput(
                "SVF ray count exceeds workgroup stride limit",
            ));
        }
        let (wg_x, wg_y, row_stride) = compute_workgroup_dispatch_grid(query_count)?;
        let dispatch = DispatchParams {
            count: query_count,
            param_a: n_rays,
            dispatch_row_stride: row_stride,
            _pad: 0,
        };
        let dispatch_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-svf-dispatch"),
                contents: bytemuck::bytes_of(&dispatch),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subvc-svf-bg"),
            layout: &ctx.pipelines.svf_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dispatch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.bricks_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.dense_lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.occ_words_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: queries_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_svf_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subvc-svf-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipelines.svf_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }

    /// Upload `origins` and encode a zero-readback GPU hemispherical SVF compute pass into
    /// `encoder` using reusable buffers and a cached bind group inside `ws`.
    ///
    /// Portable across native backends and `wasm32-unknown-unknown`.
    ///
    /// # Single-Submit Rule
    ///
    /// Uses `queue.write_buffer` into `ws`'s reusable buffers; callers **must** submit `encoder`
    /// before calling `encode_svf_into` again on the same `ws`, or use separate
    /// [`GpuWorkspace`] instances / [`Self::encode_svf_pass`] for multiple SVF passes in one
    /// submission.
    pub fn encode_svf_into(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        origins: &[[f32; 3]],
        n_rays: u32,
        ws: &mut GpuWorkspace,
    ) -> Result<(), WgpuError> {
        if origins.is_empty() {
            return Ok(());
        }
        if n_rays > u32::MAX - WG_SIZE_64 {
            return Err(WgpuError::InvalidInput(
                "SVF ray count exceeds workgroup stride limit",
            ));
        }
        let query_count = u32::try_from(origins.len())
            .map_err(|_| WgpuError::InvalidInput("SVF query count exceeds u32::MAX"))?;
        ws.ensure_svf_buffers(ctx, origins.len())?;

        ws.svf_queries_scratch.clear();
        ws.svf_queries_scratch
            .extend(origins.iter().copied().map(GpuSvfQuery::new));

        let (wg_x, wg_y, row_stride) = compute_workgroup_dispatch_grid(query_count)?;
        let dispatch = DispatchParams {
            count: query_count,
            param_a: n_rays,
            dispatch_row_stride: row_stride,
            _pad: 0,
        };
        let dispatch_buf = ws.svf_dispatch_buf.as_ref().expect("allocated above");
        let queries_buf = ws.svf_queries_buf.as_ref().expect("allocated above");
        let out_buf = ws.svf_out_buf.as_ref().expect("allocated above");

        ctx.queue
            .write_buffer(dispatch_buf, 0, bytemuck::bytes_of(&dispatch));
        ctx.queue.write_buffer(
            queries_buf,
            0,
            bytemuck::cast_slice(&ws.svf_queries_scratch),
        );

        let rebuild_bg = !matches!(ws.svf_bg, Some((gid, _)) if gid == self.id);
        if rebuild_bg {
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("subvc-ws-svf-bg"),
                layout: &ctx.pipelines.svf_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dispatch_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.bricks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.dense_lut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.occ_words_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: queries_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            ws.svf_bg = Some((self.id, bg));
            ws.bind_group_rebuilds += 1;
        }

        let (_, bg) = ws.svf_bg.as_ref().expect("cached above");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subvc-ws-svf-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipelines.svf_pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }

    /// Encode a zero-readback GPU side-row sprayer nozzle penetration compute pass into `encoder`.
    ///
    /// Writes `n_rays` [`GpuSprayRayResult`] records into `out_rays_buf` (`STORAGE`) and returns
    /// the number of fan rays dispatched (`0` if `cfg` has zero rays or invalid direction/distance).
    /// Portable across native backends and `wasm32-unknown-unknown`.
    pub fn encode_spray_penetration_pass(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        out_rays_buf: &wgpu::Buffer,
        cfg: &NozzleConfig,
    ) -> Result<u32, WgpuError> {
        let plan = plan_spray_dispatch(self.is_empty(), cfg)?;
        let (params, n_rays, wg_x, wg_y) = match plan {
            SprayPlan::EmptyDefault => return Ok(0),
            SprayPlan::Unobstructed { rays_cast } => {
                // Dispatch with empty-grid sentinel so shader zeroes all `rays_cast` slots.
                let (wg_x, wg_y, row_stride) = compute_dispatch_grid(rays_cast, WG_SIZE_64);
                let params = SprayParams {
                    origin_m: [0.0; 3],
                    max_dist_m: 0.0,
                    forward: [1.0, 0.0, 0.0],
                    half_angle_rad: 0.0,
                    up_fan: [0.0, 0.0, 1.0],
                    extinction_coeff: 0.0,
                    n_rays: rays_cast,
                    dispatch_row_stride: row_stride,
                    _pad0: 0,
                    _pad1: 0,
                };
                (params, rays_cast, wg_x, wg_y)
            }
            SprayPlan::Dispatch {
                params,
                n_rays,
                wg_x,
                wg_y,
                ..
            } => (params, n_rays, wg_x, wg_y),
        };

        let params_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-spray-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subvc-spray-bg"),
            layout: &ctx.pipelines.spray_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.bricks_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.dense_lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.occ_words_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_rays_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subvc-spray-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipelines.spray_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(n_rays)
    }

    /// Encode a zero-readback GPU spray penetration pass into `encoder` using reusable buffers
    /// and a cached bind group inside `ws`.
    ///
    /// Returns the number of fan rays written into [`GpuWorkspace::spray_rays_buffer`].
    /// Portable across native backends and `wasm32-unknown-unknown`.
    ///
    /// # Single-Submit Rule
    ///
    /// Uses `queue.write_buffer` into `ws`'s reusable parameter buffer; callers **must** submit
    /// `encoder` before calling `encode_spray_penetration_into` again on the same `ws`, or use
    /// separate [`GpuWorkspace`] instances / [`Self::encode_spray_penetration_pass`] for multiple
    /// spray passes in one submission.
    pub fn encode_spray_penetration_into(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cfg: &NozzleConfig,
        ws: &mut GpuWorkspace,
    ) -> Result<u32, WgpuError> {
        let plan = plan_spray_dispatch(self.is_empty(), cfg)?;
        let (params, n_rays, wg_x, wg_y) = match plan {
            SprayPlan::EmptyDefault => return Ok(0),
            SprayPlan::Unobstructed { rays_cast } => {
                let (wg_x, wg_y, row_stride) = compute_dispatch_grid(rays_cast, WG_SIZE_64);
                let params = SprayParams {
                    origin_m: [0.0; 3],
                    max_dist_m: 0.0,
                    forward: [1.0, 0.0, 0.0],
                    half_angle_rad: 0.0,
                    up_fan: [0.0, 0.0, 1.0],
                    extinction_coeff: 0.0,
                    n_rays: rays_cast,
                    dispatch_row_stride: row_stride,
                    _pad0: 0,
                    _pad1: 0,
                };
                (params, rays_cast, wg_x, wg_y)
            }
            SprayPlan::Dispatch {
                params,
                n_rays,
                wg_x,
                wg_y,
                ..
            } => (params, n_rays, wg_x, wg_y),
        };

        ws.ensure_spray_buffers(ctx, n_rays as usize)?;
        let params_buf = ws.spray_params_buf.as_ref().expect("allocated above");
        let out_buf = ws.spray_out_buf.as_ref().expect("allocated above");
        ctx.queue
            .write_buffer(params_buf, 0, bytemuck::bytes_of(&params));

        let rebuild_bg = !matches!(ws.spray_bg, Some((gid, _)) if gid == self.id);
        if rebuild_bg {
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("subvc-ws-spray-bg"),
                layout: &ctx.pipelines.spray_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.bricks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.dense_lut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.occ_words_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            ws.spray_bg = Some((self.id, bg));
            ws.bind_group_rebuilds += 1;
        }

        let (_, bg) = ws.spray_bg.as_ref().expect("cached above");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subvc-ws-spray-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipelines.spray_pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(n_rays)
    }

    /// Encode a zero-readback GPU 6-neighbor interior/boundary voxel statistics pass into `encoder`.
    ///
    /// Clears the first 16 bytes of `stats_buf` (`STORAGE | COPY_DST`) before accumulating
    /// `[occupied, interior, boundary, 0]` (`GpuVoxelStats`). Portable across native and `wasm32`.
    pub fn encode_voxel_stats_pass(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        stats_buf: &wgpu::Buffer,
    ) -> Result<(), WgpuError> {
        encoder.clear_buffer(stats_buf, 0, Some(size_of::<GpuVoxelStats>() as u64));
        if self.is_empty() {
            return Ok(());
        }
        let (wg_x, wg_y, row_stride) = compute_dispatch_grid(self.params.brick_count, WG_SIZE_64);
        let dispatch = DispatchParams {
            count: self.params.brick_count,
            param_a: 0,
            dispatch_row_stride: row_stride,
            _pad: 0,
        };
        let dispatch_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-neighbors-dispatch"),
                contents: bytemuck::bytes_of(&dispatch),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subvc-neighbors-bg"),
            layout: &ctx.pipelines.neighbors_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dispatch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.bricks_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.dense_lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.brick_coords_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: stats_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subvc-neighbors-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipelines.neighbors_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }

    /// Encode a zero-readback GPU 6-neighbor voxel statistics pass into `encoder` using
    /// reusable buffers and a cached bind group inside `ws`.
    ///
    /// Portable across native backends and `wasm32-unknown-unknown`.
    ///
    /// # Single-Submit Rule
    ///
    /// Uses `queue.write_buffer` into `ws`'s reusable dispatch buffer; callers **must** submit
    /// `encoder` before calling `encode_voxel_stats_into` again on the same `ws`, or use
    /// separate [`GpuWorkspace`] instances / [`Self::encode_voxel_stats_pass`] for multiple
    /// stats passes in one submission.
    pub fn encode_voxel_stats_into(
        &self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        ws: &mut GpuWorkspace,
    ) -> Result<(), WgpuError> {
        ws.ensure_voxel_stats_buffers(ctx);
        let stats_buf = ws.stats_buf.as_ref().expect("allocated above");
        encoder.clear_buffer(stats_buf, 0, Some(size_of::<GpuVoxelStats>() as u64));
        if self.is_empty() {
            return Ok(());
        }

        let (wg_x, wg_y, row_stride) = compute_dispatch_grid(self.params.brick_count, WG_SIZE_64);
        let dispatch = DispatchParams {
            count: self.params.brick_count,
            param_a: 0,
            dispatch_row_stride: row_stride,
            _pad: 0,
        };
        let dispatch_buf = ws.neighbors_dispatch_buf.as_ref().expect("allocated above");
        ctx.queue
            .write_buffer(dispatch_buf, 0, bytemuck::bytes_of(&dispatch));

        let rebuild_bg = !matches!(ws.neighbors_bg, Some((gid, _)) if gid == self.id);
        if rebuild_bg {
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("subvc-ws-neighbors-bg"),
                layout: &ctx.pipelines.neighbors_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dispatch_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.bricks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.dense_lut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.brick_coords_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: stats_buf.as_entire_binding(),
                    },
                ],
            });
            ws.neighbors_bg = Some((self.id, bg));
            ws.bind_group_rebuilds += 1;
        }

        let (_, bg) = ws.neighbors_bg.as_ref().expect("cached above");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("subvc-ws-neighbors-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipelines.neighbors_pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }

    /// Cast a batch of 3D DDA rays on the GPU and synchronously read back [`GpuRayHit`] results.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn raycast_batch(
        &self,
        ctx: &GpuContext,
        rays: &[GpuRay],
    ) -> Result<Vec<GpuRayHit>, WgpuError> {
        let mut ws = GpuWorkspace::new();
        self.raycast_batch_with(ctx, rays, &mut ws)
    }

    /// Cast a batch of 3D DDA rays on the GPU reusing scratch buffers and bind groups in `ws`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn raycast_batch_with(
        &self,
        ctx: &GpuContext,
        rays: &[GpuRay],
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<GpuRayHit>, WgpuError> {
        if rays.is_empty() {
            return Ok(Vec::new());
        }
        let hits_bytes = (rays.len() as u64)
            .checked_mul(size_of::<GpuRayHit>() as u64)
            .ok_or(WgpuError::InvalidInput("hits buffer size overflow"))?;

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("subvc-dda-enc"),
            });
        self.encode_raycast_into(ctx, &mut encoder, rays, ws)?;
        ws.ensure_raycast_readback(ctx);
        let hits_buf = ws.hits_buf.as_ref().expect("allocated above");
        let readback_buf = ws.hits_readback_buf.as_ref().expect("allocated above");
        encoder.copy_buffer_to_buffer(hits_buf, 0, readback_buf, 0, hits_bytes);
        let sub = ctx.queue.submit(Some(encoder.finish()));

        readback_pod_vec(&ctx.device, readback_buf, hits_bytes, Some(sub))
    }

    /// Compute hemispherical Sky-View Factor (SVF) for a batch of query origins on the GPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_svf_batch(
        &self,
        ctx: &GpuContext,
        origins: &[[f32; 3]],
        n_rays: u32,
    ) -> Result<Vec<f32>, WgpuError> {
        let mut ws = GpuWorkspace::new();
        self.compute_svf_batch_with(ctx, origins, n_rays, &mut ws)
    }

    /// Compute hemispherical Sky-View Factor (SVF) for `origins` reusing scratch buffers in `ws`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_svf_batch_with(
        &self,
        ctx: &GpuContext,
        origins: &[[f32; 3]],
        n_rays: u32,
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<f32>, WgpuError> {
        if origins.is_empty() {
            return Ok(Vec::new());
        }
        let out_bytes = (origins.len() as u64)
            .checked_mul(size_of::<f32>() as u64)
            .ok_or(WgpuError::InvalidInput("SVF output buffer size overflow"))?;

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("subvc-svf-enc"),
            });
        self.encode_svf_into(ctx, &mut encoder, origins, n_rays, ws)?;
        ws.ensure_svf_readback(ctx);
        let out_buf = ws.svf_out_buf.as_ref().expect("allocated above");
        let readback_buf = ws.svf_readback_buf.as_ref().expect("allocated above");
        encoder.copy_buffer_to_buffer(out_buf, 0, readback_buf, 0, out_bytes);
        let sub = ctx.queue.submit(Some(encoder.finish()));

        readback_pod_vec(&ctx.device, readback_buf, out_bytes, Some(sub))
    }

    /// Cast a side-row sprayer nozzle fan on the GPU and compute Beer-Lambert penetration statistics
    /// matching `sub_voxelcrown_core::compute_spray_penetration`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_spray_penetration(
        &self,
        ctx: &GpuContext,
        cfg: &NozzleConfig,
    ) -> Result<SprayPenetration, WgpuError> {
        let mut ws = GpuWorkspace::new();
        self.compute_spray_penetration_with(ctx, cfg, &mut ws)
    }

    /// Cast a side-row sprayer nozzle fan on the GPU reusing scratch buffers and bind groups in `ws`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_spray_penetration_with(
        &self,
        ctx: &GpuContext,
        cfg: &NozzleConfig,
        ws: &mut GpuWorkspace,
    ) -> Result<SprayPenetration, WgpuError> {
        match plan_spray_dispatch(self.is_empty(), cfg)? {
            SprayPlan::EmptyDefault => Ok(SprayPenetration::default()),
            SprayPlan::Unobstructed { rays_cast } => Ok(SprayPenetration {
                hit_fraction: 0.0,
                mean_first_hit_m: 0.0,
                mean_optical_depth_m: 0.0,
                exit_transmission: 1.0,
                interception_ratio: 0.0,
                rays_cast,
            }),
            SprayPlan::Dispatch { params, n_rays, .. } => {
                let k_ext = params.extinction_coeff;
                let out_bytes = (n_rays as u64)
                    .checked_mul(size_of::<GpuSprayRayResult>() as u64)
                    .ok_or(WgpuError::InvalidInput("spray output buffer size overflow"))?;

                let mut encoder =
                    ctx.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("subvc-spray-enc"),
                        });
                let dispatched = self.encode_spray_penetration_into(ctx, &mut encoder, cfg, ws)?;
                debug_assert_eq!(dispatched, n_rays);
                ws.ensure_spray_readback(ctx);
                let out_buf = ws.spray_out_buf.as_ref().expect("allocated above");
                let readback_buf = ws.spray_readback_buf.as_ref().expect("allocated above");
                encoder.copy_buffer_to_buffer(out_buf, 0, readback_buf, 0, out_bytes);
                let sub = ctx.queue.submit(Some(encoder.finish()));

                readback_mapped(&ctx.device, readback_buf, out_bytes, Some(sub), |data| {
                    let ray_results: &[GpuSprayRayResult] = bytemuck::cast_slice(data);
                    Ok(aggregate_spray_ray_results(ray_results, k_ext))
                })
            }
        }
    }

    /// Compute exact 6-neighbor occupied/interior/boundary voxel counts on the GPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_voxel_stats(&self, ctx: &GpuContext) -> Result<GpuVoxelStats, WgpuError> {
        let mut ws = GpuWorkspace::new();
        self.compute_voxel_stats_with(ctx, &mut ws)
    }

    /// Compute exact 6-neighbor occupied/interior/boundary voxel counts reusing buffers in `ws`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_voxel_stats_with(
        &self,
        ctx: &GpuContext,
        ws: &mut GpuWorkspace,
    ) -> Result<GpuVoxelStats, WgpuError> {
        if self.is_empty() {
            return Ok(GpuVoxelStats::default());
        }
        let stats_bytes = size_of::<GpuVoxelStats>() as u64;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("subvc-neighbors-enc"),
            });
        self.encode_voxel_stats_into(ctx, &mut encoder, ws)?;
        ws.ensure_voxel_stats_readback(ctx);
        let stats_buf = ws.stats_buf.as_ref().expect("allocated above");
        let readback_buf = ws.stats_readback_buf.as_ref().expect("allocated above");
        encoder.copy_buffer_to_buffer(stats_buf, 0, readback_buf, 0, stats_bytes);
        let sub = ctx.queue.submit(Some(encoder.finish()));

        readback_mapped(&ctx.device, readback_buf, stats_bytes, Some(sub), |data| {
            let vals: &[GpuVoxelStats] = bytemuck::cast_slice(data);
            vals.first()
                .copied()
                .ok_or(WgpuError::ReadbackFailed("missing voxel stats record"))
        })
    }
}

/// Encode a zero-readback GPU point-cloud dense brick voxelization pass into `encoder`.
///
/// - `points_buf` must hold at least `point_count` `vec4<f32>` (`[x, y, z, 0.0]`) records (`STORAGE`).
/// - `bricks_buf` must hold at least `lut_dims[0] * lut_dims[1] * lut_dims[2] * 16` `u32` words
///   (`STORAGE`). Existing occupancy bits in `bricks_buf` are preserved via `atomicOr` so callers
///   can either clear `bricks_buf` beforehand or accumulate multiple point batches.
/// - Portable across native backends and `wasm32-unknown-unknown`.
#[allow(clippy::too_many_arguments)]
pub fn encode_voxelize_pass(
    ctx: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    points_buf: &wgpu::Buffer,
    bricks_buf: &wgpu::Buffer,
    point_count: u32,
    origin: [f32; 3],
    voxel_size_m: f32,
    lut_dims: [u32; 3],
) -> Result<(), WgpuError> {
    let _total_bricks = validate_voxelize_args(origin, voxel_size_m, lut_dims)?;
    if point_count == 0 {
        return Ok(());
    }

    let (wg_x, wg_y, row_stride) = compute_dispatch_grid(point_count, WG_SIZE_256);
    let params = VoxelizeParams {
        origin_xyz_m: origin,
        voxel_size_m,
        lut_dims_xyz: lut_dims,
        point_count,
        dispatch_row_stride: row_stride,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let params_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("subvc-voxelize-params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("subvc-voxelize-bg"),
        layout: &ctx.pipelines.voxelize_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: points_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: bricks_buf.as_entire_binding(),
            },
        ],
    });

    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("subvc-voxelize-pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipelines.voxelize_pipeline);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(wg_x, wg_y, 1);
    Ok(())
}

/// Upload `points`, clear the active dense brick range, and encode a zero-readback GPU
/// voxelization pass into `encoder` using reusable buffers and a cached bind group inside `ws`.
///
/// Validates that all point coordinates are finite before encoding (returning
/// [`WgpuError::InvalidInput`] on any `NaN` or `±Inf` coordinate).
/// After submission, the dense bricks reside in [`GpuWorkspace::voxelize_bricks_buffer`].
/// Portable across native backends and `wasm32-unknown-unknown`.
///
/// # Single-Submit Rule
///
/// Uses `queue.write_buffer` into `ws`'s reusable parameter and point buffers; callers **must**
/// submit `encoder` before calling `encode_voxelize_into` again on the same `ws`, or use separate
/// [`GpuWorkspace`] instances / [`encode_voxelize_pass`] for multiple voxelization passes in one
/// submission.
#[allow(clippy::too_many_arguments)]
pub fn encode_voxelize_into(
    ctx: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    points: &[[f32; 3]],
    origin: [f32; 3],
    voxel_size_m: f32,
    lut_dims: [u32; 3],
    ws: &mut GpuWorkspace,
) -> Result<(), WgpuError> {
    let total_bricks = validate_voxelize_args(origin, voxel_size_m, lut_dims)?;
    for &[x, y, z] in points {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(WgpuError::InvalidInput("point coordinates must be finite"));
        }
    }
    let brick_bytes = (total_bricks as u64)
        .checked_mul((WORDS_PER_BRICK * size_of::<u32>()) as u64)
        .ok_or(WgpuError::InvalidInput("brick output buffer size overflow"))?;

    ws.ensure_voxelize_buffers(ctx, points.len(), total_bricks)?;
    let bricks_buf = ws.vox_bricks_buf.as_ref().expect("allocated above");
    encoder.clear_buffer(bricks_buf, 0, Some(brick_bytes));

    if points.is_empty() {
        return Ok(());
    }

    let point_count = u32::try_from(points.len())
        .map_err(|_| WgpuError::InvalidInput("point count exceeds u32::MAX"))?;
    let (wg_x, wg_y, row_stride) = compute_dispatch_grid(point_count, WG_SIZE_256);
    let params = VoxelizeParams {
        origin_xyz_m: origin,
        voxel_size_m,
        lut_dims_xyz: lut_dims,
        point_count,
        dispatch_row_stride: row_stride,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };

    ws.vox_points_scratch.clear();
    ws.vox_points_scratch
        .extend(points.iter().map(|&[x, y, z]| [x, y, z, 0.0]));

    let params_buf = ws.vox_params_buf.as_ref().expect("allocated above");
    let points_buf = ws.vox_points_buf.as_ref().expect("allocated above");
    ctx.queue
        .write_buffer(params_buf, 0, bytemuck::bytes_of(&params));
    ctx.queue
        .write_buffer(points_buf, 0, bytemuck::cast_slice(&ws.vox_points_scratch));

    if ws.vox_bg.is_none() {
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subvc-ws-voxelize-bg"),
            layout: &ctx.pipelines.voxelize_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: points_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bricks_buf.as_entire_binding(),
                },
            ],
        });
        ws.vox_bg = Some(bg);
        ws.bind_group_rebuilds += 1;
    }

    let bg = ws.vox_bg.as_ref().expect("cached above");
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("subvc-ws-voxelize-pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipelines.voxelize_pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(wg_x, wg_y, 1);
    Ok(())
}

/// Voxelize 3D metric points on the GPU into a dense 3D brick array of [`Brick64`].
///
/// Output bricks are ordered linearly as `(bz * lut_dims[1] + by) * lut_dims[0] + bx`
/// for `0 <= bx < lut_dims[0]`, `0 <= by < lut_dims[1]`, `0 <= bz < lut_dims[2]`.
/// Points falling outside `[0, lut_dims * 8)` voxels relative to `origin` are ignored.
#[cfg(not(target_arch = "wasm32"))]
pub fn voxelize_points_gpu(
    ctx: &GpuContext,
    points: &[[f32; 3]],
    origin: [f32; 3],
    voxel_size_m: f32,
    lut_dims: [u32; 3],
) -> Result<Vec<Brick64>, WgpuError> {
    let mut ws = GpuWorkspace::new();
    voxelize_points_with(ctx, points, origin, voxel_size_m, lut_dims, &mut ws)
}

/// Voxelize 3D metric points on the GPU reusing scratch buffers and bind groups in `ws`.
#[cfg(not(target_arch = "wasm32"))]
pub fn voxelize_points_with(
    ctx: &GpuContext,
    points: &[[f32; 3]],
    origin: [f32; 3],
    voxel_size_m: f32,
    lut_dims: [u32; 3],
    ws: &mut GpuWorkspace,
) -> Result<Vec<Brick64>, WgpuError> {
    let total_bricks = validate_voxelize_args(origin, voxel_size_m, lut_dims)?;
    if points.is_empty() {
        return Ok(vec![Brick64::EMPTY; total_bricks]);
    }

    let brick_bytes = (total_bricks as u64)
        .checked_mul((WORDS_PER_BRICK * size_of::<u32>()) as u64)
        .ok_or(WgpuError::InvalidInput("brick output buffer size overflow"))?;

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subvc-voxelize-enc"),
        });
    encode_voxelize_into(
        ctx,
        &mut encoder,
        points,
        origin,
        voxel_size_m,
        lut_dims,
        ws,
    )?;
    ws.ensure_voxelize_readback(ctx);
    let bricks_buf = ws.vox_bricks_buf.as_ref().expect("allocated above");
    let readback_buf = ws.vox_readback_buf.as_ref().expect("allocated above");
    encoder.copy_buffer_to_buffer(bricks_buf, 0, readback_buf, 0, brick_bytes);
    let sub = ctx.queue.submit(Some(encoder.finish()));

    readback_mapped(&ctx.device, readback_buf, brick_bytes, Some(sub), |data| {
        let words: &[u32] = bytemuck::cast_slice(data);
        bricks_from_u32_words(words)
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn readback_mapped<R, F>(
    device: &wgpu::Device,
    readback_buf: &wgpu::Buffer,
    byte_len: u64,
    submission: Option<wgpu::SubmissionIndex>,
    decode: F,
) -> Result<R, WgpuError>
where
    F: FnOnce(&[u8]) -> Result<R, WgpuError>,
{
    let slice = readback_buf.slice(..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });

    if let Some(sub) = submission {
        device.poll(wgpu::Maintain::WaitForSubmissionIndex(sub));
    } else {
        device.poll(wgpu::Maintain::Wait);
    }

    let map_res = match rx.try_recv() {
        Ok(res) => Ok(res),
        Err(std::sync::mpsc::TryRecvError::Empty) => {
            device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|_| WgpuError::ReadbackFailed("buffer map callback dropped"))
        }
        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
            Err(WgpuError::ReadbackFailed("buffer map callback dropped"))
        }
    };

    match map_res {
        Ok(Ok(())) => {
            struct UnmapGuard<'a> {
                buf: &'a wgpu::Buffer,
            }
            impl Drop for UnmapGuard<'_> {
                fn drop(&mut self) {
                    self.buf.unmap();
                }
            }
            let _guard = UnmapGuard { buf: readback_buf };
            let data = slice.get_mapped_range();
            decode(&data)
        }
        Ok(Err(_)) => Err(WgpuError::ReadbackFailed("buffer map_async failed")),
        Err(e) => Err(e),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn readback_pod_vec<T: Pod>(
    device: &wgpu::Device,
    readback_buf: &wgpu::Buffer,
    byte_len: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> Result<Vec<T>, WgpuError> {
    readback_mapped(device, readback_buf, byte_len, submission, |data| {
        let typed: &[T] = bytemuck::cast_slice(data);
        Ok(typed.to_vec())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brick64_u32_word_roundtrip_preserves_exact_bit_layout() {
        let mut b0 = Brick64::EMPTY;
        b0.set(0, 0, 0);
        b0.set(7, 3, 0);
        b0.set(0, 4, 0);
        b0.set(7, 7, 7);
        b0.set(5, 2, 4);

        let mut b1 = Brick64::FULL;
        b1.clear(3, 5, 2);

        let words = bricks_to_u32_words(&[b0, b1]);
        assert_eq!(words.len(), 32);

        // Verify exact bit position in little-endian u32 word layout for (5, 2, 4).
        let bit = 2u32 * 8 + 5;
        let word_idx = 4usize * 2 + (bit >> 5) as usize;
        assert_ne!(words[word_idx] & (1u32 << (bit & 31)), 0);

        // Verify bit (0, 4, 0) sits at word 1, bit 0 (high 32-bit half of slice 0).
        assert_ne!(words[1] & 1u32, 0);

        let decoded = bricks_from_u32_words(&words).unwrap();
        assert_eq!(decoded, vec![b0, b1]);
    }

    #[test]
    fn occ_words_match_dense_lut_occupancy_bit_exact() {
        let pts = [
            [0.05, 0.05, 0.05], // brick (0,0,0)
            [2.45, 0.85, 1.65], // brick (3,1,2)
            [0.85, 1.65, 0.05], // brick (1,2,0)
        ];
        let grid = SparseBrickGrid::from_points_with_origin(&pts, [0.0, 0.0, 0.0], 0.1).unwrap();
        let GridUploadData {
            params,
            dense_lut,
            occ_words,
            ..
        } = build_grid_buffers_data(&grid).unwrap();

        let lut_len =
            (params.lut_dims_xyz[0] * params.lut_dims_xyz[1] * params.lut_dims_xyz[2]) as usize;
        assert_eq!(dense_lut.len(), lut_len);
        assert_eq!(occ_words.len(), lut_len.div_ceil(32));

        let mut occ_bits_set = 0usize;
        for (lut_idx, &slot) in dense_lut.iter().enumerate() {
            let bit = (occ_words[lut_idx >> 5] >> (lut_idx & 31)) & 1;
            if slot == EMPTY_BRICK_SLOT {
                assert_eq!(bit, 0, "empty LUT slot {lut_idx} must have occ bit 0");
            } else {
                assert_eq!(bit, 1, "occupied LUT slot {lut_idx} must have occ bit 1");
                occ_bits_set += 1;
            }
        }
        assert_eq!(occ_bits_set, 3);
    }

    #[test]
    fn aggregate_spray_ray_results_matches_beer_lambert() {
        let res = [
            GpuSprayRayResult {
                hit: 1,
                first_hit_m: 1.0,
                optical_depth_m: 0.5,
                _pad: 0,
            },
            GpuSprayRayResult {
                hit: 0,
                first_hit_m: 0.0,
                optical_depth_m: 0.0,
                _pad: 0,
            },
            GpuSprayRayResult {
                hit: 1,
                first_hit_m: 2.0,
                optical_depth_m: 1.5,
                _pad: 0,
            },
            GpuSprayRayResult {
                hit: 0,
                first_hit_m: 0.0,
                optical_depth_m: 0.0,
                _pad: 0,
            },
        ];
        let k = 1.8_f32;
        let p = aggregate_spray_ray_results(&res, k);
        assert_eq!(p.rays_cast, 4);
        assert!((p.hit_fraction - 0.5).abs() < 1e-6);
        assert!((p.mean_first_hit_m - 1.5).abs() < 1e-6);
        assert!((p.mean_optical_depth_m - 1.0).abs() < 1e-6);
        let expected_tx =
            (((-1.8f64 * 0.5).exp() + 1.0 + (-1.8f64 * 1.5).exp() + 1.0) / 4.0) as f32;
        assert!((p.exit_transmission - expected_tx).abs() < 1e-6);
        assert!((p.interception_ratio - (1.0 - expected_tx)).abs() < 1e-6);
    }

    #[test]
    fn dispatch_grid_respects_webgpu_workgroup_dimension_limits() {
        for count in [1u32, 63, 64, 65, 256, 100_000, 10_000_000] {
            for wg_size in [WG_SIZE_64, WG_SIZE_256] {
                let (wg_x, wg_y, stride) = compute_dispatch_grid(count, wg_size);
                assert!((1..=MAX_WG_PER_DIM).contains(&wg_x));
                assert!((1..=MAX_WG_PER_DIM).contains(&wg_y));
                assert_eq!(stride, wg_x * wg_size);
                assert!(u64::from(wg_x) * u64::from(wg_y) * u64::from(wg_size) >= u64::from(count));
            }
        }
    }

    #[test]
    fn workgroup_dispatch_grid_handles_2d_and_enforces_limit() {
        let max_2d = MAX_WG_PER_DIM * MAX_WG_PER_DIM;
        for count in [
            1u32,
            64,
            MAX_WG_PER_DIM,
            MAX_WG_PER_DIM + 1,
            100_000,
            max_2d,
        ] {
            let (wg_x, wg_y, stride) = compute_workgroup_dispatch_grid(count).unwrap();
            assert!((1..=MAX_WG_PER_DIM).contains(&wg_x));
            assert!((1..=MAX_WG_PER_DIM).contains(&wg_y));
            assert_eq!(stride, wg_x);
            assert!(u64::from(wg_x) * u64::from(wg_y) >= u64::from(count));
        }
        assert!(matches!(
            compute_workgroup_dispatch_grid(max_2d + 1),
            Err(WgpuError::InvalidInput(_))
        ));
    }
}
