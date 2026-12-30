//! Portable `wgpu` WGSL GPU compute backend for `SubVoxelCrown`.
//!
//! Executes two-level Amanatides-Woo 3D bitmask DDA raycasting, hemispherical Sky-View
//! Factor (SVF) integration, point-cloud dense brick voxelization, and SWAR 6-neighbor
//! interior/boundary voxel classification using baseline portable WGSL shaders validated
//! under `naga::valid::Capabilities::empty()` (no subgroups, no 64-bit integer shader
//! extensions, `<= 4` storage buffers per shader — runs identically across Vulkan, Metal,
//! DX12, and WebGPU).
//!
//! # Brick Memory Layout
//!
//! Each CPU [`Brick64`] (`[u64; 8]`, 64 bytes little-endian) is uploaded as 16 `u32` words:
//! for horizontal Z-slice `lz in 0..8`, `word[lz * 2]` holds the low 32 bits (`ly = 0..3`)
//! and `word[lz * 2 + 1]` holds the high 32 bits (`ly = 4..7`). Local voxel `(lx, ly, lz)`
//! sits at `bit = ly * 8 + lx`, word `lz * 2 + (bit >> 5)`, bit offset `bit & 31`.

#![forbid(unsafe_code)]

use std::fmt;
use std::mem::{align_of, size_of};
use std::num::NonZeroU64;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use sub_voxelcrown_core::{Brick64, RayHit, SparseBrickGrid};
use wgpu::util::DeviceExt;

/// Baseline WGSL source for batch two-level 3D bitmask DDA raycasting.
pub const DDA_RAYCAST_WGSL: &str = include_str!("shaders/dda_raycast.wgsl");
/// Baseline WGSL source for batch hemispherical Sky-View Factor (SVF) raycasting.
pub const SVF_HEMISPHERE_WGSL: &str = include_str!("shaders/svf_hemisphere.wgsl");
/// Baseline WGSL source for atomic GPU point-cloud dense brick voxelization.
pub const VOXELIZE_WGSL: &str = include_str!("shaders/voxelize.wgsl");
/// Baseline WGSL source for parallel SWAR 6-neighbor interior/boundary voxel popcount.
pub const CANOPY_NEIGHBORS_WGSL: &str = include_str!("shaders/canopy_neighbors.wgsl");

/// All WGSL compute shader modules bundled in this crate (`(filename, source)`).
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("dda_raycast.wgsl", DDA_RAYCAST_WGSL),
    ("svf_hemisphere.wgsl", SVF_HEMISPHERE_WGSL),
    ("voxelize.wgsl", VOXELIZE_WGSL),
    ("canopy_neighbors.wgsl", CANOPY_NEIGHBORS_WGSL),
];

/// Sentinel value stored in the GPU dense 3D brick LUT for empty brick coordinates.
pub const EMPTY_BRICK_SLOT: u32 = u32::MAX;

/// Maximum dense 3D LUT slot count (`16_777_216` slots = 64 MiB).
pub const MAX_GPU_LUT_SLOTS: usize = 16_777_216;

const WG_SIZE_64: u32 = 64;
const WG_SIZE_256: u32 = 256;
const MAX_WG_PER_DIM: u32 = 65_535;
const WORDS_PER_BRICK: usize = 16;

/// Error returned by [`GpuContext`], [`GpuBrickGrid`], and GPU compute helpers.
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
struct VoxelizeParams {
    origin_xyz_m: [f32; 3],
    inv_voxel_size: f32,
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
    assert!(size_of::<GpuVoxelStats>() == 16);
    assert!(align_of::<GpuVoxelStats>() == 4);
    assert!(size_of::<DispatchParams>() == 16);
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

#[inline]
fn compute_dispatch_grid(count: u32, wg_size: u32) -> (u32, u32, u32) {
    let total_wg = count.div_ceil(wg_size).max(1);
    let wg_x = total_wg.min(MAX_WG_PER_DIM);
    let wg_y = total_wg.div_ceil(wg_x);
    let row_stride = wg_x.saturating_mul(wg_size);
    (wg_x, wg_y, row_stride)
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

    voxelize_bgl: wgpu::BindGroupLayout,
    voxelize_pipeline: wgpu::ComputePipeline,

    neighbors_bgl: wgpu::BindGroupLayout,
    neighbors_pipeline: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let grid_query_entries = [
            uniform_entry(0, size_of::<GpuGridParams>()),
            uniform_entry(1, size_of::<DispatchParams>()),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, false),
        ];

        let dda_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subvc-dda-bgl"),
            entries: &grid_query_entries,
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
            entries: &grid_query_entries,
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

        let neighbors_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subvc-neighbors-bgl"),
            entries: &grid_query_entries,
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
            voxelize_bgl,
            voxelize_pipeline,
            neighbors_bgl,
            neighbors_pipeline,
        }
    }
}

/// Shared `wgpu` device, queue, and pre-compiled baseline WGSL compute pipelines.
///
/// Construct once via [`Self::request_default`], [`Self::new_blocking`] (native), or
/// [`Self::from_device_queue`] (to share an existing host/WebGPU device), then reuse
/// across [`GpuBrickGrid`] uploads and compute dispatches.
pub struct GpuContext {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: Pipelines,
}

impl GpuContext {
    /// Wrap an existing `wgpu` device and queue, pre-compiling all compute pipelines.
    ///
    /// Portable across native backends (Vulkan, Metal, DX12) and `wasm32-unknown-unknown`.
    pub fn from_device_queue(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let pipelines = Pipelines::new(&device);
        Self {
            device,
            queue,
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

        Ok(Self::from_device_queue(Arc::new(device), Arc::new(queue)))
    }

    /// Synchronously request a default `wgpu` adapter and device on native platforms.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Self, WgpuError> {
        pollster::block_on(Self::request_default())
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

/// GPU-resident sparse `8x8x8` bitmask voxel grid with dense 3D brick LUT.
pub struct GpuBrickGrid {
    params: GpuGridParams,
    params_buf: wgpu::Buffer,
    bricks_buf: wgpu::Buffer,
    dense_lut_buf: wgpu::Buffer,
    brick_coords_buf: wgpu::Buffer,
}

impl GpuBrickGrid {
    /// Upload a CPU [`SparseBrickGrid`] into GPU storage and uniform buffers.
    pub fn upload(ctx: &GpuContext, grid: &SparseBrickGrid) -> Result<Self, WgpuError> {
        let brick_count = u32::try_from(grid.brick_count())
            .map_err(|_| WgpuError::InvalidInput("brick count exceeds u32::MAX"))?;

        let (params, bricks_u32, dense_lut, brick_coords) = if grid.is_empty() {
            let params = GpuGridParams {
                origin_xyz_m: grid.origin_xyz_m(),
                voxel_size_m: grid.voxel_size_m(),
                inv_voxel_size: grid.inv_voxel_size(),
                min_brick_xyz: [0, 0, 0],
                lut_dims_xyz: [0, 0, 0],
                brick_count: 0,
            };
            (
                params,
                vec![0u32; WORDS_PER_BRICK],
                vec![EMPTY_BRICK_SLOT],
                vec![[0u32; 4]],
            )
        } else {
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
            let mut brick_coords = Vec::with_capacity(grid.brick_count());
            let stride_z = nx * ny;
            for (idx, &coord) in grid.coords().iter().enumerate() {
                let rx = (i32::from(coord.x) - min_bx) as usize;
                let ry = (i32::from(coord.y) - min_by) as usize;
                let rz = (i32::from(coord.z) - min_bz) as usize;
                dense_lut[rz * stride_z + ry * nx + rx] = idx as u32;
                brick_coords.push([rx as u32, ry as u32, rz as u32, 0u32]);
            }

            let bricks_u32 = bricks_to_u32_words(grid.bricks());
            let params = GpuGridParams {
                origin_xyz_m: grid.origin_xyz_m(),
                voxel_size_m: grid.voxel_size_m(),
                inv_voxel_size: grid.inv_voxel_size(),
                min_brick_xyz: [min_bx, min_by, min_bz],
                lut_dims_xyz: [nx as u32, ny as u32, nz as u32],
                brick_count,
            };
            (params, bricks_u32, dense_lut, brick_coords)
        };

        let max_binding = ctx.device.limits().max_storage_buffer_binding_size as u64;
        if (bricks_u32.len() * size_of::<u32>()) as u64 > max_binding
            || (dense_lut.len() * size_of::<u32>()) as u64 > max_binding
            || (brick_coords.len() * size_of::<[u32; 4]>()) as u64 > max_binding
        {
            return Err(WgpuError::InvalidInput(
                "grid buffer exceeds device max_storage_buffer_binding_size",
            ));
        }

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
        let brick_coords_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-grid-brick-coords"),
                contents: bytemuck::cast_slice(&brick_coords),
                usage: wgpu::BufferUsages::STORAGE,
            });

        Ok(Self {
            params,
            params_buf,
            bricks_buf,
            dense_lut_buf,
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

    /// Encode a zero-readback GPU DDA raycast compute pass into `encoder`.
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
                    resource: rays_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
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
        let (wg_x, wg_y, row_stride) = compute_dispatch_grid(query_count, WG_SIZE_64);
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
                    resource: queries_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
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

    /// Cast a batch of 3D DDA rays on the GPU and synchronously read back [`GpuRayHit`] results.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn raycast_batch(
        &self,
        ctx: &GpuContext,
        rays: &[GpuRay],
    ) -> Result<Vec<GpuRayHit>, WgpuError> {
        if rays.is_empty() {
            return Ok(Vec::new());
        }
        let ray_count = u32::try_from(rays.len())
            .map_err(|_| WgpuError::InvalidInput("ray count exceeds u32::MAX"))?;
        let hits_bytes = (rays.len() as u64)
            .checked_mul(size_of::<GpuRayHit>() as u64)
            .ok_or(WgpuError::InvalidInput("hits buffer size overflow"))?;

        let rays_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-rays"),
                contents: bytemuck::cast_slice(rays),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let hits_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subvc-hits"),
            size: hits_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subvc-hits-readback"),
            size: hits_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("subvc-dda-enc"),
            });
        self.encode_raycast_pass(ctx, &mut encoder, &rays_buf, &hits_buf, ray_count)?;
        encoder.copy_buffer_to_buffer(&hits_buf, 0, &readback_buf, 0, hits_bytes);
        let sub = ctx.queue.submit(Some(encoder.finish()));

        readback_pod_vec(&ctx.device, &readback_buf, hits_bytes, Some(sub))
    }

    /// Compute hemispherical Sky-View Factor (SVF) for a batch of query origins on the GPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_svf_batch(
        &self,
        ctx: &GpuContext,
        origins: &[[f32; 3]],
        n_rays: u32,
    ) -> Result<Vec<f32>, WgpuError> {
        if origins.is_empty() {
            return Ok(Vec::new());
        }
        let query_count = u32::try_from(origins.len())
            .map_err(|_| WgpuError::InvalidInput("SVF query count exceeds u32::MAX"))?;
        let queries: Vec<GpuSvfQuery> = origins.iter().copied().map(GpuSvfQuery::new).collect();
        let out_bytes = (origins.len() as u64)
            .checked_mul(size_of::<f32>() as u64)
            .ok_or(WgpuError::InvalidInput("SVF output buffer size overflow"))?;

        let queries_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("subvc-svf-queries"),
                contents: bytemuck::cast_slice(&queries),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subvc-svf-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subvc-svf-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("subvc-svf-enc"),
            });
        self.encode_svf_pass(ctx, &mut encoder, &queries_buf, &out_buf, query_count, n_rays)?;
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, out_bytes);
        let sub = ctx.queue.submit(Some(encoder.finish()));

        readback_pod_vec(&ctx.device, &readback_buf, out_bytes, Some(sub))
    }

    /// Compute exact 6-neighbor occupied/interior/boundary voxel counts on the GPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_voxel_stats(&self, ctx: &GpuContext) -> Result<GpuVoxelStats, WgpuError> {
        if self.is_empty() {
            return Ok(GpuVoxelStats::default());
        }
        let stats_bytes = size_of::<GpuVoxelStats>() as u64;
        let stats_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subvc-voxel-stats"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subvc-voxel-stats-readback"),
            size: stats_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("subvc-neighbors-enc"),
            });
        self.encode_voxel_stats_pass(ctx, &mut encoder, &stats_buf)?;
        encoder.copy_buffer_to_buffer(&stats_buf, 0, &readback_buf, 0, stats_bytes);
        let sub = ctx.queue.submit(Some(encoder.finish()));

        let vals: Vec<GpuVoxelStats> =
            readback_pod_vec(&ctx.device, &readback_buf, stats_bytes, Some(sub))?;
        vals.into_iter()
            .next()
            .ok_or(WgpuError::ReadbackFailed("missing voxel stats record"))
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
    if point_count == 0 {
        return Ok(());
    }

    let (wg_x, wg_y, row_stride) = compute_dispatch_grid(point_count, WG_SIZE_256);
    let params = VoxelizeParams {
        origin_xyz_m: origin,
        inv_voxel_size: 1.0 / voxel_size_m,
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
    if points.is_empty() {
        return Ok(vec![Brick64::EMPTY; total_bricks]);
    }

    let point_count = u32::try_from(points.len())
        .map_err(|_| WgpuError::InvalidInput("point count exceeds u32::MAX"))?;
    let brick_bytes = (total_bricks as u64)
        .checked_mul((WORDS_PER_BRICK * size_of::<u32>()) as u64)
        .ok_or(WgpuError::InvalidInput("brick output buffer size overflow"))?;

    let points_vec4: Vec<[f32; 4]> = points.iter().map(|&[x, y, z]| [x, y, z, 0.0]).collect();
    let points_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("subvc-voxelize-points"),
            contents: bytemuck::cast_slice(&points_vec4),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let bricks_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subvc-voxelize-bricks"),
        size: brick_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subvc-voxelize-readback"),
        size: brick_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subvc-voxelize-enc"),
        });
    encode_voxelize_pass(
        ctx,
        &mut encoder,
        &points_buf,
        &bricks_buf,
        point_count,
        origin,
        voxel_size_m,
        lut_dims,
    )?;
    encoder.copy_buffer_to_buffer(&bricks_buf, 0, &readback_buf, 0, brick_bytes);
    let sub = ctx.queue.submit(Some(encoder.finish()));

    let words: Vec<u32> = readback_pod_vec(&ctx.device, &readback_buf, brick_bytes, Some(sub))?;
    bricks_from_u32_words(&words)
}

#[cfg(not(target_arch = "wasm32"))]
fn readback_pod_vec<T: Pod>(
    device: &wgpu::Device,
    readback_buf: &wgpu::Buffer,
    byte_len: u64,
    submission: Option<wgpu::SubmissionIndex>,
) -> Result<Vec<T>, WgpuError> {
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
            let typed: &[T] = bytemuck::cast_slice(&data);
            Ok(typed.to_vec())
        }
        Ok(Err(_)) => Err(WgpuError::ReadbackFailed("buffer map_async failed")),
        Err(e) => Err(e),
    }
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
}
