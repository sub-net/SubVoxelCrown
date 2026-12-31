//! SubVoxelCrown Core: `#![no_std]` + `alloc` sparse `8x8x8` bitmask (`[u64; 8]` brick)
//! 3D canopy voxelizer, wire codec (`SVC1`), effective-volume & porosity estimator,
//! Fast GICP trunk-caliper fitter, and 3D DDA raycaster.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub(crate) mod crc;
pub(crate) mod math;
pub(crate) mod simd;

pub mod brick;
pub mod canopy;
pub mod dda;
pub mod error;
pub mod gicp;
pub mod grid;
pub mod parallel;
pub mod rans;
pub mod svc1;
pub mod synth;

pub use brick::{split_voxel_coord, Brick64, BrickCoord, BRICK_BYTES, BRICK_DIM, BRICK_VOXELS};
pub use canopy::{
    adaptive_voxel_size, compute_canopy_metrics, compute_canopy_metrics_with_config,
    slice_convex_hull_volume, CanopyConfig, CanopyMetrics, DEFAULT_VOXEL_SIZE_M,
    MAX_ADAPTIVE_VOXEL_M, MIN_ADAPTIVE_VOXEL_M, PARTITION_SCALE_MULT,
};
pub use dda::{
    compute_spray_map, compute_spray_penetration, compute_svf, raycast_dda, raycast_dda_packet4,
    NozzleConfig, RayHit, SprayCell, SprayMapConfig, SprayPenetration, TreeSprayInput,
};
pub use error::Error;
pub use gicp::{
    align_gicp, align_gicp_with_init, extract_trunk_band, fit_trunk_caliper, CaliperEstimate,
    GicpConfig, Se3Transform, DEFAULT_TRUNK_Z_MAX_OFFSET_M, DEFAULT_TRUNK_Z_MIN_OFFSET_M,
};
pub use grid::{OccupiedVoxelIter, SparseBrickGrid};
pub use parallel::{
    align_gicp_batch, compute_metrics_batch, compute_svf_batch, raycast_batch, voxelize_batch,
};
pub use simd::{has_avx2, simd_backend_name};
pub use svc1::{
    crc32c, decode_svc1, decode_svc1_with_metrics, encode_svc1, encode_svc1_with_metrics,
    read_svc1_header, Svc1Header, Svc1Metrics, SVC1_FLAG_COMPRESSED_RANS, SVC1_FLAG_HAS_METRICS,
    SVC1_HEADER_LEN, SVC1_MAGIC, SVC1_MAX_BRICKS, SVC1_METRICS_LEN, SVC1_VERSION,
};
