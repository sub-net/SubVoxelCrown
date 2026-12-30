//! Deterministic batch processing APIs with optional `rayon` parallelism.
//!
//! When `--features parallel` is enabled, batches execute across the `rayon`
//! thread pool while preserving exact input order and deterministic error
//! selection. Without `--features parallel`, every function runs sequentially
//! with identical results under `#![no_std]` + `alloc`.

use alloc::vec::Vec;

use crate::canopy::{compute_canopy_metrics, CanopyMetrics};
use crate::dda::{compute_svf, raycast_dda, raycast_dda_packet4, RayHit};
use crate::error::Error;
use crate::gicp::{align_gicp, GicpConfig, Se3Transform};
use crate::grid::SparseBrickGrid;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Voxelize a batch of 3D point clouds with the same metric `voxel_size_m`.
///
/// Output order and error selection are deterministic and identical between
/// sequential and `--features parallel` builds.
pub fn voxelize_batch(
    clouds: &[&[[f32; 3]]],
    voxel_size_m: f32,
) -> Result<Vec<SparseBrickGrid>, Error> {
    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(Error::InvalidVoxelSize);
    }
    if clouds.is_empty() {
        return Ok(Vec::new());
    }

    #[cfg(feature = "parallel")]
    {
        let results: Vec<Result<SparseBrickGrid, Error>> = clouds
            .par_iter()
            .map(|cloud| SparseBrickGrid::from_points(cloud, voxel_size_m))
            .collect();
        results.into_iter().collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut out = Vec::with_capacity(clouds.len());
        for cloud in clouds {
            out.push(SparseBrickGrid::from_points(cloud, voxel_size_m)?);
        }
        Ok(out)
    }
}

/// Voxelize and compute [`CanopyMetrics`] for a batch of 3D point clouds.
///
/// Output order and error selection are deterministic and identical between
/// sequential and `--features parallel` builds.
pub fn compute_metrics_batch(
    clouds: &[&[[f32; 3]]],
    voxel_size_m: f32,
) -> Result<Vec<CanopyMetrics>, Error> {
    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(Error::InvalidVoxelSize);
    }
    if clouds.is_empty() {
        return Ok(Vec::new());
    }

    #[cfg(feature = "parallel")]
    {
        let results: Vec<Result<CanopyMetrics, Error>> = clouds
            .par_iter()
            .map(|cloud| {
                let grid = SparseBrickGrid::from_points(cloud, voxel_size_m)?;
                Ok(compute_canopy_metrics(&grid, cloud))
            })
            .collect();
        results.into_iter().collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut out = Vec::with_capacity(clouds.len());
        for cloud in clouds {
            let grid = SparseBrickGrid::from_points(cloud, voxel_size_m)?;
            out.push(compute_canopy_metrics(&grid, cloud));
        }
        Ok(out)
    }
}

/// Cast a batch of `(origin, direction)` rays against `grid` using 3D bitmask DDA.
pub fn raycast_batch(
    grid: &SparseBrickGrid,
    rays: &[([f32; 3], [f32; 3])],
    max_dist_m: f32,
) -> Vec<Option<RayHit>> {
    if rays.is_empty() {
        return Vec::new();
    }

    let mut out = alloc::vec![None; rays.len()];

    #[cfg(feature = "parallel")]
    {
        out.par_chunks_mut(4)
            .zip(rays.par_chunks(4))
            .for_each(|(dst, src)| {
                if src.len() == 4 {
                    let origins = [src[0].0, src[1].0, src[2].0, src[3].0];
                    let dirs = [src[0].1, src[1].1, src[2].1, src[3].1];
                    let hits = raycast_dda_packet4(grid, origins, dirs, max_dist_m);
                    dst.copy_from_slice(&hits);
                } else {
                    for (slot, &(origin, dir)) in dst.iter_mut().zip(src.iter()) {
                        *slot = raycast_dda(grid, origin, dir, max_dist_m);
                    }
                }
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (dst, src) in out.chunks_mut(4).zip(rays.chunks(4)) {
            if src.len() == 4 {
                let origins = [src[0].0, src[1].0, src[2].0, src[3].0];
                let dirs = [src[0].1, src[1].1, src[2].1, src[3].1];
                let hits = raycast_dda_packet4(grid, origins, dirs, max_dist_m);
                dst.copy_from_slice(&hits);
            } else {
                for (slot, &(origin, dir)) in dst.iter_mut().zip(src.iter()) {
                    *slot = raycast_dda(grid, origin, dir, max_dist_m);
                }
            }
        }
    }

    out
}

/// Compute hemispherical Sky-View Factor (SVF) at a batch of query origins.
pub fn compute_svf_batch(
    grid: &SparseBrickGrid,
    origins: &[[f32; 3]],
    n_rays: usize,
) -> Vec<f32> {
    if origins.is_empty() {
        return Vec::new();
    }

    #[cfg(feature = "parallel")]
    {
        origins
            .par_iter()
            .map(|&origin| compute_svf(grid, origin, n_rays))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut out = Vec::with_capacity(origins.len());
        for &origin in origins {
            out.push(compute_svf(grid, origin, n_rays));
        }
        out
    }
}

/// Register a batch of `(source, target)` point-cloud pairs using Fast GICP.
///
/// Output order and error selection are deterministic and identical between
/// sequential and `--features parallel` builds.
#[allow(clippy::type_complexity)]
pub fn align_gicp_batch(
    pairs: &[(&[[f32; 3]], &[[f32; 3]])],
    cfg: &GicpConfig,
) -> Result<Vec<Se3Transform>, Error> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }

    #[cfg(feature = "parallel")]
    {
        let results: Vec<Result<Se3Transform, Error>> = pairs
            .par_iter()
            .map(|&(src, dst)| align_gicp(src, dst, cfg))
            .collect();
        results.into_iter().collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut out = Vec::with_capacity(pairs.len());
        for &(src, dst) in pairs {
            out.push(align_gicp(src, dst, cfg)?);
        }
        Ok(out)
    }
}
