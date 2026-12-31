/*
 * SubVoxelCrown C99 FFI header
 * Copyright (c) 2026 Sub-Net e.U. and SubVoxelCrown contributors
 * License: MITNC-1.1 (see LICENSE)
 *
 * Right-handed metric Z-up coordinate system (+X East, +Y North, +Z Up).
 * Sparse 8x8x8 bitmask bricks use 64 bytes per brick (uint64_t slices[8]):
 *   word_idx = lz (0..7)
 *   bit_idx  = ly * 8 + lx (0..63)
 *   occupied = ((brick.slices[lz] >> (ly * 8 + lx)) & 1ULL) != 0
 */

#ifndef SUB_VOXELCROWN_H
#define SUB_VOXELCROWN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_VOXELCROWN_VERSION_MAJOR 0
#define SUB_VOXELCROWN_VERSION_MINOR 4
#define SUB_VOXELCROWN_VERSION_PATCH 0
#define SUB_VOXELCROWN_VERSION_STRING "0.4.0"

/* Return codes for functions returning int32_t. */
#define SUB_VOXELCROWN_OK 0
#define SUB_VOXELCROWN_ERR_NULL -1
#define SUB_VOXELCROWN_ERR_ARG -2
#define SUB_VOXELCROWN_ERR_CODEC -3
#define SUB_VOXELCROWN_ERR_MATH -4
#define SUB_VOXELCROWN_ERR_PANIC -5

/*
 * Opaque handle to a sparse 8x8x8 bitmask voxel grid.
 *
 * Thread safety: read-only queries on a shared handle are safe across threads;
 * do not free a handle while another thread is reading it. Release exactly
 * once via sub_voxelcrown_grid_free().
 */
typedef struct SubVoxelGrid SubVoxelGrid;

/* 64-byte sparse 8x8x8 bitmask brick (word = lz, bit = ly * 8 + lx). */
typedef struct SubBrick64 {
    uint64_t slices[8];
} SubBrick64;

/* Signed brick coordinate in brick-space ((vx >> 3), (vy >> 3), (vz >> 3)). */
typedef struct SubBrickCoord {
    int16_t x;
    int16_t y;
    int16_t z;
} SubBrickCoord;

/* Summary metadata for a sparse 8x8x8 voxel grid. */
typedef struct SubGridInfo {
    float voxel_size_m;      /* Edge length of one voxel in metres */
    float origin_xyz_m[3];   /* World-space origin of voxel (0, 0, 0) in metres */
    uint32_t brick_count;    /* Number of allocated 8x8x8 bricks */
    uint32_t occupied_voxels;/* Total occupied voxels across all bricks */
    int16_t bbox_bricks[6];  /* [min_bx, min_by, min_bz, max_bx, max_by, max_bz] */
} SubGridInfo;

/* Canopy effective-volume and geometry metrics (metric SI units). */
typedef struct SubCanopyMetrics {
    float voxel_volume_m3;   /* Effective solid canopy volume in m^3 */
    float hull_volume_m3;    /* Slice-integrated outer envelope volume in m^3 */
    float porosity_ratio;    /* Canopy void fraction in [0.0, 1.0] */
    float leaf_wall_area_m2; /* Vertical row-projected leaf wall area in m^2 */
    float canopy_height_m;   /* Total canopy height in metres */
    float crown_diameter_m;  /* Equivalent horizontal crown diameter in metres */
    float voxel_size_m;      /* Voxel edge length used in metres */
    uint32_t occupied_voxels;/* Number of occupied voxels */
} SubCanopyMetrics;

/* Cylindrical trunk caliper fit estimate (metres). */
typedef struct SubCaliperEstimate {
    float caliper_m;         /* Median stem diameter across valid slices in metres */
    float caliper_rmse_m;    /* Radial residual RMSE in metres */
    float center_xy_m[2];    /* Estimated stem centre (x, y) in metres */
    uint32_t valid_slices;   /* Number of horizontal slices accepted by RANSAC */
} SubCaliperEstimate;

/* Rigid 3D SE(3) registration result (row-major 3x3 rotation + translation). */
typedef struct SubSe3Transform {
    float rotation[9];       /* Row-major 3x3 rotation matrix R */
    float translation[3];    /* Translation vector t in metres */
    float rmse_m;            /* Final correspondence RMSE in metres */
    uint32_t iterations;     /* Gauss-Newton iterations executed */
    bool converged;          /* True if convergence criterion was met */
} SubSe3Transform;

/* Result of a two-level Amanatides-Woo 3D bitmask DDA raycast. */
typedef struct SubRayHit {
    float distance_m;        /* Parametric ray distance to hit in metres */
    float position_m[3];     /* World-space hit point in metres */
    int32_t voxel[3];        /* Hit integer voxel coordinate (vx, vy, vz) */
    int8_t normal[3];        /* Outward axis-aligned surface normal (-1, 0, +1) */
} SubRayHit;

/* Configuration for variable-rate L/ha spray dosage calculation. */
typedef struct SubSprayConfig {
    float base_l_ha;         /* Reference application rate in L/ha */
    float min_l_ha;          /* Minimum non-shutoff rate in L/ha */
    float max_l_ha;          /* Maximum clamped rate in L/ha */
    float ref_volume_m3;     /* Reference tree effective volume in m^3 */
    float alpha_void;        /* Porosity attenuation coefficient */
    float gap_threshold_m3;  /* Effective volume at or below which nozzle shuts off */
} SubSprayConfig;

/* Per-tree canopy input for variable-rate spray map generation. */
typedef struct SubSprayInput {
    uint32_t tree_id;        /* Caller-assigned tree or slot identifier */
    float x_m;               /* Tree Easting coordinate in metres */
    float y_m;               /* Tree Northing coordinate in metres */
    float effective_volume_m3;/* Canopy effective volume in m^3 */
    float porosity_ratio;    /* Canopy porosity ratio in [0.0, 1.0] */
} SubSprayInput;

/* Variable-rate prescription output cell. */
typedef struct SubSprayCell {
    uint32_t tree_id;        /* Tree or slot identifier */
    float x_m;               /* Cell Easting coordinate in metres */
    float y_m;               /* Cell Northing coordinate in metres */
    float effective_volume_m3;/* Input effective volume in m^3 */
    float porosity_ratio;    /* Input porosity ratio */
    float dose_l_ha;         /* Prescribed dosage in L/ha (0.0 when shutoff) */
    bool shutoff;            /* True if empty canopy gap triggered shutoff */
} SubSprayCell;

/* Return the static NUL-terminated crate version string (e.g. "0.4.0"). */
const char *sub_voxelcrown_version(void);

/*
 * Return a thread-local NUL-terminated error message from the last failed
 * call on this thread, or "" if the most recent fallible call succeeded.
 */
const char *sub_voxelcrown_error(void);

/* Return the last integer status code from a fallible call on this thread. */
int32_t sub_voxelcrown_error_code(void);

/*
 * Estimate an adaptive voxel edge length in metres from a flat XYZ point
 * cloud (`point_count * 3` floats).
 */
int32_t sub_voxelcrown_adaptive_voxel_size(
    const float *points_xyz,
    size_t point_count,
    float *out_voxel_size_m
);

/*
 * Build a sparse 8x8x8 bitmask voxel grid from a flat XYZ point cloud
 * (`point_count * 3` floats) at `voxel_size_m` (> 0.0f).
 *
 * On success, `*out_grid` receives a newly allocated handle that must be
 * released with sub_voxelcrown_grid_free().
 */
int32_t sub_voxelcrown_grid_from_points(
    const float *points_xyz,
    size_t point_count,
    float voxel_size_m,
    SubVoxelGrid **out_grid
);

/* Query summary metadata for a sparse voxel grid. */
int32_t sub_voxelcrown_grid_info(
    const SubVoxelGrid *grid,
    SubGridInfo *out_info
);

/*
 * Zero-copy access to the grid's Morton-sorted 64-byte brick buffer and
 * parallel brick coordinates.
 *
 * The returned pointers borrow memory owned by `grid` and remain valid until
 * sub_voxelcrown_grid_free(grid). `out_coords` may be NULL if only brick
 * bitmasks are required.
 */
int32_t sub_voxelcrown_grid_bricks(
    const SubVoxelGrid *grid,
    const SubBrick64 **out_bricks,
    const SubBrickCoord **out_coords,
    size_t *out_count
);

/*
 * Zero-copy raw uint64_t[8] word pointer for direct interop with external
 * sparse voxel engines.
 *
 * Writes the number of bricks into `*out_brick_count` (the buffer holds
 * `8 * (*out_brick_count)` uint64_t words). Returns NULL if `grid` is NULL or
 * empty.
 */
const uint64_t *sub_voxelcrown_grid_brick_words(
    const SubVoxelGrid *grid,
    size_t *out_brick_count
);

/* Free a grid handle returned by grid_from_points or decode_svc1. NULL is a no-op. */
void sub_voxelcrown_grid_free(SubVoxelGrid *grid);

/*
 * Encode a sparse voxel grid into an SVC1 wire byte buffer.
 * On success, `*out_bytes` / `*out_len` must be freed via sub_voxelcrown_bytes_free().
 */
int32_t sub_voxelcrown_encode_svc1(
    const SubVoxelGrid *grid,
    bool compressed,
    uint8_t **out_bytes,
    size_t *out_len
);

/*
 * Decode and validate an SVC1 byte buffer into a newly allocated SubVoxelGrid.
 * On success, `*out_grid` must be freed via sub_voxelcrown_grid_free().
 */
int32_t sub_voxelcrown_decode_svc1(
    const uint8_t *bytes,
    size_t len,
    SubVoxelGrid **out_grid
);

/* Free a byte buffer returned by sub_voxelcrown_encode_svc1(). NULL is a no-op. */
void sub_voxelcrown_bytes_free(uint8_t *buf, size_t len);

/*
 * Compute adaptive canopy effective volume and porosity metrics for an
 * existing sparse grid and its corresponding XYZ point cloud.
 */
int32_t sub_voxelcrown_compute_metrics(
    const SubVoxelGrid *grid,
    const float *points_xyz,
    size_t point_count,
    SubCanopyMetrics *out_metrics
);

/*
 * One-shot voxelization and canopy metrics computation from a flat XYZ point
 * cloud. Pass `voxel_size_m == 0.0f` to select the adaptive voxel size.
 */
int32_t sub_voxelcrown_metrics_from_points(
    const float *points_xyz,
    size_t point_count,
    float voxel_size_m,
    SubCanopyMetrics *out_metrics
);

/*
 * Align `src_xyz` onto `dst_xyz` using Fast GICP, writing the resulting
 * rigid SE(3) transform into `*out_transform`.
 */
int32_t sub_voxelcrown_align_gicp(
    const float *src_xyz,
    size_t src_count,
    const float *dst_xyz,
    size_t dst_count,
    SubSe3Transform *out_transform
);

/*
 * Fit cylindrical trunk caliper over horizontal stem slices in `[z_min_m, z_max_m]`.
 */
int32_t sub_voxelcrown_fit_caliper(
    const float *points_xyz,
    size_t point_count,
    float z_min_m,
    float z_max_m,
    SubCaliperEstimate *out_caliper
);

/*
 * Cast a single 3D bitmask DDA ray from `origin_xyz` along `dir_xyz` up to
 * `max_dist_m`. Sets `*out_hit` to true on intersection and fills `*out_ray_hit`
 * when non-NULL.
 */
int32_t sub_voxelcrown_raycast(
    const SubVoxelGrid *grid,
    const float origin_xyz[3],
    const float dir_xyz[3],
    float max_dist_m,
    bool *out_hit,
    SubRayHit *out_ray_hit
);

/*
 * Compute local hemispherical Sky-View Factor (SVF in [0.0, 1.0]) at
 * `origin_xyz` using `n_rays` deterministic Fibonacci-hemisphere rays.
 */
int32_t sub_voxelcrown_compute_svf(
    const SubVoxelGrid *grid,
    const float origin_xyz[3],
    uint32_t n_rays,
    float *out_svf
);

/*
 * Compute variable-rate L/ha spray prescription cells for `count` tree inputs.
 * `out_cells` must hold at least `count` entries. Pass `cfg == NULL` for defaults.
 */
int32_t sub_voxelcrown_compute_spray_map(
    const SubSprayInput *inputs,
    size_t count,
    const SubSprayConfig *cfg,
    SubSprayCell *out_cells
);

#ifdef __cplusplus
}
#endif

#endif /* SUB_VOXELCROWN_H */
