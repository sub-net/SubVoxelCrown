//! Panic-safe C99 FFI bindings for `sub-voxelcrown-core`.
//!
//! Exposes flat `float[3]` point cloud intake, zero-copy `uint64_t[8]` sparse
//! `8x8x8` brick buffer export, `SVC1` wire codec, adaptive canopy effective
//! volume (`EV`), Fast GICP registration, trunk caliper fitting, 3D bitmask
//! DDA raycasting, hemispherical SVF, and variable-rate `L/ha` spray mapping.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_voxelcrown_core::{
    adaptive_voxel_size, align_gicp, compute_canopy_metrics, compute_spray_map, compute_svf,
    decode_svc1, encode_svc1, fit_trunk_caliper, raycast_dda, Brick64, BrickCoord, Error,
    GicpConfig, SparseBrickGrid, SprayMapConfig, TreeSprayInput,
};

/// Operation succeeded.
pub const SUB_VOXELCROWN_OK: i32 = 0;
/// A required pointer argument was NULL.
pub const SUB_VOXELCROWN_ERR_NULL: i32 = -1;
/// An argument value (count, voxel size, range, or non-finite coordinate) was invalid.
pub const SUB_VOXELCROWN_ERR_ARG: i32 = -2;
/// `SVC1` wire format parsing, validation, or compression failed.
pub const SUB_VOXELCROWN_ERR_CODEC: i32 = -3;
/// Numerical convergence or geometric fitting failed (e.g. degenerate trunk cloud).
pub const SUB_VOXELCROWN_ERR_MATH: i32 = -4;
/// An internal Rust panic was caught at the FFI boundary.
pub const SUB_VOXELCROWN_ERR_PANIC: i32 = -5;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_CSTR: &[u8] = b"internal panic\0";

/// Opaque handle to a sparse `8x8x8` bitmask voxel grid.
pub struct SubVoxelGrid {
    inner: SparseBrickGrid,
}

/// 64-byte sparse `8x8x8` bitmask brick matching `SubBrick64` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubBrick64 {
    pub slices: [u64; 8],
}

/// Signed brick coordinate matching `SubBrickCoord` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubBrickCoord {
    pub x: i16,
    pub y: i16,
    pub z: i16,
}

// Compile-time ABI layout proofs for zero-copy brick, coordinate, and flat XYZ point slices.
const _: () = assert!(size_of::<Brick64>() == size_of::<SubBrick64>());
const _: () = assert!(align_of::<Brick64>() == align_of::<SubBrick64>());
const _: () = assert!(size_of::<SubBrick64>() == 64);
const _: () = assert!(size_of::<BrickCoord>() == size_of::<SubBrickCoord>());
const _: () = assert!(align_of::<BrickCoord>() == align_of::<SubBrickCoord>());
const _: () = assert!(size_of::<[f32; 3]>() == 3 * size_of::<f32>());
const _: () = assert!(align_of::<[f32; 3]>() == align_of::<f32>());

/// Summary metadata matching `SubGridInfo` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubGridInfo {
    pub voxel_size_m: f32,
    pub origin_xyz_m: [f32; 3],
    pub brick_count: u32,
    pub occupied_voxels: u32,
    pub bbox_bricks: [i16; 6],
}

/// Canopy metrics matching `SubCanopyMetrics` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubCanopyMetrics {
    pub voxel_volume_m3: f32,
    pub hull_volume_m3: f32,
    pub porosity_ratio: f32,
    pub leaf_wall_area_m2: f32,
    pub canopy_height_m: f32,
    pub crown_diameter_m: f32,
    pub voxel_size_m: f32,
    pub occupied_voxels: u32,
}

/// Trunk caliper estimate matching `SubCaliperEstimate` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubCaliperEstimate {
    pub caliper_m: f32,
    pub caliper_rmse_m: f32,
    pub center_xy_m: [f32; 2],
    pub valid_slices: u32,
}

/// Rigid `SE(3)` registration transform matching `SubSe3Transform` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubSe3Transform {
    pub rotation: [f32; 9],
    pub translation: [f32; 3],
    pub rmse_m: f32,
    pub iterations: u32,
    pub converged: bool,
}

/// DDA ray intersection matching `SubRayHit` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubRayHit {
    pub distance_m: f32,
    pub position_m: [f32; 3],
    pub voxel: [i32; 3],
    pub normal: [i8; 3],
}

/// Variable-rate spray configuration matching `SubSprayConfig` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubSprayConfig {
    pub base_l_ha: f32,
    pub min_l_ha: f32,
    pub max_l_ha: f32,
    pub ref_volume_m3: f32,
    pub alpha_void: f32,
    pub gap_threshold_m3: f32,
}

/// Per-tree spray input matching `SubSprayInput` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubSprayInput {
    pub tree_id: u32,
    pub x_m: f32,
    pub y_m: f32,
    pub effective_volume_m3: f32,
    pub porosity_ratio: f32,
}

/// Variable-rate prescription cell matching `SubSprayCell` in `sub_voxelcrown.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubSprayCell {
    pub tree_id: u32,
    pub x_m: f32,
    pub y_m: f32,
    pub effective_volume_m3: f32,
    pub porosity_ratio: f32,
    pub dose_l_ha: f32,
    pub shutoff: bool,
}

enum ErrorSlot {
    Empty,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<ErrorSlot> = const { RefCell::new(ErrorSlot::Empty) };
    static LAST_CODE: RefCell<i32> = const { RefCell::new(SUB_VOXELCROWN_OK) };
}

fn set_code(code: i32) {
    let _ = LAST_CODE.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = code;
        }
    });
}

fn clear_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = ErrorSlot::Empty;
        }
    });
    set_code(SUB_VOXELCROWN_OK);
}

fn set_static_error(code: i32, msg: &'static [u8]) {
    set_code(code);
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = ErrorSlot::Static(msg);
        }
    });
}

fn set_error(code: i32, msg: impl Into<String>) -> i32 {
    set_code(code);
    let mut text = msg.into();
    if text.as_bytes().contains(&0) {
        text = text.replace('\0', " ");
    }
    let slot = match CString::new(text) {
        Ok(c) => ErrorSlot::Owned(c),
        Err(_) => ErrorSlot::Static(b"SubVoxelCrown FFI error\0"),
    };
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut g) = cell.try_borrow_mut() {
            *g = slot;
        }
    });
    code
}

fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    set_static_error(SUB_VOXELCROWN_ERR_PANIC, PANIC_CSTR);
    let _ = catch_unwind(AssertUnwindSafe(move || {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic: {s}")
        } else {
            "internal panic".to_string()
        };
        let _ = set_error(SUB_VOXELCROWN_ERR_PANIC, msg);
        drop(payload);
    }));
}

fn map_core_error(err: &Error) -> i32 {
    match err {
        Error::InvalidVoxelSize
        | Error::InvalidOrigin
        | Error::NonFinitePoint
        | Error::CoordinateOutOfRange
        | Error::EmptyPointCloud
        | Error::InsufficientPoints
        | Error::InvalidParameter(_) => SUB_VOXELCROWN_ERR_ARG,
        Error::InvalidMagic
        | Error::UnsupportedVersion(_)
        | Error::UnsupportedFlags(_)
        | Error::NonZeroReserved
        | Error::HeaderCrcMismatch
        | Error::TruncatedInput
        | Error::TrailingBytes
        | Error::AllocationLimitExceeded
        | Error::UnsortedOrDuplicateBricks
        | Error::OccupiedCountMismatch
        | Error::InvalidBbox
        | Error::CorruptCompressedStream(_) => SUB_VOXELCROWN_ERR_CODEC,
        Error::ConvergenceFailed | Error::DegenerateGeometry => SUB_VOXELCROWN_ERR_MATH,
    }
}

fn ffi_guard(f: impl FnOnce() -> i32) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_VOXELCROWN_ERR_PANIC
        }
    }
}

unsafe fn borrow_points_xyz<'a>(
    points_xyz: *const f32,
    point_count: usize,
) -> Result<&'a [[f32; 3]], (i32, &'static str)> {
    if points_xyz.is_null() {
        return Err((SUB_VOXELCROWN_ERR_NULL, "null points_xyz pointer"));
    }
    if point_count == 0 {
        return Err((SUB_VOXELCROWN_ERR_ARG, "point_count must be > 0"));
    }
    if points_xyz.align_offset(align_of::<[f32; 3]>()) != 0 {
        return Err((SUB_VOXELCROWN_ERR_ARG, "unaligned points_xyz pointer"));
    }
    let Some(float_count) = point_count.checked_mul(3) else {
        return Err((SUB_VOXELCROWN_ERR_ARG, "point_count overflow"));
    };
    let Some(byte_len) = float_count.checked_mul(size_of::<f32>()) else {
        return Err((SUB_VOXELCROWN_ERR_ARG, "point buffer size overflow"));
    };
    if byte_len > isize::MAX as usize {
        return Err((
            SUB_VOXELCROWN_ERR_ARG,
            "point buffer exceeds addressable range",
        ));
    }
    // SAFETY: Caller guarantees `points_xyz` points to `point_count * 3` readable `f32`s.
    // Compile-time assertions prove `[f32; 3]` has size `3 * size_of::<f32>()` and identical
    // alignment to `f32`, and we verified non-null, alignment, and `isize::MAX` bounds above.
    let pts = unsafe { slice::from_raw_parts(points_xyz.cast::<[f32; 3]>(), point_count) };
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err((SUB_VOXELCROWN_ERR_ARG, "non-finite point coordinate"));
        }
    }
    Ok(pts)
}

fn leak_byte_buffer(bytes: Vec<u8>, out_bytes: *mut *mut u8, out_len: *mut usize) -> i32 {
    let mut boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    core::mem::forget(boxed);
    // SAFETY: Caller validated non-null writable pointers.
    unsafe {
        out_bytes.write(ptr);
        out_len.write(len);
    }
    SUB_VOXELCROWN_OK
}

fn convert_metrics(m: sub_voxelcrown_core::CanopyMetrics) -> SubCanopyMetrics {
    SubCanopyMetrics {
        voxel_volume_m3: m.voxel_volume_m3,
        hull_volume_m3: m.hull_volume_m3,
        porosity_ratio: m.porosity_ratio,
        leaf_wall_area_m2: m.leaf_wall_area_m2,
        canopy_height_m: m.canopy_height_m,
        crown_diameter_m: m.crown_diameter_m,
        voxel_size_m: m.voxel_size_m,
        occupied_voxels: m.occupied_voxels,
    }
}

/// Return the static NUL-terminated crate version string.
#[no_mangle]
pub extern "C" fn sub_voxelcrown_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Return the thread-local NUL-terminated message from the last failed call, or `""`.
#[no_mangle]
pub extern "C" fn sub_voxelcrown_error() -> *const c_char {
    let res = catch_unwind(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(g) => match &*g {
                    ErrorSlot::Empty => EMPTY_CSTR.as_ptr().cast::<c_char>(),
                    ErrorSlot::Static(b) => b.as_ptr().cast::<c_char>(),
                    ErrorSlot::Owned(c) => c.as_ptr(),
                },
                Err(_) => EMPTY_CSTR.as_ptr().cast::<c_char>(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    });
    match res {
        Ok(p) => p,
        Err(payload) => {
            record_panic(payload);
            PANIC_CSTR.as_ptr().cast::<c_char>()
        }
    }
}

/// Return the last integer status code recorded on the calling thread.
#[no_mangle]
pub extern "C" fn sub_voxelcrown_error_code() -> i32 {
    LAST_CODE
        .try_with(|slot| {
            slot.try_borrow()
                .map(|g| *g)
                .unwrap_or(SUB_VOXELCROWN_ERR_PANIC)
        })
        .unwrap_or(SUB_VOXELCROWN_ERR_PANIC)
}

/// Estimate an adaptive voxel edge length in metres from a flat XYZ point cloud.
///
/// # Safety
/// `points_xyz` must point to `point_count * 3` readable `f32` values.
/// `out_voxel_size_m` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_adaptive_voxel_size(
    points_xyz: *const f32,
    point_count: usize,
    out_voxel_size_m: *mut f32,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if out_voxel_size_m.is_null() {
            return set_error(SUB_VOXELCROWN_ERR_NULL, "null out_voxel_size_m pointer");
        }
        let pts = match unsafe { borrow_points_xyz(points_xyz, point_count) } {
            Ok(v) => v,
            Err((code, msg)) => return set_error(code, msg),
        };
        let vs = adaptive_voxel_size(pts);
        unsafe {
            out_voxel_size_m.write(vs);
        }
        SUB_VOXELCROWN_OK
    })
}

/// Build a sparse `8x8x8` bitmask voxel grid from a flat XYZ point cloud.
///
/// # Safety
/// `points_xyz` must point to `point_count * 3` readable `f32` values.
/// `out_grid` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_grid_from_points(
    points_xyz: *const f32,
    point_count: usize,
    voxel_size_m: f32,
    out_grid: *mut *mut SubVoxelGrid,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if out_grid.is_null() {
            return set_error(SUB_VOXELCROWN_ERR_NULL, "null out_grid pointer");
        }
        unsafe {
            out_grid.write(ptr::null_mut());
        }
        if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
            return set_error(
                SUB_VOXELCROWN_ERR_ARG,
                "voxel_size_m must be finite and > 0",
            );
        }
        let pts = match unsafe { borrow_points_xyz(points_xyz, point_count) } {
            Ok(v) => v,
            Err((code, msg)) => return set_error(code, msg),
        };
        match SparseBrickGrid::from_points(pts, voxel_size_m) {
            Ok(inner) => {
                let handle = Box::into_raw(Box::new(SubVoxelGrid { inner }));
                unsafe {
                    out_grid.write(handle);
                }
                SUB_VOXELCROWN_OK
            }
            Err(e) => set_error(map_core_error(&e), e.to_string()),
        }
    })
}

/// Query summary metadata for a sparse voxel grid.
///
/// # Safety
/// `grid` must be a live handle and `out_info` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_grid_info(
    grid: *const SubVoxelGrid,
    out_info: *mut SubGridInfo,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if grid.is_null() || out_info.is_null() {
            return set_error(SUB_VOXELCROWN_ERR_NULL, "null pointer passed to grid_info");
        }
        let g = unsafe { &*grid };
        let info = SubGridInfo {
            voxel_size_m: g.inner.voxel_size_m(),
            origin_xyz_m: g.inner.origin_xyz_m(),
            brick_count: g.inner.brick_count() as u32,
            occupied_voxels: g.inner.occupied_voxels(),
            bbox_bricks: g.inner.bbox_bricks(),
        };
        unsafe {
            out_info.write(info);
        }
        SUB_VOXELCROWN_OK
    })
}

/// Zero-copy access to Morton-sorted 64-byte bricks and parallel brick coordinates.
///
/// # Safety
/// `grid` must be a live handle. `out_bricks` and `out_count` must be writable;
/// `out_coords` may be NULL or writable. Returned pointers remain valid until
/// `sub_voxelcrown_grid_free(grid)`.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_grid_bricks(
    grid: *const SubVoxelGrid,
    out_bricks: *mut *const SubBrick64,
    out_coords: *mut *const SubBrickCoord,
    out_count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if grid.is_null() || out_bricks.is_null() || out_count.is_null() {
            return set_error(
                SUB_VOXELCROWN_ERR_NULL,
                "null pointer passed to grid_bricks",
            );
        }
        let g = unsafe { &*grid };
        let bricks = g.inner.bricks();
        let coords = g.inner.coords();
        let count = bricks.len();
        let bricks_ptr = if count == 0 {
            ptr::null()
        } else {
            bricks.as_ptr().cast::<SubBrick64>()
        };
        let coords_ptr = if count == 0 {
            ptr::null()
        } else {
            coords.as_ptr().cast::<SubBrickCoord>()
        };
        unsafe {
            out_bricks.write(bricks_ptr);
            if !out_coords.is_null() {
                out_coords.write(coords_ptr);
            }
            out_count.write(count);
        }
        SUB_VOXELCROWN_OK
    })
}

/// Zero-copy raw `uint64_t[8]` brick word pointer (`8 * brick_count` words).
///
/// # Safety
/// `grid` must be NULL or a live handle. `out_brick_count` may be NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_grid_brick_words(
    grid: *const SubVoxelGrid,
    out_brick_count: *mut usize,
) -> *const u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !out_brick_count.is_null() {
            unsafe {
                out_brick_count.write(0);
            }
        }
        if grid.is_null() {
            let _ = set_error(SUB_VOXELCROWN_ERR_NULL, "null grid pointer");
            return ptr::null();
        }
        clear_error();
        let g = unsafe { &*grid };
        let bricks = g.inner.bricks();
        if !out_brick_count.is_null() {
            unsafe {
                out_brick_count.write(bricks.len());
            }
        }
        if bricks.is_empty() {
            ptr::null()
        } else {
            bricks.as_ptr().cast::<u64>()
        }
    }));
    match res {
        Ok(p) => p,
        Err(payload) => {
            record_panic(payload);
            ptr::null()
        }
    }
}

/// Free a grid handle returned by `grid_from_points` or `decode_svc1`. NULL is a no-op.
///
/// # Safety
/// If non-NULL, `grid` must be a live handle not previously freed.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_grid_free(grid: *mut SubVoxelGrid) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !grid.is_null() {
            unsafe {
                drop(Box::from_raw(grid));
            }
        }
    }));
}

/// Encode a sparse voxel grid into an `SVC1` wire byte buffer.
///
/// # Safety
/// `grid` must be a live handle. `out_bytes` and `out_len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_encode_svc1(
    grid: *const SubVoxelGrid,
    compressed: bool,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if grid.is_null() || out_bytes.is_null() || out_len.is_null() {
            return set_error(
                SUB_VOXELCROWN_ERR_NULL,
                "null pointer passed to encode_svc1",
            );
        }
        unsafe {
            out_bytes.write(ptr::null_mut());
            out_len.write(0);
        }
        let g = unsafe { &*grid };
        match encode_svc1(&g.inner, compressed) {
            Ok(bytes) => leak_byte_buffer(bytes, out_bytes, out_len),
            Err(e) => set_error(map_core_error(&e), e.to_string()),
        }
    })
}

/// Decode and validate an `SVC1` byte buffer into a newly allocated grid handle.
///
/// # Safety
/// `bytes` must be readable for `len` bytes. `out_grid` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_decode_svc1(
    bytes: *const u8,
    len: usize,
    out_grid: *mut *mut SubVoxelGrid,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if bytes.is_null() || out_grid.is_null() {
            return set_error(
                SUB_VOXELCROWN_ERR_NULL,
                "null pointer passed to decode_svc1",
            );
        }
        unsafe {
            out_grid.write(ptr::null_mut());
        }
        if len == 0 || len > isize::MAX as usize {
            return set_error(SUB_VOXELCROWN_ERR_ARG, "invalid SVC1 byte buffer length");
        }
        let input = unsafe { slice::from_raw_parts(bytes, len) };
        match decode_svc1(input) {
            Ok(inner) => {
                let handle = Box::into_raw(Box::new(SubVoxelGrid { inner }));
                unsafe {
                    out_grid.write(handle);
                }
                SUB_VOXELCROWN_OK
            }
            Err(e) => set_error(map_core_error(&e), e.to_string()),
        }
    })
}

/// Free a byte buffer returned by `sub_voxelcrown_encode_svc1`. NULL is a no-op.
///
/// # Safety
/// If non-NULL, `buf` must have been returned by `sub_voxelcrown_encode_svc1` with `len`.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_bytes_free(buf: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !buf.is_null() {
            unsafe {
                drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, len)));
            }
        }
    }));
}

/// Compute adaptive canopy effective volume and porosity metrics for a grid and point cloud.
///
/// # Safety
/// `grid` must be a live handle, `points_xyz` readable for `point_count * 3` floats,
/// and `out_metrics` writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_compute_metrics(
    grid: *const SubVoxelGrid,
    points_xyz: *const f32,
    point_count: usize,
    out_metrics: *mut SubCanopyMetrics,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if grid.is_null() || out_metrics.is_null() {
            return set_error(
                SUB_VOXELCROWN_ERR_NULL,
                "null pointer passed to compute_metrics",
            );
        }
        let pts = match unsafe { borrow_points_xyz(points_xyz, point_count) } {
            Ok(v) => v,
            Err((code, msg)) => return set_error(code, msg),
        };
        let g = unsafe { &*grid };
        let metrics = compute_canopy_metrics(&g.inner, pts);
        unsafe {
            out_metrics.write(convert_metrics(metrics));
        }
        SUB_VOXELCROWN_OK
    })
}

/// One-shot voxelization and canopy metrics computation from a flat XYZ point cloud.
/// Pass `voxel_size_m == 0.0` to use the adaptive voxel size estimator.
///
/// # Safety
/// `points_xyz` must be readable for `point_count * 3` floats and `out_metrics` writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_metrics_from_points(
    points_xyz: *const f32,
    point_count: usize,
    voxel_size_m: f32,
    out_metrics: *mut SubCanopyMetrics,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if out_metrics.is_null() {
            return set_error(SUB_VOXELCROWN_ERR_NULL, "null out_metrics pointer");
        }
        if !voxel_size_m.is_finite() || voxel_size_m < 0.0 {
            return set_error(
                SUB_VOXELCROWN_ERR_ARG,
                "voxel_size_m must be finite and >= 0",
            );
        }
        let pts = match unsafe { borrow_points_xyz(points_xyz, point_count) } {
            Ok(v) => v,
            Err((code, msg)) => return set_error(code, msg),
        };
        let vs = if voxel_size_m == 0.0 {
            adaptive_voxel_size(pts)
        } else {
            voxel_size_m
        };
        let grid = match SparseBrickGrid::from_points(pts, vs) {
            Ok(g) => g,
            Err(e) => return set_error(map_core_error(&e), e.to_string()),
        };
        let metrics = compute_canopy_metrics(&grid, pts);
        unsafe {
            out_metrics.write(convert_metrics(metrics));
        }
        SUB_VOXELCROWN_OK
    })
}

/// Align `src_xyz` onto `dst_xyz` using Fast GICP.
///
/// # Safety
/// `src_xyz` and `dst_xyz` must be readable for `src_count * 3` and `dst_count * 3` floats.
/// `out_transform` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_align_gicp(
    src_xyz: *const f32,
    src_count: usize,
    dst_xyz: *const f32,
    dst_count: usize,
    out_transform: *mut SubSe3Transform,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if out_transform.is_null() {
            return set_error(SUB_VOXELCROWN_ERR_NULL, "null out_transform pointer");
        }
        let src = match unsafe { borrow_points_xyz(src_xyz, src_count) } {
            Ok(v) => v,
            Err((code, msg)) => return set_error(code, msg),
        };
        let dst = match unsafe { borrow_points_xyz(dst_xyz, dst_count) } {
            Ok(v) => v,
            Err((code, msg)) => return set_error(code, msg),
        };
        match align_gicp(src, dst, &GicpConfig::default()) {
            Ok(tf) => {
                let rot = [
                    tf.rotation[0][0],
                    tf.rotation[0][1],
                    tf.rotation[0][2],
                    tf.rotation[1][0],
                    tf.rotation[1][1],
                    tf.rotation[1][2],
                    tf.rotation[2][0],
                    tf.rotation[2][1],
                    tf.rotation[2][2],
                ];
                let out = SubSe3Transform {
                    rotation: rot,
                    translation: tf.translation,
                    rmse_m: tf.rmse_m,
                    iterations: tf.iterations as u32,
                    converged: tf.converged,
                };
                unsafe {
                    out_transform.write(out);
                }
                SUB_VOXELCROWN_OK
            }
            Err(e) => set_error(map_core_error(&e), e.to_string()),
        }
    })
}

/// Fit cylindrical trunk caliper over horizontal stem slices in `[z_min_m, z_max_m]`.
///
/// # Safety
/// `points_xyz` must be readable for `point_count * 3` floats and `out_caliper` writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_fit_caliper(
    points_xyz: *const f32,
    point_count: usize,
    z_min_m: f32,
    z_max_m: f32,
    out_caliper: *mut SubCaliperEstimate,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if out_caliper.is_null() {
            return set_error(SUB_VOXELCROWN_ERR_NULL, "null out_caliper pointer");
        }
        if !z_min_m.is_finite() || !z_max_m.is_finite() || z_max_m <= z_min_m {
            return set_error(
                SUB_VOXELCROWN_ERR_ARG,
                "z_min_m and z_max_m must be finite with z_max_m > z_min_m",
            );
        }
        let pts = match unsafe { borrow_points_xyz(points_xyz, point_count) } {
            Ok(v) => v,
            Err((code, msg)) => return set_error(code, msg),
        };
        match fit_trunk_caliper(pts, z_min_m, z_max_m) {
            Ok(est) => {
                let out = SubCaliperEstimate {
                    caliper_m: est.caliper_m,
                    caliper_rmse_m: est.caliper_rmse_m,
                    center_xy_m: est.center_xy_m,
                    valid_slices: est.valid_slices,
                };
                unsafe {
                    out_caliper.write(out);
                }
                SUB_VOXELCROWN_OK
            }
            Err(e) => set_error(map_core_error(&e), e.to_string()),
        }
    })
}

/// Cast a single two-level 3D bitmask DDA ray.
///
/// # Safety
/// `grid` must be live; `origin_xyz` and `dir_xyz` must point to 3 readable floats;
/// `out_hit` must be writable; `out_ray_hit` may be NULL or writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_raycast(
    grid: *const SubVoxelGrid,
    origin_xyz: *const f32,
    dir_xyz: *const f32,
    max_dist_m: f32,
    out_hit: *mut bool,
    out_ray_hit: *mut SubRayHit,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if grid.is_null() || origin_xyz.is_null() || dir_xyz.is_null() || out_hit.is_null() {
            return set_error(SUB_VOXELCROWN_ERR_NULL, "null pointer passed to raycast");
        }
        if !max_dist_m.is_finite() || max_dist_m <= 0.0 {
            return set_error(SUB_VOXELCROWN_ERR_ARG, "max_dist_m must be finite and > 0");
        }
        let o_slice = unsafe { slice::from_raw_parts(origin_xyz, 3) };
        let d_slice = unsafe { slice::from_raw_parts(dir_xyz, 3) };
        let origin = [o_slice[0], o_slice[1], o_slice[2]];
        let dir = [d_slice[0], d_slice[1], d_slice[2]];
        if !origin.iter().all(|v| v.is_finite()) || !dir.iter().all(|v| v.is_finite()) {
            return set_error(SUB_VOXELCROWN_ERR_ARG, "non-finite ray origin or direction");
        }
        let len2 = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
        if !len2.is_finite() || len2 <= 1e-24 {
            return set_error(
                SUB_VOXELCROWN_ERR_ARG,
                "ray direction must have finite squared length > 1e-24",
            );
        }
        let g = unsafe { &*grid };
        match raycast_dda(&g.inner, origin, dir, max_dist_m) {
            Some(hit) => unsafe {
                out_hit.write(true);
                if !out_ray_hit.is_null() {
                    out_ray_hit.write(SubRayHit {
                        distance_m: hit.distance_m,
                        position_m: hit.position_m,
                        voxel: hit.voxel,
                        normal: hit.normal,
                    });
                }
            },
            None => unsafe {
                out_hit.write(false);
            },
        }
        SUB_VOXELCROWN_OK
    })
}

/// Compute local hemispherical Sky-View Factor (`[0.0, 1.0]`) at `origin_xyz`.
///
/// # Safety
/// `grid` must be live; `origin_xyz` must point to 3 readable floats; `out_svf` writable.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_compute_svf(
    grid: *const SubVoxelGrid,
    origin_xyz: *const f32,
    n_rays: u32,
    out_svf: *mut f32,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if grid.is_null() || origin_xyz.is_null() || out_svf.is_null() {
            return set_error(
                SUB_VOXELCROWN_ERR_NULL,
                "null pointer passed to compute_svf",
            );
        }
        if n_rays == 0 {
            return set_error(SUB_VOXELCROWN_ERR_ARG, "n_rays must be > 0");
        }
        let o_slice = unsafe { slice::from_raw_parts(origin_xyz, 3) };
        let origin = [o_slice[0], o_slice[1], o_slice[2]];
        if !origin.iter().all(|v| v.is_finite()) {
            return set_error(SUB_VOXELCROWN_ERR_ARG, "non-finite SVF origin");
        }
        let g = unsafe { &*grid };
        let svf = compute_svf(&g.inner, origin, n_rays as usize);
        unsafe {
            out_svf.write(svf);
        }
        SUB_VOXELCROWN_OK
    })
}

/// Compute variable-rate `L/ha` spray prescription cells.
///
/// # Safety
/// If `count > 0`, `inputs` must be readable for `count` items and `out_cells`
/// writable for `count` items. `cfg` may be NULL for defaults.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelcrown_compute_spray_map(
    inputs: *const SubSprayInput,
    count: usize,
    cfg: *const SubSprayConfig,
    out_cells: *mut SubSprayCell,
) -> i32 {
    ffi_guard(|| {
        clear_error();
        if count == 0 {
            return SUB_VOXELCROWN_OK;
        }
        if inputs.is_null() || out_cells.is_null() {
            return set_error(
                SUB_VOXELCROWN_ERR_NULL,
                "null pointer passed to compute_spray_map",
            );
        }
        if inputs.align_offset(align_of::<SubSprayInput>()) != 0
            || out_cells.align_offset(align_of::<SubSprayCell>()) != 0
            || (!cfg.is_null() && cfg.align_offset(align_of::<SubSprayConfig>()) != 0)
        {
            return set_error(
                SUB_VOXELCROWN_ERR_ARG,
                "unaligned pointer passed to compute_spray_map",
            );
        }
        let max_items =
            (isize::MAX as usize) / size_of::<SubSprayCell>().max(size_of::<SubSprayInput>());
        if count > max_items {
            return set_error(SUB_VOXELCROWN_ERR_ARG, "spray input count overflow");
        }

        let spray_cfg = if cfg.is_null() {
            SprayMapConfig::default()
        } else {
            let c = unsafe { *cfg };
            if !c.base_l_ha.is_finite()
                || !c.min_l_ha.is_finite()
                || !c.max_l_ha.is_finite()
                || !c.ref_volume_m3.is_finite()
                || !c.alpha_void.is_finite()
                || !c.gap_threshold_m3.is_finite()
                || c.ref_volume_m3 <= 0.0
                || c.base_l_ha < 0.0
                || c.min_l_ha < 0.0
                || c.max_l_ha < c.min_l_ha
                || c.gap_threshold_m3 < 0.0
            {
                return set_error(SUB_VOXELCROWN_ERR_ARG, "invalid SubSprayConfig parameters");
            }
            SprayMapConfig {
                base_l_ha: c.base_l_ha,
                ref_volume_m3: c.ref_volume_m3,
                alpha_void: c.alpha_void,
                min_l_ha: c.min_l_ha,
                max_l_ha: c.max_l_ha,
                gap_threshold_m3: c.gap_threshold_m3,
            }
        };

        // Read all caller inputs into an owned Vec first so any borrow on `inputs`
        // ends before writing `out_cells` (sound even if caller aliases buffers).
        let core_in = {
            // SAFETY: Caller guarantees `inputs` is readable for `count` aligned items.
            let raw_in = unsafe { slice::from_raw_parts(inputs, count) };
            let mut v = Vec::with_capacity(count);
            for item in raw_in {
                if !item.x_m.is_finite()
                    || !item.y_m.is_finite()
                    || !item.effective_volume_m3.is_finite()
                    || !item.porosity_ratio.is_finite()
                {
                    return set_error(SUB_VOXELCROWN_ERR_ARG, "non-finite SubSprayInput field");
                }
                v.push(TreeSprayInput {
                    tree_id: item.tree_id,
                    x_m: item.x_m,
                    y_m: item.y_m,
                    effective_volume_m3: item.effective_volume_m3,
                    porosity_ratio: item.porosity_ratio,
                });
            }
            v
        };

        let cells = compute_spray_map(&core_in, &spray_cfg);
        for (i, (cell, inp)) in cells.iter().zip(core_in.iter()).enumerate() {
            // SAFETY: Caller guarantees `out_cells` is writable for `count` aligned items.
            // Writing via raw pointer avoids forming `&mut [SubSprayCell]` over uninitialized
            // caller memory (which would be UB for uninitialized `bool` fields).
            unsafe {
                out_cells.add(i).write(SubSprayCell {
                    tree_id: cell.tree_id,
                    x_m: cell.x_m,
                    y_m: cell.y_m,
                    effective_volume_m3: inp.effective_volume_m3,
                    porosity_ratio: inp.porosity_ratio,
                    dose_l_ha: cell.dose_l_ha,
                    shutoff: cell.shutoff,
                });
            }
        }
        SUB_VOXELCROWN_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use sub_voxelcrown_core::synth::{
        generate_tree_point_cloud, generate_trunk_cloud, SyntheticTreeConfig, SyntheticTrunkConfig,
    };

    fn flatten_points(pts: &[[f32; 3]]) -> Vec<f32> {
        let mut out = Vec::with_capacity(pts.len() * 3);
        for p in pts {
            out.extend_from_slice(p);
        }
        out
    }

    #[test]
    fn ffi_version_and_null_error_handling() {
        let ver = unsafe { CStr::from_ptr(sub_voxelcrown_version()) }
            .to_str()
            .unwrap();
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));

        let mut grid: *mut SubVoxelGrid = ptr::null_mut();
        let rc = unsafe { sub_voxelcrown_grid_from_points(ptr::null(), 10, 0.05, &mut grid) };
        assert_eq!(rc, SUB_VOXELCROWN_ERR_NULL);
        assert_eq!(sub_voxelcrown_error_code(), SUB_VOXELCROWN_ERR_NULL);
        let err = unsafe { CStr::from_ptr(sub_voxelcrown_error()) }
            .to_str()
            .unwrap();
        assert!(!err.is_empty());
        assert!(grid.is_null());
    }

    #[test]
    fn ffi_end_to_end_grid_bricks_svc1_metrics_dda_and_spray() {
        let cfg = SyntheticTreeConfig {
            point_count: 3_000,
            ..SyntheticTreeConfig::default()
        };
        let pts = generate_tree_point_cloud(&cfg);
        let flat = flatten_points(&pts);

        let mut grid: *mut SubVoxelGrid = ptr::null_mut();
        let rc =
            unsafe { sub_voxelcrown_grid_from_points(flat.as_ptr(), pts.len(), 0.05, &mut grid) };
        assert_eq!(rc, SUB_VOXELCROWN_OK);
        assert!(!grid.is_null());

        let mut info = SubGridInfo::default();
        assert_eq!(
            unsafe { sub_voxelcrown_grid_info(grid, &mut info) },
            SUB_VOXELCROWN_OK
        );
        assert!(info.brick_count > 0);
        assert!(info.occupied_voxels > 0);

        let mut bricks: *const SubBrick64 = ptr::null();
        let mut coords: *const SubBrickCoord = ptr::null();
        let mut count: usize = 0;
        assert_eq!(
            unsafe { sub_voxelcrown_grid_bricks(grid, &mut bricks, &mut coords, &mut count) },
            SUB_VOXELCROWN_OK
        );
        assert_eq!(count, info.brick_count as usize);

        let mut word_brick_count = 0usize;
        let words = unsafe { sub_voxelcrown_grid_brick_words(grid, &mut word_brick_count) };
        assert_eq!(word_brick_count, count);
        assert!(!words.is_null());

        let brick_slice = unsafe { slice::from_raw_parts(bricks, count) };
        let word_slice = unsafe { slice::from_raw_parts(words, count * 8) };
        let mut pop = 0u32;
        for (bi, b) in brick_slice.iter().enumerate() {
            for lz in 0..8 {
                assert_eq!(b.slices[lz], word_slice[bi * 8 + lz]);
                pop += b.slices[lz].count_ones();
            }
        }
        assert_eq!(pop, info.occupied_voxels);

        // SVC1 round-trip
        let mut svc_ptr: *mut u8 = ptr::null_mut();
        let mut svc_len: usize = 0;
        assert_eq!(
            unsafe { sub_voxelcrown_encode_svc1(grid, true, &mut svc_ptr, &mut svc_len) },
            SUB_VOXELCROWN_OK
        );
        assert!(svc_len >= 48);

        let mut decoded: *mut SubVoxelGrid = ptr::null_mut();
        assert_eq!(
            unsafe { sub_voxelcrown_decode_svc1(svc_ptr, svc_len, &mut decoded) },
            SUB_VOXELCROWN_OK
        );
        unsafe { sub_voxelcrown_bytes_free(svc_ptr, svc_len) };

        let mut dec_info = SubGridInfo::default();
        assert_eq!(
            unsafe { sub_voxelcrown_grid_info(decoded, &mut dec_info) },
            SUB_VOXELCROWN_OK
        );
        assert_eq!(dec_info.brick_count, info.brick_count);
        assert_eq!(dec_info.occupied_voxels, info.occupied_voxels);

        // Canopy metrics
        let mut metrics = SubCanopyMetrics::default();
        assert_eq!(
            unsafe { sub_voxelcrown_compute_metrics(grid, flat.as_ptr(), pts.len(), &mut metrics) },
            SUB_VOXELCROWN_OK
        );
        assert!(metrics.voxel_volume_m3 > 0.0);
        assert!(metrics.hull_volume_m3 >= metrics.voxel_volume_m3);

        // DDA + SVF
        let origin = [-3.0f32, 0.0, 2.0];
        let dir = [1.0f32, 0.0, 0.0];
        let mut hit = false;
        let mut ray_hit = SubRayHit::default();
        assert_eq!(
            unsafe {
                sub_voxelcrown_raycast(
                    decoded,
                    origin.as_ptr(),
                    dir.as_ptr(),
                    20.0,
                    &mut hit,
                    &mut ray_hit,
                )
            },
            SUB_VOXELCROWN_OK
        );
        assert!(hit);
        assert!(ray_hit.distance_m > 0.0);

        let mut svf = -1.0f32;
        assert_eq!(
            unsafe { sub_voxelcrown_compute_svf(decoded, [0.0, 0.0, 0.5].as_ptr(), 64, &mut svf) },
            SUB_VOXELCROWN_OK
        );
        assert!((0.0..=1.0).contains(&svf));

        // Spray map with gap shutoff
        let inputs = [
            SubSprayInput {
                tree_id: 1,
                x_m: 0.0,
                y_m: 0.0,
                effective_volume_m3: metrics.voxel_volume_m3,
                porosity_ratio: metrics.porosity_ratio,
            },
            SubSprayInput {
                tree_id: 2,
                x_m: 2.5,
                y_m: 0.0,
                effective_volume_m3: 0.0,
                porosity_ratio: 1.0,
            },
        ];
        let mut cells = [SubSprayCell::default(); 2];
        assert_eq!(
            unsafe {
                sub_voxelcrown_compute_spray_map(
                    inputs.as_ptr(),
                    2,
                    ptr::null(),
                    cells.as_mut_ptr(),
                )
            },
            SUB_VOXELCROWN_OK
        );
        assert!(cells[0].dose_l_ha > 0.0 && !cells[0].shutoff);
        assert_eq!(cells[1].dose_l_ha, 0.0);
        assert!(cells[1].shutoff);

        unsafe {
            sub_voxelcrown_grid_free(decoded);
            sub_voxelcrown_grid_free(grid);
        }
    }

    #[test]
    fn ffi_gicp_and_caliper() {
        let trunk = generate_trunk_cloud(&SyntheticTrunkConfig {
            diameter_m: 0.12,
            point_count: 800,
            ..SyntheticTrunkConfig::default()
        });
        let shifted: Vec<[f32; 3]> = trunk
            .iter()
            .map(|p| [p[0] + 0.04, p[1] - 0.03, p[2]])
            .collect();
        let flat_dst = flatten_points(&trunk);
        let flat_src = flatten_points(&shifted);

        let mut tf = SubSe3Transform::default();
        assert_eq!(
            unsafe {
                sub_voxelcrown_align_gicp(
                    flat_src.as_ptr(),
                    shifted.len(),
                    flat_dst.as_ptr(),
                    trunk.len(),
                    &mut tf,
                )
            },
            SUB_VOXELCROWN_OK
        );
        assert!(tf.iterations > 0);

        let mut cal = SubCaliperEstimate::default();
        assert_eq!(
            unsafe {
                sub_voxelcrown_fit_caliper(flat_dst.as_ptr(), trunk.len(), 0.15, 0.90, &mut cal)
            },
            SUB_VOXELCROWN_OK
        );
        assert!((cal.caliper_m - 0.12).abs() < 0.01);
        assert!(cal.valid_slices > 0);
    }

    #[test]
    fn ffi_spray_map_writes_uninitialized_output_safely() {
        use std::mem::MaybeUninit;

        let inputs = [
            SubSprayInput {
                tree_id: 10,
                x_m: 1.0,
                y_m: 2.0,
                effective_volume_m3: 1.2,
                porosity_ratio: 0.25,
            },
            SubSprayInput {
                tree_id: 11,
                x_m: 4.0,
                y_m: 2.0,
                effective_volume_m3: 0.0,
                porosity_ratio: 1.0,
            },
            SubSprayInput {
                tree_id: 12,
                x_m: 7.0,
                y_m: 2.0,
                effective_volume_m3: 2.4,
                porosity_ratio: 0.15,
            },
            SubSprayInput {
                tree_id: 13,
                x_m: 10.0,
                y_m: 2.0,
                effective_volume_m3: 0.02,
                porosity_ratio: 0.9,
            },
        ];

        // Pure uninitialized stack buffer (no prior writes; mirrors C `SubSprayCell out[4];`).
        let mut uninit_out = MaybeUninit::<[SubSprayCell; 4]>::uninit();
        let rc = unsafe {
            sub_voxelcrown_compute_spray_map(
                inputs.as_ptr(),
                inputs.len(),
                ptr::null(),
                uninit_out.as_mut_ptr().cast::<SubSprayCell>(),
            )
        };
        assert_eq!(rc, SUB_VOXELCROWN_OK);
        let out = unsafe { uninit_out.assume_init() };
        assert_eq!(out[0].tree_id, 10);
        assert!(out[0].dose_l_ha > 0.0 && !out[0].shutoff);
        assert_eq!(out[1].tree_id, 11);
        assert_eq!(out[1].dose_l_ha, 0.0);
        assert!(out[1].shutoff);
        assert_eq!(out[2].tree_id, 12);
        assert!(out[2].dose_l_ha >= out[0].dose_l_ha && !out[2].shutoff);
        assert_eq!(out[3].tree_id, 13);
        assert_eq!(out[3].effective_volume_m3, 0.02);
        assert_eq!(out[3].porosity_ratio, 0.9);

        // Poisoned 0xFF buffer (invalid `bool` bit pattern before call) must be cleanly overwritten.
        let mut poisoned_out = MaybeUninit::<[SubSprayCell; 4]>::uninit();
        unsafe {
            ptr::write_bytes(poisoned_out.as_mut_ptr(), 0xFF, 1);
        }
        let rc2 = unsafe {
            sub_voxelcrown_compute_spray_map(
                inputs.as_ptr(),
                inputs.len(),
                ptr::null(),
                poisoned_out.as_mut_ptr().cast::<SubSprayCell>(),
            )
        };
        assert_eq!(rc2, SUB_VOXELCROWN_OK);
        let out2 = unsafe { poisoned_out.assume_init() };
        assert_eq!(out2, out);
    }

    #[test]
    fn ffi_fit_caliper_rejects_wide_z_span() {
        let trunk = generate_trunk_cloud(&SyntheticTrunkConfig {
            diameter_m: 0.12,
            point_count: 200,
            ..SyntheticTrunkConfig::default()
        });
        let flat = flatten_points(&trunk);
        let mut cal = SubCaliperEstimate::default();

        let rc =
            unsafe { sub_voxelcrown_fit_caliper(flat.as_ptr(), trunk.len(), 0.0, 1e8, &mut cal) };
        assert_eq!(rc, SUB_VOXELCROWN_ERR_ARG);
        assert_eq!(sub_voxelcrown_error_code(), SUB_VOXELCROWN_ERR_ARG);
        let err = unsafe { CStr::from_ptr(sub_voxelcrown_error()) }
            .to_str()
            .unwrap();
        assert!(!err.is_empty());

        let rc_max = unsafe {
            sub_voxelcrown_fit_caliper(flat.as_ptr(), trunk.len(), 0.0, f32::MAX, &mut cal)
        };
        assert_eq!(rc_max, SUB_VOXELCROWN_ERR_ARG);
    }

    #[test]
    fn ffi_raycast_validation_matches_core_threshold() {
        let pts = [[0.0f32, 0.0, 0.0], [0.05, 0.05, 0.05]];
        let flat = flatten_points(&pts);
        let mut grid: *mut SubVoxelGrid = ptr::null_mut();
        assert_eq!(
            unsafe { sub_voxelcrown_grid_from_points(flat.as_ptr(), pts.len(), 0.1, &mut grid) },
            SUB_VOXELCROWN_OK
        );

        let origin = [-1.0f32, 0.02, 0.02];
        let mut hit = false;
        let mut ray_hit = SubRayHit::default();

        // Small direction with len2 = 1e-16 > 1e-24 (matches core threshold).
        let small_valid_dir = [1e-8f32, 0.0, 0.0];
        assert_eq!(
            unsafe {
                sub_voxelcrown_raycast(
                    grid,
                    origin.as_ptr(),
                    small_valid_dir.as_ptr(),
                    5.0,
                    &mut hit,
                    &mut ray_hit,
                )
            },
            SUB_VOXELCROWN_OK
        );
        assert!(hit);

        // Underflow squared length (len2 = 1e-26 <= 1e-24) -> ERR_ARG.
        let tiny_dir = [1e-13f32, 0.0, 0.0];
        assert_eq!(
            unsafe {
                sub_voxelcrown_raycast(
                    grid,
                    origin.as_ptr(),
                    tiny_dir.as_ptr(),
                    5.0,
                    &mut hit,
                    &mut ray_hit,
                )
            },
            SUB_VOXELCROWN_ERR_ARG
        );

        // Overflow squared length (len2 = inf) -> ERR_ARG.
        let huge_dir = [1e20f32, 0.0, 0.0];
        assert_eq!(
            unsafe {
                sub_voxelcrown_raycast(
                    grid,
                    origin.as_ptr(),
                    huge_dir.as_ptr(),
                    5.0,
                    &mut hit,
                    &mut ray_hit,
                )
            },
            SUB_VOXELCROWN_ERR_ARG
        );

        // Non-finite origin and non-positive max_dist -> ERR_ARG.
        let bad_origin = [f32::NAN, 0.0, 0.0];
        let unit_dir = [1.0f32, 0.0, 0.0];
        assert_eq!(
            unsafe {
                sub_voxelcrown_raycast(
                    grid,
                    bad_origin.as_ptr(),
                    unit_dir.as_ptr(),
                    5.0,
                    &mut hit,
                    &mut ray_hit,
                )
            },
            SUB_VOXELCROWN_ERR_ARG
        );
        assert_eq!(
            unsafe {
                sub_voxelcrown_raycast(
                    grid,
                    origin.as_ptr(),
                    unit_dir.as_ptr(),
                    0.0,
                    &mut hit,
                    &mut ray_hit,
                )
            },
            SUB_VOXELCROWN_ERR_ARG
        );
        assert_eq!(
            unsafe {
                sub_voxelcrown_raycast(
                    grid,
                    origin.as_ptr(),
                    unit_dir.as_ptr(),
                    f32::INFINITY,
                    &mut hit,
                    &mut ray_hit,
                )
            },
            SUB_VOXELCROWN_ERR_ARG
        );

        unsafe { sub_voxelcrown_grid_free(grid) };
    }

    #[test]
    fn ffi_borrow_points_xyz_is_zero_copy_and_validates() {
        let flat = [1.0f32, 2.0, 3.0, -4.5, 5.5, 6.5];
        let borrowed = unsafe { borrow_points_xyz(flat.as_ptr(), 2) }.unwrap();
        assert_eq!(borrowed.len(), 2);
        assert_eq!(borrowed[0], [1.0, 2.0, 3.0]);
        assert_eq!(borrowed[1], [-4.5, 5.5, 6.5]);
        assert_eq!(borrowed.as_ptr().cast::<f32>(), flat.as_ptr());

        assert_eq!(
            unsafe { borrow_points_xyz(ptr::null(), 1) }.unwrap_err().0,
            SUB_VOXELCROWN_ERR_NULL
        );
        assert_eq!(
            unsafe { borrow_points_xyz(flat.as_ptr(), 0) }
                .unwrap_err()
                .0,
            SUB_VOXELCROWN_ERR_ARG
        );
        let bad = [0.0f32, f32::NAN, 1.0];
        assert_eq!(
            unsafe { borrow_points_xyz(bad.as_ptr(), 1) }.unwrap_err().0,
            SUB_VOXELCROWN_ERR_ARG
        );
    }
}
