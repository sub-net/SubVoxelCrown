//! Portable SIMD primitives with zero-`unsafe` scalar fallbacks.
//!
//! When `--features simd` is disabled, this entire module compiles under
//! `#![forbid(unsafe_code)]` with clean scalar implementations.
//! When `--features simd` is enabled, architecture-specific kernels are used:
//! - `x86_64`: runtime-dispatched AVX2 (under `std` or `target_feature = "avx2"`)
//!   with SSE4.1 / SSE2 baseline (gated on `target_feature = "sse2"` so soft-float
//!   `x86_64-unknown-none` builds cleanly).
//! - `aarch64`: NEON (`target_feature = "neon"`).
//! - `wasm32`: WASM SIMD128 (`target_feature = "simd128"`).
//!
//! Every kernel maintains bit-exact parity with its scalar reference (no FMA
//! contraction, strict `<` smallest-index tie breaking, exact non-finite checks).

#![allow(dead_code)]

use crate::brick::Brick64;

/// Return `true` if AVX2 kernels are enabled and supported on the current CPU.
#[inline]
pub fn has_avx2() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "avx2"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "avx2"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_sse41() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.1"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "sse4.1"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("sse4.1")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.1"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "sse4.1"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

/// Human-readable name of the active SIMD backend (`"avx2"`, `"sse4.1"`, `"sse2"`,
/// `"neon"`, `"wasm-simd128"`, or `"scalar"`).
#[inline]
pub fn simd_backend_name() -> &'static str {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx2() {
            "avx2"
        } else if has_sse41() {
            "sse4.1"
        } else {
            "sse2"
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        "neon"
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        "wasm-simd128"
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        "scalar"
    }
}

// ============================================================================
// Scalar reference implementations (always compiled, zero unsafe)
// ============================================================================

/// Returns non-zero iff `x` is NaN or ±Inf (IEEE-754 exponent bits all 1).
#[inline(always)]
fn non_finite_flag(x: f32) -> u32 {
    u32::from((x.to_bits() & 0x7F80_0000) == 0x7F80_0000)
}

/// Canonicalize IEEE-754 `-0.0` to `+0.0` so signed-zero tie rules across
/// scalar, SSE2, AVX2, NEON, and WASM128 produce identical bit patterns.
#[inline(always)]
fn canonicalize_zero(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline(always)]
fn canonicalize_bounds(min: [f32; 3], max: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (
        [
            canonicalize_zero(min[0]),
            canonicalize_zero(min[1]),
            canonicalize_zero(min[2]),
        ],
        [
            canonicalize_zero(max[0]),
            canonicalize_zero(max[1]),
            canonicalize_zero(max[2]),
        ],
    )
}

#[inline]
pub(crate) fn minmax_bounds_f32_scalar(points: &[[f32; 3]]) -> Option<([f32; 3], [f32; 3])> {
    if points.is_empty() {
        return None;
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut bad_bits = 0u32;

    for &[x, y, z] in points {
        bad_bits |= non_finite_flag(x) | non_finite_flag(y) | non_finite_flag(z);
        if x < min_x {
            min_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if z < min_z {
            min_z = z;
        }
        if x > max_x {
            max_x = x;
        }
        if y > max_y {
            max_y = y;
        }
        if z > max_z {
            max_z = z;
        }
    }

    if bad_bits != 0 {
        return None;
    }
    Some(canonicalize_bounds(
        [min_x, min_y, min_z],
        [max_x, max_y, max_z],
    ))
}

#[inline(always)]
fn floor_f32_to_i32(v: f32) -> i32 {
    let i = v as i32;
    i - i32::from(v < (i as f32))
}

#[inline]
pub(crate) fn quantize_chunk8_f32_scalar(
    pts: &[[f32; 3]; 8],
    origin: [f32; 3],
    inv_voxel: f32,
) -> ([i32; 8], [i32; 8], [i32; 8]) {
    let mut vx = [0i32; 8];
    let mut vy = [0i32; 8];
    let mut vz = [0i32; 8];
    let [ox, oy, oz] = origin;
    for i in 0..8 {
        let [px, py, pz] = pts[i];
        vx[i] = floor_f32_to_i32((px - ox) * inv_voxel);
        vy[i] = floor_f32_to_i32((py - oy) * inv_voxel);
        vz[i] = floor_f32_to_i32((pz - oz) * inv_voxel);
    }
    (vx, vy, vz)
}

#[inline]
pub(crate) fn quantize_chunk8_f64_nonneg_scalar(
    pts: &[[f32; 3]; 8],
    origin: [f64; 3],
    voxel_size: f64,
) -> ([u32; 8], [u32; 8], [u32; 8]) {
    let mut vx = [0u32; 8];
    let mut vy = [0u32; 8];
    let mut vz = [0u32; 8];
    let [ox, oy, oz] = origin;
    for i in 0..8 {
        let [px, py, pz] = pts[i];
        vx[i] = ((f64::from(px) - ox) / voxel_size) as i32 as u32;
        vy[i] = ((f64::from(py) - oy) / voxel_size) as i32 as u32;
        vz[i] = ((f64::from(pz) - oz) / voxel_size) as i32 as u32;
    }
    (vx, vy, vz)
}

#[inline]
pub(crate) fn min_dist_sq_soa_scalar(
    qx: f32,
    qy: f32,
    qz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
) -> (f32, usize) {
    let n = xs.len().min(ys.len()).min(zs.len());
    let mut best_d2 = f32::INFINITY;
    let mut best_idx = usize::MAX;
    for i in 0..n {
        let dx = xs[i] - qx;
        let dy = ys[i] - qy;
        let dz = zs[i] - qz;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = i;
        }
    }
    (best_d2, best_idx)
}

#[inline]
pub(crate) fn dist_sq_soa_scalar(
    qx: f32,
    qy: f32,
    qz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    out_d2: &mut [f32],
) {
    let n = xs.len().min(ys.len()).min(zs.len()).min(out_d2.len());
    for i in 0..n {
        let dx = xs[i] - qx;
        let dy = ys[i] - qy;
        let dz = zs[i] - qz;
        out_d2[i] = dx * dx + dy * dy + dz * dz;
    }
}

// ============================================================================
// Public-within-crate dispatched API
// ============================================================================

/// Compute component-wise `(min_xyz, max_xyz)` over `points`.
///
/// Returns `None` if `points` is empty or any coordinate is NaN or infinite.
#[inline]
pub(crate) fn minmax_bounds_f32(points: &[[f32; 3]]) -> Option<([f32; 3], [f32; 3])> {
    if points.is_empty() {
        return None;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            return unsafe { x86::minmax_bounds_f32_avx2(points) };
        }
        // SAFETY: `target_feature = "sse2"` is enabled at compile time.
        unsafe { x86::minmax_bounds_f32_sse2(points) }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { neon::minmax_bounds_f32_neon(points) }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::minmax_bounds_f32_wasm(points)
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        minmax_bounds_f32_scalar(points)
    }
}

/// Quantize 8 3D points into integer voxel coordinates using `floor((p - origin) * inv_voxel)`.
#[inline]
pub(crate) fn quantize_chunk8_f32(
    pts: &[[f32; 3]; 8],
    origin: [f32; 3],
    inv_voxel: f32,
) -> ([i32; 8], [i32; 8], [i32; 8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            return unsafe { x86::quantize_chunk8_f32_avx2(pts, origin, inv_voxel) };
        }
        if has_sse41() {
            // SAFETY: `has_sse41()` verified SSE4.1 support.
            return unsafe { x86::quantize_chunk8_f32_sse41(pts, origin, inv_voxel) };
        }
        // SAFETY: `target_feature = "sse2"` is enabled at compile time.
        unsafe { x86::quantize_chunk8_f32_sse2(pts, origin, inv_voxel) }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { neon::quantize_chunk8_f32_neon(pts, origin, inv_voxel) }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::quantize_chunk8_f32_wasm(pts, origin, inv_voxel)
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        quantize_chunk8_f32_scalar(pts, origin, inv_voxel)
    }
}

/// Bit-exact `f64` non-negative voxel quantization for 8 points (`pts[i] >= origin`).
///
/// Matches `((f64::from(p) - origin) / voxel_size) as i32 as u32` bit-for-bit across all backends.
#[inline]
pub(crate) fn quantize_chunk8_f64_nonneg(
    pts: &[[f32; 3]; 8],
    origin: [f64; 3],
    voxel_size: f64,
) -> ([u32; 8], [u32; 8], [u32; 8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            return unsafe { x86::quantize_chunk8_f64_nonneg_avx2(pts, origin, voxel_size) };
        }
        // SAFETY: `target_feature = "sse2"` is enabled at compile time.
        unsafe { x86::quantize_chunk8_f64_nonneg_sse2(pts, origin, voxel_size) }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { neon::quantize_chunk8_f64_nonneg_neon(pts, origin, voxel_size) }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::quantize_chunk8_f64_nonneg_wasm(pts, origin, voxel_size)
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        quantize_chunk8_f64_nonneg_scalar(pts, origin, voxel_size)
    }
}

/// Find the minimum squared Euclidean distance and its smallest index across SoA slices.
///
/// Returns `(f32::INFINITY, usize::MAX)` when any slice is empty.
#[inline]
pub(crate) fn min_dist_sq_soa(
    qx: f32,
    qy: f32,
    qz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
) -> (f32, usize) {
    let n = xs.len().min(ys.len()).min(zs.len());
    if n == 0 {
        return (f32::INFINITY, usize::MAX);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if n <= i32::MAX as usize {
            if n >= 8 && has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2 support.
                return unsafe {
                    x86::min_dist_sq_soa_avx2(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n])
                };
            }
            if n >= 4 {
                // SAFETY: `target_feature = "sse2"` is enabled at compile time.
                return unsafe {
                    x86::min_dist_sq_soa_sse2(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n])
                };
            }
        }
        min_dist_sq_soa_scalar(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n])
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        if n >= 4 && n <= i32::MAX as usize {
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            return unsafe { neon::min_dist_sq_soa_neon(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n]) };
        }
        min_dist_sq_soa_scalar(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n])
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        if n >= 4 && n <= i32::MAX as usize {
            return wasm::min_dist_sq_soa_wasm(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n]);
        }
        min_dist_sq_soa_scalar(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n])
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        min_dist_sq_soa_scalar(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n])
    }
}

/// Find the minimum squared Euclidean distance across SoA slices, skipping `skip_idx`.
#[inline]
pub(crate) fn min_dist_sq_soa_excluding(
    qx: f32,
    qy: f32,
    qz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    skip_idx: usize,
) -> (f32, usize) {
    let n = xs.len().min(ys.len()).min(zs.len());
    if skip_idx >= n {
        return min_dist_sq_soa(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n]);
    }
    let (d_lo, i_lo) = min_dist_sq_soa(
        qx,
        qy,
        qz,
        &xs[..skip_idx],
        &ys[..skip_idx],
        &zs[..skip_idx],
    );
    let hi = skip_idx + 1;
    let (d_hi, i_hi_rel) = min_dist_sq_soa(qx, qy, qz, &xs[hi..n], &ys[hi..n], &zs[hi..n]);
    if d_hi < d_lo {
        (d_hi, hi + i_hi_rel)
    } else {
        (d_lo, i_lo)
    }
}

/// Compute squared Euclidean distances from `(qx, qy, qz)` to each SoA point into `out_d2`.
#[inline]
pub(crate) fn dist_sq_soa(
    qx: f32,
    qy: f32,
    qz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    out_d2: &mut [f32],
) {
    let n = xs.len().min(ys.len()).min(zs.len()).min(out_d2.len());
    if n == 0 {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if n >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                x86::dist_sq_soa_avx2(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n], &mut out_d2[..n]);
            }
            return;
        }
        if n >= 4 {
            // SAFETY: `target_feature = "sse2"` is enabled at compile time.
            unsafe {
                x86::dist_sq_soa_sse2(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n], &mut out_d2[..n]);
            }
            return;
        }
        dist_sq_soa_scalar(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n], &mut out_d2[..n]);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        if n >= 4 {
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            unsafe {
                neon::dist_sq_soa_neon(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n], &mut out_d2[..n]);
            }
            return;
        }
        dist_sq_soa_scalar(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n], &mut out_d2[..n]);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        if n >= 4 {
            wasm::dist_sq_soa_wasm(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n], &mut out_d2[..n]);
            return;
        }
        dist_sq_soa_scalar(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n], &mut out_d2[..n]);
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        dist_sq_soa_scalar(qx, qy, qz, &xs[..n], &ys[..n], &zs[..n], &mut out_d2[..n]);
    }
}

/// Mask-pruned bit-exact SoA 1-NN + 2nd-NN squared-distance cell scan.
///
/// Updates `(best_pos, best_d2, second_d2)` in exact ascending index order for points
/// `(xs[off], ys[off], zs[off])` with global index `(start + off) as u32`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_range_nearest_pair(
    qx: f32,
    qy: f32,
    qz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    start: usize,
    best_pos: &mut u32,
    best_d2: &mut f32,
    second_d2: &mut f32,
) {
    let n = xs.len().min(ys.len()).min(zs.len());
    if n == 0 {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if n >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                x86::scan_range_nearest_pair_avx2(
                    qx,
                    qy,
                    qz,
                    &xs[..n],
                    &ys[..n],
                    &zs[..n],
                    start,
                    best_pos,
                    best_d2,
                    second_d2,
                );
            }
            return;
        }
        if n >= 4 {
            // SAFETY: `target_feature = "sse2"` is enabled at compile time.
            unsafe {
                x86::scan_range_nearest_pair_sse2(
                    qx,
                    qy,
                    qz,
                    &xs[..n],
                    &ys[..n],
                    &zs[..n],
                    start,
                    best_pos,
                    best_d2,
                    second_d2,
                );
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        if n >= 4 {
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            unsafe {
                neon::scan_range_nearest_pair_neon(
                    qx,
                    qy,
                    qz,
                    &xs[..n],
                    &ys[..n],
                    &zs[..n],
                    start,
                    best_pos,
                    best_d2,
                    second_d2,
                );
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        if n >= 8 {
            wasm::scan_range_nearest_pair_wasm(
                qx,
                qy,
                qz,
                &xs[..n],
                &ys[..n],
                &zs[..n],
                start,
                best_pos,
                best_d2,
                second_d2,
            );
            return;
        }
    }
    scan_range_nearest_pair_scalar(
        qx,
        qy,
        qz,
        &xs[..n],
        &ys[..n],
        &zs[..n],
        start,
        best_pos,
        best_d2,
        second_d2,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_range_nearest_pair_scalar(
    qx: f32,
    qy: f32,
    qz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    start: usize,
    best_pos: &mut u32,
    best_d2: &mut f32,
    second_d2: &mut f32,
) {
    let n = xs.len().min(ys.len()).min(zs.len());
    let xs = &xs[..n];
    let ys = &ys[..n];
    let zs = &zs[..n];
    let mut bd2 = *best_d2;
    let mut sd2 = *second_d2;
    let mut bp = *best_pos;
    let s_u32 = start as u32;
    let e_u32 = (start + n) as u32;
    if bp < s_u32 || bp >= e_u32 {
        for off in 0..n {
            let dx = xs[off] - qx;
            let dy = ys[off] - qy;
            let dz = zs[off] - qz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < sd2 {
                if d2 < bd2 {
                    sd2 = bd2;
                    bd2 = d2;
                    bp = s_u32 + (off as u32);
                } else {
                    sd2 = d2;
                }
            }
        }
    } else {
        for off in 0..n {
            let dx = xs[off] - qx;
            let dy = ys[off] - qy;
            let dz = zs[off] - qz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < sd2 {
                let idx = s_u32 + (off as u32);
                if d2 < bd2 {
                    if bp != idx {
                        sd2 = bd2;
                        bp = idx;
                    }
                    bd2 = d2;
                } else if idx != bp {
                    sd2 = d2;
                }
            }
        }
    }
    *best_d2 = bd2;
    *second_d2 = sd2;
    *best_pos = bp;
}

/// Mask-pruned bit-exact SoA top-12 cell scan once all 12 slots are populated.
///
/// Updates `(worst_d2, worst_slot, idxs, dists)` in exact ascending index order.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_cell_top12_full(
    qx: f32,
    qy: f32,
    qz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    start: usize,
    worst_d2: &mut f32,
    worst_slot: &mut usize,
    idxs: &mut [u32; 12],
    dists: &mut [f32; 12],
) {
    let n = xs.len().min(ys.len()).min(zs.len());
    if n == 0 {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if n >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                x86::scan_cell_top12_full_avx2(
                    qx,
                    qy,
                    qz,
                    &xs[..n],
                    &ys[..n],
                    &zs[..n],
                    start,
                    worst_d2,
                    worst_slot,
                    idxs,
                    dists,
                );
            }
            return;
        }
        if n >= 4 {
            // SAFETY: `target_feature = "sse2"` is enabled at compile time.
            unsafe {
                x86::scan_cell_top12_full_sse2(
                    qx,
                    qy,
                    qz,
                    &xs[..n],
                    &ys[..n],
                    &zs[..n],
                    start,
                    worst_d2,
                    worst_slot,
                    idxs,
                    dists,
                );
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        if n >= 4 {
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            unsafe {
                neon::scan_cell_top12_full_neon(
                    qx,
                    qy,
                    qz,
                    &xs[..n],
                    &ys[..n],
                    &zs[..n],
                    start,
                    worst_d2,
                    worst_slot,
                    idxs,
                    dists,
                );
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        if n >= 8 {
            wasm::scan_cell_top12_full_wasm(
                qx,
                qy,
                qz,
                &xs[..n],
                &ys[..n],
                &zs[..n],
                start,
                worst_d2,
                worst_slot,
                idxs,
                dists,
            );
            return;
        }
    }
    scan_cell_top12_full_scalar(
        qx,
        qy,
        qz,
        &xs[..n],
        &ys[..n],
        &zs[..n],
        start,
        worst_d2,
        worst_slot,
        idxs,
        dists,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_cell_top12_full_scalar(
    qx: f32,
    qy: f32,
    qz: f32,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    start: usize,
    worst_d2: &mut f32,
    worst_slot: &mut usize,
    idxs: &mut [u32; 12],
    dists: &mut [f32; 12],
) {
    let n = xs.len().min(ys.len()).min(zs.len());
    let xs = &xs[..n];
    let ys = &ys[..n];
    let zs = &zs[..n];
    let s_u32 = start as u32;
    let mut w = *worst_d2;
    let mut ws = *worst_slot;
    for off in 0..n {
        let dx = xs[off] - qx;
        let dy = ys[off] - qy;
        let dz = zs[off] - qz;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < w {
            dists[ws] = d2;
            idxs[ws] = s_u32 + (off as u32);
            let (nw, nws) = crate::gicp::find_max_slot_12(dists);
            w = nw;
            ws = nws;
        }
    }
    *worst_d2 = w;
    *worst_slot = ws;
}

/// Whole-slice bit-exact `f64` non-negative voxel scatter into a power-of-two
/// small dense brick array (`dense.len()` must be a non-zero power of two).
#[inline]
pub(crate) fn scatter_small_dense_f64(
    points: &[[f32; 3]],
    origin: [f64; 3],
    voxel_size: f64,
    shift_y: u32,
    shift_z: u32,
    dense: &mut [Brick64],
) {
    debug_assert!(dense.len().is_power_of_two());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if points.len() >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                x86::scatter_small_dense_f64_avx2(
                    points, origin, voxel_size, shift_y, shift_z, dense,
                );
            }
            return;
        }
        if points.len() >= 8 {
            // SAFETY: `target_feature = "sse2"` is enabled at compile time.
            unsafe {
                x86::scatter_small_dense_f64_sse2(
                    points, origin, voxel_size, shift_y, shift_z, dense,
                );
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        if points.len() >= 8 {
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            unsafe {
                neon::scatter_small_dense_f64_neon(
                    points, origin, voxel_size, shift_y, shift_z, dense,
                );
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        if points.len() >= 8 {
            wasm::scatter_small_dense_f64_wasm(points, origin, voxel_size, shift_y, shift_z, dense);
            return;
        }
    }
    scatter_small_dense_f64_scalar(points, origin, voxel_size, shift_y, shift_z, dense);
}

#[inline]
pub(crate) fn scatter_small_dense_f64_scalar(
    points: &[[f32; 3]],
    origin: [f64; 3],
    voxel_size: f64,
    shift_y: u32,
    shift_z: u32,
    dense: &mut [Brick64],
) {
    let cap_mask = dense.len() - 1;
    let [ox, oy, oz] = origin;
    for &[px, py, pz] in points {
        let vx = ((f64::from(px) - ox) / voxel_size) as i32 as u32;
        let vy = ((f64::from(py) - oy) / voxel_size) as i32 as u32;
        let vz = ((f64::from(pz) - oz) / voxel_size) as i32 as u32;
        let slot =
            (((vz >> 3) << shift_z) | ((vy >> 3) << shift_y) | (vx >> 3)) as usize & cap_mask;
        dense[slot].slices[(vz & 7) as usize] |= 1u64 << (((vy & 7) << 3) | (vx & 7));
    }
}

/// Whole-slice bit-exact `f64` non-negative voxel scatter into a medium dense brick array.
#[inline]
pub(crate) fn scatter_medium_dense_f64(
    points: &[[f32; 3]],
    origin: [f64; 3],
    voxel_size: f64,
    nbx: usize,
    stride_z: usize,
    dense: &mut [Brick64],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if points.len() >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                x86::scatter_medium_dense_f64_avx2(
                    points, origin, voxel_size, nbx, stride_z, dense,
                );
            }
            return;
        }
        if points.len() >= 8 {
            // SAFETY: `target_feature = "sse2"` is enabled at compile time.
            unsafe {
                x86::scatter_medium_dense_f64_sse2(
                    points, origin, voxel_size, nbx, stride_z, dense,
                );
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        if points.len() >= 8 {
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            unsafe {
                neon::scatter_medium_dense_f64_neon(
                    points, origin, voxel_size, nbx, stride_z, dense,
                );
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        if points.len() >= 8 {
            wasm::scatter_medium_dense_f64_wasm(points, origin, voxel_size, nbx, stride_z, dense);
            return;
        }
    }
    scatter_medium_dense_f64_scalar(points, origin, voxel_size, nbx, stride_z, dense);
}

#[inline]
pub(crate) fn scatter_medium_dense_f64_scalar(
    points: &[[f32; 3]],
    origin: [f64; 3],
    voxel_size: f64,
    nbx: usize,
    stride_z: usize,
    dense: &mut [Brick64],
) {
    let [ox, oy, oz] = origin;
    for &[px, py, pz] in points {
        let vx = ((f64::from(px) - ox) / voxel_size) as i32 as u32;
        let vy = ((f64::from(py) - oy) / voxel_size) as i32 as u32;
        let vz = ((f64::from(pz) - oz) / voxel_size) as i32 as u32;
        let slot =
            ((vz >> 3) as usize) * stride_z + ((vy >> 3) as usize) * nbx + ((vx >> 3) as usize);
        dense[slot].slices[(vz & 7) as usize] |= 1u64 << (((vy & 7) << 3) | (vx & 7));
    }
}

/// Batch bit-exact `f64` non-negative voxel quantization for Tier 3 sparse dense-LUT scatter.
#[inline]
pub(crate) fn quantize_batch_f64_nonneg(
    points: &[[f32; 3]],
    origin: [f64; 3],
    voxel_size: f64,
    out_x: &mut [u32],
    out_y: &mut [u32],
    out_z: &mut [u32],
) {
    let n = points
        .len()
        .min(out_x.len())
        .min(out_y.len())
        .min(out_z.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if n >= 8 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe {
                x86::quantize_batch_f64_nonneg_avx2(
                    &points[..n],
                    origin,
                    voxel_size,
                    &mut out_x[..n],
                    &mut out_y[..n],
                    &mut out_z[..n],
                );
            }
            return;
        }
    }
    let chunks8 = n / 8;
    for c in 0..chunks8 {
        let off = c * 8;
        let chunk: &[[f32; 3]; 8] = points[off..off + 8].try_into().unwrap();
        let (vx, vy, vz) = quantize_chunk8_f64_nonneg(chunk, origin, voxel_size);
        out_x[off..off + 8].copy_from_slice(&vx);
        out_y[off..off + 8].copy_from_slice(&vy);
        out_z[off..off + 8].copy_from_slice(&vz);
    }
    let [ox, oy, oz] = origin;
    for i in chunks8 * 8..n {
        let [px, py, pz] = points[i];
        out_x[i] = ((f64::from(px) - ox) / voxel_size) as i32 as u32;
        out_y[i] = ((f64::from(py) - oy) / voxel_size) as i32 as u32;
        out_z[i] = ((f64::from(pz) - oz) / voxel_size) as i32 as u32;
    }
}

// ============================================================================
// x86_64 (AVX2 / SSE4.1 / SSE2)
// ============================================================================

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use core::arch::x86_64::*;

    /// Deinterleave 4 AoS `[x, y, z]` points (12 floats) into 3 SSE vectors `(x, y, z)`
    /// using 3 unaligned loads and 5 shuffles.
    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn load_deinterleave4_sse(ptr: *const f32) -> (__m128, __m128, __m128) {
        // SAFETY: caller guarantees at least 12 readable `f32` elements at `ptr`.
        let v0 = unsafe { _mm_loadu_ps(ptr) }; // [x0, y0, z0, x1]
        let v1 = unsafe { _mm_loadu_ps(ptr.add(4)) }; // [y1, z1, x2, y2]
        let v2 = unsafe { _mm_loadu_ps(ptr.add(8)) }; // [z2, x3, y3, z3]

        // s0 = [x2, y2, x3, y3]
        let s0 = _mm_shuffle_ps::<0b10_01_11_10>(v1, v2);
        // s1 = [y0, z0, y1, z1]
        let s1 = _mm_shuffle_ps::<0b01_00_10_01>(v0, v1);

        // x = [x0, x1, x2, x3]
        let x = _mm_shuffle_ps::<0b10_00_11_00>(v0, s0);
        // y = [y0, y1, y2, y3]
        let y = _mm_shuffle_ps::<0b11_01_10_00>(s1, s0);
        // z = [z0, z1, z2, z3]
        let z = _mm_shuffle_ps::<0b11_00_11_01>(s1, v2);
        (x, y, z)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn minmax_bounds_f32_avx2(
        points: &[[f32; 3]],
    ) -> Option<([f32; 3], [f32; 3])> {
        let n = points.len();
        let chunks8 = n / 8;

        let inf = _mm256_set1_ps(f32::INFINITY);
        let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut min0 = inf;
        let mut min1 = inf;
        let mut min2 = inf;
        let mut max0 = ninf;
        let mut max1 = ninf;
        let mut max2 = ninf;
        let mut bad = _mm256_setzero_ps();

        let base = points.as_ptr().cast::<f32>();
        let mut i = 0usize;
        while i < chunks8 {
            let p = unsafe { base.add(i * 24) };
            let v0 = unsafe { _mm256_loadu_ps(p) };
            let v1 = unsafe { _mm256_loadu_ps(p.add(8)) };
            let v2 = unsafe { _mm256_loadu_ps(p.add(16)) };

            // For any finite float v, v - v == +0.0 (all zero bits).
            // For NaN, +Inf, or -Inf, v - v is NaN (non-zero bits).
            bad = _mm256_or_ps(bad, _mm256_sub_ps(v0, v0));
            bad = _mm256_or_ps(bad, _mm256_sub_ps(v1, v1));
            bad = _mm256_or_ps(bad, _mm256_sub_ps(v2, v2));

            min0 = _mm256_min_ps(v0, min0);
            min1 = _mm256_min_ps(v1, min1);
            min2 = _mm256_min_ps(v2, min2);
            max0 = _mm256_max_ps(v0, max0);
            max1 = _mm256_max_ps(v1, max1);
            max2 = _mm256_max_ps(v2, max2);
            i += 1;
        }

        let mut bad_buf = [0u32; 8];
        unsafe { _mm256_storeu_si256(bad_buf.as_mut_ptr().cast(), _mm256_castps_si256(bad)) };
        if (bad_buf[0]
            | bad_buf[1]
            | bad_buf[2]
            | bad_buf[3]
            | bad_buf[4]
            | bad_buf[5]
            | bad_buf[6]
            | bad_buf[7])
            != 0
        {
            return None;
        }

        let mut min_pts = [[f32::INFINITY; 3]; 8];
        let mut max_pts = [[f32::NEG_INFINITY; 3]; 8];
        if chunks8 > 0 {
            let min_ptr = min_pts.as_mut_ptr().cast::<f32>();
            let max_ptr = max_pts.as_mut_ptr().cast::<f32>();
            unsafe {
                _mm256_storeu_ps(min_ptr, min0);
                _mm256_storeu_ps(min_ptr.add(8), min1);
                _mm256_storeu_ps(min_ptr.add(16), min2);
                _mm256_storeu_ps(max_ptr, max0);
                _mm256_storeu_ps(max_ptr.add(8), max1);
                _mm256_storeu_ps(max_ptr.add(16), max2);
            }
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_z = f32::NEG_INFINITY;

        if chunks8 > 0 {
            for k in 0..8 {
                let [lx, ly, lz] = min_pts[k];
                let [hx, hy, hz] = max_pts[k];
                if lx < min_x {
                    min_x = lx;
                }
                if ly < min_y {
                    min_y = ly;
                }
                if lz < min_z {
                    min_z = lz;
                }
                if hx > max_x {
                    max_x = hx;
                }
                if hy > max_y {
                    max_y = hy;
                }
                if hz > max_z {
                    max_z = hz;
                }
            }
        }

        let mut tail_bad = 0u32;
        for &[x, y, z] in &points[chunks8 * 8..] {
            tail_bad |=
                super::non_finite_flag(x) | super::non_finite_flag(y) | super::non_finite_flag(z);
            if x < min_x {
                min_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if z < min_z {
                min_z = z;
            }
            if x > max_x {
                max_x = x;
            }
            if y > max_y {
                max_y = y;
            }
            if z > max_z {
                max_z = z;
            }
        }
        if tail_bad != 0 {
            return None;
        }
        Some(super::canonicalize_bounds(
            [min_x, min_y, min_z],
            [max_x, max_y, max_z],
        ))
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn minmax_bounds_f32_sse2(
        points: &[[f32; 3]],
    ) -> Option<([f32; 3], [f32; 3])> {
        let n = points.len();
        let chunks4 = n / 4;

        let inf = _mm_set1_ps(f32::INFINITY);
        let ninf = _mm_set1_ps(f32::NEG_INFINITY);
        let mut min0 = inf;
        let mut min1 = inf;
        let mut min2 = inf;
        let mut max0 = ninf;
        let mut max1 = ninf;
        let mut max2 = ninf;
        let mut bad = _mm_setzero_ps();

        let base = points.as_ptr().cast::<f32>();
        let mut i = 0usize;
        while i < chunks4 {
            let p = unsafe { base.add(i * 12) };
            let v0 = unsafe { _mm_loadu_ps(p) };
            let v1 = unsafe { _mm_loadu_ps(p.add(4)) };
            let v2 = unsafe { _mm_loadu_ps(p.add(8)) };

            bad = _mm_or_ps(bad, _mm_sub_ps(v0, v0));
            bad = _mm_or_ps(bad, _mm_sub_ps(v1, v1));
            bad = _mm_or_ps(bad, _mm_sub_ps(v2, v2));

            min0 = _mm_min_ps(v0, min0);
            min1 = _mm_min_ps(v1, min1);
            min2 = _mm_min_ps(v2, min2);
            max0 = _mm_max_ps(v0, max0);
            max1 = _mm_max_ps(v1, max1);
            max2 = _mm_max_ps(v2, max2);
            i += 1;
        }

        let mut bad_buf = [0u32; 4];
        unsafe { _mm_storeu_si128(bad_buf.as_mut_ptr().cast(), _mm_castps_si128(bad)) };
        if (bad_buf[0] | bad_buf[1] | bad_buf[2] | bad_buf[3]) != 0 {
            return None;
        }

        let mut min_pts = [[f32::INFINITY; 3]; 4];
        let mut max_pts = [[f32::NEG_INFINITY; 3]; 4];
        if chunks4 > 0 {
            let min_ptr = min_pts.as_mut_ptr().cast::<f32>();
            let max_ptr = max_pts.as_mut_ptr().cast::<f32>();
            unsafe {
                _mm_storeu_ps(min_ptr, min0);
                _mm_storeu_ps(min_ptr.add(4), min1);
                _mm_storeu_ps(min_ptr.add(8), min2);
                _mm_storeu_ps(max_ptr, max0);
                _mm_storeu_ps(max_ptr.add(4), max1);
                _mm_storeu_ps(max_ptr.add(8), max2);
            }
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_z = f32::NEG_INFINITY;

        if chunks4 > 0 {
            for k in 0..4 {
                let [lx, ly, lz] = min_pts[k];
                let [hx, hy, hz] = max_pts[k];
                if lx < min_x {
                    min_x = lx;
                }
                if ly < min_y {
                    min_y = ly;
                }
                if lz < min_z {
                    min_z = lz;
                }
                if hx > max_x {
                    max_x = hx;
                }
                if hy > max_y {
                    max_y = hy;
                }
                if hz > max_z {
                    max_z = hz;
                }
            }
        }

        let mut tail_bad = 0u32;
        for &[x, y, z] in &points[chunks4 * 4..] {
            tail_bad |=
                super::non_finite_flag(x) | super::non_finite_flag(y) | super::non_finite_flag(z);
            if x < min_x {
                min_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if z < min_z {
                min_z = z;
            }
            if x > max_x {
                max_x = x;
            }
            if y > max_y {
                max_y = y;
            }
            if z > max_z {
                max_z = z;
            }
        }
        if tail_bad != 0 {
            return None;
        }
        Some(super::canonicalize_bounds(
            [min_x, min_y, min_z],
            [max_x, max_y, max_z],
        ))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn quantize_chunk8_f32_avx2(
        pts: &[[f32; 3]; 8],
        origin: [f32; 3],
        inv_voxel: f32,
    ) -> ([i32; 8], [i32; 8], [i32; 8]) {
        let base = pts.as_ptr().cast::<f32>();
        let (x0, y0, z0) = unsafe { load_deinterleave4_sse(base) };
        let (x1, y1, z1) = unsafe { load_deinterleave4_sse(base.add(12)) };

        let vx_f = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(x0), x1);
        let vy_f = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(y0), y1);
        let vz_f = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(z0), z1);

        let inv = _mm256_set1_ps(inv_voxel);
        let ox = _mm256_set1_ps(origin[0]);
        let oy = _mm256_set1_ps(origin[1]);
        let oz = _mm256_set1_ps(origin[2]);

        let qx = _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(_mm256_sub_ps(vx_f, ox), inv)));
        let qy = _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(_mm256_sub_ps(vy_f, oy), inv)));
        let qz = _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(_mm256_sub_ps(vz_f, oz), inv)));

        let mut out_x = [0i32; 8];
        let mut out_y = [0i32; 8];
        let mut out_z = [0i32; 8];
        unsafe {
            _mm256_storeu_si256(out_x.as_mut_ptr().cast(), qx);
            _mm256_storeu_si256(out_y.as_mut_ptr().cast(), qy);
            _mm256_storeu_si256(out_z.as_mut_ptr().cast(), qz);
        }
        (out_x, out_y, out_z)
    }

    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn quantize_chunk8_f32_sse41(
        pts: &[[f32; 3]; 8],
        origin: [f32; 3],
        inv_voxel: f32,
    ) -> ([i32; 8], [i32; 8], [i32; 8]) {
        let base = pts.as_ptr().cast::<f32>();
        let (x0, y0, z0) = unsafe { load_deinterleave4_sse(base) };
        let (x1, y1, z1) = unsafe { load_deinterleave4_sse(base.add(12)) };

        let inv = _mm_set1_ps(inv_voxel);
        let ox = _mm_set1_ps(origin[0]);
        let oy = _mm_set1_ps(origin[1]);
        let oz = _mm_set1_ps(origin[2]);

        let qx0 = _mm_cvttps_epi32(_mm_floor_ps(_mm_mul_ps(_mm_sub_ps(x0, ox), inv)));
        let qx1 = _mm_cvttps_epi32(_mm_floor_ps(_mm_mul_ps(_mm_sub_ps(x1, ox), inv)));
        let qy0 = _mm_cvttps_epi32(_mm_floor_ps(_mm_mul_ps(_mm_sub_ps(y0, oy), inv)));
        let qy1 = _mm_cvttps_epi32(_mm_floor_ps(_mm_mul_ps(_mm_sub_ps(y1, oy), inv)));
        let qz0 = _mm_cvttps_epi32(_mm_floor_ps(_mm_mul_ps(_mm_sub_ps(z0, oz), inv)));
        let qz1 = _mm_cvttps_epi32(_mm_floor_ps(_mm_mul_ps(_mm_sub_ps(z1, oz), inv)));

        let mut out_x = [0i32; 8];
        let mut out_y = [0i32; 8];
        let mut out_z = [0i32; 8];
        unsafe {
            _mm_storeu_si128(out_x.as_mut_ptr().cast(), qx0);
            _mm_storeu_si128(out_x.as_mut_ptr().add(4).cast(), qx1);
            _mm_storeu_si128(out_y.as_mut_ptr().cast(), qy0);
            _mm_storeu_si128(out_y.as_mut_ptr().add(4).cast(), qy1);
            _mm_storeu_si128(out_z.as_mut_ptr().cast(), qz0);
            _mm_storeu_si128(out_z.as_mut_ptr().add(4).cast(), qz1);
        }
        (out_x, out_y, out_z)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn floor_sse2_to_i32(v: __m128) -> __m128i {
        let i = _mm_cvttps_epi32(v);
        let fi = _mm_cvtepi32_ps(i);
        let adj = _mm_castps_si128(_mm_cmplt_ps(v, fi));
        _mm_add_epi32(i, adj)
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn quantize_chunk8_f32_sse2(
        pts: &[[f32; 3]; 8],
        origin: [f32; 3],
        inv_voxel: f32,
    ) -> ([i32; 8], [i32; 8], [i32; 8]) {
        let base = pts.as_ptr().cast::<f32>();
        let (x0, y0, z0) = unsafe { load_deinterleave4_sse(base) };
        let (x1, y1, z1) = unsafe { load_deinterleave4_sse(base.add(12)) };

        let inv = _mm_set1_ps(inv_voxel);
        let ox = _mm_set1_ps(origin[0]);
        let oy = _mm_set1_ps(origin[1]);
        let oz = _mm_set1_ps(origin[2]);

        let qx0 = unsafe { floor_sse2_to_i32(_mm_mul_ps(_mm_sub_ps(x0, ox), inv)) };
        let qx1 = unsafe { floor_sse2_to_i32(_mm_mul_ps(_mm_sub_ps(x1, ox), inv)) };
        let qy0 = unsafe { floor_sse2_to_i32(_mm_mul_ps(_mm_sub_ps(y0, oy), inv)) };
        let qy1 = unsafe { floor_sse2_to_i32(_mm_mul_ps(_mm_sub_ps(y1, oy), inv)) };
        let qz0 = unsafe { floor_sse2_to_i32(_mm_mul_ps(_mm_sub_ps(z0, oz), inv)) };
        let qz1 = unsafe { floor_sse2_to_i32(_mm_mul_ps(_mm_sub_ps(z1, oz), inv)) };

        let mut out_x = [0i32; 8];
        let mut out_y = [0i32; 8];
        let mut out_z = [0i32; 8];
        unsafe {
            _mm_storeu_si128(out_x.as_mut_ptr().cast(), qx0);
            _mm_storeu_si128(out_x.as_mut_ptr().add(4).cast(), qx1);
            _mm_storeu_si128(out_y.as_mut_ptr().cast(), qy0);
            _mm_storeu_si128(out_y.as_mut_ptr().add(4).cast(), qy1);
            _mm_storeu_si128(out_z.as_mut_ptr().cast(), qz0);
            _mm_storeu_si128(out_z.as_mut_ptr().add(4).cast(), qz1);
        }
        (out_x, out_y, out_z)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn quantize_chunk8_f64_nonneg_avx2(
        pts: &[[f32; 3]; 8],
        origin: [f64; 3],
        voxel_size: f64,
    ) -> ([u32; 8], [u32; 8], [u32; 8]) {
        let base = pts.as_ptr().cast::<f32>();
        let (x0, y0, z0) = unsafe { load_deinterleave4_sse(base) };
        let (x1, y1, z1) = unsafe { load_deinterleave4_sse(base.add(12)) };

        let vs = _mm256_set1_pd(voxel_size);
        let ox = _mm256_set1_pd(origin[0]);
        let oy = _mm256_set1_pd(origin[1]);
        let oz = _mm256_set1_pd(origin[2]);

        let qx0 = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_sub_pd(_mm256_cvtps_pd(x0), ox), vs));
        let qx1 = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_sub_pd(_mm256_cvtps_pd(x1), ox), vs));
        let qy0 = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_sub_pd(_mm256_cvtps_pd(y0), oy), vs));
        let qy1 = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_sub_pd(_mm256_cvtps_pd(y1), oy), vs));
        let qz0 = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_sub_pd(_mm256_cvtps_pd(z0), oz), vs));
        let qz1 = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_sub_pd(_mm256_cvtps_pd(z1), oz), vs));

        let mut out_x = [0u32; 8];
        let mut out_y = [0u32; 8];
        let mut out_z = [0u32; 8];
        unsafe {
            _mm_storeu_si128(out_x.as_mut_ptr().cast(), qx0);
            _mm_storeu_si128(out_x.as_mut_ptr().add(4).cast(), qx1);
            _mm_storeu_si128(out_y.as_mut_ptr().cast(), qy0);
            _mm_storeu_si128(out_y.as_mut_ptr().add(4).cast(), qy1);
            _mm_storeu_si128(out_z.as_mut_ptr().cast(), qz0);
            _mm_storeu_si128(out_z.as_mut_ptr().add(4).cast(), qz1);
        }
        (out_x, out_y, out_z)
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn quantize_chunk8_f64_nonneg_sse2(
        pts: &[[f32; 3]; 8],
        origin: [f64; 3],
        voxel_size: f64,
    ) -> ([u32; 8], [u32; 8], [u32; 8]) {
        let base = pts.as_ptr().cast::<f32>();
        let (x0, y0, z0) = unsafe { load_deinterleave4_sse(base) };
        let (x1, y1, z1) = unsafe { load_deinterleave4_sse(base.add(12)) };

        let vs = _mm_set1_pd(voxel_size);
        let ox = _mm_set1_pd(origin[0]);
        let oy = _mm_set1_pd(origin[1]);
        let oz = _mm_set1_pd(origin[2]);

        #[inline]
        #[target_feature(enable = "sse2")]
        unsafe fn cvt4_sse2(v: __m128, o: __m128d, vs: __m128d) -> __m128i {
            let lo = _mm_cvttpd_epi32(_mm_div_pd(_mm_sub_pd(_mm_cvtps_pd(v), o), vs));
            let hi_f = _mm_movehl_ps(v, v);
            let hi = _mm_cvttpd_epi32(_mm_div_pd(_mm_sub_pd(_mm_cvtps_pd(hi_f), o), vs));
            _mm_unpacklo_epi64(lo, hi)
        }

        let mut out_x = [0u32; 8];
        let mut out_y = [0u32; 8];
        let mut out_z = [0u32; 8];
        unsafe {
            _mm_storeu_si128(out_x.as_mut_ptr().cast(), cvt4_sse2(x0, ox, vs));
            _mm_storeu_si128(out_x.as_mut_ptr().add(4).cast(), cvt4_sse2(x1, ox, vs));
            _mm_storeu_si128(out_y.as_mut_ptr().cast(), cvt4_sse2(y0, oy, vs));
            _mm_storeu_si128(out_y.as_mut_ptr().add(4).cast(), cvt4_sse2(y1, oy, vs));
            _mm_storeu_si128(out_z.as_mut_ptr().cast(), cvt4_sse2(z0, oz, vs));
            _mm_storeu_si128(out_z.as_mut_ptr().add(4).cast(), cvt4_sse2(z1, oz, vs));
        }
        (out_x, out_y, out_z)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn min_dist_sq_soa_avx2(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
    ) -> (f32, usize) {
        let n = xs.len();
        let vqx = _mm256_set1_ps(qx);
        let vqy = _mm256_set1_ps(qy);
        let vqz = _mm256_set1_ps(qz);

        let mut best_d2 = _mm256_set1_ps(f32::INFINITY);
        let mut best_idx = _mm256_set1_epi32(-1);
        let mut cur_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let step = _mm256_set1_epi32(8);

        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();

        let chunks8 = n / 8;
        let mut c = 0usize;
        while c < chunks8 {
            let off = c * 8;
            let dx = _mm256_sub_ps(unsafe { _mm256_loadu_ps(xp.add(off)) }, vqx);
            let dy = _mm256_sub_ps(unsafe { _mm256_loadu_ps(yp.add(off)) }, vqy);
            let dz = _mm256_sub_ps(unsafe { _mm256_loadu_ps(zp.add(off)) }, vqz);

            let d2 = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                _mm256_mul_ps(dz, dz),
            );
            let mask = _mm256_cmp_ps::<_CMP_LT_OQ>(d2, best_d2);
            best_d2 = _mm256_blendv_ps(best_d2, d2, mask);
            best_idx = _mm256_blendv_epi8(best_idx, cur_idx, _mm256_castps_si256(mask));
            cur_idx = _mm256_add_epi32(cur_idx, step);
            c += 1;
        }

        let mut d_buf = [0.0f32; 8];
        let mut i_buf = [0i32; 8];
        unsafe {
            _mm256_storeu_ps(d_buf.as_mut_ptr(), best_d2);
            _mm256_storeu_si256(i_buf.as_mut_ptr().cast(), best_idx);
        }

        let mut scalar_best_d2 = f32::INFINITY;
        let mut scalar_best_idx = usize::MAX;
        for k in 0..8 {
            let d = d_buf[k];
            let idx_i32 = i_buf[k];
            if idx_i32 >= 0 {
                let idx = idx_i32 as usize;
                if d < scalar_best_d2 || (d == scalar_best_d2 && idx < scalar_best_idx) {
                    scalar_best_d2 = d;
                    scalar_best_idx = idx;
                }
            }
        }

        let mut tail = chunks8 * 8;
        if tail + 4 <= n {
            let sqx = _mm_set1_ps(qx);
            let sqy = _mm_set1_ps(qy);
            let sqz = _mm_set1_ps(qz);
            let dx = _mm_sub_ps(unsafe { _mm_loadu_ps(xp.add(tail)) }, sqx);
            let dy = _mm_sub_ps(unsafe { _mm_loadu_ps(yp.add(tail)) }, sqy);
            let dz = _mm_sub_ps(unsafe { _mm_loadu_ps(zp.add(tail)) }, sqz);
            let d2 = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                _mm_mul_ps(dz, dz),
            );
            let mut td = [0.0f32; 4];
            unsafe { _mm_storeu_ps(td.as_mut_ptr(), d2) };
            for (k, &d) in td.iter().enumerate() {
                if d < scalar_best_d2 {
                    scalar_best_d2 = d;
                    scalar_best_idx = tail + k;
                }
            }
            tail += 4;
        }
        while tail < n {
            let dx = xs[tail] - qx;
            let dy = ys[tail] - qy;
            let dz = zs[tail] - qz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < scalar_best_d2 {
                scalar_best_d2 = d2;
                scalar_best_idx = tail;
            }
            tail += 1;
        }

        (scalar_best_d2, scalar_best_idx)
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn min_dist_sq_soa_sse2(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
    ) -> (f32, usize) {
        let n = xs.len();
        let vqx = _mm_set1_ps(qx);
        let vqy = _mm_set1_ps(qy);
        let vqz = _mm_set1_ps(qz);

        let mut best_d2 = _mm_set1_ps(f32::INFINITY);
        let mut best_idx = _mm_set1_epi32(-1);
        let mut cur_idx = _mm_setr_epi32(0, 1, 2, 3);
        let step = _mm_set1_epi32(4);

        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();

        let chunks4 = n / 4;
        let mut c = 0usize;
        while c < chunks4 {
            let off = c * 4;
            let dx = _mm_sub_ps(unsafe { _mm_loadu_ps(xp.add(off)) }, vqx);
            let dy = _mm_sub_ps(unsafe { _mm_loadu_ps(yp.add(off)) }, vqy);
            let dz = _mm_sub_ps(unsafe { _mm_loadu_ps(zp.add(off)) }, vqz);

            let d2 = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                _mm_mul_ps(dz, dz),
            );
            let mask = _mm_cmplt_ps(d2, best_d2);
            let mask_i = _mm_castps_si128(mask);
            best_d2 = _mm_or_ps(_mm_and_ps(mask, d2), _mm_andnot_ps(mask, best_d2));
            best_idx = _mm_or_si128(
                _mm_and_si128(mask_i, cur_idx),
                _mm_andnot_si128(mask_i, best_idx),
            );
            cur_idx = _mm_add_epi32(cur_idx, step);
            c += 1;
        }

        let mut d_buf = [0.0f32; 4];
        let mut i_buf = [0i32; 4];
        unsafe {
            _mm_storeu_ps(d_buf.as_mut_ptr(), best_d2);
            _mm_storeu_si128(i_buf.as_mut_ptr().cast(), best_idx);
        }

        let mut scalar_best_d2 = f32::INFINITY;
        let mut scalar_best_idx = usize::MAX;
        for k in 0..4 {
            let d = d_buf[k];
            let idx_i32 = i_buf[k];
            if idx_i32 >= 0 {
                let idx = idx_i32 as usize;
                if d < scalar_best_d2 || (d == scalar_best_d2 && idx < scalar_best_idx) {
                    scalar_best_d2 = d;
                    scalar_best_idx = idx;
                }
            }
        }

        for tail in chunks4 * 4..n {
            let dx = xs[tail] - qx;
            let dy = ys[tail] - qy;
            let dz = zs[tail] - qz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < scalar_best_d2 {
                scalar_best_d2 = d2;
                scalar_best_idx = tail;
            }
        }

        (scalar_best_d2, scalar_best_idx)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dist_sq_soa_avx2(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        out_d2: &mut [f32],
    ) {
        let n = out_d2.len();
        let vqx = _mm256_set1_ps(qx);
        let vqy = _mm256_set1_ps(qy);
        let vqz = _mm256_set1_ps(qz);

        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let op = out_d2.as_mut_ptr();

        let chunks8 = n / 8;
        let mut c = 0usize;
        while c < chunks8 {
            let off = c * 8;
            let dx = _mm256_sub_ps(unsafe { _mm256_loadu_ps(xp.add(off)) }, vqx);
            let dy = _mm256_sub_ps(unsafe { _mm256_loadu_ps(yp.add(off)) }, vqy);
            let dz = _mm256_sub_ps(unsafe { _mm256_loadu_ps(zp.add(off)) }, vqz);
            let d2 = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                _mm256_mul_ps(dz, dz),
            );
            unsafe { _mm256_storeu_ps(op.add(off), d2) };
            c += 1;
        }

        let mut tail = chunks8 * 8;
        if tail + 4 <= n {
            let sqx = _mm_set1_ps(qx);
            let sqy = _mm_set1_ps(qy);
            let sqz = _mm_set1_ps(qz);
            let dx = _mm_sub_ps(unsafe { _mm_loadu_ps(xp.add(tail)) }, sqx);
            let dy = _mm_sub_ps(unsafe { _mm_loadu_ps(yp.add(tail)) }, sqy);
            let dz = _mm_sub_ps(unsafe { _mm_loadu_ps(zp.add(tail)) }, sqz);
            let d2 = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                _mm_mul_ps(dz, dz),
            );
            unsafe { _mm_storeu_ps(op.add(tail), d2) };
            tail += 4;
        }
        while tail < n {
            let dx = xs[tail] - qx;
            let dy = ys[tail] - qy;
            let dz = zs[tail] - qz;
            out_d2[tail] = dx * dx + dy * dy + dz * dz;
            tail += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn dist_sq_soa_sse2(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        out_d2: &mut [f32],
    ) {
        let n = out_d2.len();
        let vqx = _mm_set1_ps(qx);
        let vqy = _mm_set1_ps(qy);
        let vqz = _mm_set1_ps(qz);

        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let op = out_d2.as_mut_ptr();

        let chunks4 = n / 4;
        let mut c = 0usize;
        while c < chunks4 {
            let off = c * 4;
            let dx = _mm_sub_ps(unsafe { _mm_loadu_ps(xp.add(off)) }, vqx);
            let dy = _mm_sub_ps(unsafe { _mm_loadu_ps(yp.add(off)) }, vqy);
            let dz = _mm_sub_ps(unsafe { _mm_loadu_ps(zp.add(off)) }, vqz);
            let d2 = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                _mm_mul_ps(dz, dz),
            );
            unsafe { _mm_storeu_ps(op.add(off), d2) };
            c += 1;
        }

        for tail in chunks4 * 4..n {
            let dx = xs[tail] - qx;
            let dy = ys[tail] - qy;
            let dz = zs[tail] - qz;
            out_d2[tail] = dx * dx + dy * dy + dz * dz;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn scan_range_nearest_pair_avx2(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        start: usize,
        best_pos: &mut u32,
        best_d2: &mut f32,
        second_d2: &mut f32,
    ) {
        let n = xs.len().min(ys.len()).min(zs.len());
        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let vqx = _mm256_set1_ps(qx);
        let vqy = _mm256_set1_ps(qy);
        let vqz = _mm256_set1_ps(qz);

        let mut bd2 = *best_d2;
        let mut sd2 = *second_d2;
        let mut bp = *best_pos;
        let mut vsd2 = _mm256_set1_ps(sd2);
        let mut lanes = [0.0f32; 8];
        let s_u32 = start as u32;

        let mut off = 0usize;
        while off + 8 <= n {
            // SAFETY: `off + 8 <= n <= xs/ys/zs.len()`.
            let (vx, vy, vz) = unsafe {
                (
                    _mm256_loadu_ps(xp.add(off)),
                    _mm256_loadu_ps(yp.add(off)),
                    _mm256_loadu_ps(zp.add(off)),
                )
            };
            let dx = _mm256_sub_ps(vx, vqx);
            let dy = _mm256_sub_ps(vy, vqy);
            let dz = _mm256_sub_ps(vz, vqz);
            let d2 = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                _mm256_mul_ps(dz, dz),
            );
            let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(d2, vsd2)) as u32;
            if mask != 0 {
                // SAFETY: `lanes` holds 8 `f32`s.
                unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), d2) };
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let d = lanes[lane];
                    if d < sd2 {
                        let idx = s_u32 + ((off + lane) as u32);
                        if d < bd2 {
                            if bp != idx {
                                sd2 = bd2;
                                bp = idx;
                            }
                            bd2 = d;
                        } else if idx != bp {
                            sd2 = d;
                        }
                    }
                }
                vsd2 = _mm256_set1_ps(sd2);
            }
            off += 8;
        }

        *best_d2 = bd2;
        *second_d2 = sd2;
        *best_pos = bp;
        if off < n {
            super::scan_range_nearest_pair_scalar(
                qx,
                qy,
                qz,
                &xs[off..n],
                &ys[off..n],
                &zs[off..n],
                start + off,
                best_pos,
                best_d2,
                second_d2,
            );
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn scan_range_nearest_pair_sse2(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        start: usize,
        best_pos: &mut u32,
        best_d2: &mut f32,
        second_d2: &mut f32,
    ) {
        let n = xs.len().min(ys.len()).min(zs.len());
        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let vqx = _mm_set1_ps(qx);
        let vqy = _mm_set1_ps(qy);
        let vqz = _mm_set1_ps(qz);

        let mut bd2 = *best_d2;
        let mut sd2 = *second_d2;
        let mut bp = *best_pos;
        let mut vsd2 = _mm_set1_ps(sd2);
        let mut lanes = [0.0f32; 4];
        let s_u32 = start as u32;

        let mut off = 0usize;
        while off + 4 <= n {
            // SAFETY: `off + 4 <= n <= xs/ys/zs.len()`.
            let (vx, vy, vz) = unsafe {
                (
                    _mm_loadu_ps(xp.add(off)),
                    _mm_loadu_ps(yp.add(off)),
                    _mm_loadu_ps(zp.add(off)),
                )
            };
            let dx = _mm_sub_ps(vx, vqx);
            let dy = _mm_sub_ps(vy, vqy);
            let dz = _mm_sub_ps(vz, vqz);
            let d2 = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                _mm_mul_ps(dz, dz),
            );
            let mut mask = _mm_movemask_ps(_mm_cmplt_ps(d2, vsd2)) as u32;
            if mask != 0 {
                // SAFETY: `lanes` holds 4 `f32`s.
                unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), d2) };
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let d = lanes[lane];
                    if d < sd2 {
                        let idx = s_u32 + ((off + lane) as u32);
                        if d < bd2 {
                            if bp != idx {
                                sd2 = bd2;
                                bp = idx;
                            }
                            bd2 = d;
                        } else if idx != bp {
                            sd2 = d;
                        }
                    }
                }
                vsd2 = _mm_set1_ps(sd2);
            }
            off += 4;
        }

        *best_d2 = bd2;
        *second_d2 = sd2;
        *best_pos = bp;
        if off < n {
            super::scan_range_nearest_pair_scalar(
                qx,
                qy,
                qz,
                &xs[off..n],
                &ys[off..n],
                &zs[off..n],
                start + off,
                best_pos,
                best_d2,
                second_d2,
            );
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn scan_cell_top12_full_avx2(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        start: usize,
        worst_d2: &mut f32,
        worst_slot: &mut usize,
        idxs: &mut [u32; 12],
        dists: &mut [f32; 12],
    ) {
        let n = xs.len().min(ys.len()).min(zs.len());
        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let vqx = _mm256_set1_ps(qx);
        let vqy = _mm256_set1_ps(qy);
        let vqz = _mm256_set1_ps(qz);

        let mut w = *worst_d2;
        let mut ws = *worst_slot;
        let mut vw = _mm256_set1_ps(w);
        let mut lanes = [0.0f32; 8];
        let s_u32 = start as u32;

        let mut off = 0usize;
        while off + 8 <= n {
            // SAFETY: `off + 8 <= n <= xs/ys/zs.len()`.
            let (vx, vy, vz) = unsafe {
                (
                    _mm256_loadu_ps(xp.add(off)),
                    _mm256_loadu_ps(yp.add(off)),
                    _mm256_loadu_ps(zp.add(off)),
                )
            };
            let dx = _mm256_sub_ps(vx, vqx);
            let dy = _mm256_sub_ps(vy, vqy);
            let dz = _mm256_sub_ps(vz, vqz);
            let d2 = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                _mm256_mul_ps(dz, dz),
            );
            let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(d2, vw)) as u32;
            if mask != 0 {
                // SAFETY: `lanes` holds 8 `f32`s.
                unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), d2) };
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let d = lanes[lane];
                    if d < w {
                        dists[ws] = d;
                        idxs[ws] = s_u32 + ((off + lane) as u32);
                        let (nw, nws) = crate::gicp::find_max_slot_12(dists);
                        w = nw;
                        ws = nws;
                    }
                }
                vw = _mm256_set1_ps(w);
            }
            off += 8;
        }

        *worst_d2 = w;
        *worst_slot = ws;
        if off < n {
            super::scan_cell_top12_full_scalar(
                qx,
                qy,
                qz,
                &xs[off..n],
                &ys[off..n],
                &zs[off..n],
                start + off,
                worst_d2,
                worst_slot,
                idxs,
                dists,
            );
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn scan_cell_top12_full_sse2(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        start: usize,
        worst_d2: &mut f32,
        worst_slot: &mut usize,
        idxs: &mut [u32; 12],
        dists: &mut [f32; 12],
    ) {
        let n = xs.len().min(ys.len()).min(zs.len());
        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let vqx = _mm_set1_ps(qx);
        let vqy = _mm_set1_ps(qy);
        let vqz = _mm_set1_ps(qz);

        let mut w = *worst_d2;
        let mut ws = *worst_slot;
        let mut vw = _mm_set1_ps(w);
        let mut lanes = [0.0f32; 4];
        let s_u32 = start as u32;

        let mut off = 0usize;
        while off + 4 <= n {
            // SAFETY: `off + 4 <= n <= xs/ys/zs.len()`.
            let (vx, vy, vz) = unsafe {
                (
                    _mm_loadu_ps(xp.add(off)),
                    _mm_loadu_ps(yp.add(off)),
                    _mm_loadu_ps(zp.add(off)),
                )
            };
            let dx = _mm_sub_ps(vx, vqx);
            let dy = _mm_sub_ps(vy, vqy);
            let dz = _mm_sub_ps(vz, vqz);
            let d2 = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                _mm_mul_ps(dz, dz),
            );
            let mut mask = _mm_movemask_ps(_mm_cmplt_ps(d2, vw)) as u32;
            if mask != 0 {
                // SAFETY: `lanes` holds 4 `f32`s.
                unsafe { _mm_storeu_ps(lanes.as_mut_ptr(), d2) };
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let d = lanes[lane];
                    if d < w {
                        dists[ws] = d;
                        idxs[ws] = s_u32 + ((off + lane) as u32);
                        let (nw, nws) = crate::gicp::find_max_slot_12(dists);
                        w = nw;
                        ws = nws;
                    }
                }
                vw = _mm_set1_ps(w);
            }
            off += 4;
        }

        *worst_d2 = w;
        *worst_slot = ws;
        if off < n {
            super::scan_cell_top12_full_scalar(
                qx,
                qy,
                qz,
                &xs[off..n],
                &ys[off..n],
                &zs[off..n],
                start + off,
                worst_d2,
                worst_slot,
                idxs,
                dists,
            );
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scatter_small_dense_f64_avx2(
        points: &[[f32; 3]],
        origin: [f64; 3],
        voxel_size: f64,
        shift_y: u32,
        shift_z: u32,
        dense: &mut [super::Brick64],
    ) {
        let cap_mask = dense.len() - 1;
        let v_vs = _mm256_set1_pd(voxel_size);
        let v_ox = _mm256_set1_pd(origin[0]);
        let v_oy = _mm256_set1_pd(origin[1]);
        let v_oz = _mm256_set1_pd(origin[2]);
        let v_seven = _mm256_set1_epi32(7);
        let v_mask = _mm256_set1_epi32(cap_mask as i32);
        let v_sy = _mm_cvtsi32_si128(shift_y as i32);
        let v_sz = _mm_cvtsi32_si128(shift_z as i32);

        let base = points.as_ptr().cast::<f32>();
        let chunks8 = points.len() / 8;
        let mut slots = [0u32; 8];
        let mut lzs = [0u32; 8];
        let mut bits = [0u32; 8];

        let mut c = 0usize;
        while c < chunks8 {
            let p = unsafe { base.add(c * 24) };
            let (x0, y0, z0) = unsafe { load_deinterleave4_sse(p) };
            let (x1, y1, z1) = unsafe { load_deinterleave4_sse(p.add(12)) };

            let qx0 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(x0), v_ox),
                v_vs,
            ));
            let qx1 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(x1), v_ox),
                v_vs,
            ));
            let qy0 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(y0), v_oy),
                v_vs,
            ));
            let qy1 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(y1), v_oy),
                v_vs,
            ));
            let qz0 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(z0), v_oz),
                v_vs,
            ));
            let qz1 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(z1), v_oz),
                v_vs,
            ));

            let vx = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(qx0), qx1);
            let vy = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(qy0), qy1);
            let vz = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(qz0), qz1);

            let bx = _mm256_srli_epi32::<3>(vx);
            let by = _mm256_srli_epi32::<3>(vy);
            let bz = _mm256_srli_epi32::<3>(vz);
            let v_slot = _mm256_and_si256(
                _mm256_or_si256(
                    _mm256_or_si256(bx, _mm256_sll_epi32(by, v_sy)),
                    _mm256_sll_epi32(bz, v_sz),
                ),
                v_mask,
            );
            let lx = _mm256_and_si256(vx, v_seven);
            let ly = _mm256_and_si256(vy, v_seven);
            let lz = _mm256_and_si256(vz, v_seven);
            let v_bit = _mm256_or_si256(_mm256_slli_epi32::<3>(ly), lx);

            unsafe {
                _mm256_storeu_si256(slots.as_mut_ptr().cast(), v_slot);
                _mm256_storeu_si256(lzs.as_mut_ptr().cast(), lz);
                _mm256_storeu_si256(bits.as_mut_ptr().cast(), v_bit);
            }
            for k in 0..8 {
                let s = (slots[k] as usize) & cap_mask;
                let z = (lzs[k] & 7) as usize;
                dense[s].slices[z] |= 1u64 << (bits[k] & 63);
            }
            c += 1;
        }

        super::scatter_small_dense_f64_scalar(
            &points[chunks8 * 8..],
            origin,
            voxel_size,
            shift_y,
            shift_z,
            dense,
        );
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn scatter_small_dense_f64_sse2(
        points: &[[f32; 3]],
        origin: [f64; 3],
        voxel_size: f64,
        shift_y: u32,
        shift_z: u32,
        dense: &mut [super::Brick64],
    ) {
        let cap_mask = dense.len() - 1;
        let chunks8 = points.len() / 8;
        for c in 0..chunks8 {
            let chunk: &[[f32; 3]; 8] = points[c * 8..c * 8 + 8].try_into().unwrap();
            let (vxs, vys, vzs) =
                unsafe { quantize_chunk8_f64_nonneg_sse2(chunk, origin, voxel_size) };
            for k in 0..8 {
                let vx = vxs[k];
                let vy = vys[k];
                let vz = vzs[k];
                let slot = (((vz >> 3) << shift_z) | ((vy >> 3) << shift_y) | (vx >> 3)) as usize
                    & cap_mask;
                dense[slot].slices[(vz & 7) as usize] |= 1u64 << (((vy & 7) << 3) | (vx & 7));
            }
        }
        super::scatter_small_dense_f64_scalar(
            &points[chunks8 * 8..],
            origin,
            voxel_size,
            shift_y,
            shift_z,
            dense,
        );
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scatter_medium_dense_f64_avx2(
        points: &[[f32; 3]],
        origin: [f64; 3],
        voxel_size: f64,
        nbx: usize,
        stride_z: usize,
        dense: &mut [super::Brick64],
    ) {
        let v_vs = _mm256_set1_pd(voxel_size);
        let v_ox = _mm256_set1_pd(origin[0]);
        let v_oy = _mm256_set1_pd(origin[1]);
        let v_oz = _mm256_set1_pd(origin[2]);
        let v_seven = _mm256_set1_epi32(7);
        let v_nbx = _mm256_set1_epi32(nbx as i32);
        let v_sz = _mm256_set1_epi32(stride_z as i32);

        let base = points.as_ptr().cast::<f32>();
        let chunks8 = points.len() / 8;
        let mut slots = [0u32; 8];
        let mut lzs = [0u32; 8];
        let mut bits = [0u32; 8];

        let mut c = 0usize;
        while c < chunks8 {
            let p = unsafe { base.add(c * 24) };
            let (x0, y0, z0) = unsafe { load_deinterleave4_sse(p) };
            let (x1, y1, z1) = unsafe { load_deinterleave4_sse(p.add(12)) };

            let qx0 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(x0), v_ox),
                v_vs,
            ));
            let qx1 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(x1), v_ox),
                v_vs,
            ));
            let qy0 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(y0), v_oy),
                v_vs,
            ));
            let qy1 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(y1), v_oy),
                v_vs,
            ));
            let qz0 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(z0), v_oz),
                v_vs,
            ));
            let qz1 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(z1), v_oz),
                v_vs,
            ));

            let vx = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(qx0), qx1);
            let vy = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(qy0), qy1);
            let vz = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(qz0), qz1);

            let bx = _mm256_srli_epi32::<3>(vx);
            let by = _mm256_srli_epi32::<3>(vy);
            let bz = _mm256_srli_epi32::<3>(vz);
            let v_slot = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(bz, v_sz), _mm256_mullo_epi32(by, v_nbx)),
                bx,
            );
            let lx = _mm256_and_si256(vx, v_seven);
            let ly = _mm256_and_si256(vy, v_seven);
            let lz = _mm256_and_si256(vz, v_seven);
            let v_bit = _mm256_or_si256(_mm256_slli_epi32::<3>(ly), lx);

            unsafe {
                _mm256_storeu_si256(slots.as_mut_ptr().cast(), v_slot);
                _mm256_storeu_si256(lzs.as_mut_ptr().cast(), lz);
                _mm256_storeu_si256(bits.as_mut_ptr().cast(), v_bit);
            }
            for k in 0..8 {
                let s = slots[k] as usize;
                let z = (lzs[k] & 7) as usize;
                dense[s].slices[z] |= 1u64 << (bits[k] & 63);
            }
            c += 1;
        }

        super::scatter_medium_dense_f64_scalar(
            &points[chunks8 * 8..],
            origin,
            voxel_size,
            nbx,
            stride_z,
            dense,
        );
    }

    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn scatter_medium_dense_f64_sse2(
        points: &[[f32; 3]],
        origin: [f64; 3],
        voxel_size: f64,
        nbx: usize,
        stride_z: usize,
        dense: &mut [super::Brick64],
    ) {
        let chunks8 = points.len() / 8;
        for c in 0..chunks8 {
            let chunk: &[[f32; 3]; 8] = points[c * 8..c * 8 + 8].try_into().unwrap();
            let (vxs, vys, vzs) =
                unsafe { quantize_chunk8_f64_nonneg_sse2(chunk, origin, voxel_size) };
            for k in 0..8 {
                let vx = vxs[k];
                let vy = vys[k];
                let vz = vzs[k];
                let slot = ((vz >> 3) as usize) * stride_z
                    + ((vy >> 3) as usize) * nbx
                    + ((vx >> 3) as usize);
                dense[slot].slices[(vz & 7) as usize] |= 1u64 << (((vy & 7) << 3) | (vx & 7));
            }
        }
        super::scatter_medium_dense_f64_scalar(
            &points[chunks8 * 8..],
            origin,
            voxel_size,
            nbx,
            stride_z,
            dense,
        );
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn quantize_batch_f64_nonneg_avx2(
        points: &[[f32; 3]],
        origin: [f64; 3],
        voxel_size: f64,
        out_x: &mut [u32],
        out_y: &mut [u32],
        out_z: &mut [u32],
    ) {
        let n = points.len();
        let v_vs = _mm256_set1_pd(voxel_size);
        let v_ox = _mm256_set1_pd(origin[0]);
        let v_oy = _mm256_set1_pd(origin[1]);
        let v_oz = _mm256_set1_pd(origin[2]);

        let base = points.as_ptr().cast::<f32>();
        let xp = out_x.as_mut_ptr();
        let yp = out_y.as_mut_ptr();
        let zp = out_z.as_mut_ptr();

        let chunks8 = n / 8;
        let mut c = 0usize;
        while c < chunks8 {
            let p = unsafe { base.add(c * 24) };
            let (x0, y0, z0) = unsafe { load_deinterleave4_sse(p) };
            let (x1, y1, z1) = unsafe { load_deinterleave4_sse(p.add(12)) };

            let qx0 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(x0), v_ox),
                v_vs,
            ));
            let qx1 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(x1), v_ox),
                v_vs,
            ));
            let qy0 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(y0), v_oy),
                v_vs,
            ));
            let qy1 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(y1), v_oy),
                v_vs,
            ));
            let qz0 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(z0), v_oz),
                v_vs,
            ));
            let qz1 = _mm256_cvttpd_epi32(_mm256_div_pd(
                _mm256_sub_pd(_mm256_cvtps_pd(z1), v_oz),
                v_vs,
            ));

            let off = c * 8;
            unsafe {
                _mm_storeu_si128(xp.add(off).cast(), qx0);
                _mm_storeu_si128(xp.add(off + 4).cast(), qx1);
                _mm_storeu_si128(yp.add(off).cast(), qy0);
                _mm_storeu_si128(yp.add(off + 4).cast(), qy1);
                _mm_storeu_si128(zp.add(off).cast(), qz0);
                _mm_storeu_si128(zp.add(off + 4).cast(), qz1);
            }
            c += 1;
        }

        let [ox, oy, oz] = origin;
        for i in chunks8 * 8..n {
            let [px, py, pz] = points[i];
            out_x[i] = ((f64::from(px) - ox) / voxel_size) as i32 as u32;
            out_y[i] = ((f64::from(py) - oy) / voxel_size) as i32 as u32;
            out_z[i] = ((f64::from(pz) - oz) / voxel_size) as i32 as u32;
        }
    }
}

// ============================================================================
// AArch64 NEON
// ============================================================================

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use core::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn minmax_bounds_f32_neon(
        points: &[[f32; 3]],
    ) -> Option<([f32; 3], [f32; 3])> {
        let n = points.len();
        let chunks4 = n / 4;

        let inf = vdupq_n_f32(f32::INFINITY);
        let ninf = vdupq_n_f32(f32::NEG_INFINITY);
        let mut min0 = inf;
        let mut min1 = inf;
        let mut min2 = inf;
        let mut max0 = ninf;
        let mut max1 = ninf;
        let mut max2 = ninf;
        let mut bad = vdupq_n_u32(0);

        let base = points.as_ptr().cast::<f32>();
        for i in 0..chunks4 {
            let p = unsafe { base.add(i * 12) };
            let v0 = unsafe { vld1q_f32(p) };
            let v1 = unsafe { vld1q_f32(p.add(4)) };
            let v2 = unsafe { vld1q_f32(p.add(8)) };

            bad = vorrq_u32(bad, vreinterpretq_u32_f32(vsubq_f32(v0, v0)));
            bad = vorrq_u32(bad, vreinterpretq_u32_f32(vsubq_f32(v1, v1)));
            bad = vorrq_u32(bad, vreinterpretq_u32_f32(vsubq_f32(v2, v2)));

            min0 = vminq_f32(min0, v0);
            min1 = vminq_f32(min1, v1);
            min2 = vminq_f32(min2, v2);
            max0 = vmaxq_f32(max0, v0);
            max1 = vmaxq_f32(max1, v1);
            max2 = vmaxq_f32(max2, v2);
        }

        if vmaxvq_u32(bad) != 0 {
            return None;
        }

        let mut min_pts = [[f32::INFINITY; 3]; 4];
        let mut max_pts = [[f32::NEG_INFINITY; 3]; 4];
        if chunks4 > 0 {
            let min_ptr = min_pts.as_mut_ptr().cast::<f32>();
            let max_ptr = max_pts.as_mut_ptr().cast::<f32>();
            unsafe {
                vst1q_f32(min_ptr, min0);
                vst1q_f32(min_ptr.add(4), min1);
                vst1q_f32(min_ptr.add(8), min2);
                vst1q_f32(max_ptr, max0);
                vst1q_f32(max_ptr.add(4), max1);
                vst1q_f32(max_ptr.add(8), max2);
            }
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        if chunks4 > 0 {
            for k in 0..4 {
                let [lx, ly, lz] = min_pts[k];
                let [hx, hy, hz] = max_pts[k];
                if lx < min_x {
                    min_x = lx;
                }
                if ly < min_y {
                    min_y = ly;
                }
                if lz < min_z {
                    min_z = lz;
                }
                if hx > max_x {
                    max_x = hx;
                }
                if hy > max_y {
                    max_y = hy;
                }
                if hz > max_z {
                    max_z = hz;
                }
            }
        }

        let mut tail_bad = 0u32;
        for &[x, y, z] in &points[chunks4 * 4..] {
            tail_bad |=
                super::non_finite_flag(x) | super::non_finite_flag(y) | super::non_finite_flag(z);
            if x < min_x {
                min_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if z < min_z {
                min_z = z;
            }
            if x > max_x {
                max_x = x;
            }
            if y > max_y {
                max_y = y;
            }
            if z > max_z {
                max_z = z;
            }
        }
        if tail_bad != 0 {
            return None;
        }
        Some(super::canonicalize_bounds(
            [min_x, min_y, min_z],
            [max_x, max_y, max_z],
        ))
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn quantize_chunk8_f32_neon(
        pts: &[[f32; 3]; 8],
        origin: [f32; 3],
        inv_voxel: f32,
    ) -> ([i32; 8], [i32; 8], [i32; 8]) {
        let base = pts.as_ptr().cast::<f32>();
        let d0 = unsafe { vld3q_f32(base) };
        let d1 = unsafe { vld3q_f32(base.add(12)) };

        let inv = vdupq_n_f32(inv_voxel);
        let ox = vdupq_n_f32(origin[0]);
        let oy = vdupq_n_f32(origin[1]);
        let oz = vdupq_n_f32(origin[2]);

        let qx0 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(vsubq_f32(d0.0, ox), inv)));
        let qx1 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(vsubq_f32(d1.0, ox), inv)));
        let qy0 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(vsubq_f32(d0.1, oy), inv)));
        let qy1 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(vsubq_f32(d1.1, oy), inv)));
        let qz0 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(vsubq_f32(d0.2, oz), inv)));
        let qz1 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(vsubq_f32(d1.2, oz), inv)));

        let mut out_x = [0i32; 8];
        let mut out_y = [0i32; 8];
        let mut out_z = [0i32; 8];
        unsafe {
            vst1q_s32(out_x.as_mut_ptr(), qx0);
            vst1q_s32(out_x.as_mut_ptr().add(4), qx1);
            vst1q_s32(out_y.as_mut_ptr(), qy0);
            vst1q_s32(out_y.as_mut_ptr().add(4), qy1);
            vst1q_s32(out_z.as_mut_ptr(), qz0);
            vst1q_s32(out_z.as_mut_ptr().add(4), qz1);
        }
        (out_x, out_y, out_z)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn quantize_chunk8_f64_nonneg_neon(
        pts: &[[f32; 3]; 8],
        origin: [f64; 3],
        voxel_size: f64,
    ) -> ([u32; 8], [u32; 8], [u32; 8]) {
        let base = pts.as_ptr().cast::<f32>();
        let d0 = unsafe { vld3q_f32(base) };
        let d1 = unsafe { vld3q_f32(base.add(12)) };

        let vs = vdupq_n_f64(voxel_size);
        let ox = vdupq_n_f64(origin[0]);
        let oy = vdupq_n_f64(origin[1]);
        let oz = vdupq_n_f64(origin[2]);

        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn cvt4_neon(v: float32x4_t, o: float64x2_t, vs: float64x2_t) -> uint32x4_t {
            let lo_d = vdivq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(v)), o), vs);
            let hi_d = vdivq_f64(vsubq_f64(vcvt_high_f64_f32(v), o), vs);
            let lo_u = vmovn_u64(vreinterpretq_u64_s64(vcvtq_s64_f64(lo_d)));
            let hi_u = vmovn_u64(vreinterpretq_u64_s64(vcvtq_s64_f64(hi_d)));
            vcombine_u32(lo_u, hi_u)
        }

        let mut out_x = [0u32; 8];
        let mut out_y = [0u32; 8];
        let mut out_z = [0u32; 8];
        unsafe {
            vst1q_u32(out_x.as_mut_ptr(), cvt4_neon(d0.0, ox, vs));
            vst1q_u32(out_x.as_mut_ptr().add(4), cvt4_neon(d1.0, ox, vs));
            vst1q_u32(out_y.as_mut_ptr(), cvt4_neon(d0.1, oy, vs));
            vst1q_u32(out_y.as_mut_ptr().add(4), cvt4_neon(d1.1, oy, vs));
            vst1q_u32(out_z.as_mut_ptr(), cvt4_neon(d0.2, oz, vs));
            vst1q_u32(out_z.as_mut_ptr().add(4), cvt4_neon(d1.2, oz, vs));
        }
        (out_x, out_y, out_z)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn min_dist_sq_soa_neon(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
    ) -> (f32, usize) {
        let n = xs.len();
        let vqx = vdupq_n_f32(qx);
        let vqy = vdupq_n_f32(qy);
        let vqz = vdupq_n_f32(qz);

        let mut best_d2 = vdupq_n_f32(f32::INFINITY);
        let mut best_idx = vdupq_n_s32(-1);
        let init = [0i32, 1, 2, 3];
        let mut cur_idx = unsafe { vld1q_s32(init.as_ptr()) };
        let step = vdupq_n_s32(4);

        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let chunks4 = n / 4;

        for c in 0..chunks4 {
            let off = c * 4;
            let dx = vsubq_f32(unsafe { vld1q_f32(xp.add(off)) }, vqx);
            let dy = vsubq_f32(unsafe { vld1q_f32(yp.add(off)) }, vqy);
            let dz = vsubq_f32(unsafe { vld1q_f32(zp.add(off)) }, vqz);
            let d2 = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)),
                vmulq_f32(dz, dz),
            );
            let mask = vcltq_f32(d2, best_d2);
            best_d2 = vbslq_f32(mask, d2, best_d2);
            best_idx = vbslq_s32(mask, cur_idx, best_idx);
            cur_idx = vaddq_s32(cur_idx, step);
        }

        let mut d_buf = [0.0f32; 4];
        let mut i_buf = [0i32; 4];
        unsafe {
            vst1q_f32(d_buf.as_mut_ptr(), best_d2);
            vst1q_s32(i_buf.as_mut_ptr(), best_idx);
        }

        let mut scalar_best_d2 = f32::INFINITY;
        let mut scalar_best_idx = usize::MAX;
        for k in 0..4 {
            let d = d_buf[k];
            let idx_i32 = i_buf[k];
            if idx_i32 >= 0 {
                let idx = idx_i32 as usize;
                if d < scalar_best_d2 || (d == scalar_best_d2 && idx < scalar_best_idx) {
                    scalar_best_d2 = d;
                    scalar_best_idx = idx;
                }
            }
        }
        for tail in chunks4 * 4..n {
            let dx = xs[tail] - qx;
            let dy = ys[tail] - qy;
            let dz = zs[tail] - qz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < scalar_best_d2 {
                scalar_best_d2 = d2;
                scalar_best_idx = tail;
            }
        }
        (scalar_best_d2, scalar_best_idx)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dist_sq_soa_neon(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        out_d2: &mut [f32],
    ) {
        let n = out_d2.len();
        let vqx = vdupq_n_f32(qx);
        let vqy = vdupq_n_f32(qy);
        let vqz = vdupq_n_f32(qz);

        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let op = out_d2.as_mut_ptr();
        let chunks4 = n / 4;

        for c in 0..chunks4 {
            let off = c * 4;
            let dx = vsubq_f32(unsafe { vld1q_f32(xp.add(off)) }, vqx);
            let dy = vsubq_f32(unsafe { vld1q_f32(yp.add(off)) }, vqy);
            let dz = vsubq_f32(unsafe { vld1q_f32(zp.add(off)) }, vqz);
            let d2 = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)),
                vmulq_f32(dz, dz),
            );
            unsafe { vst1q_f32(op.add(off), d2) };
        }
        for tail in chunks4 * 4..n {
            let dx = xs[tail] - qx;
            let dy = ys[tail] - qy;
            let dz = zs[tail] - qz;
            out_d2[tail] = dx * dx + dy * dy + dz * dz;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scatter_small_dense_f64_neon(
        points: &[[f32; 3]],
        origin: [f64; 3],
        voxel_size: f64,
        shift_y: u32,
        shift_z: u32,
        dense: &mut [super::Brick64],
    ) {
        let cap_mask = dense.len() - 1;
        let chunks8 = points.len() / 8;
        for c in 0..chunks8 {
            let chunk: &[[f32; 3]; 8] = points[c * 8..c * 8 + 8].try_into().unwrap();
            let (vxs, vys, vzs) =
                unsafe { quantize_chunk8_f64_nonneg_neon(chunk, origin, voxel_size) };
            for k in 0..8 {
                let vx = vxs[k];
                let vy = vys[k];
                let vz = vzs[k];
                let slot = (((vz >> 3) << shift_z) | ((vy >> 3) << shift_y) | (vx >> 3)) as usize
                    & cap_mask;
                dense[slot].slices[(vz & 7) as usize] |= 1u64 << (((vy & 7) << 3) | (vx & 7));
            }
        }
        super::scatter_small_dense_f64_scalar(
            &points[chunks8 * 8..],
            origin,
            voxel_size,
            shift_y,
            shift_z,
            dense,
        );
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scatter_medium_dense_f64_neon(
        points: &[[f32; 3]],
        origin: [f64; 3],
        voxel_size: f64,
        nbx: usize,
        stride_z: usize,
        dense: &mut [super::Brick64],
    ) {
        let chunks8 = points.len() / 8;
        for c in 0..chunks8 {
            let chunk: &[[f32; 3]; 8] = points[c * 8..c * 8 + 8].try_into().unwrap();
            let (vxs, vys, vzs) =
                unsafe { quantize_chunk8_f64_nonneg_neon(chunk, origin, voxel_size) };
            for k in 0..8 {
                let vx = vxs[k];
                let vy = vys[k];
                let vz = vzs[k];
                let slot = ((vz >> 3) as usize) * stride_z
                    + ((vy >> 3) as usize) * nbx
                    + ((vx >> 3) as usize);
                dense[slot].slices[(vz & 7) as usize] |= 1u64 << (((vy & 7) << 3) | (vx & 7));
            }
        }
        super::scatter_medium_dense_f64_scalar(
            &points[chunks8 * 8..],
            origin,
            voxel_size,
            nbx,
            stride_z,
            dense,
        );
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn scan_range_nearest_pair_neon(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        start: usize,
        best_pos: &mut u32,
        best_d2: &mut f32,
        second_d2: &mut f32,
    ) {
        let n = xs.len().min(ys.len()).min(zs.len());
        let vqx = vdupq_n_f32(qx);
        let vqy = vdupq_n_f32(qy);
        let vqz = vdupq_n_f32(qz);
        let mut bd2 = *best_d2;
        let mut sd2 = *second_d2;
        let mut bp = *best_pos;
        let mut lanes = [0.0f32; 4];
        let s_u32 = start as u32;
        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let mut off = 0usize;
        while off + 4 <= n {
            // SAFETY: `off + 4 <= n <= xs/ys/zs.len()`.
            let dx = vsubq_f32(unsafe { vld1q_f32(xp.add(off)) }, vqx);
            let dy = vsubq_f32(unsafe { vld1q_f32(yp.add(off)) }, vqy);
            let dz = vsubq_f32(unsafe { vld1q_f32(zp.add(off)) }, vqz);
            let d2 = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)),
                vmulq_f32(dz, dz),
            );
            // SAFETY: `lanes` holds 4 `f32`s.
            unsafe { vst1q_f32(lanes.as_mut_ptr(), d2) };
            for (lane, &d) in lanes.iter().enumerate() {
                if d < sd2 {
                    let idx = s_u32 + ((off + lane) as u32);
                    if d < bd2 {
                        if bp != idx {
                            sd2 = bd2;
                            bp = idx;
                        }
                        bd2 = d;
                    } else if idx != bp {
                        sd2 = d;
                    }
                }
            }
            off += 4;
        }
        *best_d2 = bd2;
        *second_d2 = sd2;
        *best_pos = bp;
        if off < n {
            super::scan_range_nearest_pair_scalar(
                qx,
                qy,
                qz,
                &xs[off..n],
                &ys[off..n],
                &zs[off..n],
                start + off,
                best_pos,
                best_d2,
                second_d2,
            );
        }
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn scan_cell_top12_full_neon(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        start: usize,
        worst_d2: &mut f32,
        worst_slot: &mut usize,
        idxs: &mut [u32; 12],
        dists: &mut [f32; 12],
    ) {
        let n = xs.len().min(ys.len()).min(zs.len());
        let vqx = vdupq_n_f32(qx);
        let vqy = vdupq_n_f32(qy);
        let vqz = vdupq_n_f32(qz);
        let mut w = *worst_d2;
        let mut ws = *worst_slot;
        let mut lanes = [0.0f32; 4];
        let s_u32 = start as u32;
        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let mut off = 0usize;
        while off + 4 <= n {
            // SAFETY: `off + 4 <= n <= xs/ys/zs.len()`.
            let dx = vsubq_f32(unsafe { vld1q_f32(xp.add(off)) }, vqx);
            let dy = vsubq_f32(unsafe { vld1q_f32(yp.add(off)) }, vqy);
            let dz = vsubq_f32(unsafe { vld1q_f32(zp.add(off)) }, vqz);
            let d2 = vaddq_f32(
                vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)),
                vmulq_f32(dz, dz),
            );
            // SAFETY: `lanes` holds 4 `f32`s.
            unsafe { vst1q_f32(lanes.as_mut_ptr(), d2) };
            for (lane, &d) in lanes.iter().enumerate() {
                if d < w {
                    dists[ws] = d;
                    idxs[ws] = s_u32 + ((off + lane) as u32);
                    let (nw, nws) = crate::gicp::find_max_slot_12(dists);
                    w = nw;
                    ws = nws;
                }
            }
            off += 4;
        }
        *worst_d2 = w;
        *worst_slot = ws;
        if off < n {
            super::scan_cell_top12_full_scalar(
                qx,
                qy,
                qz,
                &xs[off..n],
                &ys[off..n],
                &zs[off..n],
                start + off,
                worst_d2,
                worst_slot,
                idxs,
                dists,
            );
        }
    }
}

// ============================================================================
// WebAssembly SIMD128
// ============================================================================

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use core::arch::wasm32::*;

    #[inline(always)]
    unsafe fn load_deinterleave4_wasm(ptr: *const f32) -> (v128, v128, v128) {
        let v0 = unsafe { v128_load(ptr.cast()) }; // [x0, y0, z0, x1]
        let v1 = unsafe { v128_load(ptr.add(4).cast()) }; // [y1, z1, x2, y2]
        let v2 = unsafe { v128_load(ptr.add(8).cast()) }; // [z2, x3, y3, z3]

        let s0 = i32x4_shuffle::<2, 3, 5, 6>(v1, v2); // [x2, y2, x3, y3]
        let s1 = i32x4_shuffle::<1, 2, 4, 5>(v0, v1); // [y0, z0, y1, z1]
        let x = i32x4_shuffle::<0, 3, 4, 6>(v0, s0); // [x0, x1, x2, x3]
        let y = i32x4_shuffle::<0, 2, 5, 7>(s1, s0); // [y0, y1, y2, y3]
        let z = i32x4_shuffle::<1, 3, 4, 7>(s1, v2); // [z0, z1, z2, z3]
        (x, y, z)
    }

    pub(super) fn minmax_bounds_f32_wasm(points: &[[f32; 3]]) -> Option<([f32; 3], [f32; 3])> {
        let n = points.len();
        let chunks4 = n / 4;

        let inf = f32x4_splat(f32::INFINITY);
        let ninf = f32x4_splat(f32::NEG_INFINITY);
        let mut min0 = inf;
        let mut min1 = inf;
        let mut min2 = inf;
        let mut max0 = ninf;
        let mut max1 = ninf;
        let mut max2 = ninf;
        let mut bad = i32x4_splat(0);

        let base = points.as_ptr().cast::<f32>();
        for i in 0..chunks4 {
            let p = unsafe { base.add(i * 12) };
            let v0 = unsafe { v128_load(p.cast()) };
            let v1 = unsafe { v128_load(p.add(4).cast()) };
            let v2 = unsafe { v128_load(p.add(8).cast()) };

            bad = v128_or(bad, f32x4_sub(v0, v0));
            bad = v128_or(bad, f32x4_sub(v1, v1));
            bad = v128_or(bad, f32x4_sub(v2, v2));

            min0 = f32x4_pmin(v0, min0);
            min1 = f32x4_pmin(v1, min1);
            min2 = f32x4_pmin(v2, min2);
            max0 = f32x4_pmax(v0, max0);
            max1 = f32x4_pmax(v1, max1);
            max2 = f32x4_pmax(v2, max2);
        }

        if v128_any_true(bad) {
            return None;
        }

        let mut min_pts = [[f32::INFINITY; 3]; 4];
        let mut max_pts = [[f32::NEG_INFINITY; 3]; 4];
        if chunks4 > 0 {
            let min_ptr = min_pts.as_mut_ptr().cast::<f32>();
            let max_ptr = max_pts.as_mut_ptr().cast::<f32>();
            unsafe {
                v128_store(min_ptr.cast(), min0);
                v128_store(min_ptr.add(4).cast(), min1);
                v128_store(min_ptr.add(8).cast(), min2);
                v128_store(max_ptr.cast(), max0);
                v128_store(max_ptr.add(4).cast(), max1);
                v128_store(max_ptr.add(8).cast(), max2);
            }
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        if chunks4 > 0 {
            for k in 0..4 {
                let [lx, ly, lz] = min_pts[k];
                let [hx, hy, hz] = max_pts[k];
                if lx < min_x {
                    min_x = lx;
                }
                if ly < min_y {
                    min_y = ly;
                }
                if lz < min_z {
                    min_z = lz;
                }
                if hx > max_x {
                    max_x = hx;
                }
                if hy > max_y {
                    max_y = hy;
                }
                if hz > max_z {
                    max_z = hz;
                }
            }
        }

        let mut tail_bad = 0u32;
        for &[x, y, z] in &points[chunks4 * 4..] {
            tail_bad |=
                super::non_finite_flag(x) | super::non_finite_flag(y) | super::non_finite_flag(z);
            if x < min_x {
                min_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if z < min_z {
                min_z = z;
            }
            if x > max_x {
                max_x = x;
            }
            if y > max_y {
                max_y = y;
            }
            if z > max_z {
                max_z = z;
            }
        }
        if tail_bad != 0 {
            return None;
        }
        Some(super::canonicalize_bounds(
            [min_x, min_y, min_z],
            [max_x, max_y, max_z],
        ))
    }

    pub(super) fn quantize_chunk8_f32_wasm(
        pts: &[[f32; 3]; 8],
        origin: [f32; 3],
        inv_voxel: f32,
    ) -> ([i32; 8], [i32; 8], [i32; 8]) {
        let base = pts.as_ptr().cast::<f32>();
        let (x0, y0, z0) = unsafe { load_deinterleave4_wasm(base) };
        let (x1, y1, z1) = unsafe { load_deinterleave4_wasm(base.add(12)) };

        let inv = f32x4_splat(inv_voxel);
        let ox = f32x4_splat(origin[0]);
        let oy = f32x4_splat(origin[1]);
        let oz = f32x4_splat(origin[2]);

        let qx0 = i32x4_trunc_sat_f32x4(f32x4_floor(f32x4_mul(f32x4_sub(x0, ox), inv)));
        let qx1 = i32x4_trunc_sat_f32x4(f32x4_floor(f32x4_mul(f32x4_sub(x1, ox), inv)));
        let qy0 = i32x4_trunc_sat_f32x4(f32x4_floor(f32x4_mul(f32x4_sub(y0, oy), inv)));
        let qy1 = i32x4_trunc_sat_f32x4(f32x4_floor(f32x4_mul(f32x4_sub(y1, oy), inv)));
        let qz0 = i32x4_trunc_sat_f32x4(f32x4_floor(f32x4_mul(f32x4_sub(z0, oz), inv)));
        let qz1 = i32x4_trunc_sat_f32x4(f32x4_floor(f32x4_mul(f32x4_sub(z1, oz), inv)));

        let mut out_x = [0i32; 8];
        let mut out_y = [0i32; 8];
        let mut out_z = [0i32; 8];
        unsafe {
            v128_store(out_x.as_mut_ptr().cast(), qx0);
            v128_store(out_x.as_mut_ptr().add(4).cast(), qx1);
            v128_store(out_y.as_mut_ptr().cast(), qy0);
            v128_store(out_y.as_mut_ptr().add(4).cast(), qy1);
            v128_store(out_z.as_mut_ptr().cast(), qz0);
            v128_store(out_z.as_mut_ptr().add(4).cast(), qz1);
        }
        (out_x, out_y, out_z)
    }

    pub(super) fn quantize_chunk8_f64_nonneg_wasm(
        pts: &[[f32; 3]; 8],
        origin: [f64; 3],
        voxel_size: f64,
    ) -> ([u32; 8], [u32; 8], [u32; 8]) {
        let base = pts.as_ptr().cast::<f32>();
        let (x0, y0, z0) = unsafe { load_deinterleave4_wasm(base) };
        let (x1, y1, z1) = unsafe { load_deinterleave4_wasm(base.add(12)) };

        let vs = f64x2_splat(voxel_size);
        let ox = f64x2_splat(origin[0]);
        let oy = f64x2_splat(origin[1]);
        let oz = f64x2_splat(origin[2]);

        #[inline(always)]
        fn cvt4_wasm(v: v128, o: v128, vs: v128) -> v128 {
            let lo =
                i32x4_trunc_sat_f64x2_zero(f64x2_div(f64x2_sub(f64x2_promote_low_f32x4(v), o), vs));
            let hi_f = i32x4_shuffle::<2, 3, 2, 3>(v, v);
            let hi = i32x4_trunc_sat_f64x2_zero(f64x2_div(
                f64x2_sub(f64x2_promote_low_f32x4(hi_f), o),
                vs,
            ));
            i32x4_shuffle::<0, 1, 4, 5>(lo, hi)
        }

        let mut out_x = [0u32; 8];
        let mut out_y = [0u32; 8];
        let mut out_z = [0u32; 8];
        unsafe {
            v128_store(out_x.as_mut_ptr().cast(), cvt4_wasm(x0, ox, vs));
            v128_store(out_x.as_mut_ptr().add(4).cast(), cvt4_wasm(x1, ox, vs));
            v128_store(out_y.as_mut_ptr().cast(), cvt4_wasm(y0, oy, vs));
            v128_store(out_y.as_mut_ptr().add(4).cast(), cvt4_wasm(y1, oy, vs));
            v128_store(out_z.as_mut_ptr().cast(), cvt4_wasm(z0, oz, vs));
            v128_store(out_z.as_mut_ptr().add(4).cast(), cvt4_wasm(z1, oz, vs));
        }
        (out_x, out_y, out_z)
    }

    pub(super) fn min_dist_sq_soa_wasm(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
    ) -> (f32, usize) {
        let n = xs.len();
        let vqx = f32x4_splat(qx);
        let vqy = f32x4_splat(qy);
        let vqz = f32x4_splat(qz);

        let mut best_d2 = f32x4_splat(f32::INFINITY);
        let mut best_idx = i32x4_splat(-1);
        let mut cur_idx = i32x4(0, 1, 2, 3);
        let step = i32x4_splat(4);

        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let chunks4 = n / 4;

        for c in 0..chunks4 {
            let off = c * 4;
            let dx = f32x4_sub(unsafe { v128_load(xp.add(off).cast()) }, vqx);
            let dy = f32x4_sub(unsafe { v128_load(yp.add(off).cast()) }, vqy);
            let dz = f32x4_sub(unsafe { v128_load(zp.add(off).cast()) }, vqz);
            let d2 = f32x4_add(
                f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy)),
                f32x4_mul(dz, dz),
            );
            let mask = f32x4_lt(d2, best_d2);
            best_d2 = v128_bitselect(d2, best_d2, mask);
            best_idx = v128_bitselect(cur_idx, best_idx, mask);
            cur_idx = i32x4_add(cur_idx, step);
        }

        let mut d_buf = [0.0f32; 4];
        let mut i_buf = [0i32; 4];
        unsafe {
            v128_store(d_buf.as_mut_ptr().cast(), best_d2);
            v128_store(i_buf.as_mut_ptr().cast(), best_idx);
        }

        let mut scalar_best_d2 = f32::INFINITY;
        let mut scalar_best_idx = usize::MAX;
        for k in 0..4 {
            let d = d_buf[k];
            let idx_i32 = i_buf[k];
            if idx_i32 >= 0 {
                let idx = idx_i32 as usize;
                if d < scalar_best_d2 || (d == scalar_best_d2 && idx < scalar_best_idx) {
                    scalar_best_d2 = d;
                    scalar_best_idx = idx;
                }
            }
        }
        for tail in chunks4 * 4..n {
            let dx = xs[tail] - qx;
            let dy = ys[tail] - qy;
            let dz = zs[tail] - qz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < scalar_best_d2 {
                scalar_best_d2 = d2;
                scalar_best_idx = tail;
            }
        }
        (scalar_best_d2, scalar_best_idx)
    }

    pub(super) fn dist_sq_soa_wasm(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        out_d2: &mut [f32],
    ) {
        let n = out_d2.len();
        let vqx = f32x4_splat(qx);
        let vqy = f32x4_splat(qy);
        let vqz = f32x4_splat(qz);

        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let op = out_d2.as_mut_ptr();
        let chunks4 = n / 4;

        for c in 0..chunks4 {
            let off = c * 4;
            let dx = f32x4_sub(unsafe { v128_load(xp.add(off).cast()) }, vqx);
            let dy = f32x4_sub(unsafe { v128_load(yp.add(off).cast()) }, vqy);
            let dz = f32x4_sub(unsafe { v128_load(zp.add(off).cast()) }, vqz);
            let d2 = f32x4_add(
                f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy)),
                f32x4_mul(dz, dz),
            );
            unsafe { v128_store(op.add(off).cast(), d2) };
        }
        for tail in chunks4 * 4..n {
            let dx = xs[tail] - qx;
            let dy = ys[tail] - qy;
            let dz = zs[tail] - qz;
            out_d2[tail] = dx * dx + dy * dy + dz * dz;
        }
    }

    pub(super) fn scatter_small_dense_f64_wasm(
        points: &[[f32; 3]],
        origin: [f64; 3],
        voxel_size: f64,
        shift_y: u32,
        shift_z: u32,
        dense: &mut [super::Brick64],
    ) {
        let cap_mask = dense.len() - 1;
        let chunks8 = points.len() / 8;
        for c in 0..chunks8 {
            let chunk: &[[f32; 3]; 8] = points[c * 8..c * 8 + 8].try_into().unwrap();
            let (vxs, vys, vzs) = quantize_chunk8_f64_nonneg_wasm(chunk, origin, voxel_size);
            for k in 0..8 {
                let vx = vxs[k];
                let vy = vys[k];
                let vz = vzs[k];
                let slot = (((vz >> 3) << shift_z) | ((vy >> 3) << shift_y) | (vx >> 3)) as usize
                    & cap_mask;
                dense[slot].slices[(vz & 7) as usize] |= 1u64 << (((vy & 7) << 3) | (vx & 7));
            }
        }
        super::scatter_small_dense_f64_scalar(
            &points[chunks8 * 8..],
            origin,
            voxel_size,
            shift_y,
            shift_z,
            dense,
        );
    }

    pub(super) fn scatter_medium_dense_f64_wasm(
        points: &[[f32; 3]],
        origin: [f64; 3],
        voxel_size: f64,
        nbx: usize,
        stride_z: usize,
        dense: &mut [super::Brick64],
    ) {
        let chunks8 = points.len() / 8;
        for c in 0..chunks8 {
            let chunk: &[[f32; 3]; 8] = points[c * 8..c * 8 + 8].try_into().unwrap();
            let (vxs, vys, vzs) = quantize_chunk8_f64_nonneg_wasm(chunk, origin, voxel_size);
            for k in 0..8 {
                let vx = vxs[k];
                let vy = vys[k];
                let vz = vzs[k];
                let slot = ((vz >> 3) as usize) * stride_z
                    + ((vy >> 3) as usize) * nbx
                    + ((vx >> 3) as usize);
                dense[slot].slices[(vz & 7) as usize] |= 1u64 << (((vy & 7) << 3) | (vx & 7));
            }
        }
        super::scatter_medium_dense_f64_scalar(
            &points[chunks8 * 8..],
            origin,
            voxel_size,
            nbx,
            stride_z,
            dense,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_range_nearest_pair_wasm(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        start: usize,
        best_pos: &mut u32,
        best_d2: &mut f32,
        second_d2: &mut f32,
    ) {
        let n = xs.len().min(ys.len()).min(zs.len());
        let vqx = f32x4_splat(qx);
        let vqy = f32x4_splat(qy);
        let vqz = f32x4_splat(qz);
        let mut bd2 = *best_d2;
        let mut sd2 = *second_d2;
        let mut bp = *best_pos;
        let mut lanes = [0.0f32; 4];
        let s_u32 = start as u32;
        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let mut off = 0usize;
        while off + 4 <= n {
            // SAFETY: `off + 4 <= n <= xs/ys/zs.len()`.
            let dx = f32x4_sub(unsafe { v128_load(xp.add(off).cast()) }, vqx);
            let dy = f32x4_sub(unsafe { v128_load(yp.add(off).cast()) }, vqy);
            let dz = f32x4_sub(unsafe { v128_load(zp.add(off).cast()) }, vqz);
            let d2 = f32x4_add(
                f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy)),
                f32x4_mul(dz, dz),
            );
            // SAFETY: `lanes` holds 4 `f32`s.
            unsafe { v128_store(lanes.as_mut_ptr().cast(), d2) };
            for (lane, &d) in lanes.iter().enumerate() {
                if d < sd2 {
                    let idx = s_u32 + ((off + lane) as u32);
                    if d < bd2 {
                        if bp != idx {
                            sd2 = bd2;
                            bp = idx;
                        }
                        bd2 = d;
                    } else if idx != bp {
                        sd2 = d;
                    }
                }
            }
            off += 4;
        }
        *best_d2 = bd2;
        *second_d2 = sd2;
        *best_pos = bp;
        if off < n {
            super::scan_range_nearest_pair_scalar(
                qx,
                qy,
                qz,
                &xs[off..n],
                &ys[off..n],
                &zs[off..n],
                start + off,
                best_pos,
                best_d2,
                second_d2,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_cell_top12_full_wasm(
        qx: f32,
        qy: f32,
        qz: f32,
        xs: &[f32],
        ys: &[f32],
        zs: &[f32],
        start: usize,
        worst_d2: &mut f32,
        worst_slot: &mut usize,
        idxs: &mut [u32; 12],
        dists: &mut [f32; 12],
    ) {
        let n = xs.len().min(ys.len()).min(zs.len());
        let vqx = f32x4_splat(qx);
        let vqy = f32x4_splat(qy);
        let vqz = f32x4_splat(qz);
        let mut w = *worst_d2;
        let mut ws = *worst_slot;
        let mut lanes = [0.0f32; 4];
        let s_u32 = start as u32;
        let xp = xs.as_ptr();
        let yp = ys.as_ptr();
        let zp = zs.as_ptr();
        let mut off = 0usize;
        while off + 4 <= n {
            // SAFETY: `off + 4 <= n <= xs/ys/zs.len()`.
            let dx = f32x4_sub(unsafe { v128_load(xp.add(off).cast()) }, vqx);
            let dy = f32x4_sub(unsafe { v128_load(yp.add(off).cast()) }, vqy);
            let dz = f32x4_sub(unsafe { v128_load(zp.add(off).cast()) }, vqz);
            let d2 = f32x4_add(
                f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy)),
                f32x4_mul(dz, dz),
            );
            // SAFETY: `lanes` holds 4 `f32`s.
            unsafe { v128_store(lanes.as_mut_ptr().cast(), d2) };
            for (lane, &d) in lanes.iter().enumerate() {
                if d < w {
                    dists[ws] = d;
                    idxs[ws] = s_u32 + ((off + lane) as u32);
                    let (nw, nws) = crate::gicp::find_max_slot_12(dists);
                    w = nw;
                    ws = nws;
                }
            }
            off += 4;
        }
        *worst_d2 = w;
        *worst_slot = ws;
        if off < n {
            super::scan_cell_top12_full_scalar(
                qx,
                qy,
                qz,
                &xs[off..n],
                &ys[off..n],
                &zs[off..n],
                start + off,
                worst_d2,
                worst_slot,
                idxs,
                dists,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn gen_points(seed: u64, count: usize) -> Vec<[f32; 3]> {
        let mut s = seed;
        let mut next_f32 = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) - 0.5) * 20.0
        };
        (0..count)
            .map(|_| [next_f32(), next_f32(), next_f32()])
            .collect()
    }

    #[test]
    fn minmax_bounds_bit_exact_parity_all_lengths_and_non_finite() {
        assert_eq!(minmax_bounds_f32(&[]), None);
        assert_eq!(minmax_bounds_f32_scalar(&[]), None);

        for n in [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 127, 257] {
            let pts = gen_points(0x1000 + n as u64, n);
            let got = minmax_bounds_f32(&pts).expect("finite bounds");
            let expected = minmax_bounds_f32_scalar(&pts).expect("scalar bounds");
            assert_eq!(
                got.0.map(f32::to_bits),
                expected.0.map(f32::to_bits),
                "min mismatch at n={n}"
            );
            assert_eq!(
                got.1.map(f32::to_bits),
                expected.1.map(f32::to_bits),
                "max mismatch at n={n}"
            );

            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            {
                let sse = unsafe { x86::minmax_bounds_f32_sse2(&pts) }.expect("sse2 bounds");
                assert_eq!(sse.0.map(f32::to_bits), expected.0.map(f32::to_bits));
                assert_eq!(sse.1.map(f32::to_bits), expected.1.map(f32::to_bits));
            }
        }

        // Non-finite injection at every position (vector body and tail).
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for pos in [0, 3, 7, 8, 11, 15, 18] {
                for axis in 0..3 {
                    let mut pts = gen_points(0xABCD, 19);
                    pts[pos][axis] = bad;
                    assert_eq!(minmax_bounds_f32(&pts), None);
                    assert_eq!(minmax_bounds_f32_scalar(&pts), None);
                }
            }
        }
    }

    #[test]
    fn minmax_bounds_canonicalizes_signed_zero_across_backends() {
        let pos_zero_bits = 0.0_f32.to_bits();
        for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17] {
            for neg_first in [true, false] {
                let mut pts = vec![[1.0_f32, -1.0_f32, 0.5_f32]; n];
                // Place mixed -0.0 and +0.0 as both minimum (X, Z) and maximum (Y).
                pts[0] = if neg_first {
                    [-0.0_f32, -0.0_f32, -0.0_f32]
                } else {
                    [0.0_f32, 0.0_f32, 0.0_f32]
                };
                if n > 1 {
                    pts[n - 1] = if neg_first {
                        [0.0_f32, 0.0_f32, 0.0_f32]
                    } else {
                        [-0.0_f32, -0.0_f32, -0.0_f32]
                    };
                }
                if n > 8 {
                    pts[8] = [-0.0_f32, -0.0_f32, -0.0_f32];
                }

                let got = minmax_bounds_f32(&pts).expect("finite bounds");
                let expected = minmax_bounds_f32_scalar(&pts).expect("scalar bounds");
                assert_eq!(got.0.map(f32::to_bits), expected.0.map(f32::to_bits));
                assert_eq!(got.1.map(f32::to_bits), expected.1.map(f32::to_bits));
                assert_eq!(got.0[0].to_bits(), pos_zero_bits);
                assert_eq!(got.0[2].to_bits(), pos_zero_bits);
                assert_eq!(got.1[1].to_bits(), pos_zero_bits);

                #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
                {
                    let sse = unsafe { x86::minmax_bounds_f32_sse2(&pts) }.expect("sse2 bounds");
                    assert_eq!(sse.0.map(f32::to_bits), expected.0.map(f32::to_bits));
                    assert_eq!(sse.1.map(f32::to_bits), expected.1.map(f32::to_bits));
                }
            }
        }
    }

    #[test]
    fn quantize_chunk8_f32_and_f64_bit_exact_parity() {
        let origin_f32 = [-3.25_f32, 1.5_f32, -0.75_f32];
        let inv_f32 = 20.0_f32;
        let pts_signed: [[f32; 3]; 8] = [
            [-3.25, 1.5, -0.75],
            [-3.30, 1.44, -0.80],
            [-3.251, 1.4999, -0.7501],
            [0.0, 0.0, 0.0],
            [1.15, 2.35, -5.55],
            [-10.0, 10.0, -0.05],
            [3.27159, -2.51828, 1.61421],
            [-0.0001, 1.55, -0.70],
        ];
        let got32 = quantize_chunk8_f32(&pts_signed, origin_f32, inv_f32);
        let ref32 = quantize_chunk8_f32_scalar(&pts_signed, origin_f32, inv_f32);
        assert_eq!(got32, ref32);

        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            assert_eq!(
                unsafe { x86::quantize_chunk8_f32_sse2(&pts_signed, origin_f32, inv_f32) },
                ref32
            );
            if has_sse41() {
                assert_eq!(
                    unsafe { x86::quantize_chunk8_f32_sse41(&pts_signed, origin_f32, inv_f32) },
                    ref32
                );
            }
        }

        // Non-negative f64 quantization parity including boundary-aligned 0.05 m multiples.
        let origin_f64 = [0.0_f64, -1.25_f64, 0.5_f64];
        let vs_f64 = f64::from(0.05_f32);
        let pts_pos: [[f32; 3]; 8] = [
            [0.0, -1.25, 0.5],
            [0.05, -1.20, 0.55],
            [0.15, -1.10, 0.65],
            [0.30, -0.95, 0.80],
            [0.45, -0.80, 0.95],
            [0.60, -0.65, 1.10],
            [1.35, 0.10, 1.85],
            [2.9999, 1.7499, 3.4999],
        ];
        let got64 = quantize_chunk8_f64_nonneg(&pts_pos, origin_f64, vs_f64);
        let ref64 = quantize_chunk8_f64_nonneg_scalar(&pts_pos, origin_f64, vs_f64);
        assert_eq!(got64, ref64);

        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            assert_eq!(
                unsafe { x86::quantize_chunk8_f64_nonneg_sse2(&pts_pos, origin_f64, vs_f64) },
                ref64
            );
        }
    }

    #[test]
    fn min_dist_sq_and_dist_sq_soa_bit_exact_parity_with_ties() {
        assert_eq!(
            min_dist_sq_soa(0.0, 0.0, 0.0, &[], &[], &[]),
            (f32::INFINITY, usize::MAX)
        );

        for n in [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 23, 32, 65] {
            let pts = gen_points(0x2000 + n as u64, n);
            let xs: Vec<f32> = pts.iter().map(|p| p[0]).collect();
            let ys: Vec<f32> = pts.iter().map(|p| p[1]).collect();
            let zs: Vec<f32> = pts.iter().map(|p| p[2]).collect();
            let (qx, qy, qz) = (1.25_f32, -2.5_f32, 0.75_f32);

            let got_min = min_dist_sq_soa(qx, qy, qz, &xs, &ys, &zs);
            let ref_min = min_dist_sq_soa_scalar(qx, qy, qz, &xs, &ys, &zs);
            assert_eq!(
                got_min.0.to_bits(),
                ref_min.0.to_bits(),
                "min d2 mismatch n={n}"
            );
            assert_eq!(got_min.1, ref_min.1, "min idx mismatch n={n}");

            let mut got_d2 = vec![0.0_f32; n];
            let mut ref_d2 = vec![0.0_f32; n];
            dist_sq_soa(qx, qy, qz, &xs, &ys, &zs, &mut got_d2);
            dist_sq_soa_scalar(qx, qy, qz, &xs, &ys, &zs, &mut ref_d2);
            for i in 0..n {
                assert_eq!(
                    got_d2[i].to_bits(),
                    ref_d2[i].to_bits(),
                    "d2 mismatch n={n} i={i}"
                );
            }

            // Self-exclusion helper check.
            let skip = n / 2;
            let got_ex = min_dist_sq_soa_excluding(qx, qy, qz, &xs, &ys, &zs, skip);
            let mut best_d = f32::INFINITY;
            let mut best_i = usize::MAX;
            for (i, &d) in ref_d2.iter().enumerate() {
                if i == skip {
                    continue;
                }
                if d < best_d {
                    best_d = d;
                    best_i = i;
                }
            }
            assert_eq!(got_ex.0.to_bits(), best_d.to_bits());
            assert_eq!(got_ex.1, best_i);

            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            {
                let sse_min = unsafe { x86::min_dist_sq_soa_sse2(qx, qy, qz, &xs, &ys, &zs) };
                assert_eq!(sse_min.0.to_bits(), ref_min.0.to_bits());
                assert_eq!(sse_min.1, ref_min.1);
                let mut sse_d2 = vec![0.0_f32; n];
                unsafe { x86::dist_sq_soa_sse2(qx, qy, qz, &xs, &ys, &zs, &mut sse_d2) };
                for i in 0..n {
                    assert_eq!(sse_d2[i].to_bits(), ref_d2[i].to_bits());
                }
            }
        }

        // Exact cross-lane tie-breaking: smallest global index must win.
        let xs = [5.0, 1.0, 5.0, 1.0, 5.0, 5.0, 5.0, 5.0, 1.0, 1.0, 5.0, 1.0];
        let ys = [0.0; 12];
        let zs = [0.0; 12];
        assert_eq!(min_dist_sq_soa(0.0, 0.0, 0.0, &xs, &ys, &zs), (1.0, 1));
        assert_eq!(
            min_dist_sq_soa_scalar(0.0, 0.0, 0.0, &xs, &ys, &zs),
            (1.0, 1)
        );
    }

    #[test]
    fn scatter_dense_f64_bit_exact_parity() {
        let mut pts = gen_points(0x3000, 1_003);
        let (min_p, _) = minmax_bounds_f32_scalar(&pts).unwrap();
        // Shift into [0, 3.0) m so fits in 8x8x8 bricks at 0.05 m.
        for p in &mut pts {
            p[0] = (p[0] - min_p[0]) * 0.14;
            p[1] = (p[1] - min_p[1]) * 0.14;
            p[2] = (p[2] - min_p[2]) * 0.14;
        }
        let origin = [0.0_f64, 0.0_f64, 0.0_f64];
        let vs = f64::from(0.05_f32);

        let mut simd_small = vec![Brick64::EMPTY; 512];
        let mut scalar_small = vec![Brick64::EMPTY; 512];
        scatter_small_dense_f64(&pts, origin, vs, 3, 6, &mut simd_small);
        scatter_small_dense_f64_scalar(&pts, origin, vs, 3, 6, &mut scalar_small);
        assert_eq!(simd_small, scalar_small);

        let mut simd_med = vec![Brick64::EMPTY; 512];
        let mut scalar_med = vec![Brick64::EMPTY; 512];
        scatter_medium_dense_f64(&pts, origin, vs, 8, 64, &mut simd_med);
        scatter_medium_dense_f64_scalar(&pts, origin, vs, 8, 64, &mut scalar_med);
        assert_eq!(simd_med, scalar_med);
    }

    #[test]
    fn scan_range_nearest_and_top12_bit_exact_parity() {
        for n in [1, 3, 4, 5, 7, 8, 9, 11, 12, 15, 16, 17, 23, 31, 32, 37] {
            let pts = gen_points(0x4000 + n as u64, n);
            let xs: Vec<f32> = pts.iter().map(|p| p[0]).collect();
            let ys: Vec<f32> = pts.iter().map(|p| p[1]).collect();
            let zs: Vec<f32> = pts.iter().map(|p| p[2]).collect();
            let (qx, qy, qz) = (0.35_f32, -1.1_f32, 2.25_f32);
            let start = 100usize;

            for (init_bp, init_bd2, init_sd2) in [
                (u32::MAX, f32::INFINITY, f32::INFINITY),
                ((start + n / 2) as u32, 1e-6_f32, 50.0_f32),
            ] {
                let (mut bp_s, mut bd_s, mut sd_s) = (init_bp, init_bd2, init_sd2);
                let (mut bp_r, mut bd_r, mut sd_r) = (init_bp, init_bd2, init_sd2);
                scan_range_nearest_pair(
                    qx, qy, qz, &xs, &ys, &zs, start, &mut bp_s, &mut bd_s, &mut sd_s,
                );
                scan_range_nearest_pair_scalar(
                    qx, qy, qz, &xs, &ys, &zs, start, &mut bp_r, &mut bd_r, &mut sd_r,
                );
                assert_eq!(bp_s, bp_r, "nearest bp mismatch n={n}");
                assert_eq!(bd_s.to_bits(), bd_r.to_bits(), "nearest bd2 mismatch n={n}");
                assert_eq!(sd_s.to_bits(), sd_r.to_bits(), "nearest sd2 mismatch n={n}");

                #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
                {
                    let (mut bp_e, mut bd_e, mut sd_e) = (init_bp, init_bd2, init_sd2);
                    unsafe {
                        x86::scan_range_nearest_pair_sse2(
                            qx, qy, qz, &xs, &ys, &zs, start, &mut bp_e, &mut bd_e, &mut sd_e,
                        );
                    }
                    assert_eq!(bp_e, bp_r);
                    assert_eq!(bd_e.to_bits(), bd_r.to_bits());
                    assert_eq!(sd_e.to_bits(), sd_r.to_bits());
                }
            }

            // Seed 12-slot top-12 state with varied distances and test mask-pruned scan parity.
            let seed_dists: [f32; 12] = [
                18.0, 2.5, 42.0, 9.0, 14.0, 31.0, 6.0, 25.0, 11.5, 3.2, 29.0, 7.8,
            ];
            let seed_idxs: [u32; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
            let (init_w, init_ws) = crate::gicp::find_max_slot_12(&seed_dists);

            let (mut d_s, mut i_s, mut w_s, mut ws_s) = (seed_dists, seed_idxs, init_w, init_ws);
            let (mut d_r, mut i_r, mut w_r, mut ws_r) = (seed_dists, seed_idxs, init_w, init_ws);
            scan_cell_top12_full(
                qx, qy, qz, &xs, &ys, &zs, start, &mut w_s, &mut ws_s, &mut i_s, &mut d_s,
            );
            scan_cell_top12_full_scalar(
                qx, qy, qz, &xs, &ys, &zs, start, &mut w_r, &mut ws_r, &mut i_r, &mut d_r,
            );
            assert_eq!(ws_s, ws_r, "top12 ws mismatch n={n}");
            assert_eq!(w_s.to_bits(), w_r.to_bits(), "top12 w mismatch n={n}");
            assert_eq!(i_s, i_r, "top12 idxs mismatch n={n}");
            for k in 0..12 {
                assert_eq!(d_s[k].to_bits(), d_r[k].to_bits(), "top12 d[{k}] n={n}");
            }

            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            {
                let (mut d_e, mut i_e, mut w_e, mut ws_e) =
                    (seed_dists, seed_idxs, init_w, init_ws);
                unsafe {
                    x86::scan_cell_top12_full_sse2(
                        qx, qy, qz, &xs, &ys, &zs, start, &mut w_e, &mut ws_e, &mut i_e, &mut d_e,
                    );
                }
                assert_eq!(ws_e, ws_r);
                assert_eq!(w_e.to_bits(), w_r.to_bits());
                assert_eq!(i_e, i_r);
                for k in 0..12 {
                    assert_eq!(d_e[k].to_bits(), d_r[k].to_bits());
                }
            }
        }
    }
}
