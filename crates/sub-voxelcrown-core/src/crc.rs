//! CRC32C (Castagnoli, reflected polynomial `0x82F63B78`).
//!
//! Portable slice-by-8 is the baseline. When `simd` is enabled:
//! - `x86_64`: SSE4.2 `crc32` (`crc32c_sse42`)
//! - `aarch64`: CRC32C instructions (`crc` target feature)
//!
//! Soft-float `x86_64-unknown-none` stays on the safe slice-by-8 path.

/// Byte-wise CRC32C table (slice 0). Generated from the Castagnoli polynomial.
static CRC32C_TABLE0: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Slice-by-8 CRC32C tables. `TABLES[0]` matches [`CRC32C_TABLE0`].
static CRC32C_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        tables[0][i] = CRC32C_TABLE0[i];
        i += 1;
    }
    let mut slice = 1usize;
    while slice < 8 {
        let mut b = 0usize;
        while b < 256 {
            let prev = tables[slice - 1][b];
            tables[slice][b] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            b += 1;
        }
        slice += 1;
    }
    tables
};

/// Byte-wise CRC32C reference used by tests and short tails.
#[cfg(test)]
#[inline]
pub(crate) fn crc32c_table_byte(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE0[idx];
    }
    !crc
}

/// Portable slice-by-8 CRC32C. Bit-identical to [`crc32c_table_byte`].
#[inline]
pub(crate) fn crc32c_slice8(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0usize;
    let n = data.len();
    while i + 8 <= n {
        let one = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) ^ crc;
        let two = u32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]);
        crc = CRC32C_TABLES[7][(one & 0xFF) as usize]
            ^ CRC32C_TABLES[6][((one >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[5][((one >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[4][(one >> 24) as usize]
            ^ CRC32C_TABLES[3][(two & 0xFF) as usize]
            ^ CRC32C_TABLES[2][((two >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[1][((two >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[0][(two >> 24) as usize];
        i += 8;
    }
    while i < n {
        let idx = ((crc ^ u32::from(data[i])) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE0[idx];
        i += 1;
    }
    !crc
}

/// Compute CRC32C (Castagnoli) over `data`.
#[inline(never)]
pub fn crc32c(data: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if let Some(crc) = x86_crc32c(data) {
            return crc;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if let Some(crc) = aarch64_crc32c(data) {
            return crc;
        }
    }
    crc32c_slice8(data)
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn has_sse42() -> bool {
    #[cfg(target_feature = "sse4.2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "sse4.2"), feature = "std"))]
    {
        std::is_x86_feature_detected!("sse4.2")
    }
    #[cfg(all(not(target_feature = "sse4.2"), not(feature = "std")))]
    {
        false
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn x86_crc32c(data: &[u8]) -> Option<u32> {
    // Soft-float `x86_64-unknown-none` has no SSE4.2.
    if !has_sse42() {
        return None;
    }
    // SAFETY: `has_sse42()` verified SSE4.2 CRC32C support.
    Some(unsafe { x86::crc32c_sse42(data) })
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
fn has_crc() -> bool {
    #[cfg(target_feature = "crc")]
    {
        true
    }
    #[cfg(all(not(target_feature = "crc"), feature = "std"))]
    {
        std::arch::is_aarch64_feature_detected!("crc")
    }
    #[cfg(all(not(target_feature = "crc"), not(feature = "std")))]
    {
        false
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[inline]
fn aarch64_crc32c(data: &[u8]) -> Option<u32> {
    if !has_crc() {
        return None;
    }
    // SAFETY: `has_crc()` verified CRC32C instruction support.
    Some(unsafe { aarch64::crc32c_hw(data) })
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use core::arch::x86_64::*;

    #[target_feature(enable = "sse4.2")]
    pub(super) unsafe fn crc32c_sse42(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        let mut chunks = data.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            crc = _mm_crc32_u64(u64::from(crc), word) as u32;
        }
        for &b in chunks.remainder() {
            crc = _mm_crc32_u8(crc, b);
        }
        !crc
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64 {
    use core::arch::aarch64::*;

    #[target_feature(enable = "crc")]
    pub(super) unsafe fn crc32c_hw(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        let mut chunks = data.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            crc = __crc32cd(crc, word);
        }
        let rem = chunks.remainder();
        let mut tail = rem.chunks_exact(4);
        for chunk in &mut tail {
            let word = u32::from_le_bytes(chunk.try_into().unwrap());
            crc = __crc32cw(crc, word);
        }
        for &b in tail.remainder() {
            crc = __crc32cb(crc, b);
        }
        !crc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patterned(len: usize) -> alloc::vec::Vec<u8> {
        let mut v = alloc::vec::Vec::with_capacity(len);
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ (len as u64);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            v.push((s >> 33) as u8);
        }
        v
    }

    #[test]
    fn crc32c_slice8_matches_byte_table_for_many_lengths() {
        assert_eq!(crc32c_table_byte(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_slice8(b"123456789"), 0xE306_9283);
        for len in [
            0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 44, 63, 64, 65, 127, 128, 255, 256, 257,
            511, 512, 1024, 4096,
        ] {
            let data = patterned(len);
            let a = crc32c_table_byte(&data);
            let b = crc32c_slice8(&data);
            let c = crc32c(&data);
            assert_eq!(a, b, "slice8 mismatch len={len}");
            assert_eq!(a, c, "dispatch mismatch len={len}");
        }
    }
}
