//! Compact `SVC1` wire format encoder and decoder for [`SparseBrickGrid`].
//!
//! Layout (all multi-byte integers little-endian):
//! - Fixed 48-byte header with CRC32C (Castagnoli) over bytes `[0..44]`
//! - Payload:
//!   - Uncompressed (`flags & SVC1_FLAG_COMPRESSED_RANS == 0`):
//!     - Morton-sorted brick coordinates `[i16; 3] * brick_count`
//!     - Raw brick bitmasks `[[u64; 8]] * brick_count` (64 bytes/brick)
//!   - Compressed (`flags & SVC1_FLAG_COMPRESSED_RANS != 0`):
//!     - Delta-coded 48-bit Morton coordinates + hierarchical sparse Z/Y/X bitmask streams
//!       entropy-coded with 4-way 16-bit-renorm rANS.
//! - Optional 24-byte trailing metrics block when `SVC1_FLAG_HAS_METRICS` is set.

use alloc::vec::Vec;

use crate::brick::{Brick64, BrickCoord, MAX_MORTON_KEY};
use crate::error::Error;
use crate::grid::{BrickLookup, DenseBrickLut, SparseBrickGrid};
use crate::rans::{decode_rans4, encode_rans4, BinaryRansDecoder, BinaryRansEncoder, RANS_L};

/// Four-byte wire magic (`"SVC1"`).
pub const SVC1_MAGIC: [u8; 4] = *b"SVC1";

/// Wire format version (`1`).
pub const SVC1_VERSION: u8 = 1;

/// Fixed wire header size in bytes (`48`).
pub const SVC1_HEADER_LEN: usize = 48;

/// Header flag bit 0: payload uses delta-Morton + hierarchical rANS compression.
pub const SVC1_FLAG_COMPRESSED_RANS: u8 = 0x01;

/// Header flag bit 1: payload is followed by a 24-byte [`Svc1Metrics`] block.
pub const SVC1_FLAG_HAS_METRICS: u8 = 0x02;

/// Serialized size of the optional [`Svc1Metrics`] trailer (`24` bytes).
pub const SVC1_METRICS_LEN: usize = 24;

/// Maximum bricks permitted during decoding to bound memory against crafted headers.
pub const SVC1_MAX_BRICKS: u32 = 2_000_000;

/// Maximum total decoded grid memory (`coords + bricks + index + lookup`) permitted during decode.
const SVC1_MAX_DECODED_BYTES: usize = 256 * 1024 * 1024;

/// Mathematical upper bound on binary rANS decisions per 16-bit renormalization word.
/// Every `SVC1` v1 context probability is clamped to `[8, 4088]`, so each 16-bit renorm
/// step carries at most `log2(65408) / log2(4096 / 4088) ~= 5672` decisions.
const MAX_DECISIONS_PER_RENORM_WORD: u64 = 5_700;

/// Maximum `u16` decisions buffered in a single-pass compressed encode (~8 MiB).
/// Grids above this threshold use checkpointed reverse encoding (~4.2 MiB peak ops buffer).
const ENCODER_SINGLE_PASS_OPS_LIMIT: usize = 4_194_304;
const ENCODER_CHECKPOINT_BRICKS: usize = 4_096;

const SUPPORTED_FLAGS_MASK: u8 = SVC1_FLAG_COMPRESSED_RANS | SVC1_FLAG_HAS_METRICS;
const CODEC_MODE_CTX_BRANS: u8 = 0x01;
const STREAM_MODE_RAW: u8 = 0;
const STREAM_MODE_RANS4: u8 = 1;

#[inline]
fn try_vec_with_capacity<T>(cap: usize) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| Error::AllocationLimitExceeded)?;
    Ok(v)
}

fn estimate_decoded_bytes(brick_count: usize) -> Result<usize, Error> {
    if brick_count == 0 {
        return Ok(0);
    }
    let coords_bytes = brick_count
        .checked_mul(core::mem::size_of::<BrickCoord>())
        .ok_or(Error::AllocationLimitExceeded)?;
    let bricks_bytes = brick_count
        .checked_mul(core::mem::size_of::<Brick64>())
        .ok_or(Error::AllocationLimitExceeded)?;
    let index_bytes = brick_count
        .checked_mul(core::mem::size_of::<(BrickCoord, u32)>())
        .ok_or(Error::AllocationLimitExceeded)?;
    let lookup_cap = brick_count
        .checked_mul(2)
        .and_then(|v| v.checked_next_power_of_two())
        .ok_or(Error::AllocationLimitExceeded)?
        .max(16);
    let lookup_bytes = lookup_cap
        .checked_mul(core::mem::size_of::<u64>() + core::mem::size_of::<u32>())
        .ok_or(Error::AllocationLimitExceeded)?;
    coords_bytes
        .checked_add(bricks_bytes)
        .and_then(|s| s.checked_add(index_bytes))
        .and_then(|s| s.checked_add(lookup_bytes))
        .ok_or(Error::AllocationLimitExceeded)
}

const COL0: u64 = 0x0101_0101_0101_0101;
const COL7: u64 = 0x8080_8080_8080_8080;

/// Parsed 48-byte `SVC1` wire header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Svc1Header {
    pub version: u8,
    pub flags: u8,
    pub voxel_size_m: f32,
    pub origin_xyz_m: [f32; 3],
    pub brick_count: u32,
    pub occupied_voxels: u32,
    pub bbox_bricks: [i16; 6],
    pub header_crc32: u32,
}

impl Svc1Header {
    /// Return `true` if the payload is rANS-compressed.
    #[inline]
    pub const fn is_compressed(&self) -> bool {
        (self.flags & SVC1_FLAG_COMPRESSED_RANS) != 0
    }

    /// Return `true` if a trailing [`Svc1Metrics`] block is present.
    #[inline]
    pub const fn has_metrics(&self) -> bool {
        (self.flags & SVC1_FLAG_HAS_METRICS) != 0
    }
}

/// Optional canopy metrics trailer serialized when [`SVC1_FLAG_HAS_METRICS`] is set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Svc1Metrics {
    pub voxel_volume_m3: f32,
    pub hull_volume_m3: f32,
    pub porosity_ratio: f32,
    pub leaf_wall_area_m2: f32,
    pub canopy_height_m: f32,
    pub crown_diameter_m: f32,
}

/// CRC32C (Castagnoli, reflected polynomial `0x82F63B78`) lookup table.
static CRC32C_TABLE: [u32; 256] = {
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

/// Compute CRC32C (Castagnoli) over `data`.
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

/// Encode a [`SparseBrickGrid`] into the `SVC1` wire format.
pub fn encode_svc1(grid: &SparseBrickGrid, compressed: bool) -> Result<Vec<u8>, Error> {
    encode_svc1_inner(grid, compressed, None)
}

/// Encode a [`SparseBrickGrid`] with an optional trailing [`Svc1Metrics`] block.
pub fn encode_svc1_with_metrics(
    grid: &SparseBrickGrid,
    compressed: bool,
    metrics: Option<Svc1Metrics>,
) -> Result<Vec<u8>, Error> {
    encode_svc1_inner(grid, compressed, metrics)
}

fn encode_svc1_inner(
    grid: &SparseBrickGrid,
    compressed: bool,
    metrics: Option<Svc1Metrics>,
) -> Result<Vec<u8>, Error> {
    let brick_count =
        u32::try_from(grid.brick_count()).map_err(|_| Error::AllocationLimitExceeded)?;
    if brick_count > SVC1_MAX_BRICKS {
        return Err(Error::AllocationLimitExceeded);
    }
    if let Some(m) = metrics {
        validate_metrics(m)?;
    }

    let mut flags = 0u8;
    if compressed {
        flags |= SVC1_FLAG_COMPRESSED_RANS;
    }
    if metrics.is_some() {
        flags |= SVC1_FLAG_HAS_METRICS;
    }

    let mut header = [0u8; SVC1_HEADER_LEN];
    header[0..4].copy_from_slice(&SVC1_MAGIC);
    header[4] = SVC1_VERSION;
    header[5] = flags;
    header[6..8].copy_from_slice(&0u16.to_le_bytes());
    header[8..12].copy_from_slice(&grid.voxel_size_m().to_le_bytes());
    let origin = grid.origin_xyz_m();
    header[12..16].copy_from_slice(&origin[0].to_le_bytes());
    header[16..20].copy_from_slice(&origin[1].to_le_bytes());
    header[20..24].copy_from_slice(&origin[2].to_le_bytes());
    header[24..28].copy_from_slice(&brick_count.to_le_bytes());
    header[28..32].copy_from_slice(&grid.occupied_voxels().to_le_bytes());
    let bbox = grid.bbox_bricks();
    for (i, &v) in bbox.iter().enumerate() {
        header[32 + i * 2..34 + i * 2].copy_from_slice(&v.to_le_bytes());
    }
    let crc = crc32c(&header[0..44]);
    header[44..48].copy_from_slice(&crc.to_le_bytes());

    let metrics_extra = if metrics.is_some() {
        SVC1_METRICS_LEN
    } else {
        0
    };

    let mut out = if compressed {
        let initial_cap = SVC1_HEADER_LEN
            .checked_add(grid.brick_count().min(65_536) * 24)
            .and_then(|v| v.checked_add(metrics_extra))
            .ok_or(Error::AllocationLimitExceeded)?;
        let mut buf = try_vec_with_capacity(initial_cap)?;
        buf.extend_from_slice(&header);
        if brick_count > 0 {
            encode_compressed_payload(grid, &mut buf)?;
        }
        buf
    } else {
        let payload_len = grid
            .brick_count()
            .checked_mul(70)
            .ok_or(Error::AllocationLimitExceeded)?;
        let total_len = SVC1_HEADER_LEN
            .checked_add(payload_len)
            .and_then(|v| v.checked_add(metrics_extra))
            .ok_or(Error::AllocationLimitExceeded)?;
        let mut buf = try_vec_with_capacity(total_len)?;
        buf.extend_from_slice(&header);
        for c in grid.coords() {
            buf.extend_from_slice(&c.x.to_le_bytes());
            buf.extend_from_slice(&c.y.to_le_bytes());
            buf.extend_from_slice(&c.z.to_le_bytes());
        }
        for b in grid.bricks() {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        buf
    };

    if let Some(m) = metrics {
        out.try_reserve(SVC1_METRICS_LEN)
            .map_err(|_| Error::AllocationLimitExceeded)?;
        out.extend_from_slice(&m.voxel_volume_m3.to_le_bytes());
        out.extend_from_slice(&m.hull_volume_m3.to_le_bytes());
        out.extend_from_slice(&m.porosity_ratio.to_le_bytes());
        out.extend_from_slice(&m.leaf_wall_area_m2.to_le_bytes());
        out.extend_from_slice(&m.canopy_height_m.to_le_bytes());
        out.extend_from_slice(&m.crown_diameter_m.to_le_bytes());
    }

    Ok(out)
}

/// Parse and validate the 48-byte `SVC1` header without decoding the brick payload.
pub fn read_svc1_header(bytes: &[u8]) -> Result<Svc1Header, Error> {
    if bytes.len() < 4 {
        return Err(Error::TruncatedInput);
    }
    if bytes[0..4] != SVC1_MAGIC {
        return Err(Error::InvalidMagic);
    }
    if bytes.len() < SVC1_HEADER_LEN {
        return Err(Error::TruncatedInput);
    }
    let stored_crc = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    let computed_crc = crc32c(&bytes[0..44]);
    if stored_crc != computed_crc {
        return Err(Error::HeaderCrcMismatch);
    }

    let version = bytes[4];
    if version != SVC1_VERSION {
        return Err(Error::UnsupportedVersion(version));
    }
    let flags = bytes[5];
    if (flags & !SUPPORTED_FLAGS_MASK) != 0 {
        return Err(Error::UnsupportedFlags(flags));
    }
    let reserved = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
    if reserved != 0 {
        return Err(Error::NonZeroReserved);
    }

    let voxel_size_m = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(Error::InvalidVoxelSize);
    }
    let origin_xyz_m = [
        f32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        f32::from_le_bytes(bytes[16..20].try_into().unwrap()),
        f32::from_le_bytes(bytes[20..24].try_into().unwrap()),
    ];
    if !origin_xyz_m[0].is_finite() || !origin_xyz_m[1].is_finite() || !origin_xyz_m[2].is_finite()
    {
        return Err(Error::InvalidOrigin);
    }

    let brick_count = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let occupied_voxels = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    if brick_count > SVC1_MAX_BRICKS {
        return Err(Error::AllocationLimitExceeded);
    }
    if u64::from(occupied_voxels) > u64::from(brick_count) * 512 {
        return Err(Error::OccupiedCountMismatch);
    }

    let bbox_bricks = [
        i16::from_le_bytes(bytes[32..34].try_into().unwrap()),
        i16::from_le_bytes(bytes[34..36].try_into().unwrap()),
        i16::from_le_bytes(bytes[36..38].try_into().unwrap()),
        i16::from_le_bytes(bytes[38..40].try_into().unwrap()),
        i16::from_le_bytes(bytes[40..42].try_into().unwrap()),
        i16::from_le_bytes(bytes[42..44].try_into().unwrap()),
    ];
    if brick_count == 0 {
        if bbox_bricks != [0i16; 6] {
            return Err(Error::InvalidBbox);
        }
    } else if bbox_bricks[0] > bbox_bricks[3]
        || bbox_bricks[1] > bbox_bricks[4]
        || bbox_bricks[2] > bbox_bricks[5]
    {
        return Err(Error::InvalidBbox);
    }

    Ok(Svc1Header {
        version,
        flags,
        voxel_size_m,
        origin_xyz_m,
        brick_count,
        occupied_voxels,
        bbox_bricks,
        header_crc32: stored_crc,
    })
}

/// Decode an `SVC1` buffer into a validated [`SparseBrickGrid`].
pub fn decode_svc1(bytes: &[u8]) -> Result<SparseBrickGrid, Error> {
    let (grid, _) = decode_svc1_with_metrics(bytes)?;
    Ok(grid)
}

/// Decode an `SVC1` buffer into a validated [`SparseBrickGrid`] and optional [`Svc1Metrics`].
pub fn decode_svc1_with_metrics(
    bytes: &[u8],
) -> Result<(SparseBrickGrid, Option<Svc1Metrics>), Error> {
    let hdr = read_svc1_header(bytes)?;
    let metrics_len = if hdr.has_metrics() {
        SVC1_METRICS_LEN
    } else {
        0
    };
    if bytes.len() < SVC1_HEADER_LEN + metrics_len {
        return Err(Error::TruncatedInput);
    }
    let payload_end = bytes.len() - metrics_len;
    let payload = &bytes[SVC1_HEADER_LEN..payload_end];

    let metrics = if hdr.has_metrics() {
        let mb = &bytes[payload_end..];
        let m = Svc1Metrics {
            voxel_volume_m3: f32::from_le_bytes(mb[0..4].try_into().unwrap()),
            hull_volume_m3: f32::from_le_bytes(mb[4..8].try_into().unwrap()),
            porosity_ratio: f32::from_le_bytes(mb[8..12].try_into().unwrap()),
            leaf_wall_area_m2: f32::from_le_bytes(mb[12..16].try_into().unwrap()),
            canopy_height_m: f32::from_le_bytes(mb[16..20].try_into().unwrap()),
            crown_diameter_m: f32::from_le_bytes(mb[20..24].try_into().unwrap()),
        };
        validate_metrics(m)?;
        Some(m)
    } else {
        None
    };

    let n = hdr.brick_count as usize;
    if n == 0 {
        if !payload.is_empty() {
            return Err(Error::TrailingBytes);
        }
        let grid = SparseBrickGrid::empty(hdr.origin_xyz_m, hdr.voxel_size_m)?;
        return Ok((grid, metrics));
    }

    let grid = if hdr.is_compressed() {
        let decoded = decode_compressed_payload(payload, n, hdr.occupied_voxels, hdr.bbox_bricks)?;
        if decoded.occupied_voxels != hdr.occupied_voxels {
            return Err(Error::OccupiedCountMismatch);
        }
        if decoded.bbox_bricks != hdr.bbox_bricks {
            return Err(Error::InvalidBbox);
        }
        SparseBrickGrid::from_decoded_parts(
            hdr.origin_xyz_m,
            hdr.voxel_size_m,
            decoded.coords,
            decoded.bricks,
            decoded.bbox_bricks,
            decoded.occupied_voxels,
            decoded.dense_lut,
            decoded.lookup,
        )?
    } else {
        let (coords, bricks) = decode_raw_payload(payload, n)?;
        let grid = SparseBrickGrid::from_sorted_bricks(
            hdr.origin_xyz_m,
            hdr.voxel_size_m,
            coords,
            bricks,
        )?;
        if grid.occupied_voxels() != hdr.occupied_voxels {
            return Err(Error::OccupiedCountMismatch);
        }
        if grid.bbox_bricks() != hdr.bbox_bricks {
            return Err(Error::InvalidBbox);
        }
        grid
    };

    Ok((grid, metrics))
}

fn validate_metrics(m: Svc1Metrics) -> Result<(), Error> {
    if !m.voxel_volume_m3.is_finite()
        || !m.hull_volume_m3.is_finite()
        || !m.porosity_ratio.is_finite()
        || !m.leaf_wall_area_m2.is_finite()
        || !m.canopy_height_m.is_finite()
        || !m.crown_diameter_m.is_finite()
    {
        return Err(Error::InvalidParameter("non-finite metrics field"));
    }
    Ok(())
}

fn decode_raw_payload(
    payload: &[u8],
    brick_count: usize,
) -> Result<(Vec<BrickCoord>, Vec<Brick64>), Error> {
    let coords_bytes = brick_count
        .checked_mul(6)
        .ok_or(Error::AllocationLimitExceeded)?;
    let masks_bytes = brick_count
        .checked_mul(64)
        .ok_or(Error::AllocationLimitExceeded)?;
    let total = coords_bytes
        .checked_add(masks_bytes)
        .ok_or(Error::AllocationLimitExceeded)?;
    if payload.len() < total {
        return Err(Error::TruncatedInput);
    }
    if payload.len() > total {
        return Err(Error::TrailingBytes);
    }
    if estimate_decoded_bytes(brick_count)? > SVC1_MAX_DECODED_BYTES {
        return Err(Error::AllocationLimitExceeded);
    }

    let mut coords = try_vec_with_capacity(brick_count)?;
    for i in 0..brick_count {
        let o = i * 6;
        let x = i16::from_le_bytes([payload[o], payload[o + 1]]);
        let y = i16::from_le_bytes([payload[o + 2], payload[o + 3]]);
        let z = i16::from_le_bytes([payload[o + 4], payload[o + 5]]);
        coords.push(BrickCoord::new(x, y, z));
    }

    let mask_slice = &payload[coords_bytes..];
    let mut bricks = try_vec_with_capacity(brick_count)?;
    for i in 0..brick_count {
        let chunk: &[u8; 64] = mask_slice[i * 64..i * 64 + 64].try_into().unwrap();
        bricks.push(Brick64::from_le_bytes(chunk));
    }

    Ok((coords, bricks))
}

fn encode_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn decode_varint_u64(input: &[u8], pos: &mut usize) -> Result<u64, Error> {
    let mut result = 0u64;
    let mut shift = 0u32;
    for _ in 0..8 {
        if *pos >= input.len() {
            return Err(Error::CorruptCompressedStream("varint eof"));
        }
        let b = input[*pos];
        *pos += 1;
        result |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            if shift > 0 && b == 0 {
                return Err(Error::CorruptCompressedStream("varint non-canonical"));
            }
            return Ok(result);
        }
        shift += 7;
    }
    Err(Error::CorruptCompressedStream("varint too long"))
}

fn encode_substream(raw: &[u8], out: &mut Vec<u8>) {
    let rans = encode_rans4(raw);
    let (mode, data): (u8, &[u8]) = if rans.len() < raw.len() {
        (STREAM_MODE_RANS4, &rans)
    } else {
        (STREAM_MODE_RAW, raw)
    };
    out.push(mode);
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
}

struct SubstreamFrame<'a> {
    mode: u8,
    uncomp_len: usize,
    data: &'a [u8],
}

fn parse_substream_frame<'a>(
    input: &'a [u8],
    pos: &mut usize,
    min_uncompressed: usize,
    max_uncompressed: usize,
) -> Result<SubstreamFrame<'a>, Error> {
    let hdr_end = pos.checked_add(9).ok_or(Error::TruncatedInput)?;
    if hdr_end > input.len() {
        return Err(Error::TruncatedInput);
    }
    let mode = input[*pos];
    let uncomp_len = u32::from_le_bytes(input[*pos + 1..*pos + 5].try_into().unwrap()) as usize;
    let comp_len = u32::from_le_bytes(input[*pos + 5..*pos + 9].try_into().unwrap()) as usize;
    *pos = hdr_end;

    if uncomp_len > max_uncompressed {
        return Err(Error::AllocationLimitExceeded);
    }
    if uncomp_len < min_uncompressed {
        return Err(Error::CorruptCompressedStream("coord stream truncated"));
    }
    let data_end = pos.checked_add(comp_len).ok_or(Error::TruncatedInput)?;
    if data_end > input.len() {
        return Err(Error::TruncatedInput);
    }
    let data = &input[*pos..data_end];
    *pos = data_end;

    match mode {
        STREAM_MODE_RAW => {
            if comp_len != uncomp_len {
                return Err(Error::CorruptCompressedStream("raw substream length"));
            }
        }
        STREAM_MODE_RANS4 => {}
        _ => return Err(Error::CorruptCompressedStream("unknown substream mode")),
    }

    Ok(SubstreamFrame {
        mode,
        uncomp_len,
        data,
    })
}

fn decode_substream_frame(frame: SubstreamFrame<'_>) -> Result<Vec<u8>, Error> {
    match frame.mode {
        STREAM_MODE_RAW => {
            let mut out = try_vec_with_capacity(frame.uncomp_len)?;
            out.extend_from_slice(frame.data);
            Ok(out)
        }
        STREAM_MODE_RANS4 => decode_rans4(frame.data, frame.uncomp_len),
        _ => Err(Error::CorruptCompressedStream("unknown substream mode")),
    }
}

#[inline(always)]
const fn compute_below_adj_mask(prev_slice: u64) -> u64 {
    ((prev_slice << 1) & !COL0)
        | ((prev_slice >> 1) & !COL7)
        | (prev_slice << 8)
        | (prev_slice >> 8)
}

/// Bit-exact probability update for `bit == 0` matching `SVC1` v1 (`0x01`) for all `p in 8..=4088`.
#[inline(always)]
const fn update_prob_0(p: u16) -> u16 {
    let raw = p >> 5;
    let d = if raw > 1 { raw } else { 1 };
    let next = p - d;
    if next > 8 {
        next
    } else {
        8
    }
}

/// Bit-exact probability update for `bit == 1` matching `SVC1` v1 (`0x01`) for all `p in 8..=4088`.
#[inline(always)]
const fn update_prob_1(p: u16) -> u16 {
    let raw = (4096 - p) >> 5;
    let d = if raw > 1 { raw } else { 1 };
    let next = p + d;
    if next < 4088 {
        next
    } else {
        4088
    }
}

#[inline]
const fn initial_ctx_v() -> [u16; 32] {
    let mut ctx_v = [1024u16; 32];
    let mut i = 0usize;
    while i < 32 {
        let faces = (i & 1) + ((i >> 1) & 1) + ((i >> 2) & 1);
        let extra = ((i >> 3) & 1) + ((i >> 4) & 1);
        ctx_v[i] = match faces {
            0 => {
                if extra == 0 {
                    160
                } else {
                    520
                }
            }
            1 => 1400 + (extra as u16) * 250,
            2 => 2600 + (extra as u16) * 250,
            _ => 3650,
        };
        i += 1;
    }
    ctx_v
}

#[inline(always)]
fn encode_voxel_bit(ctx_v: &mut [u16; 32], v_ctx: usize, bit: bool) -> u16 {
    let idx = v_ctx & 31;
    let p = ctx_v[idx];
    let (freq, next_p) = if bit {
        (p, update_prob_1(p))
    } else {
        (4096 - p, update_prob_0(p))
    };
    ctx_v[idx] = next_p;
    (u16::from(bit) << 12) | freq
}

#[inline(always)]
fn encode_voxel_bit_0(ctx_v: &mut [u16; 32], v_ctx: usize) -> u16 {
    let idx = v_ctx & 31;
    let p = ctx_v[idx];
    ctx_v[idx] = update_prob_0(p);
    4096 - p
}

#[inline(always)]
fn decode_voxel_bit_fast(
    state: &mut u32,
    pos: &mut usize,
    fast: &[u8; 128],
    ctx_v: &mut [u16; 32],
    v_ctx: usize,
) -> usize {
    let idx = v_ctx & 31;
    let p = u32::from(ctx_v[idx]);
    let q = *state >> 12;
    let r = *state & 0x0FFF;
    let rp = r + p;
    let pq = p * q;
    let bit = rp >= 4096;
    let state0 = state.wrapping_sub(pq);
    let state1 = pq.wrapping_add(rp & 0x0FFF);
    *state = if bit { state1 } else { state0 };
    let d0 = (p >> 5).max(1);
    let next0 = (p - d0).max(8);
    let d1 = ((4096 - p) >> 5).max(1);
    let next1 = (p + d1).min(4088);
    ctx_v[idx] = (if bit { next1 } else { next0 }) as u16;
    if *state < RANS_L {
        let off = *pos & 126;
        let w = u16::from_le_bytes([fast[off], fast[off + 1]]);
        *state = (*state << 16) | u32::from(w);
        *pos += 2;
    }
    usize::from(bit)
}

#[inline(always)]
fn decode_bit_checked(state: &mut u32, rem: &mut &[u8], prob_one: u16) -> Result<bool, Error> {
    let p = u32::from(prob_one);
    let q = *state >> 12;
    let r = *state & 0x0FFF;
    let rp = r + p;
    let pq = p * q;
    let bit = rp >= 4096;
    let state0 = state.wrapping_sub(pq);
    let state1 = pq.wrapping_add(rp & 0x0FFF);
    *state = if bit { state1 } else { state0 };
    if *state < RANS_L {
        let &[b0, b1, ref rest @ ..] = *rem else {
            return Err(Error::CorruptCompressedStream("brans eof"));
        };
        *state = (*state << 16) | u32::from(u16::from_le_bytes([b0, b1]));
        *rem = rest;
    }
    Ok(bit)
}

#[inline]
fn count_brick_range_ops(bricks: &[Brick64]) -> Result<usize, Error> {
    let mut total_ops = 0usize;
    for brick in bricks {
        let mut non_empty = 0usize;
        for &s in &brick.slices {
            non_empty += usize::from(s != 0);
        }
        total_ops = total_ops
            .checked_add(8 + non_empty * 64)
            .ok_or(Error::AllocationLimitExceeded)?;
    }
    Ok(total_ops)
}

fn process_brick_range<const EMIT: bool>(
    grid: &SparseBrickGrid,
    start: usize,
    end: usize,
    ctx_z: &mut [u16; 2],
    ctx_v: &mut [u16; 32],
    mut enc: Option<&mut BinaryRansEncoder>,
) {
    let coords = grid.coords();
    let bricks = grid.bricks();
    let dense_lut = grid.dense_lut();
    let mut ops_buf = [0u16; 64];

    for (bi, brick) in bricks[start..end].iter().enumerate() {
        let c = coords[start + bi];
        let (left_brick, back_brick, below_brick) = if let Some(lut) = dense_lut {
            let slots = lut.slots;
            let ox = (i32::from(c.x) - i32::from(lut.min_b[0])) as usize;
            let oy = (i32::from(c.y) - i32::from(lut.min_b[1])) as usize;
            let oz = (i32::from(c.z) - i32::from(lut.min_b[2])) as usize;
            let stride_y = lut.dims[0];
            let stride_z = stride_y * lut.dims[1];
            let base = oz * stride_z + oy * stride_y + ox;
            let lb = if ox > 0 {
                let s = slots[base - 1];
                if s != u32::MAX {
                    bricks.get(s as usize)
                } else {
                    None
                }
            } else {
                None
            };
            let bb = if oy > 0 {
                let s = slots[base - stride_y];
                if s != u32::MAX {
                    bricks.get(s as usize)
                } else {
                    None
                }
            } else {
                None
            };
            let db = if oz > 0 {
                let s = slots[base - stride_z];
                if s != u32::MAX {
                    bricks.get(s as usize)
                } else {
                    None
                }
            } else {
                None
            };
            (lb, bb, db)
        } else {
            (
                c.x.checked_sub(1)
                    .and_then(|nx| grid.get_brick_xyz(nx, c.y, c.z)),
                c.y.checked_sub(1)
                    .and_then(|ny| grid.get_brick_xyz(c.x, ny, c.z)),
                c.z.checked_sub(1)
                    .and_then(|nz| grid.get_brick_xyz(c.x, c.y, nz)),
            )
        };

        let mut prev_slice = below_brick.map_or(0u64, |b| b.slices[7]);
        let mut prev_z_ne = usize::from(prev_slice != 0);
        for (z, &slice) in brick.slices.iter().enumerate() {
            let z_ne = slice != 0;
            let p_z = ctx_z[prev_z_ne];
            if EMIT {
                if let Some(ref mut e) = enc {
                    e.push(z_ne, p_z);
                }
            }
            ctx_z[prev_z_ne] = if z_ne {
                update_prob_1(p_z)
            } else {
                update_prob_0(p_z)
            };
            if !z_ne {
                prev_slice = 0;
                prev_z_ne = 0;
                continue;
            }
            let left_slice = left_brick.map_or(0u64, |b| b.slices[z]);
            let back_slice = back_brick.map_or(0u64, |b| b.slices[z]);

            // Precompute all 5 context bitmasks for the entire 8x8 slice (skipping
            // below-slice masks whenever `prev_slice == 0`).
            let left_col0 = (left_slice & COL7) >> 7;
            let m0 = ((slice << 1) & !COL0) | left_col0;
            let m1 = (slice << 8) | (back_slice >> 56);
            let m3 = ((m1 << 1) & !COL0) | (left_col0 << 8);
            let (m2, m4) = if prev_slice == 0 {
                (0u64, 0u64)
            } else {
                (prev_slice, compute_below_adj_mask(prev_slice))
            };
            let any_mask = slice | m0 | m1 | m2 | m3 | m4;

            for y in 0..8usize {
                let shift = y * 8;
                let row_ops = &mut ops_buf[shift..shift + 8];
                if ((any_mask >> shift) & 0xFF) == 0 {
                    // All 8 voxels in this row are 0 with v_ctx == 0.
                    let mut p0 = ctx_v[0];
                    if p0 == 8 {
                        if EMIT {
                            row_ops.copy_from_slice(&[4088u16; 8]);
                        }
                    } else {
                        for slot in row_ops.iter_mut() {
                            if EMIT {
                                *slot = 4096 - p0;
                            }
                            p0 = update_prob_0(p0);
                        }
                        ctx_v[0] = p0;
                    }
                    continue;
                }

                let sr = ((slice >> shift) & 0xFF) as u32;
                let r0 = ((m0 >> shift) & 0xFF) as u32;
                let r1 = (((m1 >> shift) & 0xFF) as u32) << 1;
                let r2 = (((m2 >> shift) & 0xFF) as u32) << 2;
                let r3 = (((m3 >> shift) & 0xFF) as u32) << 3;
                let r4 = (((m4 >> shift) & 0xFF) as u32) << 4;

                if sr == 0 {
                    // Empty voxel row with non-zero causal neighbor contexts: all 8 bits are 0
                    // and intra-row `m0` is zero for x in 1..8.
                    let op0 = encode_voxel_bit_0(
                        ctx_v,
                        ((r0 & 1) | (r1 & 2) | (r2 & 4) | (r3 & 8) | (r4 & 16)) as usize,
                    );
                    let op1 = encode_voxel_bit_0(
                        ctx_v,
                        (((r1 >> 1) & 2) | ((r2 >> 1) & 4) | ((r3 >> 1) & 8) | ((r4 >> 1) & 16))
                            as usize,
                    );
                    let op2 = encode_voxel_bit_0(
                        ctx_v,
                        (((r1 >> 2) & 2) | ((r2 >> 2) & 4) | ((r3 >> 2) & 8) | ((r4 >> 2) & 16))
                            as usize,
                    );
                    let op3 = encode_voxel_bit_0(
                        ctx_v,
                        (((r1 >> 3) & 2) | ((r2 >> 3) & 4) | ((r3 >> 3) & 8) | ((r4 >> 3) & 16))
                            as usize,
                    );
                    let op4 = encode_voxel_bit_0(
                        ctx_v,
                        (((r1 >> 4) & 2) | ((r2 >> 4) & 4) | ((r3 >> 4) & 8) | ((r4 >> 4) & 16))
                            as usize,
                    );
                    let op5 = encode_voxel_bit_0(
                        ctx_v,
                        (((r1 >> 5) & 2) | ((r2 >> 5) & 4) | ((r3 >> 5) & 8) | ((r4 >> 5) & 16))
                            as usize,
                    );
                    let op6 = encode_voxel_bit_0(
                        ctx_v,
                        (((r1 >> 6) & 2) | ((r2 >> 6) & 4) | ((r3 >> 6) & 8) | ((r4 >> 6) & 16))
                            as usize,
                    );
                    let op7 = encode_voxel_bit_0(
                        ctx_v,
                        (((r1 >> 7) & 2) | ((r2 >> 7) & 4) | ((r3 >> 7) & 8) | ((r4 >> 7) & 16))
                            as usize,
                    );
                    if EMIT {
                        row_ops[0] = op0;
                        row_ops[1] = op1;
                        row_ops[2] = op2;
                        row_ops[3] = op3;
                        row_ops[4] = op4;
                        row_ops[5] = op5;
                        row_ops[6] = op6;
                        row_ops[7] = op7;
                    }
                    continue;
                }

                let op0 = encode_voxel_bit(
                    ctx_v,
                    ((r0 & 1) | (r1 & 2) | (r2 & 4) | (r3 & 8) | (r4 & 16)) as usize,
                    (sr & 1) != 0,
                );
                let op1 = encode_voxel_bit(
                    ctx_v,
                    (((r0 >> 1) & 1)
                        | ((r1 >> 1) & 2)
                        | ((r2 >> 1) & 4)
                        | ((r3 >> 1) & 8)
                        | ((r4 >> 1) & 16)) as usize,
                    ((sr >> 1) & 1) != 0,
                );
                let op2 = encode_voxel_bit(
                    ctx_v,
                    (((r0 >> 2) & 1)
                        | ((r1 >> 2) & 2)
                        | ((r2 >> 2) & 4)
                        | ((r3 >> 2) & 8)
                        | ((r4 >> 2) & 16)) as usize,
                    ((sr >> 2) & 1) != 0,
                );
                let op3 = encode_voxel_bit(
                    ctx_v,
                    (((r0 >> 3) & 1)
                        | ((r1 >> 3) & 2)
                        | ((r2 >> 3) & 4)
                        | ((r3 >> 3) & 8)
                        | ((r4 >> 3) & 16)) as usize,
                    ((sr >> 3) & 1) != 0,
                );
                let op4 = encode_voxel_bit(
                    ctx_v,
                    (((r0 >> 4) & 1)
                        | ((r1 >> 4) & 2)
                        | ((r2 >> 4) & 4)
                        | ((r3 >> 4) & 8)
                        | ((r4 >> 4) & 16)) as usize,
                    ((sr >> 4) & 1) != 0,
                );
                let op5 = encode_voxel_bit(
                    ctx_v,
                    (((r0 >> 5) & 1)
                        | ((r1 >> 5) & 2)
                        | ((r2 >> 5) & 4)
                        | ((r3 >> 5) & 8)
                        | ((r4 >> 5) & 16)) as usize,
                    ((sr >> 5) & 1) != 0,
                );
                let op6 = encode_voxel_bit(
                    ctx_v,
                    (((r0 >> 6) & 1)
                        | ((r1 >> 6) & 2)
                        | ((r2 >> 6) & 4)
                        | ((r3 >> 6) & 8)
                        | ((r4 >> 6) & 16)) as usize,
                    ((sr >> 6) & 1) != 0,
                );
                let op7 = encode_voxel_bit(
                    ctx_v,
                    (((r0 >> 7) & 1)
                        | ((r1 >> 7) & 2)
                        | ((r2 >> 7) & 4)
                        | ((r3 >> 7) & 8)
                        | ((r4 >> 7) & 16)) as usize,
                    ((sr >> 7) & 1) != 0,
                );
                if EMIT {
                    row_ops[0] = op0;
                    row_ops[1] = op1;
                    row_ops[2] = op2;
                    row_ops[3] = op3;
                    row_ops[4] = op4;
                    row_ops[5] = op5;
                    row_ops[6] = op6;
                    row_ops[7] = op7;
                }
            }
            if EMIT {
                if let Some(ref mut e) = enc {
                    e.push_packed_slice(&ops_buf);
                }
            }
            prev_slice = slice;
            prev_z_ne = 1;
        }
    }
}

fn encode_compressed_payload(grid: &SparseBrickGrid, out: &mut Vec<u8>) -> Result<(), Error> {
    encode_compressed_payload_with_limit(
        grid,
        out,
        ENCODER_SINGLE_PASS_OPS_LIMIT,
        ENCODER_CHECKPOINT_BRICKS,
    )
}

fn encode_compressed_payload_with_limit(
    grid: &SparseBrickGrid,
    out: &mut Vec<u8>,
    single_pass_ops_limit: usize,
    checkpoint_bricks: usize,
) -> Result<(), Error> {
    let coords = grid.coords();
    let bricks = grid.bricks();

    // 1. Delta-coded 48-bit Morton keys.
    let coord_init_cap = 6usize
        .checked_add(coords.len().min(65_536) * 2)
        .ok_or(Error::AllocationLimitExceeded)?;
    let mut coord_bytes = try_vec_with_capacity(coord_init_cap)?;
    let first_key = coords[0].morton_key();
    coord_bytes.extend_from_slice(&first_key.to_le_bytes()[0..6]);
    let mut prev_key = first_key;
    for &c in &coords[1..] {
        let k = c.morton_key();
        let delta = k - prev_key;
        encode_varint_u64(delta, &mut coord_bytes);
        prev_key = k;
    }

    // 2. Z-slice skip + cross-brick Morton-causal 32-context 3D-neighbor binary rANS.
    // Exact decision count avoids 520 * bricks.len() over-allocation; huge grids switch
    // to checkpointed reverse chunk encoding to cap peak encoder memory at ~4.2 MiB.
    let total_ops = count_brick_range_ops(bricks)?;
    let mut ctx_z: [u16; 2] = [1600, 3200];
    let mut ctx_v: [u16; 32] = initial_ctx_v();

    out.push(CODEC_MODE_CTX_BRANS);
    encode_substream(&coord_bytes, out);
    let len_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let stream_start = out.len();

    if total_ops <= single_pass_ops_limit {
        let mut enc = BinaryRansEncoder::try_with_capacity(total_ops)?;
        process_brick_range::<true>(
            grid,
            0,
            bricks.len(),
            &mut ctx_z,
            &mut ctx_v,
            Some(&mut enc),
        );
        enc.try_finish_into(out)?;
    } else {
        let chunk_bricks = checkpoint_bricks.max(1);
        let num_chunks = bricks.len().div_ceil(chunk_bricks);
        let mut checkpoints: Vec<([u16; 2], [u16; 32])> = try_vec_with_capacity(num_chunks)?;
        let mut max_chunk_ops = 0usize;
        for chunk_idx in 0..num_chunks {
            let start = chunk_idx * chunk_bricks;
            let end = (start + chunk_bricks).min(bricks.len());
            checkpoints.push((ctx_z, ctx_v));
            let chunk_ops = count_brick_range_ops(&bricks[start..end])?;
            if chunk_ops > max_chunk_ops {
                max_chunk_ops = chunk_ops;
            }
            if chunk_idx + 1 < num_chunks {
                process_brick_range::<false>(grid, start, end, &mut ctx_z, &mut ctx_v, None);
            }
        }

        let mut enc = BinaryRansEncoder::try_with_capacity(max_chunk_ops)?;
        let mut x = RANS_L;
        let mut words_rev: Vec<u16> = try_vec_with_capacity(total_ops.min(1 << 20) / 16 + 64)?;
        for chunk_idx in (0..num_chunks).rev() {
            let start = chunk_idx * chunk_bricks;
            let end = (start + chunk_bricks).min(bricks.len());
            let (mut cz, mut cv) = checkpoints[chunk_idx];
            enc.clear();
            process_brick_range::<true>(grid, start, end, &mut cz, &mut cv, Some(&mut enc));
            enc.encode_ops_reverse(&mut x, &mut words_rev)?;
        }
        BinaryRansEncoder::finish_words_into(x, &words_rev, out)?;
    }

    let mask_len =
        u32::try_from(out.len() - stream_start).map_err(|_| Error::AllocationLimitExceeded)?;
    out[len_pos..len_pos + 4].copy_from_slice(&mask_len.to_le_bytes());
    Ok(())
}

struct DecodedCompressed {
    coords: Vec<BrickCoord>,
    bricks: Vec<Brick64>,
    bbox_bricks: [i16; 6],
    occupied_voxels: u32,
    dense_lut: Option<DenseBrickLut>,
    lookup: BrickLookup,
}

fn decode_compressed_payload(
    payload: &[u8],
    brick_count: usize,
    expected_occupied_voxels: u32,
    expected_bbox: [i16; 6],
) -> Result<DecodedCompressed, Error> {
    if payload.is_empty() {
        return Err(Error::TruncatedInput);
    }
    let codec_mode = payload[0];
    if codec_mode != CODEC_MODE_CTX_BRANS {
        return Err(Error::CorruptCompressedStream("unknown codec mode"));
    }

    // 1. Validate both coord and mask framing + rANS header + memory/amplification bounds
    // BEFORE allocating any decoded buffers.
    let mut pos = 1usize;
    let min_coord_bytes = 6usize
        .checked_add(brick_count - 1)
        .ok_or(Error::AllocationLimitExceeded)?;
    let max_coord_bytes = 6usize
        .checked_add(
            (brick_count - 1)
                .checked_mul(7)
                .ok_or(Error::AllocationLimitExceeded)?,
        )
        .ok_or(Error::AllocationLimitExceeded)?;
    let coord_frame = parse_substream_frame(payload, &mut pos, min_coord_bytes, max_coord_bytes)?;

    let len_end = pos.checked_add(4).ok_or(Error::TruncatedInput)?;
    if len_end > payload.len() {
        return Err(Error::TruncatedInput);
    }
    let mask_len = u32::from_le_bytes(payload[pos..len_end].try_into().unwrap()) as usize;
    pos = len_end;
    let mask_end = pos.checked_add(mask_len).ok_or(Error::TruncatedInput)?;
    if mask_end > payload.len() {
        return Err(Error::TruncatedInput);
    }
    if mask_end < payload.len() {
        return Err(Error::TrailingBytes);
    }
    let mask_stream = &payload[pos..mask_end];
    let (mut state, mut rem) = BinaryRansDecoder::new(mask_stream)?.into_parts();

    // Information-theoretic lower bound on binary rANS mask stream length:
    // every brick emits >= 8 Z-slice decisions and every non-empty Z-slice emits 64 voxel decisions.
    let renorm_words = ((mask_stream.len() - 4) / 2) as u64;
    let min_decisions = (brick_count as u64).saturating_mul(8).saturating_add(
        u64::from(expected_occupied_voxels)
            .div_ceil(64)
            .saturating_mul(64),
    );
    let max_decisions = renorm_words
        .saturating_add(1)
        .saturating_mul(MAX_DECISIONS_PER_RENORM_WORD);
    if min_decisions > max_decisions {
        return Err(Error::CorruptCompressedStream(
            "mask stream too short for brick count",
        ));
    }

    // Hard decoded memory budget (entropy lower bound `min_decisions <= max_decisions`
    // and fallible reservations bound compressed payload amplification without rejecting
    // valid highly compressible sparse brick grids).
    let decoded_bytes = estimate_decoded_bytes(brick_count)?;
    if decoded_bytes > SVC1_MAX_DECODED_BYTES {
        return Err(Error::AllocationLimitExceeded);
    }

    // 2. Decode Morton-sorted brick coordinates and validate bbox before allocating lookup/bricks.
    let coord_bytes = decode_substream_frame(coord_frame)?;
    if coord_bytes.len() < 6 {
        return Err(Error::CorruptCompressedStream("coord stream truncated"));
    }
    let mut k0_arr = [0u8; 8];
    k0_arr[0..6].copy_from_slice(&coord_bytes[0..6]);
    let mut cur_key = u64::from_le_bytes(k0_arr);
    if cur_key > MAX_MORTON_KEY {
        return Err(Error::CorruptCompressedStream("morton key out of range"));
    }

    let mut coords = try_vec_with_capacity(brick_count)?;
    let c0 = BrickCoord::from_morton_key(cur_key);
    let mut min_x = c0.x;
    let mut min_y = c0.y;
    let mut min_z = c0.z;
    let mut max_x = c0.x;
    let mut max_y = c0.y;
    let mut max_z = c0.z;
    coords.push(c0);

    let mut cpos = 6usize;
    for _ in 1..brick_count {
        let delta = decode_varint_u64(&coord_bytes, &mut cpos)?;
        if delta == 0 {
            return Err(Error::UnsortedOrDuplicateBricks);
        }
        cur_key = cur_key
            .checked_add(delta)
            .ok_or(Error::CorruptCompressedStream("morton key overflow"))?;
        if cur_key > MAX_MORTON_KEY {
            return Err(Error::CorruptCompressedStream("morton key out of range"));
        }
        let c = BrickCoord::from_morton_key(cur_key);
        if c.x < min_x {
            min_x = c.x;
        }
        if c.y < min_y {
            min_y = c.y;
        }
        if c.z < min_z {
            min_z = c.z;
        }
        if c.x > max_x {
            max_x = c.x;
        }
        if c.y > max_y {
            max_y = c.y;
        }
        if c.z > max_z {
            max_z = c.z;
        }
        coords.push(c);
    }
    if cpos != coord_bytes.len() {
        return Err(Error::CorruptCompressedStream(
            "coord stream trailing bytes",
        ));
    }

    let bbox_bricks = [min_x, min_y, min_z, max_x, max_y, max_z];
    if bbox_bricks != expected_bbox {
        return Err(Error::InvalidBbox);
    }
    let dense_lut = DenseBrickLut::try_from_bbox_and_coords(bbox_bricks, &coords);
    let lookup = if dense_lut.is_some() {
        BrickLookup::empty()
    } else {
        BrickLookup::try_from_coords(&coords)?
    };

    // 3. Reconstruct brick bitmasks via lockstep cross-brick Morton-causal binary rANS decoder.
    let mut ctx_z: [u16; 2] = [1600, 3200];
    let mut ctx_v: [u16; 32] = initial_ctx_v();
    let mut bricks: Vec<Brick64> = try_vec_with_capacity(brick_count.min(4_096))?;
    let mut occupied_voxels = 0u64;

    for (bi, &c) in coords.iter().enumerate() {
        let (left_slices, back_slices, below_top) = {
            let lookup_prior = |bx: i16, by: i16, bz: i16| -> Option<&Brick64> {
                let idx = if let Some(ref d) = dense_lut {
                    d.get(bx, by, bz)?
                } else {
                    lookup.get(bx, by, bz)?
                } as usize;
                if idx < bi {
                    Some(&bricks[idx])
                } else {
                    None
                }
            };
            (
                c.x.checked_sub(1)
                    .and_then(|nx| lookup_prior(nx, c.y, c.z))
                    .map(|b| &b.slices),
                c.y.checked_sub(1)
                    .and_then(|ny| lookup_prior(c.x, ny, c.z))
                    .map(|b| &b.slices),
                c.z.checked_sub(1)
                    .and_then(|nz| lookup_prior(c.x, c.y, nz))
                    .map_or(0u64, |b| b.slices[7]),
            )
        };

        let mut brick = Brick64::EMPTY;
        let mut prev_slice = below_top;
        let mut prev_z_ne = usize::from(prev_slice != 0);
        for (z, slice_slot) in brick.slices.iter_mut().enumerate() {
            let p_z = ctx_z[prev_z_ne];
            let z_ne = decode_bit_checked(&mut state, &mut rem, p_z)?;
            ctx_z[prev_z_ne] = if z_ne {
                update_prob_1(p_z)
            } else {
                update_prob_0(p_z)
            };
            if !z_ne {
                prev_slice = 0;
                prev_z_ne = 0;
                continue;
            }
            let left_slice = left_slices.map_or(0u64, |s| s[z]);
            let back_slice = back_slices.map_or(0u64, |s| s[z]);
            let below_adj_mask = if prev_slice == 0 {
                0u64
            } else {
                compute_below_adj_mask(prev_slice)
            };

            let mut slice = 0u64;
            let mut prev_row = (back_slice >> 56) as u8;
            let mut prev_left_edge = 0u8;

            if rem.len() >= 128 {
                let fast: &[u8; 128] = rem[..128].try_into().unwrap();
                let mut pos = 0usize;

                for y in 0..8u32 {
                    let row_shift = y * 8;
                    let below_row = ((prev_slice >> row_shift) & 0xFF) as u8;
                    let below_adj_row = ((below_adj_mask >> row_shift) & 0xFF) as u8;
                    let left_edge = ((left_slice >> (row_shift + 7)) & 1) as u8;

                    if (prev_row | below_row | below_adj_row | left_edge | prev_left_edge) == 0 {
                        let mut cur_row = 0u8;
                        let mut hit_x = 8u32;
                        let p0_init = ctx_v[0];
                        if p0_init == 8 {
                            if state >= 66_600 {
                                // `state >= 66_600` guarantees 8 consecutive `(bit=0, p=8)` steps
                                // remain `>= RANS_L` (65_536) without any refill checks.
                                let mut s = state;
                                for x in 0..8u32 {
                                    let q = s >> 12;
                                    let r = s & 0x0FFF;
                                    if r < 4088 {
                                        s = s.wrapping_sub(q << 3);
                                    } else {
                                        s = (q << 3).wrapping_add(r - 4088);
                                        if s < RANS_L {
                                            let off = pos & 126;
                                            let w = u16::from_le_bytes([fast[off], fast[off + 1]]);
                                            s = (s << 16) | u32::from(w);
                                            pos += 2;
                                        }
                                        ctx_v[0] = update_prob_1(8);
                                        cur_row = 1u8 << x;
                                        hit_x = x;
                                        break;
                                    }
                                }
                                state = s;
                            } else {
                                for x in 0..8u32 {
                                    let q = state >> 12;
                                    let r = state & 0x0FFF;
                                    if r < 4088 {
                                        state = state.wrapping_sub(q << 3);
                                        if state < RANS_L {
                                            let off = pos & 126;
                                            let w = u16::from_le_bytes([fast[off], fast[off + 1]]);
                                            state = (state << 16) | u32::from(w);
                                            pos += 2;
                                        }
                                    } else {
                                        state = (q << 3).wrapping_add(r - 4088);
                                        if state < RANS_L {
                                            let off = pos & 126;
                                            let w = u16::from_le_bytes([fast[off], fast[off + 1]]);
                                            state = (state << 16) | u32::from(w);
                                            pos += 2;
                                        }
                                        ctx_v[0] = update_prob_1(8);
                                        cur_row = 1u8 << x;
                                        hit_x = x;
                                        break;
                                    }
                                }
                            }
                        } else {
                            // Zero-context row with `ctx_v[0] > 8`: keep `p0` in a register.
                            let mut p0 = p0_init;
                            for x in 0..8u32 {
                                let p = u32::from(p0);
                                let q = state >> 12;
                                let r = state & 0x0FFF;
                                let rp = r + p;
                                let pq = p * q;
                                if rp < 4096 {
                                    state = state.wrapping_sub(pq);
                                    p0 = update_prob_0(p0);
                                    if state < RANS_L {
                                        let off = pos & 126;
                                        let w = u16::from_le_bytes([fast[off], fast[off + 1]]);
                                        state = (state << 16) | u32::from(w);
                                        pos += 2;
                                    }
                                } else {
                                    state = pq.wrapping_add(rp & 0x0FFF);
                                    p0 = update_prob_1(p0);
                                    if state < RANS_L {
                                        let off = pos & 126;
                                        let w = u16::from_le_bytes([fast[off], fast[off + 1]]);
                                        state = (state << 16) | u32::from(w);
                                        pos += 2;
                                    }
                                    cur_row = 1u8 << x;
                                    hit_x = x;
                                    break;
                                }
                            }
                            ctx_v[0] = p0;
                        }
                        if hit_x < 7 {
                            let mut left_bit = 1usize;
                            for x in (hit_x + 1)..8u32 {
                                let b = decode_voxel_bit_fast(
                                    &mut state, &mut pos, fast, &mut ctx_v, left_bit,
                                );
                                left_bit = b;
                                cur_row |= (b as u8) << x;
                            }
                        }
                        slice |= u64::from(cur_row) << row_shift;
                        prev_row = cur_row;
                        prev_left_edge = 0;
                        continue;
                    }

                    let pr = usize::from(prev_row);
                    let pr1 = pr << 1;
                    let pr3 = pr << 4;

                    let (b0, b1, b2, b3, b4, b5, b6, b7) = if (below_row | below_adj_row) == 0 {
                        let ctx0 =
                            usize::from(left_edge) | (pr1 & 2) | (usize::from(prev_left_edge) << 3);
                        let b0 =
                            decode_voxel_bit_fast(&mut state, &mut pos, fast, &mut ctx_v, ctx0);
                        let b1 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b0 | ((pr1 >> 1) & 2) | ((pr3 >> 1) & 8),
                        );
                        let b2 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b1 | ((pr1 >> 2) & 2) | ((pr3 >> 2) & 8),
                        );
                        let b3 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b2 | ((pr1 >> 3) & 2) | ((pr3 >> 3) & 8),
                        );
                        let b4 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b3 | ((pr1 >> 4) & 2) | ((pr3 >> 4) & 8),
                        );
                        let b5 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b4 | ((pr1 >> 5) & 2) | ((pr3 >> 5) & 8),
                        );
                        let b6 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b5 | ((pr1 >> 6) & 2) | ((pr3 >> 6) & 8),
                        );
                        let b7 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b6 | ((pr1 >> 7) & 2) | ((pr3 >> 7) & 8),
                        );
                        (b0, b1, b2, b3, b4, b5, b6, b7)
                    } else {
                        let br = usize::from(below_row);
                        let bar = usize::from(below_adj_row);
                        let br2 = br << 2;
                        let bar4 = bar << 4;

                        let ctx0 = usize::from(left_edge)
                            | (pr1 & 2)
                            | (br2 & 4)
                            | (usize::from(prev_left_edge) << 3)
                            | (bar4 & 16);
                        let b0 =
                            decode_voxel_bit_fast(&mut state, &mut pos, fast, &mut ctx_v, ctx0);
                        let b1 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b0 | ((pr1 >> 1) & 2)
                                | ((br2 >> 1) & 4)
                                | ((pr3 >> 1) & 8)
                                | ((bar4 >> 1) & 16),
                        );
                        let b2 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b1 | ((pr1 >> 2) & 2)
                                | ((br2 >> 2) & 4)
                                | ((pr3 >> 2) & 8)
                                | ((bar4 >> 2) & 16),
                        );
                        let b3 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b2 | ((pr1 >> 3) & 2)
                                | ((br2 >> 3) & 4)
                                | ((pr3 >> 3) & 8)
                                | ((bar4 >> 3) & 16),
                        );
                        let b4 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b3 | ((pr1 >> 4) & 2)
                                | ((br2 >> 4) & 4)
                                | ((pr3 >> 4) & 8)
                                | ((bar4 >> 4) & 16),
                        );
                        let b5 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b4 | ((pr1 >> 5) & 2)
                                | ((br2 >> 5) & 4)
                                | ((pr3 >> 5) & 8)
                                | ((bar4 >> 5) & 16),
                        );
                        let b6 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b5 | ((pr1 >> 6) & 2)
                                | ((br2 >> 6) & 4)
                                | ((pr3 >> 6) & 8)
                                | ((bar4 >> 6) & 16),
                        );
                        let b7 = decode_voxel_bit_fast(
                            &mut state,
                            &mut pos,
                            fast,
                            &mut ctx_v,
                            b6 | ((pr1 >> 7) & 2)
                                | ((br2 >> 7) & 4)
                                | ((pr3 >> 7) & 8)
                                | ((bar4 >> 7) & 16),
                        );
                        (b0, b1, b2, b3, b4, b5, b6, b7)
                    };

                    let cur_row = (b0
                        | (b1 << 1)
                        | (b2 << 2)
                        | (b3 << 3)
                        | (b4 << 4)
                        | (b5 << 5)
                        | (b6 << 6)
                        | (b7 << 7)) as u8;
                    slice |= u64::from(cur_row) << row_shift;
                    prev_row = cur_row;
                    prev_left_edge = left_edge;
                }
                rem = &rem[pos..];
            } else {
                for y in 0..8u32 {
                    let row_shift = y * 8;
                    let below_row = ((prev_slice >> row_shift) & 0xFF) as u8;
                    let below_adj_row = ((below_adj_mask >> row_shift) & 0xFF) as u8;
                    let left_edge = ((left_slice >> (row_shift + 7)) & 1) as u8;

                    let v_ctx0 = usize::from(left_edge)
                        | (usize::from(prev_row & 1) << 1)
                        | (usize::from(below_row & 1) << 2)
                        | (usize::from(prev_left_edge) << 3)
                        | (usize::from(below_adj_row & 1) << 4);
                    let p0 = ctx_v[v_ctx0];
                    let bit0 = decode_bit_checked(&mut state, &mut rem, p0)?;
                    ctx_v[v_ctx0] = if bit0 {
                        update_prob_1(p0)
                    } else {
                        update_prob_0(p0)
                    };

                    let mut cur_row = u8::from(bit0);
                    let mut left_bit = usize::from(bit0);
                    let mut p_row = usize::from(prev_row);
                    let mut b_row = usize::from(below_row >> 1);
                    let mut ba_row = usize::from(below_adj_row >> 1);

                    for x in 1..8u32 {
                        let v_ctx = left_bit
                            | (p_row & 2)
                            | ((b_row & 1) << 2)
                            | ((p_row & 1) << 3)
                            | ((ba_row & 1) << 4);
                        let pv = ctx_v[v_ctx];
                        let bit = decode_bit_checked(&mut state, &mut rem, pv)?;
                        ctx_v[v_ctx] = if bit {
                            update_prob_1(pv)
                        } else {
                            update_prob_0(pv)
                        };
                        left_bit = usize::from(bit);
                        cur_row |= (left_bit as u8) << x;
                        p_row >>= 1;
                        b_row >>= 1;
                        ba_row >>= 1;
                    }

                    slice |= u64::from(cur_row) << row_shift;
                    prev_row = cur_row;
                    prev_left_edge = left_edge;
                }
            }
            occupied_voxels += u64::from(slice.count_ones());
            *slice_slot = slice;
            prev_slice = slice;
            prev_z_ne = 1;
        }
        if bricks.len() == bricks.capacity() {
            let grow = (brick_count - bricks.len()).min(bricks.capacity().max(4_096));
            bricks
                .try_reserve(grow)
                .map_err(|_| Error::AllocationLimitExceeded)?;
        }
        bricks.push(brick);
    }

    BinaryRansDecoder::from_parts(state, rem).finish()?;
    let occupied_voxels =
        u32::try_from(occupied_voxels).map_err(|_| Error::AllocationLimitExceeded)?;

    Ok(DecodedCompressed {
        coords,
        bricks,
        bbox_bricks,
        occupied_voxels,
        dense_lut,
        lookup,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_voxel_ctx(
        cur_slice: u64,
        prev_slice: u64,
        left_slice: u64,
        back_slice: u64,
        x: u32,
        y: u32,
    ) -> usize {
        let bit_idx = y * 8 + x;
        let left = if x > 0 {
            ((cur_slice >> (bit_idx - 1)) & 1) as usize
        } else {
            ((left_slice >> (y * 8 + 7)) & 1) as usize
        };
        let back = if y > 0 {
            ((cur_slice >> (bit_idx - 8)) & 1) as usize
        } else {
            ((back_slice >> (56 + x)) & 1) as usize
        };
        let below = ((prev_slice >> bit_idx) & 1) as usize;
        let diag_xy = if x > 0 && y > 0 {
            ((cur_slice >> (bit_idx - 9)) & 1) as usize
        } else if x > 0 {
            ((back_slice >> (56 + x - 1)) & 1) as usize
        } else if y > 0 {
            ((left_slice >> ((y - 1) * 8 + 7)) & 1) as usize
        } else {
            0
        };
        let below_adj = usize::from(
            (x > 0 && ((prev_slice >> (bit_idx - 1)) & 1) != 0)
                || (x < 7 && ((prev_slice >> (bit_idx + 1)) & 1) != 0)
                || (y > 0 && ((prev_slice >> (bit_idx - 8)) & 1) != 0)
                || (y < 7 && ((prev_slice >> (bit_idx + 8)) & 1) != 0),
        );
        left | (back << 1) | (below << 2) | (diag_xy << 3) | (below_adj << 4)
    }

    #[test]
    fn swar_encode_and_decode_contexts_match_v010_bit_exact() {
        let mut state = 0xCAFE_BABE_DEAD_BEEFu64;
        let mut next_u64 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };

        for _ in 0..64 {
            let slice = next_u64();
            let prev_slice = next_u64();
            let left_slice = next_u64();
            let back_slice = next_u64();

            // Verify encode SWAR bitmasks across all 64 positions.
            let left_col0 = (left_slice & COL7) >> 7;
            let m0 = ((slice << 1) & !COL0) | left_col0;
            let m1 = (slice << 8) | (back_slice >> 56);
            let m2 = prev_slice;
            let m3 = ((m1 << 1) & !COL0) | (left_col0 << 8);
            let m4 = compute_below_adj_mask(prev_slice);

            for y in 0..8u32 {
                for x in 0..8u32 {
                    let bit_idx = y * 8 + x;
                    let swar_ctx = (((m0 >> bit_idx) & 1)
                        | (((m1 >> bit_idx) & 1) << 1)
                        | (((m2 >> bit_idx) & 1) << 2)
                        | (((m3 >> bit_idx) & 1) << 3)
                        | (((m4 >> bit_idx) & 1) << 4)) as usize;
                    assert_eq!(
                        swar_ctx,
                        naive_voxel_ctx(slice, prev_slice, left_slice, back_slice, x, y),
                        "encode mismatch at ({x}, {y})"
                    );
                }
            }

            // Verify peeled decode context across all 64 positions.
            let below_adj_mask = compute_below_adj_mask(prev_slice);
            let mut prev_row = (back_slice >> 56) as u8;
            let mut prev_left_edge = 0u8;
            let mut partial_slice = 0u64;

            for y in 0..8u32 {
                let row_shift = y * 8;
                let below_row = ((prev_slice >> row_shift) & 0xFF) as u8;
                let below_adj_row = ((below_adj_mask >> row_shift) & 0xFF) as u8;
                let left_edge = ((left_slice >> (row_shift + 7)) & 1) as u8;

                let v_ctx0 = usize::from(left_edge)
                    | (usize::from(prev_row & 1) << 1)
                    | (usize::from(below_row & 1) << 2)
                    | (usize::from(prev_left_edge) << 3)
                    | (usize::from(below_adj_row & 1) << 4);
                assert_eq!(
                    v_ctx0,
                    naive_voxel_ctx(partial_slice, prev_slice, left_slice, back_slice, 0, y),
                    "decode mismatch at (0, {y})"
                );
                let bit0 = ((slice >> row_shift) & 1) != 0;
                let mut cur_row = u8::from(bit0);
                if bit0 {
                    partial_slice |= 1u64 << row_shift;
                }
                let mut left_bit = usize::from(bit0);
                let mut p_row = prev_row;
                let mut b_row = below_row >> 1;
                let mut ba_row = below_adj_row >> 1;

                for x in 1..8u32 {
                    let v_ctx = left_bit
                        | usize::from(p_row & 2)
                        | (usize::from(b_row & 1) << 2)
                        | (usize::from(p_row & 1) << 3)
                        | (usize::from(ba_row & 1) << 4);
                    assert_eq!(
                        v_ctx,
                        naive_voxel_ctx(partial_slice, prev_slice, left_slice, back_slice, x, y),
                        "decode mismatch at ({x}, {y})"
                    );
                    let bit = ((slice >> (row_shift + x)) & 1) != 0;
                    left_bit = usize::from(bit);
                    cur_row |= u8::from(bit) << x;
                    if bit {
                        partial_slice |= 1u64 << (row_shift + x);
                    }
                    p_row >>= 1;
                    b_row >>= 1;
                    ba_row >>= 1;
                }
                prev_row = cur_row;
                prev_left_edge = left_edge;
            }
            assert_eq!(partial_slice, slice);
        }
    }

    #[test]
    fn update_prob_matches_reference_update_exact() {
        for v in 8..=4088u32 {
            let d1 = ((4096 - v) >> 5).max(u32::from(v < 4088));
            let d0 = (v >> 5).max(u32::from(v > 8));
            let exp1 = (v + d1) as u16;
            let exp0 = (v - d0) as u16;
            assert_eq!(update_prob_0(v as u16), exp0, "next0 mismatch at v={v}");
            assert_eq!(update_prob_1(v as u16), exp1, "next1 mismatch at v={v}");
        }
    }

    #[test]
    fn svc1_empty_row_fast_path_and_isolated_voxel_roundtrip() {
        // Build enough sparse bricks so `ctx_v[0]` saturates to `8` AND `rem.len() >= 128`
        // while exercising empty-neighbor rows with isolated single voxels at every `x in 0..8`.
        let mut voxels = Vec::new();
        for b in 0..64i32 {
            // Put one isolated voxel in slice 0..8 at varying (x, y) to trigger both
            // all-zero empty-neighbor rows and rare bit==1 escapes at every x position.
            let bx = (b & 3) * 16;
            let by = ((b >> 2) & 3) * 16;
            let bz = (b >> 4) * 16;
            for z in 0..8i32 {
                let x = (b + z) & 7;
                let y = ((b * 3 + z) & 7).max(1);
                voxels.push([bx + x, by + y, bz + z]);
                // Add a dense tail chunk in alternating bricks so compressed stream > 256 bytes.
                if (b & 1) == 0 && z == 7 {
                    for dx in 0..4 {
                        for dy in 0..4 {
                            if ((dx + dy + b) & 1) == 0 {
                                voxels.push([bx + dx, by + dy, bz + z]);
                            }
                        }
                    }
                }
            }
        }
        let grid = SparseBrickGrid::from_voxels(&voxels, [0.0, 0.0, 0.0], 0.05).unwrap();
        let wire = encode_svc1(&grid, true).unwrap();
        assert!(wire.len() > 256, "expected stream > 256 B to hit fast path");
        let dec = decode_svc1(&wire).unwrap();
        assert_eq!(dec, grid);
    }

    #[test]
    fn svc1_compressed_roundtrip_sparse_hash_and_negative_coords() {
        let voxels = [
            [-800, -800, -800],
            [-792, -800, -800],
            [-800, -792, -800],
            [-800, -800, -792],
            [0, 0, 0],
            [8, 0, 0],
            [0, 8, 0],
            [0, 0, 8],
            [800, 800, 800],
        ];
        let grid = SparseBrickGrid::from_voxels(&voxels, [0.0, 0.0, 0.0], 0.05).unwrap();
        assert!(grid.dense_lut().is_none());
        let wire = encode_svc1(&grid, true).unwrap();
        let dec = decode_svc1(&wire).unwrap();
        assert_eq!(dec, grid);
    }

    #[test]
    fn checkpointed_encoder_matches_single_pass_bit_exact() {
        let mut voxels = Vec::new();
        for b in 0..45i32 {
            let bx = (b % 5) * 8;
            let by = ((b / 5) % 3) * 8;
            let bz = (b / 15) * 8;
            for k in 0..16i32 {
                let lx = (k * 3 + b) & 7;
                let ly = (k * 5 + b * 2) & 7;
                let lz = (k + b) & 7;
                voxels.push([bx + lx, by + ly, bz + lz]);
            }
        }
        let grid = SparseBrickGrid::from_voxels(&voxels, [0.0, 0.0, 0.0], 0.05).unwrap();
        assert!(grid.brick_count() >= 40);

        let mut single_pass = Vec::new();
        encode_compressed_payload_with_limit(&grid, &mut single_pass, usize::MAX, 4_096)
            .expect("single-pass encode");

        for chunk_bricks in [1usize, 3, 7, 16] {
            let mut checkpointed = Vec::new();
            encode_compressed_payload_with_limit(&grid, &mut checkpointed, 0, chunk_bricks)
                .expect("checkpointed encode");
            assert_eq!(
                checkpointed, single_pass,
                "checkpointed encoder diverged for chunk_bricks={chunk_bricks}"
            );
        }
    }
}
