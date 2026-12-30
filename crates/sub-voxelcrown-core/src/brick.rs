//! Exact 64-byte `8x8x8` bitmask voxel bricks and 3D Morton brick coordinates.
//!
//! Right-handed metric Z-up coordinate system (`+X` East, `+Y` North, `+Z` Up):
//! - Global integer voxel `(vx, vy, vz)` splits into:
//!   - Brick coordinate `(bx, by, bz) = (vx >> 3, vy >> 3, vz >> 3)`
//!   - Local coordinate `(lx, ly, lz) = (vx & 7, vy & 7, vz & 7)`
//! - Inside [`Brick64`]:
//!   - `word_idx = lz as usize` (`0..8`, horizontal Z-slice)
//!   - `bit_idx = (ly as u32) * 8 + (lx as u32)` (`0..64`)

use core::cmp::Ordering;

/// Edge length of a brick in voxels along each axis.
pub const BRICK_DIM: usize = 8;

/// Total voxel capacity of a single `8x8x8` brick (`512`).
pub const BRICK_VOXELS: usize = 512;

/// Raw size in bytes of a single [`Brick64`] (`64`).
pub const BRICK_BYTES: usize = 64;

/// Compact `8x8x8` bitmask voxel brick (`[u64; 8]`, exact 64 bytes, 8-byte aligned).
///
/// Each `u64` in `slices[lz]` represents one horizontal Z-slice (`lz in 0..8`),
/// with local voxel `(lx, ly, lz)` stored at bit `ly * 8 + lx`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Brick64 {
    /// Eight horizontal Z-slices, each a 64-bit `8x8` XY occupancy mask.
    pub slices: [u64; 8],
}

const _: () = assert!(core::mem::size_of::<Brick64>() == BRICK_BYTES);
const _: () = assert!(core::mem::align_of::<Brick64>() == 8);

impl Brick64 {
    /// All-empty brick (0 occupied voxels).
    pub const EMPTY: Self = Self { slices: [0u64; 8] };

    /// All-full brick (512 occupied voxels).
    pub const FULL: Self = Self {
        slices: [u64::MAX; 8],
    };

    /// Compute the bit index `0..64` within a Z-slice for local `(lx, ly)` in `0..8`.
    #[inline(always)]
    pub const fn bit_index(lx: u8, ly: u8) -> u32 {
        ((ly & 7) as u32) * 8 + ((lx & 7) as u32)
    }

    /// Return `true` if local voxel `(lx, ly, lz)` (each in `0..8`) is occupied.
    #[inline(always)]
    pub const fn is_occupied(&self, lx: u8, ly: u8, lz: u8) -> bool {
        let word = self.slices[(lz & 7) as usize];
        ((word >> Self::bit_index(lx, ly)) & 1) != 0
    }

    /// Mark local voxel `(lx, ly, lz)` (each in `0..8`) as occupied.
    #[inline(always)]
    pub fn set(&mut self, lx: u8, ly: u8, lz: u8) {
        self.slices[(lz & 7) as usize] |= 1u64 << Self::bit_index(lx, ly);
    }

    /// Mark local voxel `(lx, ly, lz)` (each in `0..8`) as empty.
    #[inline(always)]
    pub fn clear(&mut self, lx: u8, ly: u8, lz: u8) {
        self.slices[(lz & 7) as usize] &= !(1u64 << Self::bit_index(lx, ly));
    }

    /// Return `true` if horizontal Z-slice `lz` (`0..8`) contains no occupied voxels.
    #[inline(always)]
    pub const fn slice_is_empty(&self, lz: u8) -> bool {
        self.slices[(lz & 7) as usize] == 0
    }

    /// Return `true` if all 512 voxels in this brick are empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        (self.slices[0]
            | self.slices[1]
            | self.slices[2]
            | self.slices[3]
            | self.slices[4]
            | self.slices[5]
            | self.slices[6]
            | self.slices[7])
            == 0
    }

    /// Count occupied voxels in this brick using hardware `POPCNT` when available.
    #[inline]
    pub const fn count_occupied(&self) -> u32 {
        self.slices[0].count_ones()
            + self.slices[1].count_ones()
            + self.slices[2].count_ones()
            + self.slices[3].count_ones()
            + self.slices[4].count_ones()
            + self.slices[5].count_ones()
            + self.slices[6].count_ones()
            + self.slices[7].count_ones()
    }

    /// Serialize this brick into 64 little-endian bytes (`slices[0..8]`).
    #[inline]
    pub fn to_le_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        for (i, &w) in self.slices.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Deserialize a brick from 64 little-endian bytes (`slices[0..8]`).
    #[inline]
    pub fn from_le_bytes(bytes: &[u8; 64]) -> Self {
        let mut slices = [0u64; 8];
        for (i, slot) in slices.iter_mut().enumerate() {
            *slot = u64::from_le_bytes([
                bytes[i * 8],
                bytes[i * 8 + 1],
                bytes[i * 8 + 2],
                bytes[i * 8 + 3],
                bytes[i * 8 + 4],
                bytes[i * 8 + 5],
                bytes[i * 8 + 6],
                bytes[i * 8 + 7],
            ]);
        }
        Self { slices }
    }
}

/// Signed 3D brick coordinate `(bx, by, bz)` ordered by its injective 48-bit 3D Morton key.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BrickCoord {
    /// Brick X index (`vx >> 3`, East).
    pub x: i16,
    /// Brick Y index (`vy >> 3`, North).
    pub y: i16,
    /// Brick Z index (`vz >> 3`, Up).
    pub z: i16,
}

const _: () = assert!(core::mem::size_of::<BrickCoord>() == 6);

/// Spread the 16 bits of `n` into bit positions `0, 3, 6, ..., 45`.
#[inline(always)]
const fn part1by2(n: u16) -> u64 {
    let mut x = n as u64;
    x = (x | (x << 16)) & 0x0000_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x0000_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x0000_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x0000_2492_4924_9249;
    x
}

/// Compact bit positions `0, 3, 6, ..., 45` back into a 16-bit integer.
#[inline(always)]
const fn compact1by2(mut x: u64) -> u16 {
    x &= 0x0000_2492_4924_9249;
    x = (x | (x >> 2)) & 0x0000_0c30_c30c_30c3;
    x = (x | (x >> 4)) & 0x0000_00f0_0f00_f00f;
    x = (x | (x >> 8)) & 0x0000_0000_ff00_00ff;
    x = (x | (x >> 16)) & 0x0000_0000_0000_ffff;
    x as u16
}

/// Maximum valid 48-bit Morton key (`(1 << 48) - 1`).
pub const MAX_MORTON_KEY: u64 = (1u64 << 48) - 1;

impl BrickCoord {
    /// Create a new brick coordinate.
    #[inline(always)]
    pub const fn new(x: i16, y: i16, z: i16) -> Self {
        Self { x, y, z }
    }

    /// Return `[x, y, z]`.
    #[inline(always)]
    pub const fn to_array(self) -> [i16; 3] {
        [self.x, self.y, self.z]
    }

    /// Compute the injective 48-bit 3D Morton (Z-order) key for this coordinate.
    ///
    /// Signed coordinates are bias-mapped via `^ 0x8000` so `i16::MIN` maps to `0`
    /// and `i16::MAX` maps to `65535`, preserving signed spatial locality.
    #[inline(always)]
    pub const fn morton_key(self) -> u64 {
        let ux = (self.x as u16) ^ 0x8000;
        let uy = (self.y as u16) ^ 0x8000;
        let uz = (self.z as u16) ^ 0x8000;
        part1by2(ux) | (part1by2(uy) << 1) | (part1by2(uz) << 2)
    }

    /// Decode a 48-bit 3D Morton key back into a [`BrickCoord`].
    #[inline(always)]
    pub const fn from_morton_key(key: u64) -> Self {
        let ux = compact1by2(key);
        let uy = compact1by2(key >> 1);
        let uz = compact1by2(key >> 2);
        Self {
            x: (ux ^ 0x8000) as i16,
            y: (uy ^ 0x8000) as i16,
            z: (uz ^ 0x8000) as i16,
        }
    }
}

impl Ord for BrickCoord {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.morton_key().cmp(&other.morton_key())
    }
}

impl PartialOrd for BrickCoord {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Split global integer voxel `(vx, vy, vz)` into `(BrickCoord, lx, ly, lz)`.
#[inline(always)]
pub fn split_voxel_coord(vx: i32, vy: i32, vz: i32) -> Option<(BrickCoord, u8, u8, u8)> {
    let bx = i16::try_from(vx >> 3).ok()?;
    let by = i16::try_from(vy >> 3).ok()?;
    let bz = i16::try_from(vz >> 3).ok()?;
    Some((
        BrickCoord::new(bx, by, bz),
        (vx & 7) as u8,
        (vy & 7) as u8,
        (vz & 7) as u8,
    ))
}
