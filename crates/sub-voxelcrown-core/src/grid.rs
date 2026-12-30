//! Sparse `8x8x8` bitmask brick grid with Morton-ordered storage and O(1) DDA lookup.

use alloc::vec;
use alloc::vec::Vec;

use crate::brick::{split_voxel_coord, Brick64, BrickCoord};
use crate::error::Error;

const EMPTY_SLOT: u32 = u32::MAX;
const EMPTY_KEY: u64 = u64::MAX;
const MAX_DENSE_LUT: usize = 32_768;
const MAX_DIRECT_DENSE_BRICKS: usize = 4_096;

#[inline(always)]
const fn pack_coord_key(bx: i16, by: i16, bz: i16) -> u64 {
    (bx as u16 as u64) | ((by as u16 as u64) << 16) | ((bz as u16 as u64) << 32)
}

#[inline(always)]
const fn hash_packed_key(key: u64) -> usize {
    let h = (key ^ (key >> 27)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 32) as usize
}

/// Compact open-addressing hash table mapping `(bx, by, bz)` -> brick array index.
///
/// Uses parallel 8-byte-aligned `keys: Vec<u64>` and `vals: Vec<u32>` arrays so
/// probe loops compare a single packed `u64` key per cache-aligned slot without
/// loading `vals` until a match is found.
#[derive(Debug, Clone)]
pub(crate) struct BrickLookup {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
}

impl BrickLookup {
    pub(crate) fn empty() -> Self {
        Self {
            keys: Vec::new(),
            vals: Vec::new(),
            mask: 0,
        }
    }

    fn with_capacity_for(brick_count: usize) -> Self {
        if brick_count == 0 {
            return Self::empty();
        }
        let cap = (brick_count * 2).next_power_of_two().max(16);
        Self {
            keys: vec![EMPTY_KEY; cap],
            vals: vec![EMPTY_SLOT; cap],
            mask: cap - 1,
        }
    }

    pub(crate) fn from_coords(coords: &[BrickCoord]) -> Self {
        let mut table = Self::with_capacity_for(coords.len());
        for (idx, &c) in coords.iter().enumerate() {
            table.insert_unique_key(pack_coord_key(c.x, c.y, c.z), idx as u32);
        }
        table
    }

    #[inline]
    fn insert_unique_key(&mut self, key: u64, idx: u32) {
        let mut pos = hash_packed_key(key) & self.mask;
        loop {
            if self.keys[pos] == EMPTY_KEY {
                self.keys[pos] = key;
                self.vals[pos] = idx;
                return;
            }
            pos = (pos + 1) & self.mask;
        }
    }

    /// Find existing index for `coord`, or insert `next_idx` (growing table if load > 50%).
    #[inline]
    fn get_or_insert(&mut self, coord: BrickCoord, count: usize, next_idx: u32) -> (u32, bool) {
        if self.keys.is_empty() || (count + 1) * 2 > self.keys.len() {
            let new_cap = if self.keys.is_empty() {
                64
            } else {
                self.keys.len() * 2
            };
            let old_keys = core::mem::replace(&mut self.keys, vec![EMPTY_KEY; new_cap]);
            let old_vals = core::mem::replace(&mut self.vals, vec![EMPTY_SLOT; new_cap]);
            self.mask = new_cap - 1;
            for (k, v) in old_keys.into_iter().zip(old_vals) {
                if k != EMPTY_KEY {
                    self.insert_unique_key(k, v);
                }
            }
        }
        let key = pack_coord_key(coord.x, coord.y, coord.z);
        let mut pos = hash_packed_key(key) & self.mask;
        loop {
            let k = self.keys[pos];
            if k == key {
                return (self.vals[pos], false);
            }
            if k == EMPTY_KEY {
                self.keys[pos] = key;
                self.vals[pos] = next_idx;
                return (next_idx, true);
            }
            pos = (pos + 1) & self.mask;
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, bx: i16, by: i16, bz: i16) -> Option<u32> {
        if self.keys.is_empty() {
            return None;
        }
        let key = pack_coord_key(bx, by, bz);
        let mut pos = hash_packed_key(key) & self.mask;
        loop {
            let k = self.keys[pos];
            if k == key {
                return Some(self.vals[pos]);
            }
            if k == EMPTY_KEY {
                return None;
            }
            pos = (pos + 1) & self.mask;
        }
    }
}

/// Dense L1-friendly 3D brick-index LUT retained inside [`SparseBrickGrid`] when the
/// brick bounding box fits within [`MAX_DENSE_LUT`] (`32_768`) slots.
#[derive(Debug, Clone)]
pub(crate) struct DenseBrickLut {
    slots: Vec<u32>,
    occ_bits: Vec<u64>,
    macro_bits: Vec<u64>,
    min_b: [i16; 3],
    dims: [usize; 3],
    macro_dims: [usize; 3],
    stride_y: usize,
    stride_z: usize,
}

#[inline(always)]
const fn compute_macro_dims(dims: [usize; 3]) -> [usize; 3] {
    [dims[0].div_ceil(2), dims[1].div_ceil(2), dims[2].div_ceil(2)]
}

#[inline(always)]
fn set_occ_and_macro_bits(
    occ_bits: &mut [u64],
    macro_bits: &mut [u64],
    slot: usize,
    o: [usize; 3],
    macro_strides: [usize; 2],
) {
    occ_bits[slot >> 6] |= 1u64 << (slot & 63);
    let midx = (o[2] >> 1) * macro_strides[1] + (o[1] >> 1) * macro_strides[0] + (o[0] >> 1);
    macro_bits[midx >> 6] |= 1u64 << (midx & 63);
}

impl DenseBrickLut {
    fn from_parts(
        slots: Vec<u32>,
        occ_bits: Vec<u64>,
        macro_bits: Vec<u64>,
        min_b: [i16; 3],
        dims: [usize; 3],
        macro_dims: [usize; 3],
    ) -> Self {
        let stride_y = dims[0];
        let stride_z = dims[0] * dims[1];
        debug_assert_eq!(slots.len(), stride_z * dims[2]);
        debug_assert_eq!(occ_bits.len(), slots.len().div_ceil(64));
        debug_assert_eq!(
            macro_bits.len(),
            (macro_dims[0] * macro_dims[1] * macro_dims[2]).div_ceil(64)
        );
        Self {
            slots,
            occ_bits,
            macro_bits,
            min_b,
            dims,
            macro_dims,
            stride_y,
            stride_z,
        }
    }

    fn from_raw_slots_and_coords(
        slots: Vec<u32>,
        min_b: [i16; 3],
        dims: [usize; 3],
        coords: &[BrickCoord],
    ) -> Self {
        let stride_y = dims[0];
        let stride_z = dims[0] * dims[1];
        let lut_len = stride_z * dims[2];
        debug_assert_eq!(slots.len(), lut_len);
        let macro_dims = compute_macro_dims(dims);
        let macro_stride_y = macro_dims[0];
        let macro_stride_z = macro_dims[0] * macro_dims[1];
        let mut occ_bits = vec![0u64; lut_len.div_ceil(64)];
        let mut macro_bits = vec![0u64; (macro_stride_z * macro_dims[2]).div_ceil(64)];
        let min_x = i32::from(min_b[0]);
        let min_y = i32::from(min_b[1]);
        let min_z = i32::from(min_b[2]);
        for &c in coords {
            let ox = (i32::from(c.x) - min_x) as usize;
            let oy = (i32::from(c.y) - min_y) as usize;
            let oz = (i32::from(c.z) - min_z) as usize;
            let slot = oz * stride_z + oy * stride_y + ox;
            set_occ_and_macro_bits(
                &mut occ_bits,
                &mut macro_bits,
                slot,
                [ox, oy, oz],
                [macro_stride_y, macro_stride_z],
            );
        }
        Self {
            slots,
            occ_bits,
            macro_bits,
            min_b,
            dims,
            macro_dims,
            stride_y,
            stride_z,
        }
    }

    pub(crate) fn try_from_bbox_and_coords(bbox: [i16; 6], coords: &[BrickCoord]) -> Option<Self> {
        if coords.is_empty() {
            return None;
        }
        let dx = (i32::from(bbox[3]) - i32::from(bbox[0]) + 1) as usize;
        let dy = (i32::from(bbox[4]) - i32::from(bbox[1]) + 1) as usize;
        let dz = (i32::from(bbox[5]) - i32::from(bbox[2]) + 1) as usize;
        let lut_len = dx.checked_mul(dy)?.checked_mul(dz)?;
        if lut_len > MAX_DENSE_LUT || (lut_len > 4096 && lut_len > coords.len().saturating_mul(32))
        {
            return None;
        }
        let mut slots = vec![EMPTY_SLOT; lut_len];
        let macro_dims = compute_macro_dims([dx, dy, dz]);
        let macro_stride_y = macro_dims[0];
        let macro_stride_z = macro_dims[0] * macro_dims[1];
        let mut occ_bits = vec![0u64; lut_len.div_ceil(64)];
        let mut macro_bits = vec![0u64; (macro_stride_z * macro_dims[2]).div_ceil(64)];
        let min_x = i32::from(bbox[0]);
        let min_y = i32::from(bbox[1]);
        let min_z = i32::from(bbox[2]);
        let stride_y = dx;
        let stride_z = dx * dy;
        for (idx, &c) in coords.iter().enumerate() {
            let ox = (i32::from(c.x) - min_x) as usize;
            let oy = (i32::from(c.y) - min_y) as usize;
            let oz = (i32::from(c.z) - min_z) as usize;
            let slot = oz * stride_z + oy * stride_y + ox;
            slots[slot] = idx as u32;
            set_occ_and_macro_bits(
                &mut occ_bits,
                &mut macro_bits,
                slot,
                [ox, oy, oz],
                [macro_stride_y, macro_stride_z],
            );
        }
        Some(Self {
            slots,
            occ_bits,
            macro_bits,
            min_b: [bbox[0], bbox[1], bbox[2]],
            dims: [dx, dy, dz],
            macro_dims,
            stride_y,
            stride_z,
        })
    }

    #[inline(always)]
    pub(crate) fn get(&self, bx: i16, by: i16, bz: i16) -> Option<u32> {
        let dx = (i32::from(bx) - i32::from(self.min_b[0])) as usize;
        let dy = (i32::from(by) - i32::from(self.min_b[1])) as usize;
        let dz = (i32::from(bz) - i32::from(self.min_b[2])) as usize;
        if dx < self.dims[0] && dy < self.dims[1] && dz < self.dims[2] {
            let idx = self.slots[dz * self.stride_z + dy * self.stride_y + dx];
            if idx != EMPTY_SLOT {
                return Some(idx);
            }
        }
        None
    }

    fn remap_sorted(&mut self, sorted_coords: &[BrickCoord]) {
        let min_x = i32::from(self.min_b[0]);
        let min_y = i32::from(self.min_b[1]);
        let min_z = i32::from(self.min_b[2]);
        let stride_y = self.stride_y;
        let stride_z = self.stride_z;
        for (new_idx, &c) in sorted_coords.iter().enumerate() {
            let ox = (i32::from(c.x) - min_x) as usize;
            let oy = (i32::from(c.y) - min_y) as usize;
            let oz = (i32::from(c.z) - min_z) as usize;
            self.slots[oz * stride_z + oy * stride_y + ox] = new_idx as u32;
        }
    }
}

/// Borrowed view of the dense 3D brick-index LUT for zero-branch linear DDA stepping.
///
/// Layout: `slots[((bz - min_b[2]) * dims[1] + (by - min_b[1])) * dims[0] + (bx - min_b[0])]`.
/// Empty brick slots hold [`DenseLutRef::EMPTY`] (`u32::MAX`).
///
/// `occ_bits` stores 1 bit per linear slot (`(occ_bits[idx >> 6] >> (idx & 63)) & 1 != 0` iff
/// `slots[idx] != EMPTY`). `macro_bits` stores 1 bit per `2x2x2` super-brick cell in
/// `macro_dims = [dims[0].div_ceil(2), dims[1].div_ceil(2), dims[2].div_ceil(2)]` using linear
/// index `(mz * macro_dims[1] + my) * macro_dims[0] + mx`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DenseLutRef<'a> {
    pub slots: &'a [u32],
    pub occ_bits: &'a [u64],
    pub macro_bits: &'a [u64],
    pub min_b: [i16; 3],
    pub dims: [usize; 3],
    pub macro_dims: [usize; 3],
}

#[allow(dead_code)]
impl DenseLutRef<'_> {
    pub(crate) const EMPTY: u32 = EMPTY_SLOT;

    /// Return `true` iff linear brick slot `lut_idx` is occupied.
    #[inline(always)]
    pub(crate) fn is_slot_occupied(&self, lut_idx: usize) -> bool {
        ((self.occ_bits[lut_idx >> 6] >> (lut_idx & 63)) & 1) != 0
    }

    /// Return `true` iff `2x2x2` macro-brick `(mx, my, mz)` contains at least one occupied brick.
    #[inline(always)]
    pub(crate) fn is_macro_occupied(&self, mx: usize, my: usize, mz: usize) -> bool {
        let midx = (mz * self.macro_dims[1] + my) * self.macro_dims[0] + mx;
        ((self.macro_bits[midx >> 6] >> (midx & 63)) & 1) != 0
    }
}

#[cold]
#[inline(never)]
fn alloc_brick_slot(
    lut: &mut [u32],
    slot: usize,
    bx: usize,
    by: usize,
    bz: usize,
    raw_coords: &mut Vec<BrickCoord>,
    raw_bricks: &mut Vec<Brick64>,
) -> u32 {
    let idx = raw_bricks.len() as u32;
    lut[slot] = idx;
    raw_coords.push(BrickCoord::new(bx as i16, by as i16, bz as i16));
    raw_bricks.push(Brick64::EMPTY);
    idx
}

/// Sparse `8x8x8` bitmask voxel grid stored in Morton-sorted brick order.
///
/// Coordinates follow right-handed metric Z-up (`+X` East, `+Y` North, `+Z` Up).
/// Brick buffers are stored contiguously as `Vec<Brick64>` (`64 bytes/brick`)
/// for zero-copy export and cache-friendly DDA traversal.
#[derive(Debug, Clone)]
pub struct SparseBrickGrid {
    voxel_size_m: f32,
    inv_voxel_size: f32,
    origin_xyz_m: [f32; 3],
    occupied_voxels: u32,
    bbox_bricks: [i16; 6],
    coords: Vec<BrickCoord>,
    index: Vec<(BrickCoord, u32)>,
    bricks: Vec<Brick64>,
    dense_lut: Option<DenseBrickLut>,
    lookup: BrickLookup,
}

impl PartialEq for SparseBrickGrid {
    fn eq(&self, other: &Self) -> bool {
        self.voxel_size_m.to_bits() == other.voxel_size_m.to_bits()
            && self.origin_xyz_m[0].to_bits() == other.origin_xyz_m[0].to_bits()
            && self.origin_xyz_m[1].to_bits() == other.origin_xyz_m[1].to_bits()
            && self.origin_xyz_m[2].to_bits() == other.origin_xyz_m[2].to_bits()
            && self.occupied_voxels == other.occupied_voxels
            && self.bbox_bricks == other.bbox_bricks
            && self.coords == other.coords
            && self.bricks == other.bricks
    }
}

impl SparseBrickGrid {
    /// Construct an empty grid with explicit origin and voxel edge length in metres.
    pub fn empty(origin_xyz_m: [f32; 3], voxel_size_m: f32) -> Result<Self, Error> {
        validate_header_params(origin_xyz_m, voxel_size_m)?;
        Ok(Self {
            voxel_size_m,
            inv_voxel_size: 1.0 / voxel_size_m,
            origin_xyz_m,
            occupied_voxels: 0,
            bbox_bricks: [0i16; 6],
            coords: Vec::new(),
            index: Vec::new(),
            bricks: Vec::new(),
            dense_lut: None,
            lookup: BrickLookup::empty(),
        })
    }

    /// Voxelize a slice of 3D metric points (`[x, y, z]` in metres), placing the grid
    /// origin at the component-wise minimum point (or `[0.0, 0.0, 0.0]` if empty).
    pub fn from_points(points: &[[f32; 3]], voxel_size_m: f32) -> Result<Self, Error> {
        if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
            return Err(Error::InvalidVoxelSize);
        }
        if points.is_empty() {
            return Self::empty([0.0, 0.0, 0.0], voxel_size_m);
        }

        let Some(([min_x, min_y, min_z], [max_x, max_y, max_z])) =
            crate::simd::minmax_bounds_f32(points)
        else {
            return Err(Error::NonFinitePoint);
        };

        let origin_xyz_m = [min_x, min_y, min_z];
        let inv = 1.0_f64 / f64::from(voxel_size_m);
        let ox = f64::from(min_x);
        let oy = f64::from(min_y);
        let oz = f64::from(min_z);

        let max_vx = floor_to_i32((f64::from(max_x) - ox) * inv)?;
        let max_vy = floor_to_i32((f64::from(max_y) - oy) * inv)?;
        let max_vz = floor_to_i32((f64::from(max_z) - oz) * inv)?;

        let nbx = ((max_vx >> 3) + 1) as usize;
        let nby = ((max_vy >> 3) + 1) as usize;
        let nbz = ((max_vz >> 3) + 1) as usize;

        // Tier 1: single-tree L1-resident direct dense brick grid (<= 8x8x8 bricks).
        // Zero LUT indirection, zero branches/pushes in the point loop, and direct
        // Morton-order extraction without sorting.
        if nbx <= 8 && nby <= 8 && nbz <= 8 {
            return Self::from_points_small_dense(
                points,
                origin_xyz_m,
                voxel_size_m,
                ox,
                oy,
                oz,
                inv,
                nbx,
                nby,
                nbz,
            );
        }

        if let Some(lut_len) = nbx
            .checked_mul(nby)
            .and_then(|xy| xy.checked_mul(nbz))
            .filter(|&len| len <= MAX_DENSE_LUT)
        {
            // Tier 2: L2-resident direct dense brick scatter (<= 4,096 brick slots).
            // Eliminates per-point LUT lookup, EMPTY_SLOT branching, and raw_bricks reallocs.
            if lut_len <= MAX_DIRECT_DENSE_BRICKS {
                return Self::from_points_medium_dense(
                    points,
                    origin_xyz_m,
                    voxel_size_m,
                    ox,
                    oy,
                    oz,
                    inv,
                    nbx,
                    nby,
                    nbz,
                    lut_len,
                );
            }

            // Tier 3: sparse dense-LUT path (4,097..=32,768 brick slots).
            let stride_z = nbx * nby;
            let mut lut = vec![EMPTY_SLOT; lut_len];
            let mut raw_coords: Vec<BrickCoord> = Vec::with_capacity(lut_len.min(512));
            let mut raw_bricks: Vec<Brick64> = Vec::with_capacity(lut_len.min(512));

            let mut vxs = [0u32; 64];
            let mut vys = [0u32; 64];
            let mut vzs = [0u32; 64];
            for chunk in points.chunks(64) {
                let len = chunk.len();
                crate::simd::quantize_batch_f64_nonneg(
                    chunk,
                    [ox, oy, oz],
                    inv,
                    &mut vxs[..len],
                    &mut vys[..len],
                    &mut vzs[..len],
                );
                for k in 0..len {
                    let vx = vxs[k];
                    let vy = vys[k];
                    let vz = vzs[k];
                    let bx = (vx >> 3) as usize;
                    let by = (vy >> 3) as usize;
                    let bz = (vz >> 3) as usize;
                    let slot = bz * stride_z + by * nbx + bx;
                    let mut idx = lut[slot];
                    if idx == EMPTY_SLOT {
                        idx = alloc_brick_slot(
                            &mut lut,
                            slot,
                            bx,
                            by,
                            bz,
                            &mut raw_coords,
                            &mut raw_bricks,
                        );
                    }
                    raw_bricks[idx as usize].slices[(vz & 7) as usize] |=
                        1u64 << (((vy & 7) << 3) | (vx & 7));
                }
            }
            let dense_lut = DenseBrickLut::from_raw_slots_and_coords(
                lut,
                [0, 0, 0],
                [nbx, nby, nbz],
                &raw_coords,
            );
            return Self::finalize_unsorted(
                origin_xyz_m,
                voxel_size_m,
                raw_coords,
                raw_bricks,
                Some(dense_lut),
            );
        }

        Self::from_points_with_origin(points, origin_xyz_m, voxel_size_m)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_points_small_dense(
        points: &[[f32; 3]],
        origin_xyz_m: [f32; 3],
        voxel_size_m: f32,
        ox: f64,
        oy: f64,
        oz: f64,
        inv: f64,
        nbx: usize,
        nby: usize,
        nbz: usize,
    ) -> Result<Self, Error> {
        let bx_p2 = nbx.next_power_of_two();
        let by_p2 = nby.next_power_of_two();
        let bz_p2 = nbz.next_power_of_two();
        let shift_y = bx_p2.trailing_zeros();
        let shift_z = shift_y + by_p2.trailing_zeros();
        let cap = bx_p2 * by_p2 * bz_p2;

        let mut dense = vec![Brick64::EMPTY; cap];
        crate::simd::scatter_small_dense_f64(
            points,
            [ox, oy, oz],
            inv,
            shift_y,
            shift_z,
            &mut dense[..cap],
        );

        let max_dim = nbx.max(nby).max(nbz);
        let morton_limit: usize = if max_dim <= 2 {
            8
        } else if max_dim <= 4 {
            64
        } else {
            512
        };

        let lut_len = nbx * nby * nbz;
        let stride_z = nbx * nby;
        let macro_dims = compute_macro_dims([nbx, nby, nbz]);
        let macro_stride_y = macro_dims[0];
        let macro_stride_z = macro_dims[0] * macro_dims[1];
        let mut lut = vec![EMPTY_SLOT; lut_len];
        let mut occ_bits = vec![0u64; lut_len.div_ceil(64)];
        let mut macro_bits = vec![0u64; (macro_stride_z * macro_dims[2]).div_ceil(64)];
        let mut coords = Vec::with_capacity(lut_len);
        let mut index = Vec::with_capacity(lut_len);
        let mut bricks = Vec::with_capacity(lut_len);
        let mut min_bx = i16::MAX;
        let mut min_by = i16::MAX;
        let mut min_bz = i16::MAX;
        let mut max_bx = i16::MIN;
        let mut max_by = i16::MIN;
        let mut max_bz = i16::MIN;
        let mut occupied_voxels = 0u64;

        for m in 0..morton_limit {
            let bx = (m & 1) | ((m >> 2) & 2) | ((m >> 4) & 4);
            let by = ((m >> 1) & 1) | ((m >> 3) & 2) | ((m >> 5) & 4);
            let bz = ((m >> 2) & 1) | ((m >> 4) & 2) | ((m >> 6) & 4);
            if bx >= nbx || by >= nby || bz >= nbz {
                continue;
            }
            let b = dense[(bz << shift_z) | (by << shift_y) | bx];
            if b.is_empty() {
                continue;
            }
            let new_idx = bricks.len() as u32;
            let c = BrickCoord::new(bx as i16, by as i16, bz as i16);
            let slot = bz * stride_z + by * nbx + bx;
            lut[slot] = new_idx;
            set_occ_and_macro_bits(
                &mut occ_bits,
                &mut macro_bits,
                slot,
                [bx, by, bz],
                [macro_stride_y, macro_stride_z],
            );
            if c.x < min_bx {
                min_bx = c.x;
            }
            if c.y < min_by {
                min_by = c.y;
            }
            if c.z < min_bz {
                min_bz = c.z;
            }
            if c.x > max_bx {
                max_bx = c.x;
            }
            if c.y > max_by {
                max_by = c.y;
            }
            if c.z > max_bz {
                max_bz = c.z;
            }
            occupied_voxels += u64::from(b.count_occupied());
            coords.push(c);
            index.push((c, new_idx));
            bricks.push(b);
        }

        let occupied_voxels =
            u32::try_from(occupied_voxels).map_err(|_| Error::AllocationLimitExceeded)?;
        let bbox_bricks = [min_bx, min_by, min_bz, max_bx, max_by, max_bz];
        let dense_lut = DenseBrickLut::from_parts(
            lut,
            occ_bits,
            macro_bits,
            [0, 0, 0],
            [nbx, nby, nbz],
            macro_dims,
        );
        Ok(Self::from_sorted_unchecked(
            origin_xyz_m,
            voxel_size_m,
            coords,
            index,
            bricks,
            bbox_bricks,
            occupied_voxels,
            Some(dense_lut),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn from_points_medium_dense(
        points: &[[f32; 3]],
        origin_xyz_m: [f32; 3],
        voxel_size_m: f32,
        ox: f64,
        oy: f64,
        oz: f64,
        inv: f64,
        nbx: usize,
        nby: usize,
        nbz: usize,
        lut_len: usize,
    ) -> Result<Self, Error> {
        let stride_z = nbx * nby;
        let mut dense = vec![Brick64::EMPTY; lut_len];
        crate::simd::scatter_medium_dense_f64(
            points,
            [ox, oy, oz],
            inv,
            nbx,
            stride_z,
            &mut dense[..lut_len],
        );

        let mut order: Vec<(u64, u32)> = Vec::with_capacity(lut_len / 2);
        let mut slot = 0usize;
        for bz in 0..nbz {
            for by in 0..nby {
                for bx in 0..nbx {
                    if !dense[slot].is_empty() {
                        let key =
                            BrickCoord::new(bx as i16, by as i16, bz as i16).morton_key();
                        order.push((key, slot as u32));
                    }
                    slot += 1;
                }
            }
        }
        sort_morton_order(&mut order);

        let n = order.len();
        let macro_dims = compute_macro_dims([nbx, nby, nbz]);
        let macro_stride_y = macro_dims[0];
        let macro_stride_z = macro_dims[0] * macro_dims[1];
        let mut lut = vec![EMPTY_SLOT; lut_len];
        let mut occ_bits = vec![0u64; lut_len.div_ceil(64)];
        let mut macro_bits = vec![0u64; (macro_stride_z * macro_dims[2]).div_ceil(64)];
        let mut coords = Vec::with_capacity(n);
        let mut index = Vec::with_capacity(n);
        let mut bricks = Vec::with_capacity(n);
        let mut min_bx = i16::MAX;
        let mut min_by = i16::MAX;
        let mut min_bz = i16::MAX;
        let mut max_bx = i16::MIN;
        let mut max_by = i16::MIN;
        let mut max_bz = i16::MIN;
        let mut occupied_voxels = 0u64;

        for (new_idx, &(key, dense_slot)) in order.iter().enumerate() {
            let c = BrickCoord::from_morton_key(key);
            let b = dense[dense_slot as usize];
            let slot = dense_slot as usize;
            lut[slot] = new_idx as u32;
            set_occ_and_macro_bits(
                &mut occ_bits,
                &mut macro_bits,
                slot,
                [c.x as usize, c.y as usize, c.z as usize],
                [macro_stride_y, macro_stride_z],
            );
            if c.x < min_bx {
                min_bx = c.x;
            }
            if c.y < min_by {
                min_by = c.y;
            }
            if c.z < min_bz {
                min_bz = c.z;
            }
            if c.x > max_bx {
                max_bx = c.x;
            }
            if c.y > max_by {
                max_by = c.y;
            }
            if c.z > max_bz {
                max_bz = c.z;
            }
            occupied_voxels += u64::from(b.count_occupied());
            coords.push(c);
            index.push((c, new_idx as u32));
            bricks.push(b);
        }

        let occupied_voxels =
            u32::try_from(occupied_voxels).map_err(|_| Error::AllocationLimitExceeded)?;
        let bbox_bricks = [min_bx, min_by, min_bz, max_bx, max_by, max_bz];
        let dense_lut = DenseBrickLut::from_parts(
            lut,
            occ_bits,
            macro_bits,
            [0, 0, 0],
            [nbx, nby, nbz],
            macro_dims,
        );
        Ok(Self::from_sorted_unchecked(
            origin_xyz_m,
            voxel_size_m,
            coords,
            index,
            bricks,
            bbox_bricks,
            occupied_voxels,
            Some(dense_lut),
        ))
    }

    /// Voxelize 3D metric points relative to an explicit grid origin.
    pub fn from_points_with_origin(
        points: &[[f32; 3]],
        origin_xyz_m: [f32; 3],
        voxel_size_m: f32,
    ) -> Result<Self, Error> {
        validate_header_params(origin_xyz_m, voxel_size_m)?;
        if points.is_empty() {
            return Self::empty(origin_xyz_m, voxel_size_m);
        }

        let inv = 1.0_f64 / f64::from(voxel_size_m);
        let ox = f64::from(origin_xyz_m[0]);
        let oy = f64::from(origin_xyz_m[1]);
        let oz = f64::from(origin_xyz_m[2]);

        let mut raw_coords: Vec<BrickCoord> = Vec::new();
        let mut raw_bricks: Vec<Brick64> = Vec::new();
        let mut lookup = BrickLookup::with_capacity_for((points.len() / 64).max(16));
        let mut last_coord = BrickCoord::new(i16::MIN, i16::MIN, i16::MIN);
        let mut last_idx = EMPTY_SLOT;

        for p in points {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(Error::NonFinitePoint);
            }
            let vx = floor_to_i32((f64::from(p[0]) - ox) * inv)?;
            let vy = floor_to_i32((f64::from(p[1]) - oy) * inv)?;
            let vz = floor_to_i32((f64::from(p[2]) - oz) * inv)?;
            let (coord, lx, ly, lz) =
                split_voxel_coord(vx, vy, vz).ok_or(Error::CoordinateOutOfRange)?;

            let idx = if last_idx != EMPTY_SLOT && coord == last_coord {
                last_idx
            } else {
                let next_idx = raw_bricks.len() as u32;
                let (found, inserted) = lookup.get_or_insert(coord, raw_bricks.len(), next_idx);
                if inserted {
                    raw_coords.push(coord);
                    raw_bricks.push(Brick64::EMPTY);
                }
                last_coord = coord;
                last_idx = found;
                found
            };
            raw_bricks[idx as usize].set(lx, ly, lz);
        }

        Self::finalize_unsorted(origin_xyz_m, voxel_size_m, raw_coords, raw_bricks, None)
    }

    /// Build a sparse brick grid directly from global integer voxel coordinates `[vx, vy, vz]`.
    pub fn from_voxels(
        voxels: &[[i32; 3]],
        origin_xyz_m: [f32; 3],
        voxel_size_m: f32,
    ) -> Result<Self, Error> {
        validate_header_params(origin_xyz_m, voxel_size_m)?;
        if voxels.is_empty() {
            return Self::empty(origin_xyz_m, voxel_size_m);
        }

        let mut raw_coords: Vec<BrickCoord> = Vec::new();
        let mut raw_bricks: Vec<Brick64> = Vec::new();
        let mut lookup = BrickLookup::with_capacity_for((voxels.len() / 32).max(16));

        for &[vx, vy, vz] in voxels {
            let (coord, lx, ly, lz) =
                split_voxel_coord(vx, vy, vz).ok_or(Error::CoordinateOutOfRange)?;
            let next_idx = raw_bricks.len() as u32;
            let (idx, inserted) = lookup.get_or_insert(coord, raw_bricks.len(), next_idx);
            if inserted {
                raw_coords.push(coord);
                raw_bricks.push(Brick64::EMPTY);
            }
            raw_bricks[idx as usize].set(lx, ly, lz);
        }

        Self::finalize_unsorted(origin_xyz_m, voxel_size_m, raw_coords, raw_bricks, None)
    }

    /// Construct a grid from pre-sorted Morton-ordered brick coordinates and masks.
    ///
    /// Rejects mismatched lengths or unsorted/duplicate coordinates.
    pub fn from_sorted_bricks(
        origin_xyz_m: [f32; 3],
        voxel_size_m: f32,
        coords: Vec<BrickCoord>,
        bricks: Vec<Brick64>,
    ) -> Result<Self, Error> {
        validate_header_params(origin_xyz_m, voxel_size_m)?;
        if coords.len() != bricks.len() {
            return Err(Error::InvalidParameter("coords and bricks length mismatch"));
        }
        if coords.is_empty() {
            return Self::empty(origin_xyz_m, voxel_size_m);
        }

        let mut prev_key: Option<u64> = None;
        let mut min_x = i16::MAX;
        let mut min_y = i16::MAX;
        let mut min_z = i16::MAX;
        let mut max_x = i16::MIN;
        let mut max_y = i16::MIN;
        let mut max_z = i16::MIN;
        let mut occupied_voxels = 0u64;

        let mut index = Vec::with_capacity(coords.len());
        for (i, (&c, b)) in coords.iter().zip(bricks.iter()).enumerate() {
            let key = c.morton_key();
            if let Some(pk) = prev_key {
                if key <= pk {
                    return Err(Error::UnsortedOrDuplicateBricks);
                }
            }
            prev_key = Some(key);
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
            occupied_voxels += u64::from(b.count_occupied());
            index.push((c, i as u32));
        }

        let occupied_voxels =
            u32::try_from(occupied_voxels).map_err(|_| Error::AllocationLimitExceeded)?;
        let bbox_bricks = [min_x, min_y, min_z, max_x, max_y, max_z];
        Ok(Self::from_sorted_unchecked(
            origin_xyz_m,
            voxel_size_m,
            coords,
            index,
            bricks,
            bbox_bricks,
            occupied_voxels,
            None,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn from_sorted_unchecked(
        origin_xyz_m: [f32; 3],
        voxel_size_m: f32,
        coords: Vec<BrickCoord>,
        index: Vec<(BrickCoord, u32)>,
        bricks: Vec<Brick64>,
        bbox_bricks: [i16; 6],
        occupied_voxels: u32,
        dense_lut: Option<DenseBrickLut>,
    ) -> Self {
        let dense_lut =
            dense_lut.or_else(|| DenseBrickLut::try_from_bbox_and_coords(bbox_bricks, &coords));
        let lookup = if dense_lut.is_some() {
            BrickLookup::empty()
        } else {
            BrickLookup::from_coords(&coords)
        };

        Self {
            voxel_size_m,
            inv_voxel_size: 1.0 / voxel_size_m,
            origin_xyz_m,
            occupied_voxels,
            bbox_bricks,
            coords,
            index,
            bricks,
            dense_lut,
            lookup,
        }
    }

    /// Internal constructor used by the validated `SVC1` compressed decoder when
    /// coordinates, bounding box, occupancy, and lookup tables are already verified.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_decoded_parts(
        origin_xyz_m: [f32; 3],
        voxel_size_m: f32,
        coords: Vec<BrickCoord>,
        bricks: Vec<Brick64>,
        bbox_bricks: [i16; 6],
        occupied_voxels: u32,
        dense_lut: Option<DenseBrickLut>,
        lookup: BrickLookup,
    ) -> Self {
        let mut index = Vec::with_capacity(coords.len());
        for (i, &c) in coords.iter().enumerate() {
            index.push((c, i as u32));
        }
        Self {
            voxel_size_m,
            inv_voxel_size: 1.0 / voxel_size_m,
            origin_xyz_m,
            occupied_voxels,
            bbox_bricks,
            coords,
            index,
            bricks,
            dense_lut,
            lookup,
        }
    }

    fn finalize_unsorted(
        origin_xyz_m: [f32; 3],
        voxel_size_m: f32,
        raw_coords: Vec<BrickCoord>,
        raw_bricks: Vec<Brick64>,
        mut dense_lut: Option<DenseBrickLut>,
    ) -> Result<Self, Error> {
        let n = raw_coords.len();
        if n == 0 {
            return Self::empty(origin_xyz_m, voxel_size_m);
        }

        let mut order: Vec<(u64, u32)> = Vec::with_capacity(n);
        for (i, &c) in raw_coords.iter().enumerate() {
            order.push((c.morton_key(), i as u32));
        }
        sort_morton_order(&mut order);

        let mut coords = Vec::with_capacity(n);
        let mut index = Vec::with_capacity(n);
        let mut bricks = Vec::with_capacity(n);
        let mut min_x = i16::MAX;
        let mut min_y = i16::MAX;
        let mut min_z = i16::MAX;
        let mut max_x = i16::MIN;
        let mut max_y = i16::MIN;
        let mut max_z = i16::MIN;
        let mut occupied_voxels = 0u64;

        for (new_idx, &(_, old_idx)) in order.iter().enumerate() {
            let c = raw_coords[old_idx as usize];
            let b = raw_bricks[old_idx as usize];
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
            occupied_voxels += u64::from(b.count_occupied());
            coords.push(c);
            index.push((c, new_idx as u32));
            bricks.push(b);
        }

        let occupied_voxels =
            u32::try_from(occupied_voxels).map_err(|_| Error::AllocationLimitExceeded)?;
        let bbox_bricks = [min_x, min_y, min_z, max_x, max_y, max_z];

        if let Some(ref mut dense) = dense_lut {
            dense.remap_sorted(&coords);
        }

        Ok(Self::from_sorted_unchecked(
            origin_xyz_m,
            voxel_size_m,
            coords,
            index,
            bricks,
            bbox_bricks,
            occupied_voxels,
            dense_lut,
        ))
    }

    /// Borrowed view of the retained dense 3D brick LUT when active.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn dense_lut(&self) -> Option<DenseLutRef<'_>> {
        self.dense_lut.as_ref().map(|d| DenseLutRef {
            slots: &d.slots,
            occ_bits: &d.occ_bits,
            macro_bits: &d.macro_bits,
            min_b: d.min_b,
            dims: d.dims,
            macro_dims: d.macro_dims,
        })
    }

    /// Zero-copy slice of contiguous 64-byte `8x8x8` bitmask bricks (Morton-ordered).
    #[inline]
    pub fn bricks(&self) -> &[Brick64] {
        &self.bricks
    }

    /// Morton-sorted brick coordinates parallel to [`Self::bricks`].
    #[inline]
    pub fn coords(&self) -> &[BrickCoord] {
        &self.coords
    }

    /// Morton-sorted `(BrickCoord, brick_index)` index entries.
    #[inline]
    pub fn index(&self) -> &[(BrickCoord, u32)] {
        &self.index
    }

    /// Number of allocated sparse bricks in the grid.
    #[inline]
    pub fn brick_count(&self) -> usize {
        self.bricks.len()
    }

    /// Return `true` if the grid contains no bricks.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bricks.is_empty()
    }

    /// Total number of occupied voxels across all bricks.
    #[inline]
    pub fn occupied_voxels(&self) -> u32 {
        self.occupied_voxels
    }

    /// Voxel edge length in metres.
    #[inline]
    pub fn voxel_size_m(&self) -> f32 {
        self.voxel_size_m
    }

    /// Inverse voxel edge length (`1.0 / voxel_size_m`).
    #[inline]
    pub fn inv_voxel_size(&self) -> f32 {
        self.inv_voxel_size
    }

    /// Grid world-space origin `[x, y, z]` in metres.
    #[inline]
    pub fn origin_xyz_m(&self) -> [f32; 3] {
        self.origin_xyz_m
    }

    /// Brick-space bounding box `[min_bx, min_by, min_bz, max_bx, max_by, max_bz]`,
    /// or `[0; 6]` when the grid is empty.
    #[inline]
    pub fn bbox_bricks(&self) -> [i16; 6] {
        self.bbox_bricks
    }

    /// World-space bounding box `(min_xyz_m, max_xyz_m)` spanning all allocated bricks.
    /// Returns `(origin, origin)` for an empty grid.
    #[inline]
    pub fn bbox_world_m(&self) -> ([f32; 3], [f32; 3]) {
        if self.bricks.is_empty() {
            return (self.origin_xyz_m, self.origin_xyz_m);
        }
        let brick_edge = self.voxel_size_m * 8.0;
        let min_p = [
            self.origin_xyz_m[0] + f32::from(self.bbox_bricks[0]) * brick_edge,
            self.origin_xyz_m[1] + f32::from(self.bbox_bricks[1]) * brick_edge,
            self.origin_xyz_m[2] + f32::from(self.bbox_bricks[2]) * brick_edge,
        ];
        let max_p = [
            self.origin_xyz_m[0] + (f32::from(self.bbox_bricks[3]) + 1.0) * brick_edge,
            self.origin_xyz_m[1] + (f32::from(self.bbox_bricks[4]) + 1.0) * brick_edge,
            self.origin_xyz_m[2] + (f32::from(self.bbox_bricks[5]) + 1.0) * brick_edge,
        ];
        (min_p, max_p)
    }

    #[inline(always)]
    fn get_brick_index_xyz(&self, bx: i16, by: i16, bz: i16) -> Option<u32> {
        if let Some(ref dense) = self.dense_lut {
            dense.get(bx, by, bz)
        } else {
            self.lookup.get(bx, by, bz)
        }
    }

    /// O(1) lookup of a brick index by coordinate.
    #[inline(always)]
    pub fn get_brick_index(&self, coord: BrickCoord) -> Option<u32> {
        self.get_brick_index_xyz(coord.x, coord.y, coord.z)
    }

    /// O(1) lookup of a brick by coordinate.
    #[inline(always)]
    pub fn get_brick(&self, coord: BrickCoord) -> Option<&Brick64> {
        let idx = self.get_brick_index_xyz(coord.x, coord.y, coord.z)?;
        Some(&self.bricks[idx as usize])
    }

    /// O(1) lookup of a brick by raw signed brick indices `(bx, by, bz)`.
    #[inline(always)]
    pub fn get_brick_xyz(&self, bx: i16, by: i16, bz: i16) -> Option<&Brick64> {
        let idx = self.get_brick_index_xyz(bx, by, bz)?;
        Some(&self.bricks[idx as usize])
    }

    /// Test whether global integer voxel `(vx, vy, vz)` is occupied.
    #[inline(always)]
    pub fn is_occupied(&self, vx: i32, vy: i32, vz: i32) -> bool {
        let Some((coord, lx, ly, lz)) = split_voxel_coord(vx, vy, vz) else {
            return false;
        };
        match self.get_brick(coord) {
            Some(brick) => brick.is_occupied(lx, ly, lz),
            None => false,
        }
    }

    /// Count occupied 6-connected face neighbors (`±X, ±Y, ±Z`) around `(vx, vy, vz)`.
    #[inline]
    pub fn occupied_neighbor_count_6(&self, vx: i32, vy: i32, vz: i32) -> u8 {
        let mut count = 0u8;
        if self.is_occupied(vx - 1, vy, vz) {
            count += 1;
        }
        if self.is_occupied(vx + 1, vy, vz) {
            count += 1;
        }
        if self.is_occupied(vx, vy - 1, vz) {
            count += 1;
        }
        if self.is_occupied(vx, vy + 1, vz) {
            count += 1;
        }
        if self.is_occupied(vx, vy, vz - 1) {
            count += 1;
        }
        if self.is_occupied(vx, vy, vz + 1) {
            count += 1;
        }
        count
    }

    /// Convert a world-space point `[x, y, z]` (m) to global integer voxel `[vx, vy, vz]`.
    #[inline]
    pub fn world_to_voxel(&self, p: [f32; 3]) -> Result<[i32; 3], Error> {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(Error::NonFinitePoint);
        }
        let inv = 1.0_f64 / f64::from(self.voxel_size_m);
        let vx = floor_to_i32((f64::from(p[0]) - f64::from(self.origin_xyz_m[0])) * inv)?;
        let vy = floor_to_i32((f64::from(p[1]) - f64::from(self.origin_xyz_m[1])) * inv)?;
        let vz = floor_to_i32((f64::from(p[2]) - f64::from(self.origin_xyz_m[2])) * inv)?;
        Ok([vx, vy, vz])
    }

    /// World-space minimum corner of voxel `(vx, vy, vz)` in metres.
    #[inline]
    pub fn voxel_to_world_min(&self, vx: i32, vy: i32, vz: i32) -> [f32; 3] {
        [
            self.origin_xyz_m[0] + (vx as f32) * self.voxel_size_m,
            self.origin_xyz_m[1] + (vy as f32) * self.voxel_size_m,
            self.origin_xyz_m[2] + (vz as f32) * self.voxel_size_m,
        ]
    }

    /// World-space center of voxel `(vx, vy, vz)` in metres.
    #[inline]
    pub fn voxel_to_world_center(&self, vx: i32, vy: i32, vz: i32) -> [f32; 3] {
        let half = 0.5 * self.voxel_size_m;
        [
            self.origin_xyz_m[0] + (vx as f32) * self.voxel_size_m + half,
            self.origin_xyz_m[1] + (vy as f32) * self.voxel_size_m + half,
            self.origin_xyz_m[2] + (vz as f32) * self.voxel_size_m + half,
        ]
    }

    /// Iterate over all occupied global integer voxel coordinates `[vx, vy, vz]`.
    pub fn iter_occupied_voxels(&self) -> OccupiedVoxelIter<'_> {
        OccupiedVoxelIter {
            coords: &self.coords,
            bricks: &self.bricks,
            brick_idx: 0,
            lz: 0,
            cur_word: if self.bricks.is_empty() {
                0
            } else {
                self.bricks[0].slices[0]
            },
        }
    }
}

/// Zero-allocation iterator over every occupied `[vx, vy, vz]` in a [`SparseBrickGrid`].
pub struct OccupiedVoxelIter<'a> {
    coords: &'a [BrickCoord],
    bricks: &'a [Brick64],
    brick_idx: usize,
    lz: usize,
    cur_word: u64,
}

impl Iterator for OccupiedVoxelIter<'_> {
    type Item = [i32; 3];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.brick_idx < self.bricks.len() {
            if self.cur_word != 0 {
                let bit = self.cur_word.trailing_zeros();
                self.cur_word &= self.cur_word - 1;
                let lx = (bit & 7) as i32;
                let ly = (bit >> 3) as i32;
                let c = self.coords[self.brick_idx];
                return Some([
                    i32::from(c.x) * 8 + lx,
                    i32::from(c.y) * 8 + ly,
                    i32::from(c.z) * 8 + (self.lz as i32),
                ]);
            }
            self.lz += 1;
            if self.lz < 8 {
                self.cur_word = self.bricks[self.brick_idx].slices[self.lz];
            } else {
                self.brick_idx += 1;
                self.lz = 0;
                if self.brick_idx < self.bricks.len() {
                    self.cur_word = self.bricks[self.brick_idx].slices[0];
                }
            }
        }
        None
    }
}

/// Sort `(morton_key, brick_idx)` pairs in ascending Morton order.
/// Uses an 11-bit LSB radix sort (skipping constant bit windows) for `n >= 512`.
fn sort_morton_order(order: &mut Vec<(u64, u32)>) {
    let n = order.len();
    if n < 512 {
        order.sort_unstable_by_key(|&(k, _)| k);
        return;
    }

    let first = order[0].0;
    let mut diff = 0u64;
    for &(k, _) in order.iter() {
        diff |= k ^ first;
    }
    if diff == 0 {
        return;
    }

    const RADIX_BITS: u32 = 11;
    const RADIX_SIZE: usize = 1 << RADIX_BITS;
    const RADIX_MASK: u64 = (RADIX_SIZE as u64) - 1;

    let mut counts = vec![0u32; RADIX_SIZE];
    let mut scratch = vec![(0u64, 0u32); n];
    let mut in_scratch = false;

    for shift in [0u32, 11, 22, 33, 44] {
        if ((diff >> shift) & RADIX_MASK) == 0 {
            continue;
        }
        counts.fill(0);
        let (src, dst) = if in_scratch {
            (scratch.as_slice(), order.as_mut_slice())
        } else {
            (order.as_slice(), scratch.as_mut_slice())
        };
        for &(k, _) in src {
            counts[((k >> shift) & RADIX_MASK) as usize] += 1;
        }
        let mut sum = 0u32;
        for c in &mut counts {
            let cnt = *c;
            *c = sum;
            sum += cnt;
        }
        for &item in src {
            let bucket = ((item.0 >> shift) & RADIX_MASK) as usize;
            let pos = counts[bucket] as usize;
            counts[bucket] = (pos + 1) as u32;
            dst[pos] = item;
        }
        in_scratch = !in_scratch;
    }

    if in_scratch {
        *order = scratch;
    }
}

#[inline]
fn validate_header_params(origin_xyz_m: [f32; 3], voxel_size_m: f32) -> Result<(), Error> {
    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(Error::InvalidVoxelSize);
    }
    if !origin_xyz_m[0].is_finite()
        || !origin_xyz_m[1].is_finite()
        || !origin_xyz_m[2].is_finite()
    {
        return Err(Error::InvalidOrigin);
    }
    Ok(())
}

#[inline(always)]
fn floor_to_i32(v: f64) -> Result<i32, Error> {
    if !(-262_144.0..262_144.0).contains(&v) {
        return Err(Error::CoordinateOutOfRange);
    }
    let i = v as i32;
    Ok(i - i32::from(v < f64::from(i)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix_sort_matches_std_sort_for_large_grids() {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut order: Vec<(u64, u32)> = Vec::with_capacity(2_048);
        for i in 0..2_048u32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = (state >> 48) as i16;
            let y = (state >> 32) as i16;
            let z = (state >> 16) as i16;
            order.push((BrickCoord::new(x, y, z).morton_key(), i));
        }
        let mut expected = order.clone();
        expected.sort_unstable_by_key(|&(k, _)| k);
        sort_morton_order(&mut order);
        assert_eq!(order, expected);
    }

    #[test]
    fn dense_lut_tiers_match_from_points_with_origin_exact() {
        // Tier 1 (small <= 8x8x8 bricks)
        let mut pts_small = Vec::with_capacity(1_000);
        for i in 0..1_000u32 {
            let x = (i % 10) as f32 * 0.15;
            let y = ((i / 10) % 10) as f32 * 0.15;
            let z = (i / 100) as f32 * 0.15;
            pts_small.push([x, y, z]);
        }
        let g_small = SparseBrickGrid::from_points(&pts_small, 0.05).unwrap();
        let g_small_ref =
            SparseBrickGrid::from_points_with_origin(&pts_small, g_small.origin_xyz_m(), 0.05)
                .unwrap();
        assert_eq!(g_small, g_small_ref);
        assert!(g_small.dense_lut().is_some());
        assert!(g_small.lookup.keys.is_empty());
        for (idx, &c) in g_small.coords().iter().enumerate() {
            assert_eq!(g_small.get_brick_index(c), Some(idx as u32));
            assert_eq!(g_small.get_brick_xyz(c.x, c.y, c.z), Some(&g_small.bricks()[idx]));
        }
        assert_eq!(g_small.get_brick_xyz(-1, 0, 0), None);
        assert_eq!(g_small.get_brick_xyz(100, 0, 0), None);

        // Tier 2 (medium: > 8 bricks on X, <= 4,096 slots)
        let mut pts_med = Vec::with_capacity(2_000);
        for i in 0..2_000u32 {
            let x = (i % 50) as f32 * 0.12; // 6.0 m -> 15 bricks on X
            let y = ((i / 50) % 20) as f32 * 0.12; // 2.4 m -> 6 bricks on Y
            let z = (i / 1_000) as f32 * 0.5;
            pts_med.push([x, y, z]);
        }
        let g_med = SparseBrickGrid::from_points(&pts_med, 0.05).unwrap();
        let g_med_ref =
            SparseBrickGrid::from_points_with_origin(&pts_med, g_med.origin_xyz_m(), 0.05)
                .unwrap();
        assert_eq!(g_med, g_med_ref);
        assert!(g_med.dense_lut().is_some());
        for (idx, &c) in g_med.coords().iter().enumerate() {
            assert_eq!(g_med.get_brick_index(c), Some(idx as u32));
        }
    }

    fn assert_dense_lut_bitsets_exact(grid: &SparseBrickGrid) {
        let lut = grid.dense_lut().expect("expected active dense_lut");
        let [dx, dy, dz] = lut.dims;
        let [mx_dim, my_dim, mz_dim] = lut.macro_dims;
        assert_eq!(mx_dim, dx.div_ceil(2));
        assert_eq!(my_dim, dy.div_ceil(2));
        assert_eq!(mz_dim, dz.div_ceil(2));
        assert_eq!(lut.occ_bits.len(), (dx * dy * dz).div_ceil(64));
        assert_eq!(lut.macro_bits.len(), (mx_dim * my_dim * mz_dim).div_ceil(64));

        // Exhaustively verify every 1-bit occupancy slot against `slots`.
        for oz in 0..dz {
            for oy in 0..dy {
                for ox in 0..dx {
                    let idx = (oz * dy + oy) * dx + ox;
                    let slot_occ = lut.slots[idx] != DenseLutRef::EMPTY;
                    assert_eq!(
                        lut.is_slot_occupied(idx),
                        slot_occ,
                        "occ_bits mismatch at ({ox}, {oy}, {oz})"
                    );
                }
            }
        }

        // Exhaustively verify every 2x2x2 macro-brick occupancy bit.
        for mz in 0..mz_dim {
            for my in 0..my_dim {
                for mx in 0..mx_dim {
                    let mut any = false;
                    for oz in (mz * 2)..(mz * 2 + 2).min(dz) {
                        for oy in (my * 2)..(my * 2 + 2).min(dy) {
                            for ox in (mx * 2)..(mx * 2 + 2).min(dx) {
                                let idx = (oz * dy + oy) * dx + ox;
                                if lut.slots[idx] != DenseLutRef::EMPTY {
                                    any = true;
                                }
                            }
                        }
                    }
                    assert_eq!(
                        lut.is_macro_occupied(mx, my, mz),
                        any,
                        "macro_bits mismatch at macro ({mx}, {my}, {mz})"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_lut_occ_and_macro_bitsets_exact_across_all_builders() {
        // Tier 1 (small dense, odd dimensions to test div_ceil(2) boundary).
        let pts_t1 = [
            [0.0, 0.0, 0.0],
            [0.42, 0.0, 0.0],
            [0.82, 0.82, 1.22],
            [1.62, 0.42, 0.82],
        ];
        let g1 = SparseBrickGrid::from_points(&pts_t1, 0.05).unwrap();
        assert_dense_lut_bitsets_exact(&g1);

        // Tier 2 (medium dense, > 8 bricks on X, <= 4,096 slots).
        let mut pts_t2 = Vec::with_capacity(600);
        for i in 0..600u32 {
            pts_t2.push([
                (i % 25) as f32 * 0.22,
                ((i / 25) % 12) as f32 * 0.22,
                (i / 300) as f32 * 0.9,
            ]);
        }
        let g2 = SparseBrickGrid::from_points(&pts_t2, 0.05).unwrap();
        assert_dense_lut_bitsets_exact(&g2);

        // Tier 3 (sparse dense-LUT, > 4,096 slots and <= 32,768 slots).
        let mut pts_t3 = Vec::with_capacity(400);
        for i in 0..400u32 {
            pts_t3.push([
                (i % 20) as f32 * 0.42,
                ((i / 20) % 20) as f32 * 0.42,
                ((i * 3) % 13) as f32 * 0.42,
            ]);
        }
        let g3 = SparseBrickGrid::from_points(&pts_t3, 0.05).unwrap();
        assert_dense_lut_bitsets_exact(&g3);

        // Negative brick coordinates via `from_voxels` (`try_from_bbox_and_coords`).
        let neg_voxels = [[-17, -9, -1], [-1, 0, 7], [16, 25, 33]];
        let g_neg = SparseBrickGrid::from_voxels(&neg_voxels, [0.0, 0.0, 0.0], 0.05).unwrap();
        assert_dense_lut_bitsets_exact(&g_neg);
    }

    #[test]
    fn from_points_rejects_non_finite_and_sparse_hash_fallback_works() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                SparseBrickGrid::from_points(&[[0.0, 0.0, 0.0], [bad, 1.0, 1.0]], 0.05)
                    .unwrap_err(),
                Error::NonFinitePoint
            );
            assert_eq!(
                SparseBrickGrid::from_points(&[[0.0, bad, 0.0]], 0.05).unwrap_err(),
                Error::NonFinitePoint
            );
            assert_eq!(
                SparseBrickGrid::from_points(&[[0.0, 0.0, bad]], 0.05).unwrap_err(),
                Error::NonFinitePoint
            );
        }

        // Far-apart voxels (> 32_768 brick bbox volume) must fall back to compact BrickLookup.
        let voxels = [[-800, -800, -800], [0, 0, 0], [800, 800, 800]];
        let grid = SparseBrickGrid::from_voxels(&voxels, [0.0, 0.0, 0.0], 0.05).unwrap();
        assert!(grid.dense_lut().is_none());
        assert!(!grid.lookup.keys.is_empty());
        assert_eq!(grid.brick_count(), 3);
        for &[vx, vy, vz] in &voxels {
            assert!(grid.is_occupied(vx, vy, vz));
        }
        assert!(!grid.is_occupied(1, 0, 0));
    }
}
