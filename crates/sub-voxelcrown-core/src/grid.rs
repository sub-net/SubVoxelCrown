//! Sparse `8x8x8` bitmask brick grid with Morton-ordered storage and O(1) DDA lookup.

use alloc::vec;
use alloc::vec::Vec;

use crate::brick::{split_voxel_coord, Brick64, BrickCoord};
use crate::error::Error;

const EMPTY_SLOT: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct LookupSlot {
    x: i16,
    y: i16,
    z: i16,
    _pad: u16,
    index: u32,
}

impl LookupSlot {
    const EMPTY: Self = Self {
        x: 0,
        y: 0,
        z: 0,
        _pad: 0,
        index: EMPTY_SLOT,
    };
}

#[inline(always)]
fn hash_brick_coord(bx: i16, by: i16, bz: i16) -> usize {
    let h = (bx as i32 as u32).wrapping_mul(73_856_093)
        ^ (by as i32 as u32).wrapping_mul(19_349_663)
        ^ (bz as i32 as u32).wrapping_mul(83_492_791);
    let h = (h ^ (h >> 16)).wrapping_mul(0x045d_9f3b);
    (h ^ (h >> 16)) as usize
}

/// Compact open-addressing hash table mapping `(bx, by, bz)` -> brick array index.
#[derive(Debug, Clone)]
struct BrickLookup {
    slots: Vec<LookupSlot>,
    mask: usize,
}

impl BrickLookup {
    fn empty() -> Self {
        Self {
            slots: Vec::new(),
            mask: 0,
        }
    }

    fn with_capacity_for(brick_count: usize) -> Self {
        if brick_count == 0 {
            return Self::empty();
        }
        let cap = (brick_count * 2).next_power_of_two().max(16);
        Self {
            slots: vec![LookupSlot::EMPTY; cap],
            mask: cap - 1,
        }
    }

    fn from_coords(coords: &[BrickCoord]) -> Self {
        let mut table = Self::with_capacity_for(coords.len());
        for (idx, &c) in coords.iter().enumerate() {
            table.insert_unique(c, idx as u32);
        }
        table
    }

    #[inline]
    fn insert_unique(&mut self, coord: BrickCoord, idx: u32) {
        let mut pos = hash_brick_coord(coord.x, coord.y, coord.z) & self.mask;
        loop {
            let slot = &mut self.slots[pos];
            if slot.index == EMPTY_SLOT {
                *slot = LookupSlot {
                    x: coord.x,
                    y: coord.y,
                    z: coord.z,
                    _pad: 0,
                    index: idx,
                };
                return;
            }
            pos = (pos + 1) & self.mask;
        }
    }

    /// Find existing index for `coord`, or insert `next_idx` (growing table if load > 50%).
    #[inline]
    fn get_or_insert(&mut self, coord: BrickCoord, count: usize, next_idx: u32) -> (u32, bool) {
        if self.slots.is_empty() || (count + 1) * 2 > self.slots.len() {
            let new_cap = if self.slots.is_empty() {
                64
            } else {
                self.slots.len() * 2
            };
            let old = core::mem::replace(&mut self.slots, vec![LookupSlot::EMPTY; new_cap]);
            self.mask = new_cap - 1;
            for s in old {
                if s.index != EMPTY_SLOT {
                    self.insert_unique(BrickCoord::new(s.x, s.y, s.z), s.index);
                }
            }
        }
        let mut pos = hash_brick_coord(coord.x, coord.y, coord.z) & self.mask;
        loop {
            let slot = &mut self.slots[pos];
            if slot.index == EMPTY_SLOT {
                *slot = LookupSlot {
                    x: coord.x,
                    y: coord.y,
                    z: coord.z,
                    _pad: 0,
                    index: next_idx,
                };
                return (next_idx, true);
            }
            if slot.x == coord.x && slot.y == coord.y && slot.z == coord.z {
                return (slot.index, false);
            }
            pos = (pos + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, bx: i16, by: i16, bz: i16) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let mut pos = hash_brick_coord(bx, by, bz) & self.mask;
        loop {
            let slot = self.slots[pos];
            if slot.index == EMPTY_SLOT {
                return None;
            }
            if slot.x == bx && slot.y == by && slot.z == bz {
                return Some(slot.index);
            }
            pos = (pos + 1) & self.mask;
        }
    }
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
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for p in points {
            let [x, y, z] = *p;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(Error::NonFinitePoint);
            }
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

        // Dense L1-friendly 3D brick-index LUT fast path for typical tree/plot extents.
        const MAX_DENSE_LUT: usize = 32_768;
        if let Some(lut_len) = nbx
            .checked_mul(nby)
            .and_then(|xy| xy.checked_mul(nbz))
            .filter(|&len| len <= MAX_DENSE_LUT)
        {
            let mut lut = vec![EMPTY_SLOT; lut_len];
            let mut raw_coords: Vec<BrickCoord> = Vec::with_capacity(lut_len.min(256));
            let mut raw_bricks: Vec<Brick64> = Vec::with_capacity(lut_len.min(256));

            for p in points {
                let vx = ((f64::from(p[0]) - ox) * inv) as usize;
                let vy = ((f64::from(p[1]) - oy) * inv) as usize;
                let vz = ((f64::from(p[2]) - oz) * inv) as usize;
                let bx = vx >> 3;
                let by = vy >> 3;
                let bz = vz >> 3;
                let slot = (bz * nby + by) * nbx + bx;
                let mut idx = lut[slot];
                if idx == EMPTY_SLOT {
                    idx = raw_bricks.len() as u32;
                    lut[slot] = idx;
                    raw_coords.push(BrickCoord::new(bx as i16, by as i16, bz as i16));
                    raw_bricks.push(Brick64::EMPTY);
                }
                raw_bricks[idx as usize].slices[vz & 7] |= 1u64 << (((vy & 7) << 3) | (vx & 7));
            }
            return Self::finalize_unsorted(origin_xyz_m, voxel_size_m, raw_coords, raw_bricks);
        }

        Self::from_points_with_origin(points, origin_xyz_m, voxel_size_m)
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

        Self::finalize_unsorted(origin_xyz_m, voxel_size_m, raw_coords, raw_bricks)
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

        Self::finalize_unsorted(origin_xyz_m, voxel_size_m, raw_coords, raw_bricks)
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
        let lookup = BrickLookup::from_coords(&coords);

        Ok(Self {
            voxel_size_m,
            inv_voxel_size: 1.0 / voxel_size_m,
            origin_xyz_m,
            occupied_voxels,
            bbox_bricks: [min_x, min_y, min_z, max_x, max_y, max_z],
            coords,
            index,
            bricks,
            lookup,
        })
    }

    fn finalize_unsorted(
        origin_xyz_m: [f32; 3],
        voxel_size_m: f32,
        raw_coords: Vec<BrickCoord>,
        raw_bricks: Vec<Brick64>,
    ) -> Result<Self, Error> {
        let n = raw_coords.len();
        let mut order: Vec<(u64, u32)> = Vec::with_capacity(n);
        for (i, &c) in raw_coords.iter().enumerate() {
            order.push((c.morton_key(), i as u32));
        }
        order.sort_unstable_by_key(|&(k, _)| k);

        let mut coords = Vec::with_capacity(n);
        let mut bricks = Vec::with_capacity(n);
        for &(_, old_idx) in &order {
            coords.push(raw_coords[old_idx as usize]);
            bricks.push(raw_bricks[old_idx as usize]);
        }

        Self::from_sorted_bricks(origin_xyz_m, voxel_size_m, coords, bricks)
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

    /// O(1) lookup of a brick index by coordinate.
    #[inline(always)]
    pub fn get_brick_index(&self, coord: BrickCoord) -> Option<u32> {
        self.lookup.get(coord.x, coord.y, coord.z)
    }

    /// O(1) lookup of a brick by coordinate.
    #[inline(always)]
    pub fn get_brick(&self, coord: BrickCoord) -> Option<&Brick64> {
        let idx = self.lookup.get(coord.x, coord.y, coord.z)?;
        Some(&self.bricks[idx as usize])
    }

    /// O(1) lookup of a brick by raw signed brick indices `(bx, by, bz)`.
    #[inline(always)]
    pub fn get_brick_xyz(&self, bx: i16, by: i16, bz: i16) -> Option<&Brick64> {
        let idx = self.lookup.get(bx, by, bz)?;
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
