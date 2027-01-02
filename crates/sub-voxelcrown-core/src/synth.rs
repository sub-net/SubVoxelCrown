//! Deterministic synthetic tree, porous canopy crown, and cylindrical trunk generators.
//!
//! Pure `#![no_std]` + `alloc` generators for repeatable tests, accuracy validation,
//! and benchmarks without external datasets.

use alloc::vec::Vec;
use core::f32::consts::TAU;

/// Deterministic 64-bit SplitMix64 PRNG.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a new generator from a 64-bit seed.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generate the next pseudo-random `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generate a uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Generate a uniform `f32` in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_signed_f32(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

/// Configuration for generating a synthetic porous tree crown and optional trunk.
#[derive(Debug, Clone, Copy)]
pub struct SyntheticTreeConfig {
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Number of canopy points to generate.
    pub point_count: usize,
    /// Center of the crown ellipsoid `[x, y, z]` in metres.
    pub crown_center_m: [f32; 3],
    /// Semi-axes `[rx, ry, rz]` of the crown ellipsoid in metres.
    pub crown_radii_m: [f32; 3],
    /// Target internal air-void fraction (`0.0..=0.90`).
    pub target_porosity: f32,
    /// Cylindrical trunk diameter in metres (`0.0` omits trunk in full-tree generator).
    pub trunk_diameter_m: f32,
    /// Trunk top height in metres (starts at `z = 0.0`).
    pub trunk_height_m: f32,
    /// Symmetric uniform range noise amplitude in metres.
    pub range_noise_m: f32,
}

impl Default for SyntheticTreeConfig {
    fn default() -> Self {
        Self {
            seed: 0x5643_524F_574E_0001,
            point_count: 25_000,
            crown_center_m: [0.0, 0.0, 2.0],
            crown_radii_m: [0.75, 0.75, 0.85],
            target_porosity: 0.55,
            trunk_diameter_m: 0.12,
            trunk_height_m: 1.25,
            range_noise_m: 0.002,
        }
    }
}

/// Result of [`generate_porous_crown`] with analytical ground-truth volumes.
#[derive(Debug, Clone)]
pub struct SyntheticCrown {
    /// Generated 3D canopy points in metres (right-handed Z-up).
    pub points: Vec<[f32; 3]>,
    /// Ground-truth solid foliage+branch volume in `m^3`.
    pub ground_truth_solid_volume_m3: f32,
    /// Ground-truth outer ellipsoid envelope volume in `m^3`.
    pub ground_truth_hull_volume_m3: f32,
    /// Ground-truth internal porosity ratio (`1.0 - solid / hull`).
    pub ground_truth_porosity: f32,
}

/// Generate a synthetic porous ellipsoid crown with known solid foliage volume.
///
/// The ellipsoid is subdivided into deterministic `0.05 m` sub-cells; a thin outer
/// shell preserves the full envelope silhouette while coherent internal foliage lobes
/// and branch clusters occupy `(1 - target_porosity)` of the ellipsoid volume, leaving
/// realistic connected air voids (`40%..=70%` porosity). Points are sampled uniformly
/// across the active solid sub-cells with optional range noise.
pub fn generate_porous_crown(cfg: &SyntheticTreeConfig) -> SyntheticCrown {
    let mut rng = SplitMix64::new(cfg.seed);
    let [cx, cy, cz] = cfg.crown_center_m;
    let [rx, ry, rz] = cfg.crown_radii_m;
    let cell_m = 0.05_f32;
    let cell_vol = cell_m * cell_m * cell_m;

    if !cx.is_finite()
        || !cy.is_finite()
        || !cz.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || !rz.is_finite()
        || rx < 0.0
        || ry < 0.0
        || rz < 0.0
        || (rx / cell_m) > 256.0
        || (ry / cell_m) > 256.0
        || (rz / cell_m) > 256.0
    {
        return SyntheticCrown {
            points: Vec::new(),
            ground_truth_solid_volume_m3: 0.0,
            ground_truth_hull_volume_m3: 0.0,
            ground_truth_porosity: 1.0,
        };
    }

    let nx = (libm::ceilf(rx / cell_m) as i32).clamp(1, 256);
    let ny = (libm::ceilf(ry / cell_m) as i32).clamp(1, 256);
    let nz = (libm::ceilf(rz / cell_m) as i32).clamp(1, 256);

    let inv_rx = 1.0 / rx.max(1e-4);
    let inv_ry = 1.0 / ry.max(1e-4);
    let inv_rz = 1.0 / rz.max(1e-4);

    // Deterministic smooth spatial void field built from 6 sinusoidal lobe phases.
    let mut phases = [[0.0f32; 4]; 6];
    for ph in &mut phases {
        ph[0] = 2.0 + rng.next_f32() * 4.0;
        ph[1] = 2.0 + rng.next_f32() * 4.0;
        ph[2] = 2.0 + rng.next_f32() * 4.0;
        ph[3] = rng.next_f32() * TAU;
    }

    // Enumerate all cells inside the ellipsoid and score each cell by coherent foliage density.
    let mut inside_cells: Vec<([f32; 3], f32, bool)> = Vec::new();
    for iz in -nz..=nz {
        let dz = (iz as f32) * cell_m;
        let nz_u = dz * inv_rz;
        let nz2 = nz_u * nz_u;
        if nz2 > 1.0 {
            continue;
        }
        for iy in -ny..=ny {
            let dy = (iy as f32) * cell_m;
            let ny_u = dy * inv_ry;
            let nyz2 = ny_u * ny_u + nz2;
            if nyz2 > 1.0 {
                continue;
            }
            for ix in -nx..=nx {
                let dx = (ix as f32) * cell_m;
                let nx_u = dx * inv_rx;
                let r2 = nx_u * nx_u + nyz2;
                if r2 > 1.0 {
                    continue;
                }
                let mut field = 0.0f32;
                for ph in &phases {
                    let arg = nx_u * ph[0] + ny_u * ph[1] + nz_u * ph[2] + ph[3];
                    field += libm::sinf(arg);
                }
                // Slight bias toward outer crown twigs and central branches.
                let radial_bias = if r2 > 0.72 { 0.35 } else { 0.0 };
                let jitter = rng.next_signed_f32() * 0.15;
                let is_outer_anchor = r2 > 0.88 && ((((ix >> 1) + (iy >> 1) + (iz >> 1)) & 1) == 0);
                inside_cells.push((
                    [cx + dx, cy + dy, cz + dz],
                    field + radial_bias + jitter,
                    is_outer_anchor,
                ));
            }
        }
    }

    let total_inside = inside_cells.len();
    if total_inside == 0 {
        return SyntheticCrown {
            points: Vec::new(),
            ground_truth_solid_volume_m3: 0.0,
            ground_truth_hull_volume_m3: 0.0,
            ground_truth_porosity: 1.0,
        };
    }

    let target_porosity = if cfg.target_porosity.is_finite() {
        cfg.target_porosity.clamp(0.0, 0.95)
    } else {
        0.55
    };
    let target_solid_cells = (libm::roundf((total_inside as f32) * (1.0 - target_porosity))
        .clamp(1.0, total_inside as f32) as usize)
        .max(1);

    // Prioritize sparse outer-shell anchors so the outer envelope stays faithful,
    // then select highest-density coherent internal foliage lobes up to target_solid_cells.
    inside_cells.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.total_cmp(&a.1)));
    inside_cells.truncate(target_solid_cells);
    if inside_cells.is_empty() {
        return SyntheticCrown {
            points: Vec::new(),
            ground_truth_solid_volume_m3: 0.0,
            ground_truth_hull_volume_m3: 0.0,
            ground_truth_porosity: 1.0,
        };
    }

    let ground_truth_hull_volume_m3 = (total_inside as f32) * cell_vol;
    let ground_truth_solid_volume_m3 = (inside_cells.len() as f32) * cell_vol;
    let ground_truth_porosity =
        1.0 - (ground_truth_solid_volume_m3 / ground_truth_hull_volume_m3).clamp(0.0, 1.0);

    let mut points = Vec::with_capacity(cfg.point_count);
    let n_cells = inside_cells.len();
    let half = 0.5 * cell_m;
    let noise = cfg.range_noise_m;
    for i in 0..cfg.point_count {
        let idx = if i < n_cells {
            i
        } else {
            (rng.next_u64() as usize) % n_cells
        };
        let c = inside_cells[idx].0;
        let px = c[0] + rng.next_signed_f32() * half + rng.next_signed_f32() * noise;
        let py = c[1] + rng.next_signed_f32() * half + rng.next_signed_f32() * noise;
        let pz = c[2] + rng.next_signed_f32() * half + rng.next_signed_f32() * noise;
        points.push([px, py, pz]);
    }

    SyntheticCrown {
        points,
        ground_truth_solid_volume_m3,
        ground_truth_hull_volume_m3,
        ground_truth_porosity,
    }
}

/// Configuration for generating a synthetic cylindrical tree trunk point cloud.
#[derive(Debug, Clone, Copy)]
pub struct SyntheticTrunkConfig {
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// True cylinder diameter in metres (typically `0.06..=0.18`).
    pub diameter_m: f32,
    /// Lower stem height in metres.
    pub z_min_m: f32,
    /// Upper stem height in metres.
    pub z_max_m: f32,
    /// Trunk axis `[x, y]` center in metres.
    pub center_xy_m: [f32; 2],
    /// Number of cylinder surface points to sample.
    pub point_count: usize,
    /// Radial range noise amplitude (`±range_noise_m`).
    pub range_noise_m: f32,
    /// Starting azimuth angle in radians (`0.0` for full circle).
    pub arc_start_rad: f32,
    /// Angular span in radians (`TAU` for full circle, `PI` for single-sided half-scan).
    pub arc_span_rad: f32,
    /// Optional count of stray outlier points (e.g. nearby twigs/grass) for RANSAC testing.
    pub outlier_count: usize,
}

impl Default for SyntheticTrunkConfig {
    fn default() -> Self {
        Self {
            seed: 0x5452_554E_4B00_0001,
            diameter_m: 0.12,
            z_min_m: 0.15,
            z_max_m: 0.90,
            center_xy_m: [0.0, 0.0],
            point_count: 1_500,
            range_noise_m: 0.003,
            arc_start_rad: 0.0,
            arc_span_rad: TAU,
            outlier_count: 0,
        }
    }
}

/// Generate a deterministic synthetic cylindrical trunk point cloud.
pub fn generate_trunk_cloud(cfg: &SyntheticTrunkConfig) -> Vec<[f32; 3]> {
    let mut rng = SplitMix64::new(cfg.seed);
    let radius = 0.5 * cfg.diameter_m.max(1e-4);
    let z_span = (cfg.z_max_m - cfg.z_min_m).max(0.0);
    let mut pts = Vec::with_capacity(cfg.point_count + cfg.outlier_count);

    for _ in 0..cfg.point_count {
        let theta = cfg.arc_start_rad + rng.next_f32() * cfg.arc_span_rad;
        let r = (radius + rng.next_signed_f32() * cfg.range_noise_m).max(1e-4);
        let z = cfg.z_min_m + rng.next_f32() * z_span;
        pts.push([
            cfg.center_xy_m[0] + r * libm::cosf(theta),
            cfg.center_xy_m[1] + r * libm::sinf(theta),
            z,
        ]);
    }

    for _ in 0..cfg.outlier_count {
        let theta = rng.next_f32() * TAU;
        let r = radius + 0.06 + rng.next_f32() * 0.25;
        let z = cfg.z_min_m + rng.next_f32() * z_span;
        pts.push([
            cfg.center_xy_m[0] + r * libm::cosf(theta),
            cfg.center_xy_m[1] + r * libm::sinf(theta),
            z,
        ]);
    }

    pts
}

/// Generate a complete synthetic tree point cloud combining trunk and porous crown.
pub fn generate_tree_point_cloud(cfg: &SyntheticTreeConfig) -> Vec<[f32; 3]> {
    let mut crown = generate_porous_crown(cfg);
    if cfg.trunk_diameter_m > 0.0 && cfg.trunk_height_m > 0.0 {
        let trunk_pts = generate_trunk_cloud(&SyntheticTrunkConfig {
            seed: cfg.seed ^ 0xA5A5_5A5A_1234_5678,
            diameter_m: cfg.trunk_diameter_m,
            z_min_m: 0.0,
            z_max_m: cfg.trunk_height_m,
            center_xy_m: [cfg.crown_center_m[0], cfg.crown_center_m[1]],
            point_count: (cfg.point_count / 12).max(400),
            range_noise_m: cfg.range_noise_m,
            arc_start_rad: 0.0,
            arc_span_rad: TAU,
            outlier_count: 0,
        });
        crown.points.extend_from_slice(&trunk_pts);
    }
    crown.points
}
