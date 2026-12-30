// Portable baseline WGSL compute shader: parallel per-brick SWAR 6-neighbor
// interior/boundary voxel popcount classification (`countOneBits`).
//
// Matches exact cross-brick 6-neighbor classification in `sub-voxelcrown-core`:
// - occupied: total occupied voxels across all bricks
// - interior: occupied voxels with all 6 orthogonal neighbors occupied
// - boundary: occupied voxels with < 6 orthogonal neighbors occupied
// Validates under `naga::valid::Capabilities::empty()`.

const EMPTY_BRICK_SLOT: u32 = 0xFFFFFFFFu;
const COL_0_MASK: u32 = 0x01010101u;
const COL_7_MASK: u32 = 0x80808080u;
const NOT_COL_0_MASK: u32 = 0xFEFEFEFEu;
const NOT_COL_7_MASK: u32 = 0x7F7F7F7Fu;

struct GridParams {
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    voxel_size_m: f32,
    inv_voxel_size: f32,
    min_brick_x: i32,
    min_brick_y: i32,
    min_brick_z: i32,
    lut_dim_x: u32,
    lut_dim_y: u32,
    lut_dim_z: u32,
    brick_count: u32,
};

struct DispatchParams {
    count: u32,
    param_a: u32,
    dispatch_row_stride: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(1) var<uniform> dispatch: DispatchParams;
@group(0) @binding(2) var<storage, read> bricks: array<u32>;
@group(0) @binding(3) var<storage, read> dense_lut: array<u32>;
@group(0) @binding(4) var<storage, read> brick_coords: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> stats: array<atomic<u32>>;

var<workgroup> wg_occ: array<u32, 64>;
var<workgroup> wg_intr: array<u32, 64>;
var<workgroup> wg_bnd: array<u32, 64>;

fn load_slice_lo(slot: u32, lz: u32) -> u32 {
    if (slot == EMPTY_BRICK_SLOT) {
        return 0u;
    }
    return bricks[slot * 16u + lz * 2u];
}

fn load_slice_hi(slot: u32, lz: u32) -> u32 {
    if (slot == EMPTY_BRICK_SLOT) {
        return 0u;
    }
    return bricks[slot * 16u + lz * 2u + 1u];
}

@compute @workgroup_size(64)
fn canopy_neighbors(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = gid.y * dispatch.dispatch_row_stride + gid.x;
    let lane = lid.x;

    var occ_sum: u32 = 0u;
    var intr_sum: u32 = 0u;
    var bnd_sum: u32 = 0u;

    if (idx < grid.brick_count && grid.lut_dim_x > 0u && grid.lut_dim_y > 0u && grid.lut_dim_z > 0u) {
        let rc = brick_coords[idx];
        let rx = rc.x;
        let ry = rc.y;
        let rz = rc.z;
        let nx = grid.lut_dim_x;
        let ny = grid.lut_dim_y;
        let nz = grid.lut_dim_z;
        let stride_z = nx * ny;
        let lut_idx = rz * stride_z + ry * nx + rx;

        var slot_nx = EMPTY_BRICK_SLOT;
        if (rx > 0u) {
            slot_nx = dense_lut[lut_idx - 1u];
        }
        var slot_px = EMPTY_BRICK_SLOT;
        if (rx + 1u < nx) {
            slot_px = dense_lut[lut_idx + 1u];
        }
        var slot_ny = EMPTY_BRICK_SLOT;
        if (ry > 0u) {
            slot_ny = dense_lut[lut_idx - nx];
        }
        var slot_py = EMPTY_BRICK_SLOT;
        if (ry + 1u < ny) {
            slot_py = dense_lut[lut_idx + nx];
        }
        var slot_nz = EMPTY_BRICK_SLOT;
        if (rz > 0u) {
            slot_nz = dense_lut[lut_idx - stride_z];
        }
        var slot_pz = EMPTY_BRICK_SLOT;
        if (rz + 1u < nz) {
            slot_pz = dense_lut[lut_idx + stride_z];
        }

        let base = idx * 16u;

        for (var lz: u32 = 0u; lz < 8u; lz = lz + 1u) {
            let s_lo = bricks[base + lz * 2u];
            let s_hi = bricks[base + lz * 2u + 1u];
            if ((s_lo | s_hi) == 0u) {
                continue;
            }

            let nx_lo = load_slice_lo(slot_nx, lz);
            let nx_hi = load_slice_hi(slot_nx, lz);
            let has_nx_lo = ((s_lo << 1u) & NOT_COL_0_MASK) | ((nx_lo >> 7u) & COL_0_MASK);
            let has_nx_hi = ((s_hi << 1u) & NOT_COL_0_MASK) | ((nx_hi >> 7u) & COL_0_MASK);

            let px_lo = load_slice_lo(slot_px, lz);
            let px_hi = load_slice_hi(slot_px, lz);
            let has_px_lo = ((s_lo >> 1u) & NOT_COL_7_MASK) | ((px_lo << 7u) & COL_7_MASK);
            let has_px_hi = ((s_hi >> 1u) & NOT_COL_7_MASK) | ((px_hi << 7u) & COL_7_MASK);

            let ny_hi = load_slice_hi(slot_ny, lz);
            let has_ny_lo = (s_lo << 8u) | (ny_hi >> 24u);
            let has_ny_hi = (s_hi << 8u) | (s_lo >> 24u);

            let py_lo = load_slice_lo(slot_py, lz);
            let has_py_lo = (s_lo >> 8u) | (s_hi << 24u);
            let has_py_hi = (s_hi >> 8u) | (py_lo << 24u);

            var has_nz_lo: u32 = 0u;
            var has_nz_hi: u32 = 0u;
            if (lz > 0u) {
                has_nz_lo = bricks[base + (lz - 1u) * 2u];
                has_nz_hi = bricks[base + (lz - 1u) * 2u + 1u];
            } else {
                has_nz_lo = load_slice_lo(slot_nz, 7u);
                has_nz_hi = load_slice_hi(slot_nz, 7u);
            }

            var has_pz_lo: u32 = 0u;
            var has_pz_hi: u32 = 0u;
            if (lz < 7u) {
                has_pz_lo = bricks[base + (lz + 1u) * 2u];
                has_pz_hi = bricks[base + (lz + 1u) * 2u + 1u];
            } else {
                has_pz_lo = load_slice_lo(slot_pz, 0u);
                has_pz_hi = load_slice_hi(slot_pz, 0u);
            }

            let intr_lo = s_lo & has_nx_lo & has_px_lo & has_ny_lo & has_py_lo & has_nz_lo & has_pz_lo;
            let intr_hi = s_hi & has_nx_hi & has_px_hi & has_ny_hi & has_py_hi & has_nz_hi & has_pz_hi;

            let occ = countOneBits(s_lo) + countOneBits(s_hi);
            let intr = countOneBits(intr_lo) + countOneBits(intr_hi);
            occ_sum = occ_sum + occ;
            intr_sum = intr_sum + intr;
            bnd_sum = bnd_sum + (occ - intr);
        }
    }

    wg_occ[lane] = occ_sum;
    wg_intr[lane] = intr_sum;
    wg_bnd[lane] = bnd_sum;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
        if (lane < stride) {
            wg_occ[lane] = wg_occ[lane] + wg_occ[lane + stride];
            wg_intr[lane] = wg_intr[lane] + wg_intr[lane + stride];
            wg_bnd[lane] = wg_bnd[lane] + wg_bnd[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lane == 0u) {
        if (wg_occ[0] != 0u) {
            atomicAdd(&stats[0], wg_occ[0]);
        }
        if (wg_intr[0] != 0u) {
            atomicAdd(&stats[1], wg_intr[0]);
        }
        if (wg_bnd[0] != 0u) {
            atomicAdd(&stats[2], wg_bnd[0]);
        }
    }
}
