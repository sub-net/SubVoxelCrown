// Portable baseline WGSL compute shader: GPU point-cloud dense brick voxelizer.
//
// Scatters `array<vec4<f32>>` XYZ metric points into a dense 3D grid of `Brick64`
// (`16 u32` words per brick) via `atomicOr`, matching exact CPU `Brick64` bit layout:
//   local (lx, ly, lz) -> bit = ly * 8u + lx, word = lz * 2u + (bit >> 5u), mask = 1u << (bit & 31u).
// Validates under `naga::valid::Capabilities::empty()`.

struct VoxelizeParams {
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    inv_voxel_size: f32,
    lut_dim_x: u32,
    lut_dim_y: u32,
    lut_dim_z: u32,
    point_count: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: VoxelizeParams;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bricks: array<atomic<u32>>;

@compute @workgroup_size(256)
fn voxelize_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * params.dispatch_row_stride + gid.x;
    if (idx >= params.point_count) {
        return;
    }

    let p = points[idx];
    let vx = i32(floor((p.x - params.origin_x) * params.inv_voxel_size));
    let vy = i32(floor((p.y - params.origin_y) * params.inv_voxel_size));
    let vz = i32(floor((p.z - params.origin_z) * params.inv_voxel_size));

    let bx = vx >> 3u;
    let by = vy >> 3u;
    let bz = vz >> 3u;

    if (bx < 0 || by < 0 || bz < 0) {
        return;
    }
    let ubx = u32(bx);
    let uby = u32(by);
    let ubz = u32(bz);
    if (ubx >= params.lut_dim_x || uby >= params.lut_dim_y || ubz >= params.lut_dim_z) {
        return;
    }

    let lx = u32(vx & 7);
    let ly = u32(vy & 7);
    let lz = u32(vz & 7);

    let brick_idx = (ubz * params.lut_dim_y + uby) * params.lut_dim_x + ubx;
    let bit = ly * 8u + lx;
    let word_idx = brick_idx * 16u + lz * 2u + (bit >> 5u);
    let mask = 1u << (bit & 31u);

    atomicOr(&bricks[word_idx], mask);
}
