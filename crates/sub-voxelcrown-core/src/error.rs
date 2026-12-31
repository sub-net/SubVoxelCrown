//! Error types for `sub-voxelcrown-core`.

use core::fmt;

/// Error returned by sparse voxel grid, wire codec, canopy, DDA, and registration operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Voxel size in metres must be finite and strictly positive.
    InvalidVoxelSize,
    /// Grid origin coordinates must all be finite.
    InvalidOrigin,
    /// Input point cloud contains a NaN or infinite coordinate.
    NonFinitePoint,
    /// Mapped brick coordinate exceeded the signed 16-bit range (`-32768..=32767`).
    CoordinateOutOfRange,
    /// Operation requires a non-empty point cloud.
    EmptyPointCloud,
    /// Operation requires more input points than supplied.
    InsufficientPoints,
    /// An algorithm parameter was invalid.
    InvalidParameter(&'static str),
    /// SVC1 stream magic header did not match `"SVC1"`.
    InvalidMagic,
    /// SVC1 stream format version is not supported.
    UnsupportedVersion(u8),
    /// SVC1 stream header contains unknown flag bits.
    UnsupportedFlags(u8),
    /// SVC1 stream header reserved field is non-zero.
    NonZeroReserved,
    /// SVC1 header CRC32C check failed.
    HeaderCrcMismatch,
    /// Input buffer ended before the declared payload was complete.
    TruncatedInput,
    /// Input buffer contained unexpected trailing bytes after the payload.
    TrailingBytes,
    /// Declared brick or stream count exceeds safe decoding limits.
    AllocationLimitExceeded,
    /// Brick coordinates were not strictly sorted in ascending Morton order or contained duplicates.
    UnsortedOrDuplicateBricks,
    /// Header `occupied_voxels` did not match the decoded brick bitmasks.
    OccupiedCountMismatch,
    /// Header `bbox_bricks` did not match the decoded brick coordinates.
    InvalidBbox,
    /// Compressed SVC1 payload or rANS stream was malformed.
    CorruptCompressedStream(&'static str),
    /// Iterative optimization failed to converge to a valid solution.
    ConvergenceFailed,
    /// Input geometry was degenerate (e.g., collinear or zero-variance points).
    DegenerateGeometry,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVoxelSize => f.write_str("voxel_size_m must be finite and > 0"),
            Self::InvalidOrigin => f.write_str("origin_xyz_m coordinates must be finite"),
            Self::NonFinitePoint => f.write_str("point cloud contains non-finite coordinate"),
            Self::CoordinateOutOfRange => f.write_str("brick coordinate out of i16 range"),
            Self::EmptyPointCloud => f.write_str("point cloud is empty"),
            Self::InsufficientPoints => f.write_str("insufficient points for operation"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::InvalidMagic => f.write_str("invalid SVC1 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SVC1 version: {v}"),
            Self::UnsupportedFlags(flags) => write!(f, "unsupported SVC1 flags: 0x{flags:02x}"),
            Self::NonZeroReserved => f.write_str("SVC1 reserved field must be zero"),
            Self::HeaderCrcMismatch => f.write_str("SVC1 header CRC32C mismatch"),
            Self::TruncatedInput => f.write_str("truncated SVC1 input"),
            Self::TrailingBytes => f.write_str("unexpected trailing bytes in SVC1 input"),
            Self::AllocationLimitExceeded => {
                f.write_str("SVC1 declared element count exceeds safety limit")
            }
            Self::UnsortedOrDuplicateBricks => {
                f.write_str("brick coordinates must be strictly ascending in Morton order")
            }
            Self::OccupiedCountMismatch => {
                f.write_str("SVC1 header occupied_voxels does not match decoded bricks")
            }
            Self::InvalidBbox => {
                f.write_str("SVC1 header bbox_bricks does not match decoded coords")
            }
            Self::CorruptCompressedStream(msg) => {
                write!(f, "corrupt compressed SVC1 stream: {msg}")
            }
            Self::ConvergenceFailed => f.write_str("iterative solver failed to converge"),
            Self::DegenerateGeometry => f.write_str("degenerate input geometry"),
        }
    }
}

impl core::error::Error for Error {}
