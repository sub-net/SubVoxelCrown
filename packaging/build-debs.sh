#!/usr/bin/env bash
set -euo pipefail

# Build Debian packages for SubVoxelCrown:
#   - sub-voxelcrown_<ver>-1_<arch>.deb
#   - libsubvoxelcrown0_<ver>-1_<arch>.deb
#   - libsubvoxelcrown-dev_<ver>-1_<arch>.deb
#   - SHA256SUMS
#
# Uses dpkg-deb --root-owner-group, dpkg-shlibdeps, and apparent-size Installed-Size.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR=""
VERSION=""
ARCH=""
MULTIARCH=""
BIN_DIR=""
MAINTAINER="Sub-Net e.U. <info@sub-net.at>"
HOMEPAGE="https://git.exil.es/algo/SubVoxelCrown"

usage() {
    cat <<'EOF'
Usage: packaging/build-debs.sh --out-dir <DIR> [options]

Options:
  --out-dir <DIR>       Output directory for .deb packages and SHA256SUMS (required)
  --bin-dir <DIR>       Directory containing built sub-voxelcrown, libsub_voxelcrown.so, libsub_voxelcrown.a
                        (defaults to ${CARGO_TARGET_DIR:-target}/release)
  --version <VER>       Package upstream version, e.g. 0.1.0 or v0.1.0 (defaults to Cargo.toml workspace version)
  --arch <ARCH>         Debian architecture (defaults to dpkg-architecture -qDEB_HOST_ARCH)
  --multiarch <TUPLE>   Debian multiarch tuple (defaults to dpkg-architecture -qDEB_HOST_MULTIARCH)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --bin-dir)
            BIN_DIR="$2"
            shift 2
            ;;
        --version)
            VERSION="$2"
            shift 2
            ;;
        --arch)
            ARCH="$2"
            shift 2
            ;;
        --multiarch)
            MULTIARCH="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${OUT_DIR}" ]]; then
    echo "error: --out-dir is required" >&2
    usage >&2
    exit 2
fi

CARGO_VERSION="$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${REPO_ROOT}/Cargo.toml")"
HEADER_SRC="${REPO_ROOT}/crates/sub-voxelcrown-ffi/include/sub_voxelcrown.h"
HEADER_VERSION="$(awk -F'"' '/^#define SUB_VOXELCROWN_VERSION_STRING[[:space:]]+"/ { print $2; exit }' "${HEADER_SRC}")"

if [[ -z "${VERSION}" ]]; then
    VERSION="${CARGO_VERSION}"
fi
VERSION="${VERSION#v}"
if [[ ! "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([~+-][0-9A-Za-z.+~-]+)?$ ]]; then
    echo "error: invalid version '${VERSION}'" >&2
    exit 2
fi
if [[ "${VERSION}" != "${CARGO_VERSION}" ]]; then
    echo "error: requested version '${VERSION}' does not match Cargo.toml workspace version '${CARGO_VERSION}'" >&2
    exit 1
fi
if [[ "${VERSION}" != "${HEADER_VERSION}" ]]; then
    echo "error: requested version '${VERSION}' does not match SUB_VOXELCROWN_VERSION_STRING '${HEADER_VERSION}' in ${HEADER_SRC}" >&2
    exit 1
fi

SOVERSION="${VERSION%%.*}"
DEB_VERSION="${VERSION}-1"

if [[ -z "${ARCH}" ]]; then
    ARCH="$(dpkg-architecture -qDEB_HOST_ARCH 2>/dev/null || dpkg --print-architecture)"
fi
if [[ -z "${MULTIARCH}" ]]; then
    MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"
fi
if [[ -z "${BIN_DIR}" ]]; then
    BIN_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/release"
fi

CLI_BIN="${BIN_DIR}/sub-voxelcrown"
SO_BIN="${BIN_DIR}/libsub_voxelcrown.so"
A_BIN="${BIN_DIR}/libsub_voxelcrown.a"
PC_TEMPLATE="${REPO_ROOT}/crates/sub-voxelcrown-ffi/sub-voxelcrown.pc.in"
LICENSE_SRC="${REPO_ROOT}/LICENSE"
README_SRC="${REPO_ROOT}/README.md"

for req in "${CLI_BIN}" "${SO_BIN}" "${A_BIN}" "${HEADER_SRC}" "${PC_TEMPLATE}" "${LICENSE_SRC}" "${README_SRC}"; do
    if [[ ! -f "${req}" ]]; then
        echo "error: required build artifact or source file missing: ${req}" >&2
        exit 1
    fi
done

# Verify SONAME embedded in shared library matches libsub_voxelcrown.so.<SOVERSION>.
EXPECTED_SONAME="libsub_voxelcrown.so.${SOVERSION}"
ACTUAL_SONAME="$(readelf -d "${SO_BIN}" | awk '/\(SONAME\)/ && !s { gsub(/^\[|\]$/, "", $NF); s = $NF } END { print s }')"
if [[ "${ACTUAL_SONAME}" != "${EXPECTED_SONAME}" ]]; then
    echo "error: SONAME mismatch in ${SO_BIN}: got '${ACTUAL_SONAME}', expected '${EXPECTED_SONAME}'" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

write_copyright() {
    local dst="$1"
    cat > "${dst}" <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: SubVoxelCrown
Upstream-Contact: Sub-Net e.U. <info@sub-net.at>
Source: https://git.exil.es/algo/SubVoxelCrown

Files: *
Copyright: 2026 Sub-Net e.U. and SubVoxelCrown contributors
License: MIT
 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:
 .
 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.
 .
 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
EOF
    chmod 0644 "${dst}"
}

compute_shlib_depends() {
    local elf_path="$1"
    local fallback="libc6 (>= 2.34), libgcc-s1"
    if ! command -v dpkg-shlibdeps >/dev/null 2>&1; then
        printf '%s' "${fallback}"
        return 0
    fi
    local work="${STAGE}/shlibdeps"
    mkdir -p "${work}/debian"
    cat > "${work}/debian/control" <<EOF
Source: sub-voxelcrown
Maintainer: ${MAINTAINER}

Package: sub-voxelcrown
Architecture: ${ARCH}
EOF
    local out
    if out="$(cd "${work}" && dpkg-shlibdeps -O "${elf_path}" 2>/dev/null)"; then
        local deps
        deps="$(printf '%s\n' "${out}" | awk -F'^shlibs:Depends=' 'NF == 2 && !d { d = $2 } END { print d }')"
        if [[ -n "${deps}" ]]; then
            printf '%s' "${deps}"
            return 0
        fi
    fi
    printf '%s' "${fallback}"
}

installed_size_kb() {
    local root="$1"
    du -sk --apparent-size --exclude=DEBIAN "${root}" | awk '{ print $1 }'
}

# 1. sub-voxelcrown (CLI)
CLI_ROOT="${STAGE}/sub-voxelcrown"
install -d -m 0755 \
    "${CLI_ROOT}/DEBIAN" \
    "${CLI_ROOT}/usr/bin" \
    "${CLI_ROOT}/usr/share/doc/sub-voxelcrown"
install -m 0755 "${CLI_BIN}" "${CLI_ROOT}/usr/bin/sub-voxelcrown"
write_copyright "${CLI_ROOT}/usr/share/doc/sub-voxelcrown/copyright"
install -m 0644 "${README_SRC}" "${CLI_ROOT}/usr/share/doc/sub-voxelcrown/README.md"

CLI_DEPENDS="$(compute_shlib_depends "${CLI_ROOT}/usr/bin/sub-voxelcrown")"
CLI_SIZE="$(installed_size_kb "${CLI_ROOT}")"
cat > "${CLI_ROOT}/DEBIAN/control" <<EOF
Package: sub-voxelcrown
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Maintainer: ${MAINTAINER}
Installed-Size: ${CLI_SIZE}
Section: utils
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${CLI_DEPENDS}
Description: Sparse 8x8x8 bitmask 3D canopy voxelizer and analyzer CLI
 SubVoxelCrown voxelizes 3D vegetation point clouds into sparse 8x8x8
 bitmask bricks (SVC1), computes porosity-aware effective canopy volume,
 aligns multi-temporal scans via Fast GICP, estimates trunk caliper, and
 runs 3D DDA raycasting for sky-view factor and spray penetration analysis.
 .
 This package installs /usr/bin/sub-voxelcrown.
EOF

CLI_DEB="${OUT_DIR}/sub-voxelcrown_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${CLI_ROOT}" "${CLI_DEB}" >/dev/null

# 2. libsubvoxelcrown0 (shared library)
LIB_PKG="libsubvoxelcrown${SOVERSION}"
LIB_ROOT="${STAGE}/${LIB_PKG}"
install -d -m 0755 \
    "${LIB_ROOT}/DEBIAN" \
    "${LIB_ROOT}/usr/lib/${MULTIARCH}" \
    "${LIB_ROOT}/usr/share/doc/${LIB_PKG}"
install -m 0644 "${SO_BIN}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_voxelcrown.so.${VERSION}"
ln -s "libsub_voxelcrown.so.${VERSION}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_voxelcrown.so.${SOVERSION}"
write_copyright "${LIB_ROOT}/usr/share/doc/${LIB_PKG}/copyright"

printf 'activate-noawait ldconfig\n' > "${LIB_ROOT}/DEBIAN/triggers"
chmod 0644 "${LIB_ROOT}/DEBIAN/triggers"
printf 'libsub_voxelcrown %s %s (>= %s)\n' "${SOVERSION}" "${LIB_PKG}" "${VERSION}" > "${LIB_ROOT}/DEBIAN/shlibs"
chmod 0644 "${LIB_ROOT}/DEBIAN/shlibs"

LIB_DEPENDS="$(compute_shlib_depends "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_voxelcrown.so.${VERSION}")"
LIB_SIZE="$(installed_size_kb "${LIB_ROOT}")"
cat > "${LIB_ROOT}/DEBIAN/control" <<EOF
Package: ${LIB_PKG}
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINTAINER}
Installed-Size: ${LIB_SIZE}
Section: libs
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${LIB_DEPENDS}
Description: SubVoxelCrown C99 canopy voxelizer runtime library
 Shared library for sparse 8x8x8 bitmask canopy voxelization, effective
 volume metrics, Fast GICP registration, trunk caliper fitting, 3D DDA
 raycasting, and SVC1 serialization.
EOF

LIB_DEB="${OUT_DIR}/${LIB_PKG}_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${LIB_ROOT}" "${LIB_DEB}" >/dev/null

# 3. libsubvoxelcrown-dev (header, static lib, unversioned .so symlink, pkg-config)
DEV_ROOT="${STAGE}/libsubvoxelcrown-dev"
install -d -m 0755 \
    "${DEV_ROOT}/DEBIAN" \
    "${DEV_ROOT}/usr/include" \
    "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig" \
    "${DEV_ROOT}/usr/share/doc/libsubvoxelcrown-dev"
install -m 0644 "${HEADER_SRC}" "${DEV_ROOT}/usr/include/sub_voxelcrown.h"
ln -s "libsub_voxelcrown.so.${SOVERSION}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_voxelcrown.so"
install -m 0644 "${A_BIN}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_voxelcrown.a"
sed \
    -e "s|@PREFIX@|/usr|g" \
    -e "s|@LIBDIR@|\${exec_prefix}/lib/${MULTIARCH}|g" \
    -e "s|@INCLUDEDIR@|\${prefix}/include|g" \
    -e "s|@VERSION@|${VERSION}|g" \
    "${PC_TEMPLATE}" > "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-voxelcrown.pc"
chmod 0644 "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-voxelcrown.pc"
write_copyright "${DEV_ROOT}/usr/share/doc/libsubvoxelcrown-dev/copyright"

DEV_SIZE="$(installed_size_kb "${DEV_ROOT}")"
cat > "${DEV_ROOT}/DEBIAN/control" <<EOF
Package: libsubvoxelcrown-dev
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINTAINER}
Installed-Size: ${DEV_SIZE}
Section: libdevel
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${LIB_PKG} (= ${DEB_VERSION})
Description: SubVoxelCrown C99 canopy voxelizer development files
 Header (sub_voxelcrown.h), static library, development shared-library
 symlink, and pkg-config metadata for libsub_voxelcrown.
EOF

DEV_DEB="${OUT_DIR}/libsubvoxelcrown-dev_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${DEV_ROOT}" "${DEV_DEB}" >/dev/null

(
    cd "${OUT_DIR}"
    sha256sum \
        "$(basename "${CLI_DEB}")" \
        "$(basename "${LIB_DEB}")" \
        "$(basename "${DEV_DEB}")" > SHA256SUMS
)

echo "Built packages in ${OUT_DIR}:"
ls -lh "${CLI_DEB}" "${LIB_DEB}" "${DEV_DEB}" "${OUT_DIR}/SHA256SUMS"
