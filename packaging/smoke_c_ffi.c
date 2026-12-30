/*
 * C99 smoke test for libsub_voxelcrown.
 *
 * cc -std=c99 -Wall -Wextra -Werror -pedantic packaging/smoke_c_ffi.c \
 *    -Icrates/sub-voxelcrown-ffi/include \
 *    -L<libdir> -Wl,-rpath,<libdir> -lsub_voxelcrown -lm \
 *    -o smoke_c_ffi
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_voxelcrown.h"

#define SMOKE_PI 3.14159265358979323846f

static uint32_t popcount_u64(uint64_t x) {
    uint32_t c = 0;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        c++;
    }
    return c;
}

static size_t generate_synthetic_tree(float **out_pts) {
    /*
     * Deterministic synthetic tree:
     *  - Cylindrical stem: z in [0.05, 0.95] m, diameter 0.12 m (radius 0.06 m)
     *  - Porous crown shell + internal branches: z in [1.10, 2.50] m, radius ~0.70 m
     */
    const size_t stem_rings = 24;
    const size_t stem_per_ring = 36;
    const size_t crown_pts = 1800;
    const size_t leader_pts = 20;
    const size_t total = stem_rings * stem_per_ring + crown_pts + leader_pts;
    float *pts = (float *)malloc(total * 3U * sizeof(float));
    size_t idx = 0;
    size_t r;
    size_t a;
    size_t i;

    if (!pts) {
        return 0;
    }

    for (r = 0; r < stem_rings; r++) {
        float z = 0.05f + (0.90f * (float)r) / (float)(stem_rings - 1U);
        for (a = 0; a < stem_per_ring; a++) {
            float theta = (2.0f * SMOKE_PI * (float)a) / (float)stem_per_ring;
            float radius = 0.06f;
            pts[idx * 3U + 0U] = radius * cosf(theta);
            pts[idx * 3U + 1U] = radius * sinf(theta);
            pts[idx * 3U + 2U] = z;
            idx++;
        }
    }

    for (i = 0; i < crown_pts; i++) {
        /* Deterministic golden-angle spiral over a porous ellipsoidal crown. */
        float t = ((float)i + 0.5f) / (float)crown_pts;
        float phi = acosf(1.0f - 2.0f * t);
        float theta = 2.39996323f * (float)i;
        float radial_scale = (i % 3U == 0U) ? 0.55f : 0.92f;
        float sin_phi = sinf(phi);
        float x = 0.72f * radial_scale * sin_phi * cosf(theta);
        float y = 0.72f * radial_scale * sin_phi * sinf(theta);
        float z = 1.80f + 0.70f * radial_scale * cosf(phi);
        pts[idx * 3U + 0U] = x;
        pts[idx * 3U + 1U] = y;
        pts[idx * 3U + 2U] = z;
        idx++;
    }

    /* Central vertical leader through the crown so rays at z=1.80 m hit deterministically. */
    for (i = 0; i < leader_pts; i++) {
        pts[idx * 3U + 0U] = 0.0f;
        pts[idx * 3U + 1U] = 0.0f;
        pts[idx * 3U + 2U] = 1.00f + (1.00f * (float)i) / (float)(leader_pts - 1U);
        idx++;
    }

    *out_pts = pts;
    return idx;
}

int main(void) {
    const char *ver = sub_voxelcrown_version();
    float *pts = NULL;
    size_t point_count = 0;
    SubVoxelGrid *grid = NULL;
    SubVoxelGrid *decoded = NULL;
    SubGridInfo info;
    SubGridInfo decoded_info;
    const SubBrick64 *bricks = NULL;
    const SubBrickCoord *coords = NULL;
    size_t brick_count = 0;
    const uint64_t *raw_words = NULL;
    size_t raw_brick_count = 0;
    const SubBrick64 *dec_bricks = NULL;
    const SubBrickCoord *dec_coords = NULL;
    size_t dec_brick_count = 0;
    SubCanopyMetrics metrics;
    SubCaliperEstimate caliper;
    uint8_t *svc_bytes = NULL;
    size_t svc_len = 0;
    uint32_t counted_voxels = 0;
    int32_t rc;
    size_t i;
    size_t lz;

    if (!ver || strcmp(ver, SUB_VOXELCROWN_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke: version mismatch (got %s, expected %s)\n",
                ver ? ver : "(null)", SUB_VOXELCROWN_VERSION_STRING);
        return 1;
    }
    printf("version %s\n", ver);

    /* 1. Null-pointer validation */
    rc = sub_voxelcrown_grid_from_points(NULL, 10, 0.05f, &grid);
    if (rc != SUB_VOXELCROWN_ERR_NULL) {
        fprintf(stderr, "smoke: expected SUB_VOXELCROWN_ERR_NULL, got %d\n", rc);
        return 1;
    }
    if (sub_voxelcrown_error_code() != SUB_VOXELCROWN_ERR_NULL ||
        !sub_voxelcrown_error() || sub_voxelcrown_error()[0] == '\0') {
        fprintf(stderr, "smoke: expected non-empty thread-local error after NULL call\n");
        return 1;
    }

    /* 2. Generate synthetic tree and voxelize */
    point_count = generate_synthetic_tree(&pts);
    if (point_count == 0 || !pts) {
        fprintf(stderr, "smoke: failed to allocate synthetic tree points\n");
        return 1;
    }

    rc = sub_voxelcrown_grid_from_points(pts, point_count, 0.05f, &grid);
    if (rc != SUB_VOXELCROWN_OK || !grid) {
        fprintf(stderr, "smoke: grid_from_points failed (%d): %s\n",
                rc, sub_voxelcrown_error());
        free(pts);
        return 1;
    }

    rc = sub_voxelcrown_grid_info(grid, &info);
    if (rc != SUB_VOXELCROWN_OK || info.brick_count == 0 || info.occupied_voxels == 0) {
        fprintf(stderr, "smoke: grid_info invalid (rc=%d bricks=%u occ=%u)\n",
                rc, (unsigned)info.brick_count, (unsigned)info.occupied_voxels);
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }
    printf("grid: bricks=%u occupied_voxels=%u voxel_size=%.3f m\n",
           (unsigned)info.brick_count,
           (unsigned)info.occupied_voxels,
           (double)info.voxel_size_m);

    /* 3. Inspect raw uint64_t[8] brick buffer (zero-copy) */
    rc = sub_voxelcrown_grid_bricks(grid, &bricks, &coords, &brick_count);
    if (rc != SUB_VOXELCROWN_OK || !bricks || !coords || brick_count != (size_t)info.brick_count) {
        fprintf(stderr, "smoke: grid_bricks failed (rc=%d count=%zu)\n", rc, brick_count);
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }

    raw_words = sub_voxelcrown_grid_brick_words(grid, &raw_brick_count);
    if (!raw_words || raw_brick_count != brick_count) {
        fprintf(stderr, "smoke: grid_brick_words mismatch (%zu vs %zu)\n",
                raw_brick_count, brick_count);
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }

    for (i = 0; i < brick_count; i++) {
        for (lz = 0; lz < 8U; lz++) {
            uint64_t w_struct = bricks[i].slices[lz];
            uint64_t w_raw = raw_words[i * 8U + lz];
            if (w_struct != w_raw) {
                fprintf(stderr, "smoke: raw brick word mismatch at brick %zu slice %zu\n", i, lz);
                sub_voxelcrown_grid_free(grid);
                free(pts);
                return 1;
            }
            counted_voxels += popcount_u64(w_raw);
        }
    }
    if (counted_voxels != info.occupied_voxels) {
        fprintf(stderr, "smoke: popcount mismatch (%u vs %u)\n",
                (unsigned)counted_voxels, (unsigned)info.occupied_voxels);
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }

    /* 4. CanopyMetrics */
    memset(&metrics, 0, sizeof(metrics));
    rc = sub_voxelcrown_compute_metrics(grid, pts, point_count, &metrics);
    if (rc != SUB_VOXELCROWN_OK ||
        !(metrics.voxel_volume_m3 > 0.0f) ||
        !(metrics.hull_volume_m3 > 0.0f) ||
        metrics.porosity_ratio < 0.0f || metrics.porosity_ratio > 1.0f ||
        !(metrics.canopy_height_m > 1.0f) ||
        metrics.occupied_voxels != info.occupied_voxels) {
        fprintf(stderr, "smoke: compute_metrics invalid (rc=%d ev=%.4f hull=%.4f por=%.3f h=%.3f)\n",
                rc,
                (double)metrics.voxel_volume_m3,
                (double)metrics.hull_volume_m3,
                (double)metrics.porosity_ratio,
                (double)metrics.canopy_height_m);
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }
    printf("metrics: ev=%.4f m^3 hull=%.4f m^3 porosity=%.3f lwa=%.3f m^2 height=%.2f m\n",
           (double)metrics.voxel_volume_m3,
           (double)metrics.hull_volume_m3,
           (double)metrics.porosity_ratio,
           (double)metrics.leaf_wall_area_m2,
           (double)metrics.canopy_height_m);

    /* 5. CaliperEstimate on cylindrical stem band */
    memset(&caliper, 0, sizeof(caliper));
    rc = sub_voxelcrown_fit_caliper(pts, point_count, 0.15f, 0.90f, &caliper);
    if (rc != SUB_VOXELCROWN_OK ||
        caliper.valid_slices == 0 ||
        caliper.caliper_m < 0.08f || caliper.caliper_m > 0.16f ||
        caliper.caliper_rmse_m > 0.015f) {
        fprintf(stderr, "smoke: fit_caliper invalid (rc=%d d=%.4f m rmse=%.5f m slices=%u): %s\n",
                rc,
                (double)caliper.caliper_m,
                (double)caliper.caliper_rmse_m,
                (unsigned)caliper.valid_slices,
                sub_voxelcrown_error());
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }
    printf("caliper: d=%.4f m rmse=%.5f m valid_slices=%u\n",
           (double)caliper.caliper_m,
           (double)caliper.caliper_rmse_m,
           (unsigned)caliper.valid_slices);

    /* 5b. Wide Z-span caliper guard (must reject with ERR_ARG, no OOM abort) */
    rc = sub_voxelcrown_fit_caliper(pts, point_count, 0.0f, 1.0e8f, &caliper);
    if (rc != SUB_VOXELCROWN_ERR_ARG) {
        fprintf(stderr, "smoke: expected SUB_VOXELCROWN_ERR_ARG for wide Z span, got %d\n", rc);
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }

    /* 6. SVC1 compressed wire round-trip */
    rc = sub_voxelcrown_encode_svc1(grid, true, &svc_bytes, &svc_len);
    if (rc != SUB_VOXELCROWN_OK || !svc_bytes || svc_len < 48U ||
        memcmp(svc_bytes, "SVC1", 4) != 0) {
        fprintf(stderr, "smoke: encode_svc1 failed (rc=%d len=%zu): %s\n",
                rc, svc_len, sub_voxelcrown_error());
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }
    printf("svc1: encoded %zu bytes (%.2f B/brick)\n",
           svc_len, (double)svc_len / (double)info.brick_count);

    rc = sub_voxelcrown_decode_svc1(svc_bytes, svc_len, &decoded);
    sub_voxelcrown_bytes_free(svc_bytes, svc_len);
    svc_bytes = NULL;
    svc_len = 0;
    if (rc != SUB_VOXELCROWN_OK || !decoded) {
        fprintf(stderr, "smoke: decode_svc1 failed (rc=%d): %s\n",
                rc, sub_voxelcrown_error());
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }

    rc = sub_voxelcrown_grid_info(decoded, &decoded_info);
    if (rc != SUB_VOXELCROWN_OK ||
        decoded_info.brick_count != info.brick_count ||
        decoded_info.occupied_voxels != info.occupied_voxels) {
        fprintf(stderr, "smoke: decoded grid_info mismatch\n");
        sub_voxelcrown_grid_free(decoded);
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }

    rc = sub_voxelcrown_grid_bricks(decoded, &dec_bricks, &dec_coords, &dec_brick_count);
    if (rc != SUB_VOXELCROWN_OK || dec_brick_count != brick_count ||
        memcmp(dec_bricks, bricks, brick_count * sizeof(SubBrick64)) != 0 ||
        memcmp(dec_coords, coords, brick_count * sizeof(SubBrickCoord)) != 0) {
        fprintf(stderr, "smoke: SVC1 round-trip brick data mismatch\n");
        sub_voxelcrown_grid_free(decoded);
        sub_voxelcrown_grid_free(grid);
        free(pts);
        return 1;
    }

    /* 7. DDA raycast, SVF, and variable-rate spray map */
    {
        const float origin[3] = {-2.5f, 0.0f, 1.80f};
        const float dir[3] = {1.0f, 0.0f, 0.0f};
        const float svf_origin[3] = {0.0f, 0.0f, 0.50f};
        bool hit = false;
        SubRayHit ray_hit;
        float svf = -1.0f;
        SubSprayInput spray_in[2];
        SubSprayCell spray_out[2];

        memset(&ray_hit, 0, sizeof(ray_hit));
        rc = sub_voxelcrown_raycast(decoded, origin, dir, 10.0f, &hit, &ray_hit);
        if (rc != SUB_VOXELCROWN_OK || !hit || !(ray_hit.distance_m > 0.0f)) {
            fprintf(stderr, "smoke: raycast failed (rc=%d hit=%d dist=%.3f)\n",
                    rc, (int)hit, (double)ray_hit.distance_m);
            sub_voxelcrown_grid_free(decoded);
            sub_voxelcrown_grid_free(grid);
            free(pts);
            return 1;
        }

        rc = sub_voxelcrown_compute_svf(decoded, svf_origin, 64U, &svf);
        if (rc != SUB_VOXELCROWN_OK || svf < 0.0f || svf > 1.0f) {
            fprintf(stderr, "smoke: compute_svf failed (rc=%d svf=%.3f)\n", rc, (double)svf);
            sub_voxelcrown_grid_free(decoded);
            sub_voxelcrown_grid_free(grid);
            free(pts);
            return 1;
        }

        spray_in[0].tree_id = 1U;
        spray_in[0].x_m = 0.0f;
        spray_in[0].y_m = 0.0f;
        spray_in[0].effective_volume_m3 = metrics.voxel_volume_m3;
        spray_in[0].porosity_ratio = metrics.porosity_ratio;

        spray_in[1].tree_id = 2U;
        spray_in[1].x_m = 3.0f;
        spray_in[1].y_m = 0.0f;
        spray_in[1].effective_volume_m3 = 0.0f;
        spray_in[1].porosity_ratio = 1.0f;

        rc = sub_voxelcrown_compute_spray_map(spray_in, 2U, NULL, spray_out);
        if (rc != SUB_VOXELCROWN_OK ||
            !(spray_out[0].dose_l_ha > 0.0f) || spray_out[0].shutoff ||
            spray_out[1].dose_l_ha != 0.0f || !spray_out[1].shutoff) {
            fprintf(stderr, "smoke: spray_map invalid (rc=%d d0=%.2f s0=%d d1=%.2f s1=%d)\n",
                    rc,
                    (double)spray_out[0].dose_l_ha, (int)spray_out[0].shutoff,
                    (double)spray_out[1].dose_l_ha, (int)spray_out[1].shutoff);
            sub_voxelcrown_grid_free(decoded);
            sub_voxelcrown_grid_free(grid);
            free(pts);
            return 1;
        }
        printf("dda: hit=%.3f m svf=%.3f spray_dose=%.1f L/ha (gap shutoff ok)\n",
               (double)ray_hit.distance_m,
               (double)svf,
               (double)spray_out[0].dose_l_ha);
    }

    /* 8. Clean release */
    sub_voxelcrown_grid_free(decoded);
    sub_voxelcrown_grid_free(grid);
    sub_voxelcrown_grid_free(NULL);
    sub_voxelcrown_bytes_free(NULL, 0U);
    free(pts);

    printf("smoke_c_ffi: PASS\n");
    return 0;
}
