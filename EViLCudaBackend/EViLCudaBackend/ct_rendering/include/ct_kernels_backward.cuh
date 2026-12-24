#pragma once

#include "ct_rendering_config.h"
#include "ct_kernel_utils.cuh"
#include "ct_buffer_utils.h"
#include "helper_math.h"
#include "utils.h"
#include <cstdint>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

namespace evil::ct_rendering::kernels::backward {

    template <DensityFalloff density_falloff>
    __global__ void preprocess_backward_cu(
        const float3* __restrict__ means,
        const float3* __restrict__ scales,
        const float4* __restrict__ rotations,
        const float* __restrict__ densities,
        const float4* __restrict__ w2c,
        const uint* __restrict__ primitive_n_touched_tiles,
        const float4* __restrict__ grad_MT1,
        const float4* __restrict__ grad_MT2,
        const float4* __restrict__ grad_MT3,
        float3* __restrict__ grad_means,
        float3* __restrict__ grad_scales,
        float4* __restrict__ grad_rotations,
        float* __restrict__ grad_densities,
        float* __restrict__ densification_info,
        const uint n_primitives,
        const float max_focal)
    {
        const uint primitive_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (primitive_idx >= n_primitives) return;

        // gradients are not zero-initialized
        if (primitive_n_touched_tiles[primitive_idx] == 0) {
            grad_means[primitive_idx] = make_float3(0.0f);
            grad_scales[primitive_idx] = make_float3(0.0f);
            grad_rotations[primitive_idx] = make_float4(0.0f);
            return;
        }

        // load camera data
        const float4 M1 = w2c[0];
        const float4 M2 = w2c[1];
        const float4 M3 = w2c[2];
        const float3 M_c1 = make_float3(M1.x, M2.x, M3.x);
        const float3 M_c2 = make_float3(M1.y, M2.y, M3.y);
        const float3 M_c3 = make_float3(M1.z, M2.z, M3.z);

        // load attributes
        const float3 position = means[primitive_idx];
        const float3 raw_scale = scales[primitive_idx];
        const float4 raw_rotation = rotations[primitive_idx];
        const float raw_density = densities[primitive_idx];

        // activations
        const float3 original_scale = expf(raw_scale);
        float quaternion_norm_sq;
        const mat3x3 R = convert_quaternion_to_rotation_matrix(raw_rotation, quaternion_norm_sq);

        // compute view-space z aka depth
        const float z = dot(make_float3(M3), position) + M3.w;

        // anti-aliasing filter
        const float filter_scale_view = z / max_focal; // can be negative but it's fine as only the squared value is used
        const float filter_variance_view = ModeTraits<density_falloff>::antialiasing_variance * filter_scale_view * filter_scale_view;
        const float3 original_variance = original_scale * original_scale;
        const float3 variance = original_variance + filter_variance_view;
        const float3 scale = make_float3(sqrtf(variance.x), sqrtf(variance.y), sqrtf(variance.z));

        // load MT gradient
        const float4 dL_dMT1 = grad_MT1[primitive_idx];
        const float4 dL_dMT2 = grad_MT2[primitive_idx];
        const float4 dL_dMT3 = grad_MT3[primitive_idx];
        const float3 dL_dMT_c1 = make_float3(dL_dMT1.x, dL_dMT2.x, dL_dMT3.x);
        const float3 dL_dMT_c2 = make_float3(dL_dMT1.y, dL_dMT2.y, dL_dMT3.y);
        const float3 dL_dMT_c3 = make_float3(dL_dMT1.z, dL_dMT2.z, dL_dMT3.z);
        const float3 dL_dMT_c4 = make_float3(dL_dMT1.w, dL_dMT2.w, dL_dMT3.w);

        // position gradient from MT
        const float3 dL_dposition_from_MT = make_float3(
            dot(M_c1, dL_dMT_c4),
            dot(M_c2, dL_dMT_c4),
            dot(M_c3, dL_dMT_c4)
        );

        // scale gradient from MT
        const float3 R_c1 = make_float3(R.m11, R.m21, R.m31);
        const float3 R_c2 = make_float3(R.m12, R.m22, R.m32);
        const float3 R_c3 = make_float3(R.m13, R.m23, R.m33);
        const float3 dL_dscale_from_MT = make_float3(
            dot(make_float3(dot(make_float3(M1), R_c1), dot(make_float3(M2), R_c1), dot(make_float3(M3), R_c1)), dL_dMT_c1),
            dot(make_float3(dot(make_float3(M1), R_c2), dot(make_float3(M2), R_c2), dot(make_float3(M3), R_c2)), dL_dMT_c2),
            dot(make_float3(dot(make_float3(M1), R_c3), dot(make_float3(M2), R_c3), dot(make_float3(M3), R_c3)), dL_dMT_c3)
        );
        const float3 dL_doriginal_scale_from_MT = dL_dscale_from_MT * original_scale / scale;

        // rotation gradient from MT
        const mat3x3 dL_dR = {
            dot(M_c1, dL_dMT_c1) * scale.x, dot(M_c1, dL_dMT_c2) * scale.y, dot(M_c1, dL_dMT_c3) * scale.z,
            dot(M_c2, dL_dMT_c1) * scale.x, dot(M_c2, dL_dMT_c2) * scale.y, dot(M_c2, dL_dMT_c3) * scale.z,
            dot(M_c3, dL_dMT_c1) * scale.x, dot(M_c3, dL_dMT_c2) * scale.y, dot(M_c3, dL_dMT_c3) * scale.z
        };
        const float4 dL_drotation = convert_quaternion_to_rotation_matrix_backward(raw_rotation, dL_dR);
        grad_rotations[primitive_idx] = dL_drotation;

        // anti-aliasing filter backward (the blend backward stores dL/d(filtered density) in the density gradient buffer)
        const float determinant_original = original_scale.x * original_scale.y * original_scale.z;
        const float determinant_filtered = scale.x * scale.y * scale.z;
        const float dilation_factor = determinant_original / determinant_filtered;
        const float dL_ddensity_filtered = grad_densities[primitive_idx];
        const float dL_ddensity = dL_ddensity_filtered * dilation_factor;

        const float density = expf(raw_density);
        const float dL_ddilation_factor = dL_ddensity_filtered * density;
        const float dL_ddeterminant_original = dL_ddilation_factor / determinant_filtered;
        float3 dL_doriginal_scale_from_filter = dL_ddeterminant_original * make_float3(
            original_scale.y * original_scale.z,
            original_scale.x * original_scale.z,
            original_scale.x * original_scale.y
        );
        const float dL_ddilation_factor_ddeterminant_filtered = -dilation_factor / determinant_filtered;
        const float dL_ddeterminant_filtered = dL_ddilation_factor * dL_ddilation_factor_ddeterminant_filtered;
        const float3 dL_dscale = dL_ddeterminant_filtered * make_float3(
            scale.y * scale.z,
            scale.x * scale.z,
            scale.x * scale.y
        );
        // the factor 0.5 of the sqrt backward and the factor 2 of the square backward cancel
        const float3 dL_dvariance = dL_dscale / scale;
        dL_doriginal_scale_from_filter += dL_dvariance * original_scale;

        const float dL_dfilter_variance_view = dL_dvariance.x + dL_dvariance.y + dL_dvariance.z + dot(dL_dscale_from_MT / scale, make_float3(1.0f));
        const float dfilter_variance_view_dz = ModeTraits<density_falloff>::antialiasing_variance * filter_scale_view / max_focal;
        const float dL_dz = dL_dfilter_variance_view * dfilter_variance_view_dz;
        const float3 dL_dposition_from_filter = dL_dz * make_float3(M3);

        // log-density gradient
        grad_densities[primitive_idx] = dL_ddensity * density; // exp backward

        // full position gradient
        const float3 dL_dposition = dL_dposition_from_MT + dL_dposition_from_filter;
        grad_means[primitive_idx] = dL_dposition;

        // for the densification: count the renderings the primitive appeared in (its rendered contribution is accumulated in
        // blend_backward_cu) and accumulate the norm of its position gradient
        if (densification_info != nullptr) {
            const float z_scale = config::use_distance_scaling ? z * 0.5f : 1.0f;
            densification_info[primitive_idx] += 1.0f;
            densification_info[2 * n_primitives + primitive_idx] += length(dL_dposition * z_scale);
        }

        // full scale gradient
        const float3 dL_doriginal_scale = dL_doriginal_scale_from_MT + dL_doriginal_scale_from_filter;
        const float3 dL_draw_scale = original_scale * dL_doriginal_scale;
        grad_scales[primitive_idx] = dL_draw_scale;
    }

    // one warp per bucket of 32 instances: every lane owns one instance and iterates over all pixels of the tile;
    // without CLIP, the kernel processes the buckets of unclipped instances and the clipping path is compiled out
    template <DensityFalloff density_falloff, bool CLIP>
    __global__ void blend_backward_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_bucket_offsets,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float* __restrict__ primitive_density,
        const float* __restrict__ grad_optical_depth,
        const uint* __restrict__ bucket_tile_index,
        float4* __restrict__ grad_MT1,
        float4* __restrict__ grad_MT2,
        float4* __restrict__ grad_MT3,
        float* __restrict__ grad_density,
        float* __restrict__ rendered_contribution,
        const uint n_tiles,
        const uint width,
        const uint height,
        const uint grid_width,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y,
        const float near_plane,
        const float far_plane,
        const float* __restrict__ surface_stats,
        const float depth_band)
    {
        auto block = cg::this_thread_block();
        auto warp = cg::tiled_partition<32>(block);
        const uint bucket_idx = block.group_index().x + (CLIP ? tile_bucket_offsets[n_tiles - 1] : 0);
        const uint lane_idx = warp.thread_rank();

        const uint virtual_tile_idx = bucket_tile_index[bucket_idx];
        const uint tile_idx = CLIP ? virtual_tile_idx - n_tiles : virtual_tile_idx;
        const uint2 tile_instance_range = tile_instance_ranges[virtual_tile_idx];
        const int tile_n_primitives = tile_instance_range.y - tile_instance_range.x;
        const uint tile_first_bucket_offset = (virtual_tile_idx == 0) ? 0 : tile_bucket_offsets[virtual_tile_idx - 1];
        const int tile_bucket_idx = bucket_idx - tile_first_bucket_offset;

        const int tile_primitive_idx = tile_bucket_idx * 32 + lane_idx;
        const int instance_idx = tile_instance_range.x + tile_primitive_idx;
        const bool valid_primitive = tile_primitive_idx < tile_n_primitives;

        // tile metadata
        const uint2 tile_coords = {tile_idx % grid_width, tile_idx / grid_width};
        const uint2 start_pixel_coords = {tile_coords.x * config::tile_width, tile_coords.y * config::tile_height};
        const float2 tile_center = tile_center_ray(tile_coords, focal_x_rcp, focal_y_rcp, offset_x, offset_y);

        // expands the primitive around its expansion ray; called again after the pixel loop instead of keeping the expansion in registers
        const uint primitive_idx = valid_primitive ? instance_primitive_indices[instance_idx] : 0;
        auto hoist = [&](float4& plane_x, float4& plane_y, float4& MT3, float2& offset) {
            const float4 MT1 = valid_primitive ? primitive_MT1[primitive_idx] : make_float4(0.0f);
            const float4 MT2 = valid_primitive ? primitive_MT2[primitive_idx] : make_float4(0.0f);
            MT3 = valid_primitive ? primitive_MT3[primitive_idx] : make_float4(0.0f);
            offset = expansion_offset(MT1, MT2, MT3, tile_center, focal_x_rcp, focal_y_rcp);
            plane_x = MT1 - (tile_center.x + offset.x) * MT3;
            plane_y = MT2 - (tile_center.y + offset.y) * MT3;
            return expand_ray(plane_x, plane_y, MT3);
        };

        // load and hoist primitive data (see integrate_primitive); the depth numerator and its gradient are only needed for clipped
        // primitives and surface weighting and live in shared memory
        __shared__ Quadratic lane_depth_numerator[32], lane_dL_ddepth_numerator[32];
        Quadratic numerator_q, denominator_q;
        float determinant, depth;
        float2 offset;
        bool clip;
        {
            float4 plane_x, plane_y, MT3;
            const RayExpansion e = hoist(plane_x, plane_y, MT3, offset);
            numerator_q = squared_norm(e.m, e.dm_du, e.dm_dv);
            denominator_q = squared_norm(e.d, e.dd_du, e.dd_dv);
            determinant = dot(make_float3(MT3), e.d);
            depth = MT3.w;
            clip = CLIP && valid_primitive;
            if (clip || surface_stats != nullptr) {
                lane_depth_numerator[lane_idx] = triple_product(make_float3(MT3), e);
                lane_dL_ddepth_numerator[lane_idx] = {};
            }
        }
        const float density = valid_primitive ? primitive_density[primitive_idx] : 0.0f;

        // gradient accumulation
        Quadratic dL_dnumerator_accum = {}, dL_ddenominator_accum = {};
        float dL_ddeterminant_accum = 0.0f;
        float dL_ddepth_accum = 0.0f;
        float dL_ddensity_accum = 0.0f;
        float contribution_accum = 0.0f;

        __shared__ float collected_grad_optical_depth[32], collected_ray_length[32];
        __shared__ float3 collected_surface[32];

        // iterate over all pixels in the tile, 32 at a time
        for (int i = 0; i < config::block_size_blend; i += 32) {
            // collaboratively load the per-pixel gradients, scaled by the length of the pixel's ray (u, v, 1), and surface statistics
            {
                const uint local_idx = i + lane_idx;
                const uint2 pixel_coords = {start_pixel_coords.x + local_idx % config::tile_width, start_pixel_coords.y + local_idx / config::tile_width};
                const float2 ray_offset = tile_ray_offset(local_idx, focal_x_rcp, focal_y_rcp);
                const float u = tile_center.x + ray_offset.x;
                const float v = tile_center.y + ray_offset.y;
                const float ray_length = sqrtf(u * u + v * v + 1.0f);
                float grad_pixel = 0.0f;
                float3 surface_pixel = make_float3(0.0f);
                if (pixel_coords.x < width && pixel_coords.y < height) {
                    const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
                    const uint n_pixels = width * height;
                    grad_pixel = grad_optical_depth[pixel_idx] * ray_length;
                    if (surface_stats != nullptr) surface_pixel = make_float3(surface_stats[pixel_idx], surface_stats[n_pixels + pixel_idx], surface_stats[2 * n_pixels + pixel_idx]);
                }
                collected_grad_optical_depth[lane_idx] = grad_pixel;
                collected_ray_length[lane_idx] = ray_length;
                collected_surface[lane_idx] = surface_pixel;
            }
            warp.sync();

            // one row of the tile at a time: for a fixed dv the quadratics and their gradients are polynomials in du
            for (int j = 0; j < 32; j += config::tile_width) {
                const float dv = tile_ray_offset(i + j, focal_x_rcp, focal_y_rcp).y - offset.y;
                const float3 numerator_row = make_float3(numerator_q.a.x + dv * (numerator_q.a.z + dv * numerator_q.b.y), numerator_q.a.y + dv * numerator_q.b.x, numerator_q.a.w);
                const float3 denominator_row = make_float3(denominator_q.a.x + dv * (denominator_q.a.z + dv * denominator_q.b.y), denominator_q.a.y + dv * denominator_q.b.x, denominator_q.a.w);
                float3 dL_dnumerator_row = make_float3(0.0f), dL_ddenominator_row = make_float3(0.0f);
                float3 depth_numerator_row = make_float3(0.0f), dL_ddepth_numerator_row = make_float3(0.0f);
                if (CLIP || surface_stats != nullptr) {
                    const Quadratic depth_numerator_q = lane_depth_numerator[lane_idx];
                    depth_numerator_row = make_float3(depth_numerator_q.a.x + dv * (depth_numerator_q.a.z + dv * depth_numerator_q.b.y), depth_numerator_q.a.y + dv * depth_numerator_q.b.x, depth_numerator_q.a.w);
                }
                for (int k = 0; k < config::tile_width; k++) {
                    // pixels without gradient are skipped by the whole warp
                    const float grad_pixel = collected_grad_optical_depth[j + k];
                    if (grad_pixel == 0.0f || !valid_primitive) continue;

                    const float du = tile_ray_offset(k, focal_x_rcp, focal_y_rcp).x - offset.x;
                    const float numerator = numerator_row.x + du * (numerator_row.y + du * numerator_row.z);
                    const float denominator = denominator_row.x + du * (denominator_row.y + du * denominator_row.z);
                    if (numerator >= ModeTraits<density_falloff>::max_cutoff_sq * denominator) continue;
                    const float denominator_rsqrt = rsqrtf(denominator);
                    const float denominator_rcp = 1.0f / denominator;
                    const float rho_sq = numerator * denominator_rcp;
                    float dL_dnumerator, dL_ddenominator;
                    if (CLIP || surface_stats != nullptr) {
                        // surface weight (see surface_weight in ct_kernel_utils.cuh)
                        const float3 surface_pixel = collected_surface[j + k];
                        const float surface_alpha = fminf(surface_pixel.z, 1.0f);
                        const bool weighted = surface_alpha > 0.0f;
                        // the depth of the line's point closest to the center, which maps the near and far plane to local arc lengths
                        const float dz_ds = determinant * denominator_rsqrt;
                        const float z_mid = (depth_numerator_row.x + du * (depth_numerator_row.y + du * depth_numerator_row.z)) * denominator_rcp + depth;
                        float dz_ds_rcp, s_near, s_far, segment;
                        float3 dsegment_drho_sq_s_near_s_far = make_float3(0.0f);
                        if constexpr (CLIP) {
                            dz_ds_rcp = 1.0f / dz_ds;
                            s_near = (near_plane - z_mid) * dz_ds_rcp;
                            s_far = (far_plane - z_mid) * dz_ds_rcp;
                            segment = falloff_segment_integral<density_falloff>(rho_sq, s_near, s_far, &dsegment_drho_sq_s_near_s_far);
                        }
                        else segment = falloff_line_integral<density_falloff>(rho_sq, &dsegment_drho_sq_s_near_s_far.x);
                        if (segment == 0.0f) continue;
                        const float integral = segment * dz_ds;
                        float g, weight = 1.0f, delta, variance_rcp;
                        if (weighted) {
                            const float band = depth_band * surface_pixel.x;
                            const float surface_variance = surface_pixel.y + band * band;
                            variance_rcp = 1.0f / (dz_ds * dz_ds + surface_variance);
                            delta = z_mid - surface_pixel.x;
                            g = sqrtf(surface_variance * variance_rcp) * expf(-0.5f * delta * delta * variance_rcp);
                            weight = surface_alpha * g + (1.0f - surface_alpha);
                        }

                        // density gradient
                        dL_ddensity_accum += grad_pixel * integral * weight;
                        contribution_accum += density * collected_ray_length[j + k] * integral * weight;

                        // gradients of the hoisted quantities through the integral and the surface weight
                        const float dL_dintegral = grad_pixel * density * weight;
                        const float dL_dsegment = dL_dintegral * dz_ds;
                        const float dL_drho_sq = dL_dsegment * dsegment_drho_sq_s_near_s_far.x;
                        float dL_ddz_ds = dL_dintegral * segment;
                        float dL_dz_mid = 0.0f;
                        if constexpr (CLIP) {
                            const float dL_ds_near = dL_dsegment * dsegment_drho_sq_s_near_s_far.y;
                            const float dL_ds_far = dL_dsegment * dsegment_drho_sq_s_near_s_far.z;
                            dL_dz_mid -= (dL_ds_near + dL_ds_far) * dz_ds_rcp;
                            dL_ddz_ds -= (dL_ds_near * s_near + dL_ds_far * s_far) * dz_ds_rcp;
                        }
                        if (weighted) {
                            const float dL_dg = grad_pixel * density * integral * surface_alpha;
                            const float dL_dg_variance = dL_dg * g * variance_rcp;
                            dL_dz_mid -= dL_dg_variance * delta;
                            dL_ddz_ds += dL_dg_variance * (delta * delta * variance_rcp - 1.0f) * dz_ds;
                        }
                        const float dL_ddepth_numerator = dL_dz_mid * denominator_rcp;
                        dL_ddepth_numerator_row += make_float3(dL_ddepth_numerator, dL_ddepth_numerator * du, dL_ddepth_numerator * du * du);
                        dL_ddepth_accum += dL_dz_mid;
                        dL_ddeterminant_accum += dL_ddz_ds * denominator_rsqrt;
                        dL_dnumerator = dL_drho_sq * denominator_rcp;
                        dL_ddenominator = -(dL_dz_mid * (z_mid - depth) + dL_drho_sq * rho_sq + 0.5f * dL_ddz_ds * dz_ds) * denominator_rcp;
                    }
                    else {
                        // without clipping and surface weighting, density and determinant are common factors that are applied after the loop
                        float dsegment_drho_sq;
                        const float segment = falloff_line_integral<density_falloff>(rho_sq, &dsegment_drho_sq);
                        const float weight = grad_pixel * denominator_rsqrt;
                        dL_ddensity_accum += weight * segment;
                        contribution_accum += collected_ray_length[j + k] * denominator_rsqrt * segment;
                        const float weight_rcp = weight * denominator_rcp;
                        dL_dnumerator = weight_rcp * dsegment_drho_sq;
                        dL_ddenominator = weight_rcp * (dsegment_drho_sq * rho_sq + 0.5f * segment);
                    }
                    dL_dnumerator_row += make_float3(dL_dnumerator, dL_dnumerator * du, dL_dnumerator * du * du);
                    dL_ddenominator_row += make_float3(dL_ddenominator, dL_ddenominator * du, dL_ddenominator * du * du);
                }
                dL_dnumerator_accum.a += make_float4(dL_dnumerator_row.x, dL_dnumerator_row.y, dv * dL_dnumerator_row.x, dL_dnumerator_row.z);
                dL_dnumerator_accum.b += make_float2(dv * dL_dnumerator_row.y, dv * dv * dL_dnumerator_row.x);
                dL_ddenominator_accum.a += make_float4(dL_ddenominator_row.x, dL_ddenominator_row.y, dv * dL_ddenominator_row.x, dL_ddenominator_row.z);
                dL_ddenominator_accum.b += make_float2(dv * dL_ddenominator_row.y, dv * dv * dL_ddenominator_row.x);
                if (CLIP || surface_stats != nullptr) {
                    lane_dL_ddepth_numerator[lane_idx].a += make_float4(dL_ddepth_numerator_row.x, dL_ddepth_numerator_row.y, dv * dL_ddepth_numerator_row.x, dL_ddepth_numerator_row.z);
                    lane_dL_ddepth_numerator[lane_idx].b += make_float2(dv * dL_ddepth_numerator_row.y, dv * dv * dL_ddepth_numerator_row.x);
                }
            }
            warp.sync();
        }

        if (!CLIP && surface_stats == nullptr) {
            const float scale = density * determinant;
            dL_ddeterminant_accum = density * dL_ddensity_accum;
            dL_ddensity_accum *= determinant;
            contribution_accum *= scale;
            dL_dnumerator_accum.a *= scale;
            dL_dnumerator_accum.b *= scale;
            dL_ddenominator_accum.a *= -scale;
            dL_ddenominator_accum.b *= -scale;
        }

        // MT gradient: backward of the hoisting (the expansion point does not change the values)
        float4 plane_x, plane_y, MT3;
        const RayExpansion e = hoist(plane_x, plane_y, MT3, offset);
        RayExpansion dL_de = {};
        squared_norm_backward(dL_dnumerator_accum, e.m, e.dm_du, e.dm_dv, dL_de.m, dL_de.dm_du, dL_de.dm_dv);
        squared_norm_backward(dL_ddenominator_accum, e.d, e.dd_du, e.dd_dv, dL_de.d, dL_de.dd_du, dL_de.dd_dv);
        float4 dL_dMT3_accum = make_float4(dL_ddeterminant_accum * e.d, dL_ddepth_accum);
        dL_de.d += dL_ddeterminant_accum * make_float3(MT3);
        if (clip || surface_stats != nullptr) {
            float3 dL_dMT3_xyz = make_float3(0.0f);
            triple_product_backward(lane_dL_ddepth_numerator[lane_idx], make_float3(MT3), e, dL_dMT3_xyz, dL_de);
            dL_dMT3_accum += make_float4(dL_dMT3_xyz, 0.0f);
        }
        float4 dL_dMT1_accum = {0.0f, 0.0f, 0.0f, 0.0f};
        float4 dL_dMT2_accum = {0.0f, 0.0f, 0.0f, 0.0f};
        expand_ray_backward(dL_de, plane_x, plane_y, MT3, dL_dMT1_accum, dL_dMT2_accum, dL_dMT3_accum);
        dL_dMT3_accum -= (tile_center.x + offset.x) * dL_dMT1_accum + (tile_center.y + offset.y) * dL_dMT2_accum;

        // finally add the gradients using atomics
        if (valid_primitive) {
            atomicAdd(&grad_MT1[primitive_idx].x, dL_dMT1_accum.x);
            atomicAdd(&grad_MT1[primitive_idx].y, dL_dMT1_accum.y);
            atomicAdd(&grad_MT1[primitive_idx].z, dL_dMT1_accum.z);
            atomicAdd(&grad_MT1[primitive_idx].w, dL_dMT1_accum.w);
            atomicAdd(&grad_MT2[primitive_idx].x, dL_dMT2_accum.x);
            atomicAdd(&grad_MT2[primitive_idx].y, dL_dMT2_accum.y);
            atomicAdd(&grad_MT2[primitive_idx].z, dL_dMT2_accum.z);
            atomicAdd(&grad_MT2[primitive_idx].w, dL_dMT2_accum.w);
            atomicAdd(&grad_MT3[primitive_idx].x, dL_dMT3_accum.x);
            atomicAdd(&grad_MT3[primitive_idx].y, dL_dMT3_accum.y);
            atomicAdd(&grad_MT3[primitive_idx].z, dL_dMT3_accum.z);
            atomicAdd(&grad_MT3[primitive_idx].w, dL_dMT3_accum.w);
            atomicAdd(&grad_density[primitive_idx], dL_ddensity_accum);
            if (rendered_contribution != nullptr) atomicAdd(&rendered_contribution[primitive_idx], contribution_accum);
        }
    }

}
