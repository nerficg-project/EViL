#pragma once

#include "kernels_common.cuh"
#include "eval3d.cuh"
#include "rasterization_config.h"
#include "helper_math.h"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

namespace evil::rasterization::kernels::inference {

    // eval3d: evaluates the Gaussians along the pixel rays (see eval3d.cuh) instead of the EWA-projected 2d Gaussians
    template <bool eval3d>
    __global__ void __launch_bounds__(config::block_size_blend) blend_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ instance_primitive_indices,
        const ushort4* __restrict__ primitive_screen_bounds,
        const float2* __restrict__ primitive_mean2d,
        const float4* __restrict__ primitive_conic_opacity,
        const float3* __restrict__ primitive_color,
        const float* __restrict__ primitive_depth,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float* __restrict__ confidences,
        const float3* __restrict__ bg_color,
        float* __restrict__ image,
        float* __restrict__ confidence_map,
        float* __restrict__ depth_stats,
        const uint width,
        const uint height,
        const uint grid_width,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y,
        const float near_plane,
        const float far_plane,
        const bool output_chw,
        const bool clamp_output)
    {
        auto block = cg::this_thread_block();
        auto warp = cg::tiled_partition<32>(block);
        const dim3 group_index = block.group_index();
        const uint thread_rank = block.thread_rank();
        const uint lane_idx = warp.thread_rank();
        const uint warp_idx = warp.meta_group_rank();
        // setup subtiling
        const uint2 subtile_origin = make_uint2(
            group_index.x * config::tile_width + (warp_idx % config::subgrid_width) * config::subtile_width,
            group_index.y * config::tile_height + (warp_idx / config::subgrid_width) * config::subtile_height
        );
        const ushort4 subtile_bounds = make_ushort4(
            subtile_origin.x, // x_min
            subtile_origin.x + config::subtile_width, // x_max
            subtile_origin.y, // y_min
            subtile_origin.y + config::subtile_height // y_max
        );
        const uint2 pixel_coords = make_uint2(subtile_origin.x + lane_idx % config::subtile_width, subtile_origin.y + lane_idx / config::subtile_width);
        const bool inside = pixel_coords.x < width && pixel_coords.y < height;
        const float2 pixel = make_float2(__uint2float_rn(pixel_coords.x), __uint2float_rn(pixel_coords.y)) + 0.5f;
        // 3D evaluation: pixel offset from the tile center, pixel ray, and ray through the tile center
        const float dx = __uint2float_rn(pixel_coords.x - group_index.x * config::tile_width) - 0.5f * (config::tile_width - 1);
        const float dy = __uint2float_rn(pixel_coords.y - group_index.y * config::tile_height) - 0.5f * (config::tile_height - 1);
        const float u = __uint2float_rn(pixel_coords.x) * focal_x_rcp + offset_x;
        const float v = __uint2float_rn(pixel_coords.y) * focal_y_rcp + offset_y;
        const float u_center = (__uint2float_rn(group_index.x * config::tile_width) + 0.5f * (config::tile_width - 1)) * focal_x_rcp + offset_x;
        const float v_center = (__uint2float_rn(group_index.y * config::tile_height) + 0.5f * (config::tile_height - 1)) * focal_y_rcp + offset_y;
        // setup shared memory
        __shared__ ushort4 collected_screen_bounds[config::block_size_blend];
        __shared__ float2 collected_mean2d[eval3d ? 1 : config::block_size_blend];
        __shared__ float4 collected_conic_opacity[eval3d ? 1 : config::block_size_blend];
        __shared__ float4 collected_q0[eval3d ? config::block_size_blend : 1];
        __shared__ float4 collected_q1[eval3d ? config::block_size_blend : 1];
        __shared__ float4 collected_q2[eval3d ? config::block_size_blend : 1];
        __shared__ float collected_opacity[eval3d ? config::block_size_blend : 1];
        __shared__ float3 collected_color[config::block_size_blend];
        __shared__ float collected_depth[config::block_size_blend];
        __shared__ float collected_confidence[config::block_size_blend];
        // initialize local storage
        float3 color_pixel = make_float3(0.0f);
        float confidence_pixel = 0.0f;
        float transmittance = 1.0f;
        float expected_depth_pixel = 0.0f, expected_depth_sq_pixel = 0.0f;
        bool done = !inside;
        // collaborative loading and processing
        const uint2 tile_range = tile_instance_ranges[group_index.y * grid_width + group_index.x];
        for (int n_primitives_remaining = tile_range.y - tile_range.x, current_fetch_idx = tile_range.x + thread_rank; n_primitives_remaining > 0; n_primitives_remaining -= config::block_size_blend, current_fetch_idx += config::block_size_blend) {
            if (__syncthreads_and(done)) break;
            if (current_fetch_idx < tile_range.y) {
                const uint primitive_idx = instance_primitive_indices[current_fetch_idx];
                collected_screen_bounds[thread_rank] = primitive_screen_bounds[primitive_idx];
                if constexpr (eval3d) {
                    const float4 MT3 = primitive_MT3[primitive_idx];
                    const float opacity = primitive_conic_opacity[primitive_idx].w;
                    setup_fragment_quadratics(
                        primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], MT3, opacity, u_center, v_center, focal_x_rcp, focal_y_rcp,
                        collected_q0[thread_rank], collected_q1[thread_rank], collected_q2[thread_rank]
                    );
                    // a negative opacity marks Gaussians whose fragments need the depth test
                    collected_opacity[thread_rank] = fragment_needs_depth_test(MT3, near_plane, far_plane) ? -opacity : opacity;
                }
                else {
                    collected_mean2d[thread_rank] = primitive_mean2d[primitive_idx];
                    collected_conic_opacity[thread_rank] = scale_conic_for_exp2(primitive_conic_opacity[primitive_idx]);
                }
                collected_color[thread_rank] = primitive_color[primitive_idx];
                if (depth_stats != nullptr) collected_depth[thread_rank] = primitive_depth[primitive_idx];
                if (confidences != nullptr) collected_confidence[thread_rank] = expf(confidences[primitive_idx]);
            }
            block.sync();
            const int current_batch_size = min(config::block_size_blend, n_primitives_remaining);
            for (int current_shmem_offset = 0; current_shmem_offset < current_batch_size; current_shmem_offset += 32) {
                // skip all Gaussians that do not overlap the subtile of this warp
                bool overlaps_subtile = false;
                if (current_shmem_offset + lane_idx < current_batch_size) {
                    const ushort4 screen_bounds = collected_screen_bounds[current_shmem_offset + lane_idx];
                    overlaps_subtile = screen_bounds.x < subtile_bounds.y && subtile_bounds.x < screen_bounds.y &&
                        screen_bounds.z < subtile_bounds.w && subtile_bounds.z < screen_bounds.w;
                }
                uint pending_primitives = warp.ballot(overlaps_subtile);
                while (!done && pending_primitives != 0u) {
                    const int j = current_shmem_offset + __ffs(static_cast<int>(pending_primitives)) - 1;
                    pending_primitives &= pending_primitives - 1;

                    // evaluate current Gaussian at pixel
                    float alpha;
                    if constexpr (eval3d) {
                        alpha = fragment_alpha(
                            collected_q0[j], collected_q1[j], collected_q2[j], collected_opacity[j], dx, dy, u, v,
                            primitive_MT1, primitive_MT2, primitive_MT3, &instance_primitive_indices[tile_range.y - n_primitives_remaining + j], near_plane, far_plane
                        );
                        if (!(alpha >= config::min_alpha_threshold)) continue;
                    }
                    else {
                        const float4 conic_opacity = collected_conic_opacity[j];
                        const float3 conic = make_float3(conic_opacity);
                        const float opacity = conic_opacity.w;
                        const float2 delta = collected_mean2d[j] - pixel;
                        const float exponent = delta.x * (conic.x * delta.x + conic.y * delta.y) + conic.z * delta.y * delta.y;
                        const float gaussian = exp2f(fminf(exponent, 0.0f));
                        if (!config::original_opacity_interpretation && gaussian < config::min_alpha_threshold) continue;
                        alpha = opacity * gaussian;
                        if (config::original_opacity_interpretation && alpha < config::min_alpha_threshold) continue;
                    }

                    // blend fragment into pixel color
                    const float blending_weight = transmittance * alpha;
                    color_pixel += blending_weight * collected_color[j];
                    if (confidences != nullptr) confidence_pixel += blending_weight * collected_confidence[j];

                    // accumulate the depth moments if requested
                    if (depth_stats != nullptr) {
                        const float fragment_depth = collected_depth[j];
                        expected_depth_pixel += blending_weight * fragment_depth;
                        expected_depth_sq_pixel += blending_weight * fragment_depth * fragment_depth;
                    }

                    // update transmittance
                    transmittance *= 1.0f - alpha;

                    // early stopping
                    if (transmittance < config::transmittance_threshold) done = true;
                }
            }
        }
        if (inside) {
            // apply background color
            color_pixel += transmittance * bg_color[0];
            // store results
            const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
            if (clamp_output) {
                color_pixel.x = __saturatef(color_pixel.x);
                color_pixel.y = __saturatef(color_pixel.y);
                color_pixel.z = __saturatef(color_pixel.z);
            }
            if (output_chw) {
                const uint n_pixels = width * height;
                image[pixel_idx] = color_pixel.x;
                image[n_pixels + pixel_idx] = color_pixel.y;
                image[2 * n_pixels + pixel_idx] = color_pixel.z;
            }
            else {
                const uint base_idx = 3 * pixel_idx;
                image[base_idx] = color_pixel.x;
                image[base_idx + 1] = color_pixel.y;
                image[base_idx + 2] = color_pixel.z;
            }
            const float alpha_pixel = 1.0f - transmittance;
            if (confidences != nullptr) confidence_map[pixel_idx] = alpha_pixel > 0.0f ? confidence_pixel / alpha_pixel : 0.0f;
            if (depth_stats != nullptr) {
                // expected depth, depth variance, and accumulated alpha
                const uint n_pixels = width * height;
                const float expected_depth = alpha_pixel > 0.0f ? expected_depth_pixel / alpha_pixel : 0.0f;
                const float depth_variance = alpha_pixel > 0.0f ? fmaxf(expected_depth_sq_pixel / alpha_pixel - expected_depth * expected_depth, 0.0f) : 0.0f;
                depth_stats[pixel_idx] = expected_depth;
                depth_stats[n_pixels + pixel_idx] = depth_variance;
                depth_stats[2 * n_pixels + pixel_idx] = alpha_pixel;
            }
        }
    }

}
