#pragma once

#include "kernels_common.cuh"
#include "eval3d.cuh"
#include "rasterization_config.h"
#include "helper_math.h"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

namespace evil::rasterization::kernels::backward {

    // based on https://github.com/humansensinglab/taming-3dgs/blob/fd0f7d9edfe135eb4eefd3be82ee56dada7f2a16/submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu#L404
    // eval3d: gradients w.r.t. the local-to-view transform rows MT1..3 and the filtered opacity instead of the 2d mean and conic
    // compute_confidence_grad: gradients of the confidence map w.r.t. the confidences (none w.r.t. the geometry)
    // compute_impact: per-Gaussian max relocation score (impact on the pixel color) and blending weight-weighted structural error sum
    template <bool eval3d, bool compute_abs_grad, bool compute_confidence_grad, bool compute_impact>
    __global__ void blend_backward_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_bucket_offsets,
        const uint* __restrict__ instance_primitive_indices,
        const float2* __restrict__ primitive_mean2d,
        const float4* __restrict__ primitive_conic_opacity,
        const float3* __restrict__ primitive_color,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float3* __restrict__ bg_color,
        const float* __restrict__ grad_image,
        const float* __restrict__ grad_confidence_map,
        const float* __restrict__ image,
        const float* __restrict__ structural_error_map,
        const float* __restrict__ tile_final_transmittances,
        const uint* __restrict__ tile_max_n_processed,
        const uint* __restrict__ tile_n_processed,
        const uint* __restrict__ bucket_tile_index,
        const float4* __restrict__ bucket_color_transmittance,
        float2* __restrict__ grad_mean2d,
        float* __restrict__ grad_conic,
        float4* __restrict__ grad_MT1,
        float4* __restrict__ grad_MT2,
        float4* __restrict__ grad_MT3,
        float* __restrict__ grad_opacity,
        float* __restrict__ grad_color,
        float* __restrict__ grad_confidences,
        float2* __restrict__ grad_mean2d_abs,
        float3* __restrict__ grad_position_view_abs,
        float* __restrict__ relocation_scores,
        float* __restrict__ structural_errors,
        const uint n_primitives,
        const uint width,
        const uint height,
        const uint grid_width,
        const uint n_tiles,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y,
        const float near_plane,
        const float far_plane,
        const bool proper_antialiasing)
    {
        auto block = cg::this_thread_block();
        auto warp = cg::tiled_partition<32>(block);
        const uint bucket_idx = block.group_index().x;
        const uint lane_idx = warp.thread_rank();

        // launched with an upper bound of the bucket count
        if (bucket_idx >= tile_bucket_offsets[n_tiles - 1]) return;
        const uint tile_idx = bucket_tile_index[bucket_idx];
        const uint2 tile_instance_range = tile_instance_ranges[tile_idx];
        const int tile_n_primitives = tile_instance_range.y - tile_instance_range.x;
        const uint tile_first_bucket_offset = (tile_idx == 0) ? 0 : tile_bucket_offsets[tile_idx - 1];
        const int tile_bucket_idx = bucket_idx - tile_first_bucket_offset;
        if (tile_bucket_idx * 32 >= tile_max_n_processed[tile_idx]) return;

        const int tile_primitive_idx = tile_bucket_idx * 32 + lane_idx;
        const int instance_idx = tile_instance_range.x + tile_primitive_idx;
        const bool valid_primitive = tile_primitive_idx < tile_n_primitives;

        // structural errors are accumulated with the impact scores (confidence-aware and evil densification) if a map is given
        const bool compute_structural_errors = compute_impact && structural_error_map != nullptr;

        // load gaussian data
        uint primitive_idx = 0;
        float2 mean2d = {0.0f, 0.0f};
        float3 conic = {0.0f, 0.0f, 0.0f};
        float3 conic_exp2 = {0.0f, 0.0f, 0.0f};
        float opacity = 0.0f;
        float3 color = {0.0f, 0.0f, 0.0f};
        if (valid_primitive) {
            primitive_idx = instance_primitive_indices[instance_idx];
            if constexpr (eval3d) opacity = primitive_conic_opacity[primitive_idx].w;
            else {
                mean2d = primitive_mean2d[primitive_idx];
                const float4 conic_opacity = primitive_conic_opacity[primitive_idx];
                conic = make_float3(conic_opacity);
                conic_exp2 = make_float3(scale_conic_for_exp2(conic_opacity));
                opacity = conic_opacity.w;
            }
            color = primitive_color[primitive_idx];
        }

        // helpers
        const float3 background = bg_color[0];
        const uint n_pixels = width * height;

        // gradient accumulation
        float2 dL_dmean2d_accum = {0.0f, 0.0f};
        float2 dL_dmean2d_abs_accum = {0.0f, 0.0f};
        float3 dL_dconic_accum = {0.0f, 0.0f, 0.0f};
        float dL_dexponent_accum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dL_ddenominator_accum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float3 dL_dposition_view_abs_accum = {0.0f, 0.0f, 0.0f};
        float dL_dopacity_accum = 0.0f;
        float3 dL_dcolor_accum = {0.0f, 0.0f, 0.0f};
        float dL_dconfidence_accum = 0.0f;
        float max_relocation_score = 0.0f;
        float structural_error_accum = 0.0f;

        // tile metadata
        const uint2 tile_coords = {tile_idx % grid_width, tile_idx / grid_width};
        const uint2 start_pixel_coords = {tile_coords.x * config::tile_width, tile_coords.y * config::tile_height};

        // 3D evaluation: fragment quadratics around the tile center
        const float u_center = (__uint2float_rn(start_pixel_coords.x) + 0.5f * (config::tile_width - 1)) * focal_x_rcp + offset_x;
        const float v_center = (__uint2float_rn(start_pixel_coords.y) + 0.5f * (config::tile_height - 1)) * focal_y_rcp + offset_y;
        float4 q0, q1, q2;
        float position_gradient_x[5], position_gradient_y[5];
        bool depth_test = false;
        if constexpr (eval3d) {
            if (valid_primitive) {
                const float4 MT1 = primitive_MT1[primitive_idx];
                const float4 MT2 = primitive_MT2[primitive_idx];
                const float4 MT3 = primitive_MT3[primitive_idx];
                setup_fragment_quadratics(MT1, MT2, MT3, opacity, u_center, v_center, focal_x_rcp, focal_y_rcp, q0, q1, q2);
                if constexpr (compute_abs_grad) setup_fragment_position_gradients(MT1, MT2, MT3, u_center, v_center, focal_x_rcp, focal_y_rcp, position_gradient_x, position_gradient_y);
                depth_test = fragment_needs_depth_test(MT3, near_plane, far_plane);
            }
        }

        uint last_contributor;
        float3 color_pixel_after;
        float transmittance;
        float3 grad_color_pixel;
        float grad_alpha_common;
        float grad_confidence_pixel;
        float final_transmittance_pixel;
        float structural_error_pixel;

        bucket_color_transmittance += bucket_idx * config::block_size_blend;
        __shared__ uint collected_last_contributor[32];
        __shared__ float4 collected_color_pixel_after_transmittance[32];
        __shared__ float4 collected_grad_info_pixel[32];
        __shared__ float3 collected_confidence_info_pixel[32];

        // iterate over all pixels in the tile
        #pragma unroll
        for (int i = 0; i < config::block_size_blend + 31; ++i) {
            if (i % 32 == 0) {
                const uint local_idx = i + lane_idx;
                if (local_idx < config::block_size_blend) {
                    const float4 color_transmittance = bucket_color_transmittance[local_idx];
                    const uint2 pixel_coords = {start_pixel_coords.x + local_idx % config::tile_width, start_pixel_coords.y + local_idx / config::tile_width};
                    const uint pixel_idx = width * pixel_coords.y + pixel_coords.x;
                    // final values from forward pass before background blend and the respective gradients
                    float3 color_pixel_w_bg, grad_color_pixel;
                    if (pixel_coords.x < width && pixel_coords.y < height) {
                        color_pixel_w_bg = make_float3(
                            image[pixel_idx],
                            image[n_pixels + pixel_idx],
                            image[2 * n_pixels + pixel_idx]
                        );
                        grad_color_pixel = make_float3(
                            grad_image[pixel_idx],
                            grad_image[n_pixels + pixel_idx],
                            grad_image[2 * n_pixels + pixel_idx]
                        );
                    }
                    const float final_transmittance = tile_final_transmittances[pixel_idx];
                    if constexpr (compute_confidence_grad || compute_impact) {
                        const float alpha_pixel = 1.0f - final_transmittance;
                        float grad_confidence_pixel = 0.0f, structural_error_pixel = 0.0f;
                        if (pixel_coords.x < width && pixel_coords.y < height) {
                            if constexpr (compute_confidence_grad) grad_confidence_pixel = grad_confidence_map[pixel_idx];
                            if (compute_structural_errors) structural_error_pixel = structural_error_map[pixel_idx];
                        }
                        collected_confidence_info_pixel[lane_idx] = make_float3(
                            alpha_pixel > 0.0f ? grad_confidence_pixel / alpha_pixel : 0.0f,
                            final_transmittance,
                            structural_error_pixel
                        );
                    }
                    collected_color_pixel_after_transmittance[lane_idx] = make_float4(
                        color_pixel_w_bg - final_transmittance * background - make_float3(color_transmittance),
                        color_transmittance.w
                    );
                    collected_grad_info_pixel[lane_idx] = make_float4(
                        grad_color_pixel,
                        final_transmittance * -dot(grad_color_pixel, background)
                    );
                    collected_last_contributor[lane_idx] = tile_n_processed[pixel_idx];
                }
                warp.sync();
            }

            if (i > 0) {
                last_contributor = warp.shfl_up(last_contributor, 1);
                color_pixel_after.x = warp.shfl_up(color_pixel_after.x, 1);
                color_pixel_after.y = warp.shfl_up(color_pixel_after.y, 1);
                color_pixel_after.z = warp.shfl_up(color_pixel_after.z, 1);
                transmittance = warp.shfl_up(transmittance, 1);
                grad_color_pixel.x = warp.shfl_up(grad_color_pixel.x, 1);
                grad_color_pixel.y = warp.shfl_up(grad_color_pixel.y, 1);
                grad_color_pixel.z = warp.shfl_up(grad_color_pixel.z, 1);
                grad_alpha_common = warp.shfl_up(grad_alpha_common, 1);
                if constexpr (compute_confidence_grad) grad_confidence_pixel = warp.shfl_up(grad_confidence_pixel, 1);
                if constexpr (compute_impact) final_transmittance_pixel = warp.shfl_up(final_transmittance_pixel, 1);
                if (compute_structural_errors) structural_error_pixel = warp.shfl_up(structural_error_pixel, 1);
            }

            // which pixel index should this thread deal with?
            const int idx = i - static_cast<int>(lane_idx);
            const uint2 pixel_coords = {start_pixel_coords.x + idx % config::tile_width, start_pixel_coords.y + idx / config::tile_width};
            const bool valid_pixel = pixel_coords.x < width && pixel_coords.y < height;

            // leader thread loads values from shared memory into registers
            if (valid_primitive && valid_pixel && lane_idx == 0 && idx < config::block_size_blend) {
                const int current_shmem_index = i % 32;
                last_contributor = collected_last_contributor[current_shmem_index];
                const float4 color_pixel_after_transmittance = collected_color_pixel_after_transmittance[current_shmem_index];
                color_pixel_after = make_float3(color_pixel_after_transmittance);
                transmittance = color_pixel_after_transmittance.w;
                const float4 grad_info_pixel = collected_grad_info_pixel[current_shmem_index];
                grad_color_pixel = make_float3(grad_info_pixel);
                grad_alpha_common = grad_info_pixel.w;
                if constexpr (compute_confidence_grad || compute_impact) {
                    const float3 confidence_info_pixel = collected_confidence_info_pixel[current_shmem_index];
                    grad_confidence_pixel = confidence_info_pixel.x;
                    final_transmittance_pixel = confidence_info_pixel.y;
                    structural_error_pixel = confidence_info_pixel.z;
                }
            }

            const bool skip = !valid_primitive || !valid_pixel || idx < 0 || idx >= config::block_size_blend || tile_primitive_idx >= last_contributor;
            if (skip) continue;

            // evaluate the Gaussian (3D evaluation: pixel offset from the tile center and fragment quadratics, EWA: 2d delta)
            float alpha, gaussian, dx, dy, denominator_rcp, exponent_normalized;
            float2 delta;
            if constexpr (eval3d) {
                dx = __int2float_rn(idx % config::tile_width) - 0.5f * (config::tile_width - 1);
                dy = __int2float_rn(idx / config::tile_width) - 0.5f * (config::tile_height - 1);
                const float exponent = fragment_exponent(q0, q1, dx, dy);
                if (!(exponent > 0.0f)) continue;
                if (depth_test) {
                    const float u = __uint2float_rn(pixel_coords.x) * focal_x_rcp + offset_x;
                    const float v = __uint2float_rn(pixel_coords.y) * focal_y_rcp + offset_y;
                    const float depth = fragment_depth(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v);
                    if (depth < near_plane || depth > far_plane) continue;
                }
                denominator_rcp = 1.0f / fragment_denominator(q1, q2, dx, dy);
                exponent_normalized = exponent * denominator_rcp;
                alpha = fminf(config::min_alpha_threshold * exp2f(exponent_normalized), opacity);
                if (!(alpha >= config::min_alpha_threshold)) continue;
            }
            else {
                const float2 pixel = make_float2(__uint2float_rn(pixel_coords.x), __uint2float_rn(pixel_coords.y)) + 0.5f;
                delta = mean2d - pixel;
                const float exponent = delta.x * (conic_exp2.x * delta.x + conic_exp2.y * delta.y) + conic_exp2.z * delta.y * delta.y;
                gaussian = exp2f(fminf(exponent, 0.0f));
                if (!config::original_opacity_interpretation && gaussian < config::min_alpha_threshold) continue;
                alpha = opacity * gaussian;
                if (config::original_opacity_interpretation && alpha < config::min_alpha_threshold) continue;
            }

            const float blending_weight = transmittance * alpha;
            if (compute_structural_errors) structural_error_accum += blending_weight * structural_error_pixel;

            // confidence gradient (none for the geometry)
            if constexpr (compute_confidence_grad) dL_dconfidence_accum += blending_weight * grad_confidence_pixel;

            // color gradient
            const float3 dL_dcolor = blending_weight * grad_color_pixel;
            dL_dcolor_accum += dL_dcolor;

            color_pixel_after -= blending_weight * color;

            // alpha gradient
            const float one_minus_alpha = 1.0f - alpha;
            const float one_minus_alpha_rcp = 1.0f / fmaxf(one_minus_alpha, config::one_minus_alpha_eps);
            if constexpr (compute_impact) {
                // impact: color change of the pixel without this Gaussian plus 0.2 times its blending weight
                const float3 color_behind = (color_pixel_after + final_transmittance_pixel * background) * one_minus_alpha_rcp;
                max_relocation_score = fmaxf(max_relocation_score, alpha * length(transmittance * color - color_behind) + 0.2f * blending_weight);
            }
            const float dL_dalpha_from_color = dot(transmittance * color - color_pixel_after * one_minus_alpha_rcp, grad_color_pixel);
            const float dL_dalpha_from_alpha = grad_alpha_common * one_minus_alpha_rcp;
            const float dL_dalpha = dL_dalpha_from_color + dL_dalpha_from_alpha;
            if constexpr (eval3d) {
                // opacity gradient (divided by the opacity after the loop)
                const float dL_dalpha_alpha = dL_dalpha * alpha;
                dL_dopacity_accum += dL_dalpha_alpha;

                // gradients of the fragment quadratics (up to factors of ln(2) and -ln(2))
                const float dL_dexponent = dL_dalpha_alpha * denominator_rcp;
                const float dL_ddenominator = dL_dexponent * exponent_normalized;
                const float monomials[5] = {dx, dy, dx * dx, dx * dy, dy * dy};
                dL_dexponent_accum[0] += dL_dexponent;
                dL_ddenominator_accum[0] += dL_ddenominator;
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    dL_dexponent_accum[k + 1] += dL_dexponent * monomials[k];
                    dL_ddenominator_accum[k + 1] += dL_ddenominator * monomials[k];
                }

                // absolute position gradient: the view-space position only enters the last column of MT
                if constexpr (compute_abs_grad) {
                    const float u = __uint2float_rn(pixel_coords.x) * focal_x_rcp + offset_x;
                    const float v = __uint2float_rn(pixel_coords.y) * focal_y_rcp + offset_y;
                    const float px = fmaf(dx, fmaf(dy, position_gradient_x[3], position_gradient_x[1]), fmaf(dy, fmaf(dy, position_gradient_x[4], position_gradient_x[2]), position_gradient_x[0]));
                    const float py = fmaf(dx, fmaf(dx, position_gradient_y[3], fmaf(dy, position_gradient_y[4], position_gradient_y[1])), fmaf(dy, position_gradient_y[2], position_gradient_y[0]));
                    dL_dposition_view_abs_accum += fabsf(dL_dexponent) * fabsf(make_float3(px, py, u * px - v * py));
                }
            }
            else {
                // opacity gradient
                const float dL_dopacity = gaussian * dL_dalpha;
                dL_dopacity_accum += dL_dopacity;

                // conic and mean2d gradient
                const float gaussian_grad_helper = -alpha * dL_dalpha;
                const float3 dL_dconic = 0.5f * gaussian_grad_helper * make_float3(
                    delta.x * delta.x,
                    delta.x * delta.y,
                    delta.y * delta.y
                );
                dL_dconic_accum += dL_dconic;
                const float2 dL_dmean2d = gaussian_grad_helper * make_float2(
                    conic.x * delta.x + conic.y * delta.y,
                    conic.y * delta.x + conic.z * delta.y
                );
                dL_dmean2d_accum += dL_dmean2d;
                if constexpr (compute_abs_grad) dL_dmean2d_abs_accum += fabsf(dL_dmean2d);
            }

            transmittance *= one_minus_alpha;
        }

        // finally add the gradients using atomics
        if (valid_primitive) {
            if constexpr (eval3d) {
                float4 dL_dMT1_accum, dL_dMT2_accum, dL_dMT3_accum;
                fragment_quadratics_backward(
                    primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], opacity,
                    u_center, v_center, focal_x_rcp, focal_y_rcp,
                    dL_dexponent_accum, dL_ddenominator_accum,
                    dL_dMT1_accum, dL_dMT2_accum, dL_dMT3_accum
                );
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
                if constexpr (compute_abs_grad) {
                    atomicAdd(&grad_position_view_abs[primitive_idx].x, dL_dposition_view_abs_accum.x);
                    atomicAdd(&grad_position_view_abs[primitive_idx].y, dL_dposition_view_abs_accum.y);
                    atomicAdd(&grad_position_view_abs[primitive_idx].z, dL_dposition_view_abs_accum.z);
                }
                // gradient w.r.t. the filtered opacity, the preprocess backward continues through the anti-aliasing filter
                atomicAdd(&grad_opacity[primitive_idx], dL_dopacity_accum / opacity);
            }
            else {
                atomicAdd(&grad_mean2d[primitive_idx].x, dL_dmean2d_accum.x);
                atomicAdd(&grad_mean2d[primitive_idx].y, dL_dmean2d_accum.y);
                if constexpr (compute_abs_grad) {
                    atomicAdd(&grad_mean2d_abs[primitive_idx].x, dL_dmean2d_abs_accum.x);
                    atomicAdd(&grad_mean2d_abs[primitive_idx].y, dL_dmean2d_abs_accum.y);
                }
                atomicAdd(&grad_conic[primitive_idx], dL_dconic_accum.x);
                atomicAdd(&grad_conic[n_primitives + primitive_idx], dL_dconic_accum.y);
                atomicAdd(&grad_conic[2 * n_primitives + primitive_idx], dL_dconic_accum.z);
                const float dL_dopacity = proper_antialiasing ? dL_dopacity_accum : (opacity - opacity * opacity) * dL_dopacity_accum;
                atomicAdd(&grad_opacity[primitive_idx], dL_dopacity);
            }
            atomicAdd(&grad_color[primitive_idx], dL_dcolor_accum.x);
            atomicAdd(&grad_color[n_primitives + primitive_idx], dL_dcolor_accum.y);
            atomicAdd(&grad_color[2 * n_primitives + primitive_idx], dL_dcolor_accum.z);
            if constexpr (compute_confidence_grad) atomicAdd(&grad_confidences[primitive_idx], dL_dconfidence_accum);
            if constexpr (compute_impact) {
                // relocation scores are non-negative, so their bit patterns order like signed integers
                if (max_relocation_score > 0.0f) atomicMax(reinterpret_cast<int*>(&relocation_scores[primitive_idx]), __float_as_int(max_relocation_score));
            }
            if (compute_structural_errors) atomicAdd(&structural_errors[primitive_idx], structural_error_accum);
        }
    }

}
