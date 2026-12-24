#pragma once

#include "ct_rendering_config.h"
#include "ct_kernel_utils.cuh"
#include "ct_culling_utils.cuh"
#include "ct_buffer_utils.h"
#include "helper_math.h"
#include "utils.h"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

namespace evil::ct_rendering::kernels::forward {

    template <DensityFalloff density_falloff>
    __global__ void preprocess_cu(
        const float3* __restrict__ means,
        const float3* __restrict__ scales,
        const float4* __restrict__ rotations,
        const float* __restrict__ densities,
        const float4* __restrict__ w2c,
        const float3* __restrict__ cam_position_tensor,
        uint* __restrict__ primitive_n_touched_tiles,
        ushort4* __restrict__ primitive_screen_bounds,
        float2* __restrict__ primitive_center_shifted,
        float3* __restrict__ primitive_conic,
        float4* __restrict__ primitive_MT1,
        float4* __restrict__ primitive_MT2,
        float4* __restrict__ primitive_MT3,
        float* __restrict__ primitive_density,
        bool* __restrict__ primitive_clip,
        const uint n_primitives,
        const uint grid_width,
        const uint grid_height,
        const float width,
        const float height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane)
    {
        constexpr uint warp_size = 32;
        constexpr float rho_cutoff = ModeTraits<density_falloff>::max_cutoff_sq; // the primitive's extent in the local frame, used for all bounding and culling
        auto block = cg::this_thread_block();
        auto warp = cg::tiled_partition<warp_size>(block);
        const uint thread_idx = cg::this_grid().thread_rank();

        bool active = true;
        uint primitive_idx = thread_idx;
        if (primitive_idx >= n_primitives) {
            active = false;
            primitive_idx = n_primitives - 1;
        }

        if (active) primitive_n_touched_tiles[primitive_idx] = 0;

        // load camera data
        const float3 cam_position = cam_position_tensor[0];
        const float4 M1 = w2c[0];
        const float4 M2 = w2c[1];
        const float4 M3 = w2c[2];
        const float vp11 = focal_x;
        const float vp13 = center_x - 0.5f;
        const float vp22 = focal_y;
        const float vp23 = center_y - 0.5f;

        // load attributes
        const float3 position = means[primitive_idx];
        const float3 raw_scale = scales[primitive_idx];
        const float4 raw_rotation = rotations[primitive_idx];
        const float raw_density = densities[primitive_idx];

        // activations and early exits
        const float3 original_scale = expf(raw_scale);
        float quaternion_norm_sq;
        const mat3x3 R = convert_quaternion_to_rotation_matrix(raw_rotation, quaternion_norm_sq);
        if (quaternion_norm_sq < 1e-8f) active = false;
        float density = expf(raw_density);

        // compute view-space z aka depth
        const float z = dot(make_float3(M3), position) + M3.w;

        // anti-aliasing filter: dilate by the pixel footprint at the primitive's depth and preserve the total mass
        const float max_focal = fmaxf(focal_x, focal_y);
        const float filter_scale_view = z / max_focal; // can be negative but it's fine as only the squared value is used
        const float filter_variance_view = ModeTraits<density_falloff>::antialiasing_variance * filter_scale_view * filter_scale_view;
        const float3 original_variance = original_scale * original_scale;
        const float3 variance = original_variance + filter_variance_view;
        const float3 scale = make_float3(sqrtf(variance.x), sqrtf(variance.y), sqrtf(variance.z));
        const float determinant_original = original_scale.x * original_scale.y * original_scale.z;
        const float determinant_filtered = scale.x * scale.y * scale.z;
        density *= determinant_original / determinant_filtered;

        // primitives containing the camera cover the whole image (the near plane clips their segments behind the camera)
        const float3 cam_position_shifted = cam_position - position;
        const float3 cam_position_local = make_float3(
            R.m11 * cam_position_shifted.x + R.m21 * cam_position_shifted.y + R.m31 * cam_position_shifted.z,
            R.m12 * cam_position_shifted.x + R.m22 * cam_position_shifted.y + R.m32 * cam_position_shifted.z,
            R.m13 * cam_position_shifted.x + R.m23 * cam_position_shifted.y + R.m33 * cam_position_shifted.z
        ) / scale;
        const bool camera_inside = dot(cam_position_local, cam_position_local) < rho_cutoff;

        // compute the transformation from local to view space
        const float3 u = make_float3(R.m11, R.m21, R.m31) * scale.x;
        const float3 v = make_float3(R.m12, R.m22, R.m32) * scale.y;
        const float3 w = make_float3(R.m13, R.m23, R.m33) * scale.z;
        const float4 MT1 = make_float4(dot(make_float3(M1), u), dot(make_float3(M1), v), dot(make_float3(M1), w), dot(make_float3(M1), position) + M1.w);
        const float4 MT2 = make_float4(dot(make_float3(M2), u), dot(make_float3(M2), v), dot(make_float3(M2), w), dot(make_float3(M2), position) + M2.w);
        const float4 MT3 = make_float4(dot(make_float3(M3), u), dot(make_float3(M3), v), dot(make_float3(M3), w), z);
        const float4 VPMT1 = vp11 * MT1 + vp13 * MT3;
        const float4 VPMT2 = vp22 * MT2 + vp23 * MT3;
        // note: VPM4 = M3 -> VPMT4 = MT3

        // cull if the primitive lies entirely before the near or beyond the far plane
        const float depth_extent = sqrtf(rho_cutoff * dot(make_float3(MT3), make_float3(MT3)));
        if (z + depth_extent <= near_plane || z - depth_extent >= far_plane) active = false;

        // compute point with minimal local-space distance inside viewing pyramid
        const float max_contribution = max_contrib_pyramid(VPMT1, VPMT2, MT3, width, height);
        if (!camera_inside && max_contribution > rho_cutoff) active = false;

        // early exit if whole warp is inactive
        if (warp.ballot(active) == 0) return;

        // compute bounding box center and extent
        float2 center, extent;
        compute_aabb_view(MT1, MT2, MT3, focal_x, focal_y, center_x, center_y, rho_cutoff, center, extent);

        // compute screen-space bounding box in pixel coordinates
        const uint4 screen_bounds = camera_inside ? make_uint4(0, grid_width, 0, grid_height) : make_uint4(
            min(grid_width, static_cast<uint>(max(0, __float2int_rd((center.x - extent.x) / static_cast<float>(config::tile_width))))), // x_min
            min(grid_width, static_cast<uint>(max(0, __float2int_ru((center.x + extent.x) / static_cast<float>(config::tile_width))))), // x_max
            min(grid_height, static_cast<uint>(max(0, __float2int_rd((center.y - extent.y) / static_cast<float>(config::tile_height))))), // y_min
            min(grid_height, static_cast<uint>(max(0, __float2int_ru((center.y + extent.y) / static_cast<float>(config::tile_height))))) // y_max
        );

        // compute number of potentially influenced tiles
        const uint n_touched_tiles_max = (screen_bounds.y - screen_bounds.x) * (screen_bounds.w - screen_bounds.z);
        if (n_touched_tiles_max == 0) active = false;

        // early exit if whole warp is inactive
        if (warp.ballot(active) == 0) return;

        // compute the projected cutoff ellipse from the dual conic for exact per-tile culling;
        // the pixel origin is shifted to the projected center to avoid fp32 cancellation
        const float2 pixel_offset = make_float2(VPMT1.w / MT3.w, VPMT2.w / MT3.w);
        const float4 VPMT1_shifted = VPMT1 - pixel_offset.x * MT3;
        const float4 VPMT2_shifted = VPMT2 - pixel_offset.y * MT3;
        const float4 t = make_float4(rho_cutoff, rho_cutoff, rho_cutoff, -1.0f);
        const float dual_d = dot(t, MT3 * MT3);
        const float4 f = (1.0f / dual_d) * t;
        const float2 conic_center = make_float2(dot(f, VPMT1_shifted * MT3), dot(f, VPMT2_shifted * MT3));
        const float2 extent_sq = make_float2(
            conic_center.x * conic_center.x - dot(f, VPMT1_shifted * VPMT1_shifted),
            conic_center.y * conic_center.y - dot(f, VPMT2_shifted * VPMT2_shifted)
        );
        const float sxy = conic_center.x * conic_center.y - dot(f, VPMT1_shifted * VPMT2_shifted);
        const float det_s = extent_sq.x * extent_sq.y - sxy * sxy;
        // invalid or near-degenerate ellipses get a zero conic that accepts all tiles
        const bool valid_conic = !camera_inside && dual_d < 0.0f && extent_sq.x > 0.0f && extent_sq.y > 0.0f && det_s > 1e-4f * extent_sq.x * extent_sq.y;
        const float det_s_rcp_cutoff = rho_cutoff / det_s;
        const float3 conic = valid_conic
            ? make_float3(extent_sq.y * det_s_rcp_cutoff, -sxy * det_s_rcp_cutoff, extent_sq.x * det_s_rcp_cutoff)
            : make_float3(0.0f, 0.0f, 0.0f);
        const float2 center_shifted = valid_conic ? pixel_offset + conic_center : center;

        // compute exact number of tiles the primitive overlaps
        const uint n_touched_tiles = compute_exact_n_touched_tiles<config::tile_width, config::tile_height>(
            center_shifted, conic, screen_bounds,
            rho_cutoff, n_touched_tiles_max, active
        );

        // cooperative threads no longer needed
        if (n_touched_tiles == 0 || !active) return;

        // store results
        primitive_n_touched_tiles[primitive_idx] = n_touched_tiles;
        primitive_screen_bounds[primitive_idx] = make_ushort4(
            static_cast<ushort>(screen_bounds.x),
            static_cast<ushort>(screen_bounds.y),
            static_cast<ushort>(screen_bounds.z),
            static_cast<ushort>(screen_bounds.w)
        );
        primitive_center_shifted[primitive_idx] = center_shifted;
        primitive_conic[primitive_idx] = conic;
        primitive_MT1[primitive_idx] = MT1;
        primitive_MT2[primitive_idx] = MT2;
        primitive_MT3[primitive_idx] = MT3;
        primitive_density[primitive_idx] = density;
        // clipped primitives are blended by separate kernels
        primitive_clip[primitive_idx] = may_be_clipped<density_falloff>(MT3, near_plane, far_plane);
    }

    // based on https://github.com/r4dl/StopThePop-Rasterization/blob/d8cad09919ff49b11be3d693d1e71fa792f559bb/cuda_rasterizer/stopthepop/stopthepop_common.cuh#L325
    // keys are virtual tile indices, so clipped instances are sorted behind all unclipped ones
    template <DensityFalloff density_falloff, typename KeyT>
    __global__ void create_instances_cu(
        const uint* __restrict__ primitive_n_touched_tiles,
        const uint* __restrict__ primitive_offsets,
        const ushort4* __restrict__ primitive_screen_bounds,
        const float2* __restrict__ primitive_center_shifted,
        const float3* __restrict__ primitive_conic,
        const bool* __restrict__ primitive_clip,
        KeyT* __restrict__ instance_keys,
        uint* __restrict__ instance_primitive_indices,
        const uint grid_width,
        const uint n_tiles,
        const uint n_primitives)
    {
        constexpr uint warp_size = 32;
        constexpr float rho_cutoff = ModeTraits<density_falloff>::max_cutoff_sq;
        auto block = cg::this_thread_block();
        auto warp = cg::tiled_partition<warp_size>(block);
        const uint thread_idx = cg::this_grid().thread_rank();
        const uint thread_rank = block.thread_rank();
        const uint warp_idx = warp.meta_group_rank();
        const uint warp_start = warp_idx * warp_size;
        const uint lane_idx = warp.thread_rank();
        const uint previous_lanes_mask = (1 << lane_idx) - 1;

        uint primitive_idx = thread_idx;
        bool active = true;
        if (primitive_idx >= n_primitives) {
            active = false;
            primitive_idx = n_primitives - 1;
        }

        const uint n_touched_tiles = primitive_n_touched_tiles[primitive_idx];
        if (n_touched_tiles == 0) active = false;

        if (warp.ballot(active) == 0) return;

        const ushort4 screen_bounds = primitive_screen_bounds[primitive_idx];
        const uint screen_bounds_width = static_cast<uint>(screen_bounds.y - screen_bounds.x);
        const uint instance_count = static_cast<uint>(screen_bounds.w - screen_bounds.z) * screen_bounds_width;
        const float2 center_shifted = primitive_center_shifted[primitive_idx];
        const float3 conic = primitive_conic[primitive_idx];
        const uint key_offset = primitive_clip[primitive_idx] ? n_tiles : 0;

        // offsets come from an inclusive scan over the exact tile counts
        uint current_write_offset = primitive_offsets[primitive_idx] - n_touched_tiles;

        for (uint instance_idx = 0; active && instance_idx < instance_count && instance_idx < config::n_sequential_threshold; instance_idx++) {
            const uint tile_x = screen_bounds.x + (instance_idx % screen_bounds_width);
            const uint tile_y = screen_bounds.z + (instance_idx / screen_bounds_width);
            if (will_primitive_contribute<config::tile_width, config::tile_height>(center_shifted, conic, tile_x, tile_y, rho_cutoff)) {
                const uint tile_idx = tile_y * grid_width + tile_x;
                const KeyT instance_key = static_cast<KeyT>(key_offset + tile_idx);
                instance_keys[current_write_offset] = instance_key;
                instance_primitive_indices[current_write_offset] = primitive_idx;
                current_write_offset++;
            }
        }

        const bool compute_cooperatively = active && instance_count > config::n_sequential_threshold;
        const uint remaining_threads = warp.ballot(compute_cooperatively);
        if (remaining_threads == 0) return;

        __shared__ ushort4 collected_screen_bounds[config::block_size_create_instances];
        __shared__ float2 collected_center_shifted[config::block_size_create_instances];
        __shared__ float3 collected_conic[config::block_size_create_instances];
        collected_screen_bounds[thread_rank] = screen_bounds;
        collected_center_shifted[thread_rank] = center_shifted;
        collected_conic[thread_rank] = conic;

        const uint n_remaining_threads = __popc(remaining_threads);
        for (uint n = 0; n < n_remaining_threads && n < warp_size; n++) {
            const uint current_lane = __fns(remaining_threads, 0, n + 1);
            const uint primitive_idx_coop = warp.shfl(primitive_idx, current_lane);
            const uint key_offset_coop = warp.shfl(key_offset, current_lane);
            uint current_write_offset_coop = warp.shfl(current_write_offset, current_lane);

            const uint read_offset_shared = warp_start + current_lane;
            const ushort4 screen_bounds_coop = collected_screen_bounds[read_offset_shared];
            const float2 center_shifted_coop = collected_center_shifted[read_offset_shared];
            const float3 conic_coop = collected_conic[read_offset_shared];

            const uint screen_bounds_width_coop = static_cast<uint>(screen_bounds_coop.y - screen_bounds_coop.x);
            const uint instance_count_coop = screen_bounds_width_coop * static_cast<uint>(screen_bounds_coop.w - screen_bounds_coop.z);

            const uint remaining_instance_count = instance_count_coop - config::n_sequential_threshold;
            const uint n_iterations = div_round_up(remaining_instance_count, warp_size);
            for (uint i = 0; i < n_iterations; i++) {
                const uint instance_idx = i * warp_size + lane_idx + config::n_sequential_threshold;
                const uint tile_x = screen_bounds_coop.x + (instance_idx % screen_bounds_width_coop);
                const uint tile_y = screen_bounds_coop.z + (instance_idx / screen_bounds_width_coop);
                const bool write = instance_idx < instance_count_coop && will_primitive_contribute<config::tile_width, config::tile_height>(center_shifted_coop, conic_coop, tile_x, tile_y, rho_cutoff);
                const uint write_ballot = warp.ballot(write);
                if (write) {
                    const uint write_offset = current_write_offset_coop + __popc(write_ballot & previous_lanes_mask);
                    const uint tile_idx = tile_y * grid_width + tile_x;
                    const KeyT instance_key = static_cast<KeyT>(key_offset_coop + tile_idx);
                    instance_keys[write_offset] = instance_key;
                    instance_primitive_indices[write_offset] = primitive_idx_coop;
                }
                const uint n_written = __popc(write_ballot);
                current_write_offset_coop += n_written;
            }
            warp.sync();
        }
    }

    template <typename KeyT>
    __global__ void extract_instance_ranges_cu(
        const KeyT* __restrict__ instance_keys,
        uint2* __restrict__ tile_instance_ranges,
        const uint n_instances)
    {
        const uint instance_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (instance_idx >= n_instances) return;
        const KeyT instance_tile_idx = instance_keys[instance_idx];
        if (instance_idx == 0) tile_instance_ranges[instance_tile_idx].x = 0;
        else {
            const KeyT previous_instance_tile_idx = instance_keys[instance_idx - 1];
            if (instance_tile_idx != previous_instance_tile_idx) {
                tile_instance_ranges[previous_instance_tile_idx].y = instance_idx;
                tile_instance_ranges[instance_tile_idx].x = instance_idx;
            }
        }
        if (instance_idx == n_instances - 1) tile_instance_ranges[instance_tile_idx].y = n_instances;
    }

    __global__ void extract_chunk_and_bucket_counts_cu(
        const uint2* __restrict__ tile_instance_ranges,
        uint* __restrict__ tile_n_chunks,
        uint* __restrict__ tile_n_buckets,
        const uint n_virtual_tiles)
    {
        const uint virtual_tile_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (virtual_tile_idx >= n_virtual_tiles) return;
        const uint2 instance_range = tile_instance_ranges[virtual_tile_idx];
        const uint n_instances = instance_range.y - instance_range.x;
        tile_n_chunks[virtual_tile_idx] = div_round_up(n_instances, static_cast<uint>(config::threads_blend));
        tile_n_buckets[virtual_tile_idx] = div_round_up(n_instances, 32u);
    }

    // chunks and buckets of clipped instances come last
    __global__ void extract_chunk_and_bucket_totals_cu(
        const uint* __restrict__ tile_chunks_offset,
        const uint* __restrict__ tile_buckets_offset,
        uint4* __restrict__ counters,
        const uint n_tiles)
    {
        counters[0] = make_uint4(
            tile_chunks_offset[2 * n_tiles - 1],
            tile_chunks_offset[n_tiles - 1],
            tile_buckets_offset[2 * n_tiles - 1],
            tile_buckets_offset[n_tiles - 1]
        );
    }

    // computes the optical depth contributed by a primitive along the ray through a pixel between the near and far plane:
    // density times the exact integral of the falloff over the ray segment inside the primitive (clipped only if clip is set), weighted
    // by the closeness to the main model's surface; numerator and denominator are |m|^2 and |d|^2 of the local-space ray line with
    // moment m and direction d, and depth_numerator_q hoists dot(MT3, cross(d, m))
    template <DensityFalloff density_falloff>
    __device__ inline float integrate_primitive(
        const float numerator,
        const float denominator,
        const Quadratic& depth_numerator_q,
        const float determinant,
        const float depth,
        const float density,
        const bool clip,
        const float du,
        const float dv,
        const float near_plane,
        const float far_plane,
        const float3 surface,
        const float depth_band)
    {
        if (numerator >= ModeTraits<density_falloff>::max_cutoff_sq * denominator) return 0.0f;
        const float denominator_rcp = 1.0f / denominator;
        const float rho_sq = numerator * denominator_rcp;
        // depth per local arc length (dot(MT3, d) equals the determinant of the local-to-view transform and is always positive)
        const float dz_ds = determinant * rsqrtf(denominator);
        // depth of the line's point closest to the center, which maps the near and far plane to local arc lengths
        const float z_mid = evaluate(depth_numerator_q, du, dv) * denominator_rcp + depth;
        float segment;
        if (clip) {
            const float dz_ds_rcp = 1.0f / dz_ds;
            segment = falloff_segment_integral<density_falloff>(rho_sq, (near_plane - z_mid) * dz_ds_rcp, (far_plane - z_mid) * dz_ds_rcp);
        }
        else segment = falloff_line_integral<density_falloff>(rho_sq);
        return density * segment * dz_ds * surface_weight(z_mid, dz_ds, surface, depth_band);
    }

    // one block per chunk of up to threads_blend instances of a tile, so dense tiles are spread over several blocks (exact, as
    // optical depth is a plain sum); tiles with several chunks write partial sums that resolve_tiles_cu adds up in a fixed order;
    // every thread handles two vertically adjacent pixels, which share the du-dependent terms of the quadratics;
    // without CLIP, the kernel processes the chunks of unclipped instances and the clipping path is compiled out
    template <DensityFalloff density_falloff, bool CLIP>
    __global__ void __launch_bounds__(config::threads_blend) blend_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_chunks_offset,
        const uint* __restrict__ instance_primitive_indices,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const float* __restrict__ primitive_density,
        float* __restrict__ optical_depth,
        float* __restrict__ partial_optical_depth,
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
        const uint chunk_idx = block.group_index().x + (CLIP ? tile_chunks_offset[n_tiles - 1] : 0);
        const uint thread_rank = block.thread_rank();

        // find the chunk's virtual tile: the first one whose inclusive chunk offset exceeds the chunk index (searched by every thread, as a
        // shared broadcast would cost a block per SM)
        uint lo = CLIP ? n_tiles : 0, hi = lo + n_tiles - 1;
        while (lo < hi) {
            const uint mid = (lo + hi) / 2;
            if (tile_chunks_offset[mid] > chunk_idx) hi = mid;
            else lo = mid + 1;
        }
        const uint virtual_tile_idx = lo;
        const uint tile_idx = CLIP ? virtual_tile_idx - n_tiles : virtual_tile_idx;
        const uint tile_first_chunk = (virtual_tile_idx == 0) ? 0 : tile_chunks_offset[virtual_tile_idx - 1];
        const uint2 tile_range = tile_instance_ranges[virtual_tile_idx];
        const uint chunk_start = tile_range.x + (chunk_idx - tile_first_chunk) * config::threads_blend;
        const int chunk_size = min(config::threads_blend, static_cast<int>(tile_range.y - chunk_start));
        // chunks with and without clipping
        const uint tile_n_chunks = tile_chunks_offset[tile_idx] - ((tile_idx == 0) ? 0 : tile_chunks_offset[tile_idx - 1])
            + tile_chunks_offset[n_tiles + tile_idx] - tile_chunks_offset[n_tiles + tile_idx - 1];

        // each thread handles a pixel in an even row of the tile and the pixel below it
        const uint local_idx0 = (thread_rank / config::tile_width) * 2 * config::tile_width + thread_rank % config::tile_width;
        const uint local_idx1 = local_idx0 + config::tile_width;
        const uint2 tile_coords = make_uint2(tile_idx % grid_width, tile_idx / grid_width);
        const uint2 pixel_coords0 = make_uint2(
            tile_coords.x * config::tile_width + local_idx0 % config::tile_width,
            tile_coords.y * config::tile_height + local_idx0 / config::tile_width
        );
        const uint2 pixel_coords1 = make_uint2(pixel_coords0.x, pixel_coords0.y + 1);
        const bool inside0 = pixel_coords0.x < width && pixel_coords0.y < height;
        const bool inside1 = pixel_coords1.x < width && pixel_coords1.y < height;
        const float u = __uint2float_rn(pixel_coords0.x) * focal_x_rcp + offset_x;
        const float v0 = __uint2float_rn(pixel_coords0.y) * focal_y_rcp + offset_y;
        const float v1 = __uint2float_rn(pixel_coords1.y) * focal_y_rcp + offset_y;
        const float ray_direction_view_z_rcp0 = sqrtf(u * u + v0 * v0 + 1.0f);
        const float ray_direction_view_z_rcp1 = sqrtf(u * u + v1 * v1 + 1.0f);
        const float2 tile_center = tile_center_ray(tile_coords, focal_x_rcp, focal_y_rcp, offset_x, offset_y);
        const float2 ray_offset0 = tile_ray_offset(local_idx0, focal_x_rcp, focal_y_rcp);
        const float2 ray_offset1 = tile_ray_offset(local_idx1, focal_x_rcp, focal_y_rcp);
        // expected depth, depth variance, and accumulated alpha of the main model at both pixels (alpha 0: no weighting)
        float3 surface_pixel0 = make_float3(0.0f), surface_pixel1 = make_float3(0.0f);
        if (surface_stats != nullptr) {
            const uint n_pixels = width * height;
            const uint pixel_idx0 = width * pixel_coords0.y + pixel_coords0.x;
            const uint pixel_idx1 = pixel_idx0 + width;
            if (inside0) surface_pixel0 = make_float3(surface_stats[pixel_idx0], surface_stats[n_pixels + pixel_idx0], surface_stats[2 * n_pixels + pixel_idx0]);
            if (inside1) surface_pixel1 = make_float3(surface_stats[pixel_idx1], surface_stats[n_pixels + pixel_idx1], surface_stats[2 * n_pixels + pixel_idx1]);
        }

        // collaborative loading and hoisting, packed into float4s (12 KB)
        __shared__ float4 collected[config::threads_blend][6];
        if (static_cast<int>(thread_rank) < chunk_size) {
            const uint primitive_idx = instance_primitive_indices[chunk_start + thread_rank];
            const float4 MT1 = primitive_MT1[primitive_idx];
            const float4 MT2 = primitive_MT2[primitive_idx];
            const float4 MT3 = primitive_MT3[primitive_idx];
            const float2 offset = expansion_offset(MT1, MT2, MT3, tile_center, focal_x_rcp, focal_y_rcp);
            const float2 expansion_point = tile_center + offset;
            const RayExpansion e = expand_ray(MT1 - expansion_point.x * MT3, MT2 - expansion_point.y * MT3, MT3);
            const Quadratic numerator_q = squared_norm(e.m, e.dm_du, e.dm_dv);
            const Quadratic denominator_q = squared_norm(e.d, e.dd_du, e.dd_dv);
            const Quadratic depth_numerator_q = CLIP || surface_stats != nullptr ? triple_product(make_float3(MT3), e) : Quadratic{};
            collected[thread_rank][0] = numerator_q.a;
            collected[thread_rank][1] = denominator_q.a;
            collected[thread_rank][2] = make_float4(numerator_q.b.x, numerator_q.b.y, denominator_q.b.x, denominator_q.b.y);
            collected[thread_rank][3] = make_float4(depth_numerator_q.b.x, depth_numerator_q.b.y, offset.x, offset.y);
            collected[thread_rank][4] = depth_numerator_q.a;
            const float determinant = dot(make_float3(MT3), e.d);
            const float density = primitive_density[primitive_idx];
            // without clipping and surface weighting, density and determinant only enter as their product
            collected[thread_rank][5] = make_float4(determinant, MT3.w, density, density * determinant);
        }
        block.sync();

        float optical_depth_pixel0 = 0.0f, optical_depth_pixel1 = 0.0f;
        if (inside0) {
            for (int j = 0; j < chunk_size; j++) {
                const float4 numerator_a = collected[j][0];
                const float4 denominator_a = collected[j][1];
                const float4 numerator_denominator_b = collected[j][2];
                const float4 depth_numerator_b_offset = collected[j][3];
                const float4 determinant_depth_density = collected[j][5];
                const float du = ray_offset0.x - depth_numerator_b_offset.z;
                const float dv0 = ray_offset0.y - depth_numerator_b_offset.w;
                const float dv1 = ray_offset1.y - depth_numerator_b_offset.w;
                // both pixels share du, so each quadratic reduces to c0 + dv * (c1 + c2 * dv) with c2 its dv^2 coefficient
                const float numerator_c0 = numerator_a.x + du * (numerator_a.y + du * numerator_a.w);
                const float numerator_c1 = numerator_a.z + du * numerator_denominator_b.x;
                const float denominator_c0 = denominator_a.x + du * (denominator_a.y + du * denominator_a.w);
                const float denominator_c1 = denominator_a.z + du * numerator_denominator_b.z;
                const float numerator0 = numerator_c0 + dv0 * (numerator_c1 + dv0 * numerator_denominator_b.y);
                const float denominator0 = denominator_c0 + dv0 * (denominator_c1 + dv0 * numerator_denominator_b.w);
                const float numerator1 = numerator_c0 + dv1 * (numerator_c1 + dv1 * numerator_denominator_b.y);
                const float denominator1 = denominator_c0 + dv1 * (denominator_c1 + dv1 * numerator_denominator_b.w);
                if (CLIP || surface_stats != nullptr) {
                    const Quadratic depth_numerator_q = {collected[j][4], make_float2(depth_numerator_b_offset.x, depth_numerator_b_offset.y)};
                    optical_depth_pixel0 += integrate_primitive<density_falloff>(
                        numerator0, denominator0, depth_numerator_q, determinant_depth_density.x, determinant_depth_density.y,
                        determinant_depth_density.z, CLIP, du, dv0, near_plane, far_plane, surface_pixel0, depth_band
                    );
                    if (inside1) optical_depth_pixel1 += integrate_primitive<density_falloff>(
                        numerator1, denominator1, depth_numerator_q, determinant_depth_density.x, determinant_depth_density.y,
                        determinant_depth_density.z, CLIP, du, dv1, near_plane, far_plane, surface_pixel1, depth_band
                    );
                }
                else {
                    // density * line integral * depth per local arc length
                    const float density_determinant = determinant_depth_density.w;
                    if (numerator0 < ModeTraits<density_falloff>::max_cutoff_sq * denominator0) optical_depth_pixel0 += density_determinant * rsqrtf(denominator0) * falloff_line_integral<density_falloff>(numerator0 / denominator0);
                    if (inside1 && numerator1 < ModeTraits<density_falloff>::max_cutoff_sq * denominator1) optical_depth_pixel1 += density_determinant * rsqrtf(denominator1) * falloff_line_integral<density_falloff>(numerator1 / denominator1);
                }
            }
        }
        // the ray length per view-space depth is the same for all primitives
        optical_depth_pixel0 *= ray_direction_view_z_rcp0;
        optical_depth_pixel1 *= ray_direction_view_z_rcp1;
        if (tile_n_chunks == 1) {
            if (inside0) optical_depth[width * pixel_coords0.y + pixel_coords0.x] = optical_depth_pixel0;
            if (inside1) optical_depth[width * pixel_coords1.y + pixel_coords1.x] = optical_depth_pixel1;
        }
        else {
            partial_optical_depth[chunk_idx * config::block_size_blend + local_idx0] = optical_depth_pixel0;
            partial_optical_depth[chunk_idx * config::block_size_blend + local_idx1] = optical_depth_pixel1;
        }
    }

    // one block per tile: sums the partials of tiles with several chunks in chunk order (deterministic), writes zero for empty tiles,
    // and sets up the bucket to virtual tile mapping for the backward pass
    __global__ void __launch_bounds__(config::block_size_blend) resolve_tiles_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_chunks_offset,
        const uint* __restrict__ tile_buckets_offset,
        const float* __restrict__ partial_optical_depth,
        float* __restrict__ optical_depth,
        uint* __restrict__ bucket_tile_index,
        const uint n_tiles,
        const uint width,
        const uint height,
        const uint grid_width)
    {
        auto block = cg::this_thread_block();
        const uint tile_idx = block.group_index().x;
        const uint thread_rank = block.thread_rank();

        // setup bucket to virtual tile mapping
        for (uint virtual_tile_idx = tile_idx; virtual_tile_idx < 2 * n_tiles; virtual_tile_idx += n_tiles) {
            const uint2 tile_range = tile_instance_ranges[virtual_tile_idx];
            const int n_buckets = div_round_up(static_cast<int>(tile_range.y - tile_range.x), 32);
            const uint bucket_offset = (virtual_tile_idx == 0) ? 0 : tile_buckets_offset[virtual_tile_idx - 1];
            for (int bucket_idx = thread_rank; bucket_idx < n_buckets; bucket_idx += config::block_size_blend) {
                bucket_tile_index[bucket_offset + bucket_idx] = virtual_tile_idx;
            }
        }

        const uint first_chunk = (tile_idx == 0) ? 0 : tile_chunks_offset[tile_idx - 1];
        const uint n_chunks = tile_chunks_offset[tile_idx] - first_chunk;
        const uint first_chunk_clipped = tile_chunks_offset[n_tiles + tile_idx - 1];
        const uint n_chunks_clipped = tile_chunks_offset[n_tiles + tile_idx] - first_chunk_clipped;
        if (n_chunks + n_chunks_clipped == 1) return; // written by blend_cu
        const uint2 pixel_coords = make_uint2(
            (tile_idx % grid_width) * config::tile_width + thread_rank % config::tile_width,
            (tile_idx / grid_width) * config::tile_height + thread_rank / config::tile_width
        );
        if (pixel_coords.x >= width || pixel_coords.y >= height) return;
        float optical_depth_pixel = 0.0f;
        for (uint chunk = first_chunk; chunk < first_chunk + n_chunks; chunk++) optical_depth_pixel += partial_optical_depth[chunk * config::block_size_blend + thread_rank];
        for (uint chunk = first_chunk_clipped; chunk < first_chunk_clipped + n_chunks_clipped; chunk++) {
            optical_depth_pixel += partial_optical_depth[chunk * config::block_size_blend + thread_rank];
        }
        optical_depth[width * pixel_coords.y + pixel_coords.x] = optical_depth_pixel;
    }

}
