#pragma once

#include "helper_math.h"
#include "ct_buffer_utils.h"
#include "utils.h"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

#ifdef _WIN32
#include <cfloat>
#define __FLT_MAX__ FLT_MAX
#endif

namespace evil::ct_rendering::kernels {

    __device__ inline float max_contrib_plane(
        const float4 plane,
        const float4 VPMT1,
        const float4 VPMT2,
        const float4 VPMT4,
        float3& max_pos_screen)
    {
        const float norm = plane.w / (plane.x * plane.x + plane.y * plane.y + plane.z * plane.z);

        const float4 max_pos_local = -norm * plane;
        max_pos_screen.x = dot(make_float3(VPMT1), make_float3(max_pos_local)) + VPMT1.w;
        max_pos_screen.y = dot(make_float3(VPMT2), make_float3(max_pos_local)) + VPMT2.w;
        max_pos_screen.z = dot(make_float3(VPMT4), make_float3(max_pos_local)) + VPMT4.w;
        return -max_pos_local.w;
    }

    __device__ inline float max_contrib_ray(
        const float4 plane_a,
        const float4 plane_b,
        float3& max_pos)
    {
        const float3 d = {
            plane_a.y * plane_b.z - plane_a.z * plane_b.y,
            plane_a.z * plane_b.x - plane_a.x * plane_b.z,
            plane_a.x * plane_b.y - plane_a.y * plane_b.x,
        };

        const float3 m = {
            plane_a.w * plane_b.x - plane_a.x * plane_b.w,
            plane_a.w * plane_b.y - plane_a.y * plane_b.w,
            plane_a.w * plane_b.z - plane_a.z * plane_b.w,
        };

        const float3 m_div_dd = m / dot(d, d);
        max_pos = cross(d, m_div_dd);
        return dot(m, m_div_dd);
    }

    __device__ inline float max_contrib_ray(
        const float4 plane_a,
        const float4 plane_b,
        const float4 VPMT1,
        const float4 VPMT2,
        const float4 VPMT4,
        float3& max_pos_screen)
    {
        float3 max_pos_local;
        const float contrib = max_contrib_ray(plane_a, plane_b, max_pos_local);
        max_pos_screen.x = dot(make_float3(VPMT1), max_pos_local) + VPMT1.w;
        max_pos_screen.y = dot(make_float3(VPMT2), max_pos_local) + VPMT2.w;
        max_pos_screen.z = dot(make_float3(VPMT4), max_pos_local) + VPMT4.w;
        return contrib;
    }

    __device__ inline bool in_screen_range(
        const float position,
        const float extent,
        const float position_h)
    {
        return position > 0.0f && position < extent * position_h;
    }

    // minimum squared local-space distance of the viewing pyramid through the outermost pixel centers to the primitive's center
    // (zero if the center lies inside); near and far are tested separately, and primitives containing the camera are not
    // detected (the apex is not a candidate)
    __device__ inline float max_contrib_pyramid(
        const float4 VPMT1,
        const float4 VPMT2,
        const float4 VPMT4,
        const float width,
        const float height)
    {
        // centers behind the camera: not culled here
        if (VPMT4.w <= 0.0f) return 0.0f;

        float max_contrib = __FLT_MAX__;
        const float2 extent = make_float2(width - 1.0f, height - 1.0f);
        const bool between_x = VPMT1.w > 0.0f && VPMT1.w < extent.x * VPMT4.w;
        const bool between_y = VPMT2.w > 0.0f && VPMT2.w < extent.y * VPMT4.w;
        if (between_x && between_y) return 0.0f;

        const float dx = copysignf(extent.x * 0.5f, VPMT1.w - (extent.x * 0.5f * VPMT4.w));
        const float dy = copysignf(extent.y * 0.5f, VPMT2.w - (extent.y * 0.5f * VPMT4.w));

        const float4 closer_plane_x = VPMT1 - VPMT4 * (extent.x * 0.5f + dx);
        const float4 closer_plane_y = VPMT2 - VPMT4 * (extent.y * 0.5f + dy);

        // candidates on a side plane must lie within the other axis' range (which implies a positive depth), those on an edge in
        // front of the camera
        float3 pos_screen;
        float contrib = max_contrib_plane(closer_plane_x, VPMT1, VPMT2, VPMT4, pos_screen);
        if (contrib < max_contrib && in_screen_range(pos_screen.y, extent.y, pos_screen.z)) max_contrib = contrib;

        contrib = max_contrib_plane(closer_plane_y, VPMT1, VPMT2, VPMT4, pos_screen);
        if (contrib < max_contrib && in_screen_range(pos_screen.x, extent.x, pos_screen.z)) max_contrib = contrib;

        contrib = max_contrib_ray(closer_plane_x, closer_plane_y, VPMT1, VPMT2, VPMT4, pos_screen);
        if (contrib < max_contrib && pos_screen.z > 0.0f) max_contrib = contrib;

        const float4 other_plane_y = VPMT2 - VPMT4 * (extent.y * 0.5f - dy);
        contrib = max_contrib_ray(closer_plane_x, other_plane_y, VPMT1, VPMT2, VPMT4, pos_screen);
        if (contrib < max_contrib && pos_screen.z > 0.0f) max_contrib = contrib;

        const float4 other_plane_x = VPMT1 - VPMT4 * (extent.x * 0.5f - dx);
        contrib = max_contrib_ray(other_plane_x, closer_plane_y, VPMT1, VPMT2, VPMT4, pos_screen);
        if (contrib < max_contrib && pos_screen.z > 0.0f) max_contrib = contrib;

        return max_contrib;
    }

    __device__ inline float normalize_angle(float theta) {
        constexpr float pi = 3.141592654f;
        constexpr float two_pi = 2.0f * pi;
        theta = fmodf(theta, two_pi); // wrap to (-2pi, 2pi)
        if (theta > pi) theta -= two_pi; // adjust to (-pi, pi]
        if (theta <= -pi) theta += two_pi;
        return theta;
    }

    __device__ inline void compute_aabb_view(
        const float4 MT1,
        const float4 MT2,
        const float4 MT3,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float cutoff,
        float2& center,
        float2& extent)
    {
        constexpr float pi = 3.141592654f;
        constexpr float two_pi = 2.0f * pi;
        constexpr float max_theta = 0.5f * pi - 1e-5f;
        const float4 t = make_float4(cutoff, cutoff, cutoff, -1.0f);
        const float3 view_direction = normalize(make_float3(MT1.w, MT2.w, MT3.w));

        auto compute_theta = [&](const int axis) {
            const bool is_x = axis == 0;
            const float theta_mu = atan2f(is_x ? view_direction.x : view_direction.y, view_direction.z);

            const float4 MT_axis = is_x ? MT1 : MT2;
            const float squared_axis = dot(t, MT_axis * MT_axis);
            const float squared_z = dot(t, MT3 * MT3);
            const float mid = dot(t, MT_axis * MT3);
            const float inside_sqrt = mid * mid - squared_z * squared_axis;

            // set default to full screen
            float2 result = make_float2(-max_theta, max_theta);
            if (inside_sqrt > 0.0f) {
                float2 theta_axis = make_float2(
                    atan2f(-(mid + sqrtf(inside_sqrt)), -squared_z),
                    atan2f(-(mid - sqrtf(inside_sqrt)), -squared_z)
                );

                // rotate to get correct order
                while (theta_axis.x > theta_mu) theta_axis.x -= pi;
                while (theta_axis.x < (theta_mu - pi)) theta_axis.x += pi;
                while (theta_axis.y < theta_mu) theta_axis.y += pi;
                while (theta_axis.y > (theta_mu + pi)) theta_axis.y -= pi;

                const float2 theta_axis_norm = make_float2(normalize_angle(theta_axis.x), normalize_angle(theta_axis.y));
                if (theta_mu < 0.0f && fabsf(theta_axis_norm.x) < fabsf(theta_axis_norm.y)) theta_axis += two_pi;
                else if (theta_mu > 0.0f && fabsf(theta_axis_norm.y) < fabsf(theta_axis_norm.x)) theta_axis -= two_pi;

                // constrain angles to be in front of the camera
                result = make_float2(fmaxf(result.x, theta_axis.x), fminf(result.y, theta_axis.y));
            }

            return make_float2(tanf(result.x), tanf(result.y));
        };

        const float2 bounds_x = center_x + focal_x * compute_theta(0);
        const float2 bounds_y = center_y + focal_y * compute_theta(1);

        center = make_float2((bounds_x.y + bounds_x.x) / 2.0f, (bounds_y.y + bounds_y.x) / 2.0f);
        extent = make_float2((bounds_x.y - bounds_x.x) / 2.0f, (bounds_y.y - bounds_y.x) / 2.0f);
    }

    // based on https://github.com/r4dl/StopThePop-Rasterization/blob/d8cad09919ff49b11be3d693d1e71fa792f559bb/cuda_rasterizer/stopthepop/stopthepop_common.cuh#L131
    template <int tile_width, int tile_height>
    __device__ inline bool will_primitive_contribute(
        const float2& center,
        const float3& conic,
        const uint tile_x,
        const uint tile_y,
        const float rho_cutoff)
    {
        const float2 rect_min = make_float2(static_cast<float>(tile_x * tile_width), static_cast<float>(tile_y * tile_height));
        const float2 rect_max = make_float2(static_cast<float>((tile_x + 1) * tile_width - 1), static_cast<float>((tile_y + 1) * tile_height - 1));

        const float x_min_diff = rect_min.x - center.x;
        const float x_left = static_cast<float>(x_min_diff >= 0.0f);
        const float not_in_x_range = x_left + static_cast<float>(center.x > rect_max.x);

        const float y_min_diff = rect_min.y - center.y;
        const float y_above = static_cast<float>(y_min_diff >= 0.0f);
        const float not_in_y_range = y_above + static_cast<float>(center.y > rect_max.y);

        // let's hope the compiler optimizes this properly
        if (not_in_y_range + not_in_x_range == 0.0f) return true;
        else {
            const float2 closest_corner = make_float2(
                lerpf(rect_max.x, rect_min.x, x_left),
                lerpf(rect_max.y, rect_min.y, y_above)
            );

            const float2 diff = center - closest_corner;

            const float2 d = make_float2(
                copysignf(static_cast<float>(tile_width - 1), x_min_diff),
                copysignf(static_cast<float>(tile_height - 1), y_min_diff)
            );

            const float2 t = make_float2(
                not_in_y_range * __saturatef((d.x * conic.x * diff.x + d.x * conic.y * diff.y) / (d.x * conic.x * d.x)),
                not_in_x_range * __saturatef((d.y * conic.y * diff.x + d.y * conic.z * diff.y) / (d.y * conic.z * d.y))
            );

            const float2 max_contribution_point = closest_corner + t * d;
            const float2 delta = center - max_contribution_point;
            const float max_rho = conic.x * delta.x * delta.x + conic.z * delta.y * delta.y + 2.0f * conic.y * delta.x * delta.y;
            return max_rho <= rho_cutoff;
        }
    }

    // based on https://github.com/r4dl/StopThePop-Rasterization/blob/d8cad09919ff49b11be3d693d1e71fa792f559bb/cuda_rasterizer/stopthepop/stopthepop_common.cuh#L177
    template <int tile_width, int tile_height>
    __device__ inline uint compute_exact_n_touched_tiles(
        const float2& center_shifted,
        const float3& conic,
        const uint4& screen_bounds,
        const float rho_cutoff,
        const uint tile_count,
        const bool active)
    {
        constexpr uint warp_size = 32;
        auto block = cg::this_thread_block();
        auto warp = cg::tiled_partition<warp_size>(block);
        const uint lane_idx = warp.thread_rank();

        uint n_touched_tiles = 0;
        const uint screen_bounds_width = screen_bounds.y - screen_bounds.x;
        for (uint instance_idx = 0; active && instance_idx < tile_count && instance_idx < config::n_sequential_threshold; instance_idx++) {
            const uint tile_x = screen_bounds.x + (instance_idx % screen_bounds_width);
            const uint tile_y = screen_bounds.z + (instance_idx / screen_bounds_width);
            if (will_primitive_contribute<tile_width, tile_height>(center_shifted, conic, tile_x, tile_y, rho_cutoff)) n_touched_tiles++;
        }

        const bool compute_cooperatively = active && tile_count > config::n_sequential_threshold;
        const uint remaining_threads = warp.ballot(compute_cooperatively);
        if (remaining_threads == 0) return n_touched_tiles;

        const uint n_remaining_threads = __popc(remaining_threads);
        for (uint n = 0; n < n_remaining_threads && n < warp_size; n++) {
            const uint current_lane = __fns(remaining_threads, 0, n + 1);

            const uint2 min_screen_bounds_coop = make_uint2(
                warp.shfl(screen_bounds.x, current_lane),
                warp.shfl(screen_bounds.z, current_lane)
            );
            const uint screen_bounds_width_coop = warp.shfl(screen_bounds_width, current_lane);
            const uint tile_count_coop = warp.shfl(tile_count, current_lane);

            const float2 center_shifted_coop = make_float2(
                warp.shfl(center_shifted.x, current_lane),
                warp.shfl(center_shifted.y, current_lane)
            );
            const float3 conic_coop = make_float3(
                warp.shfl(conic.x, current_lane),
                warp.shfl(conic.y, current_lane),
                warp.shfl(conic.z, current_lane)
            );

            const uint remaining_tile_count = tile_count_coop - config::n_sequential_threshold;
            const uint n_iterations = div_round_up(remaining_tile_count, warp_size);
            uint n_contributes = 0;
            for (uint i = 0; i < n_iterations; i++) {
                const uint instance_idx = i * warp_size + lane_idx + config::n_sequential_threshold;
                const uint tile_x = min_screen_bounds_coop.x + (instance_idx % screen_bounds_width_coop);
                const uint tile_y = min_screen_bounds_coop.y + (instance_idx / screen_bounds_width_coop);
                const bool contributes = instance_idx < tile_count_coop && will_primitive_contribute<tile_width, tile_height>(center_shifted_coop, conic_coop, tile_x, tile_y, rho_cutoff);
                const uint contributes_ballot = warp.ballot(contributes);
                n_contributes += __popc(contributes_ballot);
            }
            if (current_lane == lane_idx) n_touched_tiles += n_contributes;
        }

        return n_touched_tiles;
    }

}
