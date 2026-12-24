#pragma once

#include "ct_buffer_utils.h"
#include "ct_rendering_config.h"
#include "helper_math.h"
#include <functional>
#include <tuple>

namespace evil::ct_rendering {

    std::tuple<int, int, int, int> forward(
        std::function<char* (size_t)> resize_primitive_buffers,
        std::function<char* (size_t)> resize_tile_buffers,
        std::function<char* (size_t)> resize_instance_buffers,
        std::function<char* (size_t)> resize_chunk_buffers,
        std::function<char* (size_t)> resize_bucket_buffers,
        const float3* means,
        const float3* scales,
        const float4* rotations,
        const float* densities,
        const float4* w2c,
        const float3* cam_position,
        float* optical_depth,
        const int n_primitives,
        const DensityFalloff density_falloff,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const float* surface_stats,
        const float depth_band,
        const cudaStream_t stream,
        const cudaStream_t side_stream);

    template <typename KeyT>
    void diff_render(
        std::function<char* (size_t)>& resize_instance_buffers,
        std::function<char* (size_t)>& resize_chunk_buffers,
        std::function<char* (size_t)>& resize_bucket_buffers,
        PrimitiveBuffers& primitive_buffers,
        TileBuffers& tile_buffers,
        const dim3& grid,
        float* optical_depth,
        const cudaStream_t stream,
        const cudaStream_t side_stream,
        const int n_primitives,
        const DensityFalloff density_falloff,
        const int n_instances,
        const int n_tiles,
        const int end_bit,
        const int width,
        const int height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float near_plane,
        const float far_plane,
        const float* surface_stats,
        const float depth_band,
        int& n_buckets,
        int& n_buckets_clipped,
        int& instance_primitive_indices_selector);

}
