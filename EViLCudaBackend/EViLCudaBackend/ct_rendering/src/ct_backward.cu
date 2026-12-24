#include "ct_backward.h"
#include "ct_kernels_backward.cuh"
#include "ct_buffer_utils.h"
#include "ct_rendering_config.h"
#include "utils.h"
#include "helper_math.h"
#include <algorithm>

void evil::ct_rendering::backward(
    const float* grad_optical_depth,
    const float3* means,
    const float3* scales,
    const float4* rotations,
    const float* densities,
    const float4* w2c,
    char* primitive_buffers_blob,
    char* tile_buffers_blob,
    char* instance_buffers_blob,
    char* bucket_buffers_blob,
    float3* grad_means,
    float3* grad_scales,
    float4* grad_rotations,
    float* grad_densities,
    float4* grad_MT1,
    float4* grad_MT2,
    float4* grad_MT3,
    float* densification_info,
    const int n_primitives,
    const DensityFalloff density_falloff,
    const int n_instances,
    const int n_buckets,
    const int n_buckets_clipped,
    const int instance_primitive_indices_selector,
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
    const cudaStream_t side_stream)
{
    const dim3 grid(div_round_up(width, config::tile_width), div_round_up(height, config::tile_height), 1);
    const int n_tiles = grid.x * grid.y;
    const int end_bit = extract_end_bit(2 * n_tiles - 1); // instance keys are virtual tile indices

    PrimitiveBuffers primitive_buffers = PrimitiveBuffers::from_blob(primitive_buffers_blob, n_primitives);
    TileBuffers tile_buffers = TileBuffers::from_blob(tile_buffers_blob, n_tiles);
    BucketBuffers bucket_buffers = BucketBuffers::from_blob(bucket_buffers_blob, n_buckets);

    auto launch_blend_backward = [&](auto blend_backward, const uint* instance_primitive_indices, const int n_launch_buckets, const cudaStream_t launch_stream) {
        blend_backward<<<n_launch_buckets, 32, 0, launch_stream>>>(
            tile_buffers.instance_ranges,
            tile_buffers.buckets_offset,
            instance_primitive_indices,
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            primitive_buffers.density,
            grad_optical_depth,
            bucket_buffers.tile_index,
            grad_MT1,
            grad_MT2,
            grad_MT3,
            grad_densities, // dL/d(filtered density), converted to the log-density gradient in preprocess_backward_cu
            densification_info != nullptr ? densification_info + n_primitives : nullptr, // rendered optical depth summed over pixels
            n_tiles,
            width,
            height,
            grid.x,
            1.0f / focal_x,
            1.0f / focal_y,
            (0.5f - center_x) / focal_x,
            (0.5f - center_y) / focal_y,
            near_plane,
            far_plane,
            surface_stats,
            depth_band
        );
        CHECK_CUDA(config::debug, "blend_backward")
    };
    // note that with c++20 one could use a templated lambda to improve readability here
    auto dispatch_render_backward = [&](const uint* instance_primitive_indices) {
        with_mode_traits(density_falloff, [&](auto traits) {
            constexpr DensityFalloff mode = decltype(traits)::mode;
            if (n_buckets > n_buckets_clipped) launch_blend_backward(kernels::backward::blend_backward_cu<mode, false>, instance_primitive_indices, n_buckets - n_buckets_clipped, stream);
            if (n_buckets_clipped > 0) launch_blend_backward(kernels::backward::blend_backward_cu<mode, true>, instance_primitive_indices, n_buckets_clipped, side_stream);
        });
    };
    // the buckets with and without clipping are processed concurrently
    cudaEvent_t fork, join;
    cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&join, cudaEventDisableTiming);
    cudaEventRecord(fork, stream);
    cudaStreamWaitEvent(side_stream, fork);
    if (end_bit <= 16) {
        auto instance_buffers = InstanceBuffers<ushort>::from_blob(instance_buffers_blob, n_instances, end_bit);
        instance_buffers.primitive_indices.selector = instance_primitive_indices_selector;
        dispatch_render_backward(instance_buffers.primitive_indices.Current());
    }
    else {
        auto instance_buffers = InstanceBuffers<uint>::from_blob(instance_buffers_blob, n_instances, end_bit);
        instance_buffers.primitive_indices.selector = instance_primitive_indices_selector;
        dispatch_render_backward(instance_buffers.primitive_indices.Current());
    }
    cudaEventRecord(join, side_stream);
    cudaStreamWaitEvent(stream, join);
    cudaEventDestroy(fork);
    cudaEventDestroy(join);

    with_mode_traits(density_falloff, [&](auto traits) {
        constexpr DensityFalloff mode = decltype(traits)::mode;
        kernels::backward::preprocess_backward_cu<mode><<<div_round_up(n_primitives, config::block_size_preprocess_backward), config::block_size_preprocess_backward, 0, stream>>>(
            means,
            scales,
            rotations,
            densities,
            w2c,
            primitive_buffers.n_touched_tiles,
            grad_MT1,
            grad_MT2,
            grad_MT3,
            grad_means,
            grad_scales,
            grad_rotations,
            grad_densities,
            densification_info,
            n_primitives,
            std::max(focal_x, focal_y)
        );
    });
    CHECK_CUDA(config::debug, "preprocess_backward")
}
