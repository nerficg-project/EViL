#include "ct_forward.h"
#include "ct_kernels_forward.cuh"
#include "ct_buffer_utils.h"
#include "ct_rendering_config.h"
#include "utils.h"
#include "helper_math.h"
#include <cub/cub.cuh>
#include <functional>

// optical depth is order-independent, so there is no depth sort: instances are only sorted by tile
std::tuple<int, int, int, int> evil::ct_rendering::forward(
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
    const cudaStream_t side_stream)
{
    const dim3 grid(div_round_up(width, config::tile_width), div_round_up(height, config::tile_height), 1);
    const int n_tiles = grid.x * grid.y;
    const int end_bit = extract_end_bit(2 * n_tiles - 1); // instance keys are virtual tile indices

    char* tile_buffers_blob = resize_tile_buffers(required<TileBuffers>(n_tiles));
    TileBuffers tile_buffers = TileBuffers::from_blob(tile_buffers_blob, n_tiles);

    cudaMemsetAsync(tile_buffers.instance_ranges, 0, sizeof(uint2) * 2 * n_tiles, stream);

    char* primitive_buffers_blob = resize_primitive_buffers(required<PrimitiveBuffers>(n_primitives));
    PrimitiveBuffers primitive_buffers = PrimitiveBuffers::from_blob(primitive_buffers_blob, n_primitives);

    with_mode_traits(density_falloff, [&](auto traits) {
        constexpr DensityFalloff mode = decltype(traits)::mode;
        kernels::forward::preprocess_cu<mode><<<div_round_up(n_primitives, config::block_size_preprocess), config::block_size_preprocess, 0, stream>>>(
            means,
            scales,
            rotations,
            densities,
            w2c,
            cam_position,
            primitive_buffers.n_touched_tiles,
            primitive_buffers.screen_bounds,
            primitive_buffers.center_shifted,
            primitive_buffers.conic,
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            primitive_buffers.density,
            primitive_buffers.clip,
            n_primitives,
            grid.x,
            grid.y,
            static_cast<float>(width),
            static_cast<float>(height),
            focal_x,
            focal_y,
            center_x,
            center_y,
            near_plane,
            far_plane
        );
    });
    CHECK_CUDA(config::debug, "preprocess")

    cub::DeviceScan::InclusiveSum(
        primitive_buffers.cub_workspace,
        primitive_buffers.cub_workspace_size,
        primitive_buffers.n_touched_tiles,
        primitive_buffers.offset,
        n_primitives,
        stream
    );
    CHECK_CUDA(config::debug, "cub::DeviceScan::InclusiveSum (primitive_buffers.offset)")

    int n_instances;
    cudaMemcpyAsync(&n_instances, primitive_buffers.offset + n_primitives - 1, sizeof(uint), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    // with 16x16 tiles and two virtual tiles per tile, 16 bit keys are sufficient for up to 8M pixels, i.e., 4Kx2K images
    // beyond that, 32 bit keys are needed and for best performance, we template the remaining rendering steps
    // note that with c++20 one could use a templated lambda to improve readability here
    int n_buckets, n_buckets_clipped, instance_primitive_indices_selector;
    #define DIFF_RENDER_ARGS \
        resize_instance_buffers, \
        resize_chunk_buffers, \
        resize_bucket_buffers, \
        primitive_buffers, \
        tile_buffers, \
        grid, \
        optical_depth, \
        stream, \
        side_stream, \
        n_primitives, \
        density_falloff, \
        n_instances, \
        n_tiles, \
        end_bit, \
        width, \
        height, \
        focal_x, \
        focal_y, \
        center_x, \
        center_y, \
        near_plane, \
        far_plane, \
        surface_stats, \
        depth_band, \
        n_buckets, \
        n_buckets_clipped, \
        instance_primitive_indices_selector
    if (end_bit <= 16) diff_render<ushort>(DIFF_RENDER_ARGS);
    else diff_render<uint>(DIFF_RENDER_ARGS);
    #undef DIFF_RENDER_ARGS

    return {n_instances, n_buckets, n_buckets_clipped, instance_primitive_indices_selector};
}

template <typename KeyT>
void evil::ct_rendering::diff_render(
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
    int& instance_primitive_indices_selector)
{
    char* instance_buffers_blob = resize_instance_buffers(required<InstanceBuffers<KeyT>>(n_instances, end_bit));
    InstanceBuffers<KeyT> instance_buffers = InstanceBuffers<KeyT>::from_blob(instance_buffers_blob, n_instances, end_bit);

    with_mode_traits(density_falloff, [&](auto traits) {
        constexpr DensityFalloff mode = decltype(traits)::mode;
        kernels::forward::create_instances_cu<mode, KeyT><<<div_round_up(n_primitives, config::block_size_create_instances), config::block_size_create_instances, 0, stream>>>(
            primitive_buffers.n_touched_tiles,
            primitive_buffers.offset,
            primitive_buffers.screen_bounds,
            primitive_buffers.center_shifted,
            primitive_buffers.conic,
            primitive_buffers.clip,
            instance_buffers.keys.Current(),
            instance_buffers.primitive_indices.Current(),
            grid.x,
            n_tiles,
            n_primitives
        );
    });
    CHECK_CUDA(config::debug, "create_instances")

    cub::DeviceRadixSort::SortPairs(
        instance_buffers.cub_workspace,
        instance_buffers.cub_workspace_size,
        instance_buffers.keys,
        instance_buffers.primitive_indices,
        n_instances,
        0, end_bit,
        stream
    );
    CHECK_CUDA(config::debug, "cub::DeviceRadixSort::SortPairs (tile)")

    instance_primitive_indices_selector = instance_buffers.primitive_indices.selector;

    if (n_instances > 0) {
        kernels::forward::extract_instance_ranges_cu<KeyT><<<div_round_up(n_instances, config::block_size_extract_instance_ranges), config::block_size_extract_instance_ranges, 0, stream>>>(
            instance_buffers.keys.Current(),
            tile_buffers.instance_ranges,
            n_instances
        );
        CHECK_CUDA(config::debug, "extract_instance_ranges")
    }

    kernels::forward::extract_chunk_and_bucket_counts_cu<<<div_round_up(2 * n_tiles, config::block_size_extract_chunk_and_bucket_counts), config::block_size_extract_chunk_and_bucket_counts, 0, stream>>>(
        tile_buffers.instance_ranges,
        tile_buffers.n_chunks,
        tile_buffers.n_buckets,
        2 * n_tiles
    );
    CHECK_CUDA(config::debug, "extract_chunk_and_bucket_counts")

    cub::DeviceScan::InclusiveSum(
        tile_buffers.cub_workspace,
        tile_buffers.cub_workspace_size,
        tile_buffers.n_chunks,
        tile_buffers.chunks_offset,
        2 * n_tiles,
        stream
    );
    CHECK_CUDA(config::debug, "cub::DeviceScan::InclusiveSum (tile_buffers.n_chunks)")

    cub::DeviceScan::InclusiveSum(
        tile_buffers.cub_workspace,
        tile_buffers.cub_workspace_size,
        tile_buffers.n_buckets,
        tile_buffers.buckets_offset,
        2 * n_tiles,
        stream
    );
    CHECK_CUDA(config::debug, "cub::DeviceScan::InclusiveSum (tile_buffers.n_buckets)")

    kernels::forward::extract_chunk_and_bucket_totals_cu<<<1, 1, 0, stream>>>(
        tile_buffers.chunks_offset,
        tile_buffers.buckets_offset,
        tile_buffers.counters,
        n_tiles
    );
    CHECK_CUDA(config::debug, "extract_chunk_and_bucket_totals")

    uint4 counters;
    cudaMemcpyAsync(&counters, tile_buffers.counters, sizeof(uint4), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const int n_chunks = counters.x;
    const int first_clipped_chunk = counters.y;
    n_buckets = counters.z;
    n_buckets_clipped = n_buckets - counters.w;

    char* chunk_buffers_blob = resize_chunk_buffers(required<ChunkBuffers>(n_chunks));
    ChunkBuffers chunk_buffers = ChunkBuffers::from_blob(chunk_buffers_blob, n_chunks);

    char* bucket_buffers_blob = resize_bucket_buffers(required<BucketBuffers>(n_buckets));
    BucketBuffers bucket_buffers = BucketBuffers::from_blob(bucket_buffers_blob, n_buckets);

    auto launch_blend = [&](auto blend, const int n_launch_chunks, const cudaStream_t launch_stream) {
        blend<<<n_launch_chunks, config::threads_blend, 0, launch_stream>>>(
            tile_buffers.instance_ranges,
            tile_buffers.chunks_offset,
            instance_buffers.primitive_indices.Current(),
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            primitive_buffers.density,
            optical_depth,
            chunk_buffers.partial_optical_depth,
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
        CHECK_CUDA(config::debug, "blend")
    };
    // the chunks with and without clipping are blended concurrently (both kernels write disjoint memory)
    cudaEvent_t fork, join;
    cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&join, cudaEventDisableTiming);
    cudaEventRecord(fork, stream);
    cudaStreamWaitEvent(side_stream, fork);
    with_mode_traits(density_falloff, [&](auto traits) {
        constexpr DensityFalloff mode = decltype(traits)::mode;
        if (first_clipped_chunk > 0) launch_blend(kernels::forward::blend_cu<mode, false>, first_clipped_chunk, stream);
        if (n_chunks > first_clipped_chunk) launch_blend(kernels::forward::blend_cu<mode, true>, n_chunks - first_clipped_chunk, side_stream);
    });
    cudaEventRecord(join, side_stream);
    cudaStreamWaitEvent(stream, join);
    cudaEventDestroy(fork);
    cudaEventDestroy(join);

    kernels::forward::resolve_tiles_cu<<<n_tiles, config::block_size_blend, 0, stream>>>(
        tile_buffers.instance_ranges,
        tile_buffers.chunks_offset,
        tile_buffers.buckets_offset,
        chunk_buffers.partial_optical_depth,
        optical_depth,
        bucket_buffers.tile_index,
        n_tiles,
        width,
        height,
        grid.x
    );
    CHECK_CUDA(config::debug, "resolve_tiles")
}
