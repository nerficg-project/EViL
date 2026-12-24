#pragma once

#include "ct_rendering_config.h"
#include "helper_math.h"
#include <cub/cub.cuh>
#include <cstdint>

namespace evil::ct_rendering {

    inline __host__ int extract_end_bit(uint n) {
        int leading_zeros = 0;
        if ((n & 0xffff0000) == 0) { leading_zeros += 16; n <<= 16; }
        if ((n & 0xff000000) == 0) { leading_zeros += 8; n <<= 8; }
        if ((n & 0xf0000000) == 0) { leading_zeros += 4; n <<= 4; }
        if ((n & 0xc0000000) == 0) { leading_zeros += 2; n <<= 2; }
        if ((n & 0x80000000) == 0) { leading_zeros += 1; }
        return 32 - leading_zeros;
    }

    struct mat3x3 {
        float m11, m12, m13;
        float m21, m22, m23;
        float m31, m32, m33;
    };

    template <typename T>
    static void obtain(char*& blob, T*& ptr, size_t count) {
        constexpr size_t alignment = 128;
        size_t offset = (reinterpret_cast<size_t>(blob) + alignment - 1) & ~(alignment - 1);
        ptr = reinterpret_cast<T*>(offset);
        blob = reinterpret_cast<char*>(ptr + count);
    }

    template <typename T, typename... Args>
    size_t required(size_t P, Args... args) {
        char* size = nullptr;
        T::from_blob(size, P, args...);
        return ((size_t)size);
    }

    // optical depth is a plain sum over primitives, so no depth ordering is needed:
    // the instance offsets are computed with a scan over all primitives to keep the instance order deterministic
    struct PrimitiveBuffers {
        size_t cub_workspace_size;
        char* cub_workspace;
        uint* n_touched_tiles;
        uint* offset;
        ushort4* screen_bounds;
        float2* center_shifted;
        float3* conic;
        float4* MT1;
        float4* MT2;
        float4* MT3;
        float* density;
        bool* clip;

        static PrimitiveBuffers from_blob(char*& blob, int n_primitives) {
            PrimitiveBuffers buffers;
            obtain(blob, buffers.n_touched_tiles, n_primitives);
            obtain(blob, buffers.offset, n_primitives);
            obtain(blob, buffers.screen_bounds, n_primitives);
            obtain(blob, buffers.center_shifted, n_primitives);
            obtain(blob, buffers.conic, n_primitives);
            obtain(blob, buffers.MT1, n_primitives);
            obtain(blob, buffers.MT2, n_primitives);
            obtain(blob, buffers.MT3, n_primitives);
            obtain(blob, buffers.density, n_primitives);
            obtain(blob, buffers.clip, n_primitives);
            cub::DeviceScan::InclusiveSum(
                nullptr, buffers.cub_workspace_size,
                buffers.n_touched_tiles, buffers.offset,
                n_primitives
            );
            obtain(blob, buffers.cub_workspace, buffers.cub_workspace_size);
            return buffers;
        }
    };

    template <typename KeyT>
    struct InstanceBuffers {
        size_t cub_workspace_size;
        char* cub_workspace;
        cub::DoubleBuffer<KeyT> keys;
        cub::DoubleBuffer<uint> primitive_indices;

        static InstanceBuffers from_blob(char*& blob, int n_instances, int end_bit) {
            InstanceBuffers buffers;
            KeyT* keys_current;
            obtain(blob, keys_current, n_instances);
            KeyT* keys_alternate;
            obtain(blob, keys_alternate, n_instances);
            buffers.keys = cub::DoubleBuffer<KeyT>(keys_current, keys_alternate);
            uint* primitive_indices_current;
            obtain(blob, primitive_indices_current, n_instances);
            uint* primitive_indices_alternate;
            obtain(blob, primitive_indices_alternate, n_instances);
            buffers.primitive_indices = cub::DoubleBuffer<uint>(primitive_indices_current, primitive_indices_alternate);
            cub::DeviceRadixSort::SortPairs(
                nullptr, buffers.cub_workspace_size,
                buffers.keys, buffers.primitive_indices,
                n_instances,
                0, end_bit
            );
            obtain(blob, buffers.cub_workspace, buffers.cub_workspace_size);
            return buffers;
        }
    };

    // per virtual tile: tile_idx holds the tile's unclipped instances, n_tiles + tile_idx its clipped ones
    struct TileBuffers {
        size_t cub_workspace_size;
        char* cub_workspace;
        uint2* instance_ranges;
        uint* n_chunks;
        uint* chunks_offset;
        uint* n_buckets;
        uint* buckets_offset;
        uint4* counters;

        static TileBuffers from_blob(char*& blob, int n_tiles) {
            TileBuffers buffers;
            const int n_virtual_tiles = 2 * n_tiles;
            obtain(blob, buffers.instance_ranges, n_virtual_tiles);
            obtain(blob, buffers.n_chunks, n_virtual_tiles);
            obtain(blob, buffers.chunks_offset, n_virtual_tiles);
            obtain(blob, buffers.n_buckets, n_virtual_tiles);
            obtain(blob, buffers.buckets_offset, n_virtual_tiles);
            obtain(blob, buffers.counters, 1);
            cub::DeviceScan::InclusiveSum(
                nullptr, buffers.cub_workspace_size,
                buffers.n_buckets, buffers.buckets_offset,
                n_virtual_tiles
            );
            obtain(blob, buffers.cub_workspace, buffers.cub_workspace_size);
            return buffers;
        }
    };

    // the forward pass processes the instances of a tile in chunks of threads_blend; tiles with several chunks need partial sums
    struct ChunkBuffers {
        float* partial_optical_depth;

        static ChunkBuffers from_blob(char*& blob, int n_chunks) {
            ChunkBuffers buffers;
            obtain(blob, buffers.partial_optical_depth, static_cast<size_t>(n_chunks) * config::block_size_blend);
            return buffers;
        }
    };

    // the backward pass processes one bucket of 32 instances per warp and only needs to know the bucket's tile
    struct BucketBuffers {
        uint* tile_index;

        static BucketBuffers from_blob(char*& blob, int n_buckets) {
            BucketBuffers buffers;
            obtain(blob, buffers.tile_index, n_buckets);
            return buffers;
        }
    };

}
