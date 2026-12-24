#pragma once

#include "densification_config.h"
#include "helper_math.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cstdint>

namespace cg = cooperative_groups;

namespace evil::densification::kernels::fps {

    __device__ inline uint expand_bits(uint v) {
        v = (v * 0x00010001u) & 0xFF0000FFu;
        v = (v * 0x00000101u) & 0x0F00F00Fu;
        v = (v * 0x00000011u) & 0xC30C30C3u;
        v = (v * 0x00000005u) & 0x49249249u;
        return v;
    }

    __global__ void morton_codes_cu(
        const float3* __restrict__ points,
        int64_t* __restrict__ morton_codes,
        const float3* __restrict__ bounds_min,
        const float3* __restrict__ bounds_max,
        const uint n_points)
    {
        const uint point_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (point_idx >= n_points) return;
        const float3 extent = fmaxf(bounds_max[0] - bounds_min[0], 1e-12f);
        const float3 normalized = clamp((points[point_idx] - bounds_min[0]) / extent, 0.0f, 1.0f);
        const uint x = expand_bits(static_cast<uint>(normalized.x * 1023.0f));
        const uint y = expand_bits(static_cast<uint>(normalized.y * 1023.0f));
        const uint z = expand_bits(static_cast<uint>(normalized.z * 1023.0f));
        morton_codes[point_idx] = (x << 2) | (y << 1) | z;
    }

    // explicitly rounded so that the bucket bound below never exceeds the distance of any point inside the bucket
    __device__ inline float squared_distance(const float3 a, const float3 b) {
        const float3 d = a - b;
        return __fadd_rn(__fadd_rn(__fmul_rn(d.x, d.x), __fmul_rn(d.y, d.y)), __fmul_rn(d.z, d.z));
    }

    // distances are non-negative, so their bits are monotonic; ties go to the smallest original index
    __device__ inline uint64_t pack_key(const float distance, const uint original_idx) {
        return (static_cast<uint64_t>(__float_as_uint(distance)) << 32) | static_cast<uint64_t>(~original_idx);
    }

    // persistent kernel over buckets of spatially sorted points with one grid-wide sync per sample
    __global__ void __launch_bounds__(config::block_size_fps) farthest_point_sampling_cu(
        const float3* __restrict__ points,
        const float3* __restrict__ sorted_points,
        const int* __restrict__ sorted_indices,
        const float3* __restrict__ bucket_min,
        const float3* __restrict__ bucket_max,
        uint64_t* __restrict__ bucket_keys,
        float* __restrict__ distances,
        uint64_t* __restrict__ sample_keys,
        int64_t* __restrict__ sample_indices,
        const uint n_points,
        const uint n_buckets,
        const uint n_samples,
        const uint start_idx)
    {
        constexpr int n_warps_per_block = config::block_size_fps / 32;
        constexpr int points_per_lane = config::fps_bucket_size / 32;
        __shared__ uint64_t warp_keys[n_warps_per_block];
        const cg::grid_group grid = cg::this_grid();
        const cg::thread_block_tile<32> warp = cg::tiled_partition<32>(cg::this_thread_block());
        const uint lane_idx = warp.thread_rank();
        const uint n_warps = grid.num_threads() / 32;
        const uint global_warp_idx = grid.thread_rank() / 32;
        uint sample_idx = start_idx;
        for (uint i = 0; i < n_samples - 1; i++) {
            const float3 sample = points[sample_idx];
            uint64_t best_key = 0;
            // each lane tests one bucket, then the warp updates the buckets that need it together; buckets are strided
            // across warps so that the buckets near a sample are spread over the grid
            for (uint first_lane_bucket = 0; global_warp_idx + first_lane_bucket * n_warps < n_buckets; first_lane_bucket += 32) {
                const uint bucket_idx = global_warp_idx + (first_lane_bucket + lane_idx) * n_warps;
                uint64_t bucket_key = 0;
                bool update = false;
                if (bucket_idx < n_buckets) {
                    bucket_key = bucket_keys[bucket_idx];
                    // no distance in this bucket can shrink if the bucket's box is at least as far away as its farthest point
                    const float bound = squared_distance(clamp(sample, bucket_min[bucket_idx], bucket_max[bucket_idx]), sample);
                    update = bound < __uint_as_float(static_cast<uint>(bucket_key >> 32));
                }
                for (uint update_mask = warp.ballot(update); update_mask != 0; update_mask &= update_mask - 1) {
                    const uint update_lane = __ffs(update_mask) - 1;
                    const uint update_bucket_idx = global_warp_idx + (first_lane_bucket + update_lane) * n_warps;
                    uint64_t key = 0;
                    #pragma unroll
                    for (int j = 0; j < points_per_lane; j++) {
                        const uint point_idx = update_bucket_idx * config::fps_bucket_size + j * 32 + lane_idx;
                        if (point_idx < n_points) {
                            const float distance = fminf(distances[point_idx], squared_distance(sorted_points[point_idx], sample));
                            distances[point_idx] = distance;
                            key = max(key, pack_key(distance, sorted_indices[point_idx]));
                        }
                    }
                    key = cg::reduce(warp, key, cg::greater<uint64_t>());
                    if (lane_idx == update_lane) {
                        bucket_key = key;
                        bucket_keys[bucket_idx] = key;
                    }
                }
                best_key = max(best_key, bucket_key);
            }
            best_key = cg::reduce(warp, best_key, cg::greater<uint64_t>());
            if (lane_idx == 0) warp_keys[warp.meta_group_rank()] = best_key;
            __syncthreads();
            if (warp.meta_group_rank() == 0) {
                best_key = cg::reduce(warp, lane_idx < n_warps_per_block ? warp_keys[lane_idx] : 0, cg::greater<uint64_t>());
                if (lane_idx == 0) atomicMax(reinterpret_cast<unsigned long long*>(&sample_keys[i]), static_cast<unsigned long long>(best_key));
            }
            grid.sync();
            // bypass l1 since earlier reads may have cached this line
            sample_idx = ~static_cast<uint>(__ldcg(&sample_keys[i]));
            if (blockIdx.x == 0 && threadIdx.x == 0) sample_indices[i + 1] = sample_idx;
        }
    }

}
