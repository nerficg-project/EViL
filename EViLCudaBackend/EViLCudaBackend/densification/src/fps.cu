#include "fps.h"
#include "kernels_fps.cuh"
#include "densification_config.h"
#include "utils.h"
#include "helper_math.h"
#include <cstdint>

void evil::densification::morton_codes(
    const float3* points,
    int64_t* morton_codes,
    const float3* bounds_min,
    const float3* bounds_max,
    const int n_points,
    const cudaStream_t stream)
{
    kernels::fps::morton_codes_cu<<<div_round_up(n_points, config::block_size_morton), config::block_size_morton, 0, stream>>>(
        points,
        morton_codes,
        bounds_min,
        bounds_max,
        n_points
    );
    CHECK_CUDA(config::debug, "morton_codes")
}

void evil::densification::farthest_point_sampling(
    const float3* points,
    const float3* sorted_points,
    const int* sorted_indices,
    const float3* bucket_min,
    const float3* bucket_max,
    uint64_t* bucket_keys,
    float* distances,
    uint64_t* sample_keys,
    int64_t* sample_indices,
    const int n_points,
    const int n_buckets,
    const int n_samples,
    const int start_idx,
    const cudaStream_t stream)
{
    // one block per sm: the grid-wide sync dominates and its cost grows with the number of resident threads
    int device, n_sms;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, device);
    uint n_points_ = n_points, n_buckets_ = n_buckets, n_samples_ = n_samples, start_idx_ = start_idx;
    void* args[] = {
        &points, &sorted_points, &sorted_indices, &bucket_min, &bucket_max, &bucket_keys, &distances,
        &sample_keys, &sample_indices, &n_points_, &n_buckets_, &n_samples_, &start_idx_
    };
    cudaLaunchCooperativeKernel(reinterpret_cast<void*>(kernels::fps::farthest_point_sampling_cu), n_sms, config::block_size_fps, args, 0, stream);
    CHECK_CUDA(config::debug, "farthest_point_sampling")
}
