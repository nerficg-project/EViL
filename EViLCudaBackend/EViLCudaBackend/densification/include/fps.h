#pragma once

#include "helper_math.h"
#include <cstdint>

namespace evil::densification {

    void morton_codes(
        const float3* points,
        int64_t* morton_codes,
        const float3* bounds_min,
        const float3* bounds_max,
        const int n_points,
        const cudaStream_t stream);

    void farthest_point_sampling(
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
        const cudaStream_t stream);

}
