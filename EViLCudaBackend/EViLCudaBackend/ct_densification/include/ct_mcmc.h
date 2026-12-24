#pragma once

#include "ct_densification_config.h"
#include "helper_math.h"
#include <cstdint>

namespace evil::ct_densification {

    void add_noise(
        const float3* raw_scales,
        const float4* raw_rotations,
        const float* raw_densities,
        float3* means,
        const int n_primitives,
        const float current_lr,
        const uint64_t seed,
        const uint64_t offset,
        const DensityFalloff density_falloff,
        const cudaStream_t stream);

}
