#include "ct_mcmc.h"
#include "ct_kernels_mcmc.cuh"
#include "ct_densification_config.h"
#include "utils.h"
#include "helper_math.h"
#include <cstdint>

void evil::ct_densification::add_noise(
    const float3* raw_scales,
    const float4* raw_rotations,
    const float* raw_densities,
    float3* means,
    const int n_primitives,
    const float current_lr,
    const uint64_t seed,
    const uint64_t offset,
    const DensityFalloff density_falloff,
    const cudaStream_t stream)
{
    const int n_blocks = div_round_up(n_primitives, config::block_size_add_noise);
    with_mode_traits(density_falloff, [&](auto traits) {
        constexpr DensityFalloff mode = decltype(traits)::mode;
        kernels::mcmc::add_noise_cu<mode><<<n_blocks, config::block_size_add_noise, 0, stream>>>(
            raw_scales,
            raw_rotations,
            raw_densities,
            means,
            n_primitives,
            current_lr,
            seed,
            offset
        );
    });
    CHECK_CUDA(config::debug, "add_noise")
}
