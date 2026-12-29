#include "ct_densification_api.h"
#include "ct_densification_config.h"
#include "helper_math.h"
#include "torch_utils.h"
#include "utils.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDAGuard.h>
#include <curand_philox4x32_x.h>
#include <mutex>
#include <cstdint>

namespace evil::ct_densification {

    struct mat3x3 {
        float m11, m12, m13;
        float m21, m22, m23;
        float m31, m32, m33;
    };

    struct __align__(8) mat3x3_triu {
        float m11, m12, m13, m22, m23, m33;
    };

    // box-muller transform of two uniformly distributed 32-bit integers into two standard normal samples
    __device__ inline float2 box_muller(const uint bits_u, const uint bits_v) {
        const float u = fmaf(static_cast<float>(bits_u), 2.3283064e-10f, 1.1641532e-10f); // (0, 1]
        const float radius = sqrtf(-2.0f * logf(u));
        float s, c;
        sincosf(static_cast<float>(bits_v) * 1.4629181e-9f, &s, &c); // [0, 2pi]
        return make_float2(radius * c, radius * s);
    }

    template <DensityFalloff density_falloff>
    __global__ void add_noise_cu(
        const float3* __restrict__ raw_scales,
        const float4* __restrict__ raw_rotations,
        const float* __restrict__ raw_densities,
        float3* __restrict__ means,
        const uint n_primitives,
        const float current_lr,
        const uint64_t seed,
        const uint64_t offset)
    {
        const uint primitive_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (primitive_idx >= n_primitives) return;

        // compute 3d covariance from scale and rotation
        const float3 raw_scale = raw_scales[primitive_idx];
        const float3 variance = expf(2.0f * raw_scale);
        const float4 raw_rotation = raw_rotations[primitive_idx];
        auto [r, x, y, z] = raw_rotation;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float rx = r * x, ry = r * y, rz = r * z;
        const float norm_sq = r * r + xx + yy + zz;
        if (norm_sq < 1e-8f) return;
        const float norm_sq_rcp = 1.0f / norm_sq;
        const mat3x3 R = {
            1.0f - 2.0f * (yy + zz) * norm_sq_rcp, 2.0f * (xy - rz) * norm_sq_rcp, 2.0f * (xz + ry) * norm_sq_rcp,
            2.0f * (xy + rz) * norm_sq_rcp, 1.0f - 2.0f * (xx + zz) * norm_sq_rcp, 2.0f * (yz - rx) * norm_sq_rcp,
            2.0f * (xz - ry) * norm_sq_rcp, 2.0f * (yz + rx) * norm_sq_rcp, 1.0f - 2.0f * (xx + yy) * norm_sq_rcp
        };
        const mat3x3 RSS = {
            R.m11 * variance.x, R.m12 * variance.y, R.m13 * variance.z,
            R.m21 * variance.x, R.m22 * variance.y, R.m23 * variance.z,
            R.m31 * variance.x, R.m32 * variance.y, R.m33 * variance.z
        };
        const mat3x3_triu cov3d {
            RSS.m11 * R.m11 + RSS.m12 * R.m12 + RSS.m13 * R.m13,
            RSS.m11 * R.m21 + RSS.m12 * R.m22 + RSS.m13 * R.m23,
            RSS.m11 * R.m31 + RSS.m12 * R.m32 + RSS.m13 * R.m33,
            RSS.m21 * R.m21 + RSS.m22 * R.m22 + RSS.m23 * R.m23,
            RSS.m21 * R.m31 + RSS.m22 * R.m32 + RSS.m23 * R.m33,
            RSS.m31 * R.m31 + RSS.m32 * R.m32 + RSS.m33 * R.m33,
        };

        // sample noise using one philox evaluation per primitive
        const uint64_t counter = offset / 4;
        const uint4 bits = curand_Philox4x32_10(
            make_uint4(static_cast<uint>(counter), static_cast<uint>(counter >> 32), primitive_idx, 0u),
            make_uint2(static_cast<uint>(seed), static_cast<uint>(seed >> 32))
        );
        const float2 noise_xy = box_muller(bits.x, bits.y);
        const float3 noise = make_float3(noise_xy.x, noise_xy.y, box_muller(bits.z, bits.w).x);

        // transform noise
        const float3 transformed_noise = make_float3(
            dot(make_float3(cov3d.m11, cov3d.m12, cov3d.m13), noise),
            dot(make_float3(cov3d.m12, cov3d.m22, cov3d.m23), noise),
            dot(make_float3(cov3d.m13, cov3d.m23, cov3d.m33), noise)
        );

        // compute opacity-based noise scaling factor (opacity of the reference intersection)
        const float reference_length = ModeTraits<density_falloff>::reference_length_factor * sqrtf(fmaxf(variance.x, fmaxf(variance.y, variance.z)));
        const float opacity = -expm1f(-expf(raw_densities[primitive_idx]) * reference_length);
        const float op_sigmoid = 1.0f / (1.0f + expf(100.0f * opacity - 0.5f));
        // the noise covariance is that of the 3DGS Gaussian whose 1/255 truncation matches the primitive's extent
        constexpr float variance_scale = ModeTraits<density_falloff>::max_cutoff_sq / truncation_variance_3dgs;
        const float noise_factor = current_lr * variance_scale * op_sigmoid;

        // add noise to mean
        means[primitive_idx] += noise_factor * transformed_noise;
    }

    void
    add_noise_wrapper(
        const torch::Tensor& raw_scales,
        const torch::Tensor& raw_rotations,
        const torch::Tensor& raw_densities,
        torch::Tensor& means,
        const float current_lr,
        const int density_falloff)
    {
        const at::cuda::CUDAGuard device_guard(means.device());

        // tensors must be contiguous CUDA float tensors
        CHECK_INPUT(config::debug, raw_scales, "raw_scales");
        CHECK_INPUT(config::debug, raw_rotations, "raw_rotations");
        CHECK_INPUT(config::debug, raw_densities, "raw_densities");
        CHECK_INPUT(config::debug, means, "means");

        // draw philox seed and offset from torch's cuda generator
        auto* generator = at::check_generator<at::CUDAGeneratorImpl>(at::cuda::detail::getDefaultCUDAGenerator());
        std::lock_guard<std::mutex> lock(generator->mutex_);
        const auto [seed, offset] = generator->philox_engine_inputs(4);

        const int n_primitives = raw_scales.size(0);
        const auto add_noise_kernel = with_mode_traits(to_density_falloff(density_falloff), [](auto traits) { return add_noise_cu<decltype(traits)::mode>; });
        add_noise_kernel<<<div_round_up(n_primitives, config::block_size_add_noise), config::block_size_add_noise, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<float3*>(raw_scales.data_ptr<float>()),
            reinterpret_cast<float4*>(raw_rotations.data_ptr<float>()),
            raw_densities.data_ptr<float>(),
            reinterpret_cast<float3*>(means.data_ptr<float>()),
            n_primitives,
            current_lr,
            seed,
            offset
        );
        CHECK_CUDA(config::debug, "add_noise")
    }

}
