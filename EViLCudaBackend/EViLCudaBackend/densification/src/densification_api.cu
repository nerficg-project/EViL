#include "densification_api.h"
#include "mcmc.h"
#include "fps.h"
#include "densification_config.h"
#include "helper_math.h"
#include "torch_utils.h"
#include "utils.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDAGuard.h>
#include <limits>
#include <mutex>
#include <tuple>
#include <cstdint>

std::tuple<torch::Tensor, torch::Tensor>
evil::densification::relocation_wrapper(
    const torch::Tensor& old_opacities,
    const torch::Tensor& old_scales,
    const torch::Tensor& n_samples_per_primitive)
{
    const at::cuda::CUDAGuard device_guard(old_opacities.device());

    const int n_primitives = old_opacities.size(0);
    const torch::TensorOptions float_options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
    torch::Tensor new_opacities = torch::empty({n_primitives, 1}, float_options);
    torch::Tensor new_scales = torch::empty({n_primitives, 3}, float_options);

    relocation_adjustment(
        old_opacities.contiguous().data_ptr<float>(),
        reinterpret_cast<float3*>(old_scales.contiguous().data_ptr<float>()),
        n_samples_per_primitive.contiguous().data_ptr<int64_t>(),
        new_opacities.data_ptr<float>(),
        reinterpret_cast<float3*>(new_scales.data_ptr<float>()),
        n_primitives,
        at::cuda::getCurrentCUDAStream()
    );

    return std::make_tuple(new_opacities, new_scales);
}

void
evil::densification::add_noise_wrapper(
    const torch::Tensor& raw_scales,
    const torch::Tensor& raw_rotations,
    const torch::Tensor& raw_opacities,
    torch::Tensor& means,
    const float current_lr)
{
    const at::cuda::CUDAGuard device_guard(means.device());

    // tensors must be contiguous CUDA float tensors
    CHECK_INPUT(config::debug, raw_scales, "raw_scales");
    CHECK_INPUT(config::debug, raw_rotations, "raw_rotations");
    CHECK_INPUT(config::debug, raw_opacities, "raw_opacities");
    CHECK_INPUT(config::debug, means, "means");

    // draw philox seed and offset from torch's cuda generator
    auto* generator = at::check_generator<at::CUDAGeneratorImpl>(at::cuda::detail::getDefaultCUDAGenerator());
    std::lock_guard<std::mutex> lock(generator->mutex_);
    const auto [seed, offset] = generator->philox_engine_inputs(4);

    add_noise(
        reinterpret_cast<float3*>(raw_scales.data_ptr<float>()),
        reinterpret_cast<float4*>(raw_rotations.data_ptr<float>()),
        raw_opacities.data_ptr<float>(),
        reinterpret_cast<float3*>(means.data_ptr<float>()),
        raw_scales.size(0),
        current_lr,
        seed,
        offset,
        at::cuda::getCurrentCUDAStream()
    );

}

torch::Tensor
evil::densification::farthest_point_sampling_wrapper(
    const torch::Tensor& points,
    const int n_samples,
    const int start_idx)
{
    const at::cuda::CUDAGuard device_guard(points.device());

    CHECK_INPUT(config::debug, points, "points");
    const int n_points = points.size(0);
    const int n_buckets = div_round_up(n_points, config::fps_bucket_size);
    const torch::TensorOptions long_options = torch::TensorOptions().dtype(torch::kLong).device(torch::kCUDA);

    // sort points along a morton curve so that consecutive points form compact buckets
    const auto [bounds_min, bounds_max] = points.aminmax(0);
    torch::Tensor codes = torch::empty({n_points}, long_options);
    morton_codes(
        reinterpret_cast<float3*>(points.data_ptr<float>()),
        codes.data_ptr<int64_t>(),
        reinterpret_cast<float3*>(bounds_min.data_ptr<float>()),
        reinterpret_cast<float3*>(bounds_max.data_ptr<float>()),
        n_points,
        at::cuda::getCurrentCUDAStream()
    );
    const torch::Tensor order = std::get<1>(codes.sort());
    const torch::Tensor sorted_points = points.index_select(0, order);
    const torch::Tensor sorted_indices = order.to(torch::kInt);

    // bucket bounds, padding the last bucket with its last point
    const torch::Tensor padded_points = torch::cat({sorted_points, sorted_points.slice(0, n_points - 1).expand({n_buckets * config::fps_bucket_size - n_points, 3})}).view({n_buckets, config::fps_bucket_size, 3});
    const torch::Tensor bucket_min = std::get<0>(padded_points.min(1)).contiguous();
    const torch::Tensor bucket_max = std::get<0>(padded_points.max(1)).contiguous();

    // keys pack the distance bits (initially infinity) above the inverted original index
    torch::Tensor bucket_keys = torch::full({n_buckets}, static_cast<int64_t>(0x7F80000000000000LL), long_options);
    torch::Tensor distances = torch::full({n_points}, std::numeric_limits<float>::infinity(), points.options());
    torch::Tensor sample_keys = torch::zeros({n_samples}, long_options);
    torch::Tensor sample_indices = torch::full({n_samples}, static_cast<int64_t>(start_idx), long_options);

    farthest_point_sampling(
        reinterpret_cast<float3*>(points.data_ptr<float>()),
        reinterpret_cast<float3*>(sorted_points.data_ptr<float>()),
        sorted_indices.data_ptr<int>(),
        reinterpret_cast<float3*>(bucket_min.data_ptr<float>()),
        reinterpret_cast<float3*>(bucket_max.data_ptr<float>()),
        reinterpret_cast<uint64_t*>(bucket_keys.data_ptr<int64_t>()),
        distances.data_ptr<float>(),
        reinterpret_cast<uint64_t*>(sample_keys.data_ptr<int64_t>()),
        sample_indices.data_ptr<int64_t>(),
        n_points,
        n_buckets,
        n_samples,
        start_idx,
        at::cuda::getCurrentCUDAStream()
    );

    return sample_indices;
}
