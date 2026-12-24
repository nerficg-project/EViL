#include "ct_rendering_api.h"
#include "ct_forward.h"
#include "ct_backward.h"
#include "torch_utils.h"
#include "ct_rendering_config.h"
#include "helper_math.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <functional>
#include <tuple>

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int, int, int, int>
evil::ct_rendering::forward_wrapper(
    const torch::Tensor& means,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& densities,
    const torch::Tensor& w2c,
    const torch::Tensor& cam_position,
    const int density_falloff,
    const int width,
    const int height,
    const float focal_x,
    const float focal_y,
    const float center_x,
    const float center_y,
    const float near_plane,
    const float far_plane,
    const torch::Tensor& surface_stats,
    const float depth_band)
{
    const at::cuda::CUDAGuard device_guard(means.device());

    // all optimizable tensors must be passed as contiguous CUDA float tensors
    CHECK_INPUT(config::debug, means, "means");
    CHECK_INPUT(config::debug, scales, "scales");
    CHECK_INPUT(config::debug, rotations, "rotations");
    CHECK_INPUT(config::debug, densities, "densities");

    const int n_primitives = means.size(0);
    const torch::TensorOptions float_options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
    const torch::TensorOptions byte_options = torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA);
    torch::Tensor optical_depth = torch::empty({1, height, width}, float_options);
    torch::Tensor primitive_buffers = torch::empty({0}, byte_options);
    torch::Tensor tile_buffers = torch::empty({0}, byte_options);
    torch::Tensor instance_buffers = torch::empty({0}, byte_options);
    torch::Tensor chunk_buffers = torch::empty({0}, byte_options); // only needed during the forward pass
    torch::Tensor bucket_buffers = torch::empty({0}, byte_options);
    const std::function<char*(size_t)> resize_primitive_buffers = resize_function_wrapper(primitive_buffers);
    const std::function<char*(size_t)> resize_tile_buffers = resize_function_wrapper(tile_buffers);
    const std::function<char*(size_t)> resize_instance_buffers = resize_function_wrapper(instance_buffers);
    const std::function<char*(size_t)> resize_chunk_buffers = resize_function_wrapper(chunk_buffers);
    const std::function<char*(size_t)> resize_bucket_buffers = resize_function_wrapper(bucket_buffers);

    auto [n_instances, n_buckets, n_buckets_clipped, instance_primitive_indices_selector] = forward(
        resize_primitive_buffers,
        resize_tile_buffers,
        resize_instance_buffers,
        resize_chunk_buffers,
        resize_bucket_buffers,
        reinterpret_cast<float3*>(means.data_ptr<float>()),
        reinterpret_cast<float3*>(scales.data_ptr<float>()),
        reinterpret_cast<float4*>(rotations.data_ptr<float>()),
        densities.data_ptr<float>(),
        reinterpret_cast<float4*>(w2c.contiguous().data_ptr<float>()),
        reinterpret_cast<float3*>(cam_position.contiguous().data_ptr<float>()),
        optical_depth.data_ptr<float>(),
        n_primitives,
        to_density_falloff(density_falloff),
        width,
        height,
        focal_x,
        focal_y,
        center_x,
        center_y,
        near_plane,
        far_plane,
        surface_stats.numel() > 0 ? surface_stats.contiguous().data_ptr<float>() : nullptr,
        depth_band,
        at::cuda::getCurrentCUDAStream(),
        at::cuda::getStreamFromPool()
    );

    return {
        optical_depth,
        primitive_buffers, tile_buffers, instance_buffers, bucket_buffers,
        n_instances, n_buckets, n_buckets_clipped, instance_primitive_indices_selector
    };
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
evil::ct_rendering::backward_wrapper(
    torch::Tensor& densification_info,
    const torch::Tensor& grad_optical_depth,
    const torch::Tensor& means,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& densities,
    const torch::Tensor& primitive_buffers,
    const torch::Tensor& tile_buffers,
    const torch::Tensor& instance_buffers,
    const torch::Tensor& bucket_buffers,
    const torch::Tensor& w2c,
    const torch::Tensor& cam_position,
    const int density_falloff,
    const int width,
    const int height,
    const float focal_x,
    const float focal_y,
    const float center_x,
    const float center_y,
    const float near_plane,
    const float far_plane,
    const torch::Tensor& surface_stats,
    const float depth_band,
    const int n_instances,
    const int n_buckets,
    const int n_buckets_clipped,
    const int instance_primitive_indices_selector)
{
    const at::cuda::CUDAGuard device_guard(means.device());

    const int n_primitives = means.size(0);
    const torch::TensorOptions float_options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
    torch::Tensor grad_means = torch::empty({n_primitives, 3}, float_options);
    torch::Tensor grad_scales = torch::empty({n_primitives, 3}, float_options);
    torch::Tensor grad_rotations = torch::empty({n_primitives, 4}, float_options);
    torch::Tensor grad_densities = torch::zeros({n_primitives, 1}, float_options);
    torch::Tensor grad_MT1 = torch::zeros({n_primitives, 4}, float_options);
    torch::Tensor grad_MT2 = torch::zeros({n_primitives, 4}, float_options);
    torch::Tensor grad_MT3 = torch::zeros({n_primitives, 4}, float_options);

    const bool update_densification_info = densification_info.size(0) > 0;

    backward(
        grad_optical_depth.contiguous().data_ptr<float>(),
        reinterpret_cast<float3*>(means.data_ptr<float>()),
        reinterpret_cast<float3*>(scales.data_ptr<float>()),
        reinterpret_cast<float4*>(rotations.data_ptr<float>()),
        densities.data_ptr<float>(),
        reinterpret_cast<float4*>(w2c.contiguous().data_ptr<float>()),
        reinterpret_cast<char*>(primitive_buffers.data_ptr()),
        reinterpret_cast<char*>(tile_buffers.data_ptr()),
        reinterpret_cast<char*>(instance_buffers.data_ptr()),
        reinterpret_cast<char*>(bucket_buffers.data_ptr()),
        reinterpret_cast<float3*>(grad_means.data_ptr<float>()),
        reinterpret_cast<float3*>(grad_scales.data_ptr<float>()),
        reinterpret_cast<float4*>(grad_rotations.data_ptr<float>()),
        grad_densities.data_ptr<float>(),
        reinterpret_cast<float4*>(grad_MT1.data_ptr<float>()),
        reinterpret_cast<float4*>(grad_MT2.data_ptr<float>()),
        reinterpret_cast<float4*>(grad_MT3.data_ptr<float>()),
        update_densification_info ? densification_info.data_ptr<float>() : nullptr,
        n_primitives,
        to_density_falloff(density_falloff),
        n_instances,
        n_buckets,
        n_buckets_clipped,
        instance_primitive_indices_selector,
        width,
        height,
        focal_x,
        focal_y,
        center_x,
        center_y,
        near_plane,
        far_plane,
        surface_stats.numel() > 0 ? surface_stats.contiguous().data_ptr<float>() : nullptr,
        depth_band,
        at::cuda::getCurrentCUDAStream(),
        at::cuda::getStreamFromPool()
    );

    return {grad_means, grad_scales, grad_rotations, grad_densities};
}
