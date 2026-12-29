#pragma once

#include <torch/extension.h>
#include <tuple>

namespace evil::densification {

    std::tuple<torch::Tensor, torch::Tensor>
    relocation_wrapper(
        const torch::Tensor& old_opacities,
        const torch::Tensor& old_scales,
        const torch::Tensor& n_samples_per_primitive);

    void
    add_noise_wrapper(
        const torch::Tensor& raw_scales,
        const torch::Tensor& raw_rotations,
        const torch::Tensor& raw_opacities,
        torch::Tensor& means,
        const float current_lr);

    torch::Tensor
    farthest_point_sampling_wrapper(
        const torch::Tensor& points,
        const int n_samples,
        const int start_idx);

    std::tuple<torch::Tensor, torch::Tensor>
    color_initialization_targets_wrapper(
        const torch::Tensor& candidates,
        const torch::Tensor& visible,
        const torch::Tensor& means,
        const torch::Tensor& raw_scales,
        torch::Tensor& color_init_iterations,
        const torch::Tensor& w2c,
        const torch::Tensor& rgb_gt,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const int iteration,
        const int n_iterations);

}
