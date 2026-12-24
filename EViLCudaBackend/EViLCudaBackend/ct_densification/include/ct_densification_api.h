#pragma once

#include <torch/extension.h>

namespace evil::ct_densification {

    void
    add_noise_wrapper(
        const torch::Tensor& raw_scales,
        const torch::Tensor& raw_rotations,
        const torch::Tensor& raw_densities,
        torch::Tensor& means,
        const float current_lr,
        const int density_falloff);

}
