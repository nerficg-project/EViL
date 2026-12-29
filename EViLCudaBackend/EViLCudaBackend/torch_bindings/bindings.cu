#include <torch/extension.h>
#include "rasterization_api.h"
#include "appearance.h"
#include "adam.h"
#include "filter3d.h"
#include "densification_api.h"
#include "ct_rendering_api.h"
#include "ct_densification_api.h"
#include <pybind11_json/pybind11_json.hpp>

namespace rasterization_api = evil::rasterization;
namespace adam_api = evil::adam;
namespace filter3d_api = evil::filter3d;
namespace densification_api = evil::densification;
namespace ct_rendering_api = evil::ct_rendering;
namespace ct_densification_api = evil::ct_densification;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("set_rtc_dirs", &rasterization_api::set_rtc_dirs);
    py::class_<rasterization_api::Rasterizer>(m, "Rasterizer")
        .def(py::init<>())
        .def("set_appearance", &rasterization_api::Rasterizer::set_appearance)
        .def("set_residual_mlp", &rasterization_api::Rasterizer::set_residual_mlp);
    m.def("forward", &rasterization_api::forward_wrapper);
    m.def("backward", &rasterization_api::backward_wrapper);
    m.def("inference", &rasterization_api::inference_wrapper);
    m.def("pruning_scores", &rasterization_api::pruning_scores_wrapper);
    m.def("compute_residual_colors", &rasterization_api::residual_colors_wrapper);
    m.def("adam_step", &adam_api::adam_step_wrapper);
    m.def("update_3d_filter", &filter3d_api::update_3d_filter_wrapper);
    m.def("relocation_adjustment", &densification_api::relocation_wrapper);
    m.def("add_noise", &densification_api::add_noise_wrapper);
    m.def("farthest_point_sampling", &densification_api::farthest_point_sampling_wrapper);
    m.def("compute_color_initialization_targets", &densification_api::color_initialization_targets_wrapper);
    m.def("ct_forward", &ct_rendering_api::forward_wrapper);
    m.def("ct_backward", &ct_rendering_api::backward_wrapper);
    m.def("ct_add_noise", &ct_densification_api::add_noise_wrapper);
}
