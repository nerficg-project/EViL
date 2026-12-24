#include "backward.h"
#include "kernels_backward.cuh"
#include "buffer_utils.h"
#include "rasterization_config.h"
#include "utils.h"
#include <tiny-cuda-nn/rtc_kernel.h>
#include <type_traits>

void evil::rasterization::backward(
    tcnn::CudaRtcKernel* rtc_preprocess_backward,
    const float* grad_image,
    const float* grad_confidence_map,
    const float3* means,
    const float3* scales,
    const float4* rotations,
    const float* opacities,
    const AppearanceInputs& appearance,
    const float4* w2c,
    const float3* cam_position,
    const float3* bg_color,
    const float* image,
    const float* structural_error_map,
    char* primitive_buffers_blob,
    char* tile_buffers_blob,
    char* instance_buffers_blob,
    char* bucket_buffers_blob,
    float2* grad_mean2d_helper,
    float* grad_conic_helper,
    float2* grad_mean2d_abs_helper,
    float4* grad_MT_helper,
    float3* grad_position_view_abs_helper,
    float* grad_color_helper,
    float3* grad_means,
    float3* grad_scales,
    float4* grad_rotations,
    float* grad_opacities,
    const AppearanceGradients& grad_appearance,
    float* grad_confidences,
    float* densification_info,
    float* relocation_scores,
    float* structural_errors,
    const int n_primitives,
    const int n_instances,
    const int n_buckets,
    const int instance_primitive_indices_selector,
    const int backward_shmem_bytes,
    const int appearance_degree,
    const int width,
    const int height,
    const float focal_x,
    const float focal_y,
    const float center_x,
    const float center_y,
    const float near_plane,
    const float far_plane,
    const bool proper_antialiasing,
    const bool eval3d,
    const bool render_base,
    const cudaStream_t stream)
{
    const dim3 grid(div_round_up(width, config::tile_width), div_round_up(height, config::tile_height), 1);
    const int n_tiles = grid.x * grid.y;
    const int end_bit = extract_end_bit(n_tiles - 1);

    PrimitiveBuffers primitive_buffers = PrimitiveBuffers::from_blob(primitive_buffers_blob, n_primitives, eval3d);
    TileBuffers tile_buffers = TileBuffers::from_blob(tile_buffers_blob, n_tiles);
    BucketBuffers bucket_buffers = BucketBuffers::from_blob(bucket_buffers_blob, n_buckets);

    // rows of the gradient w.r.t. the local-to-view transform (3D evaluation only)
    float4* grad_MT1_helper = grad_MT_helper;
    float4* grad_MT2_helper = eval3d ? grad_MT_helper + n_primitives : nullptr;
    float4* grad_MT3_helper = eval3d ? grad_MT_helper + 2 * n_primitives : nullptr;

    // note that with c++20 one could use a templated lambda to improve readability here
    auto dispatch_rasterize_backward = [&](const uint* instance_primitive_indices) {
        const bool compute_abs_grad = grad_mean2d_abs_helper != nullptr || grad_position_view_abs_helper != nullptr;
        const bool compute_confidence_grad = grad_confidences != nullptr;
        const bool compute_impact = relocation_scores != nullptr;
        const auto select_blend_backward_kernel = [&](auto eval3d_constant) {
            constexpr bool eval3d = decltype(eval3d_constant)::value;
            return compute_abs_grad
                ? (compute_confidence_grad ? (compute_impact ? kernels::backward::blend_backward_cu<eval3d, true, true, true> : kernels::backward::blend_backward_cu<eval3d, true, true, false>)
                                           : (compute_impact ? kernels::backward::blend_backward_cu<eval3d, true, false, true> : kernels::backward::blend_backward_cu<eval3d, true, false, false>))
                : (compute_confidence_grad ? (compute_impact ? kernels::backward::blend_backward_cu<eval3d, false, true, true> : kernels::backward::blend_backward_cu<eval3d, false, true, false>)
                                           : (compute_impact ? kernels::backward::blend_backward_cu<eval3d, false, false, true> : kernels::backward::blend_backward_cu<eval3d, false, false, false>));
        };
        const auto blend_backward_kernel = eval3d ? select_blend_backward_kernel(std::true_type{}) : select_blend_backward_kernel(std::false_type{});
        blend_backward_kernel<<<n_buckets, 32, 0, stream>>>(
            tile_buffers.instance_ranges,
            tile_buffers.buckets_offset,
            instance_primitive_indices,
            primitive_buffers.mean2d,
            primitive_buffers.conic_opacity,
            primitive_buffers.color,
            primitive_buffers.MT1,
            primitive_buffers.MT2,
            primitive_buffers.MT3,
            bg_color,
            grad_image,
            grad_confidence_map,
            image,
            structural_error_map,
            tile_buffers.final_transmittances,
            tile_buffers.max_n_processed,
            tile_buffers.n_processed,
            bucket_buffers.tile_index,
            bucket_buffers.color_transmittance,
            grad_mean2d_helper,
            grad_conic_helper,
            grad_MT1_helper,
            grad_MT2_helper,
            grad_MT3_helper,
            grad_opacities,
            grad_color_helper,
            grad_confidences,
            grad_mean2d_abs_helper,
            grad_position_view_abs_helper,
            relocation_scores,
            structural_errors,
            n_primitives,
            width,
            height,
            grid.x,
            n_tiles,
            1.0f / focal_x,
            1.0f / focal_y,
            (0.5f - center_x) / focal_x,
            (0.5f - center_y) / focal_y,
            near_plane,
            far_plane,
            proper_antialiasing
        );
        CHECK_CUDA(config::debug, "blend_backward")
    };
    if (end_bit <= 16) {
        auto instance_buffers = InstanceBuffers<ushort>::from_blob(instance_buffers_blob, n_instances, end_bit);
        instance_buffers.primitive_indices.selector = instance_primitive_indices_selector;
        dispatch_rasterize_backward(instance_buffers.primitive_indices.Current());
    }
    else {
        auto instance_buffers = InstanceBuffers<uint>::from_blob(instance_buffers_blob, n_instances, end_bit);
        instance_buffers.primitive_indices.selector = instance_primitive_indices_selector;
        dispatch_rasterize_backward(instance_buffers.primitive_indices.Current());
    }

    // jit-compiled preprocess backward (the neural appearance passes its dynamic shared memory requirement)
    rtc_preprocess_backward->launch(
        div_round_up(n_primitives, config::block_size_preprocess), config::block_size_preprocess, backward_shmem_bytes, stream,
        means,
        scales,
        rotations,
        opacities,
        appearance,
        w2c,
        cam_position,
        primitive_buffers.n_touched_tiles,
        primitive_buffers.color,
        grad_mean2d_helper,
        grad_conic_helper,
        grad_mean2d_abs_helper,
        grad_MT1_helper,
        grad_MT2_helper,
        grad_MT3_helper,
        grad_position_view_abs_helper,
        grad_color_helper,
        grad_means,
        grad_scales,
        grad_rotations,
        grad_opacities,
        grad_appearance,
        densification_info,
        n_primitives,
        appearance_degree,
        static_cast<float>(width),
        static_cast<float>(height),
        focal_x,
        focal_y,
        center_x,
        center_y,
        proper_antialiasing,
        render_base
    );
    CHECK_CUDA(config::debug, "preprocess_backward")
}
