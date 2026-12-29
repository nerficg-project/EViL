// jit-compiled residual colors kernel: evaluates the view-dependent color residual of the indexed primitives seen from the
// camera with the calls and inputs of preprocess_forward.cu; the token preamble, preprocess_common.cuh, and the selected
// appearance file are prepended by the loader (plus, for the neural model, the tcnn-generated eval_model)
// JIT_KERNEL_NAME expands to residual_colors_{sh|sv|nasg|nasgabor|neural|sb}_cu

__global__ void JIT_KERNEL_NAME(
    const int64_t* __restrict__ indices,
    const float3* __restrict__ means,
    const evil::AppearanceInputs appearance,
    const float3* __restrict__ cam_position_tensor,
    float3* __restrict__ residual_colors,
    const uint32_t n_indices,
    const uint32_t appearance_degree)
{
    using namespace evil;
    const uint32_t thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

    bool active = true;
    uint32_t idx = thread_idx;
    if (idx >= n_indices) {
        active = false;
        idx = n_indices - 1;
    }

    const uint32_t primitive_idx = static_cast<uint32_t>(indices[idx]);
    const float3 position = means[primitive_idx];
    const float3 cam_position = cam_position_tensor[0];

#if JIT_APPEARANCE_MODEL == 1
    const float3 residual = sh_residual(
        reinterpret_cast<const float3*>(appearance.residual_params),
        position, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 2
    const float3 residual = sv_residual(
        appearance.residual_params,
        position, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 3
    const float3 residual = nasg_residual(
        appearance.residual_params,
        position, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 4
    const float3 residual = nasgabor_residual(
        appearance.residual_params,
        position, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 5
    // residual mlp evaluation where all lanes must participate (warp-cooperative mma)
    tvec<__half, 3> mlp_output;
    const float3 residual = neural_residual(
        appearance,
        position, cam_position,
        nullptr,
        mlp_output,
        primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 6
    const float3 residual = sb_residual(
        appearance.residual_params,
        position, cam_position,
        primitive_idx, appearance_degree
    );
#endif

    if (active) residual_colors[idx] = residual;
}
