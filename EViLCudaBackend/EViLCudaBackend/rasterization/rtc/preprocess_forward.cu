// jit-compiled forward preprocess kernel, shared by the training forward, optimized inference, and
// pruning score paths for every appearance model (JIT_APPEARANCE_MODEL: 0 = precomputed colors, 1 = sh,
// 2 = spherical voronoi, 3 = nasg, 4 = nasgabor, 5 = neural, 6 = sb); the token preamble, preprocess_common.cuh, and the selected
// appearance file are prepended by the loader (plus, for the neural model, the tcnn-generated eval_model)
//
// JIT_EVAL3D selects the projection: EWA splatting, or 3D evaluation (render mode 0 of FasterHTGS), which stores the
// rows MT1..3 of the local-to-view transform for the per-pixel evaluation and the projected cutoff ellipse for the tile culling
//
// the appearance tensors are bundled in an AppearanceInputs struct (see appearance_params.h) and
// appearance_degree is the appearance degree used for rendering (sh: active sh degree, neural:
// number of enabled direction degrees, nasgabor/sb: number of active lobes, sv: number of active sites)
// JIT_KERNEL_NAME expands to preprocess_forward_{precomputed|sh|sv|nasg|nasgabor|neural|sb}[_eval3d]_cu so the compiled
// variants are distinguishable in profiler traces and the rtc ptx cache

__global__ void JIT_KERNEL_NAME(
    const float3* __restrict__ means,
    const float3* __restrict__ scales,
    const float4* __restrict__ rotations,
    const float* __restrict__ opacities,
    const evil::AppearanceInputs appearance,
    const float4* __restrict__ w2c,
    const float3* __restrict__ cam_position,
    uint32_t* __restrict__ primitive_depth_keys,
    uint32_t* __restrict__ primitive_indices,
    uint32_t* __restrict__ primitive_n_touched_tiles,
    ushort4* __restrict__ primitive_screen_bounds,
    float2* __restrict__ primitive_mean2d,
    float4* __restrict__ primitive_conic_opacity,
    float3* __restrict__ primitive_color,
    float* __restrict__ primitive_depth,
    float4* __restrict__ primitive_MT1,
    float4* __restrict__ primitive_MT2,
    float4* __restrict__ primitive_MT3,
    uint2* __restrict__ counters,
    const uint32_t n_primitives,
    const uint32_t appearance_degree,
    const uint32_t grid_width,
    const uint32_t grid_height,
    const float width,
    const float height,
    const float focal_x,
    const float focal_y,
    const float center_x,
    const float center_y,
    const float near_plane,
    const float far_plane,
    const bool proper_antialiasing,
    const bool render_base)
{
    using namespace evil;
    constexpr uint32_t full_mask = 0xffffffff;
    const uint32_t thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

#if JIT_APPEARANCE_MODEL == 5
    // advance the forward context pointer to this warp's segment (see tcnn's generate_kernel)
    uint8_t* fwd_ctx = appearance.fwd_ctx;
    if (fwd_ctx != nullptr) fwd_ctx += ((threadIdx.x / 32) * 32 + blockIdx.x * blockDim.x) * JIT_CTX_BYTES;
#endif

    bool active = true;
    uint32_t primitive_idx = thread_idx;
    if (primitive_idx >= n_primitives) {
        active = false;
        primitive_idx = n_primitives - 1;
    }

    if (active) primitive_n_touched_tiles[primitive_idx] = 0;

    // load 3d mean
    const float3 mean3d = means[primitive_idx];

#if JIT_EVAL3D
    // load camera data
    const float3 camera_position = cam_position[0];
    const float4 M1 = w2c[0];
    const float4 M2 = w2c[1];
    const float4 M3 = w2c[2];
    const float z_range_rcp = 1.0f / (far_plane - near_plane);
    const float vp11 = focal_x;
    const float vp13 = center_x - 0.5f;
    const float vp22 = focal_y;
    const float vp23 = center_y - 0.5f;
    const float vp33 = (far_plane + near_plane) * z_range_rcp;
    const float vp34 = -2.0f * far_plane * near_plane * z_range_rcp;
    // the view-projection rows VP1 = (vp11, 0, vp13, 0), VP2 = (0, vp22, vp23, 0), VP3 = (0, 0, vp33, vp34), and
    // VP4 = (0, 0, 1, 0) are folded into VPM = VP @ M with the implicit M4 = (0, 0, 0, 1), so VPM4 = M3
    const float4 VPM1 = ::make_float4(vp11 * M1.x + vp13 * M3.x, vp11 * M1.y + vp13 * M3.y, vp11 * M1.z + vp13 * M3.z, vp11 * M1.w + vp13 * M3.w);
    const float4 VPM2 = ::make_float4(vp22 * M2.x + vp23 * M3.x, vp22 * M2.y + vp23 * M3.y, vp22 * M2.z + vp23 * M3.z, vp22 * M2.w + vp23 * M3.w);
    const float4 VPM3 = ::make_float4(vp33 * M3.x, vp33 * M3.y, vp33 * M3.z, vp33 * M3.w + vp34);

    // activations and early exits
    const float3 original_scale = expf(scales[primitive_idx]);
    const float4 raw_rotation = rotations[primitive_idx];
    float quaternion_norm_sq;
    const evil::mat3x3 R = convert_quaternion_to_rotation_matrix(raw_rotation, quaternion_norm_sq);
    if (quaternion_norm_sq < 1e-8f) active = false;
    float opacity = sigmoid(opacities[primitive_idx]);
    if (opacity < config::min_alpha_threshold) active = false;

    // compute view-space z aka depth
    const float depth = dot(make_float3(M3), mean3d) + M3.w;

    // anti-aliasing filter (opacity compensation with proper antialiasing only)
    const float max_focal = fmaxf(focal_x, focal_y);
    const float filter_scale_view = depth / max_focal; // can be negative but it's fine as only the squared value is used
    const float filter_variance_view = filter_scale_view * filter_scale_view * config::dilation_proper_antialiasing;
    const float3 original_variance = original_scale * original_scale;
    const float3 variance = original_variance + filter_variance_view;
    const float3 scale = ::make_float3(sqrtf(variance.x), sqrtf(variance.y), sqrtf(variance.z));
    if (proper_antialiasing) {
        const float3 view_dir_world = normalize(mean3d - camera_position);
        const float3 view_dir_local = ::make_float3(
            R.m11 * view_dir_world.x + R.m21 * view_dir_world.y + R.m31 * view_dir_world.z,
            R.m12 * view_dir_world.x + R.m22 * view_dir_world.y + R.m32 * view_dir_world.z,
            R.m13 * view_dir_world.x + R.m23 * view_dir_world.y + R.m33 * view_dir_world.z
        );
        const float3 r = view_dir_local * view_dir_local;
        const float det_mul_ray_var = dot(r, ::make_float3(original_variance.y * original_variance.z, original_variance.z * original_variance.x, original_variance.x * original_variance.y));
        const float det_mul_ray_var_dil = dot(r, ::make_float3(variance.y * variance.z, variance.z * variance.x, variance.x * variance.y));
        opacity *= sqrtf(__saturatef(det_mul_ray_var / det_mul_ray_var_dil));
        if (opacity < config::min_alpha_threshold) active = false;
    }

    // tight cutoff for the used opacity threshold (power_threshold as recomputed by the instance creation)
    const float power_threshold = logf(opacity * config::min_alpha_threshold_rcp);
    const float rho_cutoff = 2.0f * power_threshold;

    // cull if camera is inside Gaussian
    const float3 cam_position_shifted = camera_position - mean3d;
    const float3 cam_position_local = ::make_float3(
        R.m11 * cam_position_shifted.x + R.m21 * cam_position_shifted.y + R.m31 * cam_position_shifted.z,
        R.m12 * cam_position_shifted.x + R.m22 * cam_position_shifted.y + R.m32 * cam_position_shifted.z,
        R.m13 * cam_position_shifted.x + R.m23 * cam_position_shifted.y + R.m33 * cam_position_shifted.z
    ) / scale;
    if (dot(cam_position_local, cam_position_local) < rho_cutoff) active = false;

    // compute the transformation from local to screen space
    const float3 u = ::make_float3(R.m11, R.m21, R.m31) * scale.x;
    const float3 v = ::make_float3(R.m12, R.m22, R.m32) * scale.y;
    const float3 w = ::make_float3(R.m13, R.m23, R.m33) * scale.z;
    const float4 VPMT1 = ::make_float4(dot(make_float3(VPM1), u), dot(make_float3(VPM1), v), dot(make_float3(VPM1), w), dot(make_float3(VPM1), mean3d) + VPM1.w);
    const float4 VPMT2 = ::make_float4(dot(make_float3(VPM2), u), dot(make_float3(VPM2), v), dot(make_float3(VPM2), w), dot(make_float3(VPM2), mean3d) + VPM2.w);
    const float4 VPMT3 = ::make_float4(dot(make_float3(VPM3), u), dot(make_float3(VPM3), v), dot(make_float3(VPM3), w), dot(make_float3(VPM3), mean3d) + VPM3.w);
    const float4 MT3 = ::make_float4(dot(make_float3(M3), u), dot(make_float3(M3), v), dot(make_float3(M3), w), depth); // note: VPM4 = MT3 -> VPMT4 = MT3

    // compute point with minimal mahalanobis distance inside viewing frustum
    const float max_contribution = max_contrib_frustum(VPMT1, VPMT2, VPMT3, MT3, width, height);
    if (max_contribution > rho_cutoff) active = false;

    // early exit if whole warp is inactive
    if (__ballot_sync(full_mask, active) == 0) {
#if JIT_APPEARANCE_MODEL == 5
        if (fwd_ctx != nullptr) zero_warp_fwd_ctx(fwd_ctx);
#endif
        return;
    }

    // compute the projected cutoff ellipse from the dual conic for exact per-tile culling (conic and power threshold in the
    // convention of the EWA path); the pixel origin is shifted to the projected center to avoid fp32 cancellation
    const float4 MT1 = ::make_float4(dot(make_float3(M1), u), dot(make_float3(M1), v), dot(make_float3(M1), w), dot(make_float3(M1), mean3d) + M1.w);
    const float4 MT2 = ::make_float4(dot(make_float3(M2), u), dot(make_float3(M2), v), dot(make_float3(M2), w), dot(make_float3(M2), mean3d) + M2.w);
    const float2 pixel_offset = make_float2(VPMT1.w / MT3.w, VPMT2.w / MT3.w);
    const float4 VPMT1_shifted = VPMT1 - pixel_offset.x * MT3;
    const float4 VPMT2_shifted = VPMT2 - pixel_offset.y * MT3;
    const float4 t = ::make_float4(rho_cutoff, rho_cutoff, rho_cutoff, -1.0f);
    const float dual_d = dot(t, MT3 * MT3);
    const float4 f = (1.0f / dual_d) * t;
    const float2 conic_center = make_float2(dot(f, VPMT1_shifted * MT3), dot(f, VPMT2_shifted * MT3));
    const float2 extent_sq = make_float2(
        conic_center.x * conic_center.x - dot(f, VPMT1_shifted * VPMT1_shifted),
        conic_center.y * conic_center.y - dot(f, VPMT2_shifted * VPMT2_shifted)
    );
    const float sxy = conic_center.x * conic_center.y - dot(f, VPMT1_shifted * VPMT2_shifted);
    const float det_s = extent_sq.x * extent_sq.y - sxy * sxy;
    // invalid or near-degenerate ellipses get a zero conic that accepts all tiles
    const bool valid_conic = dual_d < 0.0f && extent_sq.x > 0.0f && extent_sq.y > 0.0f && det_s > 1e-4f * extent_sq.x * extent_sq.y;
    const float det_s_rcp_cutoff = rho_cutoff / det_s;
    const float3 conic = valid_conic
        ? ::make_float3(extent_sq.y * det_s_rcp_cutoff, -sxy * det_s_rcp_cutoff, extent_sq.x * det_s_rcp_cutoff)
        : ::make_float3(0.0f, 0.0f, 0.0f);

    // screen-space bounding box of the pixels whose centers can be covered; clamp to the tile grid extent, not the image size,
    // so fully off-screen primitives map to zero tiles instead of the last (partially visible) tile row/column
    const int padded_width = static_cast<int>(grid_width * config::tile_width);
    const int padded_height = static_cast<int>(grid_height * config::tile_height);
    float2 center;
    ushort4 screen_bounds;
    if (valid_conic) {
        // bounding box of the cutoff ellipse (pixel centers at integer coordinates)
        center = make_float2(pixel_offset.x + conic_center.x, pixel_offset.y + conic_center.y);
        const float2 extent = make_float2(sqrtf(extent_sq.x), sqrtf(extent_sq.y));
        screen_bounds = make_ushort4(
            min(padded_width, max(0, __float2int_rd(center.x - extent.x))), // x_min
            min(padded_width, max(0, __float2int_rd(center.x + extent.x + 1.0f))), // x_max
            min(padded_height, max(0, __float2int_rd(center.y - extent.y))), // y_min
            min(padded_height, max(0, __float2int_rd(center.y + extent.y + 1.0f))) // y_max
        );
    }
    else {
        // the angular bounding box is only accurate at tile granularity (the subtile culling of the blend kernels misses
        // fragments near the principal point otherwise), so it is extended to whole tiles
        float2 extent;
        compute_aabb_view(MT1, MT2, MT3, focal_x, focal_y, center_x, center_y, rho_cutoff, center, extent);
        screen_bounds = make_ushort4(
            min(grid_width, static_cast<uint32_t>(max(0, __float2int_rd((center.x - extent.x) / static_cast<float>(config::tile_width))))) * config::tile_width, // x_min
            min(grid_width, static_cast<uint32_t>(max(0, __float2int_ru((center.x + extent.x) / static_cast<float>(config::tile_width))))) * config::tile_width, // x_max
            min(grid_height, static_cast<uint32_t>(max(0, __float2int_rd((center.y - extent.y) / static_cast<float>(config::tile_height))))) * config::tile_height, // y_min
            min(grid_height, static_cast<uint32_t>(max(0, __float2int_ru((center.y + extent.y) / static_cast<float>(config::tile_height))))) * config::tile_height // y_max
        );
    }
    // the tile test subtracts 0.5 from mean2d (the pixel centers of the EWA path lie at +0.5)
    const float2 mean2d = make_float2(center.x + 0.5f, center.y + 0.5f);
#else
    // z culling
    const float4 w2c_r3 = w2c[2];
    const float depth = w2c_r3.x * mean3d.x + w2c_r3.y * mean3d.y + w2c_r3.z * mean3d.z + w2c_r3.w;
    if (depth < near_plane || depth > far_plane) active = false;

    // early exit if whole warp is inactive
    if (__ballot_sync(full_mask, active) == 0) {
#if JIT_APPEARANCE_MODEL == 5
        if (fwd_ctx != nullptr) zero_warp_fwd_ctx(fwd_ctx);
#endif
        return;
    }

    // load opacity
    const float raw_opacity = opacities[primitive_idx];
    float opacity = sigmoid(raw_opacity);
    if (config::original_opacity_interpretation && opacity < config::min_alpha_threshold) active = false;

    // compute 3d covariance from scale and rotation
    const float3 raw_scale = scales[primitive_idx];
    const float3 variance = expf(2.0f * raw_scale);
    const float4 raw_rotation = rotations[primitive_idx];
    float quaternion_norm_sq = 1.0f;
    // the matrix types must stay qualified: tcnn's rtc preamble defines an ambiguous tcnn::mat3x3
    const evil::mat3x3 R = convert_quaternion_to_rotation_matrix(raw_rotation, quaternion_norm_sq);
    if (quaternion_norm_sq < 1e-8f) active = false;
    const evil::mat3x3 RSS = {
        R.m11 * variance.x, R.m12 * variance.y, R.m13 * variance.z,
        R.m21 * variance.x, R.m22 * variance.y, R.m23 * variance.z,
        R.m31 * variance.x, R.m32 * variance.y, R.m33 * variance.z
    };
    const evil::mat3x3_triu cov3d {
        RSS.m11 * R.m11 + RSS.m12 * R.m12 + RSS.m13 * R.m13,
        RSS.m11 * R.m21 + RSS.m12 * R.m22 + RSS.m13 * R.m23,
        RSS.m11 * R.m31 + RSS.m12 * R.m32 + RSS.m13 * R.m33,
        RSS.m21 * R.m21 + RSS.m22 * R.m22 + RSS.m23 * R.m23,
        RSS.m21 * R.m31 + RSS.m22 * R.m32 + RSS.m23 * R.m33,
        RSS.m31 * R.m31 + RSS.m32 * R.m32 + RSS.m33 * R.m33,
    };

    // compute 2d mean in normalized image coordinates
    const float4 w2c_r1 = w2c[0];
    const float x = (w2c_r1.x * mean3d.x + w2c_r1.y * mean3d.y + w2c_r1.z * mean3d.z + w2c_r1.w) / depth;
    const float4 w2c_r2 = w2c[1];
    const float y = (w2c_r2.x * mean3d.x + w2c_r2.y * mean3d.y + w2c_r2.z * mean3d.z + w2c_r2.w) / depth;

    // ewa splatting
    const float clip_left = (-0.15f * width - center_x) / focal_x;
    const float clip_right = (1.15f * width - center_x) / focal_x;
    const float clip_top = (-0.15f * height - center_y) / focal_y;
    const float clip_bottom = (1.15f * height - center_y) / focal_y;
    const float x_clipped = clamp(x, clip_left, clip_right);
    const float y_clipped = clamp(y, clip_top, clip_bottom);
    const float j11 = focal_x / depth;
    const float j13 = -j11 * x_clipped;
    const float j22 = focal_y / depth;
    const float j23 = -j22 * y_clipped;
    const float3 jw_r1 = ::make_float3(
        j11 * w2c_r1.x + j13 * w2c_r3.x,
        j11 * w2c_r1.y + j13 * w2c_r3.y,
        j11 * w2c_r1.z + j13 * w2c_r3.z
    );
    const float3 jw_r2 = ::make_float3(
        j22 * w2c_r2.x + j23 * w2c_r3.x,
        j22 * w2c_r2.y + j23 * w2c_r3.y,
        j22 * w2c_r2.z + j23 * w2c_r3.z
    );
    const float3 jwc_r1 = ::make_float3(
        jw_r1.x * cov3d.m11 + jw_r1.y * cov3d.m12 + jw_r1.z * cov3d.m13,
        jw_r1.x * cov3d.m12 + jw_r1.y * cov3d.m22 + jw_r1.z * cov3d.m23,
        jw_r1.x * cov3d.m13 + jw_r1.y * cov3d.m23 + jw_r1.z * cov3d.m33
    );
    const float3 jwc_r2 = ::make_float3(
        jw_r2.x * cov3d.m11 + jw_r2.y * cov3d.m12 + jw_r2.z * cov3d.m13,
        jw_r2.x * cov3d.m12 + jw_r2.y * cov3d.m22 + jw_r2.z * cov3d.m23,
        jw_r2.x * cov3d.m13 + jw_r2.y * cov3d.m23 + jw_r2.z * cov3d.m33
    );
    float3 cov2d = ::make_float3(
        dot(jwc_r1, jw_r1),
        dot(jwc_r1, jw_r2),
        dot(jwc_r2, jw_r2)
    );
    const float determinant_raw = cov2d.x * cov2d.z - cov2d.y * cov2d.y;
    const float kernel_size = proper_antialiasing ? config::dilation_proper_antialiasing : config::dilation;
    cov2d.x += kernel_size;
    cov2d.z += kernel_size;
    const float determinant = cov2d.x * cov2d.z - cov2d.y * cov2d.y;
    if (determinant < config::min_cov2d_determinant) active = false;
    const float3 conic = ::make_float3(
        cov2d.z / determinant,
        -cov2d.y / determinant,
        cov2d.x / determinant
    );
    if (proper_antialiasing) {
        opacity *= sqrtf(fmaxf(determinant_raw / determinant, 0.0f));
        if (config::original_opacity_interpretation && opacity < config::min_alpha_threshold) active = false;
    }

    // 2d mean in screen space
    const float2 mean2d = make_float2(
        x * focal_x + center_x,
        y * focal_y + center_y
    );

    // compute bounds
    const float power_threshold = config::original_opacity_interpretation ? logf(opacity * config::min_alpha_threshold_rcp) : config::max_power_threshold;
    const float cutoff_factor = 2.0f * power_threshold;
    const float extent_x = fmaxf(sqrtf(cov2d.x * cutoff_factor) - 0.5f, 0.0f);
    const float extent_y = fmaxf(sqrtf(cov2d.z * cutoff_factor) - 0.5f, 0.0f);
    // clamp to the tile grid extent, not the image size, so fully off-screen primitives map to zero tiles instead of the last (partially visible) tile row/column
    const int padded_width = static_cast<int>(grid_width * config::tile_width);
    const int padded_height = static_cast<int>(grid_height * config::tile_height);
    const ushort4 screen_bounds = make_ushort4(
        min(padded_width, max(0, __float2int_rd(mean2d.x - extent_x))), // x_min
        min(padded_width, max(0, __float2int_ru(mean2d.x + extent_x))), // x_max
        min(padded_height, max(0, __float2int_rd(mean2d.y - extent_y))), // y_min
        min(padded_height, max(0, __float2int_ru(mean2d.y + extent_y))) // y_max
    );
#endif
    const uint4 tile_bounds = convert_screen_bounds_to_tile_bounds(screen_bounds);
    const uint32_t n_touched_tiles_max = (tile_bounds.y - tile_bounds.x) * (tile_bounds.w - tile_bounds.z);
    if (n_touched_tiles_max == 0) active = false;

    // early exit if whole warp is inactive
    if (__ballot_sync(full_mask, active) == 0) {
#if JIT_APPEARANCE_MODEL == 5
        if (fwd_ctx != nullptr) zero_warp_fwd_ctx(fwd_ctx);
#endif
        return;
    }

    // compute exact number of tiles the primitive overlaps
    const uint32_t n_touched_tiles = compute_exact_n_touched_tiles(
        mean2d, conic, tile_bounds,
        power_threshold, n_touched_tiles_max, active
    );

#if JIT_APPEARANCE_MODEL == 5
    // residual mlp evaluation where all lanes of surviving warps must participate (warp-cooperative mma)
    tvec<__half, 3> mlp_output;
    const float3 residual = neural_residual(
        appearance,
        mean3d, cam_position[0],
        fwd_ctx,
        mlp_output,
        primitive_idx,
        appearance_degree
    );
#endif

    // cooperative threads no longer needed
    if (n_touched_tiles == 0 || !active) return;

    // store results
    primitive_n_touched_tiles[primitive_idx] = n_touched_tiles;
    primitive_screen_bounds[primitive_idx] = screen_bounds;
    primitive_mean2d[primitive_idx] = mean2d;
    primitive_conic_opacity[primitive_idx] = make_float4(conic, opacity);
    primitive_depth[primitive_idx] = depth;
#if JIT_EVAL3D
    primitive_MT1[primitive_idx] = MT1;
    primitive_MT2[primitive_idx] = MT2;
    primitive_MT3[primitive_idx] = MT3;
#endif

#if JIT_APPEARANCE_MODEL == 0
    primitive_color[primitive_idx] = appearance.precomputed_colors[primitive_idx];
#else
#if JIT_APPEARANCE_MODEL == 1
    const float3 residual = sh_residual(
        reinterpret_cast<const float3*>(appearance.residual_params),
        mean3d, cam_position[0],
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 2
    const float3 residual = sv_residual(
        appearance.residual_params,
        mean3d, cam_position[0],
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 3
    const float3 residual = nasg_residual(
        appearance.residual_params,
        mean3d, cam_position[0],
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 4
    const float3 residual = nasgabor_residual(
        appearance.residual_params,
        mean3d, cam_position[0],
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 5
#if JIT_RESIDUAL_ACTIVATION != 0
    // store raw mlp outputs for the backward pass
    if (appearance.mlp_outputs != nullptr && appearance_degree > 0) {
        appearance.mlp_outputs[primitive_idx] = mlp_output[0];
        appearance.mlp_outputs[n_primitives + primitive_idx] = mlp_output[1];
        appearance.mlp_outputs[2 * n_primitives + primitive_idx] = mlp_output[2];
    }
#endif
#elif JIT_APPEARANCE_MODEL == 6
    const float3 residual = sb_residual(
        appearance.residual_params,
        mean3d, cam_position[0],
        primitive_idx, appearance_degree
    );
#endif
    const float3 base = base_activation(appearance.base_colors[primitive_idx]);
    float3 color = color_activation(base + residual);
    if (!render_base) {
        const float3 base_color = color_activation(base);
        color = ::make_float3(
            fabsf(color.x - base_color.x),
            fabsf(color.y - base_color.y),
            fabsf(color.z - base_color.z)
        );
    }
    primitive_color[primitive_idx] = color;
#endif

    const uint32_t offset = atomicAdd(&counters[0].x, 1);
#if JIT_EVAL3D
    // the center of a visible Gaussian can lie behind the camera: flipping the bits of negative depths keeps the keys ordered
    const uint32_t depth_key = __float_as_uint(depth) ^ (depth < 0.0f ? 0xffffffffu : 0x80000000u);
#else
    const uint32_t depth_key = __float_as_uint(depth);
#endif
    primitive_depth_keys[offset] = depth_key;
    primitive_indices[offset] = primitive_idx;
    atomicAdd(&counters[0].y, n_touched_tiles);
}
