#pragma once

#include "rasterization_config.h"
#include "helper_math.h"

// per-fragment 3D evaluation of the Gaussians (render mode 0 of FasterHTGS): instead of the EWA-projected 2d Gaussian,
// each pixel evaluates the Gaussian at the point of its ray with the smallest Mahalanobis distance; MT1, MT2, and MT3 are the
// first three rows of the transformation from the local unit-ball space of the Gaussian to view space (see preprocess_forward.cu)
// this file and the JIT_EVAL3D parts of the preprocess kernels are based on https://github.com/nerficg-project/4EVER/tree/FasterHTGS
namespace evil::rasterization::kernels {

    static_assert(config::original_opacity_interpretation, "3D evaluation truncates the Gaussians at an opacity-dependent cutoff");

    // the squared distance rho = num / den of a pixel ray to a Gaussian is a ratio of two quadratic polynomials in the
    // pixel position. Per tile, both are expanded around the tile center (which keeps the fp32 cancellation harmless) as
    // p(dx, dy) = p0 + p1 * dx + p2 * dy + p3 * dx^2 + p4 * dx * dy + p5 * dy^2 for the pixel offset (dx, dy) in pixels.
    // Instead of num, the polynomial exponent = k * (rho_cutoff * den - num) with k = 0.5 * log2(e) is stored, where
    // rho_cutoff = 2 * log(opacity / min_alpha_threshold) is the squared distance at which alpha = min_alpha_threshold:
    // a fragment passes the cutoff iff exponent > 0 and its alpha is min_alpha_threshold * 2^(exponent / den)
    // layout: q0 = (exponent0..3), q1 = (exponent4, exponent5, den0, den1), q2 = (den2..5)
    __device__ inline void setup_fragment_quadratics(
        const float4 MT1,
        const float4 MT2,
        const float4 MT3,
        const float opacity,
        const float u_center,
        const float v_center,
        const float focal_x_rcp,
        const float focal_y_rcp,
        float4& q0,
        float4& q1,
        float4& q2)
    {
        const float4 plane_x_local = MT1 - u_center * MT3;
        const float4 plane_y_local = MT2 - v_center * MT3;
        const float3 a = make_float3(plane_x_local);
        const float3 b = make_float3(plane_y_local);
        const float3 c = make_float3(MT3);
        // m = m0 + dx * m1 + dy * m2 and d = d0 + dx * d1 + dy * d2 are affine in the pixel offset
        const float3 m0 = plane_x_local.w * b - plane_y_local.w * a;
        const float3 m1 = focal_x_rcp * (plane_y_local.w * c - MT3.w * b);
        const float3 m2 = focal_y_rcp * (MT3.w * a - plane_x_local.w * c);
        const float3 d0 = cross(a, b);
        const float3 d1 = focal_x_rcp * cross(b, c);
        const float3 d2 = focal_y_rcp * cross(c, a);
        constexpr float k = 0.72134752044f; // 0.5 * log2(e)
        const float k_rho_cutoff = 2.0f * k * logf(opacity * config::min_alpha_threshold_rcp);
        q0 = make_float4(
            k_rho_cutoff * dot(d0, d0) - k * dot(m0, m0),
            2.0f * (k_rho_cutoff * dot(d0, d1) - k * dot(m0, m1)),
            2.0f * (k_rho_cutoff * dot(d0, d2) - k * dot(m0, m2)),
            k_rho_cutoff * dot(d1, d1) - k * dot(m1, m1)
        );
        q1 = make_float4(
            2.0f * (k_rho_cutoff * dot(d1, d2) - k * dot(m1, m2)),
            k_rho_cutoff * dot(d2, d2) - k * dot(m2, m2),
            dot(d0, d0),
            2.0f * dot(d0, d1)
        );
        q2 = make_float4(2.0f * dot(d0, d2), dot(d1, d1), 2.0f * dot(d1, d2), dot(d2, d2));
    }

    __device__ inline float fragment_exponent(const float4 q0, const float4 q1, const float dx, const float dy) {
        return fmaf(dx, fmaf(dx, q0.w, fmaf(dy, q1.x, q0.y)), fmaf(dy, fmaf(dy, q1.y, q0.z), q0.x));
    }

    __device__ inline float fragment_denominator(const float4 q1, const float4 q2, const float dx, const float dy) {
        return fmaf(dx, fmaf(dx, q2.y, fmaf(dy, q2.z, q1.w)), fmaf(dy, fmaf(dy, q2.w, q2.x), q1.z));
    }

    // chain rule from the fragment quadratics to MT. dL_dexponent and dL_ddenominator hold the sums of
    // alpha * dL_dalpha / den and alpha * dL_dalpha * exponent / den^2 times the monomials (1, dx, dy, dx^2, dx * dy, dy^2)
    // over the fragments of the Gaussian, i.e. the gradients of the two quadratics up to factors of ln(2) and -ln(2)
    __device__ inline void fragment_quadratics_backward(
        const float4 MT1,
        const float4 MT2,
        const float4 MT3,
        const float opacity,
        const float u_center,
        const float v_center,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float (&dL_dexponent)[6],
        const float (&dL_ddenominator)[6],
        float4& dL_dMT1,
        float4& dL_dMT2,
        float4& dL_dMT3)
    {
        const float4 plane_x_local = MT1 - u_center * MT3;
        const float4 plane_y_local = MT2 - v_center * MT3;
        const float3 a = make_float3(plane_x_local);
        const float3 b = make_float3(plane_y_local);
        const float3 c = make_float3(MT3);
        const float3 m0 = plane_x_local.w * b - plane_y_local.w * a;
        const float3 m1 = plane_y_local.w * c - MT3.w * b;
        const float3 m2 = MT3.w * a - plane_x_local.w * c;
        const float3 d0 = cross(a, b);
        const float3 d1 = cross(b, c);
        const float3 d2 = cross(c, a);
        // halved gradients w.r.t. the Gram matrices of (m0, m1, m2) and (d0, d1, d2)
        const float scale[6] = {1.0f, focal_x_rcp, focal_y_rcp, focal_x_rcp * focal_x_rcp, focal_x_rcp * focal_y_rcp, focal_y_rcp * focal_y_rcp};
        const float rho_cutoff = 2.0f * logf(opacity * config::min_alpha_threshold_rcp);
        constexpr float two_ln2 = 1.38629436112f;
        float dL_dnum[6], dL_dden[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            dL_dnum[i] = -scale[i] * dL_dexponent[i];
            dL_dden[i] = scale[i] * (rho_cutoff * dL_dexponent[i] - two_ln2 * dL_ddenominator[i]);
        }
        const float3 dL_dm0 = dL_dnum[0] * m0 + dL_dnum[1] * m1 + dL_dnum[2] * m2;
        const float3 dL_dm1 = dL_dnum[1] * m0 + dL_dnum[3] * m1 + dL_dnum[4] * m2;
        const float3 dL_dm2 = dL_dnum[2] * m0 + dL_dnum[4] * m1 + dL_dnum[5] * m2;
        const float3 dL_dd0 = dL_dden[0] * d0 + dL_dden[1] * d1 + dL_dden[2] * d2;
        const float3 dL_dd1 = dL_dden[1] * d0 + dL_dden[3] * d1 + dL_dden[4] * d2;
        const float3 dL_dd2 = dL_dden[2] * d0 + dL_dden[4] * d1 + dL_dden[5] * d2;
        const float4 dL_dplane_x_local = make_float4(
            MT3.w * dL_dm2 - plane_y_local.w * dL_dm0 + cross(b, dL_dd0) + cross(dL_dd2, c),
            dot(b, dL_dm0) - dot(c, dL_dm2)
        );
        const float4 dL_dplane_y_local = make_float4(
            plane_x_local.w * dL_dm0 - MT3.w * dL_dm1 + cross(dL_dd0, a) + cross(c, dL_dd1),
            dot(c, dL_dm1) - dot(a, dL_dm0)
        );
        dL_dMT1 = dL_dplane_x_local;
        dL_dMT2 = dL_dplane_y_local;
        dL_dMT3 = make_float4(
            plane_y_local.w * dL_dm1 - plane_x_local.w * dL_dm2 + cross(dL_dd1, b) + cross(a, dL_dd2),
            dot(a, dL_dm2) - dot(b, dL_dm1)
        ) - u_center * dL_dplane_x_local - v_center * dL_dplane_y_local;
    }

    // the gradients of a fragment w.r.t. the last column of MT (the view-space position) are -alpha * dL_dalpha / den times
    // (px, -py, v * py - u * px) with px = dot(plane_y_local_normal, m) and py = dot(plane_x_local_normal, m), which are
    // polynomials in the pixel offset: px over (1, dx, dy, dx * dy, dy^2) and py over (1, dx, dy, dx^2, dx * dy)
    __device__ inline void setup_fragment_position_gradients(
        const float4 MT1,
        const float4 MT2,
        const float4 MT3,
        const float u_center,
        const float v_center,
        const float focal_x_rcp,
        const float focal_y_rcp,
        float (&px)[5],
        float (&py)[5])
    {
        const float4 plane_x_local = MT1 - u_center * MT3;
        const float4 plane_y_local = MT2 - v_center * MT3;
        const float3 a = make_float3(plane_x_local);
        const float3 b = make_float3(plane_y_local);
        const float3 c = make_float3(MT3);
        const float3 m0 = plane_x_local.w * b - plane_y_local.w * a;
        const float3 m1 = focal_x_rcp * (plane_y_local.w * c - MT3.w * b);
        const float3 m2 = focal_y_rcp * (MT3.w * a - plane_x_local.w * c);
        const float3 c_x = focal_x_rcp * c;
        const float3 c_y = focal_y_rcp * c;
        px[0] = dot(b, m0);
        px[1] = dot(b, m1);
        px[2] = dot(b, m2) - dot(c_y, m0);
        px[3] = -dot(c_y, m1);
        px[4] = -dot(c_y, m2);
        py[0] = dot(a, m0);
        py[1] = dot(a, m1) - dot(c_x, m0);
        py[2] = dot(a, m2);
        py[3] = -dot(c_x, m1);
        py[4] = -dot(c_x, m2);
    }

    // whether fragments of the Gaussian can lie outside of the depth range: a fragment that passes the cutoff is evaluated
    // at most max_cutoff away from the Gaussian center in local space (the 1% margin covers rounding in the cutoff test)
    __device__ inline bool fragment_needs_depth_test(const float4 MT3, const float near_plane, const float far_plane) {
        const float depth_extent = 1.01f * config::max_cutoff * length(make_float3(MT3));
        return MT3.w - depth_extent < near_plane || MT3.w + depth_extent > far_plane;
    }

    // view-space depth of the point on the pixel ray that is closest to the Gaussian
    __device__ inline float fragment_depth(const float4 MT1, const float4 MT2, const float4 MT3, const float u, const float v) {
        const float4 plane_x_local = MT1 - u * MT3;
        const float4 plane_y_local = MT2 - v * MT3;
        const float3 plane_x_local_normal = make_float3(plane_x_local);
        const float3 plane_y_local_normal = make_float3(plane_y_local);
        const float3 m = plane_x_local.w * plane_y_local_normal - plane_x_local_normal * plane_y_local.w;
        const float3 d = cross(plane_x_local_normal, plane_y_local_normal);
        return dot(make_float3(MT3), cross(d, m)) / dot(d, d) + MT3.w;
    }

    // alpha of a fragment at the pixel offset (dx, dy) from the tile center and ray (u, v), below min_alpha_threshold if it is
    // truncated or outside of the depth range; a negative opacity marks Gaussians whose fragments need the depth test, for
    // which the primitive index is read from the instance and the transform from global memory
    __device__ inline float fragment_alpha(
        const float4 q0,
        const float4 q1,
        const float4 q2,
        const float opacity,
        const float dx,
        const float dy,
        const float u,
        const float v,
        const float4* __restrict__ primitive_MT1,
        const float4* __restrict__ primitive_MT2,
        const float4* __restrict__ primitive_MT3,
        const uint* __restrict__ instance_primitive_index,
        const float near_plane,
        const float far_plane)
    {
        const float exponent = fragment_exponent(q0, q1, dx, dy);
        if (!(exponent > 0.0f)) return 0.0f;
        if (opacity < 0.0f) {
            const uint primitive_idx = *instance_primitive_index;
            const float depth = fragment_depth(primitive_MT1[primitive_idx], primitive_MT2[primitive_idx], primitive_MT3[primitive_idx], u, v);
            if (depth < near_plane || depth > far_plane) return 0.0f;
        }
        const float denominator_rcp = 1.0f / fragment_denominator(q1, q2, dx, dy);
        return fminf(config::min_alpha_threshold * exp2f(exponent * denominator_rcp), fabsf(opacity));
    }

}
