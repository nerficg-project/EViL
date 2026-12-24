#pragma once

#include "helper_math.h"
#include "ct_rendering_config.h"
#include "ct_buffer_utils.h"

namespace evil::ct_rendering::kernels {

    // weights a primitive's contribution to a pixel by how close it is to the surface rendered by the main model:
    // w = alpha * g + (1 - alpha) with g = sqrt(V / (sigma_z^2 + V)) exp(-0.5 (z* - E)^2 / (sigma_z^2 + V)) and V = Var + (band * E)^2 (the share
    // of the primitive's Gaussian along the ray inside the surface band, so a primitive much larger than the band is down-weighted everywhere),
    // where z* is the view-space depth of the primitive's point closest to the ray, sigma_z its standard deviation along the ray in view-space
    // depth, and E, Var, alpha the expected depth, depth variance, and accumulated alpha of the main model at the pixel; uncertain (e.g.,
    // semi-transparent) surfaces relax the weighting
    __device__ inline float surface_weight(
        const float z_closest,
        const float sigma_z,
        const float3 surface, // expected depth, depth variance, accumulated alpha
        const float depth_band)
    {
        const float alpha = fminf(surface.z, 1.0f);
        if (alpha <= 0.0f) return 1.0f;
        const float band = depth_band * surface.x;
        const float surface_variance = surface.y + band * band;
        const float variance = sigma_z * sigma_z + surface_variance;
        const float delta = z_closest - surface.x;
        const float g = sqrtf(surface_variance / variance) * expf(-0.5f * delta * delta / variance);
        return alpha * g + (1.0f - alpha);
    }

    __device__ inline mat3x3 convert_quaternion_to_rotation_matrix(
        const float4& quaternion,
        float& norm_sq)
    {
        auto [r, x, y, z] = quaternion;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float rx = r * x, ry = r * y, rz = r * z;
        norm_sq = r * r + xx + yy + zz;
        const float norm_sq_rcp = 1.0f / norm_sq;
        return {
            1.0f - 2.0f * (yy + zz) * norm_sq_rcp, 2.0f * (xy - rz) * norm_sq_rcp, 2.0f * (xz + ry) * norm_sq_rcp,
            2.0f * (xy + rz) * norm_sq_rcp, 1.0f - 2.0f * (xx + zz) * norm_sq_rcp, 2.0f * (yz - rx) * norm_sq_rcp,
            2.0f * (xz - ry) * norm_sq_rcp, 2.0f * (yz + rx) * norm_sq_rcp, 1.0f - 2.0f * (xx + yy) * norm_sq_rcp
        };
    }

    __device__ inline float4 convert_quaternion_to_rotation_matrix_backward(
        const float4& quaternion,
        const mat3x3& dL_dR)
    {
        auto [r, x, y, z] = quaternion;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float rx = r * x, ry = r * y, rz = r * z;
        const float norm_sq = r * r + xx + yy + zz;
        const float norm_sq_rcp = 1.0f / norm_sq;
        const float dL_dxx = dL_dR.m22 + dL_dR.m33;
        const float dL_dyy = dL_dR.m11 + dL_dR.m33;
        const float dL_dzz = dL_dR.m11 + dL_dR.m22;
        const float dL_drz = dL_dR.m21 - dL_dR.m12;
        const float dL_dxy = dL_dR.m21 + dL_dR.m12;
        const float dL_dry = dL_dR.m13 - dL_dR.m31;
        const float dL_dxz = dL_dR.m13 + dL_dR.m31;
        const float dL_drx = dL_dR.m32 - dL_dR.m23;
        const float dL_dyz = dL_dR.m32 + dL_dR.m23;
        const float two_over_norm_sq = 2.0f * norm_sq_rcp;
        const float dL_dnorm_helper = two_over_norm_sq * (xy * dL_dxy + xz * dL_dxz + yz * dL_dyz + rx * dL_drx + ry * dL_dry + rz * dL_drz - xx * dL_dxx - yy * dL_dyy - zz * dL_dzz);
        return two_over_norm_sq * make_float4(
            x * dL_drx + y * dL_dry + z * dL_drz - r * dL_dnorm_helper,
            r * dL_drx - 2.0f * x * dL_dxx + y * dL_dxy + z * dL_dxz - x * dL_dnorm_helper,
            r * dL_dry + x * dL_dxy - 2.0f * y * dL_dyy + z * dL_dyz - y * dL_dnorm_helper,
            r * dL_drz + x * dL_dxz + y * dL_dyz - 2.0f * z * dL_dzz - z * dL_dnorm_helper
        );
    }

    // hoisting: the moment m and direction d of a pixel's ray in the local frame (see integrate_primitive) are linear in the offset
    // (du, dv) of the ray from a nearby expansion ray, so everything the blend evaluates per pixel is hoisted into quadratics once
    // per primitive and tile
    // view-space ray (u, v, 1) through the center of a tile
    __device__ inline float2 tile_center_ray(
        const uint2 tile_coords,
        const float focal_x_rcp,
        const float focal_y_rcp,
        const float offset_x,
        const float offset_y)
    {
        return make_float2(
            (__uint2float_rn(tile_coords.x * config::tile_width) + 0.5f * (config::tile_width - 1)) * focal_x_rcp + offset_x,
            (__uint2float_rn(tile_coords.y * config::tile_height) + 0.5f * (config::tile_height - 1)) * focal_y_rcp + offset_y
        );
    }

    // offset (du, dv) of the ray through a tile's pixel from the tile center ray, computed from the pixel's position in the tile
    // (small and exact, unlike the difference of the absolute rays)
    __device__ inline float2 tile_ray_offset(
        const uint local_idx,
        const float focal_x_rcp,
        const float focal_y_rcp)
    {
        return make_float2(
            (__uint2float_rn(local_idx % config::tile_width) - 0.5f * (config::tile_width - 1)) * focal_x_rcp,
            (__uint2float_rn(local_idx / config::tile_width) - 0.5f * (config::tile_height - 1)) * focal_y_rcp
        );
    }

    // offset of a primitive's expansion point from the tile center ray: its projected center clamped to the tile, which keeps the terms
    // of the quadratics as small as their values at the covered pixels (the tile center cancels catastrophically for small primitives)
    __device__ inline float2 expansion_offset(
        const float4 MT1,
        const float4 MT2,
        const float4 MT3,
        const float2 tile_center,
        const float focal_x_rcp,
        const float focal_y_rcp)
    {
        if (MT3.w <= 0.0f) return make_float2(0.0f);
        const float2 half_extent = make_float2(0.5f * (config::tile_width - 1) * focal_x_rcp, 0.5f * (config::tile_height - 1) * focal_y_rcp);
        const float MT3_w_rcp = 1.0f / MT3.w;
        return clamp(make_float2(MT1.w * MT3_w_rcp, MT2.w * MT3_w_rcp) - tile_center, -1.0f * half_extent, half_extent);
    }

    // quadratic polynomial in the ray offsets (du, dv) from a primitive's expansion point
    struct Quadratic {
        float4 a; // coefficients of 1, du, dv, du^2
        float2 b; // coefficients of du dv, dv^2
    };

    __device__ inline float evaluate(
        const Quadratic& q,
        const float du,
        const float dv)
    {
        return q.a.x + du * (q.a.y + du * q.a.w + dv * q.b.x) + dv * (q.a.z + dv * q.b.y);
    }

    // m and d at the expansion ray and their derivatives with respect to the ray offsets
    struct RayExpansion {
        float3 m, dm_du, dm_dv;
        float3 d, dd_du, dd_dv;
    };

    // expands m and d around the ray with the planes MT1 - u * MT3 and MT2 - v * MT3
    __device__ inline RayExpansion expand_ray(
        const float4 plane_x,
        const float4 plane_y,
        const float4 MT3)
    {
        const float3 plane_x_normal = make_float3(plane_x);
        const float3 plane_y_normal = make_float3(plane_y);
        const float3 MT3_xyz = make_float3(MT3);
        return {
            plane_x.w * plane_y_normal - plane_x_normal * plane_y.w,
            plane_y.w * MT3_xyz - MT3.w * plane_y_normal,
            MT3.w * plane_x_normal - plane_x.w * MT3_xyz,
            cross(plane_x_normal, plane_y_normal),
            cross(plane_y_normal, MT3_xyz),
            cross(MT3_xyz, plane_x_normal)
        };
    }

    // |v + du v_du + dv v_dv|^2
    __device__ inline Quadratic squared_norm(
        const float3 v,
        const float3 v_du,
        const float3 v_dv)
    {
        return {
            make_float4(dot(v, v), 2.0f * dot(v, v_du), 2.0f * dot(v, v_dv), dot(v_du, v_du)),
            make_float2(2.0f * dot(v_du, v_dv), dot(v_dv, v_dv))
        };
    }

    __device__ inline void squared_norm_backward(
        const Quadratic& dL_dq,
        const float3 v,
        const float3 v_du,
        const float3 v_dv,
        float3& dL_dv,
        float3& dL_dv_du,
        float3& dL_dv_dv)
    {
        dL_dv += 2.0f * (dL_dq.a.x * v + dL_dq.a.y * v_du + dL_dq.a.z * v_dv);
        dL_dv_du += 2.0f * (dL_dq.a.y * v + dL_dq.a.w * v_du + dL_dq.b.x * v_dv);
        dL_dv_dv += 2.0f * (dL_dq.a.z * v + dL_dq.b.x * v_du + dL_dq.b.y * v_dv);
    }

    // dot(c, cross(d, m)) for the expanded d and m
    __device__ inline Quadratic triple_product(
        const float3 c,
        const RayExpansion& e)
    {
        return {
            make_float4(
                dot(c, cross(e.d, e.m)),
                dot(c, cross(e.d, e.dm_du) + cross(e.dd_du, e.m)),
                dot(c, cross(e.d, e.dm_dv) + cross(e.dd_dv, e.m)),
                dot(c, cross(e.dd_du, e.dm_du))
            ),
            make_float2(
                dot(c, cross(e.dd_du, e.dm_dv) + cross(e.dd_dv, e.dm_du)),
                dot(c, cross(e.dd_dv, e.dm_dv))
            )
        };
    }

    __device__ inline void triple_product_backward(
        const Quadratic& dL_dq,
        const float3 c,
        const RayExpansion& e,
        float3& dL_dc,
        RayExpansion& dL_de)
    {
        // dot(c, cross(x, y)) has the gradients cross(x, y), cross(y, c), and cross(c, x) with respect to c, x, and y
        auto term = [&](const float dL_dterm, const float3 x, const float3 y, float3& dL_dx, float3& dL_dy) {
            dL_dc += dL_dterm * cross(x, y);
            dL_dx += dL_dterm * cross(y, c);
            dL_dy += dL_dterm * cross(c, x);
        };
        term(dL_dq.a.x, e.d, e.m, dL_de.d, dL_de.m);
        term(dL_dq.a.y, e.d, e.dm_du, dL_de.d, dL_de.dm_du);
        term(dL_dq.a.y, e.dd_du, e.m, dL_de.dd_du, dL_de.m);
        term(dL_dq.a.z, e.d, e.dm_dv, dL_de.d, dL_de.dm_dv);
        term(dL_dq.a.z, e.dd_dv, e.m, dL_de.dd_dv, dL_de.m);
        term(dL_dq.a.w, e.dd_du, e.dm_du, dL_de.dd_du, dL_de.dm_du);
        term(dL_dq.b.x, e.dd_du, e.dm_dv, dL_de.dd_du, dL_de.dm_dv);
        term(dL_dq.b.x, e.dd_dv, e.dm_du, dL_de.dd_dv, dL_de.dm_du);
        term(dL_dq.b.y, e.dd_dv, e.dm_dv, dL_de.dd_dv, dL_de.dm_dv);
    }

    // gradients of the planes and MT3 from those of the expansion (MT3 also enters the planes, see the caller)
    __device__ inline void expand_ray_backward(
        const RayExpansion& dL_de,
        const float4 plane_x,
        const float4 plane_y,
        const float4 MT3,
        float4& dL_dplane_x,
        float4& dL_dplane_y,
        float4& dL_dMT3)
    {
        const float3 plane_x_normal = make_float3(plane_x);
        const float3 plane_y_normal = make_float3(plane_y);
        const float3 MT3_xyz = make_float3(MT3);
        dL_dplane_x += make_float4(
            -plane_y.w * dL_de.m + MT3.w * dL_de.dm_dv + cross(plane_y_normal, dL_de.d) + cross(dL_de.dd_dv, MT3_xyz),
            dot(dL_de.m, plane_y_normal) - dot(dL_de.dm_dv, MT3_xyz)
        );
        dL_dplane_y += make_float4(
            plane_x.w * dL_de.m - MT3.w * dL_de.dm_du + cross(dL_de.d, plane_x_normal) + cross(MT3_xyz, dL_de.dd_du),
            -dot(dL_de.m, plane_x_normal) + dot(dL_de.dm_du, MT3_xyz)
        );
        dL_dMT3 += make_float4(
            plane_y.w * dL_de.dm_du - plane_x.w * dL_de.dm_dv + cross(dL_de.dd_du, plane_y_normal) + cross(plane_x_normal, dL_de.dd_dv),
            -dot(dL_de.dm_du, plane_y_normal) + dot(dL_de.dm_dv, plane_x_normal)
        );
    }

    // whether the near or far plane may clip ray segments through the primitive, i.e., its cutoff ellipsoid's depth range reaches them
    template <DensityFalloff density_falloff>
    __device__ inline bool may_be_clipped(
        const float4 MT3,
        const float near_plane,
        const float far_plane)
    {
        const float depth_extent = sqrtf(ModeTraits<density_falloff>::max_cutoff_sq * dot(make_float3(MT3), make_float3(MT3)));
        return MT3.w - depth_extent < near_plane || MT3.w + depth_extent > far_plane;
    }

    // erf, approximated after Abramowitz and Stegun 7.1.26 (absolute error below 1.5e-7, about half the instructions) if enabled in the config
    __device__ inline float erf_approx(const float x) {
        if constexpr (!config::use_approximate_erf) return erff(x);
        const float a = fabsf(x);
        const float t = 1.0f / (1.0f + 0.3275911f * a);
        const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        return copysignf(1.0f - poly * expf(-a * a), x);
    }

    // integral of a unit-peak density falloff along a local-space line at squared distance rho_sq from the center;
    // optionally also returns its derivative with respect to rho_sq
    template <DensityFalloff density_falloff>
    __device__ inline float falloff_line_integral(
        const float rho_sq,
        float* dintegral_drho_sq = nullptr)
    {
        if constexpr (density_falloff == DensityFalloff::Constant) {
            const float half_length = sqrtf(fmaxf(ModeTraits<density_falloff>::max_cutoff_sq - rho_sq, 0.0f));
            if (dintegral_drho_sq) *dintegral_drho_sq = half_length > 0.0f ? -1.0f / half_length : 0.0f; // singular at exact tangency, where it is dropped
            return 2.0f * half_length;
        }
        else if constexpr (density_falloff == DensityFalloff::Gaussian) {
            // the line leaves the cutoff ellipsoid at +-half_length, where the falloff is exp(-max_cutoff_sq / 2) = 1/255
            constexpr float falloff_at_cutoff = 1.0f / 255.0f;
            const float half_length = sqrtf(fmaxf(ModeTraits<density_falloff>::max_cutoff_sq - rho_sq, 0.0f));
            float integral;
            if constexpr (config::use_approximate_erf) {
                // erf_approx(half_length / sqrt(2)) with its exp(-half_length^2 / 2) folded into the Gaussian, which gives falloff_at_cutoff
                // written in t = 1 / (half_length + 1 / p) with p = 0.3275911 * sqrt_half and a monic polynomial to save instructions:
                // coefficient a_k is scaled by p^(5 - k) / a_5 and falloff_at_cutoff by a_5 / p^5
                const float t = 1.0f / (half_length + 4.3170085f);
                const float poly = t * (6.9125286e-4f + t * (-3.3315572e-3f + t * (7.1857714e-2f + t * (-0.31713695f + t))));
                integral = sqrt_two_pi * (exp2f(-0.72134752f * rho_sq) - 6.2410210f * poly);
            }
            else {
                integral = sqrt_two_pi * expf(-0.5f * rho_sq) * erff(half_length * sqrt_half);
            }
            // the end point term is singular at exact tangency, where it is dropped
            if (dintegral_drho_sq) *dintegral_drho_sq = -0.5f * integral - (half_length > 0.0f ? falloff_at_cutoff / half_length : 0.0f);
            return integral;
        }
        else if constexpr (density_falloff == DensityFalloff::Epanechnikov) {
            // integral of 1 - (rho_sq + s^2) / max_cutoff_sq over the chord s in [-half_length, half_length]
            constexpr float max_cutoff_sq_rcp = 1.0f / ModeTraits<density_falloff>::max_cutoff_sq;
            const float half_length = sqrtf(fmaxf(ModeTraits<density_falloff>::max_cutoff_sq - rho_sq, 0.0f));
            if (dintegral_drho_sq) *dintegral_drho_sq = -2.0f * max_cutoff_sq_rcp * half_length;
            return (4.0f / 3.0f) * max_cutoff_sq_rcp * half_length * half_length * half_length;
        }
    }

    // falloff_line_integral restricted to the local-space arc lengths [s_min, s_max] measured from the line's point closest to the
    // center; optionally also returns its derivatives with respect to rho_sq, s_min, and s_max
    template <DensityFalloff density_falloff>
    __device__ inline float falloff_segment_integral(
        const float rho_sq,
        const float s_min,
        const float s_max,
        float3* dintegral_drho_sq_s_min_s_max = nullptr)
    {
        // the segment ends where it leaves the cutoff ellipsoid
        const float half_length = sqrtf(fmaxf(ModeTraits<density_falloff>::max_cutoff_sq - rho_sq, 0.0f));
        const bool clipped_min = s_min > -half_length;
        const bool clipped_max = s_max < half_length;
        const float s0 = clipped_min ? s_min : -half_length;
        const float s1 = clipped_max ? s_max : half_length;
        if (s0 >= s1) {
            if (dintegral_drho_sq_s_min_s_max) *dintegral_drho_sq_s_min_s_max = make_float3(0.0f);
            return 0.0f;
        }
        // ends at the cutoff move with rho_sq
        const float n_ends_at_cutoff = static_cast<float>(!clipped_min) + static_cast<float>(!clipped_max);
        const float dhalf_lengths_drho_sq = -0.5f * n_ends_at_cutoff / fmaxf(half_length, config::epsilon); // guards against overflow at exact tangency
        if constexpr (density_falloff == DensityFalloff::Constant) {
            if (dintegral_drho_sq_s_min_s_max) {
                *dintegral_drho_sq_s_min_s_max = make_float3(dhalf_lengths_drho_sq, clipped_min ? -1.0f : 0.0f, clipped_max ? 1.0f : 0.0f);
            }
            return s1 - s0;
        }
        else if constexpr (density_falloff == DensityFalloff::Gaussian) {
            constexpr float sqrt_half_pi = 0.5f * sqrt_two_pi;
            const float gaussian = expf(-0.5f * rho_sq);
            const float integral = sqrt_half_pi * gaussian * (erf_approx(s1 * sqrt_half) - erf_approx(s0 * sqrt_half));
            if (dintegral_drho_sq_s_min_s_max) {
                // the falloff at the cutoff is exp(-max_cutoff_sq / 2) = 1/255
                constexpr float falloff_at_cutoff = 1.0f / 255.0f;
                *dintegral_drho_sq_s_min_s_max = make_float3(
                    -0.5f * integral + falloff_at_cutoff * dhalf_lengths_drho_sq,
                    clipped_min ? -gaussian * expf(-0.5f * s0 * s0) : 0.0f,
                    clipped_max ? gaussian * expf(-0.5f * s1 * s1) : 0.0f
                );
            }
            return integral;
        }
        else if constexpr (density_falloff == DensityFalloff::Epanechnikov) {
            // the falloff 1 - (rho_sq + s^2) / max_cutoff_sq vanishes at the cutoff
            constexpr float max_cutoff_sq_rcp = 1.0f / ModeTraits<density_falloff>::max_cutoff_sq;
            const float half_length_sq = ModeTraits<density_falloff>::max_cutoff_sq - rho_sq;
            if (dintegral_drho_sq_s_min_s_max) {
                *dintegral_drho_sq_s_min_s_max = max_cutoff_sq_rcp * make_float3(
                    s0 - s1,
                    clipped_min ? s0 * s0 - half_length_sq : 0.0f,
                    clipped_max ? half_length_sq - s1 * s1 : 0.0f
                );
            }
            return max_cutoff_sq_rcp * (half_length_sq * (s1 - s0) - (s1 * s1 * s1 - s0 * s0 * s0) / 3.0f);
        }
    }

}
