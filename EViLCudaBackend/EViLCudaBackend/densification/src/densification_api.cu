#include "densification_api.h"
#include "densification_config.h"
#include "helper_math.h"
#include "torch_utils.h"
#include "utils.h"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <curand_philox4x32_x.h>
#include <limits>
#include <mutex>
#include <tuple>
#include <cfloat>
#include <cstdint>

namespace cg = cooperative_groups;

namespace evil::densification {

    // precompute coefficients for Eq. (9) of 3DGS-MCMC paper
    __constant__ float c_relocation_coefficients[config::mcmc_max_n_samples * config::mcmc_max_n_samples];
    bool relocation_coefficients_initialized = false;
    void init_relocation_coefficients() {
        if (relocation_coefficients_initialized) return;  // only copy once
        float relocation_coefficients[config::mcmc_max_n_samples * config::mcmc_max_n_samples] = {};
        for (int n = 0; n < config::mcmc_max_n_samples; n++) {
            double binom = 1.0f;
            double sign = 1.0f;
            for (int k = 0; k <= n; k++, sign = -sign) {
                const double coefficient = binom * sign * rsqrt(static_cast<double>(k + 1));
                relocation_coefficients[n * config::mcmc_max_n_samples + k] = static_cast<float>(coefficient);
                binom *= static_cast<double>(n - k) / static_cast<double>(k + 1);
            }
        }
        cudaMemcpyToSymbol(c_relocation_coefficients, relocation_coefficients, sizeof(relocation_coefficients));
        relocation_coefficients_initialized = true;
    }

    __global__ void relocation_cu(
        const float* __restrict__ old_opacities,
        const float3* __restrict__ old_scales,
        const int64_t* __restrict__ n_samples_per_primitive,
        float* __restrict__ new_opacities,
        float3* __restrict__ new_scales,
        const uint n_primitives)
    {
        const uint primitive_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (primitive_idx >= n_primitives) return;

        const float old_opacity = fminf(old_opacities[primitive_idx], 1.0f - FLT_EPSILON);
        const float3 old_scale = old_scales[primitive_idx];
        const int n_samples = clamp(static_cast<int>(n_samples_per_primitive[primitive_idx]), 1, config::mcmc_max_n_samples);

        // compute new opacity
        const float new_opacity = 1.0f - powf(1.0f - old_opacity, 1.0f / static_cast<float>(n_samples));
        new_opacities[primitive_idx] = new_opacity;
        // compute new scale
        float denominator = 0.0f;
        for (int n = 0; n < n_samples; n++) {
            float new_opacity_power = new_opacity;
            for (int k = 0; k <= n; k++, new_opacity_power *= new_opacity) {
                denominator += c_relocation_coefficients[n * config::mcmc_max_n_samples + k] * new_opacity_power;
            }
        }
        const float scaling_factor = old_opacity / denominator;
        const float3 new_scale = scaling_factor * old_scale;
        new_scales[primitive_idx] = new_scale;
    }

    struct mat3x3 {
        float m11, m12, m13;
        float m21, m22, m23;
        float m31, m32, m33;
    };

    struct __align__(8) mat3x3_triu {
        float m11, m12, m13, m22, m23, m33;
    };

    // box-muller transform of two uniformly distributed 32-bit integers into two standard normal samples
    __device__ inline float2 box_muller(const uint bits_u, const uint bits_v) {
        const float u = fmaf(static_cast<float>(bits_u), 2.3283064e-10f, 1.1641532e-10f); // (0, 1]
        const float radius = sqrtf(-2.0f * logf(u));
        float s, c;
        sincosf(static_cast<float>(bits_v) * 1.4629181e-9f, &s, &c); // [0, 2pi]
        return make_float2(radius * c, radius * s);
    }

    __global__ void add_noise_cu(
        const float3* __restrict__ raw_scales,
        const float4* __restrict__ raw_rotations,
        const float* __restrict__ raw_opacities,
        float3* __restrict__ means,
        const uint n_primitives,
        const float current_lr,
        const uint64_t seed,
        const uint64_t offset)
    {
        const uint primitive_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (primitive_idx >= n_primitives) return;

        // compute 3d covariance from scale and rotation
        const float3 raw_scale = raw_scales[primitive_idx];
        const float3 variance = expf(2.0f * raw_scale);
        const float4 raw_rotation = raw_rotations[primitive_idx];
        auto [r, x, y, z] = raw_rotation;
        const float xx = x * x, yy = y * y, zz = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float rx = r * x, ry = r * y, rz = r * z;
        const float norm_sq = r * r + xx + yy + zz;
        if (norm_sq < 1e-8f) return;
        const float norm_sq_rcp = 1.0f / norm_sq;
        const mat3x3 R = {
            1.0f - 2.0f * (yy + zz) * norm_sq_rcp, 2.0f * (xy - rz) * norm_sq_rcp, 2.0f * (xz + ry) * norm_sq_rcp,
            2.0f * (xy + rz) * norm_sq_rcp, 1.0f - 2.0f * (xx + zz) * norm_sq_rcp, 2.0f * (yz - rx) * norm_sq_rcp,
            2.0f * (xz - ry) * norm_sq_rcp, 2.0f * (yz + rx) * norm_sq_rcp, 1.0f - 2.0f * (xx + yy) * norm_sq_rcp
        };
        const mat3x3 RSS = {
            R.m11 * variance.x, R.m12 * variance.y, R.m13 * variance.z,
            R.m21 * variance.x, R.m22 * variance.y, R.m23 * variance.z,
            R.m31 * variance.x, R.m32 * variance.y, R.m33 * variance.z
        };
        const mat3x3_triu cov3d {
            RSS.m11 * R.m11 + RSS.m12 * R.m12 + RSS.m13 * R.m13,
            RSS.m11 * R.m21 + RSS.m12 * R.m22 + RSS.m13 * R.m23,
            RSS.m11 * R.m31 + RSS.m12 * R.m32 + RSS.m13 * R.m33,
            RSS.m21 * R.m21 + RSS.m22 * R.m22 + RSS.m23 * R.m23,
            RSS.m21 * R.m31 + RSS.m22 * R.m32 + RSS.m23 * R.m33,
            RSS.m31 * R.m31 + RSS.m32 * R.m32 + RSS.m33 * R.m33,
        };

        // sample noise using one philox evaluation per primitive
        const uint64_t counter = offset / 4;
        const uint4 bits = curand_Philox4x32_10(
            make_uint4(static_cast<uint>(counter), static_cast<uint>(counter >> 32), primitive_idx, 0u),
            make_uint2(static_cast<uint>(seed), static_cast<uint>(seed >> 32))
        );
        const float2 noise_xy = box_muller(bits.x, bits.y);
        const float3 noise = make_float3(noise_xy.x, noise_xy.y, box_muller(bits.z, bits.w).x);

        // transform noise
        const float3 transformed_noise = make_float3(
            dot(make_float3(cov3d.m11, cov3d.m12, cov3d.m13), noise),
            dot(make_float3(cov3d.m12, cov3d.m22, cov3d.m23), noise),
            dot(make_float3(cov3d.m13, cov3d.m23, cov3d.m33), noise)
        );

        // compute opacity-based noise scaling factor
        const float raw_opacity = raw_opacities[primitive_idx];
        const float opacity = 1.0f / (1.0f + expf(-raw_opacity));
        const float op_sigmoid = 1.0f / (1.0f + expf(100.0f * opacity - 0.5f));
        const float noise_factor = current_lr * op_sigmoid;

        // add noise to mean
        means[primitive_idx] += noise_factor * transformed_noise;
    }

    __device__ inline uint expand_bits(uint v) {
        v = (v * 0x00010001u) & 0xFF0000FFu;
        v = (v * 0x00000101u) & 0x0F00F00Fu;
        v = (v * 0x00000011u) & 0xC30C30C3u;
        v = (v * 0x00000005u) & 0x49249249u;
        return v;
    }

    __global__ void morton_codes_cu(
        const float3* __restrict__ points,
        int64_t* __restrict__ morton_codes,
        const float3* __restrict__ bounds_min,
        const float3* __restrict__ bounds_max,
        const uint n_points)
    {
        const uint point_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (point_idx >= n_points) return;
        const float3 extent = fmaxf(bounds_max[0] - bounds_min[0], 1e-12f);
        const float3 normalized = clamp((points[point_idx] - bounds_min[0]) / extent, 0.0f, 1.0f);
        const uint x = expand_bits(static_cast<uint>(normalized.x * 1023.0f));
        const uint y = expand_bits(static_cast<uint>(normalized.y * 1023.0f));
        const uint z = expand_bits(static_cast<uint>(normalized.z * 1023.0f));
        morton_codes[point_idx] = (x << 2) | (y << 1) | z;
    }

    // explicitly rounded so that the bucket bound below never exceeds the distance of any point inside the bucket
    __device__ inline float squared_distance(const float3 a, const float3 b) {
        const float3 d = a - b;
        return __fadd_rn(__fadd_rn(__fmul_rn(d.x, d.x), __fmul_rn(d.y, d.y)), __fmul_rn(d.z, d.z));
    }

    // distances are non-negative, so their bits are monotonic; ties go to the smallest original index
    __device__ inline uint64_t pack_key(const float distance, const uint original_idx) {
        return (static_cast<uint64_t>(__float_as_uint(distance)) << 32) | static_cast<uint64_t>(~original_idx);
    }

    // persistent kernel over buckets of spatially sorted points with one grid-wide sync per sample
    __global__ void __launch_bounds__(config::block_size_fps) farthest_point_sampling_cu(
        const float3* __restrict__ points,
        const float3* __restrict__ sorted_points,
        const int* __restrict__ sorted_indices,
        const float3* __restrict__ bucket_min,
        const float3* __restrict__ bucket_max,
        uint64_t* __restrict__ bucket_keys,
        float* __restrict__ distances,
        uint64_t* __restrict__ sample_keys,
        int64_t* __restrict__ sample_indices,
        const uint n_points,
        const uint n_buckets,
        const uint n_samples,
        const uint start_idx)
    {
        constexpr int n_warps_per_block = config::block_size_fps / 32;
        constexpr int points_per_lane = config::fps_bucket_size / 32;
        __shared__ uint64_t warp_keys[n_warps_per_block];
        const cg::grid_group grid = cg::this_grid();
        const cg::thread_block_tile<32> warp = cg::tiled_partition<32>(cg::this_thread_block());
        const uint lane_idx = warp.thread_rank();
        const uint n_warps = grid.num_threads() / 32;
        const uint global_warp_idx = grid.thread_rank() / 32;
        uint sample_idx = start_idx;
        for (uint i = 0; i < n_samples - 1; i++) {
            const float3 sample = points[sample_idx];
            uint64_t best_key = 0;
            // each lane tests one bucket, then the warp updates the buckets that need it together; buckets are strided
            // across warps so that the buckets near a sample are spread over the grid
            for (uint first_lane_bucket = 0; global_warp_idx + first_lane_bucket * n_warps < n_buckets; first_lane_bucket += 32) {
                const uint bucket_idx = global_warp_idx + (first_lane_bucket + lane_idx) * n_warps;
                uint64_t bucket_key = 0;
                bool update = false;
                if (bucket_idx < n_buckets) {
                    bucket_key = bucket_keys[bucket_idx];
                    // no distance in this bucket can shrink if the bucket's box is at least as far away as its farthest point
                    const float bound = squared_distance(clamp(sample, bucket_min[bucket_idx], bucket_max[bucket_idx]), sample);
                    update = bound < __uint_as_float(static_cast<uint>(bucket_key >> 32));
                }
                for (uint update_mask = warp.ballot(update); update_mask != 0; update_mask &= update_mask - 1) {
                    const uint update_lane = __ffs(update_mask) - 1;
                    const uint update_bucket_idx = global_warp_idx + (first_lane_bucket + update_lane) * n_warps;
                    uint64_t key = 0;
                    #pragma unroll
                    for (int j = 0; j < points_per_lane; j++) {
                        const uint point_idx = update_bucket_idx * config::fps_bucket_size + j * 32 + lane_idx;
                        if (point_idx < n_points) {
                            const float distance = fminf(distances[point_idx], squared_distance(sorted_points[point_idx], sample));
                            distances[point_idx] = distance;
                            key = max(key, pack_key(distance, sorted_indices[point_idx]));
                        }
                    }
                    key = cg::reduce(warp, key, cg::greater<uint64_t>());
                    if (lane_idx == update_lane) {
                        bucket_key = key;
                        bucket_keys[bucket_idx] = key;
                    }
                }
                best_key = max(best_key, bucket_key);
            }
            best_key = cg::reduce(warp, best_key, cg::greater<uint64_t>());
            if (lane_idx == 0) warp_keys[warp.meta_group_rank()] = best_key;
            __syncthreads();
            if (warp.meta_group_rank() == 0) {
                best_key = cg::reduce(warp, lane_idx < n_warps_per_block ? warp_keys[lane_idx] : 0, cg::greater<uint64_t>());
                if (lane_idx == 0) atomicMax(reinterpret_cast<unsigned long long*>(&sample_keys[i]), static_cast<unsigned long long>(best_key));
            }
            grid.sync();
            // bypass l1 since earlier reads may have cached this line
            sample_idx = ~static_cast<uint>(__ldcg(&sample_keys[i]));
            if (blockIdx.x == 0 && threadIdx.x == 0) sample_indices[i + 1] = sample_idx;
        }
    }

    __global__ void color_initialization_targets_cu(
        const int64_t* __restrict__ candidates,
        const bool* __restrict__ visible,
        const float3* __restrict__ means,
        const float3* __restrict__ raw_scales,
        int* __restrict__ color_init_iterations,
        const float4* __restrict__ w2c,
        const float* __restrict__ rgb_gt,
        bool* __restrict__ initialize,
        float3* __restrict__ rgbs,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const int iteration,
        const int n_iterations,
        const int width,
        const int height,
        const uint n_candidates)
    {
        const uint candidate_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (candidate_idx >= n_candidates) return;
        const int64_t primitive_idx = candidates[candidate_idx];

        // projected center and sigma in pixels
        const float3 mean = means[primitive_idx];
        const float4 M1 = w2c[0], M2 = w2c[1], M3 = w2c[2];
        const float depth = dot(make_float3(M3), mean) + M3.w;
        const float x = (dot(make_float3(M1), mean) + M1.w) / depth * focal_x + center_x;
        const float y = (dot(make_float3(M2), mean) + M2.w) / depth * focal_y + center_y;
        const float3 raw_scale = raw_scales[primitive_idx];
        const float radius = focal_x * expf(fmaxf(raw_scale.x, fmaxf(raw_scale.y, raw_scale.z))) / depth;
        const int placement_iteration = color_init_iterations[primitive_idx];
        const bool initialized = placement_iteration >= 0 && visible[candidate_idx] && depth > config::color_initialization_min_depth && x >= 0.0f && x <= width && y >= 0.0f && y <= height && radius < config::color_initialization_max_radius;
        initialize[candidate_idx] = initialized;
        if (initialized || iteration - placement_iteration >= n_iterations) color_init_iterations[primitive_idx] = -1; // stop pending

        // ground truth color at the projected center, bilinear with zeros outside the image (pixel centers at +0.5)
        float3 rgb = make_float3(0.0f);
        if (initialized) {
            const float pixel_x = x - 0.5f, pixel_y = y - 0.5f;
            const int x0 = __float2int_rd(pixel_x), y0 = __float2int_rd(pixel_y);
            const float weight_x = pixel_x - x0, weight_y = pixel_y - y0;
            const int n_pixels = width * height;
            for (int corner = 0; corner < 4; ++corner) {
                const int corner_x = x0 + corner % 2, corner_y = y0 + corner / 2;
                if (corner_x < 0 || corner_x >= width || corner_y < 0 || corner_y >= height) continue;
                const int pixel_idx = corner_y * width + corner_x;
                const float weight = (corner % 2 ? weight_x : 1.0f - weight_x) * (corner / 2 ? weight_y : 1.0f - weight_y);
                rgb += weight * make_float3(rgb_gt[pixel_idx], rgb_gt[n_pixels + pixel_idx], rgb_gt[2 * n_pixels + pixel_idx]);
            }
        }
        rgbs[candidate_idx] = rgb;
    }

    std::tuple<torch::Tensor, torch::Tensor>
    relocation_wrapper(
        const torch::Tensor& old_opacities,
        const torch::Tensor& old_scales,
        const torch::Tensor& n_samples_per_primitive)
    {
        const at::cuda::CUDAGuard device_guard(old_opacities.device());

        const int n_primitives = old_opacities.size(0);
        const torch::TensorOptions float_options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
        torch::Tensor new_opacities = torch::empty({n_primitives, 1}, float_options);
        torch::Tensor new_scales = torch::empty({n_primitives, 3}, float_options);

        init_relocation_coefficients();
        relocation_cu<<<div_round_up(n_primitives, config::block_size_relocation), config::block_size_relocation, 0, at::cuda::getCurrentCUDAStream()>>>(
            old_opacities.contiguous().data_ptr<float>(),
            reinterpret_cast<float3*>(old_scales.contiguous().data_ptr<float>()),
            n_samples_per_primitive.contiguous().data_ptr<int64_t>(),
            new_opacities.data_ptr<float>(),
            reinterpret_cast<float3*>(new_scales.data_ptr<float>()),
            n_primitives
        );
        CHECK_CUDA(config::debug, "relocation_adjustment")

        return std::make_tuple(new_opacities, new_scales);
    }

    void
    add_noise_wrapper(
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

        const int n_primitives = raw_scales.size(0);
        add_noise_cu<<<div_round_up(n_primitives, config::block_size_add_noise), config::block_size_add_noise, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<float3*>(raw_scales.data_ptr<float>()),
            reinterpret_cast<float4*>(raw_rotations.data_ptr<float>()),
            raw_opacities.data_ptr<float>(),
            reinterpret_cast<float3*>(means.data_ptr<float>()),
            n_primitives,
            current_lr,
            seed,
            offset
        );
        CHECK_CUDA(config::debug, "add_noise")
    }

    torch::Tensor
    farthest_point_sampling_wrapper(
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
        morton_codes_cu<<<div_round_up(n_points, config::block_size_morton), config::block_size_morton, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<float3*>(points.data_ptr<float>()),
            codes.data_ptr<int64_t>(),
            reinterpret_cast<float3*>(bounds_min.data_ptr<float>()),
            reinterpret_cast<float3*>(bounds_max.data_ptr<float>()),
            n_points
        );
        CHECK_CUDA(config::debug, "morton_codes")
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

        // one block per sm: the grid-wide sync dominates and its cost grows with the number of resident threads
        int device, n_sms;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, device);
        void* points_ptr = points.data_ptr();
        void* sorted_points_ptr = sorted_points.data_ptr();
        void* sorted_indices_ptr = sorted_indices.data_ptr();
        void* bucket_min_ptr = bucket_min.data_ptr();
        void* bucket_max_ptr = bucket_max.data_ptr();
        void* bucket_keys_ptr = bucket_keys.data_ptr();
        void* distances_ptr = distances.data_ptr();
        void* sample_keys_ptr = sample_keys.data_ptr();
        void* sample_indices_ptr = sample_indices.data_ptr();
        uint n_points_ = n_points, n_buckets_ = n_buckets, n_samples_ = n_samples, start_idx_ = start_idx;
        void* args[] = {
            &points_ptr, &sorted_points_ptr, &sorted_indices_ptr, &bucket_min_ptr, &bucket_max_ptr, &bucket_keys_ptr, &distances_ptr,
            &sample_keys_ptr, &sample_indices_ptr, &n_points_, &n_buckets_, &n_samples_, &start_idx_
        };
        cudaLaunchCooperativeKernel(reinterpret_cast<void*>(farthest_point_sampling_cu), n_sms, config::block_size_fps, args, 0, at::cuda::getCurrentCUDAStream());
        CHECK_CUDA(config::debug, "farthest_point_sampling")

        return sample_indices;
    }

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
        const int n_iterations)
    {
        const at::cuda::CUDAGuard device_guard(means.device());

        const int n_candidates = candidates.size(0);
        torch::Tensor initialize = torch::empty({n_candidates}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
        torch::Tensor rgbs = torch::empty({n_candidates, 3}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));

        color_initialization_targets_cu<<<div_round_up(n_candidates, config::block_size_color_initialization_targets), config::block_size_color_initialization_targets, 0, at::cuda::getCurrentCUDAStream()>>>(
            candidates.contiguous().data_ptr<int64_t>(),
            visible.contiguous().data_ptr<bool>(),
            reinterpret_cast<float3*>(means.contiguous().data_ptr<float>()),
            reinterpret_cast<float3*>(raw_scales.contiguous().data_ptr<float>()),
            color_init_iterations.data_ptr<int>(),
            reinterpret_cast<float4*>(w2c.contiguous().data_ptr<float>()),
            rgb_gt.contiguous().data_ptr<float>(),
            initialize.data_ptr<bool>(),
            reinterpret_cast<float3*>(rgbs.data_ptr<float>()),
            focal_x,
            focal_y,
            center_x,
            center_y,
            iteration,
            n_iterations,
            rgb_gt.size(2),
            rgb_gt.size(1),
            n_candidates
        );
        CHECK_CUDA(config::debug, "compute_color_initialization_targets")

        return std::make_tuple(initialize, rgbs);
    }

}
