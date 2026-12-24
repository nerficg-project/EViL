#pragma once

#include "helper_math.h"
#include "density_falloff.h"

#define DEF inline constexpr

namespace evil::ct_rendering::config {
    DEF bool debug = false;
    // rendering constants
    DEF float epsilon = 1e-6f;
    DEF bool use_distance_scaling = false;
    DEF bool use_approximate_erf = true; // faster Abramowitz and Stegun 7.1.26 approximation instead of erff in the Gaussian line integrals
    // block size constants
    DEF int block_size_preprocess = 128;
    DEF int block_size_preprocess_backward = 128;
    DEF int block_size_create_instances = 256;
    DEF int block_size_extract_instance_ranges = 256;
    DEF int block_size_extract_chunk_and_bucket_counts = 256;
    DEF int tile_width = 16;
    DEF int tile_height = 16;
    DEF int block_size_blend = tile_width * tile_height;
    DEF int threads_blend = block_size_blend / 2; // every forward blend thread handles two vertically adjacent pixels (tile_height must be even)
    DEF int n_sequential_threshold = 4;
}

namespace config = evil::ct_rendering::config;

#undef DEF
