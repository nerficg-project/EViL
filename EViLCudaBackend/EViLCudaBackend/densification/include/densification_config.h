#pragma once

#include "helper_math.h"

#define DEF inline constexpr

namespace evil::densification::config {
    DEF bool debug = false;
    // mcmc constants
    DEF int mcmc_max_n_samples = 50;
    // farthest point sampling constants
    DEF int fps_bucket_size = 64;  // multiple of 32
    // block size constants
    DEF int block_size_relocation = 256;
    DEF int block_size_add_noise = 256;
    DEF int block_size_morton = 256;
    DEF int block_size_fps = 256;
}

namespace config = evil::densification::config;

#undef DEF
