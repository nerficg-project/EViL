#pragma once

#include "helper_math.h"

#define DEF inline constexpr

namespace evil::densification::config {
    DEF bool debug = false;
    // mcmc constants
    DEF int mcmc_max_n_samples = 50;
    // farthest point sampling constants
    DEF int fps_bucket_size = 64;  // multiple of 32
    // color initialization constants
    DEF float color_initialization_min_depth = 0.2f;
    DEF float color_initialization_max_radius = 16.0f; // sigma in pixels
    // block size constants
    DEF int block_size_relocation = 256;
    DEF int block_size_add_noise = 256;
    DEF int block_size_morton = 256;
    DEF int block_size_fps = 256;
    DEF int block_size_color_initialization_targets = 256;
}

namespace config = evil::densification::config;

#undef DEF
