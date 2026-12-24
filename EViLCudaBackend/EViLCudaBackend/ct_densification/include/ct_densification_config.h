#pragma once

#include "helper_math.h"
#include "density_falloff.h"

#define DEF inline constexpr

namespace evil::ct_densification::config {
    DEF bool debug = false;
    // block size constants
    DEF int block_size_add_noise = 256;
}

namespace config = evil::ct_densification::config;

#undef DEF
