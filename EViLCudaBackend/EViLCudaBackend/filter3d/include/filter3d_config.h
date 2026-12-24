#pragma once

#define DEF inline constexpr

namespace evil::filter3d::config {
    DEF bool debug = false;
    DEF int block_size_update_3d_filter = 256;
}

namespace config = evil::filter3d::config;

#undef DEF
