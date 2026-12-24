#pragma once

#include <stdexcept>

namespace evil {

    inline constexpr float sqrt_two_pi = 2.50662827463f; // sqrt(2 * pi), the line integral of exp(-x^2 / 2)
    inline constexpr float sqrt_half = 0.707106781187f; // 1 / sqrt(2)
    inline constexpr float truncation_variance_3dgs = 11.0825270903f; // 2 * ln(255), the squared radius of the 1/255 truncation of 3DGS

    // density falloff inside a primitive, selected at runtime and dispatched to templated kernels
    enum class DensityFalloff : int {
        Constant = 0, // constant density inside the ellipsoid
        Gaussian = 1, // exact line integral of a Gaussian truncated at its 1/255 cutoff ellipsoid
        Epanechnikov = 2, // exact line integral of an Epanechnikov kernel with the same covariance as the Gaussian
    };

    // compile-time properties of a density falloff (the kernels are instantiated per falloff)
    template <DensityFalloff density_falloff>
    struct ModeTraits;

    template <>
    struct ModeTraits<DensityFalloff::Constant> {
        static constexpr DensityFalloff mode = DensityFalloff::Constant;
        // squared local-space cutoff (scales are the ellipsoid semi-axes): a slightly smaller cutoff bounds the gradients at the silhouette,
        // but CT reconstructions profit from the full chord; also bounds the primitive for culling
        static constexpr float max_cutoff_sq = 1.0f;
        // variance of the 3D anti-aliasing filter in squared pixels, chosen so that the filter's cutoff has a radius of one pixel
        static constexpr float antialiasing_variance = 1.0f / max_cutoff_sq;
        // line integral of unit density through the center along an axis, per unit scale (the diameter)
        static constexpr float reference_length_factor = 2.0f;
    };

    template <>
    struct ModeTraits<DensityFalloff::Gaussian> {
        static constexpr DensityFalloff mode = DensityFalloff::Gaussian;
        // squared local-space cutoff (scales are standard deviations) matching the 1/255 truncation of 3DGS; the density is zero beyond it
        static constexpr float max_cutoff_sq = truncation_variance_3dgs;
        // variance of the 3D anti-aliasing filter in squared pixels, chosen so that the filter's cutoff (the 1/255 truncation) has a radius of one pixel
        static constexpr float antialiasing_variance = 1.0f / max_cutoff_sq;
        // line integral of unit density through the center along an axis, per unit scale
        static constexpr float reference_length_factor = 2.50444387446f; // sqrt(2 * pi) * erf(sqrt(ln(255)))
    };

    template <>
    struct ModeTraits<DensityFalloff::Epanechnikov> {
        static constexpr DensityFalloff mode = DensityFalloff::Epanechnikov;
        // squared local-space support (scales are standard deviations): the density falls off as 1 - rho^2 / 7, as a 3D Epanechnikov
        // kernel with support radius r has variance r^2 / 7
        static constexpr float max_cutoff_sq = 7.0f;
        // variance of the 3D anti-aliasing filter in squared pixels, chosen so that the filter's support has a radius of one pixel
        static constexpr float antialiasing_variance = 1.0f / max_cutoff_sq;
        // line integral of unit density through the center along an axis, per unit scale
        static constexpr float reference_length_factor = 3.52766841475f; // 4 / 3 * sqrt(7)
    };

    // host side: the falloff for the integer passed from the Python bindings
    inline DensityFalloff to_density_falloff(const int density_falloff) {
        if (density_falloff < 0 || density_falloff > static_cast<int>(DensityFalloff::Epanechnikov)) throw std::invalid_argument("invalid density falloff");
        return static_cast<DensityFalloff>(density_falloff);
    }

    // runtime access to the traits of a density falloff (host side)
    template <typename F>
    constexpr auto with_mode_traits(const DensityFalloff density_falloff, F&& f) {
        switch (density_falloff) {
            case DensityFalloff::Gaussian: return f(ModeTraits<DensityFalloff::Gaussian>{});
            case DensityFalloff::Epanechnikov: return f(ModeTraits<DensityFalloff::Epanechnikov>{});
            case DensityFalloff::Constant:
            default: return f(ModeTraits<DensityFalloff::Constant>{});
        }
    }

}
