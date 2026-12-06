#pragma once

// ============================================================================
// NeoWGA v4.0 — Dimensionless Physical-Scale Adaptation
//
// Physical length parameters (spliceosomal intron bridging span, synteny
// corridor windows, gap-filling scaffold caps, Pass-2 bracketing radii) are
// expressed in avian base-pairs and multiplied by a single dimensionless factor
//
//     s = clamp(G_med / G_ref, 1, 8),   G_ref = 1.10 Gb (median avian assembly)
//
// where G_med is the median input assembly size. Birds (~1.0-1.3 Gb) keep s = 1
// exactly; 3 Gb mammals get s ~ 2.7, scaling intron / intergenic windows with
// the well-known near-linear growth of intron and intergenic length with genome
// size. s is floored at 1 because benchmark subsets (chromosome extracts) and
// compact genomes do not shrink intron lengths; `--phys-scale <s>` overrides.
// The factor is set once before Stage 1 and is read-only afterwards
// (thread-safe; does not affect species-order or thread-count invariance).
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <vector>

namespace avian {

struct PhysScaleV4 {
    double   s          = 1.0;
    double   g_med_bp   = 0.0;
    bool     overridden = false;
    static constexpr double G_REF_BP = 1.10e9;
};

inline PhysScaleV4& phys_scale_v4() noexcept {
    static PhysScaleV4 p;
    return p;
}

inline void configure_phys_scale_v4(std::vector<uint64_t> genome_sizes, double override_s = 0.0) {
    auto& p = phys_scale_v4();
    p.g_med_bp = 0.0;
    if (!genome_sizes.empty()) {
        std::sort(genome_sizes.begin(), genome_sizes.end());
        const size_t m = genome_sizes.size();
        p.g_med_bp = (m & 1u) ? static_cast<double>(genome_sizes[m / 2])
                              : 0.5 * (static_cast<double>(genome_sizes[m / 2 - 1]) + static_cast<double>(genome_sizes[m / 2]));
    }
    if (override_s > 0.0) {
        p.s = std::clamp(override_s, 0.25, 16.0);
        p.overridden = true;
    } else {
        p.s = std::clamp(p.g_med_bp / PhysScaleV4::G_REF_BP, 1.0, 8.0);
        p.overridden = false;
    }
}

// Scale an avian-calibrated physical length (bp) by `s`.
inline uint32_t phys_bp(uint32_t avian_bp) noexcept {
    const double v = static_cast<double>(avian_bp) * phys_scale_v4().s;
    return (v >= 4.0e9) ? 4000000000u : static_cast<uint32_t>(v + 0.5);
}

} // namespace avian
