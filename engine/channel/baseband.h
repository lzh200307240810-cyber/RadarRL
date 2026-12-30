#pragma once

#include <complex>
#include <cstddef>
#include <random>
#include <string_view>
#include <vector>

namespace sim {

// One synthetic, isolated complex baseband observation per range/angle cell.
struct IqConfig {
    static constexpr std::size_t samples = 256;
    static constexpr double sample_rate_hz = 25600.0;
    double signal_power = 0.1;  // E[|signal|^2] averaged over an active block
    double noise_power = 1.0;   // E[|noise|^2] per complex sample

    void validate() const;
    bool operator==(const IqConfig&) const = default;
};

using IqBlock = std::vector<std::complex<float>>;

[[nodiscard]] IqBlock sample_baseband(const IqConfig& config, std::string_view mode,
                                      std::mt19937_64& rng);

}  // namespace sim
