#pragma once

#include <Eigen/Core>

namespace sim {

// The axis is local +Z for a dipole and local +X for a directional sector.
struct Antenna {
    enum class Pattern { Dipole, CosineSquared };
    static constexpr double default_peak_gain_dbi = 1.7609125905568124;  // 10 log10(1.5)
    double peak_gain_dbi = default_peak_gain_dbi;
    Pattern pattern = Pattern::Dipole;

    void validate() const;
    [[nodiscard]] double power_gain(const Eigen::Vector3d& axis,
                                    const Eigen::Vector3d& direction) const;
};

}  // namespace sim
