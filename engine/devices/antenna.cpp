#include "devices/antenna.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sim {

void Antenna::validate() const {
    if (!std::isfinite(peak_gain_dbi) ||
        std::pow(10.0, peak_gain_dbi / 10.0) > std::numeric_limits<float>::max()) {
        throw std::invalid_argument("iq_receiver requires finite, representable antenna gains");
    }
}

double Antenna::power_gain(const Eigen::Vector3d& axis, const Eigen::Vector3d& direction) const {
    const double cosine = std::clamp(axis.dot(direction), -1., 1.);
    const double peak = std::pow(10.0, peak_gain_dbi / 10.0);
    if (pattern == Pattern::CosineSquared) return cosine > 0 ? peak * cosine * cosine : 0.;
    return peak * (1. - cosine * cosine);
}

}  // namespace sim
