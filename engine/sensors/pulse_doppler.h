#pragma once

#include "sensors/sensor.h"

#include <random>

namespace sim {

// Only the propagation stage sees entities. The detector consumes a mixed, noisy burst.
[[nodiscard]] RadarBurst synthesize_burst(const PulseDopplerConfig& config, const SensorScan& scan,
                                          const Entity& platform, std::span<const Entity> entities,
                                          std::mt19937_64& rng);
[[nodiscard]] std::vector<PolarMeasurement> detect_burst(const RadarBurst& burst);

}  // namespace sim
