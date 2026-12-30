#pragma once

#include "channel/baseband.h"

#include <Eigen/Core>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sim {

using SensorId = std::uint64_t;

struct RadarConfig {
    double detection_probability = 1.0;
    double range_std_m = 0.0;
    double azimuth_std_rad = 0.0;
    double elevation_std_rad = 0.0;
    double false_alarms_per_scan = 0.0;
    double false_alarm_max_range_m = 1000.0;
    // Optional synthetic side channel. Rows are P(signal class | hidden mode).
    std::map<std::string, std::vector<double>> mode_receiver;
    // Optional outcome column for a sampled receiver with no signal.
    std::optional<std::uint64_t> no_signal_class;
    std::optional<IqConfig> iq_receiver;

    void validate() const;
    bool operator==(const RadarConfig&) const = default;
};

// Configuration only. Offset and roll/pitch/yaw are relative to the host body.
struct SensorMount {
    SensorId id = 0;
    std::string type = "generic";
    bool enabled = false;
    Eigen::Vector3d offset_m = Eigen::Vector3d::Zero();
    Eigen::Vector3d attitude = Eigen::Vector3d::Zero();
    double update_period_s = 0.05;
    RadarConfig radar;
};

}  // namespace sim
