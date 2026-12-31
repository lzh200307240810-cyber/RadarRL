#pragma once

#include "sensors/sensor.h"

namespace sim {

// Omnidirectional polar measurements with optional misses, noise and clutter.
class RadarSensor final : public Sensor {
public:
    explicit RadarSensor(const SensorMount& mount);
    [[nodiscard]] SensorScan sample(const Entity& platform, std::span<const Entity> entities,
                                    Tick tick, double time, std::uint64_t seed = 0,
                                    MeasurementSources* sources = nullptr,
                                    BeamPointing pointing = {}) const override;

private:
    SensorId id_;
    Eigen::Vector3d offset_m_;
    Eigen::Matrix3d sensor_to_body_;
    RadarConfig config_;
};

}  // namespace sim
