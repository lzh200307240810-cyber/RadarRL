#pragma once

#include "devices/device_mount.h"
#include "sensors/sensor_mount.h"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sim {

using EntityId = std::uint64_t;

// Right-handed east, north, up coordinates in metres and metres per second.
struct Entity {
    Entity() = default;
    Entity(EntityId entity_id, std::string entity_name = {},
           const Eigen::Vector3d& initial_position = Eigen::Vector3d::Zero(),
           const Eigen::Vector3d& initial_velocity = Eigen::Vector3d::Zero(),
           const Eigen::Vector3d& initial_attitude = Eigen::Vector3d::Zero())
        : id(entity_id), name(std::move(entity_name)),
          position(initial_position), velocity(initial_velocity) {
        set_attitude(initial_attitude);
    }

    EntityId id = 0;
    std::string name;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();

    std::string platform_type = "generic";
    std::string group = "neutral";
    std::string model;
    // Zero means unspecified. Dimensions follow the three body axes.
    Eigen::Vector3d dimensions_m = Eigen::Vector3d::Zero();
    double mass_kg = 0.0;
    double rcs_m2 = 1.0;  // Constant point-scatterer radar cross section.
    // Simulation truth only. Changes take effect at the indicated episode tick.
    std::vector<ModeChange> emitter_modes;
    [[nodiscard]] std::string emitter_mode_at(std::int64_t tick) const;

    // Roll, pitch, yaw in radians. Body to ENU: Rz(yaw) * Ry(pitch) * Rx(roll).
    [[nodiscard]] Eigen::Vector3d attitude() const { return attitude_; }
    void set_attitude(const Eigen::Vector3d& radians);
    void validate() const;

    void mount_sensor(SensorMount mount);
    [[nodiscard]] std::size_t sensor_count() const { return sensors_.size(); }
    [[nodiscard]] SensorMount sensor(SensorId id) const;
    [[nodiscard]] std::vector<SensorMount> sensors() const { return sensors_; }

    void mount_transmitter(TransmitterMount mount);
    void mount_receiver(ReceiverMount mount);
    [[nodiscard]] std::size_t transmitter_count() const { return transmitters_.size(); }
    [[nodiscard]] std::size_t receiver_count() const { return receivers_.size(); }
    [[nodiscard]] TransmitterMount transmitter(DeviceId id) const;
    [[nodiscard]] ReceiverMount receiver(DeviceId id) const;
    [[nodiscard]] std::vector<TransmitterMount> transmitters() const { return transmitters_; }
    [[nodiscard]] std::vector<ReceiverMount> receivers() const { return receivers_; }
    [[nodiscard]] std::string transmitter_mode_at(const TransmitterMount& mount,
                                                  std::int64_t tick) const;

private:
    Eigen::Vector3d attitude_ = Eigen::Vector3d::Zero();
    std::vector<SensorMount> sensors_;
    std::vector<TransmitterMount> transmitters_;
    std::vector<ReceiverMount> receivers_;
};

}  // namespace sim
