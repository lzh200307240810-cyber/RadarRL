#include "entities/entity.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>

namespace sim {
namespace {

std::string mode_at(const std::vector<ModeChange>& modes, std::int64_t tick) {
    const auto next = std::ranges::upper_bound(modes, tick, {}, &ModeChange::tick);
    return next == modes.begin() ? std::string{} : std::prev(next)->mode;
}

void validate_modes(const std::vector<ModeChange>& modes) {
    std::int64_t previous = -1;
    for (const auto& change : modes) {
        if (change.mode.empty() || change.tick <= previous || (previous == -1 && change.tick != 0)) {
            throw std::invalid_argument("emitter_modes needs nonempty modes and increasing ticks from 0");
        }
        previous = change.tick;
    }
}

void validate_mount(const DeviceMount& mount, const auto& installed) {
    if (!mount.offset_m.allFinite() || !mount.attitude.allFinite()) {
        throw std::invalid_argument("device offset and attitude must be finite");
    }
    if (!std::isfinite(mount.update_period_s) || mount.update_period_s <= 0) {
        throw std::invalid_argument("update_period_s must be finite and positive");
    }
    if (std::ranges::find(installed, mount.id, &DeviceMount::id) != installed.end()) {
        throw std::invalid_argument("duplicate device ID " + std::to_string(mount.id));
    }
}

auto find_device(const auto& installed, DeviceId id) {
    const auto it = std::ranges::find(installed, id, &DeviceMount::id);
    if (it == installed.end()) throw std::out_of_range("unknown device ID");
    return *it;
}

}  // namespace

std::string Entity::emitter_mode_at(std::int64_t tick) const {
    return mode_at(emitter_modes, tick);
}

std::string Entity::transmitter_mode_at(const TransmitterMount& mount, std::int64_t tick) const {
    return mode_at(mount.emitter_modes.empty() ? emitter_modes : mount.emitter_modes, tick);
}

void Entity::mount_transmitter(TransmitterMount mount) {
    validate_mount(mount, transmitters_);
    mount.transmitter.validate();
    validate_modes(mount.emitter_modes);
    for (const auto& change : mount.emitter_modes) (void)mount.transmitter.emit(change.mode);
    transmitters_.push_back(std::move(mount));
}

void Entity::mount_receiver(ReceiverMount mount) {
    validate_mount(mount, receivers_);
    mount.receiver.validate();
    receivers_.push_back(std::move(mount));
}

TransmitterMount Entity::transmitter(DeviceId device_id) const {
    return find_device(transmitters_, device_id);
}

ReceiverMount Entity::receiver(DeviceId device_id) const {
    return find_device(receivers_, device_id);
}

void Entity::set_attitude(const Eigen::Vector3d& radians) {
    if (!radians.allFinite()) throw std::invalid_argument("attitude must be finite");
    attitude_ = radians;
}

void Entity::validate() const {
    validate_modes(emitter_modes);
    for (const auto& mount : transmitters_) {
        if (mount.emitter_modes.empty()) {
            for (const auto& change : emitter_modes) (void)mount.transmitter.emit(change.mode);
        }
    }
    if (!position.allFinite() || !velocity.allFinite()) {
        throw std::invalid_argument("entity state must be finite");
    }
    if (platform_type.empty()) throw std::invalid_argument("platform_type must not be empty");
    if (group.empty()) throw std::invalid_argument("group must not be empty");
    if (!dimensions_m.allFinite() || dimensions_m.minCoeff() < 0) {
        throw std::invalid_argument("dimensions_m must be finite and nonnegative");
    }
    if (!std::isfinite(mass_kg) || mass_kg < 0) {
        throw std::invalid_argument("mass_kg must be finite and nonnegative");
    }
    if (!std::isfinite(rcs_m2) || rcs_m2 < 0) {
        throw std::invalid_argument("rcs_m2 must be finite and nonnegative");
    }
}

void Entity::mount_sensor(SensorMount mount) {
    if (mount.type.empty()) throw std::invalid_argument("sensor type must not be empty");
    if (!mount.offset_m.allFinite() || !mount.attitude.allFinite()) {
        throw std::invalid_argument("sensor offset and attitude must be finite");
    }
    if (!std::isfinite(mount.update_period_s) || mount.update_period_s <= 0) {
        throw std::invalid_argument("update_period_s must be finite and positive");
    }
    if (mount.type != "radar" && mount.radar != RadarConfig{}) {
        throw std::invalid_argument("radar settings require sensor type radar");
    }
    mount.radar.validate();
    if (const auto& pd = mount.radar.pulse_doppler; pd &&
        pd->pulses / pd->prf_hz > mount.update_period_s) {
        throw std::invalid_argument("pulse_doppler burst exceeds the radar update period");
    }
    if (std::ranges::find(sensors_, mount.id, &SensorMount::id) != sensors_.end()) {
        throw std::invalid_argument("duplicate sensor ID " + std::to_string(mount.id));
    }
    sensors_.push_back(std::move(mount));
}

SensorMount Entity::sensor(SensorId sensor_id) const {
    const auto it = std::ranges::find(sensors_, sensor_id, &SensorMount::id);
    if (it == sensors_.end()) throw std::out_of_range("unknown sensor ID");
    return *it;
}

}  // namespace sim
