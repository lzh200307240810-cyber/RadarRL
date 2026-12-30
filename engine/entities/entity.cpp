#include "entities/entity.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>

namespace sim {

std::string Entity::emitter_mode_at(std::int64_t tick) const {
    const auto next = std::ranges::upper_bound(emitter_modes, tick, {}, &ModeChange::tick);
    return next == emitter_modes.begin() ? std::string{} : std::prev(next)->mode;
}

void Entity::set_attitude(const Eigen::Vector3d& radians) {
    if (!radians.allFinite()) throw std::invalid_argument("attitude must be finite");
    attitude_ = radians;
}

void Entity::validate() const {
    std::int64_t previous = -1;
    for (const auto& change : emitter_modes) {
        if (change.mode.empty() || change.tick <= previous || (previous == -1 && change.tick != 0)) {
            throw std::invalid_argument("emitter_modes needs nonempty modes and increasing ticks from 0");
        }
        previous = change.tick;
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
