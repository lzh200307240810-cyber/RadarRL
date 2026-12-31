#pragma once

#include "entities/entity.h"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace sim {

struct EntityStateRecord {
    EntityId id;
    Eigen::Vector3d position;
    Eigen::Vector3d velocity;
    Eigen::Vector3d attitude;
};

// The owner synchronizes access. Queries return copies, never storage references.
class EntityManager {
public:
    EntityManager() = default;
    explicit EntityManager(const std::vector<Entity>& initial);

    EntityId create(Entity entity);
    void set_attitude(EntityId id, const Eigen::Vector3d& radians);
    bool remove(EntityId id);
    void clear();

    [[nodiscard]] bool exists(EntityId id) const;
    [[nodiscard]] Entity get(EntityId id) const;
    [[nodiscard]] std::size_t count() const { return ordered_.size(); }
    [[nodiscard]] std::vector<Entity> snapshot() const { return ordered_; }
    [[nodiscard]] std::vector<EntityStateRecord> dynamic_states() const;

    void advance_motion(double dt);

private:
    // The sensor system borrows the ordered entities only during a synchronous sample.
    friend class SensorSystem;
    friend class DeviceSystem;
    std::size_t index_of(EntityId id) const;

    // Only ordered_ determines the order of physics updates and snapshots.
    std::vector<Entity> ordered_;
    std::unordered_map<EntityId, std::size_t> index_;
};

}  // namespace sim
