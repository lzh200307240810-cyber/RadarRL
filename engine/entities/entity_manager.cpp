#include "entities/entity_manager.h"
#include "physics/motion_model.h"

#include <stdexcept>
#include <utility>

namespace sim {

EntityManager::EntityManager(const std::vector<Entity>& initial) {
    ordered_.reserve(initial.size());
    index_.reserve(initial.size());
    for (const auto& entity : initial) {
        create(entity);
    }
}

EntityId EntityManager::create(Entity entity) {
    entity.validate();
    const auto id = entity.id;
    const auto [entry, inserted] = index_.emplace(id, ordered_.size());
    if (!inserted) {
        throw std::invalid_argument("duplicate entity ID");
    }
    try {
        ordered_.push_back(std::move(entity));
    } catch (...) {
        index_.erase(entry);
        throw;
    }
    return id;
}

bool EntityManager::remove(EntityId id) {
    const auto entry = index_.find(id);
    if (entry == index_.end()) return false;

    const auto offset = entry->second;
    ordered_.erase(ordered_.begin() + offset);
    index_.erase(entry);
    // Preserve the order of survivors and repair only the shifted suffix.
    for (std::size_t i = offset; i < ordered_.size(); ++i) {
        index_.at(ordered_[i].id) = i;
    }
    return true;
}

void EntityManager::clear() {
    ordered_.clear();
    index_.clear();
}

bool EntityManager::exists(EntityId id) const {
    return index_.contains(id);
}

std::size_t EntityManager::index_of(EntityId id) const {
    const auto entry = index_.find(id);
    if (entry == index_.end()) {
        throw std::out_of_range("unknown entity ID");
    }
    return entry->second;
}

Entity EntityManager::get(EntityId id) const {
    return ordered_[index_of(id)];
}

void EntityManager::set_attitude(EntityId id, const Eigen::Vector3d& radians) {
    ordered_[index_of(id)].set_attitude(radians);
}

std::vector<EntityStateRecord> EntityManager::dynamic_states() const {
    std::vector<EntityStateRecord> states;
    states.reserve(ordered_.size());
    for (const auto& entity : ordered_) {
        states.push_back({entity.id, entity.position, entity.velocity, entity.attitude()});
    }
    return states;
}

void EntityManager::advance_motion(double dt) {
    for (auto& entity : ordered_) {
        MotionModel::step(entity, dt);
    }
}

}  // namespace sim
