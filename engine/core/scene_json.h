#pragma once

#include "core/scene.h"

#include <nlohmann/json.hpp>

// Internal codec shared by scene loading, recording and replay.
namespace sim::detail {

using Json = nlohmann::json;
Json vector_json(const Eigen::Vector3d& v);
Json entity_json(const Entity& entity);
Json entities_json(const std::vector<Entity>& entities);
Eigen::Vector3d read_vector(const Json& value, const std::string& field);
Entity read_entity(const Json& item);
Scene parse_scene(const Json& root, bool archived = false);

}  // namespace sim::detail
