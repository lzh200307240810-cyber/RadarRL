#pragma once

#include "entities/entity.h"

#include <set>
#include <utility>

namespace sim {

// An explicit allow-list for one advance. IDs are local to a platform and kind.
using DeviceKey = std::pair<EntityId, DeviceId>;
using DeviceSelection = std::set<DeviceKey>;

struct DeviceSchedule {
    DeviceSelection radars;
    DeviceSelection receivers;
};

}  // namespace sim
