#pragma once

#include "entities/entity.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace sim {

struct RecordingConfig {
    bool enabled = false;
    std::int64_t sample_every_ticks = 5;
    std::size_t queue_capacity = 256;
    std::filesystem::path output;  // Empty selects a new file under recordings/.
    std::int64_t checkpoint_every_ticks = 100;
};

struct Scene {
    double dt = 0.01;
    std::vector<Entity> entities;
    std::string name;
    std::string description;
    std::uint64_t seed = 0;
    RecordingConfig recording;
};

}  // namespace sim
