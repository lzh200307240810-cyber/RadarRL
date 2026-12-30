#pragma once

#include "core/scene.h"

#include <filesystem>
#include <iosfwd>

namespace sim {

class SceneLoader {
public:
    // Invalid input raises std::runtime_error with the scene path and reason.
    [[nodiscard]] static Scene load(const std::filesystem::path& path);
    [[nodiscard]] static Scene load(std::istream& input);
};

}  // namespace sim
