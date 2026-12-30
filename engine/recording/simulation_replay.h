#pragma once

#include "core/world.h"

namespace sim {

struct ReplayReport {
    std::int64_t episodes = 0;
    Tick ticks = 0;
    std::int64_t events = 0;
    std::int64_t samples = 0;
    std::int64_t checkpoints = 0;
};

class SimulationReplay {
public:
    // Re-simulate from the original scene without trusting stored checkpoints.
    [[nodiscard]] static ReplayReport verify(const std::filesystem::path& path);

    // Return a detached world after all edits at target. reset() restores the initial scene.
    [[nodiscard]] static std::unique_ptr<World> restore(
        const std::filesystem::path& path, std::int64_t episode_id, Tick target);
};

}  // namespace sim
