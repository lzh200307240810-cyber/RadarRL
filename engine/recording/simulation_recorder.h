#pragma once

#include "core/scene.h"
#include "entities/entity_manager.h"

#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <variant>

namespace sim {

struct RecordingFrame {
    std::int64_t episode_id;
    std::int64_t tick;
    bool ends_episode;
    std::int64_t last_sequence;
    std::optional<std::vector<EntityStateRecord>> states;
    std::optional<std::vector<Entity>> checkpoint;
};

struct RemoveEntity { EntityId id; };
struct SetAttitude { EntityId id; Eigen::Vector3d radians; };
struct ClearEntities {};
using WorldEdit = std::variant<Entity, RemoveEntity, SetAttitude, ClearEntities>;

struct RecordingEvent {
    std::int64_t episode_id;
    std::int64_t tick;
    std::int64_t sequence;
    WorldEdit edit;
};

using RecordingEntry = std::variant<RecordingFrame, RecordingEvent>;

// One producer (the world) and one SQLite writer. The writer never locks the world.
class SimulationRecorder {
public:
    explicit SimulationRecorder(const Scene& scene);
    ~SimulationRecorder();

    void sample(std::int64_t tick, const EntityManager& entities, bool ends_episode = false);
    void record_edit(std::int64_t tick, WorldEdit edit);
    void close();
    const std::filesystem::path& path() const { return path_; }

private:
    void write_loop(const Scene& scene);
    void enqueue(RecordingEntry entry);
    bool take_batch(std::deque<RecordingEntry>& batch);

    const std::filesystem::path path_;
    const std::int64_t interval_;
    const std::int64_t checkpoint_interval_;
    const std::size_t capacity_;
    std::int64_t episode_id_ = 0;
    std::int64_t sequence_ = 0;

    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<RecordingEntry> pending_;
    bool ready_ = false;
    bool closing_ = false;
    std::exception_ptr failure_;
    std::jthread writer_;
};

}  // namespace sim
