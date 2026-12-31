#pragma once

#include "core/simulation_scheduler.h"

#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace sim {

class SimulationRunner {
public:
    enum class State { Stopped, Running, Paused };

    explicit SimulationRunner(Scene scene);
    ~SimulationRunner();

    void start();
    void pause();
    void resume();
    void step();   // Only when paused or stopped.
    void reset();  // Returns to tick zero and pauses an active worker.
    void stop();
    void set_time_scale(double scale);

    // Callbacks run inside a complete tick. Use their World argument for edits.
    EventId schedule_once(Tick delay, EventCallback callback,
                          EventPriority priority = EventPriority::Normal);
    EventId schedule_periodic(Tick period, EventCallback callback,
                              EventPriority priority = EventPriority::Normal);
    bool cancel_event(EventId id);
    [[nodiscard]] std::size_t pending_event_count() const;

    // Each operation takes effect between complete physics steps.
    EntityId create_entity(Entity entity);
    void set_entity_attitude(EntityId id, const Eigen::Vector3d& radians);
    bool remove_entity(EntityId id);
    void clear_entities();
    [[nodiscard]] bool has_entity(EntityId id) const;
    [[nodiscard]] std::size_t entity_count() const;
    [[nodiscard]] Entity entity(EntityId id) const;

    [[nodiscard]] double time_scale() const;
    [[nodiscard]] State state() const;
    [[nodiscard]] WorldSnapshot snapshot() const;
    [[nodiscard]] std::vector<SensorScan> latest_sensor_scans() const;
    [[nodiscard]] std::vector<ReceiverFrame> latest_receiver_frames() const;
    [[nodiscard]] std::filesystem::path recording_path() const;

private:
    void run();
    void advance_locked();
    [[nodiscard]] std::unique_lock<std::mutex> lock_control(std::mutex& mutex) const;

    // Serialize thread creation and joining separately from physics and snapshots.
    std::mutex lifecycle_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    State state_ = State::Stopped;
    std::exception_ptr worker_error_;
    SimulationScheduler scheduler_;
    World world_;
    std::jthread worker_;
};

}  // namespace sim
