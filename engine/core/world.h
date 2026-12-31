#pragma once

#include "core/event_manager.h"
#include "core/scene.h"
#include "devices/device_system.h"
#include "entities/entity_manager.h"
#include "sensors/sensor_system.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sim {

class SimulationRecorder;

class SimulationClock {
public:
    explicit SimulationClock(double dt, Tick tick = 0);
    Tick tick() const { return tick_; }
    double dt() const { return dt_; }
    double time() const { return static_cast<double>(tick_) * dt_; }
    void step();

private:
    Tick tick_ = 0;
    double dt_;
};

struct WorldSnapshot {
    const Tick tick;
    const double time;
    const std::vector<Entity> entities;
};

class World {
public:
    explicit World(Scene scene);
    ~World();
    void reset(std::optional<std::uint64_t> seed = std::nullopt);
    void advance(Tick ticks = 1);
    // Collect every configured sensor opportunity in (tick(), tick() + ticks].
    [[nodiscard]] ObservationBuffer advance_with_observations(
        Tick ticks, ObservationOptions options = {});
    [[nodiscard]] std::filesystem::path recording_path() const;
    void finish_recording();

    // Relative to the current tick. A periodic event first fires after one period.
    EventId schedule_once(Tick delay, EventCallback callback,
                          EventPriority priority = EventPriority::Normal);
    EventId schedule_periodic(Tick period, EventCallback callback,
                              EventPriority priority = EventPriority::Normal);
    bool cancel_event(EventId id) { return events_.cancel(id); }
    [[nodiscard]] std::size_t pending_event_count() const { return events_.size(); }

    // Runtime edits affect the current world only. reset() reloads the initial scene.
    EntityId create_entity(Entity entity);
    void set_entity_attitude(EntityId id, const Eigen::Vector3d& radians);
    bool remove_entity(EntityId id);
    void clear_entities();
    [[nodiscard]] bool has_entity(EntityId id) const;
    [[nodiscard]] std::size_t entity_count() const;

    // Return owned values so callers can keep them across advance() and reset().
    [[nodiscard]] Entity entity(EntityId id) const;
    [[nodiscard]] WorldSnapshot snapshot() const;
    [[nodiscard]] std::vector<SensorScan> latest_sensor_scans() const;
    [[nodiscard]] std::vector<ReceiverFrame> latest_receiver_frames() const;
    Tick tick() const { return clock_.tick(); }
    double dt() const { return clock_.dt(); }
    std::uint64_t seed() const { return initial_.seed; }
    std::uint64_t episode_id() const { return episode_id_; }
    double time() const { return clock_.time(); }

private:
    friend class SimulationReplay;
    void advance_impl(Tick ticks, std::optional<ObservationOptions> options);
    std::uint64_t episode_id_ = 0;
    Scene initial_;
    SimulationClock clock_;
    EntityManager entities_;
    EventManager events_;
    SensorSystem sensors_;
    DeviceSystem devices_;
    std::unique_ptr<SimulationRecorder> recorder_;
};

}  // namespace sim
