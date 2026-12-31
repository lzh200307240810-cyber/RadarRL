#pragma once

#include "sensors/sensor.h"

#include <list>
#include <memory>
#include <optional>

namespace sim {

class EntityManager;

class SensorSystem {
public:
    SensorSystem(const EntityManager& entities, EventManager& events, double dt);
    ~SensorSystem();
    SensorSystem(const SensorSystem&) = delete;
    SensorSystem& operator=(const SensorSystem&) = delete;

    void reset();
    void attach(EntityId platform, Tick now);
    void detach(EntityId platform);
    void clear();
    [[nodiscard]] std::vector<SensorScan> latest_scans() const;

private:
    friend class World;
    void begin_interval(std::optional<ObservationOptions> options);
    void record_mode_changes(Tick tick);

    struct Registration {
        EntityId platform;
        SensorId sensor;
        EventId event;
        std::unique_ptr<Sensor> model;
        std::optional<SensorScan> latest;
        std::optional<PlanarArray> array;
    };

    const EntityManager& entities_;
    EventManager& events_;
    double dt_;
    std::optional<ObservationOptions> options_;
    ObservationBuffer observations_;
    // Callbacks keep a stable registration while other platforms enter or leave.
    std::list<Registration> active_;
};

}  // namespace sim
