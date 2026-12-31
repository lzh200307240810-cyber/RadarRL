#pragma once

#include "devices/device_schedule.h"
#include "devices/receiver_frame.h"

#include <list>
#include <optional>
#include <vector>

namespace sim {

class EntityManager;

// Mounted devices share the world clock, independently of radar scan requests.
class DeviceSystem {
public:
    DeviceSystem(const EntityManager& entities, EventManager& events, double dt);
    ~DeviceSystem();
    DeviceSystem(const DeviceSystem&) = delete;
    DeviceSystem& operator=(const DeviceSystem&) = delete;

    void reset();
    void attach(EntityId platform, Tick now);
    void detach(EntityId platform);
    void clear();
    [[nodiscard]] std::vector<ReceiverFrame> latest_frames() const;

private:
    friend class World;
    struct Tx {
        EntityId platform;
        TransmitterMount mount;
        EventId event = 0;
        std::optional<Transmission> signal;
    };
    struct Rx {
        EntityId platform;
        ReceiverMount mount;
        EventId event = 0;
        std::optional<ReceiverFrame> latest;
    };

    const Entity& host(EntityId id) const;
    void update(Tx& tx, Tick tick);
    void sample(Rx& rx, const World& world);
    void begin_interval(bool collect, std::optional<DeviceSelection> selected = std::nullopt);

    const EntityManager& entities_;
    EventManager& events_;
    double dt_;
    // Stable addresses for callbacks. Entity storage can move on runtime edits.
    std::list<Tx> transmitters_;
    std::list<Rx> receivers_;
    bool collect_ = false;
    std::optional<DeviceSelection> selected_;
    std::vector<ReceiverFrame> frames_;
};

}  // namespace sim
