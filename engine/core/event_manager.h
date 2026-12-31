#pragma once

#include <compare>
#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>

namespace sim {

class World;
using Tick = std::int64_t;
using EventId = std::uint64_t;
using EventCallback = std::function<void(World&, EventId)>;

// Physical devices tick on the same integer grid as the world.
[[nodiscard]] Tick period_ticks(double seconds, double dt);

// Lower values run first, after the physics update for the due tick.
enum class EventPriority : int {
    Channel = 10,
    Sensor = 20,
    Belief = 30,
    Decision = 40,
    Normal = 50
};

// One queue per World. Only World advances time or dispatches callbacks.
class EventManager {
public:
    EventManager() = default;
    EventManager(const EventManager&) = delete;
    EventManager& operator=(const EventManager&) = delete;

    EventId schedule_once(Tick now, Tick delay, EventCallback callback,
                          EventPriority priority = EventPriority::Normal);
    EventId schedule_periodic(Tick now, Tick period, EventCallback callback,
                              EventPriority priority = EventPriority::Normal);
    bool cancel(EventId id);
    [[nodiscard]] std::size_t size() const { return index_.size(); }

private:
    friend class World;
    struct Key {
        Tick due;
        EventPriority priority;
        EventId id;
        auto operator<=>(const Key&) const = default;
    };
    struct Event {
        Tick period;  // Zero for one-shot events.
        EventCallback callback;
    };
    using Queue = std::map<Key, Event>;

    EventId schedule(Tick now, Tick delay, Tick period, EventCallback callback,
                     EventPriority priority);
    void dispatch(World& world);
    void reset();
    void check_idle() const;
    void check_ready() const;

    Queue queue_;
    std::unordered_map<EventId, Queue::iterator> index_;
    EventId next_id_ = 1;
    bool dispatching_ = false;
    bool failed_ = false;
};

}  // namespace sim
