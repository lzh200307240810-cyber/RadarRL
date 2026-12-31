#include "core/event_manager.h"
#include "core/world.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sim {

Tick period_ticks(double seconds, double dt) {
    const double ratio = seconds / dt;
    const double ticks = std::round(ratio);
    const double tolerance = 8 * std::numeric_limits<double>::epsilon() * ticks;
    if (!std::isfinite(ratio) || ticks < 1 ||
        ticks >= static_cast<double>(std::numeric_limits<Tick>::max()) ||
        std::abs(ticks - ratio) > tolerance) {
        throw std::invalid_argument("update_period_s must be a positive integer multiple of dt");
    }
    return static_cast<Tick>(ticks);
}

EventId EventManager::schedule_once(Tick now, Tick delay, EventCallback callback,
                                    EventPriority priority) {
    return schedule(now, delay, 0, std::move(callback), priority);
}

EventId EventManager::schedule_periodic(Tick now, Tick period, EventCallback callback,
                                        EventPriority priority) {
    return schedule(now, period, period, std::move(callback), priority);
}

EventId EventManager::schedule(Tick now, Tick delay, Tick period, EventCallback callback,
                               EventPriority priority) {
    check_ready();
    if (now < 0 || delay <= 0 || !callback) {
        throw std::invalid_argument("expected a positive tick delay and a callback");
    }
    if (delay > std::numeric_limits<Tick>::max() - now || next_id_ == 0) {
        throw std::overflow_error("event deadline or ID overflow");
    }
    const auto id = next_id_++;
    auto position = queue_.emplace(Key{now + delay, priority, id},
                                   Event{period, std::move(callback)}).first;
    try {
        index_.emplace(id, position);
    } catch (...) {
        queue_.erase(position);
        throw;
    }
    return id;
}

bool EventManager::cancel(EventId id) {
    const auto found = index_.find(id);
    if (found == index_.end()) return false;
    // A running periodic callback owns its extracted node until it returns.
    if (found->second != queue_.end()) queue_.erase(found->second);
    index_.erase(found);
    return true;
}

void EventManager::check_idle() const {
    if (dispatching_) throw std::logic_error("cannot control World from an event callback");
}

void EventManager::check_ready() const {
    if (failed_) throw std::logic_error("reset World after an event callback failure");
}

void EventManager::reset() {
    index_.clear();
    queue_.clear();
    failed_ = false;
    // Never recycle IDs: callers can still hold handles from an earlier episode.
}

void EventManager::dispatch(World& world) {
    const Tick now = world.tick();
    while (!queue_.empty() && queue_.begin()->first.due == now) {
        auto node = queue_.extract(queue_.begin());
        const auto id = node.key().id;
        const auto period = node.mapped().period;
        const bool repeats = period > 0 && period <= std::numeric_limits<Tick>::max() - now;
        if (repeats) index_.at(id) = queue_.end();
        else index_.erase(id);

        dispatching_ = true;
        try {
            node.mapped().callback(world, id);
        } catch (...) {
            dispatching_ = false;
            failed_ = true;
            index_.erase(id);
            throw;
        }
        dispatching_ = false;
        // The callback may have cancelled itself or changed the index.
        if (repeats && index_.contains(id)) {
            node.key().due += period;
            index_.at(id) = queue_.insert(std::move(node)).position;
        }
    }
}

}  // namespace sim
