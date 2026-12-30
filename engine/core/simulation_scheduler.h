#pragma once

#include "core/world.h"

#include <chrono>

namespace sim {

// Maps completed physics ticks to absolute deadlines on a monotonic clock.
class SimulationScheduler {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    explicit SimulationScheduler(double dt);
    void rebase(Tick tick, TimePoint now);
    void set_time_scale(double scale, Tick tick, TimePoint now);
    double time_scale() const { return scale_; }
    TimePoint next_deadline(Tick completed) const;

private:
    double dt_;
    double scale_ = 1.0;
    Tick origin_tick_ = 0;
    TimePoint origin_ = Clock::now();
};

}  // namespace sim
