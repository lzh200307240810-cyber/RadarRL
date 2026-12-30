#include "core/simulation_scheduler.h"

#include <cmath>
#include <stdexcept>

namespace sim {

using Seconds = std::chrono::duration<double>;

SimulationScheduler::SimulationScheduler(double dt) : dt_(dt) {
    set_time_scale(1.0, 0, Clock::now());
}

void SimulationScheduler::rebase(Tick tick, TimePoint now) {
    origin_tick_ = tick;
    origin_ = now;
}

void SimulationScheduler::set_time_scale(double scale, Tick tick, TimePoint now) {
    if (!std::isfinite(scale) || scale <= 0) {
        throw std::invalid_argument("time scale must be finite and positive");
    }
    const double period = dt_ / scale;
    if (!std::isfinite(period) || period < Seconds(Clock::duration{1}).count() ||
        period >= Seconds(Clock::duration::max()).count()) {
        throw std::invalid_argument("unrepresentable step duration");
    }
    if (scale != scale_) {
        scale_ = scale;
        rebase(tick, now);
    }
}

SimulationScheduler::TimePoint SimulationScheduler::next_deadline(Tick completed) const {
    // Derive each deadline from the same origin, so late wakeups do not add drift.
    const double ticks = static_cast<double>(completed - origin_tick_) + 1.0;
    const Seconds offset(ticks * (dt_ / scale_));
    if (offset >= Seconds(TimePoint::max() - origin_)) {
        return TimePoint::max();
    }
    return origin_ + std::chrono::round<Clock::duration>(offset);
}

}  // namespace sim
