#include "core/simulation_runner.h"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace sim {

using Clock = SimulationScheduler::Clock;

namespace {
// A callback already owns its runner's lock, including during a manual step.
thread_local const SimulationRunner* active_runner = nullptr;
}

std::unique_lock<std::mutex> SimulationRunner::lock_control(std::mutex& mutex) const {
    if (active_runner == this) {
        throw std::logic_error("use the callback's World instead of re-entering its runner");
    }
    return std::unique_lock(mutex);
}

void SimulationRunner::advance_locked() {
    const auto previous = std::exchange(active_runner, this);
    try {
        world_.advance();
    } catch (...) {
        active_runner = previous;
        throw;
    }
    active_runner = previous;
}

SimulationRunner::SimulationRunner(Scene scene)
    : scheduler_(scene.dt), world_(std::move(scene)) {}

SimulationRunner::~SimulationRunner() {
    try {
        stop();
    } catch (const std::exception& error) {
        std::cerr << "Simulation stopped with error: " << error.what() << '\n';
    } catch (...) {
        std::cerr << "Simulation stopped with an unknown worker error\n";
    }
}

void SimulationRunner::start() {
    auto lifecycle = lock_control(lifecycle_);
    auto lock = lock_control(mutex_);
    if (worker_.joinable()) return;
    worker_ = std::jthread([this] { run(); });
    scheduler_.rebase(world_.tick(), Clock::now());
    state_ = State::Running;
}

void SimulationRunner::stop() {
    auto lifecycle = lock_control(lifecycle_);
    if (worker_.joinable()) {
        {
            auto lock = lock_control(mutex_);
            state_ = State::Stopped;
        }
        changed_.notify_one();
        worker_.join();
    }
    auto lock = lock_control(mutex_);
    auto failure = std::exchange(worker_error_, nullptr);
    world_.finish_recording();
    if (failure) std::rethrow_exception(failure);
}

void SimulationRunner::pause() {
    auto lock = lock_control(mutex_);
    if (state_ == State::Running) {
        state_ = State::Paused;
        changed_.notify_one();
    }
}

void SimulationRunner::resume() {
    auto lock = lock_control(mutex_);
    if (state_ == State::Paused) {
        scheduler_.rebase(world_.tick(), Clock::now());
        state_ = State::Running;
        changed_.notify_one();
    }
}

void SimulationRunner::step() {
    auto lock = lock_control(mutex_);
    if (state_ == State::Running) {
        throw std::logic_error("pause before stepping");
    }
    advance_locked();
}

void SimulationRunner::reset() {
    auto lock = lock_control(mutex_);
    world_.reset();
    if (state_ == State::Running) state_ = State::Paused;
    changed_.notify_one();
}

void SimulationRunner::set_time_scale(double scale) {
    auto lock = lock_control(mutex_);
    scheduler_.set_time_scale(scale, world_.tick(), Clock::now());
    changed_.notify_one();
}

EventId SimulationRunner::schedule_once(Tick delay, EventCallback callback, EventPriority priority) {
    auto lock = lock_control(mutex_);
    return world_.schedule_once(delay, std::move(callback), priority);
}

EventId SimulationRunner::schedule_periodic(Tick period, EventCallback callback,
                                             EventPriority priority) {
    auto lock = lock_control(mutex_);
    return world_.schedule_periodic(period, std::move(callback), priority);
}

bool SimulationRunner::cancel_event(EventId id) {
    auto lock = lock_control(mutex_);
    return world_.cancel_event(id);
}

std::size_t SimulationRunner::pending_event_count() const {
    auto lock = lock_control(mutex_);
    return world_.pending_event_count();
}

EntityId SimulationRunner::create_entity(Entity entity) {
    auto lock = lock_control(mutex_);
    return world_.create_entity(std::move(entity));
}

void SimulationRunner::set_entity_attitude(EntityId id, const Eigen::Vector3d& radians) {
    auto lock = lock_control(mutex_);
    world_.set_entity_attitude(id, radians);
}

bool SimulationRunner::remove_entity(EntityId id) {
    auto lock = lock_control(mutex_);
    return world_.remove_entity(id);
}

void SimulationRunner::clear_entities() {
    auto lock = lock_control(mutex_);
    world_.clear_entities();
}

bool SimulationRunner::has_entity(EntityId id) const {
    auto lock = lock_control(mutex_);
    return world_.has_entity(id);
}

std::size_t SimulationRunner::entity_count() const {
    auto lock = lock_control(mutex_);
    return world_.entity_count();
}

Entity SimulationRunner::entity(EntityId id) const {
    auto lock = lock_control(mutex_);
    return world_.entity(id);
}

double SimulationRunner::time_scale() const {
    auto lock = lock_control(mutex_);
    return scheduler_.time_scale();
}

SimulationRunner::State SimulationRunner::state() const {
    auto lock = lock_control(mutex_);
    return state_;
}

WorldSnapshot SimulationRunner::snapshot() const {
    auto lock = lock_control(mutex_);
    if (worker_error_) std::rethrow_exception(worker_error_);
    return world_.snapshot();
}

std::vector<SensorScan> SimulationRunner::latest_sensor_scans() const {
    auto lock = lock_control(mutex_);
    if (worker_error_) std::rethrow_exception(worker_error_);
    return world_.latest_sensor_scans();
}

std::vector<ReceiverFrame> SimulationRunner::latest_receiver_frames() const {
    auto lock = lock_control(mutex_);
    if (worker_error_) std::rethrow_exception(worker_error_);
    return world_.latest_receiver_frames();
}

std::filesystem::path SimulationRunner::recording_path() const {
    auto lock = lock_control(mutex_);
    return world_.recording_path();
}

void SimulationRunner::run() {
    std::unique_lock lock(mutex_);
    while (state_ != State::Stopped) {
        if (state_ == State::Paused) {
            changed_.wait(lock, [this] { return state_ != State::Paused; });
            continue;
        }
        const auto deadline = scheduler_.next_deadline(world_.tick());
        if (Clock::now() < deadline) {
            // Every notification can invalidate the deadline or pause the world.
            changed_.wait_until(lock, deadline);
            continue;
        }
        try {
            advance_locked();
        } catch (...) {
            worker_error_ = std::current_exception();
            state_ = State::Stopped;
            return;
        }
        // Allow control requests and snapshots between ticks, even when behind.
        lock.unlock();
        std::this_thread::yield();
        lock.lock();
    }
}

}  // namespace sim
