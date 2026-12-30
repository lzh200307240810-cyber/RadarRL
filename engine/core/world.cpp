#include "core/world.h"
#include "recording/simulation_recorder.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sim {

SimulationClock::SimulationClock(double dt, Tick tick) : tick_(tick), dt_(dt) {
    if (tick < 0) throw std::invalid_argument("negative clock tick");
    if (!std::isfinite(dt) || dt <= 0) {
        throw std::invalid_argument("dt must be finite and positive");
    }
}

void SimulationClock::step() {
    if (tick_ == std::numeric_limits<Tick>::max()) {
        throw std::overflow_error("simulation tick overflow");
    }
    ++tick_;
}

World::World(Scene scene)
    : initial_(std::move(scene)), clock_(initial_.dt), entities_(initial_.entities),
      sensors_(entities_, events_, clock_.dt()) {
    sensors_.reset();
    if (initial_.recording.enabled) {
        recorder_ = std::make_unique<SimulationRecorder>(initial_);
        initial_.recording.output = recorder_->path();
    }
}

World::~World() {
    try {
        finish_recording();
    } catch (const std::exception& error) {
        std::cerr << "Recording failed: " << error.what() << '\n';
    }
}

std::filesystem::path World::recording_path() const {
    return initial_.recording.enabled ? initial_.recording.output : std::filesystem::path{};
}

void World::finish_recording() {
    events_.check_idle();
    if (!recorder_) return;
    auto recorder = std::move(recorder_);
    recorder->sample(tick(), entities_, true);
    recorder->close();
}

void World::reset(std::optional<std::uint64_t> seed) {
    events_.check_idle();
    if (recorder_ && seed && *seed != initial_.seed) {
        throw std::invalid_argument("a recording must use the same seed for all episodes");
    }
    EntityManager restored(initial_.entities);
    if (recorder_) recorder_->sample(tick(), entities_, true);
    events_.reset();
    if (seed) initial_.seed = *seed;
    entities_ = std::move(restored);
    clock_ = SimulationClock(initial_.dt);
    sensors_.reset();
    ++episode_id_;
}

void World::advance(Tick ticks) {
    advance_impl(ticks, std::nullopt);
}

ObservationBuffer World::advance_with_observations(Tick ticks, ObservationOptions options) {
    advance_impl(ticks, options);
    return std::move(sensors_.observations_);
}

void World::advance_impl(Tick ticks, std::optional<ObservationOptions> options) {
    events_.check_idle();
    events_.check_ready();
    if (ticks < 0) {
        throw std::invalid_argument("tick count must be nonnegative");
    }
    sensors_.begin_interval(options);
    const bool capture_truth = options && options->capture_truth;
    if (capture_truth && tick() == 0 && ticks > 0) sensors_.record_mode_changes(0);
    for (Tick i = 0; i < ticks; ++i) {
        // Seal this tick only after all its edits, just before the next step.
        if (recorder_) recorder_->sample(tick(), entities_);
        clock_.step();
        entities_.advance_motion(clock_.dt());
        if (capture_truth) sensors_.record_mode_changes(tick());
        events_.dispatch(*this);
    }
}

EventId World::schedule_once(Tick delay, EventCallback callback, EventPriority priority) {
    return events_.schedule_once(tick(), delay, std::move(callback), priority);
}

EventId World::schedule_periodic(Tick period, EventCallback callback, EventPriority priority) {
    return events_.schedule_periodic(tick(), period, std::move(callback), priority);
}

EntityId World::create_entity(Entity entity) {
    const auto id = entities_.create(std::move(entity));
    try {
        sensors_.attach(id, tick());
    } catch (...) {
        sensors_.detach(id);
        entities_.remove(id);
        throw;
    }
    if (recorder_) recorder_->record_edit(tick(), entities_.get(id));
    return id;
}

void World::set_entity_attitude(EntityId id, const Eigen::Vector3d& radians) {
    entities_.set_attitude(id, radians);
    if (recorder_) recorder_->record_edit(tick(), SetAttitude{id, radians});
}

bool World::remove_entity(EntityId id) {
    if (!entities_.remove(id)) return false;
    sensors_.detach(id);
    if (recorder_) recorder_->record_edit(tick(), RemoveEntity{id});
    return true;
}

void World::clear_entities() {
    sensors_.clear();
    entities_.clear();
    if (recorder_) recorder_->record_edit(tick(), ClearEntities{});
}

bool World::has_entity(EntityId id) const {
    return entities_.exists(id);
}

std::size_t World::entity_count() const {
    return entities_.count();
}

Entity World::entity(EntityId id) const {
    return entities_.get(id);
}

WorldSnapshot World::snapshot() const {
    return {tick(), time(), entities_.snapshot()};
}

std::vector<SensorScan> World::latest_sensor_scans() const {
    return sensors_.latest_scans();
}

}  // namespace sim
