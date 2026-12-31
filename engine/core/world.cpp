#include "core/world.h"
#include "recording/simulation_recorder.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace sim {
namespace {

void validate_selection(const DeviceSelection& requested, const auto& registrations,
                        auto key_of, const char* kind) {
    for (const auto& key : requested) {
        if (std::ranges::find(registrations, key, key_of) == registrations.end()) {
            throw std::invalid_argument(std::string("unknown or disabled ") + kind + " (" +
                                        std::to_string(key.first) + ", " +
                                        std::to_string(key.second) + ")");
        }
    }
}

}  // namespace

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
      sensors_(entities_, events_, clock_.dt()), devices_(entities_, events_, clock_.dt()) {
    sensors_.reset();
    devices_.reset();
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
    devices_.reset();
    ++episode_id_;
}

void World::advance(Tick ticks) {
    advance_impl(ticks, std::nullopt);
}

ObservationBuffer World::advance_with_observations(Tick ticks, ObservationOptions options) {
    advance_impl(ticks, std::move(options));
    auto result = std::move(sensors_.observations_);
    result.receiver_frames = std::move(devices_.frames_);
    return result;
}

void World::advance_impl(Tick ticks, std::optional<ObservationOptions> options) {
    events_.check_idle();
    events_.check_ready();
    if (ticks < 0) {
        throw std::invalid_argument("tick count must be nonnegative");
    }
    // Validate both lists before changing the clock, buffers or scheduler state.
    std::optional<DeviceSelection> receivers;
    if (options && options->schedule) {
        if (!options->sample) {
            throw std::invalid_argument("cannot combine a device schedule with sample=false");
        }
        auto& schedule = *options->schedule;
        validate_selection(schedule.radars, sensors_.active_, [](const auto& radar) {
            return DeviceKey{radar.platform, radar.sensor};
        }, "radar");
        validate_selection(schedule.receivers, devices_.receivers_, [](const auto& rx) {
            return DeviceKey{rx.platform, rx.mount.id};
        }, "receiver");
        receivers = std::move(schedule.receivers);
    }
    if (options) {
        for (const auto& [key, pointing] : options->beams) {
            const auto entry = std::ranges::find(sensors_.active_, key, [](const auto& radar) {
                return DeviceKey{radar.platform, radar.sensor};
            });
            if (entry == sensors_.active_.end() || !entry->array ||
                !options->samples_radar(key.first, key.second)) {
                throw std::invalid_argument("beam requires a selected, enabled planar array radar");
            }
            entry->array->validate_pointing(pointing);
        }
    }
    const bool capture_truth = options && options->capture_truth;
    devices_.begin_interval(options.has_value(), std::move(receivers));
    sensors_.begin_interval(std::move(options));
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
        devices_.attach(id, tick());
    } catch (...) {
        devices_.detach(id);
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
    devices_.detach(id);
    if (recorder_) recorder_->record_edit(tick(), RemoveEntity{id});
    return true;
}

void World::clear_entities() {
    sensors_.clear();
    devices_.clear();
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

std::vector<ReceiverFrame> World::latest_receiver_frames() const {
    return devices_.latest_frames();
}

}  // namespace sim
