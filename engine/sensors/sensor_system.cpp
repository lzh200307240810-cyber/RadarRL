#include "sensors/sensor_system.h"

#include "core/world.h"
#include "sensors/radar_sensor.h"

#include <algorithm>
#include <utility>

namespace sim {

SensorSystem::SensorSystem(const EntityManager& entities, EventManager& events, double dt)
    : entities_(entities), events_(events), dt_(dt) {}

SensorSystem::~SensorSystem() {
    clear();
}

void SensorSystem::reset() {
    clear();
    begin_interval(std::nullopt);
    for (const auto& entity : entities_.ordered_) attach(entity.id, 0);
}

void SensorSystem::begin_interval(std::optional<ObservationOptions> options) {
    options_ = std::move(options);
    observations_ = {};
}

// Truth changes belong to the simulation clock, even without a receiver or a scan.
void SensorSystem::record_mode_changes(Tick tick) {
    for (const auto& entity : entities_.ordered_) {
        const auto& modes = entity.emitter_modes;
        if (modes.empty()) continue;
        const auto change = std::ranges::lower_bound(modes, tick, {}, &ModeChange::tick);
        if (change != modes.end() && change->tick == tick) {
            observations_.mode_changes.push_back({tick, entity.id, change->mode});
        }
    }
}

void SensorSystem::attach(EntityId platform, Tick now) {
    const auto& host = entities_.ordered_[entities_.index_of(platform)];
    for (const auto& mount : host.sensors()) {
        if (!mount.enabled || mount.type != "radar") continue;
        const Tick period = period_ticks(mount.update_period_s, dt_);
        const auto& pd = mount.radar.pulse_doppler;
        const std::optional<double> velocity_period = pd
            ? std::optional<double>{299792458.0 * pd->prf_hz / (2 * pd->carrier_hz)}
            : std::nullopt;
        // Align to episode tick zero, even after loading a non-aligned checkpoint.
        const Tick previous = now - now % period;
        auto& entry = active_.emplace_back(Registration{
            platform, mount.id, 0, std::make_unique<RadarSensor>(mount), std::nullopt,
            pd ? pd->array : std::nullopt});
        entry.event = events_.schedule_periodic(previous, period, [this, &entry, velocity_period](World& world, EventId id) {
            const bool sample = !options_ || options_->samples_radar(entry.platform, entry.sensor);
            MeasurementSources* sources = nullptr;
            if (options_ && options_->capture_truth) {
                auto& truth = observations_.truth.emplace_back(TruthFrame{
                    world.episode_id(), world.tick(), world.time(), entry.platform,
                    entry.sensor, entities_.snapshot(), {}});
                sources = &truth.source_ids;
                truth.source_ids_available = !velocity_period.has_value();
            }
            if (sample) {
                BeamPointing pointing{};
                if (options_) {
                    const auto it = options_->beams.find({entry.platform, entry.sensor});
                    if (it != options_->beams.end()) pointing = it->second;
                }
                const auto& host = entities_.ordered_[entities_.index_of(entry.platform)];
                entry.latest = entry.model->sample(host, entities_.ordered_, world.tick(),
                                                   world.time(), world.seed(), sources, pointing);
            }
            if (options_) {
                auto& frame = observations_.frames.emplace_back(ObservationFrame{
                    world.episode_id(), world.tick(), world.time(), entry.platform,
                    entry.sensor, sample, {}, id});
                if (sample) {
                    frame.measurements = entry.latest->measurements;
                    frame.origin_m = entry.latest->origin_m;
                    frame.sensor_to_enu = entry.latest->sensor_to_enu;
                    frame.platform_velocity_mps =
                        entities_.ordered_[entities_.index_of(entry.platform)].velocity;
                    frame.radar_burst = entry.latest->radar_burst;
                    frame.beam = entry.latest->beam;
                    frame.velocity_period_mps = velocity_period;
                }
            }
        }, EventPriority::Sensor);
    }
}

void SensorSystem::detach(EntityId platform) {
    active_.remove_if([&](const Registration& entry) {
        if (entry.platform != platform) return false;
        events_.cancel(entry.event);
        return true;
    });
}

void SensorSystem::clear() {
    for (const auto& entry : active_) events_.cancel(entry.event);
    active_.clear();
}

std::vector<SensorScan> SensorSystem::latest_scans() const {
    std::vector<SensorScan> result;
    for (const auto& entry : active_) {
        if (entry.latest) result.push_back(*entry.latest);
    }
    return result;
}

}  // namespace sim
