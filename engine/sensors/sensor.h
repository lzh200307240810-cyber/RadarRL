#pragma once

#include "core/event_manager.h"
#include "devices/device_schedule.h"
#include "devices/receiver_frame.h"
#include "entities/entity.h"
#include "signals/iq_block.h"

#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace sim {

// A return carries no target identity or world coordinates.
struct PolarMeasurement {
    double range_m;
    double azimuth_rad;
    double elevation_rad;
    std::optional<std::size_t> signal_class;
    bool signal_sampled = false;
    IqBlock iq;  // Empty for legacy receivers. I/Q never carries a class.
    std::optional<double> radial_velocity_mps;  // Positive receding.
    std::optional<double> measured_doppler_hz;
    std::optional<double> snr_db;  // Post-processing peak relative to the local noise estimate.
    bool operator==(const PolarMeasurement&) const = default;
};

struct RadarBurst {
    PulseDopplerConfig config;
    IqBlock iq;  // Receive element x slow time x fast time
    BeamPointing pointing{};
    bool operator==(const RadarBurst&) const = default;
};

struct SensorScan {
    Tick tick;
    double time;
    EntityId platform_id;
    SensorId sensor_id;
    std::vector<PolarMeasurement> measurements;
    Eigen::Vector3d origin_m = Eigen::Vector3d::Zero();
    Eigen::Matrix3d sensor_to_enu = Eigen::Matrix3d::Identity();
    // Frames and snapshots share one immutable cube, including across world resets.
    std::shared_ptr<const RadarBurst> radar_burst;
    std::optional<RadarBeam> beam;

    bool operator==(const SensorScan& other) const {
        return tick == other.tick && time == other.time && platform_id == other.platform_id &&
               sensor_id == other.sensor_id && measurements == other.measurements &&
               origin_m == other.origin_m && sensor_to_enu == other.sensor_to_enu &&
               beam == other.beam && (radar_burst == other.radar_burst ||
                (radar_burst && other.radar_burst && *radar_burst == *other.radar_burst));
    }
};

// One scheduled opportunity. An intentionally skipped sample has no returns.
struct ObservationFrame {
    std::uint64_t episode_id;
    Tick tick;
    double time;
    EntityId platform_id;
    SensorId sensor_id;
    bool sampled;
    std::vector<PolarMeasurement> measurements;
    EventId event_id;  // Original registration order for the event timeline.
    Eigen::Vector3d origin_m = Eigen::Vector3d::Zero();
    Eigen::Matrix3d sensor_to_enu = Eigen::Matrix3d::Identity();
    Eigen::Vector3d platform_velocity_mps = Eigen::Vector3d::Zero();
    std::shared_ptr<const RadarBurst> radar_burst;
    std::optional<double> velocity_period_mps;
    std::optional<RadarBeam> beam;
};

// Evaluation only. Null means clutter in the geometric model or an unattributed spectral peak.
using MeasurementSources = std::vector<std::optional<EntityId>>;

struct TruthFrame {
    std::uint64_t episode_id;
    Tick tick;
    double time;
    EntityId platform_id;
    SensorId sensor_id;
    std::vector<Entity> entities;
    MeasurementSources source_ids;
    bool source_ids_available = true;
};

struct ObservationOptions {
    bool sample = true;
    bool capture_truth = false;
    // Without a schedule, sample controls all radars and receivers run continuously.
    std::optional<DeviceSchedule> schedule = std::nullopt;
    // One local pointing per selected panel, valid only for this interval.
    std::map<DeviceKey, BeamPointing> beams;

    bool samples_radar(EntityId platform, SensorId sensor) const {
        return schedule ? schedule->radars.contains({platform, sensor}) : sample;
    }
};

struct ModeEvent {
    Tick tick;
    EntityId entity_id;
    std::string mode;
};

struct ObservationBuffer {
    std::vector<ObservationFrame> frames;
    std::vector<TruthFrame> truth;
    std::vector<ModeEvent> mode_changes;
    std::vector<ReceiverFrame> receiver_frames;
};

class Sensor {
public:
    virtual ~Sensor() = default;
    [[nodiscard]] virtual SensorScan sample(const Entity& platform,
                                            std::span<const Entity> entities,
                                            Tick tick, double time, std::uint64_t seed = 0,
                                            MeasurementSources* sources = nullptr,
                                            BeamPointing pointing = {}) const = 0;
};

}  // namespace sim
