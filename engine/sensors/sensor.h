#pragma once

#include "core/event_manager.h"
#include "entities/entity.h"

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
    bool operator==(const PolarMeasurement&) const = default;
};

struct SensorScan {
    Tick tick;
    double time;
    EntityId platform_id;
    SensorId sensor_id;
    std::vector<PolarMeasurement> measurements;
    Eigen::Vector3d origin_m = Eigen::Vector3d::Zero();
    Eigen::Matrix3d sensor_to_enu = Eigen::Matrix3d::Identity();
    bool operator==(const SensorScan&) const = default;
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
};

// Evaluation only. Source IDs follow the shuffled measurements, with null for clutter.
using MeasurementSources = std::vector<std::optional<EntityId>>;

struct TruthFrame {
    std::uint64_t episode_id;
    Tick tick;
    double time;
    EntityId platform_id;
    SensorId sensor_id;
    std::vector<Entity> entities;
    MeasurementSources source_ids;
};

struct ObservationOptions {
    bool sample = true;
    bool capture_truth = false;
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
};

class Sensor {
public:
    virtual ~Sensor() = default;
    [[nodiscard]] virtual SensorScan sample(const Entity& platform,
                                            std::span<const Entity> entities,
                                            Tick tick, double time, std::uint64_t seed = 0,
                                            MeasurementSources* sources = nullptr) const = 0;
};

}  // namespace sim
