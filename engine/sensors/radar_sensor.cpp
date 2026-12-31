#include "sensors/radar_sensor.h"
#include "channel/baseband.h"
#include "sensors/pulse_doppler.h"
#include "physics/rotation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace sim {
namespace {

constexpr double pi = std::numbers::pi;

// Each draw sequence is local to one scan and purpose. Neither target iteration
// order nor the number of scans before a restored checkpoint affects the result.
enum class Stream : std::uint32_t { Target, Clutter, Signal, Background, Path, Thermal };

std::mt19937_64 generator(std::uint64_t seed, const SensorScan& scan, Stream stream,
                          EntityId target = 0) {
    using Word = std::uint32_t;
    const auto tick = stream == Stream::Path ? 0 : static_cast<std::uint64_t>(scan.tick);
    std::seed_seq key{
        Word(seed), Word(seed >> 32), Word(scan.platform_id), Word(scan.platform_id >> 32),
        Word(scan.sensor_id), Word(scan.sensor_id >> 32), Word(tick), Word(tick >> 32),
        Word(stream), Word(target), Word(target >> 32)
    };
    return std::mt19937_64(key);
}

PolarMeasurement polar(const Eigen::Vector3d& local) {
    const double horizontal = std::hypot(local.x(), local.y());
    const double range = std::hypot(horizontal, local.z());
    if (range == 0) return {0, 0, 0};
    // A rotated vertical line of sight may retain roundoff in X and Y.
    const bool vertical = horizontal <= 16 * std::numeric_limits<double>::epsilon() * range;
    return {range, vertical ? 0.0 : std::atan2(local.y(), local.x()),
            std::atan2(local.z(), horizontal)};
}

void add_noise(PolarMeasurement& value, const RadarConfig& config, std::mt19937_64& rng) {
    std::normal_distribution<double> standard_normal;
    const auto range = value.range_m + config.range_std_m * standard_normal(rng);
    const auto azimuth = value.azimuth_rad + config.azimuth_std_rad * standard_normal(rng);
    const auto elevation = value.elevation_rad + config.elevation_std_rad * standard_normal(rng);
    if (!std::isfinite(range) || !std::isfinite(azimuth) || !std::isfinite(elevation)) {
        throw std::overflow_error("non-finite radar measurement");
    }
    value = {std::max(0.0, range), std::remainder(azimuth, 2 * pi),
             std::clamp(elevation, -pi / 2, pi / 2)};
}

void sample_signal(PolarMeasurement& value, const RadarConfig& config,
                   std::mt19937_64& rng, const std::string& mode = {}, const IqLink& link = {}) {
    value.signal_sampled = true;
    if (config.iq_receiver) {
        const auto tx = config.iq_receiver->transmitter();
        const auto rx = config.iq_receiver->receiver();
        const auto input = link_envelope(tx.emit(mode), tx.antenna, rx.antenna, link, rng);
        value.iq = rx.sample(input, rng);
        return;
    }
    // Unknown emitters and clutter share a uniform distribution over outcomes.
    const auto& rows = config.mode_receiver;
    const auto row = rows.find(mode);
    const auto outcome = row == rows.end()
        ? std::uniform_int_distribution<std::size_t>(0, rows.begin()->second.size() - 1)(rng)
        : std::discrete_distribution<std::size_t>(row->second.begin(), row->second.end())(rng);
    if (outcome != config.no_signal_class) value.signal_class = outcome;
}

void add_clutter(SensorScan& scan, const RadarConfig& config, std::uint64_t seed,
                 MeasurementSources* sources) {
    auto rng = generator(seed, scan, Stream::Clutter);
    const int count = std::poisson_distribution<int>(config.false_alarms_per_scan)(rng);
    std::uniform_real_distribution<double> range(0, config.false_alarm_max_range_m);
    std::uniform_real_distribution<double> azimuth(-pi, pi);
    std::uniform_real_distribution<double> vertical(-1, 1);
    auto background = generator(seed, scan, Stream::Background);
    for (int i = 0; i < count; ++i) {
        // Uniform solid angle: sin(elevation) is uniform on [-1, 1].
        scan.measurements.push_back({range(rng), azimuth(rng), std::asin(vertical(rng))});
        if (config.iq_receiver || !config.mode_receiver.empty()) {
            sample_signal(scan.measurements.back(), config, background);
        }
    }
    // Apply one permutation to both channels. Enabling evaluation consumes no draws.
    std::vector<std::size_t> order(scan.measurements.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::shuffle(order.begin(), order.end(), rng);
    auto original = std::move(scan.measurements);
    scan.measurements.clear();
    scan.measurements.reserve(order.size());
    for (auto i : order) scan.measurements.push_back(std::move(original[i]));
    if (sources) {
        const auto detected = *sources;
        sources->clear();
        for (auto i : order) {
            sources->push_back(i < detected.size() ? detected[i] : std::nullopt);
        }
    }
}

}  // namespace

void RadarConfig::validate() const {
    if (pulse_doppler) {
        pulse_doppler->validate();
        if (iq_receiver || !mode_receiver.empty() || no_signal_class ||
            detection_probability != 1 || range_std_m != 0 || azimuth_std_rad != 0 ||
            elevation_std_rad != 0 || false_alarms_per_scan != 0) {
            throw std::invalid_argument("pulse_doppler cannot use synthetic detections or side channels");
        }
    }
    if (iq_receiver) {
        if (!mode_receiver.empty() || no_signal_class) {
            throw std::invalid_argument("iq_receiver cannot be combined with mode_receiver or no_signal_class");
        }
        iq_receiver->transmitter().validate();
        iq_receiver->receiver().validate();
    }
    if (no_signal_class && (mode_receiver.empty() ||
                            *no_signal_class >= mode_receiver.begin()->second.size())) {
        throw std::invalid_argument("no_signal_class must index a mode_receiver column");
    }
    for (const auto& [mode, row] : mode_receiver) {
        if (mode.empty() || row.empty() || row.size() != mode_receiver.begin()->second.size() ||
            std::ranges::any_of(row, [](double p) { return !std::isfinite(p) || p < 0; }) ||
            std::abs(std::accumulate(row.begin(), row.end(), 0.0) - 1.0) > 1e-9) {
            throw std::invalid_argument("mode_receiver requires equally sized probability rows");
        }
    }
    if (!std::isfinite(detection_probability) || detection_probability < 0 ||
        detection_probability > 1) {
        throw std::invalid_argument("detection_probability must be in [0, 1]");
    }
    if (!std::isfinite(range_std_m) || range_std_m < 0 ||
        !std::isfinite(azimuth_std_rad) || azimuth_std_rad < 0 ||
        !std::isfinite(elevation_std_rad) || elevation_std_rad < 0) {
        throw std::invalid_argument("radar noise standard deviations must be finite and nonnegative");
    }
    // Bound the expected memory and work for a single scan before sampling.
    if (!std::isfinite(false_alarms_per_scan) || false_alarms_per_scan < 0 ||
        false_alarms_per_scan > 100000) {
        throw std::invalid_argument("false_alarms_per_scan must be in [0, 100000]");
    }
    if (!std::isfinite(false_alarm_max_range_m) || false_alarm_max_range_m <= 0) {
        throw std::invalid_argument("false_alarm_max_range_m must be finite and positive");
    }
}

RadarSensor::RadarSensor(const SensorMount& mount)
    : id_(mount.id), offset_m_(mount.offset_m), sensor_to_body_(rotation(mount.attitude)),
      config_(mount.radar) {
    config_.validate();
}

SensorScan RadarSensor::sample(const Entity& platform, std::span<const Entity> entities,
                               Tick tick, double time, std::uint64_t seed,
                               MeasurementSources* sources, BeamPointing pointing) const {
    if (sources) sources->clear();
    const Eigen::Matrix3d body_to_enu = rotation(platform.attitude());
    const Eigen::Vector3d origin = platform.position + body_to_enu * offset_m_;
    const Eigen::Matrix3d enu_to_sensor = (body_to_enu * sensor_to_body_).transpose();
    SensorScan scan{tick, time, platform.id, id_, {}};
    scan.origin_m = origin;
    scan.sensor_to_enu = enu_to_sensor.transpose();
    if (config_.pulse_doppler) {
        const auto& cfg = *config_.pulse_doppler;
        if (cfg.array) {
            const double cell = 299792458. / (2 * cfg.sample_rate_hz);
            scan.beam = RadarBeam{*cfg.array, pointing, cell * cfg.pulse_samples,
                                  cell * (cfg.fast_samples - cfg.pulse_samples)};
        }
        auto rng = generator(seed, scan, Stream::Thermal);
        auto burst = synthesize_burst(cfg, scan, platform, entities, rng);
        scan.measurements = detect_burst(burst);
        if (sources) sources->resize(scan.measurements.size(), std::nullopt);
        if (burst.config.retain_iq) {
            scan.radar_burst = std::make_shared<const RadarBurst>(std::move(burst));
        }
        return scan;
    }
    scan.measurements.reserve(entities.size());
    const bool noisy = config_.range_std_m > 0 || config_.azimuth_std_rad > 0 ||
                       config_.elevation_std_rad > 0;
    for (const auto& target : entities) {
        if (target.id == platform.id || config_.detection_probability == 0) continue;
        auto value = polar(enu_to_sensor * (target.position - origin));
        if (config_.detection_probability < 1 || noisy) {
            auto rng = generator(seed, scan, Stream::Target, target.id);
            if (!std::bernoulli_distribution(config_.detection_probability)(rng)) continue;
            if (noisy) add_noise(value, config_, rng);
        }
        if (config_.iq_receiver || !config_.mode_receiver.empty()) {
            auto rng = generator(seed, scan, Stream::Signal, target.id);
            IqLink link;
            if (config_.iq_receiver && config_.iq_receiver->carrier_hz > 0) {
                link = {target.position - origin, target.velocity - platform.velocity,
                        generator(seed, scan, Stream::Path, target.id)(),
                        rotation(target.attitude()).col(2), scan.sensor_to_enu.col(2)};
            }
            sample_signal(value, config_, rng, target.emitter_mode_at(tick), link);
        }
        scan.measurements.push_back(std::move(value));
        if (sources) sources->push_back(target.id);
    }
    if (config_.false_alarms_per_scan > 0) add_clutter(scan, config_, seed, sources);
    return scan;
}

}  // namespace sim
