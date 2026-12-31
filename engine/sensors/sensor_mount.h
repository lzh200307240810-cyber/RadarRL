#pragma once

#include "devices/receiver.h"
#include "devices/planar_array.h"
#include "devices/transmitter.h"

#include <Eigen/Core>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sim {

using SensorId = std::uint64_t;

// Flat scene and replay schema for the optional per-return signal channel.
struct IqConfig {
    double signal_power = Transmitter{}.signal_power;
    double noise_power = Receiver{}.noise_power;
    double carrier_hz = Transmitter{}.carrier_hz;
    double tx_peak_gain_dbi = Antenna::default_peak_gain_dbi;
    double rx_peak_gain_dbi = Antenna::default_peak_gain_dbi;

    [[nodiscard]] Transmitter transmitter() const {
        return {signal_power, carrier_hz, Antenna{tx_peak_gain_dbi}};
    }
    [[nodiscard]] Receiver receiver() const {
        return {noise_power, Antenna{rx_peak_gain_dbi}};
    }
    bool operator==(const IqConfig&) const = default;
};

// Monostatic LFM burst. Each receive channel samples a short gate within every PRI.
struct PulseDopplerConfig {
    double carrier_hz = 10e9;
    double sample_rate_hz = 100e6;
    double bandwidth_hz = 50e6;
    double prf_hz = 5000;
    std::uint64_t pulses = 32;
    std::uint64_t fast_samples = 256;
    std::uint64_t pulse_samples = 32;
    double peak_power_w = 10;
    double antenna_gain_dbi = 10;
    double noise_figure_db = 4;
    double cell_pfa = 1e-6;
    bool retain_iq = false;
    std::optional<PlanarArray> array;  // Absent keeps the original three-element L receiver.

    [[nodiscard]] std::uint64_t channels() const { return array ? array->size() : 3; }
    void validate() const;
    bool operator==(const PulseDopplerConfig&) const = default;
};

struct RadarConfig {
    double detection_probability = 1.0;
    double range_std_m = 0.0;
    double azimuth_std_rad = 0.0;
    double elevation_std_rad = 0.0;
    double false_alarms_per_scan = 0.0;
    double false_alarm_max_range_m = 1000.0;
    // Optional synthetic side channel. Rows are P(signal class | hidden mode).
    std::map<std::string, std::vector<double>> mode_receiver;
    // Optional outcome column for a sampled receiver with no signal.
    std::optional<std::uint64_t> no_signal_class;
    std::optional<IqConfig> iq_receiver;
    std::optional<PulseDopplerConfig> pulse_doppler;

    void validate() const;
    bool operator==(const RadarConfig&) const = default;
};

// Configuration only. Offset and roll/pitch/yaw are relative to the host body.
struct SensorMount {
    SensorId id = 0;
    std::string type = "generic";
    bool enabled = false;
    Eigen::Vector3d offset_m = Eigen::Vector3d::Zero();
    Eigen::Vector3d attitude = Eigen::Vector3d::Zero();
    double update_period_s = 0.05;
    RadarConfig radar;
};

}  // namespace sim
