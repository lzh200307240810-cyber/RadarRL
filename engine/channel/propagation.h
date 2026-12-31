#pragma once

#include "signals/waveform.h"

#include <random>

namespace sim {

// Channel truth for one passive link. Only the resulting I/Q reaches the receiver.
struct OneWayPath {
    double delay_s = 0.0;
    double doppler_hz = 0.0;
    double phase_rad = 0.0;
    double amplitude = 1.0;
};

// Antenna gains are linear power factors in the direction of the link.
[[nodiscard]] OneWayPath free_space_path(double carrier_hz, double range_m, double range_rate_mps,
                                          double tx_power_gain, double rx_power_gain);
[[nodiscard]] IqEnvelope propagate(const Transmission& signal, const OneWayPath& path,
                                   std::mt19937_64& fading_rng);

}  // namespace sim
