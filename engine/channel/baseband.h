#pragma once

#include "devices/antenna.h"
#include "signals/waveform.h"

#include <Eigen/Core>
#include <cstdint>
#include <random>

namespace sim {

// Emitter relative to the receiving antenna at the first sample, in ENU.
struct IqLink {
    Eigen::Vector3d displacement_m = Eigen::Vector3d::Zero();
    Eigen::Vector3d relative_velocity_mps = Eigen::Vector3d::Zero();
    std::uint64_t seed = 0;  // Stable across scans of the same link.
    Eigen::Vector3d tx_up_enu = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d rx_axis_enu = Eigen::Vector3d::UnitZ();
};

// Per-link contribution before receiver noise. Multiple transmitters may share a receiver.
[[nodiscard]] IqEnvelope link_envelope(const Transmission& signal, const Antenna& tx,
                                        const Antenna& rx, const IqLink& link, std::mt19937_64& rng);

}  // namespace sim
