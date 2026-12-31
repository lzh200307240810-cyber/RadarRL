#include "channel/baseband.h"
#include "channel/propagation.h"

#include <cmath>

namespace sim {
namespace {

OneWayPath path_for(double carrier_hz, const Antenna& tx, const Antenna& rx, const IqLink& link) {
    const double range = link.displacement_m.stableNorm();
    if (range == 0) return {};
    const Eigen::Vector3d los = link.displacement_m / range;
    const double gain = rx.power_gain(link.rx_axis_enu, los);
    // A zero carrier selects the ideal link, without range loss or Doppler.
    if (carrier_hz == 0) return {.amplitude = std::sqrt(gain)};
    return free_space_path(carrier_hz, range, los.dot(link.relative_velocity_mps),
                           tx.power_gain(link.tx_up_enu, -los), gain);
}

}  // namespace

IqEnvelope link_envelope(const Transmission& signal, const Antenna& tx, const Antenna& rx,
                         const IqLink& link, std::mt19937_64& rng) {
    // In the independent-block model fading and noise share a stream. A coherent
    // link repeats its fading across scans, while the noise uses fresh draws.
    if (signal.carrier_hz == 0 && rx.pattern == Antenna::Pattern::Dipole) {
        return propagate(signal, {}, rng);
    }
    const auto path = signal.signal_power > 0
        ? path_for(signal.carrier_hz, tx, rx, link) : OneWayPath{};
    if (signal.carrier_hz == 0) return propagate(signal, path, rng);
    std::mt19937_64 fading(link.seed);
    return propagate(signal, path, fading);
}

}  // namespace sim
