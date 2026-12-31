#include "channel/propagation.h"

#include <unsupported/Eigen/FFT>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>

namespace sim {
namespace {

using Complex = std::complex<double>;

// The synthetic envelope is periodic. A frequency-domain shift preserves
// sub-sample propagation delays and energy even when delay < 1 / sample_rate.
IqEnvelope delay_envelope(const IqEnvelope& input, double delay_s) {
    constexpr int n = IqFormat::samples;
    constexpr double period = n / IqFormat::sample_rate_hz;
    const double angle = -2 * std::numbers::pi * std::remainder(delay_s, period) / period;
    thread_local Eigen::FFT<double> fft;
    IqEnvelope spectrum, output;
    fft.fwd(spectrum.data(), input.data(), n);
    for (int i = 0; i < n; ++i) {
        const int bin = i < n / 2 ? i : i - n;
        spectrum[i] *= std::polar(1.0, angle * bin);
    }
    fft.inv(output.data(), spectrum.data(), n);
    return output;
}

}  // namespace

OneWayPath free_space_path(double carrier_hz, double range_m, double range_rate_mps,
                           double tx_power_gain, double rx_power_gain) {
    constexpr double c = 299'792'458.0;
    constexpr double tau = 2.0 * std::numbers::pi;
    if (carrier_hz == 0 || range_m == 0) return {};
    const double cycles_per_m = carrier_hz / c;
    const double cycles = range_m * cycles_per_m;
    const double doppler = -range_rate_mps * cycles_per_m;
    if (!std::isfinite(cycles) || !(std::abs(doppler) < IqFormat::sample_rate_hz / 2)) {
        throw std::invalid_argument("iq_receiver: invalid path or Doppler outside Nyquist interval");
    }
    // Friis amplitude, limiting free-space loss to >= 0 dB at very short range.
    const double amplitude = std::sqrt(tx_power_gain * rx_power_gain) / std::max(1.0, 2 * tau * cycles);
    return {range_m / c, doppler, -tau * std::remainder(cycles, 1.0), amplitude};
}

IqEnvelope propagate(const Transmission& signal, const OneWayPath& path,
                     std::mt19937_64& fading_rng) {
    std::optional<IqEnvelope> delayed;
    if (path.delay_s > 0) delayed = delay_envelope(signal.envelope, path.delay_s);
    const auto& x = delayed ? *delayed : signal.envelope;
    // Keep the same draws for silent blocks and zero-power controls.
    const auto offset = std::uniform_int_distribution<std::size_t>(0, x.size() - 1)(fading_rng);
    std::normal_distribution<double> normal;
    Complex gain = Complex{normal(fading_rng), normal(fading_rng)} * std::sqrt(signal.signal_power / 2);
    if (path.amplitude != 1.0 || path.phase_rad != 0.0) {
        gain *= std::polar(path.amplitude, path.phase_rad);
    }
    const Complex rotation = std::polar(1.0, 2 * std::numbers::pi * path.doppler_hz /
                                            IqFormat::sample_rate_hz);
    IqEnvelope output;
    for (std::size_t i = 0; i < x.size(); ++i) {
        output[i] = gain * x[(i + offset) % x.size()];
        if (path.doppler_hz != 0.0) gain *= rotation;
    }
    return output;
}

}  // namespace sim
