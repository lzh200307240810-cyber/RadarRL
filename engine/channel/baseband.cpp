#include "channel/baseband.h"

#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace sim {
namespace {

using Complex = std::complex<double>;
using Template = std::array<Complex, IqConfig::samples>;

// Illustrative periodic baseband waveforms, with a common tapered chirp.
// All active modes have unit mean power. Only pulse timing and width differ.
Template pulse_train(std::size_t width, std::initializer_list<int> starts) {
    Template x{};
    for (int start : starts) {
        for (std::size_t i = 0; i < width; ++i) {
            const double u = (i + 0.5) / width - 0.5;
            x.at(start + i) = std::polar(std::cos(std::numbers::pi * u),
                                         std::numbers::pi * width * 0.5 * u * u);
        }
    }
    double energy = 0;
    for (const auto& z : x) energy += std::norm(z);
    const double scale = std::sqrt(x.size() / energy);
    for (auto& z : x) z *= scale;
    return x;
}

const Template& waveform(std::string_view mode) {
    static const Template silent{};
    static const auto vs = pulse_train(4, {0, 16, 32, 48, 64, 80, 96, 112,
                                           128, 144, 160, 176, 192, 208, 224, 240});
    static const auto rws = pulse_train(8, {0, 28, 64, 92, 128, 156, 192, 220});
    static const auto tws = pulse_train(8, {0, 28, 64, 92, 128, 156, 188, 204});
    static const auto stt = pulse_train(8, {0, 16, 32, 48, 128, 144, 160, 176});
    if (mode.empty() || mode == "standby") return silent;
    if (mode == "vs") return vs;
    if (mode == "rws") return rws;
    if (mode == "tws") return tws;
    if (mode == "stt") return stt;
    throw std::invalid_argument("iq_receiver: unsupported emitter mode " + std::string(mode));
}

}  // namespace

void IqConfig::validate() const {
    if (!(signal_power >= 0 && signal_power <= std::numeric_limits<float>::max()) ||
        !(noise_power >= std::numeric_limits<float>::min() &&
          noise_power <= std::numeric_limits<float>::max())) {
        throw std::invalid_argument("iq_receiver requires nonnegative signal power and positive noise power");
    }
}

IqBlock sample_baseband(const IqConfig& config, std::string_view mode, std::mt19937_64& rng) {
    const auto& x = waveform(mode);
    const auto offset = std::uniform_int_distribution<std::size_t>(0, x.size() - 1)(rng);
    std::normal_distribution<double> normal;
    // A single complex fading gain across the block, independent complex AWGN.
    const Complex gain = Complex{normal(rng), normal(rng)} * std::sqrt(config.signal_power / 2);
    const double sigma = std::sqrt(config.noise_power / 2);
    IqBlock samples(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const Complex noise{sigma * normal(rng), sigma * normal(rng)};
        samples[i] = static_cast<std::complex<float>>(gain * x[(i + offset) % x.size()] + noise);
    }
    return samples;
}

}  // namespace sim
