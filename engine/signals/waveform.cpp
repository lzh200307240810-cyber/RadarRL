#include "signals/waveform.h"

#include <cmath>
#include <initializer_list>
#include <numbers>
#include <stdexcept>
#include <string>

namespace sim {
namespace {

// Illustrative periodic baseband waveforms, with a common tapered chirp.
// All active modes have unit mean power. Only pulse timing and width differ.
IqEnvelope pulse_train(std::size_t width, std::initializer_list<int> starts) {
    IqEnvelope x{};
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

}  // namespace

const IqEnvelope& active_waveform(std::string_view mode) {
    static const auto vs = pulse_train(4, {0, 16, 32, 48, 64, 80, 96, 112,
                                           128, 144, 160, 176, 192, 208, 224, 240});
    static const auto rws = pulse_train(8, {0, 28, 64, 92, 128, 156, 192, 220});
    static const auto tws = pulse_train(8, {0, 28, 64, 92, 128, 156, 188, 204});
    static const auto stt = pulse_train(8, {0, 16, 32, 48, 128, 144, 160, 176});
    if (mode == "vs") return vs;
    if (mode == "rws") return rws;
    if (mode == "tws") return tws;
    if (mode == "stt") return stt;
    throw std::invalid_argument("iq_receiver: unsupported emitter mode " + std::string(mode));
}

}  // namespace sim
