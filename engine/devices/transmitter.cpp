#include "devices/transmitter.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace sim {

void Transmitter::validate() const {
    if (!std::isfinite(carrier_hz) || carrier_hz < 0) {
        throw std::invalid_argument("iq_receiver requires finite, nonnegative carrier_hz");
    }
    if (!(signal_power >= 0 && signal_power <= std::numeric_limits<float>::max())) {
        throw std::invalid_argument("iq_receiver requires nonnegative signal power");
    }
    antenna.validate();
}

Transmission Transmitter::emit(std::string_view mode) const {
    static const IqEnvelope silent{};
    if (mode.empty() || mode == "standby") return {silent, 0.0, carrier_hz};
    return {active_waveform(mode), signal_power, carrier_hz};
}

}  // namespace sim
