#pragma once

#include "signals/iq_block.h"

#include <string_view>

namespace sim {

// Unit mean power for active modes. Templates have static lifetime.
[[nodiscard]] const IqEnvelope& active_waveform(std::string_view mode);

struct Transmission {
    const IqEnvelope& envelope;
    double signal_power;
    double carrier_hz;
};

}  // namespace sim
