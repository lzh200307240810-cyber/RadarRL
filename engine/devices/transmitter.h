#pragma once

#include "devices/antenna.h"
#include "signals/waveform.h"

namespace sim {

struct Transmitter {
    double signal_power = 0.1;
    double carrier_hz = 0.0;
    Antenna antenna;

    void validate() const;
    [[nodiscard]] Transmission emit(std::string_view mode) const;
};

}  // namespace sim
