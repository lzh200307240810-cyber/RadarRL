#pragma once

#include "devices/antenna.h"
#include "signals/iq_block.h"

#include <random>

namespace sim {

struct Receiver {
    double noise_power = 1.0;
    Antenna antenna;

    void validate() const;
    [[nodiscard]] IqBlock sample(const IqEnvelope& input, std::mt19937_64& noise_rng) const;
};

}  // namespace sim
