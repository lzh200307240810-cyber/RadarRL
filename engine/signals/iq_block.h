#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <vector>

namespace sim {

struct IqFormat {
    static constexpr std::size_t samples = 256;
    static constexpr double sample_rate_hz = 25600.0;
};

// Keep double precision until the receiver creates the public complex64 block.
using IqEnvelope = std::array<std::complex<double>, IqFormat::samples>;
using IqBlock = std::vector<std::complex<float>>;

}  // namespace sim
