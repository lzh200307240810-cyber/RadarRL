#include "devices/receiver.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace sim {

void Receiver::validate() const {
    if (!(noise_power >= std::numeric_limits<float>::min() &&
          noise_power <= std::numeric_limits<float>::max())) {
        throw std::invalid_argument("iq_receiver requires positive noise power");
    }
    antenna.validate();
}

IqBlock Receiver::sample(const IqEnvelope& input, std::mt19937_64& noise_rng) const {
    const double sigma = std::sqrt(noise_power / 2);
    std::normal_distribution<double> normal;
    IqBlock samples(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const std::complex<double> noise{sigma * normal(noise_rng), sigma * normal(noise_rng)};
        samples[i] = static_cast<std::complex<float>>(input[i] + noise);
    }
    return samples;
}

}  // namespace sim
