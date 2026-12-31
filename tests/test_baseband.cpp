#include "channel/baseband.h"
#include "channel/propagation.h"
#include "sensors/sensor_mount.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {

using namespace sim;

void check(bool passed, const char* message) {
    if (!passed) throw std::runtime_error(message);
}

void rejects(auto operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void transmitter() {
    const Transmitter tx{2.5, 300e6};
    for (auto mode : {"vs", "rws", "tws", "stt"}) {
        const auto signal = tx.emit(mode);
        double energy = 0;
        for (const auto& sample : signal.envelope) energy += std::norm(sample);
        check(std::abs(energy / IqFormat::samples - 1) < 1e-12, "unnormalized waveform");
        check(signal.signal_power == 2.5 && signal.carrier_hz == 300e6, "lost TX parameters");
    }
    for (auto mode : {"", "standby"}) {
        const auto signal = tx.emit(mode);
        check(signal.signal_power == 0 && signal.envelope == IqEnvelope{}, "unexpected emission");
    }
    rejects([&] { (void)tx.emit("unknown"); });
    rejects([] { Transmitter{-1}.validate(); });
}

void antenna() {
    const Antenna dipole{0.0};
    const Eigen::Vector3d up = Eigen::Vector3d::UnitZ();
    check(dipole.power_gain(up, up) == 0, "antenna axis must be a null");
    check(dipole.power_gain(up, Eigen::Vector3d::UnitX()) == 1, "wrong horizontal gain");
    check(std::abs(dipole.power_gain(up, {0.6, 0, 0.8}) - 0.36) < 1e-12, "wrong tilt gain");
    rejects([] { Antenna{1e6}.validate(); });
}

void receiver() {
    IqEnvelope input{};
    input[2] = {3.0, -2.0};
    std::mt19937_64 a(42), b(42), c(42);
    const auto noise = Receiver{1.0}.sample({}, a);
    const auto louder = Receiver{4.0}.sample({}, b);
    const auto received = Receiver{1.0}.sample(input, c);
    check(noise.size() == IqFormat::samples, "incorrect block length");
    check(std::ranges::any_of(noise, [](auto v) { return std::norm(v) > 0; }), "missing noise");
    for (std::size_t i = 0; i < noise.size(); ++i) {
        check(louder[i] == 2.0f * noise[i], "incorrect noise power scaling");
        check(std::abs(std::complex<double>(received[i] - noise[i]) - input[i]) < 1e-6,
              "receiver changed its input signal");
    }
    rejects([] { Receiver{0.0}.validate(); });
}

void composition() {
    const IqLink link{{120, 0, 0}, {18, 0, 0}, 19};
    for (double carrier : {0.0, 300e6}) {
        const IqConfig config{1.25, 0.01, carrier, 2.0, -1.0};
        const Transmitter tx{1.25, carrier, Antenna{2.0}};
        const Receiver rx{0.01, Antenna{-1.0}};
        const auto configured_tx = config.transmitter();
        const auto configured_rx = config.receiver();
        std::mt19937_64 direct(5), assembled(5);
        for (auto mode : {"vs", "standby", "", "tws"}) {
            const auto signal = tx.emit(mode);
            const auto path = signal.signal_power > 0
                ? free_space_path(carrier, 120, 18, std::pow(10., .2), std::pow(10., -.1))
                : OneWayPath{};
            std::mt19937_64 fading(link.seed);
            const auto input = propagate(signal, path, carrier > 0 ? fading : direct);
            const auto expected = rx.sample(input, direct);
            const auto actual = link_envelope(configured_tx.emit(mode), configured_tx.antenna,
                                              configured_rx.antenna, link, assembled);
            check(actual == input, "link envelope mismatch");
            check(configured_rx.sample(actual, assembled) == expected, "scene adapter mismatch");
            check(assembled == direct, "random stream diverged");
        }
    }
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string_view name = argc == 2 ? argv[1] : "";
    if (name == "transmitter") transmitter();
    else if (name == "antenna") antenna();
    else if (name == "receiver") receiver();
    else if (name == "composition") composition();
    else throw std::invalid_argument("unknown baseband test");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
