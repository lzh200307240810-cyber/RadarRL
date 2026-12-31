#include "sensors/pulse_doppler.h"

#include <unsupported/Eigen/FFT>
#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace sim {
namespace {

using Complex = std::complex<double>;
constexpr double c = 299792458.0;
constexpr double pi = std::numbers::pi;
constexpr double kT = 1.380649e-23 * 290.0;

double noise_power(const PulseDopplerConfig& cfg) {
    // Complex baseband, ideal rectangular sampling bandwidth.
    return kT * cfg.sample_rate_hz * std::pow(10., cfg.noise_figure_db / 10.);
}

Complex chirp(const PulseDopplerConfig& cfg, double sample) {
    // Analytic fractional delay, Hann amplitude taper, frequency sweep from -B/2 to B/2.
    const double x = sample / cfg.pulse_samples;
    if (x < 0 || x >= 1) return {};
    const double tb = cfg.bandwidth_hz * cfg.pulse_samples / cfg.sample_rate_hz;
    return std::polar(.5 - .5 * std::cos(2 * pi * x), pi * tb * (x - .5) * (x - .5));
}

double peak_offset(double left, double center, double right) {
    // Fit the local log-power parabola, never extrapolating past the adjacent bin.
    if (left <= 0 || right <= 0) return 0;
    const double log_center = std::log(center);
    const double a = std::log(left) - log_center;
    const double b = std::log(right) - log_center;
    return a + b < 0 ? std::clamp(.5 * (a - b) / (a + b), -.5, .5) : 0;
}

}  // namespace

void PulseDopplerConfig::validate() const {
    if (pulses < 8 || pulses > 256 || !std::has_single_bit(pulses) ||
        pulse_samples < 8 || pulse_samples > 128 ||
        fast_samples < 3 * pulse_samples || fast_samples > 4096) {
        throw std::invalid_argument("pulse_doppler: use 8..256 pulses (power of two), "
                                    "8..128 pulse samples and 3*pulse_samples..4096 fast samples");
    }
    if (!(carrier_hz > 0 && carrier_hz <= 1e12 && sample_rate_hz > 0 &&
          sample_rate_hz <= carrier_hz && bandwidth_hz > 0 && bandwidth_hz <= sample_rate_hz &&
          bandwidth_hz * pulse_samples >= 4 * sample_rate_hz &&
          prf_hz > 0 && prf_hz * fast_samples <= sample_rate_hz)) {
        throw std::invalid_argument("pulse_doppler: check carrier, sampling, chirp bandwidth and PRI");
    }
    if (array) {
        array->validate();
        if (channels() * pulses * fast_samples > 4'194'304) {
            throw std::invalid_argument("pulse_doppler: array cube exceeds 4194304 samples");
        }
    }
    if (!(peak_power_w >= 0 && peak_power_w <= 1e12 &&
          antenna_gain_dbi >= -100 && antenna_gain_dbi <= 100 &&
          noise_figure_db >= 0 && noise_figure_db <= 100 && cell_pfa > 0 && cell_pfa < 1)) {
        throw std::invalid_argument("pulse_doppler: invalid power, gain, noise figure or cell_pfa");
    }
}

RadarBurst synthesize_burst(const PulseDopplerConfig& cfg, const SensorScan& scan,
                            const Entity& platform, std::span<const Entity> entities,
                            std::mt19937_64& rng) {
    cfg.validate();
    const int n = static_cast<int>(cfg.fast_samples);
    const int count = static_cast<int>(cfg.pulses);
    const int width = static_cast<int>(cfg.pulse_samples);
    const int stride = n * count;
    const double lambda = c / cfg.carrier_hz;
    const double gain = std::pow(10., cfg.antenna_gain_dbi / 10.);
    // Square root of monostatic radar equation, before sqrt(RCS) / R^2.
    const double amplitude = std::sqrt(cfg.peak_power_w) * gain * lambda / std::pow(4 * pi, 1.5);
    const int channels = static_cast<int>(cfg.channels());
    std::vector<Complex> mixed(channels * stride), steering(channels);
    const auto pointing = scan.beam ? scan.beam->pointing : BeamPointing{};
    const auto weights = cfg.array ? cfg.array->weights(pointing) : std::vector<Complex>{};
    for (const auto& target : entities) {
        if (target.id == platform.id || target.rcs_m2 == 0 || amplitude == 0) continue;
        const Eigen::Vector3d r0 = scan.sensor_to_enu.transpose() * (target.position - scan.origin_m);
        const Eigen::Vector3d v = scan.sensor_to_enu.transpose() * (target.velocity - platform.velocity);
        const double target_amplitude = amplitude * std::sqrt(target.rcs_m2);
        for (int p = 0; p < count; ++p) {
            // Reconstruct the completed dwell from the current constant-velocity state.
            const double t = (p - (count - 1)) / cfg.prf_hz - n / cfg.sample_rate_hz;
            const Eigen::Vector3d r = r0 + t * v;
            if (!cfg.array && r.x() <= 0) continue;  // Legacy three-element receiver.
            const double range = r.norm();
            const double delay = 2 * range * cfg.sample_rate_hz / c;
            // Full echoes only. Exclude transmitter blanking and returns outside the gate.
            if (!(delay >= width && delay <= n - width)) continue;
            const double scale = target_amplitude / (range * range);
            const double phase = -4 * pi * std::remainder(range, lambda) / lambda;
            const double fd = -2 * r.dot(v) / (range * lambda);
            Complex tx_field = 1.;
            if (cfg.array) {
                cfg.array->steering_vector(r.y() / range, r.z() / range, steering);
                tx_field = {};
                for (int m = 0; m < channels; ++m) tx_field += weights[m] * steering[m];
                // Each path contributes sqrt(element power) to the voltage.
                tx_field *= cfg.array->element_power(r.x() / range);
            } else {
                steering[0] = 1.;
                steering[1] = std::polar(1., pi * r.y() / range);
                steering[2] = std::polar(1., pi * r.z() / range);
            }
            const int first = static_cast<int>(std::floor(delay));
            for (int j = first; j < std::min(n, first + width + 1); ++j) {
                const double time = (j + .5) / cfg.sample_rate_hz;
                const auto echo = chirp(cfg, j + .5 - delay) *
                                  std::polar(scale, phase + 2 * pi * fd * time) * tx_field;
                const int i = p * n + j;
                for (int m = 0; m < channels; ++m) mixed[i + m * stride] += echo * steering[m];
            }
        }
    }
    RadarBurst burst{cfg, IqBlock(mixed.size()), pointing};
    std::normal_distribution<double> noise(0., std::sqrt(noise_power(cfg) / 2));
    for (std::size_t i = 0; i < mixed.size(); ++i) {
        const auto value = mixed[i] + Complex{noise(rng), noise(rng)};
        if (!(std::abs(value) <= std::numeric_limits<float>::max())) {
            throw std::overflow_error("pulse_doppler: non-finite receive sample");
        }
        burst.iq[i] = static_cast<std::complex<float>>(value);
    }
    return burst;
}

std::vector<PolarMeasurement> detect_burst(const RadarBurst& burst) {
    const auto& cfg = burst.config;
    cfg.validate();
    const int n = static_cast<int>(cfg.fast_samples);
    const int count = static_cast<int>(cfg.pulses);
    const int width = static_cast<int>(cfg.pulse_samples);
    const int stride = n * count;
    const int channels = static_cast<int>(cfg.channels());
    if (burst.iq.size() != static_cast<std::size_t>(channels * stride)) {
        throw std::invalid_argument("pulse_doppler: incorrect receive cube shape");
    }
    std::vector<Complex> matched(width);
    std::vector<double> window(count);
    double pulse_energy = 0, window_energy = 0;
    for (int i = 0; i < width; ++i) {
        matched[i] = std::conj(chirp(cfg, i + .5));
        pulse_energy += std::norm(matched[i]);
    }
    for (int p = 0; p < count; ++p) {
        window[p] = .5 - .5 * std::cos(2 * pi * p / count);
        window_energy += window[p] * window[p];
    }
    const double thermal = noise_power(cfg) * pulse_energy * window_energy;
    const double log_inverse_pfa = -std::log(cfg.cell_pfa);
    const double min_power = log_inverse_pfa * thermal;
    // The pointing stays fixed within a burst, so combine before pulse compression.
    // Unit-norm combining preserves the single-channel thermal noise floor for CFAR.
    std::vector<Complex> combined;
    if (cfg.array) {
        const auto weights = cfg.array->weights(burst.pointing);
        combined.resize(stride);
        for (int m = 0; m < channels; ++m) {
            const auto* input = burst.iq.data() + m * stride;
            for (int i = 0; i < stride; ++i) combined[i] += weights[m] * Complex(input[i]);
        }
    }
    const auto compress = [&](const auto* samples, int p, int delay) {
        const auto* input = samples + p * n + delay;
        // Accumulate in double precision without creating complex temporaries for every tap.
        double real = 0, imag = 0;
        const auto* taps = matched.data();
        for (int i = 0; i < width; ++i) {
            const double a = input[i].real(), b = input[i].imag();
            const double u = taps[i].real(), v = taps[i].imag();
            real += a * u - b * v;
            imag += a * v + b * u;
        }
        return Complex{real, imag} * window[p];
    };

    // Linear fast-time correlation followed by a slow-time FFT at every range cell.
    thread_local Eigen::FFT<double> fft;
    std::vector<Complex> slow(count), spectrum(stride);
    const int first = width, last = n - width;
    for (int d = first; d <= last; ++d) {
        for (int p = 0; p < count; ++p) {
            slow[p] = cfg.array ? compress(combined.data(), p, d)
                                : compress(burst.iq.data(), p, d);
        }
        fft.fwd(spectrum.data() + d * count, slow.data(), count);
    }
    const auto power = [&](int d, int k) {
        return std::norm(spectrum[d * count + (k + count) % count]);
    };
    const int guard = static_cast<int>(std::ceil(3 * cfg.sample_rate_hz / cfg.bandwidth_hz));
    std::vector<PolarMeasurement> detections;
    for (int d = first; d <= last; ++d) {
        for (int k = 0; k < count; ++k) {
            const double peak = power(d, k);
            if (peak <= min_power ||
                peak <= power(d, k - 1) || peak < power(d, k + 1) ||
                (d > first && peak <= power(d - 1, k)) ||
                (d < last && peak < power(d + 1, k))) continue;

            // Range CA-CFAR. Use only available training cells, with a calibrated noise floor.
            double sum = 0;
            int cells = 0;
            for (int side : {-1, 1}) {
                for (int i = 1; i <= 12; ++i) {
                    const int j = d + side * (guard + i);
                    if (j < first || j > last) break;
                    sum += power(j, k);
                    ++cells;
                }
            }
            const double background = cells ? std::max(thermal, sum / cells) : thermal;
            const double threshold = cells ? cells * std::expm1(log_inverse_pfa / cells)
                                           : log_inverse_pfa;
            if (peak <= threshold * background) continue;
            const double delay = d + (d == first || d == last ? 0 :
                peak_offset(power(d - 1, k), peak, power(d + 1, k)));
            double bin = k + peak_offset(power(d, k - 1), peak, power(d, k + 1));
            if (bin >= count / 2.) bin -= count;
            const double fd = bin * cfg.prf_hz / count;

            // Recover the per-element complex snapshot only at detected range-Doppler cells.
            std::vector<Complex> cell(channels);
            if (!cfg.array) cell[0] = spectrum[d * count + k];
            for (int p = 0; p < count; ++p) {
                const auto weight = std::polar(1., -2 * pi * k * p / count);
                for (int m = cfg.array ? 0 : 1; m < channels; ++m) {
                    cell[m] += compress(burst.iq.data() + m * stride, p, d) * weight;
                }
            }
            const auto [y, z] = cfg.array ? cfg.array->direction(cell)
                : std::pair{std::arg(cell[1] * std::conj(cell[0])) / pi,
                            std::arg(cell[2] * std::conj(cell[0])) / pi};
            const double x = std::sqrt(std::max(0., 1 - y * y - z * z));
            PolarMeasurement hit{delay * c / (2 * cfg.sample_rate_hz),
                                 std::atan2(y, x), std::atan2(z, std::hypot(x, y))};
            hit.measured_doppler_hz = fd;
            hit.radial_velocity_mps = -fd * c / (2 * cfg.carrier_hz);
            hit.snr_db = 10 * std::log10(peak / background);
            detections.push_back(std::move(hit));
        }
    }
    return detections;
}

}  // namespace sim
