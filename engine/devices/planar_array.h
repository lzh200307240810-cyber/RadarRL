#pragma once

#include <complex>
#include <cstdint>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

namespace sim {

// Local azimuth (+X toward +Y) and elevation (toward +Z), in radians.
struct BeamPointing {
    double azimuth_rad = 0.;
    double elevation_rad = 0.;
    bool operator==(const BeamPointing&) const = default;
};

// One rectangular aperture in the local YZ plane. Row-major, half-wavelength pitch.
struct PlanarArray {
    std::uint64_t rows;
    std::uint64_t columns;
    double max_scan_rad = std::numbers::pi / 3;
    double element_power_exponent = 2.;
    double front_to_back_db = 30.;

    void validate() const;
    void validate_pointing(BeamPointing pointing) const;
    [[nodiscard]] std::uint64_t size() const { return rows * columns; }
    [[nodiscard]] double element_power(double forward_cosine) const;
    void steering_vector(double y, double z, std::span<std::complex<double>> output) const;
    // Direct multipliers for transmit excitation and reciprocal receive summation.
    [[nodiscard]] std::vector<std::complex<double>> weights(BeamPointing pointing) const;
    // Bartlett peak in the forward hemisphere. Input is one complex cell per element.
    [[nodiscard]] std::pair<double, double> direction(
        std::span<const std::complex<double>> cell) const;
    bool operator==(const PlanarArray&) const = default;
};

// Public scan calibration, available even when the sample cube is discarded.
struct RadarBeam {
    PlanarArray array;
    BeamPointing pointing;
    double min_range_m;
    double max_range_m;
    [[nodiscard]] double relative_power(double azimuth_rad, double elevation_rad) const;
    bool operator==(const RadarBeam&) const = default;
};

}  // namespace sim
