#include "devices/planar_array.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace sim {

using Complex = std::complex<double>;

void PlanarArray::validate() const {
    if (rows < 2 || columns < 2 || rows > 16 || columns > 16) {
        throw std::invalid_argument("array requires 2..16 rows and columns");
    }
    if (!(max_scan_rad > 0 && max_scan_rad < std::numbers::pi / 2 &&
          element_power_exponent > 0 && std::isfinite(element_power_exponent) &&
          front_to_back_db >= 0 && std::isfinite(front_to_back_db))) {
        throw std::invalid_argument("invalid array scan limit, element exponent or front-to-back ratio");
    }
}

void PlanarArray::validate_pointing(BeamPointing pointing) const {
    const auto [az, el] = pointing;
    if (!(std::abs(az) <= max_scan_rad && std::abs(el) <= max_scan_rad &&
          std::cos(az) * std::cos(el) + 1e-14 >= std::cos(max_scan_rad))) {
        throw std::invalid_argument("beam pointing outside the array scan cone (local radians)");
    }
}

double PlanarArray::element_power(double x) const {
    const double front = std::pow(std::min(1., std::abs(x)), element_power_exponent);
    return x < 0 ? front * std::pow(10., -front_to_back_db / 10.) : front;
}

void PlanarArray::steering_vector(double y, double z, std::span<Complex> output) const {
    if (output.size() != size()) throw std::invalid_argument("incorrect array shape");
    for (std::uint64_t row = 0; row < rows; ++row) {
        const double dz = row - (rows - 1) * .5;
        for (std::uint64_t col = 0; col < columns; ++col) {
            const double dy = col - (columns - 1) * .5;
            output[row * columns + col] = std::polar(1., std::numbers::pi * (dy * y + dz * z));
        }
    }
}

std::vector<Complex> PlanarArray::weights(BeamPointing pointing) const {
    validate_pointing(pointing);
    const auto [az, el] = pointing;
    std::vector<Complex> result(size());
    steering_vector(std::sin(az) * std::cos(el), std::sin(el), result);
    const double scale = 1. / std::sqrt(static_cast<double>(size()));
    for (auto& value : result) value = std::conj(value) * scale;
    return result;
}

double RadarBeam::relative_power(double azimuth_rad, double elevation_rad) const {
    if (!std::isfinite(azimuth_rad) || !(std::abs(elevation_rad) <= std::numbers::pi / 2)) {
        throw std::invalid_argument("invalid local look direction");
    }
    const double x = std::cos(elevation_rad) * std::cos(azimuth_rad);
    const double y = std::cos(elevation_rad) * std::sin(azimuth_rad);
    const double z = std::sin(elevation_rad);
    // Normalized geometric sum for each uniformly weighted axis, including grating replicas.
    const auto axis_power = [](double delta, std::uint64_t count) {
        const double a = std::numbers::pi * std::remainder(delta, 2.) / 2;
        if (std::abs(a) < 1e-12) return 1.;
        const double amplitude = std::sin(count * a) / (count * std::sin(a));
        return amplitude * amplitude;
    };
    const auto [az, el] = pointing;
    const double one_way = array.element_power(x) *
        axis_power(y - std::sin(az) * std::cos(el), array.columns) *
        axis_power(z - std::sin(el), array.rows);
    return std::min(1., one_way * one_way);
}

std::pair<double, double> PlanarArray::direction(std::span<const Complex> cell) const {
    if (cell.size() != size()) throw std::invalid_argument("incorrect array snapshot");
    std::vector<Complex> steering(size());
    double peak = -1, best_y = 0, best_z = 0;
    const auto consider = [&](double y, double z) {
        if (y * y + z * z > 1.) return;
        steering_vector(y, z, steering);
        Complex sum{};
        for (std::size_t i = 0; i < cell.size(); ++i) sum += std::conj(steering[i]) * cell[i];
        const double power = std::norm(sum);
        if (power > peak) {
            peak = power;
            best_y = y;
            best_z = z;
        }
    };
    // Sample the main lobe on each axis, then refine only around the strongest peak.
    const int ny = static_cast<int>(columns), nz = static_cast<int>(rows);
    for (int iy = -ny; iy <= ny; ++iy) {
        for (int iz = -nz; iz <= nz; ++iz) {
            consider(double(iy) / ny, double(iz) / nz);
        }
    }
    for (double step = .5; step >= 1. / 4096; step *= .5) {
        const double y = best_y, z = best_z;
        for (int iy = -1; iy <= 1; ++iy) {
            for (int iz = -1; iz <= 1; ++iz) {
                if (iy || iz) consider(y + iy * step / ny, z + iz * step / nz);
            }
        }
    }
    return {best_y, best_z};
}

}  // namespace sim
