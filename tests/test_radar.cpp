#include "core/scene_loader.h"
#include "core/simulation_runner.h"
#include "sensors/radar_sensor.h"
#include "sensors/pulse_doppler.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

using namespace sim;
constexpr double pi = std::numbers::pi;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void expect(const PolarMeasurement& m, double range, double azimuth, double elevation) {
    check(std::abs(m.range_m - range) < 1e-9, "range mismatch");
    check(std::abs(m.azimuth_rad - azimuth) < 1e-12, "azimuth mismatch");
    check(std::abs(m.elevation_rad - elevation) < 1e-12, "elevation mismatch");
}

Entity station(EntityId id) {
    Entity host{id, "station"};
    host.mount_sensor({7, "radar", true});
    return host;
}

void geometry() {
    World world({0.01, {
        station(1), {2, "positive", {3, 4, 12}}, {3, "southwest", {-1, -1, -std::sqrt(2.0)}},
        {4, "up", {0, 0, 6}}, {5, "down", {0, 0, -6}}, {6, "coincident"}
    }});
    world.advance(5);
    const auto scans = world.latest_sensor_scans();
    check(scans.size() == 1 && scans[0].platform_id == 1 && scans[0].sensor_id == 7, "scan source");
    const auto& measurements = scans[0].measurements;
    check(measurements.size() == 5, "host included or return missing");
    expect(measurements[0], 13, std::atan2(4.0, 3.0), std::atan2(12.0, 5.0));
    expect(measurements[1], 2, -3 * pi / 4, -pi / 4);
    expect(measurements[2], 6, 0, pi / 2);
    expect(measurements[3], 6, 0, -pi / 2);
    expect(measurements[4], 0, 0, 0);
}

void pose() {
    // Body maps (x,y,z) to (z,x,y). Sensor origin is (13,21,32) in ENU.
    Entity host{1, "station", {10, 20, 30}, {0, 0, 0}, {pi / 2, 0, pi / 2}};
    host.mount_sensor({7, "radar", true, {1, 2, 3}, {0, pi / 2, 0}});
    World world({0.01, {host, {2, "target", {10, 33, 36}}}});
    world.advance(5);
    const auto original = world.latest_sensor_scans();
    world.set_entity_attitude(1, {0, 0, 0});
    world.advance(5);
    expect(original.at(0).measurements.at(0), 13, std::atan2(4.0, 3.0), std::atan2(12.0, 5.0));
    expect(world.latest_sensor_scans().at(0).measurements.at(0), std::sqrt(131.0),
           std::atan2(11.0, -3.0), std::atan2(-1.0, std::sqrt(130.0)));
}

void cadence() {
    World world(SceneLoader::load(RADAR_SCENE));
    int scans = 0;
    world.schedule_periodic(5, [](World& w, EventId) {
        const auto last = w.latest_sensor_scans();
        check(last.empty() || last.front().tick == w.tick() - 5, "sample preceded channel");
    }, EventPriority::Channel);
    world.schedule_periodic(5, [&](World& w, EventId) {
        const auto scan = w.latest_sensor_scans().at(0);
        check(scan.tick == w.tick() && scan.tick == ++scans * 5 && scan.time == w.time(),
              "wrong sample time");
        expect(scan.measurements.at(0), 100 + 10 * scan.time, 0, 0);
    }, EventPriority::Belief);
    world.advance(4);
    check(world.latest_sensor_scans().empty(), "early sample");
    world.advance(46);
    check(scans == 10, "lost intermediate samples");
    world.advance(3);
    check(world.latest_sensor_scans().at(0).tick == 50, "old sample retimestamped");
    world.reset();
    check(world.latest_sensor_scans().empty() && world.pending_event_count() == 1,
          "reset did not restore just the configured radar");
    world.advance(5);
    expect(world.latest_sensor_scans().at(0).measurements.at(0), 100.5, 0, 0);
}

void observations() {
    World world(SceneLoader::load(RADAR_SCENE));
    const auto active = world.advance_with_observations(13).frames;
    check(active.size() == 2 && active[0].tick == 5 && active[1].tick == 10, "missing frames");
    check(active[0].sampled && active[0].episode_id == 0 && active[0].measurements.size() == 2,
          "incorrect frame metadata");
    check(world.advance_with_observations(0).frames.empty(), "zero-step advance repeated a frame");
    const auto skipped = world.advance_with_observations(8, {.sample = false}).frames;
    check(skipped.size() == 2 && skipped[0].tick == 15 && skipped[1].tick == 20,
          "idle changed the schedule");
    for (const auto& frame : skipped) {
        check(!frame.sampled && frame.measurements.empty(), "idle leaked old measurements");
    }
    check(world.latest_sensor_scans().at(0).tick == 10, "idle executed the radar model");
    world.advance(4);
    check(world.latest_sensor_scans().at(0).tick == 25, "idle action outlived its interval");
    world.reset();
    world.schedule_once(6, [](World& w, EventId) { w.clear_entities(); });
    const auto last = world.advance_with_observations(15).frames;
    check(last.size() == 1 && last[0].tick == 5 && last[0].episode_id == 1,
          "platform removal discarded an earlier observation");
    expect(active[0].measurements.at(0), 100.5, 0, 0);
    check(world.advance_with_observations(10).frames.empty(), "removed platform still generated frames");
}

void lifecycle() {
    World world({0.01, {{2, "target", {10, 0, 0}, {2, 0, 0}}}});
    world.advance(3);
    auto host = station(1);
    host.velocity.x() = 2;
    host.mount_sensor({8, "radar", true, {1, 0, 0}, {0, 0, 0}, 0.03});
    world.create_entity(host);
    world.advance(2);
    const auto at_five = world.latest_sensor_scans();
    check(at_five.size() == 1 && at_five.front().sensor_id == 7, "wrong first boundary");
    expect(at_five.front().measurements.at(0), 10.06, 0, 0);
    world.advance();
    const auto at_six = world.latest_sensor_scans();
    check(at_six.size() == 2 && at_six[0].tick == 5 && at_six[1].tick == 6, "mixed periods");
    expect(at_six[1].measurements.at(0), 9.06, 0, 0);
    world.create_entity(station(3));
    world.schedule_once(4, [](World& w, EventId) { w.remove_entity(1); }, EventPriority::Channel);
    world.advance(4);
    const auto remaining = world.latest_sensor_scans();
    check(remaining.size() == 1 && remaining[0].platform_id == 3 &&
          remaining[0].measurements.size() == 1, "stale host or duplicate local sensor ID");
    world.clear_entities();
    check(world.pending_event_count() == 0 && world.latest_sensor_scans().empty(), "stale task");
    world.create_entity(station(1));
    world.advance(5);
    check(world.latest_sensor_scans().at(0).measurements.empty(), "empty scan missing");
}

void validation() {
    Entity inactive{1, "inactive"};
    inactive.mount_sensor({1, "radar", false});
    inactive.mount_sensor({2, "camera", true});
    World world({0.01, {inactive}});
    for (double period : {0.001, 0.025, 1e30}) {
        auto host = station(2);
        host.mount_sensor({8, "radar", true, {0, 0, 0}, {0, 0, 0}, period});
        try {
            world.create_entity(host);
            throw std::runtime_error("invalid period accepted");
        } catch (const std::invalid_argument&) {}
        check(!world.has_entity(2) && world.pending_event_count() == 0, "partial attachment");
    }
    world.advance(10);
    check(world.latest_sensor_scans().empty(), "inactive mount sampled");
}

void runner() {
    SimulationRunner runner(SceneLoader::load(RADAR_SCENE));
    for (int i = 0; i < 5; ++i) runner.step();
    const auto scan = runner.latest_sensor_scans().at(0);
    runner.reset();
    check(runner.latest_sensor_scans().empty() && scan.tick == 5, "runner reset or ownership");
    expect(scan.measurements.at(0), 100.5, 0, 0);
}

void stochastic_limits() {
    SensorMount mount{7, "radar", true};
    mount.radar.detection_probability = 0;
    Entity host{1, "station"};
    host.mount_sensor(mount);
    World world({0.01, {host, {2, "target", {1, 0, 0}}}});
    world.advance(4);
    check(world.latest_sensor_scans().empty(), "missing scan confused with missed detection");
    world.advance();
    const auto result = world.latest_sensor_scans();
    check(result.size() == 1 && result.at(0).measurements.empty(), "zero probability returned a hit");

    mount.radar = {1, 100, 20, 20};
    const RadarSensor radar(mount);
    const std::vector<Entity> targets{{2, "target", {1, 0, 0}}};
    for (Tick tick = 1; tick <= 100; ++tick) {
        const auto scan = radar.sample(host, targets, tick, tick * 0.01, 3);
        check(scan.measurements.size() == 1, "unit probability dropped a hit");
        const auto& m = scan.measurements.front();
        check(m.range_m >= 0 && std::isfinite(m.range_m) && std::abs(m.azimuth_rad) <= pi &&
              std::abs(m.elevation_rad) <= pi / 2, "noise produced invalid polar coordinates");
    }
    mount.radar.range_std_m = std::numeric_limits<double>::quiet_NaN();
    try {
        const RadarSensor invalid(mount);
        throw std::runtime_error("accepted non-finite noise");
    } catch (const std::invalid_argument&) {}
}

struct Moments {
    int count = 0;
    double sum = 0;
    double squares = 0;
    void add(double x) {
        ++count;
        sum += x;
        squares += x * x;
    }
    double mean() const { return sum / count; }
    double variance() const { return squares / count - mean() * mean(); }
    double stddev() const { return std::sqrt(variance()); }
};

void statistics() {
    constexpr int trials = 10000;
    const auto scene = SceneLoader::load(STOCHASTIC_SCENE);
    const auto& host = scene.entities.front();  // Host Z = -2 m, antenna offset Z = +2 m.
    const std::vector<Entity> targets{{2, "target", {100, 0, 0}}};
    auto mount = host.sensor(1);
    mount.radar.false_alarms_per_scan = 0;
    const RadarSensor radar(mount);
    Moments range, azimuth, elevation;
    for (Tick tick = 1; tick <= trials; ++tick) {
        const auto scan = radar.sample(host, targets, tick, tick * 0.05, 42);
        if (scan.measurements.empty()) continue;
        check(scan.measurements.size() == 1, "unexpected extra return");
        const auto& m = scan.measurements.front();
        range.add(m.range_m - 100);
        azimuth.add(m.azimuth_rad);
        elevation.add(m.elevation_rad);
    }
    const double rate = static_cast<double>(range.count) / trials;
    check(std::abs(rate - 0.8) < 0.02, "detection rate");
    auto check_noise = [](const Moments& moments, double sigma) {
        check(std::abs(moments.mean()) < 0.05 * sigma, "biased noise");
        check(std::abs(moments.stddev() / sigma - 1) < 0.05, "noise standard deviation");
    };
    check_noise(range, 2);
    check_noise(azimuth, 0.01);
    check_noise(elevation, 0.005);
    std::cout << "scans=" << trials << " detection_rate=" << rate
              << " misses=" << trials - range.count << " range_std_m=" << range.stddev()
              << " azimuth_std_rad=" << azimuth.stddev()
              << " elevation_std_rad=" << elevation.stddev() << '\n';

    // No targets, so every return is clutter. No truth labels are needed.
    const RadarSensor clutter(host.sensor(1));
    Moments counts, distances, vertical;
    for (Tick tick = 1; tick <= trials; ++tick) {
        const auto scan = clutter.sample(host, {}, tick, tick * 0.05, 42);
        counts.add(static_cast<double>(scan.measurements.size()));
        for (const auto& m : scan.measurements) {
            check(m.range_m >= 0 && m.range_m <= 800 && std::abs(m.azimuth_rad) <= pi &&
                  std::abs(m.elevation_rad) <= pi / 2, "clutter bounds");
            distances.add(m.range_m);
            vertical.add(std::sin(m.elevation_rad));
        }
    }
    check(std::abs(counts.mean() - 1.5) < 0.07 && std::abs(counts.variance() - 1.5) < 0.12,
          "Poisson count moments");
    check(std::abs(distances.mean() - 400) < 12 && std::abs(vertical.mean()) < 0.03 &&
          std::abs(vertical.variance() - 1.0 / 3) < 0.025, "clutter spatial distribution");
    std::cout << "target_free_scans=" << trials << " false_alarms_per_scan=" << counts.mean()
              << " count_variance=" << counts.variance() << '\n';
}

void repeatability() {
    const auto scene = SceneLoader::load(STOCHASTIC_SCENE);
    World world(scene), other(scene);
    std::vector<SensorScan> reference;
    for (int i = 0; i < 20; ++i) {
        world.advance(5);
        other.advance(2);
        other.advance(3);
        reference.push_back(world.latest_sensor_scans().at(0));
        check(reference.back() == other.latest_sensor_scans().at(0), "advance chunk or world leak");
    }
    world.reset();
    other.reset(scene.seed ^ (std::uint64_t{1} << 48));
    bool changed = false;
    for (const auto& expected : reference) {
        world.advance(5);
        other.advance(5);
        check(world.latest_sensor_scans().at(0) == expected, "reset changed random stream");
        changed |= other.latest_sensor_scans().at(0) != expected;
    }
    check(changed, "high seed bits ignored");
    check(world.entity(2).position == other.entity(2).position, "noise corrupted the truth");

    auto mount = scene.entities.front().sensor(1);
    mount.radar.detection_probability = 1;
    mount.radar.false_alarms_per_scan = 0;
    const RadarSensor radar(mount);
    auto targets = scene.entities;
    auto original = radar.sample(targets[0], targets, 5, 0.05, 42);
    std::swap(targets[1], targets[2]);
    const auto reordered = radar.sample(targets[0], targets, 5, 0.05, 42);
    std::reverse(original.measurements.begin(), original.measurements.end());
    check(original == reordered, "noise changed with unrelated target order");
    ++mount.id;
    const auto second = RadarSensor(mount).sample(targets[0], targets, 5, 0.05, 42);
    check(second.measurements != reordered.measurements, "sensor streams identical");
}

void mixed_returns() {
    const Entity host{1, "station"};
    const std::vector<Entity> targets{{2, "target", {100, 0, 0}}};
    SensorMount mount{7, "radar", true};
    mount.radar.false_alarms_per_scan = 3;
    mount.radar.false_alarm_max_range_m = 20;
    const RadarSensor detected(mount);
    mount.radar.detection_probability = 0;
    const RadarSensor missed(mount);
    bool hit_first = false, hit_later = false;
    for (Tick tick = 1; tick <= 64; ++tick) {
        auto mixed = detected.sample(host, targets, tick, tick * 0.05, 42).measurements;
        auto clutter = missed.sample(host, targets, tick, tick * 0.05, 42).measurements;
        check(mixed.size() == clutter.size() + 1, "miss suppressed false alarms");
        const auto hit = std::ranges::find(mixed, 100.0, &PolarMeasurement::range_m);
        check(hit != mixed.end(), "false alarm range limit hid a real return");
        if (!clutter.empty()) {
            hit_first |= hit == mixed.begin();
            hit_later |= hit != mixed.begin();
        }
        mixed.erase(hit);
        std::ranges::sort(mixed, {}, &PolarMeasurement::range_m);
        std::ranges::sort(clutter, {}, &PolarMeasurement::range_m);
        check(mixed == clutter, "target detection changed the clutter stream");
    }
    check(hit_first && hit_later, "measurement position identifies the real return");
}

void pulse_doppler() {
    SensorMount mount{7, "radar", true};
    auto& pd = mount.radar.pulse_doppler.emplace();
    pd.retain_iq = true;
    Entity host{1};
    host.mount_sensor(mount);
    World world({.01, {host, {2, "reflector", {90, 30, 15}, {9, 3, 1.5}}}});
    const auto frames = world.advance_with_observations(5).frames;
    const auto scan = world.latest_sensor_scans().at(0);
    check(scan.radar_burst && scan.measurements.size() == 1, "missing pulse detection");
    check(scan.radar_burst == frames.at(0).radar_burst, "duplicated receive cube");
    world.reset();
    auto burst = *scan.radar_burst;
    check(detect_burst(burst) == scan.measurements, "IQ did not reproduce detections");
    const auto original = scan.measurements.front();
    // Shift one receive channel only. No scene or source coordinates reach the detector.
    const auto stride = pd.fast_samples * pd.pulses;
    for (std::size_t i = 0; i < stride; ++i) {
        burst.iq[stride + i] *= std::polar(1.f, -0.5f);
    }
    const auto shifted = detect_burst(burst).at(0);
    check(shifted.azimuth_rad < original.azimuth_rad - .1 &&
          shifted.range_m == original.range_m && shifted.measured_doppler_hz == original.measured_doppler_hz,
          "angle estimator ignored the measured phase");
    std::fill(burst.iq.begin(), burst.iq.end(), std::complex<float>{});
    check(detect_burst(burst).empty(), "zero samples produced a detection");
    check(detect_burst(*frames.at(0).radar_burst) == scan.measurements,
          "retained scan changed after reset or editing a copy");
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected a test name");
    const std::string_view name = argv[1];
    if (name == "geometry") geometry();
    else if (name == "pose") pose();
    else if (name == "cadence") cadence();
    else if (name == "observations") observations();
    else if (name == "lifecycle") lifecycle();
    else if (name == "validation") validation();
    else if (name == "runner") runner();
    else if (name == "stochastic_limits") stochastic_limits();
    else if (name == "statistics") statistics();
    else if (name == "repeatability") repeatability();
    else if (name == "mixed_returns") mixed_returns();
    else if (name == "pulse_doppler") pulse_doppler();
    else throw std::invalid_argument("unknown test name");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
