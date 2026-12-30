#include "core/scene_loader.h"
#include "core/simulation_runner.h"

#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

sim::Scene load(const std::string& text) {
    std::istringstream stream(text);
    return sim::SceneLoader::load(stream);
}

void defaults() {
    const auto scene = load(R"({
        "dt": 0.01,
        "entities": [
            {"id":7, "name":"first", "position":[0,0,100], "velocity":[10,5,0]},
            {"id":0, "name":"second", "position":[1,2,3], "velocity":[0,0,0], "sensors":[{},{}]}
        ]
    })");
    check(scene.seed == 0 && scene.name.empty() && scene.description.empty(), "scene defaults");
    check(!scene.recording.enabled && scene.recording.sample_every_ticks == 5,
          "recording must be opt-in");
    const auto& first = scene.entities.at(0);
    check(first.id == 7 && first.attitude().isZero() && first.sensor_count() == 0, "entity defaults");
    check(first.platform_type == "generic" && first.group == "neutral" && first.model.empty(),
          "platform defaults");
    check(first.mass_kg == 0 && first.dimensions_m.isZero(), "physical defaults");
    const auto& second = scene.entities.at(1);
    check(second.id == 0 && second.sensor_count() == 2, "entity order or sensor count");
    const auto mount = second.sensor(1);
    check(mount.type == "generic" && !mount.enabled && mount.update_period_s == 0.05,
          "sensor defaults");
    check(mount.offset_m.isZero() && mount.attitude.isZero(), "mount defaults");
    sim::World world(scene);
    world.advance(1000);
    check(world.entity(7).position.isApprox(Eigen::Vector3d{100, 50, 100}), "loaded motion");
}

void platform() {
    const auto scene = load(R"({
        "dt":0.125, "seed":18446744073709551615, "name":"demo", "description":"test",
        "entities":[
            {"id":5, "name":"a", "position":[1,2,3], "velocity":[2,0,0],
             "platform_type":"vehicle", "group":"survey", "model":"rover",
             "mass_kg":42.5, "dimensions_m":[1,2,3],
             "sensors":[{"id":9, "type":"camera", "enabled":true, "offset_m":[0,0,1],
                         "attitude":[0,-0.3,0], "update_period_s":0.25}]},
            {"id":6, "name":"b", "position":[0,0,0], "velocity":[0,0,0], "sensors":[{"id":9}]}
        ]
    })");
    check(scene.name == "demo" && scene.description == "test", "scene metadata");
    check(scene.seed == std::numeric_limits<std::uint64_t>::max(), "seed precision");
    sim::World world(scene);
    world.advance(8);
    const auto saved = world.snapshot();
    check(saved.time == 1 && saved.entities.at(0).position.x() == 3, "dt was ignored");
    const auto& e = saved.entities.at(0);
    check(e.platform_type == "vehicle" && e.group == "survey" && e.model == "rover", "platform");
    check(e.mass_kg == 42.5 && e.dimensions_m == Eigen::Vector3d{1,2,3}, "physical values");
    const auto mount = e.sensor(9);
    check(mount.type == "camera" && mount.enabled && mount.update_period_s == 0.25, "sensor");
    check(mount.offset_m.z() == 1 && mount.attitude.y() == -0.3, "mount pose");
    check(!world.entity(6).sensor(9).enabled, "sensor IDs must be local to the entity");
    world.clear_entities();
    world.reset();
    check(world.entity(5).sensor(9).enabled, "mount lost after reset");
}

void attitude() {
    sim::SimulationRunner runner(load(R"({"dt":0.01,"entities":[
        {"id":4,"name":"test","position":[0,0,0],"velocity":[1,0,0],"attitude":[0.1,0.2,0.3]}
    ]})"));
    const Eigen::Vector3d initial{0.1, 0.2, 0.3};
    const Eigen::Vector3d changed{0, -1, 2};
    const auto saved = runner.snapshot();
    auto copy = runner.entity(4);
    copy.set_attitude(changed);
    check(runner.entity(4).attitude() == initial, "lookup leaked mutable state");
    runner.start();
    runner.set_entity_attitude(4, changed);
    runner.pause();
    runner.step();
    check(runner.entity(4).attitude() == changed, "step changed attitude");
    try {
        runner.set_entity_attitude(4, {0, std::numeric_limits<double>::quiet_NaN(), 0});
        throw std::runtime_error("NaN attitude accepted");
    } catch (const std::invalid_argument&) {}
    check(runner.entity(4).attitude() == changed, "invalid write changed attitude");
    check(saved.entities.at(0).attitude() == initial, "saved pose changed");
    runner.reset();
    check(runner.entity(4).attitude() == initial, "reset lost initial attitude");
}

void reject(const std::string& text, std::string_view reason) {
    try {
        (void)load(text);
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find(reason) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("accepted invalid scene: " + text);
}

void validation() {
    reject(R"({"dt":1,"entities":[],"recording":{"enabled":1}})", "recording.enabled");
    reject(R"({"dt":1,"entities":[],"recording":{"sample_every_ticks":0}})", "sample_every_ticks");
    reject(R"({"dt":1,"entities":[],"recording":{"checkpoint_every_ticks":0}})", "checkpoint_every_ticks");
    reject(R"({"dt":1,"entities":[],"recording":{"queue_capacity":-1}})", "queue_capacity");
    reject("{", "parse error");
    reject(R"({"dt":0,"entities":[]})", "dt");
    reject(R"({"dt":0.1,"seed":-1,"entities":[]})", "seed");
    reject(R"({"dt":0.1})", "entities");
    reject(R"({"dt":0.1,"entities":[{"id":3}]})", "name");
    reject(R"({"dt":0.1,"entities":[{"id":1.5}]})", "id");
    reject(R"({"dt":0.1,"entities":[{"id":-1}]})", "id");
    reject(R"({"dt":0.1,"entities":[{"id":1,"name":"a","position":[1,2]}]})", "position");
    const std::string item = R"({"id":1,"name":"a","position":[0,0,0],"velocity":[1,2,3])";
    const std::string start = R"({"dt":0.1,"entities":[)" + item;
    reject(start + "}," + item + "}]}", "entities[1]: duplicate");
    reject(start + R"(,"attitude":[true,0,0]}]})", "attitude[0]");
    reject(start + R"(,"platform_type":null}]})", "platform_type");
    reject(start + R"(,"mass_kg":-1}]})", "mass_kg");
    reject(start + R"(,"dimensions_m":[-1,0,0]}]})", "dimensions_m");
    reject(start + R"(,"sensors":[{"id":1},{"id":1}]}]})", "sensors[1]: duplicate");
    reject(start + R"(,"sensors":[{"enabled":1}]}]})", "enabled");
    reject(start + R"(,"sensors":[{"update_period_s":0}]}]})", "update_period_s");
    reject(start + R"(,"sensors":[{"type":"camera","radar":{}}]}]})", "radar");
    reject(start + R"(,"emitter_modes":[{"tick":1,"mode":"bad"}]}]})", "emitter_modes");
    reject(start + R"(,"emitter_modes":[{"tick":0,"mode":"a"},{"tick":0,"mode":"b"}]}]})",
           "emitter_modes");
    const auto radar = start + R"(,"sensors":[{"type":"radar","radar":)";
    reject(radar + R"({"mode_receiver":{"a":[0.3,0.4]}}}]}]})", "mode_receiver");
    reject(radar + R"({"no_signal_class":0}}]}]})", "no_signal_class");
    reject(radar + R"({"iq_receiver":false}}]}]})", "iq_receiver");
    reject(radar + R"({"iq_receiver":{"noise_power":0}}}]}]})", "iq_receiver");
    reject(radar + R"({"iq_receiver":{"signal_power":-1}}}]}]})", "iq_receiver");
    reject(radar + R"({"iq_receiver":{},"mode_receiver":{"vs":[1]}}}]}]})", "iq_receiver");
    reject(radar + R"({"no_signal_class":1,"mode_receiver":{"a":[1]}}}]}]})", "no_signal_class");
    reject(radar + R"({"mode_receiver":{"a":[1.0],"b":[0.5,0.5]}}}]}]})", "mode_receiver");
    reject(radar + "null}]}]}", "radar");
    reject(radar + R"({"detection_probability":-0.1}}]}]})", "detection_probability");
    reject(radar + R"({"detection_probability":1.1}}]}]})", "detection_probability");
    reject(radar + R"({"range_std_m":-1}}]}]})", "standard deviations");
    reject(radar + R"({"azimuth_std_rad":-1}}]}]})", "standard deviations");
    reject(radar + R"({"elevation_std_rad":-1}}]}]})", "standard deviations");
    reject(radar + R"({"false_alarms_per_scan":-1}}]}]})", "false_alarms_per_scan");
    reject(radar + R"({"false_alarms_per_scan":1e20}}]}]})", "false_alarms_per_scan");
    reject(radar + R"({"false_alarm_max_range_m":0}}]}]})", "false_alarm_max_range_m");
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected a test name");
    const std::string_view name = argv[1];
    if (name == "defaults") defaults();
    else if (name == "platform") platform();
    else if (name == "attitude") attitude();
    else if (name == "validation") validation();
    else throw std::invalid_argument("unknown test name");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
