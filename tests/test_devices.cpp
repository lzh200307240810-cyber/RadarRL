#include "core/simulation_runner.h"

#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace sim;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void rejects(auto operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

Entity platform(EntityId id) {
    Entity entity{id, "platform"};
    TransmitterMount tx;
    tx.emitter_modes = {{0, "vs"}};
    tx.update_period_s = 0.04;
    entity.mount_transmitter(tx);
    ReceiverMount rx;
    rx.update_period_s = 0.02;
    entity.mount_receiver(rx);
    return entity;
}

void lifecycle() {
    World world({0.01, {platform(1)}});
    check(world.pending_event_count() == 2, "missing tasks");
    world.advance(3);
    const auto old = world.latest_receiver_frames().at(0);
    check(old.tick == 2 && old.platform_id == 1, "first receiver deadline");
    world.create_entity(platform(2));
    const auto frames = world.advance_with_observations(1, {.sample = false}).receiver_frames;
    check(frames.size() == 2 && frames[1].tick == 4, "runtime mount not aligned");
    check(world.remove_entity(2) && world.pending_event_count() == 2, "dangling tasks");
    check(world.latest_receiver_frames().size() == 1, "removed device still visible");
    world.create_entity(platform(2));
    check(world.latest_receiver_frames().size() == 1, "stale frame after ID reuse");
    world.schedule_once(2, [](World& w, EventId) { w.clear_entities(); }, EventPriority::Channel);
    world.advance(3);
    check(world.pending_event_count() == 0 && world.latest_receiver_frames().empty(), "clear failed");
    world.reset();
    check(world.pending_event_count() == 2 && world.latest_receiver_frames().empty(), "reset failed");
    world.advance(2);
    check(world.latest_receiver_frames().at(0).iq == old.iq, "reset changed seeded samples");
}

void validation() {
    auto entity = platform(1);
    rejects([&] { entity.mount_transmitter({}); });
    rejects([&] { entity.mount_receiver({}); });
    auto rx = entity.receiver(0);
    rx.id = 1;
    rx.receiver.noise_power = -1;
    rejects([&] { entity.mount_receiver(rx); });
    rx.receiver.noise_power = 1;
    rx.update_period_s = 0.015;
    entity.mount_receiver(rx);
    entity.mount_sensor({3, "radar", true});
    World world({0.01, {}});
    rejects([&] { world.create_entity(entity); });
    check(world.entity_count() == 0 && world.pending_event_count() == 0, "partial registration");
    auto host = platform(2);
    auto tx = host.transmitter(0);
    tx.id = 2;
    tx.enabled = false;
    host.mount_transmitter(tx);
    world.create_entity(host);
    check(world.entity(2).transmitter_count() == 2 && world.pending_event_count() == 2,
          "disabled transmitter scheduled");
}

void scheduling() {
    auto first = platform(1);
    auto second = platform(2);
    first.mount_sensor({0, "radar", true});
    second.mount_sensor({0, "radar", true});
    second.mount_sensor({1, "radar", false});
    auto disabled = second.receiver(0);
    disabled.enabled = false;
    disabled.id = 1;
    second.mount_receiver(disabled);
    World world({0.01, {first, second}});
    const auto tasks = world.pending_event_count();
    const DeviceSchedule plan{.radars = {{1, 0}}, .receivers = {{2, 0}}};
    const auto batch = world.advance_with_observations(5, {.capture_truth = true, .schedule = plan});
    check(batch.frames.size() == 2 && batch.truth.size() == 2, "lost radar opportunity");
    check(batch.frames[0].sampled && !batch.frames[1].sampled, "wrong platform sampled");
    check(batch.receiver_frames.size() == 2 && batch.receiver_frames[0].platform_id == 2 &&
          batch.receiver_frames[1].tick == 4, "wrong receiver selected");
    check(world.latest_receiver_frames().size() == 1, "idle receiver synthesized a block");

    for (const auto& invalid : {DeviceSchedule{.radars = {{2, 1}}},
                                DeviceSchedule{.receivers = {{2, 1}}},
                                DeviceSchedule{.receivers = {{99, 0}}}}) {
        rejects([&] { (void)world.advance_with_observations(5, {.schedule = invalid}); });
    }
    rejects([&] { (void)world.advance_with_observations(5, {.sample = false, .schedule = plan}); });
    check(world.tick() == 5 && world.pending_event_count() == tasks, "invalid action advanced clock");
    const auto idle = world.advance_with_observations(6, {.schedule = DeviceSchedule{}});
    check(idle.receiver_frames.empty() && !idle.frames.at(0).sampled, "empty plan took samples");
    check(world.latest_receiver_frames().at(0).tick == 4 &&
          world.latest_sensor_scans().at(0).tick == 5, "idle changed latest sample");
    world.advance(4);
    check(world.latest_receiver_frames().size() == 2 &&
          world.latest_receiver_frames().at(0).tick == 14 &&
          world.latest_sensor_scans().size() == 2, "schedule leaked into normal advance");
    check(world.pending_event_count() == tasks, "scheduling changed periodic tasks");
    world.reset();
    const auto restored = world.advance_with_observations(5);
    check(restored.receiver_frames.size() == 4 && restored.frames.at(1).sampled,
          "reset did not restore default sampling");
}

void runner() {
    SimulationRunner runner({0.01, {platform(1), platform(2)}});
    runner.step();
    check(runner.latest_receiver_frames().empty(), "early samples");
    runner.step();
    const auto samples = runner.latest_receiver_frames();
    check(samples.size() == 2 && samples[0].iq.size() == IqFormat::samples, "missing samples");
    runner.reset();
    check(runner.latest_receiver_frames().empty() && samples[0].tick == 2, "runner ownership");
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string_view name = argc == 2 ? argv[1] : "";
    if (name == "lifecycle") lifecycle();
    else if (name == "validation") validation();
    else if (name == "scheduling") scheduling();
    else if (name == "runner") runner();
    else throw std::invalid_argument("unknown device test");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
