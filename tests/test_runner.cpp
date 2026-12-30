#include "core/simulation_runner.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>

using namespace std::chrono_literals;
using Clock = sim::SimulationScheduler::Clock;
using State = sim::SimulationRunner::State;
const sim::Scene scene{0.01, {{1, "target", {0, 0, 100}, {10, 5, 0}}}};

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void deadlines() {
    sim::SimulationScheduler scheduler(0.01);
    const Clock::time_point start{};
    scheduler.rebase(17, start);
    check(scheduler.next_deadline(17) == start + 10ms, "first deadline");
    check(scheduler.next_deadline(1016) == start + 10s, "accumulated drift");
    scheduler.set_time_scale(2.0, 1017, start + 10s);
    check(scheduler.next_deadline(1017) == start + 10005ms, "double speed");
    scheduler.set_time_scale(0.5, 1018, start + 11s);
    check(scheduler.next_deadline(1018) == start + 11020ms, "half speed");
    for (double scale : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
        try {
            scheduler.set_time_scale(scale, 1018, start);
            throw std::runtime_error("invalid time scale accepted");
        } catch (const std::invalid_argument&) {
            check(scheduler.time_scale() == 0.5, "invalid scale changed state");
        }
    }
}

void controls() {
    sim::SimulationRunner runner(scene);
    runner.start();
    try {
        runner.step();
        throw std::runtime_error("manual step while running");
    } catch (const std::logic_error&) {}
    runner.pause();
    const auto saved = runner.snapshot();
    std::this_thread::sleep_for(150ms);
    check(runner.snapshot().tick == saved.tick, "pause advanced clock");
    runner.step();
    const auto stepped = runner.snapshot();
    check(stepped.tick == saved.tick + 1, "single step count");
    check(std::abs(stepped.entities[0].position.x() - saved.entities[0].position.x()
                   - 0.1) < 1e-9, "single step position");
    runner.resume();
    std::this_thread::sleep_for(60ms);
    runner.pause();
    const auto delta = runner.snapshot().tick - stepped.tick;
    check(delta > 0 && delta < 15, "resume included paused time or did not advance");
    runner.resume();
    runner.reset();
    check(runner.state() == State::Paused && runner.snapshot().tick == 0, "reset clock");
    check(runner.snapshot().entities[0].position == scene.entities[0].position, "reset entity");
}

void snapshots() {
    sim::SimulationRunner runner(scene);
    runner.start();
    runner.set_time_scale(2.0);
    const auto first = runner.snapshot();
    sim::Tick last = first.tick;
    const auto end = Clock::now() + 250ms;
    while (Clock::now() < end) {
        const auto value = runner.snapshot();
        check(value.tick >= last && value.time == value.tick * scene.dt, "inconsistent time");
        const auto& entity = value.entities.at(0);
        const Eigen::Vector3d expected = scene.entities[0].position + entity.velocity * value.time;
        check((entity.position - expected).norm() < 1e-8, "torn snapshot");
        last = value.tick;
        std::this_thread::yield();
    }
    runner.stop();
    check(last > first.tick, "no concurrent progress");
    check(first.entities[0].position.x() < runner.snapshot().entities[0].position.x(),
          "snapshot was not independent");
}

void entities() {
    sim::SimulationRunner runner(scene);
    runner.start();
    runner.create_entity({5, "moving", {0, 0, 0}, {0, 0, 1}});
    const auto end = Clock::now() + 150ms;
    while (Clock::now() < end) {
        check(runner.create_entity({3, "temporary"}) == 3, "wrong ID");
        const auto snapshot = runner.snapshot();
        check(snapshot.entities.size() == 3 && snapshot.entities[2].id == 3, "insert not visible");
        check(runner.remove_entity(3) && !runner.has_entity(3), "remove not visible");
        std::this_thread::yield();
    }
    runner.pause();
    const auto saved = runner.snapshot();
    check(runner.entity_count() == 2 && runner.entity(5).position.z() > 0, "worker stalled");
    runner.clear_entities();
    runner.step();
    check(runner.snapshot().entities.empty(), "cleared entity reappeared");
    runner.reset();
    check(runner.state() == State::Paused && runner.entity_count() == 1, "runner reset");
    check(runner.has_entity(1) && !runner.has_entity(5), "wrong reset IDs");
    check(saved.entities[1].id == 5 && saved.entities[1].position.z() > 0, "snapshot invalidated");
}

void lifecycle() {
    sim::SimulationRunner runner(scene);
    runner.set_time_scale(0.0001);  // A pending 100 s wait must be interruptible.
    for (int i = 0; i < 10; ++i) {
        runner.start();
        runner.start();
        if (i % 2) runner.pause();
        std::this_thread::sleep_for(1ms);
        runner.stop();
        runner.stop();
        check(runner.state() == State::Stopped && runner.snapshot().tick == 0, "stop failed");
    }
    runner.start();
    std::this_thread::sleep_for(20ms);
    runner.set_time_scale(1.0);
    std::this_thread::sleep_for(100ms);
    check(runner.snapshot().tick > 0, "rate change did not wake worker");
    runner.pause();  // Destruction must also wake and join a paused worker.
}

void timing(double scale, Clock::duration duration) {
    sim::SimulationRunner runner(scene);
    runner.set_time_scale(scale);
    runner.start();
    const auto start = Clock::now();
    std::this_thread::sleep_until(start + duration);
    runner.pause();
    const double wall = std::chrono::duration<double>(Clock::now() - start).count();
    const auto value = runner.snapshot();
    const double error = std::abs(value.time - wall * scale);
    std::cout << scale << "x wall=" << wall << " s, simulated=" << value.time
              << " s, error=" << error * 1000 << " ms\n";
    check(error < 0.05, "timing error reached 50 ms");
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected a test name");
    const std::string_view name = argv[1];
    if (name == "deadlines") deadlines();
    else if (name == "controls") controls();
    else if (name == "snapshots") snapshots();
    else if (name == "entities") entities();
    else if (name == "lifecycle") lifecycle();
    else if (name == "realtime") timing(1.0, 10s);
    else if (name == "double_speed") timing(2.0, 5s);
    else throw std::invalid_argument("unknown test name");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
