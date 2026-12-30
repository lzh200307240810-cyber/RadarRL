#include "core/simulation_runner.h"

#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace std::chrono_literals;
using sim::World;
using sim::Tick;
using sim::EventId;
using Priority = sim::EventPriority;
const sim::Scene scene{0.01, {{1, "target", {0, 0, 100}, {10, 5, 0}}}};

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Error, class Operation>
void expect_error(Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

void multirate() {
    World world(scene);
    int channel = 0, sensor = 0, belief = 0, decision = 0;
    std::string order;
    // Register in reverse order to distinguish priority from registration order.
    auto task = [&](int& calls, Tick period, Priority priority, char label) {
        world.schedule_periodic(period, [&, period, label](World& w, EventId) {
            check(w.tick() == ++calls * period, "missed or early event");
            check(std::abs(w.entity(1).position.x() - w.time() * 10) < 1e-8,
                  "callback saw pre-motion state");
            if (w.tick() == 50) order += label;
        }, priority);
    };
    task(decision, 50, Priority::Decision, 'D');
    task(belief, 5, Priority::Belief, 'B');
    task(sensor, 5, Priority::Sensor, 'S');
    task(channel, 2, Priority::Channel, 'C');
    world.advance(50);
    check(world.tick() == 50 && world.time() == 0.5 && channel == 25 && sensor == 10 &&
          belief == 10 && decision == 1 && order == "CSBD", "wrong decision interval");
    std::cout << "physics=" << world.tick() << " channel=" << channel << " sensor=" << sensor
              << " belief=" << belief << " decision=" << decision << " order=" << order << '\n';
    world.advance(7);
    world.advance(0);
    world.advance(9943);
    check(channel == 5000 && sensor == 2000 && belief == 2000 && decision == 200,
          "chunked advance drift");
}

void mutation() {
    World world(scene);
    std::string calls;
    EventId victim = 0;
    const auto periodic = world.schedule_periodic(2, [&, n = 0](World& w, EventId self) mutable {
        calls += 'A';
        if (++n == 2) {
            check(w.cancel_event(self) && !w.cancel_event(self), "self-cancellation");
            check(w.cancel_event(victim), "could not cancel another due event");
            w.schedule_once(1, [&](World& next, EventId) {
                check(next.tick() == 5, "new deadline");
                calls += 'C';
            });
        }
    });
    world.advance();
    const auto once = world.schedule_once(3, [&](World&, EventId) { calls += 'B'; });
    victim = world.schedule_once(3, [&](World&, EventId) { calls += 'X'; });
    world.advance(8);
    check(calls == "AABC", "same-priority ordering or cancellation failed");
    check(!world.cancel_event(periodic) && !world.cancel_event(once) &&
          world.pending_event_count() == 0, "stale scheduled event");
}

void reset() {
    World first(scene), second(scene);
    const auto old = first.schedule_periodic(1, [](World& w, EventId) { w.clear_entities(); });
    first.advance();
    check(first.entity_count() == 0 && second.entity_count() == 1, "shared entity state");
    int calls = 0;
    second.schedule_once(3, [&](World&, EventId) { ++calls; });
    first.reset();
    check(first.pending_event_count() == 0 && first.tick() == 0, "reset retained queue");
    first.schedule_once(2, [&](World&, EventId) { ++calls; });
    check(!first.cancel_event(old), "stale handle cancelled a new event");
    first.advance(3);
    check(first.entity_count() == 1 && calls == 1 && second.tick() == 0, "shared clock");
    second.advance(3);
    check(calls == 2, "reset changed another queue");
}

void validation() {
    World world(scene);
    auto noop = [](World&, EventId) {};
    for (Tick invalid : {0, -1}) {
        expect_error<std::invalid_argument>([&] { world.schedule_once(invalid, noop); });
        expect_error<std::invalid_argument>([&] { world.schedule_periodic(invalid, noop); });
    }
    expect_error<std::invalid_argument>([&] { world.schedule_once(1, {}); });
    world.advance();
    expect_error<std::overflow_error>([&] {
        world.schedule_periodic(std::numeric_limits<Tick>::max(), noop);
    });
    check(world.pending_event_count() == 0, "invalid event was queued");
    world.schedule_periodic(1, [](World& w, EventId) {
        expect_error<std::logic_error>([&] { w.reset(); });
        expect_error<std::logic_error>([&] { w.advance(); });
        expect_error<std::logic_error>([&] { w.finish_recording(); });
        throw std::runtime_error("callback failed");
    });
    expect_error<std::runtime_error>([&] { world.advance(10); });
    check(world.tick() == 2, "advance continued after failure");
    expect_error<std::logic_error>([&] { world.advance(); });
    world.reset();
    world.advance();
    check(world.tick() == 1, "reset did not recover");
}

void runner() {
    std::promise<void> fired;
    auto ready = fired.get_future();
    sim::SimulationRunner runner(scene);
    int calls = 0;
    const auto id = runner.schedule_periodic(2, [&](World& w, EventId) {
        check(w.tick() == 2 * ++calls, "runner cadence");
        if (calls == 2) fired.set_value();
    });
    runner.step();
    runner.start();
    check(ready.wait_for(2s) == std::future_status::ready, "worker did not dispatch events");
    runner.pause();
    check(calls == runner.snapshot().tick / 2 && runner.cancel_event(id), "pause barrier");
    runner.set_time_scale(2);
    runner.schedule_once(1, [&](World& w, EventId) {
        expect_error<std::logic_error>([&] { (void)runner.snapshot(); });
        expect_error<std::logic_error>([&] { runner.stop(); });
        w.set_entity_attitude(1, {0, 0, 1.5});
    });
    runner.step();
    check(runner.entity(1).attitude().z() == 1.5 && runner.pending_event_count() == 0,
          "manual callback");
    runner.schedule_periodic(1, [](World&, EventId) {});
    runner.reset();
    check(runner.pending_event_count() == 0, "runner reset");
    runner.stop();
}

void worker_failure() {
    std::promise<void> entered;
    auto ready = entered.get_future();
    sim::SimulationRunner runner(scene);
    runner.schedule_once(1, [&](World&, EventId) {
        entered.set_value();
        throw std::runtime_error("worker callback failed");
    });
    runner.start();
    check(ready.wait_for(2s) == std::future_status::ready, "worker never reached callback");
    expect_error<std::runtime_error>([&] { (void)runner.snapshot(); });
    check(runner.state() == sim::SimulationRunner::State::Stopped, "worker did not stop");
    expect_error<std::runtime_error>([&] { runner.stop(); });
    expect_error<std::logic_error>([&] { runner.step(); });
    runner.reset();
    runner.step();
    check(runner.snapshot().tick == 1, "worker failed to recover");
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected a test name");
    const std::string_view name = argv[1];
    if (name == "multirate") multirate();
    else if (name == "mutation") mutation();
    else if (name == "reset") reset();
    else if (name == "validation") validation();
    else if (name == "runner") runner();
    else if (name == "worker_failure") worker_failure();
    else throw std::invalid_argument("unknown test name");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
