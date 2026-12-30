#include "core/world.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

const sim::Entity initial{1, "target", {0, 0, 100}, {10, 5, 0}};
const Eigen::Vector3d expected{100, 50, 100};

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void motion(sim::World& world) {
    world.advance(1000);
    const auto saved = world.snapshot();
    check(saved.tick == 1000 && saved.time == 10.0, "incorrect timestamp");
    const auto& target = saved.entities.at(0);
    const double error = (target.position - expected).cwiseAbs().maxCoeff();
    std::cout << "Maximum position error: " << error << " m\n";
    check(error < 1e-8, "position error");
    check(target.velocity == initial.velocity, "velocity changed");
}

void reset(sim::World& world) {
    world.advance(1000);
    const auto first = world.entity(1);
    world.reset();
    check(world.tick() == 0 && world.time() == 0, "clock reset failed");
    check(world.entity(1).position == initial.position, "position reset failed");
    check(world.entity(1).velocity == initial.velocity, "velocity reset failed");
    world.advance(1000);
    check(world.tick() == 1000 && world.time() == 10, "repeat time diverged");
    check(world.entity(1).position == first.position, "repeat run diverged");
}

void snapshot(sim::World& world) {
    world.advance(1000);
    const auto saved = world.snapshot();
    world.reset();
    world.advance();
    check(world.tick() == 1 && world.time() == 0.01, "single step failed");
    check(saved.tick == 1000 && saved.time == 10, "snapshot timestamp changed");
    const auto& target = saved.entities.at(0);
    check(target.id == initial.id && target.name == initial.name, "identity changed");
    check((target.position - expected).cwiseAbs().maxCoeff() < 1e-8, "snapshot drifted");
    check(target.velocity == initial.velocity, "snapshot velocity changed");
}

template<class Exception>
void expect_error(auto operation, const char* message) {
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void validation(sim::World& world) {
    expect_error<std::invalid_argument>([] { sim::World invalid({0.01, {initial, initial}}); },
                                        "duplicate scene ID accepted");
    for (double dt : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()}) {
        expect_error<std::invalid_argument>([dt] { sim::SimulationClock clock(dt); },
                                            "invalid dt accepted");
    }
    expect_error<std::out_of_range>([&] { (void)world.entity(2); }, "unknown ID accepted");
    expect_error<std::invalid_argument>([&] { world.advance(-1); }, "negative ticks accepted");
    world.advance(0);
    check(world.tick() == 0 && world.entity(1).position == initial.position,
          "invalid or zero step changed state");
}

void entities(sim::World& world) {
    world.advance(10);
    check(world.create_entity({7, "added", {4, 5, 6}, {0, -2, 1}}) == 7, "wrong new ID");
    world.advance(100);
    const auto saved = world.snapshot();
    check(saved.tick == 110 && saved.entities.size() == 2, "wrong snapshot");
    check(saved.entities[0].id == 1 && saved.entities[1].id == 7, "wrong insertion order");
    check(world.entity(7).position.isApprox(Eigen::Vector3d{4, 3, 7}), "new entity motion");
    check(world.remove_entity(1) && !world.has_entity(1), "initial entity not removed");
    world.advance(100);
    check(world.entity(7).position.isApprox(Eigen::Vector3d{4, 1, 8}), "survivor motion");
    world.clear_entities();
    world.advance();
    check(world.tick() == 211 && world.entity_count() == 0, "empty world stopped");
    world.create_entity({1, "replacement"});
    world.reset();
    check(world.tick() == 0 && world.entity_count() == 1, "reset retained edits");
    check(world.entity(1).name == initial.name && world.entity(1).position == initial.position,
          "reset did not restore initial entity");
    check(saved.entities[1].position.isApprox(Eigen::Vector3d{4, 3, 7}), "saved state changed");
}

int main(int argc, char** argv) try {
    if (argc != 2) {
        throw std::invalid_argument("expected a test name");
    }
    const std::string_view name = argv[1];
    sim::World world({0.01, {initial}});
    if (name == "motion") motion(world);
    else if (name == "reset") reset(world);
    else if (name == "snapshot") snapshot(world);
    else if (name == "validation") validation(world);
    else if (name == "entities") entities(world);
    else throw std::invalid_argument("unknown test name");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
