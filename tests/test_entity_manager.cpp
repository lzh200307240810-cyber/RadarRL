#include "entities/entity_manager.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_invalid(sim::EntityManager& manager, sim::Entity entity) {
    const auto count = manager.count();
    try {
        manager.create(entity);
        throw std::runtime_error("invalid entity accepted");
    } catch (const std::invalid_argument&) {
        check(manager.count() == count, "failed insert changed count");
    }
}

int main() try {
    sim::EntityManager manager;
    check(manager.count() == 0 && !manager.remove(0), "empty manager");

    // Force vector growth and hash-table rehashing with unsorted IDs.
    for (int i = 255; i >= 0; --i) {
        const auto id = static_cast<sim::EntityId>(i);
        check(manager.create({id, std::to_string(id)}) == id, "ID changed");
    }
    auto copy = manager.get(127);
    copy.name = "edited";
    check_invalid(manager, {127, "duplicate"});
    check(manager.get(127).name == "127", "original was overwritten");
    check_invalid(manager, {256, "bad position", {0, 0, std::numeric_limits<double>::infinity()}});
    check_invalid(manager, {256, "bad velocity", {0, 0, 0},
                            {std::numeric_limits<double>::quiet_NaN(), 0, 0}});
    check(!manager.exists(256), "invalid ID was indexed");

    const auto before = manager.snapshot();
    check(manager.remove(127) && manager.remove(255) && manager.remove(0), "remove failed");
    check(!manager.remove(127) && !manager.exists(127), "removed ID still exists");
    try {
        (void)manager.get(127);
        throw std::runtime_error("removed entity was returned");
    } catch (const std::out_of_range&) {}

    manager.create({127, "replacement"});
    const auto after = manager.snapshot();
    check(before.size() == 256 && before[128].name == "127", "old snapshot changed");
    check(after.size() == 254 && after.back().id == 127, "reinsert should append");
    std::size_t position = 0;
    for (const auto& entity : before) {
        if (entity.id == 127 || entity.id == 255 || entity.id == 0) continue;
        check(after.at(position++).id == entity.id, "survivors reordered");
        check(manager.get(entity.id).id == entity.id, "stale index");
    }
    check(manager.get(127).name == "replacement", "stale ID after reuse");
    manager.clear();
    check(manager.count() == 0 && !manager.exists(127), "clear left stale state");
    manager.create({0, "new"});
    check(manager.get(0).name == "new", "cannot reuse ID after clear");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
