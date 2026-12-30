#pragma once

#include "../entities/entity.h"

namespace sim {

struct MotionModel {
    static void step(Entity& entity, double dt) {
        entity.position += entity.velocity * dt;
    }
};

}  // namespace sim
