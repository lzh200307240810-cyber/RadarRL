#pragma once

#include "core/event_manager.h"
#include "entities/entity.h"
#include "signals/iq_block.h"

#include <optional>

namespace sim {

// One block per receiver and sampling instant. No per-emitter metadata.
struct ReceiverFrame {
    std::uint64_t episode_id;
    Tick tick;
    double time;
    EntityId platform_id;
    DeviceId receiver_id;
    IqBlock iq;
    EventId event_id;
    std::uint64_t channel_id;  // Public tuning of the receiver, not a source ID.
    std::optional<Eigen::Vector3d> boresight_enu;  // Own sector orientation only.
    double peak_gain_dbi = 0.;
};

}  // namespace sim
