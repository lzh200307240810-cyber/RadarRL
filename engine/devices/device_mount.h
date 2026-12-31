#pragma once

#include "devices/receiver.h"
#include "devices/transmitter.h"

#include <Eigen/Core>
#include <cstdint>
#include <string>
#include <vector>

namespace sim {

using DeviceId = std::uint64_t;

struct ModeChange {
    std::int64_t tick;
    std::string mode;
};

// IDs are local to a platform and device kind. Pose is body-relative.
struct DeviceMount {
    DeviceId id = 0;
    bool enabled = true;
    std::uint64_t channel_id = 0;
    double update_period_s = 0.05;
    Eigen::Vector3d offset_m = Eigen::Vector3d::Zero();
    Eigen::Vector3d attitude = Eigen::Vector3d::Zero();
};

struct TransmitterMount : DeviceMount {
    Transmitter transmitter;
    std::vector<ModeChange> emitter_modes;  // Empty inherits the entity timeline.
};

struct ReceiverMount : DeviceMount {
    Receiver receiver;
};

}  // namespace sim
