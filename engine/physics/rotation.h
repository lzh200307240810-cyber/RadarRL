#pragma once

#include <Eigen/Geometry>

namespace sim {

inline Eigen::Matrix3d rotation(const Eigen::Vector3d& rpy) {
    using Eigen::AngleAxisd;
    using Eigen::Vector3d;
    return (AngleAxisd(rpy.z(), Vector3d::UnitZ()) *
            AngleAxisd(rpy.y(), Vector3d::UnitY()) *
            AngleAxisd(rpy.x(), Vector3d::UnitX())).toRotationMatrix();
}

}  // namespace sim
