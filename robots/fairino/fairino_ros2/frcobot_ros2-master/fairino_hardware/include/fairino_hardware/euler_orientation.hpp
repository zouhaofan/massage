#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace fairino_orientation {

struct EulerDelta {
    std::array<double, 3> degrees;
    double maximum_degrees;
};

inline double shortest_angle_delta(double from, double to) {
    double delta = std::fmod(to - from + 180.0, 360.0);
    if (delta < 0.0) {
        delta += 360.0;
    }
    return delta - 180.0;
}

inline EulerDelta closest_equivalent_rpy(
    const std::array<double, 3>& start,
    const std::array<double, 3>& target
) {
    // XYZ Euler angles have a second representation of the same rotation.
    // Near pitch +/-90 degrees, the controller can report that representation
    // while the planned target retains the first one.
    const std::array<double, 3> equivalent = {
        target[0] + 180.0, 180.0 - target[1], target[2] + 180.0
    };
    auto delta_for = [&](const std::array<double, 3>& angles) {
        EulerDelta result{{
            shortest_angle_delta(start[0], angles[0]),
            shortest_angle_delta(start[1], angles[1]),
            shortest_angle_delta(start[2], angles[2]),
        }, 0.0};
        result.maximum_degrees = std::max({
            std::abs(result.degrees[0]),
            std::abs(result.degrees[1]),
            std::abs(result.degrees[2]),
        });
        return result;
    };
    const EulerDelta direct = delta_for(target);
    const EulerDelta alternate = delta_for(equivalent);
    return alternate.maximum_degrees < direct.maximum_degrees ? alternate : direct;
}

}  // namespace fairino_orientation
