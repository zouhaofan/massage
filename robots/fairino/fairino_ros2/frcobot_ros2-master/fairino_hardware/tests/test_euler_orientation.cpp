#include "fairino_hardware/euler_orientation.hpp"

#include <cassert>
#include <cmath>

int main() {
    using fairino_orientation::closest_equivalent_rpy;
    const auto singular = closest_equivalent_rpy(
        {36.524574, -88.359032, 146.426056},
        {-143.31, -91.64, -33.748}
    );
    assert(singular.maximum_degrees < 0.2);
    assert(std::abs(singular.degrees[0]) < 0.2);
    assert(std::abs(singular.degrees[1]) < 0.01);
    assert(std::abs(singular.degrees[2]) < 0.2);

    const auto ordinary = closest_equivalent_rpy({10, -20, 30}, {11, -21, 31});
    assert(ordinary.maximum_degrees == 1.0);

    const auto large_rotation = closest_equivalent_rpy({0, 0, 0}, {90, 0, 0});
    assert(large_rotation.maximum_degrees > 30.0);
}
