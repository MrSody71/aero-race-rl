#pragma once
#include <array>

namespace aerorace {

// Состояние: [x, y, vx, vy, heading]
using State = std::array<double, 5>;

// Один шаг кинематики. Семантика обязана совпадать с Python-реализацией
// (aerorace.physics_backend._py_step_dynamics).
State step_dynamics(const State& s, double throttle, double turn, double dt,
                    double turn_rate, double max_thrust, double drag, double max_speed);

}  // namespace aerorace
