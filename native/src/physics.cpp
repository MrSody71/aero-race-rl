#include "physics.hpp"

#include <cmath>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace aerorace {

State step_dynamics(const State& s, double throttle, double turn, double dt,
                    double turn_rate, double max_thrust, double drag, double max_speed) {
    double x = s[0], y = s[1], vx = s[2], vy = s[3], heading = s[4];

    heading += turn * turn_rate * dt;

    double thrust = (throttle + 1.0) * 0.5 * max_thrust;
    double ax = std::cos(heading) * thrust;
    double ay = std::sin(heading) * thrust;

    vx += ax * dt;
    vy += ay * dt;

    vx -= drag * vx * dt;
    vy -= drag * vy * dt;

    double speed = std::hypot(vx, vy);
    if (speed > max_speed) {
        double scale = max_speed / speed;
        vx *= scale;
        vy *= scale;
    }

    x += vx * dt;
    y += vy * dt;

    return {x, y, vx, vy, heading};
}

}  // namespace aerorace

namespace py = pybind11;

// Обёртка: принимает numpy-массив состояния, возвращает numpy-массив нового состояния.
static py::array_t<double> step_dynamics_py(py::array_t<double> state, double throttle, double turn,
                                            double dt, double turn_rate, double max_thrust,
                                            double drag, double max_speed) {
    auto buf = state.unchecked<1>();
    aerorace::State s{buf(0), buf(1), buf(2), buf(3), buf(4)};
    aerorace::State out =
        aerorace::step_dynamics(s, throttle, turn, dt, turn_rate, max_thrust, drag, max_speed);

    auto result = py::array_t<double>(5);
    auto r = result.mutable_unchecked<1>();
    for (int i = 0; i < 5; ++i) r(i) = out[i];
    return result;
}

PYBIND11_MODULE(aerorace_native, m) {
    m.doc() = "C++-ядро физики AeroRace (ускоритель)";
    m.def("step_dynamics", &step_dynamics_py, "Один шаг кинематики самолёта",
          py::arg("state"), py::arg("throttle"), py::arg("turn"), py::arg("dt"),
          py::arg("turn_rate"), py::arg("max_thrust"), py::arg("drag"), py::arg("max_speed"));
}
