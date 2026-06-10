"""Тесты бэкенда физики и паритета Python ↔ C++."""
import importlib

import numpy as np
import pytest

from aerorace.config import EnvConfig
from aerorace import physics_backend as pb


def test_python_step_deterministic():
    cfg = EnvConfig()
    s = np.array([50.0, 50.0, 1.0, 0.0, 0.0])
    a = pb._py_step_dynamics(s, 0.5, 0.1, cfg)
    b = pb._py_step_dynamics(s, 0.5, 0.1, cfg)
    np.testing.assert_allclose(a, b)
    assert a.shape == (pb.STATE_DIM,)


def test_no_thrust_drag_reduces_speed():
    cfg = EnvConfig()
    s = np.array([50.0, 50.0, 10.0, 0.0, 0.0])
    # throttle=-1 -> нулевая тяга; сопротивление должно уменьшить |v|
    out = pb._py_step_dynamics(s, -1.0, 0.0, cfg)
    assert np.hypot(out[2], out[3]) < np.hypot(s[2], s[3])


@pytest.mark.skipif(
    importlib.util.find_spec("aerorace_native") is None,
    reason="C++-модуль aerorace_native не собран",
)
def test_cpp_python_parity():
    cfg = EnvConfig()
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = rng.uniform(-50, 50, size=pb.STATE_DIM)
        throttle, turn = rng.uniform(-1, 1, size=2)
        py_out = pb._py_step_dynamics(s, throttle, turn, cfg)
        cpp_out = pb.step_dynamics(s, throttle, turn, cfg)
        np.testing.assert_allclose(py_out, cpp_out, rtol=1e-9, atol=1e-9)
