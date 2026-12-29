"""Regression against WaterLily.jl (commit of December 2026, Float64): integral values after 25 time steps."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from taral import Body, Simulation


def circle(x, t):
    return jnp.sqrt((x[0] - 32) ** 2 + (x[1] - 32) ** 2) - 8


class Cylinder(Simulation):
    def set_body(self):
        return Body(circle)


class Accelerating(Cylinder):
    def boundary_velocity(self, i, x, t):
        return 0.5 + 0.02 * t if i == 0 else 0.0

    def get_force(self, i, x, t):
        return 0.01 * jnp.sin(0.1 * x[0]) if i == 1 else 0.0


class Moving(Simulation):
    def set_body(self):
        def motion(x, t):
            s, c = jnp.sin(0.1 * t), jnp.cos(0.1 * t)
            a, b = x[0] - 48 - 4 * jnp.sin(0.2 * t), x[1] - 32
            return jnp.stack([c * a + s * b, c * b - s * a])

        return Body(lambda x, t: jnp.sqrt((x[0] / 1.5) ** 2 + x[1] ** 2) - 6, motion)


# time, next time step, pressure force (2), total force (2); WaterLily returns the force on the fluid, hence the minus sign
CASES = {
    "cylinder": (
        Cylinder,
        dict(nx=128, ny=64, velocity=(1.0, 0.0), nu=16 / 250, convective_outlet=True),
        [10.043160891910814, 0.4115802458801951, 8.530150006483453, 0.0002113081196934985, 11.469880115608376, 3.2863685219892275e-5],
    ),
    "moving": (
        Moving,
        dict(nx=96, ny=64, nu=0.16),
        [10.665039853911624, 0.4370713061036498, 47.74424889357948, -14.241508861658547, 53.89045253094481, -6.729224203584192],
    ),
    "accelerating": (
        Accelerating,
        dict(nx=64, ny=64, nu=0.1),
        [13.24681351423076, 0.46329473278244887, 9.88891119676028, 3.5256118289906984, 12.890938449083366, 3.818771852423974],
    ),
}


@pytest.mark.parametrize("n_devices", [1, min(4, jax.device_count())])
@pytest.mark.parametrize("case", CASES)
def test_matches_waterlily(case, n_devices):
    cls, kwargs, expected = CASES[case]
    sim = cls(precision="f64", n_devices=n_devices, **kwargs)
    assert sim.moving == (case == "moving")
    previous = sim.advance(sim.initialize(), 24)
    state = sim.advance(previous)
    actual = [state.time, state.dt, *sim.pressure_force(state), *sim.total_force(previous, state)]
    np.testing.assert_allclose(np.array(actual, float), expected, rtol=1e-8, atol=1e-8)
    assert state.cycles.tolist() == [1, 1]
