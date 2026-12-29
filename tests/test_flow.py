import jax
import jax.numpy as jnp
import numpy as np
import pytest

from taral import Simulation, cds, quick, van_leer


class TaylorGreen(Simulation):
    def initial_velocity(self, i, x):
        k = 2 * jnp.pi / self.grid.shape[0]
        return -jnp.sin(k * x[0]) * jnp.cos(k * x[1]) if i == 0 else jnp.cos(k * x[0]) * jnp.sin(k * x[1])


def test_schemes():
    assert van_leer(1.0, 2.0, 3.0) == 2.5 and van_leer(3.0, 2.0, 1.0) == 1.5
    assert van_leer(1.0, 0.0, 1.0) == 0 and van_leer(1.0, 2.0, 1.0) == 2
    assert quick(0.0, 1.0, 2.0) == cds(0.0, 1.0, 2.0) == 1.5
    # An extrapolated upstream value turns every scheme into central differencing (boundary fluxes, see pad_velocity)
    c, d = np.random.default_rng(0).normal(size=(2, 100))
    for scheme in (quick, van_leer):
        np.testing.assert_allclose(scheme(2 * c - d, c, d), cds(None, c, d), atol=1e-14)


@pytest.mark.parametrize("n_devices", [1, 2])
def test_taylor_green_decay(n_devices):
    errors = []
    for n in (32, 64):
        sim = TaylorGreen(nx=n, ny=n, nu=n / 200, periodic=(0, 1), precision="f64", tol=1e-8, scheme=cds, n_devices=n_devices)
        start = sim.initialize()
        state = sim.advance(start, 10_000, t_end=0.2 * n)
        exact = start.u * jnp.exp(-2 * (2 * jnp.pi / n) ** 2 * sim.nu * state.time)
        errors.append(float(jnp.abs(state.u - exact).max()))
    assert errors[1] < 1e-3 and errors[0] / errors[1] > 3.5  # second order


def test_divergence_free_and_mass_conserving():
    sim = Simulation(nx=32, ny=16, nz=16, velocity=(1.0, 0.0, 0.0), nu=0.01, convective_outlet=True, precision="f64", n_devices=2)
    state = sim.advance(sim.initialize(), 3)
    np.testing.assert_allclose(state.u[0], 1, atol=1e-12)
    np.testing.assert_allclose(state.outflow, 1, atol=1e-12)


def test_body_force_accelerates_periodic_flow():
    class Forced(Simulation):
        def get_force(self, i, x, t):
            return 0.1 * t if i == 0 else 0.0

    sim = Forced(nx=16, ny=16, periodic=(0, 1), precision="f64", n_devices=1)
    state = sim.advance(sim.initialize(), 5)
    np.testing.assert_allclose(state.u[0], 0.05 * state.time**2, rtol=1e-12)


def test_vorticity_of_shear():
    class Shear(Simulation):
        def initial_velocity(self, i, x):
            return [x[1], 2 * x[2], 3 * x[0]][i]

    sim = Shear(nx=16, ny=8, nz=8, precision="f64", n_devices=2)
    omega = sim.vorticity(sim.initialize())[:, 2:-2, 2:-2, 2:-2]
    np.testing.assert_allclose(omega, np.broadcast_to(np.array([-2, -3, -1.0])[:, None, None, None], omega.shape), atol=1e-12)


@pytest.mark.parametrize("precision, compute, store", [("f32", "f4", "f4"), ("f64", "f8", "f8"), ("f64/f32", "f8", "f4")])
def test_precision(precision, compute, store):
    sim = TaylorGreen(nx=16, ny=16, nu=0.1, periodic=(0, 1), precision=precision, n_devices=2)
    state = sim.advance(sim.initialize(), 2)
    assert state.u.dtype == state.p.dtype == store and state.time.dtype == compute
    reference = TaylorGreen(nx=16, ny=16, nu=0.1, periodic=(0, 1), precision="f64", n_devices=1)
    np.testing.assert_allclose(state.u, reference.advance(reference.initialize(), 2).u, atol=1e-6)


def test_invalid_arguments():
    for kwargs in (
        dict(nx=17, ny=17),
        dict(nx=16, ny=16, n_devices=3),
        dict(nx=16, ny=16, precision="f16"),
        dict(nx=16, ny=16, velocity=(1.0,)),
        dict(nx=16, ny=16, periodic=(0,), convective_outlet=True),
    ):
        with pytest.raises(ValueError):
            Simulation(**{"n_devices": 1, **kwargs})
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(ValueError, match="x64"):
            Simulation(nx=16, ny=16, precision="f64/f32")
    finally:
        jax.config.update("jax_enable_x64", True)
