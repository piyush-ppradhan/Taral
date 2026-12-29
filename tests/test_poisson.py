import jax
import jax.numpy as jnp
import numpy as np
import pytest

from taral.body import open_fractions
from taral.grid import AXIS, Grid
from taral.poisson import apply_operator, build_levels, solve


@pytest.mark.parametrize("shape", [(64, 64), (16, 16, 16), (64, 16, 16)])
def test_recovers_linear_solution(shape):
    grid = Grid(shape, (False,) * len(shape))
    levels = build_levels(grid, open_fractions(grid, jnp.float64))
    exact = jnp.broadcast_to(grid.index(0).astype(float), shape)
    x, cycles = solve(levels, jnp.zeros(shape), apply_operator(levels[0], exact), tol=1e-6)
    np.testing.assert_allclose(x - x.mean(), exact - exact.mean(), atol=1e-4)
    assert cycles <= 14


def test_convergence_matches_waterlily():
    # A direction that halves only once converges slowly: largest residual of WaterLily.jl's MultiLevelPoisson after 8 cycles
    grid = Grid((64, 16, 6), (False,) * 3)
    levels = build_levels(grid, open_fractions(grid, jnp.float64))
    z = apply_operator(levels[0], jnp.broadcast_to(grid.index(0).astype(float), grid.shape))
    x, _ = solve(levels, jnp.zeros(grid.shape), z, tol=1e-6, max_cycles=8)
    np.testing.assert_allclose(jnp.abs(z - apply_operator(levels[0], x)).max(), 0.05605538483303417, rtol=1e-8)


def test_operator_annihilates_constants_and_skips_solid():
    grid = Grid((16, 16), (True, False))
    L = [jnp.broadcast_to(a, grid.shape) for a in open_fractions(grid, jnp.float64)]
    L = [a.at[4:9, 4:9].set(0) for a in L]
    levels = build_levels(grid, L)
    assert jnp.all(apply_operator(levels[0], jnp.full(grid.shape, 3.0)) == 0)
    assert jnp.all(levels[0].inv_diag[4:8, 4:8] == 0) and levels[0].inv_diag[8, 8] != 0


def test_split_solve_is_identical():
    shape = (128, 32, 16)
    z = jax.random.normal(jax.random.key(0), shape, jnp.float64)

    def run(n_devices):
        grid = Grid(shape, (False, True, False), n_devices)

        def local(z):
            levels = build_levels(grid, open_fractions(grid, z.dtype))
            return solve(levels, jnp.zeros_like(z), z)

        if n_devices > 1:
            P = jax.sharding.PartitionSpec
            mesh = jax.sharding.Mesh(jax.devices()[:n_devices], (AXIS,))
            local = jax.shard_map(local, mesh=mesh, in_specs=P(AXIS), out_specs=(P(AXIS), P()))
        return jax.jit(local)(z)

    (x1, n1), (x2, n2) = run(1), run(2)
    assert n1 == n2
    np.testing.assert_allclose(x1, x2, atol=1e-10)
