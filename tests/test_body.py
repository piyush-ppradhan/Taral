import jax.numpy as jnp
import numpy as np

from taral import Body
from taral.body import _solve, kernel_moment_0, kernel_moment_1


def sphere(*centre):
    return Body(lambda x, t: jnp.linalg.norm(x - jnp.array(centre)) - 1)


def test_set_operations():
    a, b, x, t = sphere(0.0, 0.0), sphere(1.0, 0.0), jnp.array([1.5, 0.0]), jnp.array(0.0)
    values = {"or": -0.5, "and": 0.5, "sub": 0.5, "neg": -0.5}
    for body, value in zip((a | b, a & b, a - b, -a), values.values()):
        assert body.distance(x, t) == value == body.measure(x, t)[0]
    np.testing.assert_allclose((a | b).measure(x, t)[1], [1, 0])
    np.testing.assert_allclose((-a).measure(x, t)[1], [-1, 0])


def test_measure_velocity_and_normalisation():
    body = Body(lambda x, t: 3 * (x[1] - 1), lambda x, t: jnp.stack([x[0], x[1] - 2 * t]))
    d, n, v = body.measure(jnp.array([0.0, 5.0]), jnp.array(1.0))
    np.testing.assert_allclose(d, 2)
    np.testing.assert_allclose(n, [0, 1])
    np.testing.assert_allclose(v, [0, 2])
    assert jnp.all(jnp.isfinite(jnp.concatenate([a.ravel() for a in sphere(0.0, 0.0).measure(jnp.zeros(2), jnp.array(0.0))])))


def test_moving_detection():
    still = sphere(0.0, 0.0)
    rotated = Body(still.sdf, lambda x, t: x[::-1])
    moving = Body(still.sdf, lambda x, t: x - t)
    pulsating = Body(lambda x, t: jnp.linalg.norm(x) - jnp.sin(t))
    assert not any(b.is_moving(2, jnp.float32) for b in (still, rotated, -still))
    assert all(b.is_moving(2, jnp.float32) for b in (moving, pulsating, still | moving, -moving))


def test_solve():
    rng = np.random.default_rng(1)
    for dim in (2, 3):
        a, b = rng.normal(size=(dim, dim)), rng.normal(size=dim)
        np.testing.assert_allclose(_solve(jnp.array(a), jnp.array(b)), np.linalg.solve(a, b))


def test_kernel_moments():
    d = jnp.linspace(-3, 3, 13)
    mu0, mu1 = kernel_moment_0(d, 2.0), kernel_moment_1(d, 2.0)
    np.testing.assert_allclose(mu0 + mu0[::-1], 1)
    assert jnp.all(jnp.diff(mu0) >= 0) and mu0[0] == 0 and mu0[-1] == 1
    np.testing.assert_allclose(mu1, mu1[::-1], atol=1e-15)
    np.testing.assert_allclose(mu1[jnp.array([0, -1])], 0, atol=1e-15)
