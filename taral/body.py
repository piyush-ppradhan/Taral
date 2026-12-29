"""Immersed bodies defined by signed distance functions, and their Boundary Data Immersion Method (BDIM) fields."""

import jax
import jax.numpy as jnp


class Body:
    """
    Immersed body defined by a signed distance function (negative inside).

    Bodies combine with ``a | b`` (union), ``a & b`` (intersection), ``a - b`` (difference) and ``-a`` (complement).

    Parameters
    ----------
    sdf : callable
        ``sdf(x, t)``, the distance from point ``x`` of shape ``(dim,)`` to the surface.
    motion : callable, optional
        ``motion(x, t)``, the map from the point ``x`` to the body-fixed point passed to ``sdf``. The body velocity follows from it.
    """

    def __init__(self, sdf, motion=None):
        self.sdf, self.motion = sdf, motion

    def distance(self, x, t):
        """Return the signed distance from ``x`` to the surface at time ``t``."""
        return self.sdf(self.motion(x, t) if self.motion else x, t)

    def measure(self, x, t):
        """
        Return the distance, normal and velocity of the body at a point.

        Parameters
        ----------
        x : jax.Array
            Point of shape ``(dim,)``.
        t : float
            Time.

        Returns
        -------
        d : jax.Array
            Distance, normalised by the gradient of ``sdf`` so that an approximate ``sdf`` is allowed.
        n, v : jax.Array
            Outward normal and velocity, of shape ``(dim,)``.
        """
        d, g = jax.value_and_grad(self.distance)(x, t)
        m = jnp.sqrt(jnp.sum(g**2))
        ok = jnp.isfinite(m) & (m > 0)  # False where the sdf is not differentiable
        m = jnp.where(ok, m, 1)
        v = jnp.zeros_like(x)
        if self.motion:  # a material point keeps its body-fixed position: J v + d(motion)/dt = 0
            rate = jax.jvp(lambda s: self.motion(x, s), (t,), (jnp.ones_like(t),))[1]
            v = jnp.where(ok, -_solve(jax.jacfwd(self.motion)(x, t), rate), 0)
        return d / m, jnp.where(ok, g / m, 0), v

    def is_moving(self, dim, dtype):
        """Return whether the distance depends on time."""
        jaxpr = jax.make_jaxpr(self.distance)(jnp.zeros(dim, dtype), jnp.zeros((), dtype)).jaxpr
        return any(v is jaxpr.invars[1] for eqn in jaxpr.eqns for v in eqn.invars)

    def __or__(self, other):
        return _Combined(self, other, 1)

    def __and__(self, other):
        return _Combined(self, other, -1)

    def __neg__(self):
        return _Complement(self)

    def __sub__(self, other):
        return self & -other


class _Combined(Body):
    """Union (``sign=1``) or intersection (``sign=-1``) of two bodies."""

    def __init__(self, a, b, sign):
        self.a, self.b, self.sign = a, b, sign

    def distance(self, x, t):
        return (jnp.minimum if self.sign > 0 else jnp.maximum)(self.a.distance(x, t), self.b.distance(x, t))

    def measure(self, x, t):
        a, b = self.a.measure(x, t), self.b.measure(x, t)
        return tuple(jnp.where(self.sign * a[0] <= self.sign * b[0], p, q) for p, q in zip(a, b))


class _Complement(Body):
    """Everything outside a body."""

    def __init__(self, a):
        self.a = a

    def distance(self, x, t):
        return -self.a.distance(x, t)

    def measure(self, x, t):
        d, n, v = self.a.measure(x, t)
        return -d, -n, v


def _solve(a, b):
    """Solve a 2x2 or 3x3 system with Cramer's rule (batched LAPACK calls are slow on GPUs)."""
    if b.size == 2:
        return jnp.stack([a[1, 1] * b[0] - a[0, 1] * b[1], a[0, 0] * b[1] - a[1, 0] * b[0]]) / (a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0])
    p, q, r = a.T
    return jnp.stack([b @ jnp.cross(q, r), p @ jnp.cross(b, r), p @ jnp.cross(q, b)]) / (p @ jnp.cross(q, r))


def kernel_moment_0(d, eps):
    """Return the zeroth moment of the BDIM kernel: 0 in the solid, 1 in the fluid."""
    s = d / eps
    inner = (1 + s + jnp.sin(jnp.pi * s) / jnp.pi) / 2
    return jnp.where(s < -1 + jnp.sqrt(jnp.finfo(d.dtype).eps), 0, jnp.where(s >= 1, 1, inner))


def kernel_moment_1(d, eps):
    """Return the first moment of the BDIM kernel, zero away from the surface."""
    s = jnp.clip(d / eps, -1, 1)
    return eps * ((1 - s**2) / 4 - (s * jnp.sin(jnp.pi * s) + (1 + jnp.cos(jnp.pi * s)) / jnp.pi) / (2 * jnp.pi))


def at_points(function, grid, component, dtype):
    """Evaluate ``function(x)`` of a point on every cell centre (``component=None``) or face of a velocity component."""
    x = jnp.stack(jnp.broadcast_arrays(*grid.coordinates(component, dtype)), -1)
    for _ in range(grid.dim):
        function = jax.vmap(function)
    return function(x)


def on_domain_face(grid, i):
    """Return a mask of the lower domain face normal to ``i``, where the boundary condition sets velocity component ``i``."""
    return (grid.index(i) == 0) & (not grid.periodic[i])


def open_fractions(grid, dtype):
    """Return the zeroth moments of a domain without a body: 1, except 0 on the non-periodic domain faces."""
    return [jnp.where(on_domain_face(grid, i), 0, 1).astype(dtype) for i in range(grid.dim)]


def measure_body(body, grid, t, eps, dtype):
    """
    Evaluate the BDIM fields of a body on the velocity faces.

    Parameters
    ----------
    body : Body
        Immersed body.
    grid : Grid
        Cell layout.
    t : jax.Array
        Time.
    eps : float
        Kernel half-width in cells.
    dtype : dtype
        Floating-point type.

    Returns
    -------
    mu0 : list of jax.Array
        Zeroth kernel moment for each velocity component.
    mu1 : list of jax.Array
        First kernel moment times the normal; ``mu1[i][..., j]`` for component ``i``.
    v : list of jax.Array
        Body velocity.
    """
    centre = at_points(lambda x: body.distance(x, t), grid, None, dtype)
    band = (2 + eps) ** 2  # n and v are needed only close to the surface
    mu0, mu1, v = [], [], []
    for i in range(grid.dim):
        (d, n, velocity), raw = at_points(lambda x: (body.measure(x, t), body.distance(x, t)), grid, i, dtype)
        near = centre**2 < band
        d = jnp.where(raw**2 > band, raw, d)
        d = jnp.where(abs(d) <= 0.5, d, jnp.copysign(d, centre))
        wall = on_domain_face(grid, i)
        mu0.append(jnp.where(wall, 0, jnp.where(near, kernel_moment_0(d, eps), centre >= 0)).astype(dtype))
        near &= raw**2 <= band
        mu1.append(jnp.where(near[..., None], kernel_moment_1(d, eps)[..., None] * n, 0).astype(dtype))
        v.append(jnp.where(near & ~wall, velocity[..., i], 0).astype(dtype))
    return mu0, mu1, v
