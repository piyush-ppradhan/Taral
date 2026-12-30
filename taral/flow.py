"""Finite-volume operators on the staggered grid."""

import jax.numpy as jnp

from .grid import cut


def quick(u, c, d):
    """Return the median-limited QUICK face value from the upstream, central and downstream values."""
    return _median((5 * c + 2 * d - u) / 6, c, _median(10 * c - 9 * u, c, d))


def van_leer(u, c, d):
    """Return the van Leer limited face value."""
    monotone = (c > jnp.minimum(u, d)) & (c < jnp.maximum(u, d))
    return jnp.where(monotone, c + (d - c) * (c - u) / jnp.where(monotone, d - u, 1), c)


def cds(u, c, d):
    """Return the central-difference face value."""
    return (c + d) / 2


def _median(a, b, c):
    return jnp.maximum(jnp.minimum(a, b), jnp.minimum(jnp.maximum(a, b), c))


def pad_velocity(grid, a, i, j, width, velocity, t, outflow=None):
    """
    Extend velocity component ``i`` with ghost cells along direction ``j``.

    Non-periodic domain faces prescribe the normal component and the normal gradient of the tangential components (zero for a
    uniform boundary velocity). A second ghost layer is linearly extrapolated: every upwind scheme then reduces to central
    differencing on inflow through the boundary face, which are the boundary fluxes of WaterLily.

    Parameters
    ----------
    grid : Grid
        Cell layout.
    a : jax.Array
        Velocity component, possibly already padded in the directions before ``j``.
    i, j : int
        Velocity component and padding direction.
    width : {1, 2}
        Number of ghost layers per side.
    velocity : callable
        Boundary velocity ``velocity(i, x, t)``.
    t : jax.Array
        Time.
    outflow : jax.Array, optional
        Normal velocity on the upper x face of the domain, replacing the boundary velocity there.

    Returns
    -------
    jax.Array
    """
    below, above = grid.neighbours(a, j, width)
    if not grid.periodic[j]:
        first, last, n = cut(a, j, None, 1), cut(a, j, -1), grid.shape[j]
        x = grid.coordinates(i, a.dtype, a.shape)

        def prescribed(k):  # boundary velocity in layer k along j
            layer = jnp.full((1,) * grid.dim, k + (0.0 if i == j else 0.5), a.dtype)
            plane = [layer if m == j else c for m, c in enumerate(x)]
            return jnp.broadcast_to(jnp.asarray(velocity(i, plane, t), a.dtype), first.shape)

        if i == j:
            low, high = prescribed(-1), prescribed(n) if outflow is None or j else outflow
        else:
            low, high = first + (prescribed(-1) - prescribed(0)), last + (prescribed(n) - prescribed(n - 1))
        if width == 2:
            low, high = jnp.concatenate([2 * low - first, low], j), jnp.concatenate([high, 2 * high - last], j)
        below, above = jnp.where(grid.at_edge(j, 0), low, below), jnp.where(grid.at_edge(j, 1), high, above)
    return jnp.concatenate([below, a, above], j)


def momentum_flux(u, nu, scheme):
    """
    Return the convective and viscous acceleration ``-(u . grad) u + nu laplacian(u)`` as a flux balance.

    Parameters
    ----------
    u : list of jax.Array
        Velocity components with two ghost layers on every side.
    nu : float
        Kinematic viscosity.
    scheme : callable
        Interpolation scheme ``scheme(upstream, central, downstream)``.

    Returns
    -------
    list of jax.Array
    """
    dim = len(u)

    def flux(i, j, side, extra=0):
        """Flux of component i through the lower (side 0) or upper (side 1) face j of its cells, and ``extra`` cells above them."""

        def at(a, *shifts):  # values in these cells, shifted by (axis, cells)
            offset = [2 + sum(m for k, m in shifts if k == axis) for axis in range(dim)]
            return a[tuple(slice(o, o + n - 4 + extra * (k == j)) for k, (o, n) in enumerate(zip(offset, a.shape)))]

        carrier = (at(u[j], (j, side)) + at(u[j], (j, side), (i, -1))) / 2
        uu, up, dn, dd = (at(u[i], (j, side + s)) for s in (-2, -1, 0, 1))
        return carrier * jnp.where(carrier > 0, scheme(uu, up, dn), scheme(dd, dn, up)) - nu * (dn - up)

    def balance(i, j):
        if u[0].dtype == jnp.float32:  # limited by memory bandwidth: computing each flux twice is faster than storing it
            return flux(i, j, 0) - flux(i, j, 1)
        faces = flux(i, j, 0, extra=1)  # double precision is slow on many GPUs: compute each flux once
        return cut(faces, j, None, -1) - cut(faces, j, 1)

    return [sum(balance(i, j) for j in range(dim)) for i in range(dim)]
