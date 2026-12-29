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

    def window(a, j, shift, axis=None):  # interior cells plus the upper face along j, shifted along axis
        return a[tuple(slice(2 + shift * (k == axis), n - 2 + (k == j) + shift * (k == axis)) for k, n in enumerate(a.shape))]

    rate = []
    for i in range(dim):
        total = 0
        for j in range(dim):
            carrier = (window(u[j], j, 0) + window(u[j], j, -1, i)) / 2
            uu, up, dn, dd = (window(u[i], j, s, j) for s in (-2, -1, 0, 1))
            flux = carrier * jnp.where(carrier > 0, scheme(uu, up, dn), scheme(dd, dn, up)) - nu * (dn - up)
            total += cut(flux, j, None, -1) - cut(flux, j, 1)
        rate.append(total)
    return rate
