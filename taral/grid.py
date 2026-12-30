"""Uniform Cartesian grid, split into slabs along x over the devices."""

from dataclasses import dataclass

import jax.numpy as jnp
from jax import lax

AXIS = "x"  # name of the device-mesh axis


def cut(a, axis, start=None, stop=None):
    """Return ``a[start:stop]`` along ``axis``."""
    return a[(slice(None),) * axis + (slice(start, stop),)]


@dataclass(frozen=True)
class Grid:
    """
    Cell layout of one grid level. Methods with ``n_devices > 1`` must run inside ``jax.shard_map``.

    Cell ``I`` has its centre at ``I + 1/2``; velocity component ``i`` lives on the lower face ``i`` of the cell. Arrays hold no ghost
    cells: they are appended on the fly, from the periodic image, the neighbouring device, or the boundary condition.

    Parameters
    ----------
    shape : tuple of int
        Global number of cells per direction.
    periodic : tuple of bool
        Periodic directions.
    n_devices : int
        Number of slabs along x. With 1, every device holds the complete grid.
    """

    shape: tuple
    periodic: tuple
    n_devices: int = 1

    @property
    def dim(self):
        """Number of spatial dimensions."""
        return len(self.shape)

    @property
    def local_shape(self):
        """Number of cells held by one device."""
        return (self.shape[0] // self.n_devices, *self.shape[1:])

    @property
    def rank(self):
        """Position of this device's slab along x."""
        return lax.axis_index(AXIS) if self.n_devices > 1 else 0

    def index(self, axis, ghosts=0):
        """Return the global cell indices along ``axis``, shaped to broadcast against a field."""
        n = self.local_shape[axis]
        offset = self.rank * n if axis == 0 else 0
        return (jnp.arange(-ghosts, n + ghosts) + offset).reshape([-1 if k == axis else 1 for k in range(self.dim)])

    def coordinates(self, component, dtype, shape=None):
        """
        Return the coordinates of the cell centres (``component=None``) or of the faces of a velocity component.

        ``shape`` is the shape of the (possibly padded) field; the result is one broadcastable array per direction.
        """
        ghosts = [(m - n) // 2 for m, n in zip(shape or self.local_shape, self.local_shape)]
        return [self.index(k, ghosts[k]).astype(dtype) + (0.0 if k == component else 0.5) for k in range(self.dim)]

    def at_edge(self, axis, side):
        """Return whether this device touches the lower (``side=0``) or upper (``side=1``) domain face normal to ``axis``."""
        return True if axis or self.n_devices == 1 else self.rank == side * (self.n_devices - 1)

    def neighbours(self, a, axis, width=1):
        """Return the ``width`` layers below and above ``a`` along ``axis``, periodic over the domain."""
        below, above = cut(a, axis, -width), cut(a, axis, None, width)
        if axis == 0 and self.n_devices > 1:
            ring = [(k, (k + 1) % self.n_devices) for k in range(self.n_devices)]
            if self.n_devices == 2:  # both neighbours are the same device: one message is faster than two
                both = lax.ppermute(jnp.concatenate([below, above]), AXIS, ring)
                return both[:width], both[width:]
            below, above = lax.ppermute(below, AXIS, ring), lax.ppermute(above, AXIS, [(b, a) for a, b in ring])
        return below, above

    def pad(self, a, axis, width=1):
        """Extend ``a`` by ``width`` periodic layers on both sides along ``axis``."""
        below, above = self.neighbours(a, axis, width)
        return jnp.concatenate([below, a, above], axis)

    def sum(self, a, axis=None):
        """Sum over the global domain."""
        s = jnp.sum(a, axis)
        return lax.psum(s, AXIS) if self.n_devices > 1 else s

    def max(self, a):
        """Maximum over the global domain."""
        m = jnp.max(a)
        return lax.pmax(m, AXIS) if self.n_devices > 1 else m
