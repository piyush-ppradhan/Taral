"""Geometric multigrid solver for the variable-coefficient pressure Poisson equation (WaterLily's ``MultiLevelPoisson``)."""

from dataclasses import replace
from math import prod
from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from .grid import AXIS, Grid, cut

# Levels with fewer cells are solved redundantly on every device: a halo exchange costs more than the work it splits
GATHER_CELLS = 32**3
SWEEPS = 4  # Gauss-Seidel sweeps per smoothing


class Level(NamedTuple):
    """
    One multigrid level of ``A x = sum_j d_j(L_j d_j x)``.

    With several devices, the coefficients include ``halo`` ghost layers on both sides along x. The smoother then exchanges one deep
    halo instead of one layer per sweep, and repeats the work of the neighbour in it: latency costs more than arithmetic.

    Parameters
    ----------
    grid : Grid
        Cell layout of the level.
    L : list of jax.Array
        Face coefficients; ``L[j]`` has the ``n + 1`` faces along ``j`` and may have size 1 in directions where it is uniform.
    inv_diag : jax.Array
        Inverse diagonal of ``A``, zero in cells that are not solved (inside a solid).
    """

    grid: Grid
    L: list
    inv_diag: jnp.ndarray

    @property
    def halo(self):
        """Number of ghost layers along x."""
        return _halo(self.grid)

    def faces(self, j, ghosts=0):
        """Return the coefficients of the faces along ``j`` of the cells with ``ghosts`` layers along x."""
        return _trim(self.L[j], self.halo - ghosts)

    def smoothing(self, ghosts=0):
        """Return the inverse diagonal in the cells with ``ghosts`` layers along x."""
        return _trim(self.inv_diag, self.halo - ghosts)


def _halo(grid):
    return min(SWEEPS + 1, grid.local_shape[0] - 1) if grid.n_devices > 1 else 0


def _trim(a, n):
    """Remove ``n`` layers on both sides along x, unless ``a`` is uniform along it."""
    return a[n : a.shape[0] - n] if a.shape[0] > 1 else a


def _coarsen(a, axis):
    """Sum pairs of cells along ``axis``; a uniform direction has size 1."""
    if a.shape[axis] == 1:
        return 2 * a
    return a.reshape(*a.shape[:axis], -1, 2, *a.shape[axis + 1 :]).sum(axis + 1)


def _gather(a):
    return lax.all_gather(a, AXIS, axis=0, tiled=True)


def build_levels(grid, L, max_levels=11):
    """
    Build the multigrid hierarchy, halving every direction that is still divisible.

    Parameters
    ----------
    grid : Grid
        Finest grid.
    L : list of jax.Array
        Coefficients on the lower cell faces, zero on the non-periodic domain faces.
    max_levels : int
        Maximum number of levels.

    Returns
    -------
    list of Level
    """
    levels = []
    while True:
        halo = _halo(grid)
        below, above = grid.neighbours(L[0], 0, halo + 1)
        faces = [jnp.concatenate([below[1:], L[0], above])]
        for j, a in enumerate(L[1:], 1):
            a = grid.pad(a, 0, halo) if halo and a.shape[0] > 1 else a
            faces.append(jnp.concatenate([a, cut(a, j, None, 1)], j))
        diag = -sum(cut(a, j, None, -1) + cut(a, j, 1) for j, a in enumerate(faces))
        levels.append(Level(grid, faces, jnp.where(diag == 0, 0, 1 / jnp.where(diag == 0, 1, diag))))
        halve = [n % 2 == 0 and n > 2 for n in grid.shape]
        if not any(halve) or len(levels) == max_levels:
            return levels
        shape = tuple(n // 2 if h else n for n, h in zip(grid.shape, halve))
        n_local = grid.local_shape[0]
        if grid.n_devices > 1 and (prod(shape) < GATHER_CELLS or n_local < 4 or (halve[0] and n_local % 2)):
            L = [_gather(L[0])] + [_gather(a) if a.shape[0] > 1 else a for a in L[1:]]
            grid = replace(grid, n_devices=1)
        for j, a in enumerate(L):
            for k in range(grid.dim):
                if halve[k]:
                    a = a[(slice(None),) * k + (slice(None, None, 2),)] / 2 if k == j else _coarsen(a, k)
            L[j] = a
        grid = replace(grid, shape=shape)


def _halved(fine, coarse):
    return [k for k in range(fine.grid.dim) if coarse.grid.shape[k] < fine.grid.shape[k]]


def _restrict(fine, coarse, r):
    if fine.grid.n_devices > coarse.grid.n_devices:
        r = _gather(r)
    for k in _halved(fine, coarse):
        r = _coarsen(r, k)
    return r


def _prolongate(fine, coarse, x):
    for k in _halved(fine, coarse):
        x = jnp.repeat(x, 2, k)
    if fine.grid.n_devices > coarse.grid.n_devices:
        n = fine.grid.local_shape[0]
        x = lax.dynamic_slice_in_dim(x, fine.grid.rank * n, n, 0)
    return x


def _stencil(level, x, ghosts):
    """
    Return the centre values and, per direction, the coefficients and values below and above them.

    ``x`` has ``ghosts > 0`` layers along x, one more than the results.
    """
    centre, sides = cut(x, 0, 1, -1), []
    for j in range(level.grid.dim):
        a, p = level.faces(j, ghosts - 1), level.grid.pad(centre, j) if j else x
        sides.append((cut(a, j, None, -1), cut(a, j, 1), cut(p, j, None, -2), cut(p, j, 2)))
    return centre, sides


def apply_operator(level, x, ghosts=0):
    """Return ``A x`` in the cells of this device; ``x`` has ``ghosts`` layers along x."""
    x = _trim(x, ghosts - 1) if ghosts else level.grid.pad(x, 0)
    centre, sides = _stencil(level, x, 1)
    return sum(high * (above - centre) - low * (centre - below) for low, high, below, above in sides)


def _increment(level, x, r, e, omega=1, ghosts=0):
    return x + omega * _trim(e, ghosts), r - omega * apply_operator(level, e, ghosts)


def _smooth(level, x, r, omega):
    """Red-black Gauss-Seidel sweeps on the correction, then one relaxed increment."""
    grid, halo = level.grid, level.halo
    source = grid.pad(r, 0, halo) if halo else r
    e, ghosts = source * level.inv_diag, halo
    for sweep in range(1, SWEEPS + 1):
        if not ghosts:
            ghosts = max(halo, 1)
            e = grid.pad(e, 0, ghosts)
        centre, sides = _stencil(level, e, ghosts)
        ghosts -= 1
        s = _trim(source, halo - ghosts)
        for low, high, below, above in sides:
            s = s - low * below - high * above
        colour = grid.index(0, ghosts) % grid.shape[0] + sum(grid.index(k) for k in range(1, grid.dim))
        e = jnp.where((colour + sweep) % 2 == 1, s * level.smoothing(ghosts), centre)
    return _increment(level, x, r, e, omega, ghosts)


def _v_cycle(levels, x, r, omega):
    fine, coarse = levels[:2]
    x, r = _increment(fine, x, r, r * fine.smoothing())
    r_coarse = _restrict(fine, coarse, r)
    x_coarse = jnp.zeros_like(r_coarse)
    if len(levels) > 2:
        x_coarse, r_coarse = _v_cycle(levels[1:], x_coarse, r_coarse, omega)
    x_coarse, _ = _smooth(coarse, x_coarse, r_coarse, omega)
    return _increment(fine, x, r, _prolongate(fine, coarse, x_coarse), omega)


def solve(levels, x, z, tol=2e-3, max_cycles=32):
    """
    Solve ``A x = z`` with V-cycles, starting from ``x``.

    Parameters
    ----------
    levels : list of Level
        Hierarchy from `build_levels`.
    x, z : jax.Array
        Initial guess and right-hand side.
    tol : float
        Tolerance on the largest residual; the mean absolute residual must fall below ``tol / 10``.
    max_cycles : int
        Maximum number of V-cycles.

    Returns
    -------
    x : jax.Array
        Solution.
    cycles : jax.Array
        Number of V-cycles used.
    """
    level = levels[0]
    grid, active = level.grid, level.smoothing() != 0
    r = jnp.where(active, z - apply_operator(level, x), 0)
    # The singular system is solvable only if the residual sums to zero: spread the imbalance over the solved cells
    r = jnp.where(active, r - grid.sum(r) / grid.sum(active), 0)
    mean_tol = tol / 10 * prod(grid.shape)

    def unconverged(carry):
        *_, l1, l_max, _, n = carry
        return (n == 0) | ((n < max_cycles) & ((l1 >= mean_tol) | (l_max >= tol)))

    def cycle(carry):
        x, r, l1_old, _, omega, n = carry
        x, r = _smooth(level, *_v_cycle(levels, x, r, omega), omega)
        l1, l_max = grid.sum(abs(r)), grid.max(abs(r))
        omega = jnp.where(l1 < l1_old, jnp.minimum(1, 1.02 * omega), jnp.maximum(0.2, 0.9 * omega))
        return x, r, l1, l_max, omega, n + 1

    one = jnp.ones((), x.dtype)
    x, *_, cycles = lax.while_loop(unconverged, cycle, (x, r, grid.sum(abs(r)), one, one, jnp.int32(0)))
    return x, cycles
