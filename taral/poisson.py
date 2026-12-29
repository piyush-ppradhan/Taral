"""Geometric multigrid solver for the variable-coefficient pressure Poisson equation (WaterLily's ``MultiLevelPoisson``)."""

from dataclasses import replace
from math import prod
from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from .grid import AXIS, Grid, cut

# Levels with fewer cells are solved redundantly on every device: a halo exchange costs more than the work it splits
GATHER_CELLS = 32**3


class Level(NamedTuple):
    """
    One multigrid level of ``A x = sum_j d_j(L_j d_j x)``.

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
        faces = [jnp.concatenate([a, grid.neighbours(a, j)[1]], j) for j, a in enumerate(L)]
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


def apply_operator(level, x):
    """Return ``A x``."""
    out = 0
    for j, a in enumerate(level.L):
        flux = a * jnp.diff(level.grid.pad(x, j), axis=j)
        out += cut(flux, j, 1) - cut(flux, j, None, -1)
    return out


def _increment(level, x, r, e, omega=1):
    return x + omega * e, r - omega * apply_operator(level, e)


def _smooth(level, x, r, omega, sweeps=4):
    """Red-black Gauss-Seidel sweeps on the correction, then one relaxed increment."""
    grid, colour = level.grid, sum(level.grid.index(k) for k in range(level.grid.dim))
    e = r * level.inv_diag
    for sweep in range(1, sweeps + 1):
        s = r
        for j, a in enumerate(level.L):
            p = grid.pad(e, j)
            s = s - cut(a, j, None, -1) * cut(p, j, None, -2) - cut(a, j, 1) * cut(p, j, 2)
        e = jnp.where((colour + sweep) % 2 == 1, s * level.inv_diag, e)
    return _increment(level, x, r, e, omega)


def _v_cycle(levels, x, r, omega):
    fine, coarse = levels[:2]
    x, r = _increment(fine, x, r, r * fine.inv_diag)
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
    grid, active = level.grid, level.inv_diag != 0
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
