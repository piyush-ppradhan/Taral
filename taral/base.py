"""Incompressible flow simulation with immersed bodies, following the algorithm of WaterLily.jl."""

import logging
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from .body import at_points, kernel_moment_0, measure_body, on_domain_face, open_fractions
from .flow import momentum_flux, pad_velocity, quick
from .grid import AXIS, Grid, cut
from .poisson import build_levels, solve
from .utils import load_checkpoint, save_checkpoint, to_host

logger = logging.getLogger(__name__)


class State(NamedTuple):
    """
    Flow state advanced by `Simulation`.

    Parameters
    ----------
    u : jax.Array
        Velocity on the lower cell faces, of shape ``(dim, nx, ny[, nz])``.
    p : jax.Array
        Pressure at the cell centres, of shape ``(nx, ny[, nz])``.
    outflow : jax.Array
        Normal velocity on the upper x face of the domain, of shape ``(1, ny[, nz])``. Used with ``convective_outlet``.
    time, time_error : jax.Array
        Time and its compensated-summation error.
    dt : jax.Array
        Size of the next time step.
    step : jax.Array
        Number of completed time steps.
    cycles : jax.Array
        V-cycles used by the two pressure solves of the last step.
    """

    u: jax.Array
    p: jax.Array
    outflow: jax.Array
    time: jax.Array
    time_error: jax.Array
    dt: jax.Array
    step: jax.Array
    cycles: jax.Array


class Simulation:
    """
    Base class for incompressible flow simulations on a uniform Cartesian grid with unit spacing.

    Subclass it and override `set_body`, `initial_velocity`, `boundary_velocity`, `get_force` and `output_data` as needed. Lengths
    are in cells; with a length scale ``L`` and velocity scale ``U``, choose ``nu = U * L / Re``.

    Parameters
    ----------
    nx, ny : int
        Number of cells along x and y. Multigrid needs sizes divisible by a power of two, such as ``3 * 2**6``.
    nz : int, optional
        Number of cells along z. Defaults to 0, a two-dimensional simulation.
    nu : float, optional
        Kinematic viscosity. Defaults to 0.
    velocity : tuple of float, optional
        Uniform boundary velocity, also the initial velocity. Defaults to zero.
    periodic : tuple of int, optional
        Periodic directions. The other domain faces prescribe the normal velocity and let the flow slip.
    convective_outlet : bool, optional
        Convect the flow out of the upper x face instead of prescribing its velocity. Defaults to False.
    scheme : callable, optional
        Convective scheme: `quick` (default), `van_leer` or `cds`.
    eps : float, optional
        Half-width of the smoothed body surface in cells. Defaults to 1.
    dt : float, optional
        First time step. The following ones satisfy the CFL condition. Defaults to 0.25.
    tol : float, optional
        Tolerance of the pressure solver. Defaults to 2e-3.
    max_cycles : int, optional
        Maximum number of V-cycles per pressure solve. Defaults to 32.
    precision : str, optional
        Compute and storage precision, ``"compute/storage"`` with each of them "f32" or "f64"; a single value sets both. For example,
        "f64/f32" computes in double and stores the flow fields in single precision between time steps. Defaults to "f32/f32". Double
        precision needs ``jax.config.update("jax_enable_x64", True)``.
    n_devices : int, optional
        Number of devices, which must divide ``nx``. Defaults to all.
    io_rate : int, optional
        Time steps between calls of `output_data`. Defaults to 0 (never).
    print_info_rate : int, optional
        Time steps between progress messages. Defaults to 0 (never).
    checkpoint_rate : int, optional
        Time steps between checkpoints. Defaults to 0 (never).
    checkpoint_dir : str, optional
        Checkpoint directory. Defaults to "./checkpoints".
    restore_checkpoint : bool, optional
        Start `run` from the latest checkpoint, if there is one. Defaults to False.
    """

    def __init__(self, *, nx, ny, nz=0, nu=0.0, velocity=None, periodic=(), convective_outlet=False, scheme=quick, eps=1.0, dt=0.25,
                 tol=2e-3, max_cycles=32, precision="f32/f32", n_devices=None, io_rate=0, print_info_rate=0, checkpoint_rate=0,
                 checkpoint_dir="./checkpoints", restore_checkpoint=False):  # fmt: skip
        shape = (nx, ny, nz) if nz else (nx, ny)
        self.dim, self.nu, self.scheme, self.eps, self.dt = len(shape), nu, scheme, eps, dt
        self.velocity = tuple(velocity or (0.0,) * self.dim)
        self.tol, self.max_cycles, self.convective_outlet = tol, max_cycles, convective_outlet
        self.io_rate, self.print_info_rate, self.checkpoint_rate = io_rate, print_info_rate, checkpoint_rate
        self.checkpoint_dir, self.restore_checkpoint = checkpoint_dir, restore_checkpoint
        compute, _, store = precision.partition("/")
        types = {"f32": jnp.dtype("float32"), "f64": jnp.dtype("float64")}
        if compute not in types or (store or compute) not in types:
            raise ValueError(f'precision must be "compute/storage" with f32 or f64, not "{precision}"')
        self.dtype, self.store_dtype = types[compute], types[store or compute]
        n_devices = n_devices or jax.device_count()

        if "f64" in precision and not jax.config.jax_enable_x64:
            raise ValueError('double precision needs jax.config.update("jax_enable_x64", True)')
        if len(self.velocity) != self.dim:
            raise ValueError(f"velocity must have {self.dim} components")
        if nx % n_devices or nx // n_devices < 2:
            raise ValueError(f"nx = {nx} must be a multiple of n_devices = {n_devices}, with at least 2 cells per device")
        if not any(n % 4 == 0 and n >= 8 for n in shape):
            raise ValueError(f"multigrid cannot coarsen the grid {shape}: use sizes a * 2**n with n > 1")
        if convective_outlet and 0 in periodic:
            raise ValueError("a convective outlet needs a non-periodic x direction")

        self.grid = Grid(shape, tuple(k in periodic for k in range(self.dim)), n_devices)
        self.mesh = jax.sharding.Mesh(jax.devices()[:n_devices], (AXIS,))
        self.body = self.set_body()
        self.moving = self.body is not None and self.body.is_moving(self.dim, self.dtype)

        scalar = P()
        spec = State(P(None, AXIS), P(AXIS), *(scalar,) * 6)
        self._spec = spec
        self._initialize = self._compile(self._local_initialize, (), spec)
        self._advance = self._compile(self._local_advance, (spec, scalar, scalar), spec)
        self._centre_velocity = self._compile(self._local_centre_velocity, (spec,), spec.u)
        self._vorticity = self._compile(self._local_vorticity, (spec,), P(AXIS) if self.dim == 2 else spec.u)
        self._pressure_force = self._compile(self._local_pressure_force, (spec,), scalar)
        self._total_force = self._compile(self._local_total_force, (spec, spec), scalar)

    def _compile(self, function, in_specs, out_specs):
        """Compile a function of the local slabs into one of the global arrays."""
        if self.grid.n_devices > 1:
            function = jax.shard_map(function, mesh=self.mesh, in_specs=in_specs, out_specs=out_specs)
        return jax.jit(function)

    # ---- Hooks to override ----

    def set_body(self):
        """
        Return the immersed `Body`, or None (default). It is measured at every step if it moves.

        Returns
        -------
        Body or None
        """
        return None

    def boundary_velocity(self, i, x, t):
        """
        Return the velocity on the domain boundary. Its time derivative accelerates the whole domain.

        Parameters
        ----------
        i : int
            Velocity component.
        x : list of jax.Array
            Coordinates, one broadcastable array per direction.
        t : jax.Array
            Time.

        Returns
        -------
        float or jax.Array
            Component ``i``, broadcastable to the shape of ``x``. Defaults to the ``velocity`` argument.
        """
        return self.velocity[i]

    def initial_velocity(self, i, x):
        """Return component ``i`` of the initial velocity at ``x``. Defaults to `boundary_velocity` at time 0."""
        return self.boundary_velocity(i, x, jnp.zeros((), self.dtype))

    def get_force(self, i, x, t):
        """Return component ``i`` of the body force per unit mass at ``x`` and time ``t``. Defaults to 0."""
        return 0.0

    def output_data(self, **kwargs):
        """
        Process the results; called every ``io_rate`` steps on every process. Does nothing by default.

        Parameters
        ----------
        **kwargs
            ``timestep`` (int), ``time`` (float), ``u`` (ndarray of shape ``(dim, nx, ny[, nz])``, velocity at the cell centres),
            ``p`` (ndarray), and the device-side ``state`` and ``state_prev`` (State) after this step and the one before it.
        """

    # ---- Running ----

    def initialize(self):
        """Return the initial `State`."""
        return self._initialize()

    def advance(self, state, n_steps=1, t_end=jnp.inf):
        """
        Advance the flow on the device.

        Parameters
        ----------
        state : State
            Initial state, left unchanged.
        n_steps : int
            Number of time steps.
        t_end : float
            Stop before the step that would reach this time.

        Returns
        -------
        State
        """
        return self._advance(state, jnp.asarray(n_steps, jnp.int32), jnp.asarray(t_end, self.dtype))

    def run(self, t_max, t_end=jnp.inf):
        """
        Run the simulation with output, progress messages and checkpoints.

        Parameters
        ----------
        t_max : int
            Time step to stop at, counted from the start of the simulation.
        t_end : float, optional
            Physical time to stop at.

        Returns
        -------
        State
        """
        state = load_checkpoint(self.checkpoint_dir, self._abstract_state()) if self.restore_checkpoint else None
        if state is None:
            state = self.initialize()
        else:
            logger.info(f"Restored checkpoint at step {int(state.step)}")
        rates = [r for r in (self.io_rate, self.print_info_rate, self.checkpoint_rate) if r > 0]
        step, begin, begin_step = int(state.step), perf_counter(), int(state.step)
        while step < t_max and state.time < t_end:
            n = min([t_max - step] + [r - step % r for r in rates])
            state_prev = self.advance(state, n - 1, t_end) if n > 1 else state
            state = self.advance(state_prev)
            step = int(state.step)
            last = step == t_max or state.time >= t_end
            due = lambda rate: rate > 0 and (step % rate == 0 or last)
            if not jnp.isfinite(state.dt):
                raise FloatingPointError(f"the simulation diverged before step {step}")
            if due(self.print_info_rate):
                rate = (step - begin_step) * state.p.size / (perf_counter() - begin) / 1e6
                cycles = "+".join(map(str, state.cycles.tolist()))
                logger.info(f"step {step}: t = {state.time:.6g}, dt = {state.dt:.3g}, V-cycles = {cycles}, {rate:.1f} MLUPS")
                begin, begin_step = perf_counter(), step
            if due(self.io_rate):
                u, p = to_host(self._centre_velocity(state)), to_host(state.p)
                self.output_data(timestep=step, time=float(state.time), u=u, p=p, state=state, state_prev=state_prev)
            if due(self.checkpoint_rate):
                save_checkpoint(self.checkpoint_dir, step, state)
        return state

    def _abstract_state(self):
        """Return the shapes, types and shardings of the state."""
        shapes = jax.eval_shape(self._initialize)
        return jax.tree.map(lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=NamedSharding(self.mesh, s)), shapes, self._spec)

    # ---- Diagnostics ----

    def vorticity(self, state):
        """Return the vorticity at the cell centres: a scalar field in 2D, of shape ``(3, nx, ny, nz)`` in 3D."""
        return self._vorticity(state)

    def pressure_force(self, state):
        """Return the pressure force of the fluid on the body."""
        return self._pressure_force(state)

    def total_force(self, state_prev, state):
        """
        Return the total (pressure and viscous) force of the fluid on the body, from the momentum balance of the cells around it.

        Parameters
        ----------
        state_prev, state : State
            Two consecutive states.
        """
        return self._total_force(state_prev, state)

    # ---- Local kernels: these see the slab of one device ----

    def _cast(self, state, dtype):
        """Return the state with the flow fields in ``dtype``; the scalars stay in compute precision."""
        return state._replace(u=state.u.astype(dtype), p=state.p.astype(dtype), outflow=state.outflow.astype(dtype))

    def _pad(self, a, i, j, width, t, outflow):
        return pad_velocity(self.grid, a, i, j, width, self.boundary_velocity, t, outflow if self.convective_outlet else None)

    def _faces(self, a, i, t, outflow):
        """Return component ``i`` on the upper and lower face of each cell."""
        padded = self._pad(a, i, i, 1, t, outflow)
        return cut(padded, i, 2), a

    def _acceleration(self, u, t, outflow):
        """Return the momentum balance without the pressure gradient."""
        padded = list(u)
        for i in range(self.dim):
            for j in range(self.dim):
                padded[i] = self._pad(padded[i], i, j, 2, t, outflow)
        # The barrier keeps XLA from splitting the padding into one copy per direction
        rate = momentum_flux(lax.optimization_barrier(padded), self.nu, self.scheme)
        return [r + self._applied_force(i, t) for i, r in enumerate(rate)]

    def _applied_force(self, i, t):
        x = self.grid.coordinates(i, self.dtype)
        frame = jax.jvp(lambda s: jnp.asarray(self.boundary_velocity(i, x, s), self.dtype), (t,), (jnp.ones_like(t),))[1]
        return jnp.asarray(self.get_force(i, x, t), self.dtype) + frame

    def _measure(self, t):
        """Return the BDIM fields (None without a body) and the multigrid levels at time ``t``."""
        if self.body is None:
            return None, build_levels(self.grid, open_fractions(self.grid, self.dtype))
        fields = measure_body(self.body, self.grid, t, self.eps, self.dtype)
        return fields, build_levels(self.grid, list(fields[0]))

    def _blend(self, u0, rate, dt, fields, t, outflow):
        """Integrate the momentum equation, blended with the body velocity by the BDIM (Maertens & Weymouth, 2015)."""
        if fields is None:
            return [a + dt * r for a, r in zip(u0, rate)]
        out = []
        for i, (mu0, mu1, v) in enumerate(zip(*fields)):
            f = u0[i] + dt * rate[i] - v
            correction = 0
            for j in range(self.dim):
                g = self._pad(f, i, j, 1, t, outflow)
                correction += mu1[..., j] * (cut(g, j, 2) - cut(g, j, None, -2)) / 2
            out.append(v + mu0 * f + correction)
        return out

    def _set_boundary(self, u, t):
        """Set the normal velocity on the lower domain faces."""
        out = []
        for i, a in enumerate(u):
            value = self.boundary_velocity(i, self.grid.coordinates(i, self.dtype), t)
            out.append(jnp.where(on_domain_face(self.grid, i), jnp.asarray(value, self.dtype), a))
        return out

    def _project(self, u, p, dt, fields, levels, t, outflow):
        """Make the flow divergence-free. ``u`` satisfies the boundary conditions, and keeps them."""
        grid = self.grid
        divergence = sum(a - b for a, b in (self._faces(u[i], i, t, outflow) for i in range(self.dim)))
        if self.moving:
            divergence -= self._solid_dilatation(fields[2], [levels[0].faces(i) for i in range(self.dim)])
        p, cycles = solve(levels, p * dt, divergence, self.tol, self.max_cycles)
        u = [a - cut(levels[0].faces(i), i, None, -1) * (p - cut(grid.pad(p, i), i, None, -2)) for i, a in enumerate(u)]
        return u, p / dt, cycles

    def _solid_dilatation(self, v, faces):
        """Return the divergence of the body velocity weighted by the solid fraction of each cell."""
        solid, dilatation = 1, 0
        for i, L in enumerate(faces):
            a, b = cut(L, i, None, -1), cut(L, i, 1)
            edge = (self.grid.index(i) == 0) | (self.grid.index(i) == self.grid.shape[i] - 1)
            solid -= jnp.where(edge & (a * b == 0), jnp.maximum(a, b), (a + b) / 2) / self.dim
            dilatation += cut(self.grid.pad(v[i], i), i, 2) - v[i]
        return solid * dilatation

    def _convect_outflow(self, u, u0, outflow, dt):
        """Convect the old velocity ``u0`` out of the upper x face at the mean inflow speed of ``u``, conserving mass."""
        if not self.convective_outlet:
            return outflow
        first, last = (self.grid.index(0) == k for k in (0, self.grid.shape[0] - 1))
        inflow = self.grid.sum(jnp.where(first, u[0], 0)) / outflow.size
        inner = self.grid.sum(jnp.where(last, u0[0], 0), 0)[None]
        new = outflow - inflow * dt * (outflow - inner)
        return new - (jnp.mean(new) - inflow)

    def _local_initialize(self):
        grid, zero = self.grid, jnp.zeros((), self.dtype)
        sample = lambda i, x, shape: jnp.broadcast_to(jnp.asarray(self.initial_velocity(i, x), self.dtype), shape)
        u = [sample(i, grid.coordinates(i, self.dtype), grid.local_shape) for i in range(self.dim)]
        u = self._set_boundary(u, zero)
        x = [jnp.full((1,) * self.dim, grid.shape[0], self.dtype)] + grid.coordinates(0, self.dtype)[1:]
        outflow = self._convect_outflow(u, u, sample(0, x, (1, *grid.shape[1:])), 0)
        p = jnp.zeros_like(u[0])
        state = State(jnp.stack(u), p, outflow, zero, zero, jnp.asarray(self.dt, self.dtype), jnp.int32(0), jnp.zeros(2, jnp.int32))
        return self._cast(state, self.store_dtype)

    def _local_advance(self, state, n_steps, t_end):
        static = None if self.moving else self._measure(state.time)
        last = state.step + n_steps
        return lax.while_loop(lambda s: (s.step < last) & (s.time + s.dt < t_end), lambda s: self._local_step(s, static), state)

    def _local_step(self, state, static):
        """Advance one time step with the predictor-corrector scheme of WaterLily."""
        state = self._cast(state, self.dtype)
        dt, t0, outflow0 = state.dt, state.time, state.outflow
        increment = dt - state.time_error
        t1 = t0 + increment
        fields, levels = static or self._measure(t1)
        u0 = list(state.u)

        u = self._blend(u0, self._acceleration(u0, t0, outflow0), dt, fields, t0, outflow0)
        u = self._set_boundary(u, t1)
        outflow = self._convect_outflow(u, u0, outflow0, dt)
        u, p, n1 = self._project(u, state.p, dt, fields, levels, t1, outflow)
        v = self._blend(u0, self._acceleration(u, t1, outflow), dt, fields, t1, outflow)
        u = self._set_boundary([(a + b) / 2 for a, b in zip(u, v)], t1)
        u, p, n2 = self._project(u, p, dt / 2, fields, levels, t1, outflow)

        faces = (self._faces(u[i], i, t1, outflow) for i in range(self.dim))
        leaving = sum(jnp.maximum(high, 0) + jnp.maximum(-low, 0) for high, low in faces)
        dt = jnp.minimum(10, 1 / (self.grid.max(leaving) + 5 * self.nu)).astype(self.dtype)
        state = State(jnp.stack(u), p, outflow, t1, (t1 - t0) - increment, dt, state.step + 1, jnp.stack([n1, n2]))
        return self._cast(state, self.store_dtype)

    def _local_centre_velocity(self, state):
        state = self._cast(state, self.dtype)
        faces = (self._faces(state.u[i], i, state.time, state.outflow) for i in range(self.dim))
        return jnp.stack([(a + b) / 2 for a, b in faces])

    def _local_vorticity(self, state):
        state = self._cast(state, self.dtype)

        def gradient(i, j):  # d u_i / d x_j at the cell centres
            a = self._pad(self._pad(state.u[i], i, i, 1, state.time, state.outflow), i, j, 1, state.time, state.outflow)
            a = cut(cut(a, j, 2) - cut(a, j, None, -2), i, 1)
            return (cut(a, i, None, -1) + cut(a, i, 1)) / 4

        curl = [gradient(k, j) - gradient(j, k) for j, k in ([(0, 1)] if self.dim == 2 else [(1, 2), (2, 0), (0, 1)])]
        return curl[0] if self.dim == 2 else jnp.stack(curl)

    def _local_pressure_force(self, state):
        state = self._cast(state, self.dtype)

        def force(x):
            offsets = jnp.eye(self.dim, dtype=self.dtype) / 2
            mu = lambda y: kernel_moment_0(self.body.distance(y, state.time), self.eps)
            return jnp.stack([mu(x - e) - mu(x + e) for e in offsets])

        weight = at_points(force, self.grid, None, self.dtype)
        return self.grid.sum(state.p[..., None] * weight, tuple(range(self.dim)))

    def _local_total_force(self, state_prev, state):
        state_prev, state = (self._cast(s, self.dtype) for s in (state_prev, state))
        grid, dt, t = self.grid, state_prev.dt, state.time
        rate, force = self._acceleration(state.u, t, state.outflow), []
        for i in range(self.dim):

            def measure(x):
                d, _, v = self.body.measure(x, t)
                return self.body.distance(x, t), kernel_moment_0(d, self.eps), v[i] - self.body.measure(x, t - dt)[2][i]

            d, mu, dv = at_points(measure, grid, i, self.dtype)
            applied = self._applied_force(i, t)
            inertia = jnp.where(d <= -self.eps, 0, (state.u[i] - state_prev.u[i] - (1 - mu) * dv) / dt)
            gradient = state.p - cut(grid.pad(state.p, i), i, None, -2)
            balance = rate[i] - (1 - mu) * applied - gradient - inertia
            force.append(grid.sum(jnp.where((d < self.eps) & ~on_domain_face(grid, i), balance, 0)))
        return jnp.stack(force)
