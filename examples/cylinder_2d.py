"""
Vortex shedding behind a circular cylinder at Re = 100: drag, lift and Strouhal number, with XDMF output for ParaView.

Run: python examples/cylinder_2d.py
"""

import logging

import jax.numpy as jnp
import numpy as np

from taral import Body, Simulation, save_fields_xdmf, to_host

D, U, Re = 24, 1.0, 100


class Cylinder(Simulation):
    history = []

    def set_body(self):
        return Body(lambda x, t: jnp.hypot(x[0] - 6 * D, x[1] - self.grid.shape[1] / 2) - D / 2)

    def initial_velocity(self, i, x):  # the perturbation triggers the shedding
        return U if i == 0 else 0.1 * U * jnp.exp(-(((x[0] - 8 * D) / D) ** 2) - ((x[1] - 8 * D) / D) ** 2)

    def output_data(self, timestep, time, u, p, state, state_prev):
        drag, lift = self.total_force(state_prev, state) / (0.5 * U**2 * D)
        self.history.append((time * U / D, float(drag), float(lift)))
        if timestep % 1000 == 0:
            save_fields_xdmf(timestep, {"velocity": tuple(u), "p": p, "vorticity": to_host(self.vorticity(state))}, "output_cylinder", time=time)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sim = Cylinder(nx=32 * D, ny=16 * D, nu=U * D / Re, velocity=(U, 0.0), convective_outlet=True, io_rate=20, print_info_rate=1000)
    sim.run(10**6, t_end=150 * D / U)
    t, drag, lift = np.array([h for h in sim.history if h[0] > 90]).T
    up = np.flatnonzero((lift[:-1] < 0) & (lift[1:] >= 0))
    print(f"mean Cd = {drag.mean():.3f}, max Cl = {lift.max():.3f}, St = {(len(up) - 1) / (t[up[-1]] - t[up[0]]):.3f}")
