"""
Cylinder oscillating in a fluid at rest (KC = 5, Re = 100), a moving body defined by a coordinate map, with VTK output.

Run: python examples/oscillating_cylinder_2d.py
"""

import logging

import jax.numpy as jnp

from taral import Body, Simulation, save_fields_vtk, to_host

D, U, Re, KC, N = 32, 1.0, 100, 5, 384
AMPLITUDE, OMEGA = KC * D / (2 * jnp.pi), 2 * jnp.pi * U / (KC * D)


class OscillatingCylinder(Simulation):
    def set_body(self):
        def to_body_frame(x, t):
            return x - jnp.array([N / 2 - AMPLITUDE * jnp.sin(OMEGA * t), N / 2])

        return Body(lambda x, t: jnp.linalg.norm(x) - D / 2, to_body_frame)

    def output_data(self, timestep, time, u, p, state, state_prev):
        force = self.total_force(state_prev, state)[0] / (0.5 * U**2 * D)
        print(f"t/T = {time * U / (KC * D):.2f}, Cx = {force:.3f}")
        save_fields_vtk(timestep, {"velocity": tuple(u), "p": p, "vorticity": to_host(self.vorticity(state))}, "output_oscillating")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OscillatingCylinder(nx=N, ny=N, nu=U * D / Re, io_rate=100, print_info_rate=500).run(10**6, t_end=3 * KC * D / U)
