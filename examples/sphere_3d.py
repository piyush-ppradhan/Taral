"""
Flow past a sphere at Re = 300 with XDMF output of the wake, in selectable precision.

Run: python examples/sphere_3d.py [f32/f32 | f64/f32 | f64/f64]
"""

import logging
import sys

import jax
import jax.numpy as jnp

from taral import Body, Simulation, save_fields_xdmf, to_host

D, U, Re = 24, 1.0, 300


class Sphere(Simulation):
    def set_body(self):
        return Body(lambda x, t: jnp.linalg.norm(x - jnp.array([3.0, 3.0, 3.0]) * D) - D / 2)

    def output_data(self, timestep, time, u, p, state, state_prev):
        drag = self.total_force(state_prev, state)[0] / (0.5 * U**2 * jnp.pi * D**2 / 4)
        print(f"tU/D = {time * U / D:.1f}, Cd = {drag:.3f}")
        vorticity = to_host(self.vorticity(state))
        save_fields_xdmf(timestep, {"velocity": tuple(u), "p": p, "vorticity": tuple(vorticity)}, "output_sphere", time=time)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    precision = sys.argv[1] if len(sys.argv) > 1 else "f32/f32"
    jax.config.update("jax_enable_x64", "f64" in precision)
    sim = Sphere(nx=12 * D + 32, ny=6 * D + 16, nz=6 * D + 16, nu=U * D / Re, velocity=(U, 0.0, 0.0), convective_outlet=True,
                 precision=precision, io_rate=500, print_info_rate=500)  # fmt: skip
    sim.run(10**6, t_end=40 * D / U)
