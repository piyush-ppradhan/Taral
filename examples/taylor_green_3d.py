"""
Taylor-Green vortex at Re = 1600: energy decay and performance on all GPUs, with checkpoints.

Run: python examples/taylor_green_3d.py [cells per direction]. Run it again to continue from the last checkpoint.
"""

import logging
import sys

import jax.numpy as jnp

from taral import Simulation

N = int(sys.argv[1]) if len(sys.argv) > 1 else 128
L, U, Re = N / (2 * jnp.pi), 1.0, 1600


class TaylorGreen(Simulation):
    def initial_velocity(self, i, x):
        x, y, z = (a / L for a in x)
        return U * [-jnp.sin(x) * jnp.cos(y) * jnp.cos(z), jnp.cos(x) * jnp.sin(y) * jnp.cos(z), 0.0][i]

    def output_data(self, timestep, time, u, p, state, state_prev):
        print(f"tU/L = {time * U / L:.2f}, kinetic energy = {jnp.mean(jnp.sum(state.u**2, 0)) / (2 * U**2):.5f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rate = 2 * N
    sim = TaylorGreen(nx=N, ny=N, nz=N, nu=U * L / Re, periodic=(0, 1, 2), io_rate=rate, print_info_rate=rate, checkpoint_rate=rate,
                      checkpoint_dir="checkpoints_taylor_green", restore_checkpoint=True)  # fmt: skip
    sim.run(10**6, t_end=10 * L / U)
