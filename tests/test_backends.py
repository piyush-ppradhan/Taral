import re

import jax.numpy as jnp
import pytest
from jax import export

from taral import Body, Simulation


class Sphere(Simulation):
    def set_body(self):
        return Body(lambda x, t: jnp.linalg.norm(x) - 4, lambda x, t: x - 8 - jnp.sin(t))


@pytest.mark.parametrize("platform", ["cpu", "cuda", "rocm", "oneapi", "tpu"])
def test_time_step_is_portable(platform):
    # Lowers for the platform, which does not have to be present. A custom call would need a library of one backend, such as LAPACK
    sim = Sphere(nx=16, ny=16, nz=16, nu=0.1, n_devices=1)
    state = sim.initialize()
    exported = export.export(sim._advance, platforms=[platform])(state, jnp.int32(1), jnp.float32(1))
    assert not re.findall(r"custom_call\s*@\w+", exported.mlir_module())
