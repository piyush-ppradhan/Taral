"""Run the tests on four virtual CPU devices, in double precision where a test asks for it. Set JAX_PLATFORMS=cuda to use GPUs."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"

import jax

jax.config.update("jax_enable_x64", True)
