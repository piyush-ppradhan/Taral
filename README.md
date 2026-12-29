# Taral

<p align="center">
  <img src="assets/bunny.gif" alt="Vortex sheets shed by the Stanford bunny">
  <br>
  <sub>Vortex sheets shed by the Stanford bunny at Re = 5000, colored by spanwise vorticity (38 million cells).
  Model: Stanford Computer Graphics Laboratory.</sub>
</p>

Incompressible flow around static and moving bodies in [JAX](https://github.com/jax-ml/jax), on CPUs, GPUs and TPUs. Taral implements the
algorithm of [WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl) with a class-based interface in the style of
[JAX-LaB](https://github.com/piyush-ppradhan/JAX-LaB). It depends only on `jax` and `numpy`.

- 2D and 3D Navier-Stokes equations on a uniform staggered grid, with predictor-corrector time stepping and adaptive time steps
- Flux-limited QUICK, van Leer or central convection (implicit LES)
- Bodies from signed distance functions, combined with `|`, `&` and `-`, immersed with the Boundary Data Immersion Method
- Geometric multigrid pressure solver
- Slab decomposition over any number of devices, including several processes
- Selectable compute and storage precision
- VTK and XDMF output for ParaView, and checkpoints that restart on another number of devices

## Installation

taral runs on every backend of JAX. Install it with the extra for your hardware, in a fresh environment (one backend per environment):

| Hardware | Command |
| --- | --- |
| CPU | `pip install taral` |
| NVIDIA GPU | `pip install "taral[cuda13]"` or `"taral[cuda12]"` |
| NVIDIA GPU, CUDA installed on the system | `pip install "taral[cuda13-local]"` or `"taral[cuda12-local]"` |
| AMD GPU, ROCm 7 installed on the system | `pip install "taral[rocm7-local]"` |
| AMD GPU, ROCm 7 from pip | `pip install "taral[rocm7]" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/` |
| AMD GPU, ROCm 10 from pip | `pip install "taral[rocm10]" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/` |
| Intel GPU (experimental in JAX) | `pip install "taral[oneapi]"` |
| Google Cloud TPU | `pip install "taral[tpu]"` |

From a source checkout, replace `taral` by `.`, as in `pip install -e ".[cuda13]"`. The
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html) lists the supported systems and drivers. JAX uses the accelerator
if it finds one; `python -c "import jax; print(jax.devices())"` shows which, and the environment variable `JAX_PLATFORMS=cpu` selects another.

taral is tested on CPUs and NVIDIA GPUs. It uses no backend-specific operations, but has not been run on AMD, Intel or TPU hardware yet.

## Usage

Subclass `Simulation` and override what you need: `set_body`, `initial_velocity`, `boundary_velocity`, `get_force` and `output_data`.

```python
import jax.numpy as jnp
from taral import Body, Simulation, save_fields_vtk

D, U, Re = 32, 1.0, 100


class Cylinder(Simulation):
    def set_body(self):
        return Body(lambda x, t: jnp.hypot(x[0] - 4 * D, x[1] - 4 * D) - D / 2)

    def output_data(self, timestep, time, u, p, state, state_prev):
        save_fields_vtk(timestep, {"velocity": tuple(u), "p": p}, "output")
        print(time, self.total_force(state_prev, state))


sim = Cylinder(nx=16 * D, ny=8 * D, nu=U * D / Re, velocity=(U, 0.0), convective_outlet=True, io_rate=500, checkpoint_rate=1000)
state = sim.run(5000)
```

Lengths are in cells. A second function moves the body, `Body(sdf, motion)`, where `motion(x, t)` maps a point to the body-fixed frame.
Moving bodies are detected and measured again at every step. `restore_checkpoint=True` continues from the latest checkpoint.

**Precision.** `precision="compute/storage"` is `"f32/f32"` (default), `"f64/f64"` or `"f64/f32"`. Double precision also needs
`jax.config.update("jax_enable_x64", True)`. `"f64/f32"` saves some memory and disk space, but is not faster than `"f64/f64"`.

**Grid sizes.** Use sizes `a * 2**n` with a small `a` in every direction. A direction that can be halved only once or twice slows the
multigrid convergence. `nx` must be a multiple of the number of devices.

**Boundaries.** Domain faces are periodic, or prescribe the normal velocity and let the flow slip. For a no-slip wall, use a `Body`.

## Examples

| Script | Flow | Shows |
| --- | --- | --- |
| `examples/cylinder_2d.py` | Vortex shedding, Re = 100: Cd = 1.36, St = 0.17 | forces, convective outlet, XDMF |
| `examples/oscillating_cylinder_2d.py` | Oscillating cylinder in fluid at rest | moving body, VTK |
| `examples/sphere_3d.py` | Sphere wake, Re = 300: Cd = 0.67 | 3D, precision |
| `examples/taylor_green_3d.py` | Taylor-Green vortex, Re = 1600 | performance, checkpoints |

## Performance

Million cell updates per second (MLUPS) on NVIDIA RTX A5500 GPUs, 256³ cells, one V-cycle per pressure solve:

| Case | Precision | 1 GPU | 2 GPUs |
| --- | --- | --- | --- |
| Taylor-Green | f32/f32 | 612 | 1011 |
| Taylor-Green | f64/f64 | 183 | 355 |
| Static sphere | f32/f32 | 430 | 735 |
| Static sphere | f64/f64 | 114 | 254 |

Small grids gain nothing from a second GPU (128³: 607 and 604 MLUPS).

## Validation

The tests compare forces, time steps and V-cycle counts with values computed by WaterLily.jl, for a cylinder, a moving ellipse and an
accelerating frame. With periodic directions the two codes agree to the solver tolerance rather than to round-off, because taral updates the
periodic ghost cells in every smoother sweep. Not implemented: explicit subgrid-scale models and meshed bodies.

```bash
pip install -e ".[dev]" && pytest
```

## License

Apache-2.0. The algorithm is adapted from WaterLily.jl (MIT), see [NOTICE](NOTICE).
