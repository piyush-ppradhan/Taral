# Taral
<p align="center">
  <img src="assets/bunny.gif" alt="Vortex sheets shed by the Stanford bunny">
  <br>
  <sub>Vortex sheets shed by the Stanford bunny at Re = 5000, colored by spanwise vorticity (38 million cells).</sub>
</p>

Incompressible flow around static and moving bodies in [JAX](https://github.com/jax-ml/jax), on CPUs, GPUs and TPUs. Taral implements the
algorithm of [WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl) with a class-based interface in the style of
[JAX-LaB](https://github.com/piyush-ppradhan/JAX-LaB). It depends only on `jax` and `numpy`.

## Features
- 2D and 3D Navier-Stokes equations on a uniform staggered grid, with predictor-corrector time stepping and adaptive time steps
- Flux-limited QUICK, van Leer or central convection (implicit LES)
- Bodies from signed distance functions, combined with `|`, `&` and `-`, immersed with the Boundary Data Immersion Method
- Geometric multigrid pressure solver
- Slab decomposition over any number of devices, including several processes
- Selectable compute and storage precision
- VTK and XDMF output for ParaView, and checkpoints that restart on another number of devices

## Installation
Taral runs on every backend of JAX. Install it with the extra for your hardware, in a fresh environment (one backend per environment):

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

Million cell updates per second (MLUPS) on NVIDIA RTX A5500 GPUs with JAX 0.12.2, one V-cycle per pressure solve:

| Case | Cells | Precision | 1 GPU | 2 GPUs | Speedup |
| --- | --- | --- | --- | --- | --- |
| Taylor-Green | 256³ | f32/f32 | 995 | 1610 | 1.62 |
| Taylor-Green | 384³ | f32/f32 | 840 | 1583 | 1.88 |
| Taylor-Green | 256³ | f64/f64 | 214 | 397 | 1.86 |
| Static sphere | 256³ | f32/f32 | 510 | 1036 | 2.03 |
| Static sphere | 384³ | f32/f32 | 433 | 946 | 2.18 |
| Static sphere | 256³ | f64/f64 | 141 | 298 | 2.11 |

## Benchmarks
<p align="center">
  <img src="assets/validation.png" alt="Taral compared with reference solutions for four flows" width="900">
</p>

- **Taylor-Green vortex, Re = 1600:** decay rate of the kinetic energy, compared with the pseudo-spectral DNS of
  [van Rees et al. (2011)](https://doi.org/10.1016/j.jcp.2010.11.031).
- **Cylinder:** 32 cells per diameter in a domain of 40 x 32 diameters, compared with the fit of Williamson (1989) to experiments.
- **Sphere:** 24 cells per diameter in a domain of 16 x 10 x 10 diameters, compared with the simulations of
  [Johnson & Patel (1999)](https://doi.org/10.1017/S0022112098003206) and the correlation of Schiller & Naumann (1933).
- **2D Taylor-Green vortex, Re = 100:** error of the velocity after one convective time, in double precision with a pressure tolerance of 1e-6.
