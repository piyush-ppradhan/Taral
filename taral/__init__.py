"""taral: incompressible flow around immersed bodies in JAX, on CPUs, GPUs and TPUs."""

from importlib.metadata import PackageNotFoundError, version

from .base import Simulation, State
from .body import Body
from .flow import cds, quick, van_leer
from .utils import load_checkpoint, save_checkpoint, save_fields_vtk, save_fields_xdmf, to_host

try:
    __version__ = version("taral")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.0.0"

__all__ = [
    "Body",
    "Simulation",
    "State",
    "cds",
    "load_checkpoint",
    "quick",
    "save_checkpoint",
    "save_fields_vtk",
    "save_fields_xdmf",
    "to_host",
    "van_leer",
]
