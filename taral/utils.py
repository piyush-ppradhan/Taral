"""Field output (VTK and XDMF) and checkpoints, written with NumPy only."""

import os
import re
from pathlib import Path

import jax
import numpy as np
from jax.experimental.multihost_utils import process_allgather, sync_global_devices


def to_host(a):
    """Return a global array as a NumPy array, on every process."""
    return np.asarray(a if a.is_fully_addressable else process_allgather(a, tiled=True))


def _cell_data(fields):
    """Return ``(name, array, n_components)`` per field, with x the fastest axis and the components of a vector interleaved."""
    out, shapes = [], set()
    for name, value in fields.items():
        parts = [np.asarray(a) for a in (value if isinstance(value, (tuple, list)) else [value])]
        shapes |= {a.shape for a in parts}
        parts = [a.T[None] if a.ndim == 2 else a.T for a in parts]
        if len(parts) == 2:  # viewers expect three components
            parts.append(np.zeros_like(parts[0]))
        out.append((name, np.stack(parts, -1), len(parts)))
    if len(shapes) != 1 or len(shape := shapes.pop()) not in (2, 3):
        raise ValueError("fields must be 2D or 3D arrays of the same shape")
    return out, (*shape, 1)[:3]


def save_fields_vtk(timestep, fields, output_dir=".", prefix="fields"):
    """
    Save cell-centred fields as a binary legacy VTK file, ``{output_dir}/{prefix}_{timestep:07d}.vtk``.

    Parameters
    ----------
    timestep : int
        Time step, used in the file name.
    fields : dict
        Arrays of shape ``(nx, ny)`` or ``(nx, ny, nz)`` by name. A tuple of arrays is saved as a vector field.
    output_dir : str
        Output directory, created if needed.
    prefix : str
        Prefix of the file name.

    Returns
    -------
    pathlib.Path
        Path of the file. Only the first process writes it.
    """
    path = Path(output_dir) / f"{prefix}_{timestep:07d}.vtk"
    if jax.process_index():
        return path
    arrays, shape = _cell_data(fields)
    points = " ".join(str(n + 1 if k < 2 or n > 1 else 1) for k, n in enumerate(shape))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(f"# vtk DataFile Version 3.0\ntaral\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS {points}\n".encode())
        f.write(f"ORIGIN 0 0 0\nSPACING 1 1 1\nCELL_DATA {np.prod(shape)}\n".encode())
        for name, a, n in arrays:
            kind = "double" if a.dtype == np.float64 else "float"
            f.write((f"VECTORS {name} {kind}\n" if n == 3 else f"SCALARS {name} {kind} 1\nLOOKUP_TABLE default\n").encode())
            f.write(a.astype(">f8" if kind == "double" else ">f4").tobytes() + b"\n")
    return path


def save_fields_xdmf(timestep, fields, output_dir=".", prefix="fields", time=None):
    """
    Save cell-centred fields as raw binary data described by an XDMF time series.

    The data goes to ``{output_dir}/{prefix}_{timestep:07d}.bin`` and is added to ``{output_dir}/{prefix}.xdmf``. Entries of the
    series from ``timestep`` on are replaced, so a restarted simulation continues its series.

    Parameters
    ----------
    timestep : int
        Time step, used in the file name.
    fields : dict
        Arrays of shape ``(nx, ny)`` or ``(nx, ny, nz)`` by name. A tuple of arrays is saved as a vector field.
    output_dir : str
        Output directory, created if needed.
    prefix : str
        Prefix of the file names.
    time : float, optional
        Time shown by the viewer. Defaults to ``timestep``.

    Returns
    -------
    pathlib.Path
        Path of the XDMF file. Only the first process writes it.
    """
    path = Path(output_dir) / f"{prefix}.xdmf"
    if jax.process_index():
        return path
    arrays, shape = _cell_data(fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = path.with_name(f"{prefix}_{timestep:07d}.bin")
    vector = lambda values: f'<DataItem Dimensions="3" Format="XML">{values}</DataItem>'
    grid = [
        f'<Grid Name="step_{timestep}" GridType="Uniform">',
        f'<Time Value="{timestep if time is None else time}"/>',
        f'<Topology TopologyType="3DCoRectMesh" Dimensions="{shape[2] + 1} {shape[1] + 1} {shape[0] + 1}"/>',
        f'<Geometry GeometryType="ORIGIN_DXDYDZ">{vector("0 0 0")}{vector("1 1 1")}</Geometry>',
    ]
    with open(data, "wb") as f:
        for name, a, n in arrays:
            a = a.astype("<f8" if a.dtype == np.float64 else "<f4")
            dims = f"{shape[2]} {shape[1]} {shape[0]}" + (" 3" if n == 3 else "")
            grid += [
                f'<Attribute Name="{name}" AttributeType="{"Vector" if n == 3 else "Scalar"}" Center="Cell">',
                f'<DataItem Dimensions="{dims}" NumberType="Float" Precision="{a.itemsize}" Format="Binary" Endian="Little" '
                f'Seek="{f.tell()}">{data.name}</DataItem></Attribute>',
            ]
            f.write(a.tobytes())
    series = path.read_text() if path.exists() else ""
    blocks = [m[0] for m in re.finditer(r'<Grid Name="step_(\d+)".*?</Grid>', series, re.S) if int(m[1]) < timestep]
    blocks.append("\n".join(grid) + "\n</Grid>")
    path.write_text(
        '<?xml version="1.0"?>\n<Xdmf Version="3.0">\n<Domain>\n<Grid Name="series" GridType="Collection" CollectionType="Temporal">\n'
        + "\n".join(blocks)
        + "\n</Grid>\n</Domain>\n</Xdmf>\n"
    )
    return path


def save_checkpoint(directory, step, state):
    """
    Save a pytree of arrays as ``{directory}/checkpoint_{step:09d}.npz`` and remove older checkpoints.

    The global arrays are stored, so a checkpoint can be restored on another number of devices. With several processes, the directory
    must be on a file system they share.

    Parameters
    ----------
    directory : str
        Checkpoint directory, created if needed.
    step : int
        Time step.
    state : NamedTuple
        State to save.
    """
    arrays = {name: to_host(a) for name, a in state._asdict().items()}
    if jax.process_index() == 0:
        path = Path(directory) / f"checkpoint_{step:09d}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with open(partial, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        partial.replace(path)  # atomic: an interrupted save leaves the previous checkpoint intact
        for old in path.parent.glob("checkpoint_*.npz"):
            if old != path:
                old.unlink()
    if jax.process_count() > 1:
        sync_global_devices("taral_checkpoint")  # no process may look for the checkpoint before it is written


def load_checkpoint(directory, target):
    """
    Restore the latest checkpoint.

    Parameters
    ----------
    directory : str
        Checkpoint directory.
    target : NamedTuple
        State of `jax.ShapeDtypeStruct` with the expected shapes, types and shardings.

    Returns
    -------
    NamedTuple or None
        Restored state, or None without a checkpoint.
    """
    paths = sorted(Path(directory).glob("checkpoint_*.npz"))
    if not paths:
        return None
    restored = {}
    with np.load(paths[-1]) as arrays:
        for name, t in target._asdict().items():
            a = arrays[name]
            if a.shape != t.shape or a.dtype != t.dtype:
                raise ValueError(f"{paths[-1]}: {name} is {a.dtype}{a.shape}, the simulation needs {t.dtype}{t.shape}")
            restored[name] = jax.make_array_from_callback(a.shape, t.sharding, lambda index, a=a: a[index])
    return type(target)(**restored)
