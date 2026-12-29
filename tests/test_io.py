import re

import jax.numpy as jnp
import numpy as np
import pytest

from taral import Body, Simulation, save_fields_vtk, save_fields_xdmf


class Cylinder(Simulation):
    def set_body(self):
        return Body(lambda x, t: jnp.hypot(x[0] - 16, x[1] - 16) - 4)


ARGS = dict(nx=64, ny=32, nu=0.05, velocity=(1.0, 0.0), convective_outlet=True)


@pytest.mark.parametrize("shape", [(5, 4), (5, 4, 3)])
def test_vtk(tmp_path, shape):
    p = np.random.default_rng(0).random(shape, np.float32)
    path = save_fields_vtk(7, {"p": p, "u": (p,) * len(shape)}, tmp_path / "new", "flow")
    assert path.name == "flow_0000007.vtk"
    data = path.read_bytes()
    assert b"DIMENSIONS 6 5 " + (b"4" if len(shape) == 3 else b"1") + b"\n" in data
    start = data.index(b"default\n") + 8
    np.testing.assert_array_equal(np.frombuffer(data[start:], ">f4", p.size), p.ravel("F"))
    u = np.frombuffer(data[data.index(b"VECTORS u float\n") + 16 :], ">f4", 3 * p.size).reshape(-1, 3)
    np.testing.assert_array_equal(u, np.stack([p.ravel("F")] * len(shape) + [0 * p.ravel()] * (3 - len(shape)), -1))


def test_xdmf_series(tmp_path):
    a = np.random.default_rng(0).random((5, 4, 3))
    for step in (10, 20, 30, 20):  # the last call mimics a restart from step 10
        path = save_fields_xdmf(step, {"a": a, "b": a.astype("f4") + step}, tmp_path, time=step / 10)
    text = path.read_text()
    assert re.findall(r'Name="step_(\d+)"', text) == ["10", "20"] and re.findall(r'Time Value="(.*?)"', text) == ["1.0", "2.0"]
    offsets = [int(s) for s in re.findall(r'Seek="(\d+)"', text)][-2:]
    raw = (tmp_path / "fields_0000020.bin").read_bytes()
    np.testing.assert_array_equal(np.frombuffer(raw, "<f8", a.size, offsets[0]).reshape(3, 4, 5), a.T)
    np.testing.assert_array_equal(np.frombuffer(raw, "<f4", a.size, offsets[1]).reshape(3, 4, 5), a.T.astype("f4") + 20)


def test_mismatched_fields(tmp_path):
    with pytest.raises(ValueError):
        save_fields_vtk(0, {"a": np.zeros((4, 4)), "b": np.zeros((4, 5))}, tmp_path)


@pytest.mark.parametrize("n_devices", [1, 2])
def test_restart_continues_exactly(tmp_path, n_devices):
    kwargs = dict(ARGS, checkpoint_dir=tmp_path, checkpoint_rate=4)
    full = Cylinder(**ARGS, n_devices=1).run(10)
    Cylinder(**kwargs, n_devices=1).run(8)
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint_000000008.npz"]
    resumed = Cylinder(**kwargs, n_devices=n_devices, restore_checkpoint=True).run(10)
    assert resumed.step == 10
    for a, b in zip(full, resumed):  # bitwise on the same number of devices
        np.testing.assert_allclose(a, b, rtol=0, atol=0 if n_devices == 1 else 1e-5)
    with pytest.raises(ValueError, match="needs"):
        Cylinder(**{**kwargs, "nx": 128}, n_devices=1, restore_checkpoint=True).run(10)


def test_restore_without_checkpoint_starts_afresh(tmp_path):
    assert Cylinder(**ARGS, n_devices=1, checkpoint_dir=tmp_path, restore_checkpoint=True).run(1).step == 1


def test_run_output(tmp_path):
    calls = []

    class Recorder(Cylinder):
        def output_data(self, **kwargs):
            calls.append((kwargs["timestep"], kwargs["u"].shape, kwargs["p"].shape))
            assert kwargs["state"].step == kwargs["state_prev"].step + 1

    Recorder(**ARGS, n_devices=2, io_rate=4).run(10)
    assert calls == [(k, (2, 64, 32), (64, 32)) for k in (4, 8, 10)]
    state = Recorder(**ARGS, n_devices=2, io_rate=1000).run(10**6, t_end=5.0)
    assert 5 <= state.time < 5 + 2 * state.dt and calls[-1][0] == state.step


def test_divergence_is_reported():
    class Bad(Simulation):
        def get_force(self, i, x, t):
            return jnp.nan

    with pytest.raises(FloatingPointError):
        Bad(nx=16, ny=16, n_devices=1).run(3)
