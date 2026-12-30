"""Layers of reciprocal space."""
from pathlib import Path

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.layers import Layer, calculated, measured
from aperiodic.project import Project

MAGNET = Path(__file__).parent.parent / "examples" / "modulated_magnet" / "job.yaml"
MONOCLINIC = {"cell": [6.1, 7.3, 8.2, 90, 104, 90], "symmetry": "P 1 21/c 1", "atoms": [
    {"label": "S1", "element": "S", "x": [.12, .21, .34], "U": .02}]}


@pytest.mark.parametrize("name, free, fixed", [
    ("hk0", (0, 1), 0), ("h1l", (0, 2), 1), ("-2kl", (1, 2), -2), ("h k 1/3", (0, 1), 1 / 3),
    ("h0.27l", (0, 2), 0.27)])
def test_names(name, free, fixed):
    layer = Layer.named(name)
    assert layer.free == free and layer.fixed == pytest.approx(fixed)


@pytest.mark.parametrize("name", ["hkl", "h00", "klh", "hk", "hk0.", "xyz"])
def test_wrong_names(name):
    with pytest.raises(ValueError, match="is not a layer"):
        Layer.named(name)


@pytest.mark.parametrize("name", ["hk0", "h2l", "1kl"])
def test_distances_and_angles_in_a_layer_are_those_of_the_reciprocal_lattice(name):
    pytest.importorskip("cctbx")
    from cctbx import uctbx
    cell = Project(MONOCLINIC).structure.cell
    unit = uctbx.unit_cell(MONOCLINIC["cell"])
    layer = Layer.named(name)
    h = np.zeros((12, 3), int)
    rng = np.random.default_rng(1)
    h[:, list(layer.free)] = rng.integers(-5, 6, (12, 2))
    h[:, 3 - sum(layer.free)] = layer.fixed
    place, away = layer.places(cell, h)
    assert abs(away).max() < 1e-12
    for i in range(11):
        diff = tuple((h[i] - h[i + 1]).tolist())
        if any(diff):
            assert np.linalg.norm(place[i] - place[i + 1]) == pytest.approx(1 / unit.d(diff))


def test_every_reflection_of_the_layer_is_there():
    pytest.importorskip("cctbx")
    from cctbx import crystal, miller
    st = Project(MONOCLINIC).structure
    spots = calculated(st, Layer.named("h0l"), 0.5)
    symmetry = crystal.symmetry(MONOCLINIC["cell"], "P 1 21/c 1")
    all_ = miller.build_set(symmetry, False, d_min=1.0).expand_to_p1()
    expected = {s for h in all_.indices() if h[1] == 0 for s in (h, tuple(-v for v in h))}
    assert {tuple(h[:3]) for h in spots.H.tolist()} == expected
    assert all(h[2] % 2 == 0 for h in spots.H)                       # the glide plane
    pair = {tuple(h): i for h, i in zip(spots.H.tolist(), spots.I)}
    assert all(pair[-h[0], 0, -h[2], 0] == pytest.approx(pair[h]) for h in pair)


def test_measured_ones_with_their_equivalents_and_raw():
    p = Project.load(MAGNET)
    data, _ = p.reflections()
    layer = Layer.named("hk0")
    spots = measured(p, layer)
    st = p.structure
    q = st.group.scattering(spots.H)
    assert abs(q[:, 2]).max() < 0.05 and spots.order.max() == abs(data.H[:, 3]).max()
    known = {tuple(h): i for h, i in zip(data.H.tolist(), data.I)}
    same = st.group.representative(spots.H)
    for h, i in zip(same.tolist(), spots.I):
        assert known.get(tuple(h), i) == pytest.approx(i)
    raw = measured(p, layer, raw=True)
    assert 0 < len(raw.H) <= len(spots.H)


def test_the_command(tmp_path, capsys):
    out = tmp_path / "x"
    assert main(["layer", str(MAGNET), "hk0", "--calculated", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "of order 1" in text and out.with_suffix(".png").exists()
    table = np.loadtxt(tmp_path / "x_calculated.txt")
    assert table.shape[1] == 5
    assert main(["layer", str(MAGNET), "hk0.4999", "--thickness", "1e-9"]) == 2
    assert "no reflection in this layer" in capsys.readouterr().err
