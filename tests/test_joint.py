"""One structure and several sets of data, and reflections with wavelengths of their own."""
import copy

import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.data import generate
from aperiodic.fourier import crystal_amplitudes
from aperiodic.project import Project
from aperiodic.refine import EXTINCTION

ATOMS = [
    {"label": "Pb", "element": "Pb", "x": [0.25, 0.25, 0.08], "U": 0.010},
    {"label": "Ti", "element": "Ti", "x": [0.02, 0.27, 0.55], "U": 0.007},
    {"label": "O", "element": "O", "x": [0.31, 0.06, 0.62], "U": 0.012}]
BASE = {"cell": [6.1, 7.3, 8.2, 90, 101, 90], "symmetry": "P 1 21/c 1", "atoms": ATOMS}


def simulate(tmp_path, doc, name, radiation, wavelength, scale, extinction=0.0, smax=0.7,
             friedel=False, seed=0, waves=None):
    """A file with calculated intensities that have noise of their sigma."""
    beam = {"radiation": radiation, "wavelength": wavelength}
    doc = copy.deepcopy(doc)
    for a in doc["atoms"] if radiation == "neutron" else ():
        a.pop("multipole", None)
    st = Project({**doc, **beam}).structure
    H = generate(st, smax, friedel=friedel)
    H = H[np.arange(len(H)) % 3 < 2]
    I = st.intensity(H)[0]
    rng = np.random.default_rng(seed)
    lam = np.full(len(H), wavelength) if waves is None else rng.uniform(*waves, len(H))
    if extinction:
        s = st.cell.stol(st.group.scattering(H)) * lam
        front, y = EXTINCTION["shelx"]
        I = I * y(extinction * front(st, s, lam) * I, 1 - 2 * s * s)[0]
    I = I * scale**2
    sigma = 0.02 * I + 0.004 * I.mean()
    I = I + rng.normal(size=len(I)) * sigma
    rows = [H[:, :3], I[:, None], sigma[:, None]]
    fmt = ["%4d"] * 3 + ["%14.7g"] * 2
    if waves is not None:
        rows.append(lam[:, None])
        fmt.append("%9.5f")
    np.savetxt(tmp_path / f"{name}.hkl", np.hstack(rows), fmt=fmt)
    return {"name": name, "file": f"{name}.hkl", "format": "hkl", **beam}


def moved(doc):
    doc = copy.deepcopy(doc)
    for a in doc["atoms"]:
        a["x"] = [v + d for v, d in zip(a["x"], (0.004, -0.003, 0.003))]
        a["U"] = 0.009
    return doc


@pytest.fixture()
def both(tmp_path):
    sets = [simulate(tmp_path, BASE, "xray", "xray", 0.71073, 0.3, seed=1),
            simulate(tmp_path, BASE, "neutron", "neutron", 1.1, 2.0, extinction=0.02, seed=2)]
    sets[1]["refine"] = {"extinction": 0.005}
    return {**moved(BASE), "data": sets, "refine": {"fix": ["*.occ"]}}


def refined(doc, folder):
    p = Project(doc, folder)
    r = p.refinement(p.reflections()[0])
    return p, r, r.refine()


def test_both_sets_give_the_atoms_back(tmp_path, both):
    p, r, res = refined(both, tmp_path)
    assert res.converged and 0.85 < res.goof < 1.15
    for a in ATOMS:
        for c, x in zip("xyz", a["x"]):
            n = f"{a['label']}.{c}"
            assert abs(res.values[n] - x) < 4 * res.esds[n]
    for n, true in (("xray/scale", 0.3), ("neutron/scale", 2.0), ("neutron/extinction", 0.02)):
        assert abs(res.values[n] - true) < 4 * res.esds[n]
    assert set(res.sets) == {"xray", "neutron"}
    assert sum(s["n"] for s in res.sets.values()) == res.n_data


def test_the_oxygen_is_better_known_than_from_x_rays_alone(tmp_path, both):
    _, _, res = refined(both, tmp_path)
    x = both["data"][0]
    alone = {**both, "data": {k: x[k] for k in ("file", "format")}, "radiation": "xray",
             "wavelength": x["wavelength"]}
    _, _, one = refined(alone, tmp_path)
    assert res.esds["O.x"] < 0.7 * one.esds["O.x"]
    assert res.sets["xray"]["R1"] == pytest.approx(one.R1, abs=0.002)


def test_derivatives(tmp_path, both):
    p = Project(both, tmp_path)
    r = p.refinement(p.reflections()[0])
    _, J = r.calculate(True)
    p0 = r.get()
    for name in ("O.x", "Pb.Uiso", "xray/scale",
                 "neutron/scale", "neutron/extinction"):
        k, h = r.names.index(name), 1e-6
        ends = []
        for sign in (1, -1):
            q = p0.copy()
            q[k] += sign * h
            r._assign(q)
            ends.append(r.calculate()[0])
        r._assign(p0)
        assert np.allclose(J[:, k], (ends[0] - ends[1]) / (2 * h), rtol=1e-4,
                           atol=1e-5 * abs(J[:, k]).max())


def test_each_set_has_its_own_map(tmp_path, both):
    p, r, _ = refined(both, tmp_path)
    ratio = {}
    for name in p.sets:
        amplitudes = crystal_amplitudes(r.illuminate(name))
        ratio[name] = amplitudes.Fc.max()
    assert ratio["xray"] > 5 * ratio["neutron"] / 10 and p.structure.radiation == "neutron"
    r.illuminate()
    assert p.structure.radiation == "xray"
    with pytest.raises(ValueError, match="choose one of the data sets"):
        crystal_amplitudes(r)


def test_command_line_and_the_written_project(tmp_path, both, capsys):
    path = tmp_path / "both.yaml"
    path.write_text(yaml.safe_dump(both))
    out = tmp_path / "elsewhere"
    out.mkdir()
    assert main(["refine", str(path), "-o", str(out / "new")]) == 0
    printed = capsys.readouterr().out
    assert "neutron: neutron, 1.1 A" in printed and "  xray: R1" in printed
    assert (out / "new-xray.fcf.txt").exists() and (out / "new-neutron.fcf.txt").exists()
    new = yaml.safe_load((out / "new.yaml").read_text())
    assert new["data"][1]["refine"]["extinction"] == pytest.approx(0.02, rel=0.3)
    assert main(["check", str(out / "new.yaml")]) == 0
    assert main(["fourier", str(out / "new.yaml"), "--data", "neutron", "--peaks", "1"]) == 0
    assert "fm" in capsys.readouterr().out
    assert main(["fourier", str(out / "new.yaml"), "--data", "electron"]) != 0


def test_neutrons_see_the_moments_and_x_rays_the_multipoles(tmp_path):
    doc = copy.deepcopy(BASE)
    doc["atoms"][1] |= {"moment": [0, 2.0, 0], "ion": "Ti3+"}
    doc["atoms"][2]["multipole"] = {"Pv": 6.4, "kappa": 1.02}
    sets = [simulate(tmp_path, doc, "x", "xray", 0.71, 1.0, seed=3),
            simulate(tmp_path, doc, "n", "neutron", 1.1, 1.0, seed=4)]
    p, r, res = refined({**moved(doc), "data": sets, "refine": {"fix": ["*.occ"]}}, tmp_path)
    assert res.converged and 0.85 < res.goof < 1.15
    assert abs(res.values["Ti.my"] - 2.0) < 4 * res.esds["Ti.my"]
    kappa = "O.kappa"
    assert abs(res.values[kappa] - 1.02) < 4 * res.esds[kappa]
    assert 0 < res.esds[kappa] < 0.02


@pytest.mark.parametrize("change, message", [
    (lambda d: d["data"][0].update(name="neutron"), "name of its own"),
    (lambda d: d.update(radiation="xray"), "belong to each"),
    (lambda d: d["data"][0].update(radiation="electron"), "electrons"),
    (lambda d: d["data"][0].update(refine={"fix": ["O.x"]}), "unknown key"),
    (lambda d: d["refine"].update(scale=1.0), "unknown key"),
    (lambda d: d.update(data=[]), "one block, or a list")])
def test_what_is_refused(tmp_path, both, change, message):
    change(both)
    with pytest.raises(ValueError, match=message):
        Project(both, tmp_path)


def test_a_wavelength_for_each_reflection(tmp_path):
    """Time of flight: the extinction of a reflection depends on the wavelength that saw it."""
    block = simulate(tmp_path, BASE, "tof", "neutron", 1.0, 1.5, extinction=0.02, seed=5,
                     friedel=False, waves=(0.6, 1.4))
    doc = {**moved(BASE), "radiation": "neutron", "refine": {"extinction": 0.005, "fix": ["*.occ"]},
           "data": {"file": block["file"], "format": "hkl", "wavelengths": True}}
    _, _, res = refined(doc, tmp_path)
    assert res.converged and 0.8 < res.goof < 1.2
    assert abs(res.values["extinction"] - 0.02) < 4 * res.esds["extinction"]
    doc["data"]["merge"] = True
    with pytest.raises(ValueError, match="not averaged"):
        Project(doc, tmp_path).reflections()


def test_hklf_2(tmp_path):
    (tmp_path / "a.hkl").write_text("   1   0   0   12.50    0.30   1 0.75000\n"
                                    "   0   2   0    8.00    0.20   2 1.25000\n"
                                    "   0   0   0    0.00    0.00   0\n")
    p = Project({**BASE, "radiation": "neutron",
                 "data": {"file": "a.hkl", "format": "shelx", "wavelengths": True}}, tmp_path)
    data, _ = p.reflections()
    assert data.wavelength.tolist() == [0.75, 1.25] and data.batch.tolist() == [1, 2]
    assert data[data.I < 10].wavelength.tolist() == [1.25]
