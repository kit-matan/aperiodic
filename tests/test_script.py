"""Refinements from Python and in steps."""
from pathlib import Path

import numpy as np
import pytest
import yaml
from salts import salts

from aperiodic.__main__ import main
from aperiodic.project import Project
from aperiodic.script import Job


@pytest.fixture(scope="module")
def powder(tmp_path_factory):
    return salts(tmp_path_factory.mktemp("salts"), free=[["b*", "*:scale"]])


def crystal(folder):
    """NaCl with intensities of its own structure, begun with wrong U."""
    doc = {"title": "salt", "cell": [5.64, 5.64, 5.64, 90, 90, 90], "symmetry": "F m -3 m",
           "atoms": [{"label": "Na", "element": "Na", "x": [0, 0, 0], "U": 0.015},
                     {"label": "Cl", "element": "Cl", "x": [0.5, 0.5, 0.5], "U": 0.02}],
           "data": {"file": "salt.hkl", "format": "shelx"},
           "radiation": "xray", "wavelength": 0.71073, "refine": {"cycles": 20, "fix": ["*.occ"]}}
    HKL = [(h, k, m) for h in range(7) for k in range(h + 1) for m in range(k + 1)
           if h + k + m and len({h % 2, k % 2, m % 2}) == 1]
    path = folder / "salt.yaml"
    (folder / "salt.hkl").write_text("".join("%4d%4d%4d%8.2f%8.2f\n" % (*H, 1, 1) for H in HKL))
    path.write_text(yaml.safe_dump(doc))
    job = Job(path)
    I = job.calculate().Ic
    I = I * 9000 / I.max()
    I += np.random.default_rng(3).normal(size=len(I)) * (1 + 0.01 * I)
    (folder / "salt.hkl").write_text("".join(
        "%4d%4d%4d%8.2f%8.2f\n" % (*H, v, 1 + 0.01 * v) for H, v in zip(HKL, I)))
    job["atoms/Na/U"] = job["atoms/Cl/U"] = 0.03
    job.save(path)
    return path


def test_paths(powder):
    job = Job(powder)
    first = job.doc["phases"][0]
    name = first["name"]
    assert job[f"phases/{name}"] is first and job["phases/1"] is first
    assert job["phases/1/atoms/2/x"] == first["atoms"][1]["x"]
    job["refine/cycles"] = 7
    limits = [20, 60]
    job["patterns/1/limits"] = limits
    limits[0] = 0
    assert job["patterns/1/limits"] == [20, 60] and job["refine/cycles"] == 7
    del job["refine/cycles"]
    for wrong in ("phases/none", "phases/1/none", "refine/cycles", "phases/3/cell", "title/x", ""):
        with pytest.raises(KeyError):
            job[wrong]
    assert "limits" not in Job(powder).doc["patterns"][0]       # a copy, not the file
    job["refine/cicles"] = 3
    with pytest.raises(ValueError, match="cicles"):
        job.save(powder.parent / "wrong.yaml")
    assert not (powder.parent / "wrong.yaml").exists()


def test_free_and_fix(powder):
    job = Job(powder)
    job.free("*:a", ["b*", "zero"])
    assert job["refine/free"] == ["b*", "*:scale", "*:a", "zero"]
    job.fix("*:a", "zero")
    assert job["refine/free"] == ["b*", "*:scale"]
    with pytest.raises(ValueError, match="'V' is not in 'free'"):
        job.fix("V")


def test_powder(powder, tmp_path):
    job = Job(powder)
    with pytest.raises(ValueError, match="first"):
        job.pattern()
    before = job.refine().Rwp
    p = job.pattern()
    assert len(p.x) == len(p.observed) == len(p.calculated) == len(p.sigma) == len(p.background)
    w = 1 / p.sigma**2
    assert before == pytest.approx(np.sqrt(np.sum(w * (p.observed - p.calculated)**2)
                                           / np.sum(w * p.observed**2)), rel=1e-9)
    with pytest.raises(ValueError, match="choose a phase"):
        job.reflections()
    name = job["phases/1/name"]
    table = job.reflections(name)
    assert len(table["H"]) == len(table["Ic"]) > 5
    # what was refined is in the document, so nothing is left to do
    assert job.calculate().Rwp == pytest.approx(before, rel=1e-4)
    job.free(f"{name}:a")
    assert job.refine().Rwp <= before * 1.0001
    written = job.write(tmp_path / "out")
    assert len(written) >= 4 and all(Path(n).exists() for n in written)
    again = Job(tmp_path / "out.yaml")                          # finds the data from there
    assert again.calculate().Rwp == pytest.approx(job.result.Rwp, rel=1e-4)
    again["refine/free"] = []
    assert again.calculate().Rwp == pytest.approx(job.result.Rwp, rel=1e-4)
    with pytest.raises(ValueError, match="free"):
        again.refine()


def test_simulate(powder):
    job = Job(powder)
    curve, = job.simulate((20, 60), 0.02, peak=5000, background=30, seed=2)
    assert len(curve.x) == 2001 and curve.x[-1] == pytest.approx(60)
    assert curve.calculated.max() == pytest.approx(5030, rel=0.01)
    assert not np.allclose(curve.observed, curve.calculated)


def test_crystal(tmp_path):
    job = Job(crystal(tmp_path))
    job.fix("Cl.Uiso")
    assert job["refine/fix"] == ["*.occ", "Cl.Uiso"]
    first = job.refine().R1
    assert job["atoms/Cl/U"] == 0.03 and job["atoms/Na/U"] != 0.03
    job.free("Cl.Uiso")
    second = job.refine()
    assert second.converged and second.R1 < 0.03 < first
    assert job["atoms/Na/U"] == pytest.approx(0.015, abs=1e-3)
    assert job["atoms/Cl/U"] == pytest.approx(0.02, abs=1e-3)
    assert set(job.reflections()) == {"H", "Io", "sigma", "Ic"}
    job.write(tmp_path / "out")
    assert Project.load(tmp_path / "out.yaml").doc["atoms"][0]["U"] == job["atoms/Na/U"]


def test_steps(tmp_path, capsys):
    powder, name = salts(tmp_path, neutron=True, free=["*/b*", "*:scale"]), "NaCl"
    steps = [{"name": "scales", "cycles": 5},
             {"name": "a cell of its own", "free": f"xray/{name}:a", "save": "step2.yaml",
              "copy": {f"patterns/1/phases/{name}/cell": f"phases/{name}/cell"}},
             {"set": {"patterns/1/limits": [25, 70]}, "fix": [f"xray/{name}:a"]}]
    path = tmp_path / "steps.yaml"
    path.write_text(yaml.safe_dump(steps))
    assert main(["steps", str(powder), str(path), "-o", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "step 1, scales: " in out and "step 3: " in out
    doc = Project.load(tmp_path / "out.yaml").doc
    assert doc["patterns"][0]["limits"] == [25, 70]
    assert "cell" in Job(powder.parent / "step2.yaml")[f"patterns/1/phases/{name}"]
    assert "limits" not in Job(powder.parent / "step2.yaml")["patterns/1"]
    path.write_text(yaml.safe_dump({"steps": [{"fre": "b*"}]}))
    assert main(["steps", str(powder), str(path)]) == 2
    path.write_text(yaml.safe_dump([{"name": "wrong", "set": {"phases/none/cell": 1}}]))
    assert main(["steps", str(powder), str(path)]) == 2
    assert "step 1, wrong: phases/none/cell: no 'none' among " in capsys.readouterr().err
