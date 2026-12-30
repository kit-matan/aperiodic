"""The scattering of a disordered solvent: structure factors beside those of the atoms, and their
search in the voids of simulated crystals whose solvent is known."""
import re

import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import generate
from aperiodic.mistakes import find
from aperiodic.project import Project, dump, from_shelx, structure_from
from aperiodic.refine import Refinement
from aperiodic.solvent import Search, Solvent, unlisted
from aperiodic.structure import Atom, Structure

from test_archive import reflections

CENTRE = np.array([.99, 0, .03])        # its images are 8.9 A apart in the cell of `cage`


def cage(symmetry="P 21 21 21", room=2.8, seed=3):
    """Atoms at random, 2.2 A apart, that leave a ball of this radius empty around CENTRE."""
    rng = np.random.default_rng(seed)
    st = structure_from({"cell": [12, 13, 14, 90, 90, 90], "symmetry": symmetry, "atoms": []})
    ops = st.group.operations

    def near(x, others):
        d = np.asarray(others) - x
        return np.linalg.norm((d - np.round(d)) @ st.cell.direct, axis=1).min()
    void = [op.R3 @ CENTRE + op.v[:3] for op in ops]
    taken, atoms = [], []
    for x in rng.random((20000, 3)):
        mine = [op.R3 @ x + op.v[:3] for op in ops]
        if near(x, void) > room + 1.7 and near(x, mine[1:]) > 2.2 and \
                (not taken or near(x, taken) > 2.2):
            taken += mine
            k = len(atoms)
            atoms.append({"label": f"{'CNO'[k % 3]}{k + 1}", "element": "CNO"[k % 3],
                          "x": x.round(5).tolist(), "U": round(.02 + .02 * rng.random(), 4)})
    return {"cell": [12, 13, 14, 90, 90, 90], "symmetry": symmetry, "wavelength": .71073,
            "atoms": atoms}


def smeared(doc, blobs=((0, 0, 0, 1.), (.09, .02, -.03, .8), (-.05, .06, .05, .7))):
    """The structure with a solvent of a few very mobile oxygens; and its electrons in one void."""
    extra = [{"label": f"S{k}", "element": "O", "x": (CENTRE + b[:3]).tolist(), "U": .15,
              "occ": b[3]} for k, b in enumerate(blobs)]
    return structure_from({**doc, "atoms": doc["atoms"] + extra}), 8 * sum(b[3] for b in blobs)


def job(tmp_path, noise=0.0, most=.55, **more):
    """A project of the cage alone with the intensities of the cage and its solvent."""
    doc = {**cage(), **more}
    full, electrons = smeared(doc)
    H = generate(full, most)
    I = 4 * full.intensity(H)[0]
    rng = np.random.default_rng(1)
    sigma = np.maximum(noise, 1e-3) * (I + .02 * I.mean()) + 1e-3 * I.mean()
    I = I + noise * rng.normal(size=len(I)) * sigma / max(noise, 1e-9)
    np.savetxt(tmp_path / "a.hkl", np.column_stack([H[:, :3], I, sigma]), "%d %d %d %.4f %.4f")
    doc |= {"data": {"file": "a.hkl", "format": "hkl"},
            "refine": {"scale": 2.0, "weights": [0, 0]}}
    dump(doc, tmp_path / "a.yaml")
    return doc, full, electrons


# Beside the atoms --------------------------------------------------------------------------
@pytest.mark.parametrize("symmetry", ["P 21 21 21", "P 1 21/c 1", "C 1 2 1"])
def test_the_structure_factors_of_a_part_are_those_of_its_atoms(symmetry, monkeypatch):
    """Atoms that are given as structure factors, only for one of each set of equivalents."""
    doc = cage(symmetry)
    del doc["wavelength"]                   # without f'', which no real density has
    full, _ = smeared(doc)
    alone, some = structure_from(doc), generate(full, .3)[:, :3]
    part = structure_from({**doc, "atoms": [{"label": a.label, "element": "O", "x": a.x.tolist(),
                                             "U": .15, "occ": a.occ}
                                            for a in full.atoms if a.label[0] == "S"]})
    alone.solvent = Solvent(alone, some, part.structure_factors(some)[0])
    every = np.vstack([some @ op.R3 for op in full.group.operations] + [-some])
    assert alone.solvent.has(every)[0].all()
    assert np.allclose(alone.structure_factors(every)[0], full.structure_factors(every)[0],
                       atol=1e-6 * abs(full.structure_factors(every)[0]).max())
    for off in "", "off":
        monkeypatch.setenv("APERIODIC_KERNELS", off)
        assert np.allclose(alone.intensity(every)[0], full.intensity(every)[0], rtol=1e-5)


def test_derivatives_know_the_solvent():
    doc = cage()
    full, _ = smeared(doc)
    st = structure_from(doc)
    H = generate(st, .4)
    rng = np.random.default_rng(5)
    st.solvent = Solvent(st, H, 30 * (rng.normal(size=len(H)) + 1j * rng.normal(size=len(H))))
    r = Refinement(st, reflections(H[:, :3]), scale=1.0)
    Ic, J = r.calculate(derivatives=True)
    name = f"{st.atoms[0].label}.x"
    k = r.names.index(name)
    values, h = r.get(), 1e-5
    up, down = values.copy(), values.copy()
    up[k] += h
    down[k] -= h
    r.set(up)
    high = r.calculate()[0]
    r.set(down)
    low = r.calculate()[0]
    slope = (high - low) / (2 * h)
    J = J if J.shape[0] == len(H) else J.T
    assert np.allclose(J[:, k], slope, atol=1e-4 * abs(slope).max())


def test_scale_and_U_and_the_other_hand():
    st = structure_from(cage())
    H = np.array([[1, 2, 3], [2, 0, 1]])
    F = np.array([3 + 4j, -2 + 1j])
    s = Cell(12, 13, 14, 90, 90, 90).stol(H.astype(float))
    given = Solvent(st, H, F, .5, .04)
    assert np.allclose(given.at(H), .5 * F * np.exp(-8 * np.pi**2 * .04 * s**2))
    assert np.allclose(Solvent(st, H, F, inverted=True).at(H), F.conj())
    assert not Solvent(st, H, F).at(np.array([[3, 3, 3], [90, 0, 0]])).any()


def test_the_file(tmp_path):
    st = structure_from(cage())
    H, F = np.array([[1, 2, 3], [-2, 0, 1]]), np.array([3.25 + 4j, -2 + 1.5j])
    Solvent.write(tmp_path / "a.fab", H, F, "a note\nof two lines")
    back = Solvent.read(st, tmp_path / "a.fab")
    assert np.allclose(back.at(H), F) and len(back.listed) == 2
    (tmp_path / "b.fab").write_text("\n1 0 0 1.0\n")
    for name in "b.fab", "c.fab":
        with pytest.raises(ValueError, match="has no lines|there is no file"):
            Solvent.read(st, tmp_path / name)


# The search --------------------------------------------------------------------------------
def test_a_known_solvent_is_found(tmp_path):
    _, full, electrons = job(tmp_path)
    p = Project.load(tmp_path / "a.yaml")
    data, _ = p.reflections()
    r = p.refinement(data)
    before = r.statistics(r.calculate()[0])["R1"]
    s = Search(r)
    s.cycles()
    assert len(s.cavities) == 1 and s.cavities[0].alike == 4 and s.measured.all()
    away = s.cavities[0].centre - np.array([op.R3 @ CENTRE + op.v[:3]
                                            for op in full.group.operations])
    away = np.linalg.norm((away - np.round(away)) @ full.cell.direct, axis=1).min()
    assert away < 1
    assert s.found()[0] == pytest.approx(electrons, rel=.05)
    assert before > .1 and r.statistics(r.calculate()[0])["R1"] < .02
    assert r.extra["scale"] == pytest.approx(2, rel=.01)
    # its structure factors are those of the atoms that were taken
    names = {a.label for a in p.structure.atoms}
    part = structure_from({**cage(), "atoms": [
        {"label": a.label, "element": "O", "x": a.x.tolist(), "U": .15, "occ": a.occ}
        for a in full.atoms if a.label not in names]})
    F = part.structure_factors(s.H)[0]
    low = full.cell.stol(s.H) < .25
    assert np.sqrt((abs(s.F - F)[low] ** 2).mean() / (abs(F[low]) ** 2).mean()) < .12


def test_the_command_and_what_follows_from_it(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, _, electrons = job(tmp_path, noise=.02)
    assert main(["solvent", "a.yaml"]) == 0
    text = capsys.readouterr().out
    doc = yaml.safe_load(open("a_solvent.yaml"))
    void, = doc["solvent"]["voids"]
    assert void["scattering"] == pytest.approx(electrons, rel=.06) and void["alike"] == 4
    assert doc["solvent"]["file"] == "a_solvent.fab" and "NOTE" not in text
    first, last = (float(v) for v in (re.search(r"as given: R1 (\S+),", text)[1],
                                      re.findall(r"R1 (\S+),", text)[-1]))
    assert first > .1 and last < .04
    assert main(["check", "a_solvent.yaml"]) == 0
    assert main(["refine", "a_solvent.yaml"]) == 0
    R1 = float(re.search(r"^converged: R1 (\S+)", capsys.readouterr().out, re.M)[1])
    assert R1 == pytest.approx(last, abs=.002)
    # a CIF with everything in it, and back
    assert main(["publish", "a_solvent.yaml", "-o", "a.cif"]) == 0
    cif = open("a.cif").read()
    assert "_aperiodic_solvent_void_scattering" in cif and "van der Sluis" in cif
    assert main(["unpack", "a.cif", "-o", "back"]) == 0
    back = Project.load("back/a_solvent.yaml") if (tmp_path / "back/a_solvent.yaml").exists() \
        else Project.load(next((tmp_path / "back").glob("*.yaml")))
    assert back.structure.solvent.at(np.array([[1, 1, 1]])).any()


def test_shelxl_gets_it_and_gives_it_back(tmp_path):
    from aperiodic.export import write_shelx
    doc, _, _ = job(tmp_path)
    st = structure_from(doc)
    H = generate(st, .56)[:, :3]
    F = 20 * np.exp(-30 * st.cell.stol(H) ** 2) * np.exp(1j * H[:, 0])
    Solvent.write(tmp_path / "s.fab", H, F)
    doc["solvent"] = {"file": "s.fab", "scale": .9, "U": .01}
    p = Project(doc, tmp_path)
    write_shelx(p, tmp_path / "x")
    assert "\nABIN\n" in (tmp_path / "x.ins").read_text()
    q = Project(from_shelx(tmp_path / "x.ins", tmp_path / "x.hkl"), tmp_path)
    assert np.allclose(q.structure.solvent.at(H), p.structure.solvent.at(H), atol=2e-4)
    assert np.allclose(q.structure.intensity(H)[0], p.structure.intensity(H)[0], rtol=1e-3, atol=.5)


def test_mistakes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    doc, _, _ = job(tmp_path)
    st = structure_from(doc)
    H = generate(st, .3)[:, :3]
    Solvent.write("s.fab", H, np.ones(len(H)))
    st.solvent = Solvent.read(st, "s.fab")
    assert "no structure factor for" in unlisted(st, generate(st, .5)) and not unlisted(st, H)
    for block, said in (({"scale": 2}, "'file'"), ({"file": "none.fab"}, "no file"),
                        ({"file": "s.fab", "sale": 1}, "sale")):
        with pytest.raises(ValueError, match=said):
            Project({**doc, "solvent": block}, tmp_path)
    given = {**doc, "solvent": {"file": "s.fab"}}
    with pytest.raises(ValueError, match="several sets"):
        Project({**given, "data": [{**doc["data"], "name": "a"}], }, tmp_path)
    dump({**doc, "solvent": {"file": "none.fab"}}, "bad.yaml")
    assert any("none.fab" in m["message"] for m in find("bad.yaml"))
    dump({**doc, "atoms": doc["atoms"] + [
        {"label": "Xe1", "element": "Xe", "x": CENTRE.tolist(), "U": .1}]}, "full.yaml")
    r = Project.load("full.yaml")
    with pytest.raises(ValueError, match="no void of"):
        Search(r.refinement(r.reflections()[0]), smallest=500)


def test_other_axes_leave_it_out(tmp_path):
    from aperiodic.transform import transformed
    doc = {**cage(), "solvent": {"file": "s.fab"}}
    new, *_, notes = transformed(doc, np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))
    assert "solvent" not in new and any("solvent" in n for n in notes)
