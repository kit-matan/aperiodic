"""When are two magnetic structures the same, and which different ones fit the same data?"""
import itertools

import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.arrangements import ALIKE, Arrangement
from aperiodic.cell import Cell
from aperiodic.project import PowderProject, Project, dump
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

from test_moments import nuclear, spots

CELL, Q = Cell(5.3, 7.6, 5.1, 90, 90, 90), np.array([0, 0, .217])
PNMA = SuperspaceGroup.from_symbol("P n m a").operations
PLACES = [(op.R3 @ [.1, .2, .3] + op.v[:3]) % 1 for op in PNMA]
rng = np.random.default_rng(0)


def crystal(waves):
    group = SuperspaceGroup(["x1,x2,x3,x4"], tuple(Q))
    return Structure(CELL, group, [Atom(f"Fe{i}", "Fe", x, .01, ion="Fe3+", moment=[0, 0, 0],
                                        moment_mod=[w]) for i, (x, w) in enumerate(zip(PLACES, waves))],
                     "neutron", 1.5)


def turned(waves, op):
    """The crystal after an operation, by moving the moments of twelve cells one by one."""
    out = np.zeros_like(waves)
    for j, x in enumerate(PLACES):
        y = op.R3 @ x + op.v[:3]
        to = min(range(8), key=lambda k: np.linalg.norm(y - PLACES[k] - np.round(y - PLACES[k])))
        r = PLACES[to] + np.outer(np.arange(12), [0, 0, 1])
        was = 2 * np.pi * (r - op.v[:3]) @ np.linalg.inv(op.R3).T @ Q
        m = np.outer(np.sin(was), waves[j, 0]) + np.outer(np.cos(was), waves[j, 1])
        m = m @ op.R3.T * np.linalg.det(op.R3)
        now = 2 * np.pi * r @ Q
        out[to] = np.linalg.lstsq(np.column_stack([np.sin(now), np.cos(now)]), m, rcond=None)[0]
    return out


@pytest.mark.parametrize("op", PNMA, ids=str)
def test_another_domain_is_the_same_arrangement(op):
    waves = rng.normal(size=(8, 2, 3))
    here, there = Arrangement(crystal(waves), PNMA), Arrangement(crystal(turned(waves, op)))
    assert here.likeness(there) == pytest.approx(1, abs=1e-4)
    if (op.R3 != np.eye(3)).any():
        assert Arrangement(crystal(waves)).likeness(there) < .9


def test_phase_and_sign_and_nothing_else():
    waves, t = rng.normal(size=(8, 2, 3)), .7131
    a = Arrangement(crystal(waves))
    S, C = waves[:, 0], waves[:, 1]
    shifted = np.stack([S * np.cos(t) - C * np.sin(t), S * np.sin(t) + C * np.cos(t)], axis=1)
    assert a.likeness(Arrangement(crystal(-shifted))) == pytest.approx(1, abs=1e-4)
    one = shifted.copy()
    one[0] *= -1
    assert a.likeness(Arrangement(crystal(one))) < .95
    # by the definition 1 - |a - b|^2 / (|a|^2 + |b|^2)
    assert a.likeness(Arrangement(crystal(1.2 * waves))) == pytest.approx(1 - .04 / 2.44, abs=1e-4)


def test_domains_of_a_supercell():
    """k = 0 0 1/2: the moments of two layers up and down; begun one layer later it is the same."""
    def layers(*signs):
        group = SuperspaceGroup(["x1,x2,x3"])
        return Structure(Cell(4, 4, 10, 90, 90, 90), group, [
            Atom(f"Fe{i}", "Fe", [0, 0, i / 4], .01, ion="Fe3+", moment=[*m])
            for i, m in enumerate(signs)], "neutron", 1.5)
    parent = SuperspaceGroup.from_symbol("P 4/m m m").operations
    x, y, z = np.eye(3)
    half = [[1, 0, 0], [0, 1, 0], [0, 0, 4]]
    a = Arrangement(layers(x, y, -x, -y), parent, half)
    for other, same in ((y, -x, -y, x), True), ((x, -y, -x, y), True), ((x, x, -x, -x), False), \
            ((z, y, -z, -y), False):
        assert (a.likeness(Arrangement(layers(*other))) > ALIKE) is same
    assert a.kind() == "coplanar, across (0 0 1)"
    assert Arrangement(layers(x, -x, x, -x)).kind() == "collinear along (1 0 0)"


def test_the_words():
    waves = np.zeros((8, 2, 3))
    waves[0], waves[1], waves[2] = [[2, 0, 0], [0, 0, 2]], [[0, 0, 0], [0, 3, 3]], [[0, 0, 1], [2, 0, 0]]
    shapes = {label: (rms, words) for label, rms, words in Arrangement(crystal(waves)).shapes()}
    assert shapes["Fe0"] == (pytest.approx(2), "amplitude 2.00 on a circle across (0 1 0)")
    assert shapes["Fe1"] == (pytest.approx(3), "amplitude 4.24 on a line along (0 1 1)")
    assert shapes["Fe2"][1] == "amplitudes 2.00 along (1 0 0) and 1.00 along (0 0 1)"


FE = {"label": "Fe1", "element": "Fe", "x": [.12, .2, .31], "U": .005}
O = {"label": "O1", "element": "O", "x": [.4, .35, .15], "U": .008}
MONO, K = [5.3, 7.6, 5.1, 90, 97, 90], ["-k", "0", ".31", "0", "--atoms", "Fe1=Fe3+"]


def helix(structure):
    """2 Bohr magnetons, round a circle across the bisector of a and c."""
    unit = structure.cell.direct / structure.cell.lengths[:, None]
    atom = next(a for a in structure.atoms if a.magnetic)
    atom.moment_mod = 2 * np.array([[[.6, 0, .8], [0, 1, 0]]]) @ np.linalg.inv(unit)


def table(out):
    """{name: chi^2} of the different arrangements."""
    return {ln.split()[0]: float(ln.split("chi^2")[1].split()[0]) for ln in
            out.split("different arrangements")[1].splitlines() if "parameters;" in ln}


def test_a_helix_of_a_crystal_is_the_only_one_that_fits(tmp_path, capsys):
    path = nuclear(tmp_path, MONO, "P 1 21/n 1", spots(3), [FE, O])
    assert main(["magnetic", str(path), *K, "-o", str(tmp_path / "all")]) == 0
    truth = Project.load(tmp_path / "all" / "magnetic_1a.yaml")
    helix(truth.structure)
    H = np.array([(h, k, l, m) for h, k, l in itertools.product(range(-3, 4), range(4), range(-3, 4))
                  for m in (-1, 0, 1) if any((h, k, l, m)) and abs(h) + k + abs(l) < 6])
    I = truth.structure.intensity(H)[0]
    s = .05 * I + .003 * I.max()
    np.savetxt(tmp_path / "n.hkl", np.column_stack(
        [H, I + s * np.random.default_rng(0).standard_normal(len(I)), s]), fmt="%.6g")
    doc = yaml.safe_load(path.read_text())
    doc["data"]["format"] = "hklm"
    dump(doc, path)
    capsys.readouterr()
    assert main(["magnetic", str(path), *K, "--solve", "4", "--waves", "free", "line", "circle",
                 "-o", str(tmp_path / "found")]) == 0
    out = capsys.readouterr().out
    assert len(table(out)) == 1 and "the same in 1a" in out
    assert "1a_circle fits with the fewest moment parameters (4)" in out
    best = Project.load(tmp_path / "found" / "magnetic_1a_circle.yaml")
    assert best.structure.restraints == [{"waves": ["circle"]}]
    helix(truth.structure)
    assert Arrangement(best.structure).likeness(Arrangement(truth.structure)) > .97
    result = best.refinement(best.reflections()[0]).refine()
    assert result.converged and .7 < result.goof < 1.15


def test_a_weak_powder_allows_several(tmp_path, capsys):
    """Each has to fit as well as is said, and to differ from the others."""
    tth = np.arange(5, 90, .15)
    np.savetxt(tmp_path / "a.xy", np.column_stack([tth, np.full(len(tth), 1e3)]))
    dump({"phases": [{"name": "a", "cell": MONO, "symmetry": "P 1 21/n 1", "atoms": [FE, O]}],
          "patterns": [{"file": "a.xy", "format": "xy", "radiation": "neutron", "wavelength": 2.4,
                        "background": [100.0], "profile": {"U": .1, "V": -.1, "W": .1}}],
          "refine": {"free": [["a:scale", "b*"]]}}, tmp_path / "a.yaml")
    ask = ["magnetic", str(tmp_path / "a.yaml"), *K, "--irreps", "1"]
    assert main([*ask, "-o", str(tmp_path / "all")]) == 0
    p = Project.load(tmp_path / "all" / "magnetic_1a.yaml")
    truth = PowderProject(p.doc, p.folder)
    helix(truth.phases[0].structure)
    y = truth.refinement().calculate()[0]
    y = np.random.default_rng(0).poisson(100 + (y - y.min()) * 300 / np.ptp(y))
    np.savetxt(tmp_path / "a.xy", np.column_stack([tth, y]), fmt="%.6g")
    capsys.readouterr()
    assert main([*ask, "--solve", "8", "--waves", "circle", "line", "--within", "4",
                 "-o", str(tmp_path / "found")]) == 0
    out = capsys.readouterr().out
    listed = table(out)
    assert len(listed) > 1 and "not of one kind" in out
    found = []
    for name, chi2 in listed.items():
        q = Project.load(tmp_path / "found" / f"magnetic_{name}.yaml")
        r = PowderProject(q.doc, q.folder).refinement()
        yc = r.calculate()[0]
        assert ((r.y - yc) ** 2 / r.sigma ** 2).sum() == pytest.approx(chi2, rel=1e-3)
        assert chi2 <= 1.04 * min(listed.values()) + .1
        found.append(Arrangement(r.phases[0].structure, truth.phases[0].structure.group.operations))
    assert all(a.likeness(b) < ALIKE for a, b in itertools.combinations(found, 2))


def test_what_is_asked_wrongly(tmp_path, capsys):
    path = nuclear(tmp_path, MONO, "P 1 21/n 1", spots(1), [FE, O])
    for more, said in ((["--waves", "line"], "--waves needs --solve"),
                       (["--within", "3"], "--within needs --solve"),
                       (["--solve", "1", "--within", "-3"], "a percentage")):
        assert main(["magnetic", str(path), *K, *more]) == 2
        assert said in capsys.readouterr().err
