"""Distortions of a structure by one representation, against the tilts of octahedra in perovskites
and a simulated pattern."""
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.project import PowderProject, dump
from aperiodic.structure import Atom, Structure
from aperiodic.subgroups import candidates
from aperiodic.symmetry import SuperspaceGroup
from aperiodic.transform import symbol

R, M = (.5, .5, .5), (.5, .5, 0)


def perovskite():
    return Structure(Cell(3.9, 3.9, 3.9), SuperspaceGroup.from_symbol("P m -3 m"),
                     [Atom("Sr", "Sr", (.5, .5, .5)), Atom("Ti", "Ti", (0, 0, 0)),
                      Atom("O", "O", (.5, 0, 0))])


def found(k, **options):
    """{(arms, representation): {group: Candidate}}"""
    out = {}
    for c in candidates(perovskite(), [k], ["O"], **options)[0]:
        arms, _, name = c.name.rpartition("-")
        group = symbol(c.analysis.model(c.solution, .05).group.operations)[0]
        out.setdefault((arms, name.rstrip("abcdefghijklmnop")), {})[group] = c
    return out


def stretched(c, size=.05):
    """The largest change of an edge O-O of the octahedra, in Angstrom."""
    model = c.analysis.model(c.solution, size)
    o = np.vstack([[op.R3 @ a.x + op.v[:3] for op in model.group.operations]
                   for a in model.atoms if a.element == "O"])
    d = o[None] - o[:, None]
    d = np.linalg.norm((d - np.round(d)) @ model.cell.direct, axis=-1)
    return abs(d[(d > 2) & (d < 3.2)] - 3.9 / 2**.5).max()


def test_tilts_of_octahedra():
    """Out of phase (R4+) and in phase (M3+), of Howard and Stokes, Acta Cryst. B54, 782 (1998)."""
    tilts = {key: groups for key, groups in found(R).items()
             if all(stretched(c) < .003 for c in groups.values())}
    assert list(map(set, tilts.values())) == [{"I4/mcm", "Imma", "R-3c", "C2/m", "C2/c", "P-1"}]
    assert {g for g, c in next(iter(tilts.values())).items() if c.solution.maximal} \
        == {"I4/mcm", "Imma", "R-3c"}
    inside = found(M)
    names = {n for (arms, n), groups in inside.items() if arms == "k1"
             and all(stretched(c) < .003 for c in groups.values()) and "P4/mbm" in groups}
    assert len(names) == 1
    name = names.pop()
    assert set(inside["k1", name]) == {"P4/mbm"}
    assert set(inside["k1k2k3", name]) == {"Im-3", "Immm"}


def test_choices():
    assert {arms for arms, _ in found(M, arms=2)} == {"k1k2"}
    some = found(R, irreps=["7"])
    assert {n for _, n in some} == {"7"}
    with pytest.raises(ValueError, match="this star has 3 arms"):
        found(M, arms=4)


@pytest.fixture(scope="module")
def tilted(tmp_path_factory):
    """A pattern of a perovskite whose octahedra turn about c, and the project of the parent."""
    folder = tmp_path_factory.mktemp("tilt")
    x = np.arange(20, 110, .1)
    np.savetxt(folder / "d.xy", np.c_[x, 100 + 0 * x, 10 + 0 * x])
    doc = {"phases": [{"name": "STO", "cell": [3.9, 3.9, 3.9, 90, 90, 90], "symmetry": "P m -3 m",
                       "atoms": [{"label": n, "element": n, "x": at, "U": .005} for n, at in
                                 (("Sr", [.5, .5, .5]), ("Ti", [0, 0, 0]), ("O", [.5, 0, 0]))]}],
           "patterns": [{"file": "d.xy", "format": "xy", "radiation": "neutron",
                         "wavelength": 1.54, "profile": {"W": .1}, "background": [100.0],
                         "phases": {"STO": {"scale": 0.2}}}],
           "refine": {"free": ["b*", "STO:scale"]}}
    true = {**doc, "phases": [{
        "name": "STO", "cell": [3.9 * 2**.5, 3.9 * 2**.5, 7.8, 90, 90, 90],
        "symmetry": "I 4/m c m", "atoms": [
            {"label": "Sr", "element": "Sr", "x": [0, .5, .25], "U": .005},
            {"label": "Ti", "element": "Ti", "x": [0, 0, 0], "U": .005},
            {"label": "O1", "element": "O", "x": [0, 0, .25], "U": .005},
            {"label": "O2", "element": "O", "x": [.26, .76, 0], "U": .005}]}]}
    p = PowderProject(true, folder).refinement()
    y = np.random.default_rng(1).poisson(p.calculate()[0]).astype(float)
    np.savetxt(folder / "d.xy", np.c_[x, y, np.sqrt(np.maximum(y, 1))])
    dump(doc, folder / "parent.yaml")
    return folder


def test_the_pattern_tells_the_representation(tilted, capsys):
    """Groups of one representation are alike to a powder to the lowest order in the shifts, others
    are not. The Imma of another one leaves the same tilt free."""
    out = tilted / "out"
    assert main(["distort", str(tilted / "parent.yaml"), "-k", "1/2", "1/2", "1/2", "--atoms", "O",
                 "--solve", "2", "-o", str(out)]) == 0
    told = capsys.readouterr().out
    rows = [ln.split() for ln in told.split("Rwp of the parent")[1].splitlines()[1:]
            if " Rwp " in ln]
    figures = {(r[0], r[1]): float(r[3]) for r in rows}
    best = [k for k, v in figures.items() if v < 1.03 * min(figures.values())]
    assert {("7a", "I4/mcm"), ("7b", "R-3c"), ("7c", "Imma")} <= set(best)
    assert {g for n, g in best if n[0] != "7"} <= {"Imma"}
    parent = float(told.split("Rwp of the parent")[1].split()[0])
    others = [v for k, v in figures.items() if k not in best]
    assert all(float(r[r.index("shift") + 1]) < .2 for r in rows)
    assert min(others) > 1.3 * min(figures.values()) and parent > max(others)
    assert "hardly tell" in told and "I4/mcm, needs the fewest" in told
    name = "7a"
    doc = yaml.safe_load((out / f"distorted_{name}.yaml").read_text())
    p = PowderProject(doc, out)
    r = p.refinement()
    assert r.refine().Rwp == pytest.approx(figures[name, "I4/mcm"], abs=2e-4)


def test_projects_of_the_subgroups(tilted, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["distort", str(tilted / "parent.yaml"), "-k", "1/2", "1/2", "1/2", "--atoms", "O",
                 "--irreps", "7", "--all", "-o", str(out)]) == 0
    assert "contained in a higher one" in capsys.readouterr().out
    assert len(list(out.glob("distorted_7*.yaml"))) == 6
    with pytest.raises(SystemExit):
        raise SystemExit(main(["distort", str(tilted / "parent.yaml"), "-k", "1/2", "1/2", "1/2",
                               "--irreps", "7", "--all", "-o", str(out)]))
