"""Symmetry modes of a distorted structure: amplitudes worked out by hand, what defines a mode
(orthogonality, one star of k), and refinements with them in place of coordinates."""
import numpy as np
import pytest
import yaml

from aperiodic import irtables
from aperiodic.__main__ import main
from aperiodic.modes import Modes, find_setting
from aperiodic.project import structure_from
from aperiodic.transform import parse_axes

A = 3.9
R2 = 2**.5


def atom(label, *x):
    return {"label": label, "element": label.rstrip("0123456789"), "x": list(x), "U": .006}


def perovskite(where="corner"):
    """The cubic one, with titanium in the corner or in the centre."""
    sites = [atom("Sr", .5, .5, .5), atom("Ti", 0, 0, 0), atom("O", .5, 0, 0)]
    if where == "centre":
        sites = [atom("Sr", 0, 0, 0), atom("Ti", .5, .5, .5), atom("O", 0, .5, .5)]
    return {"cell": [A] * 3 + [90] * 3, "symmetry": "P m -3 m", "atoms": sites}


def tilted(d):
    """Octahedra turned about c, in turn one way and the other: O2 by d in x and in y."""
    return {"cell": [A * R2, A * R2, 2 * A, 90, 90, 90], "symmetry": "I 4/m c m",
            "atoms": [atom("Sr", 0, .5, .25), atom("Ti", 0, 0, 0), atom("O1", 0, 0, .25),
                      atom("O2", .25 - d, .75 - d, 0)]}


PBNM = {"cell": [A * R2, A * R2, 2 * A, 90, 90, 90], "symmetry": "P b n m",
        "atoms": [atom("Sr", .492, .454, .75), atom("Ti", 0, .5, 0),
                  atom("O1", .072, .487, .25), atom("O2", .226, .193, .961)]}
# three cells of a hexagonal layer, k = (1/3 1/3 0), which is not the opposite of itself
LAYER = {"cell": [3.5, 3.5, 6, 90, 90, 120], "symmetry": "P 6/m m m",
         "atoms": [atom("Ti", 0, 0, 0), atom("O", 1 / 3, 2 / 3, .2)]}


def structures(*blocks):
    return [structure_from(b) for b in blocks]


def everywhere(modes, shift):
    """(places, displacements in Angstrom) of all atoms in the child's cell, given the shifts of
    the coordinates of the independent ones."""
    child, where, moves, which = modes.child, [], [], []
    for i, x in enumerate(modes.places):
        mine = []
        for op in child.group.operations:
            y = op.R3 @ x + op.v[:3]
            if all(abs((y - z) - np.round(y - z)).max() > 1e-4 for z in mine):
                mine.append(y)
                where.append(y)
                moves.append(op.R3 @ shift[i] @ child.cell.direct)
                which.append(modes.from_[i])
    return np.array(where), np.array(moves), np.array(which)


def test_a_tilt_by_hand():
    """Four of the oxygens in the primitive cell move, each by sqrt(2) d of the axis."""
    m = Modes(*structures(perovskite(), tilted(.02)))
    assert len(m.list) == 1 and m.rest() < 1e-9
    assert abs(m.list[0].amplitude) == pytest.approx(2 * R2 * .02 * A * R2)
    assert m.list[0].k.tolist() == [.5, .5, .5]
    assert np.linalg.det(m.P) == pytest.approx(4)


def test_a_polar_distortion_by_hand():
    """The origin of the child is free along c: it is put where the atoms, together, stay."""
    child = {"cell": [A, A, A, 90, 90, 90], "symmetry": "P 4 m m",
             "atoms": [atom("Sr", .5, .5, .55), atom("Ti", 0, 0, .06), atom("O1", 0, 0, .52),
                       atom("O2", .5, 0, .03)]}
    m = Modes(*structures(perovskite(), child))
    moves = np.array([.05, .06, .02, .03, .03])
    # in ABO3 with one atom of each multiplicity: Sr, Ti, O1 and twice O2
    moves -= moves.mean()
    by_atom = {}
    for mode in m.list:
        by_atom[mode.atom] = by_atom.get(mode.atom, 0) + mode.amplitude**2
        assert not mode.k.any()
    assert len(m.list) == 4 and m.rest() < 1e-9
    assert by_atom["Sr"]**.5 == pytest.approx(abs(moves[0]) * A)
    assert by_atom["Ti"]**.5 == pytest.approx(abs(moves[1]) * A)
    assert by_atom["O"] == pytest.approx((moves[2:]**2).sum() * A**2)


def test_atoms_apart_in_the_child():
    """Two atoms of the child from one of the parent: alternate shifts of a chain."""
    parent = {"cell": [3, 4, 5, 90, 90, 90], "symmetry": "P m m m", "atoms": [atom("Ti", 0, 0, 0)]}
    child = {"cell": [6, 4, 5, 90, 90, 90], "symmetry": "P m m m",
             "atoms": [atom("Ti", .26, 0, 0)]}
    m = Modes(*structures(parent, child))
    assert [(x.k.tolist(), x.name.endswith("_Ti")) for x in m.list] == [([.5, 0, 0], True)]
    assert abs(m.list[0].amplitude) == pytest.approx(R2 * .01 * 6)


def layer():
    a = 3.5 * 3**.5
    return {"cell": [a, a, 6, 90, 90, 120], "symmetry": "P 3",
            "atoms": [atom("Ti1", 0, 0, .01), atom("Ti2", 1 / 3, 2 / 3, -.01),
                      atom("Ti3", 2 / 3, 1 / 3, .005), atom("O1", .34, .34, .21),
                      atom("O2", .33, .01, .2), atom("O3", .335, .33, .8),
                      atom("O4", .32, -.01, .79)]}


@pytest.mark.parametrize("parent, child, count", [
    (perovskite(), PBNM, 7), (perovskite("centre"), PBNM, 7), (LAYER, layer(), 15)],
    ids=["corner", "centre", "K"])
def test_what_modes_are(parent, child, count):
    """The displacements of the modes are orthonormal, those of each belong to one star of k, and
    all together are the displacements of the structure."""
    m = Modes(*structures(parent, child))
    assert len(m.list) == count and m.rest() < 1e-9
    turns = [op.R3 for op in m.parent.group.operations]
    halves = (np.array(list(np.ndindex(2, 2, 2))) / 2).tolist()
    of_the_child = [k for k in [*halves, [1 / 3, 1 / 3, 0]]
                    if abs(k @ m.P - np.round(k @ m.P)).max() < 1e-6]
    fields = []
    for mode in m.list:
        x, u, which = everywhere(m, mode.shifts)
        fields.append(u.ravel())
        at = x @ m.P.T + m.origin
        waves = {}
        for k in of_the_child:
            for s in range(len(x)):          # the atoms that translations of the parent join
                d = at - at[s]
                same = (which == which[s]) & (abs(d - np.round(d)).max(1) < 1e-3)
                assert same.sum() == round(np.linalg.det(m.P))
                wave = (u[same] * np.exp(2j * np.pi * (d[same] @ k))[:, None]).sum(0)
                waves[tuple(k)] = max(waves.get(tuple(k), 0), abs(wave).max())
        own = [k for k in waves if any(abs(mode.k @ R - k - np.round(mode.k @ R - k)).max() < 1e-6
                                       for R in turns)]
        assert own and all((size > .05) == (k in own) for k, size in waves.items()), waves
    fields = np.array(fields)
    assert fields @ fields.T == pytest.approx(np.eye(count), abs=1e-6)
    now = everywhere(m, np.array([a.x for a in m.child.atoms]) - m.places)[1]
    assert sum(x.amplitude**2 for x in m.list) == pytest.approx((now**2).sum(), rel=1e-6)


def test_the_setting():
    parent, child = structures(perovskite(), PBNM)
    P, p = find_setting(parent, child)
    given = Modes(parent, child, parse_axes("a+b,b-a,2c"), np.array([.5, .5, 0]))
    found = Modes(parent, child, P, p)
    assert sorted(abs(x.amplitude) for x in found.list) == pytest.approx(
        sorted(abs(x.amplitude) for x in given.list), abs=1e-6)
    with pytest.raises(ValueError, match="cannot come from the parent"):
        Modes(parent, child, parse_axes("a+b,b-a,2c"), np.array([.1, 0, 0]))
    with pytest.raises(ValueError, match="more than 64 times"):
        Modes(parent, child, np.diag([5, 5, 5]))
    other = structures({**PBNM, "cell": [4.4, 5.5, 8.1, 90, 90, 90]})[0]
    with pytest.raises(ValueError, match="the axes are too different"):
        Modes(parent, other)
    fewer = structures({**PBNM, "atoms": PBNM["atoms"][:3]})[0]
    with pytest.raises(ValueError, match="with all atoms in both"):
        Modes(parent, fewer)


def test_names(monkeypatch):
    if irtables.isotropy() or irtables.bilbao():
        m = Modes(*structures(perovskite(), tilted(.02)))
        assert m.unnamed is None and m.list[0].name in ("R4+_O", "R4_O", "R4-_O", "R5-_O")
    monkeypatch.setattr(irtables, "isotropy", lambda: None)
    monkeypatch.setattr(irtables, "bilbao", lambda: None)
    m = Modes(*structures(perovskite(), tilted(.02)))
    assert m.list[0].name.startswith("k1/2_1/2_1/2_") and "ISOTROPY" in m.unnamed


# The command ------------------------------------------------------------------------------------
@pytest.fixture
def files(tmp_path, monkeypatch):
    """The parent, and a project with a pair distribution function of the child; names without
    tables, as they are for most."""
    monkeypatch.setattr(irtables, "isotropy", lambda: None)
    monkeypatch.setattr(irtables, "bilbao", lambda: None)
    (tmp_path / "parent.yaml").write_text(yaml.safe_dump(perovskite()))
    (tmp_path / "true.yaml").write_text(yaml.safe_dump(PBNM))
    assert main(["simulate", str(tmp_path / "true.yaml"), "--pairs", "--radiation", "neutron",
                 "--range", "1.5", "12", "--step", ".04", "-o", str(tmp_path / "s")]) == 0
    start = [{**a, "x": [round(v + .004 * (v % .25 != 0), 4) for v in a["x"]]}
             for a in PBNM["atoms"]]
    doc = {"phases": [{"name": "P", **PBNM, "atoms": start}],
           "patterns": [{"pairs": True, "file": "s.xy", "radiation": "neutron"}],
           "refine": {"free": ["P:scale", "P:[abc]", "P:*.[xyz]", "P:*.Uiso"]}}
    (tmp_path / "fit.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return tmp_path


def coordinates(path):
    return np.array([a["x"] for a in yaml.safe_load(path.read_text())["phases"][0]["atoms"]])


def test_amplitudes_in_place_of_coordinates(files, capsys):
    """As many parameters, the same minimum."""
    fit, parent = str(files / "fit.yaml"), str(files / "parent.yaml")
    assert main(["modes", fit, parent, "-o", str(files / "m.yaml")]) == 0
    out = capsys.readouterr().out
    assert "7 modes, as many as free coordinates" in out and "7 amplitudes in place" in out
    assert main(["refine", str(files / "m.yaml"), "-o", str(files / "a")]) == 0
    assert main(["refine", fit, "-o", str(files / "b")]) == 0
    want = np.array([a["x"] for a in PBNM["atoms"]])
    assert coordinates(files / "a.yaml") == pytest.approx(want, abs=2e-5)
    assert coordinates(files / "b.yaml") == pytest.approx(want, abs=2e-5)
    # the amplitudes that came out are those of the true structure
    refined = yaml.safe_load((files / "a.yaml").read_text())["refine"]["parameters"]
    true = Modes(*structures(perovskite(), PBNM), *find_setting(*structures(perovskite(), PBNM)))
    assert sorted(abs(v) for v in refined.values()) == pytest.approx(
        sorted(abs(x.amplitude) for x in true.list), abs=2e-4)


def test_only_some_of_them(files, capsys):
    fit, parent, out = (str(files / n) for n in ("fit.yaml", "parent.yaml", "m.yaml"))
    assert main(["modes", fit, parent]) == 0
    said = capsys.readouterr().out
    assert "no names of the representations" in said
    irrep = next(ln.split()[0] for ln in said.splitlines() if "_O " in ln).rpartition("_O")[0]
    assert main(["modes", fit, parent, "-o", out, "--irreps", irrep]) == 0
    doc = yaml.safe_load((files / "m.yaml").read_text())
    kept = [n for n in doc["refine"]["parameters"]]
    assert kept and all(n.startswith(f"P:{irrep}_") for n in kept)
    assert len(doc["refine"]["equations"]) == 7


@pytest.mark.parametrize("more, message", [
    (["--irreps", "X9"], "only|is for the project"),
    (["-o", "m.yaml", "--irreps", "X9"], "no mode"),
    (["--origin", "1,2"], "three numbers"), (["--phase", "Q"], "name the phase"),
    (["--axes", "a,b,c"], "cannot come from the parent")])
def test_refusals(files, capsys, more, message):
    import re
    more = [str(files / v) if v.endswith(".yaml") else v for v in more]
    assert main(["modes", str(files / "fit.yaml"), str(files / "parent.yaml"), *more]) == 2
    assert re.search(message, capsys.readouterr().err)
    assert not (files / "m.yaml").exists()


def test_a_structure_file_has_no_data(files, capsys):
    from aperiodic.export import write_model
    write_model(structures(PBNM)[0], str(files / "c.cif"), "child")
    assert main(["modes", str(files / "c.cif"), str(files / "parent.yaml")]) == 0
    assert main(["modes", str(files / "c.cif"), str(files / "parent.yaml"), "-o",
                 str(files / "m.yaml")]) == 2
    assert "import-cif" in capsys.readouterr().err
