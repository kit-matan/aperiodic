"""Groups between two others and common subgroups: against the numbers of subgroups of the point
groups, published family trees and paths, and the symmetry that spglib finds in the structures."""
import numpy as np
import pytest
import spglib

from aperiodic.__main__ import main
from aperiodic.common import fillings, paths, sublattices
from aperiodic.export import write_model
from aperiodic.likeness import Contents
from aperiodic.modes import Modes
from aperiodic.modes_commands import structure_of
from aperiodic.symmetry import SuperspaceGroup
from aperiodic.transform import axes_name
from aperiodic.tree import Tree, groups
from test_phonons import CRYSTALS, HEX, crystal

ONE = np.eye(3)
FACE = np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])


def cube(a):
    return a, a, a


def seen(structure):
    """The number of the space group that spglib finds."""
    c = Contents(structure)
    _, kinds = np.unique(c.kind, return_inverse=True)
    return spglib.get_symmetry_dataset((c.axes, c.X, kinds + 1), symprec=1e-3).number


# Groups ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("symbol, P, count, classes", [
    ("P m -3 m", ONE, 98, 33), ("P 6/m m m", ONE, 54, 32), ("P 4/m m m", ONE, 35, 27),
    ("P m m m", ONE, 16, 16), ("F m -3 m", FACE, 98, 33), ("P n -3 n:2", ONE, 98, 33)])
def test_all_subgroups_of_the_point_group(symbol, P, count, classes):
    """Down to P1 in the same primitive cell: known numbers of subgroups, and of their classes."""
    g = groups(SuperspaceGroup.from_symbol(symbol), SuperspaceGroup.from_symbol("P 1"), P,
               np.zeros(3))
    assert (len(g.groups), len(g.classes)) == (count, classes)
    assert sum(b.alike for b in (c[0] for c in g.classes)) == count
    assert len(set(g.class_of.values())) == classes


@pytest.mark.parametrize("parent, child, axes, origin, chain", [
    # published trees: Baernighausen; Mueller, Symmetry Relationships between Crystal Structures
    ("P m -3 m", "I 4/m c m", [[1, 1, 0], [-1, 1, 0], [0, 0, 2]], (.5, .5, .5),
     "Pm-3m t3 P4/mmm k2 I4/mcm"),
    ("P 42/m n m", "P n n m", ONE, (0, 0, 0), "P42/mnm t2 Pnnm"),
    ("P 62 2 2", "P 32 2 1", ONE, (0, 0, 1 / 3), "P6222 t2 P3221"),
    ("F d -3 m:1", "F -4 3 m", ONE, (0, 0, 0), "Fd-3m t2 F-43m"),
    ("F m -3 m", "R -3 m:H", [[-.5, 0, 1], [.5, -.5, 1], [0, .5, 1]], (0, 0, 0),
     "Fm-3m t4 R-3m"),
    ("P 6/m m m", "C m c m", [[1, 1, 0], [0, 2, 0], [0, 0, 2]], (0, 0, 0), None),
    ("P 63/m m c", "P 63/m m c", [[2, 0, 0], [0, 2, 0], [0, 0, 1]], (0, 0, 0),
     "P63/mmc i4 P63/mmc")])
def test_published_chains(parent, child, axes, origin, chain):
    g = groups(SuperspaceGroup.from_symbol(parent), SuperspaceGroup.from_symbol(child),
               np.array(axes, float), np.array(origin, float))
    way = g.way()
    size = 1
    for a, b in zip(way, way[1:]):
        size *= a.step(b)[1]
    assert size == g.index
    if chain:
        assert way[0].symbol + "".join(" {0}{1} ".format(*a.step(b)) + b.symbol
                                       for a, b in zip(way, way[1:])) == chain


def test_groups_hold_each_other():
    """Every group is one of its own settings, and in it a subgroup of each group above."""
    g = groups(SuperspaceGroup.from_symbol("P m -3 m"), SuperspaceGroup.from_symbol("P n m a"),
               np.array([[1, 0, 1], [1, 0, -1], [0, 2, 0]], float), (0, 0, .5))
    assert sorted(b.symbol for b in g.groups) == [
        "Cmcm", "Cmmm", "Imma", "P4/mbm", "P4/mbm", "P4/mmm", "Pbam", "Pm-3m", "Pnma"]
    for b in g.groups:
        own = SuperspaceGroup.from_symbol(b.name)
        assert {op.R3.tobytes() for op in own.operations} == \
            {op.R3.tobytes() for op in b.group.operations}
        again = groups(SuperspaceGroup.from_symbol("P m -3 m"), own, b.P, b.origin)
        assert again.index == b.index
        for h in b.below:
            down = groups(own, SuperspaceGroup.from_symbol(h.name), np.linalg.solve(b.P, h.P),
                          np.linalg.solve(b.P, h.origin - b.origin))
            assert down.index == b.step(h)[1] and len(down.groups) == 2


def test_no_subgroup():
    with pytest.raises(ValueError, match="no subgroup"):
        groups(SuperspaceGroup.from_symbol("P m m m"), SuperspaceGroup.from_symbol("P 4 m m"), ONE)


# With structures ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tilted():
    return Tree(Modes(crystal(cube(3.9), "P m -3 m", "La .5 .5 .5", "Mn 0 0 0", "O .5 0 0"),
                      crystal((5.5, 7.8, 5.5), "P n m a", "La .05 .25 .99", "Mn 0 0 .5",
                              "O1 .49 .25 .07", "O2 .29 .04 .72")))


def test_modes_leave_their_groups(tilted):
    """Howard and Stokes for tilted octahedra: a tilt in phase, M3+, leaves P4/mbm, the one out of
    phase about two axes, R4+, leaves Imma."""
    names = {b.symbol + name: b for b, some in tilted.irreps.items() for name in some}
    assert {"P4/mbmM3+", "ImmaR4+", "CmcmX5+"} <= set(names)
    assert abs(sum(tilted.share(names[k]) for k in ("ImmaR4+", "CmcmX5+")) - .74) < .02


def test_what_a_group_allows(tilted):
    whole = {b: tilted.share(b) for b in tilted.groups}
    assert whole[tilted.top] == pytest.approx(0) and whole[tilted.bottom] == pytest.approx(1)
    for b in tilted.groups:
        assert all(whole[h] >= whole[b] - 1e-9 for h in b.below)
        structure = tilted.structure(b)
        # P4/mmm and Cmmm allow no shift of these atoms at all
        want = 221 if b.symbol in ("P4/mmm", "Cmmm") else b.number
        assert seen(structure) == want
        if b is tilted.bottom:
            for a, c in zip(structure.atoms, tilted.modes.child.atoms):
                assert np.allclose(np.round(a.x - c.x), a.x - c.x, atol=1e-6)


@pytest.mark.parametrize("name, child, letters", [
    ("SrTiO3", crystal((5.5, 5.5, 7.8), "I 4/m c m", "Sr 0 .5 .25", "Ti 0 0 0", "O1 0 0 .25",
                       "O2 .27 .77 0"),
     {"Pm-3m": "1a 1b 3c", "P4/mmm": "1a 1c 1d 2e", "I4/mcm": "4a 4b 4c 8h"}),
    ("TiO2", crystal((4.6, 4.5, 2.96), "P n n m", "Ti 0 0 0", "O .31 .30 0"),
     {"P42/mnm": "2a 4f", "Pnnm": "2a 4g"}),
    ("Si", crystal(cube(5.6), "F -4 3 m", "Si1 0 0 0", "Si2 .25 .25 .25"),
     {"Fd-3m": "8a", "F-43m": "4a 4c"})])
def test_places_split(name, child, letters):
    t = Tree(Modes(CRYSTALS[name], child))
    chain = t.shortest()
    got = {b.symbol: [f"{s.multiplicity}{s.letter}" for s in t.sites_of(b)] for b in chain}
    if name == "SrTiO3":                    # a and b, c and d may be changed for each other
        assert sorted(x[0] for x in got["P4/mmm"]) == list("1112")
        got.pop("P4/mmm")
        letters = {k: v for k, v in letters.items() if k != "P4/mmm"}
    if name == "Si":                        # any of four origins
        got["F-43m"] = ["4a", "4c"] if all(x[0] == "4" for x in got["F-43m"]) else got["F-43m"]
    assert {k: " ".join(sorted(v)) for k, v in got.items()} == letters
    for b in chain:                         # as many atoms in the same volume
        n = sum(s.multiplicity for s in t.sites_of(b)) / b.cell.volume
        assert n == pytest.approx(len(Contents(CRYSTALS[name]).X) / Contents(CRYSTALS[name]).volume,
                                  rel=1e-4)


def test_chain_through(tilted):
    way = tilted.shortest([lambda b: b.symbol == "Cmcm"])
    assert [b.symbol for b in way] == ["Pm-3m", "P4/mmm", "Cmmm", "Cmcm", "Pnma"]
    assert tilted.shortest([lambda b: b.symbol == "Cmcm", lambda b: b.symbol == "Imma"]) is None


# Common subgroups --------------------------------------------------------------------------------
ZINCBLENDE = crystal(cube(5.45), "F -4 3 m", "Zn 0 0 0", "S .25 .25 .25")
ROCKSALT = crystal(cube(5.06), "F m -3 m", "Zn 0 0 0", "S .5 .5 .5")


def test_sublattices():
    """As many as the sum of d1 d2^2 over the ways to factorise the index."""
    assert [len(list(sublattices(n))) for n in range(1, 9)] == [1, 7, 13, 35, 31, 91, 57, 155]


@pytest.mark.parametrize("first, second, options, symbol, indices, rms", [
    # Burgers: body-centred cubic to hexagonal close-packed; the layers slide by a0 sqrt(2)/12 each
    (crystal(cube(3.31), "I m -3 m", "Ti 0 0 0"),
     crystal((2.95, 2.95, 4.68, *HEX), "P 63/m m c", "Ti 1/3 2/3 .25"), {"most": 4}, "Cmcm",
     (12, 3), 3.31 * 2**.5 / 12),
    # Bain: to cubic close-packed
    (crystal(cube(2.87), "I m -3 m", "Fe 0 0 0"), crystal(cube(3.65), "F m -3 m", "Fe 0 0 0"),
     {"most": 3, "stretch": .3}, "I4/mmm", (3, 3), 0),
    # Buerger: from CsCl to NaCl by a stretch along [111]
    (crystal(cube(4.12), "P m -3 m", "Cs 0 0 0", "Cl .5 .5 .5"),
     crystal(cube(7.0), "F m -3 m", "Cs 0 0 0", "Cl .5 .5 .5"),
     {"most": 2, "stretch": .45, "shift": 3}, "R-3m", (4, 4), 0),
    # zincblende to rock salt along [111]
    (ZINCBLENDE, ROCKSALT, {"most": 4}, "R3m", (4, 8), 5.45 * 3**.5 / 8),
    # wurtzite to rock salt in the cell with eight atoms
    (crystal((3.19, 3.19, 5.19, *HEX), "P 63 m c", "Ga 1/3 2/3 0", "N 1/3 2/3 .376"),
     crystal(cube(4.24), "F m -3 m", "Ga 0 0 0", "N .5 .5 .5"), {}, "Pna21", (6, 48), None)])
def test_known_paths(first, second, options, symbol, indices, rms):
    p = paths(first, second, **options)[0]
    assert (p.symbol, p.indices) == (symbol, indices)
    assert tuple(g.index for g in p.graphs) == indices
    assert p.graphs[1].bottom.number == p.group.number
    if rms is not None:
        assert p.rms == pytest.approx(rms, abs=2e-3)
    assert (seen(p.at(0)), seen(p.at(1))) == (seen(first), seen(second))
    assert seen(p.at(.4)) == p.group.number
    for t, structure, (P, origin) in zip((0, 1), (first, second), p.settings()):
        # the axes given are right: the group described in them belongs to the structure
        end = p.at(t)
        m = Modes(structure, end, P, origin)
        assert np.allclose(m.places, [a.x for a in end.atoms], atol=2e-3)


def test_fillings():
    a, b = Contents(ZINCBLENDE), Contents(crystal(cube(5), "P m -3 m", "Zn 0 0 0", "S .5 .5 .5"))
    assert fillings(a, b, 6) == [(1, 1), (2, 2), (3, 3)]
    with pytest.raises(ValueError, match="composition"):
        fillings(a, Contents(CRYSTALS["GaAs"]))
    with pytest.raises(ValueError, match="holds 2 atoms"):
        fillings(a, b, 1)


# The command -------------------------------------------------------------------------------------
@pytest.fixture
def files(tmp_path, tilted):
    write_model(tilted.modes.parent, tmp_path / "high.cif", "cubic")
    write_model(tilted.modes.child, tmp_path / "low.cif", "tilted")
    write_model(ZINCBLENDE, tmp_path / "zb.cif", "zincblende")
    write_model(ROCKSALT, tmp_path / "rs.cif", "rock salt")
    return tmp_path


def test_command(files, capsys):
    out = [str(files / n) for n in ("tree.svg", "graph.svg", "imma.cif")]
    assert main(["tree", str(files / "high.cif"), str(files / "low.cif"), "-o", out[0], "--graph",
                 out[1], "--model", "Imma", out[2], "--through", "Cmcm"]) in (0, None)
    text = capsys.readouterr().out
    assert "9 groups from Pm-3m to Pnma, index 24" in text
    assert "Pm-3m -t3-> P4/mmm -t2-> Cmmm -k2-> Cmcm -k2-> Pnma" in text
    assert "[M3+]" in text
    assert all("<svg" in open(f).read() for f in out[:2])
    assert seen(structure_of(out[2])) == 74
    for wrong in (["--through", "Fm-3m"], ["--through", "20"], ["--through", "Imma", "--through",
                                                              "Cmcm"], ["--images", "2"],
                  ["--origin", "0,0,0"]):
        assert main(["tree", str(files / "high.cif"), str(files / "low.cif"), *wrong]) == 2


def test_command_common(files, capsys):
    pair = [str(files / "zb.cif"), str(files / "rs.cif"), "--common"]
    assert main(["tree", *pair, "--write", str(files / "way"), "--images", "1", "--graph",
                 str(files / "g.png")]) in (0, None)
    text = capsys.readouterr().out
    assert "path 1 through R3m (No. 160)" in text
    assert "from the second: Fm-3m -t2-> F-43m -t4-> R3m" in text
    found = [seen(structure_of(str(files / "way" / f"path_0{n}.cif"))) for n in range(3)]
    assert found == [216, 160, 225]
    assert main(["tree", *pair, "--axes", "a,b,c"]) == 2
    assert main(["tree", *pair, "--choose", "99"]) == 2
    assert main(["tree", *pair, "--shift", ".1"]) == 2


def test_command_with_symbols(capsys, tmp_path):
    assert main(["tree", "P m -3 m", "I 4/m c m", "--axes", "a-b,a+b,2c", "--origin",
                 "1/2,1/2,1/2", "--graph", str(tmp_path / "g.pdf")]) in (0, None)
    assert "Pm-3m -t3-> P4/mmm -k2-> I4/mcm" in capsys.readouterr().out
    assert main(["tree", "P m -3 m", "I 4/m c m", "--axes", "a-b,a+b,c"]) == 2


def test_plain_axes(tilted):
    assert {b.symbol: axes_name(b.P) for b in tilted.groups if b.symbol != "Pnma"} == {
        "Pm-3m": "a,b,c", "P4/mmm": "a,b,c", "P4/mbm": "a-b,a+b,c", "Cmmm": "a-b,a+b,c",
        "Pbam": "a-b,a+b,c", "Imma": "a+b,2c,a-b", "Cmcm": "a-b,a+b,2c"}
