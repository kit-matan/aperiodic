"""Representation analysis against spgrep (irreducible representations), spglib (the group a
finished structure has) and published cases."""
import itertools

import gemmi
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.project import Project, dump
from aperiodic.representation import Analysis, magnetic_group_number
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

HEXAGONAL = (7.1, 7.1, 9.7, 90, 90, 120)


def crystal(symbol, x, cell=None):
    n = gemmi.SpaceGroup(symbol).number
    cell = cell or next(c for top, c in (
        (2, (7.1, 8.3, 9.7, 83, 97, 105)), (15, (7.1, 8.3, 9.7, 90, 98, 90)),
        (74, (7.1, 8.3, 9.7)), (142, (7.1, 7.1, 9.7)), (194, HEXAGONAL), (230, (7.1, 7.1, 7.1)))
        if n <= top)
    return Structure(Cell(*cell), SuperspaceGroup.from_symbol(symbol),
                     [Atom("Fe1", "Fe", x), Atom("O1", "O", (.17, .29, .41))])


def analysis(symbol, x, k, cell=None):
    return Analysis(crystal(symbol, x, cell), k, ["Fe1"])


CASES = [("P 1", (.1, .2, .3), (.13, .24, .37)), ("P -1", (0, 0, 0), (.5, .5, 0)),
         ("P 1 21/c 1", (.1, .2, .3), (0, 0, 0)), ("P 1 21/c 1", (.1, .2, .3), (.5, .5, 0)),
         ("P 1 21/c 1", (0, 0, 0), (0, .27, 0)), ("C 1 2/c 1", (.1, .2, .3), (0, 1, 0)),
         ("P n m a", (0, 0, 0), (.5, 0, 0)), ("P n m a", (.1, .25, .3), (0, 0, .23)),
         ("P n m a", (0, 0, 0), (.5, .5, .5)), ("P m c 21", (.1, .2, .3), (0, .27, 0)),
         ("F d d 2", (0, 0, .1), (0, 0, 1)), ("I b c a", (0, 0, 0), (0, 0, .23)),
         ("P 41 21 2", (.1, .1, 0), (0, 0, .5)), ("I 4/m m m", (0, 0, .36), (0, 0, 1)),
         ("I -4 2 d", (0, 0, 0), (.21, .21, 0)), ("P 4/n c c:2", (.25, .75, 0), (.5, .5, 0)),
         ("P 3", (.1, .2, .3), (0, 0, 0)), ("P -3 c 1", (0, 0, 0), (1 / 3, 1 / 3, 0)),
         ("P 3 1 2", (0, 0, 0), (0, 0, .23)), ("R -3 c:H", (0, 0, .15), (0, 0, 1.5)),
         ("R -3 m:H", (.5, 0, .5), (0, 0, 0)), ("P 62 2 2", (.5, 0, 0), (1 / 3, 1 / 3, .5)),
         ("P 63/m m c", (1 / 3, 2 / 3, .25), (1 / 3, 1 / 3, 0)),
         ("P 6/m m m", (0, 0, 0), (1 / 3, 1 / 3, .21)), ("P 63 m c", (0, 0, 0), (.5, 0, 0)),
         ("P 21 3", (.1, .1, .1), (0, 0, 0)), ("F m -3 m", (0, 0, 0), (.5, .5, .5)),
         ("F d -3 m:2", (.5, .5, .5), (0, 0, 0)), ("I a -3", (.25, .25, .25), (0, 0, 1)),
         ("P a -3", (0, 0, 0), (.5, .5, .5)), ("F d -3 c:2", (0, 0, 0), (0, 0, .23))]
analysed = pytest.mark.parametrize("symbol, x, k", CASES)


@analysed
def test_the_representations_are_those_of_spgrep(symbol, x, k):
    spgrep = pytest.importorskip("spgrep")
    a = analysis(symbol, x, k)
    first = {}
    for op in a.structure.group.operations:
        first.setdefault(tuple(op.R3.ravel()), op)
    ops, B = list(first.values()), np.eye(3)
    if len(a.centring) > 1:                                  # a primitive basis, in rows
        places = [c + n for c in a.centring for n in itertools.product((-1, 0, 1), repeat=3)]
        places = sorted((c for c in places if abs(c).max() > .1), key=lambda c: c @ c)
        B = next(np.array(b) for b in itertools.combinations(places, 3)
                 if abs(abs(np.linalg.det(b)) - 1 / len(a.centring)) < 1e-6)
    P = np.linalg.inv(B.T)
    theirs, little = spgrep.get_spacegroup_irreps_from_primitive_symmetry(
        np.array([np.round(P @ op.R3 @ B.T).astype(int) for op in ops]),
        np.array([P @ op.v[:3] for op in ops]), B @ np.array(k))
    order = [next(i for i, op in enumerate(a.keep) if op is ops[m]) for m in little]
    assert len(order) == len(a.keep) and len(theirs) == len(a.irreps)
    theirs = [np.trace(d, axis1=1, axis2=2) for d in theirs]
    for irrep in a.irreps:
        assert min(abs(irrep.characters[order] - chi).max() for chi in theirs) < 1e-4


@analysed
def test_the_representations_multiply_and_divide_the_moments(symbol, x, k):
    a = analysis(symbol, x, k)
    assert sum(i.count["Fe1"] * i.dimension for i in a.irreps) == 3 * len(a.sites["Fe1"])
    for irrep in a.irreps:
        D, d = irrep.matrices, irrep.dimension
        for i, one in enumerate(a.keep):
            for j, two in enumerate(a.keep):
                both = a.matrix(D, one.R3 @ two.R3, one.R3 @ two.v[:3] + one.v[:3])
                assert np.allclose(D[i] @ D[j], both, atol=1e-6)
        if irrep.count["Fe1"]:           # the basis vectors transform as the representation
            V = a.basis("Fe1", irrep).reshape(irrep.count["Fe1"], d, -1)
            for i, op in enumerate(a.keep):
                moved = np.einsum("ab,npb->npa", a.action("Fe1", op), V)
                assert np.allclose(moved, np.einsum("mp,nma->npa", D[i], V), atol=1e-6)


def group_of(structure):
    """The magnetic group number (UNI) that spglib finds in the positions and moments."""
    import spglib
    direct, places, moments = structure.cell.direct, [], []
    for atom in structure.atoms:
        for op in structure.group.operations:
            p = structure.transform(atom, atom.get(), op)
            d = np.array(places).reshape(-1, 3) - p[1:4]
            if not (np.linalg.norm((d - np.round(d)) @ direct, axis=1) < .01).any():
                places.append(p[1:4])
                moments.append((p[-3:] / structure.cell.lengths) @ direct if atom.magnetic
                               else np.zeros(3))
    kinds = [bool(np.any(m)) for m in moments]
    found = spglib.get_magnetic_symmetry((direct, places, kinds, moments), symprec=1e-3,
                                         mag_symprec=1e-3)
    return number(found["rotations"], found["translations"], found["time_reversals"], direct)


def number(rotations, translations, reversals, direct):
    import spglib
    return spglib.get_magnetic_spacegroup_type_from_symmetry(
        rotations, translations, reversals, lattice=direct).uni_number


@analysed
def test_a_model_has_the_group_and_the_freedom_it_should(symbol, x, k):
    a = analysis(symbol, x, k)
    assert a.solutions
    for s in a.solutions:
        m = a.model(s, 2.0)
        free = 0
        for i, atom in enumerate(m.atoms):
            which = [j for j, n in enumerate(atom.names) if n[0] == "m"]
            if atom.magnetic:
                free += np.linalg.matrix_rank(m.site_projector(i)[np.ix_(which, which)], tol=1e-6)
        assert free == s.moments["Fe1"][0] >= s.moments["Fe1"][1] > 0
        if a.real:
            pytest.importorskip("spglib")
            ops = m.group.operations
            assert group_of(m) == number([op.R3 for op in ops], [op.v[:3] for op in ops],
                                         [op.time < 0 for op in ops], m.cell.direct)


@pytest.mark.parametrize("symbol, x, k", [c for c in CASES if any(np.mod(2 * np.array(c[2]), 1))])
def test_the_wave_in_superspace_is_the_pattern(symbol, x, k):
    """M(x + T) = Re[S exp(2 pi i k.T)] at every atom, moved by every operation of the group."""
    a = analysis(symbol, x, k)
    s = a.solutions[-1]
    m, S = a.model(s), a.patterns(s)["Fe1"]
    seen = set()
    for atom in m.atoms:
        for op in m.group.operations if atom.magnetic else ():
            p = m.transform(atom, atom.get(), op)
            j, T = a._find(a.sites["Fe1"], p[1:4])
            seen.add(j)
            angle = 2 * np.pi * m.q @ p[1:4]
            moment = np.sin(angle) * p[-6:-3] + np.cos(angle) * p[-3:]
            assert np.allclose(moment, (S[j] * np.exp(2j * np.pi * a.k @ T)).real, atol=1e-6)
    assert seen == set(range(len(S)))


def highest(a):
    return [magnetic_group_number(a.model(s)) for s in a.solutions if s.maximal]


def test_published_cases():
    pytest.importorskip("spglib")
    # kagome lattice in R-3m, Wills, Phys. Rev. B 63, 064430 (2001): 1 G1 + 2 G3 + 3 G5
    a = analysis("R -3 m:H", (.5, 0, .5), (0, 0, 0))
    assert sorted((i.dimension, i.count["Fe1"]) for i in a.irreps if i.count["Fe1"]) == [
        (1, 1), (1, 2), (2, 3)]
    assert highest(a)[:2] == ["166.97", "166.101"]           # q = 0, and umbrella
    # MnO, NiO: moments along [111] or in the plane
    a = Analysis(crystal("F m -3 m", (0, 0, 0)), (.5, .5, .5), ["Fe1"])
    assert sorted(highest(a)) == ["12.63", "15.90", "167.108"]
    # pyrochlore: 1 G3 + 1 G5 + 1 G7 + 2 G9, all-in-all-out in Fd-3m'
    a = analysis("F d -3 m:2", (.5, .5, .5), (0, 0, 0))
    assert sorted((i.dimension, i.count["Fe1"]) for i in a.irreps if i.count["Fe1"]) == [
        (1, 1), (2, 1), (3, 1), (3, 2)]
    assert "227.131" in highest(a)
    # an inversion centre in P2_1/n excludes two of the four representations
    a = analysis("P 1 21/n 1", (.5, 0, 0), (0, 0, 0))
    assert highest(a) == ["14.75", "14.79"]


def test_mnwo4_has_the_two_superspace_groups_of_its_phases():
    """P2/c.1'(a,1/2,g)0ss and (a,1/2,g)00s; Urcelay-Olabarria et al., Phys. Rev. B 87, 014419"""
    a = analysis("P 1 2/c 1", (.5, .685, .25), (-.214, .5, .457))
    found = [s.group for s in a.solutions if s.maximal]
    assert len(found) == 2 and all(s.moments["Fe1"][0] == 3 for s in a.solutions if s.maximal)
    grey = "x1,x2,x3,x4+1/2,-1"
    for group, shift in zip(found, ("", "+1/2")):
        expected = SuperspaceGroup([f"x1,-x2,x3+1/2,-x2+x4{shift}", "-x1,-x2,-x3,-x4", grey], a.k)
        assert {op.key() for op in group.operations} == {op.key() for op in expected.operations}


def test_two_atoms_and_wrong_input():
    st = crystal("P n m a", (0, 0, 0))
    a = Analysis(st, (0, 0, 0), ["Fe1", "O1"])
    assert all(set(s.moments) == {"Fe1", "O1"} for s in a.solutions)
    assert [i.count["O1"] for i in a.irreps] == [3] * 8
    with pytest.raises(ValueError, match="unknown atom X"):
        Analysis(st, (0, 0, 0), ["X"])
    grey = Structure(st.cell, SuperspaceGroup(["x1,x2,x3,-1"]), st.atoms)
    with pytest.raises(ValueError, match="time reversal"):
        Analysis(grey, (0, 0, 0), ["Fe1"])


@pytest.fixture
def nuclear(tmp_path):
    rng = np.random.default_rng(0)
    H = [h for h in itertools.product(range(-3, 4), repeat=3) if any(h)]
    np.savetxt(tmp_path / "a.hkl", [[*h, *v] for h, v in zip(H, rng.uniform(1, 9, (len(H), 2)))])
    dump({"title": "test", "cell": [7.1, 8.3, 9.7, 90, 98, 90], "symmetry": "P 1 21/n 1",
          "radiation": "neutron", "wavelength": 1.0,
          "atoms": [{"label": "Cu1", "element": "Cu", "x": [.5, 0, 0], "U": .01},
                    {"label": "F1", "element": "F", "x": [.1, .2, .3], "U": .02}],
          "data": {"file": "a.hkl", "format": "hkl"}, "refine": {"scale": 1.0}},
         tmp_path / "a.yaml")
    return tmp_path / "a.yaml"


@pytest.mark.parametrize("k, count", [(("0", "0", "0"), 2), (("1/2", "0", "1/2"), 2),
                                     (("0", "0.27", "0"), 2)])
def test_the_command_writes_projects_that_load(nuclear, capsys, k, count):
    out = nuclear.parent / "models"
    args = ["magnetic", str(nuclear), "-k", *k, "--atoms", "Cu1=Cu2+", "-o", str(out), "--basis"]
    assert main(args) == 0
    assert "representation" in capsys.readouterr().out
    files = sorted(out.iterdir())
    assert len(files) == count
    before = Project.load(nuclear).structure
    H, values = np.split(np.loadtxt(nuclear.parent / "a.hkl"), [3], axis=1)
    for f in files:
        p = Project.load(f)
        p.doc["data"]["merge"] = False
        found = p.reflections()[0]                       # the same spots, however indexed
        assert len(found.I) == len(H) and np.allclose(np.sort(found.I), np.sort(values[:, 0]))
        assert np.allclose(np.sort(p.structure.cell.stol(found.H[:, :3])),
                           np.sort(before.cell.stol(H)))
        assert any(a.magnetic for a in p.structure.atoms)
        # the same nuclear structure, whatever the cell
        n = round(p.structure.cell.volume / before.cell.volume)
        FN = p.structure.structure_factors(np.zeros((1, 4), int))[0]
        assert np.isclose(abs(FN[0]), n * abs(before.structure_factors(np.zeros((1, 4), int))[0]))
        assert main(["check", str(f)]) == 0
    assert main(args) == 2                                   # nothing is overwritten
    assert "exists" in capsys.readouterr().err


def test_mistakes_in_the_command(nuclear, capsys):
    def error(*args):
        assert main(["magnetic", str(nuclear), *args]) == 2
        return capsys.readouterr().err
    assert "fractions" in error("-k", "0", "0", "a", "--atoms", "Cu1")
    assert "unknown atom Cu9" in error("-k", "0", "0", "0", "--atoms", "Cu9")
    assert "ion" in error("-k", "0", "0", "0", "--atoms", "Cu1", "-o", str(nuclear.parent / "m"))


def test_a_powder_keeps_its_nuclear_pattern_in_a_supercell(tmp_path, capsys):
    x = np.linspace(10, 90, 1601)
    np.savetxt(tmp_path / "a.xy", np.column_stack([x, 100 + 0 * x]))
    doc = {"phases": [{"name": "A", "cell": [5.1, 6.3, 7.2, 90, 98, 90], "symmetry": "P 1 21/n 1",
                       "atoms": [{"label": "Cu1", "element": "Cu", "x": [.5, 0, 0], "U": .01},
                                 {"label": "F1", "element": "F", "x": [.1, .2, .3], "U": .02}]}],
           "patterns": [{"name": "N", "file": "a.xy", "radiation": "neutron", "wavelength": 1.8,
                         "profile": {"U": .02, "V": -.01, "W": .03}, "background": [1.0],
                         "phases": {"A": {"scale": 1.0, "axis": [1, 0, 2], "r": .8}}}],
           "refine": {"free": [["*:scale"]]}}
    dump(doc, tmp_path / "a.yaml")
    assert main(["magnetic", str(tmp_path / "a.yaml"), "-k", "1/2", "0", "1/2", "--atoms",
                 "Cu1=Cu2+", "--moment", "1e-5", "-o", str(tmp_path / "m")]) == 0
    before = Project.load(tmp_path / "a.yaml").refinement().calculate()[0]
    for f in (tmp_path / "m").iterdir():
        after = Project.load(f).refinement().calculate()[0]
        assert yaml.safe_load(open(f))["patterns"][0]["phases"]["A"]["scale"] == .25
        assert abs(after - before).max() < 1e-3 * abs(before).max()
