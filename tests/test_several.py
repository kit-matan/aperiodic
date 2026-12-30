"""Several wave vectors together: against the analysis of one, spglib, and published groups."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from aperiodic import irtables
from aperiodic.__main__ import main
from aperiodic.project import Project, dump
from aperiodic.representation import Analysis, magnetic_group_number
from aperiodic.several import Several, choices, star
from aperiodic.symmetry import SuperspaceGroup
from test_representation import CASES, crystal, group_of, number

D = .2371
CUBE = (7.1, 7.1, 7.1)
SETS = [("P -1", (.1, .2, .3), [(0, 0, 0), (.5, .5, 0)]),
        ("P 1 21/c 1", (.1, .2, .3), [(0, 0, 0), (0, D, 0)]),
        ("P 1 21/c 1", (0, 0, 0), [(.5, 0, 0), (0, D, 0)]),
        ("C 1 2/c 1", (.1, .2, .3), [(0, 1, 0), (0, D, 0)]),
        ("P n m a", (0, 0, 0), [(0, 0, 0), (0, 0, .5)]),
        ("P n m a", (.1, .25, .3), [(0, 0, D), (0, .31, 0)]),
        ("P 4/m m m", (0, 0, 0), [(D, 0, 0), (0, D, 0)]),
        ("P 4/m m m", (0, .5, .1), [(.5, 0, 0), (0, .5, 0)]),
        ("P 4 b m", (.1, .6, 0), [(D, D, 0), (-D, D, 0)]),
        ("I 4/m m m", (0, 0, .36), [(0, 0, 1), (0, 0, D)]),
        ("P 41 21 2", (.1, .1, 0), [(0, 0, .5), (0, 0, D)]),
        ("P 3", (0, 0, 0), [(D, 0, 0), (0, D, 0), (-D, -D, 0)]),
        ("P 6/m m m", (0, 0, 0), [(D, 0, 0), (0, D, 0), (-D, -D, 0)]),
        ("P 6/m m m", (.5, 0, 0), [(.5, 0, 0), (0, .5, 0), (.5, .5, 0)]),
        ("P 6/m m m", (0, 0, 0), [(0, 0, D), (0, 0, 2 * D)]),
        ("P 6/m m m", (0, 0, 0), [(0, 0, 0), (0, 0, D)]),
        ("P m -3 m", (0, 0, 0), [(.5, 0, 0), (0, .5, 0), (0, 0, .5)]),
        ("F m -3 m", (0, 0, 0), [(1, 0, 0), (0, 1, 0), (0, 0, 1)]),
        ("F m -3 m", (0, 0, 0), [(.5, .5, .5), (-.5, .5, .5), (.5, -.5, .5), (.5, .5, -.5)]),
        ("I a -3", (.25, .25, .25), [(0, 0, 0), (0, 0, 1)])]
# with every pair of representations of a set as well
MIXED = [("P 1 21/c 1", (.1, .2, .3), [(.5, 0, 0)]), ("P 1 21/c 1", (0, 0, 0), [(0, D, 0)]),
         ("P 4/m m m", (0, .5, .1), [(0, 0, 0)]), ("P 3", (.1, .2, .3), [(0, 0, 0)]),
         ("P 6/m m m", (.5, 0, 0), [(1 / 3, 1 / 3, 0)]), ("I 4/m m m", (0, 0, .36), [(0, 0, 1)]),
         ("P 6/m m m", (.5, 0, .25), [(0, 0, D)]), ("P n m a", (0, 0, 0), [(0, 0, .5), (0, 0, 0)]),
         ("P m -3 m", (0, .5, .5), [(0, 0, 0)])]
SETS = [(*c, False) for c in SETS] + [(*c, True) for c in MIXED]
sets = pytest.mark.parametrize("symbol, x, vectors, mix", SETS)
KNOWN = {}


def several(symbol, x, vectors, mix=False):
    key = symbol, x, tuple(vectors), mix
    if key not in KNOWN:
        KNOWN[key] = Several(crystal(symbol, x), vectors, ["Fe1"], mix=mix)
    return KNOWN[key]


@pytest.mark.parametrize("symbol, x, k", CASES)
def test_one_vector_gives_what_the_single_analysis_does(symbol, x, k):
    one, a = Analysis(crystal(symbol, x), k, ["Fe1"]), several(symbol, x, [k])

    def summary(solutions):
        return sorted((s.amplitudes, s.maximal, s.irreps[0] if nested else s.irreps,
                       sum(np.array(v) for v in s.moments.values()).tolist())
                      for s, nested in solutions)
    assert summary((s, False) for s in one.solutions) == summary((s, True) for s in a.solutions)
    if one.real and not one.zero:
        pytest.importorskip("spglib")
        assert sorted(magnetic_group_number(one.model(s)) for s in one.solutions) == \
            sorted(magnetic_group_number(a.model(s)) for s in a.solutions)


def pattern(a, s):
    """The moment of the atom at place x + T, from S and k alone."""
    S = a.patterns(s)

    def moment(x):
        for label in a.labels:
            hit = a.singles[0]._find(a.sites[label], x)
            if hit:
                j, T = hit
                return sum((v[j] * np.exp(2j * np.pi * w.k @ T)).real
                           for v, w in zip(S[label], a.waves))
    return moment


@sets
def test_a_model_is_the_sum_of_the_waves_and_has_the_freedom_it_should(symbol, x, vectors, mix):
    a = several(symbol, x, vectors, mix)
    assert a.solutions and all(s.maximal for s in a.solutions[:1])
    chosen = [s for s in a.solutions if s.maximal]
    for s in [*chosen[:6 if len(vectors) < 4 else 1], *chosen[-3:] * mix, a.solutions[-1]]:
        m, moment = a.model(s, 1.0), pattern(a, s)
        free = 0
        for i, atom in enumerate(m.atoms):
            if not atom.magnetic:
                continue
            which = [j for j, n in enumerate(atom.names) if n[0] == "m"]
            free += np.linalg.matrix_rank(m.site_projector(i)[np.ix_(which, which)], tol=1e-6)
            for op in m.group.operations:
                p = m.transform(atom, atom.get(), op)
                q = np.atleast_2d(m.q) if m.group.modulated else np.zeros((1, 3))
                for n in ((0, 0, 0), (1, 0, 0), (0, -2, 3)):
                    place, sum_ = p[1:4] + n, p[which[:3]].copy()
                    mod = p[which[3:]].reshape(-1, 2, 3)
                    for h, (sine, cosine) in zip(m.group.harmonics(len(mod)), mod):
                        angle = 2 * np.pi * h @ q @ place
                        sum_ += np.sin(angle) * sine + np.cos(angle) * cosine
                    assert np.allclose(sum_, moment(a.supercell.T @ place), atol=1e-6)
        counted, own = np.sum(list(s.moments.values()), axis=0)
        assert free >= counted >= own > 0
        # a sum of three of the vectors is again one of them, unless it opens another wave
        closed = len(vectors) == 2 and not np.allclose(2 * np.array(vectors[0]), vectors[1])
        assert free == counted or not closed
        if not a.d:
            pytest.importorskip("spglib")
            ops = m.group.operations
            assert group_of(m) == number([op.R3 for op in ops], [op.v[:3] for op in ops],
                                         [op.time < 0 for op in ops], m.cell.direct)


@pytest.mark.parametrize("symbol, x, vectors, mix", [c for c in SETS if len(c[2]) < 4])
def test_random_amplitudes_have_one_of_the_groups(symbol, x, vectors, mix):
    """The generic amplitude of a representation keeps as many operations as the lowest group, and
    the amplitude of each group no more than are listed."""
    a = several(symbol, x, vectors, mix)
    by_choice = {}
    for s in a.solutions:
        by_choice.setdefault(s.irreps, []).append(s)
    for group in by_choice.values():
        ranks = [s.amplitudes for s in group]
        order = [len(s.elements) for s in group]
        low = int(np.argmax(ranks))
        assert order[low] == min(order)
        assert all(n % order[low] == 0 for n in order)


def test_the_groups_of_dymn6ge6():
    """k = 0 with (0, 0, 0.165): the four maximal subgroups of P622.1'(00g)h00s, example 12.7 of the
    Jana2020 cookbook, of which P62'2'(00g)h00 is the published one (MAGNDATA 1.1.10)."""
    st = crystal("P 6/m m m", (0, 0, 0), (5.2057, 5.2057, 8.1429, 90, 90, 120))
    st.atoms[1].x[:] = .5, 0, .25
    a = Several(st, [(0, 0, 0), (0, 0, .1648)], ["Fe1", "O1"])
    six, two = "x1-x2,x1,x3,x4+", "x2,x1,-x3,-x4+"
    wanted = [SuperspaceGroup([f"{six}1/6,{s}1", f"{two}0,{t}1"] if s == "+" else
                              [f"{six}2/3,-1", f"{two}0,{t}1"], (0, 0, .1648))
              for s, t in itertools.product("+-", repeat=2)]
    found = {frozenset(op.key() for op in s.group.operations) for s in a.solutions if s.maximal}

    def moved(group):                    # the origin along x4 is free, and so is the hand
        for u, hand in itertools.product(np.arange(24) / 24, (1, -1)):
            yield frozenset(
                type(op)(op.R, hand * op.v + [0, 0, 0, (op.eps - 1) * u], op.time).key()
                for op in group.operations)
    for group in wanted:
        assert any(g in found for g in moved(group))


def test_published_groups_of_multi_k_structures():
    pytest.importorskip("spglib")

    def highest(symbol, x, vectors):
        a = several(symbol, x, vectors)
        return {magnetic_group_number(a.model(s)) for s in a.solutions if s.maximal}
    # the transverse 3-k structure of UO2, Pa-3 (MAGNDATA 3.1); the longitudinal one, Pn-3m'
    found = highest("F m -3 m", (0, 0, 0), [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    assert {"205.33", "224.113"} <= found


def test_a_mixture_keeps_what_all_its_parts_keep():
    """The lowest group of a sum of representations without a free phase is the intersection of
    the lowest groups of its parts, and no group of it is higher than those of a part."""
    for symbol, x, vectors in [c for c in MIXED if len(c[2]) == 1]:
        a = several(symbol, x, vectors, True)
        if a.d:
            continue
        kernel, orders = {}, {}
        for s in a.solutions:
            low = kernel.get(s.irreps[0])
            if low is None or s.amplitudes > low.amplitudes:
                kernel[s.irreps[0]] = s
            orders.setdefault(s.irreps[0], set()).add(len(s.elements))
        alone = {s.irreps[0] for s in several(symbol, x, vectors).solutions}
        mixed = set(kernel) - alone
        assert len(mixed) == len(alone) * (len(alone) - 1) // 2
        keys = {n: {op.key() for op in s.group.operations} for n, s in kernel.items()}
        for both in mixed:
            parts = [n for n in alone if set(n) <= set(both)]
            assert len(parts) == 2
            assert keys[both] == keys[parts[0]] & keys[parts[1]]
            assert max(orders[both]) <= min(max(orders[n]) for n in parts)


def test_the_star_of_a_vector():
    def arms(symbol, *k):
        return star(crystal(symbol, (0, 0, 0)), *k)
    # waves with k and -k are one: half of the arms, unless 2k is a reciprocal-lattice vector
    for symbol, k, n in (("F m -3 m", (0, 0, 1), 3), ("F m -3 m", (.5, .5, .5), 4),
                         ("F m -3 m", (.5, 1, 0), 3), ("F m -3 m", (0, 0, D), 3),
                         ("F m -3 m", (.1, .2, .33), 24), ("P m -3 m", (.5, .5, 0), 3),
                         ("P 6/m m m", (1 / 3, 1 / 3, 0), 1), ("P 6/m m m", (.5, 0, 0), 3),
                         ("P 6 m m", (D, 0, .1), 6), ("P 1", (.1, .2, .3), 1),
                         ("I 4 m m", (0, 0, 1), 1), ("P m m m", (0, 0, 0), 1)):
        found = arms(symbol, k)
        assert len(found) == n and np.allclose(found[0], k)
    assert len(arms("P 4/m m m", (.5, 0, 0), (0, 0, D))) == 3
    assert len(arms("P 4/m m m", (.5, 0, 0), (0, .5, 0))) == 2


def test_which_arms_differ():
    st = crystal("F m -3 m", (0, 0, 0))
    assert [len(choices(st, star(st, (0, 0, 1)), n)) for n in (1, 2, 3)] == [1, 1, 1]
    # two of the six arms along <110> are at 90 or at 60 degrees
    arms = star(st, (D, D, 0))
    two = [abs(arms[i] @ arms[j]) / D**2 for i, j in choices(st, arms, 2)]
    assert len(arms) == 6 and np.allclose(sorted(two), (0, 1))
    # (h k), (-k h), (k h), (h -k): 90 degrees apart, or mirrored in an axis or in a diagonal
    st = crystal("P 4/m m m", (0, 0, 0))
    arms = star(st, (.1, .3, 0))
    assert len(arms) == 4 and len(choices(st, arms, 2)) == 3


@pytest.fixture
def cubic(tmp_path):
    def project(symbol, element, *places):
        atoms = [{"label": f"{e}1", "element": e, "x": x, "U": .005}
                 for e, x in zip((element, "O"), places)]
        dump({"cell": [5.4, 5.4, 5.4, 90, 90, 90], "symmetry": symbol, "radiation": "neutron",
              "atoms": atoms}, tmp_path / "c.yaml")
        return str(tmp_path / "c.yaml")
    return project


def listed(text):
    """{name of the group: its BNS number} in the output of the command."""
    out = {}
    for line in text.splitlines():
        words = line.split()
        if "BNS" in words:
            out[words[0]] = words[words.index("BNS") + 1]
    return out


def test_the_command_with_a_star(cubic, capsys):
    pytest.importorskip("spglib")
    uo2 = cubic("F m -3 m", "U", [0, 0, 0], [.25, .25, .25])
    ask = ["magnetic", uo2, "-k", "0", "0", "1", "--atoms", "U1=U4+"]
    assert main(ask) == 0
    text = capsys.readouterr().out
    assert "one of 3 arms" in text and set(listed(text).values()) == {
        "128.410", "58.404", "64.480"}
    out = Path(uo2).parent / "star"
    assert main([*ask, "--star", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "arms of the star: 1 (0 0 1), 2 (" in text
    assert {"205.33", "224.113"} <= set(listed(text).values())
    for name, group in listed(text).items():
        st = Project.load(out / f"magnetic_{name}.yaml").structure
        assert magnetic_group_number(st) == group
    # two of the six arms <110>: two choices, named for their arms
    assert main(["magnetic", uo2, "-k", ".23", ".23", "0", "--atoms", "U1=U4+", "--star",
                 "2"]) == 0
    text = capsys.readouterr().out
    groups = text[text.index("magnetic groups of each"):].splitlines()
    assert len({line.split("-")[0].strip() for line in groups if line[:3] == "  k"}) == 2
    for more, error in ((["--star", "4"], "3 arms"), (["--star", "2", "-k", "0", "0", "0"], "-k"),
                        (["--star", "2", "--irreps", "mX5+"], "only numbers")):
        assert main([*ask, *more]) == 2
        assert error in capsys.readouterr().err


def test_the_command_with_mixed_representations(cubic, capsys):
    """The antiperovskites Mn3AN: the triangles G4g and G5g, and their mixture in R-3."""
    pytest.importorskip("spglib")
    ask = ["magnetic", cubic("P m -3 m", "Mn", [0, .5, .5], [.5, .5, .5]), "-k", "0", "0", "0",
           "--atoms", "Mn1=Mn2+"]

    def groups(*more):
        assert main([*ask, *more]) == 0
        return listed(capsys.readouterr().out)
    assert main([*ask, "--star"]) == 0
    capsys.readouterr()
    alone = groups()
    assert {"166.97", "166.101"} <= set(alone.values())
    four, five = (sorted({n[0] for n, g in alone.items() if g == group})
                  for group in ("166.101", "166.97"))
    pair = "+".join(sorted((four + five)))
    mixed = groups("--irreps", pair)
    assert "148.17" in mixed.values() and all(n.startswith(pair) for n in mixed)
    assert set(alone) | set(mixed) <= set(groups("--mix"))
    assert set(groups("--mix", "--irreps", pair.replace("+", ","))) == \
        {n for n in alone if n[0] in pair} | set(mixed)
    if irtables.bilbao() or irtables.isotropy():
        assert groups("--irreps", "mGM4+mGM5+") == mixed
        assert set(groups("--irreps", "mGM4+").values()) & {"166.101", "166.97"} == {"166.101"}


@pytest.fixture
def hexagonal(tmp_path):
    x = np.arange(4, 60, .1)
    np.savetxt(tmp_path / "a.xy", np.column_stack([x, 0 * x + 100]))
    dump({"phases": [{"name": "A", "cell": [5.2, 5.2, 8.1, 90, 90, 120], "symmetry": "P 6/m m m",
                      "atoms": [{"label": "Mn1", "element": "Mn", "x": [.5, 0, .25], "U": .005},
                                {"label": "Ge1", "element": "Ge", "x": [0, 0, .35], "U": .005}]}],
          "patterns": [{"file": "a.xy", "radiation": "neutron", "wavelength": 1.7,
                        "profile": {"U": .1, "V": -.1, "W": .1}, "background": [100.0],
                        "phases": {"A": {"scale": .1}}}],
          "refine": {"free": [["*:scale"]]}}, tmp_path / "a.yaml")
    return tmp_path / "a.yaml"


@pytest.mark.parametrize("vectors, irreps, d, orders", [
    ([("0", "0", "0"), ("0", "0", ".165")], ("2,3", "5"), 1, 1),
    ([("0", "0", ".165"), ("0", "0", ".33")], ("5", "5"), 1, 2),
    ([("0", ".21", "0"), (".21", "0", "0")], ("2",), 2, 1)])
def test_the_command_with_several_vectors(hexagonal, capsys, vectors, irreps, d, orders):
    """The projects load, their patterns are those of the models, and a refinement from displaced
    moments comes back to them."""
    out = hexagonal.parent / "m"
    ks = [w for k in vectors for w in ("-k", *k)]
    assert main(["magnetic", str(hexagonal), *ks, "--atoms", "Mn1=Mn3+", "--irreps", *irreps,
                 "--moment", "3", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "rotations keep the vectors as a whole" in text
    files = sorted(out.iterdir())
    assert files
    doc = None
    for f in files:
        assert main(["check", str(f)]) == 0
        p = Project.load(f)
        assert p.phases[0].structure.group.d == d and p.phases[0].mmax == orders
        doc = p.doc if doc is None or p.doc["phases"][0]["symmetry"] else doc
    capsys.readouterr()

    r = Project.load(files[0]).refinement()
    y = r.calculate()[0]
    doc = Project.load(files[0]).doc
    x = np.loadtxt(hexagonal.parent / "a.xy")[:, 0]
    assert len(y) == len(x)
    np.savetxt(hexagonal.parent / "a.xy", np.column_stack([x, y]))
    doc["refine"] = {"free": [["*:scale", "*:Mn*.m*"]]}
    for a in doc["phases"][0]["atoms"]:
        if "ion" in a:
            for wave in a["moment_mod"]:
                wave.update({k: [1.02 * v for v in wave[k]] for k in wave})
    dump(doc, files[0])
    again = Project.load(files[0]).refinement()
    res = again.refine(cycles=30)
    assert res.Rwp < 1e-3 and abs(again.calculate()[0] - y).max() < 1e-2 * np.ptp(y)


def test_which_representations_the_command_takes(hexagonal, capsys):
    def error(*args):
        assert main(["magnetic", str(hexagonal), "-k", "0", "0", "0", "-k", "0", "0", ".165",
                     "--atoms", "Mn1=Mn3+", *args]) == 2
        return capsys.readouterr().err
    assert "2 entries" in error("--irreps", "2")
    assert "numbers" in error("--irreps", "2", "a")
    assert "no magnetic group" in error("--irreps", "2", "99")


def test_a_moment_without_a_first_derivative_stays_where_it_is(hexagonal):
    """Moments m along [120] and none along [100]: the intensity of a powder does not change with
    the second to first order, and rounding must not send it anywhere."""
    doc = Project.load(hexagonal).doc
    phase = doc["phases"][0]
    phase["symmetry"] = ["x,y,z,1", "-x,-y,-z,1", "-x,-y,z,-1", "x,y,-z,-1"]
    phase["atoms"] = [{**phase["atoms"][0], "ion": "Mn3+", "moment": [-.1644144, -.3288288, 0]},
                      phase["atoms"][1]]
    doc["refine"] = {"free": [["*:scale", "*:Mn1.mx", "*:Mn1.my"]]}
    dump(doc, hexagonal)
    r = Project.load(hexagonal).refinement()
    y = r.calculate()[0]
    x = np.loadtxt(hexagonal.parent / "a.xy")[:, 0]
    np.savetxt(hexagonal.parent / "a.xy", np.column_stack([x, 1.01 * y]))
    r = Project.load(hexagonal).refinement()
    res = r.refine(cycles=20)
    assert res.Rwp < 1e-2
    assert abs(r.phases[0].structure.atoms[0].moment).max() < 5
