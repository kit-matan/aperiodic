"""Standard names of representations: the tables themselves, lists printed by Jana2020, and
published names. Those of ISO-IR are tested where the user has the file (irtables.isotropy)."""
from functools import lru_cache
import re
import zipfile

import gemmi
import numpy as np
import pytest

from aperiodic import irtables
from aperiodic.labels import chosen, names
from aperiodic.representation import magnetic_group_number
from test_representation import analysis

PLACE = (.123, .271, .357)
FILE = irtables.isotropy()
TEXT = lru_cache(maxsize=1)(irtables._text)
with_bilbao = pytest.mark.skipif(irtables.bilbao() is None, reason="needs the package irreptables")
with_isotropy = pytest.mark.skipif(FILE is None, reason="needs CIR_data.txt of ISO-IR")


@pytest.fixture
def bilbao(monkeypatch):
    monkeypatch.setattr(irtables, "isotropy", lambda: None)


@with_bilbao
@pytest.mark.parametrize("symbol", [
    "P -1", "P 1 21/c 1", "P 1 1 21/b", "C 1 2/c 1", "A 1 2/n 1", "I 1 2/a 1", "P n m a", "P b n m",
    "C 2 2 21", "A m a 2", "F d d 2", "I b c a", "P 42/n:1", "P 42/n:2", "I 41/a:1", "I -4 2 d",
    "I 41/a c d:2", "R -3 c:H", "R -3 c:R", "P 62 2 2", "P 63/m m c", "P 21 3", "I a -3",
    "F d -3 m:1", "F d -3 c:2", "I -4 3 d"])
def test_each_representation_has_one_name_in_any_setting(symbol, bilbao):
    """At every point of the tables, whose own names have to come back with their dimensions: the
    characters agree with one and only one of them."""
    number = gemmi.SpaceGroup(symbol).number
    P = np.array(gemmi.SpaceGroup(symbol).basisop.rot) / 24
    for point in irtables.table(number)[1]:
        for turned in (P, np.linalg.inv(P)):          # one of them is this point, the other may
            a = analysis(symbol, PLACE, point.K @ turned)   # be a general one
            found, why = names(a)
            if found:
                break
        assert found, why
        if P.astype(int).tolist() == np.eye(3).tolist():
            assert set(found.values()) == {name for name, *_ in point.irreps}
        assert len(set(found.values())) == len(a.irreps) == len(found)


# The one-dimensional representations and their magnetic groups in "List of irreps" of examples
# 12.1, 12.8, 12.9, 12.5, 12.2 and 12.3 of the Jana2020 cookbook; the symbols there are BNS
# numbers here, or only their first part where Jana's symbol is of a setting of its own.
JANA = [("P 63/m m c", (0, 0, 0), {
            "GM1+": "194.263", "GM2+": "194.270", "GM3+": "194.269", "GM4+": "194.268",
            "GM1-": "194.271", "GM2-": "194.265", "GM3-": "194.266", "GM4-": "194.267"}),
        ("P 42/m n m", (0, 0, 0), {
            "GM1+": "136.495", "GM2+": "136.499", "GM3+": "136.501", "GM4+": "136.498",
            "GM1-": "136.503"}),
        ("P n m a", (0, 0, 0), {
            "GM1+": "62.441", "GM2+": "62.446", "GM3+": "62.447", "GM4+": "62.448",
            "GM1-": "62.449", "GM2-": "62.445", "GM3-": "62.443", "GM4-": "62.444"}),
        ("I 4 m m", (1, 1, 1), {"M1": "99.", "M2": "105.", "M3": "102.", "M4": "104."}),
        ("P -6 m 2", (0, 0, .5), {"A1": "187.", "A2": "188.", "A3": "187.", "A4": "188."}),
        ("F m m m", (0, 0, 1), {"Z1+": "65.", "Z2+": "66.", "Z3+": "64.", "Z4+": "64.",
                                "Z1-": "68.", "Z2-": "67.", "Z3-": "63.", "Z4-": "63."})]


@with_bilbao
@pytest.mark.parametrize("symbol, k, listed", JANA)
def test_the_lists_of_jana(symbol, k, listed):
    pytest.importorskip("spglib")
    a = analysis(symbol, PLACE, k)
    named, _ = names(a)
    found = {named[s.irreps[0]]: magnetic_group_number(a.model(s))
             for s in a.solutions if a.irreps[s.irreps[0] - 1].dimension == 1}
    for name, group in listed.items():
        assert found[name].startswith(group)


@with_bilbao
def test_no_name_is_made_up(bilbao):
    found, why = names(analysis("P 6/m m m", PLACE, (0, 0, .165)))
    assert not found and "special points" in why


def test_without_any_table_the_way_to_one_is_told(bilbao, monkeypatch):
    monkeypatch.setattr(irtables, "bilbao", lambda: None)
    found, why = names(analysis("P -1", PLACE, (0, 0, 0)))
    assert not found and "CIR_data.txt" in why and "iso.byu.edu" in why


# A table in the format of ISO-IR, written here from the definitions: P -1 and P 21, where a wave
# along the axis has exp(2 pi i k/2) or its negative for the screw.
def _record(number, name, k, operations, kind=1):
    """operations: (matrix by rows, denominator last; shift or None; matrix of representation)"""
    size = len(operations[0][2])
    lines = [f"  7  {number} \"P?        \" \"{name:8s}\" {size} {kind} {len(k)} 1 "
             f"{len(operations)}"]
    lines += ["  " + "  ".join(map(str, arm)) for arm in k]
    for matrix, shift, values in operations:
        lines.append("  ".join(map(str, matrix)))
        if shift:
            lines.append("  ".join(map(str, shift)))
        lines.append("  ".join(f"({complex(v).real:.3f}, {complex(v).imag:.3f})"
                               for row in values for v in row))
    return lines


def _table():
    E = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    INVERSION = (-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1)
    SCREW = (-2, 0, 0, 0, 0, 2, 0, 1, 0, 0, -2, 0, 0, 0, 0, 2)
    GM = [(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1)]
    LD = [(0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0)]
    GP = [(0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1),
          (0, 0, 0, 1, -1, 0, 0, 1, 0, -1, 0, 1, 0, 0, -1, 1)]
    zero, half, one, swap = (0, 0, 0, 1), (0, 1, 0, 2), [[1, 0], [0, 1]], [[0, 1], [1, 0]]
    lines = ["ISO-IR: a table of the tests", "2011 version of matrices", "no one, 2026"]
    for name, sign in (("GM1+", 1), ("GM1-", -1)):
        lines += _record(2, name, GM, [(E, None, [[1]]), (INVERSION, None, [[sign]])])
    lines += _record(2, "GP1", GP, [(E, zero, one), (INVERSION, zero, swap)])
    for name, sign in (("GM1", 1), ("GM2", -1)):
        lines += _record(4, name, GM, [(E, None, [[1]]), (SCREW, None, [[sign]])])
    for name, sign in (("LD1", 1), ("LD2", -1)):
        lines += _record(4, name, LD, [(E, zero, [[1]]), (SCREW, half, [[sign]])], 3)
    return "\n".join(lines) + "\n"


@pytest.fixture(params=["text", "zip"])
def small(request, tmp_path, monkeypatch):
    file = tmp_path / "CIR_data.txt"
    file.write_text(_table())
    if request.param == "zip":
        with zipfile.ZipFile(tmp_path / "CIR_data.zip", "w") as z:
            z.write(file, "CIR_data.txt")
        file = tmp_path / "CIR_data.zip"
    monkeypatch.setenv(irtables.VARIABLE, str(file))
    return file


def test_a_table_of_iso_ir_is_read(small):
    operations, points = irtables.table(4)
    assert [p.name for p in points] == ["GM", "LD"] and points[1].letters == "b"
    assert np.allclose(operations[1][1], (0, .5, 0))
    screw = np.exp(1j * np.pi * .2)
    assert np.allclose(points[1].characters([.2]), [[1, screw], [1, -screw]])
    general = irtables.table(2)[1][-1]               # the inversion turns k over: not in its group
    assert general.keep == [0] and np.allclose(general.characters([.1, .2, .3]), 1)


def test_names_on_a_line(small):
    a = analysis("P 1 21 1", PLACE, (0, .2, 0))
    found, text = names(a)
    screw = next(i for i, op in enumerate(a.keep) if op.R3[0, 0] < 0)
    for irrep in a.irreps:                           # S takes exp(-2 pi i k.T): the conjugate
        sign = irrep.characters[screw].conj() / np.exp(1j * np.pi * .2)
        assert found[irrep.number] == ("LD1" if sign.real > 0 else "LD2")
    assert text == "k is LD (0 b 0), b = 0.2"
    assert "of P 1 21 1, b = 0.2" in names(analysis("P 1 1 21", PLACE, (0, 0, .2)))[1]


def test_the_general_k_and_a_kind_that_is_not_there(small):
    found, text = names(analysis("P -1", PLACE, (.1, .2, .31)))
    assert found == {1: "GP1"} and text == "k is GP (a b g), a = 0.1, b = 0.2, g = 0.31"
    found, why = names(analysis("P 1 21 1", PLACE, (.1, .2, .31)))
    assert not found and why


@pytest.mark.parametrize("spoil", [lambda t: t[:-60], lambda t: "nothing\n",
                                   lambda t: t.replace("(1.000", "(x")])
def test_a_spoiled_table_gives_no_names(small, spoil):
    if small.suffix == ".zip":
        with zipfile.ZipFile(small, "w") as z:
            z.writestr("CIR_data.txt", spoil(_table()))
    else:
        small.write_text(spoil(_table()))
    found, why = names(analysis("P 1 21 1", PLACE, (0, .2, 0)))
    assert not found and "is not a whole CIR_data.txt" in why


@with_bilbao
@with_isotropy
@pytest.mark.parametrize("numbers", [range(i, 231, 6) for i in range(1, 7)])
def test_both_tables_agree(numbers, monkeypatch):
    """At the special points, which both have: the same characters under the same names."""
    monkeypatch.setattr(irtables, "_text", TEXT)              # unpacked once for all groups
    for number in numbers:
        operations, points = irtables.table(number)
        ours = {p.name: p for p in points if not len(p.free)}
        theirs = irtables._bilbao(irtables.bilbao(), number)
        place = {tuple(R.ravel()): i for i, (R, _) in enumerate(operations)}
        for point in theirs[1]:
            own = ours[point.name]
            assert np.allclose(own.K, point.K)
            which = [place[tuple(theirs[0][i][0].ravel())] for i in point.keep]
            T = np.array([theirs[0][i][1] - operations[j][1] for i, j in zip(point.keep, which)])
            chi = own.characters([])[:, [own.keep.index(j) for j in which]] \
                * np.exp(2j * np.pi * T @ own.K)
            for name, characters, _ in point.irreps:
                n = [irrep[0] for irrep in own.irreps].index(name)
                assert abs(chi[n] - characters).max() < 1e-2


@with_isotropy
@pytest.mark.parametrize("symbol", ["P 1 21/c 1", "P b n m", "F d d 2", "I 41/a:1", "I b c a",
                                    "R -3 c:R", "P 63", "P 61 2 2", "P 63/m m c", "P 21 3"])
def test_lines_planes_and_the_general_k_in_any_setting(symbol):
    number = gemmi.SpaceGroup(symbol).number
    P = np.array(gemmi.SpaceGroup(symbol).basisop.rot) / 24
    for point in irtables.table(number)[1]:
        K = point.K + np.array([.137, .231, .319])[:len(point.free)] @ point.free
        found = []
        for turned in (P, np.linalg.inv(P)):
            a = analysis(symbol, PLACE, K @ turned)
            named, text = names(a)
            assert len(set(named.values())) == len(a.irreps) == len(named), text
            found += [set(named.values())] * text.startswith(f"k is {point.name} (")
        assert {name for name, *_ in point.irreps} in found


@with_isotropy
def test_names_that_depend_on_the_sign_of_k_say_so():
    """In P 63 the wave (0 0 g) is also (0 0 -g), where DT2 has the characters of DT6 at g."""
    found, text = names(analysis("P 63", PLACE, (0, 0, .2)))
    assert "g = 0.2; seen as g = -0.2, the same wave, they are in another order" in text
    turned, text = names(analysis("P 63", PLACE, (0, 0, -.2)))
    assert "g = -0.2; seen as g = 0.2" in text
    assert "seen" not in names(analysis("P 63/m m c", PLACE, (0, 0, .2)))[1]


@with_isotropy
def test_published_names():
    """ISODISTORT's names in S. V. Gallego et al., J. Appl. Cryst. 49, 1941-1956 (2016): Fe of
    NaFeSi2O6 on the twofold axis has moments along b for mLD1 and across it for mLD2, then in
    C2/c1'(0 b 0)s0s; the helix of SrFeO3, in R321'(0 0 g)t0s, is mLD3."""
    a = analysis("C 1 2/c 1", (0, .9, .25), (0, .78, 0))
    named, _ = names(a)
    assert {named[i.number]: i.count["Fe1"] for i in a.irreps} == {"LD1": 2, "LD2": 4}
    a = analysis("P m -3 m", (0, 0, 0), (.129, .129, .129))
    named, _ = names(a)
    assert {named[i.number]: i.dimension for i in a.irreps} == {"LD1": 1, "LD2": 1, "LD3": 2}
    helix = [s for s in a.solutions if named[s.irreps[0]] == "LD3" and any(
        re.search(r"x4\+1/3", str(op)) for op in a.model(s).group.operations)]
    assert helix


def test_what_an_entry_means():
    named = {1: "GM1+", 2: "GM2+", 3: "GM1-", 4: "GM12+"}
    assert chosen("5", {}) == {5} and chosen("2+5", named) == {2, 5}
    assert chosen("mGM12+", named) == {4} and chosen("GM1-", named) == {3}
    assert chosen("mGM2++mGM1-", named) == {2, 3} and chosen("mGM1-+4", named) == {3, 4}
    assert chosen("mX1+mX3", {1: "X1", 2: "X2", 3: "X3"}) == {1, 3}
    lines = {1: "LD1", 2: "LD2", 3: "LD12"}
    assert chosen("mLD2LE2", lines) == {2} and chosen("mLD1LE1+mLD12LE12", lines) == {1, 3}
    assert chosen("mLD1LD2", lines) == {1, 2}
    for text, error in (("", "neither"), ("a", "numbers"), ("mGM7+", "no representation 'mGM7"),
                        ("2+", "no representation"), ("2x", "no representation")):
        with pytest.raises(ValueError, match=error):
            chosen(text, named)
    with pytest.raises(ValueError, match="only numbers"):
        chosen("mGM1+", {})
