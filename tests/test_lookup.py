"""Groups looked up, against cctbx, spglib, International Tables and structure factors."""
import re
from itertools import product

import gemmi
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.lookup import Lookup, element, find, in_words, listed
from aperiodic.magnetic_groups import table
from aperiodic.symmetry import SuperspaceGroup, parse_operation

INDICES = np.array([h for h in product(range(-6, 7), repeat=3) if any(h)])


def rule(text):
    """The function of (h, k, l) that says what a line of conditions says."""
    if text == "never":
        return lambda h: False

    def one(part):
        m = re.fullmatch(r"([-+\dhkl]+) not (\d+)n", part)
        if m:
            left, right = m[1], [(int(m[2]), r) for r in range(1, int(m[2]))]
        else:
            left, right = part.split("=", 1)
            right = [re.fullmatch(r"(\d+)n([+-]\d+)?", r) for r in right.split(" or ")]
            right = [(int(m[1]), int(m[2] or 0) % int(m[1])) for m in right]
        left = re.sub(r"(\d)([hkl])", r"\1*\2", left)
        value = eval(f"lambda h, k, l: {left}")
        return lambda h: any(value(*h) % m == r for m, r in right)
    if re.search(r" or [hkl]", text):
        many = [[one(p) for p in e.split(",")] for e in text.split(" or ")]
        return lambda h: any(all(f(h) for f in e) for e in many)
    parts = [one(p) for p in text.split(", ")]
    return lambda h: all(f(h) for f in parts)


def zone(label):
    """Whether a reflection belongs to h h l, h 0 l..."""
    names = label.split()
    first = ", ".join(a if a in "hkl" and a not in names[:n] else f"_{n}"
                      for n, a in enumerate(names))
    text = " and ".join(f"q[{n}] == {a}" for n, a in
                        enumerate(re.sub(r"(\d)([hkl])", r"\1*\2", a) for a in names))
    return eval(f"lambda q: (lambda {first}: {text})(*q)")


def allowed(look, magnetic):
    """The same from the words alone, for any reflection."""
    rows = [(zone(z), rule(t)) for z, t in look.conditions(magnetic)]
    rotations = np.array(list({op.R3.tobytes(): op.R3 for op in look.ops}.values()))

    def there(h):
        return all(f(q) for q in set(map(tuple, (h @ rotations).tolist()))
                   for inside, f in rows if inside(q))
    return there


def absences(groups, count=60):
    pytest.importorskip("cctbx")
    from cctbx import sgtbx
    rng = np.random.default_rng(0)
    for sg in groups:
        look = Lookup(SuperspaceGroup.from_symbol(sg.xhm()))
        words, known = allowed(look, False), sgtbx.space_group(sg.hall)
        look.ops = look.representatives
        for h in INDICES[rng.choice(len(INDICES), count, replace=False)]:
            want = not known.is_sys_absent([int(v) for v in h])
            assert look.there(h) == want == words(h), (sg.xhm(), h, look.conditions())


def test_nuclear_conditions_against_cctbx():
    absences(list(gemmi.spacegroup_table())[::12])


@pytest.mark.parametrize("part", range(3))
def test_nuclear_conditions_of_all_groups_and_settings(part):
    absences(list(gemmi.spacegroup_table())[part::3], 40)


def magnetic_absences(groups):
    """Against the structure factor of one atom anywhere, with any moment."""
    rng = np.random.default_rng(1)
    axes = [(0, 0, 3), (0, 0, 2), (1, 0, 0), (0, 1, 0), (1, 1, 0), (2, 0, 0), (0, 0, 1), (1, 1, 1)]
    for known in groups:
        look = Lookup(known.group(), magnetic=True)
        words, C, ops = allowed(look, True), look.cell.direct.T, look.ops
        H = np.vstack([INDICES[rng.choice(len(INDICES), 30, replace=False)], axes])
        x, m, F = rng.random(3), rng.normal(size=3), 0
        for op in ops:
            turned = op.time * op.det * C @ op.R3 @ np.linalg.inv(C) @ m
            F = F + np.exp(2j * np.pi * (H @ (op.R3 @ x + op.v[:3])))[:, None] * turned
        k = H @ np.linalg.inv(C)
        k /= np.linalg.norm(k, axis=1)[:, None]
        F = F - k * (F * k).sum(axis=1)[:, None]
        for h, want in zip(H, np.linalg.norm(F, axis=1) > 1e-7):
            assert look.there(h, True) == want == words(h), (str(known), h, look.conditions(True))


def test_magnetic_conditions_against_structure_factors():
    magnetic_absences(table()[::40])


@pytest.mark.parametrize("part", range(4))
def test_magnetic_conditions_of_all_groups(part):
    magnetic_absences(table()[part::4])


@pytest.mark.parametrize("name, rows", [
    ("P n m a", {"h k 0": "h=2n", "0 k l": "k+l=2n"}),
    ("P 61 2 2", {"0 0 l": "l=6n"}),
    ("R -3 c", {"h k l": "-h+k+l=3n", "h 0 l": "l=2n"}),
    ("F d -3 m", {"h k l": "h+k=2n, h+l=2n", "h k 0": "h+k=4n"}),
    ("I a -3 d", {"h k l": "h+k+l=2n", "h k 0": "h=2n", "h h l": "2h+l=4n"}),
])
def test_conditions_of_the_tables(name, rows):
    assert dict(find(name)[0].conditions()) == rows


def test_words():
    n = np.arange(12)
    assert in_words(n % 6 == 0, ["l"], 12) == "l=6n"
    assert in_words(n % 4 == 2, ["l"], 12) == "l=4n+2"
    assert in_words(n % 3 != 0, ["l"], 12) == "l not 3n"
    assert in_words(np.isin(n % 4, [1, 2]), ["l"], 12)[:4] in ("l=12", "l=4n")
    assert in_words(n >= 0, ["l"], 12) == "" and in_words(n < 0, ["l"], 12) == "never"


@pytest.mark.parametrize("text, want", [
    ("-x+1/2,-y,z+1/2", "2 (0,0,1/2) [0 0 1] 1/4,0,z"),
    ("x,-y+1/2,z", "m [0 1 0] x,1/4,z"),
    ("x-y,x,z+1/6", "6+ (0,0,1/6) [0 0 1] 0,0,z"),
    ("-y,x-y,z", "3+ [0 0 1] 0,0,z"), ("y,-x+y,-z", "-3+ [0 0 1] 0,0,z; 0,0,0"),
    ("-y+1/2,x+1/2,z+1/2", "4+ (0,0,1/2) [0 0 1] 0,1/2,z"),
    ("y,-x,-z", "-4+ [0 0 1] 0,0,z; 0,0,0"), ("-y,x-y,-z", "-6- [0 0 1] 0,0,z; 0,0,0"),
    ("z,x,y", "3+ [1 1 1] x,x,x"), ("x+1/2,y,-z", "a (1/2,0,0) [0 0 1] x,y,0"),
    ("-x,-y,-z+1/2", "-1 0,0,1/4")])
def test_elements(text, want):
    """As International Tables A give them, 1/2 (3-) with the sense of the rotation."""
    assert str(element(parse_operation(text))) == want


@pytest.mark.parametrize("n", [2, 14, 62, 64, 136, 148, 166, 194, 205, 225, 227, 230])
def test_positions_against_spglib(n):
    """The site symmetry and letter that spglib gives to a crystal with this position occupied."""
    spglib = pytest.importorskip("spglib")
    look = find(str(n))[0]
    general = look.positions[-1]
    rng = np.random.default_rng(n)
    for p in look.positions:
        assert p.multiplicity == len(p.points) and p.multiplicity * (
            len(general.points) // p.multiplicity) == len(general.points)
        x = p.shift + rng.uniform(.05, .45, len(p.rows)) @ p.rows
        cell, kinds = [], []
        for kind, at in enumerate((x, [.1234, .2718, .3337], [.0713, .1931, .4177])):
            spots = []
            for op in look.ops:
                y = (op.R3 @ np.asarray(at) + op.v[:3]) % 1.0
                if not any(abs(y - z - np.round(y - z)).max() < 1e-4 for z in spots):
                    spots.append(y)
            cell += spots
            kinds += [kind + 1] * len(spots)
        found = spglib.get_symmetry_dataset((look.cell.direct, cell, kinds), symprec=1e-4)
        assert found.number == n
        assert kinds.count(1) == p.multiplicity
        place = np.array([op.R3 for op in look._stabiliser(x)])
        assert spglib.get_pointgroup(place)[0].strip() == p.site
        flat = found.site_symmetry_symbols[0].replace(".", "")
        if n < 75:                                          # the order of the axes may differ
            assert sorted(flat) == sorted(p.site)
        if np.allclose(found.transformation_matrix, np.eye(3)) and \
                np.allclose(found.origin_shift % 1, 0):
            assert found.wyckoffs[0] == p.letter


def test_moments():
    look, known = find("Pn'ma'")
    assert known.number == "62.448" and look.magnetic
    assert [(p.letter, p.site, p.moment_text) for p in look.positions] == [
        ("a", "-1", "mx,my,mz"), ("b", "-1", "mx,my,mz"), ("c", "m", "0,my,0"),
        ("d", "1", "mx,my,mz")]
    assert look.orbit(look.positions[0]) == [
        ("0,0,0", "mx,my,mz"), ("0,1/2,0", "-mx,my,-mz"), ("1/2,0,1/2", "mx,my,-mz"),
        ("1/2,1/2,1/2", "-mx,my,mz")]
    assert dict(look.conditions(True)) == {"h 0 0": "h=2n", "0 k 0": "k=2n+1", "0 0 l": "l=2n"}
    rutile = find("136.499")[0]
    first = rutile.positions[0]
    assert first.site == "m'm'm" and first.moment_text == "0,0,mz"
    assert dict(rutile.orbit(first)) == {"0,0,0": "0,0,mz", "1/2,1/2,1/2": "0,0,-mz"}


def test_moments_keep_their_group():
    """Every image of an allowed moment is the same wherever the atom is reached from."""
    rng = np.random.default_rng(5)
    for known in table()[7::60]:
        look = Lookup(known.group(), magnetic=True)
        for p in look.positions:
            x = p.shift + rng.uniform(.05, .4, len(p.rows)) @ p.rows
            m = rng.normal(size=len(p.moment)) @ p.moment if len(p.moment) else np.zeros(3)
            spots = []
            for op in look.ops:
                y, n = op.R3 @ x + op.v[:3], look.moment_matrix(op) @ m
                for z, other in spots:
                    if abs(y - z - np.round(y - z)).max() < 1e-6:
                        assert np.allclose(n, other)
                        break
                else:
                    spots.append((y, n))
            assert len(spots) == p.multiplicity


MNF2 = """
radiation: neutron
wavelength: 1.5
cell: [4.873, 4.873, 3.31, 90, 90, 90]
symmetry: P 42/m n m
atoms:
  - {label: Mn1, element: Mn, x: [0, 0, 0], U: 0.005, ion: Mn2+}
  - {label: F1, element: F, x: [0.305, 0.305, 0], U: 0.01}
"""
LAMNO3 = """
radiation: x-ray
wavelength: 1.5
cell: [5.7, 7.7, 5.53, 90, 90, 90]
symmetry: P n m a
atoms:
  - {label: Mn1, element: Mn, x: [0, 0, 0.5], U: 0.005}
  - {label: O1, element: O, x: [0.305, 0.04, 0.22], U: 0.01}
"""


def test_groups_from_reflections(tmp_path, capsys):
    """MnF2 and LaMnO3 as they were found: P4_2'/mnm' and Pn'ma'."""
    path = tmp_path / "a.yaml"

    def lines(*args):
        code = main(["magnetic", str(path), "-k", *args])
        out = capsys.readouterr().out
        return code, [r for r in out.split("in the representation itself)")[1].splitlines() if r]
    path.write_text(MNF2)
    code, rows = lines("0", "0", "0", "--atoms", "Mn1", "--seen", "1,0,0", "--absent", "0,0,1")
    assert "nothing at 1 0 0" in rows[0] and "136.499" in rows[1]
    assert "explains the absence" in rows[1] and all("does not explain" in r for r in rows[2:])
    code, rows = lines("0", "0", "0", "--atoms", "Mn1", "--seen", "1,0,1/2")
    assert code == 1 and "none of these groups" in rows[-1]
    code, rows = lines("0", "0", "1/2", "--atoms", "Mn1", "--absent", "0,0,1/2")
    assert ["explains the absence" in r for r in rows] == [True, True] + [False] * 4
    code, rows = lines("0", "0", "0.27", "--atoms", "Mn1", "--seen", "1,0,0.27", "1,0,-0.27")
    left_out = [r for r in rows if "not possible" in r]
    assert code == 0 and left_out and len(left_out) < len(rows)
    assert all("1 0 0.27; 1 0 -0.27" in r for r in left_out)
    path.write_text(LAMNO3)
    code, rows = lines("0", "0", "0", "--atoms", "Mn1=Mn3+", "--seen", "0,1,0", "--absent",
                       "1,0,0", "0,0,1")
    assert [r for r in rows if "explains all absences" in r][0].split()[3:5] == ["62.448", "Pn'ma'"]
    assert sum("not possible" in r for r in rows) == 2


def test_command(tmp_path, capsys):
    assert main(["group", "62.448"]) == 0
    out = capsys.readouterr().out
    assert "BNS 62.448; OG 62.8.509" in out and "  4 c  m         x,1/4,z  0,my,0" in out
    assert main(["group", "Pnma", "--at", "0.13,1/4,0"]) == 0
    out = capsys.readouterr().out
    assert "4 c, site symmetry m, free along x,0,z" in out and "0.63,1/4,1/2" in out
    path = tmp_path / "a.yaml"
    path.write_text(MNF2)
    assert main(["group", str(path)]) == 0
    assert "Mn1      2 a  mmm" in capsys.readouterr().out
    assert main(["group", "Pfoo"]) == 2
    assert "is called 'Pfoo'" in capsys.readouterr().err
