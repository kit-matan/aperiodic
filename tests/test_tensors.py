"""Tensors that a group allows, against characters, the classical tables, the known numbers of
magnetic point groups, and tensors made by averaging."""
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.group_commands import _domain
from aperiodic.lookup import TIME, find, suited
from aperiodic.magnetic_groups import table
from aperiodic.symmetry import parse_operation
from aperiodic.tensors import PROPERTIES, Form, Kind, allowed, point_operations, together


@pytest.fixture(scope="module")
def point_groups():
    """The 122 magnetic point groups, from the 1651 space groups: symbol -> operations, frame."""
    from aperiodic.lookup import suited
    out = {}
    for known in table():
        ops = point_operations(known.group().operations)
        key = frozenset((op.R3.tobytes(), op.time) for op in ops)
        if key not in {k for k, _, _ in out.values()}:
            out[known.number] = key, ops, suited(ops).direct.T
    return [(n, ops, frame) for n, (_, ops, frame) in out.items()]


def character(name, op, frame):
    """The trace of an operation on each kind of tensor, from those of its powers."""
    R = frame @ op.R3 @ np.linalg.inv(frame)
    t, t2, t4 = (np.trace(np.linalg.matrix_power(R, n)) for n in (1, 2, 4))
    s, s2 = (t * t + t2) / 2, (t2 * t2 + t4) / 2
    axial, odd = op.det, op.time
    return {"polarisation": t, "magnetisation": axial * odd * t, "toroidal": odd * t,
            "dielectric": s, "gyration": axial * s, "hall": odd * (t * t - t2) / 2,
            "magnetoelectric": axial * odd * t * t, "piezoelectric": t * s,
            "piezomagnetic": axial * odd * t * s, "elastic": (s * s + s2) / 2,
            "photoelastic": s * s}[name]


def test_numbers_of_free_components(point_groups):
    """The average of the character is the number of free components: every property, every group."""
    for number, ops, frame in point_groups:
        for p in PROPERTIES:
            want = np.mean([character(p.name, op, frame) for op in ops])
            assert len(allowed(p.name, ops, frame)) == pytest.approx(want, abs=1e-6), (number, p)


def test_how_many_point_groups_allow_a_property(point_groups):
    """Of 122: 31 are ferromagnetic, 31 polar and 31 toroidal, 58 have a linear magnetoelectric
    and 66 a piezomagnetic effect (International Tables D, section 1.5). They are counted up to
    settings such as -42m and -4m2, which the 1651 groups have both."""
    kinds = {}
    for number, ops, frame in point_groups:
        key = tuple(sorted((round(np.trace(op.R3)), op.time) for op in ops))
        counts = tuple(len(allowed(p.name, ops, frame)) for p in PROPERTIES)
        kinds.setdefault((key, counts), number)
    assert len(kinds) == 122
    have = {p.name: sum(c[k] > 0 for _, c in kinds) for k, p in enumerate(PROPERTIES)}
    assert have["magnetisation"] == have["polarisation"] == have["toroidal"] == 31
    assert have["hall"] == 31
    assert have["magnetoelectric"] == 58 and have["piezomagnetic"] == 66


@pytest.mark.parametrize("symbol, elastic, piezoelectric", [
    ("P 1", 21, 18), ("P -1", 21, 0), ("P 1 2 1", 13, 8), ("P 1 m 1", 13, 10), ("P 2 2 2", 9, 3),
    ("P m m 2", 9, 5), ("P 4", 7, 4), ("P -4", 7, 4), ("P 4 2 2", 6, 1), ("P 4 m m", 6, 3),
    ("P -4 2 m", 6, 2), ("P 3", 7, 6), ("P 3 2 1", 6, 2), ("P 3 m 1", 6, 4), ("P 6", 5, 4),
    ("P -6", 5, 2), ("P 6 2 2", 5, 1), ("P 6 m m", 5, 3), ("P -6 m 2", 5, 1), ("P 2 3", 3, 1),
    ("P 4 3 2", 3, 0), ("P -4 3 m", 3, 1), ("F d -3 m", 3, 0)])
def test_the_numbers_of_nye(symbol, elastic, piezoelectric):
    look = find(symbol)[0]
    frame = look.cell.direct.T
    assert len(allowed("elastic", look.ops, frame)) == elastic
    assert len(allowed("piezoelectric", look.ops, frame)) == piezoelectric


def test_forms_of_nye():
    """Quartz, class 32 with x along the twofold axis."""
    look = find("P 31 2 1")[0]
    frame = look.cell.direct.T
    assert [row.split()[1:] for row in allowed("elastic", look.ops, frame).lines()[1:]] == [
        "c11 c12 c13 c14 0 0".split(), "c12 c11 c13 -c14 0 0".split(),
        "c13 c13 c33 0 0 0".split(), "c14 -c14 0 c44 0 0".split(), "0 0 0 0 c44 c14".split(),
        "0 0 0 0 c14 1/2*c11-1/2*c12".split()]
    assert [row.split()[1:] for row in allowed("piezoelectric", look.ops, frame).lines()[1:]] == [
        "d111 -d111 0 d123 0 0".split(), "0 0 0 0 -d123 -d111".split(), ["0"] * 6]


def test_magnets():
    """Cr2O3 (-3'm') has two magnetoelectric components, MnF2 two piezomagnetic ones and no
    moment, and the moment of Pn'ma' is along b."""
    def form(group, name):
        look = find(group)[0]
        return allowed(name, look.ops, look.cell.direct.T).lines()
    assert form("R-3'c'", "magnetoelectric") == ["a11   0   0", "  0 a11   0", "  0   0 a33"]
    assert form("P4_2'/mnm'", "magnetisation") == ["0"]
    rows = [row.split()[1:] for row in form("P4_2'/mnm'", "piezomagnetic")[1:]]
    assert rows == ["0 0 0 q123 0 0".split(), "0 0 0 0 q123 0".split(), "0 0 0 0 0 q312".split()]
    assert form("Pn'ma'", "magnetisation") == [" 0 M2  0"]
    assert form("Pn'ma'", "hall")[0].split() == ["0", "0", "s13"]


@pytest.mark.parametrize("symbol", ["V", "ae[V2]V", "{V2}V", "[V3]", "[V2]V2", "[[V2]2]", "V[V2]",
                                    "{[V2][V2]}", "a[V3]V", "e{V3}"])
def test_any_kind_against_an_average(symbol):
    """The average of a random tensor over the group has the form that is printed."""
    rng, kind = np.random.default_rng(2), Kind(symbol)
    for group in ("62.448", "136.499", "152", "P 1 21/n 1", "167.107"):
        look = find(group)[0]
        frame = look.cell.direct.T
        t = kind.basis @ rng.normal(size=kind.basis.shape[1])
        t = np.mean([kind.turned(op, frame) @ t for op in look.ops], axis=0)
        form = Form(kind, look.ops, frame)
        assert np.allclose(form.free.T @ t[form.named], t)
        values = dict(zip(map(form.name, form.named), t[form.named]))
        for text, want in zip(form.components(), t):
            assert eval(text, {}, values) == pytest.approx(want, abs=1e-4 * abs(t).max() + 1e-12)
    sizes = {"V": 3, "ae[V2]V": 18, "{V2}V": 9, "[V3]": 10, "[V2]V2": 54, "[[V2]2]": 21,
             "V[V2]": 18, "{[V2][V2]}": 15, "a[V3]V": 30, "e{V3}": 1}
    assert kind.basis.shape[1] == sizes[symbol]


def test_domains():
    look = find("P4_2'/mnm'")[0]
    form = allowed("piezomagnetic", look.ops, look.cell.direct.T)
    assert form.components(TIME) == [t if t == "0" else "-" + t for t in form.components()]
    assert form.components(look.ops[-1]) == form.components()
    look, turn = find("P m m m")[0], parse_operation("-y,x,z")
    form = allowed("dielectric", look.ops, suited(together(look.ops, [turn])).direct.T)
    assert form.lines(turn)[0].split() == ["e22", "0", "0"]
    with pytest.raises(ValueError, match="deform the cell"):
        allowed("dielectric", look.ops, look.cell.direct.T).lines(turn)
    with pytest.raises(ValueError, match="no point group"):
        together(look.ops, [parse_operation("x,x+y,z")])


def test_domains_of_a_hexagonal_crystal():
    """An orthorhombic crystal in a hexagonal parent, by its three domains: they average to
    e11 = e22, and 60 degrees mix the two in the parts 1/4 and 3/4."""
    look, turn = find("C m c m")[0], _domain("1/2x-3/2y,1/2x+1/2y,z")
    frame = suited(together(look.ops, [turn])).direct.T
    assert frame[1, 1] / frame[0, 0] == pytest.approx(3**.5)
    assert len(together(look.ops, [turn])) == 24
    form = allowed("dielectric", look.ops, frame)
    assert form.lines(turn)[0].split()[0] == "1/4*e11+3/4*e22"
    e = np.diag([1.0, 2.0, 5.0]).ravel()
    D = form.kind.turned(turn, frame)
    assert np.allclose((e + D @ e + D @ D @ e) / 3, np.diag([1.5, 1.5, 5]).ravel())
    with pytest.raises(ValueError, match="an operation such as"):
        _domain("x,y")


def test_symbols_that_are_none():
    for text in ("", "foo", "[V2", "V)", "[V[V2]]", "V9"):
        with pytest.raises(ValueError):
            Kind(text)


def test_command(tmp_path, capsys):
    assert main(["tensor", "Pnma"]) == 0
    out = capsys.readouterr().out
    assert "time reversal belongs to the group" in out
    assert [r for r in out.splitlines() if r.startswith("  magnetoelectric")][0].split()[2] == "0"
    assert main(["tensor", "Cmm'm'", "magnetisation", "--domain=-y,x,z"]) == 0
    assert "M1" in capsys.readouterr().out
    assert main(["tensor", "Pnma", "foo"]) == 2
    path = tmp_path / "a.yaml"
    path.write_text("""
radiation: neutron
wavelength: 1.5
cell: [4.95, 4.95, 13.57, 90, 90, 120]
symmetry: R -3 c
atoms:
  - {label: Cr1, element: Cr, x: [0, 0, 0.3475], U: 0.005, ion: Cr3+}
  - {label: O1, element: O, x: [0.3058, 0, 0.25], U: 0.005}
""")
    assert main(["magnetic", str(path), "-k", "0", "0", "0", "--atoms", "Cr1"]) == 0
    rows = capsys.readouterr().out.splitlines()
    row = next(r for r in rows if "167.106" in r)
    assert "allows magnetoelectric" in row
    assert any("allows net moment" in r for r in rows)
