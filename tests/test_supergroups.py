"""Higher symmetry of a structure within a tolerance, and the subgroups that explain a pattern."""
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.project import Project, dump
from aperiodic.structure import Atom, Structure
from aperiodic.supergroups import Contents, primitive, supergroups
from aperiodic.symmetry import SuperspaceGroup

pytest.importorskip("spglib")
RUTILE = [("Ti", (0, 0, 0)), ("O", (0.305, 0.305, 0))]


def structure(cell, symbol, atoms, U=0.01):
    return Structure(Cell(*cell), SuperspaceGroup.from_symbol(symbol),
                     [Atom(f"{e}{i}", e, x, U) for i, (e, x) in enumerate(atoms, 1)])


def expanded(st, repeat=(1, 1, 1), rows=np.eye(3), noise=0.0, seed=0):
    """The same crystal in P 1, in other axes, the atoms displaced at random."""
    from aperiodic.rmc import cell_atoms
    rng, atoms, seen = np.random.default_rng(seed), [], []
    rows = np.diag(repeat) @ np.asarray(rows, float)
    direct = rows @ st.cell.direct
    n = np.arange(-4, 5)
    shifts = np.stack(np.meshgrid(n, n, n), -1).reshape(-1, 3)
    for i, _, x in cell_atoms(st):
        for y in (x + shifts) @ np.linalg.inv(rows):
            if ((y > -1e-6) & (y < 1 - 1e-6)).all():
                seen.append((st.atoms[i].element, y))
    for k, (e, y) in enumerate(seen, 1):
        d = rng.normal(size=3) * noise @ np.linalg.inv(direct)
        atoms.append(Atom(f"{e}{k}", e, y + d, 0.01))
    lengths = np.linalg.norm(direct, axis=1)
    angles = [np.degrees(np.arccos(direct[i] @ direct[j] / lengths[i] / lengths[j]))
              for i, j in ((1, 2), (0, 2), (0, 1))]
    return Structure(Cell(*lengths, *angles), SuperspaceGroup.from_symbol("P 1"), atoms)


def same_intensities(a, b, rows):
    """|F|^2 of a structure and of the averaged one in its own axes agree, per volume."""
    H = np.array([[1, 0, 1], [2, 1, 1], [0, 2, 2], [3, 1, 0], [1, 2, 3]])
    Ha = H @ np.linalg.inv(rows).T                      # indices follow the axes
    keep = abs(Ha - np.round(Ha)).max(axis=1) < 1e-6
    fa = abs(a.structure_factors(np.pad(np.round(Ha[keep]), ((0, 0), (0, 1))))[0])
    fb = abs(b.structure_factors(np.pad(H[keep], ((0, 0), (0, 1))))[0])
    assert keep.any()
    np.testing.assert_allclose(fa / a.cell.volume, fb / b.cell.volume, atol=1e-3)


@pytest.mark.parametrize("symbol, cell, atoms", [
    ("P 42/m n m", (4.594, 4.594, 2.959, 90, 90, 90), RUTILE),
    ("F d -3 m:2", (8.08, 8.08, 8.08, 90, 90, 90),
     [("Mg", (.125, .125, .125)), ("Al", (.5, .5, .5)), ("O", (.2624, .2624, .2624))]),
    ("R -3 c:H", (4.759, 4.759, 12.991, 90, 90, 120),
     [("Al", (0, 0, .3522)), ("O", (.3064, 0, .25))]),
    ("P 21/c", (7.1, 9.2, 5.6, 90, 104.0, 90), [("S", (.11, .22, .33)), ("O", (.4, .1, .15))]),
    ("I 41/a m d:2", (3.785, 3.785, 9.514, 90, 90, 90),
     [("Ti", (0, .75, .125)), ("O", (0, .25, .0816))]),
])
def test_the_group_is_found_again_from_atoms_in_P1(symbol, cell, atoms):
    st = structure(cell, symbol, atoms)
    small = primitive([op.v[:3] for op in st.group.operations
                       if (op.R3 == np.eye(3)).all()], st.cell.direct)
    found = supergroups(expanded(st, rows=small, noise=0.01), 0.1)
    best = found[0]
    assert best.highest and best.symbol == symbol.replace("P 21/c", "P 1 21/c 1")
    np.testing.assert_allclose(sorted(best.structure.cell.lengths), sorted(cell[:3]), rtol=1e-6)
    assert len(best.structure.atoms) == len(atoms)
    assert 0 < best.mean < 0.03 and best.shift < 0.06


def test_a_smaller_cell_with_more_rotations():
    st = structure((4.0, 4.0, 4.0, 90, 90, 90), "P m -3 m", [("Cs", (0, 0, 0)), ("Cl", (.5,) * 3)])
    found = supergroups(expanded(st, (2, 1, 3), noise=0.005), 0.05)
    best = found[0]
    assert best.number == 221 and best.highest and abs(best.cells - 1 / 6) < 1e-9
    assert sum(n.highest for n in found) == 1
    np.testing.assert_allclose(best.structure.cell.lengths, 4.0, rtol=1e-6)
    assert [len(v) for v in best.merged.values()] == [6, 6]


def test_only_groups_that_contain_the_present_one():
    st = structure((4.0, 4.0, 4.1, 90, 90, 90), "P 4 m m",
                   [("Ba", (0, 0, 0)), ("Ti", (.5, .5, .48)), ("O", (.5, .5, .02)),
                    ("O", (.5, 0, .52))])
    found = supergroups(st, 0.3, 0.03)
    assert [n.symbol for n in found] == ["P m -3 m", "P 4/m m m"]
    assert [len(n.structure.atoms) for n in found] == [3, 4]
    assert [n.highest for n in found] == [True, False]
    assert supergroups(st, 0.3, 0.005)[0].symbol == "P 4/m m m"
    assert not supergroups(st, 0.01)
    # Ti and O at +-0.02 of c about the middle, and half of the largest distance of two images
    assert found[1].shift == pytest.approx(0.02 * 4.1 * 1.2, rel=0.3)


def test_the_averaged_structure_scatters_alike_and_keeps_its_ellipsoids():
    U = (0.01, 0.02, 0.03, 0.004, 0.0, 0.0)
    low = Structure(Cell(5.0, 6.0, 7.0, 90, 90, 90), SuperspaceGroup.from_symbol("P 1 2 1"),
                    [Atom("Fe", "Fe", (0, 0, 0), 0.02), Atom("Sa", "S", (.2, .3, .4), U),
                     Atom("Sb", "S", (.2, -.3, .4), (0.01, 0.02, 0.03, -0.004, 0, 0))])
    (best,) = supergroups(low, 0.05)
    assert best.symbol == "P 1 2/m 1" and best.shift < 1e-6 and best.merged["Sa"] == ["Sa", "Sb"]
    same_intensities(low, best.structure, best.rows)


def test_occupancies_and_kinds_must_agree():
    atoms = [Atom("A", "Fe", (.1, .2, .3), 0.01, 1.0), Atom("B", "Fe", (-.1, -.2, -.3), 0.01, 0.7)]
    st = Structure(Cell(5, 6, 7, 95, 100, 105), SuperspaceGroup.from_symbol("P 1"), atoms)
    assert not supergroups(st)
    (found,) = supergroups(st, occupancy=0.5)
    assert found.symbol == "P -1" and found.structure.atoms[0].occ == pytest.approx(0.85)
    st.atoms[1].element = "Co"
    assert not supergroups(st, occupancy=0.5)


def test_every_atom_of_the_primitive_cell():
    st = structure((8.08,) * 3 + (90, 90, 90), "F d -3 m:2",
                   [("Mg", (.125,) * 3), ("Al", (.5,) * 3), ("O", (.2624,) * 3)])
    c = Contents(st)
    assert len(c.X) == 14
    assert abs(np.linalg.det(c.axes)) == pytest.approx(8.08**3 / 4)
    assert not supergroups(st)


def test_the_command_writes_projects(tmp_path, capsys):
    st = structure((4.594, 4.594, 2.959, 90, 90, 90), "P 42/m n m", RUTILE)
    low = expanded(st, noise=0.01)
    doc = {"cell": list(low.cell.parameters), "symmetry": "P 1", "radiation": "neutron",
           "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(), "U": 0.01}
                     for a in low.atoms]}
    dump(doc, tmp_path / "low.yaml")
    assert main(["symmetry", str(tmp_path / "low.yaml"), "--shift", "0.1", "--take", "1",
                 "-o", str(tmp_path / "out")]) in (0, None)
    text = capsys.readouterr().out
    assert "P 42/m n m" in text and "with" in text
    p = Project.load(tmp_path / "out" / "low_P42_mnm.yaml")
    assert p.doc["symmetry"] == "P 42/m n m" and len(p.structure.atoms) == 2
    assert p.structure.radiation == "neutron"
    assert main(["symmetry", str(tmp_path / "low.yaml"), "--shift", "0.0001"]) in (0, None)
    assert "no higher symmetry" in capsys.readouterr().out
    assert main(["symmetry", str(tmp_path / "low.yaml"), "--take", "99"]) == 2


def test_the_reflections_follow_the_axes(tmp_path):
    """An orthorhombic crystal described as P -1 with a and c exchanged; its own calculated
    intensities must fit the averaged structure too."""
    st = structure((7.0, 6.0, 5.0, 90, 90, 90), "P n m a", [("Fe", (.1, .25, .2)),
                                                            ("S", (.2, .55, .6))])
    low = expanded(st, rows=[[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    H = np.array([(h, k, m) for h in range(-3, 4) for k in range(-3, 4) for m in range(4)
                  if (h, k, m) != (0, 0, 0)])
    dump({"cell": list(low.cell.parameters), "symmetry": "P 1", "radiation": "xray",
          "wavelength": 0.71, "atoms": [{"label": a.label, "element": a.element,
                                         "x": a.x.tolist(), "U": 0.01} for a in low.atoms],
          "data": {"file": "d.hkl", "format": "shelx"}, "refine": {"scale": 1.0}},
         tmp_path / "x.yaml")
    same = Project.load(tmp_path / "x.yaml").structure
    F2 = abs(same.structure_factors(np.pad(H, ((0, 0), (0, 1))))[0])**2
    (tmp_path / "d.hkl").write_text("".join("%4d%4d%4d%8.1f%8.2f\n" % (*h, i, 1 + i / 100)
                                            for h, i in zip(H, F2)))
    assert main(["symmetry", str(tmp_path / "x.yaml"), "--take", "1", "-o",
                 str(tmp_path / "o")]) in (0, None)
    p = Project.load(tmp_path / "o" / "x_Pnma.yaml")
    assert len(p.structure.atoms) == 2
    data = p.reflections()[0]
    F = p.structure.structure_factors(data.H)[0]
    F2 = abs(F)**2
    k = (data.I * F2).sum() / (F2 @ F2)
    assert abs(data.I - k * F2).sum() < 1e-3 * abs(data.I).sum()


def test_subgroups_that_explain_the_lines(tmp_path, capsys):
    """Lines of a P n m a pattern: of the subgroups of I m m a with the cell of eight formula
    units only those without a forbidden line explain all of them."""
    from aperiodic.calibration import spacings
    cell = [8.48, 5.398, 6.958, 90, 90, 90]
    d = spacings(cell, "P n m a", 1.6)[1]
    x = 2 * np.degrees(np.arcsin(1.909 / 2 / d))
    grid = np.arange(10, 75, 0.05)
    y = 100 + sum(1000 * np.exp(-4 * np.log(2) * ((grid - v) / 0.2)**2) for v in x)
    np.savetxt(tmp_path / "d.xye", np.c_[grid, y, np.sqrt(y)])
    dump({"patterns": [{"file": "d.xye", "format": "xy", "radiation": "neutron",
                        "wavelength": 1.909, "background": 1,
                        "profile": {"U": 0, "V": 0, "W": 0.04, "X": 0, "Y": 0},
                        "lines": [{"x": float(v), "area": 200.0} for v in x if v < 74]}]},
         tmp_path / "li.yaml")
    dump({"cell": cell, "symmetry": "I m m a", "radiation": "neutron",
          "atoms": [{"label": "Pb", "element": "Pb", "x": [.25, .25, .25], "U": 0.02}]},
         tmp_path / "s.yaml")
    assert main(["transform", str(tmp_path / "s.yaml"), "--subgroups", "--index", "2", "--lines",
                 str(tmp_path / "li.yaml")]) in (0, None)
    out = capsys.readouterr().out
    many = sum(x < 74)
    assert f"{many} of {many} lines lie where" in out
    full = [row.split()[3] for row in out.splitlines() if f"{many} of " in row and "index" in row]
    assert "Pnma" in full and "Pmma" in full and len(full) < 4
