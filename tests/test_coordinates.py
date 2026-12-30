"""Structures from files of cells and atoms, against published distances and round trips."""
import gemmi
import numpy as np
import pytest
import yaml

from aperiodic import export
from aperiodic.__main__ import main
from aperiodic.coordinates import _group, convert
from aperiodic.project import structure_from
from aperiodic.structure import u_matrix

QUARTZ = """
      Quartz
      Levien L, Prewitt C T, Weidner D J

      CELL PARAMETERS:    4.9160   4.9160   5.4054   90.000   90.000  120.000
      SPACE GROUP: P3_221
      X-RAY WAVELENGTH:     1.541838
               ATOM        X         Y         Z     OCCUPANCY  ISO(B)
                Si    .46970    .00000    .66667     1.000      .470
                O     .41350    .26690    .78580     1.000      .960

                2-THETA      INTENSITY    D-SPACING   H   K   L   Multiplicity
                 20.87         21.85        4.2574    1   0   0         6
"""


def near(structure):
    """Element and distance of the nearest neighbours of each atom, by gemmi."""
    small = gemmi.SmallStructure()
    small.cell = gemmi.UnitCell(*structure.cell.parameters)
    x, kind = [], []
    for a in structure.atoms:
        for op in structure.group.operations:
            x.append(op.R3 @ a.x + op.v[:3])
            kind.append(a.element)
    out = {}
    steps = np.array(np.meshgrid(*[(-1, 0, 1)] * 3)).reshape(3, -1).T
    for a in structure.atoms:
        d = np.array(x) - a.x
        d = ((d - np.round(d))[:, None] + steps) @ structure.cell.direct
        r = np.round(np.linalg.norm(d, axis=2), 4)
        out[a.label] = sorted({(v, kind[i]) for i, row in enumerate(r) for v in row if v > .05})
    return out


def test_rruff(tmp_path):
    (tmp_path / "a.txt").write_text(QUARTZ)
    doc, notes = convert(tmp_path / "a.txt")
    assert doc["title"] == "Quartz" and not notes
    st = structure_from(doc)
    assert len(st.group.operations) == 6 and st.multiplicity(0) == 3
    assert st.atoms[0].x[2] == pytest.approx(2 / 3, abs=1e-6)
    assert st.atoms[0].U == pytest.approx(.47 / 8 / np.pi**2, abs=1e-6)
    # Levien, Prewitt & Weidner (1980), Am. Mineral. 65, 920: 1.605 and 1.614 A
    oxygens = [v for v, e in near(st)["Si1"] if e == "O"]
    assert oxygens[:2] == pytest.approx([1.605, 1.614], abs=1e-3)
    rich = r"{\rtf1\ansi " + QUARTZ.strip().replace("\n", "\\par\n") + "}"
    (tmp_path / "b.txt").write_text(rich)
    assert convert(tmp_path / "b.txt")[0]["atoms"] == doc["atoms"]
    (tmp_path / "c.txt").write_text(QUARTZ.replace("P3_221", "P9_9"))
    with pytest.raises(ValueError, match="unknown space group 'P9_9'"):
        convert(tmp_path / "c.txt")


@pytest.mark.parametrize("shift, choice", [(0, "1"), (-1 / 8, "2")])
def test_the_origin_is_the_one_that_makes_sense(tmp_path, shift, choice):
    text = "Spinel\nCELL PARAMETERS: 8.0806 8.0806 8.0806 90 90 90\nSPACE GROUP: Fd3m\n" \
        " ATOM X Y Z OCCUPANCY ISO(B)\n"
    for name, x in (("Mg", 0), ("Al", .625), ("O", .3876)):
        text += f" {name} " + 3 * f"{x + shift:.6f} " + "1.0 0.5\n"
    (tmp_path / "a.txt").write_text(text)
    doc, notes = convert(tmp_path / "a.txt")
    assert f"choice {choice}" in notes[0]
    assert near(structure_from(doc))["Al1"][0][0] == pytest.approx(1.924, abs=1e-3)


def test_symbols():
    at = [{"x": [.1, .23, .37]}]

    def operations(symbol, *angles):
        return _group(symbol, [7, 8, 9, *(angles or (90, 90, 90))], at, [])
    for name, number in (("I4_1/a", 88), ("P2_12_12_1", 19), ("Bb2_1m", 36), ("R-3c", 167),
                         ("Pn2_1a", 33), ("Pbnm", 62), ("P6_3/mmc", 194), ("Pa3", 205)):
        angles = (90, 90, 120) if number in (167, 194) else (90, 90, 90)
        ops = gemmi.GroupOps([gemmi.Op(v) for v in operations(name, *angles)])
        assert gemmi.find_spacegroup_by_ops(ops).number == number
    assert "-x,-y+1/2,z+1/2" in operations("P2_1/b", 90, 90, 95)
    assert "-x+1/2,y+1/2,-z" in operations("P2_1/a", 90, 95, 90)


def test_pdb_there_and_back(tmp_path):
    doc = {"cell": [7.1, 8.3, 11.9, 90, 103.2, 90], "symmetry": "P 21/c", "radiation": "xray",
           "wavelength": .71073, "atoms": [
               {"label": "Fe1", "element": "Fe", "x": [.123, .234, .345], "occ": .75,
                "U": [.011, .017, .023, .002, .004, -.003]},
               {"label": "C12", "element": "C", "x": [-.2, .6, .1], "U": .031}]}
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(doc))
    main(["export", str(tmp_path / "a.yaml"), "pdb"])
    main(["import-structure", str(tmp_path / "a_pdb.pdb"), str(tmp_path / "b.yaml"),
          "--radiation", "neutron"])
    new = yaml.safe_load((tmp_path / "b.yaml").read_text())
    assert new["radiation"] == "neutron"
    old, st = structure_from(doc), structure_from(new)
    assert {str(o) for o in st.group.operations} == {str(o) for o in old.group.operations}
    for a, b in zip(old.atoms, st.atoms):
        assert b.element == a.element and b.occ == pytest.approx(a.occ, abs=.006)
        assert np.linalg.norm((a.x - b.x) @ old.cell.direct) < 1.5e-3
        assert b.U == pytest.approx(a.U, abs=2e-4)
    # what gemmi makes of the tensor in the file is what the crystal has along any direction
    atom = gemmi.read_structure(str(tmp_path / "a_pdb.pdb"))[0][0][0][0]
    U = np.array(atom.aniso.as_mat33().tolist())
    D = old.cell.direct
    star = np.linalg.norm(np.linalg.inv(D), axis=0)
    assert D.T @ (u_matrix(old.atoms[0].U) * np.outer(star, star)) @ D == pytest.approx(
        U, abs=2e-4)


def test_xyz(tmp_path):
    (tmp_path / "a.xyz").write_text('2\nLattice="0 2.75 2.75 2.75 0 2.75 2.75 2.75 0"\n'
                                    "Na 0 0 0\nCl 2.75 0 0\n")
    doc, _ = convert(tmp_path / "a.xyz")
    assert doc["cell"] == pytest.approx([2.75 * 2**.5] * 3 + [60] * 3, abs=1e-5)
    assert near(structure_from(doc))["Na1"][0] == (2.75, "Cl")
    (tmp_path / "b.xyz").write_text("2\nsalt\nNa 0 0 0\nCl 2.75 0 0\n")
    with pytest.raises(ValueError, match="give --cell"):
        convert(tmp_path / "b.xyz")
    main(["import-structure", str(tmp_path / "b.xyz"), str(tmp_path / "b.yaml"), "--cell", "5.5",
          "--group", "F m -3 m"])
    st = structure_from(yaml.safe_load((tmp_path / "b.yaml").read_text()))
    assert [st.multiplicity(i) for i in range(2)] == [4, 4]


def test_a_box_is_laid_into_one_cell(tmp_path):
    rng, size = np.random.default_rng(3), np.array([6, 5, 4])
    cell, box = np.array([4.0, 5.0, 6.0]), gemmi.UnitCell(4, 5, 6, 90, 90, 90)
    spread, places = np.array([.05, .1, .15]), (("Ti", [0, 0, 0]), ("O", [.5, .5, .98]))
    lines, n = [], 0
    for k, (e, x) in enumerate(places):
        for at in np.ndindex(*size):
            n += 1
            f = (np.array(x) + at + rng.normal(0, spread) / cell) / size % 1
            lines.append(f"{n} {e} [1] " + " ".join(f"{v:.9f}" for v in f)
                         + f" {k + 1} " + " ".join(map(str, at)))
    head = "(Version 6f format configuration file)\nSupercell dimensions: 6 5 4\n" \
        "Cell (Ang/deg): 24 25 24 90 90 90\nAtoms:\n"
    (tmp_path / "a.rmc6f").write_text(head + "\n".join(lines) + "\n")
    doc, notes = convert(tmp_path / "a.rmc6f")
    assert doc["cell"] == [4, 5, 6, 90, 90, 90] and "240 atoms of 120 cells" in notes[0]
    assert box.volume == pytest.approx(np.prod(doc["cell"][:3]))
    for a, (e, x) in zip(doc["atoms"], places):
        d = np.array(a["x"]) - x
        assert a["element"] == e and a["occ"] == 1
        assert (abs(d - np.round(d)) * cell < 4 * spread / 120**.5).all()
        assert a["U"][:3] == pytest.approx(spread**2, rel=.45)
    assert len(convert(tmp_path / "a.rmc6f", whole=True)[0]["atoms"]) == 240


def test_what_is_no_structure(tmp_path):
    (tmp_path / "a.dat").write_text("1 2 3\n")
    with pytest.raises(ValueError, match="import-cif"):
        convert(tmp_path / "a.dat")
    with pytest.raises(ValueError, match="no modulated"):
        export.write_pdb(structure_from(
            {"cell": [5, 5, 5, 90, 90, 90], "symmetry": ["x1,x2,x3,x4"], "q": [.3, 0, 0],
             "atoms": [{"label": "C1", "element": "C", "x": [0, 0, 0]}]}), tmp_path / "a", "a")
