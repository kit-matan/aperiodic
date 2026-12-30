"""Torsion angles, planes and stacked rings against gemmi, a singular value decomposition, crystals of
known shape and sampled parameters."""
import json

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.export import write_shelx
from aperiodic.geometry import Geometry
from aperiodic.project import Project, dump, from_shelx, structure_from
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from aperiodic.tables import Tables, chains_of, normal, torsion, wanted

from test_geometry import modulated, random_covariance

CELL = (3.9, 11.0, 12.5, 92.0, 97.0, 88.0)
TURN = np.radians(35)                         # of the ring about the b axis, out of the plane b-c'


def ring():
    """A flat ring of six carbons tilted against a short a axis, and a bent tail that ends in O and N:
    P-1, with its atoms as listed in one molecule."""
    cell = Cell(*CELL)
    turned = np.array([[np.cos(TURN), 0, np.sin(TURN)], [0, 1, 0], [-np.sin(TURN), 0, np.cos(TURN)]])
    angle = np.radians(60 * np.arange(6))
    flat = 1.39 * np.column_stack([np.zeros(6), np.cos(angle), np.sin(angle)])
    tail = [[0, 2.89, 0], [1.1, 3.6, .55], [1.0, 4.9, 1.0]]
    xyz = (np.vstack([flat, tail]) @ turned.T + [3.5, 2.5, 9.5]) @ np.linalg.inv(cell.direct)
    names = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "O1", "N1"]
    return Structure(cell, SuperspaceGroup.from_symbol("P -1"), [
        Atom(n, n[0], x, .03) for n, x in zip(names, xyz)], "xray", 0.71)


def spots(t, *names):
    return [t.named(n) for n in names]


def test_torsion_angles_are_those_of_gemmi():
    gemmi = pytest.importorskip("gemmi")
    st = ring()
    t = Tables(Geometry(st))
    found = t.torsions()
    # around the ring 6, from the ring to C7 2, about C1-C7 2, and C1-C7-O1-N1
    assert len(found) == 6 + 2 + 2 + 1
    for chain, value in found:
        P = [gemmi.Position(*(t._at(s))) for s in chain]
        other = np.degrees(gemmi.calculate_dihedral(*P))
        assert (value[1][0] - other + 180) % 360 - 180 == pytest.approx(0, abs=1e-9)
    assert len({frozenset((c, c[::-1])) for c, _ in found}) == len(found)


def test_the_sign_of_a_torsion_angle():
    # seen from B (above) to C (below), D is a quarter turn clockwise from A
    A, B, C, D = [1, 0, 1], [0, 0, 1], [0, 0, 0], [0, -1, 0]
    assert torsion(np.array([A, B, C, D], float)) == pytest.approx(90)
    assert torsion(np.array([D, C, B, A], float)) == pytest.approx(90)       # from its other end
    assert torsion(-np.array([A, B, C, D], float)) == pytest.approx(-90)


def test_chains_through_a_centre_are_there_once():
    """C2-C1-C1'-C2' has a centre in its middle: 180 degrees, without an uncertainty."""
    cell = Cell(8, 9, 10, 90, 90, 90)
    x = np.array([[.7, .2, .1], [1.3, 1.4, .6]])
    st = Structure(cell, SuperspaceGroup.from_symbol("P -1"), [
        Atom(n, "C", v / cell.parameters[:3], .03) for n, v in zip(("C1", "C2"), x)], "xray", .71)
    t = Tables(Geometry(st, random_covariance(st)))
    (chain, value), = t.torsions()
    assert [t.label(s) for s in chain] == ["C2", "C1", "C1", "C2"]
    assert value[1] == (pytest.approx(180), pytest.approx(0, abs=1e-6))


@pytest.mark.parametrize("make, rows", [
    (ring, [("C2", "C1", "C7", "O1"), ("C1", "C7", "O1", "N1"), ("C1", "O1", "N1 2_666"),
            ("C1", "C4 2_666")]),
    (modulated, [("Fe1", "O1", "Fe1 1_655", "O1 1_655"), ("O1", "Fe1", "O1 1_455")])])
def test_uncertainties_are_the_scatter_of_sampled_structures(make, rows):
    st = make()
    V = random_covariance(st, 1, 5e-5)
    t = Tables(Geometry(st, V, steps=12))
    rows = [spots(t, *row) for row in rows]
    here = [t.measure(row) for row in rows]
    if make is ring:
        six, off = spots(t, "C1", "C2", "C3", "C4", "C5", "C6"), spots(t, "O1")
        here += [v for _, v in t.plane(six, off).rows] + [t.plane_angle(six, spots(t, "C1", "C7", "O1"))]
        stack, = t.stacks(reach=3.95)
        here += [stack.height, stack.shift, t.chiral_volume(0)[1]]
    mean = np.array([*st.cell.parameters, *st.q, *np.concatenate([a.get() for a in st.atoms])])
    drawn = []
    for p in np.random.default_rng(2).multivariate_normal(mean, V, 700, method="eigh"):
        other = make()
        other.cell, start = Cell(*p[:6]), 9
        for a in other.atoms:
            a.set(p[start:start + len(a.names)])
            start += len(a.names)
        u = Tables(Geometry(other, steps=12))
        new = [u.measure(row) for row in rows]
        if make is ring:
            new += [v for _, v in u.plane(six, off).rows] + [
                u.plane_angle(six, spots(t, "C1", "C7", "O1"))]
            s = u._stack(stack.first, stack.second)
            new += [s.height, s.shift, u.chiral_volume(0)[1]]
        drawn.append([v[1][0] for v in new])
    for k, (value, scatter) in enumerate(zip(here, np.std(drawn, axis=0))):
        assert value[1][1] == pytest.approx(scatter, rel=.12), k


def test_planes_are_those_of_a_singular_value_decomposition():
    st = ring()
    rng = np.random.default_rng(3)
    for a in st.atoms[:6]:
        a.x = a.x + rng.normal(0, .004, 3)
    t = Tables(Geometry(st))
    own = spots(t, "C1", "C2", "C3", "C4", "C5", "C6")
    plane = t.plane(own, spots(t, "O1"))
    P = np.array([a.x for a in st.atoms]) @ st.cell.direct
    middle = P[:6].mean(0)
    _, length, axes = np.linalg.svd(P[:6] - middle)
    away = (P[[0, 1, 2, 3, 4, 5, 7]] - middle) @ axes[2]
    away *= np.sign(away @ [v[1][0] for _, v in plane.rows])
    np.testing.assert_allclose([v[1][0] for _, v in plane.rows], away, atol=1e-9)
    assert plane.rms == pytest.approx(length[2] / np.sqrt(6))
    # the equation gives the same distances from fractional coordinates
    np.testing.assert_allclose([a.x @ plane.equation - plane.s for a in st.atoms[:6]], away[:6],
                               atol=1e-9)
    with pytest.raises(ValueError, match="on a line"):
        t.plane(spots(t, "C1", "C1 1_655", "C1 1_755"))


def test_stacked_rings_along_a_short_axis():
    st = ring()
    t = Tables(Geometry(st))
    six, = t.rings()
    assert sorted(t.label(s) for s in six) == ["C1", "C2", "C3", "C4", "C5", "C6"]
    by_a, = t.stacks(reach=3.95)
    assert t.code(by_a.second[0]) in ("1_655", "1_455")
    n = np.array([np.cos(TURN), 0, -np.sin(TURN)])           # normal of the ring before it was turned
    assert by_a.distance[1][0] == pytest.approx(3.9)
    assert by_a.angle[1] == (0, 0)
    height = abs(st.cell.direct[0] @ n)
    assert by_a.height[1][0] == pytest.approx(height, abs=1e-6)
    assert by_a.shift[1][0] == pytest.approx(np.sqrt(3.9**2 - height**2), abs=1e-6)


def test_the_block_of_a_project_is_checked():
    st = ring()
    for given, wrong in (({"torsion": "all"}, "has the keys"), ({"torsions": [["C1", "C2", "C3"]]}, "four"),
                         ({"torsions": "some"}, "list of chains"), ({"planes": [["C1"]]}, "a plane is"),
                         ({"planes": [{"atoms": ["C1", "C2"]}]}, "three atoms"),
                         ({"values": [["C1", "X9"]]}, "X9"), ({"values": [["C1"] * 5]}, "one atom"),
                         ({"values": ["C1"]}, "list of lists")):
        with pytest.raises(ValueError, match=wrong):
            wanted(st, given)
    t = Tables(Geometry(st))
    assert len(chains_of(t, [["C1", "C2", "C3", "C4", "C5", "C6"]])) == 3


TABLES = {"torsions": [["C2", "C1", "C7", "O1"]],
          "planes": [{"atoms": ["C1", "C2", "C3", "C4", "C5", "C6"], "with": ["O1"]},
                     {"atoms": ["C1", "C7", "O1"]}],
          "values": [["C1", "C4 2_666"], ["C1", "C7", "O1"], ["C1"], ["O1"]]}


@pytest.fixture
def job(tmp_path):
    st = ring()
    H = np.array([[h, k, l] for h in range(-3, 4) for k in range(-6, 7) for l in range(0, 8)
                  if (l, k, h) > (0, 0, 0)])
    doc = {"cell": list(CELL), "cell_esd": [.001, .002, .002, .01, .01, .01], "symmetry": "P -1",
           "wavelength": 0.71073, "tables": TABLES,
           "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(), "U": .03}
                     for a in st.atoms]}
    I = structure_from(doc).intensity(np.column_stack([H, 0 * H[:, 0]]))[0]
    rng = np.random.default_rng(5)
    with open(tmp_path / "a.hkl", "w") as fh:
        for h, i in zip(H, I / I.max() * 5000):
            s = 1 + .02 * i
            fh.write("%4d%4d%4d%8.2f%8.2f%4d\n" % (*h, i + rng.normal(0, s), s, 1))
        fh.write("   0   0   0    0.00    0.00   0\n")
    doc |= {"data": {"file": "a.hkl", "format": "shelx"}, "refine": {"fix": ["*.occ"]}}
    dump(doc, tmp_path / "job.yaml")
    assert main(["refine", str(tmp_path / "job.yaml"), "-o", str(tmp_path / "out")]) == 0
    return tmp_path / "out.yaml"


def test_the_cif_and_the_command(job, capsys):
    from gemmi import cif
    block = cif.read(str(job.with_suffix(".cif"))).sole_block()
    p = Project.load(job)
    assert p.doc["tables"] == TABLES
    row, = block.find(["_geom_torsion_atom_site_label_1", "_geom_torsion_atom_site_label_4",
                       "_geom_torsion"])
    t = Tables(Geometry(p.structure))
    assert (row[0], row[1]) == ("C2", "O1") and "(" in row[2]
    assert cif.as_number(row[2]) == pytest.approx(t.measure(spots(t, "C2", "C1", "C7", "O1"))[1][0], abs=.1)
    row, = block.find(["_geom_contact_atom_site_label_2", "_geom_contact_site_symmetry_2",
                       "_geom_contact_distance"])
    assert (row[0], row[1]) == ("C4", "2_666")
    text = cif.as_string(block.find_value("_geom_special_details"))
    assert text.count("plane ") >= 2 and "angle to the plane before" in text
    assert "chiral volume of C1" in text and "O1 has 2 neighbours" in text
    capsys.readouterr()
    assert main(["tables", str(job), "--json", "--of", "C1", "C7", "--plane", "C1", "C2", "C3", "C4",
                 "--off", "O1", "--rings", "4"]) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["planes"][0]["distances"][-1]["atom"] == "O1" and len(data["rings"]) == 1
    assert data["stacks"][0]["distance"]["value"] == pytest.approx(3.9)
    assert main(["tables", str(job), "--off", "O1"]) == 2


def test_from_shelxl_and_back(job):
    p = Project.load(job)
    write_shelx(p, job.with_name("s"))
    lines = job.with_name("s.ins").read_text().splitlines()
    assert "CONF C2 C1 C7 O1" in lines and "MPLA 6 C1 C2 C3 C4 C5 C6 O1" in lines
    assert "MPLA 3 C1 C7 O1" in lines and any(v.startswith("RTAB T1 C1 C4_$") for v in lines)
    assert from_shelx(job.with_name("s.ins"), job.with_name("s.hkl"))["tables"] == TABLES
    job.with_name("s.ins").write_text("\n".join(
        "CONF" if v.startswith("CONF") else "MPLA 6 C1 > C6 X7" if v.startswith("MPLA 3") else v
        for v in lines))
    notes = []
    again = from_shelx(job.with_name("s.ins"), job.with_name("s.hkl"), notes)["tables"]
    assert again["torsions"] == "all" and len(again["planes"]) == 1
    assert any("X7" in n for n in notes)


def test_the_normal_of_many_planes_at_once():
    P = np.random.default_rng(0).normal(size=(4, 5, 3))
    n, middle = normal(P)
    for k in range(4):
        one, centre = normal(P[k])
        np.testing.assert_allclose(abs(n[k] @ one), 1)
        np.testing.assert_allclose(middle[k], centre)
