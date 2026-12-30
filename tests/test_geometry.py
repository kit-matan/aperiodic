"""Distances and angles against cctbx, sampled parameters and positions worked out by hand."""
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.geometry import Geometry, cell_covariance
from aperiodic.project import Project, from_shelx, structure_from
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

from test_maps import project                                             # noqa: F401


def random_covariance(st, seed=0, size=1e-4):
    """Correlated positions; the cell apart, as in a single-crystal refinement."""
    g = Geometry(st)
    moving = [k for k, n in enumerate(g.names) if k > 8 and not n.split(".")[1][0] in "oU"]
    rng = np.random.default_rng(seed)
    L = rng.normal(0, size, (len(moving), len(moving)))
    V = np.zeros((len(g.names),) * 2)
    V[np.ix_(moving, moving)] = L @ L.T
    V[:6, :6] = cell_covariance(st, [.001, .0015, .002, 0, .01, 0])
    return V


def plain():
    return Structure(Cell(6.1, 7.3, 8.2, 90, 104, 90), SuperspaceGroup.from_symbol("P 21/c"), [
        Atom("S1", "S", [.12, .21, .34], .02), Atom("O1", "O", [.31, .27, .29], .02),
        Atom("C1", "C", [.02, .02, .08], .025)], "xray", 0.71)


def test_distances_and_uncertainties_are_those_of_cctbx():
    pytest.importorskip("cctbx")
    from cctbx import geometry, sgtbx, uctbx
    from cctbx.array_family import flex
    st = plain()
    V = random_covariance(st)
    g = Geometry(st, V)
    cell = uctbx.unit_cell(st.cell.parameters)
    O = np.array(cell.orthogonalization_matrix()).reshape(3, 3)

    def packed(M):
        return flex.double([M[i, j] for i in range(len(M)) for j in range(i, len(M))])
    count = 0
    for i, atom in enumerate(st.atoms):
        for b in g.neighbours(i, 3.6):
            j, op = b.image.atom, st.group.operations[b.image.op]
            s = sgtbx.rt_mx(sgtbx.rot_mx([int(v) for v in op.R3.ravel()]), sgtbx.tr_vec(
                [int(round(12 * v)) for v in op.v[:3] + b.n], 12))
            if i == j:
                continue
            d = geometry.distance((cell.orthogonalize(tuple(atom.x)),
                                   cell.orthogonalize(s * tuple(st.atoms[j].x))))
            columns = [g.names.index(f"{a.label}.{c}") for a in (atom, st.atoms[j]) for c in "xyz"]
            T = np.kron(np.eye(2), O)
            variance = d.variance(packed(T @ V[np.ix_(columns, columns)] @ T.T),
                                  packed(V[:6, :6]), cell, s)
            (mean, esd) = b.distance[1]
            assert mean == pytest.approx(d.distance_model, abs=1e-12)
            assert esd == pytest.approx(np.sqrt(variance), rel=1e-6)
            count += 1
    assert count > 12


def modulated():
    return Structure(
        Cell(5.1, 6.3, 7.7, 90, 103, 90),
        SuperspaceGroup(["-x1,x2,-x3+1/2,x4+1/2", "-x1,-x2,-x3,-x4"], (0, 0.2871, 0)),
        [Atom("Fe1", "Fe", [.12, .23, .37], .012, disp=[[[.03, -.02, .02], [.01, .025, -.011]]]),
         Atom("O1", "O", [.41, .22, .24], .015, disp=[[[.02, .01, -.015], [-.008, .014, .01]]])],
        "xray", 0.71)


@pytest.mark.parametrize("make", [plain, modulated])
def test_uncertainties_are_the_scatter_of_sampled_structures(make):
    st = make()
    V = random_covariance(st, 1, 3e-5)
    g = Geometry(st, V, steps=20)
    bonds = g.neighbours(0, 3.4)[:3]
    names = g.names
    mean = np.array([*st.cell.parameters, *st.q, *np.concatenate([a.get() for a in st.atoms])])
    d, angle = [], []
    for p in np.random.default_rng(2).multivariate_normal(mean, V, 1500, method="eigh"):
        other = make()
        other.cell = Cell(*p[:6])
        start = 9
        for a in other.atoms:
            a.set(p[start:start + len(a.names)])
            start += len(a.names)
        assert start == len(names)
        h = Geometry(other, steps=20)
        new = [h._bond(b.home, b.image, b.n) for b in bonds]
        d.append([b.along for b in new])
        angle.append(h.angle(new[0], new[1])[1][0])
    d = np.array(d)
    for k, b in enumerate(bonds):
        assert np.std(d[:, k].mean(axis=1)) == pytest.approx(b.distance[1][1], rel=0.08)
        low = b.along.argmin()
        assert np.std(d[:, k, low]) == pytest.approx(b.distance[0][1], rel=0.08)
    assert np.std(angle) == pytest.approx(g.angle(bonds[0], bonds[1])[1][1], rel=0.08)


def test_modulated_distances_are_those_of_the_atoms_in_the_crystal():
    """Over many cells of the crystal at one t, an irrational q visits every phase."""
    st = modulated()
    g = Geometry(st, steps=400)
    b = g.neighbours(0, 2.3)[0]
    assert st.atoms[b.image.atom].label == "O1"
    op = st.group.operations[b.image.op]
    d = []
    for cell in range(1200):
        n = np.array([0, cell, 0])

        def where(atom, op, n):
            # the image under (R|v) of the atom at x0 has x4 = eps x4_0 + v4
            x = op.R3 @ atom.x + op.v[:3] + n
            x4 = op.R[3, 3] * (st.q @ x - op.v[3])
            s, c = atom.disp[0]
            u = s * np.sin(2 * np.pi * x4) + c * np.cos(2 * np.pi * x4)
            return x + op.R3 @ u
        r = (where(st.atoms[1], op, n + b.n)
             - where(st.atoms[0], st.group.operations[b.home.op], n)) @ st.cell.direct
        d.append(np.linalg.norm(r))
    assert (min(d), np.mean(d), max(d)) == pytest.approx([v for v, _ in b.distance], abs=2e-4)


def test_alternatives_are_not_neighbours():
    st = Structure(Cell(5.1, 6.3, 7.7), SuperspaceGroup([], (0, 0.2871, 0)), [
        Atom("O1", "O", [.1, .2, .3], .01, crenel=(0.25, 0.5)),
        Atom("O2", "O", [.2, .2, .3], .01, crenel=(0.75, 0.5)),
        Atom("P1", "P", [.1, .2, .5], .01)], "xray", 0.71)
    g = Geometry(st, steps=200)
    assert [st.atoms[b.image.atom].label for b in g.neighbours(0)] == ["P1"]
    first, second = g.neighbours(2)
    assert first.present.mean() == pytest.approx(0.5, abs=0.02)
    assert not (first.present & second.present)[g.t % 0.5 > 0.01].all()


def test_metals_and_symmetry_codes():
    st = structure_from({"cell": [5.64, 5.64, 5.64, 90, 90, 90], "symmetry": "F m -3 m",
                         "atoms": [{"label": "Na1", "element": "Na", "x": [0, 0, 0], "U": .01},
                                   {"label": "Cl1", "element": "Cl", "x": [.5, .5, .5],
                                    "U": .01}]})
    g = Geometry(st)
    bonds = g.neighbours(0)
    assert len(bonds) == 6 and all(b.distance[1][0] == pytest.approx(2.82) for b in bonds)
    assert sorted(round(g.angle(bonds[0], b)[1][0]) for b in bonds[1:]) == [90] * 4 + [180]
    for b in bonds:                          # the code gives back the position
        op, shift = g.symmetry_code(b).split("_")
        op = st.group.operations[int(op) - 1]
        n = np.array([int(c) - 5 for c in shift])
        r = (op.R3 @ st.atoms[1].x + op.v[:3] + n) @ st.cell.direct
        assert np.linalg.norm(r) == pytest.approx(2.82)


def test_cell_uncertainties_follow_the_lattice():
    st = Structure(Cell(5, 5, 9, 90, 90, 120), SuperspaceGroup.from_symbol("P 63/m m c"), [
        Atom("Fe1", "Fe", [1 / 3, 2 / 3, .25], .01)], "xray", 0.71)
    V = cell_covariance(st, [.002, .002, .003, 0, 0, 0])
    assert np.allclose(V[:2, :2], .002**2) and V[2, 2] == pytest.approx(.003**2)
    assert np.allclose(V[2, :2], 0) and np.allclose(V[3:], 0)


def test_cell_uncertainties_are_read_from_shelx(tmp_path):
    (tmp_path / "a.ins").write_text("""TITL a
CELL 0.71073 6.1 7.3 8.2 90 104 90
ZERR 4 0.001 0.002 0.003 0 0.02 0
LATT 1
SYMM -X, 0.5+Y, 0.5-Z
SFAC C
UNIT 4
WGHT 0.1
FVAR 1.0
C1 1 0.12 0.21 0.34 11.0 0.02
HKLF 4
END
""")
    doc = from_shelx(tmp_path / "a.ins", "a.hkl")
    assert doc["cell_esd"] == [.001, .002, .003, 0, .02, 0]
    assert structure_from(doc).atoms[0].label == "C1"


def test_distances_command_and_cif(project, capsys):                      # noqa: F811
    gemmi = pytest.importorskip("gemmi")
    pytest.importorskip("matplotlib")
    assert main(["refine", str(project)]) == 0
    refined = project.with_name("job_refined.yaml")
    block = gemmi.cif.read(str(project.with_name("job_refined.cif"))).sole_block()
    assert block.find_value("_cell_length_a") == "5.1000(10)"
    assert gemmi.cif.as_number(block.find_value("_refine_diff_density_max")) > 0
    st = Project.load(refined).structure
    want = Geometry(st).cif_loops()
    table = block.find(["_geom_bond_atom_site_label_1", "_geom_bond_distance_av",
                        "_geom_bond_distance_min", "_geom_bond_distance_max"])
    assert len(table) == len(want[0][1]) > 0
    for row, expected in zip(table, want[0][1]):
        av, low, high = (gemmi.cif.as_number(row[k]) for k in (1, 2, 3))
        assert low <= av <= high and av == pytest.approx(float(expected[3]), abs=2e-3)
        assert "(" in row[1]
    capsys.readouterr()
    assert main(["distances", str(refined), "--atom", "Fe1", "--max", "2.6", "--plot"]) == 0
    text = capsys.readouterr().out
    assert "mean, smallest and largest" in text and "O1" in text
    assert project.with_name("job_refined_Fe1_distances.png").exists()
