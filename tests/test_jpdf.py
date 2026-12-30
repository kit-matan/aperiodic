"""The probability density of the displacements, against its own integrals and moments, the
structure factors, and a sum by hand."""
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.jpdf import BOLTZMANN, Probability
from aperiodic.project import Project, dump

SILVER = {
    "cell": [6.1, 6.1, 7.3, 90, 90, 120],
    "symmetry": ["x,y,z", "-y,x-y,z+1/3", "-x+y,-x,z+2/3"],
    "radiation": "neutron",
    "atoms": [
        {"label": "Ag1", "element": "Ag", "x": [0.31, 0.12, 0.05], "occ": 0.8,
         "U": [0.05, 0.06, 0.045, 0.02, 0.005, -0.004],
         "anharmonic": {"C": [0.1, 0.05, -0.03, 0.06, 0.02, -0.04, 0.08, 0.03, -0.05, 0.02],
                        "D": [0.01] * 15}},
        {"label": "S1", "element": "S", "x": [0.7, 0.4, 0.2], "U": 0.02}]}


def structure(doc):
    return Project(doc).structure


def test_the_cell_holds_the_occupancies():
    st = structure(SILVER)
    v = Probability(st).physical((60, 60, 72))[:-1, :-1, :-1]
    assert v.mean() * st.cell.volume == pytest.approx(3 * (0.8 + 1), rel=1e-4)
    only = Probability(st, ["Ag1"]).physical((60, 60, 72))[:-1, :-1, :-1]
    assert only.mean() * st.cell.volume == pytest.approx(3 * 0.8, rel=1e-4)


def test_its_fourier_transform_is_the_structure_factor():
    """Weighted by the scattering lengths, the density gives the structure factors."""
    st = structure(SILVER)
    n = (60, 60, 72)
    H = np.array([[1, 0, 0], [2, 1, 3], [-3, 1, 2], [4, -2, 1], [0, 0, 6]])
    F = 0
    for a in st.atoms:
        v = Probability(st, [a.label]).physical(n)[:-1, :-1, :-1]
        transform = np.conj(np.fft.fftn(v)) * st.cell.volume / v.size   # exp(+2 pi i h.x)
        F = F + transform[tuple((H % n).T)] * b_of(st, a)
    assert np.allclose(F, st.structure_factors(H)[0], rtol=2e-4, atol=1e-3 * abs(F).max())


def b_of(st, atom):
    """The scattering length, from the structure factor 0 0 0 with only this atom occupied."""
    keep = [a.occ for a in st.atoms]
    try:
        for a in st.atoms:
            a.occ = float(a is atom)
        return st.structure_factors(np.zeros((1, 3), int))[0][0] / len(st.group.operations)
    finally:
        for a, occ in zip(st.atoms, keep):
            a.occ = occ


def test_points_and_grid_agree():
    m = Probability(structure(SILVER))
    grid = m.physical((40, 40, 48))
    where = np.random.default_rng(1).integers(0, [41, 41, 49], (80, 3))
    # the grid stops at the box of 6 sigma, the points at the ellipsoid
    assert np.allclose(m.at(where / [40, 40, 48]), grid[tuple(where.T)], atol=1e-7)


def test_a_harmonic_atom_is_a_normal_distribution():
    doc = {"cell": [8, 8, 8, 90, 90, 90], "symmetry": ["x,y,z"], "radiation": "neutron",
           "atoms": [{"label": "A", "element": "Cu", "x": [0.5, 0.5, 0.5], "U": 0.03}]}
    m = Probability(structure(doc))
    r = np.array([0, 0.1, 0.3])
    p = m.at(np.c_[0.5 + r / 8, 0.5 * np.ones((3, 2))])
    assert np.allclose(p, np.exp(-r**2 / 0.06) / (2 * np.pi * 0.03) ** 1.5)
    assert m.highest() == pytest.approx(p[0])
    # and its potential a parabola: kT r^2 / 2U
    V = Probability(structure(doc), temperature=300).at(np.c_[0.5 + r / 8, 0.5 * np.ones((3, 2))])
    assert np.allclose(V, BOLTZMANN * 300 * r**2 / 0.06, atol=1e-5)


def test_the_barrier_between_two_halves():
    """An atom split over two places 2d apart: the density between them is known."""
    d, U = 0.35, 0.04
    doc = {"cell": [8, 8, 8, 90, 90, 90], "symmetry": ["x,y,z"], "radiation": "neutron",
           "atoms": [{"label": n, "element": "Cu", "x": [0.5 + s * d / 8, 0.5, 0.5], "U": U,
                      "occ": 0.5} for n, s in (("A", -1), ("B", 1))]}
    m = Probability(structure(doc), temperature=100)
    s, V, stops = m.path([[0.5 - d / 8, .5, .5], [0.5 + d / 8, .5, .5]])
    x = np.linspace(-d, d, 20001)
    p = np.exp(-(x - d) ** 2 / 2 / U) + np.exp(-(x + d) ** 2 / 2 / U)
    assert V.max() == pytest.approx(BOLTZMANN * 100 * np.log(p.max() / p[10000]), abs=0.03)
    assert s[np.argmax(V)] == pytest.approx(d, abs=0.011) and stops[-1] == pytest.approx(2 * d)


def modulated():
    return {"cell": [5, 6, 7, 90, 100, 90], "q": [0.0, 0.0, 0.31],
            "symmetry": ["x,y,z,x4"], "radiation": "neutron",
            "atoms": [{"label": "A", "element": "Cu", "x": [0.2, 0.3, 0.4],
                       "U": [0.02, 0.03, 0.02, 0, 0, 0], "occ": 0.6,
                       "disp": [{"sin": [0.05, 0.02, 0.01], "cos": [0, 0.03, 0]}],
                       "U_mod": [{"sin": [0.004, 0, 0, 0, 0, 0], "cos": [0, 0.006, 0, 0, 0, 0]}],
                       "occ_mod": [{"sin": [0.2], "cos": [0.1]}]}]}


def test_a_modulated_atom_is_where_it_is_at_t():
    st = structure(modulated())
    for t in (0.0, 0.3):
        phase = 2 * np.pi * (0.31 * 0.4 + t)
        s, c = np.sin(phase), np.cos(phase)
        x = np.array([0.2, 0.3, 0.4]) + s * np.array([0.05, 0.02, 0.01]) + c * np.array([0, .03, 0])
        U = np.array([0.02 + 0.004 * s, 0.03 + 0.006 * c, 0.02])
        # the principal axes of a U of this kind in a monoclinic cell: use the determinant
        rec = st.cell.reciprocal_lengths
        frac = np.diag(U) * np.outer(rec, rec)
        p = (0.6 + 0.2 * s + 0.1 * c) / ((2 * np.pi) ** 1.5 * np.sqrt(np.linalg.det(frac))
                                         * st.cell.volume)
        assert Probability(st, t=t).at(x[None])[0] == pytest.approx(p)


@pytest.fixture
def project(tmp_path):
    path = tmp_path / "ag.yaml"
    dump(SILVER, path)
    return path


def test_the_command(project, tmp_path, capsys):
    out = tmp_path / "x"
    assert main(["probability", str(project), "--atoms", "Ag1", "--plane", "Ag1", "S1",
                 "Ag1:-y,x-y,z+1/3", "--map", str(tmp_path / "p.xsf"), "--grid", "0.3",
                 "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "of the density is negative" in text and "/A^3" in text
    assert (tmp_path / "x_probability_plane.png").stat().st_size > 5000
    assert "BEGIN_DATAGRID_3D_probability" in (tmp_path / "p.xsf").read_text()
    assert main(["probability", str(project), "--atoms", "Ag1", "--temperature", "300",
                 "--path", "Ag1", "S1", "Ag1:-y,x-y,z+1/3", "-o", str(out)]) == 0
    assert "the atom is never found" in capsys.readouterr().out


@pytest.mark.parametrize("more, message", [
    (["--atoms", "Au"], "no atom 'Au'"), (["--temperature", "-3"], "above zero"),
    (["--path", "Ag1"], "two or more"), (["--path", "Ag1", "Ag1"], "the same"),
    (["--plane", "Ag1", "S1", "0,x,1"], "nor an atom and an operation")])
def test_refusals(project, more, message, capsys):
    assert main(["probability", str(project), *more]) != 0
    assert message in capsys.readouterr().err


