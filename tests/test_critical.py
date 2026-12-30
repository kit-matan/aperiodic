"""Critical points against densities written down by hand, form factors, and topology."""
import gemmi
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.critical import StaticDensity, critical_points, morse
from aperiodic.multipole import BOHR, configuration
from aperiodic.project import dump, structure_from
from test_multipole import DEFORMATION, crystal


def cubic(a, group, *atoms):
    return structure_from({
        "cell": [a, a, a, 90, 90, 90], "radiation": "xray", "wavelength": .71073,
        "symmetry": [o.triplet() for o in gemmi.SpaceGroup(group).operations()],
        "atoms": [{"label": n, "element": n, "x": x, "U": .01, **more} for n, x, more in atoms]})


SLATER = {"valence": {"n": 0, "zeta": 2.0}, "Pv": 1.0}


def test_density_transforms_into_the_form_factor():
    """A numerical transform of the density in space against the tables the refinement uses."""
    st = crystal()
    x, w = np.polynomial.legendre.leggauss(24)
    phi = np.arange(48) * 2 * np.pi / 48
    u = np.array([[np.sqrt(1 - c * c) * np.cos(p), np.sqrt(1 - c * c) * np.sin(p), c]
                  for c in x for p in phi])
    weight = np.repeat(w, 48) * 2 * np.pi / 48
    r = np.geomspace(1e-4, 12, 1200)
    dr = np.gradient(np.log(r)) * r
    h = np.array([[0, 0, 1e-6], [.3, .1, .2], [0, .5, .4], [1, .1, -.3]])
    for i, atom in enumerate(st.atoms):
        m = atom.multipole
        m.orient(st, i)
        F = sum(b * a * a * np.exp(2j * np.pi * a * (h @ u.T)) @ (weight * m.density(a * u))
                for a, b in zip(r, dr))
        # the scattering factors of the refinement hold up to 0.01 more than Hartree-Fock
        assert np.allclose(F, m.factor(m.radial_parts(np.linalg.norm(h, axis=1) / 2), h)[0],
                           atol=0.012)
        assert F[0].real == pytest.approx(
            sum(configuration(m.symbol).values()) - m.electrons * (not m.radial) + m.Pv
            + (m.P[0] if len(m.P) else 0) - bool(m.radial), abs=3e-3)


def test_two_hydrogen_atoms():
    """Half way between two 1s densities: value, curvatures and energies by hand."""
    st = structure_from({
        "cell": [16, 15, 15, 90, 90, 90], "symmetry": ["x,y,z"], "radiation": "xray",
        "wavelength": .71073, "atoms": [
            {"label": f"H{k}", "element": "H", "x": [x, .5, .5], "U": .01, "multipole": SLATER}
            for k, x in ((1, 7.6 / 16), (2, 8.4 / 16))]})
    point, = critical_points(st)
    s = 0.4 / BOHR                              # exp(-2 s)/pi in atomic units
    rho = 2 * np.exp(-2 * s) / np.pi
    along, across = 4 * rho, -2 * rho / s
    assert point.atoms == ("H1", "H2") and point.multiplicity == 1
    assert np.allclose(point.x, .5, atol=1e-6)
    assert np.allclose(point.distances, .4, atol=1e-6)
    assert point.path == pytest.approx(.8, abs=1e-3)
    assert point.rho == pytest.approx(rho / BOHR**3, rel=1e-6)
    assert np.allclose(point.curvatures * BOHR**5, [across, across, along], rtol=2e-4)
    G, V = point.energies
    assert 2 * G + V == pytest.approx((along + 2 * across) / 4, rel=1e-3)      # the virial


def test_symmetry_turns_the_deformations():
    """The density has the symmetry of the space group, and that of a P1 copy of the crystal."""
    st = crystal()
    rho = StaticDensity(st)
    x = np.random.default_rng(3).random((40, 3))
    first = rho(x @ st.cell.direct)
    for op in st.group.operations:
        assert np.allclose(rho((x @ op.R3.T + op.v[:3]) @ st.cell.direct), first, rtol=1e-6)


@pytest.mark.parametrize("group,a,atoms,counts", [
    ("F d -3 m:2", 3.567, [("C", [.125] * 3, {})], {"bond": 16, "ring": 16, "cage": 8}),
    ("P m -3 m", 2.95, [("Cu", [0] * 3, {}), ("Zn", [.5] * 3, {})], None)])
def test_topology_of_a_crystal(group, a, atoms, counts):
    """Diamond has one bond point on each bond, a ring point in each six-ring and a cage."""
    st = cubic(a, group, *atoms)
    points = critical_points(st, True)
    assert morse(st, points) == 0
    if counts:
        found = {q.kind: q.multiplicity for q in points}
        assert len(points) == 3 and found == counts
        bond = points[0]
        assert np.allclose(bond.distances, 3.567 * 3**.5 / 8, atol=1e-5)
        assert abs(bond.ellipticity) < 1e-4                                    # a threefold axis


def test_an_octupole_moves_the_point():
    """An octupole of the zinc blende site that points along the bonds piles density on them."""
    group = "F -4 3 m"
    still, = [q for q in critical_points(cubic(3.567, group, ("C", [0] * 3, {}),
                                               ("C2", [.25] * 3, {"element": "C"})))
              if q.separation < 2]
    assert still.distances[0] == pytest.approx(still.distances[1], abs=1e-6)
    turned = cubic(3.567, group, ("C", [0] * 3, {"multipole": {
        "Pv": 4, "deformation": DEFORMATION, "P": {"32-": .3},
        "axes": {"z": [0, 0, 1], "x": [1, 0, 0]}}}), ("C2", [.25] * 3, {"element": "C"}))
    moved, = [q for q in critical_points(turned) if q.separation < 2]
    assert moved.rho > still.rho + .1


def test_command(tmp_path, capsys):
    st = crystal()
    path = tmp_path / "c.yaml"
    dump({
        "cell": [7, 8, 9, 90, 105, 90], "symmetry": ["-x,y+1/2,-z+1/2", "-x,-y,-z"],
        "radiation": "xray", "wavelength": .71073, "atoms": [
            {"label": a.label, "element": a.element, "x": a.x.tolist(), "U": .02}
            for a in st.atoms]}, path)
    assert main(["critical", str(path)]) == 0
    text = capsys.readouterr().out
    assert "free atoms side by side" in text and "C1 - O1" in text and "C1 - H1" in text
    rows = (tmp_path / "c_critical.txt").read_text().splitlines()
    assert len({r.count(";") for r in rows}) == 1
    path.write_text(path.read_text().replace("xray", "neutron"))
    assert main(["critical", str(path)]) != 0
