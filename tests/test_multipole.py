"""The multipole model against densities that are written down and transformed on a grid."""
import sys
from pathlib import Path

import gemmi
import numpy as np
import pytest

from aperiodic import multipole
from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.commensurate import superstructure
from aperiodic.data import Reflections
from aperiodic.fourier import Map, crystal_amplitudes
from aperiodic.project import Project, dump, structure_from
from aperiodic.refine import Refinement
from aperiodic.scattering import scattering_factor
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import orbital_table  # noqa: E402

BOHR = 0.529177210903
# d_lm but for its size, in the order of multipole.NAMES
POLYNOMIALS = [
    lambda x, y, z: 1 + 0 * z,
    lambda x, y, z: z, lambda x, y, z: x, lambda x, y, z: y,
    lambda x, y, z: 3 * z**2 - 1, lambda x, y, z: x * z, lambda x, y, z: y * z,
    lambda x, y, z: x**2 - y**2, lambda x, y, z: x * y,
    lambda x, y, z: 5 * z**3 - 3 * z, lambda x, y, z: x * (5 * z**2 - 1),
    lambda x, y, z: y * (5 * z**2 - 1), lambda x, y, z: z * (x**2 - y**2),
    lambda x, y, z: x * y * z, lambda x, y, z: x**3 - 3 * x * y**2,
    lambda x, y, z: 3 * x**2 * y - y**3,
    lambda x, y, z: 35 * z**4 - 30 * z**2 + 3, lambda x, y, z: x * z * (7 * z**2 - 3),
    lambda x, y, z: y * z * (7 * z**2 - 3), lambda x, y, z: (x**2 - y**2) * (7 * z**2 - 1),
    lambda x, y, z: x * y * (7 * z**2 - 1), lambda x, y, z: z * (x**3 - 3 * x * y**2),
    lambda x, y, z: z * (3 * x**2 * y - y**3), lambda x, y, z: x**4 - 6 * x**2 * y**2 + y**4,
    lambda x, y, z: x * y * (x**2 - y**2)]
DEFORMATION = {"n": [1, 2, 2, 3, 4], "zeta": [2.4, 2.6, 2.8, 3.0, 3.2]}


def sphere(n):
    """Points and weights that integrate over directions."""
    z, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * np.pi / n
    s = np.sqrt(1 - z**2)[:, None]
    v = np.stack([s * np.cos(phi), s * np.sin(phi), z[:, None] + 0 * phi], axis=-1)
    return v.reshape(-1, 3), np.repeat(w * np.pi / n, 2 * n)


def crystal(**more):
    """Three atoms in P 21/c with everything the model has."""
    rng = np.random.default_rng(4)
    P = dict(zip((n[1:] for n in multipole.NAMES), rng.normal(0, .1, 25)))
    return structure_from({
        "cell": [7, 8, 9, 90, 105, 90], "symmetry": ["-x,y+1/2,-z+1/2", "-x,-y,-z"],
        "radiation": "xray", "wavelength": .71073, "atoms": [
            {"label": "C1", "element": "C", "x": [.1, .2, .3],
             "U": [.02, .03, .025, .001, .002, -.003], "multipole": {
                 "Pv": 4.2, "kappa": .95, "kappa1": .9, "deformation": DEFORMATION, "P": P,
                 "axes": {"x": "O1", "y": "H1"}}},
            {"label": "O1", "element": "O", "x": [.25, .2, .35], "U": .02,
             "multipole": {"Pv": 5.8, "kappa": 1.02}},
            {"label": "H1", "element": "H", "x": [.1, .35, .35], "U": .04, "multipole": {
                "valence": {"n": 0, "zeta": 2.3}, "Pv": .9, "kappa": 1.1,
                "deformation": {"n": [1, 1, 2], "zeta": 2.0}, "P": {"10": .2, "20": .1},
                "axes": {"z": "C1", "x": "O1"}, "symmetry": "cyl"}}], **more})


@pytest.mark.parametrize("l", range(5))
def test_form_factor_is_the_transform_of_the_density(l):
    """A hydrogen atom, whose 1s density is exp(-2r)/pi, with functions of one l."""
    first, last = l * l, (l + 1) ** 2
    P = {multipole.NAMES[k][1:]: .1 * (k - first + 1) for k in range(first, last)}
    atom = Atom("H1", "H", [0, 0, 0], .02, multipole={
        "Pv": .8, "kappa": 1.15, "kappa1": .9, "deformation": DEFORMATION, "P": P, "lmax": l,
        "axes": {"z": [0, 1, 0], "x": [1, 0, 1]}})
    st = Structure(Cell(5, 6, 5, 90, 90, 90), SuperspaceGroup([]), [atom], "xray", .71)
    v, w = sphere(24)
    x, y, z = np.array([[1, 0, 1], [1, 0, -1], [0, np.sqrt(2), 0]]) @ v.T / np.sqrt(2)
    zz, yy = z, y                                     # z along b, x along a + c, y = z x x
    angular = np.zeros(len(v))
    for k in range(first, last):
        d = POLYNOMIALS[k](x, yy, zz)
        fine, weight = sphere(500)
        size = weight @ abs(POLYNOMIALS[k](*fine.T))
        angular += P[multipole.NAMES[k][1:]] * d * (2 if l else 1) / size
    t, step = np.polynomial.legendre.leggauss(120)
    r, step = 15 * (t + 1), 15 * step                 # bohr
    n, zeta, k1 = DEFORMATION["n"][l], DEFORMATION["zeta"][l], .9
    radial = zeta ** (n + 3) / float(multipole.factorial(n + 2)) * (k1 * r) ** n * k1**3 \
        * np.exp(-zeta * k1 * r)
    sphere_part = .8 * 1.15**3 * np.exp(-2 * 1.15 * r) / np.pi
    density = sphere_part[:, None] + radial[:, None] * angular
    H = np.array([[1, 0, 0], [0, 1, 0], [2, -1, 1], [1, 3, -2], [0, 0, 4], [-3, 2, 5]])
    for h in H:
        q = h / [5, 6, 5]
        want = np.einsum("r,rv,v,rv", step * r**2, density, w,
                         np.exp(2j * np.pi * BOHR * r[:, None] * (v @ q)))
        warm = np.exp(-2 * np.pi**2 * .02 * (q @ q))
        got = st.structure_factors(np.r_[h, 0][None])[0][0] / warm
        dispersion = scattering_factor("H", np.zeros(1), "xray", .71)[0] - scattering_factor(
            "H", np.zeros(1))[0]
        assert got - dispersion == pytest.approx(want, abs=4e-5)


@pytest.mark.parametrize("symbol, energy", [("He", -2.861680), ("Ne", -128.547098),
                                            ("Ar", -526.817513)])
def test_orbitals_reach_the_hartree_fock_limit(symbol, energy):
    Z = orbital_table.SYMBOLS.index(symbol) + 1
    shells = orbital_table.configuration(symbol)
    assert shells == multipole.configuration(symbol)
    atom = orbital_table.RadialAtom(Z, shells).solve()
    assert atom.energy == pytest.approx(energy, rel=5e-5)
    s = np.array([.1, .37, .9])
    for name, f in zip(shells, atom.form_factors(s)):
        spline = multipole.CubicSpline(multipole._table()["stol"], multipole.orbitals(symbol)[name])
        assert np.allclose(spline(s), f, atol=2e-4)


def test_every_configuration_is_that_of_the_table():
    for symbol in orbital_table.SYMBOLS:
        assert multipole.configuration(symbol) == orbital_table.configuration(symbol)
        assert set(multipole.orbitals(symbol)) == set(multipole.configuration(symbol))


@pytest.mark.parametrize("element, valence", [("C", None), ("Fe", {"4s": 2, "3d": 6}), ("I", None)])
def test_a_neutral_spherical_atom_scatters_as_before(element, valence):
    H = np.array([[0, 0, 0, 0], [1, 2, 3, 0], [6, 0, -8, 0], [9, 9, 9, 0]])
    F = [Structure(Cell(7, 8, 9, 90, 90, 90), SuperspaceGroup([]),
                   [Atom("M", element, [.1, .2, .3], .01, multipole=m)], "xray", .71)
         .structure_factors(H)[0] for m in (None, {"valence": valence} if valence else {})]
    assert np.allclose(*F, atol=1e-9 * abs(F[0]).max())


def test_derivatives():
    st = crystal()
    H = np.random.default_rng(0).integers(-8, 9, (40, 4)) * [1, 1, 1, 0]
    D = st.structure_factors(H, True)[2]
    p = st.get()

    def F(q):
        for a in st.atoms:
            a.set(q[:len(a.names)])
            q = q[len(a.names):]
        return st.structure_factors(H)[0]
    for k in range(len(p)):
        step = np.eye(len(p))[k] * 1e-5
        slope = (F(p + step) - F(p - step)) / 2e-5
        assert abs(slope - D[:, k]).max() < 1e-5 * max(abs(D[:, k]).max(), 1e-3), st.names[k]


@pytest.mark.parametrize("symbol, axis, order, improper", [
    ("3", (0, 0, 1), 3, False), ("mm2", (1, 0, 0), 2, True), ("-43m", (1, 1, 1), 3, False),
    ("-62m", (0, 0, 1), 6, True), ("cyl", (0, 0, 1), 17, False), ("4/mmm", (1, 1, 0), 2, False)])
def test_point_groups_of_the_local_axes(symbol, axis, order, improper):
    """What is left does not change under an element of the group; also one not a generator."""
    P = multipole.projector(symbol, 4) @ np.random.default_rng(1).normal(size=25)
    assert abs(P[1:]).max() > .05
    v, _ = sphere(8)
    turned = v @ multipole._about(axis, order, improper)
    rho = np.stack([d(*v.T) for d in POLYNOMIALS], axis=1)
    A = multipole.angular(v, 4)
    scale = [(A[:, k] @ rho[:, k]) / (rho[:, k] @ rho[:, k]) for k in range(25)]
    assert np.allclose(A, rho * scale)                 # the polynomials, all of them positive
    assert min(scale) > 0
    assert np.allclose(A @ P, multipole.angular(turned, 4) @ P)


def test_how_many_functions_each_point_group_allows():
    count = {g: round(np.trace(multipole.projector(g, 4))) for g in multipole.GENERATORS}
    # the number of times the trivial representation is in l = 0..4
    assert {g: count[g] for g in ("1", "-1", "m", "mm2", "cyl", "-43m", "m-3m", "3m", "4")} == {
        "1": 25, "-1": 15, "m": 15, "mm2": 9, "cyl": 5, "-43m": 3, "m-3m": 2, "3m": 7, "4": 7}


def test_images_and_site_symmetry():
    """The intensity of equivalent reflections, and an atom on a mirror plane written out."""
    st = crystal()
    H = np.array([[1, 2, 3, 0], [4, -1, 2, 0], [-3, 5, 1, 0]])
    F = st.structure_factors(H)[0]
    for R in (np.diag([-1, 1, -1, 1]), -np.eye(4, dtype=int)):
        assert np.allclose(abs(st.structure_factors(H @ R)[0]), abs(F))
    mp = {"P": {"10": .1, "11+": .2, "11-": .15, "21-": .1, "33+": .1, "42-": .1}, "Pv": 3.9,
          "deformation": DEFORMATION, "axes": {"x": [1, 0, 0], "y": [0, 0, 1]}}   # z along -b
    cell = Cell(5, 6, 7, 90, 100, 90)
    on = Structure(cell, SuperspaceGroup(["x,-y,z"]), [Atom("C1", "C", [0, 0, 0], .02,
                                                            multipole=mp)], "xray", .71)
    kept = dict(zip(on.atoms[0].multipole.names[3:], on.atoms[0].multipole.P))
    assert kept["P10"] == pytest.approx(0, abs=1e-12) and kept["P21-"] == pytest.approx(
        0, abs=1e-12)
    assert kept["P11+"] == pytest.approx(.2) and kept["P42-"] == pytest.approx(.1)
    free = Structure(cell, SuperspaceGroup([]), [Atom("C1", "C", [0, 0, 0], .02, multipole={
        **mp, "P": {"11+": .2, "11-": .15, "33+": .1, "42-": .1}})], "xray", .71)
    assert np.allclose(on.structure_factors(H)[0], free.structure_factors(H)[0])


def test_refinement_keeps_the_crystal_neutral():
    truth = crystal()
    H = np.array([[h, k, l, 0] for h in range(-9, 10) for k in range(11) for l in range(12)
                  if (h, k, l) > (0, 0, 0)])
    H = H[(truth.cell.stol(H[:, :3]) < .75) & ~truth.group.absent(H)]
    I = truth.intensity(H)[0]
    data = Reflections(H, I, .01 * I + .01, np.ones(len(H), int))
    st = crystal()
    names = st.names
    r = Refinement(st, data, scale=1.0, fix=["*.occ", "C1.P00", "H1.P00", "*.kappa1"])
    start = r.structure.get().copy()
    for a in st.atoms:                                 # 0.1 electrons from O1 to C1
        m = a.multipole
        m.kappa *= 1.02
        if len(m.P) > 9:
            m.P[1:] *= .8
        m.Pv += {"C1": .1, "O1": -.1}.get(a.label, 0)
    total = sum(a.multipole.charge for a in st.atoms)
    result = r.refine(cycles=20)
    assert result.R1 < 1e-9
    assert sum(a.multipole.charge for a in st.atoms) == pytest.approx(total, abs=1e-9)
    assert np.allclose(st.get(), start, atol=2e-3), [
        n for n, a, b in zip(names, st.get(), start) if abs(a - b) > 2e-3]
    # positions and U, Pv and kappa, functions; the scale; less one for neutrality
    assert result.n_parameters == (9 + 2 + 24) + (4 + 2) + (4 + 2 + 2) + 1 - 1


def test_project_and_deformation_map(tmp_path, capsys):
    st = crystal()
    H = np.array([[h, k, l, 0] for h in range(-9, 10) for k in range(11) for l in range(12)
                  if (h, k, l) > (0, 0, 0)])
    H = H[(st.cell.stol(H[:, :3]) < .7) & ~st.group.absent(H)]
    I = st.intensity(H)[0]
    np.savetxt(tmp_path / "a.hkl", np.column_stack([H[:, :3], I, .01 * I + .01]),
               fmt="%d %d %d %.6f %.6f")
    atoms = [{"label": a.label, "element": a.element, "x": a.x.tolist(),
              "U": a.U.tolist() if not a.isotropic else float(a.U[0]),
              "multipole": {"valence": m.valence, "Pv": m.Pv, "kappa": m.kappa,
                            **({"kappa1": m.kappa1, "axes": m.axes, "symmetry": m.symmetry,
                                "deformation": {"n": m.n, "zeta": m.zeta},
                                "P": {n[1:]: float(v) for n, v in zip(m.names[3:], m.P)}}
                               if len(m.P) else {})}} for a in st.atoms for m in [a.multipole]]
    dump({"cell": [7, 8, 9, 90, 105, 90], "symmetry": ["-x,y+1/2,-z+1/2", "-x,-y,-z"],
          "radiation": "xray", "wavelength": .71073, "atoms": atoms,
          "data": {"file": "a.hkl", "format": "hkl"},
          "refine": {"scale": 1.0, "fix": ["*.occ", "*.P00", "*.kappa1"]}}, tmp_path / "a.yaml")
    assert main(["refine", str(tmp_path / "a.yaml"), "--cycles", "4"]) == 0
    said = capsys.readouterr().out
    assert "charges: C1 " in said and "multipoles, charge" in said
    again = Project.load(tmp_path / "a_refined.yaml")
    assert np.allclose(again.structure.get(), st.get(), atol=1e-3)
    table = gemmi.cif.read(str(tmp_path / "a_refined.cif")).sole_block().find(
        "_aperiodic_multipole_parameter_", ["label", "name", "value"])
    listed = {(row[0], row[1]): gemmi.cif.as_number(row[2]) for row in table}
    assert len(listed) == 28 + 2 + 12 and listed["O1", "kappa"] == pytest.approx(1.02, abs=1e-4)
    # the map of the multipoles alone: what they add to spherical atoms
    r = Refinement(st, Reflections(H, I, .01 * I + .01, np.ones(len(H), int)), scale=1.0)
    A = crystal_amplitudes(r)
    whole = Map(st, A, "calculated")
    spherical = {a["label"]: dict(a, multipole=None) for a in atoms}
    plain = Map(structure_from({"cell": [7, 8, 9, 90, 105, 90], "symmetry": [
        "-x,y+1/2,-z+1/2", "-x,-y,-z"], "radiation": "xray", "wavelength": .71073,
        "atoms": [{k: v for k, v in a.items() if v is not None} for a in spherical.values()]}),
        A, "calculated")
    x = np.random.default_rng(3).random((20, 4))
    assert np.allclose(Map(st, A, "deformation").at(x), whole.at(x) - plain.at(x), atol=1e-3)


@pytest.mark.parametrize("change, message", [
    ({"valence": {"4f": 1}}, "has the shells"), ({"valence": {"2p": 5}}, "more electrons"),
    ({"P": {"13+": 1}}, "no population"), ({"P": {"20": .1}}, "gives two of"),
    ({"P": {"20": .1}, "axes": {"x": "O1", "y": "O1"}, "deformation": DEFORMATION}, "two direc"),
    ({"P": {"20": .1}, "axes": {"x": "O1", "y": "H1"}}, "needs n and zeta"),
    ({"P": {"11+": .1}, "axes": {"z": "O1", "y": "H1"}, "deformation": DEFORMATION,
      "symmetry": "cyl"}, "forbids"), ({"symmetry": "4", "Pv": 4}, "need P or lmax"),
    ({"P": {"20": .1}, "axes": {"x": "O1", "y": "H1"}, "deformation": DEFORMATION,
      "symmetry": "5"}, "unknown point group"), ({"kapa": 1}, "kapa")])
def test_mistakes_are_errors(change, message):
    atoms = [{"label": "C1", "element": "C", "x": [.1, .2, .3], "U": .02, "multipole": change},
             {"label": "O1", "element": "O", "x": [.25, .2, .35], "U": .02},
             {"label": "H1", "element": "H", "x": [.1, .35, .35], "U": .02}]
    with pytest.raises(ValueError, match=message):
        structure_from({"cell": [7, 8, 9, 90, 105, 90], "symmetry": [], "atoms": atoms})


def test_what_multipoles_do_not_go_with():
    atom = {"label": "C1", "element": "C", "x": [.1, .2, .3], "U": .02, "multipole": {}}
    doc = {"cell": [7, 8, 9, 90, 105, 90], "symmetry": [], "atoms": [atom]}
    with pytest.raises(ValueError, match="for X-rays"):
        structure_from({**doc, "radiation": "neutron"})
    with pytest.raises(ValueError, match="magnetic atom cannot"):
        structure_from({**doc, "radiation": "neutron", "atoms": [
            {**atom, "element": "Fe", "ion": "Fe3", "moment": [0, 0, 1]}]})
    locked = structure_from({**doc, "q": [0, .5, 0], "commensurate": {"t0": 0, "supercell": [
        [1, 0, 0], [0, 2, 0], [0, 0, 1]]}})
    with pytest.raises(ValueError, match="not supported"):
        superstructure(locked)
