"""Structures with two or three modulation vectors, against sums that do not share the code.

With rational q the structure is an ordinary superstructure (see test_superspace.py): the plain
sum over the atoms of N cells is the sum over all (h, m) that fall on the same point Q,

    1/N sum_atoms f exp(2 pi i Q.r) = sum F(h, m) exp(-2 pi i m.t0)
"""
import itertools

import numpy as np
import pytest
from scipy.special import jv

from aperiodic import cif
from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate, write_free
from aperiodic.geometry import Geometry
from aperiodic.jana import convert
from aperiodic.pattern import Pattern
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.project import Project, dump, structure_from
from aperiodic.scattering import MAGNETIC_LENGTH, magnetic_form_factor, scattering_factor
from aperiodic.structure import Atom, Structure, u_matrix
from aperiodic.symmetry import SuperspaceGroup
from test_jana import FE, atom, numbers, reflections, write

FOUR = [[1, 0], [0, 1], [1, 1], [-1, 1]]
MONOCLINIC, TETRAGONAL = Cell(5.1, 6.3, 7.7, 90, 103, 90), Cell(6.1, 6.1, 5.2)
# cell, generators, q as numerators over N, N, waves
GROUPS = {
    "P1": (Cell(5.1, 6.3, 7.7, 81, 103, 95), [], [[1, 0, 0], [0, 2, 0]], (3, 5, 1),
           [[1, 0], [0, 1], [2, -1]]),
    # the twofold turns one vector and leaves the other, with a shift along x5, and turns time
    "P2'(a0g)(0b0)": (MONOCLINIC, ["-x1,x2,-x3,-x4,x5+1/2,-1"], [[1, 0, 1], [0, 2, 0]], (3, 5, 2),
                      [[1, 0], [0, 1], [1, 1], [1, -1]]),
    # the vectors turn into each other, as in melilite
    "P-4(aa0)(-aa0)": (TETRAGONAL, ["x2,-x1,-x3,x5,-x4"], [[2, 2, 0], [-2, 2, 0]], (7, 7, 1),
                       FOUR),
}
IRRATIONAL = {"P1": [[.3123, 0, 0], [.04, .4142, .1]], "P2'(a0g)(0b0)": [[.3, 0, .47], [0, .4142, 0]],
              "P-4(aa0)(-aa0)": [[.2782, .2782, 0], [-.2782, .2782, 0]]}


def made(name, rational=True, radiation="neutron", magnetic=True, grid=None):
    cell, gens, q, N, waves = GROUPS[name]
    group = SuperspaceGroup(gens, np.array(q) / N if rational else IRRATIONAL[name], waves=waves)
    rng, n = np.random.default_rng(4), len(waves)
    extra = dict(ion="Fe3+", moment=[1, 2, -.5], moment_mod=rng.normal(0, 1, (n, 2, 3)))
    atoms = [Atom("Fe1", "Fe", [.12, .23, .37], [.012, .015, .011, .002, -.001, .003], occ=.9,
                  disp=rng.normal(0, .008, (n, 2, 3)), U_mod=rng.normal(0, .002, (n, 2, 6)),
                  occ_mod=[[.05, -.03]] * n, **extra if magnetic else {}),
             Atom("O1", "O", [0, 0, 0], .01, disp=rng.normal(0, .01, (n, 2, 3)))]
    return Structure(cell, group, atoms, radiation, 1.5, grid=grid)


def series(h, waves, x):
    phase = 2 * np.pi * np.array(waves[:len(h)]) @ x
    return np.sin(phase) @ h[:, 0] + np.cos(phase) @ h[:, 1]


def supercell_sum(st, waves, Q, N, t0):
    k = st.cell.cartesian_q(Q)
    s = .5 * np.linalg.norm(k)
    A, rec = st.cell.direct, np.diag(st.cell.reciprocal_lengths)
    FN, FM = 0j, np.zeros(3, complex)
    for a in st.atoms:
        seen = set()
        for op in st.group.operations:
            centre = op.R3 @ a.x + op.v[:3]
            for L in itertools.product(*(range(n) for n in N)):
                average = centre - np.floor(centre + 1e-6) + L
                key = tuple(np.round(average, 5))
                if key in seen:
                    continue
                seen.add(key)
                point = np.append(average, st.group.vectors @ average + t0)
                x = np.linalg.solve(op.R, point - op.v)[3:]         # in the atom of the list
                r = average + op.R3 @ series(a.disp, waves, x)
                U = a.U[0] if a.isotropic else a.U + series(a.U_mod, waves, x)
                g = np.asarray(Q) @ op.R3
                B = 4 * s * s * U if a.isotropic else g @ rec @ u_matrix(U) @ rec @ g
                e = np.exp(-2 * np.pi**2 * B + 2j * np.pi * np.dot(Q, r))
                e *= a.occ + (series(a.occ_mod, waves, x)[0] if len(a.occ_mod) else 0)
                FN += e * scattering_factor(a.element, s, st.radiation, st.wavelength,
                                            a.dispersion)
                if a.magnetic:
                    m = a.moment + series(a.moment_mod, waves, x)
                    m = (m / st.cell.lengths) @ op.R3.T * op.det * op.time @ A
                    FM += MAGNETIC_LENGTH * magnetic_form_factor(a.ion, s, a.g) * e * m
    khat = k / np.linalg.norm(k)
    return FN / np.prod(N), (FM - khat * (khat @ FM)) / np.prod(N)


@pytest.mark.parametrize("radiation", ["neutron", "xray"])
@pytest.mark.parametrize("name", GROUPS)
def test_commensurate_structure_is_its_supercell(name, radiation):
    *_, q, N, waves = GROUPS[name]
    st = made(name, radiation=radiation, magnetic=radiation == "neutron")
    t0 = np.array([.0137, .271])
    m = np.array(list(itertools.product(range(-14, 15), repeat=2)))
    seen = 0
    for h in np.random.default_rng(1).integers(-8, 9, (25, 3)):
        Q = h / np.array(N)
        if not h.any() or st.cell.stol(Q) > .4:
            continue
        rest = h - m @ np.array(q)                          # in units of 1/N
        fits = (rest % N == 0).all(axis=1)
        H = np.column_stack([rest[fits] // N, m[fits]])
        F, M, _, _ = st.structure_factors(H)
        phase = np.exp(-2j * np.pi * H[:, 3:] @ t0)
        want, wanted = supercell_sum(st, waves, Q, N, t0)
        assert abs((F * phase).sum() - want) < 1e-6
        if M is not None:
            assert abs(phase @ M - wanted).max() < 1e-6
        seen += abs(want) > .1
    assert seen > 5


@pytest.mark.parametrize("d", [2, 3])
def test_displacements_give_products_of_bessel_functions(d):
    """One harmonic of each vector: F_m = f prod_j J(-m_j, 2 pi Q.A_j), and a wave of their
    sum couples them: the sum over its order k of J(-k) prod_j J(-m_j + k)."""
    q = np.array([[.1234, 0, .311], [0, .271, .05], [.41, .1, 0]])[:d]
    A = np.array([[.03, -.02, .05], [.01, .04, -.03], [-.02, .02, .02]])[:d]
    both = np.array([.02, .01, -.03])
    rng = np.random.default_rng(0)
    H = np.column_stack([rng.integers(-3, 4, (25, 3)), rng.integers(-2, 3, (25, d))])
    z = 2 * np.pi * (H[:, :3] + H[:, 3:] @ q) @ A.T
    waves = np.vstack([np.eye(d, dtype=int), np.ones(d, int)])
    for mixed in (False, True):
        amplitudes = [*A, both][:d + mixed]
        st = Structure(Cell(5.1, 6.3, 7.7, 81, 103, 95), SuperspaceGroup([], q, waves=waves),
                       [Atom("O1", "O", [0, 0, 0], 0., disp=[[a, [0, 0, 0]] for a in amplitudes])],
                       "neutron")
        F = st.structure_factors(H)[0] / scattering_factor("O", 0., "neutron")
        if mixed:
            w = 2 * np.pi * (H[:, :3] + H[:, 3:] @ q) @ both
            want = sum(jv(k, w) * np.prod(jv(-H[:, 3:] - k, z), axis=1) for k in range(-12, 13))
        else:
            want = np.prod(jv(-H[:, 3:], z), axis=1)
        assert np.allclose(F, want, atol=1e-8)


@pytest.mark.parametrize("name", GROUPS)
def test_intensities_obey_the_symmetry(name):
    st = made(name, rational=False)
    H = np.random.default_rng(0).integers(-3, 4, (60, 5))
    I = st.intensity(H)[0]
    for op in st.group.operations:
        assert np.allclose(st.intensity(H @ op.R)[0], I, atol=1e-7 * I.max())
    # an index and its equivalents are listed once, and stand for all
    unique, count = generate(st, .2, 1, multiplicity=True)
    everything = generate(Structure(st.cell, SuperspaceGroup([], st.q), [], "neutron"), .2, 1,
                          friedel=False)
    assert count.sum() + st.absent(everything).sum() == len(everything)


@pytest.mark.parametrize("name", GROUPS)
def test_derivatives(name):
    st = made(name, rational=False)
    H = np.random.default_rng(3).integers(-3, 4, (8, 5))
    G = st.intensity(H, True)[1]
    p, h = st.get(), 1e-6
    st.symmetrise = lambda i: None
    for k, label in enumerate(st.names):
        I = []
        for sign in (1, -1):
            other = p.copy()
            other[k] += sign * h
            st.set(other)
            I.append(st.intensity(H)[0])
        assert np.allclose((I[0] - I[1]) / (2 * h), G[:, k], atol=2e-6 * (1 + abs(G[:, k]).max())), \
            label


def test_what_symmetry_leaves_free():
    """An atom on the -4 axis: the waves of x4 and x5 are one wave, turned."""
    st = made("P-4(aa0)(-aa0)")
    a = st.atoms[1]
    op = next(op for op in st.group.operations if (op.R3 == [[0, 1, 0], [-1, 0, 0], [0, 0, -1]]).all())
    for x in np.random.default_rng(1).random((5, 2)):
        turned = np.linalg.solve(op.R, [0, 0, 0, *x])[3:]
        assert np.allclose(series(a.disp, FOUR, x), op.R3 @ series(a.disp, FOUR, turned))
    with pytest.raises(ValueError, match="needs the other as well"):
        Structure(TETRAGONAL, SuperspaceGroup(["x2,-x1,-x3,x5,-x4"], [[.28, .28, 0], [-.28, .28, 0]]),
                  [Atom("O1", "O", [0, 0, 0], .01, disp=[[[.01, 0, 0], [0, 0, 0]]])], "neutron")


def test_distances_follow_the_atoms_of_the_crystal():
    st = made("P2'(a0g)(0b0)", rational=False)
    waves = GROUPS["P2'(a0g)(0b0)"][-1]
    g = Geometry(st, steps=60)
    b = g.neighbours(0, 4)[0]

    def where(image, n):
        a, op = st.atoms[image.atom], st.group.operations[image.op]
        average = op.R3 @ a.x + op.v[:3] + n
        x = np.linalg.solve(op.R, np.append(average, st.group.vectors @ average) - op.v)[3:]
        return average + op.R3 @ series(a.disp, waves, x)
    d = [np.linalg.norm((where(b.image, n + b.n) - where(b.home, n)) @ st.cell.direct)
         for n in (np.array([i, j, 0]) for i in range(60) for j in range(60))]
    assert (min(d), np.mean(d), max(d)) == pytest.approx([v for v, _ in b.distance], abs=2e-3)


# Files and commands ---------------------------------------------------------------------
def document():
    waves = [{"sin": [.012, -.02, .006], "cos": [.004, .009, -.011]},
             {"sin": [-.015, .01, .008], "cos": [.02, -.004, .01]},
             {"sin": [.005, .006, -.004], "cos": [.003, 0, .007]},
             {"sin": [-.003, .002, .006], "cos": [.006, -.005, 0]}]
    return {"cell": [5.1, 6.3, 7.7, 90, 103, 90], "q": [[.3, 0, .47], [0, .4142, 0]],
            "waves": [[1, 0], [0, 1], [1, 1], [1, -1]],
            "symmetry": ["-x1,x2+1/2,-x3,-x4,x5"], "radiation": "xray", "wavelength": .71073,
            "atoms": [{"label": "Fe1", "element": "Fe", "x": [.12, .23, .37],
                       "U": [.012, .015, .011, .002, -.001, .003], "disp": waves},
                      {"label": "O1", "element": "O", "x": [.41, .62, .14], "U": .02,
                       "disp": waves[:2]}],
            "data": {"file": "data.hkl", "format": "hklmn"}, "refine": {"fix": ["*.occ"]}}


@pytest.fixture
def project(tmp_path):
    st = structure_from(document())
    H = generate(st, .4, 1)
    I = .25 * st.intensity(H)[0]
    sigma = .02 * I + .002 * I.mean()
    write_free(tmp_path / "data.hkl",
               Reflections.make(H, np.random.default_rng(0).normal(I, sigma), sigma))
    doc = document()
    doc["atoms"][0]["x"][0] += .003
    doc["atoms"][0]["disp"][1]["cos"][0] -= .004
    dump(doc, tmp_path / "job.yaml")
    return tmp_path / "job.yaml"


def test_the_commands(project, capsys):
    assert main(["check", str(project)]) == 0 and main(["refine", str(project)]) == 0
    text = capsys.readouterr().out
    assert "converged" in text and "m = +-(1, 1)" in text      # the phase along x5 was held
    done = project.with_name("job_refined.yaml")
    st, true = Project.load(done).structure, structure_from(document())
    for a, b in zip(st.atoms, true.atoms):
        assert np.allclose(a.disp, b.disp, atol=2e-3) and np.allclose(a.x, b.x, atol=2e-3)
    assert main(["fcalc", str(done), "--mmax", "1", "--stol", ".2"]) == 0
    row = next(ln.split() for ln in capsys.readouterr().out.split("\n")
               if ln.split()[:5] == ["1", "0", "0", "0", "1"])
    assert float(row[-1]) or float(row[-2])
    assert main(["fourier", str(done), "--type", "observed", "--peaks", "2", "--grid", ".5",
                 "--section", "x1,x5", "--at", "Fe1"]) == 0
    out = capsys.readouterr().out
    assert "Fe1" in out and list(project.parent.glob("*.png"))
    assert main(["distances", str(done), "--atom", "Fe1", "--max", "2.5"]) == 0
    # and the CIF gives the same structure back
    doc, notes = cif.convert(project.with_name("job_refined.cif"))
    again = structure_from(doc)
    assert np.allclose(again.q, st.q) and len(again.group.waves) >= 3
    H = generate(st, .3, 2)
    I = st.intensity(H)[0]
    assert np.allclose(again.intensity(H)[0], I, atol=2e-3 * I.max())


def test_a_powder_pattern_has_all_the_satellites():
    st = structure_from(document())
    tt = np.arange(5, 25, .02)
    one = np.full(len(tt), 100.)
    r = PowderRefinement([Phase("a", st, mmax=1)],
                         [Pattern(tt, one, one / 10, .71073, radiation="xray",
                                  profile=dict(W=.02), phases={"a": dict(scale=1.)})], ["*:scale"])
    H = r.peaks[0, "a"].H
    assert H.shape[1] == 5 and abs(H[:, 3:]).max() == 1 and (H[:, 3] * H[:, 4]).any()


def test_jana(tmp_path):
    """The waves are defined at the head of the m40; two satellites within the angle are one."""
    true = document()
    true["symmetry"], true["atoms"] = ["-x1,x2,-x3,-x4,x5"], true["atoms"][:1]
    st = structure_from(true)
    a = st.atoms[0]
    m50 = ["cell 5.1 6.3 7.7 90 103 90", "ndim 5 ncomp 1", "qi .3 0 .47", "qi 0 .4142 0",
           "lattice P", "symmetry x1 x2 x3 x4 x5", "symmetry -x1 x2 -x3 -x4 x5",
           "atom Fe atradius 1.24"]
    m40 = ["commands", "wave     3    1    1", "wave     4    1   -1", "end",
           "    1    0    0    0", *numbers([.5, 0, 0, 0, 0, 0], "100000"), *numbers([0] * 6),
           *atom("Fe1", 1, 2, 1, a.x, a.U, "0111111111", "0  0  4  0"),
           *(ln for w in a.disp for ln in numbers(w.ravel(), "111111")), *numbers([0], "0")]
    H = generate(st, .4, 1).astype(int)
    I = .25 * st.intensity(H)[0]
    base = write(tmp_path, m50, m40, reflections(H, I, .01 * I + 1))
    doc, notes = convert(base, tmp_path / "out.yaml")
    assert doc["waves"][:4] == true["waves"] and doc["data"]["format"] == "hklmn"
    p = Project.load(tmp_path / "out.yaml")
    r = p.refinement(p.reflections()[0])
    assert r.statistics(r.calculate()[0])["R1"] < 1e-3
    assert np.allclose(p.structure.atoms[0].disp, a.disp, atol=1e-6)


def test_jana_commensurate(tmp_path):
    """`tzero` has one number for each modulation vector; that is an assumption, without a file of
    Jana's own. A crenel is along each of them or Jana leaves the atom out."""
    m50 = ["cell 5.1 6.3 7.7 90 103 90", "ndim 5 ncomp 1", "qi 1/2 0 0", "qi 0 1/3 0",
           "lattice P", "symmetry x1 x2 x3 x4 x5", "commen 2 3 1", "tzero 1/8 0.05",
           "atom Fe atradius 1.24"]
    head = ["    1    0    0    0", *numbers([.5, 0, 0, 0, 0, 0], "100000"), *numbers([0] * 6)]
    wave = [.01, .02, 0, .01, 0, .03]
    m40 = [*head, *atom("Fe1", 1, 2, 1, (.12, .23, .37), FE, "0111111111", "0  0  1  0"),
           *numbers(wave, "111111"), *numbers([0], "0")]
    doc, _ = convert(write(tmp_path, m50, m40), tmp_path / "out.yaml")
    assert doc["commensurate"] == {"t0": [.125, .05], "supercell": [[2, 0, 0], [0, 3, 0],
                                                                    [0, 0, 1]]}
    assert Project.load(tmp_path / "out.yaml").structure.group.period == 6
    m40 = [*head, *atom("Fe1", 1, 2, 1, (.12, .23, .37), FE, "0111111111", "1  1  0  0"),
           "  0.500000                                                  0",
           *numbers([.25, 0], "00"), *numbers([0], "0")]
    with pytest.raises(ValueError, match="a crenel along each"):
        convert(write(tmp_path, m50, m40), tmp_path / "out.yaml")


@pytest.mark.parametrize("change, message", [
    (dict(waves=[[1, 0], [-1, 0]]), "twice"), (dict(waves=[[1, 0, 0]]), "2 whole numbers"),
    (dict(waves=[[1, 0]]), "only 1 are defined"), (dict(q=[.3, 0, .47]), "several modulation vectors"),
    (dict(q=[[.3, 0, .47], [.1, .4142, 0]]), "not compatible"),
    (dict(commensurate={"t0": 0}), "not a simple fraction")])
def test_what_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        structure_from({**document(), **change})
