"""The modulated and magnetic structure factor against sums that do not share its code.

A structure with a rational q is an ordinary superstructure, so its (3+1)D structure
factors must equal a plain sum over the atoms of the supercell:

    1/N sum_{atoms in N cells} f exp(2 pi i Q.r) = sum_{(h, m): h + m q = Q} F(h, m) e^{-2 pi i m t0}
"""
import itertools

import numpy as np
import pytest
from scipy.special import jv

from aperiodic.cell import Cell
from aperiodic.scattering import MAGNETIC_LENGTH, magnetic_form_factor, scattering_factor
from aperiodic.structure import Atom, Structure, u_matrix
from aperiodic.symmetry import SuperspaceGroup, parse_operation

CELL = Cell(5.1, 6.3, 7.7, 90, 103.0, 90)
TRICLINIC = Cell(5.1, 6.3, 7.7, 81.0, 103.0, 95.0)


def series(h, t):
    n = np.arange(1, len(h) + 1)
    return np.sin(2 * np.pi * n * t) @ h[:, 0] + np.cos(2 * np.pi * n * t) @ h[:, 1]


def waves(a, h, tau):
    if not a.legendre:
        return series(h, tau)
    c, d = a.crenel
    t = ((tau - c + 0.5) % 1 - 0.5) / (d / 2)
    P = [t, (3 * t**2 - 1) / 2, (5 * t**3 - 3 * t) / 2, (35 * t**4 - 30 * t**2 + 3) / 8]
    return sum(p * u for p, u in zip(P, h.reshape(-1, h.shape[-1])))


def supercell_sum(st, Q, N, t0):
    """Direct sum over the real atoms of an N[0] x N[1] x N[2] supercell."""
    k = st.cell.cartesian_q(Q)
    s = 0.5 * np.linalg.norm(k)
    A = st.cell.direct
    FN, FM = 0j, np.zeros(3, complex)
    rec = np.diag(st.cell.reciprocal_lengths)
    for a in st.atoms:
        seen = set()
        for op in st.group.operations:
            centre = op.R3 @ a.x + op.v[:3]
            wrap = np.floor(centre + 1e-6)
            for L in itertools.product(*(range(n) for n in N)):
                average = centre - wrap + L
                key = tuple(np.round(average, 5))
                if key in seen:
                    continue                        # special position: one real atom
                seen.add(key)
                x4 = st.q @ average + t0
                # the image of the superspace point (x + u(tau), tau); taking the wrap out
                # of x moves the point by a lattice translation, which leaves x4 alone
                tau = op.eps * (x4 - op.R[3, :3] @ a.x - op.v[3])
                if a.crenel:
                    d = (tau - a.crenel[0] + 0.5) % 1 - 0.5
                    if abs(d) > a.crenel[1] / 2:
                        continue
                r = average + op.R3 @ waves(a, a.disp, tau)
                occ = a.occ + series(a.occ_mod, tau)[0]
                if a.isotropic:
                    dw = np.exp(-8 * np.pi**2 * a.U[0] * s * s)
                else:
                    U = u_matrix(a.U + waves(a, a.U_mod, tau))
                    g = np.asarray(Q) @ op.R3
                    dw = np.exp(-2 * np.pi**2 * g @ rec @ U @ rec @ g)
                e = occ * dw * np.exp(2j * np.pi * np.dot(Q, r))
                FN += e * scattering_factor(a.element, s, st.radiation, st.wavelength,
                                            a.dispersion)
                if a.magnetic:
                    m = a.moment + series(a.moment_mod, tau)
                    m = (m / st.cell.lengths) @ op.R3.T * op.det * op.time @ A
                    FM += MAGNETIC_LENGTH * magnetic_form_factor(a.ion, s, a.g) * e * m
    khat = k / np.linalg.norm(k)
    return FN / np.prod(N), (FM - khat * (khat @ FM)) / np.prod(N)


def superspace_sum(st, h, q_num, N, t0, mmax):
    """All (h, m) whose h + m q is the given point, for q = q_num / N along each axis."""
    H = []
    for m in range(-mmax, mmax + 1):
        rest = [h[i] - m * q_num[i] for i in range(3)]          # in units 1/N_i
        if all(r % n == 0 for r, n in zip(rest, N)):
            H.append([r // n for r, n in zip(rest, N)] + [m])
    if not H:
        return 0j, np.zeros(3)
    H = np.array(H)
    FN, FM, _, _ = st.structure_factors(H)
    phase = np.exp(-2j * np.pi * H[:, 3] * t0)
    return (FN * phase).sum(), (FM * phase[:, None]).sum(0) if FM is not None else np.zeros(3)


def modulated(cell, group, crenel=False, radiation="neutron"):
    rng = np.random.default_rng(4)
    general = Atom("Fe1", "Fe", [0.12, 0.23, 0.37], [.012, .015, .011, .002, -.001, .003],
                   occ=0.9, ion="Fe3+", moment=[1.0, 2.0, -0.5],
                   moment_mod=rng.normal(0, 1.5, (2, 2, 3)),
                   disp=rng.normal(0, 0.012, (2, 2, 3)), U_mod=rng.normal(0, 0.002, (1, 2, 6)),
                   occ_mod=[[0.05, -0.03]])
    special = Atom("O1", "O", [0, 0, 0], 0.01, disp=rng.normal(0, 0.02, (1, 2, 3)))
    atoms = [general, special]
    if crenel:
        atoms.append(Atom("Cu1", "Cu", [0.4, 0.61, 0.8], 0.008, crenel=(0.31, 0.43),
                          disp=rng.normal(0, 0.01, (1, 2, 3))))
        atoms.append(Atom("Cu2", "Cu", [0.7, 0.13, 0.55], [.012, .015, .011, .002, -.001, .003],
                          crenel=(0.12, 0.5), U_mod=rng.normal(0, 0.002, (2, 2, 6)),
                          disp=rng.normal(0, 0.02, (2, 2, 3)), legendre=True))
    return Structure(cell, group, atoms, radiation, 1.5, grid=64)


GROUPS = {
    "P1": (TRICLINIC, [], (1 / 5, 2 / 3, 0), (1, 2, 0), (5, 3, 1)),
    "P-1": (TRICLINIC, ["-x1,-x2,-x3,-x4"], (1 / 5, 2 / 3, 0), (1, 2, 0), (5, 3, 1)),
    # unique axis b, q along b, intrinsic shift 1/2 on the c glide
    "P2/c(0b0)s": (CELL, ["-x1,x2,-x3+1/2,x4+1/2", "-x1,-x2,-x3,-x4"],
                   (0, 2 / 7, 0), (0, 2, 0), (1, 7, 1)),
    # q in the plane, twofold reverses it, time-reversed glide
    "P21/c'(a0g)": (CELL, ["-x1,x2+1/2,-x3+1/2,-x4,+1", "-x1,-x2,-x3,-x4,-1"],
                    (1 / 5, 0, 1 / 2), (1, 0, 1), (5, 1, 2)),
    # rational component: M is not zero (q3 = 1/2 kept in q, so x3 -> -x3 gives x4 - x3)
    "Pm(1/3 b 1/2)": (Cell(5.1, 6.3, 7.7), ["x1,x2,-x3,-x3+x4"],
                      (0, 1 / 7, 1 / 2), (0, 1, 1), (1, 7, 2)),
}


@pytest.mark.parametrize("name", GROUPS)
def test_commensurate_structure_is_its_supercell(name):
    cell, gens, q, num, N = GROUPS[name]
    st = modulated(cell, SuperspaceGroup(gens, q), radiation="neutron")
    rng = np.random.default_rng(1)
    t0, seen = 0.0137, 0
    for h in rng.integers(-9, 10, (90, 3)):
        if not h.any():
            continue
        Q = h / np.array(N)
        if st.cell.stol(Q) > 0.45:
            continue
        a, b = superspace_sum(st, h, num, N, t0, 24), supercell_sum(st, Q, N, t0)
        assert abs(a[0] - b[0]) < 1e-9 * 20
        assert np.abs(a[1] - b[1]).max() < 1e-9 * 20
        seen += abs(b[0]) > 0.1
    assert seen > 5


def test_xray_with_dispersion_is_its_supercell():
    cell, gens, q, num, N = GROUPS["P2/c(0b0)s"]
    st = modulated(cell, SuperspaceGroup(gens, q), radiation="xray")
    for h in ([1, 3, 2], [2, -9, 0], [0, 4, 1]):
        a = superspace_sum(st, h, num, N, 0.2, 24)[0]
        assert abs(a - supercell_sum(st, np.array(h) / N, N, 0.2)[0]) < 1e-9


@pytest.mark.parametrize("name", GROUPS)
def test_legendre_displacement_is_its_supercell(name):
    """Average the supercell over t0: that is the integral over the crenel itself."""
    cell, gens, q, num, N = GROUPS[name]
    rng = np.random.default_rng(5)
    st = Structure(cell, SuperspaceGroup(gens, q), [
        Atom("Cu1", "Cu", [.4, .61, .8], [.012, .015, .011, .002, -.001, .003],
             crenel=(.31, .43), legendre=True, disp=rng.normal(0, .02, (2, 2, 3)),
             U_mod=rng.normal(0, .006, (2, 2, 6)))], "neutron")
    scale = scattering_factor("Cu", 0.0, "neutron") * len(st.group.operations)
    n = 600                                     # midpoint rule over the origin along x4
    for H in ([1, 2, 1, 0], [2, -1, 1, 1], [0, 3, -2, -2]):
        H = np.array(H)
        Q = H[:3] + H[3] * st.q
        t = (np.arange(n) + .5) / n
        F = np.mean([supercell_sum(st, Q, N, x)[0] * np.exp(2j * np.pi * H[3] * x) for x in t])
        assert abs(F - st.structure_factors(H[None])[0][0]) < 2e-3 * scale


def test_crenel_satellite_is_a_sinc():
    """An unmodulated crenel: F_m / F_0-density = sin(pi m D)/(pi m) exp(2 pi i m c)."""
    c, D = 0.31, 0.43
    st = Structure(CELL, SuperspaceGroup([], (0, 0.2871, 0)),
                   [Atom("Cu1", "Cu", [0, 0, 0], 0.0, crenel=(c, D))], "neutron")
    m = np.arange(-4, 5)
    H = np.stack([np.ones(9), np.zeros(9), np.zeros(9), m], axis=1).astype(int)
    F = st.structure_factors(H)[0] / scattering_factor("Cu", 0.0, "neutron")
    assert np.allclose(F, D * np.sinc(m * D) * np.exp(2j * np.pi * m * c), atol=1e-13)


def test_harmonic_displacement_gives_bessel_functions():
    """u = A sin(2 pi x4): F_m = f J_{-m}(2 pi hq.A)."""
    A, q = np.array([0.03, -0.02, 0.05]), np.array([0.1234, 0, 0.311])
    st = Structure(TRICLINIC, SuperspaceGroup([], q),
                   [Atom("O1", "O", [0, 0, 0], 0.0, disp=[[A, [0, 0, 0]]])], "neutron")
    H = np.array([[3, -2, 5, m] for m in range(-6, 7)])
    z = 2 * np.pi * (H[:, :3] + H[:, 3:] * q) @ A
    F = st.structure_factors(H)[0] / scattering_factor("O", 0.0, "neutron")
    assert np.allclose(F, jv(-H[:, 3], z), atol=1e-13)


@pytest.mark.parametrize("name", GROUPS)
def test_intensities_obey_the_point_symmetry(name):
    cell, gens, q, *_ = GROUPS[name]
    st = modulated(cell, SuperspaceGroup(gens, q), crenel=True)
    H = np.random.default_rng(0).integers(-4, 5, (30, 4))
    I = st.intensity(H)[0]
    for op in st.group.operations:
        assert np.allclose(st.intensity(H @ op.R)[0], I, atol=1e-9 * I.max())
    H0 = np.random.default_rng(0).integers(-4, 5, (400, 4))
    absent = st.group.absent(H0)
    assert np.all(abs(st.structure_factors(H0[absent])[0]) < 1e-9)


@pytest.mark.parametrize("name", GROUPS)
def test_derivatives(name):
    cell, gens, q, *_ = GROUPS[name]
    st = modulated(cell, SuperspaceGroup(gens, q), crenel=True)
    H = np.random.default_rng(3).integers(-3, 4, (12, 4))
    H = H[np.any(H != 0, axis=1)]
    _, G = st.intensity(H, True)
    p, h = st.get(), 1e-6
    # raw parameters: bypass the symmetrisation, which would project the step
    st.symmetrise = lambda i: None
    for k, name_ in enumerate(st.names):
        up, down = p.copy(), p.copy()
        up[k] += h
        down[k] -= h
        st.set(up)
        a = st.intensity(H)[0]
        st.set(down)
        b = st.intensity(H)[0]
        assert np.allclose((a - b) / (2 * h), G[:, k], atol=2e-6 * (1 + abs(G[:, k]).max())), name_


def test_operations_that_do_not_fit_q_are_refused():
    with pytest.raises(ValueError, match="not compatible"):
        SuperspaceGroup(["-x1,x2,-x3,x4"], (0.1, 0.3, 0))
    with pytest.raises(ValueError, match="no modulation"):
        SuperspaceGroup(["x1,x2,x3,x4+1/2"])


def test_operation_text_round_trip():
    for text in ("-x1,x2+1/2,-x3+1/4,-x4+1/3,-1", "x2,-x1,x3+2/3,-x1+x4,+1"):
        op = parse_operation(text)
        assert parse_operation(str(op)).key() == op.key()
    assert parse_operation(".3333333+X,.5-Y,Z+1.").key() == parse_operation("x+1/3,-y+1/2,z").key()
    assert parse_operation("1/2-X,Y+0.5,-z").key() == parse_operation("-x+1/2,y+1/2,-z").key()


def test_site_symmetry_of_a_modulation():
    """An atom on an inversion centre that reverses x4 keeps sine displacements only."""
    st = Structure(CELL, SuperspaceGroup(["-x1,-x2,-x3,-x4"], (0.1, 0.2, 0.3)),
                   [Atom("O1", "O", [0, 0, 0], [.01] * 3 + [0] * 3, disp=np.full((2, 2, 3), 0.01),
                         occ_mod=[[0.1, 0.1]], ion="Fe3+", moment=[1, 1, 1],
                         moment_mod=np.ones((1, 2, 3)))], "neutron")
    a = st.atoms[0]
    assert np.allclose(a.disp[:, 1], 0) and np.allclose(a.disp[:, 0], 0.01)
    assert np.allclose(a.occ_mod[0, 0], 0) and np.allclose(a.occ_mod[0, 1], 0.1)
    assert np.allclose(a.moment_mod[0, 0], 0) and np.allclose(a.moment_mod[0, 1], 1)   # axial
    assert np.allclose(a.moment, 1)


def test_a_sawtooth_is_the_first_legendre_polynomial():
    """x = x0 + 2 u t for t = -1/2 to 1/2 has satellites sinc(2 h u + m)."""
    u = .06
    st = Structure(CELL, SuperspaceGroup(["x1,x2,x3,x4"], [0, .37, 0]), [
        Atom("O", "O", [0, 0, 0], 0., crenel=(0, 1), disp=[[[u, 0, 0], [0, 0, 0]]],
             legendre=True)], "neutron", 1.5)
    H = np.array([(h, 0, 0, m) for h in range(-4, 5) for m in range(-3, 4)])
    F = abs(st.structure_factors(H)[0])
    F0 = abs(st.structure_factors(np.zeros((1, 4), int))[0])
    assert np.allclose(F / F0, abs(np.sinc(2 * H[:, 0] * u + H[:, 3])), atol=1e-9)


def test_the_phase_of_a_polar_modulation_is_held():
    """Nothing fixes the origin along x4 when every operation keeps it."""
    from aperiodic.data import Reflections, generate
    from aperiodic.refine import Refinement
    st = modulated(CELL, SuperspaceGroup(["-x1,x2,-x3,x4+1/2"], (0, 0.2871, 0)), crenel=True)
    before = st.get()
    H = generate(st, .4, 2)
    I = st.intensity(H)[0]
    shifted = st.get()
    moves = st.floating()[0]
    assert len(moves) == 2                              # along b, and along x4
    st.set(shifted + 1e-3 * moves[1])
    assert np.allclose(st.intensity(H)[0], I, atol=1e-4 * I.max())
    assert abs(st.get() - before).max() > 1e-4
    r = Refinement(st, Reflections.make(H, I, .01 * I + .001 * I.mean()))
    r.constraints()
    assert r.held_origins == 2
    # a wave that the user fixes holds the phase instead
    r = Refinement(st, r.data, fix=["Fe1.xs1"])
    r.constraints()
    assert r.held_origins == 1
