"""Aspherical atoms in modulated structures against the same crystals written out cell by cell."""
import numpy as np
import pytest

from aperiodic.project import structure_from
from aperiodic.scattering import scattering_factor

POLES = {"Pv": 4.2, "kappa": .95, "kappa1": .9,
         "deformation": {"n": [1, 2, 2, 3, 4], "zeta": [2.4, 2.6, 2.8, 3.0, 3.2]}}


def model(t0=None, symmetry=(), q=(0, 0, 1 / 3), swing=.06, **poles):
    """A formaldehyde-like group whose atoms move by up to 0.4 A, each in its own way."""
    rng = np.random.default_rng(3)

    def waves():
        return [{"sin": list(rng.normal(0, swing, 3)), "cos": list(rng.normal(0, swing, 3))}]
    P = {k: float(v) for k, v in zip(
        ("00", "10", "11+", "11-", "20", "21-", "22+", "30", "33+", "41+", "44-"),
        rng.normal(0, .3, 11))}
    more = {} if t0 is None else {"commensurate": {"t0": t0}}
    return structure_from({
        "cell": [6, 7, 5, 80, 105, 95], "symmetry": list(symmetry), "q": list(q),
        "wavelength": .71073, **more, "atoms": [
            {"label": "C1", "element": "C", "x": [.1, .2, .3], "U": [.02, .03, .025, .001, .002, 0],
             "disp": waves(), "multipole": {**POLES, "P": P, "axes": {"x": "O1", "z": "H1"},
                                            **poles}},
            {"label": "O1", "element": "O", "x": [.27, .22, .36], "U": .02, "disp": waves()},
            {"label": "H1", "element": "H", "x": [.05, .33, .22], "U": .04, "disp": waves()}]})


def displacement(atom, x4):
    return sum(w[0] * np.sin(2 * np.pi * (k + 1) * x4) + w[1] * np.cos(2 * np.pi * (k + 1) * x4)
               for k, w in enumerate(atom.disp))


def written_out(st, H, cells, t0=0.0):
    """F per cell, atom by atom over `cells` along c. Every atom is an image of a listed one, with
    all around it, by an operation x' = R x + v of the whole crystal."""
    cell, q = st.cell, np.asarray(st.group.q)
    K = H[:, :3] + H[:, 3:] * q
    k = cell.cartesian_q(K)
    s = np.linalg.norm(k, axis=1) / 2
    F = np.zeros(len(H), complex)
    c, o, h = st.atoms
    for op in st.group.operations:
        R, turn = op.R3, cell.cartesian_rotation(op.R3)
        for n in range(cells):
            # the atom that the operation brings here was at this phase
            def was(x):
                here = R @ x + op.v[:3] + [0, 0, n]
                return op.R[3, 3] * (q @ here + t0 - op.v[3] - op.R[3, :3] @ x), here
            place = {}
            for a in st.atoms:
                x4, here = was(a.x)
                place[a.label] = here + R @ displacement(a, x4)
            for a in st.atoms:
                if a is c:
                    # axes from the atoms where they are, seen from before the operation
                    to = [turn.T @ ((place[b] - place["C1"]) @ cell.direct) for b in ("O1", "H1")]
                    x = to[0] / np.linalg.norm(to[0])
                    z = to[1] - (to[1] @ x) * x
                    z /= np.linalg.norm(z)
                    kept, a.multipole.frame = a.multipole.frame, np.array([x, np.cross(z, x), z])
                    f = a.multipole.factor(a.multipole.radial_parts(s), k @ turn)[0]
                    a.multipole.frame = kept
                    f = f + scattering_factor("C", s, "xray", .71073) - scattering_factor("C", s).real
                else:
                    f = scattering_factor(a.element, s, "xray", .71073)
                hb = (K @ R) * cell.reciprocal_lengths
                if a.isotropic:
                    B = 8 * np.pi**2 * a.U[0] * s**2
                else:
                    M = a.U[[0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(3, 3)
                    B = 2 * np.pi**2 * np.einsum("ni,ij,nj->n", hb, M, hb)
                F += f * np.exp(-B + 2j * np.pi * K @ place[a.label])
    return F / cells


def indices(n, seed=0):
    H = np.random.default_rng(seed).integers(-5, 6, (n, 4))
    H[:, 3] %= 3
    return H


@pytest.mark.parametrize("symmetry", [(), ("-x,-y,-z,-t",)])
def test_against_the_supercell(symmetry):
    """q = c*/3: satellites of an incommensurate structure that fall together add up to the
    reflection of the supercell. Spherical atoms, or axes that stay, are far from it."""
    st, H = model(symmetry=symmetry, swing=.035), indices(60)
    expected = written_out(st, H, 3)
    found = sum(st.structure_factors(H + [0, 0, -k, 3 * k])[0] for k in range(-7, 8))
    assert abs(found - expected).max() < 1e-5 * abs(expected).max()
    st.atoms[0].multipole.turns = False
    held = sum(st.structure_factors(H + [0, 0, -k, 3 * k])[0] for k in range(-7, 8))
    assert abs(held - expected).max() > .02 * abs(expected).max()


@pytest.mark.parametrize("axes", [1, 3])
def test_a_rigid_body_by_the_published_integral(axes):
    """Equations 3 to 8 of T. Rekis, Acta Cryst. A83 (2027), written out with 64 nodes of
    Gauss and Legendre: a molecule that swings by 20 degrees and moves by .02 and .03 of the cell,
    as in the paper's example, about an axis in no special direction; or by R_x R_y R_z.

    The density turns by R = R_x R_y R_z, so its form factor is f(R^T S) with
    R^T = R_z^T R_y^T R_x^T. The order matters as soon as it turns about more than one axis: with
    R_x^T R_y^T R_z^T some reflections are off by a hundredth of the strongest."""
    st, H = model(q=(.14, .29, .11)), indices(80)
    H[:, 3] = np.arange(80) % 7 - 3
    direct, q = st.cell.direct, np.asarray(st.group.q)
    basic = [a.x.copy() for a in st.atoms]
    centre, axis = np.mean(basic, axis=0), np.array([.3, -.5, .8])
    axis /= np.linalg.norm(axis)

    def about(axis, a):
        K = np.cross(np.eye(3), -axis)
        return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K

    def turns(t):
        if axes == 1:
            return [about(axis, np.radians(-20) * np.sin(2 * np.pi * t))]
        return [about(np.eye(3)[i], np.radians(a) * np.sin(2 * np.pi * (t + p)))
                for i, a, p in ((0, 15, 0), (1, -12, .1), (2, 20, .3))]

    def turn(t):
        return np.linalg.multi_dot([np.eye(3), *turns(t)])

    def place(x, t):
        new = turn(t) @ ((x - centre) @ direct) @ np.linalg.inv(direct)
        return centre + new + np.array([.02, .03, 0]) * np.sin(2 * np.pi * t)

    # the program gets the average places and the first six harmonics of the motion
    t = np.arange(64) / 64
    for a, x in zip(st.atoms, basic):
        path = np.array([place(x, v) for v in t])
        a.x[:] = path.mean(0)
        a.U[:] = .02 if a.isotropic else [.02, .02, .02, *(
            .02 * np.array([(st.cell.reciprocal @ st.cell.reciprocal.T)[i, j]
                            / st.cell.reciprocal_lengths[i] / st.cell.reciprocal_lengths[j]
                            for i, j in ((0, 1), (0, 2), (1, 2))]))]
        waves = []
        for n in range(1, 7):
            c = 2 * (path * np.exp(-2j * np.pi * n * (t + q @ a.x))[:, None]).mean(0)
            waves.append([-c.imag, c.real])
        a.disp = np.array(waves)
    st._orient()
    found = st.structure_factors(H)[0]

    K = H[:, :3] + H[:, 3:] * q
    k = st.cell.cartesian_q(K)
    s = np.linalg.norm(k, axis=1) / 2
    nodes, w = np.polynomial.legendre.leggauss(64)
    pole, F, other = st.atoms[0].multipole, np.zeros(len(H), complex), np.zeros(len(H), complex)
    to = [(x - basic[0]) @ direct for x in basic[1:]]
    x = to[0] / np.linalg.norm(to[0])
    z = to[1] - (to[1] @ x) * x
    z /= np.linalg.norm(z)
    pole.frame = np.array([x, np.cross(z, x), z])
    for t, w in zip((nodes + 1) / 2, w / 2):
        for a, x in zip(st.atoms, basic):
            f = g = scattering_factor(a.element, s, "xray", .71073)
            if a is st.atoms[0]:
                f, g = (f - scattering_factor("C", s).real + pole.factor(
                    pole.radial_parts(s), k @ R)[0] for R in
                    (turn(t), np.linalg.multi_dot([np.eye(3), *turns(t)[::-1]])))
            wave = w * np.exp(2j * np.pi * (K @ place(x, t) + H[:, 3] * t))
            F, other = F + f * wave, other + g * wave
    F, other = (a * np.exp(-8 * np.pi**2 * .02 * s**2) for a in (F, other))
    assert abs(found - F).max() < 1e-8 * abs(F).max()
    assert (abs(found - other).max() < 1e-8 * abs(F).max()) == (axes == 1)


def test_commensurate():
    st, H = model(t0=.07), indices(60)
    expected = written_out(st, H, 3, .07) * np.exp(2j * np.pi * H[:, 3] * .07)
    assert abs(st.structure_factors(H)[0] - expected).max() < 1e-9 * abs(expected).max()


def test_small_turns_are_seen_by_atoms_that_stay():
    """An atom without waves of its own whose neighbours move has satellites from their turn."""
    st = model(swing=.03)
    st.atoms[0].disp[:] = 0
    for a in st.atoms[1:]:
        a.occ = 0.0
    H = indices(40)
    H[:, 3] = 1
    assert abs(st.structure_factors(H)[0]).max() > .01
    st.atoms[0].multipole.turns = False
    assert abs(st.structure_factors(H)[0]).max() < 1e-9


@pytest.mark.parametrize("t0", [None, .1])
def test_derivatives(t0):
    """That the axes follow the coordinates and the waves of all three atoms is in them."""
    st, H = model(t0=t0), indices(20, 1)
    D = st.structure_factors(H, True)[2]

    def F(p):
        for a in st.atoms:
            a.set(p[:len(a.names)])
            p = p[len(a.names):]
        st._orient()
        return st.structure_factors(H)[0]
    p = st.get()
    for k, step in enumerate(np.eye(len(p)) * 1e-5):
        slope = (F(p + step) - F(p - step)) / 2e-5
        assert abs(slope - D[:, k]).max() < 1e-5 * max(abs(D[:, k]).max(), 1e-2), st.names[k]


@pytest.mark.parametrize("op, x, q", [
    ("-x,-y,z,t+1/2", [0, 0, .1], [0, 0, .3]), ("x,y,-z,-t", [.1, .2, 0], [0, 0, .3]),
    ("-x,-y,-z,-t", [0, 0, 0], [.1, .2, .3]), ("-x,-y,z,-t", [0, 0, .1], [.2, .1, 0])])
def test_a_special_position_keeps_its_symmetry(op, x, q):
    """What the symmetry of the site makes of the density at one phase is that at the other."""
    rng = np.random.default_rng(5)
    st = structure_from({"cell": [6, 7, 8, 90, 90, 90], "q": q, "symmetry": [op], "atoms": [
        {"label": "C1", "element": "C", "x": x, "U": .02, "multipole": {
            **POLES, "P": {"40": .1}, "axes": {"x": "O1", "z": "H1"}}},
        *({"label": k, "element": k[0], "x": list(np.add(x, d)), "U": .02, "disp": [
            {"sin": list(rng.normal(0, .02, 3)), "cos": list(rng.normal(0, .02, 3))}]}
          for k, d in (("O1", [.1, .13, .09]), ("H1", [-.12, .05, .08])))]})
    st.structure_factors(np.zeros((1, 4), int))
    pole, c = st.atoms[0].multipole, st.atoms[0]
    g = st.group.operations[1]
    turn = st.cell.cartesian_rotation(g.R3)
    P = rng.normal(size=(len(pole.P)))
    ask = np.r_[1, 1, 1, P]
    P = (P + pole.image(ask, turn)[3:]) / 2                      # what the average allows
    x4 = np.arange(5) / 5 + .03
    after = g.R[3, :3] @ c.x + g.R[3, 3] * x4 + g.v[3]
    here, there = (pole.turning(st, 0, t) @ P for t in (x4, after))
    assert abs(here - P).max() > .01
    for a, b in zip(here, there):
        assert pole.image(np.r_[1, 1, 1, a], turn)[3:] == pytest.approx(b, abs=1e-9)


def test_an_atom_that_stays_in_a_commensurate_structure():
    """No waves near it: its derivatives once ended in an error."""
    st = structure_from({
        "cell": [7, 8, 9, 90, 105, 90], "symmetry": [], "q": [0, .5, 0],
        "commensurate": {"t0": 0}, "atoms": [
            {"label": "C1", "element": "C", "x": [.1, .2, .3], "U": .02,
             "multipole": {"kappa": 1.05}}]})
    H = np.array([[1, 2, 3, 0], [2, 0, 1, 0]])
    D = st.structure_factors(H, True)[2][:, st.names.index("C1.kappa")]
    ends = []
    for h in (1e-5, -1e-5):
        st.atoms[0].multipole.kappa = 1.05 + h
        ends.append(st.structure_factors(H)[0])
    assert D == pytest.approx((ends[0] - ends[1]) / 2e-5, abs=1e-6)
