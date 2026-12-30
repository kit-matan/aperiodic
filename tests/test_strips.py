"""Crenels, Legendre waves and commensurate structures with several modulation vectors."""
import copy

import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.commensurate import supercell_indices, superstructure
from aperiodic.data import Reflections, generate
from aperiodic.project import structure_from
from aperiodic.refine import Link, Refinement
from aperiodic.scattering import scattering_factor
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

U = [.012, .009, .015, .001, .003, -.002]
TRICLINIC, TETRAGONAL = Cell(5.1, 6.3, 7.7, 81, 103, 95), Cell(6.1, 6.1, 5.2)
Q2 = [[.3123, 0, .1], [.04, .4142, .1]]
FOUR = [[1, 0], [0, 1], [1, 1], [1, -1]]


def random(seed, n, width, size):
    return np.random.default_rng(seed).normal(0, size, (n, 2, width))


def some(n=60, d=2, h=2, m=3, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.integers(-h, h + 1, (n, 3)), rng.integers(-m, m + 1, (n, d))])


def coefficient(m, strips, crenel, reach=8):
    """Integral of exp(2 pi i m.x) over the strips, from the Fourier series of each of them."""
    ranges = [np.arange(-reach, reach + 1)] * len(strips)
    total = 0
    for k in np.array(np.meshgrid(*ranges)).reshape(len(strips), -1).T:
        if (k @ np.array(strips) == -np.array(m)).all():
            total += np.prod([w * np.sinc(j * w) * np.exp(-2j * np.pi * j * c)
                              for j, (c, w) in zip(k, crenel)])
    return total


@pytest.mark.parametrize("strips, crenel", [
    (None, [[.2, .4], [.7, .55]]), ([[1, 1]], [[.1, .3]]), ([[1, 1], [1, -1]], [[.1, .3], [.4, .6]]),
    ([[2, 1], [-1, 1]], [[.1, .3], [.4, .6]]), ([[0, 1]], [[.3, .25]]),
    ([[1, 0], [0, 1]], [[.3, .25], [.1, 1]])])
def test_strips_against_their_fourier_series(strips, crenel):
    x = np.array([.13, .27, .41])
    st = Structure(TRICLINIC, SuperspaceGroup([], Q2),
                   [Atom("O1", "O", x, 0., crenel=crenel, strips=strips)], "neutron")
    H = some()
    F = st.structure_factors(H)[0] / scattering_factor("O", 0., "neutron")
    # the integral at fixed place runs over x4 with the average position fixed
    want = [np.exp(2j * np.pi * h[:3] @ x) * coefficient(h[3:], strips or np.eye(2), crenel)
            for h in H]
    assert np.allclose(F, want, atol=1e-10)
    assert (abs(np.array(want)) > 1e-3).sum() > 5


@pytest.mark.parametrize("legendre", [False, True])
def test_waves_inside_strips(legendre):
    """A double sum of the test's own over the two strips."""
    x, crenel = np.array([.13, .27, .41]), np.array([[.2, .4], [.7, .55]])
    n = 2 if legendre else 4
    disp, Um = random(1, n, 3, .02), random(2, n, 6, .001)
    st = Structure(TRICLINIC, SuperspaceGroup([], Q2, waves=FOUR),
                   [Atom("O1", "O", x, U, disp=disp, U_mod=Um, crenel=crenel, legendre=legendre)],
                   "neutron")
    g, w = np.polynomial.legendre.leggauss(60)
    y = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    weight = np.outer(w, w).ravel() / 4 * np.prod(crenel[:, 1])
    x4 = crenel[:, 0] + y * crenel[:, 1] / 2
    if legendre:         # the first pair belongs to the first strip, the second to the second
        P1, P2 = y, 1.5 * y**2 - .5
        def total(c): return sum(P1[:, k, None] * c[k, 0] + P2[:, k, None] * c[k, 1] for k in (0, 1))
    else:
        phase = 2 * np.pi * x4 @ np.array(FOUR).T
        def total(c): return np.sin(phase) @ c[:, 0] + np.cos(phase) @ c[:, 1]
    H = some(20, m=2)
    F = st.structure_factors(H)[0] / scattering_factor("O", 0., "neutron")
    v, rec = np.array(U) + total(Um), TRICLINIC.reciprocal_lengths
    for h, got in zip(H, F):
        s = (h[:3] + h[3:] @ np.array(Q2))
        a = s * rec
        B = v @ np.array([a[0]**2, a[1]**2, a[2]**2, 2 * a[0] * a[1], 2 * a[0] * a[2], 2 * a[1] * a[2]])
        want = weight @ np.exp(2j * np.pi * (x4 @ h[3:] + total(disp) @ s) - 2 * np.pi**2 * B)
        assert abs(got - want * np.exp(2j * np.pi * h[:3] @ x)) < 1e-9


def turned(commensurate=False, legendre=True, magnetic=False, t0=(.0131, .271), slanted=True):
    """The fourfold axis turns the strips of the atom into each other."""
    q = [[1 / 3, 1 / 3, 0], [-1 / 3, 1 / 3, 0]] if commensurate else \
        [[.2782, .2782, 0], [-.2782, .2782, 0]]
    lock = dict(t0=t0) if commensurate else {}
    group = SuperspaceGroup(["x2,-x1,-x3,x5,-x4"], q, waves=FOUR, **lock)
    spin = dict(ion="Fe3", moment=[1, .5, -2], moment_mod=random(5, 2, 3, .5)) if magnetic else {}
    atoms = [Atom("Fe1", "Fe", [.12, .23, .37], U, disp=random(1, 2, 3, .01),
                  U_mod=random(2, 2, 6, .001), **spin),
             Atom("S1", "S", [.61, .17, .07], U, disp=random(4, 4, 3, .01), crenel=[[.32, .45], [.6, .7]]),
             Atom("P1", "P", [.71, .57, .37], U, disp=random(6, 2, 3, .01),
                  U_mod=random(7, 2, 6, .001) if legendre else np.zeros((0, 2, 6)),
                  crenel=[[.8, .37], [.15, .62]], legendre=legendre),
             Atom("O1", "O", [.31, .27, .43], .02, occ_mod=random(3, 2, 1, .1))]
    if slanted:
        atoms.append(Atom("Na1", "Na", [.41, .77, .67], .02, crenel=[[.13, .5], [0, 1]], strips=[[1, 1], [1, -1]]))
    return Structure(TETRAGONAL, group, atoms, "neutron" if magnetic else "xray", .71)


@pytest.mark.parametrize("magnetic", [False, True])
def test_symmetry_is_the_atoms_written_out(magnetic):
    st = turned(magnetic=magnetic)
    atoms = []
    for a in st.atoms:
        for op in st.group.operations:
            atoms.append(copy.deepcopy(a))
            atoms[-1].label = f"{a.label}{len(atoms)}"
            atoms[-1].set(st.transform(a, a.get(), op))
    plain = Structure(st.cell, SuperspaceGroup([], st.group.q, waves=FOUR), atoms, st.radiation, .71)
    H = some(40)
    a, b = st.structure_factors(H), plain.structure_factors(H)
    assert np.allclose(a[0], b[0], atol=1e-8 * abs(b[0]).max())
    if magnetic:
        assert np.allclose(a[1], b[1], atol=1e-8 * abs(b[1]).max())


def check_derivatives(st, H, skip=()):
    p, grad = st.get(), st.intensity(H, True)[1]
    scale = abs(grad).max()
    for k, name in enumerate(st.names):
        if name.split(".")[-1].split("_")[0] in skip or name in ("Na1.x40_2", "Na1.delta_2"):
            continue
        step = np.zeros(len(p))
        step[k] = 1e-5 * (max(st.cell.lengths) if k < 6 else 1)
        st.set(p + step)
        up = st.intensity(H)[0]
        st.set(p - step)
        down = st.intensity(H)[0]
        slope = (up - down) / (2 * step[k])
        # where nothing depends on it the difference of two equal intensities is their rounding
        floor = 2e-6 * max(abs(slope).max(), 1e-5 * scale)
        assert np.allclose(grad[:, k], slope, rtol=2e-4, atol=floor), name
    st.set(p)


@pytest.mark.parametrize("magnetic", [False, True])
def test_derivatives(magnetic):
    check_derivatives(turned(magnetic=magnetic), some(12))


def everything(st, hmax=1):
    n = np.arange(-hmax, hmax + 1)
    h = np.stack([g.ravel() for g in np.meshgrid(n, n, n)], axis=1)
    m = st.group.orders
    return np.column_stack([np.repeat(h, len(m), 0), np.tile(m, (len(h), 1))])


CASES = [([[1 / 3, 1 / 3, 0], [-1 / 3, 1 / 3, 0]], (0, 0)),
         ([[1 / 3, 1 / 3, 0], [-1 / 3, 1 / 3, 0]], (.0131, .271)),
         ([[.2, .4, 0], [-.4, .2, 0]], (.1, .03)),           # q2 = 3 q1 but for whole numbers
         ([[.25, .25, 0], [-.25, .25, 0]], (.125, 0))]


@pytest.mark.parametrize("magnetic", [False, True])
@pytest.mark.parametrize("q, t0", CASES)
def test_commensurate_is_its_supercell(q, t0, magnetic):
    st = turned(True, magnetic=magnetic)
    st = Structure(st.cell, SuperspaceGroup(["x2,-x1,-x3,x5,-x4"], q, t0, waves=FOUR), st.atoms,
                   st.radiation, .71)
    N = st.group.period
    plain, H = superstructure(st), everything(st)
    assert N == round(plain.cell.volume / st.cell.volume)
    assert all(not a.modulated for a in plain.atoms)
    K = supercell_indices(st, H)
    want, got = plain.intensity(K)[0], st.intensity(H)[0] * N**2
    assert np.allclose(got, want, atol=1e-9 * want.max())
    assert (st.absent(H) == plain.absent(K)).all()
    a = np.unique(st.group.representative(H), axis=0, return_inverse=True)[1].ravel()
    b = np.unique(plain.group.representative(K), axis=0, return_inverse=True)[1].ravel()
    assert len(set(zip(a, b))) == a.max() + 1 == b.max() + 1
    assert len(np.unique(K, axis=0)) == len(K)


def test_other_names_of_a_spot():
    st = turned(True)
    H = everything(st)
    m = np.random.default_rng(3).integers(-9, 10, (len(H), 2))
    whole = (m @ st.group.vectors)
    use = abs(whole - np.round(whole)).max(1) < 1e-6
    assert use.sum() > 10
    other = H + np.column_stack([-np.round(whole).astype(int), m])
    assert np.array_equal(st.group.canonical(other[use]), H[use])
    assert np.allclose(st.intensity(other[use])[0], st.intensity(H[use])[0])


@pytest.mark.parametrize("magnetic", [False, True])
def test_commensurate_derivatives(magnetic):
    st = turned(True, magnetic=magnetic)
    check_derivatives(st, everything(st)[::23], ("x40", "delta", "a", "b", "c", "q1", "q2", "q3"))


def test_three_vectors():
    q = [[.5, 0, 0], [0, .5, 0], [0, 0, .5]]
    group = SuperspaceGroup(["-x1,-x2,-x3,-x4,-x5,-x6"], q, (.01, .02, .3))
    st = Structure(TRICLINIC, group, [
        Atom("Fe1", "Fe", [.12, .23, .37], U, disp=random(1, 3, 3, .01)),
        Atom("S1", "S", [.61, .17, .07], U, disp=random(4, 3, 3, .01),
             crenel=[[.3, .4], [.6, .7], [.1, .6]])], "xray", .71)
    plain, H = superstructure(st), everything(st)
    assert st.group.period == 8
    want = plain.intensity(supercell_indices(st, H))[0]
    assert np.allclose(st.intensity(H)[0] * 64, want, atol=1e-9 * want.max())


@pytest.mark.parametrize("change, message", [
    (dict(crenel=[[.1, .4], [.2, .3], [.3, .4]]), "along which directions"),
    (dict(crenel=[[.1, .4]], strips=[[0, 0]]), "whole numbers"),
    (dict(crenel=[[.1, .4], [.2, .4]], strips=[[1, 1], [2, 2]]), "not independent"),
    (dict(crenel=[[.1, .4]], strips=[[2, 1]]), "turns the strip")])
def test_what_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        Structure(TETRAGONAL, SuperspaceGroup(["x2,-x1,-x3,x5,-x4"],
                                              [[.27, .27, 0], [-.27, .27, 0]]),
                  [Atom("O1", "O", [.1, .2, .3], .01, **change)])


# Ties between crenels -------------------------------------------------------------------------
def tied(several, links, **change):
    """Two atoms with crenels, and a refinement of them against made-up intensities."""
    q = Q2 if several else Q2[0]
    first, second = ([[.2, .4], [.7, .55]], [[.6, .6], [.3, .5]]) if several else ((.2, .4), (.6, .6))
    st = Structure(TRICLINIC, SuperspaceGroup([], q), [
        Atom("O1", "O", [.13, .27, .41], .01, crenel=first),
        Atom("O2", "O", [.33, .17, .81], .01, crenel=second)], "neutron", 1.0)
    H = some(400, d=1 + several, h=5, m=2)
    return Refinement(st, Reflections(H, st.intensity(H)[0] + 1, np.ones(len(H)), np.zeros(len(H), int)),
                      scale=1.0, links=links, **change)


def t40(st, name, j=0):
    a = next(a for a in st.atoms if a.label == name)
    return a.edges[j, 0] - np.atleast_2d(st.q)[j] @ a.x


@pytest.mark.parametrize("several", [False, True])
def test_crenels_are_tied(several):
    end = "_2" if several else ""
    r = tied(several, [Link(f"O2.t40{end}", f"O1.t40{end}", 1, .5),
                       Link(f"O2.delta{end}", f"O1.delta{end}", -1, 1.0)])
    st, j = r.structure, int(several)

    def check():
        assert abs(t40(st, "O2", j) - t40(st, "O1", j) - .5) < 1e-9
        assert abs(st.atoms[1].edges[j, 1] + st.atoms[0].edges[j, 1] - 1) < 1e-12
    check()
    # to first order the free parameters keep the tie by themselves; the links do the rest
    C, free = r.constraints()
    p = r.get()
    for k, name in enumerate(free):
        step = np.zeros(len(free))
        step[k] = 1e-4
        r._assign(p + C @ step)
        assert abs(t40(st, "O2", j) - t40(st, "O1", j) - .5) < 3e-7, name
        r.set(p + 50 * C @ step)
        check()
    r.set(p)
    r.refine(cycles=3)
    check()


def test_a_crenel_that_cannot_be_tied():
    with pytest.raises(ValueError, match="unknown parameter 'O2.t40_2'"):
        tied(False, [Link("O2.t40_2", "O1.t40")])
    st = turned(True)
    H = everything(st)
    with pytest.raises(ValueError, match="held in a commensurate"):
        Refinement(st, Reflections(H, st.intensity(H)[0], np.ones(len(H)),
                                   np.zeros(len(H), int)), links=[Link("S1.t40", "P1.t40")])


@pytest.mark.parametrize("commensurate, legendre, magnetic", [
    (False, True, True), (False, False, False), (True, True, False)])
def test_cif_and_project_hold_them(tmp_path, commensurate, legendre, magnetic):
    from aperiodic.cif import convert
    from aperiodic.project import _updated_atoms, _write_cif
    st = turned(commensurate, legendre, magnetic)
    values = {f"{a.label}.{n}": v for a in st.atoms for n, v in zip(a.names, a.get())}
    _write_cif(tmp_path / "a.cif", st, values, dict.fromkeys(values, 1e-8), "written", [])
    doc, notes = convert(tmp_path / "a.cif")
    new = structure_from(doc)
    assert not notes and [a.names for a in new.atoms] == [a.names for a in st.atoms]
    H = some(200, m=2, seed=3)
    want = st.intensity(H)[0]
    assert np.allclose(new.intensity(H)[0], want, rtol=3e-5, atol=1e-6 * want.max())
    shift = np.random.default_rng(4).normal(0, 1e-3, len(new.names))
    new.set(new.get() + shift)
    again = structure_from({**doc, "atoms": _updated_atoms(doc["atoms"], new.atoms)})
    want = new.intensity(H)[0]
    assert np.allclose(again.intensity(H)[0], want, rtol=1e-4, atol=1e-5 * want.max())


@pytest.mark.parametrize("legendre", [False, True])
@pytest.mark.parametrize("t0", [None, [.1, .2]])
def test_hydrogens_ride_in_strips(legendre, t0):
    from aperiodic.geometry import Geometry
    from aperiodic.refine import null_space
    rng, lock = np.random.default_rng(8), {} if t0 is None else {"t0": t0}
    q = Q2 if t0 is None else [[1 / 3, 0, 0], [0, .5, 0]]
    # the bonds turn with the first wave alone, so that its overtones are all there is to follow
    group = SuperspaceGroup(["-x1,-x2,-x3,-x4,-x5"] if t0 is None else [], q,
                            waves=[[1, 0], [2, 0], [3, 0], [0, 1]], **lock)
    inv = np.linalg.inv(TRICLINIC.direct)

    def place(angle, r):
        a = np.radians(angle)
        return np.array([.3, .3, .3]) + r * np.array([np.cos(a), np.sin(a), 0]) @ inv
    strips = np.array([[1, 1], [0, 1]])          # the three exist together: at the same t

    def crenel(x):
        return np.column_stack([[.2, .6] + strips @ q @ (x - .3), [.55, .5]])
    atoms = [Atom(label, label[0], x, .03, crenel=crenel(x), strips=strips, legendre=legendre,
                  disp=.006 * rng.normal(size=(2 if legendre else 1, 2, 3)))
             for label, x in (("C1", place(0, 0)), ("N1", place(0, 1.4)), ("N2", place(120, 1.4)))]
    for a in atoms:
        a.disp[1:] = 0
    atoms.append(Atom("H1", "H", place(240, .9), .04, disp=np.zeros((4, 2, 3))))
    st = Structure(TRICLINIC, group, atoms, "xray", .71, riding=[
        {"atoms": ["H1"], "on": "C1", "neighbours": ["N1", "N2"], "distance": .95}])
    h, c = st.atoms[3], st.atoms[0]
    assert np.allclose(h.edges[:, 1], c.edges[:, 1]) and (h.strips == c.strips).all()
    found = [b for b in Geometry(st).neighbours(0, 1.1)]
    assert found
    for b in found:
        (low, _), _, (high, _) = b.distance
        assert low > .947 and high < .953
    before = st.get()
    st.set(before)
    assert np.allclose(st.get(), before, atol=1e-7)
    lead = st.lead
    rows, dependent, _ = st.relations()
    C, free = null_space(rows, lead + len(st.names), dependent=[lead + k for k in dependent])
    shift = C @ np.array([rng.normal() if f >= lead else 0 for f in free])
    moved = []
    for sign in (1, -1):
        st.set(before + sign * 1e-5 * shift[lead:])
        moved.append(st.get())
    slope = (moved[0] - moved[1]) / 2e-5
    assert np.allclose(slope, shift[lead:], atol=1e-4)


@pytest.mark.parametrize("commensurate", [False, True])
def test_powder(commensurate):
    """Against the single crystal: the sum over all indices of each ring; the mass by counting."""
    import gemmi

    from aperiodic.pattern import InPattern, Pattern
    from aperiodic.powder import Phase, PowderRefinement
    st = turned(commensurate, slanted=commensurate)
    phase = Phase("m", st, mmax=2)
    if commensurate:
        big = superstructure(st)
        want = sum(big.multiplicity(i) * a.occ * gemmi.Element(a.element).weight
                   for i, a in enumerate(big.atoms)) / st.group.period
    else:
        t = (np.indices((400, 400)).reshape(2, -1).T + .5) / 400
        want = 0
        for i, a in enumerate(st.atoms):
            here = np.ones(len(t), bool)
            for (centre, width), n in zip(a.edges if a.crenel is not None else (), a.strips
                                          if a.crenel is not None else ()):
                y = t @ n - centre
                here &= abs(y - np.round(y)) < width / 2
            want += here.mean() * st.multiplicity(i) * gemmi.Element(a.element).weight
    assert phase.mass() == pytest.approx(want, rel=5e-3)
    x = np.arange(8, 34, .04)
    r = PowderRefinement([phase], [Pattern(x, 0 * x + 1, 0 * x + 1, .71, background=[5.0],
                                           profile=dict(W=.01, X=.05),
                                           phases={"m": InPattern(1.0)})], [["m:*"]])
    p, J = r.get(), r.calculate(True)[1]
    edges = () if commensurate else ("S1.x40", "S1.delta_2", "P1.x40_2")
    for name in (f"m:{n}" for n in (*edges, "P1.xp1_2", "Fe1.x", "S1.y")):
        k = r.names.index(name)
        seen = []
        for sign in (1, -1):
            r._assign(p + sign * 1e-5 * np.eye(len(p))[k])
            seen.append(r.calculate()[0])
        slope = (seen[0] - seen[1]) / 2e-5
        assert np.allclose(J[:, k], slope, atol=2e-3 * abs(slope).max()), name
    r._assign(p)
