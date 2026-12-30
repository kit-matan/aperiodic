"""Diffuse scattering against boxes of atoms: with periodic ends and an odd number of cells each
pair of a box is one vector, so the pairs of the box must give its Fourier transform exactly."""
import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.diffuse import Model, Pair, neighbours, places_of
from aperiodic.scattering import MAGNETIC_LENGTH, magnetic_form_factor, scattering_length
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

N = 5
CELLS = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), -1).reshape(-1, 3)
H = np.array([[1, 2, 0], [3, 1, 4], [7, 3, 11], [2, 0, 1], [9, 13, 6]]) / N


def structure(cell, symmetry, atoms, radiation="neutron"):
    group = SuperspaceGroup.from_symbol(symmetry) if isinstance(symmetry, str) \
        else SuperspaceGroup(symmetry)
    return Structure(Cell(*cell), group, atoms, radiation)


def smooth(rng, share=0.7):
    """Noise that neighbours have in common."""
    v = rng.normal(size=(N, N, N))
    return share * (v + np.roll(v, 1, 0)) + (1 - share) * np.roll(v, 1, 2)


def pairs_in_box(st, **what):
    """Every pair of the box, once."""
    places, out = places_of(st), []
    for a in range(len(places)):
        for b in range(a, len(places)):
            for n in CELLS - N // 2:
                if a == b and tuple(n) <= (0, 0, 0):
                    continue
                out.append((n, Pair(st, places, a, b, places[b].x - places[a].x + n, **what)))
    return out


def test_the_pairs_of_a_disordered_box_give_its_intensity():
    rng = np.random.default_rng(3)
    x = [[.1, .2, .3], [.6, .55, .72]]
    first = smooth(rng) > .2                                       # Cu or Au; and Pd or nothing
    second = smooth(rng) + .8 * first > .3
    atoms = [Atom("Cu", "Cu", x[0], 0.0, first.mean()), Atom("Au", "Au", x[0], 0.0, 1 - first.mean()),
             Atom("Pd", "Pd", x[1], 0.0, second.mean())]
    st = structure((4, 5, 6, 80, 95, 103), ["x,y,z"], atoms)
    there = [[first, ~first], [second]]
    pairs = []
    for n, p in pairs_in_box(st, occupation=True):
        A, B = there[p.a], there[p.b]
        K = [[(a * np.roll(b, tuple(-n), (0, 1, 2))).mean() - a.mean() * b.mean() for b in B] for a in A]
        assert len(p.names) == 1
        p.free = [K[0][0] / p.spread[0, 0]]
        assert p.joint() - np.outer(p.c1, p.c2) == pytest.approx(np.array(K), abs=1e-12)
        pairs.append(p)
    F = 0
    for site, kinds in zip(x, ((("Cu", first), ("Au", ~first)), (("Pd", second),))):
        for name, here in kinds:
            F = F + scattering_length(name) * np.exp(
                2j * np.pi * H @ (CELLS[here.ravel()] + site).T).sum(1)
    assert Model(st, pairs).intensity(H) == pytest.approx(abs(F) ** 2 / N ** 3, rel=1e-9)


def test_the_pairs_of_disordered_moments_give_their_intensity():
    rng = np.random.default_rng(4)
    moments = np.stack([smooth(rng) for _ in range(6)], -1).reshape(N, N, N, 2, 3)
    moments -= moments.mean((0, 1, 2))
    x = [[.1, .2, .3], [.6, .55, .72]]
    size = [np.sqrt((moments[..., k, :] ** 2).sum(-1).mean()) for k in (0, 1)]
    st = structure((4, 5, 6, 80, 95, 103), ["x,y,z"],
                   [Atom("Mn", "Mn", x[0], 0.0, ion="Mn2+"), Atom("Fe", "Fe", x[1], 0.0, ion="Fe3+")])
    unit = st.cell.direct / st.cell.lengths[:, None]               # moments along the axes
    pairs = []
    for n, p in pairs_in_box(st, spins="tensor"):
        other = np.roll(moments[..., p.b, :], tuple(-n), (0, 1, 2)).reshape(-1, 3)
        S = moments[..., p.a, :].reshape(-1, 3).T @ other / N ** 3
        S = np.linalg.inv(unit).T @ S @ np.linalg.inv(unit)
        p.free = ((S + S.T) / 2)[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        pairs.append(p)
    q = H @ st.cell.reciprocal
    stol, q = np.linalg.norm(q, axis=1) / 2, q / np.linalg.norm(q, axis=1)[:, None]
    F = 0
    for k, ion in enumerate(("Mn2+", "Fe3+")):
        f = MAGNETIC_LENGTH * magnetic_form_factor(ion, stol)
        F = F + f[:, None] * (np.exp(2j * np.pi * H @ (CELLS + x[k]).T) @ moments[..., k, :].reshape(-1, 3))
    F = F - q * (q * F).sum(1, keepdims=True)
    model = Model(st, pairs, {"Mn2+": size[0], "Fe3+": size[1]})
    # a place with itself has no direction in the model: put the box's own in
    want = (abs(F) ** 2).sum(1) / N ** 3
    for k, ion in enumerate(("Mn2+", "Fe3+")):
        f2 = (MAGNETIC_LENGTH * magnetic_form_factor(ion, stol)) ** 2
        M = moments[..., k, :].reshape(-1, 3)
        S = M.T @ M / N ** 3
        want -= f2 * (np.trace(S) / 3 - np.einsum("ni,ij,nj->n", q, S, q))
    assert model.intensity(H) == pytest.approx(want, rel=1e-9)


def test_displacements_that_go_together():
    """Displacements made of independent noise, whose covariances are known, many times over."""
    rng, many, x = np.random.default_rng(5), 12000, np.array([[.1, .2, .3], [.6, .55, .72]])
    cell = (4, 5, 6, 80, 95, 103)
    st = structure(cell, ["x,y,z"], [Atom("Cu", "Cu", x[0], .02), Atom("Pd", "Pd", x[1], .02)])
    # what a place takes, Cartesian, from the noise of its cell and of the next along a
    own = rng.normal(size=(2, 3, 3)) * .09
    near = rng.normal(size=(2, 3, 3)) * .09
    # exp(-2 pi^2 h_i a*_i h_j a*_j U_ij): the components of u along a a*, b b*, c c*
    turn = np.linalg.inv(st.cell.direct) / st.cell.reciprocal_lengths
    def six(C):
        U = turn.T @ C @ turn
        return ((U + U.T) / 2)[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    for k, atom in enumerate(st.atoms):
        atom.U, atom.isotropic = six(own[k] @ own[k].T + near[k] @ near[k].T), False
    st = structure(cell, ["x,y,z"], [Atom(a.label, a.element, a.x, a.U) for a in st.atoms])
    pairs, places = [], places_of(st)
    # u_a(n) = own noise(n) + near noise(n+a)
    for a, b, n, C in ((0, 0, 1, near[0] @ own[0].T), (1, 1, 1, near[1] @ own[1].T),
                       (0, 1, 0, own[0] @ own[1].T + near[0] @ near[1].T),
                       (0, 1, 1, near[0] @ own[1].T), (0, 1, -1, own[0] @ near[1].T)):
        p = Pair(st, places, a, b, x[b] - x[a] + [n, 0, 0], together="tensor")
        p.free = six(C)
        pairs.append(p)
    model = Model(st, pairs)
    total = 0
    q = 2 * np.pi * H @ st.cell.reciprocal
    fixed = [np.exp(2j * np.pi * H @ (CELLS + v).T) for v in x]
    b = [scattering_length(a.element) for a in st.atoms]
    for _ in range(many // 1000):
        noise = rng.normal(size=(1000, N, N, N, 3))
        later = np.roll(noise, -1, 1)
        F = 0
        for k in range(2):
            u = (noise @ own[k].T + later @ near[k].T).reshape(1000, -1, 3)
            F = F + b[k] * np.stack([(np.exp(1j * u @ v) * w).sum(1) for v, w in zip(q, fixed[k])], 1)
        total = total + (abs(F) ** 2).sum(0)
    # at these h the average structure of the box scatters nothing
    assert model.intensity(H) == pytest.approx(total / many / N ** 3, rel=.04)
    assert abs(Model(st, []).intensity(H) / (total / many / N ** 3) - 1).max() > .2


FLUORITE = [Atom("Ca", "Ca", [0, 0, 0], .008, .8), Atom("Y", "Y", [0, 0, 0], .008, .2),
            Atom("F", "F", [.25, .25, .25], .012, .9), Atom("F2", "F", [.5, .5, .5], .02, .3)]
QUARTZ = [Atom("Si", "Si", [.47, 0, 0], [.008, .007, .006, .0035, .0002, .0004], .7),
          Atom("Mn", "Mn", [.47, 0, 0], [.008, .007, .006, .0035, .0002, .0004], .3, ion="Mn2+"),
          Atom("O", "O", [.413, .267, .119], [.016, .012, .012, .009, -.003, -.005], .9)]


@pytest.mark.parametrize("cell,symbol,atoms", [((5.46,) * 3 + (90,) * 3, "F m -3 m", FLUORITE),
                                              ((4.91, 4.91, 5.4, 90, 90, 120), "P 32 2 1", QUARTZ)])
def test_symmetry_makes_the_other_pairs(cell, symbol, atoms):
    """Against a crystal without symmetry, all of whose atoms and pairs are written down."""
    rng = np.random.default_rng(1)
    st = structure(cell, symbol, atoms)
    places = places_of(st)
    found = neighbours(st, 3.4)
    pairs = [Pair(st, places, a, b, v, True, True, "tensor", "tensor" if len(places[a].atoms) > 1
                  and atoms[1].ion else None) for a, b, v in found]
    for p in pairs:
        p.free = rng.normal(size=len(p.names)) * [.2 if "corr" in n else .004 if "tog" in n else
                                                  .02 if "shift" in n else 3 for n in p.names]
    magnetic = any(p.spins for p in pairs)
    q = rng.uniform(-6, 6, (40, 3))
    one = Model(st, pairs, {"Mn2+": 5.9} if magnetic else {}).intensity(q)
    # the same without symmetry: every place of the cell, and every pair from it
    whole, copies = [], []
    for k, place in enumerate(places):
        for op in st.group.operations:
            y = op.R3 @ place.x + op.v[:3]
            y = y - np.floor(y + 1e-9)
            if any(m == k and np.linalg.norm((y - z - np.round(y - z)) @ st.cell.direct) < .02 for m, z, _ in copies):
                continue
            first = len(whole)
            for i in place.atoms:
                a, v = st.atoms[i], st.transform(st.atoms[i], st.atoms[i].get(), op)
                whole.append(Atom(f"{a.label}_{first}", a.element, y, v[4] if a.isotropic else v[4:10], a.occ,
                                  ion=a.ion))
            copies.append((k, y, first))
    P1 = structure(cell, ["x,y,z"], whole)
    around = places_of(P1)
    assert len(around) == len(copies)
    from aperiodic.structure import u_matrix, u_vector
    every = {}
    rec, lengths = st.cell.reciprocal_lengths, st.cell.lengths
    for p in pairs:
        for op in st.group.operations:
            R = op.R3.astype(float)
            y1, y2 = R @ p.x1 + op.v[:3], R @ p.x2 + op.v[:3]
            at = [next(m for m, (k, z, _) in enumerate(copies) if k == own and np.linalg.norm(
                (y - z - np.round(y - z)) @ st.cell.direct) < .02) for own, y in ((p.a, y1), (p.b, y2))]
            v = R @ p.vector
            RU, RM = R * rec / rec[:, None], op.det * R * lengths[:, None] / lengths
            K, s = p.raw[p.of["K"]], p.raw[p.of["s"]].reshape(-1, 3) @ R.T
            C = u_vector(RU @ u_matrix(p.raw[p.of["C"]]) @ RU.T)
            S = p.raw[p.of["S"]]
            S = u_vector(RM @ u_matrix(S) @ RM.T) if len(S) else S
            if (at[1], *np.round(-v, 3) + 0.0) < (at[0], *np.round(v, 3) + 0.0):     # one of each two
                n, m = len(p.first), len(p.second)
                K = K.reshape(n, m).T.ravel() if len(K) else K
                s = -s.reshape(n, m, 3).transpose(1, 0, 2).reshape(-1, 3) if len(s) else s
                at, v = at[::-1], -v
            key = (*at, *np.round(v, 3) + 0.0)
            if key in every:
                assert every[key].raw == pytest.approx(np.concatenate([K, s.ravel(), C, S]), abs=1e-9)
                continue
            new = Pair(P1, around, *at, v, len(K) > 0, len(s) > 0, "tensor", "tensor" if len(S) else None)
            new.raw = np.concatenate([K, s.ravel(), C, S])
            every[key] = new
    own = Model(P1, [], {"Mn2+": 5.9} if magnetic else {})
    own.pairs = list(every.values())
    assert own.intensity(q) == pytest.approx(one, rel=1e-8)
    # and all pairs up to that distance were found
    x = np.array([c[1] for c in copies])
    steps = CELLS - 2
    d = np.linalg.norm((x[:, None, None] + steps[None, None] - x[None, :, None]) @ st.cell.direct, axis=-1)
    assert ((d > .02) & (d <= 3.4)).sum() == 2 * len(every)


def test_slopes():
    st = structure((4.91, 4.91, 5.4, 90, 90, 120), "P 32 2 1", QUARTZ)
    places, rng = places_of(st), np.random.default_rng(2)
    pairs = [Pair(st, places, a, b, v, True, True, "same" if k % 2 else "tensor",
                  ("same" if k % 2 else "tensor") if a == b == 0 else None)
             for k, (a, b, v) in enumerate(neighbours(st, 3.3))]
    model = Model(st, pairs, {"Mn2+": 5.9})
    p = rng.normal(size=len(model.names)) * .02
    q = rng.uniform(-5, 5, (15, 3))
    model.set(p)
    d = model.intensity(q, True)[1]
    for k in range(len(p)):
        e = np.eye(len(p))[k] * 1e-5
        y = []
        for sign in (1, -1):
            model.set(p + sign * e)
            y.append(model.intensity(q))
        assert d[:, k] == pytest.approx((y[0] - y[1]) / 2e-5, rel=1e-5, abs=1e-6 * abs(d).max()), model.names[k]


def test_mean_vector_between_full_places_is_kept():
    """Shifts of the combinations cancel, weighted by how often these are there; slopes know it."""
    atoms = [Atom("Cu", "Cu", [0, 0, 0], .01, .7), Atom("Au", "Au", [0, 0, 0], .01, .3)]
    st = structure((4, 4, 4, 90, 90, 90), "P m -3 m", atoms)
    p = Pair(st, places_of(st), 0, 0, [1, 0, 0], occupation=True, shift=True)
    assert len(p.names) == 3                          # one correlation, two of three shifts
    model = Model(st, [p], {})
    model.set([0.4, 0.02, -0.01])
    assert p.joint().ravel() @ p.shifts() == pytest.approx(np.zeros(3), abs=1e-15)
    h = H * 3
    slopes = model.intensity(h, True)[1]
    for k in range(3):
        v, d = np.array([0.4, 0.02, -0.01]), np.eye(3)[k] * 1e-6
        up, down = (model.set(v + x) or model.intensity(h) for x in (d, -d))
        assert slopes[:, k] == pytest.approx((up - down) / 2e-6, rel=1e-4, abs=1e-5)
