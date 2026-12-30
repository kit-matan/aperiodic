"""Composite crystals, against sums over the atoms of a piece of the crystal."""
from itertools import product

import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.cif import convert
from aperiodic.data import Reflections, generate
from aperiodic.fourier import Surroundings
from aperiodic.geometry import Geometry
from aperiodic.powder import Phase
from aperiodic.project import structure_from, write_cif
from aperiodic.refine import Refinement
from aperiodic.scattering import scattering_factor
from aperiodic.views import Scene

CELL = [5.0, 6.0, 4.1, 90, 90, 90]
SWAP = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
SKEW = [[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0]]
ONE = np.eye(4, dtype=int).tolist()
N, GAMMA = 13, 8 / 13                    # 13 cells of the first subsystem along c


def document(W=SWAP, cell=CELL, symmetry=("-x1,-x2,-x3,-x4", "x1+1/2,x2+1/2,x3,x4+1/2")):
    return {
        "cell": cell, "q": [0, 0, GAMMA], "symmetry": list(symmetry),
        "subsystems": [ONE, W], "atoms": [
            {"label": "Ti", "element": "Ti", "x": [0.02, 0.05, 0.1], "U": 0.01,
             "disp": [{"sin": [0.01, 0.02, 0.03], "cos": [0.0, -0.01, 0.015]}]},
            {"label": "S", "element": "S", "x": [0.35, 0.2, 0.3], "U": 0.015, "occ": 0.8,
             "subsystem": 2, "occ_mod": [{"sin": [0.1], "cos": [0.05]}],
             "disp": [{"sin": [0.02, 0.0, 0.02], "cos": [0.01, 0.01, -0.02]}]}]}


def waves(s, blocks, n):
    out = np.zeros((*s.shape, n))
    for k, b in enumerate(blocks, 1):
        out += np.sin(2 * np.pi * k * s)[..., None] * b["sin"]
        out += np.cos(2 * np.pi * k * s)[..., None] * b["cos"]
    return out


def crystal(doc, t, length=N):
    """[(element, U, occupancies, positions)] of the atoms of `length` cells: where the section
    x4 = q.x + t cuts the lines that the atoms are in superspace, found by iteration."""
    st = structure_from({**doc, "subsystems": [], "atoms": []})
    q = st.q
    out = []
    for a in doc["atoms"]:
        W = np.array(doc["subsystems"][a.get("subsystem", 1) - 1])
        back = np.linalg.inv(W)
        basis = W[:, :3] + np.outer(W[:, 3], q)
        own_q = basis[3] @ np.linalg.inv(basis[:3])

        def line(s):
            u = waves(s, a.get("disp", []), 3)
            return np.concatenate([a["x"] + u, (s + u @ own_q)[:, None]], axis=1)
        for op in st.group.operations:
            box = np.array(list(product(range(-2, 3), range(-2, 3), range(-3, length + 3),
                                        range(-4, int(length * GAMMA) + 5))))
            low, high = np.zeros(len(box)), np.ones(len(box))

            def points(s):
                return line(s) @ back.T @ op.R.T + op.v + box

            def g(s):
                X = points(s)
                return X[:, 3] - X[:, :3] @ q - t
            down = g(low) > g(high)
            cut = g(low) * g(high) < 0
            for _ in range(45):
                s = (low + high) / 2
                right = (g(s) > 0) == down
                low, high = np.where(right, s, low), np.where(right, high, s)
            X = points(s)[:, :3]
            cut &= (X[:, :2] >= 0).all(1) & (X[:, :2] < 1).all(1) & (X[:, 2] >= 0) \
                & (X[:, 2] < length)
            occ = a.get("occ", 1.0) + waves(s, a.get("occ_mod", []), 1)[:, 0]
            out.append((a, occ[cut], X[cut]))
    return out


def summed(doc, H, steps=24):
    """F(h k l m) as the m-th Fourier coefficient by t of the sum over the atoms."""
    st = structure_from({**doc, "atoms": []})
    Q = st.group.scattering(H)
    stol = st.cell.stol(Q)
    F = np.zeros(len(H), complex)
    for t in np.arange(steps) / steps / N:       # t and t + 1/N are the same crystal, shifted
        for a, occ, X in crystal(doc, t):
            f = scattering_factor(a["element"], stol, "xray", None, None)
            f = f * np.exp(-8 * np.pi**2 * a["U"] * stol**2)
            F += f * (np.exp(2j * np.pi * Q @ X.T) @ occ) * np.exp(2j * np.pi * H[:, 3] * t)
    return F / steps / N


@pytest.mark.parametrize("W, cell", [(SWAP, CELL), (SKEW, CELL),
                                     (SWAP, [5.0, 6.0, 4.1, 90, 97, 90])])
def test_structure_factors_are_sums_over_atoms(W, cell):
    doc = document(W, cell)
    H = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [2, 0, 1, 0], [1, 0, 1, 1], [2, 1, 0, 1],
                  [1, 1, 0, 2], [0, 2, 0, 2], [1, 0, 2, -1], [2, 0, 1, 2], [0, 1, 3, -3]])
    F = structure_from(doc).structure_factors(H)[0]
    expected = summed(doc, H)
    assert np.allclose(F, expected, atol=2e-4 * abs(F).max())


def test_a_tensor_that_is_isotropic_gives_the_same_amplitudes():
    doc = document(SKEW, [5.0, 6.0, 4.1, 90, 97, 90])
    H = generate(structure_from(doc), 0.4, 1)
    F = structure_from(doc).structure_factors(H)[0]
    frame = structure_from(doc).frames[1]
    r = frame.cell.reciprocal / frame.cell.reciprocal_lengths[:, None]
    # U_ij a*_i a*_j h_i h_j must be U |h|^2
    U = 0.015 * np.array([(r @ r.T)[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2),
                                                       (1, 2))])
    doc["atoms"][1]["U"] = U.tolist()
    assert np.allclose(structure_from(doc).structure_factors(H)[0], F, atol=1e-9)


def test_derivatives():
    st = structure_from(document(SKEW))
    H = generate(st, 0.35, 1)
    p, h = st.get(), 1e-6
    _, grad = st.intensity(H, True)
    for k in range(len(p)):
        e = np.zeros(len(p))
        e[k] = h
        value = []
        for sign in (1, -1):
            i = 0
            for a in st.atoms:
                a.set((p + sign * e)[i:i + len(a.names)])
                i += len(a.names)
            value.append(st.intensity(H)[0])
        assert np.allclose((value[0] - value[1]) / (2 * h), grad[:, k],
                           atol=1e-5 * abs(grad).max()), st.names[k]


@pytest.mark.parametrize("W", [SWAP, SKEW])
def test_distances_to_the_other_subsystem(W):
    doc = document(W)
    st = structure_from(doc)
    g = Geometry(st, steps=600)         # the largest is a cusp
    D = st.cell.direct
    for home, other in ((0, 1), (1, 0)):
        bonds = [b for b in g.neighbours(home, 3.6) if b.image.atom == other]
        assert bonds and all(b.sliding for b in bonds)
        nearest = np.min([b.along for b in bonds], axis=0)
        # a crystal at many phases shows every surrounding of the atom
        seen = []
        for t in np.arange(30) / 30 / N:
            parts = crystal(doc, t)
            half = len(parts) // 2
            ours, theirs = (np.vstack([p[2] for p in side]) for side in
                            ((parts[:half], parts[half:])[::1 if home == 0 else -1]))
            around = np.vstack([theirs + n for n in product((-1, 0, 1), (-1, 0, 1), (-N, 0, N))])
            seen.append(np.linalg.norm((ours[:, None] - around[None]) @ D,
                                       axis=2).min(axis=1))
        seen = np.concatenate(seen)
        assert nearest.min() == pytest.approx(seen.min(), abs=0.01)
        assert nearest.max() == pytest.approx(seen.max(), abs=0.01)
        assert nearest.mean() == pytest.approx(seen.mean(), abs=0.01)


def test_distances_inside_the_second_subsystem():
    """By themselves its atoms are an ordinary modulated structure."""
    doc = document()
    st = structure_from(doc)
    frame = st.frames[1]
    alone = structure_from({"cell": list(frame.cell.parameters), "q": frame.group.q.tolist(),
                            "symmetry": [str(op) for op in frame.group.operations],
                            "atoms": [{k: v for k, v in doc["atoms"][1].items()
                                       if k != "subsystem"}]})
    ours = [b.distance for b in Geometry(st).neighbours(1, 4.5) if b.image.atom == 1]
    theirs = [b.distance for b in Geometry(alone).neighbours(0, 4.5)]
    assert len(ours) == len(theirs) > 1
    assert np.allclose(np.array(ours)[..., 0], np.array(theirs)[..., 0], atol=1e-7)


def test_slopes_of_a_position():
    st = structure_from(document(SKEW, [5.0, 6.0, 4.1, 90, 97, 90]))
    g = Geometry(st, steps=5)
    image = next(m for m in g.images if m.atom == 1 and m.op == 2)
    P, J, _ = g.position(image, (1, 0, -1))
    h = 1e-5
    x = st.atoms[1].x.copy()
    for k in range(3):
        st.atoms[1].x = x + h * np.eye(3)[k]
        ahead = Geometry(st, steps=5).position(image, (1, 0, -1))[0]
        st.atoms[1].x = x
        column = st.lead + 1 + k
        assert np.allclose((ahead - P) / h, J[:, :, column], atol=1e-3)


def test_atoms_around_a_point_and_along_the_section():
    doc = document(SKEW)
    st, t = structure_from(doc), 0.031
    parts = crystal(doc, t)
    X = np.vstack([p[2] for p in parts])
    labels = np.concatenate([[p[0]["label"]] * len(p[2]) for p in parts])
    x = np.array([0.5, 0.5, 6.2])
    d = (X - x) @ st.cell.direct
    near = np.linalg.norm(d, axis=1) < 2.4
    found = Surroundings(st).within(np.append(x, st.q @ x + t), 2.4)
    assert near.sum() > 1
    assert sorted(f[0] for f in found) == sorted(labels[near])
    assert np.allclose(sorted(np.linalg.norm(f[1]) for f in found),
                       sorted(np.linalg.norm(d[near], axis=1)), atol=1e-6)


def test_reflections_of_both_subsystems():
    st = structure_from(document())
    H = generate(st, 0.5, 0)
    main1, main2 = (H[:, 3] == 0), (H[:, 2] == 0)
    assert (main1 | main2).all() and (main1 & ~main2).any() and (main2 & ~main1).any()
    # those of the second subsystem alone, counted in its own cell
    frame = st.frames[1]
    limit = (frame.cell.stol(frame.own(H)[:, :3]) <= 0.5)
    assert limit[main2].all()
    assert len(generate(st, 0.5, 1)) > len(H)


def test_refinement_finds_the_structure_again(tmp_path):
    rng = np.random.default_rng(1)
    true = structure_from(document())
    H = generate(true, 0.6, 2)
    I = true.intensity(H)[0]
    I = I / 50
    data = Reflections(H, I + rng.normal(0, 0.01, len(I)), np.full(len(I), 0.01),
                       np.ones(len(I), int))
    doc = document()
    doc["atoms"][1]["x"] = [0.352, 0.197, 0.303]
    doc["atoms"][1]["disp"] = [{"sin": [0.01, 0.0, 0.01], "cos": [0.0, 0.0, -0.01]}]
    doc["atoms"][0]["x"] = [0.022, 0.049, 0.102]
    st = structure_from(doc)
    r = Refinement(st, data, fix=["*.occ"])
    res = r.refine()
    assert res.converged and res.goof == pytest.approx(1, abs=0.1)
    assert set(res.by_order) == {"main", "subsystem 1", "subsystem 2", "satellites"}
    for name, value in zip(true.names, true.get()):
        if name != "S.occ":
            assert abs(res.values[name] - value) < 5 * res.esds[name] + 1e-9, name
    path = tmp_path / "out.cif"
    write_cif(path, st, res, geometry=Geometry.of(r))
    back = structure_from(convert(path)[0])
    assert np.allclose(back.intensity(H)[0], st.intensity(H)[0], rtol=2e-2, atol=1.0)


def test_polar_directions_and_the_phase_are_held():
    """The origin floats along c for each subsystem on its own."""
    doc = document(symmetry=("-x1,-x2,x3,x4",))
    st = structure_from(doc)
    moves, _, _ = st.floating()
    assert len(moves) == 2
    H = generate(st, 0.4, 1)
    _, grad = st.intensity(H, True)
    assert abs(grad @ moves.T).max() < 1e-6 * abs(grad).max()


def test_mass_counts_the_cells_of_each_subsystem():
    st = structure_from(document())
    doc = document()
    # 13 cells have 8 cells of the second subsystem
    atoms = sum(len(p[2]) * {"Ti": 47.867, "S": 32.06}[p[0]["element"]] * p[0].get("occ", 1)
                for p in crystal(doc, 0.01))
    assert Phase("x", st).mass() == pytest.approx(atoms / N, rel=1e-3)


@pytest.mark.parametrize("change, message", [
    ({"subsystems": [ONE, np.zeros((4, 4)).tolist()]}, "determinant"),
    ({"symmetry": ["-x1,-x2,x3,-x4+x3"]}, "not compatible"),
])
def test_refusals(change, message):
    with pytest.raises(ValueError, match=message):
        structure_from({**document(), **change})


def test_an_atom_of_no_subsystem():
    doc = document()
    doc["atoms"][0]["subsystem"] = 3
    with pytest.raises(ValueError, match="no subsystem 3"):
        structure_from(doc)


# Several modulation vectors ----------------------------------------------------------------
TWO_Q = [[0, 0, 5 / 8], [0, 1 / 3, 0]]                      # exact in 1 x 3 x 8 cells
SWAP5 = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 1]]
SKEW5 = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 1]]
BOTH5 = [[1, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0]]


def five(W):
    return {
        "cell": [4.0, 5.0, 4.1, 90, 90, 90], "q": TWO_Q, "waves": [[1, 0], [0, 1], [1, 1]],
        "symmetry": ["-x1,-x2,-x3,-x4,-x5"], "subsystems": [np.eye(5, dtype=int).tolist(), W],
        "atoms": [
            {"label": "Ti", "element": "Ti", "x": [0.02, 0.05, 0.1], "U": 0.01,
             "disp": [{"sin": [0.01, 0.02, 0.02], "cos": [0.0, -0.01, 0.015]},
                      {"sin": [0.0, 0.02, 0.01], "cos": [0.02, 0.0, 0.0]}]},
            {"label": "S", "element": "S", "x": [0.35, 0.2, 0.3], "U": 0.015, "occ": 0.8,
             "subsystem": 2, "occ_mod": [{"sin": [0.1], "cos": [0.05]}, {"sin": [0], "cos": [0.1]}],
             "disp": [{"sin": [0.02, 0.0, 0.02], "cos": [0.01, 0.01, -0.02]},
                      {"sin": [0.01, 0.0, 0.0], "cos": [0.0, 0.01, 0.01]},
                      {"sin": [0.0, 0.01, 0.0], "cos": [0.01, 0.0, 0.01]}]}]}


def crystal5(doc, t, length=(1, 3, 8)):
    """As `crystal`: the section x4, x5 = q.x + t cuts the surfaces of the atoms."""
    q, k = np.array(doc["q"]), np.array(doc["waves"])
    out = []
    reach = [np.arange(-3, n + 3) for n in length] + [np.arange(-5, 9), np.arange(-4, 5)]
    box = np.stack([g.ravel() for g in np.meshgrid(*reach, indexing="ij")], axis=1)
    for a in doc["atoms"]:
        W = np.array(doc["subsystems"][a.get("subsystem", 1) - 1])
        back = np.linalg.inv(W)
        basis = W[:, :3] + W[:, 3:] @ q
        own_q = basis[3:] @ np.linalg.inv(basis[:3])

        def wave(s, blocks, n):
            value = np.zeros((len(s), n))
            for b, row in zip(blocks, k):
                angle = 2 * np.pi * s @ row
                value += np.outer(np.sin(angle), b["sin"]) + np.outer(np.cos(angle), b["cos"])
            return value
        for sign in (1, -1):
            cut = np.hstack([-q, np.eye(2)])                # x4, x5 - q.x
            slope = cut @ (sign * back)[:, 3:]
            back3 = np.linalg.inv(slope).T
            # first without the waves, to leave out what is far from the crystal
            s = (t - (np.append(a["x"], [0, 0]) @ (sign * back).T + box) @ cut.T) @ back3
            near = ((s > -.3) & (s < 1.3)).all(1)
            here, s = box[near], s[near]
            for _ in range(40):                             # the place on each surface
                u = wave(s, a["disp"], 3)
                own = np.hstack([a["x"] + u, u @ own_q.T])
                s = (t - (own @ (sign * back).T + here) @ cut.T) @ back3
            u = wave(s, a["disp"], 3)
            X = np.hstack([a["x"] + u, s + u @ own_q.T]) @ (sign * back).T + here
            assert np.allclose(X @ cut.T, t, atol=1e-9)
            inside = ((X[:, :3] >= 0) & (X[:, :3] < length)).all(1) & \
                ((s >= 0) & (s < 1)).all(1)
            occ = a.get("occ", 1.0) + wave(s, a.get("occ_mod", []), 1)[:, 0]
            out.append((a, occ[inside], X[inside, :3]))
    return out


@pytest.mark.parametrize("W", [SWAP5, SKEW5, BOTH5])
def test_two_modulation_vectors_are_sums_over_atoms(W):
    doc = five(W)
    st = structure_from(doc)
    H = np.array([[0, 0, 0, 0, 0], [1, 1, 0, 0, 0], [2, 0, 1, 0, 0], [1, 0, 0, 1, 0],
                  [1, 0, 1, 1, 0], [1, 1, 0, 1, 1], [0, 2, 0, 2, -1], [0, 1, 1, 0, 1],
                  [1, 0, 1, 0, 2], [1, 0, 2, -1, 1]])
    Q = st.group.scattering(H)
    stol = st.cell.stol(Q)
    F = np.zeros(len(H), complex)
    steps = [(np.array([i / 3 / 8, j / 6 / 3])) for i in range(3) for j in range(6)]
    for t in steps:                          # t and t + (1/8, 0) or (0, 1/3) are the same crystal
        for a, occ, X in crystal5(doc, t):
            f = scattering_factor(a["element"], stol, "xray", None, None)
            f = f * np.exp(-8 * np.pi**2 * a["U"] * stol**2)
            F += f * (np.exp(2j * np.pi * Q @ X.T) @ occ) * np.exp(2j * np.pi * H[:, 3:] @ t)
    F /= len(steps) * 24
    ours = st.structure_factors(H)[0]
    assert np.allclose(ours, F, atol=2e-4 * abs(F).max())


@pytest.mark.parametrize("W", [SWAP5, BOTH5])
def test_atoms_of_two_modulation_vectors_in_space(W):
    doc, t = five(W), np.array([0.031, 0.12])
    st = structure_from(doc)
    parts = crystal5(doc, t)
    X = np.vstack([p[2] for p in parts])
    x = np.array([0.5, 1.5, 4.2])
    d = np.linalg.norm((X - x) @ st.cell.direct, axis=1)
    # within one crystal of the box, nothing is missing along b and c; a is one cell wide
    around = np.concatenate([np.linalg.norm((X + [n, 0, 0] - x) @ st.cell.direct, axis=1)
                             for n in (-1, 0, 1)])
    found = Surroundings(st).within(np.append(x, st.q @ x + t), 3.5)
    assert len(found) == (around < 3.5).sum() > 3 and d.min() < 5
    assert np.allclose(sorted(np.linalg.norm(f[1]) for f in found),
                       sorted(around[around < 3.5]), atol=1e-6)
    drawn = Scene(st, t, (1, 3, 8))
    f = drawn.places @ np.linalg.inv(st.cell.direct)
    keep = ((f > -1e-4) & (f < drawn.cells + 1e-4)).all(axis=1)
    assert keep.sum() == len(X)
    ours, theirs = drawn.places[keep], X @ st.cell.direct
    assert max(np.linalg.norm(theirs - p, axis=1).min() for p in ours) < 1e-6
    # the nearest contacts over all phases, each seen at some of them
    g = Geometry(st)
    bonds = [b for b in g.neighbours(0, 3.4) if b.image.atom == 1]
    seen = []
    for i in range(6):
        for j in range(6):
            parts = crystal5(doc, np.array([i / 6 / 8, j / 6 / 3]))
            ti, s = (np.vstack([p[2] for p in side]) for side in (parts[:2], parts[2:]))
            s = np.vstack([s + n for n in product((-1, 0, 1), (-3, 0, 3), (-8, 0, 8))])
            seen.append(np.linalg.norm((ti[:, None] - s[None]) @ st.cell.direct, axis=2).min(1))
    nearest = np.min([b.along for b in bonds], axis=0)
    assert nearest.min() == pytest.approx(np.concatenate(seen).min(), abs=0.06)
    assert nearest.mean() == pytest.approx(np.concatenate(seen).mean(), abs=0.02)


def test_refinement_with_two_modulation_vectors(tmp_path):
    true = structure_from(five(SKEW5))
    H = generate(true, 0.45, 1)
    I = true.intensity(H)[0]
    doc = five(SKEW5)
    doc["atoms"][1]["x"] = [0.352, 0.197, 0.303]
    doc["atoms"][0]["disp"][1]["sin"] = [0.0, 0.015, 0.0]
    r = Refinement(structure_from(doc), Reflections(H, I, np.full(len(I), 0.01 * I.mean()),
                                                    np.ones(len(I), int)), fix=["*.occ"])
    res = r.refine()
    assert res.R1 < 1e-4
    assert np.allclose(r.structure.get(), true.get(), atol=1e-4)
    path = tmp_path / "five.cif"
    write_cif(path, r.structure, res)
    back = structure_from(convert(path)[0])
    assert np.allclose(back.intensity(H)[0], I, rtol=1e-2, atol=1e-3 * I.max())


@pytest.mark.parametrize("W, cell, t0", [(SWAP, CELL, 0.0), (SWAP, CELL, 0.03), (SKEW, CELL, 0.03),
                                         (SWAP, [5.0, 6.0, 4.1, 90, 97, 90], 0.05)])
def test_a_commensurate_composite_is_the_sum_over_the_atoms_of_its_section(W, cell, t0):
    doc = {**document(W, cell), "commensurate": {"t0": t0}}
    st = structure_from(doc)
    assert st.group.commensurate and st.group.period == N and st.frames[1].group.period == 8
    H = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [2, 0, 1, 0], [1, 0, 1, 1], [2, 1, 0, 1],
                  [1, 1, 0, 2], [0, 2, 0, 2], [1, 0, 2, -1], [2, 0, 1, 2], [0, 1, 3, -3],
                  [1, 1, 1, 5], [0, 2, 1, -6]])
    F = st.structure_factors(H)[0]
    Q = st.group.scattering(H)
    stol = st.cell.stol(Q)
    expected = np.zeros(len(H), complex)
    for a, occ, X in crystal(doc, t0):
        f = scattering_factor(a["element"], stol, "xray", None, None)
        expected += f * np.exp(-8 * np.pi**2 * a["U"] * stol**2) * (np.exp(2j * np.pi * Q @ X.T) @ occ)
    expected *= np.exp(2j * np.pi * H[:, 3] * t0) / N
    assert np.allclose(F, expected, atol=2e-4 * abs(F).max())
    value, slope = st.intensity(H, True)
    p = st.get()
    for k in (1, 2, 3, 9, 12):                   # x of Ti, and a wave and x of S
        d = np.zeros(len(p))
        d[k] = 1e-5
        st.set(p + d)
        up = st.intensity(H)[0]
        st.set(p - d)
        assert np.allclose((up - st.intensity(H)[0]) / 2e-5, slope[:, k], atol=2e-5 * abs(slope).max())
    st.set(p)


def test_refinement_of_a_commensurate_composite(tmp_path):
    rng = np.random.default_rng(2)
    lock = {"commensurate": {"t0": 0.03}}
    true = structure_from({**document(), **lock})
    H = generate(true, 0.6, 2)
    assert len(np.unique(true.group.canonical(H), axis=0)) == len(H)
    I = true.intensity(H)[0] / 50
    data = Reflections(H, I + rng.normal(0, 0.01, len(I)), np.full(len(I), 0.01),
                       np.ones(len(I), int))
    doc = {**document(), **lock}
    doc["atoms"][1]["x"] = [0.352, 0.197, 0.303]
    doc["atoms"][1]["disp"] = [{"sin": [0.01, 0.0, 0.01], "cos": [0.0, 0.0, -0.01]}]
    doc["atoms"][0]["x"] = [0.022, 0.049, 0.102]
    st = structure_from(doc)
    r = Refinement(st, data, fix=["*.occ"])
    res = r.refine()
    assert res.converged and res.goof == pytest.approx(1, abs=0.1)
    for name, value in zip(true.names, true.get()):
        if name != "S.occ":
            assert abs(res.values[name] - value) < 5 * res.esds[name] + 1e-9, name
    path = tmp_path / "out.cif"
    write_cif(path, st, res, geometry=Geometry.of(r))
    back = structure_from(convert(path)[0])
    assert back.group.commensurate and back.group.t0 == pytest.approx(0.03)
    assert np.allclose(back.intensity(H)[0], st.intensity(H)[0], rtol=2e-2, atol=1.0)


@pytest.mark.parametrize("W", [SWAP, SKEW])
def test_distances_in_a_commensurate_composite_are_those_of_its_cells(W):
    doc = {**document(W), "commensurate": {"t0": 0.03}}
    st = structure_from(doc)
    g = Geometry(st)
    D = st.cell.direct
    parts = crystal(doc, 0.03)
    half = len(parts) // 2
    for home, other in ((0, 1), (1, 0)):
        bonds = [b for b in g.neighbours(home, 3.6) if b.image.atom == other]
        nearest = np.min([b.along for b in bonds], axis=0)
        ours, theirs = (np.vstack([p[2] for p in side]) for side in
                        ((parts[:half], parts[half:])[::1 if home == 0 else -1]))
        around = np.vstack([theirs + n for n in product((-1, 0, 1), (-1, 0, 1), (-N, 0, N))])
        seen = np.linalg.norm((ours[:, None] - around[None]) @ D, axis=2).min(axis=1)
        assert np.allclose(np.unique(nearest.round(4)), np.unique(seen.round(4)), atol=2e-4)
