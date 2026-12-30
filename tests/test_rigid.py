"""Rigid bodies, copies and TLS against bodies built by hand."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from aperiodic.cell import Cell
from aperiodic.data import Reflections
from aperiodic.project import structure_from
from aperiodic.refine import Refinement, null_space
from aperiodic.rigid import dihedral, fold, hinges, superpose, tls_matrix
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

CELL = Cell(9.1, 10.2, 11.3, 81, 97, 104)
SHAPE = np.array([[0, 0, 0], [1.4, 0, .1], [2.1, 1.2, 0], [.3, -.7, 1.1], [-1, .4, .5]])
CHAIN = np.array([[0, 0, 0], [1.5, 0, 0], [2.1, 1.35, .2], [-.6, -1.2, .7], [-.5, .4, -1.35]])
TRICLINIC = ("x,y,z", "-x,-y,-z")


def body(turn, at, prefix, hand=1, shape=SHAPE, cell=CELL, **kw):
    X = hand * shape @ Rotation.from_rotvec(turn).as_matrix().T
    return [Atom(f"{prefix}{i}", "C", v, **kw)
            for i, v in enumerate(X @ np.linalg.inv(cell.direct) + at)]


def group(ops=TRICLINIC):
    return SuperspaceGroup(list(ops))


def names(prefix):
    return [f"{prefix}{i}" for i in range(len(SHAPE))]


def two(hand=1, **spec):
    U = np.array([3, 4, 5, .5, -.3, .8]) * .01
    shape = CHAIN if "torsions" in spec else SHAPE
    atoms = body([.1, .2, .3], [.2, .2, .2], "A", U=U, shape=shape) \
        + body([1.1, -.4, .8], [.6, .7, .7], "B", hand, U=U, shape=shape)
    for k, a in enumerate(atoms):
        a.U += .002 * np.sin(np.arange(6) + k)
    return Structure(CELL, group(), atoms,
                     rigid=[{"atoms": names("A"), "copies": [names("B")], **spec}])


def distances(st, prefix):
    X = np.array([a.x for a in st.atoms if a.label[0] == prefix]) @ st.cell.direct
    return np.linalg.norm(X[:, None] - X[None], axis=2)


def moves(rows):
    return null_space(rows, rows.shape[1])[0]


def free(st):
    rows, *_ = st.relations()
    return rows.shape[1] - np.linalg.matrix_rank(rows, 1e-6)


def test_superpose_finds_the_turn():
    R = Rotation.from_rotvec([.4, 2, -1]).as_matrix()
    for hand in (1, -1):
        found, c, d = superpose(SHAPE, hand * SHAPE @ R.T + [1, 2, 3], np.ones(5), hand)
        assert np.allclose(found, hand * R)
        assert np.allclose((SHAPE - c) @ found.T + d, hand * SHAPE @ R.T + [1, 2, 3])


def test_tls_matrix_is_the_mean_square_of_the_motion():
    """U of atoms moved by random translations t and rotations w, u = t + w x r."""
    rng = np.random.default_rng(1)
    moves = rng.normal(size=(400, 6)) @ rng.normal(size=(6, 6)) * .1
    t, w = moves[:, :3], moves[:, 3:]
    T, L, S = t.T @ t / 400, w.T @ w / 400, w.T @ t / 400
    pack = [[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    U = tls_matrix(SHAPE) @ np.r_[T[tuple(pack)], L[tuple(pack)], S.ravel()]
    for r, u in zip(SHAPE, U):
        move = t + np.cross(w, r)
        assert np.allclose(u, (move.T @ move / 400)[tuple(pack)])
    # the trace of S cannot be known, so 20 of the 21 count
    assert np.linalg.matrix_rank(tls_matrix(SHAPE).reshape(-1, 21)) == 20


@pytest.mark.parametrize("hand", [1, -1])
def test_copies_follow_the_first_body(hand):
    st = two(hand, U="same")
    p = np.array(st.get())
    st.set(p + np.random.default_rng(0).normal(0, .004, len(p)))
    assert np.allclose(distances(st, "A"), distances(st, "B"), atol=1e-9)
    assert ("inverted" in st.bodies[0].report()[0]) == (hand < 0)
    # the same U along the same bond of both bodies
    X = np.array([a.x for a in st.atoms])
    values = []
    for k in (0, 5):
        n = (X[k + 1] - X[k]) @ CELL.direct
        s = CELL.direct * CELL.reciprocal_lengths[:, None]
        a = st.atoms[k + 1].U
        M = s.T @ np.array([[a[0], a[3], a[4]], [a[3], a[1], a[5]], [a[4], a[5], a[2]]]) @ s
        values.append(n @ M @ n)
    assert values[0] == pytest.approx(values[1])
    # one shape, six of the pose, five U of six, ten occupancies, the cell and q
    assert free(st) == 9 + 15 + 6 + 30 + 10
    assert free(two(hand, shape="fixed")) == 9 + 12 + 60 + 10
    assert free(two(hand, shape="fixed", size="free")) == 9 + 14 + 60 + 10


@pytest.mark.parametrize("spec", [{}, {"shape": "fixed"}, {"U": "same", "occ": "same"},
                                  {"U": "tls"}, {"shape": "fixed", "size": "free"},
                                  {"shape": "fixed", "torsions": "all", "U": "libration"},
                                  {"shape": "fixed", "torsions": [["A0", "A1"]], "U": "one",
                                   "motion": [1, 1]}])
def test_the_rows_are_the_derivative_of_the_rules(spec):
    st = two(**spec)
    rows, *_ = st.relations()
    p = np.array(st.get())
    b = st.bodies[0]
    assert np.allclose(b.project(b._gather(), st.cell, st.q)[0], b._gather(), atol=1e-9)
    N = moves(rows[:, 9:])
    rng = np.random.default_rng(3)
    for _ in range(3):
        step = N @ rng.normal(size=N.shape[1])
        step *= 1e-4 / abs(step).max()
        ends = []
        for sign in (1, -1):
            st.set((p + sign * step))
            ends.append(np.array(st.get()))
        # what the relations allow is not taken back
        assert np.allclose((ends[0] - ends[1]) / 2, step, atol=2e-8)
        st.set(p)


def test_counts_with_tls():
    st = two(U="tls")
    # 15 shape + 6 pose, 20 for each body's T, L and S, 10 occupancies
    assert free(st) == 9 + 21 + 40 + 10
    assert len(st.bodies[0].report()) == 3
    st = Structure(CELL, group(), body([.1, .2, .3], [.2, .2, .2], "A"),
                   rigid=[{"atoms": names("A"), "occ": "same"}])
    assert free(st) == 9 + 6 + 5 + 1


def test_bonds_that_turn():
    hinged = hinges(CHAIN, ["C"] * 5, "all")
    assert [h.ends[1:3] for h in hinged] == [[0, 1]] and list(hinged[0].side) == [2]
    turned = fold(CHAIN, hinged, np.array([[.7]]))[0]
    ends = hinged[0].ends
    assert dihedral(turned[ends]) - dihedral(CHAIN[ends]) == pytest.approx(.7)
    far = [np.linalg.norm(X[:, None] - X[None], axis=2) for X in (CHAIN, turned)]
    assert np.allclose(far[0][:3, :3], far[1][:3, :3]) and abs(far[0] - far[1])[2, 3] > .1
    # two bodies, one mirrored, each with an angle of its own, found from atoms a little off
    rng = np.random.default_rng(5)
    atoms = body([.1, .2, .3], [.2, .2, .2], "A", U=.02, shape=turned) \
        + body([1.1, -.4, .8], [.6, .7, .7], "B", -1, U=.03,
               shape=fold(CHAIN, hinged, np.array([[-2.]]))[0])
    exact = np.array([a.x for a in atoms])
    for a in atoms:
        a.x = a.x + rng.normal(size=3) * .001
    spec = {"atoms": names("A"), "copies": [names("B")], "shape": CHAIN.tolist(),
            "torsions": [["A0", "A1"]], "U": "libration", "motion": [1, 1]}
    st = Structure(CELL, group(), atoms, rigid=[spec])
    assert np.allclose([a.x for a in st.atoms], exact, atol=.003)
    lines = st.bodies[0].report()
    start = np.degrees(dihedral(CHAIN[ends]))
    assert float(lines[1].split()[-2]) == pytest.approx(start + np.degrees(.7), abs=1)
    assert float(lines[2].split()[-2]) == pytest.approx(np.degrees(2.) - start - 360,
                                                           abs=1)
    # twice six of the pose and one angle, one T and one L for both, the occupancies
    assert free(st) == 9 + 14 + 2 + 10
    spec["U"] = "one"
    assert free(Structure(CELL, group(), atoms, rigid=[spec])) == 9 + 14 + 1 + 10


def test_one_libration_is_a_round_tls():
    t, l = .02, .004
    X = SHAPE - SHAPE.mean(0)
    M = [t * np.eye(3) + l * (r @ r * np.eye(3) - np.outer(r, r)) for r in X]
    s = np.linalg.inv(CELL.direct * CELL.reciprocal_lengths[:, None])
    turn = Rotation.from_rotvec([.1, .2, .3]).as_matrix()
    U = [s.T @ turn @ m @ turn.T @ s for m in M]
    atoms = [Atom(a.label, "C", a.x, U=[u[0, 0], u[1, 1], u[2, 2], u[0, 1], u[0, 2], u[1, 2]])
             for a, u in zip(body([.1, .2, .3], [.2, .2, .2], "A"), U)]
    before = np.array([a.U for a in atoms])
    st = Structure(CELL, group(), atoms, rigid=[{"atoms": names("A"), "U": "libration"}])
    assert np.allclose([a.U for a in st.atoms], before, atol=1e-10)
    assert st.bodies[0].report() == ["A0...: T 0.0200 A^2, L 13.13 degrees^2, in all directions"]


def test_a_body_on_a_mirror():
    """A flat body with atoms on the mirror keeps its shape, and its atoms their sites."""
    cell = Cell(9, 10, 11, 90, 100, 90)
    flat = np.array([[0, 0, 0], [1.4, 0, 0], [2.1, 0, 1.2], [.7, .9, .5]])
    atoms = body([0, .3, 0], [.2, 0, .2], "A", shape=flat, cell=cell)
    st = Structure(cell, group(("x,y,z", "x,-y,z")), atoms,
                   rigid=[{"atoms": [a.label for a in atoms]}])
    before = distances(st, "A")
    p = np.array(st.get())
    st.set(p + np.random.default_rng(0).normal(0, .003, len(p)))
    assert np.allclose(distances(st, "A"), before, atol=1e-7)
    assert all(abs(a.x[1]) < 1e-9 for a in st.atoms[:3])
    rows, *_ = st.relations()
    moving = moves(rows[:, 9:])
    x = [i for i, n in enumerate(st.names) if n.split(".")[-1] in "xyz"]
    assert np.linalg.matrix_rank(moving[x], 1e-6) == 3       # x, z and the turn about b


def crystal_data(st, dmin=.9):
    r = np.arange(-14, 15)
    h = np.array(np.meshgrid(r, r, r)).reshape(3, -1).T
    h = h[(st.cell.stol(h) < .5 / dmin) & (st.cell.stol(h) > 0)]
    h = h[(h[:, 0] > 0) | (h[:, 0] == 0) & ((h[:, 1] > 0) | (h[:, 1] == 0) & (h[:, 2] > 0))]
    hklm = np.hstack([h, np.zeros((len(h), 1), int)])
    F2 = st.intensity(hklm)[0]
    sigma = .02 * F2 + .02 * F2.mean()
    y = F2 + 1e-3 * sigma * np.random.default_rng(0).normal(size=len(h))
    return Reflections(hklm, y, sigma, np.zeros(len(h), int))


@pytest.mark.parametrize("spec", [{"U": "same"}, {"U": "tls", "shape": "fixed"}])
def test_refinement_recovers_the_bodies(spec):
    true, st = two(**spec), two(**spec)
    p = np.array(st.get())
    x = [i for i, n in enumerate(st.names) if n.split(".")[1] in ("x", "y", "z")]
    p[x] += np.random.default_rng(5).normal(0, .003, len(x))
    if spec.get("shape") == "fixed":                 # else the shape itself is refined
        st.set(p)
        assert np.allclose(distances(st, "A"), distances(true, "A"), atol=1e-6)
    st.set(p)
    r = Refinement(st, crystal_data(true), scale=1.0, fix=["*.occ"])
    result = r.refine()
    assert result.converged and result.R1 < 1e-4
    assert result.n_parameters == 1 + (15 + 6 + 30 if spec["U"] == "same" else 12 + 40)
    assert np.allclose(st.get(), true.get(), atol=2e-5)
    assert all(v > 0 for k, v in result.esds.items() if k[0] == "B" and k.endswith((".x", "11")))


def test_waves_are_those_of_a_whole_body():
    """Translation and rotation waves of the body as a whole are left alone, others are not."""
    from aperiodic.rigid import cross_matrix
    q = np.array([.1, .27, .33])
    g = SuperspaceGroup(["x1,x2,x3,x4", "-x1,-x2,-x3,-x4"], q=q)
    atoms = body([.1, .2, .3], [.2, .2, .2], "A")
    X = np.array([a.x for a in atoms])
    centre = X.mean(0)
    rng = np.random.default_rng(2)
    t, w = (rng.normal(0, s, 3) + 1j * rng.normal(0, s, 3) for s in (.05, .03))
    # displacement at x4 of the centre; the atom sees it at x4 + q.(x - centre)
    u = t + cross_matrix((X - centre) @ CELL.direct) @ w
    u = u * np.exp(-2j * np.pi * (X - centre) @ q)[:, None] @ np.linalg.inv(CELL.direct)
    for a, v in zip(atoms, u):
        a.disp = np.array([[-v.imag, v.real]])
        a.names = a._names()
    want = [a.disp.copy() for a in atoms]
    st = Structure(CELL, g, atoms, rigid=[{"atoms": names("A")}])
    assert np.allclose([a.disp for a in st.atoms], want, atol=1e-9)
    # rigid at every moment: the distances change only in second order of the rotation
    base = distances(st, "A")
    for tt in np.linspace(0, 1, 7, endpoint=False):
        now = np.array([a.x + a.disp[0, 0] * np.sin(2 * np.pi * (tt + a.x @ q))
                        + a.disp[0, 1] * np.cos(2 * np.pi * (tt + a.x @ q)) for a in st.atoms])
        d = np.linalg.norm((now[:, None] - now[None]) @ CELL.direct, axis=2)
        assert abs(d - base).max() < .02
    st.atoms[0].disp[0, 0, 0] += .02
    st.set(np.array(st.get()))
    assert abs(st.atoms[0].disp[0] - want[0][0]).max() < .019
    rows, *_ = st.relations()
    names_ = [i for i, n in enumerate(st.names) if n.split(".")[-1][:2] in
              ("xs", "xc", "ys", "yc", "zs", "zc")]
    assert np.linalg.matrix_rank(moves(rows[:, 9:])[names_], 1e-6) >= 12
    # with waves of their own the atoms keep any, and each of the 30 numbers is free
    for a, v in zip(atoms, want):
        a.disp = v.copy()
    atoms[0].disp[0, 0, 0] += .02
    loose = Structure(CELL, g, atoms, rigid=[{"atoms": names("A"), "waves": "free"}])
    loose.set(np.array(loose.get()))
    assert np.allclose([a.disp for a in loose.atoms], [a.disp for a in atoms])
    assert np.isclose(loose.atoms[0].disp[0, 0, 0], want[0][0, 0, 0] + .02)
    rows, *_ = loose.relations()
    waves = [i for i, n in enumerate(loose.names) if n.split(".")[-1][:2] in
             ("xs", "xc", "ys", "yc", "zs", "zc")]
    assert np.linalg.matrix_rank(moves(rows[:, 9:])[waves], 1e-6) == 30


@pytest.mark.parametrize("bad, message", [
    ({"atoms": ["A0", "Z"]}, "no atom 'Z'"),
    ({"atoms": ["A0"]}, "at least two"),
    ({"atoms": names("A"), "copies": [names("B")[:3]]}, "as many"),
    ({"atoms": names("A"), "copies": [[f"B{i}" for i in (2, 3, 0, 4, 1)]]},
     "right order"),
    ({"atoms": ["A0", "A0", "A1"]}, "named twice"),
    ({"atoms": names("A"), "shape": "free"}, "nothing is held"),
    ({"atoms": names("A"), "U": "same"}, "needs copies"),
    ({"atoms": names("A"), "U": "TLS"}, "U is free"),
    ({"atoms": ["A0", "A1"], "U": "tls"}, "in line"),
    ({"atoms": names("A"), "shape": [[0, 0, 0]]}, "three numbers"),
    ({"atoms": names("A"), "torsions": [["A0", "A3"]]}, "in a ring"),
    ({"atoms": names("A"), "torsions": [["A0", "B1"]]}, "two atoms of the first body"),
    ({"atoms": names("A"), "torsions": [["A2", "A4"]]}, "so it is none"),
    ({"atoms": names("A"), "torsions": [["A1", "A2"]]}, "no atoms on one of its sides"),
    ({"atoms": names("A"), "torsions": "all", "U": "tls", "shape": "free"}, "a fixed shape"),
    ({"atoms": names("A"), "copies": [names("B")], "shape": "fixed", "torsions": "all",
      "U": "tls", "motion": [1, 1]}, "cannot share"),
    ({"atoms": names("A"), "waves": "own"}, "waves is body or free"),
])
def test_what_makes_no_sense_is_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        Structure(CELL, group(), [Atom(a.label, "C", a.x) for a in two().atoms], rigid=[bad])


def test_overlapping_and_riding_bodies_are_refused():
    atoms = [Atom(a.label, "C", a.x) for a in two().atoms]
    with pytest.raises(ValueError, match="two rigid bodies"):
        Structure(CELL, group(), atoms, rigid=[{"atoms": ["A0", "A1"]}, {"atoms": ["A1", "A2"]}])


def test_bodies_that_share_their_motion():
    """The third moves like the first, turned with it; the second has a motion of its own."""
    U = np.array([3, 4, 5, .5, -.3, .8]) * .01
    turns = [.1, .2, .3], [1.1, -.4, .8], [-.6, .9, .2]
    atoms = [a for t, at, k in zip(turns, ([.2, .2, .2], [.6, .7, .7], [.1, .7, .4]), "ABC")
             for a in body(t, at, k, U=U)]
    st = Structure(CELL, group(), atoms, rigid=[
        {"atoms": names("A"), "copies": [names("B"), names("C")], "U": "tls",
         "motion": [1, 2, 1]}])
    S = CELL.direct * CELL.reciprocal_lengths[:, None]
    own = []
    for k, t in enumerate(turns):
        R = Rotation.from_rotvec(t).as_matrix()
        own.append([R.T @ S.T @ np.array([[u[0], u[3], u[4]], [u[3], u[1], u[5]],
                                          [u[4], u[5], u[2]]]) @ S @ R
                    for u in (a.U for a in st.atoms[5 * k:5 * k + 5])])
    assert np.allclose(own[0], own[2]) and not np.allclose(own[0], own[1], atol=1e-3)
    # 15 coordinates, two turns and two shifts, and twice T, L and S without its trace
    assert free(st) == 9 + 15 + 12 + 40 + 15


def test_from_yaml():
    doc = {"cell": list(CELL.parameters), "symmetry": list(TRICLINIC),
           "atoms": [{"label": a.label, "element": "C", "x": a.x.tolist(), "U": .02}
                     for a in two().atoms],
           "rigid": [{"atoms": names("A"), "copies": [names("B")], "shape": "fixed"}]}
    assert np.allclose(*(distances(structure_from(doc), p) for p in "AB"))
    with pytest.raises(ValueError, match="rigid"):
        structure_from({**doc, "rigid": [{"atoms": names("A"), "copy": []}]})
