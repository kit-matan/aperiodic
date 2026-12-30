"""Rules between atoms of a composite crystal: rigid bodies, riding atoms, multipoles, restraints.

A subsystem is an ordinary modulated structure in its own cell and q, so what a rule does to its
atoms must be what it does to them there. The slopes by the common cell and q are checked by
moving those.
"""
import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate
from aperiodic.geometry import Geometry
from aperiodic.project import structure_from
from aperiodic.refine import Refinement
from aperiodic.restraints import Restraints
from test_rigid import body, names

CELL, Q = [9.1, 10.2, 11.3, 81, 97, 104], [.1, .27, .83]
SKEW = [[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0]]
ONE = np.eye(4, dtype=int).tolist()
CENTRE = ["-x1,-x2,-x3,-x4"]
CELL5, Q5 = [9.1, 10.2, 11.3, 90, 90, 90], [[0, 0, .83], [0, .37, 0]]
SKEW5 = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 1]]
WAVES5 = [[1, 0], [0, 1], [1, 1]]


def common(several=False):
    out = {"cell": CELL5, "q": Q5, "waves": WAVES5} if several else {"cell": CELL, "q": Q}
    size = 3 + np.size(Q5, 0) if several else 4
    host = {"label": "Ti", "element": "Ti", "x": [.02, .05, .1], "U": .01,
            "disp": [{"sin": [.01, .02, .01], "cos": [0, -.01, .015]}]}
    return {**out, "symmetry": [",".join(f"-x{k + 1}" for k in range(size))],
            "subsystems": [np.eye(size, dtype=int).tolist(), SKEW5 if several else SKEW],
            "atoms": [host]}


def rule(kind, frame, waves, rng):
    """The atoms and the rules, in the cell of `frame`."""
    cell = frame.cell
    if kind == "rigid":
        U = [.03, .04, .05, .005, -.003, .008]
        atoms = body([.1, .2, .3], [.2, .2, .2], "A", cell=cell) \
            + body([1.1, -.4, .8], [.6, .7, .7], "B", cell=cell)
        atoms = [{"label": a.label, "element": "C", "x": a.x, "U": np.array(U)
                  + .002 * np.sin(np.arange(6) + k)} for k, a in enumerate(atoms)]
        rules = {"rigid": [{"atoms": names("A"), "copies": [names("B")], "U": "tls"}]}
    else:
        inv, o = np.linalg.inv(cell.direct), np.array([.3, .4, .5])
        at = {"C1": [0, 0, 0], "N1": [1.5, 0, 0], "N2": [-.5, 1.4, .1], "H1": [-.4, -.5, .8],
              "H2": [-.4, -.5, -.8]}
        atoms = [{"label": k, "element": k[0], "x": o + v @ inv, "U": .02} for k, v in at.items()]
        rules = {"riding": [{"atoms": ["H1", "H2"], "on": "C1", "neighbours": ["N1", "N2"],
                             "distance": .97, "U": 1.2}]}
    for a in atoms:
        a["disp"] = [{"sin": rng.normal(0, .006, 3), "cos": rng.normal(0, .006, 3)}
                     for _ in range(waves)]
    return atoms, rules


def two(kind, several=False, change=None):
    """The composite, and its second subsystem as a crystal of its own."""
    doc = common(several)
    frame = structure_from(doc).frames[1]
    atoms, rules = rule(kind, frame, 3 if several else 2, np.random.default_rng(3))
    if change:
        rules = {**(change(atoms) or {})}
    a = structure_from({**doc, **rules, "atoms": doc["atoms"]
                        + [{**a, "subsystem": 2} for a in atoms]})
    alone = {k: v for k, v in doc.items() if k != "subsystems"}
    b = structure_from({**alone, **rules, "cell": list(frame.cell.parameters),
                        "q": frame.group.q, "atoms": atoms})
    return a, b


def rank(rows):
    return np.linalg.matrix_rank(rows, 1e-6)


CASES = [("rigid", False), ("rigid", True), ("riding", False), ("riding", True)]


@pytest.mark.parametrize("kind, several", CASES)
def test_a_subsystem_obeys_the_rules_of_its_own_crystal(kind, several):
    a, b = two(kind, several)
    n = len(a.atoms[0].names)
    assert np.allclose(a.get()[n:], b.get(), atol=1e-7)
    p = b.get() + 1e-3 * np.random.default_rng(1).normal(size=len(b.names))
    a.set(np.r_[a.get()[:n], p])
    b.set(p)
    assert np.allclose(a.get()[n:], b.get(), atol=1e-7)
    A, B = a.relations()[0], b.relations()[0]
    lead = a.lead
    assert not A[:, lead:lead + n].any()
    A, B = A[:, lead + n:], B[:, lead:]
    assert rank(A) == rank(B) == rank(np.r_[A, B]) > 10


@pytest.mark.parametrize("kind, several", CASES)
def test_the_rows_follow_the_common_cell_and_q(kind, several):
    st = two(kind, several)[0]
    rows, _, _ = st.relations()
    p, c, q = st.get(), np.array(st.cell.parameters), st.q.copy()
    biggest = 0
    for k in range(st.lead):
        ends = []
        for h in (1e-4, -1e-4):
            step = h * np.eye(st.lead)[k]
            st.cell, st.group.q = Cell(*(c + step[:6])), q + step[6:].reshape(q.shape)
            st.set(p)
            ends.append(st.get())
        st.cell, st.group.q = Cell(*c), q
        st.set(p)
        slope = np.r_[np.eye(st.lead)[k], (ends[0] - ends[1]) / 2e-4]
        assert abs(rows @ slope).max() < 1e-4 * abs(rows).max()
        biggest = max(biggest, abs(slope[st.lead:]).max())
    assert biggest > 1e-3


@pytest.mark.parametrize("kind", ["rigid", "riding"])
def test_refinement(kind):
    st = two(kind)[0]
    H = generate(st, .27, 1)
    I = st.intensity(H)[0]
    truth = st.get()
    first = next(k for k, name in enumerate(st.names) if name in ("A0.x", "C1.x"))
    start = truth.copy()
    start[first:first + 3] += .004
    st.set(start)
    r = Refinement(st, Reflections(H, I, np.full(len(I), .01 * I.mean()), np.zeros(len(H), int)),
                   fix=["*.occ"])
    assert r.refine().R1 < 1e-5
    assert np.allclose(st.get(), truth, atol=1e-5)


def test_hydrogens_stay_at_their_distance_with_two_vectors():
    """What is left is of the second order: waves cannot turn a bond without stretching it."""
    st = two("riding", True)[0]
    p, worst = st.get(), []
    waves = [k for k, name in enumerate(st.names) if name.split(".")[1][1:2] in ("s", "c")
             and name[:2] != "Ti"]
    for size in (1, .5, .25):
        now = p.copy()
        now[waves] *= size
        st.set(now)
        seen = [b for b in Geometry(st).neighbours(1, 1.2) if .85 < b.distance[1][0] < 1.1]
        assert len(seen) == 2
        worst.append(max(abs(v[0] - .97) for b in seen for v in b.distance))
    assert worst[0] < .05 and worst[1] < .3 * worst[0] and worst[2] < .3 * worst[1]


def test_atoms_of_two_subsystems_make_no_body():
    doc = common()
    frame = structure_from(doc).frames[1]
    atoms, rules = rule("rigid", frame, 1, np.random.default_rng(3))
    atoms = [{**a, "subsystem": 2 if k else 1} for k, a in enumerate(atoms)]
    with pytest.raises(ValueError, match="different subsystems"):
        structure_from({**doc, "atoms": atoms, **rules})


def test_a_restraint_stays_in_one_subsystem():
    doc = common()
    frame = structure_from(doc).frames[1]
    atoms, _ = rule("riding", frame, 2, np.random.default_rng(3))
    st = structure_from({**doc, "atoms": doc["atoms"] + [{**a, "subsystem": 2} for a in atoms],
                         "restraints": [{"distance": 1.5, "atoms": [[doc["atoms"][0]["label"], "C1"]]}]})
    with pytest.raises(ValueError, match="different subsystems"):
        Restraints(st).evaluate()


def test_multipoles_point_along_the_atoms_of_their_subsystem():
    def change(atoms):
        atoms[0]["multipole"] = {
            "axes": {"x": "N1", "y": "N2"}, "deformation": {"n": [2, 2, 2], "zeta": 3.2},
            "Pv": 3.9, "P": {"10": .1, "20": -.2, "22+": .15, "11-": .1}}
        for a in atoms:
            del a["disp"]
    a, b = two("riding", change=change)
    a.atoms[0].occ = 0
    H = generate(b, .4, 1)
    F = b.structure_factors(H)[0]
    b.atoms[0].multipole.P[:] = 0
    assert abs(b.structure_factors(H)[0] - F).max() > .05
    frame = a.frames[1]
    assert np.allclose(a.structure_factors(H @ frame.W)[0], frame.share * F, atol=1e-8 * abs(F).max())


@pytest.mark.parametrize("several", [False, True])
@pytest.mark.parametrize("spec", [
    {"distance": 1.45, "atoms": [["C1", "N1"]]}, {"angle": 109, "atoms": [["N1", "C1", "N2"]]},
    {"distance": 6, "atoms": [["C1", "N1 2_655"]]}, {"planar": ["C1", "N1", "N2", "H1"]},
    {"similar_U": "*", "within": 1.8}, {"rigid_bond": ["C1", "N1"]}, {"isotropic_U": ["C1"]}],
    ids=lambda s: next(iter(s)))
def test_restraints_are_those_of_the_subsystem(spec, several):
    def change(atoms):
        for k, a in enumerate(atoms):
            a["U"] = .03 + .004 * np.sin(np.arange(6) + k) - np.r_[np.zeros(3), np.full(3, .03)]
        return {"restraints": [spec]}
    a, b = two("riding", several, change)
    n, lead = len(a.atoms[0].names), a.lead
    (d, _, J, u), (e, _, K, v) = (Restraints(st).evaluate() for st in (a, b))
    if "_U" in next(iter(spec)):             # six components each, in axes that differ
        assert (d**2 * u).sum() == pytest.approx((e**2 * v).sum()) and (d**2).sum() > 1e-6
        p = a.get()
        for k in (n + 4, n + 8):
            ends = []
            for h in (1e-6, -1e-6):
                a.set(p + h * np.eye(len(p))[k])
                ends.append(Restraints(a).evaluate()[0])
            assert np.allclose((ends[1] - ends[0]) / 2e-6, J[:, lead + k], atol=1e-5)
        a.set(p)
    else:
        assert len(d) and np.allclose(d, e, atol=1e-9)
        assert np.allclose(J[:, lead + n:], K[:, lead:], atol=1e-6)
    c, q, slopes = np.array(a.cell.parameters), a.q.copy(), []
    for k in range(lead):
        ends = []
        for h in (1e-5, -1e-5):
            step = h * np.eye(lead)[k]
            a.cell, a.group.q = Cell(*(c + step[:6])), q + step[6:].reshape(q.shape)
            ends.append(Restraints(a).evaluate()[0])
        slopes.append(-(ends[0] - ends[1]) / 2e-5)
        a.cell, a.group.q = Cell(*c), q
    assert np.allclose(np.transpose(slopes), J[:, :lead], atol=1e-4, rtol=1e-4)
    assert abs(J[:, :lead]).max() > 1e-4


def test_the_origin_of_a_commensurate_subsystem():
    """As in test_composite.py, but in one section of superspace."""
    from test_composite import document
    st = structure_from({**document(symmetry=("-x1,-x2,x3,x4",)), "commensurate": {"t0": .03}})
    moves, *_ = st.floating()
    H = generate(st, .4, 1)
    _, grad = st.intensity(H, True)
    assert len(moves) and abs(grad @ moves.T).max() < 1e-6 * abs(grad).max()
