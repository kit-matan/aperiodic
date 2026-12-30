"""Atoms that come, go or jump: with two modulation vectors, and from the peaks of a powder."""

import numpy as np
import pytest
from test_solve import drawn, measured, misfit, powder_sums, reflections, stepped

from aperiodic.crenels import along, directions, path, strip, together
from aperiodic.solve import Profile, Solved, solve
from aperiodic.structure import Atom, Cell, Structure
from aperiodic.symmetry import SuperspaceGroup


def waves(*a):
    return np.array(a, float).reshape(2, 2, 3)


def two_vectors(partial):
    """A triclinic crystal with two modulation vectors and one atom that waves describe badly."""
    group = SuperspaceGroup(["-x1,-x2,-x3,-x4,-x5"], [[.182, .07, .318], [.11, .291, -.06]],
                            waves=[[1, 0], [0, 1]])
    atoms = [Atom("Sr1", "Sr", [.18, .11, .27], .01,
                  disp=waves([0, .02, 0], [.01, .012, 0], [.01, 0, .01], [0, 0, .01])),
             Atom("P1", "P", [.42, .31, .71], .01,
                  disp=waves([0, .02, 0], [0, -.02, 0], [0, 0, .01], [.01, 0, 0])),
             Atom("O1", "O", [.33, .74, .62], .015,
                  disp=waves([.02, 0, .01], [0, .02, 0], [0, 0, 0], [.01, 0, .01]))]
    atoms = [a for a in atoms if a.label != partial.label] + [partial]
    return Structure(Cell(5.2, 5.9, 6.4, 84, 104, 95), group, atoms)


def data(st, stol=0.6):
    H = reflections(st.cell, stol, [(m, n) for m in range(-2, 3) for n in range(-2, 3)
                                    if abs(m) + abs(n) <= 2])
    I = measured(st, H)
    return H, I * (1 + .05 * np.random.default_rng(1).normal(size=len(I)))


@pytest.mark.parametrize("contents, atom", [
    ("Sr P O As0.5", Atom("As1", "As", [.94, .37, .81], .015, crenel=[[.3, .5]],
                          strips=[[1, 1]])),
    ("Sr P O Cl0.42", Atom("Cl1", "Cl", [.94, .37, .81], .015, crenel=[[.3, .6], [.1, .7]],
                           strips=[[1, 0], [0, 1]])),
    ("Sr P O", Atom("O1", "O", [.33, .74, .62], .015, crenel=[[.35, 1.], [0, 1]],
                    strips=[[1, 1], [1, 0]], legendre=True,
                    disp=waves([.10, .04, .06], [0, 0, 0], [0, 0, 0], [0, 0, 0])))])
def test_two_modulation_vectors(contents, atom):
    st = two_vectors(atom)
    H, I = data(st)
    s = solve(st.cell, H, I, contents, st.group.vectors, Z=2, name="P -1")
    assert not s.missing and set(s.steps) == {atom.label}
    assert misfit(s.structure, H, I) < 0.06
    found = next(a for a in s.structure.atoms if a.label == atom.label)
    known = {tuple(n): width for n, width in zip(atom.strips, atom.edges[:, 1]) if width < 1}
    for n, width in zip(found.strips, found.edges[:, 1]):
        n = tuple(int(k) for k in n)
        other = tuple(-k for k in n)
        assert width == pytest.approx(known.get(n, known.get(other, 1.0)), abs=0.02)


def test_waves_that_are_enough_with_two_vectors():
    st = two_vectors(Atom("O1", "O", [.33, .74, .62], .015,
                          disp=waves([.02, 0, .01], [0, .02, 0], [0, 0, 0], [.01, 0, .01])))
    H, I = data(st)
    s = solve(st.cell, H, I, "Sr P O", st.group.vectors, Z=2, name="P -1")
    assert not s.steps and all(a.crenel is None for a in s.structure.atoms)
    assert misfit(s.structure, H, I) < 0.06


def test_strips_of_a_density_that_is_known():
    """The strips of an atom that is there where both hold, from its density along t."""
    st = two_vectors(Atom("Cl1", "Cl", [.94, .37, .81], .015, crenel=[[.3, .6], [.1, .7]],
                          strips=[[1, 0], [0, 1]]))

    H = reflections(st.cell, 0.6, [(m, n) for m in range(-3, 4) for n in range(-3, 4)])
    known = Solved(st.cell, st.group, "xray", None, H, st.structure_factors(H)[0], np.zeros(5))
    p = path(known, np.array([.94, .37, .81]))
    strips, edges, share = strip(p)
    assert share > 0.8 and {tuple(abs(n)) for n in strips.astype(int)} == {(1, 0), (0, 1)}
    for n, (centre, width) in zip(strips, edges):
        k = int(np.flatnonzero(n)[0])
        assert width == pytest.approx([.6, .7][k], abs=.06)
        assert abs((centre * n[k] - [.3, .1][k] + .5) % 1 - .5) < .04
    x, _, off = along(p, strips, edges, 1, st.cell.direct)
    assert np.linalg.norm((x - [.94, .37, .81]) @ st.cell.direct) < 0.05 and off < 1e-2


def test_directions():
    assert len(directions(1)) == 1
    two = {tuple(int(k) for k in n) for n in directions(2)}
    assert {(1, 0), (0, 1), (1, 1), (1, -1)} <= two | {tuple(-k for k in n) for n in two}


@pytest.mark.parametrize("contents, widths, partial", [
    ("Sr P O2 F0.8", {"F": 0.4}, [Atom("F1", "F", [.05, .33, .45], .015, crenel=(.3, .4))]),
    ("Sr P O2", {"O": 1.0}, [Atom("O1", "O", [.33, .24, .62], .015, crenel=(.35, 1.),
                                  disp=[[[.05, .02, .03], [0, 0, 0]]], legendre=True)]),
    ("Sr P O2", {}, [])])
@pytest.mark.parametrize("pattern", [False, True])
def test_powders(contents, widths, partial, pattern):
    """Main reflections and first satellites, many of them in one peak."""
    st = stepped(*partial)
    shared = powder_sums(st)
    if pattern:
        shared.profile = Profile.of(*drawn(shared, st))
    s = solve(st.cell, None, None, contents, st.q, shared=shared, Z=4, name="C 1 2/m 1")
    found = {a.element: a for a in s.structure.atoms}
    assert not s.missing and sorted(found) == sorted(a.element for a in st.atoms)
    assert {k for k, a in found.items() if a.crenel is not None} == set(widths)
    for name, width in widths.items():
        assert found[name].crenel[1] == pytest.approx(width, abs=0.02)
        assert found[name].label in s.steps
    assert s.R < 0.03


def test_the_density_near_an_atom_is_that_of_the_sum():
    """Taken apart into sums over h, k and l; against the sum over all reflections."""
    from types import SimpleNamespace

    from aperiodic.crenels import Layers
    rng = np.random.default_rng(0)
    H = np.unique(np.c_[rng.integers(-4, 5, (90, 3)), rng.integers(-2, 3, 90)], axis=0)
    c = rng.normal(size=len(H)) + 1j * rng.normal(size=len(H))
    q = np.array([[.1, .27, .4]])
    density = SimpleNamespace(H=H, c=c, weight=rng.uniform(size=len(H)),
                              structure=SimpleNamespace(group=SuperspaceGroup([], q)))
    y, t = rng.uniform(size=(7, 3)), np.array([[0.], [.3], [.85]])
    x4 = (y @ q.T) + t.T
    want = np.einsum("h,hyt->yt", density.weight * c, np.exp(-2j * np.pi * (
        (H[:, :3] @ y.T)[:, :, None] + H[:, 3, None, None] * x4))).real
    assert Layers(density, t).at(y) == pytest.approx(want, abs=1e-10)


@pytest.mark.parametrize("wave, accepted", [(0.01, True), (0.04, False)])
def test_atoms_that_jump_are_worth_it_only_together(wave, accepted):
    """Sawtooths of O1 and P1 lower wR2 by 0.014 each, too little alone, and that of Sr1 by
    nothing; another wave lowers it by `wave`, so that waves may do as well."""
    class Fits:
        def fit(self, structure, full=False):
            jump = {a.label for a in structure.atoms if a.crenel is not None}
            more = sum(len(a.disp) > 1 for a in structure.atoms if a.crenel is None)
            return 0.30 - 0.014 * len(jump & {"O1", "P1"}) - wave / 2 * more, structure

    group = SuperspaceGroup(["-x1,-x2,-x3,-x4"], [[.182, .07, .318]])
    atoms = [Atom(name, name[:-1], x, .01, disp=np.full((1, 2, 3), .01)) for name, x in [
        ("Sr1", [.18, .11, .27]), ("P1", [.42, .31, .71]), ("O1", [.33, .74, .62])]]
    structure = Structure(Cell(5.2, 5.9, 6.4, 84, 104, 95), group, atoms)
    single = [(0.30 - 0.014 * (i > 0), i, "a sawtooth",
               Atom(a.label, a.element, a.x, .01, crenel=(.3, 1.), disp=a.disp, legendre=True))
              for i, a in reversed(list(enumerate(atoms)))]
    R, model, names = together(Fits(), structure, single, 0.30, 0.05)
    assert names == ({"O1": "a sawtooth", "P1": "a sawtooth"} if accepted else {})
    assert {a.label for a in model.atoms if a.crenel is not None} == set(names)
    assert R == pytest.approx(0.272 if accepted else 0.30)
