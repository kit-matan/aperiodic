"""The kinds of waves that moments can be held to, against the geometry of lines, planes and
circles, and numbers of parameters that can be counted."""
import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate
from aperiodic.refine import Refinement
from aperiodic.restraints import WAVES, Restraints
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

CELL = Cell(5.1, 6.3, 7.7, 82, 103, 95)
UNIT = CELL.direct / CELL.lengths[:, None]
GROUPS = {"P1": ["x1,x2,x3,x4"], "P2": ["x1,x2,x3,x4", "-x1,x2,-x3,-x4"]}


def magnet(waves, kinds=(), group="P1", cell=CELL, q=(.1, .2871, .05)):
    """Atoms with these waves, each a list of (sine, cosine) in space, in Bohr magnetons."""
    rng, unit = np.random.default_rng(1), cell.direct / cell.lengths[:, None]
    held = [{"waves": list(kinds)}] if kinds else []
    return Structure(cell, SuperspaceGroup(GROUPS[group], q), [
        Atom(f"Fe{i}", "Fe", rng.uniform(.05, .45, 3), .01, ion="Fe3+", moment=[0, 0, 0],
             moment_mod=np.array(w) @ np.linalg.inv(unit)) for i, w in enumerate(waves, 1)],
        "neutron", 1.5, restraints=held)


def off(st):
    delta, esd, _, share = Restraints(st).evaluate()
    return float((share * delta**2).sum())


rng = np.random.default_rng(0)
N, A, B = np.linalg.qr(rng.normal(size=(3, 3)))[0]
ALONG = [[(2 * A, .7 * A)], [(-.3 * A, 1.1 * A)]]
LINES = [[(2 * A, .7 * A)], [(-.3 * B, 1.1 * B)]]
PLANE = [[(2 * A, .7 * A + B)], [(-.3 * B, 1.1 * A)]]
SCREWS = [[(2 * A, 2 * B)], [(1.2 * N, -1.2 * A)]]
SPIRAL = [[(2 * A, 2 * B)], [(.6 * A + .8 * B, .8 * A - .6 * B)]]


@pytest.mark.parametrize("waves, true", [
    (ALONG, {"line", "collinear", "coplanar"}), (LINES, {"line", "coplanar"}), (PLANE, {"coplanar"}),
    (SCREWS, {"circle"}), (SPIRAL, {"circle", "coplanar"})])
def test_what_each_kind_means(waves, true):
    for kind in WAVES:
        assert (off(magnet(waves, [kind])) < 1e-9) is (kind in true), kind


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("kind", [["line"], ["collinear"], ["circle"], ["coplanar"],
                                  ["circle", "coplanar"]])
def test_slopes(kind, group):
    """Of the sum of squares, which is all that a refinement sees of a line that turns itself."""
    waves = rng.normal(size=(3, 2, 2, 3))
    cell = CELL if group == "P1" else Cell(5.1, 6.3, 7.7, 90, 103, 90)
    st = magnet(waves, kind, group, cell, (.1, 0, .05) if group == "P2" else (.1, .2871, .05))
    delta, _, J, share = Restraints(st).evaluate()
    slope, p, h = -2 * (share * delta) @ J[:, st.lead:], np.array(st.get()), 1e-5
    for i, name in enumerate(st.names):
        both = []
        for s in (h, -h):
            t = p.copy()
            t[i] += s
            st.set(t)
            both.append(off(st))
        assert (both[0] - both[1]) / (2 * h) == pytest.approx(slope[i], abs=1e-6), name


@pytest.mark.parametrize("waves, kind, free", [
    # 12 numbers of two atoms. A line: two angles, and two amplitudes for each atom
    (ALONG, ["collinear"], 6), (LINES, ["line"], 8), (PLANE, ["coplanar"], 10),
    # a circle: its plane, its size and its phase
    (SCREWS, ["circle"], 8), (SPIRAL, ["circle", "coplanar"], 6)])
def test_how_many_parameters_are_left(waves, kind, free):
    st = magnet(waves, kind)
    _, _, J, share = Restraints(st).evaluate()
    columns = [st.lead + i for i, n in enumerate(st.names) if ".m" in n and n[-1] == "1"]
    assert len(columns) == 12 and share.sum() == pytest.approx(12 - free)
    assert np.linalg.matrix_rank(J[:, columns], tol=1e-6) == 12 - free


def test_the_images_of_an_atom_count_too():
    """A twofold axis along b leaves a wave along b in its line and turns any other."""
    cell, q = Cell(5.1, 6.3, 7.7, 90, 103, 90), (.1, 0, .05)
    along, askew = np.array([0, 1., 0]) * 2, np.array([1., 1., 0])
    b = cell.direct[1] / cell.lengths[1]
    assert off(magnet([[(2 * b, b)]], ["collinear"], "P2", cell, q)) < 1e-12
    tilted = b + np.cross(b, [.3, .1, .5])
    assert off(magnet([[(2 * tilted, tilted)]], ["collinear"], "P2", cell, q)) > .1
    assert off(magnet([[(2 * tilted, tilted)]], ["line"], "P2", cell, q)) < 1e-12


def test_a_helix_from_poor_data():
    """With few reflections the free waves scatter; held to a circle they come out better."""
    true = magnet(SPIRAL)
    H = generate(true, .32, 1)
    I = true.intensity(H)[0]
    s = .05 * I + .03 * I.mean()
    data = Reflections.make(H, I + s * np.random.default_rng(3).standard_normal(len(I)), s)
    sizes = {}
    for kinds in ((), ("circle", "coplanar")):
        st = magnet(np.array(SPIRAL) + np.random.default_rng(5).normal(0, .15, (2, 1, 2, 3)), kinds)
        r = Refinement(st, data, scale=1.0, fix=["scale", "*.occ", "*.U*", "*.[xyz]", "*.m[xyz]"])
        result = r.refine()
        assert result.converged
        S, C = (np.array(st.atoms[0].moment_mod[0]) @ UNIT)
        sizes[kinds] = np.linalg.norm(S), np.linalg.norm(C), S @ C, result
    S, C, dot, result = sizes["circle", "coplanar"]
    assert S == pytest.approx(C, abs=.02) and abs(dot) < .05 and S == pytest.approx(2, abs=.1)
    assert .8 < result.goof < 1.2 and result.n_restraints == 6
