"""Local symmetry of rigid bodies: point groups, how they are found, and what they leave free."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from aperiodic.cell import Cell
from aperiodic.local import LocalSymmetry, point_group, self_symmetries
from aperiodic.structure import Atom, Structure, u_matrix
from aperiodic.symmetry import SuperspaceGroup
from test_rigid import free

CELL = Cell(12.1, 13.2, 14.3, 81, 97, 104)
SIZES = {"1": 1, "-1": 2, "2": 2, "m": 2, "2/m": 4, "222": 4, "mm2": 4, "mmm": 8, "4": 4, "-4": 4,
         "4/m": 8, "422": 8, "4mm": 8, "-42m": 8, "4/mmm": 16, "3": 3, "-3": 6, "32": 6, "3m": 6,
         "-3m": 12, "6": 6, "-6": 6, "6/m": 12, "622": 12, "6mm": 12, "-6m2": 12, "6/mmm": 24,
         "23": 12, "m-3": 24, "432": 24, "-43m": 24, "m-3m": 48, "5": 5, "-5": 10, "5m": 10,
         "52": 10, "-5m": 20, "-10m2": 20, "-8m2": 16, "235": 60, "m-3-5": 120}


@pytest.mark.parametrize("symbol, size", SIZES.items())
def test_point_groups(symbol, size):
    G = point_group(symbol)
    assert len(G) == size
    assert np.allclose(G @ np.swapaxes(G, 1, 2), np.eye(3))


@pytest.mark.parametrize("symbol", ["", "7x", "0m", "-4/m", "cubic"])
def test_unknown_point_groups(symbol):
    with pytest.raises(ValueError, match="unknown point group"):
        point_group(symbol)


def orbit(symbol, *points):
    """The atoms that a point group makes of these points; each once."""
    out, kinds = [], []
    for k, p in enumerate(points):
        for R in point_group(symbol):
            x = R @ np.array(p, float)
            if all(np.linalg.norm(x - v) > 1e-6 for v in out):
                out.append(x)
                kinds.append("CNOF"[k])
    return np.array(out), kinds


@pytest.mark.parametrize("symbol", ["2", "m", "mm2", "222", "mmm", "-3m", "4/mmm", "6/mmm", "5m",
                                    "-5m", "-43m", "m-3m", "-4", "32", "235", "m-3-5"])
def test_found_again_and_repaired(symbol):
    """A shape bent by 0.05 A gets its symmetry back, wherever its axes point."""
    X, kinds = orbit(symbol, (2.1, 0.95, 0.5), (0.4, 2.5, -0.9))
    if len(X) > 130:
        X, kinds = orbit(symbol, (2.1, 0.95, 0.5) if symbol != "m-3-5" else (0, 0, 3.5))
    rng = np.random.default_rng(3)
    turn = Rotation.random(random_state=1).as_matrix()
    bent = X @ turn.T + rng.normal(scale=0.03, size=X.shape) + [1, 2, 3]
    s = LocalSymmetry(bent, kinds, symbol)
    assert len(s.matrices) == len(point_group(symbol))
    # exact: the images fall on atoms, and the matrices multiply as a group
    for R, to in zip(s.matrices, s.images):
        assert np.allclose(s.ideal @ R.T, s.ideal[to], atol=1e-10)
        assert np.allclose(R @ R.T, np.eye(3))
    assert np.sqrt((s.away**2).sum(0).mean() / len(X)) < 0.08
    assert np.allclose(s.symmetrise(s.ideal), s.ideal)


def test_highest_and_a_choice_of_axes():
    X, kinds = orbit("m-3m", (2, 0, 0))                          # an octahedron
    assert len(LocalSymmetry(X, kinds).matrices) == 48
    squashed = X * [1, 1, 1.4]
    assert len(LocalSymmetry(squashed, kinds, tolerance=0.1).matrices) == 16
    with pytest.raises(ValueError, match="do not have the local symmetry m-3m"):
        LocalSymmetry(squashed, kinds, "m-3m", tolerance=0.1)
    a, b = (int(np.argmin(np.linalg.norm(X - x, axis=1))) for x in ([2, 0, 0], [0, 2, 0]))
    s = LocalSymmetry(X, kinds, "2", {a: b})
    axis = np.linalg.eigh(s.matrices.sum(0))[1][:, -1]           # halfway between them
    assert abs(axis @ [1, 1, 0]) / 2**.5 == pytest.approx(1)


def test_atoms_in_line_and_different_elements():
    with pytest.raises(ValueError, match="not in line"):
        self_symmetries(np.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0.]]), "COC")
    X = np.array([[1, 0, 0], [-1, 0, 0], [0, 1.5, 0]]) - [0, 0.5, 0]      # like water
    assert len(self_symmetries(X, "HHO")) == 4                   # mm2
    assert len(self_symmetries(X, "HDO")) == 2                   # m


# In a structure -------------------------------------------------------------------------
def crystal(symmetry, copies=False, U=0.03, noise=0.03, spec=None, points=((1.4, 0.3, 0.2),)):
    X, kinds = orbit("mmm", *points)
    rng = np.random.default_rng(5)
    atoms, rigid = [], None
    for k in range(1 + copies):
        turn = Rotation.random(random_state=k).as_matrix()
        Y = (X + rng.normal(scale=noise, size=X.shape)) @ turn.T
        for i, x in enumerate(Y @ np.linalg.inv(CELL.direct) + [0.2 + 0.45 * k, 0.3, 0.4]):
            atoms.append(Atom(f"{'AB'[k]}{i}", kinds[i], x, U=np.array(U)))
    names = [[f"{'AB'[k]}{i}" for i in range(len(X))] for k in range(1 + copies)]
    rigid = {"atoms": names[0], "symmetry": symmetry, **(spec or {})}
    if copies:
        rigid["copies"] = names[1:]
    return Structure(CELL, SuperspaceGroup(["x,y,z", "-x,-y,-z"]), atoms, rigid=[rigid])


def shape(st, prefix):
    X = np.array([a.x for a in st.atoms if a.label[0] == prefix]) @ st.cell.direct
    return np.sort(np.linalg.norm(X[:, None] - X[None], axis=2), axis=1)


@pytest.mark.parametrize("symmetry, coordinates", [("mmm", 6 + 3), ("mm2", 6 + 5), ("222", 6 + 6),
                                                   ("2", 6 + 10), ("-1", 6 + 9)])
def test_degrees_of_freedom(symmetry, coordinates):
    """Place and turn, and what the point group leaves of the shape of eight atoms: three
    coordinates for each independent atom, less the shifts and turns that commute with it."""
    st = crystal({"group": symmetry, "tolerance": 0.4})
    assert free(st) - st.lead == 2 * len(st.atoms) + coordinates


def test_the_shape_obeys():
    st = crystal("mmm")
    d = shape(st, "A")
    assert np.allclose(d, d[0], atol=1e-6)


def test_copies_share_the_symmetrical_shape():
    st = crystal("mmm", copies=True)
    a, b = shape(st, "A"), shape(st, "B")
    assert np.allclose(a, a[0], atol=1e-6) and np.allclose(a, b, atol=1e-6)
    assert free(st) - st.lead == 2 * len(st.atoms) + 6 + 6 + 3


def test_equal_u():
    """`U: same`: the U of equivalent atoms are one U, turned."""
    U = np.array([.03, .05, .04, .004, -.003, .006])
    st = crystal("mmm", U=U, copies=True, spec={"U": "same"})
    values = []
    S = st.cell.direct * st.cell.reciprocal_lengths[:, None]
    for a in st.atoms:
        values.append(np.linalg.eigvalsh(S.T @ u_matrix(a.U) @ S))
    assert np.allclose(values, values[0], atol=1e-7)
    # occupancies, 2 x (place and turn), three coordinates and six U
    assert free(st) - st.lead == len(st.atoms) + 12 + 3 + 6


def test_ideal_and_fixed():
    st = crystal("mmm", spec={"shape": "fixed"})
    d = shape(st, "A")
    assert np.allclose(d, d[0], atol=1e-6) and free(st) - st.lead == 2 * len(st.atoms) + 6


@pytest.mark.parametrize("symmetry, message", [
    ("m-3m", "do not have the local symmetry"), ("8x", "unknown point group"),
    ({"group": "2", "maps": {"A0": "Z"}}, "not both in"), ({"axis": 1}, "group, maps")])
def test_refusals(symmetry, message):
    with pytest.raises(ValueError, match=message):
        crystal(symmetry)
