"""Molecules of a Jana .m40 file against atoms placed here by scipy's rotations."""
import numpy as np
from scipy.spatial.transform import Rotation
from test_jana import atom, numbers, write

from aperiodic.cell import Cell
from aperiodic.jana import convert
from aperiodic.project import Project
from aperiodic.rigid import _unpack

CELL = Cell(9.1, 10.2, 11.3, 81, 97, 104)
S = CELL.direct * CELL.reciprocal_lengths[:, None]
M50 = ["cell 9.1 10.2 11.3 81 97 104", "lattice P", "symmetry x y z", "symmetry -x -y -z",
       "atom C atradius 0.77", "atom H atradius 0.3", "atom I atradius 1.4"]
MODEL = {"I1": (.31, .22, .18), "C1": (.42, .29, .24), "C2": (.27, .36, .31), "C3": (.36, .1, .29)}
CENTRE = np.array([.33, .25, .27])
T, L = np.array([12, 9, 15, 2, -1, 3]) / 1e3, np.array([3, 5, 2, .5, 1, -.7]) / 1e3
POSES = [(1, .7, (0, 0, 0), (0, 0, 0)), (-1, .3, (25, -40, 70), (.32, .41, .28))]


def molecule(poses, itf=1, after=(), flags="0000111", waves=""):
    """The .m40 file; `after` holds the lines behind each pose."""
    kind = {"I": 3, "C": 1, "H": 2}
    lines = ["    0    1    0    1", f"{len(MODEL):5d}{len(poses):5d}",
             *numbers([1, 0, 0, 0, 0, 0], "100000"), *numbers([0] * 6),
             "Mol       1 1".ljust(27) + "".join(f"{v:9.6f}" for v in CENTRE)]
    for name, x in MODEL.items():
        lines += atom(name, kind[name[0]], itf, 1, x, .02 if itf else 0, "0111100000")
    for k, (sign, occ, angles, shift) in enumerate(poses):
        lines += [f"{f'pos#{k + 1}':<8}{sign:3d}  0  {occ:9.6f}".ljust(60) + waves,
                  "".join(f"{v:9.3f}" for v in angles).ljust(27)
                  + "".join(f"{v:9.6f}" for v in shift).ljust(33) + flags, *after]
    return lines


def placed(sign, angles, shift):
    """Cartesian (turn, arms, centre) of a position."""
    R = sign * Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()
    arm = (np.array(list(MODEL.values())) - CENTRE) @ CELL.direct @ R.T
    return R, arm, (CENTRE + shift) @ CELL.direct


def test_positions_with_t_and_l(tmp_path):
    tls = [*numbers(T, "111111"), *numbers(L, "111111"), *numbers([0] * 9)]
    base = write(tmp_path, M50, molecule(POSES, 0, tls),
                 refine=["restric mol#1 2 mol#2", "fixed value 0 s??[Mol#?]"])
    doc, notes = convert(base, tmp_path / "out.yaml")
    st = Project.load(tmp_path / "out.yaml").structure
    scale = 2 * np.pi**2 * np.outer(CELL.reciprocal_lengths, CELL.reciprocal_lengths)
    own = [S.T @ (_unpack(v) / scale) @ S for v in (T, L)]
    for k, (sign, occ, angles, shift) in enumerate(POSES):
        R, arm, centre = placed(sign, angles, shift)
        for a, r in zip(st.atoms[4 * k:], arm):
            assert np.allclose(a.x @ CELL.direct, r + centre, atol=1e-5) and a.occ == occ
            C = np.cross(np.eye(3), r)                    # rows: what a turn about each axis does
            want = R @ own[0] @ R.T + C.T @ R @ own[1] @ R.T @ C
            assert np.allclose(S.T @ _unpack(a.U) @ S, want, atol=1e-6)
    assert [a.label for a in st.atoms][3:6] == ["C3a", "I1b", "C1b"]
    assert doc["rigid"] == [{"atoms": ["I1a", "C1a", "C2a", "C3a"],
                             "copies": [["I1b", "C1b", "C2b", "C3b"]], "U": "tls",
                             "motion": [1, 1]}]
    assert any("S of the T, L and S" in n for n in notes) and not any("fixed" in n for n in notes)
    # the sum of the occupancies stays
    assert doc["refine"]["links"] == [{"target": "I1b.occ", "source": "I1a.occ", "factor": -1.0,
                                       "offset": 1.0}]


def test_commands_name_the_model(tmp_path):
    """H1 rides in both positions, and takes the refined occupancy of its position."""
    model = {**MODEL, "H1": (.44, .36, .19)}
    m40 = molecule(POSES, flags="1111111")
    m40[1] = f"{5:5d}{2:5d}"
    k = next(i for i, line in enumerate(m40) if line.startswith("pos#1"))
    m40[k:k] = atom("H1", 2, 1, 1, model["H1"], .024, "0000000000")
    doc, _ = convert(write(tmp_path, M50, m40, refine=[
        "restric mol#1 4 mol#2", "keep hydro triang C1 2 1 I1 C2 0.96 H1",
        "keep ADP riding C1 1.2 H1", "distfix 1.5 0.01 C1 C2; C1a C3a"]), tmp_path / "out.yaml")
    assert [(r["atoms"], r["on"], r["neighbours"], r["U"]) for r in doc["riding"]] == [
        (["H1a"], "C1a", ["I1a", "C2a"], 1.2), (["H1b"], "C1b", ["I1b", "C2b"], 1.2)]
    assert [r["atoms"] for r in doc["restraints"]] == [[["C1a", "C2a"], ["C1a", "C3a"]],
                                                       [["C1b", "C2b"], ["C1a", "C3a"]]]
    assert doc["rigid"][0]["occ"] == "same" and "H1b" not in str(doc["rigid"])
    links = {ln["target"]: ln["source"] for ln in doc["refine"]["links"]}
    assert links == {"H1a.occ": "I1a.occ", "H1b.occ": "I1b.occ", "I1b.occ": "I1a.occ"}


def test_waves_of_a_molecule(tmp_path):
    q = np.array([.13, .21, .37])
    shift, turn = np.array([3, -2, 4, 1, 5, -3]) / 1e3, np.array([2, 1, -4, 5, -1, 2]) / 1e3
    m50 = ["ndim 4 ncomp 1", "qi 0.13 0.21 0.37",
           *(ln.replace("symmetry x y z", "symmetry x1 x2 x3 x4")
             .replace("symmetry -x -y -z", "symmetry -x1 -x2 -x3 -x4") for ln in M50)]
    after = [*numbers(shift, "111111"), *numbers(turn, "111111"), *numbers([0], "0")]
    m40 = molecule(POSES[1:], 1, after, waves="000  0  1  0")
    doc, _ = convert(write(tmp_path, m50, m40), tmp_path / "out.yaml")
    st = Project.load(tmp_path / "out.yaml").structure
    R, arm, centre = placed(-1, *POSES[1][2:])
    x4 = np.linspace(0, 1, 7)[:, None]                    # at the reference point
    wave = [v[:3] * np.sin(2 * np.pi * x4) + v[3:] * np.cos(2 * np.pi * x4) for v in (shift, turn)]
    # they are written for the model and turn with the position; a rotation is an axial vector
    wave = [wave[0] @ CELL.direct @ R.T, wave[1] @ CELL.direct @ (np.linalg.det(R) * R).T]
    for a, r in zip(st.atoms, arm):
        mine = x4 + q @ (a.x - centre @ np.linalg.inv(CELL.direct))
        got = a.disp[0][0] * np.sin(2 * np.pi * mine) + a.disp[0][1] * np.cos(2 * np.pi * mine)
        assert np.allclose(got @ CELL.direct, wave[0] + np.cross(wave[1], r), atol=1e-5)
    assert doc["rigid"][0]["atoms"] == list(MODEL)


def test_a_screw_tensor(tmp_path):
    """S couples the shift with the rotation: U = T + A L A' + A S + (A S)', with A v = v x arm."""
    screw = np.array([[4, -3, 2], [5, -2, 3], [-4, 6, 1]]) / 1e4
    tls = [*numbers(T), *numbers(L), *numbers(screw.ravel())]
    _, notes = convert(write(tmp_path, M50, molecule(POSES, 0, tls)), tmp_path / "out.yaml")
    st = Project.load(tmp_path / "out.yaml").structure
    scale = 2 * np.pi**2 * np.outer(CELL.reciprocal_lengths, CELL.reciprocal_lengths)
    own = [S.T @ (v / scale) @ S for v in (_unpack(T), _unpack(L), screw)]
    for k, (sign, _, angles, shift) in enumerate(POSES):
        R, arm, _ = placed(sign, angles, shift)
        for a, r in zip(st.atoms[4 * k:], arm):
            C = np.cross(np.eye(3), r)
            mixed = C.T @ (np.linalg.det(R) * R @ own[2] @ R.T)
            want = R @ own[0] @ R.T + C.T @ R @ own[1] @ R.T @ C + mixed + mixed.T
            assert np.allclose(S.T @ _unpack(a.U) @ S, want, atol=1e-6)
    assert not any("S of the T, L and S" in n for n in notes)
