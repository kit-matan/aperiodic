"""Molecules of files as rigid bodies: turned, bent and put into a structure here."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.molecules import read_molecule, runs_of
from aperiodic.project import Project
from aperiodic.rigid import dihedral
from aperiodic.structure import Atom

# C-C-C-C-O, all bonds near 1.5 A, with two hydrogens
SHAPE = np.array([[0, 0, 0], [1.5, 0, 0], [2.0, 1.4, 0], [3.5, 1.4, .1], [4.0, 2.6, .8],
                  [-.4, -.5, .9], [-.4, 1.0, 0]])
KINDS = ["C", "C", "C", "C", "O", "H", "H"]
CELL = Cell(11.1, 9.2, 8.3, 90, 101, 90)


def files(folder):
    rows = list(zip(KINDS, SHAPE))
    (folder / "m.xyz").write_text(f"{len(rows)}\na chain\n" + "".join(
        f"{e} {x:.4f} {y:.4f} {z:.4f}\n" for e, (x, y, z) in rows))
    (folder / "m.mol").write_text("chain\n  here\n\n" + f"{len(rows):3d}  6  0  0  0  0  0  0  0"
                                  "  0999 V2000\n" + "".join(
        f"{x:10.4f}{y:10.4f}{z:10.4f} {e:3s} 0  0  0  0\n" for e, (x, y, z) in rows) + "M  END\n")
    (folder / "m.pdb").write_text("".join(
        f"HETATM{k + 1:5d} {e + str(k + 1):>4s} LIG A   1    {x:8.3f}{y:8.3f}{z:8.3f}"
        f"  1.00  0.00          {e:>2s}\n" for k, (e, (x, y, z)) in enumerate(rows)) + "END\n")


@pytest.mark.parametrize("name", ["m.xyz", "m.mol", "m.pdb"])
def test_files(tmp_path, name):
    files(tmp_path)
    kinds, X = read_molecule(tmp_path / name, hydrogens=True)
    assert kinds == KINDS and np.allclose(X, SHAPE, atol=6e-4)
    assert read_molecule(tmp_path / name)[0] == KINDS[:5]


def test_a_pdb_file_stays_in_memory_until_its_atoms_are_read(tmp_path):
    """gemmi's atoms do not keep their structure alive; a large file shows it on every system."""
    line = "HETATM{:5d}  O1  LIG A   1    {:8.3f}{:8.3f}{:8.3f}  1.00  0.00           O\n"
    X = np.round(np.random.default_rng(1).uniform(-99, 99, (20000, 3)), 3)
    (tmp_path / "big.pdb").write_text("".join(line.format(k + 1, *x) for k, x in enumerate(X)))
    kinds, found = read_molecule(tmp_path / "big.pdb", hydrogens=True)
    assert set(kinds) == {"O"} and np.allclose(found, X, atol=1e-9)


@pytest.mark.parametrize("name, text", [("a.xyz", "3\n\nC 0 0 0\n"), ("a.xyz", "1\n\nQq 0 0 0\n"),
                                        ("a.mol", "x\n"), ("a.txt", "1\n\nC 0 0 0\n")])
def test_what_is_no_molecule(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    with pytest.raises(ValueError, match="a molecule is|cannot be read"):
        read_molecule(tmp_path / name)


def test_where_the_elements_follow_each_other():
    atoms = [Atom(f"a{k}", e, [0, 0, 0], .01) for k, e in enumerate(
        ["O", "C", "C", "O2-", "C", "C", "C", "O"])]
    assert runs_of(["C", "C", "O"], atoms) == [["a1", "a2", "a3"], ["a5", "a6", "a7"]]


def bent(angle):
    """The five heavy atoms, with the last bond but one turned."""
    X = SHAPE[:5].copy()
    axis = (X[2] - X[1]) / np.linalg.norm(X[2] - X[1])
    X[3:] = X[2] + Rotation.from_rotvec(np.radians(angle) * axis).apply(X[3:] - X[2])
    return X


def project(folder, angle=0.0, noise=.03):
    """Two molecules in the cell, the second a mirror image, near where the atoms are."""
    rng = np.random.default_rng(3)
    atoms = []
    for m, (turn, at, hand) in enumerate((([.3, .5, -.2], [.2, .3, .3], 1),
                                          ([1.2, -.7, .4], [.6, .6, .7], -1))):
        X = Rotation.from_rotvec(turn).apply(hand * bent(angle)) + rng.normal(0, noise, (5, 3))
        for k, x in enumerate(X @ np.linalg.inv(CELL.direct) + at):
            atoms.append({"label": f"{KINDS[k]}{m + 1}{k}", "element": KINDS[k],
                          "x": x.round(6).tolist(), "U": .02 + .002 * k})
    doc = {"cell": [11.1, 9.2, 8.3, 90, 101, 90], "symmetry": "P 1", "radiation": "xray",
           "wavelength": 1.0, "atoms": atoms}
    (folder / "a.yaml").write_text(yaml.safe_dump(doc))
    return np.array([a["x"] for a in atoms])


def shapes(st):
    X = np.array([a.x for a in st.atoms]) @ st.cell.direct
    return [np.linalg.norm(Y[:, None] - Y[None], axis=2) for Y in (X[:5], X[5:])]


def test_it_takes_the_place_of_the_atoms(tmp_path, capsys):
    files(tmp_path)
    before = project(tmp_path)
    assert main(["body", str(tmp_path / "a.yaml"), str(tmp_path / "m.xyz"),
                 str(tmp_path / "b.yaml"), "--U", "libration", "--anisotropic"]) == 0
    assert "C10...O14: the atoms moved by" in capsys.readouterr().out
    st = Project.load(tmp_path / "b.yaml").structure
    want = np.linalg.norm(SHAPE[:5, None] - SHAPE[None, :5], axis=2)
    for d in shapes(st):
        assert np.allclose(d, want, atol=2e-4)
    moved = (np.array([a.x for a in st.atoms]) - before) @ CELL.direct
    assert np.linalg.norm(moved, axis=1).max() < .12          # as far as the noise
    assert all(not a.isotropic for a in st.atoms)
    # six for each place, and the vibration of a body
    doc = yaml.safe_load((tmp_path / "b.yaml").read_text())
    assert doc["rigid"][0]["copies"] == [[f"{KINDS[k]}2{k}" for k in range(5)]]
    assert main(["check", str(tmp_path / "b.yaml")]) == 0


def test_bonds_turn_to_where_the_atoms_are(tmp_path, capsys):
    files(tmp_path)
    project(tmp_path, angle=70, noise=.01)
    command = ["body", str(tmp_path / "a.yaml"), str(tmp_path / "m.xyz"), str(tmp_path / "b.yaml")]
    assert main([*command, "--within", ".3"]) == 2             # it is another shape
    assert "away from the shape" in capsys.readouterr().err
    assert main([*command, "--torsions", "2,3", "--within", ".3"]) == 0
    st = Project.load(tmp_path / "b.yaml").structure
    want = np.linalg.norm(bent(70)[:, None] - bent(70)[None], axis=2)
    assert all(np.allclose(d, want, atol=.05) for d in shapes(st))
    X = np.array([a.x for a in st.atoms]) @ st.cell.direct
    assert np.degrees(abs(dihedral(X[:4]))) == pytest.approx(
        np.degrees(abs(dihedral(bent(70)[:4]))), abs=4)


@pytest.mark.parametrize("more, message", [
    (["--torsions", "2,9"], "pairs of atoms"), (["--torsions", "2-3"], "pairs of atoms"),
    (["--atoms", "C10", "C11"], "three numbers for each atom")])
def test_what_is_refused(tmp_path, capsys, more, message):
    files(tmp_path)
    project(tmp_path)
    done = main(["body", str(tmp_path / "a.yaml"), str(tmp_path / "m.xyz"),
                 str(tmp_path / "b.yaml"), *more])
    assert done == 2 and message in capsys.readouterr().err
