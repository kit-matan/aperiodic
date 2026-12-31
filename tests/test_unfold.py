"""Supercells written as modulated structures: against structures in superspace that were unfolded
by `superstructure`, which is itself checked against plain sums over the atoms."""
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.commensurate import superstructure
from aperiodic.project import PowderProject, dump, structure_from
from aperiodic.simulate import Simulation
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from aperiodic.unfold import difference, modulated

P21C = ["-x1,-x2,-x3,-x4", "-x1,x2+1/2,-x3+1/2,x4+1/2"]
ATOMS = [{"label": "Fe1", "element": "Fe", "x": [.1, .2, .3], "U": .01, "occ": 1,
          "disp": [{"sin": [.02, .01, 0], "cos": [0, .01, .02]}]},
         {"label": "O1", "element": "O", "x": [0, 0, 0], "U": .02, "occ": 1,
          "disp": [{"sin": [.03, 0, .01], "cos": [0, 0, 0]}]},
         {"label": "O2", "element": "O", "x": [.3, .4, .05], "U": .02, "occ": 1, "crenel": [.3, .6]}]
MODEL = {"cell": [6, 5, 8, 90, 90, 90], "q": [0, .4, 0], "commensurate": {"t0": 0}, "symmetry": P21C}


def disordered(n, cell, missing=(), seed=0):
    """Two atoms, each in n cells along b and a little beside its place in every one."""
    rng, atoms = np.random.default_rng(seed), []
    for j, x0 in enumerate(rng.uniform(.1, .4, (2, 3))):
        for k in range(n):
            if (j, k) not in missing:
                x = x0 + rng.normal(0, .015, 3)
                x[1] = (x[1] + k) / n
                atoms.append(Atom(f"{'AB'[j]}{k}", ["Fe", "O"][j], x, 0.01))
    return Structure(cell, SuperspaceGroup(["x1,x2,x3"]), atoms, "xray", 0.71)


@pytest.mark.parametrize("n, missing", [(3, ()), (4, ()), (5, {(1, 1), (1, 2)}), (6, {(1, 4)})])
def test_any_superstructure_is_a_modulated_one(n, missing):
    cell = disordered(n, Cell(5, 6 * n, 7, 80, 100, 95), missing)
    found = modulated(cell, np.diag([1, 1 / n, 1]))
    assert len(found.structure.atoms) == 2
    assert [a.crenel is not None for a in found.structure.atoms] == [False, bool(missing)]
    assert difference(cell, found.structure, found.axes) < 1e-7


@pytest.mark.parametrize("q, t0", [([0, .4, 0], 0), ([0, 1 / 3, 0], .25), ([0, .4, 0], .03)])
def test_the_superspace_group_is_found_again(q, t0):
    group = SuperspaceGroup(P21C, q, t0=t0)
    atoms = [Atom("Fe", "Fe", [.1, .2, .3], .01, disp=[[.02, .01, 0], [0, .01, .02]], ion="Fe3+",
                  moment=[0, 0, 0], moment_mod=[[1, 2, 3], [0, 1, 0]]),
             Atom("O1", "O", [0, 0, 0], .02, disp=[[.03, 0, .01], [0, 0, 0]]),
             Atom("O2", "O", [.3, .4, .05], .02, .8, occ_mod=[[.1], [.05]])]
    true = Structure(Cell(6, 5, 8, 90, 90, 90), group, atoms, "neutron", .71)
    cell = superstructure(true)
    found = modulated(cell)                          # neither the axes nor q are told
    s = found.structure
    assert np.allclose(s.cell.parameters, true.cell.parameters)
    assert np.allclose(s.group.q, q)
    assert len(s.group) == 4 and len(s.atoms) == 3 < len(cell.atoms)
    assert difference(cell, s, found.axes) < 1e-7


def test_a_wrong_wish_is_refused():
    cell = disordered(4, Cell(5, 24, 7, 90, 90, 90))
    with pytest.raises(ValueError, match="possible are 0,0.25,0"):
        modulated(cell, np.diag([1, .25, 1]), [0, 1 / 3, 0])
    with pytest.raises(ValueError, match="smaller than the present"):
        modulated(cell, np.eye(3))
    with pytest.raises(ValueError, match="say with --axes"):
        modulated(Structure(Cell(5, 6, 7, 90, 90, 90), SuperspaceGroup(["x1,x2,x3"]),
                            [Atom("Fe", "Fe", [.1, .2, .3], .01)], "xray", .71))


def refined(path, capsys):
    capsys.readouterr()
    assert main(["refine", str(path)]) == 0
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("converged"))
    words = line.replace(",", "").split()
    r = words[words.index("Rwp" if "Rwp" in words else "R1") + 1]
    return float(r), int(words[words.index("parameters") - 1])


@pytest.mark.parametrize("listed", ["hklm", "hkl"])
def test_a_crystal_there_and_back(tmp_path, capsys, listed):
    doc = {**MODEL, "radiation": "xray", "wavelength": .71073, "atoms": ATOMS}
    st = structure_from(doc)
    H = np.array([(h, k, l, m) for h in range(6) for k in range(-4, 5) for l in range(-6, 7)
                  for m in range(-2, 3)])
    H = H[st.cell.stol(H[:, :3] + H[:, 3:] @ [[0, .4, 0]]) < .45][1:]
    I = 4 * st.intensity(H)[0]
    sigma = .02 * I + .02 * I.mean()
    if listed == "hkl":                              # of the supercell, b five times as long
        H = np.column_stack([H[:, 0], 5 * H[:, 1] + 2 * H[:, 3], H[:, 2]])
    np.savetxt(tmp_path / "d.hkl", np.column_stack(
        [H, np.random.default_rng(1).normal(I, sigma), sigma]),
        fmt="%d " * H.shape[1] + "%.4f %.4f")
    data = {"file": "d.hkl", "format": listed, "absences": True}
    if listed == "hkl":
        dump(doc, tmp_path / "m.yaml")
    else:
        dump({**doc, "data": data, "refine": {"scale": 2.0}}, tmp_path / "m.yaml")
        first = refined(tmp_path / "m.yaml", capsys)
    assert main(["transform", str(tmp_path / "m.yaml"), "--supercell"]) == 0
    big = yaml.safe_load((tmp_path / "m_supercell.yaml").read_text())
    if listed == "hkl":
        big |= {"data": data, "refine": {"scale": .4}}
        dump(big, tmp_path / "m_supercell.yaml")
    assert len(big["atoms"]) == 22 and "q" not in big
    r, n = refined(tmp_path / "m_supercell.yaml", capsys)
    assert n > 80
    assert main(["transform", str(tmp_path / "m_supercell.yaml"), "--modulated"]) == 0
    text = capsys.readouterr().out
    assert "q 0 0.4 0" in text and "4 operations, of superspace; 3 independent atoms" in text
    small, few = refined(tmp_path / "m_supercell_modulated.yaml", capsys)
    assert few < 30 and small < r + .003
    if listed == "hklm":
        assert (small, few) == first
    # after a refinement the atoms are only nearly where superspace wants them
    assert main(["transform", str(tmp_path / "m_supercell_refined.yaml"), "--modulated", "0,2/5,0",
                 "--tolerance", ".15", "--harmonics", "1"]) == 0
    text = capsys.readouterr().out
    assert "4 operations, of superspace; 3 independent atoms" in text and "are averaged" in text


def test_a_powder_there_and_back(tmp_path, capsys):
    phase = {"name": "X", **MODEL, "atoms": ATOMS}
    pattern = {"name": "p", "radiation": "neutron", "wavelength": 1.6,
               "profile": {"U": .05, "V": -.05, "W": .05}}
    s = Simulation(PowderProject({"phases": [phase], "patterns": [{**pattern, "limits": [10, 80]}],
                                  "refine": {"free": [["*"]]}}, tmp_path), [10, 80], .05, 8000, 150, 1)
    pat = s.refinement.patterns[0]
    np.savetxt(tmp_path / "p.xy", np.column_stack([pat.x, pat.y, pat.sigma]))
    dump({"phases": [phase], "patterns": [{**pattern, "file": "p.xy", "background": 4}],
          "refine": {"free": [["b*", "*:scale"], ["*:[abc]"], ["*.x", "*.y", "*.z"], ["X:O2.occ"],
                              ["X:*.[xyz][sc]*"]]}},
         tmp_path / "m.yaml")
    assert main(["transform", str(tmp_path / "m.yaml"), "--supercell"]) == 0
    text = capsys.readouterr().out
    assert "left out: of 'refine' X:O2.occ" in text and "[sc]" in text
    assert main(["check", str(tmp_path / "m_supercell.yaml")]) == 0
    assert main(["transform", str(tmp_path / "m_supercell.yaml"), "--modulated"]) == 0
    r, n = refined(tmp_path / "m_supercell_modulated.yaml", capsys)
    assert "X:*.[xyz][sc]*" in (tmp_path / "m_supercell_modulated.yaml").read_text()
    doc = yaml.safe_load((tmp_path / "m.yaml").read_text())
    doc["refine"]["free"].remove(["X:O2.occ"])
    dump(doc, tmp_path / "m.yaml")
    r0, n0 = refined(tmp_path / "m.yaml", capsys)
    assert abs(r - r0) < 2e-4 and n == n0
