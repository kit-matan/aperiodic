"""The instructions of SHELXL beyond atoms and restraints: which data are used, what is bonded, HFIX,
CHIV, BUMP, MOVE and the rest; and the settings of a project that they became."""
import re

import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.data import Reflections, merge, padded
from aperiodic.export import write_shelx
from aperiodic.geometry import Geometry
from aperiodic.project import Project, from_shelx, structure_from
from aperiodic.refine import Refinement
from aperiodic.restraints import Restraints
from aperiodic.shelx import read_ins
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

# L-alanine without hydrogens, in a large cell: the usual geometry of an amino acid (Engh and Huber)
ALANINE = {"N": (-.525, 1.363, 0), "CA": (0, 0, 0), "C": (1.526, 0, 0), "CB": (-.529, -.774, -1.205),
           "O": (2.153, -1.062, 0)}
KIND = {"C": 1, "N": 3, "O": 4}


def job(tmp_path, instructions="", atoms=None, hklf="HKLF 4", part="", symmetry="LATT -1\n"):
    if atoms is None:
        atoms = "\n".join(f"{name} {KIND[name[0]]} " + " ".join(f"{.4 + v / 12:.6f}" for v in x)
                          + " 11.0 0.03" for name, x in ALANINE.items())
    path = tmp_path / "a.ins"
    path.write_text(f"TITL alanine\nCELL 0.71073 12 12 12 90 90 90\nZERR 1 0 0 0 0 0 0\n{symmetry}"
                    f"SFAC C H N O\nUNIT 3 7 1 2\nTEMP 20\n{instructions}\nWGHT 0.05\n"
                    f"FVAR 1.0 1.4\n{part}{atoms}\n{hklf}\nEND\n")
    return path


def data_of(path):
    return from_shelx(path, path.with_suffix(".hkl"))["data"]


# Data -----------------------------------------------------------------------------------
def test_equivalents_are_averaged_with_the_weights_of_shelxl():
    group = SuperspaceGroup(["x,y,z", "-x,-y,-z"])
    refl = Reflections(np.array([[1, 0, 0], [-1, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([100., 90, 3, 5]),
                       np.array([10., 5, 2, 1]), np.ones(4, int))
    out, stats = merge(refl, group, plain="shelx")
    w = np.array([100 / 100, 90 / 25, 3 / 2])            # I/sigma^2, and 3/sigma below 3 sigma
    mean = w @ [100, 90, 3] / w.sum()
    k = int(np.flatnonzero(out.I != 5)[0])
    assert out.I[k] == pytest.approx(mean)
    away = abs(np.array([100, 90, 3]) - mean).sum()
    assert out.sigma[k] == pytest.approx(away / (3 * np.sqrt(2)))
    assert stats["R_int"] == pytest.approx(away / 193)


def test_which_reflections_shelxl_uses(tmp_path):
    assert data_of(job(tmp_path))["floor"] == -1            # weaker ones are raised to -sigma
    d = data_of(job(tmp_path, "OMIT -4 50\nOMIT 1 0 -2\nSHEL 6 0.5"))
    assert d["floor"] == -2 and d["omit"] == [[1, 0, -2]] and "above" not in d
    assert d["resolution"] == pytest.approx([6, .71073 / 2 / np.sin(np.radians(25))], abs=2e-6)
    d = data_of(job(tmp_path, "OMIT 4"))
    assert d["above"] == 2 and "floor" not in d
    with pytest.raises(ValueError, match="SHEL"):
        read_ins(job(tmp_path, "SHEL 1"))


def test_a_reflection_that_is_not_there_is_no_mistake(tmp_path):
    path = job(tmp_path, "OMIT 1 0 0\nOMIT 7 7 7")
    path.with_suffix(".hkl").write_text("   1   0   0   10.00    1.00\n   0   2   0   20.00    1.00\n")
    notes = []
    doc = from_shelx(path, path.with_suffix(".hkl"), notes)
    assert doc["data"]["omit"] == [[1, 0, 0]] and "7 7 7" in notes[0]
    assert len(Project(doc, tmp_path).reflections()[0]) == 1


def test_amplitudes_factors_and_floor(tmp_path):
    (tmp_path / "f.hkl").write_text("   1   0   0   10.00    0.50\n   0   2   0   -2.00    1.00\n")
    doc = from_shelx(job(tmp_path, hklf="HKLF 3 2 1 0 0 0 1 0 0 0 1 0.25"), tmp_path / "f.hkl")
    assert doc["data"]["amplitudes"] and doc["data"]["factor"] == 4
    assert doc["data"]["sigma_factor"] == 2
    refl = Project(doc, tmp_path).reflections()[0]
    k = np.argsort(-refl.I)
    # the variance of F^2 for a normal F is 4 F^2 s^2 + 2 s^4
    s = 4 * 2 * np.sqrt([4 * 100 * .25 + 2 * .0625, 4 * 4 + 2])
    np.testing.assert_allclose(refl.sigma[k], s)
    np.testing.assert_allclose(refl.I[k], [400, max(-16, -s[1])])


def test_numbers_of_hklf(tmp_path):
    assert data_of(job(tmp_path, hklf="HKLF 4 0.5"))["factor"] == .5
    d = data_of(job(tmp_path, hklf="HKLF 2"))
    assert d["wavelengths"] and d["merge"] is False
    for bad in ("HKLF 1", "HKLF 6", "HKLF 4 1 1 0 0"):
        with pytest.raises(ValueError, match="HKLF"):
            read_ins(job(tmp_path, hklf=bad))


def test_data_that_are_not_averaged(tmp_path):
    screw = "LATT -1\nSYMM -X, 0.5+Y, -Z\n"
    rows = [(1, 2, 3, -2), (-1, 2, -3, 1), (-1, 2, -3, 1), (1, 2, 3, 1), (0, 3, 0, 1), (0, 4, 0, 1)]
    (tmp_path / "a.hkl").write_text("".join("%4d%4d%4d%8.2f%8.2f%4d\n" % (*h, 50, 2, m)
                                            for *h, m in rows))
    ins = job(tmp_path, "BASF 0.3\nOMIT -1 2 -3", hklf="HKLF 5", symmetry=screw)
    doc = from_shelx(ins, ins.with_suffix(".hkl"))
    assert doc["data"]["omit_equivalents"] is False and doc["data"]["absences"] is False
    refl, _ = Project(doc, tmp_path).reflections()
    assert refl.H[:, :3].tolist() == [[1, 2, 3], [0, 4, 0]]         # spots 1 and 2 are gone, 0 3 0 too


def test_the_end_of_a_file_of_reflections(tmp_path):
    ins = job(tmp_path)
    lines = "   1   0   0   50.00    2.00   1\n   0   1   0   50.00    2.00   2\n"
    (tmp_path / "a.hkl").write_text(lines + "\n\nTITL what a job left here\nCELL 1\n")
    doc = from_shelx(ins, ins.with_suffix(".hkl"))
    assert doc["data"]["batches"] is False                           # without BASF they mean nothing
    assert len(Project(doc, tmp_path).reflections()[0]) == 2
    (tmp_path / "a.hkl").write_text(lines + "a line that is no reflection\n")
    with pytest.raises(ValueError, match="line 3"):
        from_shelx(ins, ins.with_suffix(".hkl"))


def test_small_things_of_jobs_that_others_wrote(tmp_path):
    notes = []
    path = job(tmp_path, "TEMP 20(2)\nSIMU 0.01 0.02 1 N O")          # N and O are 3.6 A apart
    path.write_text(path.read_text().replace("TEMP 20\n", "").replace("SFAC C H N O", "SFAC C H N CL"))
    doc = from_shelx(path, path.with_suffix(".hkl"), notes=notes)
    assert not doc.get("restraints") and any("nothing to restrain" in n for n in notes)
    assert doc["atoms"][-1]["element"] == "Cl"


def test_scattering_factors_of_electrons(tmp_path):
    from aperiodic.scattering import scattering_factor
    from scipy.optimize import least_squares
    s = np.linspace(0, .8, 30)

    def line(element):                                               # four Gaussians and a constant
        f = scattering_factor(element, s, "electron", None, None).real
        fit = least_squares(lambda p: sum(a * np.exp(-abs(b) * s**2) for a, b in zip(
            p[:4], p[4:8])) + p[8] - f, [f[0] / 4] * 4 + [1, 4, 12, 40] + [0]).x
        gauss = " ".join(f"{a:.4f} {abs(b):.4f}" for a, b in zip(fit[:4], fit[4:8]))
        return f"SFAC {element} {gauss} =\n {fit[8]:.4f} 0 0 1 1 12"
    path = job(tmp_path)
    text = path.read_text().replace("SFAC C H N O", "\n".join(map(line, "CHNO")))
    path.write_text(text.replace("0.71073", "0.0251"))
    assert from_shelx(path, path.with_suffix(".hkl"))["radiation"] == "electron"
    path.write_text(text)                                            # not at the wavelength of X-rays
    with pytest.raises(ValueError, match="not the usual one"):
        read_ins(path)


def test_hydrogens_of_a_group_that_turns(tmp_path):
    """Hydrogens in two parts on a carbon outside them: each set sees only the neighbours that
    every part shares."""
    a, h = 1.54 / 12, .96 / 12
    turn = [(np.cos(t), np.sin(t)) for t in np.radians([0, 120, 240, 60, 180, 300])]
    hydrogens = [f"H{k + 1} 2 {.4 - h / 3:.6f} {.4 + h * .9428 * c:.6f} {.4 + h * .9428 * d:.6f} 10.5 -1.5"
                 for k, (c, d) in enumerate(turn)]
    atoms = "\n".join([f"N 3 {.4 + a:.6f} .4 .4 11.0 0.03", "C 1 .4 .4 .4 11.0 0.03",
                       "PART 1", "AFIX 33", *hydrogens[:3], "AFIX 0", "PART 2", "AFIX 33", *hydrogens[3:],
                       "AFIX 0", "PART 0"])
    st = read_ins(job(tmp_path, atoms=atoms))[0]
    placed = Geometry(st) and {x.label: np.array(x.x) for x in st.atoms}
    for k, (c, d) in enumerate(turn):
        want = [.4 - h / 3, .4 + h * .9428 * c, .4 + h * .9428 * d]
        assert placed[f"H{k + 1}"] == pytest.approx(want, abs=1e-3)
    assert len(st.riding) == 2


def test_the_six_numbers_of_the_weights(tmp_path):
    st, o = read_ins(job(tmp_path, "WGHT 0.1 2 3 0.4 0.5 0.25").parent / "a.ins")
    path = job(tmp_path)
    path.write_text(path.read_text().replace("WGHT 0.05", "WGHT 0.1 2 3 0.4 0.5 0.25"))
    st, o = read_ins(path)
    assert o["weights"] == (.1, 2, 3, .4, .5, .25)
    path.write_text(path.read_text().replace("0.4 0.5 0.25", "0 0 0.33333"))
    assert read_ins(path)[1]["weights"] == (.1, 2, 3)

    H = np.array([[1, 0, 0], [3, 2, 1], [8, 0, 0]])
    data = padded(Reflections(H, np.array([50., 20, -3]), np.array([2., 1, 1]), np.ones(3, int)),
                  st.group)
    Ic, stol = np.array([40., 30, 1]), np.linalg.norm(H, axis=1) / 24
    for c in (3., -3.):
        fit = Refinement(st, data, weights=(.1, 2, c, .4, .5, .25), scale=1.0)
        P = .25 * np.maximum(data.I, 0) + .75 * Ic
        q = np.exp(c * stol**2) if c > 0 else 1 - np.exp(c * stol**2)
        want = q / (data.sigma**2 + (.1 * P)**2 + 2 * P + .4 + .5 * .71073 * stol)
        np.testing.assert_allclose(fit._weights(Ic), want)


# Atoms ----------------------------------------------------------------------------------
def test_move(tmp_path):
    """x' = d + s x for the atoms after it, until the next."""
    atoms = "C1 1 0.1 0.2 0.3 11 0.03\nMOVE 1 1 1 -1\nC2 1 0.1 0.2 10.3 11 0.03\nMOVE\nC3 1 0.1 0.2 0.3 11 0.03"
    st, o = read_ins(job(tmp_path, atoms=atoms))
    np.testing.assert_allclose([a.x for a in st.atoms], [[.1, .2, .3], [.9, .8, .7], [.1, .2, .3]])
    assert "C2.z" in o["fix"]


def test_anis_changes_the_model_only_by_its_parameters(tmp_path):
    oblique = "LATT -1\n"
    text = job(tmp_path, symmetry=oblique).read_text().replace("12 12 12 90 90 90", "9 10 12 80 105 97")
    (tmp_path / "a.ins").write_text(text)
    plain = read_ins(tmp_path / "a.ins")[0]
    (tmp_path / "b.ins").write_text(text.replace("FVAR", "ANIS 2\nFVAR"))
    two = read_ins(tmp_path / "b.ins")[0]
    (tmp_path / "c.ins").write_text(text.replace("FVAR", "ANIS CB O\nFVAR"))
    named = read_ins(tmp_path / "c.ins")[0]
    assert [a.isotropic for a in two.atoms] == [False, False, True, True, True]
    assert [a.label for a in named.atoms if not a.isotropic] == ["CB", "O"]
    H = np.array([[1, 2, 3], [-4, 1, 2], [0, -5, 6]])
    np.testing.assert_allclose(two.structure_factors(H)[0], plain.structure_factors(H)[0], rtol=1e-9)


def test_an_atom_left_out_by_omit_does_not_scatter(tmp_path):
    st, o = read_ins(job(tmp_path, "OMIT O"))
    atom = next(a for a in st.atoms if a.label == "O")
    assert atom.occ == 0 and {"O.x", "O.Uiso"} <= set(o["fix"])


def test_a_file_within_a_file(tmp_path):
    (tmp_path / "more.txt").write_text("OMIT -4\n")
    assert data_of(job(tmp_path, "+more.txt"))["floor"] == -2
    with pytest.raises(ValueError, match="folder"):
        read_ins(job(tmp_path, "+../more.txt"))
    with pytest.raises(ValueError, match="no such file"):
        read_ins(job(tmp_path, "+nothing.txt"))


def test_what_is_not_there_is_said(tmp_path):
    assert any(n.startswith("XNPD") for n in read_ins(job(tmp_path, "XNPD 0.001"))[1]["notes"])
    with pytest.raises(ValueError, match="multipole"):
        read_ins(job(tmp_path, "BEDE N C 0.5 0.5 1 1"))


# Bonds ----------------------------------------------------------------------------------
def bonded(st, label):
    i = next(k for k, a in enumerate(st.atoms) if a.label == label)
    return sorted(st.atoms[b.image.atom].label for b in Geometry(st).neighbours(i))


def test_bonds_made_and_cut(tmp_path):
    assert bonded(read_ins(job(tmp_path))[0], "CA") == ["C", "CB", "N"]
    assert bonded(read_ins(job(tmp_path, "FREE CA CB"))[0], "CA") == ["C", "N"]
    st = read_ins(job(tmp_path, "BIND CB O"))[0]
    assert bonded(st, "CB") == ["CA", "O"] and bonded(st, "O") == ["C", "CB"]
    assert bonded(read_ins(job(tmp_path, "CONN 2 CA"))[0], "CA") == ["C", "N"]     # the shortest
    assert bonded(read_ins(job(tmp_path, "CONN 0 CA"))[0], "CA") == []
    assert "CA" not in bonded(read_ins(job(tmp_path, "CONN 0 CA"))[0], "N")


def test_parts_do_not_meet():
    """Two orientations of a disordered group are not bonded, and one in a negative part not to its
    images."""
    group = SuperspaceGroup(["x,y,z", "-x,-y,-z"])

    def near(part, other):
        st = Structure(Cell(10, 10, 10), group, [Atom("C1", "C", [.2, .1, .1], .02),
                                                 Atom("C2", "C", [.33, .1, .1], .02, .5, part=part),
                                                 Atom("C3", "C", [.43, .22, .1], .02, .5, part=other)])
        return bonded(st, "C2")
    assert near(0, 0) == near(1, 1) == ["C1", "C3"]
    assert near(1, 0) == ["C1", "C3"] and near(1, 2) == ["C1"]
    for part, count in (0, 1), (-1, 0):
        st = Structure(Cell(10, 10, 10), group, [Atom("C1", "C", [.05, .05, 0], .02, .5, part=part)])
        assert len(Geometry(st).neighbours(0)) == count
    with pytest.raises(ValueError, match="part"):
        Atom("C1", "C", [0, 0, 0], .02, part=1.5)


def test_an_atom_of_a_negative_part_near_an_element_of_symmetry_is_free():
    group = SuperspaceGroup(["x,y,z", "-x,-y,-z"])
    held, free = (Structure(Cell(10, 10, 10), group, [Atom("C1", "C", [0, 0, 0], .02, part=p)])
                  for p in (0, -1))
    assert held.multiplicity(0) == 1 and free.multiplicity(0) == 2


# Hydrogens, restraints --------------------------------------------------------------------
def test_hfix(tmp_path):
    st, o = read_ins(job(tmp_path, "HFIX 0 O\nHFIX 13 CA\nHFIX 137 CB\nHFIX 147 O"))
    ride = {b["on"]: b for b in st.riding}
    assert set(ride) == {"CA", "CB"} and ride["CA"]["atoms"] == ["HA"]
    assert ride["CB"]["atoms"] == ["HBA", "HBB", "HBC"] and ride["CB"]["U"] == 1.5
    x = {a.label: a.x @ st.cell.direct for a in st.atoms}
    ray = x["HA"] - x["CA"]
    assert np.linalg.norm(ray) == pytest.approx(ride["CA"]["distance"], abs=1e-6)
    # as far from all three neighbours
    turns = [(x[n] - x["CA"]) @ ray / np.linalg.norm(x[n] - x["CA"]) for n in ("N", "C", "CB")]
    np.testing.assert_allclose(turns, turns[0], atol=1e-6)
    # the methyl group: tetrahedral, and staggered against the bonds of CA
    rays = np.array([x[h] - x["CB"] for h in ride["CB"]["atoms"]])
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    np.testing.assert_allclose((rays @ rays.T)[np.triu_indices(3, 1)], -1 / 3, atol=1e-3)
    axis = (x["CA"] - x["CB"]) / np.linalg.norm(x["CA"] - x["CB"])

    def turn(v):
        v = v - v @ axis * axis
        return v / np.linalg.norm(v)
    angles = np.degrees([np.arccos(turn(r) @ turn(x["N"] - x["CA"])) for r in rays])
    np.testing.assert_allclose(sorted(angles), [60, 60, 180], atol=.1)


def test_the_hand_of_an_amino_acid(tmp_path):
    """About +2.5 A^3 for the CA of an L amino acid, with the neighbours in the order of names."""
    st = read_ins(job(tmp_path, "CHIV 2.5 0.1 CA"))[0]
    assert st.restraints == [{"chiral": 2.5, "esd": .1, "atoms": [["CA", "C", "CB", "N"]]}]
    assert abs(Restraints(st).evaluate()[0][0]) < .02


def test_a_distance_tied_to_a_free_variable_is_one_length(tmp_path):
    st = read_ins(job(tmp_path, "DFIX 21 CA C CA CB\nDFIX 21.63299 0.03 N CB"))[0]
    [b] = st.restraints
    assert b["distance"] == "equal" and b["esd"] == [.02, .02, .03]
    np.testing.assert_allclose(b["ratio"], [1, 1, 1.63299])
    # the residuals have the common length out of them that fits best
    d = np.array([1.526, np.linalg.norm(ALANINE["CB"]),
                  np.linalg.norm(np.subtract(ALANINE["CB"], ALANINE["N"]))])
    r, w = np.array([1, 1, 1.63299]), np.array([.02, .02, .03])**-2.
    best = (w * r) @ d / (w @ r**2)
    np.testing.assert_allclose(abs(Restraints(st).evaluate()[0]), abs(d - best * r), atol=2e-5)
    _, o = read_ins(job(tmp_path, "DFIX 21 CA C"))
    assert "single distance" in o["notes"][0]


def test_atoms_that_should_keep_apart(tmp_path):
    st = read_ins(job(tmp_path, "DFIX -3 CB O\nDFIX -2 N O"))[0]
    assert [b["apart"] for b in st.restraints] == [3, 2]
    rows = Restraints(st).evaluate()
    away = np.linalg.norm(np.subtract(ALANINE["CB"], ALANINE["O"]))
    np.testing.assert_allclose(rows[0], [3 - away, 0], atol=1e-5)      # N and O are far enough
    assert np.any(rows[2][0]) and not np.any(rows[2][1] * rows[3][1])


def test_bump(tmp_path):
    """Strangers must not come nearer than their van der Waals radii allow; molecules of the next cell
    are strangers too."""
    atoms = ("C1 1 0.1 0.1 0.1 11 0.03\nC2 1 0.2 0.1 0.1 11 0.03\nC3 1 0.8 0.1 0.1 11 0.03\n"
             "O1 4 0.1 0.35 0.1 11 0.03\nPART 1\nC4 1 0.1 0.1 0.35 10.6 0.03\n"
             "PART 2\nC5 1 0.1 0.12 0.33 10.4 0.03")
    st = read_ins(job(tmp_path, "BUMP 0.03", atoms=atoms))[0]
    st.cell = Cell(10, 10, 10)
    restraints = Restraints(st)
    limits = {frozenset((st.atoms[a].label, st.atoms[b].label)): (limit, a, n.tolist())
              for limit, (a, *_), (b, _, n) in restraints.items[0]["atoms"].near}
    assert frozenset(("C1", "C2")) not in limits and frozenset(("C4", "C5")) not in limits
    limit, first, n = limits[frozenset(("C1", "C3"))]
    assert limit == pytest.approx(3.4 - .5) and n == ([-1, 0, 0] if not first else [1, 0, 0])
    assert limits[frozenset(("C1", "O1"))][0] == pytest.approx(1.7 + 1.52 - .5, abs=.05)
    delta, esd, J, share = restraints.evaluate()
    assert share.astype(bool).sum() == (delta > 0).sum() >= 1 and (delta >= 0).all()
    k = st.names.index("O1.y")
    here = delta.copy()
    st.atoms[3].x = st.atoms[3].x + [0, 1e-5, 0]
    moved = restraints.evaluate()[0]
    np.testing.assert_allclose((here - moved)[here > 0] / 1e-5, J[here > 0][:, k - len(st.names)],
                               atol=1e-3)


def test_like_residues(tmp_path):
    second = "\n".join(f"{name} {KIND[name[0]]} " + " ".join(f"{.7 + v / 12:.6f}" for v in x[::-1])
                       + " 11.0 0.04" for name, x in ALANINE.items())
    first = re.search(r"(N 3.*?)\nHKLF", job(tmp_path).read_text(), re.S).group(1)
    path = job(tmp_path, "NCSY 1", atoms=f"RESI 1 ALA\n{first}\nRESI 2 ALA\n{second}")
    st = read_ins(path)[0]
    pairs = [b for b in st.restraints if b.get("distance") == "equal"]
    assert [b["atoms"][0] for b in pairs] == [["N_1", "O_1"], ["CB_1", "O_1"]] or \
        sorted(map(sorted, (b["atoms"][0] for b in pairs))) == [["CB_1", "O_1"], ["N_1", "O_1"]]
    u = next(b for b in st.restraints if "similar_U" in b)
    assert len(u["atoms"]) == 5 and u["esd"] == .05
    np.testing.assert_allclose(Restraints(st).evaluate()[0][:4], 0, atol=1e-5)     # a mirror image


# And back ---------------------------------------------------------------------------------
def test_a_job_written_and_read_again(tmp_path):
    more = """EQIV $1 1/2-x, 1-y, z-1/2
OMIT -4
BIND CB O
FREE CA N
CONN 3 0.8 C
DFIX 1.52 0.01 CA C
DFIX -2.8 0.03 N O_$1
SADI 0.03 CA C CA CB
FLAT 0.05 CA C O N
CHIV 2.5 0.2 CA
SIMU 0.03 0.03 1.7 C CA
RIGU 0.004 0.004 CA C
ISOR 0.2 0.2 O
BUMP 0.04"""
    path = job(tmp_path, more.replace("FREE CA N\n", "").replace("ISOR 0.2 0.2 O\n", ""),
               symmetry="LATT -1\nSYMM 1/2-x,-y,1/2+z\nSYMM -x,1/2+y,1/2-z\nSYMM 1/2+x,1/2-y,-z\n",
               part="PART -1\n")
    path.with_suffix(".hkl").write_text("   1   2   0   10.00    1.00\n   0   2   0   20.00    1.00\n")
    doc = from_shelx(path, path.with_suffix(".hkl"))
    doc["refine"]["weights"] = [.05, 1, 2, 0, 0, .3]
    notes = write_shelx(Project(doc, tmp_path), tmp_path / "b")
    assert not any("restraint" in n for n in notes)
    back = from_shelx(tmp_path / "b.ins", tmp_path / "b.hkl")
    assert back["bonds"] == doc["bonds"]
    assert back["refine"]["weights"] == doc["refine"]["weights"]
    assert back["data"]["floor"] == -2 and [a["part"] for a in back["atoms"]] == [-1] * 5

    def values(d):
        st = structure_from(d)
        return sorted(np.round(np.abs(Restraints(st).evaluate()[0]), 5))
    np.testing.assert_allclose(values(back), values(doc), atol=2e-5)
    assert sorted(next(iter(b)) for b in back["restraints"]) == \
        sorted(next(iter(b)) for b in doc["restraints"])
