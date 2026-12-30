"""Riding hydrogens and restraints read from SHELX and Jana files."""
import re

import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.jana import convert
from aperiodic.project import Project, from_shelx, structure_from
from aperiodic.restraints import Restraints
from aperiodic.shelx import read_ins
from test_jana import atom, numbers, write

INS = """TITL small
CELL 0.71073 8 9 10 90 95 90
ZERR 4 0 0 0 0 0 0
LATT 1
SYMM -X, 0.5+Y, 0.5-Z
SFAC C H O
UNIT 1 1 1
TEMP {temp}
EQIV $1 1-X, -0.5+Y, 0.5-Z
{instructions}
WGHT 0.05 0.2
FVAR 1.0
C1 1 0.30 0.20 0.30 11.0 0.02 0.03 0.04 0 0 0
AFIX 23
H1A 2 0.30 0.30 0.35 11.0 -1.2
H1B 2 0.30 0.15 0.40 11.0 -1.2
AFIX 0
C2 1 0.48 0.18 0.25 11.0 0.03
{c2}
C3 1 0.17 0.12 0.21 11.0 0.03
O1 3 0.90 0.68 0.22 11.0 0.03
HKLF 4
END
"""


def ins(tmp_path, instructions="", c2="", temp=20):
    path = tmp_path / "a.ins"
    path.write_text(INS.format(instructions=instructions, c2=c2, temp=temp))
    return path


def test_hydrogens_stand_where_shelxl_put_them(tmp_path):
    smtbx = pytest.importorskip("smtbx")
    from pathlib import Path
    path = Path(list(smtbx.__path__)[0]) / "regression/test_data/sucrose_p1.res"
    if not path.exists():
        pytest.skip("smtbx without its test data")
    text = re.sub(r"-1.[25]0000$", "0.05", path.read_text(), flags=re.M)
    (tmp_path / "s.ins").write_text(text)
    st, o = read_ins(tmp_path / "s.ins")
    assert len(st.riding) == 35
    assert o["twin"] == {"laws": [(-np.eye(3)).tolist()], "fractions": [-2.201456]}
    assert o["extinction"] == .04
    printed = {w[0]: np.array(w[2:5], float) for w in map(str.split, text.splitlines())
               if len(w) > 5 and w[0][0] == "H" and w[1] == "2"}
    away = [np.linalg.norm((a.x - printed[a.label]) @ st.cell.direct)
            for a in st.atoms if a.label in {h for r in st.riding for h in r["atoms"]}]
    assert max(away) < 2e-4                                          # five printed digits


def test_afix_and_riding_u(tmp_path):
    st, _ = read_ins(ins(tmp_path, c2="AFIX 147\nH2 2 0.5 0.1 0.2 11.0 -1.5\nAFIX 0"
                         .replace("147", "137 0.9"), temp=-100))
    first, second = st.riding
    assert first == {"atoms": ["H1A", "H1B"], "on": "C1", "neighbours": first["neighbours"],
                     "angle": "shelx", "distance": .99, "U": 1.2}
    assert sorted(first["neighbours"]) == ["C2", "C3"]
    assert second == {"atoms": ["H2"], "on": "C2", "neighbours": ["C1"], "distance": .9,
                      "torsion": "free", "U": 1.5}
    U = {a.label: a.U[0] for a in st.atoms if a.isotropic}
    # Ueq in a monoclinic cell, as SHELXL defines it
    assert U["H1A"] == pytest.approx(1.2 * ((.02 + .04) / np.sin(np.radians(95))**2 + .03) / 3)
    assert U["H2"] == pytest.approx(.045)


@pytest.mark.parametrize("temp, distance", [(20, .97), (-50, .98), (-173, .99)])
def test_shelxl_shortens_the_bond_when_warm(tmp_path, temp, distance):
    assert read_ins(ins(tmp_path, temp=temp))[0].riding[0]["distance"] == distance


def test_u_can_ride_alone(tmp_path):
    st, _ = read_ins(ins(tmp_path, c2="H2 2 0.5 0.1 0.2 11.0 -1.3"))
    assert st.riding[1] == {"atoms": ["H2"], "on": "C2", "U": 1.3}
    x = st.atoms[4].x if st.atoms[4].label == "H2" else None
    np.testing.assert_allclose(x, [.5, .1, .2])
    names = {n for n in st.ridden if n.startswith("H2.")}
    assert names == {"H2.Uiso"}


def test_restraints_and_symmetry_codes(tmp_path):
    lines = """DFIX 1.52 0.01 C1 C2 C1 C3
DANG 2.9 O1_$1 C3
SADI C1 C2 C1 C3
FLAT 0.05 C1 > O1
SIMU 0.02 0.04 1.7 C1 C2
DELU $C
RIGU
ISOR O1"""
    st, _ = read_ins(ins(tmp_path, lines))
    b = st.restraints
    assert b[0] == {"distance": 1.52, "esd": .01, "atoms": [["C1", "C2"], ["C1", "C3"]]}
    assert b[1]["esd"] == .04
    assert b[2] == {"distance": "equal", "esd": .02, "atoms": [["C1", "C2"], ["C1", "C3"]]}
    assert b[3] == {"planar": ["C1", "C2", "C3", "O1"], "esd": .05}
    assert b[4] == {"similar_U": ["C1", "C2"], "esd": .02, "within": 1.7}
    assert b[5] == {"rigid_bond": ["C1", "C2", "C3"], "esd": .01}
    assert b[6] == {"rigid_bond": ["C1", "C2", "C3", "O1"], "esd": .004, "shear": True}
    assert b[7] == {"isotropic_U": ["O1"], "esd": .1}
    # O1_$1 stands at 1-x, y-1/2, 1/2-z
    x = {a.label: a.x for a in st.atoms}
    there = np.array([1, -.5, .5]) + x["O1"] * [-1, 1, -1]
    away = np.linalg.norm((there - x["C3"]) @ st.cell.direct)
    delta = Restraints(structure_from({**as_doc(st), "restraints": [b[1]]})).evaluate()[0]
    np.testing.assert_allclose(abs(delta), abs(2.9 - away), atol=1e-9)


def as_doc(st):
    return {"cell": list(st.cell.parameters), "symmetry": ["-x,y+1/2,-z+1/2", "-x,-y,-z"],
            "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(),
                       "U": a.U.tolist() if len(a.U) > 1 else float(a.U[0])} for a in st.atoms]}


@pytest.mark.parametrize("instructions, c2", [
    ("SAME C1 C2 C3 O1 C1", ""), ("SAME_CF3 C1 C2", ""), ("DFIX 1.5 C1", ""), ("DFIX 1.5 C1 C9", ""), ("DFIX 1.5 C1 C2_$2", ""),
    ("DFIX_2 1.5 C1 C2", ""), ("HFIX 43 C2", ""),
    ("", "AFIX 66\nH2 2 0.5 0.1 0.2 11.0 0.05\nAFIX 0"),
    ("", "AFIX 27\nH2 2 0.5 0.1 0.2 11.0 0.05\nAFIX 0"),
    ("DFIX_CF3 1.5 C1 C2", ""), ("DFIX 1.5 C1_+ C2", ""), ("SUMP 1 .01 1 2", ""),
    ("TWIN 1 0 0 0 -1 0 0 0 -1 3\nBASF .2", ""), ("TWIN 1 0 0", ""), ("FRAG 17 1 2", ""),
    ("SFAC Cl 9 1 1 1 1 1 1 1 1 0 0 1 1 35", "Cl1 4 0.5 0.1 0.2 11.0 0.05"),
    ("", "AFIX 13\nH2 2 0.5 0.1 0.2 11.0 0.05\nAFIX 0")])
def test_what_shelx_says_and_we_cannot_is_refused(tmp_path, instructions, c2):
    with pytest.raises(ValueError):
        read_ins(ins(tmp_path, instructions, c2))


def test_a_code_that_is_no_operation_matters_only_where_it_is_used(tmp_path):
    more = "EQIV $2 Y, X, .5-Z\n"
    assert read_ins(ins(tmp_path, more + "DFIX 1.5 C1 O1_$1"))[0].restraints
    with pytest.raises(ValueError):
        read_ins(ins(tmp_path, more + "DFIX 1.5 C1 O1_$2"))


def test_intensities_from_an_fcf_and_numbers_of_numpy(tmp_path):
    from aperiodic.project import dump
    path = ins(tmp_path)
    (tmp_path / "a.fcf").write_text("data_a\nloop_\n_refln_index_h\n_refln_index_k\n"
                                    "_refln_index_l\n_refln_F_squared_meas\n"
                                    "_refln_F_squared_sigma\n1 0 0 5.0 0.2\n0 2 0 7.0 0.3\n")
    doc = from_shelx(path, "a.fcf")
    assert doc["data"]["format"] == "cif" and from_shelx(path, "a.hkl")["data"]["format"] == "shelx"
    doc["refine"] = {**(doc.get("refine") or {}), "scale": np.float64(1.5), "cycles": np.int64(4)}
    dump(doc, tmp_path / "a.yaml")
    p = Project.load(tmp_path / "a.yaml")
    assert p.settings["scale"] == 1.5 and p.settings["cycles"] == 4
    assert sorted(p.reflections()[0].I) == [5., 7.]


def test_the_project_keeps_them(tmp_path):
    from aperiodic.project import dump
    path = ins(tmp_path, "DFIX 1.52 C1 C2")
    dump(from_shelx(path, "a.hkl"), tmp_path / "a.yaml")
    a, b = read_ins(path)[0], Project.load(tmp_path / "a.yaml").structure
    assert a.riding == b.riding and a.restraints == b.restraints
    np.testing.assert_allclose(a.get(), b.get(), atol=1e-6)


# Jana ------------------------------------------------------------------------------------
M50 = ["cell 8 9 10 90 95 90", "lattice P", "symmetry x y z", "symmetry -x y+1/2 -z+1/2",
       "symmetry -x -y -z", "symmetry x -y+1/2 z+1/2", "atom C atradius 0.77",
       "atom H atradius 0.46"]


def jana(tmp_path, commands, atoms):
    m40 = [f"{len(atoms):5d}    0    0    0", *numbers([1, 0, 0, 0, 0, 0], "100000"),
           *numbers([0] * 6)]
    for label, x, U in atoms:
        m40 += atom(label, 2 if label[0] == "H" else 1, 1, 1, x, U,
                    "0000000000" if label[0] == "H" else "0111100000")
    out = tmp_path / "out.yaml"
    doc, notes = convert(write(tmp_path, M50, m40, refine=commands), out)
    return doc, notes, Project.load(out).structure


CHAIN = [("C1", (.30, .20, .30), .03), ("C2", (.48, .18, .25), .03), ("C3", (.17, .12, .21), .03)]


def test_jana_commands(tmp_path):
    a, b = (np.array(x) for _, x, _ in CHAIN[1:])
    doc, notes, st = jana(tmp_path, [
        "keep hydro tetrahed C1 2 2 C2 C3 0.96 H1c1 H2c1", "keep ADP riding C1 1.2 H1c1 H2c1",
        "distfix 1.5 0.001 C1 C2; C1 C3;", "anglefix 110 0.1 C2 C1 C3",
        "distfix = 0.002 C1 C2; C1 C3", "keep geom plane C1 C2 C3"],
        CHAIN + [("H1c1", (.30, .30, .35), .036), ("H2c1", (.30, .15, .40), .036)])
    assert doc["riding"] == [{"atoms": ["H1c1", "H2c1"], "on": "C1", "neighbours": ["C2", "C3"],
                              "shape": "tetrahedral", "distance": .96, "U": 1.2}]
    assert [list(r)[0] for r in doc["restraints"]] == ["distance", "angle", "distance"]
    assert any("plane" in n for n in notes) and any("moves the hydrogen" in n for n in notes)
    assert "links" not in doc["refine"]
    assert not any("H1c1.x" in f or "H1c1.[" in f for f in doc["refine"]["fix"])


def test_jana_neighbours_by_symmetry_and_the_sum_rule(tmp_path):
    # C4 stands so that only its image by -x+1, y-1/2, -z+1/2 is next to C1
    near = np.array([.33, .33, .22])
    home = np.array([1 - near[0], near[1] + .5, .5 - near[2]])
    atoms = CHAIN + [("C4", home, .03), ("H1", (.3, .16, .4), .036)]
    doc, notes, st = jana(tmp_path, ["keep hydro tetrahed C1 3 1 C2 C3 C4#s2t1,-1,0 0.98 H1"], atoms)
    block, = doc["riding"]
    assert block["shape"] == "apical"
    cell = Cell(8, 9, 10, 90, 95, 90)
    c1 = np.array(CHAIN[0][1])
    rays = [(np.array(x) - c1) @ cell.direct for x in (CHAIN[1][1], CHAIN[2][1], near)]
    down = -sum(r / np.linalg.norm(r) for r in rays)
    want = .98 * down / np.linalg.norm(down)
    np.testing.assert_allclose((st.atoms[4].x - c1) @ cell.direct, want, atol=1e-6)


def test_jana_commands_that_fit_nothing_are_named(tmp_path):
    doc, notes, _ = jana(tmp_path, ["keep hydro triang C1 2 1 C2 C9 0.96 H1", "distfix 1.5 C1 C2",
                                    "distfix 1.5 0.01 C1 C2 C3"],
                         CHAIN + [("H1", (.30, .30, .35), .036)])
    assert "riding" not in doc and "restraints" not in doc
    assert len(notes) >= 3


# More of SHELX ---------------------------------------------------------------------------
def body(tmp_path, text, head="", tail="", sfac="C H O", cell="8 9 10 90 95 90", symm="LATT 1"):
    path = tmp_path / "b.ins"
    path.write_text(f"""CELL 0.71073 {cell}
{symm}
SFAC {sfac}
{head}
FVAR 1.0 0.6 0.3
{text}
HKLF 4
{tail}
END
""")
    return read_ins(path)


CF3 = """C1 1 {0:.2f} 0.10 0.20 11 .03
F1 3 {0:.2f} 0.20 0.10 11 .03
F2 3 {0:.2f} 0.20 0.28 11 .03
"""


def test_residues(tmp_path):
    """Checked against the parser of iotbx, which expands the names too."""
    parsers = pytest.importorskip("iotbx.shelx")
    text = ("C1 1 .5 .5 .5 11 .03\nRESI 1 CF3\n" + CF3.format(.1) + "RESI 2 CF3\n" + CF3.format(.4) + "RESI 4 TOL\n"
            + CF3.format(.7))
    head = """DFIX_CF3 1.33 .01 C1 F1 C1 F2
SADI_CF3 F1 F2 C1 F1
DFIX_4 1.5 C1 F1
DFIX 2.5 C1 F1_4
DFIX_1 2.6 C1 C1_+
FLAT_* C1 F1 F2 C1_4"""
    st, _ = body(tmp_path, text, head, sfac="C H F")
    assert [a.label for a in st.atoms] == ["C1"] + [f"{a}_{n}" for n in (1, 2, 4)
                                                     for a in ("C1", "F1", "F2")]
    said = [(b["distance"], [tuple(p) for p in b["atoms"]]) for b in st.restraints
            if "distance" in b]
    assert said[:2] == [(1.33, [(f"C1_{n}", f"F1_{n}"), (f"C1_{n}", f"F2_{n}")]) for n in (1, 2)]
    assert said[2:4] == [("equal", [(f"F1_{n}", f"F2_{n}"), (f"C1_{n}", f"F1_{n}")])
                         for n in (1, 2)]
    assert said[4:] == [(1.5, [("C1_4", "F1_4")]), (2.5, [("C1", "F1_4")]), (2.6, [("C1_1", "C1_2")])]
    model = parsers.parse_smtbx_refinement_model(
        file=open(tmp_path / "b.ins"))
    names = [a.label for a in st.atoms]
    ours = {(d, tuple(names.index(a) for a in p)) for d, pairs in said if d != "equal"
            for p in pairs}
    assert {(p.distance_ideal, tuple(p.i_seqs)) for p in model.proxies()["bond"]} == ours


def test_same_makes_like_distances_equal(tmp_path):
    text = CF3.format(.1) + "SAME .03 C1 F1 F2\n" + CF3.format(.4).replace("C1", "C2") \
        .replace("F1", "F3").replace("F2", "F4")
    st, _ = body(tmp_path, text, sfac="C H F")
    assert st.restraints == [
        {"distance": "equal", "esd": .03, "atoms": [["C1", "F1"], ["C2", "F3"]]},
        {"distance": "equal", "esd": .03, "atoms": [["C1", "F2"], ["C2", "F4"]]},
        {"distance": "equal", "esd": .04, "atoms": [["F1", "F2"], ["F3", "F4"]]}]


RING = """AFIX {0}
C1 1 .30 .30 .30 11 .03
C2 1 .45 .33 .30 11 .03
AFIX 43
H2 2 .5 .43 .3 11 -1.2
AFIX {1}
C3 1 .53 .22 .30 11 .03
C4 1 .47 .08 .30 11 .03
C5 1 .32 .05 .30 11 .03
C6 1 .23 .17 .30 11 .03
AFIX 0
O1 3 .8 .8 .8 11 .03"""


@pytest.mark.parametrize("code, side", [("66", 1.39), ("69", 1.39), ("6", None)])
def test_rigid_groups(tmp_path, code, side):
    st, _ = body(tmp_path, RING.format(code, "65" if len(code) > 1 else "5"))
    assert st.rigid[0]["atoms"] == [f"C{n}" for n in range(1, 7)]
    assert ("size" in st.rigid[0]) == ("9" in code)
    x = np.array([a.x for a in st.atoms if a.label[0] == "C"]) @ st.cell.direct
    if "9" in code:                                     # keeps the size it has
        side = np.linalg.norm(x[0] - x[1])
        assert 1.2 < side < 1.5
    if side:
        np.testing.assert_allclose(np.linalg.norm(x - np.roll(x, 1, 0), axis=1), side, atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(x - np.roll(x, 3, 0), axis=1), 2 * side, atol=1e-4)
    assert st.riding[0]["on"] == "C2" and set(st.riding[0]["neighbours"]) == {"C1", "C3"}


@pytest.mark.parametrize("m, bonds, lengths", [(5, 5, {1.42}), (10, 10, {1.42, 1.51}), (11, 11, {1.39})])
def test_ideal_groups(m, bonds, lengths):
    from aperiodic.shelx import _group_shape
    x = _group_shape(m, None)
    d = np.linalg.norm(x[:, None] - x[None], axis=2)[np.triu_indices(len(x), 1)]
    assert sum(d < 1.6) == bonds and {round(v, 2) for v in d[d < 1.6]} == lengths
    if m == 11:                                                    # a figure of eight
        near = np.linalg.norm(x - np.roll(x, -1, 0), axis=1)
        np.testing.assert_allclose(near[[0, 1, 2, 3, 4, 6, 7, 8]], 1.39)


def test_a_group_from_a_fragment(tmp_path):
    text = """FRAG 17 10 10 10 90 90 90
C1 1 0 0 0
O1 3 .12 0 0
O2 3 0 .13 0
FEND
AFIX 176
C1 1 .3 .3 .3 11 .03
O1 3 .45 .3 .3 11 .03
O2 3 .3 .43 .3 11 .03
AFIX 0"""
    st, _ = body(tmp_path, text)
    x = [a.x @ st.cell.direct for a in st.atoms]
    assert [np.linalg.norm(x[a] - x[b]) for a, b in ((0, 1), (0, 2), (1, 2))] == pytest.approx(
        [1.2, 1.3, np.hypot(1.2, 1.3)], abs=1e-4)


def test_what_afix_and_part_set(tmp_path):
    st, o = body(tmp_path, """AFIX 1
C1 1 .1 .1 .1 11 .03
AFIX 2
C2 1 .1 .1 .4 11 .03
AFIX 0
PART 1 21
C3 1 .5 .5 .1 11 .03
PART 2 -21
C4 1 .5 .5 .3 11 .03
PART 0
C5 1 .1 .5 31.0 11 31.0
C6 1 .1 .8 30.5 11 .03""")
    held = {f for f in o["fix"] if f[:2] in ("C1", "C2")}
    assert held == {"C1.x", "C1.y", "C1.z", "C1.occ", "C1.Uiso", "C2.occ", "C2.Uiso"}
    p = {n: v for n, v in zip(st.names, st.get())}
    assert (p["C3.occ"], p["C4.occ"]) == pytest.approx((.6, .4))
    assert (p["C5.z"], p["C5.Uiso"], p["C6.z"]) == pytest.approx((.3, .3, .15))
    links = {k.target: k for k in o["links"]}
    assert set(links) == {"C4.occ", "C5.Uiso", "C6.z"}
    assert links["C6.z"].factor == .5 and links["C4.occ"].factor == -1


def test_two_methyls(tmp_path):
    hydrogens = "\n".join(
        f"H{k} 2 {x:.4f} {y:.4f} {z:.4f} {('21', '-21')[k // 3]} -1.5" for k, (x, y, z) in enumerate(
            np.array([.3, .3, .3]) + np.array([[-.03, .1 * np.cos(a), .09 * np.sin(a)] for a in
                                               np.radians([0, 120, 240, 60, 180, 300])])))
    st, _ = body(tmp_path, f"C2 1 .48 .3 .3 11 .03\nC1 1 .3 .3 .3 11 .03\nAFIX 127\n{hydrogens}"
                 "\nAFIX 0", cell="8 9 10 90 90 90")
    assert st.riding[0]["torsion"] == "free" and len(st.riding[0]["atoms"]) == 6
    x = np.array([a.x for a in st.atoms]) @ st.cell.direct
    apart = np.linalg.norm(x[2:, None] - x[None, 2:], axis=2)[np.triu_indices(6, 1)]
    r = np.sqrt(8 / 9) * .96
    np.testing.assert_allclose(np.sort(apart), r * np.repeat([1, np.sqrt(3), 2], [6, 6, 3]),
                               rtol=1e-6)


def test_the_twin_laws_powers(tmp_path):
    turn = "0 1 0 -1 -1 0 0 0 1"
    cell = "8 8 9 90 90 120"
    _, o = body(tmp_path, "C1 1 .1 .2 .3 11 .03", f"TWIN {turn} -6\nBASF .1 .1 .1 .1 .1",
                cell=cell, symm="LATT -1")
    laws = np.array(o["twin"]["laws"])
    R = np.reshape([float(v) for v in turn.split()], (3, 3)).T
    for law, want in zip(laws, [R, R @ R, -np.eye(3), -R, -R @ R]):
        np.testing.assert_allclose(law, want)


def test_twinned_and_extinct_data_refine(tmp_path):
    """Intensities calculated here by hand from a file with TWIN, BASF, EXTI and DISP; nothing is
    left to refine."""
    from aperiodic.refine import Refinement
    text = "O1 3 .1 .2 .3 11 .03\nC1 1 .3 .1 .1 11 .02\nC2 1 .4 .25 .7 11 .02"
    head = "DISP $O .3 .5\nTWIN 0 1 0 1 0 0 0 0 -1\nBASF .3\nEXTI .02"
    st, _ = body(tmp_path, text, head, cell="8 8 10 90 90 90", symm="LATT -1")
    hkl = np.array([(h, k, l) for h in range(4) for k in range(-3, 4) for l in range(1, 5)])

    def squared(hkl):
        F = 0
        s = np.sqrt((hkl[:, :2]**2).sum(1) / 64 + hkl[:, 2]**2 / 100) / 2
        for a in st.atoms:
            from aperiodic.scattering import scattering_factor
            f = scattering_factor(a.element, s, "xray", None, (0, 0))
            f = f + (.3 + .5j if a.element == "O" else 0 if a.dispersion else
                     scattering_factor(a.element, s[:1], "xray", .71073)[0]
                     - scattering_factor(a.element, s[:1], "xray", None, (0, 0))[0])
            F = F + f * np.exp(2j * np.pi * hkl @ a.x - 8 * np.pi**2 * a.U[0] * s**2)
        return abs(F)**2, 2 * s * .71073 / 2
    (I, sin), (J, _) = squared(hkl), squared(np.column_stack([hkl[:, 1], hkl[:, 0], -hkl[:, 2]]))
    I = .7 * I + .3 * J
    I = I / np.sqrt(1 + .001 * .02 * I * .71073**3 / (2 * sin * np.sqrt(1 - sin**2)))
    (tmp_path / "b.hkl").write_text("".join(f"{h:4d}{k:4d}{l:4d}{v:8.3f}{.02:8.3f}{1:4d}\n"
                                            for (h, k, l), v in zip(hkl, I)))
    project = from_shelx(tmp_path / "b.ins", tmp_path / "b.hkl")
    from aperiodic.project import dump
    dump(project, tmp_path / "b.yaml")
    project = Project.load(tmp_path / "b.yaml")
    r = project.refinement(project.reflections()[0])
    assert r.statistics(r.calculate()[0])["R1_all"] < 2e-4


def test_sums_of_occupancies(tmp_path):
    text = """C1 1 .1 .1 .1 21 .03
C2 1 .1 .1 .3 21 .03
O1 3 .1 .1 .5 -31 .03"""
    st, _ = body(tmp_path, text, "SUMP 1.0 0.01 1.0 2 2.0 3")
    # free variables 2 and 3 are C1's occupancy and one minus O1's
    assert st.restraints == [{"sum": {"C1.occ": 1.0, "O1.occ": -2.0}, "value": -1.0, "esd": .01}]
    delta = Restraints(st).evaluate()[0]
    assert abs(delta) == pytest.approx([abs(.6 + 2 * .3 - 1)])


def test_a_scattering_factor_written_out(tmp_path):
    # carbon, International Tables C 6.1.1.4, with other f' and f''
    line = ("SFAC C 2.31 20.8439 1.02 10.2075 1.5886 .5687 .865 51.6512 .2156 .01 .02 11 .77 12.01\n"
            "SFAC H")
    path = tmp_path / "c.ins"
    path.write_text(f"CELL .71 8 9 10 90 90 90\nLATT 1\n{line}\nFVAR 1\nC1 1 .1 .1 .1 11 .03\nEND")
    st, _ = read_ins(path)
    assert tuple(st.atoms[0].dispersion) == (.01, .02)


@pytest.mark.parametrize("merg, friedel, imaginary", [("", False, None), ("MERG 3", True, None),
                                                      ("MERG 4", True, 0.0)])
def test_friedel_pairs_as_shelxl_treats_them(tmp_path, merg, friedel, imaginary):
    st, o = body(tmp_path, "O1 3 .1 .2 .3 11 .03", merg, symm="LATT -1")
    assert o["friedel"] is friedel
    assert (st.atoms[0].dispersion or (0, None))[1] == imaginary
