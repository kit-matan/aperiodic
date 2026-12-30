"""Files for SHELXL, SHELXT and SIR, a CIF of the model, and the way back of ISODISTORT's CIF.

SHELXL, SHELXT, SIR and ISODISTORT do not run here: the files are read back by `import-shelx` and
`import-cif`, and ISODISTORT's is one written by hand in its layout."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from aperiodic import export
from aperiodic.__main__ import main
from aperiodic.distortion import adopt, setting
from aperiodic.project import Project, from_shelx, structure_from
from aperiodic.shelx import read_ins
from aperiodic.symmetry import SuperspaceGroup


def same(a, b):
    """Two descriptions of a crystal: intensities up to one scale, and the free parameters."""
    out = []
    for p in (a, b):
        refl, _ = p.reflections()
        r = p.refinement(refl)
        out.append((r.trial() / r.y.max(), len(r.constraints()[1])))
    (x, m), (y, n) = out
    assert m == n
    assert np.allclose(x, y, rtol=2e-3, atol=2e-6 * x.max())


CELL = [7.1, 8.3, 9.4, 90, 104, 90]
ATOMS = [
    {"label": "Zn1", "element": "Zn", "x": [.11, .23, .34], "U": [.01, .012, .015, .001, .002, .001]},
    {"label": "C1", "element": "C", "x": [.41, .42, .43], "U": .02},
    {"label": "C2", "element": "C", "x": [.55, .52, .41], "U": .025},
    {"label": "O1", "element": "O", "x": [.62, .60, .55], "U": .03},
    {"label": "Cl1", "element": "Cl", "x": [.8, .1, .2], "U": .02, "occ": .7},
    {"label": "Br1", "element": "Br", "x": [.8, .1, .2], "U": .02, "occ": .3}]


def crystal(tmp_path, group="P 1 21/n 1", atoms=ATOMS, cell=CELL, refine=None, **more):
    doc = {"title": "t", "cell": cell, "symmetry": group, "radiation": "xray", "wavelength": .71073,
           "atoms": atoms, **more}
    st = structure_from(doc)
    H = np.array([h for h in np.ndindex(9, 9, 9)]) - [4, 4, 0]
    H = H[(H != 0).any(axis=1)]
    I = abs(st.structure_factors(H)[0])**2
    I = 3.0 * I / I.max() * 1000
    keep = I > 1e-9
    with open(tmp_path / "t.hkl", "w") as fh:
        for h, i in zip(H[keep], I[keep]):
            fh.write("%4d%4d%4d%8.2f%8.2f\n" % (*h, i, 1 + .01 * i))
        fh.write("   0   0   0    0.00    0.00\n")
    doc |= {"data": {"file": "t.hkl", "format": "shelx"}, "refine": {"scale": 1.0, **(refine or {})}}
    (tmp_path / "t.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return Project.load(tmp_path / "t.yaml")


def back(p, tmp_path):
    notes = export.write_shelx(p, tmp_path / "s")
    return Project(from_shelx(tmp_path / "s.ins", tmp_path / "s.hkl"), tmp_path), notes


@pytest.mark.parametrize("group", ["P 1", "P -1", "P 1 21/n 1", "P 21 21 21", "I 41/a m d :2",
                                   "R 3 c :H", "F d -3 m :2", "C 1 2/c 1", "P 63", "A b a 2"])
def test_latt_and_symm_say_the_space_group(group, tmp_path):
    g = SuperspaceGroup.from_symbol(group)
    number, symm = export.lattice(g.operations)
    lines = ["TITL x", "CELL .7 9 9 9 90 90 90", "ZERR 1 0 0 0 0 0 0", f"LATT {number}",
             *(f"SYMM {s}" for s in symm), "SFAC C", "UNIT 1", "FVAR 1",
             "C1 1 .11 .13 .17 11 .05", "HKLF 4", "END"]
    (tmp_path / "x.ins").write_text("\n".join(lines))
    st, _ = read_ins(tmp_path / "x.ins")
    assert {op.key() for op in st.group.operations} == {op.key() for op in g.operations}


def test_an_origin_off_the_centre_is_refused():
    with pytest.raises(ValueError, match="origin"):
        export.lattice(SuperspaceGroup.from_symbol("F d -3 m :1").operations)


def test_shelxl_gets_the_same_crystal(tmp_path):
    q, notes = back(p := crystal(tmp_path), tmp_path)
    assert notes == []
    same(p, q)


def test_held_and_linked_parameters_become_free_variables(tmp_path):
    p = crystal(tmp_path, refine={"fix": ["Zn1.occ", "C[12].occ", "O1.occ", "O1.x"], "links": [
        {"target": "Br1.occ", "source": "Cl1.occ", "factor": -1, "offset": 1},
        *({"target": f"Br1.{n}", "source": f"Cl1.{n}"} for n in "xyz"),
        {"target": "C2.Uiso", "source": "C1.Uiso", "factor": 1.2}]})
    q, notes = back(p, tmp_path)
    text = (tmp_path / "s.ins").read_text()
    assert "EXYZ Cl1 Br1" in text and "PART 2" in text
    assert notes == []
    same(p, q)


def test_a_chain_of_links_ends_at_what_is_free(tmp_path):
    p = crystal(tmp_path, refine={"fix": ["[ZCO][n12].occ"], "links": [
        {"target": "Br1.occ", "source": "Cl1.occ", "factor": -1, "offset": 1},
        {"target": "O1.occ", "source": "Br1.occ", "factor": 1}]})
    for a in p.structure.atoms:
        if a.label == "O1":
            a.occ = .3
    codes, variables, *_ = export._free_variables(p, p.structure, [])
    assert codes["Cl1.occ"] == 21 and codes["Br1.occ"] == codes["O1.occ"] == -21
    assert variables == [.7]


def test_riding_hydrogens_go_as_afix(tmp_path):
    atoms = [*ATOMS, *({"label": f"H{k}", "element": "H", "x": [.4, .4, .4 + k / 50], "U": .03}
                       for k in (1, 2))]
    riding = [{"atoms": ["H1", "H2"], "on": "C1", "neighbours": ["C2", "Zn1"], "distance": .97,
               "angle": "shelx", "U": 1.2}]
    p = crystal(tmp_path, atoms=atoms, riding=riding, refine={"fix": ["*.occ"]})
    text_notes = export.write_shelx(p, tmp_path / "s")
    text = (tmp_path / "s.ins").read_text()
    after = text[text.index("AFIX 23"):].splitlines()
    assert after[0].split() == ["AFIX", "23", "0.97"]
    assert after[1].startswith("H1") and after[1].split()[-1] == "-1.200"
    assert not any("ride" in n for n in text_notes)


def test_a_twin_and_the_extinction(tmp_path):
    p = crystal(tmp_path, refine={"twin": {"laws": [[[1, 0, 0], [0, -1, 0], [0, 0, 1]]],
                                           "fractions": [.3]}, "extinction": .01}, group="P 1")
    q, notes = back(p, tmp_path)
    text = (tmp_path / "s.ins").read_text()
    assert "TWIN 1 0 0 0 -1 0 0 0 1 2" in text and "BASF 0.30000" in text and "EXTI" in text
    assert notes == []
    same(p, q)


def test_hklf5_goes_as_it_came(tmp_path):
    p = crystal(tmp_path)
    rows = (tmp_path / "t.hkl").read_text().splitlines()[:-1]
    with open(tmp_path / "five.hkl", "w") as fh:
        for k, row in enumerate(rows[:200]):
            h = [int(row[4 * i:4 * i + 4]) for i in range(3)]
            if k % 3 == 0:
                fh.write("%4d%4d%4d%s%4d\n" % (h[0], -h[1], h[2], row[12:], -2))
            fh.write(row + "%4d\n" % 1)
        fh.write("   0   0   0    0.00    0.00   0\n")
    p.doc["data"] = {"file": "five.hkl", "format": "shelx5", "merge": False}
    p.doc["refine"]["twin"] = {"fractions": [.2]}
    p = Project(p.doc, tmp_path)
    q, notes = back(p, tmp_path)
    assert "HKLF 5" in (tmp_path / "s.ins").read_text()
    a, b = (x.reflections()[0] for x in (p, q))
    assert np.array_equal(a.components.H, b.components.H) and np.allclose(a.I, b.I)


def test_long_names_are_told(tmp_path):
    atoms = [{**ATOMS[0], "label": "Zn1-long"}, {**ATOMS[1], "label": "C1'"}, *ATOMS[1:]]
    p = crystal(tmp_path, atoms=atoms)
    _, notes = back(p, tmp_path)
    assert "Zn1-long = Zn1" in notes[0] and "C1' = C1" in notes[0]


def test_shelxt_gets_no_atoms_and_its_answer_opens(tmp_path):
    p = crystal(tmp_path)
    assert main(["export", str(tmp_path / "t.yaml"), "shelxt", "-o", str(tmp_path / "u")]) in (0, None)
    text = (tmp_path / "u.ins").read_text().split("\n")
    assert text[-3:] == ["HKLF 4", "END", ""] and text[-4].startswith("UNIT")
    # what SHELXT leaves behind, by its description
    head = "\n".join(text[1:-3])
    sfac = text[[t[:4] for t in text].index("SFAC")].split()[1:]
    atoms = "\n".join(f"{a['label']} {sfac.index(a['element']) + 1} "
                      f"{' '.join(map(str, a['x']))} 11.00000 0.05000" for a in ATOMS[:4])
    (tmp_path / "u_a.res").write_text(
        f"TITL u_a.res in P2(1)/n\nREM Solution  1  R1  0.12,  Alpha = 0.01  in P2(1)/n\n{head}\n"
        f"L.S. 10\nBOND\nLIST 4\nFMAP 2\nPLAN 20\nREM <olex2>\nTEMP 20\nFVAR 1.0\n{atoms}\n"
        "HKLF 4\nREM END OF SOLUTION\nEND\nQ1 1 0.1 0.2 0.3 11.00000 0.05 1.23\n")
    out = tmp_path / "v.yaml"
    assert main(["import-shelx", str(tmp_path / "u_a.res"), str(tmp_path / "u.hkl"), str(out)]) in (0, None)
    q = Project.load(out)
    assert [a.label for a in q.structure.atoms] == ["Zn1", "C1", "C2", "O1"]


def test_what_these_programs_cannot_know_is_refused(tmp_path):
    p = crystal(tmp_path)
    p.structure.radiation = "electron"
    for write in (export.write_shelx, export.write_sir):
        with pytest.raises(ValueError, match="one set"):
            write(p, tmp_path / "s")


def test_large_intensities_are_scaled_into_the_columns(tmp_path):
    p = crystal(tmp_path)
    rows = (tmp_path / "t.hkl").read_text().split("\n")[:-2]
    with open(tmp_path / "free.hkl", "w") as fh:
        for row in rows:
            fh.write(f"{row[:4]} {row[4:8]} {row[8:12]} {float(row[12:20]) * 1e4} "
                     f"{float(row[20:28]) * 1e4}\n")
    p.doc["data"] = {"file": "free.hkl", "format": "hkl"}
    p = Project(p.doc, tmp_path)
    q, _ = back(p, tmp_path)
    lines = (tmp_path / "s.hkl").read_text().splitlines()
    assert {len(v) for v in lines} == {28}
    refl, r = q.reflections()[0], p.reflections()[0]
    assert np.allclose(refl.I / refl.I.max(), r.I / r.I.max(), atol=1e-5)


def test_sir(tmp_path):
    p = crystal(tmp_path)
    assert export.write_sir(p, tmp_path / "s") == []
    text = (tmp_path / "s.sir").read_text().split("\n")
    assert text[0] == "%structure s" and "   spacegroup P 21/n" in text
    assert "   content C 8 H" not in "\n".join(text)
    assert any(t.split()[:3] == ["content", "C", "8"] for t in text)
    assert text[-2:] == ["%continue", ""] and "   reflections s.hkl" in text


@pytest.mark.parametrize("symbol, name, choice", [
    ("P 1 21/c 1", "P 21/c", ""), ("F d -3 m :1", "F d -3 m", "1"), ("R 3 c :H", "R 3 c", "H"),
    ("P 21 21 21", "P 21 21 21", ""), ("P 1 1 21/b", "P 1 1 21/b", "")])
def test_space_group_names(symbol, name, choice):
    got = export.space_group_name(SuperspaceGroup.from_symbol(symbol).operations)
    assert got == (name, choice)


def test_a_cif_of_the_model(tmp_path):
    crystal(tmp_path)
    assert main(["export", str(tmp_path / "t.yaml"), "cif", "-o", str(tmp_path / "m")]) in (0, None)
    from aperiodic.cif import convert
    doc, _ = convert(tmp_path / "m.cif")
    a, b = structure_from(doc), Project.load(tmp_path / "t.yaml").structure
    H = np.array([[1, 2, 3], [2, 0, 2], [0, 4, 1], [-3, 1, 2]])
    assert np.allclose(abs(a.structure_factors(H)[0]), abs(b.structure_factors(H)[0]), rtol=2e-3)


# ISODISTORT -----------------------------------------------------------------------------
CHILD = """# Subgroup: 1 P1, basis={{{basis}}}, origin=({origin}), s=2, i=4
data_isodistort-output
_cell_length_a {cell[0]}
_cell_length_b {cell[1]}
_cell_length_c {cell[2]}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_magn_operation.id
_space_group_symop_magn_operation.xyz
{symmetry}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
{atoms}
loop_
_atom_site_moment.label
_atom_site_moment.crystalaxis_x
_atom_site_moment.crystalaxis_y
_atom_site_moment.crystalaxis_z
{moments}
"""


def parent(tmp_path, radiation="neutron"):
    """A square lattice with a cation at 0 and an anion at 1/2 1/2 z."""
    x = np.arange(10, 60, .1)
    np.savetxt(tmp_path / "p.xy", np.stack([x, 100 + 0 * x], axis=1))
    doc = {"title": "p", "phases": [{
        "name": "main", "cell": [4.0, 4.0, 6.0, 90, 90, 90], "symmetry": "P 4/n m m :1",
        "atoms": [{"label": "Fe1", "element": "Fe", "x": [0, 0, 0], "U": .004, "ion": "Fe2+"},
                  {"label": "Se1", "element": "Se", "x": [0, .5, .26], "U": .006}]}],
        "patterns": [{"file": "p.xy", "radiation": radiation, "wavelength": 1.8}],
        "refine": {"free": [["b*"], ["main:scale"]]}}
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return doc


def child(tmp_path, dx=0.0, moment=2.0):
    """a + b, b - a, c, with the moments alternating along the parent's a and b."""
    path = tmp_path / "child.cif"
    path.write_text(CHILD.format(
        basis="(1,1,0),(-1,1,0),(0,0,1)", origin="0,0,0", cell=(5.656854, 5.656854, 6.0),
        symmetry="1 x,y,z,+1\n2 x+1/2,y+1/2,z,-1",
        atoms=f"Fe1_1 Fe {dx:.5f} 0 0 1\nFe1_2 Fe 0.5 0 0 1\nSe1_1 Se 0.25 0.25 0.26 1\nSe1_2 Se 0.75 0.25 0.74 1",
        moments=f"Fe1_1 0 0 {moment}\nFe1_2 0 0 {-moment}"))
    return path


def test_the_setting_is_read_from_the_comment(tmp_path):
    P, origin = setting(child(tmp_path))
    assert np.allclose(P, [[1, -1, 0], [1, 1, 0], [0, 0, 1]]) and np.allclose(origin, 0)


def test_moments_go_into_the_project_of_the_parent(tmp_path):
    doc = parent(tmp_path)
    out, told, notes = adopt(doc, child(tmp_path), "main", ions={"Fe1": "Fe2+"})
    block = out["phases"][0]
    assert np.allclose(block["cell"][:3], [32**.5, 32**.5, 6], atol=1e-4)
    fe, other, *se = block["atoms"]
    assert np.allclose(other["moment"], [0, 0, -2]) and np.allclose(fe["moment"], [0, 0, 2]) and fe["ion"] == "Fe2+" and fe["U"] == .004
    assert len(se) == 2 and all(a["U"] == .006 and "moment" not in a for a in se)
    assert "no displacements" in told and notes == []
    assert ["main:*.m[xyz]"] in out["refine"]["free"]
    st = structure_from({k: block[k] for k in ("cell", "symmetry", "atoms")} | {"radiation": "neutron"})
    before = structure_from({k: doc["phases"][0][k] for k in ("cell", "symmetry", "atoms")}
                            | {"radiation": "neutron"})
    P = np.array([[1, -1, 0], [1, 1, 0], [0, 0, 1]])
    H = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 0], [2, 0, 1], [2, 1, 3]])
    # nuclear intensities of the parent in the larger cell of twice the volume
    assert np.allclose(abs(st.structure_factors(H @ P)[0]), 2 * abs(before.structure_factors(H)[0]),
                       rtol=1e-5)


def test_the_moments_give_the_reflections_between(tmp_path):
    out, *_ = adopt(parent(tmp_path), child(tmp_path), "main")
    st = structure_from({k: out["phases"][0][k] for k in ("cell", "symmetry", "atoms")}
                        | {"radiation": "neutron"})
    # 1 0 0 of the child is 1/2 1/2 0 of the parent, where only the moments scatter
    nuclear, magnetic, *_ = st.structure_factors(np.array([[1, 0, 0]]))
    assert abs(nuclear[0]) < 1e-9 and np.linalg.norm(magnetic) > .1


def test_displacements_are_taken_when_they_are_real(tmp_path):
    out, told, _ = adopt(parent(tmp_path), child(tmp_path, dx=.02), "main")
    assert np.allclose(out["phases"][0]["atoms"][0]["x"], [.02, 0, 0])
    assert "largest displacement 0.113 A" in told
    out, told, _ = adopt(parent(tmp_path), child(tmp_path, dx=.0001), "main")
    assert np.allclose(out["phases"][0]["atoms"][0]["x"], [0, 0, 0]) and "no displacements" in told


def test_a_cell_without_its_setting_can_be_given_one(tmp_path):
    path = child(tmp_path)
    path.write_text(path.read_text().split("\n", 1)[1])
    with pytest.raises(ValueError, match="cell|fit"):
        adopt(parent(tmp_path), path, "main")
    a, *_ = adopt(parent(tmp_path), path, "main", axes="a+b,-a+b,c", origin=[0, 0, 0])
    b, *_ = adopt(parent(tmp_path), child(tmp_path), "main")
    assert a == b


def test_what_does_not_correspond_is_refused(tmp_path):
    path = child(tmp_path)
    path.write_text(path.read_text().replace("Se1_2 Se 0.75 0.25 0.74", "Se1_2 Se 0.75 0.25 0.95"))
    with pytest.raises(ValueError, match="corresponds to"):
        adopt(parent(tmp_path), path, "main")


def test_xrays_do_not_see_the_moments(tmp_path):
    *_, notes = adopt(parent(tmp_path, "xray"), child(tmp_path), "main")
    assert any("not of neutrons" in n for n in notes)


def test_the_command(tmp_path):
    parent(tmp_path)
    child(tmp_path)
    out = tmp_path / "c.yaml"
    assert main(["adopt", str(tmp_path / "p.yaml"), str(tmp_path / "child.cif"), str(out),
                 "--ions", "Fe1=Fe2+"]) in (0, None)
    assert Project.load(out).phases[0].structure.magnetic


def test_powder_patterns_come_back(tmp_path):
    from aperiodic.readers import read
    project = Path(__file__).parents[1] / "examples" / "pbso4" / "xray.yaml"
    old = Project.load(project).patterns()[0]
    for kind in ("xye", "fxye"):
        main(["export", str(project), kind, "-o", str(tmp_path / "a")])
        x, y, sigma = read(tmp_path / f"a.{kind}")
        assert x == pytest.approx(old.x, abs=1e-5)
        assert y == pytest.approx(old.y, rel=1e-6) and sigma == pytest.approx(old.sigma, rel=1e-4)
