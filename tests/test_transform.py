"""Other axes, origins and modulation vectors describe the same crystal: the same intensities."""
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.data import full_law, generate
from aperiodic.project import Project, dump, structure_from
from aperiodic.transform import (Setting, Subgroups, axes_name, chosen, difference, lost_domains,
                                 parse_axes, symbol, transformed)

PEROVSKITE = {
    "cell": [3.905, 3.905, 3.905, 90, 90, 90], "symmetry": "P m -3 m", "radiation": "neutron",
    "wavelength": 1.0,
    "atoms": [{"label": "Sr", "element": "Sr", "x": [.5, .5, .5], "U": .008},
              {"label": "Ti", "element": "Ti", "x": [0, 0, 0], "U": .005},
              {"label": "O", "element": "O", "x": [.5, 0, 0], "U": [.004, .01, .01, 0, 0, 0]}]}
WAVES = {"disp": [{"sin": [.02, .01, -.01], "cos": [.01, -.02, .015]}],
         "U_mod": [{"sin": [.002, 0, .001, 0, .001, 0], "cos": [0, .003, 0, .001, 0, 0]}]}
MODULATED = {
    "cell": [5.1, 7.3, 8.9, 90, 104, 90], "q": [.27, 0, .41], "radiation": "neutron",
    "wavelength": 1.0,
    "symmetry": ["x1,x2,x3,x4", "x1,-x2,x3+1/2,x4+1/2", "-x1,-x2,-x3,-x4", "x1+1/2,x2+1/2,x3,x4"],
    "atoms": [{"label": "Mn", "element": "Mn", "x": [.11, .23, .37],
               "U": [.01, .012, .008, .001, .002, -.001], "ion": "Mn2+", "moment": [1, .5, -2],
               "moment_mod": [{"sin": [.3, 1, .2], "cos": [0, .4, .9]}], **WAVES},
              {"label": "O", "element": "O", "x": [.4, .1, .2], "U": .01, "crenel": [.3, .6],
               "disp": [{"odd": [.02, .01, 0], "even": [0, .01, .02]}]},
              {"label": "S", "element": "S", "x": [.3, .4, .05], "U": [.01, .01, .01, 0, 0, 0],
               "occ_mod": [{"sin": [.2], "cos": [.1]}], "occ": .8,
               "anharmonic": {"C": [.01, .02, -.01, .03, 0, .01, .02, 0, .01, .02]}}]}


def test_axes_are_read_and_written():
    assert (parse_axes("a-b,a+b,2c") == [[1, 1, 0], [-1, 1, 0], [0, 0, 2]]).all()
    for text in ("a-b,a+b,2c", "1/2a+1/2b,b,c", "-c,b,a"):
        assert axes_name(parse_axes(text)) == text
    for wrong in ("a,b", "a,b,a", "a,b,-c", "a,b,d", "ab,b,c"):
        with pytest.raises(ValueError, match="axes"):
            parse_axes(wrong)


@pytest.mark.parametrize("axes, origin, q", [
    ("a,b,c", [.25, .5, .125], None), ("a,b,c", [0, 0, 0, .3], None),
    ("c,a,b", [0, .25, .25], None), ("a+b,b,2c", [.25, .25, 0], None),
    ("1/2a+1/2b,-1/2a+1/2b,c", [0, 0, 0], None), ("a,b,c", [0, .25, 0], [1.27, 0, -.59]),
    ("2a+b,3b,c-a", [.5, 0, .25, .5], [.54, 1, .14])])
@pytest.mark.parametrize("t0", [None, .1])
def test_the_intensities_stay(axes, origin, q, t0):
    doc = MODULATED
    if t0 is not None:
        doc = {**doc, "q": [.25, 0, .5], "commensurate": {"t0": t0}}
        q = None
    new, before, after, change, notes = transformed(doc, parse_axes(axes), origin, q)
    assert difference(before, after, change) < 1e-5
    assert len(after.group) * after.cell.volume**-1 <= len(before.group) / before.cell.volume + 1e-9
    if q is not None:
        assert np.allclose(new["q"], q)
    # and the way back
    back = np.linalg.inv(change.P)
    old, _, last, change, _ = transformed(new, back, -change.inverse @ np.array(origin[:3]),
                                          doc["q"] if q is not None else None)
    assert difference(after, last, change) < 1e-5
    if not any("no longer" in note for note in notes):
        assert len(last.atoms) == len(before.atoms)


def test_a_centring_with_x4_changes_the_vector():
    doc = {**MODULATED, "symmetry": ["x1,x2,x3,x4", "x1+1/2,x2+1/2,x3,x4+1/2", "-x1,-x2,-x3,-x4"]}
    new, before, after, change, _ = transformed(doc, parse_axes("1/2a+1/2b,-1/2a+1/2b,c"))
    assert len(after.group) == 2 and abs(new["q"][0]) == pytest.approx(.5 - .135)
    assert difference(before, after, change) < 1e-5
    with pytest.raises(ValueError, match="no translation"):
        transformed({**doc, "symmetry": ["x1,x2,x3,x4"]}, parse_axes("1/2a,b,c"))
    with pytest.raises(ValueError, match="whole numbers"):
        transformed(doc, q=[.3, 0, .41])


def test_the_low_temperature_form_of_a_perovskite():
    new, before, after, change, notes = transformed(PEROVSKITE, parse_axes("a-b,a+b,2c"),
                                                    group="I 4/m c m")
    assert new["symmetry"] == "I 4/m c m"
    assert [a.label for a in after.atoms] == ["Sr", "Ti", "O", "O_2"]
    assert difference(before, after, change) < 1e-5
    # the free coordinate of the rotated octahedra, which cubic symmetry forbids
    k = after.atoms[2].names.index("x")
    assert after.site_projector(2)[k, k] > .4
    assert any("no longer symmetry" in n for n in notes)
    laws = lost_domains([change.inverse @ op.R3 @ change.P for op in before.group.operations],
                        [op.R3 for op in after.group.operations])
    assert len(laws) == 2
    with pytest.raises(ValueError, match="no subgroup"):
        transformed(PEROVSKITE, group="I 4/m c m")


def test_subgroups_of_the_perovskite_and_of_a_cell_twice_as_large():
    group = structure_from(PEROVSKITE).group
    found = Subgroups(group.operations)
    # 33 classes of subgroups of m-3m, as in International Tables A, 3.2.1
    assert len(found) == 33 and found.index(32) == 48
    assert {symbol(found[k])[0] for k in range(len(found)) if found.index(k) in (2, 3)} == \
        {"P432", "Pm-3", "P-43m", "P4/mmm"}
    double, lost = Setting(group, parse_axes("a,b,2c")).operations()
    assert len(double) == 32 and lost == 32
    found = Subgroups(double)
    maximal = {symbol(found[k])[1] for k in range(len(found)) if found.index(k) == 2}
    # International Tables A1 for P4/mmm: t-subgroups, and with c doubled
    assert maximal == {47, 65, 83, 89, 99, 111, 115} | {123, 124, 131, 132}


def test_subgroups_of_a_modulated_group():
    ops = structure_from(MODULATED).group.operations
    found = Subgroups(ops)
    assert len(found[0]) == 8 and {found.index(k) for k in range(len(found))} == {1, 2, 4, 8}
    kept = chosen(ops, "-x1,-x2,-x3,-x4; x1+1/2,x2+1/2,x3,x4")
    assert len(kept) == 4
    _, before, after, change, _ = transformed(MODULATED, group=kept)
    assert [a.label for a in after.atoms] == ["Mn", "Mn_2", "O", "O_2", "S", "S_2"]
    assert difference(before, after, change) < 1e-5
    with pytest.raises(ValueError, match="no symmetry"):
        chosen(ops, "-x1,x2,x3,x4")


def written(tmp_path, doc, laws=(), fractions=()):
    st = structure_from(doc)
    if st.group.modulated:
        H = generate(st, .4, mmax=2)
    else:
        H = generate(st, .6)
    parts = [H] + [np.round(H @ full_law(law, st.group)).astype(int) for law in laws]
    shares = [1 - sum(fractions), *fractions]
    I = sum(s * st.intensity(h)[0] for s, h in zip(shares, parts))
    H = H[:, :4 if st.group.modulated else 3]
    np.savetxt(tmp_path / "x.hkl", np.c_[H, I, .02 * I + .001 * I.max()], fmt="%.8g")
    out = {**doc, "data": {"file": "x.hkl", "format": "hklm" if st.group.modulated else "hkl"},
           "refine": {"scale": 1.0, "extinction": 0.0, "fix": ["*.occ"]}}
    if laws:
        out["refine"]["twin"] = {"laws": [np.asarray(law).tolist() for law in laws],
                                 "fractions": list(fractions)}
    dump(out, tmp_path / "x.yaml")
    return out


@pytest.mark.parametrize("doc, laws, more", [
    (PEROVSKITE, (), ["--axes", "a-b,a+b,2c", "--origin", "1/2,1/2,0"]),
    (MODULATED, (), ["--axes", "a,b,a+c", "--origin", "0,1/4,0", "--q", "1.68,0,-.59"]),
    (MODULATED, [np.diag([-1, 1, 1])], ["--axes", "1/2a+1/2b,-1/2a+1/2b,c"]),
])
def test_the_command_takes_the_data_along(tmp_path, capsys, doc, laws, more):
    if laws:                                          # a law that takes every spot to a spot
        doc = {**doc, "cell": [5.1, 7.3, 8.9, 90, 90, 90], "q": [0, 0, .41]}
    written(tmp_path, doc, laws, [.3] * len(laws))
    if "--q" in more:                                 # q in the axes a, b, a+c is .27 0 .68
        more = [*more[:-1], "1.27,0,-.32"]
    assert main(["transform", str(tmp_path / "x.yaml"), *more, "-o", str(tmp_path / "y.yaml")]) == 0
    assert "same" in capsys.readouterr().out
    for name in ("x", "y"):
        p = Project.load(tmp_path / f"{name}.yaml")
        r = p.refinement(p.reflections()[0])
        assert r.statistics(r.calculate()[0])["R1"] < 1e-4, name


def test_a_powder_phase(tmp_path):
    doc = {"phases": [{"name": "A", **{k: v for k, v in PEROVSKITE.items() if k != "radiation"}}],
           "patterns": [{"file": "x.xy", "radiation": "neutron", "wavelength": 1.5,
                         "phases": {"A": {"scale": 8.0, "axis": [0, 0, 1]}}}],
           "refine": {"free": ["A:scale", ["A:O.U11", "A:Sr.Uiso"]]}}
    new, before, after, change, _ = transformed(doc, parse_axes("a-b,a+b,2c"), phase="A")
    assert difference(before, after, change) < 1e-5
    assert new["patterns"][0]["phases"]["A"] == {"scale": .5, "axis": [0, 0, 2]}
    assert new["refine"]["free"][1] == ["A:O.U11", "A:Sr.Uiso", "A:O_2.U11"]


def test_what_goes_along(tmp_path):
    doc = {**PEROVSKITE, "symmetry": "P 21/c", "cell": [5, 6, 7, 90, 100, 90],
           "cell_esd": [.001, .002, .003, 0, .01, 0],
           "atoms": [{"label": "C1", "element": "C", "x": [.1, .2, .3], "U": .01},
                     {"label": "C2", "element": "C", "x": [.3, .3, .3], "U": .02}],
           "restraints": [{"distance": 1.5, "esd": .02, "atoms": [["C1", "C2 2_655"]]}],
           "refine": {"fix": ["C1.occ", "C2.x"], "links": [
               {"target": "C2.Uiso", "source": "C1.Uiso", "factor": 1.2}]}}
    new, before, after, change, notes = transformed(doc, parse_axes("c,-b,a"), [0, .5, 0])
    assert new["cell_esd"] == [.003, .002, .001, 0, .01, 0]
    assert new["refine"] == {"fix": ["C1.occ"], "links": doc["refine"]["links"]}
    assert any("C2.x" in n for n in notes)

    def length(st, name):
        from aperiodic.riding import parse_atom
        i, k, n = parse_atom(st, name)
        op = st.group.operations[k]
        return np.linalg.norm((op.R3 @ st.atoms[i].x + op.v[:3] + n - st.atoms[0].x)
                              @ st.cell.direct)
    assert length(after, new["restraints"][0]["atoms"][0][1]) == pytest.approx(
        length(before, "C2 2_655"), abs=1e-5)
    split, *_, notes = transformed(doc, group="P -1")
    assert "restraints" not in split and split["refine"]["fix"] == ["C1.occ", "C1_2.occ", "C2.x",
                                                                    "C2_2.x"]
    assert any("restraints" in n for n in notes)


def test_the_list(tmp_path, capsys):
    dump(PEROVSKITE, tmp_path / "x.yaml")
    assert main(["transform", str(tmp_path / "x.yaml"), "--subgroups"]) == 0
    text = capsys.readouterr().out
    number = next(line.split()[0] for line in text.splitlines() if "P4/mmm" in line)
    assert main(["transform", str(tmp_path / "x.yaml"), "--group", number]) == 0
    new = yaml.safe_load((tmp_path / "x_transformed.yaml").read_text())
    assert new["symmetry"] == "P 4/m m m" and len(new["atoms"]) == 4
