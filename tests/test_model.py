"""Building models from the forms of the window (aperiodic/model.py)."""
from copy import deepcopy
from pathlib import Path
import json
import shutil

import numpy as np
import pytest
import yaml

from aperiodic import gui, model
from aperiodic.project import Project
from aperiodic.symmetry import SuperspaceGroup

EXAMPLES = Path(__file__).parent.parent / "examples"
MAGNET, POWDER = EXAMPLES / "modulated_magnet/job.yaml", EXAMPLES / "pbso4/joint.yaml"


def opened(path):
    """A project and its form, as the page would send it back."""
    p = Project.load(path)
    return p, json.loads(json.dumps(model.form(p)))


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*/*.yaml")), ids=lambda p: p.stem)
def test_a_form_that_is_not_changed_changes_nothing(path):
    p, form = opened(path)
    assert model.read(form, p.doc, p.folder) == p.doc


def test_a_new_powder_project_is_the_one_written_by_hand():
    given = yaml.safe_load((EXAMPLES / "pbso4/neutron.yaml").read_text())
    phase, pattern = given["phases"][0], given["patterns"][0]
    form = model.blank(powder=True)
    form["structures"][0].update(name="PbSO4", symmetry="P n m a",
                                 cell=[str(v) for v in phase["cell"]])
    form["structures"][0]["atoms"] = [
        {"was": None, "label": a["label"], "element": a["element"], "x": [str(v) for v in a["x"]],
         "U": str(a["U"]), "occ": ""} for a in phase["atoms"]]
    form["patterns"] = [{"was": None, "file": pattern["file"], "format": pattern["format"],
                         "radiation": "neutron", "wavelength": str(pattern["wavelength"]),
                         "limits": " ".join(map(str, pattern["limits"])), "background": "6",
                         "profile": ", ".join(f"{k} {v}" for k, v in pattern["profile"].items())}]
    doc = model.read(form, None, EXAMPLES / "pbso4")
    assert doc["phases"][0]["atoms"] == phase["atoms"]
    assert doc["patterns"][0]["profile"] == pattern["profile"]
    assert doc["refine"]["free"]


def test_a_new_wave_starts_as_the_site_allows_and_refines():
    p, form = opened(MAGNET)
    before = [len(a.get("disp") or []) for a in p.doc["atoms"]]
    for a in form["structures"][0]["atoms"]:
        a["waves"]["disp"] += 1
    doc = model.read(form, p.doc, p.folder)
    new = Project(doc, p.folder)
    for i, (a, n) in enumerate(zip(new.structure.atoms, before)):
        assert len(doc["atoms"][i]["disp"]) == n + 1
        assert abs(np.array([doc["atoms"][i]["disp"][n][k] for k in ("sin", "cos")])).max() > 0
        v = a.get()
        assert np.allclose(new.structure.site_projector(i) @ v, v, atol=1e-5)


def test_renaming_an_atom_reaches_everything_that_names_it():
    p = Project.load(POWDER)
    doc = deepcopy(p.doc)
    doc["refine"]["links"] = [{"set": "PbSO4:O2.U", "to": "PbSO4:O1.U"}]
    doc["refine"]["free"].append(["PbSO4:O2.x"])
    form = model.form(type(p)(doc, p.folder))
    form["structures"][0]["name"] = "sulphate"
    form["structures"][0]["atoms"][3]["label"] = "Ox"
    out = model.read(form, doc, p.folder)
    assert out["refine"]["links"] == [{"set": "sulphate:Ox.U", "to": "sulphate:O1.U"}]
    assert out["refine"]["free"][-1] == ["sulphate:Ox.x"]
    form["structures"][0]["atoms"].pop(3)
    out = model.read(form, doc, p.folder)
    assert "links" not in out["refine"] and ["sulphate:Ox.x"] not in out["refine"]["free"]
    assert len(out["phases"][0]["atoms"]) == 4


def test_two_atoms_may_swap_their_names():
    p, form = opened(EXAMPLES / "pbso4/neutron.yaml")
    a = form["structures"][0]["atoms"]
    a[2]["label"], a[3]["label"] = "O2", "O1"
    out = model.read(form, p.doc, p.folder)["phases"][0]["atoms"]
    assert [b["label"] for b in out] == ["Pb", "S", "O2", "O1", "O3"]
    assert out[2]["x"] == p.doc["phases"][0]["atoms"][2]["x"]


def test_an_isotropic_atom_made_anisotropic_scatters_the_same():
    cell = [5.1, 6.2, 7.3, 81, 97, 112]                    # nothing is orthogonal here
    doc = {"cell": cell, "symmetry": "P -1", "radiation": "xray",
           "atoms": [{"label": "C1", "element": "C", "x": [0.1, 0.2, 0.3], "U": 0.03}]}
    form = model.form(Project(doc))
    form["structures"][0]["atoms"][0]["anisotropic"] = True
    six = model.read(form, doc)
    assert len(six["atoms"][0]["U"]) == 6
    H = np.array([[1, 0, 0], [0, 2, -1], [3, 1, 2], [-2, 4, 1]])
    F = [Project(d).structure.structure_factors(H)[0] for d in (doc, six)]
    assert np.allclose(*F, rtol=1e-4)
    back = model.form(Project(six))
    back["structures"][0]["atoms"][0]["anisotropic"] = False
    assert model.read(back, six)["atoms"][0]["U"] == pytest.approx(0.03, abs=1e-6)


def test_phases_are_added_and_removed():
    p, form = opened(POWDER)
    extra = {**model.blank(powder=True)["structures"][0], "name": "Pb", "symmetry": "F m -3 m",
             "cell": ["4.95"] * 3 + ["90"] * 3, "atoms": [
                 {"was": None, "label": "Pb", "element": "Pb", "x": ["0", "0", "0"], "U": "0.02"}]}
    form["structures"].append(extra)
    doc = model.read(form, p.doc, p.folder)
    assert [b["name"] for b in doc["phases"]] == ["PbSO4", "Pb"]
    q = Project.load(POWDER)
    doc["refine"]["free"].append(["Pb:a"])
    form = model.form(type(q)(doc, p.folder))
    del form["structures"][1]
    assert model.read(form, doc, p.folder) == p.doc


@pytest.mark.parametrize("symbol, q, kept, of", [
    ("P n m a", "0 0.3 0", 8, 8), ("P 63/m m c", "0.31 0 0\n0 0.31 0", 24, 24),
    ("P 4/m m m", "0.2 0 0", 8, 16), ("P 1 2/m 1", "0.1 0 0.3", 4, 4),
    ("P -1", "0.1 0.2 0.3", 2, 2)])
def test_a_space_group_grows_with_its_vectors(symbol, q, kept, of):
    """Little groups of the vectors: a tetragonal cell with q along a keeps half its rotations."""
    grown = model.grow(symbol, q)
    assert (grown["operations"], grown["of"]) == (kept, of)
    vectors = [[float(v) for v in line.split()] for line in q.splitlines()]
    assert len(SuperspaceGroup(grown["symmetry"].splitlines(),
                               vectors if len(vectors) > 1 else vectors[0])) == kept


@pytest.mark.parametrize("change, message", [
    (lambda s: s["atoms"][1].update(label="Pb"), "two atoms are called Pb"),
    (lambda s: s["atoms"][1].update(label="S 1"), "no spaces"),
    (lambda s: s["atoms"][1].update(element=""), "which element"),
    (lambda s: s["atoms"][1]["x"].__setitem__(0, "a"), "S, x: 'a' is not a number"),
    (lambda s: s["atoms"][1].update(U="1 2"), "1 or 6 numbers"),
    (lambda s: s["cell"].__setitem__(0, ""), "PbSO4, a"),
    (lambda s: s.update(symmetry=""), "symmetry is missing"),
    (lambda s: s.update(name=""), "needs a name")])
def test_what_cannot_be_a_model_is_said(change, message):
    p, form = opened(POWDER)
    change(form["structures"][0])
    with pytest.raises(ValueError, match=message):
        model.read(form, p.doc, p.folder)


def test_an_atom_in_a_rigid_body_or_restraint_is_not_dropped_silently():
    p = Project.load(MAGNET)
    first, second = [a["label"] for a in p.doc["atoms"][:2]]
    doc = {**deepcopy(p.doc), "restraints": [
        {"distance": 2.0, "esd": 0.02, "atoms": [[first, second]]}]}
    form = model.form(Project(doc, p.folder))
    form["structures"][0]["atoms"][1]["label"] = "New"
    assert model.read(form, doc, p.folder)["restraints"][0]["atoms"] == [[first, "New"]]
    del form["structures"][0]["atoms"][1]
    with pytest.raises(ValueError, match="restraints"):
        model.read(form, doc, p.folder)


def test_the_window_writes_models_with_undo_and_makes_new_ones(tmp_path):
    shutil.copytree(EXAMPLES / "pbso4", tmp_path / "pbso4")
    desk, name = gui.Desk(tmp_path), "pbso4/neutron.yaml"
    try:
        path = tmp_path / name
        text = path.read_text()
        form = desk.model(name)
        assert "neutron.gsa" in form["files"] and "neutron.yaml" not in form["files"]
        form["structures"][0]["atoms"][0]["U"] = "0.02"
        desk.build(name, form, before=text)
        assert yaml.safe_load(path.read_text())["phases"][0]["atoms"][0]["U"] == 0.02
        with pytest.raises(ValueError, match="something else"):
            desk.build(name, form, before=text)
        desk.undo(name)
        assert path.read_text() == text
        with pytest.raises(ValueError, match="exists already"):
            desk.build(name, form)
        for outside in "../new.yaml", "/tmp/new.yaml":
            with pytest.raises(Exception):
                desk.build(outside, form)
        broken = desk.model(powder=True)
        broken["patterns"] = [{"was": None, "file": "not there", "background": "6"}]
        with pytest.raises(Exception):
            desk.build("new.yaml", broken)
        assert not (tmp_path / "new.yaml").exists()
        empty = desk.model()
        with pytest.raises(ValueError, match="needs an atom"):
            desk.build("new.yaml", empty)
        empty["structures"][0]["atoms"] = [{"was": None, "label": "C1", "element": "C",
                                            "x": ["0", "0", "1/3"], "U": "0.01"}]
        assert desk.build("new.yaml", empty)["name"] == "new.yaml"
    finally:
        desk.close()


# Rigid bodies, riding atoms, restraints and twins ------------------------------------------------
GROUPS = {
    "title": "groups", "cell": [9.1, 10.2, 11.3, 81, 97, 104], "symmetry": "P -1",
    "radiation": "xray", "wavelength": 0.71, "atoms": [
        {"label": n, "element": n[0], "x": x,
         "U": [.03, .03, .03, 0, 0, 0] if n[0] != "H" else .03} for n, x in {
            "C1": [.2, .2, .2], "C2": [.35, .2, .2], "C3": [.4, .33, .22], "N1": [.1, .3, .22],
            "O1": [.6, .7, .7], "O2": [.75, .7, .7], "O3": [.8, .83, .72], "H1": [.2, .1, .22]
        }.items()],
    "rigid": [{"atoms": ["C2", "C3", "N1"], "copies": [["O1", "O2", "O3"]], "U": "same",
               "motion": [1, 1]}],
    "riding": [{"atoms": ["H1"], "on": "C1", "neighbours": ["C2", "N1"], "distance": 0.93,
                "shape": "planar", "U": 1.2}],
    "restraints": [
        {"distance": 1.4, "esd": 0.01, "atoms": [["C1", "C2"], ["C2", "C3 2_665"]]},
        {"distance": "equal", "atoms": [["C1", "C2"], ["C1", "N1"]]}, {"planar": ["C1", "C2", "C3", "N1"]},
        {"rigid_bond": "C*", "shear": True},
        {"similar_U": ["C*"], "within": 2.0},
        {"sum": {"C1.occ": 1, "C2.occ": 0.5}, "value": 1.5}],
    "refine": {"twin": {"laws": [[[-1, 0, 0], [0, -1, 0], [0, 0, 1]]], "fractions": [0.2],
                        "overlap": 0.01}, "fix": ["*.occ"]}}


def groups():
    p = Project(deepcopy(GROUPS), ".")
    return p, json.loads(json.dumps(model.form(p)))


def test_groups_restraints_and_twins_come_back_as_they_were():
    p, form = groups()
    assert model.read(form, p.doc) == p.doc
    for key in ("rigid", "riding", "restraints"):          # and written anew they are the same
        for b in form["structures"][0][key]:
            b["was"] = None
    form["twin"]["domains"][0]["was"] = None
    out = model.read(form, p.doc)
    assert out["restraints"][3].pop("rigid_bond") == ["C*"]
    p.doc["restraints"][3].pop("rigid_bond")
    assert out == p.doc


def test_groups_restraints_and_twins_are_written_in_the_form():
    p, form = groups()
    s = form["structures"][0]
    s["rigid"] = [{"was": None, "atoms": "O1 O2, O3", "copies": "", "shape": "fixed", "U": "tls",
                   "occ": "same", "motion": ""}]
    s["riding"][0].update(U="1.5", shape="")
    s["restraints"] = [{"was": None, "kind": "torsion", "value": "180", "esd": "",
                        "atoms": "C1 C2 C3 N1 2_555\n", "within": "", "shear": False},
                       {"was": None, "kind": "sum", "value": "1", "esd": "0.02", "within": "",
                        "atoms": "O1.occ, O2.occ -1/2", "shear": False}]
    form["twin"]["domains"].append({"was": None, "law": "0 1 0\n1 0 0\n0 0 -1", "fraction": "1/4"})
    out = model.read(form, p.doc)
    assert out["rigid"] == [{"atoms": ["O1", "O2", "O3"], "shape": "fixed", "U": "tls", "occ": "same"}]
    assert out["riding"] == [{"atoms": ["H1"], "on": "C1", "neighbours": ["C2", "N1"],
                              "distance": 0.93, "U": 1.5}]
    assert out["restraints"] == [{"torsion": 180, "atoms": [["C1", "C2", "C3", "N1 2_555"]]},
                                 {"sum": {"O1.occ": 1, "O2.occ": -0.5}, "value": 1, "esd": 0.02}]
    assert out["refine"]["twin"]["laws"][1] == [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    assert out["refine"]["twin"]["fractions"] == [0.2, 0.25]
    s["rigid"], s["riding"], s["restraints"], form["twin"]["domains"] = [], [], [], []
    out = model.read(form, p.doc)
    assert not {"rigid", "riding", "restraints"} & set(out) and out["refine"] == {"fix": ["*.occ"]}


@pytest.mark.parametrize("bonds", ["all", [["C2", "C3"]], [["C2", "C3"], ["C3", "C4"]]])
def test_bonds_that_turn_come_back(bonds):
    doc = deepcopy(GROUPS)
    doc["riding"] = []
    doc["atoms"].append({"label": "C4", "element": "C", "x": [.42, .33, .35], "U": .03})
    doc["atoms"].append({"label": "C5", "element": "C", "x": [.55, .4, .4], "U": .03})
    doc["rigid"] = [{"atoms": ["C1", "C2", "C3", "C4", "C5"], "shape": "fixed", "U": "libration",
                     "torsions": bonds}]
    p = Project(doc, ".")
    form = json.loads(json.dumps(model.form(p)))
    form["structures"][0]["rigid"][0]["was"] = None
    assert model.read(form, p.doc)["rigid"] == doc["rigid"]


def test_a_shape_given_as_coordinates_is_kept():
    doc = deepcopy(GROUPS)
    doc["rigid"][0].update(shape=[[0, 0, 0], [1.4, 0, 0], [2, 1.2, 0]], U="free")
    del doc["rigid"][0]["motion"]
    doc["rigid"][0]["within"] = .8
    p = Project(doc, ".")
    form = model.form(p)
    b = form["structures"][0]["rigid"][0]
    assert b["shape"] == model.GIVEN
    b["occ"] = "same"
    assert model.read(form, doc)["rigid"][0]["shape"] == doc["rigid"][0]["shape"]


def test_new_labels_reach_the_groups():
    p, form = groups()
    for a in form["structures"][0]["atoms"]:
        a["label"] = {"C3": "C9", "C1": "Ca"}.get(a["label"], a["label"])
    out = model.read(form, p.doc)
    assert out["restraints"][0]["atoms"] == [["Ca", "C2"], ["C2", "C9 2_665"]]
    assert out["restraints"][5]["sum"] == {"Ca.occ": 1, "C2.occ": 0.5}
    assert out["riding"][0]["on"] == "Ca" and out["rigid"][0]["atoms"][1] == "C9"


@pytest.mark.parametrize("change, message", [
    (lambda f: f["structures"][0]["atoms"].pop(2), "C3 is in"),
    (lambda f: f["structures"][0]["rigid"][0].update(atoms="C2, X1"), "no atom|as many"),
    (lambda f: f["structures"][0]["riding"][0].update(on=""), "on which atom"),
    (lambda f: f["structures"][0]["restraints"][0].update(value=""), "to what"),
    (lambda f: f["structures"][0]["restraints"][5].update(atoms="C1.occ 1 2"), "write it as"),
    (lambda f: f["structures"][0]["restraints"][2].update(atoms="C1 C2 C3"), "always lie in a plane"),
    (lambda f: f["twin"]["domains"][0].update(law="1 0\n0 1"), "three rows"),
    (lambda f: f["twin"]["domains"][0].update(fraction="1.2"), "leave something")])
def test_what_is_wrong_with_the_groups_is_said(change, message):
    p, form = groups()
    change(form)
    with pytest.raises(ValueError, match=message):
        model.read(form, p.doc)
