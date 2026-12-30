"""Single reflections left out by hand, and limits of the resolution."""
from pathlib import Path
import shutil

import numpy as np
import pytest
import yaml

from aperiodic import gui
from aperiodic.data import Reflections, equivalent_to
from aperiodic.project import Project

EXAMPLES = Path(__file__).parent.parent / "examples" / "modulated_magnet"


@pytest.fixture
def desk(tmp_path):
    shutil.copytree(EXAMPLES, tmp_path / "m")
    return gui.Desk(tmp_path)


def project(**data):
    p = Project.load(EXAMPLES / "job.yaml")
    return Project({**p.doc, "data": {**p.doc["data"], **data}}, p.folder)


def test_a_reflection_goes_with_its_equivalents():
    from aperiodic.symmetry import SuperspaceGroup
    group = SuperspaceGroup.from_symbol("P 4/m m m")
    H = np.array([[1, 2, 3, 0], [-2, 1, -3, 0], [1, 2, 0, 0], [2, 1, 3, 0], [1, 1, 3, 0]])
    refl = Reflections.make(H, np.ones(5), np.ones(5))
    assert equivalent_to(refl, group, [[2, -1, 3]]).tolist() == [True, True, False, True, False]
    with pytest.raises(ValueError, match="7 1 1 0 is not among"):
        equivalent_to(refl, group, [[7, 1, 1]])
    with pytest.raises(ValueError, match="3 to 4 indices"):
        equivalent_to(refl, group, [[1, 2, 3, 0, 1]])


def test_what_is_left_out_is_not_refined():
    data, _ = project().reflections()
    h = data.H[10].tolist()
    less, stats = project(omit=[h, data.H[20].tolist()]).reflections()
    assert stats["omitted"] == 2 and len(less) == len(data) - 2
    assert not (less.H == h).all(axis=1).any()
    keep = ~np.isin(np.arange(len(data)), [10, 20])
    assert np.array_equal(less.I, data.I[keep])
    assert len(project(omit=h).reflections()[0]) == len(data) - 1             # one row will do


def test_limits_of_the_resolution():
    data, _ = project().reflections()
    st = project().structure
    d = 0.5 / st.cell.stol(st.group.scattering(data.H))
    middle = float(np.median(d))
    assert len(project(resolution=middle).reflections()[0]) == (d >= middle).sum()
    both = project(resolution=[float(np.sort(d)[-3]), middle]).reflections()[0]
    assert len(both) == ((d >= middle) & (d <= np.sort(d)[-3])).sum()
    with pytest.raises(ValueError, match="smallest d"):
        project(resolution=[3, 2, 1]).reflections()


def test_a_spot_of_a_twin_goes_with_any_of_its_components(tmp_path):
    from aperiodic.data import Components
    group = Project({"cell": [4, 5, 6, 90, 90, 90], "symmetry": "P -1", "atoms": []}).structure.group
    parts = Components(np.array([0, 0, 1]), np.array([1, 2, 1]),
                       np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]]))
    refl = Reflections(np.array([[0, 1, 0, 0], [1, 1, 0, 0]]), np.ones(2), np.ones(2),
                       np.ones(2, int), parts)
    assert equivalent_to(refl, group, [[-1, 0, 0]]).tolist() == [True, False]


def test_the_window_leaves_out_and_takes_back(desk):
    name = "m/job.yaml"
    before = desk.open(name)
    f = before["fit"]
    assert not any(f["omitted"]) and f["sets"] is None
    out = desk.omit(name, f["hkl"][0], before=before["text"])
    g = out["fit"]
    assert g["reflections"] == f["reflections"] - 1 and g["R1"] != f["R1"]
    k = g["omitted"].index(True)
    assert g["hkl"][k] == f["hkl"][0] and sum(g["omitted"]) == 1
    assert g["calculated"][k] == pytest.approx(f["calculated"][0], rel=0.01)  # the scale moved
    desk.omit(name, f["hkl"][1])
    again = desk.omit(name, [-v for v in f["hkl"][0]], back=True)             # by an equivalent
    assert [again["fit"]["hkl"][k] for k in np.flatnonzero(again["fit"]["omitted"])] == [f["hkl"][1]]
    last = desk.omit(name, f["hkl"][1], back=True)
    assert last["fit"]["R1"] == f["R1"] and "omit" not in yaml.safe_load(last["text"])["data"]
    assert desk.undo(name)["fit"]["omitted"].count(True) == 1
    with pytest.raises(ValueError, match="changed by something else"):
        desk.omit(name, f["hkl"][0], before="x")


def test_of_several_sets_the_right_one(tmp_path):
    p = Project.load(EXAMPLES / "job.yaml")
    shutil.copy(EXAMPLES / p.doc["data"]["file"], tmp_path)
    doc = {k: v for k, v in p.doc.items() if k not in ("radiation", "wavelength")}
    beam = {k: p.doc[k] for k in ("radiation", "wavelength") if k in p.doc}
    settings = {k: v for k, v in (doc.get("refine") or {}).items() if k in ("fix", "links")}
    doc["refine"] = settings
    doc["data"] = [{"name": n, **beam, **p.doc["data"]} for n in ("one", "two")]
    (tmp_path / "j.yaml").write_text(yaml.safe_dump(doc))
    desk = gui.Desk(tmp_path)
    f = desk.open("j.yaml")["fit"]
    assert set(f["sets"]) == {"one", "two"}
    g = desk.omit("j.yaml", f["hkl"][0], name="two")["fit"]
    assert [g["sets"][k] for k in np.flatnonzero(g["omitted"])] == ["two"]
