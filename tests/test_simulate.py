"""Simulated patterns against cctbx, against the model they come from, and refined back."""
import copy

import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.project import PowderProject, Project
from aperiodic.simulate import Simulation

SALT = {"title": "salt", "cell": [5.6402] * 3 + [90] * 3, "symmetry": "F m -3 m",
        "radiation": "xray", "wavelength": 1.5406, "atoms": [
            {"label": "Na1", "element": "Na", "x": [0, 0, 0], "U": .02},
            {"label": "Cl1", "element": "Cl", "x": [.5, .5, .5], "U": .015}]}
RUTILE = {"name": "rutile", "cell": [4.594, 4.594, 2.959, 90, 90, 90], "symmetry": "P 42/m n m",
          "atoms": [{"label": "Ti1", "element": "Ti", "x": [0, 0, 0], "U": .005},
                    {"label": "O1", "element": "O", "x": [.305, .305, 0], "U": .006}]}
# a time-of-flight bank
BANK = {"name": "bank", "two_theta": 144.8, "radiation": "neutron", "profile": {
    "difC": 7476.9, "alpha1": 0.17, "beta0": 0.03, "beta1": 0.004, "sig1": 30.0}}


def test_the_areas_are_those_of_cctbx():
    """Each reflection of a pattern without overlap: multiplicity, |F|^2 and Lorentz factor."""
    pytest.importorskip("cctbx")
    from cctbx import crystal, miller, xray
    from cctbx.array_family import flex
    s = Simulation(Project(SALT), limits=(20, 90), step=0.005, peak=5000, background=7)
    pattern, curve = s.patterns[0], s.curves[0] - 7
    symmetry = crystal.symmetry(unit_cell=(5.6402,) * 3 + (90,) * 3, space_group_symbol="F m -3 m")
    model = xray.structure(crystal_symmetry=symmetry)
    for label, x, u in (("Na", 0, .02), ("Cl", .5, .015)):
        model.add_scatterer(xray.scatterer(label=label, scattering_type=label, site=(x,) * 3, u=u))
    model.scattering_type_registry(table="wk1995")
    model.set_inelastic_form_factors(1.5406, "henke")
    found, expected = [], []
    for h in ((1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (2, 2, 2), (4, 0, 0), (4, 2, 0)):
        angle = 2 * np.degrees(np.arcsin(1.5406 / 2 / 5.6402 * np.sqrt(np.dot(h, h))))
        there = abs(pattern.x - angle) < 0.5
        found.append(curve[there].sum())
        ms = miller.set(symmetry, flex.miller_index([h]), anomalous_flag=False)
        F = abs(ms.structure_factors_from_scatterers(model, algorithm="direct").f_calc().data()[0])
        t = np.radians(angle / 2)
        expected.append(ms.multiplicities().data()[0] * F**2 * (1 + np.cos(2 * t) ** 2)
                        / (np.sin(t) ** 2 * np.cos(t)))
        assert abs(np.average(pattern.x[there], weights=curve[there]) - angle) < 1e-3
    ratio = np.array(found) / expected
    assert np.allclose(ratio / ratio.mean(), 1, atol=0.015)       # f' of two tables
    assert curve.max() == pytest.approx(5000, rel=1e-6)


def test_a_powder_project_gives_the_curve_of_its_refinement(tmp_path):
    x = np.arange(20, 100, 0.05)
    np.savetxt(tmp_path / "a.xy", np.column_stack([x, 100 + x, np.sqrt(100 + x)]))
    doc = {"phases": [RUTILE, {"name": "salt", **{k: SALT[k] for k in ("cell", "symmetry",
                                                                      "atoms")}}],
           "patterns": [{"file": "a.xy", "wavelength": [1.5406, 1.5444], "ratio": 0.5,
                         "profile": {"U": .02, "V": -.01, "W": .01, "X": .05, "SHL": .003},
                         "limits": [22, 95], "background": [20, 3, 1], "zero": 0.02,
                         "phases": {"rutile": {"scale": 0.7}, "salt": {"scale": 0.01}}}],
           "refine": {"free": ["zero"]}}
    p = PowderProject(copy.deepcopy(doc), tmp_path)
    r = p.refinement()
    s = Simulation(PowderProject(copy.deepcopy(doc), tmp_path))
    assert np.array_equal(s.patterns[0].x, r.patterns[0].x)
    assert np.allclose(s.curves[0], r.calculate()[0], rtol=1e-12)
    # without the file, the same limits, and another step
    doc["patterns"][0]["file"] = "nowhere.xy"
    s = Simulation(PowderProject(copy.deepcopy(doc), tmp_path), step=0.1)
    assert (s.patterns[0].x[0], s.patterns[0].x[-1]) == pytest.approx((22, 95))
    assert np.interp(40, s.patterns[0].x, s.curves[0]) > 20
    # and a given height
    s = Simulation(PowderProject(doc, tmp_path), step=0.1, peak=300)
    assert (s.curves[0] - s.patterns[0].background_curve()).max() == pytest.approx(300)


def test_phases_without_a_scale_get_equal_weights():
    doc = {"phases": [RUTILE, {"name": "salt", **{k: SALT[k] for k in ("cell", "symmetry",
                                                                      "atoms")}}],
           "patterns": [{"wavelength": 1.5406, "profile": {"W": .01}}]}
    s = Simulation(PowderProject(doc), limits=(20, 80))
    r = s.refinement
    parts = r.pattern_statistics(s.curves[0])["pattern"]["phases"]
    assert [parts[n]["weight_fraction"] for n in ("rutile", "salt")] == pytest.approx([.5, .5])


@pytest.mark.parametrize("block, first", [
    ({"wavelength": 1.909, "radiation": "neutron", "profile": {"W": .04, "X": .05}}, 15),
    (BANK, 4000)])
def test_refining_a_simulation_gives_the_model_back(tmp_path, capsys, block, first):
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump({"phases": [RUTILE], "patterns": [{**block, "name": "p"}]}))
    assert main(["simulate", str(path), "--noise", "3", "--background", "50", "--peak", "8000",
                 "--range", str(first), "150" if first < 100 else "26000"]) == 0
    assert "plan_simulated.xy" in capsys.readouterr().out
    phase = copy.deepcopy(RUTILE)
    phase["cell"][0] = phase["cell"][1] = 4.596
    phase["atoms"][1]["x"] = [.31, .31, 0]
    width = "W" if first < 100 else "sig1"
    p = PowderProject({"phases": [phase], "patterns": [
        {**block, "name": "p", "file": "plan_simulated.xy", "background": 3}], "refine": {"free": [
            ["b*", "rutile:scale"], ["rutile:[abc]", "rutile:*.x", "rutile:*.Uiso", width]]}},
        tmp_path)
    r = p.refinement()
    result = r.refine(cycles=40)
    assert result.converged and result.goof == pytest.approx(1, abs=0.05)
    for name, true in (("a", 4.594), ("c", 2.959), ("O1.x", .305), ("Ti1.Uiso", .005)):
        name = "rutile:" + name
        assert abs(result.values[name] - true) < 4 * result.esds[name] < 0.01


def test_from_the_measured_intensities_of_a_crystal(tmp_path, capsys):
    """Intensities calculated for a crystal give the pattern of its model."""
    from aperiodic.data import generate
    doc = {**SALT, "symmetry": "P 21/c", "cell": [6.1, 7.3, 8.2, 90, 104, 90], "atoms": [
        {"label": "S1", "element": "S", "x": [.12, .21, .34], "U": .02},
        {"label": "O1", "element": "O", "x": [.31, .27, .29], "U": .02}]}
    st = Project(doc).structure
    H, _ = generate(st, 0.55, 0, True, True)
    F2 = st.intensity(H)[0]
    with open(tmp_path / "x.hkl", "w") as fh:
        for h, f in zip(H, F2):
            fh.write(f"{h[0]} {h[1]} {h[2]} {f:.6f} 1.0\n")
    doc["data"] = {"file": "x.hkl", "format": "hkl"}
    options = dict(limits=(10, 90), wavelength=1.54)
    model = Simulation(Project(doc, tmp_path), **options)
    data = Simulation(Project({**doc, "atoms": []}, tmp_path),
                      measured=Project(doc, tmp_path).reflections()[0], **options)
    assert data.missing == 0
    assert np.allclose(model.curves[0], data.curves[0], atol=1.0)
    path = tmp_path / "crystal.yaml"
    path.write_text(yaml.safe_dump(doc))
    assert main(["simulate", str(path), "--measured", "--range", "10", "90"]) == 0
    assert (tmp_path / "crystal_simulated.png").exists()
    assert main(["simulate", str(path), "--measured", "--range", "10", "170"]) == 0
    assert "were not measured" in capsys.readouterr().out


def test_satellites_are_there_with_their_own_order():
    doc = {**SALT, "symmetry": ["-x1,-x2,-x3,-x4"], "cell": [4.1, 5.2, 6.3, 90, 95, 90],
           "q": [0, .27, 0], "atoms": [{**SALT["atoms"][0], "x": [.1, .2, .3],
                                        "disp": [{"sin": [.05, 0, 0], "cos": [0, 0, 0]}]}]}
    for order in (None, 2):
        s = Simulation(Project(doc), limits=(5, 60), order=order)
        assert abs(s.refinement.peaks[0, "phase"].H[:, 3]).max() == (order or 1)


def test_what_cannot_be_simulated(tmp_path, capsys):
    bare = {k: v for k, v in SALT.items() if k != "wavelength"}
    with pytest.raises(ValueError, match="--wavelength"):
        Simulation(Project(bare))
    with pytest.raises(ValueError, match="there is nothing in this range"):
        Simulation(Project(SALT), limits=(5, 10))
    with pytest.raises(ValueError, match="the range must rise"):
        Simulation(Project(SALT), limits=(50, 10))
    lebail = {"phases": [{**{k: SALT[k] for k in ("cell", "symmetry")}, "name": "x",
                          "lebail": True}],
              "patterns": [{"wavelength": 1.5, "profile": {"W": .01}}]}
    with pytest.raises(ValueError, match="no intensities to simulate"):
        Simulation(PowderProject(lebail))
    with pytest.raises(ValueError, match="missing file"):
        PowderProject(lebail).patterns()


def test_shares_by_weight(tmp_path, capsys):
    """In place of the scales of a project."""
    salt = {"name": "salt", **{k: SALT[k] for k in ("cell", "symmetry", "atoms")}}
    scales = {"rutile": {"scale": 3.}, "salt": {"scale": 1.}}
    doc = {"phases": [RUTILE, salt],
           "patterns": [{"wavelength": 1.5406, "profile": {"W": .01}, "phases": scales}]}
    s = Simulation(PowderProject(doc), limits=(20, 80), weights={"rutile": 30, "salt": 10})
    parts = s.refinement.pattern_statistics(s.curves[0])["pattern"]["phases"]
    assert [parts[n]["weight_fraction"] for n in ("rutile", "salt")] == pytest.approx([.75, .25])
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(doc))
    command = ["simulate", str(tmp_path / "a.yaml"), "--range", "20", "80", "--weight"]
    assert main([*command, "rutile=3", "salt=1"]) == 0
    for wrong in (["rutile"], ["rutile=1"], ["rutile=1", "salt=-1"]):
        assert main([*command, *wrong]) == 2
