"""The reflections of a crystal beside a powder pattern, in one refinement."""
import itertools

import numpy as np
import pytest
import yaml

from aperiodic import model, views
from aperiodic.__main__ import main
from aperiodic.arrangements import ALIKE, Arrangement
from aperiodic.project import PowderProject, Project, dump, with_paths

from test_arrangements import FE, K, MONO, O, helix, table

WAVE = [[1.2, 0, 1.6], [0, 2, 0]]
SPIRAL = {**FE, "ion": "Fe3+", "moment": [0, 0, 0], "moment_mod": [{"sin": WAVE[0], "cos": WAVE[1]}]}
Q = [0, 0, .31]


def indices(main_lines=True):
    return np.array([(h, k, l, m) for h, k, l in itertools.product(range(-3, 4), range(4), range(-3, 4))
                     for m in (-1, 0, 1) if (m or main_lines) and any((h, k, l, m))
                     and abs(h) + k + abs(l) < 6])


def both(folder, atoms=(SPIRAL, O), main_lines=True, seed=0, refine=None, noise=1.0):
    """The two sets of data for these atoms, and a project that starts from them."""
    rng = np.random.default_rng(seed)
    tth = np.arange(5, 90, .15)
    np.savetxt(folder / "a.xy", np.column_stack([tth, np.full(len(tth), 1e3)]))
    H = indices(main_lines)
    np.savetxt(folder / "c.hkl", np.column_stack([H, np.ones((len(H), 2))]), fmt="%g")
    doc = {"phases": [{"name": "a", "cell": MONO, "q": Q, "symmetry": ["x1,x2,x3,x4", "-x1,-x2,-x3,-x4"],
                       "mmax": 1, "atoms": list(atoms)}],
           "patterns": [{"name": "powder", "file": "a.xy", "format": "xy", "radiation": "neutron",
                         "wavelength": 2.4, "background": [100.0], "phases": {"a": {"scale": 2.0}},
                         "profile": {"U": .1, "V": -.1, "W": .1}},
                        {"name": "crystal", "crystal": "a", "radiation": "neutron", "wavelength": 1.2,
                         "data": {"file": "c.hkl", "format": "hklm", "merge": False, "absences": False},
                         "refine": {"scale": 3.0, **(refine or {})}}],
           "refine": {"free": [["*:scale", "powder/b*", "a:Fe1.m*"]]}}
    r = PowderProject(doc, folder).refinement()
    y = r.calculate()[0]
    n = len(tth)
    s = np.r_[np.sqrt(y[:n]), .03 * y[n:] + .002 * y[n:].max()]
    y = y + noise * s * rng.standard_normal(len(y))
    np.savetxt(folder / "a.xy", np.column_stack([tth, y[:n], s[:n]]), fmt="%.8g")
    np.savetxt(folder / "c.hkl", np.column_stack([H, y[n:], s[n:]]), fmt="%.8g")
    dump(doc, folder / "both.yaml")
    return doc


def parts(doc, folder):
    """The same model against each set alone: by the refinement of a crystal, and of a powder."""
    block = doc["patterns"][1]
    alone = Project({**{k: v for k, v in doc["phases"][0].items() if k in ("cell", "q", "symmetry", "atoms")},
                     **{k: block[k] for k in ("radiation", "wavelength", "data", "refine")}}, folder)
    return PowderProject({**doc, "patterns": doc["patterns"][:1], "refine": {"free": [["b0"]]}}, folder).refinement(), \
        alone.refinement(alone.reflections()[0])


@pytest.mark.parametrize("refine", [{}, {"extinction": .02, "weights": [.05, .3]},
                                    {"twin": {"laws": [[[1, 0, 0], [0, -1, 0], [0, 0, 1]]],
                                              "fractions": [.3]}}])
def test_it_is_the_powder_and_the_crystal(tmp_path, refine):
    doc = both(tmp_path, refine=refine)
    r = PowderProject(doc, tmp_path).refinement()
    powder, crystal = parts(doc, tmp_path)
    y, a, b = r.calculate()[0], powder.calculate()[0], crystal.calculate()[0]
    np.testing.assert_allclose(y, np.r_[a, b], rtol=1e-10)
    np.testing.assert_allclose(r._weights(y), np.r_[powder._weights(a), crystal._weights(b)], rtol=1e-10)
    assert r.statistics(y)["chi2"] == pytest.approx(
        powder.statistics(a)["chi2"] + crystal.statistics(b)["chi2"])
    assert r.pattern_statistics(y)["crystal"]["R1"] == pytest.approx(crystal.statistics(b)["R1"])


def test_the_slopes(tmp_path):
    doc = both(tmp_path, refine={"extinction": .02, "twin": {
        "laws": [[[1, 0, 0], [0, -1, 0], [0, 0, 1]]], "fractions": [.3]}})
    doc["refine"]["free"] = [["crystal/*", "powder/a:scale", "a:Fe1.*", "a:O1.*"]]
    r = PowderProject(doc, tmp_path).refinement()
    J, p, n = r.calculate(True)[1], r.get(), len(r.patterns[0].x)
    crystal = set(r.patterns[1].parameters(r.phases))
    assert crystal == {"a:scale", "a:extinction", "a:twin2"}
    r.hold = True
    for k, name in enumerate(r.names):
        if r.active[k] and not name.endswith(".occ"):
            h = 1e-5 * max(1, abs(p[k]))
            two = []
            for step in h, -h:
                q = p.copy()
                q[k] += step
                r.set(q)
                two.append(r.calculate()[0][n:])
            slope = (two[0] - two[1]) / 2 / h
            assert abs(J[n:, k] - slope).max() < 1e-4 * max(abs(slope).max(), 1e-3), name


def test_each_says_what_the_other_cannot(tmp_path):
    """The crystal shows satellites only, on a scale that nobody knows: with the powder the size
    of the moments is known, and the scale of the crystal follows from it."""
    doc = both(tmp_path, main_lines=False)
    doc["phases"][0]["atoms"][0] = {**SPIRAL, "moment_mod": [{"sin": [1.0, .1, 1.7], "cos": [.1, 1.8, .1]}]}
    doc["patterns"][1]["refine"] = {"scale": 5.0}
    r = PowderProject(doc, tmp_path).refinement()
    result = r.refine()
    assert result.converged and .85 < result.goof < 1.15
    m = r.phases[0].structure.atoms[0].moment_mod[0]
    names = [n for n in result.values if ".m" in n and result.esds[n] > 0]
    assert names
    truth = np.array(WAVE, float)
    st = r.phases[0].structure
    st.atoms[0].moment_mod = truth[None]
    want = Arrangement(st)
    sizes = {k: v for k, v, _ in want.shapes()}
    st.atoms[0].moment_mod = m[None]
    got = Arrangement(st)
    assert got.likeness(want) > .99
    assert {k: v for k, v, _ in got.shapes()}["Fe1"] == pytest.approx(sizes["Fe1"], rel=.02)
    assert abs(r.patterns[1].refinement.extra["scale"] - 3) < .1
    # without the powder the scale and the moments are the same thing
    crystal = parts(PowderProject(doc, tmp_path).updated(r), tmp_path)[1]
    crystal.fix = [n for n in crystal.names if ".m" not in n and n != "scale"]
    assert "scale" in str(crystal.refine().singular)


def test_the_commands(tmp_path, capsys):
    doc = both(tmp_path)
    assert main(["check", str(tmp_path / "both.yaml")]) == 0
    assert main(["refine", str(tmp_path / "both.yaml"), "--plot"]) == 0
    out = capsys.readouterr().out
    assert "crystal: a crystal of a, neutron, " in out and "m 1: " in out
    H = np.loadtxt(tmp_path / "both_refined_crystal.hkl.txt")
    assert len(H) == len(indices()) and (tmp_path / "both_refined_crystal.png").is_file()
    again = yaml.safe_load((tmp_path / "both_refined.yaml").read_text())
    assert again["patterns"][1]["refine"]["scale"] == pytest.approx(3, abs=.03)
    assert again["patterns"][1]["data"] == doc["patterns"][1]["data"]
    r = PowderProject(again, tmp_path).refinement()
    np.testing.assert_allclose(r.calculate()[0][-len(H):], H[:, 5], rtol=1e-3, atol=.05)
    (tmp_path / "there").mkdir()
    moved = with_paths(again, tmp_path, tmp_path / "there")
    PowderProject(moved, tmp_path / "there").refinement()
    assert main(["publish", str(tmp_path / "both_refined.yaml")]) == 0
    assert main(["plot", str(tmp_path / "both_refined.yaml"), "--pattern", "crystal"]) == 2
    assert "of powders there are powder" in capsys.readouterr().err
    text = (tmp_path / "both_refined_full.cif").read_text()
    assert "_refine_ls_R_factor_gt " in text and text.count("_refln_index_h") == 2
    assert main(["fit-check", str(tmp_path / "both_refined.yaml")]) == 0
    assert f"crystal: {len(H)} reflections" in capsys.readouterr().out
    assert main(["simulate", str(tmp_path / "both_refined.yaml")]) == 0


@pytest.mark.parametrize("change, said", [
    ({"crystal": "b"}, "crystal is the name of its phase (a)"),
    ({"data": None}, "'data' is a block"),
    ({"profile": {"W": 1}}, "profile"),
    ({"radiation": "electron"}, "electrons"),
    ({"weight": 0}, "weight"),
    ({"refine": {"free": ["*"]}}, "free")])
def test_mistakes(tmp_path, capsys, change, said):
    doc = both(tmp_path)
    doc["patterns"][1] = {**doc["patterns"][1], **change}
    dump(doc, tmp_path / "wrong.yaml")
    assert main(["check", str(tmp_path / "wrong.yaml")]) == 2
    shown = capsys.readouterr()
    assert said in shown.err + shown.out


def test_the_crystal_leaves_one_of_several_structures(tmp_path, capsys):
    """The powder alone allows several (see test_arrangements); with a few satellites of a
    crystal that has both domains only the right one is left."""
    tth = np.arange(5, 90, .15)
    np.savetxt(tmp_path / "a.xy", np.column_stack([tth, np.full(len(tth), 1e3)]))
    H = indices(False)
    np.savetxt(tmp_path / "c.hkl", np.column_stack([H, np.ones((len(H), 2))]), fmt="%g")
    crystal = {"name": "crystal", "crystal": "a", "radiation": "neutron", "wavelength": 1.2,
               "data": {"file": "c.hkl", "format": "hklm"}, "refine": {"scale": 1.0}}
    dump({"phases": [{"name": "a", "cell": MONO, "symmetry": "P 1 21/n 1", "atoms": [FE, O]}],
          "patterns": [{"name": "powder", "file": "a.xy", "format": "xy", "radiation": "neutron",
                        "wavelength": 2.4, "background": [100.0],
                        "profile": {"U": .1, "V": -.1, "W": .1}}, crystal],
          "refine": {"free": [["*:scale", "powder/b*"]]}}, tmp_path / "a.yaml")
    ask = ["magnetic", str(tmp_path / "a.yaml"), *K, "--irreps", "1"]
    assert main([*ask, "-o", str(tmp_path / "all")]) == 0
    p = Project.load(tmp_path / "all" / "magnetic_1a.yaml")
    truth = PowderProject(p.doc, p.folder)
    helix(truth.phases[0].structure)
    r = truth.refinement()
    y, rng, n = r.calculate()[0], np.random.default_rng(0), len(tth)
    np.savetxt(tmp_path / "a.xy", np.column_stack(
        [tth, rng.poisson(100 + (y[:n] - y[:n].min()) * 300 / np.ptp(y[:n]))]), fmt="%.6g")
    I = y[n:]
    s = .05 * I + .01 * I.max()
    np.savetxt(tmp_path / "c.hkl", np.column_stack([r.patterns[1].data.H, I + s * rng.standard_normal(len(I)), s]),
               fmt="%.6g")
    capsys.readouterr()
    assert main([*ask, "--solve", "8", "--waves", "circle", "line", "--within", "4",
                 "-o", str(tmp_path / "found")]) == 0
    out = capsys.readouterr().out
    assert len(table(out)) == 1
    q = Project.load(tmp_path / "found" / f"magnetic_{next(iter(table(out)))}.yaml")
    best = PowderProject(q.doc, q.folder)
    assert Arrangement(best.phases[0].structure).likeness(
        Arrangement(truth.phases[0].structure)) > ALIKE - .02


def test_the_window_keeps_it(tmp_path):
    doc = both(tmp_path)
    p = PowderProject(doc, tmp_path)
    form = model.form(p)
    form["structures"][0]["name"] = "b"
    new = model.read(form, doc, tmp_path)
    assert new["patterns"][1] == {**doc["patterns"][1], "crystal": "b"}
    seen = views.fit(p, p.refinement())["patterns"][1]
    assert len(seen["observed"]) == len(indices())


def test_a_crystal_alone_is_drawn(tmp_path):
    doc = both(tmp_path)
    block = doc["patterns"][1]
    dump({**{k: v for k, v in doc["phases"][0].items() if k != "name" and k != "mmax"},
          **{k: block[k] for k in ("radiation", "wavelength", "data")},
          "refine": {"fix": ["*[xyz]", "*.U*"]}}, tmp_path / "x.yaml")
    assert main(["refine", str(tmp_path / "x.yaml"), "--plot"]) == 0
    assert (tmp_path / "x_refined.png").is_file()
