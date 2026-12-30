"""Projects that Jana2020 itself has calculated. They are written for these tests, saved by the
program in its own form, and stand in jana2020/ with its structure factors |Fc|. The `hklf5` and
`blocks` ones hold intensities of Aperiodic that Jana2020 reproduces to 0.03 %."""
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_jana import SILICON, SI40, atom, numbers, reflections, write

from aperiodic.data import generate
from aperiodic.jana import convert
from aperiodic.project import Project

HERE = Path(__file__).parent / "jana2020"


def opened(name, folder, change=None, **more):
    """The project `name`, imported; `change` = (file, old, new) edits it before."""
    for path in HERE.glob(name + ".m*"):
        shutil.copy(path, folder)
    if change:
        path = folder / f"{name}.{change[0]}"
        text = path.read_text()
        assert change[1] in text
        path.write_text(text.replace(*change[1:]))
    doc, notes = convert(folder / name, folder / "out.yaml", **more)
    return Project.load(folder / "out.yaml"), doc, notes


def fits(project):
    r = project.refinement(project.reflections()[0])
    return r, r.statistics(r.calculate()[0])


@pytest.mark.parametrize("name", ["screw", "molecule_waves", "own_waves", "composite", "crenels"])
def test_structure_factors(name, tmp_path):
    H, Fc = np.split(np.loadtxt(HERE / f"{name}.fc"), [-1], axis=1)
    # the data tell the wavelength, and with it the dispersion terms
    rows = reflections(H.astype(int), Fc[:, 0]**2, Fc[:, 0] + 1)
    (tmp_path / f"{name}.m90").write_text("\n".join(rows) + "\n")
    project, _, _ = opened(name, tmp_path)
    F = np.sqrt(project.structure.intensity(H)[0])
    assert abs(F - Fc[:, 0]).sum() < 1e-3 * Fc.sum()
    assert abs(F - Fc[:, 0]).max() < 5e-3 * Fc.max()


def test_waves_of_single_atoms_leave_the_body_as_it_is(tmp_path):
    """Atoms with waves of their own: the shape is held and the waves are each atom's."""
    _, doc, notes = opened("own_waves", tmp_path)
    assert doc["rigid"][0]["waves"] == "free"
    assert any("refined one by one" in n for n in notes)
    assert "waves" not in opened("molecule_waves", tmp_path)[1]["rigid"][0]


def test_dynamical_twin(tmp_path):
    """A cubic cell whose second domain is turned about the diagonal, so that the law is not its
    own inverse; the scale of each frame is free."""
    project, doc, _ = opened("dynamical_twin", tmp_path)
    assert doc["refine"]["twin"] == {"laws": [[[0, 1, 0], [0, 0, 1], [1, 0, 0]]],
                                     "fractions": [.3]}
    r, _ = fits(project)
    calc = {(*map(int, h[:3]), b): i for h, b, i in zip(r.data.H, r.data.batch,
                                                        r.calculate()[0])}
    rows = np.loadtxt(HERE / "dynamical_twin.fc")
    assert len(rows) == len(calc) > 60
    for frame in np.unique(rows[:, 3]):
        mine = rows[rows[:, 3] == frame]
        F = np.sqrt([calc[tuple(row[:4].astype(int))] for row in mine])
        F *= (F @ mine[:, 4]) / (F @ F)
        assert abs(F - mine[:, 4]).sum() < .013 * mine[:, 4].sum()


@pytest.mark.parametrize("change, message", [
    (("m50", "0.0000     1.0000     0.0000", "0.0000     0.9000     0.1000"), "has fractions"),
    (("m90", "hklf5 0", "hklf5 1"), r"parts of each spot \(hklf5\)"),
])
def test_dynamical_twins_that_are_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        opened("dynamical_twin", tmp_path, change)


def test_scales_with_parts_of_spots(tmp_path):
    """HKLF 5 data with a scale for each of two runs."""
    project, doc, _ = opened("hklf5_scales", tmp_path)
    assert doc["data"]["batches"] == "scale" and doc["data"]["format"] == "hkl5"
    r, s = fits(project)
    assert len(r.batches) == 1 and s["R1"] < 1e-3            # besides the first


def test_two_blocks_with_seven_scales_each_and_a_twin(tmp_path):
    """`maxsc 8`: two lines of scales for each block; the last number is the twin fraction."""
    project, doc, _ = opened("twin_blocks_scales", tmp_path)
    r, s = fits(project)
    assert doc["refine"]["twin"]["fractions"] == [.3]
    assert len(r.batches) == 13 and s["R1"] < 1e-3
    alone, doc, _ = opened("twin_blocks_scales", tmp_path, block="Block2")
    r2, s = fits(alone)
    assert len(r2.batches) == 6 and s["R1"] < 1e-3 and len(r2.y) < len(r.y)
    with pytest.raises(ValueError, match="no data block 'Block3'"):
        opened("twin_blocks_scales", tmp_path, block="Block3")


def test_blocks_of_different_radiation(tmp_path):
    """An X-ray and a neutron block, refined by Jana2020: values, uncertainties and R factors."""
    project, doc, _ = opened("xray_neutron", tmp_path)
    assert [(d["name"], d["radiation"], d["wavelength"]) for d in doc["data"]] \
        == [("Block1", "xray", .71073), ("Block2", "neutron", 1.1)]
    r = project.refinement(project.reflections()[0])
    res = r.refine()
    assert res.converged and sum(v > 0 for v in res.esds.values()) == 11
    assert res.R1 == pytest.approx(.0114, abs=2e-4) and res.wR2 == pytest.approx(.0321, abs=2e-4)
    assert res.values["Block2/scale"] == pytest.approx(39.986, abs=.02)
    assert res.values["O1.y"] == pytest.approx(0.6, abs=2e-4)
    one, doc, _ = opened("xray_neutron", tmp_path, block="Block2")
    r, s = fits(one)
    assert doc["radiation"] == "neutron" and s["R1"] == pytest.approx(.0114, abs=2e-4)


def test_blocks_of_different_wavelength_keep_their_twins(tmp_path):
    name = "twin_blocks_scales"
    text = (HERE / f"{name}.m90").read_text()
    head, _, rest = text.partition("datblock Block2")
    for path in HERE.glob(name + ".m*"):
        shutil.copy(path, tmp_path)
    (tmp_path / f"{name}.m90").write_text(head + "datblock Block2" + rest.replace(
        "lambda 0.71073", "lambda 0.71", 1))
    doc, _ = convert(tmp_path / name, tmp_path / "out.yaml")
    assert [d["refine"]["twin"]["fractions"] for d in doc["data"]] == [[.3], [.3]]
    r, s = fits(Project.load(tmp_path / "out.yaml"))
    assert s["R1"] < 2e-3


# Powders ---------------------------------------------------------------------------------


def two_patterns(folder, cells=(5.43,)):
    x = np.arange(20, 60, .05)
    m90 = ["datblock Block1", "radtype 1 dattype 2 lambda 1.5406", "datblock Block2",
           "radtype 2 dattype 2 lambda 1.8", "end"]
    for k in 1, 2:
        m90 += [f"Data Block{k}", *(f"{v:11.4f}{10. * k:10.4f}{1:9.4f}" for v in x[:len(x) // k])]
    cells = [["# Cell parameters - a,b,c,alpha,beta,gamma",
              *numbers([a, a, a, 90, 90, 90], "100000")] for a in cells]
    settings, blocks = [], ["### phase Silicon", *(cells[0] if len(cells) == 1 else [])]
    general = []
    for k in 1, 2:
        settings += [f"datblock Block{k}", "bckgtype 1 bckgnum 1 asymm 0", "phase Silicon",
                     "proffun 1"]
        general += [f"## datblock Block{k}", "# Shift parameters - zero,sycos,sysin",
                    *numbers([-k, 0, 0], "100"), "# Background parameters", *numbers([9. * k], "1")]
        blocks += [f"## datblock Block{k}", *(cells[k - 1] if len(cells) > 1 else []), "# Gaussian parameters - GU,GV,GW,GP",
                   *numbers([0, 0, 100. * k, 0], "0010")]
    m41 = [*settings, "end", "*" * 79, *general, *blocks]
    k = next(i for i, line in enumerate(SI40) if line.startswith("Si"))
    head = SI40[:1], SI40[1:k]
    m40 = [*head[0], *head[1], *head[1], *SI40[k:]]
    return write(folder, SILICON, m40, m90, m41)


def test_powder_with_two_patterns(tmp_path):
    base = two_patterns(tmp_path)
    doc, _ = convert(base, tmp_path / "out.yaml")
    first, second = Project.load(tmp_path / "out.yaml").patterns()
    assert (first.radiation, second.radiation) == ("xray", "neutron")
    assert (first.zero, second.zero) == pytest.approx((.01, .02))
    assert second.profile["W"] == pytest.approx(2 * first.profile["W"])
    assert len(first.x) == pytest.approx(2 * len(second.x), abs=1)
    assert [p["name"] for p in doc["patterns"]] == ["Block1", "Block2"]
    assert "Block2/zero" in sum(doc["refine"]["free"], [])
    doc, _ = convert(base, tmp_path / "out.yaml", "Block2")
    only, = Project.load(tmp_path / "out.yaml").patterns()
    assert only.radiation == "neutron" and only.zero == pytest.approx(.02)


def test_powder_with_a_cell_for_each_pattern(tmp_path):
    base = two_patterns(tmp_path, (5.43, 5.44))
    doc, _ = convert(base, tmp_path / "out.yaml")
    project = Project.load(tmp_path / "out.yaml")
    r = project.refinement()
    assert doc["phases"][0]["cell"][0] == 5.43
    assert "cell" not in doc["patterns"][0]["phases"]["Silicon"]
    assert r.patterns[1].phases["Silicon"].cell == [5.44] * 3 + [90] * 3
    assert {"Silicon:a", "Block2/Silicon:a"} <= set(r.released)
    r.set(r.get() + .01 * np.array([name == "Block2/Silicon:a" for name in r.names]))
    written = project.updated(r)
    assert written["phases"][0]["cell"][0] == 5.43
    assert written["patterns"][1]["phases"]["Silicon"]["cell"][0] == pytest.approx(5.45)
    doc, _ = convert(base, tmp_path / "out.yaml", "Block2")
    assert doc["phases"][0]["cell"][0] == 5.44


M50 = ["cell 5.1 6.3 7.7 90 90 90", "ndim 5 ncomp 1", "qi .31 0 0", "qi 0 .4142 0", "lattice P",
       "symmetry x1 x2 x3 x4 x5", "symmetry -x1 -x2 -x3 -x4 -x5", "atom Fe atradius 1.24"]


@pytest.mark.parametrize("words, wanted", [
    (["maxsat 2 2", "satfrmod 1 nomixedsat 1"], {(1, 0), (0, 1)}),              # those of the waves
    (["maxsat 2 1", "satfrmod 0 nomixedsat 1"], {(1, 0), (2, 0), (0, 1)}),
    (["maxsat 1 1", "satfrmod 0 nomixedsat 0"], {(1, 0), (0, 1), (1, 1), (1, -1)}),
])
def test_satellites_of_a_powder_with_two_vectors(tmp_path, words, wanted):
    x = np.arange(20, 40, .05)
    m90 = ["datblock Block1", "radtype 1 dattype 2 lambda 1.5406", "end", "Data Block1",
           *(f"{v:11.4f}{10.:10.4f}{1:9.4f}" for v in x)]
    m41 = ["bckgtype 1 bckgnum 1 asymm 0", "proffun 1", *words, "end", "*" * 79,
           "# Shift parameters - zero,sycos,sysin", *numbers([0, 0, 0], "000"),
           "# Background parameters", *numbers([9.], "1"),
           "# Cell parameters - a,b,c,alpha,beta,gamma",
           *numbers([5.1, 6.3, 7.7, 90, 90, 90], "111000"),
           "# Modulation vector(s)", *numbers([.31, 0, 0], "100"), *numbers([0, .4142, 0], "010"),
           "# Gaussian parameters - GU,GV,GW,GP", *numbers([0, 0, 100, 0], "0010")]
    m40 = ["    1    0    0    0", *numbers([.5, 0, 0, 0, 0, 0], "100000"), *numbers([0] * 6),
           *atom("Fe1", 1, 1, 1, (.12, .23, .37), .01, "0111100000", "0  0  2  0"),
           *numbers([.01, .02, 0, .01, 0, .03], "111111"),
           *numbers([.02, 0, .01, 0, .01, 0], "111111"), *numbers([0], "0")]
    doc, _ = convert(write(tmp_path, M50, m40, m90, m41), tmp_path / "out.yaml")
    got = {tuple(m) for m in doc["phases"][0]["satellites"]}
    assert got | {(-a, -b) for a, b in got} == wanted | {(-a, -b) for a, b in wanted}
    r = Project.load(tmp_path / "out.yaml").refinement()
    H, = (v.H for v in r.peaks.values())
    assert {tuple(m) for m in H[:, 3:].astype(int)} <= got | {(-a, -b) for a, b in got} | {(0, 0)}
    assert (H[:, 3:] != 0).any()


def test_chosen_satellites(tmp_path):
    """Only the orders asked for, with those that symmetry makes of them."""
    project, _, _ = opened("own_waves", tmp_path)
    st = project.structure
    H = generate(st, .2, satellites=[[2]])
    assert set(H[:, 3]) == {-2, 0, 2}
    every = {tuple(h) for h in generate(st, .2, 2).astype(int)}
    assert {tuple(h) for h in H.astype(int)} == {h for h in every if h[3] != 1 and h[3] != -1}


@pytest.mark.parametrize("name, limit", [("tof_thermal", .002), ("tof_edges", .003)])
def test_time_of_flight_profiles(name, limit, tmp_path):
    """The counts are the profile that Jana2020 calculates: with thermal and epithermal neutrons,
    and with the terms sigq and betaq of its ordinary ones."""
    project, doc, notes = opened(name, tmp_path)
    profile = doc["patterns"][0]["profile"]
    assert ("wcross" in profile) == (name == "tof_thermal") and profile["sigq"] == 900
    assert not notes
    r = project.refinement()
    p = r.get()
    p[r.names.index("phase1:scale")] = 1
    r.set(p)
    y, want = r.calculate()[0], r.y
    A = np.c_[y - 100, np.ones(len(y))]
    fit = A @ np.linalg.lstsq(A, want, rcond=None)[0]
    assert abs(fit - want).sum() < limit * abs(want - 100).sum()


def test_older_time_of_flight_files(tmp_path):
    """Three terms are zero, difC and difA; files without `tofkey` count in other units."""
    text = (HERE / "tof_edges.m41").read_text()
    text = text.replace("zero, difc, difb, difa", "zero, difc, difa").replace("sig2,sigq", "sig2")
    lines = text.split("\n")
    for k, line in enumerate(lines):
        for head, n in ("# TOF", 3), ("# Asym", 4), ("# Gauss", 3):
            if line.startswith(head):
                lines[k + 1] = lines[k + 1][:9 * n].ljust(60) + "0" * n
    k = next(k for k, line in enumerate(lines) if line.startswith("# Gauss"))
    lines[k:k] = ["# Lorentzian parameters - gam0,gam1,gam2", f"{5:9.6f}" * 3 + " " * 33 + "000"]
    for old in (False, True):
        text = "\n".join(lines).replace("tofkey 1 " * old, "").replace("proffun 1", "proffun 3")
        for path in HERE.glob("tof_edges.m*"):
            shutil.copy(path, tmp_path)
        (tmp_path / "tof_edges.m41").write_text(text)
        doc, _ = convert(tmp_path / "tof_edges", tmp_path / "out.yaml")
        own = doc["patterns"][0]["profile"]
        assert own["difA"] == 900 and "difB" not in own
        assert own["beta1"] == pytest.approx(.000047 if old else .047, rel=.02)
        assert (own["sig0"], own["gam0"]) == ((40000, 50) if old else (400, 5))
        assert not own.get("sigq") and not own.get("betaq")
