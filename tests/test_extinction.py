"""Extinction by Becker and Coppens with the path of each reflection, reflections that are left out
during a refinement, and what comes with crystals measured by time of flight."""
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate, read_free, read_paths, read_wavelengths
from aperiodic.project import Project, dump
from aperiodic.refine import EXTINCTION, PATH, Refinement, Twin
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

SPREAD = {"becker-coppens-lorentzian": ("lorentzian", 1.), "becker-coppens": ("gaussian", 1.06)}


def average(shape, x, slope, backwards):
    """The intensity left over from a sphere of blocks spread by `shape`, from the exact exchange
    between the two beams, for 2theta = 0 or 180 degrees; it starts as 1 - slope x."""
    chord = (np.arange(400) + .5) / 200                    # of a sphere of radius 1
    share = chord**2 / (chord**2).sum()                    # of its volume
    u = (np.arange(4000) + .5) / 4000 * np.pi - np.pi / 2
    if shape == "lorentzian":
        height, weight = np.cos(u) ** 2, np.full(len(u), 1 / len(u))
    else:
        height = np.exp(-(4 * u / np.pi) ** 2 * 2)
        weight = height / height.sum()
    a = slope * x / (height @ weight * (chord @ share)) * height[:, None] * chord
    y = 1 / (1 + a) if backwards else -np.expm1(-2 * a) / (2 * a)
    return weight @ y @ share


@pytest.mark.parametrize("model", SPREAD)
@pytest.mark.parametrize("x", [.03, .1, .3, 1., 3.])
def test_the_formula_is_near_the_exact_average_over_a_sphere(model, x):
    for backwards in (False, True):
        y = EXTINCTION[model][1](np.array([x]), np.array([-1. if backwards else 1.]))[0][0]
        assert y == pytest.approx(average(*SPREAD[model][:1], x, SPREAD[model][1], backwards),
                                  abs=.03 if x > .2 else .004)


def crystal(radiation="neutron", wavelength=1.):
    group = SuperspaceGroup.from_symbol("R -3 c:H")
    return Structure(Cell(4.76, 4.76, 12.99, 90, 90, 120), group, [
        Atom("Al1", "Al", [0, 0, .352], .003), Atom("O1", "O", [.694, 0, .25], .004)],
        radiation, wavelength)


def measured(st, model, g, seed=3):
    """Intensities with a wavelength and a path of their own for each reflection."""
    rng = np.random.default_rng(seed)
    H = np.repeat(generate(st, .7, 0), 3, axis=0)
    data = Reflections.make(H, np.zeros(len(H)), np.ones(len(H)))
    data.wavelength, data.path = rng.uniform(.6, 1.3, len(H)), rng.uniform(.05, .3, len(H))
    I = Refinement(st, data, scale=2., extinction=g, extinction_model=model).calculate()[0]
    data.sigma = np.sqrt(.02 * I + (.01 * I) ** 2 + (.002 * I.mean()) ** 2)
    data.I = rng.normal(I, data.sigma)
    return data


GIVEN = {"becker-coppens": .003, "becker-coppens-lorentzian": .003, "becker-coppens-2": .004,
         "becker-coppens-2-lorentzian": .004, "becker-coppens-primary": 2e-4}


@pytest.mark.parametrize("model", GIVEN)
def test_each_model_is_refined_with_the_paths(model):
    st = crystal()
    data = measured(st, model, GIVEN[model])
    r = Refinement(st, data, scale=2., extinction=GIVEN[model], extinction_model=model,
                   fix=["Al1.occ", "O1.occ"])
    I, J = r.calculate(True)
    assert (I / Refinement(st, data, scale=2.).calculate()[0]).min() < .7
    k, p, out = r.names.index("extinction"), r.get(), []
    for s in (1, -1):
        t = p.copy()
        t[k] *= 1 + s * 1e-5
        r.set(t)
        out.append(r.calculate()[0])
    assert np.allclose((out[0] - out[1]) / (2e-5 * p[k]), J[:, k], rtol=1e-5,
                       atol=1e-7 * abs(J[:, k]).max())
    r.set(p * np.where(np.array(r.names) == "extinction", .5, 1))
    res = r.refine()
    assert res.converged and .8 < res.goof < 1.2
    assert abs(res.values["extinction"] - GIVEN[model]) < 4 * res.esds["extinction"]


def test_type_one_scales_with_the_path_and_shelxl_refuses_it():
    st, s = crystal(), np.array([.2, .4])
    front = EXTINCTION["becker-coppens"][0]
    assert np.allclose(front(st, s, 1., .03), 2 * front(st, s, 1., PATH))
    # the same Q path g for both types, but for wavelength / sin(2 theta)
    assert np.allclose(front(st, s, 1.3, .1) / EXTINCTION["becker-coppens-2"][0](st, s, 1.3, .1),
                       1.3 / np.sin(2 * np.arcsin(s)))
    data = measured(st, "becker-coppens", .003)
    with pytest.raises(ValueError, match="does not use the paths"):
        Refinement(st, data, extinction=.1).calculate()


def test_outliers_and_weakened_reflections_are_left_out():
    st = crystal()
    data = measured(st, "becker-coppens", .003)
    data.batch[1::2] = 2
    bad = [40, 101]
    data.I[bad] += 60 * data.sigma[bad]
    kind = dict(scale=2., extinction=.003, extinction_model="becker-coppens", batches={},
                fix=["Al1.occ", "O1.occ"])
    plain = Refinement(st, data, **kind).refine()
    r = Refinement(st, data, outliers=12, least_extinction=.6, **kind)
    res = r.refine()
    assert plain.goof > 2 and .8 < res.goof < 1.2
    assert [h for h, *_ in r.outlying] == data.H[bad].tolist()
    assert [round(o[4], -1) for o in r.outlying] == [60, 60]
    assert r.weakened > 0 and len(r.data) == len(data) - r.weakened - 2 == res.n_data
    whole = Refinement(r.structure, r.data, scale=r.extra["scale"],
                       batches={2: r.extra["batch2"]}).calculate()[0]
    assert (res.Ic / whole).min() >= .6
    for words, wrong in [("at least 3", dict(outliers=2)), ("between 0 and 1", dict(
            extinction=None, least_extinction=.5))]:
        with pytest.raises(ValueError, match=words):
            Refinement(st, data, **{**kind, **wrong})
    with pytest.raises(ValueError, match="more than half"):
        Refinement(st, data, **{**kind, "least_extinction": .999}).refine()


def table(path, data, more=""):
    """A file as the time-of-flight crystal instruments write it, whose last line is shorter."""
    lines = [f"{h} {k} {l} {I:.4f} {s:.4f} {b} {w:.5f} {t:.5f} {more}"
             for (h, k, l, *_), I, s, b, w, t in zip(data.H, data.I, data.sigma, data.batch, data.wavelength, data.path)]
    path.write_text("\n".join([*lines, "0 0 0 0.00 0.00 0 0.0 0.0"]) + "\n")


def test_a_file_with_wavelengths_and_paths(tmp_path, capsys):
    st = crystal()
    data = measured(st, "becker-coppens-lorentzian", .003)
    data.batch[1::2] = 2
    data.I[7] += 90 * data.sigma[7]
    table(tmp_path / "d.hkl", data, "17 0.5 -0.3")
    assert np.allclose(read_free(tmp_path / "d.hkl").I, data.I, atol=1e-4)
    assert np.allclose(read_wavelengths(tmp_path / "d.hkl", 3, True), data.wavelength, atol=1e-5)
    assert np.allclose(read_paths(tmp_path / "d.hkl", 3, True, True), data.path, atol=1e-5)
    doc = {"title": "corundum", "cell": [4.76, 4.76, 12.99, 90, 90, 120], "symmetry": "R -3 c:H",
           "radiation": "neutron", "wavelength": 1.,
           "atoms": [{"label": "Al1", "element": "Al", "x": [0, 0, .352], "U": .003},
                     {"label": "O1", "element": "O", "x": [.694, 0, .25], "U": .004}],
           "data": {"file": "d.hkl", "format": "hkl", "batches": "scale", "wavelengths": True,
                    "paths": True, "above": 3},
           "refine": {"extinction": .001, "extinction_model": "becker-coppens-lorentzian",
                      "fix": ["*.occ"], "outliers": 20, "least_extinction": .3}}
    path = tmp_path / "p.yaml"
    dump(doc, path)
    assert main(["refine", str(path), "--anisotropic", "*", "-o", str(tmp_path / "out")]) == 0
    said = capsys.readouterr().out
    assert "left out as weak" in said and "1 outliers left out" in said and "\nconverged" in said
    new = yaml.safe_load((tmp_path / "out.yaml").read_text())
    U = new["atoms"][0]["U"]
    assert np.allclose(U, [.003, .003, .003, .0015, 0, 0], atol=3e-4)
    assert new["refine"]["extinction"] == pytest.approx(.003, rel=.1)
    lines = [v for v in (tmp_path / "out.fcf.txt").read_text().splitlines()
             if v.split()[0].lstrip("-").isdigit()]
    used = Project.load(tmp_path / "out.yaml").reflections()[0]
    assert len(lines) == len(used) - 1 and (used.I >= 3 * used.sigma).all()
    for wrong, words in [({"merge": True}, "not averaged"), ({"paths": 2}, "true or false"),
                         ({"format": "shelx"}, "free columns")]:
        with pytest.raises(ValueError, match=words):
            Project({**doc, "data": {**doc["data"], **wrong}}, tmp_path).reflections()
    (tmp_path / "short.hkl").write_text("1 0 0 5 1\n")
    with pytest.raises(ValueError, match="line 1: no column with the path"):
        read_paths(tmp_path / "short.hkl", 3)
    with pytest.raises(ValueError, match="line 1: not numbers"):
        (tmp_path / "short.hkl").write_text("1 0 0 a 1\n")
        read_free(tmp_path / "short.hkl")


@pytest.mark.parametrize("share, verdict", [(0., "this hand"), (1., "the other hand"),
                                            (.4, "a twin of both hands")])
def test_the_hand_from_dispersion(tmp_path, capsys, share, verdict):
    st = Structure(Cell(5, 6, 7), SuperspaceGroup.from_symbol("P 21 21 21"), [
        Atom("Se1", "Se", [.11, .23, .37], .01), Atom("O1", "O", [.4, .1, .2], .01),
        Atom("C1", "C", [.3, .35, .6], .012)], "xray", .71073)
    H = generate(st, .7, 0, friedel=False)
    data = Reflections.make(H, np.zeros(len(H)), np.ones(len(H)))
    I = Refinement(st, data, scale=1., twin=Twin([(-np.eye(3, dtype=int)).tolist()], [share])
                   ).calculate()[0]
    sigma = .02 * I + .002 * I.mean()
    I = np.random.default_rng(1).normal(I, sigma)
    np.savetxt(tmp_path / "d.hkl", np.c_[H[:, :3], I, sigma], fmt="%d %d %d %.4f %.4f")
    doc = {"cell": [5, 6, 7, 90, 90, 90], "symmetry": "P 21 21 21", "wavelength": .71073,
           "atoms": [{"label": a.label, "element": a.element, "U": .01,
                      "x": [float(v) for v in a.x]} for a in st.atoms], "data": {"file": "d.hkl", "format": "hkl"}}
    dump(doc, tmp_path / "p.yaml")
    assert main(["hand", str(tmp_path / "p.yaml"), "-o", str(tmp_path / "other.yaml")]) == 0
    said = capsys.readouterr().out
    assert said.count("wR2") == 2 and verdict in said.split("Flack's parameter")[1]
    x = yaml.safe_load((tmp_path / "other.yaml").read_text())["atoms"][0]["x"]
    assert np.allclose(x, [-.11, -.23, -.37])
