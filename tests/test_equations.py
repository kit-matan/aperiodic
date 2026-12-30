"""Equations between parameters."""
import copy

import numpy as np
import pytest

from aperiodic.equations import Equation
from aperiodic.model import _settings
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.project import Project, relabelled
from test_joint import BASE, moved, refined, simulate
from test_powder import modulated, pattern, silicon

RING = ["O.x = 0.25 + r*cos(phi)", "O.y = 0.25 + r*sin(phi)"]


def test_slopes():
    text = ("{bank/a-1.x} = -2*Fe1.x^2/(3 + O1'.y) + sin(Fe1.x*50)*exp(-t) - atan(sqrt(t))/90"
            "+ 1.5e-1*abs(O1'.y - 1) + t**O1'.y + tan(12)*pi + p:Si.x/2")
    eq = Equation(text)
    assert eq.target == "bank/a-1.x" and eq.sources == ["Fe1.x", "O1'.y", "t", "p:Si.x"]
    x, y, t, s = at = np.array([.3, .4, 1.7, .2])
    value, slopes = eq.evaluate(at)
    assert value == pytest.approx(
        -2 * x**2 / (3 + y) + np.sin(np.radians(50 * x)) * np.exp(-t)
        - np.degrees(np.arctan(np.sqrt(t))) / 90 + .15 * abs(y - 1) + t**y
        + np.tan(np.radians(12)) * np.pi + s / 2)
    want = [(eq.evaluate(at + h)[0] - eq.evaluate(at - h)[0]) / 2e-6 for h in 1e-6 * np.eye(4)]
    assert np.allclose(slopes, want, rtol=1e-7)


@pytest.mark.parametrize("text", [
    "O.x", "O.x = 1 = 2", "2*O.x = 3", "O.x = O.x + 1", "O.x = __import__('os')", "O.x = f(O.y)",
    "O.x = O.y.real[0]", "O.x = (1", "O.x = O.y if 1 else 2", "O.x = sin(O.y, 2)"])
def test_what_is_no_equation(text):
    with pytest.raises(ValueError):
        Equation(text)


@pytest.fixture()
def crystal(tmp_path):
    data = simulate(tmp_path, BASE, "d", "xray", 0.71073, 0.3, seed=1)
    beam = {k: data.pop(k) for k in ("radiation", "wavelength")}
    data.pop("name")
    return {**moved(BASE), **beam, "data": data, "refine": {"fix": ["*.occ"]}}


def test_a_link_and_other_coordinates(tmp_path, crystal):
    """An equation that is a link gives what the link gives. Polar coordinates move the atom to the
    same place, with the standard errors that follow from those of x and y."""
    def fit(**more):
        doc = copy.deepcopy(crystal)
        doc["refine"].update(more)
        return refined(doc, tmp_path)
    link = fit(links=[{"target": "O.Uiso", "source": "Pb.Uiso",
                       "factor": 1.2}])[2]
    same = fit(equations=["O.Uiso = 1.2*Pb.Uiso"])[2]
    assert same.n_parameters == link.n_parameters
    assert same.esds["O.Uiso"] == pytest.approx(1.2 * same.esds["Pb.Uiso"])
    for name, v in link.values.items():
        assert same.values[name] == pytest.approx(v, abs=0.02 * link.esds[name] + 1e-12)
        assert same.esds[name] == pytest.approx(link.esds[name], rel=1e-3)

    _, r, free = fit()
    names = r.names
    p, r2, polar = fit(equations=RING, parameters={"r": 0.2, "phi": -70})
    assert polar.converged and polar.n_parameters == free.n_parameters
    for name, v in free.values.items():
        assert polar.values[name] == pytest.approx(v, abs=0.02 * free.esds[name] + 1e-12)
        assert polar.esds[name] == pytest.approx(free.esds[name], rel=1e-3)
    x, y = free.values["O.x"] - .25, free.values["O.y"] - .25
    size = np.hypot(x, y)
    assert polar.values["r"] == pytest.approx(size, rel=1e-4)
    assert polar.values["phi"] == pytest.approx(np.degrees(np.arctan2(y, x)), abs=1e-2)
    k = [names.index("O.x"), names.index("O.y")]
    cov = r.covariance[np.ix_(k, k)]
    for name, slope in ("r", np.array([x, y]) / size), ("phi", np.array([-y, x]) / size**2 * 57.29578):
        assert polar.esds[name] == pytest.approx(np.sqrt(slope @ cov @ slope), rel=1e-3)

    new = p.updated(r2)
    assert new["refine"]["parameters"]["r"] == pytest.approx(polar.values["r"])
    again = Project(new, tmp_path)
    assert again.refinement(again.reflections()[0]).evaluate().wR2 == pytest.approx(polar.wR2)


def test_the_surface_and_the_fixed(tmp_path, crystal):
    """Along every free direction the intensities change as the derivatives say; one equation may
    need what the next one gives."""
    crystal["refine"] = {"fix": ["Pb.occ", "Ti.occ", "phi"], "parameters": {"r": .2, "phi": -70},
                         "equations": ["Ti.Uiso = O.x*Pb.Uiso", *RING, "O.occ = 1.3 - Pb.occ^2/3"]}
    p = Project(crystal, tmp_path)
    r = p.refinement(p.reflections()[0])
    C, free = r.constraints()
    assert "r" in free and not {"phi", "O.x", "O.y", "Ti.Uiso", "O.occ"} & set(free)
    J, at = r.calculate(True)[1] @ C, r.get()
    for k, name in enumerate(free):
        h = 1e-6
        r.set(at + h * C[:, k])
        up = r.calculate()[0]
        r.set(at - h * C[:, k])
        want = (up - r.calculate()[0]) / (2 * h)
        assert abs(J[:, k] - want).max() <= 1e-5 * abs(want).max(), name
    res = r.refine()
    v = res.values
    assert res.converged and v["phi"] == -70 and v["O.occ"] == pytest.approx(1.3 - 1 / 3)
    assert v["Ti.Uiso"] == pytest.approx(v["O.x"] * v["Pb.Uiso"])
    assert v["O.y"] == pytest.approx(.25 - np.sin(np.radians(70)) * v["r"])


def test_with_several_sets(tmp_path):
    sets = [simulate(tmp_path, BASE, "x", "xray", 0.71073, 0.3, seed=1),
            simulate(tmp_path, BASE, "n", "neutron", 1.1, 2.0, seed=2)]
    doc = {**moved(BASE), "data": sets, "refine": {
        "fix": ["*.occ"], "parameters": {"r": 0.2, "phi": -70},
        "equations": [*RING, "{n/scale} = {x/scale}*20/3"]}}
    p, r, res = refined(doc, tmp_path)
    assert res.converged and res.goof < 1.15
    assert res.values["n/scale"] == pytest.approx(res.values["x/scale"] * 20 / 3)
    assert p.updated(r)["refine"]["parameters"]["r"] == pytest.approx(res.values["r"])


def test_powder():
    """A phase whose cell and atoms follow one parameter."""
    def make(free, equations):
        return PowderRefinement([Phase("mod", modulated("neutron"), mmax=1),
                                 Phase("Si", silicon("neutron"))],
                                [pattern(np.arange(12, 60, .1))], free, (), equations,
                                {"T": 100.0})
    r = make(["T", "b*"], ["Si:a = 5.43 + 1e-4*T", "mod:Fe1.x = 0.12*exp(-T/1e4)",
                           "{Si:scale} = 0.3 + T/1000"])
    C, free = r.constraints()
    assert set(free) == {"T", "b0", "b1", "b2"}
    assert r.phases[1].structure.cell.volume == pytest.approx(5.44**3)
    J, at, k = r.calculate(True)[1] @ C, r.get(), free.index("T")
    r.set(at + 1e-3 * C[:, k])
    up = r.calculate()[0]
    r.set(at - 1e-3 * C[:, k])
    want = (up - r.calculate()[0]) / 2e-3
    assert abs(J[:, k] - want).max() < 1e-5 * abs(want).max()
    assert set(make(["Si:a"], ["Si:a = 5.43 + 1e-4*T"]).constraints()[1]) == {"T"}


@pytest.mark.parametrize("refine, message", [
    ({"equations": ["O.q = 1"]}, "unknown parameter 'O.q'"),
    ({"equations": ["O.x = r"], "parameters": {"r": 1, "s": 2}}, "'s' is in no equation"),
    ({"equations": ["O.x = Pb.x"], "parameters": {"Pb.x": 1}}, "cannot be the name"),
    ({"equations": ["O.x = Pb.x + O.y", "O.y = O.x"]}, "circle"),
    ({"equations": ["O.x = Pb.x", "O.x = Pb.y"]}, "two equations"),
    ({"equations": ["O.x = 1/(Pb.x - Pb.x)"]}, "has no value")])
def test_mistakes(tmp_path, crystal, refine, message):
    crystal["refine"] = refine
    p = Project(crystal, tmp_path)
    with pytest.raises(ValueError, match=message):
        p.refinement(p.reflections()[0])


def test_new_labels():
    assert relabelled(["O1.x = 1 - 2*O2.x + O22.x*t"], {"O1": "O9", "O2": "O'-b"}) == [
        "O9.x = 1 - 2*{O'-b.x} + O22.x*t"]
    out = _settings({"equations": ["O1.x = t", "O2.x = s*O3.x"], "parameters": {"t": 1, "s": 2}},
                    {"O1": "O9"}, {"O3"})
    assert out == {"equations": ["O9.x = t"], "parameters": {"t": 1}}


def test_one_of_two_expressions():
    """The slopes are those of the side that holds; both sides must be readable."""
    eq = Equation("a = b0 + s*(T - T0) if T < T0 and not T0 < 0 else b0*exp(-s)")
    assert eq.sources == ["b0", "s", "T", "T0"]
    below, slopes = eq.evaluate([2., .5, 80., 100.])
    assert below == pytest.approx(-8) and np.allclose(slopes, [1, -20, .5, -.5])
    above, slopes = eq.evaluate([2., .5, 120., 100.])
    assert above == pytest.approx(2 * np.exp(-.5))
    assert np.allclose(slopes, [np.exp(-.5), -2 * np.exp(-.5), 0, 0])
    for text in ("a = b if c else d", "a = b if c < 1 else open(d)", "a = b if c == 1 else d",
                 "a = b if c < 1"):
        with pytest.raises(ValueError):
            Equation(text)
