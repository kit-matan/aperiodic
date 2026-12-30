"""Fits of single lines, on patterns made here from known lines."""
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.lines import Line, LineFit, conventional, search
from aperiodic.pattern import Pattern, TofPattern
from aperiodic.project import Project

SHAPE = dict(U=.02, V=-.01, W=.01, X=.01, Y=.04, SHL=.02)
FLIGHT = dict(difC=5000., difA=-3., difB=1., alpha0=.2, alpha1=.1, beta0=.03, beta1=.01, sig0=5.,
              sig1=60., sig2=2., gam0=.5, gam1=3.)


def empty(x, tof=False, level=50.0, **kw):
    y = np.full(len(x), level)
    if tof:
        return TofPattern(x, y, np.sqrt(y), 90.0, **{"profile": dict(FLIGHT), **kw})
    return Pattern(x, y, np.sqrt(y), **{"wavelength": (1.5406, 1.5444), "ratio": .5,
                                        "profile": dict(SHAPE), **kw})


def measured(pattern, lines, seed=1):
    """The pattern with these lines and the scatter of counts."""
    y = LineFit(pattern, lines).calculate()[0]
    pattern.y = np.random.default_rng(seed).poisson(y).astype(float)
    pattern.sigma = np.sqrt(np.maximum(pattern.y, 1))
    return pattern


@pytest.mark.parametrize("tof", [False, True])
def test_derivatives(tof):
    if tof:
        pat = empty(np.arange(4000., 9000., 4), True, background=[50., 5.])
        lines = [Line(5000, 9e3), Line(6500, 5e3, {"alpha": .3, "beta": .02, "G": 40., "L": 20.}),
                 Line(6600, 4e3, {"G": 50.})]
    else:
        pat = empty(np.arange(20, 60, .02), background=[50., 5.])
        lines = [Line(30, 90), Line(40, 50, {"G": .1, "L": .05}), Line(40.2, 60, {"L": .1})]
    fit = LineFit(pat, lines, ["*"])
    assert len(fit.constraints()[1]) == len(fit.names)
    J, p, names = fit.calculate(True)[1], fit.get(), fit.names
    fit.hold = True                                      # no jumps where the tails end
    assert ("ratio" in names) != tof and len(names) == J.shape[1]
    for k, name in enumerate(names):
        if tof and name.startswith("dif"):
            continue                                     # the lines have places of their own
        h = np.zeros(len(p))
        h[k] = 1e-5 * max(abs(p[k]), .1)
        fit.set(p + h)
        up = fit.calculate()[0]
        fit.set(p - h)
        want = (up - fit.calculate()[0]) / (2 * h[k])
        fit.set(p)
        assert abs(J[:, k] - want).max() <= 1e-4 * abs(want).max() + 1e-9, name


def test_a_doublet_has_the_ratio_of_its_wavelengths():
    """The second wavelength's line stands where Bragg's law puts it, with its share."""
    narrow = dict(U=0, V=0, W=1e-3, X=0, Y=0, SHL=1e-3)
    pat = empty(np.arange(80, 100, .005), profile=narrow, background=np.zeros(1))
    y = LineFit(pat, [Line(90, 100)]).calculate()[0]
    second = 2 * np.degrees(np.arcsin(np.sin(np.radians(45)) * 1.5444 / 1.5406))
    near = [abs(pat.x - v) < .15 for v in (90, second)]
    assert y[near[1]].sum() / y[near[0]].sum() == pytest.approx(.5, rel=.02)
    assert (pat.x * y)[near[1]].sum() / y[near[1]].sum() == pytest.approx(second, abs=1e-3)


@pytest.mark.parametrize("tof", [False, True])
def test_search_finds_the_lines(tof):
    if tof:
        true = [Line(v, 4e4) for v in (4500, 5200, 6300, 6700, 8000)]
        pat = measured(empty(np.arange(4000., 9000., 5), True, background=[50.]), true)
        pat.profile["sig1"] = 90.
    else:
        true = [Line(v, a) for v, a in ((25, 300), (31, 100), (31.35, 80), (44, 30), (58, 200))]
        pat = measured(empty(np.arange(20, 65, .02), background=[50.]), true)
        pat.profile["W"] = .02
    pat.background = np.zeros(2)
    pat.auto_background = True
    fit = LineFit(pat)
    res = search(fit)
    assert len(fit.lines) == len(true)
    for k, (got, want) in enumerate(zip(fit.lines, true), 1):
        assert abs(got.x - want.x) < 5 * res.esds[f"line{k}.x"]
        assert abs(got.area - want.area) < 5 * res.esds[f"line{k}.area"]
    assert res.goof == pytest.approx(1, abs=.08)


def test_lines_with_widths_of_their_own():
    """A broad line among sharp ones is told by its width, and the others keep the profile's."""
    pat = measured(empty(np.arange(20, 60, .02), background=[50.]),
                   [Line(30, 300), Line(40, 500, {"G": .3, "L": .2}), Line(50, 300)])
    fit = LineFit(pat)
    fit.place([30.02, 39.95, 50.01])
    fit.own(["G", "L"])
    assert all(set(v.own) == {"G", "L"} for v in fit.lines)
    fit.free = [*fit.FREE, "*.G", "*.L"]
    res = fit.refine(50)
    assert res.converged
    assert abs(fit.lines[1].own["G"] - .3) < 5 * res.esds["line2.G"]
    assert abs(fit.lines[1].own["L"] - .2) < 5 * res.esds["line2.L"]
    assert fit.lines[0].own["G"] < .2


def test_approach_from_a_rough_profile():
    """U to SHL together, from a profile that is far off."""
    pat = measured(empty(np.arange(5, 130, .02), background=[50.], ratio=(), wavelength=(1.54,)),
                   [Line(v, 400) for v in np.arange(8, 128, 10)])
    pat.profile = dict(U=0, V=0, W=.03, X=0, Y=0, SHL=.002)
    fit = LineFit(pat, [Line(v, 300) for v in np.arange(8, 128, 10)],
                  [*LineFit.FREE, "U", "V", "W", "Y", "SHL"])
    fit.approach()
    res = fit.refine(50)
    assert res.goof < 1.1
    assert abs(pat.profile["SHL"] - SHAPE["SHL"]) < 6 * res.esds["SHL"] + .002


def test_an_empirical_profile_for_fundamental_parameters():
    """Lines without instrument: the emission spectrum's own widths grow as tan(theta), which is
    Y in the Lorentzian term, and the wavelengths come out as its two strongest."""
    x = np.arange(20, 120, .02)
    pat = Pattern(x, np.ones(len(x)), np.ones(len(x)), emission="CuKa", radius=217.5,
                  background=np.zeros(1))
    fit, res = conventional(pat, 30, 120, 7, 2, free=("W", "Y"))
    assert np.allclose(fit.pat.wavelength, (1.5406, 1.5444), atol=2e-4)
    assert fit.pat.ratio[0] == pytest.approx(.5, abs=.06)
    at = np.array([v.x for v in fit.lines])
    assert np.allclose(at, np.linspace(30, 120, 7), atol=.01)
    assert res.Rwp < .15
    with pytest.raises(ValueError, match="empirical profile already"):
        conventional(empty(x))
    with pytest.raises(ValueError, match="overlap"):
        conventional(pat, 30, 40, 13)


def test_what_a_line_needs():
    with pytest.raises(ValueError, match="each has x, area"):
        Line.of({"x": 3, "alpha": 1}, False)
    assert Line.of({"x": 3, "alpha": 1}, True).own == {"alpha": 1}


def test_the_commands(tmp_path, capsys, monkeypatch):
    """From a pattern to its lines, the cell, a calibration and the profile, by files."""
    monkeypatch.chdir(tmp_path)
    a, lam = 5.43, 1.54
    hkl = [(1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0), (3, 3, 1), (4, 2, 2), (5, 1, 1), (4, 4, 0)]
    at = [2 * np.degrees(np.arcsin(lam / 2 / a * np.linalg.norm(v))) + .05 for v in hkl]
    pat = measured(empty(np.arange(20, 115, .02), background=[50.], wavelength=(lam,), ratio=()),
                   [Line(v, 300) for v in at])
    np.savetxt("a.xy", np.c_[pat.x, pat.y, pat.sigma])
    block = {"file": "a.xy", "format": "xy", "wavelength": lam, "radiation": "xray",
             "profile": dict(SHAPE), "background": 3}
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"title": "a", "patterns": [block]}))
    assert main(["lines", "a.yaml", "-o", "b"]) == 0
    p = Project.load(tmp_path / "b.yaml")
    assert not p.phases and len(p.doc["patterns"][0]["lines"]) == len(at)
    assert main(["cell", "b.yaml", "--zero", "--lattice", "cF", "cI", "cP", "-o", "c.yaml"]) == 0
    phase = yaml.safe_load((tmp_path / "c.yaml").read_text())["phases"][0]
    assert phase["cell"][:3] == pytest.approx([a] * 3, abs=1e-3)
    assert main(["calibrate", "b.yaml", "--cell", str(a), "--group", "F d -3 m", "--free", "zero",
                 "-o", "d"]) == 0
    zero = yaml.safe_load((tmp_path / "d.yaml").read_text())["patterns"][0]["zero"]
    assert zero == pytest.approx(.05, abs=2e-3)
    assert "8 of 8 lines used" in capsys.readouterr().out
    assert main(["background", "a.yaml", "-o", "e"]) == 0
    block["emission"], block["radius"] = "CuKa", 200
    del block["wavelength"]
    (tmp_path / "f.yaml").write_text(yaml.safe_dump({"title": "a", "patterns": [block]}))
    assert main(["profile", "f.yaml", "--range", "30", "110", "--count", "5", "-o", "g"]) == 0
    assert all((tmp_path / f"{n}.png").exists() for n in ("b", "d", "e"))
