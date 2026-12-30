"""Time-of-flight powder patterns, against direct integration, finite differences, published
formulas and simulated data."""
import numpy as np
import pytest
import yaml
from scipy.integrate import quad

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.pattern import InPattern, TofPattern, cylinder_transmission, extinction
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.profile import pseudo_voigt_parameters, tof_matrices
from test_powder import modulated, pseudo_voigt, silicon

PROFILE = dict(difC=9000., difA=-3., difB=2., alpha0=.02, alpha1=.3, beta0=.03, beta1=.02,
               sig0=60., sig1=90., sig2=8., gam0=1., gam1=4., gam2=2.)


@pytest.mark.parametrize("a, b, G, L", [(.05, .03, 60, 30), (.5, 4.5, 19, 6.7), (.04, .03, 20, 0),
                                        (1, .02, 5, 12)])
def test_profile_is_the_convolution(a, b, G, L):
    x = np.concatenate([np.linspace(-20, 20, 21) * (G + L), np.linspace(-3, 5, 17) / b])
    x = np.unique(x)

    def integral(X, f, rate, side):
        width = 40 / rate
        points = sorted({p for p in (0, side * X, side * X - G, side * X + G) if 0 < p < width})
        return quad(lambda s: np.exp(-rate * s) * f(X - side * s), 0, width,
                    points=points or None, limit=800, epsabs=1e-13)[0]
    want = [a * b / (a + b) * (integral(X, lambda u: pseudo_voigt(u, G, L), a, -1)
                               + integral(X, lambda u: pseudo_voigt(u, G, L), b, 1)) for X in x]
    got = tof_matrices(x + 5e4, 5e4, a, b, G, L, (np.array([0]), np.array([len(x)])))
    assert abs(got.toarray()[:, 0] - want).max() < 1e-7 * max(want)


def test_profile_area_and_far_tails():
    x = np.arange(0, 4e4, 2.)
    P = tof_matrices(x, [1e4, 3e4], [.02, 2.], [.5, .015], [20, 40], [0, 0]).toarray()
    assert np.allclose(P.sum(0) * 2, 1, atol=1e-6)
    P = tof_matrices(x, [1e4], [30.], [.5], [20], [5], (np.array([0]), np.array([len(x)])))
    assert np.isfinite(P.toarray()).all()
    # far out only the Lorentzian is left
    w, eta = pseudo_voigt_parameters(20., 5.)[:2]
    assert P.toarray()[-1, 0] == pytest.approx(eta * w / (2 * np.pi) / 3e4**2, rel=1e-3)


def test_extinction_is_sabines():
    x = np.array([1e-3, .02, .1])
    laue = 1 - x / 2 + x**2 / 4 - 5 * x**3 / 48 + 7 * x**4 / 192
    assert np.allclose(extinction(x, 1e-6)[0], laue, atol=1e-6)
    x = np.array([20., 100.])
    laue = np.sqrt(2 / np.pi / x) * (1 - 1 / (8 * x) - 3 / (128 * x**2) - 15 / (1024 * x**3))
    assert np.allclose(extinction(x, 1e-6)[0], laue, rtol=1e-6)
    assert np.allclose(extinction(x, 180)[0], 1 / np.sqrt(1 + x))
    assert np.allclose(extinction(x, 90)[0], (laue + 1 / np.sqrt(1 + x)) / 2, rtol=1e-6)


def bank(x, two_theta=90., scale=2., **kw):
    y = np.full(len(x), 1000.)
    settings = dict(profile=PROFILE, zero=5., muR=.3, background=[100, 5, 3], window=1e5,
                    phases={"mod": InPattern(scale=scale, axis=(0, 1, 1), r=.8, X=2., Y=1., S=5.,
                                             extinction=2e-3), "Si": InPattern(scale=.3)})
    return TofPattern(x, y, np.sqrt(y), two_theta, **{**settings, **kw})


def test_absorption_is_the_cylinder():
    b = bank(np.arange(8000, 30000, 20.))
    d = np.array([.9, 1.7, 3.])
    want = [cylinder_transmission(.3 * 2 * v * np.sin(np.pi / 4), np.pi / 4) for v in d]
    assert np.allclose(b.factor(d) / d**4 / np.sin(np.pi / 4), want, rtol=1e-4)


@pytest.mark.parametrize("lebail, held", [(False, False), (True, False), (False, True)])
def test_derivatives(lebail, held):
    own = {"mod": InPattern(scale=2., axis=(0, 1, 1), r=.8, X=2., Y=1., S=5., extinction=2e-3),
           "Si": InPattern(scale=None if lebail else .3)}
    r = PowderRefinement([Phase("mod", modulated(), mmax=1),
                          Phase("Si", silicon(atoms=not lebail))],
                         [bank(np.arange(13000, 40000, 40.), phases=own)], ["*"])
    if held:                                # widths that would be negative at small d
        pat = r.patterns[0]
        pat.abs_width, pat.profile["sig0"], pat.profile["gam0"] = True, -400., -25.
        pat.phases["Si"].profile = {"sig0": 300., "sig1": 90., "gam1": 9.}
        d = np.array([1.5, 4.])
        c, own = pat.profile, pat.phases["mod"]
        variance = c["sig0"] + c["sig1"] * d**2 + (c["sig2"] + own.S) * d**4
        lorentz = c["gam0"] + (c["gam1"] + own.Y) * d + (c["gam2"] + own.X) * d**2
        assert variance[0] < 0 < variance[1] and lorentz[0] < 0 < lorentz[1]
        assert np.allclose(pat.shape(d, own)[2:], [abs(variance), abs(lorentz)])
    if lebail:
        r.peaks[0, "Si"].intensity = np.linspace(100, 500, len(r.peaks[0, "Si"].H))
    # extinction has to matter here, or its derivatives are not tested
    peaks = r.peaks[0, "mod"]
    f = r._intensity(r.patterns[0], r.phases[0], peaks.H)[0]
    d = 1 / r._length(r.phases[0], peaks.H)
    assert extinction(2e-3 * r.patterns[0].wavelengths(d) ** 2 * f, 90)[0].min() < .7
    C, free = r.constraints()
    J = r.calculate(True)[1] @ C
    p, seen = r.get(), set()
    sizes = {"difC": 1e-2, "difA": 1e-2, "difB": 1e-2, "zero": 1e-2, "mod:extinction": 1e-7}
    for k, name in enumerate(free):
        h = sizes.get(name, 1e-2 if name[0] == "b" and name[1:].isdigit() else
                      1e-4 if name.startswith(("sig", "gam")) or name[-2:] in (":X", ":Y", ":S")
                      else 1e-6)
        r.set(p + h * C[:, k])
        up = r.calculate()[0]
        r.set(p - h * C[:, k])
        down = r.calculate()[0]
        want = (up - down) / (2 * h)
        rounding = 1e-15 * abs(up).max() / h
        assert abs(J[:, k] - want).max() <= 3e-5 * abs(want).max() + 100 * rounding, name
        seen.add(name)
    assert {*PROFILE, "zero", "muR", "mod:extinction", "mod:S", "mod:X", "mod:q2", "mod:beta",
            "mod:r", "mod:Fe1.mys1", "mod:Fe1.x"} <= seen
    assert ({"Si:sig0", "Si:sig1", "Si:gam1"} <= seen) == held


def test_banks_recover_a_modulated_magnetic_phase(tmp_path):
    rng = np.random.default_rng(3)
    grids = {"back": (150., np.arange(12000, 40000, 15.), dict(difC=9000.)),
             "side": (90., np.arange(9000, 40000, 15.), dict(difC=6600., difA=2.)),
             "low": (30., np.arange(4000, 36000, 15.), dict(difC=2400., sig1=300.))}

    def banks(scale, data=None):
        out = []
        for k, (name, (tt, x, change)) in enumerate(grids.items()):
            own = {"mod": InPattern(scale=scale, extinction=1e-3),
                   "Si": InPattern(scale=.3 * scale)}
            b = bank(x, tt, name=name, phases=own, window=20., muR=0.,
                     profile={**PROFILE, "difA": 0., "difB": 0., **change})
            if data is not None:
                b.y, b.sigma = data[k]
            out.append(b)
        return out
    true = PowderRefinement([Phase("mod", modulated(), mmax=1), Phase("Si", silicon())],
                            banks(.5), ["*/b*"])
    y, data, i = true.calculate()[0], [], 0
    assert (y > 0).all()
    for b in true.patterns:
        c = y[i:i + len(b.x)]
        i += len(b.x)
        data.append((rng.normal(c, np.sqrt(c)), np.sqrt(c)))
    free = [["*/b*", "*/*:scale"],
            ["side/difC", "low/difC", "*/zero", "mod:[abc]", "mod:beta", "mod:q2", "Si:a"],
            ["mod:*.[xyz]", "mod:*.Uiso", "mod:*.m[xyz]*", "mod:*.[xyz]s1", "mod:*.[xyz]c1",
             "*/sig1", "*/mod:extinction"]]
    r = PowderRefinement([Phase("mod", modulated(perturb=1.), mmax=1), Phase("Si", silicon())],
                         banks(.45, data), free)
    res = r.refine()
    assert res.converged and res.goof == pytest.approx(1, abs=.03)
    pulls = np.array([(res.values[n] - v) / res.esds[n]
                      for n, v in zip(true.names, true.get()) if res.esds[n] > 0])
    assert len(pulls) > 60
    assert abs(pulls).max() < 4.5 and .75 < pulls.std() < 1.25


def test_project_file_round_trip(tmp_path, capsys):
    x = np.arange(9000, 30000, 15.)
    st = silicon()
    r = PowderRefinement([Phase("Si", st)], [bank(x, phases={"Si": InPattern(scale=5.)})], ["b*"])
    y = r.calculate()[0]
    np.savetxt(tmp_path / "si.xy", np.column_stack([x, y, np.sqrt(y)]), fmt="%.3f")
    doc = {"phases": [{"name": "Si", "cell": [5.431] * 3 + [90] * 3, "symmetry": "F d -3 m",
                       "atoms": [{"label": "Si", "element": "Si", "x": [0, 0, 0], "U": .01}]}],
           "patterns": [{"file": "si.xy", "two_theta": 90, "zero": 5, "muR": .3, "background": 3,
                         "window": 1e5, "profile": PROFILE, "phases": {"Si": {"extinction": 0}}}],
           "refine": {"free": [["b*", "Si:scale"], ["Si:a", "Si:Si.Uiso"]]}}
    path = tmp_path / "si.yaml"
    path.write_text(yaml.safe_dump(doc))
    assert main(["refine", str(path), "--plot"]) == 0
    out = capsys.readouterr().out
    assert "us;" in out and "converged: Rwp 0.0000" in out
    new = yaml.safe_load((tmp_path / "si_refined.yaml").read_text())
    assert new["phases"][0]["cell"][0] == pytest.approx(5.43, abs=5e-6)
    assert new["phases"][0]["atoms"][0]["U"] == pytest.approx(.006, abs=1e-5)
    assert main(["check", str(tmp_path / "si_refined.yaml")]) == 0
    assert "1400 points" in capsys.readouterr().out
    doc["patterns"][0]["wavelength"] = 1.5
    path.write_text(yaml.safe_dump(doc))
    assert main(["check", str(path)]) != 0


def test_impossible_settings_are_refused():
    x = np.arange(9000, 30000, 15.)
    for change, message in ((dict(profile={**PROFILE, "difC": 0}), "difC"),
                            (dict(two_theta=0.), "two_theta"), (dict(radiation="xray"), "neutron"),
                            (dict(profile={**PROFILE, "alpha0": 0, "alpha1": 0}), "alpha")):
        with pytest.raises(ValueError, match=message):
            bank(x, **change)


def test_reflections_beyond_the_long_end():
    """Shape terms fitted to a short range may be impossible far outside it, which must not
    stop the calculation; a peak just beyond the end still brings its tail."""
    d220, d111 = 5.43 / np.sqrt([8, 3])
    alpha = PROFILE["alpha0"] + PROFILE["alpha1"] / d220
    slope = alpha / (1 / d220 - 1 / 2.5)                    # no longer positive from 2.5 A on
    end = PROFILE["difC"] * d220 * .998
    pat = bank(np.arange(.75 * end, end, 5.), zero=0., background=[0.], muR=0.,
               profile={**PROFILE, "difA": 0., "difB": 0., "alpha0": -slope / 2.5,
                        "alpha1": slope}, phases={"Si": InPattern(scale=1.)})
    r = PowderRefinement([Phase("Si", silicon())], [pat], [])
    d = 1 / r._length(r.phases[0], r.peaks[0, "Si"].H)
    assert d220 == pytest.approx(d.max()) and d111 > 2.5 > pat.d_range()[1]
    y = r.calculate()[0]
    assert np.isfinite(y).all() and y[-1] > 10 * y[-200] > 0


def test_a_warmer_pattern_has_its_own_cell(tmp_path):
    """Two measurements in one project; the second has expanded and says so with `cell: true`."""
    x, warm = np.arange(9000, 30000, 15.), silicon()
    warm.cell = Cell(*[5.44] * 3, 90, 90, 90)
    for name, st in (("cold", silicon()), ("warm", warm)):
        r = PowderRefinement([Phase("Si", st)], [bank(x, phases={"Si": InPattern(scale=5.)})],
                             ["b*"])
        y = r.calculate()[0]
        assert r.phases[0].cell[0] == pytest.approx(5.44 if name == "warm" else 5.43)
        np.savetxt(tmp_path / f"{name}.xy", np.column_stack([x, y, np.sqrt(y)]), fmt="%.3f")
    common = {"two_theta": 90, "zero": 5, "muR": .3, "background": 3, "window": 1e5,
              "profile": PROFILE}
    doc = {"phases": [{"name": "Si", "cell": [5.431] * 3 + [90] * 3, "symmetry": "F d -3 m",
                       "atoms": [{"label": "Si", "element": "Si", "x": [0, 0, 0], "U": .01}]}],
           "patterns": [{"name": "cold", "file": "cold.xy", **common},
                        {"name": "warm", "file": "warm.xy", **common,
                         "phases": {"Si": {"cell": True}}}],
           "refine": {"free": [["*/b[0-9]*", "*/Si:scale"], ["*Si:a", "Si:Si.Uiso"]]}}
    (tmp_path / "si.yaml").write_text(yaml.safe_dump(doc))
    assert main(["refine", str(tmp_path / "si.yaml")]) == 0
    new = yaml.safe_load((tmp_path / "si_refined.yaml").read_text())
    assert new["phases"][0]["cell"] == pytest.approx([5.43] * 3 + [90] * 3, abs=5e-6)
    assert new["patterns"][1]["phases"]["Si"]["cell"] == \
        pytest.approx([5.44] * 3 + [90] * 3, abs=5e-6)
