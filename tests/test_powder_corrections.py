"""Electron powder patterns and the corrections for sample, texture and background."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j0

from aperiodic.cell import Cell
from aperiodic.data import generate
from aperiodic.dynamical import mass_ratio
from aperiodic.pattern import Pattern, TofPattern, blackman, roughness
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.project import PowderProject
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup


def rutile(radiation="neutron", symbol="P 42/m n m"):
    return Structure(Cell(4.594, 4.594, 2.959), SuperspaceGroup.from_symbol(symbol),
                     [Atom("Ti", "Ti", [0, 0, 0], .005), Atom("O", "O", [.305, .305, 0], .007)],
                     radiation)


def one(pattern, structure=None):
    return PowderRefinement([Phase("R", structure or rutile(pattern.radiation))], [pattern], ["*"])


def constant(x=None, wavelength=1.54, own=None, **kw):
    x = np.arange(20, 90, .1) if x is None else x
    kw = {"profile": dict(W=.05, X=.05, SHL=.02), "radiation": "neutron", "background": [50, 5], **kw}
    return Pattern(x, np.full(len(x), 1000.), np.full(len(x), 30.), wavelength,
                   phases={"R": {"scale": 1.0, **(own or {})}}, **kw)


def electrons(**own):
    # 200 kV; degrees
    return constant(np.arange(.3, 2.2, .002), .02508, {"scale": .01, **own}, radiation="electron",
                    profile=dict(W=1e-4, X=.005, SHL=1e-3))


def derivatives(r, want, rough=()):
    """Against differences; those of the `rough` ones may be a thousandth of the largest off."""
    C, free = r.constraints()
    J, p = r.calculate(True)[1] @ C, r.get()
    for k, name in enumerate(free):
        size = abs(p[r.names.index(name)])
        h = 1e-6 * (max(1, size / 10) if name != "wavelength" else min(1, size))
        if name in ("U", "V", "W"):
            h *= min(1, 10 * r.patterns[0].profile.get("W", 1))     # sharp peaks
        up, down = (r.set(p + s * h * C[:, k]) or r.calculate()[0] for s in (1, -1))
        slope = (up - down) / (2 * h)
        noise = 1e-15 * abs(up).max() / h
        # all but the few points where a wider peak now ends
        limit = 1e-3 if name in rough else 3e-5
        assert np.sort(abs(J[:, k] - slope))[-5] <= limit * abs(slope).max() + 100 * noise, name
    r.set(p)
    assert set(want) <= set(free)


@pytest.mark.parametrize("kw, own, names", [
    (dict(plate="transmission", mut=.4, slit="variable", background_inverse=30.),
     dict(axis=[0, 0, 1], r=.7, random=.3), ("mut", "R:random", "R:r", "bx")),
    (dict(plate="reflection", mut=.4, background_function="cosine"),
     dict(roughness="suortti", rough1=.4, rough2=.3), ("mut", "R:rough1", "R:rough2")),
    (dict(muR=.5, background_function="legendre"),
     dict(roughness="pitschke", rough1=.1, rough2=.2, axis=[1, 1, 0], r=.4,
          texture="exponential"), ("R:rough1", "R:rough2", "R:r"))])
def test_derivatives(kw, own, names):
    derivatives(one(constant(own=own, **kw)), names)


def test_derivatives_for_electrons():
    derivatives(one(electrons(thickness=300.)), ("R:thickness", "R:a", "R:c", "wavelength", "R:O.x"))


def test_derivatives_time_of_flight():
    x = np.arange(4000, 14000, 10.)
    pat = TofPattern(x, np.full(len(x), 1e3), np.full(len(x), 30.), 90, background=[50, 5],
                     background_inverse=20., background_function="cosine",
                     profile=dict(difC=5000, alpha0=.05, beta0=.03, sig1=400, gam1=5),
                     phases={"R": dict(scale=1., axis=[0, 0, 1], r=.7, random=.2)})
    derivatives(one(pat), ("bx", "R:random"))
    pat.profile |= dict(betaq=.02, sigq=300, sig0=20)
    derivatives(one(pat), ("alpha0", "beta1", "betaq", "sig0", "sigq"))


MIXED = dict(difC=5000, difA=2, difB=1, alpha0=4, alpha1=9, beta0=20, beta1=12, sig1=300, gam1=5,
             wcross=3., tcross=.6, zerot=25, difCt=5020, difBt=9, alpha0t=40, alpha1t=5,
             beta0t=60, beta1t=8)


def test_thermal_neutrons():
    x = np.arange(4000, 14000, 10.)
    pat = TofPattern(x, np.full(len(x), 1e3), np.full(len(x), 30.), 90, background=[50, 5],
                     zero=3, profile=dict(MIXED), phases={"R": dict(scale=1.)})
    d, c = np.array([.8, 1.6, 2.5]), MIXED
    n = np.array([quad(lambda u: np.exp(-u * u) / np.sqrt(np.pi), 3 * (.6 - 1 / v), 30)[0]
                  for v in d])
    T = n * (3 + 5000 * d + 2 * d * d + 1 / d) + (1 - n) * (25 + 5020 * d - 9 / d)
    assert np.allclose(pat.position(d), T) and np.allclose(pat._d(T), d)
    assert np.allclose(1 / pat.edges(d)[0], n * (4 + 9 * d) + (1 - n) * (40 - 5 / d))
    assert np.allclose(1 / pat.edges(d)[1], n * (20 + 12 * d) + (1 - n) * (60 - 8 / d))
    derivatives(one(pat), [*MIXED, "R:a"])
    own = {k: v for k, v in MIXED.items() if not k.startswith(("alpha", "beta"))}
    pat = TofPattern(x, np.full(len(x), 1e3), np.full(len(x), 30.), 90, background=[50, 5],
                     zero=3, profile=dict(own, alpha0=.05, beta0=.03, beta1=.02, betaq=.01),
                     phases={"R": dict(scale=1.)})
    assert np.allclose(pat.position(d), T)          # the positions mix, the edges do not
    assert np.allclose(pat.edges(d)[1], .03 + .02 / d**4 + .01 / d**2)
    derivatives(one(pat), [*own, "alpha0", "beta0", "beta1", "betaq", "R:a"])
    with pytest.raises(ValueError, match="need wcross"):
        TofPattern(x, x, x, 90, profile=dict(difC=5000, alpha0=1, beta0=1, sig0=9, tcross=.5))


def heights(r):
    """Integrated intensity of each reflection."""
    A, I = r._phase_pattern(0, r.phases[0], False, ())[0], r.parts[0, "R"][1]
    x = r.patterns[0].x
    return np.asarray(A.sum(0)).ravel() * I * (x[1] - x[0])


def test_electron_intensities():
    """m f^2 / (sin^2 cos) with the electron form factors, which goes as m f^2 d^2 there."""
    r = one(electrons())
    r.calculate()
    peaks, st = r.peaks[0, "R"], r.phases[0].structure
    d = 1 / r._length(r.phases[0], peaks.H)
    F2 = st.intensity(peaks.H)[0]
    k = (d < 3.3) & (d > .75)
    ratio = (heights(r) / (peaks.multiplicity * F2 * d**2))[k & (F2 > 1e-3 * F2.max())]
    assert np.ptp(ratio) < .01 * ratio.mean()
    assert d.min() > .62                    # not those far beyond the pattern, which ends at .65


def test_blackman():
    """Against two-beam theory: I = sin^2(A sqrt(1 + w^2)) / (1 + w^2), integrated over w."""
    for A in .1, .7, 2.5:
        def beam(w):
            return np.sin(A * np.sqrt(1 + w * w)) ** 2 / (1 + w * w)
        total = 2 * quad(beam, 0, 400, limit=4000)[0] + 1 / 400
        assert blackman(A)[0] == pytest.approx(total / (np.pi * A), rel=2e-3)
        assert blackman(A)[0] == pytest.approx(quad(lambda x: j0(2 * x), 0, A)[0] / A)
    up, down = (np.log(blackman(2.5 * np.exp(h))[0]) for h in (1e-5, -1e-5))
    assert blackman(2.5)[1] == pytest.approx((up - down) / 2e-5)
    thin, thick = one(electrons()), one(electrons(thickness=300.))
    for r in thin, thick:
        r.calculate()
    peaks, st = thin.peaks[0, "R"], thin.phases[0].structure
    F = np.sqrt(st.intensity(peaks.H)[0])
    A = .02508 * mass_ratio(.02508) * F * 300 / st.cell.volume
    a, b = heights(thin), heights(thick)
    k = a > 1e-3 * a.max()
    assert np.allclose((b / a)[k], blackman(A)[0][k], rtol=1e-6) and (b / a)[k].min() < .9


def test_two_beams_of_the_dynamical_theory():
    """The same A as in `dynamical`: the intensity on the Bragg position is sin^2(A)."""
    wave, F, V, t = .02508, 5.0, 60.0, 250.0
    strength = mass_ratio(wave) * wave / (2 * np.pi * V)         # as in dynamical.py
    M = 2 * np.pi * np.array([[0, strength * F], [strength * F, 0]])
    w, v = np.linalg.eigh(M)
    out = v @ np.diag(np.exp(1j * w * t)) @ v.T @ [1, 0]
    assert abs(out[1]) ** 2 == pytest.approx(np.sin(wave * mass_ratio(wave) * F * t / V) ** 2)


def test_plates_and_slits():
    """Against the integral over the depth of the sample."""
    theta = np.radians([5., 20., 40.])
    mu, t = 1.3, .6

    def loss(path):
        return np.array([quad(lambda z: np.exp(-mu * path(z, a)), 0, t)[0] for a in theta])
    through = loss(lambda z, a: z / np.cos(a) + (t - z) / np.cos(a)) / np.cos(theta)
    back = loss(lambda z, a: 2 * z / np.sin(a)) / np.sin(theta)     # the beam covers 1/sin more
    for plate, want in ("transmission", through), ("reflection", back):
        p = constant(plate=plate, mut=mu * t)
        got = p.sample(theta, p.phases["R"])
        assert np.allclose(got / got[0], want / want[0])
    p = constant(slit="variable")
    assert np.allclose(p.sample(theta, p.phases["R"]), np.sin(theta))


def test_roughness():
    s = np.sin(np.radians([4., 10., 30., 90.]))
    for model in "suortti", "pitschke":
        v = roughness(model, .1 if model == "pitschke" else .7, .02, s)
        assert v[-1] == pytest.approx(1) and (np.diff(v) > 0).all()
        assert np.allclose(roughness(model, 0 if model == "pitschke" else 1, 0, s), 1)


def test_texture():
    """A share of random crystallites, and the exponential of the angle to the axis."""
    H = np.array([[0, 0, 2, 0], [1, 1, 0, 0], [1, 0, 1, 0], [2, 1, 1, 0]])
    phase = Phase("R", rutile())
    pat = constant(own=dict(axis=[0, 0, 1], r=.6))
    own = pat.phases["R"]
    plain = PowderRefinement._march(phase, own, H)[0]
    own.random = .25
    assert np.allclose(PowderRefinement._march(phase, own, H)[0], .25 + .75 * plain)
    own.random, own.texture = None, "exponential"
    angle = np.arctan(np.array([0, np.inf, 2.959 / 4.594, np.sqrt(5) * 2.959 / 4.594]))
    assert np.allclose(PowderRefinement._march(phase, own, H)[0], np.exp(-.6 * angle**2))


def test_backgrounds():
    x = np.linspace(5, 105, 401)
    y = 100 + 30 * np.cos(np.pi * (x - 5) / 100) - 10 * np.cos(3 * np.pi * (x - 5) / 100) + 400 / x
    for given, terms in (dict(background_function="cosine", background=[100, 30, 0, -10],
                              background_inverse=80.), None), (dict(background=25), 25):
        p = Pattern(x, y, np.ones(len(x)), 1.5, radiation="neutron", profile=dict(W=.1), **given)
        if terms:
            assert len(p.background) == 25
        else:
            assert np.allclose(p.background_curve(), y)


@pytest.mark.parametrize("kw, own, message", [
    (dict(plate="ball"), {}, "transmission or reflection"),
    (dict(plate="reflection", muR=1.), {}, "not both"), (dict(slit="wide"), {}, "fixed or var"),
    ({}, dict(thickness=100.), "for electrons"), ({}, dict(roughness="high"), "suortti or"),
    ({}, dict(texture="soft"), "texture: march"), ({}, dict(random=2.), "between 0 and 1"),
    (dict(background_function="spline"), {}, "chebyshev, legendre, cosine")])
def test_refusals(kw, own, message):
    with pytest.raises(ValueError, match=message):
        constant(own=own, **kw)


def test_far_too_many_reflections():
    with pytest.raises(ValueError, match="check the wavelength"):
        generate(rutile(), 20.)


def test_written_back(tmp_path):
    """What a refinement writes gives the same pattern again."""
    x = np.arange(.3, 2, .005)
    np.savetxt(tmp_path / "a.xy", np.column_stack([x, 1000 + 0 * x]))
    doc = {"phases": [{"name": "R", "cell": [4.594, 4.594, 2.959], "symmetry": "P 42/m n m",
                       "atoms": [{"label": "Ti", "element": "Ti", "x": [0, 0, 0], "U": .005}]}],
           "patterns": [dict(file="a.xy", wavelength=.0251, radiation="electron", plate="reflection",
                             mut=.3, slit="variable", background_function="cosine",
                             background=[30, 4], background_inverse=7., profile=dict(W=1e-4),
                             phases={"R": dict(scale=1e-3, axis=[0, 0, 1], r=.6, random=.2,
                                               texture="exponential", roughness="suortti",
                                               rough1=.4, rough2=.1, thickness=200.)})],
           "refine": {"free": ["R:scale"]}}
    project = PowderProject(doc, tmp_path)
    r = project.refinement()
    step = [n for n in ("mut", "bx", "R:random", "R:rough1", "R:rough2", "R:thickness", "R:r")]
    r.set(r.get() * [1.1 if n in step else 1 for n in r.names])
    after = project.updated(r)
    assert after["patterns"][0]["phases"]["R"]["thickness"] == pytest.approx(220)
    again = PowderProject(after, tmp_path).refinement()
    assert np.allclose(again.calculate()[0], r.calculate()[0], rtol=1e-6)
    assert again.get() == pytest.approx(r.get(), rel=1e-5)


def test_a_cell_for_each_pattern(tmp_path):
    """Three patterns with one structure, the second and third with a cell of their own."""
    x = np.arange(20, 110, .05)

    def three(second, third, y=None):
        out = []
        for k, cell in enumerate((None, second, third)):
            data = np.full(len(x), 1e3) if y is None else y[k * len(x):(k + 1) * len(x)]
            out.append(Pattern(x, data, np.sqrt(data), 1.54, radiation="neutron", name="abc"[k],
                               profile=dict(W=.05, X=.05, SHL=.02), background=[50, 5],
                               phases={"R": dict(scale=1., cell=cell, axis=[0, 0, 1], r=.8)}))
        return out
    warm, hot = [4.605, 4.605, 2.9632, 90, 90, 90], [4.62, 4.62, 2.97, 90, 90, 90]
    free = ["R:a", "R:c", "?/R:a", "?/R:c", "R:O.x", "?/R:scale"]
    r = PowderRefinement([Phase("R", rutile())], three(warm, hot), free)
    y = r.calculate()[0]
    assert r.phases[0].structure.cell.parameters == tuple(r.phases[0].cell)
    single = []                     # each pattern equals that of a phase with this cell
    for k, cell in enumerate((None, warm, hot)):
        phase = Phase("R", rutile())
        if cell:
            phase.set_cell(cell)
        pat = three(None, None)[k]
        single.append(PowderRefinement([phase], [pat], ["R:a"]).calculate()[0])
    assert np.allclose(y, np.concatenate(single), rtol=1e-12)
    derivatives(r, ("R:a", "R:c", "b/R:a", "b/R:c", "c/R:a", "c/R:c", "R:O.x"))
    noisy = np.random.default_rng(1).normal(y, np.sqrt(y))
    again = PowderRefinement([Phase("R", rutile())],
                             three(True, [4.62, 4.62, 2.968, 90, 90, 90], noisy), free)
    res = again.refine()
    assert res.converged and res.goof == pytest.approx(1, abs=.05)
    for name, true in (("b/R:a", 4.605), ("c/R:c", 2.97), ("R:a", 4.594), ("c/R:a", 4.62)):
        assert 0 < res.esds[name] < 1e-3 and abs(res.values[name] - true) < 4 * res.esds[name]
    assert res.values["b/R:b"] == res.values["b/R:a"]
    table = again.reflection_table(2, again.phases[0])
    assert table["d"].max() == pytest.approx(4.62 / np.sqrt(2), abs=1e-3)
    # where no pattern has the common cell, it stays
    r = PowderRefinement([Phase("R", rutile())], three(warm, hot)[1:], free)
    assert r.names.index("R:a") in r.fixed()
    with pytest.raises(ValueError, match="symmetry"):
        PowderRefinement([Phase("R", rutile())], three(warm, [4.62, 4.6, 2.97, 90, 90, 90]), free)
    with pytest.raises(ValueError, match="several patterns"):
        PowderRefinement([Phase("R", rutile())], three(warm, hot)[1:2], free)
