"""Fundamental parameters, against ray tracing, the NIST program and numerical derivatives."""
import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest

from aperiodic.fundamental import EMISSION, Instrument, condense, gauss_rules, slices
from aperiodic.pattern import Pattern
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.profile import peak_ranges, profile_matrices
from aperiodic.project import Project, dump
from test_powder import modulated, silicon

AXIAL = dict(source=12, sample=15, slit_length=14, soller_in=2.5, soller_out=2.5)
FULL = dict(radius=217.5, slit=.2, divergence=1., mu=5., **AXIAL)


def lorentz(x, width):
    return 2 / np.pi / width / (1 + 4 * (x / width) ** 2)


def test_gauss_rule_has_the_moments_of_the_distribution():
    rng = np.random.default_rng(3)
    x, w = rng.normal(size=(2, 400)), rng.random((2, 400))
    node, weight = gauss_rules(x, w, 6)
    for k in range(12):
        assert (weight * node**k).sum(1) == pytest.approx(
            (w * x**k).sum(1) / w.sum(1), rel=1e-9, abs=1e-9)
    # a uniform distribution gives Gauss-Legendre
    grid, w = leggauss(200)
    assert gauss_rules(grid, w, 8)[0][0] == pytest.approx(leggauss(8)[0], abs=1e-12)


def test_condensed_distribution_keeps_mean_and_variance():
    rng = np.random.default_rng(4)
    x, w = rng.gamma(2, size=20000), rng.random(20000)
    y, v = condense(x, w, 100)
    assert len(y) == 200
    for k in range(3):
        assert (v * y**k).sum() == pytest.approx((w * x**k).sum(), rel=1e-12)
    assert (v * y**5).sum() == pytest.approx((w * x**5).sum(), rel=1e-3)


@pytest.mark.parametrize("sollers", [False, True])
@pytest.mark.parametrize("two_theta", [20., 75., 140.])
def test_axial_divergence_is_that_of_traced_rays(two_theta, sollers):
    """Rays between points of a line source, a line sample and a receiving slit: the detector
    angle at which the angle between the two rays is 2theta, found by bisection."""
    R, half = 200., (5., 7., 6.)
    rng = np.random.default_rng(8)
    n = 200000
    # a lattice of points instead of random ones: (k alpha) mod 1
    alpha = (1 / 1.2207440846057596) ** np.arange(1, 4)
    u = (rng.random(3) + np.arange(n)[:, None] * alpha) % 1
    z1, z, z3 = ((2 * u - 1) * half).T
    incident = np.stack([np.full(n, R), np.zeros(n), z - z1])
    want = np.cos(np.radians(two_theta)) * np.sqrt((incident**2).sum(0)) * np.hypot(R, z3 - z)
    low, high = np.zeros(n), np.full(n, np.pi)
    for _ in range(45):
        middle = (low + high) / 2
        out = np.stack([R * np.cos(middle), R * np.sin(middle), z3 - z])
        beyond = (incident * out).sum(0) < want
        low, high = np.where(beyond, low, middle), np.where(beyond, middle, high)
    offset, weight, optics = np.degrees(low) - two_theta, np.ones(n), {}
    if sollers:
        optics = dict(soller_in=3., soller_out=2.)
        for opening, step in zip((3., 2.), (z1 - z, z3 - z)):
            weight = weight * np.maximum(1 - abs(step) / R / np.radians(opening / 2), 0)
    ins = Instrument(radius=R, source=10, sample=14, slit_length=12, **optics)
    node, w = (v[0] for v in ins.rules([two_theta], 60))
    x = np.linspace(-1.5, 1, 251)
    traced = np.array([(weight * lorentz(t - offset, .08)).sum() for t in x]) / weight.sum()
    got = lorentz(x[:, None] - node, .08) @ w
    assert abs(got - traced).max() < 1.5e-3 * traced.max()


# Peak heights of NIST's program (Mendenhall, Mullen & Cline, 2015; the copy in GSAS-II), over
# the area: 1.540596 A, one Lorentzian line of the width in brackets, the optics of FULL.
NIST = {
    (15, 0.03): [
        (-0.4368, 0.032), (-0.2368, 0.1538), (-0.1568, 0.7133), (-0.1168, 2.0605),
        (-0.0868, 4.5977), (-0.0668, 6.7935), (-0.0518, 8.1783), (-0.0368, 8.7882),
        (-0.0218, 8.0645), (-0.0068, 6.1972), (0.0132, 3.2222), (0.0432, 0.9125),
        (0.0832, 0.3446), (0.1632, 0.1171), (0.3632, 0.0291),
    ],
    (40, 0.03): [
        (-0.4272, 0.0307), (-0.2272, 0.1309), (-0.1472, 0.4481), (-0.1072, 1.3137),
        (-0.0772, 3.5939), (-0.0572, 6.7531), (-0.0422, 9.4358), (-0.0272, 10.6765),
        (-0.0122, 9.533), (0.0028, 6.7129), (0.0228, 2.8672), (0.0528, 0.8673),
        (0.0928, 0.3483), (0.1728, 0.1201), (0.3728, 0.0297),
    ],
    (100, 0.06): [
        (-0.4216, 0.0626), (-0.2216, 0.283), (-0.1416, 0.9331), (-0.1016, 2.0707),
        (-0.0716, 3.8738), (-0.0516, 5.5945), (-0.0366, 6.7954), (-0.0216, 7.3142),
        (-0.0066, 6.7941), (0.0084, 5.4303), (0.0284, 3.3018), (0.0584, 1.4515),
        (0.0984, 0.645), (0.1784, 0.2318), (0.3784, 0.0584),
    ],
}


@pytest.mark.parametrize("two_theta, width", NIST)
def test_profile_of_the_nist_program(two_theta, width):
    offset, want = np.array(NIST[two_theta, width]).T
    x = np.arange(two_theta - 8, two_theta + 8, .001)
    ins, at = Instrument(**FULL), np.array([two_theta])
    spans = peak_ranges(x, at, at, np.array([width]), ins, 1e4)
    P = profile_matrices(x, at, at, np.array([1e-5]), np.array([width]), ins, spans)
    got = np.interp(two_theta + offset, x, P.toarray()[:, 0])
    assert abs(got - want).max() < 3e-3 * want.max()


def test_interpolated_rules():
    ins, at = Instrument(**FULL), np.linspace(15, 150, 40)
    offset, weight, slope, dweight = ins.nodes(at, 24)
    o, w = ins.rules(at, 24)
    x = np.linspace(-1, .5, 400)[:, None, None]
    one, other = ((lorentz(x - v, .06) * u).sum(2) for v, u in ((offset, weight), (o, w)))
    assert (abs(one - other).max(0) < 1e-3 * other.max(0)).all()
    assert weight.sum(1) == pytest.approx(1)
    up, down = ins.nodes(at + 1e-3, 24), ins.nodes(at - 1e-3, 24)
    assert slope == pytest.approx((up[0] - down[0]) / 2e-3, abs=1e-5)
    assert dweight == pytest.approx((up[1] - down[1]) / 2e-3, abs=1e-5)
    low, high = ins.reach(at)
    assert (low < 0).all() and (low < high).all()


def test_limits_of_single_aberrations():
    R, at = 200., [40.]
    t = np.radians(20)

    def moments(**terms):
        o, w = (v[0] for v in Instrument(radius=R, **terms).rules(at, 16))
        mean = o @ w
        return mean, (o - mean) ** 2 @ w
    mean, var = moments(slit=.3)
    assert (mean, var) == pytest.approx((0, np.degrees(.3 / R) ** 2 / 12), abs=1e-12)
    # displacement by half the divergence squared over 6
    assert moments(divergence=2.)[0] == pytest.approx(-np.radians(2) * 2 / 6 / np.tan(t))
    depth = np.degrees(np.sin(2 * t) / (2 * .4 * R))
    mean, var = moments(mu=.4)
    assert (mean, var) == pytest.approx((-depth, depth**2), rel=1e-9)
    assert moments(mu=.4, thickness=1e-3)[0] \
        == pytest.approx(-np.degrees(1e-3 * np.cos(t) / R), rel=1e-3)
    assert Instrument(radius=R).rules(at, 8)[0] == pytest.approx(0)


def laboratory(x, **kw):
    y = np.full(len(x), 1000.0)
    settings = dict(emission="CuKa", instrument=dict(FULL, divergence=.5), zero=.02,
                    displacement=.1, radiation="xray", profile=dict(U=.002, W=.001),
                    background=[100, 5],
                    phases={"mod": dict(scale=2., X=.05, Y=.1), "Si": dict(scale=.3, X=.1)})
    return Pattern(x, y, np.sqrt(y), **{**settings, **kw})


def test_derivatives():
    x = np.arange(15, 45, .1)
    r = PowderRefinement([Phase("mod", modulated("xray"), mmax=1), Phase("Si", silicon("xray"))],
                         [laboratory(x, window=1e5)], ["zero", "displacement", "U", "V", "W", "b0", "mod:a",
                          "mod:beta", "mod:q2", "mod:X", "mod:Y", "mod:scale", "Si:X",
                          "instrument:*"])
    C, free = r.constraints()
    J = r.calculate(True)[1] @ C
    p, seen = r.get(), set()
    for k, name in enumerate(free):
        optics = name.startswith("instrument")
        # the kinks of the Soller slits leave those derivatives good to a few per cent
        h = 1e-2 * abs(p @ C[:, k]) if optics else 1e-2 if name == "b0" else 1e-6
        r.set(p + h * C[:, k])
        up = r.calculate()[0]
        r.set(p - h * C[:, k])
        want = (up - r.calculate()[0]) / (2 * h)
        rounding = 1e-15 * abs(up).max() / h
        off = abs(J[:, k] - want).max() / (abs(want).max() + 30 * rounding)
        assert off < (5e-2 if optics else 1e-5), name
        seen.add(name)
    assert {f"instrument:{k}" for k in FULL if k != "radius"} <= seen
    assert {"zero", "U", "W", "mod:a", "mod:X", "Si:X"} <= seen
    assert "instrument:radius" not in free


def test_size_strain_and_optics_come_back(tmp_path):
    """Refined from other starting values, on a pattern made with known ones."""
    x = np.arange(25, 70, .05)
    truth = dict(X=.08, Y=.12)
    si = Phase("Si", silicon("xray"))
    made = laboratory(x, phases={"Si": dict(scale=.3, **truth)}, profile={})
    r = PowderRefinement([si], [made], ["Si:scale"])
    y = r.calculate()[0]
    pat = laboratory(x, phases={"Si": dict(scale=.2, X=.03, Y=.03)}, profile={},
                     instrument=dict(FULL, divergence=.8))
    pat.y = y
    r = PowderRefinement([si], [pat], [["Si:scale", "b*"], ["Si:X", "Si:Y"],
                                       ["instrument:divergence", "displacement"]])
    res = r.refine()
    assert res.Rwp < 1e-8
    assert pat.instrument.terms["divergence"] == pytest.approx(.5, abs=1e-4)
    size, strain = pat.microstructure("Si")["Lorentzian"]
    # Scherrer with a constant of one, and FWHM = 2 (delta d / d) tan(theta)
    assert np.radians(truth["X"]) * 10 * size == pytest.approx(EMISSION["CuKa1"][0][0], rel=1e-4)
    assert np.degrees(2 * strain / 100) == pytest.approx(truth["Y"], rel=1e-4)
    assert "Gaussian" not in pat.microstructure("Si")


def test_project_with_emission_and_instrument(tmp_path):
    x = np.arange(20, 60, .05)
    np.savetxt(tmp_path / "si.xy", np.column_stack([x, 10 + np.sin(x)]))
    doc = {"phases": [{"name": "Si", "cell": [5.43] * 3 + [90] * 3, "symmetry": "F d -3 m",
                       "atoms": [{"label": "Si", "element": "Si", "x": [0, 0, 0], "U": .006}]}],
           "patterns": [{"file": "si.xy", "radiation": "xray", "emission": "CuKa",
                         "instrument": dict(FULL), "background": 2, "phases": {"Si": {"X": .1}}}],
           "refine": {"free": ["b*", "Si:scale"]}}
    dump(doc, tmp_path / "a.yaml")
    p = Project.load(tmp_path / "a.yaml")
    r = p.refinement()
    want = r.calculate()[0]
    dump(p.updated(r), tmp_path / "b.yaml")
    again = Project.load(tmp_path / "b.yaml").refinement()
    assert again.calculate()[0] == pytest.approx(want, rel=1e-6)
    assert again.patterns[0].line_width == pytest.approx([line[2] for line in sorted(
        EMISSION["CuKa"], key=lambda line: -line[1])])


@pytest.mark.parametrize("change, message", [
    (dict(emission="CuKb"), "known names"), (dict(emission=[[1.54, 1]]), "each line"),
    (dict(wavelength=1.54), "not both"), (dict(profile=dict(SHL=.01)), "leave out SHL"),
    (dict(instrument=dict(slit=.1)), "radius"), (dict(instrument=dict(radius=1, slot=1)), "known"),
    (dict(instrument=dict(radius=200, source=1)), "axial"),
    (dict(instrument=dict(radius=200, soller_in=1)), "Soller"),
    (dict(instrument=dict(radius=200, thickness=1)), "mu"),
    (dict(instrument=dict(radius=200, mu=5), transparency=.2), "twice"),
    (dict(instrument=dict(radius=200, slit=-1)), "positive")])
def test_refusals(change, message):
    with pytest.raises(ValueError, match=message):
        laboratory(np.arange(20, 60, .05), **change)


def test_a_tube_with_tails():
    """The focus is a box, with a weak and wider box on one side or on both."""
    R, f, share, wide = 200., .04, .01, 1.
    o, w = (v[0] for v in Instrument(radius=R, focus=f).rules(np.array([60.]), 24))
    assert o @ w == pytest.approx(0, abs=1e-12)
    assert o**2 @ w == pytest.approx(np.degrees(f / R) ** 2 / 12, rel=1e-6)
    o, w = (v[0] for v in Instrument(radius=R, focus=f, tail=share, tail_right=wide).rules(
        np.array([60.]), 24))
    mean = share * wide * (f + wide) / 2 / (f + share * wide)
    assert w.sum() == pytest.approx(1)
    assert abs(o @ w) == pytest.approx(np.degrees(mean / R), rel=1e-6)
    with pytest.raises(ValueError, match="tails need focus"):
        Instrument(radius=R, tail=share, tail_left=wide)


def test_slices_keep_the_weight_and_the_mean():
    """Many narrow cells in place of a rule, where a line is far narrower than its aberration."""
    rng = np.random.default_rng(3)
    x, w = rng.random((2, 5000))
    x = x**3
    node, weight = slices(x, w, 256)
    assert weight.sum() == pytest.approx(1) and (weight >= 0).all()
    for k in 1, 2:
        assert weight @ node**k == pytest.approx(w @ x**k / w.sum(), abs=3e-4)
    assert np.diff(node).max() < 1.1 / 128
