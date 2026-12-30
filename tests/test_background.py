"""Backgrounds of broad peaks, short-range order and measured patterns; capillaries off centre; and
crystallites with one axis."""
import numpy as np
import pytest
import yaml
from scipy.integrate import quad

from aperiodic.background import basis, beneath, bump, debye, fitted, line_width
from aperiodic.pattern import InPattern, Pattern, TofPattern
from aperiodic.project import PowderProject, dump
from test_powder import pseudo_voigt
from test_powder_corrections import constant, derivatives, one

EXTRAS = dict(background_peaks=[[40., 300., 6., 3.], [70., 100., .5, 9.]],
              background_debye=[[50., 2.4, .05]])
AXIS = dict(width_axis=[0, 0, 1], XA=.15, YA=.02, X=.03, Y=.12)


def test_shapes():
    x = np.linspace(-4e3, 4e3, 400001)
    y = bump(x, 3., 7., 5., 2.)[0]
    assert np.trapezoid(y, x) == pytest.approx(7, rel=1e-3)
    assert np.allclose(y[::1000], 7 * pseudo_voigt(x[::1000] - 3, 5., 2.))
    # Debye: exp(i Q.R) averaged over all directions of R
    average = [quad(lambda c: np.cos(Q * 2.4 * c), 0, 1)[0] for Q in (.5, 2., 5.)]
    assert np.allclose(debye(np.array([.5, 2., 5.]), 3., 2.4, 0.)[0], 3 * np.array(average))
    with pytest.raises(ValueError, match="needs a width"):
        bump(x, 3., 7., 0., 0.)


@pytest.mark.parametrize("function, nodes", [("linear", [2, 4, 6, 8]), ("logarithmic",
                         [2, 2 * 4 ** (1 / 3), 2 * 4 ** (2 / 3), 8]),
                         ("inverse", [2, 8 / 3, 4, 8])])
def test_lines_between_nodes(function, nodes):
    x = np.linspace(2, 8, 601)
    B = basis(function, x, 4)
    values = np.array([3., 9., 1., 5.])
    assert np.allclose(B @ values, np.interp(x, nodes, values))
    assert (basis(function, x, 1) == 1).all()


def test_derivatives():
    # the lattice turns the reflections a little towards the axis, which the slopes leave out
    lattice = "R:a", "R:c"
    derivatives(one(constant(offset=[.3, -.2], radius=200., own=AXIS, **EXTRAS,
                             profile=dict(W=.05, X=.05, Z=.03, SHL=.02))),
                ("offset_x", "offset_y", "Z", "R:X", "R:XA", "R:Y", "R:YA", "peak0_x",
                 "peak0_area", "peak0_G", "peak0_L", "peak1_L", "debye0_a", "debye0_R", "debye0_U"),
                lattice)
    x = np.arange(4000, 14000, 10.)
    pat = TofPattern(x, np.full(len(x), 1e3), np.full(len(x), 30.), 90, background=[50, 5, 9],
                     background_function="logarithmic", background_debye=[[50., 2.4, .05]],
                     background_peaks=[[9e3, 3e5, 900., 200.]],
                     background_measured=((x, np.sin(x / 2e3)), 3.),
                     profile=dict(difC=5000, alpha0=.05, beta0=.03, sig1=400, gam1=5, sigd=30.),
                     phases={"R": dict(scale=1., width_axis=[0, 0, 1], X=3, XA=9, Y=9, YA=4)})
    derivatives(one(pat), ("sigd", "R:X", "R:XA", "R:Y", "R:YA", "b2", "bscale", "debye0_R"),
                lattice)


def test_a_capillary_off_centre():
    """Peaks move by the angle under which the detector, `radius` away, sees the shift."""
    radius, shift = 200., np.array([.3, -.2])  # to the detector's side, and towards the source
    x = np.arange(20, 90, .01)
    sharp = dict(profile=dict(W=1e-3), background=[0.])

    def tops(**kw):
        r = one(constant(x, **sharp, **kw))
        A = r._phase_pattern(0, r.phases[0], False, ())[0]
        return x @ A / np.maximum(np.asarray(A.sum(0)).ravel(), 1e-9)
    moved, at = tops(offset=shift, radius=radius), tops()
    k = (at > 21) & (at < 89)
    t = np.radians(moved[k])
    seen = np.arctan2(radius * np.sin(t) - shift[0], radius * np.cos(t) + shift[1])
    assert k.sum() > 5 and abs(moved - at)[k].max() > .05
    assert np.allclose(np.degrees(seen), at[k], atol=2e-4)


def test_crystallites_with_one_axis():
    own = InPattern(**AXIS)
    (X, Y), _ = own.widths(np.array([0., 1., .5]))
    assert np.allclose(X[:2], [.03, .15]) and np.allclose(Y[:2], [.12, .02])
    assert X[2] == pytest.approx(np.sqrt((.03**2 + .15**2) / 2))
    assert Y[2] == pytest.approx(np.sqrt(2 / (.12**-2 + .02**-2)))
    with pytest.raises(ValueError, match="turns the width_axis"):
        one(constant(own=dict(width_axis=[1, 0, 0], X=.1))).calculate()
    with pytest.raises(ValueError, match="need a width_axis"):
        InPattern(XA=.1)


def test_project_file(tmp_path):
    x = np.arange(20, 90, .1)
    np.savetxt(tmp_path / "empty.xye", np.c_[x, 20 + 9 * np.cos(x / 9), np.ones(len(x))])
    np.savetxt(tmp_path / "a.xye", np.c_[x, np.full(len(x), 100.), np.full(len(x), 5.)])
    block = {"name": "p", "file": "a.xye", "wavelength": 1.54, "radiation": "neutron",
             "offset": [.3, -.2], "radius": 200., "background": [5., 1.], **EXTRAS,
             "background_file": "empty.xye", "background_scale": 2.,
             "profile": {"W": .05, "Z": .01}, "phases": {"R": {"scale": 1., **AXIS}}}
    doc = {"phases": [{"name": "R", "cell": [4.594, 4.594, 2.959, 90, 90, 90],
                       "symmetry": "P 42/m n m",
                       "atoms": [{"label": "Ti", "element": "Ti", "x": [0, 0, 0]}]}],
           "patterns": [block], "refine": {"free": ["R:scale"]}}
    project = PowderProject(doc, tmp_path)
    r = project.refinement()
    dump(project.updated(r), tmp_path / "b.yaml")
    again = PowderProject(yaml.safe_load((tmp_path / "b.yaml").read_text()), tmp_path).refinement()
    assert np.allclose(again.calculate()[0], r.calculate()[0], rtol=1e-7)
    assert again.names == r.names and "bscale" in r.names
    for bad, message in (({"background_function": "spline"}, "chebyshev, legendre, cosine"),
                         ({"background_peaks": [[1, 2, 3]]}, "needs 4 numbers"),
                         ({"offset": [1.]}, "two numbers"),
                         ({"limits": [10, 80], "background_file": "short.xye"}, "does not cover")):
        np.savetxt(tmp_path / "short.xye", np.c_[x, x, x][300:])
        with pytest.raises(ValueError, match=message):
            PowderProject({**doc, "patterns": [block | bad]}, tmp_path).refinement()


def test_a_curve_below_the_peaks():
    """Known background, a third of the pattern under lines, and the scatter of counts."""
    x = np.arange(10, 90, .02)
    true = 200 + 100 * np.exp(-x / 20) + 40 * np.exp(-((x - 50) / 15) ** 2)
    y = true + sum(a * np.exp(-.5 * ((x - at) / .08) ** 2)
                   for at, a in zip(np.arange(15, 90, 1.5), np.tile([900, 80, 300], 17)))
    y = np.random.default_rng(5).poisson(y).astype(float)
    width = line_width(x, y)
    assert width == pytest.approx(.08 * 2.355, rel=.15)
    got = beneath(x, y, np.sqrt(y), 8 * width)
    inner = (x > 11) & (x < 89)
    assert abs(got - true)[inner].max() < 12              # the scatter of one point is 15
    assert abs((got - true)[inner].mean()) < 3
    with pytest.raises(ValueError, match="ten points"):
        beneath(x[:5], y[:5], y[:5], 1)


def test_functions_through_a_curve():
    """Chebyshev terms and a broad peak whose places, widths and areas are known."""
    x = np.arange(10, 90, .1)
    peak = 500 * np.sqrt(4 * np.log(2) / np.pi) / 9 * np.exp(-4 * np.log(2) * ((x - 40) / 9) ** 2)
    level = 100 - .5 * x + peak
    pat = Pattern(x, level, np.sqrt(level), (1.54,), background=[1.],
                  profile=dict(W=.01))
    small, res = fitted(pat, x[::8], level[::8], 2, peaks=[41.], broad=7.)
    got = [res.values[f"peak0_{k}"] for k in ("x", "area", "G")]
    assert got == pytest.approx([40, 500, 9], rel=1e-3) and res.Rwp < 1e-3
    assert np.allclose(small.background_curve(), small.y, rtol=2e-3, atol=.4)
