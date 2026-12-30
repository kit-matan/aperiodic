"""Terms of an instrument from lines of a known cell, whose places are worked out by hand."""
import numpy as np
import pytest

from aperiodic.calibration import apply, calibrate, expected, spacings
from aperiodic.lines import Line, LineFit
from aperiodic.pattern import Pattern, TofPattern

A, GROUP = 4.1569, "P m -3 m"
CELL = (A, A, A, 90, 90, 90)


def test_the_lines_of_a_cube():
    hkl, d = spacings(CELL, GROUP, 1.0)
    n = sorted({h * h + k * k + m * m for h in range(5) for k in range(5) for m in range(5)} - {0})
    assert np.allclose(d, [A / v**.5 for v in n if A / v**.5 >= 1.0])
    assert np.allclose(A / np.linalg.norm(hkl, axis=1), d)
    with pytest.raises(ValueError, match="unknown space group"):
        spacings(CELL, "P 7", 1.0)


def test_flight_times():
    true = dict(difC=5020., difA=-4., difB=2., zero=-7.)
    d = spacings(CELL, GROUP, .8)[1]
    at = true["zero"] + true["difC"] * d + true["difA"] * d**2 + true["difB"] / d
    x = np.arange(3500., 22000., 6)
    pat = TofPattern(x, np.ones(len(x)), np.ones(len(x)), 90.0, background=[1.],
                     profile=dict(difC=5000., alpha0=.2, beta0=.03, sig1=60.))
    at = np.sort(at[at > x[0] + 50])
    fit = LineFit(pat, [Line(v, 100) for v in np.r_[at, 9000.]])      # and one of another phase
    got = calibrate(fit, np.full(len(at) + 1, .05), CELL, GROUP, list(true))
    assert got.used.tolist() == [True] * len(at) + [False]
    for k, v in true.items():
        assert got.values[k] == pytest.approx(v, abs=1e-3 * max(abs(v), 1))
    apply(pat, got.values)
    assert pat.zero == got.values["zero"] and pat.profile["difC"] == got.values["difC"]
    assert np.allclose(expected(pat, CELL, GROUP)[2][-3:], at[-3:], atol=.01)


def test_angles():
    """Zero, wavelength and a sample 0.1 mm off the axis: 2theta moves by -2 s cos(theta) / R."""
    wave, zero, off, radius = 1.5410, .03, .1, 200.
    d = spacings(CELL, GROUP, .8)[1]
    theta = np.arcsin(wave / 2 / d)
    at = np.degrees(2 * theta - 2 * off * np.cos(theta) / radius) + zero
    x = np.arange(15, 150, .02)
    pat = Pattern(x, np.ones(len(x)), np.ones(len(x)), (1.5406, 1.5444), ratio=.5, radius=radius,
                  background=[1.], profile=dict(W=.01))
    fit = LineFit(pat, [Line(v, 100) for v in at[at < 149]])
    free = ["zero", "wavelength", "displacement"]
    got = calibrate(fit, np.full(len(fit.lines), 1e-4), CELL, GROUP, free)
    for k, v in zip(free, (zero, wave, off)):
        assert got.values[k] == pytest.approx(v, abs=2e-5), k
    apply(pat, got.values)
    assert pat.wavelength[1] / pat.wavelength[0] == pytest.approx(1.5444 / 1.5406)
    with pytest.raises(ValueError, match="--free"):
        calibrate(fit, np.ones(len(fit.lines)), CELL, GROUP, ["difC"])
