"""The magnetic part of a powder pattern: what a pattern in the ordered state has more than one
without order.

Taking one pattern off another leaves more than the magnetic lines. The cell has changed a little,
so every nuclear line leaves a rise beside a fall; and the strongest lines never repeat to better
than a per cent or two. Counting statistics know nothing of either, so a fit would chase these
remains. Here the second pattern is first moved to where the lines of the first are, and what still
does not repeat is found from the points where the difference falls below its background:
magnetic scattering of an unpolarised beam only adds, so whatever is missing there is no magnetism.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.optimize import minimize

KEYS = {"file", "format", "bank", "times", "moved", "error"}


@dataclass
class Taken:
    """How the second pattern was taken off."""
    file: str = ""
    times: float = 1.0               # so many times it was taken
    asked: float | None = None       # what the nuclear lines would like that to be, and its esd
    asked_esd: float = 0.0
    strain: float = 0.0              # its d-spacings were multiplied by 1 + this
    error: float = 0.0               # of the nuclear intensity, as a fraction
    shake: float = 0.0               # of the positions, in units of the axis
    before: float = 0.0              # rms of the difference at the strong nuclear lines in esds
    after: float = 0.0               # of the counts alone, and with the errors above
    strong: int = 0                  # points there

    def told(self, unit):
        out = [f"{self.times:g} times {self.file} taken off"]
        if self.strain:
            out.append(f"its d-spacings changed by {100 * self.strain:+.4f} %")
        if self.error or self.shake:
            out.append("errors added: " + " and ".join(
                ([f"{100 * self.error:.2g} % of the nuclear lines"] if self.error else [])
                + ([f"{self.shake:.2g} {unit} of their positions"] if self.shake else [])))
        if self.strong:
            out.append(f"at the {self.strong} points of the strong nuclear lines the difference is "
                       f"{self.before:.2f} esds of the counts, {self.after:.2f} with these errors")
        return out


def _place(x, strain, tof):
    """Where the point x of the first pattern lies in the second."""
    if tof:
        return x / (1 + strain)
    half = np.radians(x) / 2
    with np.errstate(invalid="ignore"):
        back = 2 * np.degrees(np.arcsin(np.clip(np.sin(half) * (1 + strain), -1, 1)))
    return back


def _net(y):
    """The intensity above what lies under the lines, which are narrow against 1/20 of all."""
    n = max(len(y) // 20, 9)
    smooth = uniform_filter1d(y, 3)
    return np.maximum(y - uniform_filter1d(minimum_filter1d(smooth, n), n), 0)


def _polynomials(x, n=5):
    u = 2 * (x - x[0]) / (x[-1] - x[0]) - 1
    return np.polynomial.chebyshev.chebvander(u, n - 1)


def take_off(cold, warm, times=1.0, moved=True, error=None, tof=False, limits=None, exclude=(),
             file=""):
    """(x, difference, esd, Taken) of two patterns (x, y, esd). `times`: a number, or "fit" to make
    the nuclear lines vanish. `moved`: whether the cell may have changed, or the relative change of
    d. `error`: the fraction of the nuclear intensity that does not repeat; None finds it."""
    x, y, s = _usable(cold, limits, exclude)
    wx, wy, ws = _usable(warm)
    if len(wx) < 4:
        raise ValueError("difference: the pattern to take off has fewer than four points")
    if isinstance(times, str) and times != "fit" or isinstance(times, bool):
        raise ValueError("difference: times is a number, or fit")
    if times != "fit" and not float(times) > 0:
        raise ValueError("difference: times must be positive")
    if error is not None and not 0 <= float(error) < 1:
        raise ValueError("difference: error is a fraction, such as 0.02")
    free = moved is True
    strain = 0.0 if isinstance(moved, bool) else float(moved)
    if abs(strain) > .05:
        raise ValueError("difference: moved is the relative change of d, such as 0.0012, or false")
    # room for the lines to move, and nothing made up where the second pattern has a gap
    room = (x >= wx[0]) & (x <= wx[-1])
    at = np.clip(np.searchsorted(wx, x), 1, len(wx) - 1)
    step = np.median(np.diff(wx) / (wx[1:] if tof else 1))
    room &= (wx[at] - wx[at - 1]) <= 3.5 * step * (wx[at] if tof else 1)
    x, y, s = x[room], y[room], s[room]
    if len(x) < 20:
        raise ValueError("difference: the two patterns share fewer than 20 points")
    spline, variance = make_interp_spline(wx, wy, 3), ws**2
    slope = make_interp_spline(wx, uniform_filter1d(wy, 3), 3).derivative()

    def second(e):
        p = np.clip(_place(x, e, tof), wx[0], wx[-1])
        return spline(p), np.interp(p, wx, variance), slope(p)
    B = _polynomials(x)
    t = 1.0 if times == "fit" else float(times)
    fraction, shake, asked = float(error or 0), 0.0, t
    # how far a point moves when the d-spacings of the second pattern grow
    lever = (_place(x, 1e-5, tof) - _place(x, -1e-5, tof)) / 2e-5
    for turn in range(12):
        W, v, dW = second(strain)
        net = _net(W)
        V = s**2 + t**2 * (v + (fraction * net) ** 2 + (shake * dW) ** 2)
        # background, and how many times and where the second pattern fits best
        columns = [B, W[:, None], (t * dW * lever)[:, None]]
        A = np.hstack(columns)
        size = np.sqrt((A**2).mean(0)) + 1e-300
        use = np.r_[np.ones(B.shape[1], bool), True, free]
        A, target, weight = A[:, use] / size[use], y, 1 / V
        for _ in range(8):
            root = np.sqrt(weight)
            c = np.linalg.lstsq(A * root[:, None], target * root, rcond=1e-10)[0]
            r = (target - A @ c) / np.sqrt(V)
            weight = np.where(abs(r) < 4, (1 - (r / 4) ** 2) ** 2, 0) / V      # Tukey's
        c = c / size[use]
        n = B.shape[1]
        cov = np.linalg.pinv((A * weight[:, None]).T @ A)
        asked, esd = float(c[n]), float(np.sqrt(cov[n, n]) / size[n])
        change = float(c[n + 1]) if free else 0.0
        strain += change
        if times == "fit":
            t = asked
        if error is None:
            W, v, dW = second(strain)
            net = _net(W)
            fraction, shake = _errors(x, y - t * W, s**2 + t**2 * v, t * net, t * dW, B,
                                      (fraction, shake))
        if turn > 2 and abs(change) < 1e-7:
            break
    if not abs(strain) < .05 or not .1 < asked / max(t, 1e-30) < 10:
        raise ValueError("difference: the two patterns do not look like the same nuclear lines; "
                         "give `times` and `moved` as numbers")
    W, v, dW = second(strain)
    net, counts = _net(W), s**2 + t**2 * v
    total = counts + (t * fraction * net) ** 2 + (t * shake * dW) ** 2
    out = y - t * W
    strong = net > .3 * np.quantile(net, .999)
    rest = out - _below(x, out, total, B)
    rms = [float(np.sqrt(np.median((rest[strong] ** 2) / q[strong]) / .4549)) for q in
           (counts, total)]
    return x, out, np.sqrt(total), Taken(file, t, asked, esd, strain, fraction, shake, *rms,
                                         int(strong.sum()))


def _usable(data, limits=None, exclude=()):
    x, y, s = (np.asarray(v, float) for v in data)
    keep = np.isfinite(y) & (s > 0)
    if limits is not None:
        keep &= (x >= limits[0]) & (x <= limits[1])
    for a, b in exclude or ():
        keep &= (x < a) | (x > b)
    return x[keep], y[keep], s[keep]


def _below(x, y, V, B):
    """The background of a difference, through the middle of what is not magnetic."""
    weight = 1 / V
    for _ in range(12):
        root = np.sqrt(weight)
        fit = B @ np.linalg.lstsq(B * root[:, None], y * root, rcond=1e-10)[0]
        r = (y - fit) / np.sqrt(V)
        weight = np.where(abs(r) < 3, (1 - (r / 3) ** 2) ** 2, 0) / V
    return fit


def _errors(x, y, counts, net, slope, B, start):
    """(fraction, shake) that make the points below the background as far from it as their errors
    say: half of a normal distribution."""
    f0, m0 = start
    V = counts + (f0 * net) ** 2 + (m0 * slope) ** 2
    r = y - _below(x, y, V, B)
    low = r < 0
    r2, counts, net2, slope2 = r[low] ** 2, counts[low], net[low] ** 2, slope[low] ** 2
    if low.sum() < 10:
        return start
    # units in which both numbers are about 1
    unit = np.array([.01, .01 * np.sqrt(net2.max() / max(slope2.max(), 1e-300))])

    def surprise(p):
        a, b = (np.asarray(p) * unit) ** 2
        V = counts + a * net2 + b * slope2
        q = r2 / V
        # one point in a hundred may be off by anything
        return -np.log(.99 * np.exp(-q / 2) / np.sqrt(V) + .01 * np.exp(-q / 200)
                       / np.sqrt(100 * V) + 1e-300).sum()
    best = min((minimize(surprise, p, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-3})
                for p in ((1, .1), (.1, 1), (3, 3))), key=lambda m: m.fun)
    found = abs(best.x)
    for k in range(2):                   # an error that explains next to nothing is none
        without = found.copy()
        without[k] = 0
        if surprise(without) - best.fun < 2:
            found = without
    return tuple(float(v) for v in found * unit)
