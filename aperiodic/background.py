"""What lies under the peaks of a powder pattern.

A sum of functions with one coefficient each (polynomials, or straight lines between nodes),
broad peaks, the scattering of short-range order after Debye, and a pattern measured without the
sample. Every part but the first is optional.
"""
from __future__ import annotations

import numpy as np

from .profile import LN2


def _cosines(t, n):
    """1, cos(phi), cos(2 phi), ... with phi going from 0 to pi along the pattern."""
    return np.cos(np.arange(n + 1) * (np.asarray(t)[:, None] + 1) * np.pi / 2)


POLYNOMIALS = {"chebyshev": np.polynomial.chebyshev.chebvander,
               "legendre": np.polynomial.legendre.legvander, "cosine": _cosines}
# straight lines between nodes at even steps of x, of log(x), or of 1/x: there and back
LINES = {"linear": (lambda x: x, lambda u: u), "logarithmic": (np.log, np.exp),
         "inverse": (lambda x: 1 / x, lambda u: 1 / u)}
FUNCTIONS = (*POLYNOMIALS, *LINES)


def basis(function, x, n):
    """The curves (points, n) of the coefficients b0, b1, ... For straight lines a coefficient is
    the background at its node, and the nodes go from the first to the last point."""
    if function not in FUNCTIONS:
        raise ValueError(f"background_function: {', '.join(FUNCTIONS)}")
    if function in POLYNOMIALS:
        t = 2 * (x - x[0]) / (x[-1] - x[0]) - 1
        return POLYNOMIALS[function](t, max(n, 1) - 1)[:, :n]
    if n == 1:
        return np.ones((len(x), 1))
    there, back = LINES[function]
    if function != "linear" and x[0] <= 0:
        raise ValueError(f"background_function: {function} needs positive values of x")
    nodes = back(np.linspace(there(x[0]), there(x[-1]), n))
    nodes[[0, -1]] = x[0], x[-1]
    return np.stack([np.interp(x, nodes, e) for e in np.eye(n)], axis=1)


def bump(x, position, area, G, L):
    """A pseudo-Voigt with these Gaussian and Lorentzian FWHMs, and its slopes by the four."""
    from .profile import pseudo_voigt_parameters
    G, L = max(G, 0.0), max(L, 0.0)
    if G + L == 0:
        raise ValueError("a broad peak of the background needs a width")
    width, eta, wG, wL, eG, eL = (float(v) for v in pseudo_voigt_parameters(G, L))
    t = (x - position) / width
    gauss = 2 * np.sqrt(LN2 / np.pi) * np.exp(-4 * LN2 * t**2)
    lorentz = 2 / np.pi / (1 + 4 * t**2)
    shape = (1 - eta) * gauss + eta * lorentz
    dt = -8 * t * ((1 - eta) * LN2 * gauss + eta * np.pi / 2 * lorentz**2)
    slope = -(shape + t * dt) / width                       # by the width, times the width
    mix = lorentz - gauss
    return area * shape / width, np.stack(
        [-area * dt / width**2, shape / width,
         area * (slope * wG + mix * eG) / width, area * (slope * wL + mix * eL) / width], axis=1)


def debye(Q, amplitude, distance, U):
    """amplitude sin(QR) / (QR) exp(-U Q^2): two atoms that stay R apart, wherever they are; and
    its slopes by the three."""
    qr = Q * distance
    fall, sinc = np.exp(-U * Q**2), np.sinc(qr / np.pi)
    return amplitude * sinc * fall, np.stack(
        [sinc * fall, amplitude * fall * (np.cos(qr) - sinc) / distance,
         -amplitude * Q**2 * sinc * fall], axis=1)


def beneath(x, y, sigma, width, cycles=60):
    """A smooth curve below the peaks: the z that makes

        sum w (y - z)^2 / sigma^2 + sum (L^2 z'')^2

    least, where L = width / 2 pi, so that waves longer than `width` are followed and shorter ones
    are not. Points above the curve by more than the scatter of those below it lose their weight,
    as in Baek et al., Analyst 140 (2015) 250; this is repeated until the weights stay."""
    from scipy.linalg import solveh_banded
    n = len(x)
    if n < 10 or not width > 0:
        raise ValueError("a smooth background needs ten points and a width above zero")
    x, y, sigma = (np.asarray(v, float) for v in (x, y, sigma))
    left, right = np.diff(x)[:-1], np.diff(x)[1:]
    # second derivative at the inner points, and the integral of its square
    rows = np.stack([2 / left / (left + right), -2 / left / right, 2 / right / (left + right)])
    level = np.median(1 / sigma**2)
    rows *= (width / 2 / np.pi) ** 2 * np.sqrt(level)
    bands = np.zeros((3, n))                              # diagonals, the outermost first
    for i in range(3):
        for j in range(i, 3):
            bands[2 - (j - i), j:n - 2 + j] += rows[i] * rows[j]
    w = np.ones(n)
    for _ in range(cycles):
        a = bands.copy()
        a[2] += w / sigma**2
        z = solveh_banded(a, w * y / sigma**2)
        off = (y - z) / sigma
        below = off[off < 0]
        if len(below) < 3:
            break
        mean, spread = below.mean(), max(below.std(), 1e-9)
        new = 1 / (1 + np.exp(np.clip(2 * (off - (2 * spread - mean)) / spread, -50, 50)))
        done = np.linalg.norm(new - w) < 1e-3 * np.linalg.norm(w)
        w = new
        if done:
            break
    return z


def line_width(x, y, most=10):
    """The usual FWHM of the highest sharp lines of a pattern."""
    rest = y - beneath(x, y, np.full(len(x), max(np.median(abs(np.diff(y))), 1e-9)),
                       (x[-1] - x[0]) / 20)
    widths = []
    for _ in range(most):
        top = int(np.argmax(rest))
        low = np.flatnonzero(rest < rest[top] / 2)
        after = low[np.searchsorted(low, top):]
        before = low[:np.searchsorted(low, top)]
        if rest[top] <= 0 or not len(after) or not len(before):
            break
        i, j = before[-1], after[0]
        half = rest[top] / 2
        widths.append(np.interp(-half, -rest[j - 1:j + 1], x[j - 1:j + 1])
                      - np.interp(half, rest[i:i + 2], x[i:i + 2]))
        rest[max(top - 3 * (top - i), 0):top + 3 * (j - top)] = 0
    return float(np.median(widths)) if widths else (x[-1] - x[0]) / 100


def fitted(pattern, at, level, terms, function="chebyshev", peaks=None, broad=None):
    """The pattern's functions fitted to a background given at the places `at`: the pattern with
    its new background, and the fit. The broad peaks are given as places or as whole rows; their
    areas come first, then their widths, then their places."""
    from dataclasses import replace

    from .lines import LineFit
    x = pattern.x
    at, level = np.asarray(at, float), np.asarray(level, float)
    order = np.unique(at, return_index=True)[1]
    at, level = at[order], level[order]
    ends = np.unique(np.concatenate([x[[0, -1]], at[(at > x[0]) & (at < x[-1])]]))
    level = np.interp(ends, at, level)
    rows = [[float(v), 0.0, broad or (x[-1] - x[0]) / 10, 0.0] if np.ndim(v) == 0
            else [float(u) for u in v] for v in peaks if v is not None] if peaks else None
    small = replace(pattern, x=ends, y=level, sigma=np.interp(ends, x, pattern.sigma),
                    limits=(-np.inf, np.inf), exclude=(), background=int(terms), points=None,
                    background_function=function, background_peaks=rows, phases={})
    steps = ["b[0-9]*", *(["bx"] if pattern.background_inverse is not None else [])]
    fit = LineFit(small, (), steps)
    for more in ("area", "G", "x")[:3 if rows else 0]:
        fit.refine()
        steps = [*steps, f"peak*_{more}"]
        fit = LineFit(small, (), steps)
    res = fit.refine(60)
    return small, res


class Extras:
    """The optional parts of the background of one pattern. `peaks` holds [position, area,
    Gaussian FWHM, Lorentzian FWHM] of each broad peak, `terms` [amplitude, distance, U] of each
    of Debye's, and `measured` the other pattern (x, y) and its scale."""
    PEAK, TERM = ("x", "area", "G", "L"), ("a", "R", "U")

    def __init__(self, x, Q, peaks=None, terms=None, measured=None):
        self.x, self.Q = x, Q
        self.peaks = self._table(peaks, self.PEAK, "background_peaks")
        self.terms = self._table(terms, self.TERM, "background_debye")
        self.scale, self.measured = 0.0, None
        if measured is not None:
            (there, y), self.scale = measured
            if there[0] > x[0] + 1e-6 * abs(x[0]) or there[-1] < x[-1] - 1e-6 * abs(x[-1]):
                raise ValueError("background_file: that pattern does not cover this one "
                                 f"({x[0]:.6g} to {x[-1]:.6g})")
            self.measured = np.interp(x, there, y)

    @staticmethod
    def _table(rows, names, what):
        rows = np.array(rows if rows is not None else [], float).reshape(-1, len(names)) \
            if np.size(rows if rows is not None else []) % len(names) == 0 else None
        if rows is None:
            raise ValueError(f"{what}: each needs {len(names)} numbers ({', '.join(names)})")
        return rows

    def parameters(self):
        out = {f"peak{i}_{k}": v for i, row in enumerate(self.peaks)
               for k, v in zip(self.PEAK, row)}
        out |= {f"debye{i}_{k}": v for i, row in enumerate(self.terms)
                for k, v in zip(self.TERM, row)}
        if self.measured is not None:
            out["bscale"] = self.scale
        return out

    def assign(self, p):
        self.peaks = np.array([[p[f"peak{i}_{k}"] for k in self.PEAK]
                               for i in range(len(self.peaks))]).reshape(-1, len(self.PEAK))
        self.terms = np.array([[p[f"debye{i}_{k}"] for k in self.TERM]
                               for i in range(len(self.terms))]).reshape(-1, len(self.TERM))
        self.scale = p.get("bscale", self.scale)

    def evaluate(self):
        """The curve, and the slope by each parameter."""
        total, out = np.zeros(len(self.x)), {}
        for name, rows, keys, f, x in (("peak", self.peaks, self.PEAK, bump, self.x),
                                       ("debye", self.terms, self.TERM, debye, self.Q)):
            for i, row in enumerate(rows):
                y, slopes = f(x, *row)
                total += y
                out |= {f"{name}{i}_{k}": slopes[:, j] for j, k in enumerate(keys)}
        if self.measured is not None:
            total += self.scale * self.measured
            out["bscale"] = self.measured
        return total, out
