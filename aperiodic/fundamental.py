"""Fundamental parameters: peak shapes from the X-ray tube and the diffractometer.

The profile of a laboratory diffractometer is the emission spectrum convoluted with the
aberrations of the optics (Cheary, Coelho & Cline, J. Res. Natl. Inst. Stand. Technol. 109, 1
(2004); Mendenhall, Mullen & Cline, ibid. 120, 223 (2015)). The emission lines are Lorentzians,
one "wavelength" of the pattern each. An aberration moves a ray from 2theta to 2theta + e, with
e distributed as follows:

    axial divergence     cos(2theta) = cos a cos b cos(2theta + e) + sin a sin b, where a and b
                         are the slopes out of the equatorial plane of the incident and the
                         diffracted ray, between points of the source, the sample and the
                         receiving slit; Soller slits pass 1 - |2 a / opening| of the rays
    flat sample          -(D^2 / 2) cot(theta) u^2, u uniform in 0..1, D the full divergence
    receiving slit       uniform, of full width w / R
    width of the focus   uniform, of full width f / R, with weak tails on both sides
    transparency         exp(e / d) for e < 0, d = sin(2theta) / (2 mu R), cut off at
                         -2 t cos(theta) / R for a sample of thickness t

What a peak needs is the average of its shape over e. That is done by Gauss quadrature for
the distribution itself: the n-point rule that reproduces its first 2n moments. The rule for the
sum of two independent aberrations follows from their n-point rules exactly, because the
moments of a sum contain no higher moments of its parts. The rules vary smoothly with the
angle, so they are computed at a few angles and interpolated.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline

from . import kernels

DEG = 180 / np.pi

# wavelength (A), share of the intensity, Lorentzian FWHM (mA). The five lines are the
# description of Cu Ka in common use in fundamental-parameters programs.
EMISSION = {
    "CuKa1": [(1.540596, 1.0, 0.5)],
    "CuKa": [(1.540596, 0.5791, 0.437), (1.541058, 0.0762, 0.6), (1.534753, 0.0159, 3.6),
             (1.544410, 0.2417, 0.52), (1.544721, 0.0871, 0.62)],
}


def _tridiagonal(x, q, n):
    """What rust/src/rules.rs does."""
    basis = np.zeros((len(x), n, x.shape[1]))
    diagonal, beside = np.zeros((len(x), n)), np.zeros((len(x), n - 1))
    for k in range(n):
        basis[:, k] = q
        done = basis[:, :k + 1]
        r = x * q
        diagonal[:, k] = (r * q).sum(1)
        for _ in range(2):
            along = done @ r[:, :, None]
            r = r - (done.transpose(0, 2, 1) @ along)[:, :, 0]
        if k < n - 1:
            size = np.sqrt((r * r).sum(1))
            size = np.where(size > 1e-13, size, 0.0)
            beside[:, k] = size
            q = np.divide(r, size[:, None], out=np.zeros_like(r), where=size[:, None] > 0)
    return diagonal, beside


def gauss_rules(points, weights, n):
    """The n-point Gauss rules of discrete distributions, given as rows. Lanczos' recursion
    with full reorthogonalisation, then the eigenvalues of the tridiagonal matrix."""
    points, weights = np.atleast_2d(points), np.atleast_2d(weights)
    total = weights.sum(1, keepdims=True)
    middle = (points * weights).sum(1, keepdims=True) / total
    spread = abs(points - middle).max(1, keepdims=True)
    spread = np.where(spread > 0, spread, 1.0)
    x = (points - middle) / spread
    q = np.sqrt(weights / total)
    if kernels.loops is None:
        diagonal, beside = _tridiagonal(x, q, n)
    else:
        diagonal, beside = np.empty((len(x), n)), np.empty((len(x), n))
        kernels.loops.tridiagonal(np.ascontiguousarray(x), np.ascontiguousarray(q), diagonal,
                                  beside)
        beside = beside[:, :-1]
    T = np.zeros((len(x), n, n))
    i = np.arange(n)
    T[:, i, i] = diagonal
    T[:, i[1:], i[:-1]] = beside
    node, vector = np.linalg.eigh(T)
    return middle + spread * node, vector[:, 0] ** 2


def condense(points, weights, cells):
    """A discrete distribution with far more points than are needed, as two points in each of
    many narrow cells that keep the weight, the mean and the variance of the cell."""
    low, high = points.min(), points.max()
    if len(points) <= 2 * cells or high <= low:
        return points, weights
    k = np.minimum(((points - low) / (high - low) * cells).astype(int), cells - 1)
    w = np.bincount(k, weights, cells)
    some = w > 0
    mean = np.divide(np.bincount(k, weights * points, cells), w, out=np.zeros(cells), where=some)
    square = np.bincount(k, weights * (points - mean[k]) ** 2, cells)
    apart = np.sqrt(np.divide(square, w, out=np.zeros(cells), where=some))
    return (np.concatenate([mean - apart, mean + apart]), np.concatenate([w, w]) / 2)


def slices(points, weights, n):
    """The distribution in n cells, half of them of equal width and half of equal weight, for
    lines too narrow to hide the gaps between the points of a Gauss rule. Middles, shares."""
    order = np.argsort(points)
    x, w = points[order], weights[order]
    sums = np.cumsum(w) - w / 2
    share = (sums - sums[0]) / (sums[-1] - sums[0])
    measure = ((x - x[0]) / (x[-1] - x[0]) + share) / 2
    edges = np.interp(np.linspace(0, 1, n + 1), measure, x)
    return (edges[1:] + edges[:-1]) / 2, np.diff(np.interp(edges, x, share))


def reduced(rows, n):
    """n points for each of the distributions (points, weights): a Gauss rule while its cost,
    which grows as the cube of n, allows it."""
    if n > 256:
        return tuple(np.array(v) for v in zip(*(slices(*row, n) for row in rows)))
    return gauss_rules(*(np.array(v) for v in zip(*rows)), n)


@lru_cache
def _uniform(n):
    node, w = np.polynomial.legendre.leggauss(n)
    return node, w / 2                                          # on -1 .. 1


def _with_kinks(a, b, kinks, n):
    """Points and weights for an integral over a .. b with a bend at each of the kinks."""
    edges = np.unique(np.clip([a, *kinks, b], a, b))
    node, w = _uniform(n)
    half = np.diff(edges)[:, None] / 2
    return ((edges[:-1, None] + half) + half * node).ravel(), (2 * half * w).ravel()


class Instrument:
    """The optics of a Bragg-Brentano (or, without divergence, any) diffractometer.

    Lengths are millimetres and angles degrees. What is not given does not broaden the peaks.
    `source`, `sample` and `slit_length` are the axial lengths of the focus, the illuminated
    sample and the receiving slit, all three or none; `soller_in` and `soller_out` the full
    openings of the Soller slits; `divergence` the equatorial opening; `slit` the width of the
    receiving slit; `focus` the width of the focus as seen from the sample, `tail` how bright the
    tube is beside it over the brightness of the focus, and `tail_left` and `tail_right` how far
    that goes; `mu` the linear absorption coefficient (1/mm) and `thickness` that of the sample.
    """
    AXIAL = ("source", "sample", "slit_length", "soller_in", "soller_out")
    TAILS = ("tail", "tail_left", "tail_right")
    KNOWN = ("radius", "slit", "divergence", *AXIAL, "focus", *TAILS, "mu", "thickness")
    PIECES = 14                          # Gauss points per smooth piece of the axial integral

    def __init__(self, **terms):
        unknown = set(terms) - set(self.KNOWN)
        if unknown:
            raise ValueError(f"instrument: known terms are {', '.join(self.KNOWN)}")
        self.terms = {k: float(terms[k]) for k in self.KNOWN if terms.get(k) is not None}
        given = [k for k in self.AXIAL[:3] if k in self.terms]
        if given and len(given) < 3:
            raise ValueError("instrument: axial divergence needs source, sample and slit_length")
        if not given and {"soller_in", "soller_out"} & set(self.terms):
            raise ValueError("instrument: Soller slits need source, sample and slit_length")
        if "radius" not in self.terms:
            raise ValueError("instrument: the goniometer radius is needed (mm)")
        if "thickness" in self.terms and "mu" not in self.terms:
            raise ValueError("instrument: the thickness needs mu")
        tails = [k for k in self.TAILS if k in self.terms]
        if tails and ("focus" not in self.terms or "tail" not in tails or len(tails) < 2):
            raise ValueError("instrument: tails need focus, tail and tail_left or tail_right")
        self.check()
        self._kept = {}

    def parameters(self):
        """What can be refined: everything but the radius, which only sets the scale."""
        return {f"instrument:{k}": v for k, v in self.terms.items() if k != "radius"}

    def assign(self, p):
        self.terms.update({k: float(p[f"instrument:{k}"]) for k in self.terms if k != "radius"})
        self.check()

    def changed(self, name, value):
        """The same optics with one term changed."""
        return Instrument(**{**self.terms, name: value})

    def check(self):
        for k, v in self.terms.items():
            if v <= 0:
                raise ValueError(f"instrument: {k} must be positive")

    @staticmethod
    def _cells(n):
        return max(200, 4 * n)

    def _slopes(self):
        """Pairs of axial slopes (incident, diffracted) and the share of the rays in each."""
        t, R = self.terms, self.terms["radius"]
        half = [t[k] / 2 for k in self.AXIAL[:3]]
        cuts = [np.radians(t[k]) / 2 * R if k in t else np.inf for k in self.AXIAL[3:]]
        # by symmetry the point on the sample can be kept at z >= 0
        z, wz = _with_kinks(0.0, half[1], [abs(half[0] - cuts[0]), abs(half[2] - cuts[1])],
                            self.PIECES)
        sides = []
        for length, cut in zip((half[0], half[2]), cuts):
            a, w = [], []
            for centre in z:
                u, v = _with_kinks(-length, length, [centre, centre - cut, centre + cut],
                                   self.PIECES)
                u, v = np.pad(u, (0, 4 * self.PIECES - len(u))), \
                    np.pad(v, (0, 4 * self.PIECES - len(v)))
                a.append(u - centre)
                w.append(v * np.clip(1 - abs(u - centre) / cut, 0, None))
            sides.append((np.array(a) / R, np.array(w)))
        # the ray goes from the source at z1 to z on the sample and on to z3
        (a, wa), (b, wb) = sides
        weight = wz[:, None, None] * wa[:, :, None] * wb[:, None, :]
        first = np.broadcast_to(-a[:, :, None], weight.shape)
        second = np.broadcast_to(b[:, None, :], weight.shape)
        keep = weight > 0
        return first[keep], second[keep], weight[keep]

    def _axial(self, two_theta, n):
        a, b, w = self._slopes()
        up, along = np.sin(a) * np.sin(b), np.cos(a) * np.cos(b)
        rows = []
        for t in two_theta:
            ratio = (np.cos(t) - up) / along
            x = np.arccos(np.clip(ratio, -1, 1)) - t
            rows.append((x, w) if n > 256 else condense(x, w, self._cells(n)))
        return reduced(rows, n)

    def rules(self, two_theta, n):
        """Offsets (degrees) and weights of the n-point rules at these angles (degrees)."""
        t = np.radians(np.asarray(two_theta, float))
        terms, R, parts = self.terms, self.terms["radius"], []
        if "source" in terms:
            parts.append(self._axial(t, n))
        most, n = n, min(n, 96) if parts else n         # the others are smooth
        node, w = _uniform(n)
        flat = np.broadcast_to(w, (len(t), n))
        if "divergence" in terms:
            top = np.radians(terms["divergence"]) ** 2 / 2 / np.tan(t / 2)
            parts.append((-top[:, None] * ((1 - node) / 2) ** 2, flat))
        if "slit" in terms:
            parts.append((np.broadcast_to(terms["slit"] / R / 2 * node, flat.shape), flat))
        if "focus" in terms:
            half, u, v = terms["focus"] / 2, *_uniform(max(24, n))
            pieces = [(-half, half, 1.0)]
            if "tail_left" in terms:
                pieces.append((-half - terms["tail_left"], -half, terms["tail"]))
            if "tail_right" in terms:
                pieces.append((half, half + terms["tail_right"], terms["tail"]))
            s = np.concatenate([(a + b) / 2 + (b - a) / 2 * u for a, b, _ in pieces])
            v = np.concatenate([(b - a) * high * v for a, b, high in pieces])
            rule = gauss_rules(s / R, v, n)
            parts.append(tuple(np.broadcast_to(r[0], flat.shape) for r in rule))
        if "mu" in terms:
            d = np.sin(t) / (2 * terms["mu"] * R)
            depth = np.full(len(t), 45.0)                       # of the exponential, in units of d
            if "thickness" in terms:
                depth = np.minimum(depth, 2 * terms["thickness"] * np.cos(t / 2) / R / d)
            u, v = _uniform(max(80, n))
            s = depth[:, None] * (u + 1) / 2
            parts.append(gauss_rules(-d[:, None] * s, v * np.exp(-s), n))
        if not parts:
            return np.zeros((len(t), 1)), np.ones((len(t), 1))
        offset, weight = parts[0]
        for o, w in parts[1:]:
            both = [((p[:, None] + q).ravel(), (u[:, None] * v).ravel())
                    for p, q, u, v in zip(offset, o, weight, w)]
            if most <= 256:
                both = [condense(*row, self._cells(most)) for row in both]
            offset, weight = reduced(both, most)
        return DEG * offset, weight

    # The rules are kept on a grid of ln tan(theta), and interpolated.
    STEP = 0.06

    def _splines(self, x, n):
        kept = self._kept.setdefault((tuple(self.terms.items()), n), {})
        if len(self._kept) > 60:
            self._kept = {}
        need = range(int(np.floor(x.min() / self.STEP)) - 2, int(np.ceil(x.max() / self.STEP)) + 3)
        if (need[0], need[-1]) in kept:
            return kept[need[0], need[-1]]
        new = [k for k in need if k not in kept]
        if new:
            angle = 2 * DEG * np.arctan(np.exp(np.array(new) * self.STEP))
            kept.update(zip(new, np.stack(self.rules(angle, n), axis=1)))
        table = np.array([kept[k] for k in need])
        out = kept[need[0], need[-1]] = CubicSpline(np.array(need) * self.STEP, table, axis=0)
        return out

    def nodes(self, two_theta, n):
        """Offsets (degrees) and weights, both (peaks, n), and d/d(2theta) of each."""
        t = np.radians(np.asarray(two_theta, float))
        x = np.log(np.tan(t / 2))
        spline = self._splines(x, n)
        value, slope = spline(x), spline(x, 1) / np.sin(t)[:, None, None] * np.radians(1)
        return value[:, 0], value[:, 1], slope[:, 0], slope[:, 1]

    def reach(self, two_theta):
        """Smallest and largest offset that matters (degrees)."""
        offset = self.nodes(two_theta, 24)[0]
        return offset[:, 0], offset[:, -1]
