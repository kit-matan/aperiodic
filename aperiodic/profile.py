"""Peak shapes for powder patterns.

Constant wavelength:

A pseudo-Voigt whose width and mixing come from a Gaussian and a Lorentzian width (Thompson,
Cox & Hastings, J. Appl. Cryst. 20, 79 (1987)), convoluted with the axial-divergence function
of Finger, Cox & Jephcoat (J. Appl. Cryst. 27, 892 (1994)) for equal sample and detector
heights, S = H. Angles are degrees 2theta; every profile has unit area.

The published axial-divergence integral runs over the detector angle 2phi and is singular at
2phi = 2theta. With the height h as the variable, cos 2phi = cos 2theta sqrt(1 + h^2), it is

    int_0^{(S+H)/L} (S + H - h) / ((1 + h^2) sin 2phi) P(x - 2phi) dh,

which is smooth, so a few Gauss-Legendre points are enough.

The empirical asymmetry of Berar & Baldinozzi (J. Appl. Cryst. 26, 128 (1993)) multiplies the
profile by an odd function of z = (position - x) / FWHM instead, which leaves the area alone:

    1 + a1 F1/tan(theta) + a2 F1/tan(2theta) + a3 F3/tan(theta) + a4 F3/tan(2theta),
    F1 = 2 z exp(-z^2),   F3 = (8 z^3 - 12 z) exp(-z^2).

The older correction of Howard (J. Appl. Cryst. 15, 615 (1982)) does the axial integral by
Simpson's rule: the profile is a sum of n symmetric ones, at 2theta - P ((i - 1)/(n - 1))^2
cot(2theta) with the weights 1, 4, 2, ..., 4, 1.

Time of flight: the same pseudo-Voigt convoluted with back-to-back exponentials, a rise
exp(alpha t) before t = 0 and a decay exp(-beta t) after it (Von Dreele, Jorgensen & Windsor,
J. Appl. Cryst. 15, 581 (1982)). Times are microseconds.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.sparse import csc_matrix
from scipy.special import erfc, erfcx, exp1

from . import kernels

LN2 = np.log(2)
_WIDTH = (1.0, 2.69269, 2.42843, 4.47163, 0.07842, 1.0)      # powers of the Gaussian, 5 .. 0
_NODES = (1, 6, 12, 24, 48, 96)
_FINE = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 1024)


def pseudo_voigt_parameters(G, L):
    """(width, eta) from the two FWHMs, with d width/dG, d width/dL, d eta/dG, d eta/dL."""
    G, L = np.asarray(G, float), np.asarray(L, float)
    S5 = sum(c * G ** (5 - k) * L**k for k, c in enumerate(_WIDTH))
    width = S5**0.2
    dG = sum(c * (5 - k) * G ** (4 - k) * L**k for k, c in enumerate(_WIDTH[:5]))
    dL = sum(c * k * G ** (5 - k) * L ** (k - 1) for k, c in enumerate(_WIDTH) if k)
    wG, wL = dG / (5 * width**4), dL / (5 * width**4)
    r = L / width
    eta = 1.36603 * r - 0.47719 * r**2 + 0.11116 * r**3
    slope = 1.36603 - 0.95438 * r + 0.33348 * r**2
    return width, eta, wG, wL, -slope * r * wG / width, slope * (1 / width - r * wL / width)


def axial_nodes(two_theta, shl, n):
    """Offsets 2phi - 2theta (degrees) and weights, both (peaks, n), and d/d(2theta) of each.
    Here and below, `shl` is (S + H)/L, a `Howard` or an Instrument, which has other aberrations
    too."""
    if hasattr(shl, "nodes"):
        return shl.nodes(two_theta, n)
    t = np.radians(np.asarray(two_theta, float))[:, None]
    if n == 1 or shl <= 0:
        zero = np.zeros((len(t), 1))
        return zero, zero + 1, zero, zero
    node, w = np.polynomial.legendre.leggauss(n)
    # below the angle where the cone closes, the height is limited to |tan 2theta|
    top = np.minimum(shl, 0.999 * abs(np.tan(t)))
    h = top * (node + 1) / 2
    root = np.sqrt(1 + h * h)
    phi = np.arccos(np.clip(np.cos(t) * root, -1, 1))
    w = w * (shl - h) / (root**2 * np.sin(phi))
    w /= w.sum(1, keepdims=True)
    dphi = np.sin(t) * root / np.sin(phi)
    dlog = -np.cos(phi) / np.sin(phi) * dphi
    dw = w * (dlog - (w * dlog).sum(1, keepdims=True)) * np.pi / 180
    return np.degrees(phi - t), w, dphi - 1, dw


class Howard:
    """The asymmetry P (degrees) by Simpson's rule with a fixed number of points."""

    def __init__(self, P, points):
        if points < 3 or points % 2 == 0:
            raise ValueError("Simpson's rule needs an odd number of points, at least 3")
        self.P, self.count = P, int(points)

    def nodes(self, two_theta, n):
        t = np.radians(np.asarray(two_theta, float))[:, None]
        f = (np.arange(n) / (n - 1)) ** 2
        weight = np.where(np.arange(n) % 2, 4.0, 2.0)
        weight[[0, -1]] = 1.0
        weight = np.broadcast_to(weight / weight.sum(), (len(t), n))
        return (-self.P * f / np.tan(t), weight, np.radians(self.P) * f / np.sin(t) ** 2,
                np.zeros_like(weight))

    def reach(self, two_theta):
        far = -self.P / np.tan(np.radians(two_theta))
        return np.minimum(far, 0), np.maximum(far, 0)


def _node_count(two_theta, width, shl):
    """How many points each peak needs: by the reach of the asymmetry in units of its width."""
    if hasattr(shl, "count"):
        return np.full(len(width), shl.count)
    if hasattr(shl, "nodes"):
        low, high = shl.reach(two_theta)
        need = 6 + 5 * (high - low) / width
        return np.array(_FINE)[np.minimum(np.searchsorted(_FINE, need), len(_FINE) - 1)]
    if shl <= 0:
        return np.ones(len(width), int)
    t = np.radians(two_theta)
    reach = np.degrees(abs(np.arccos(np.clip(np.cos(t) * np.sqrt(1 + shl**2), -1, 1)) - t))
    need = np.where(reach < 1e-4 * width, 1, 6 + 5 * reach / width)
    return np.array(_NODES)[np.minimum(np.searchsorted(_NODES, need), len(_NODES) - 1)]


def peak_ranges(x, position, two_theta, width, shl=0.0, window=40.0):
    """First point, last point + 1 and number of axial nodes for each peak. The range is
    `window` widths to either side, and further on the asymmetric side."""
    if hasattr(shl, "nodes"):
        low, high = shl.reach(two_theta)
    else:
        t = np.radians(two_theta)
        low = high = np.degrees(np.arccos(np.clip(np.cos(t) * np.sqrt(1 + shl**2), -1, 1)) - t)
    return (np.searchsorted(x, position - window * width + np.minimum(low, 0)),
            np.searchsorted(x, position + window * width + np.maximum(high, 0)),
            _node_count(two_theta, width, shl))


def _skew_angles(two_theta):
    """1/tan(theta) and 1/tan(2theta), and their derivatives by 2theta in degrees."""
    t = np.radians(two_theta)
    return (np.stack([1 / np.tan(t / 2), 1 / np.tan(t)]),
            np.radians(1) * np.stack([-0.5 / np.sin(t / 2) ** 2, -1 / np.sin(t) ** 2]))


def _skew(x, position, two_theta, width, terms):
    """The Berar-Baldinozzi factor at points x of peaks with these properties, and its
    derivatives by x, width, two_theta (per degree) and the four terms."""
    z = (position - x) / width
    bell = np.exp(-z * z)
    shape = np.stack([2 * z * bell, (8 * z**3 - 12 * z) * bell])
    slope = np.stack([2 - 4 * z**2, 48 * z**2 - 16 * z**4 - 12]) * bell
    angle, dangle = _skew_angles(two_theta)
    a = np.reshape(terms, (2, 2))                       # [F1 or F3, theta or 2theta]
    dz = np.einsum("fa,fk,ak->k", a, slope, angle)
    return (1 + np.einsum("fa,fk,ak->k", a, shape, angle), -dz / width, -dz * z / width,
            np.einsum("fa,fk,ak->k", a, shape, dangle),
            [f * g for f in shape for g in angle])


def _groups(count, size, most=20000):
    """(n, peaks): the peaks with n nodes, in parts whose points fit in the processor's cache."""
    for n in np.unique(count):
        members = np.flatnonzero(count == n)
        parts = np.cumsum(size[members]) // most
        for part in np.split(members, np.flatnonzero(np.diff(parts)) + 1):
            yield n, part


def profile_matrices(x, position, two_theta, G, L, shl=0.0, ranges=None, derivatives=False,
                     skew=None):
    """Sparse (points, peaks) matrices.

    Returns the profile P alone, or [P, dP/d position, dP/dG, dP/dL, dP/d two_theta]. The
    position is where the peak is drawn and two_theta the angle its asymmetry belongs to; they
    differ by a zero shift. `ranges` comes from peak_ranges. `skew` holds the four terms of
    Berar and Baldinozzi; the derivatives by them follow the others.
    """
    x = np.asarray(x, float)
    position, two_theta, G, L = np.broadcast_arrays(position, two_theta, G, L)
    width, eta, wG, wL, eG, eL = pseudo_voigt_parameters(G, L)
    if ranges is None:
        ranges = peak_ranges(x, position, two_theta, width, shl)
    first, last, count = ranges
    size = last - first
    peak = np.repeat(np.arange(len(position)), size)
    start = np.concatenate([[0], np.cumsum(size)]).astype(int)
    point = np.arange(start[-1]) - start[peak] + first[peak] if len(peak) else peak
    shape = len(x), len(position)
    if kernels.loops is not None:
        out = _fill(x, position, two_theta, width, eta, (wG, wL, eG, eL) if derivatives else None,
                    shl, first, start, count, skew)
        return _by_peaks(out, point, start, shape, derivatives)
    out = np.empty((5 if derivatives else 1, len(peak)))
    normal = 2 * np.sqrt(LN2 / np.pi)
    for n, members in _groups(count, size):
        offset, weight, doffset, dweight = axial_nodes(two_theta[members], shl, n)
        row = np.repeat(np.arange(len(members)), size[members])
        sel = np.concatenate([np.arange(start[k], start[k + 1]) for k in members])
        p = members[row]
        W, e = width[p], eta[p]
        u0 = x[point[sel]] - position[p]
        sums = np.zeros((5, len(sel))) if derivatives else np.zeros((1, len(sel)))
        for k in range(weight.shape[1]):
            u = u0 - offset[row, k]
            s = (u / W) ** 2
            tail = 1 / (1 + 4 * s)
            lor = 2 / np.pi / W * tail
            near = np.flatnonzero(s < 20)           # beyond, the Gaussian is below 1e-24
            gau = np.zeros_like(s)
            gau[near] = normal / W[near] * np.exp(-4 * LN2 * s[near])
            value = e * lor + (1 - e) * gau
            wk = weight[row, k]
            sums[0] += wk * value
            if derivatives:
                a, b = 8 * s * tail, 8 * LN2 * s      # -u d log/du of the two parts
                slope = 8 * u / W**2 * (e * lor * tail + (1 - e) * gau * LN2)       # -dP/du
                sums[1] += wk * slope
                sums[4] += wk * slope * doffset[row, k] + dweight[row, k] * value
                sums[2] += wk * (e * lor * (a - 1) + (1 - e) * gau * (b - 1)) / W
                sums[3] += wk * (lor - gau)
        out[0][sel] = sums[0]
        if derivatives:
            out[1][sel] = sums[1]
            out[4][sel] = sums[4]
            out[2][sel] = sums[2] * wG[p] + sums[3] * eG[p]
            out[3][sel] = sums[2] * wL[p] + sums[3] * eL[p]
    if skew is not None:
        factor, dx, dwidth, dangle, terms = _skew(x[point], position[peak], two_theta[peak],
                                                  width[peak], skew)
        P = out[0]
        out = [v * factor for v in out]
        if derivatives:
            for k, extra in ((1, -dx), (2, dwidth * wG[peak]), (3, dwidth * wL[peak]),
                             (4, dangle)):
                out[k] += P * extra
            out += [P * v for v in terms]
    return _by_peaks(out, point, start, shape, derivatives)


def _fill(x, position, two_theta, width, eta, slopes, shl, first, start, count, skew):
    """The same as the rest of `profile_matrices`, compiled."""
    nodes = np.concatenate([[0], np.cumsum(count)])
    axial = np.empty((nodes[-1], 4))
    for n in np.unique(count):
        members = np.flatnonzero(count == n)
        where = (nodes[members][:, None] + np.arange(n)).ravel()
        for column, v in enumerate(axial_nodes(two_theta[members], shl, n)):
            axial[where, column] = v.ravel()
    if skew is not None:
        a = np.reshape(skew, (2, 2))
        angle, slope = _skew_angles(two_theta)
        skew = np.ascontiguousarray(np.vstack([angle, a @ angle, a @ slope]).T)
    out = np.empty((1 if slopes is None else 5 if skew is None else 9, start[-1]))
    kernels.loops.fill_peaks(
        x, *(np.ascontiguousarray(v, float) for v in (position, width, eta)),
        None if slopes is None else np.stack(slopes, axis=1),
        *(np.ascontiguousarray(v, np.int64) for v in (first, start, nodes)), axial, skew, out)
    return out


def _by_peaks(values, point, start, shape, derivatives):
    """Sparse matrices of the values of the peaks, one after the other, each at its points."""
    point, start = point.astype(np.int32), start.astype(np.int32)
    mats = []
    for v in values:
        mats.append(csc_matrix((v, point, start), shape))
        mats[-1].has_sorted_indices = mats[-1].has_canonical_format = True
    return mats if derivatives else mats[0]


# Time of flight -------------------------------------------------------------------------
def tof_ranges(x, position, alpha, beta, width, window=20.0, tail=16.0, mirrored=False):
    """First point and last point + 1 of each peak: `window` widths to either side, and
    `tail` decay lengths of the exponentials."""
    if mirrored:
        beta = np.minimum(alpha, beta)
    return (np.searchsorted(x, position - window * width - tail / alpha),
            np.searchsorted(x, position + window * width + tail / beta))


def _gaussian_edge(t, a, s):
    """exp(a t + a^2 s^2 / 2) erfc((a s^2 + t) / (s sqrt 2)) and d/dt, d/da, d/ds."""
    y = (a * s + t / s) / np.sqrt(2)
    bell = np.exp(-0.5 * (t / s) ** 2)
    low = y < 0
    value = np.empty_like(y)
    value[~low] = bell[~low] * erfcx(y[~low])
    value[low] = np.exp((a * t + 0.5 * (a * s) ** 2)[low]) * erfc(y[low])
    g = np.sqrt(2 / np.pi) / s * bell
    return value, a * value - g, (a * s * s + t) * value - s * s * g, \
        a * a * s * value - (a * s - t / s) * g


def _exp_e1(z):
    """exp(z) E1(z) for Im z > 0, by the asymptotic series where |z| is large."""
    out = np.empty_like(z)
    far = abs(z) > 40
    out[~far] = np.exp(z[~far]) * exp1(z[~far])
    r = 1 / z[far]
    total = np.ones_like(r)
    for k in range(28, 0, -1):
        total = 1 - k * r * total
    out[far] = r * total
    return out


def _lorentzian_edge(t, a, h):
    """-Im exp(z) E1(z) for z = a t + i a h / 2, and d/dt, d/da, d/dh."""
    z = a * t + 0.5j * a * h
    w = _exp_e1(z)
    slope = w - 1 / z
    return -w.imag, -a * slope.imag, -(slope * (t + 0.5j * h)).imag, -0.5 * a * slope.real


@lru_cache(1)
def _tables():
    """Taylor series of erfcx(y) and exp(z) E1(z) about the points that rust/src/tof.rs asks for,
    from f' = 2 y f - 2/sqrt(pi) and f' = f - 1/z."""
    y = (np.arange(32) + 0.5) / 4
    real = [erfcx(y)]
    real.append(2 * y * real[0] - 2 / np.sqrt(np.pi))
    for n in range(2, 16):
        real.append(2 * (y * real[-1] + real[-2]) / n)
    x, y = (np.arange(16) - 7.5) / 4, (np.arange(8) + 0.5) / 4
    z = np.multiply.outer(2.0 ** np.arange(6), x[:, None] + 1j * y).ravel()
    inner = abs(np.maximum(abs(z.real), z.imag)) < 1             # there the loops do without
    series = [np.where(inner, 0, _exp_e1(z))]
    for n in range(24):
        series.append((series[-1] - (-1) ** n / z ** (n + 1)) / (n + 1))
    series = np.array(series).T.copy()
    return np.array(real).T.copy(), series.view(float)


def tof_matrices(x, position, alpha, beta, G, L, ranges=None, derivatives=False,
                 mirrored=False):
    """Sparse (points, peaks) matrices of unit area: the profile P alone, or
    [P, dP/d position, dP/d alpha, dP/d beta, dP/dG, dP/dL], with G and L the FWHMs.
    `mirrored`: the rise of the Lorentzian part is a second decay, as GSAS-II calculates it."""
    x = np.asarray(x, float)
    position, alpha, beta, G, L = np.broadcast_arrays(*map(np.atleast_1d,
                                                           (position, alpha, beta, G, L)))
    width, eta, wG, wL, eG, eL = pseudo_voigt_parameters(G, L)
    first, last = ranges or tof_ranges(x, position, alpha, beta, width, mirrored=mirrored)
    size = np.maximum(last - first, 0)
    peak = np.repeat(np.arange(len(position)), size)
    start = np.concatenate([[0], np.cumsum(size)]).astype(int)
    point = np.arange(start[-1]) - start[peak] + first[peak]
    shape = len(x), len(position)
    if kernels.loops is not None:
        out = np.empty((6 if derivatives else 1, start[-1]))
        kernels.loops.fill_tof(
            x, np.stack([position, alpha, beta, width, eta, wG, wL, eG, eL], axis=1),
            first.astype(np.int64), start.astype(np.int64), *_tables(), out,
            mirrored)
        return _by_peaks(out, point, start, shape, derivatives)
    t = x[point] - position[peak]
    a, b, w, e = alpha[peak], beta[peak], width[peak], eta[peak]
    s = w / np.sqrt(8 * LN2)
    norm = a * b / (a + b)
    left, right = _gaussian_edge(t, a, s), _gaussian_edge(-t, b, s)
    gau = [norm / 2 * v for v in (left[0] + right[0], left[1] - right[1], left[2], right[2],
                                  (left[3] + right[3]) / np.sqrt(8 * LN2))]
    lor = [np.zeros(len(t)) for _ in gau]
    if derivatives or (L > 0).any():        # the exponential integrals are the slow part
        side = -1 if mirrored else 1
        left, right = _lorentzian_edge(side * t, a, w), _lorentzian_edge(-t, b, w)
        lor = [norm / np.pi * v for v in (left[0] + right[0], side * left[1] - right[1], left[2],
                                          right[2], left[3] + right[3])]
    out = [e * u + (1 - e) * v for u, v in zip(lor, gau)]
    P, dt, da, db, dw = out
    values = [P]
    if derivatives:
        deta = lor[0] - gau[0]
        values += [-dt, da + P * b / (a * (a + b)), db + P * a / (b * (a + b)),
                   dw * wG[peak] + deta * eG[peak], dw * wL[peak] + deta * eL[peak]]
    return _by_peaks(values, point, start, shape, derivatives)
