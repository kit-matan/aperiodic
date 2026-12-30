"""How the particles of a small-angle pattern are distributed over their sizes, without a formula
for it: the smoothest distribution that fits (maximum entropy), or the way there of least squares
without negative values (interior-point gradient, Merritt and Zhang 2005)."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import nnls

from .smallangle import form, smeared, volume_of

METHODS = ("maxent", "ipg", "nnls")


@dataclass
class Sizes:
    edges: np.ndarray                   # diameters, A
    volume: np.ndarray                  # the part of the sample that is in each bin
    esd: np.ndarray | None
    calculated: np.ndarray
    chi2: float
    wanted: float
    cycles: int
    reached: bool

    @property
    def middle(self):
        return np.sqrt(self.edges[1:] * self.edges[:-1])

    @property
    def density(self):
        """The volume per A of the diameter."""
        return self.volume / np.diff(self.edges)


def table(q, edges, contrast, shape="sphere", aspect=1.0, slit=0.0):
    """The intensity at each Q of one unit of volume in each bin: [q, bin]."""
    r = np.sqrt(edges[1:] * edges[:-1]) / 2
    spacing = np.log(edges[1:] / edges[:-1])
    V = 1e-4 * contrast * volume_of(r, shape, aspect)

    def of(q):
        return form(q, r, shape, aspect, spacing=spacing) * V

    if not slit:
        return of(q)
    return np.column_stack([smeared(lambda x, k=k: 1e-4 * contrast * volume_of(r[k], shape, aspect)
                                    * form(x, r[k:k + 1], shape, aspect,
                                           spacing=spacing[k:k + 1])[:, 0], q, slit)
                            for k in range(len(r))])


def _entropic(G, b, f, m, alpha, cycles=200):
    """The f > 0 that makes f G f / 2 - b f + alpha sum(f ln(f / m) - f + m) smallest."""
    def value(f, Gf):
        return f @ Gf / 2 - b @ f + alpha * np.sum(f * np.log(f / m) - f + m)

    Gf = G @ f
    now = value(f, Gf)
    for k in range(cycles):
        slope = Gf - b + alpha * np.log(f / m)
        s = np.sqrt(f)
        H = s[:, None] * G * s
        H[np.diag_indices_from(H)] += alpha
        step = s * np.linalg.solve(H, -s * slope)
        gain = -slope @ step
        if gain < 1e-10 * max(abs(now), 1):
            break
        t = min(1.0, 0.95 / max(np.max(-step / f), 1e-300))
        while True:
            new = np.maximum(f + t * step, 1e-200 * m)
            Gn = G @ new
            v = value(new, Gn)
            if v <= now - 1e-4 * t * gain or t < 1e-10:
                break
            t /= 2
        f, Gf, now = new, Gn, v
    return f


def maxent(A, y, wanted, floor=1e-3):
    """Maximum entropy at chi^2 = `wanted`; A and y are over the esds. `floor` is what is
    expected of each bin before the data, over the mean of what they need."""
    G, b = A.T @ A, A.T @ y
    total = nnls(A, y)[0].sum()
    m = np.full(A.shape[1], floor * total / A.shape[1])
    f = m.copy()

    def chi2(f):
        return float(np.sum((A @ f - y)**2))

    # less and less weight for the entropy, until the data fit well enough
    alpha = float(np.max(np.abs(G @ f - b)))
    before, n = (alpha, f), 0
    while chi2(f) > wanted and n < 40:
        before = alpha, f
        alpha /= 3
        f = _entropic(G, b, f, m, alpha)
        n += 1
    reached = chi2(f) <= wanted * 1.001
    if reached and n:
        low, high = math.log(alpha), math.log(before[0])
        for _ in range(40):
            middle = (low + high) / 2
            g = _entropic(G, b, f, m, math.exp(middle))
            c = chi2(g)
            if c > wanted:
                high = middle
            else:
                low, f, alpha = middle, g, math.exp(middle)
            n += 1
            if abs(c / wanted - 1) < 1e-4:
                f = g
                break
    s = np.sqrt(f)
    H = s[:, None] * G * s + alpha * np.eye(len(f))
    esd = s * np.sqrt(np.diag(np.linalg.inv(H)))
    return f, esd, n, reached


def ipg(A, y, wanted, cycles=1000):
    """The interior-point gradient method, stopped once chi^2 = `wanted`."""
    G, b = A.T @ A, np.maximum(A.T @ y, 0)
    f = np.full(A.shape[1], b.sum() / np.sum(G))
    for n in range(1, cycles + 1):
        Gf = G @ f
        slope = Gf - b
        step = -f / np.maximum(Gf, 1e-300) * slope
        far = np.max(-step / f)
        best = -(slope @ step) / max(step @ G @ step, 1e-300)
        tau = max(0.9, 1 - np.linalg.norm(f * slope))
        f = f + min(best, tau / far if far > 0 else np.inf) * step
        if np.sum((A @ f - y)**2) <= wanted:
            return f, n, True
    return f, cycles, False


def find(data, contrast, edges, method="maxent", background=0.0, floor=1e-3, power=None,
         shape="sphere", aspect=1.0, slit=0.0, cycles=1000):
    """The distribution of the sizes behind `data` (see the manual). With `power` the weights
    are Q^power instead of those of the esds."""
    if method not in METHODS:
        raise ValueError(f"method is one of {', '.join(METHODS)}")
    y = data.y - background
    A = table(data.q, edges, contrast, shape, aspect, slit)
    over = data.esd
    A1, y1 = A / over[:, None], y / over
    wanted, esd = float(len(y)), None
    if power is not None and method != "maxent":
        w = data.q**power
        w = w * math.sqrt(len(y) / np.sum((w * over)**2))       # as large as chi^2 on average
        A1, y1 = A * w[:, None], y * w
    if method == "maxent":
        f, esd, n, reached = maxent(A1, y1, wanted, floor)
    elif method == "ipg":
        f, n, reached = ipg(A1, y1, wanted, cycles)
    else:
        (f, _), n = nnls(A1, y1), 0
        reached = np.sum((A1 @ f - y1)**2) <= wanted
    calc = A @ f
    return Sizes(edges, f, esd, calc + background, float(np.sum(((calc - y) / over)**2)), wanted, n,
                 bool(reached))


def least(data, contrast, edges, background=0.0, **shape):
    """chi^2 of the best fit that these sizes can give: no distribution fits better."""
    A = table(data.q, edges, contrast, **shape) / data.esd[:, None]
    return nnls(A, (data.y - background) / data.esd)[1]**2


def humps(s, least=0.01):
    """The humps of a distribution: (diameter of the top, median diameter, spread of ln D, part
    of the sample), cut where it is lowest between two tops; ones of less than `least` of the whole
    are joined to a neighbour."""
    y = np.convolve(np.pad(s.density, 1, mode="edge"), (0.25, 0.5, 0.25), "valid")
    tops = [k for k in range(len(y)) if y[k] > max(y[k - 1] if k else 0, 1e-3 * y.max())
            and y[k] >= (y[k + 1] if k + 1 < len(y) else 0)]
    while len(tops) > 1:
        cuts = [a + int(np.argmin(y[a:b + 1])) for a, b in zip(tops, tops[1:])]
        # a dip that is less than a third deep divides nothing
        shallow = [y[c] / min(y[a], y[b]) for c, a, b in zip(cuts, tops, tops[1:])]
        k = int(np.argmax(shallow))
        ends = [0, *cuts, len(y)]
        part = [s.volume[a:b].sum() / s.volume.sum() for a, b in zip(ends, ends[1:])]
        if shallow[k] > 0.67:
            tops.pop(k if y[tops[k]] < y[tops[k + 1]] else k + 1)
        elif min(part) < least:
            tops.pop(int(np.argmin(part)))
        else:
            break
    ends = [0, *(a + int(np.argmin(y[a:b + 1])) for a, b in zip(tops, tops[1:])), len(y)]
    out = []
    t = np.log(s.middle)
    for k, a, b in zip(tops, ends, ends[1:]):
        w = s.volume[a:b] / s.volume[a:b].sum()
        mean = w @ t[a:b]                       # of ln D: the median if it is lognormal
        out.append((s.middle[k], math.exp(mean), math.sqrt(w @ (t[a:b] - mean)**2),
                    s.volume[a:b].sum()))
    return out
