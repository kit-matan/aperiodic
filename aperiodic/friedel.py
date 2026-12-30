"""What the data say about the hand of a crystal, and about their own weights.

The quotients of Friedel opposites, Q = (I+ - I-)/(I+ + I-), hardly depend on the scale, absorption,
extinction or faults of the model, so Flack's parameter x comes out of Q_obs = (1 - 2x) Q_calc much
sharper than from the refinement (Parsons, Flack & Wagner, Acta Cryst. B69 (2013) 249).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRONG = 3.0                             # sigmas that both opposites need
FAR = 5.0                                # robust esds beyond which a quotient is left out
FEWEST = 20                              # pairs, below which there is no answer


@dataclass
class Quotients:
    x: float
    esd: float
    pairs: int                           # that were used
    left_out: int                        # for being far from the line
    observed: np.ndarray
    calculated: np.ndarray
    sigma: np.ndarray

    def verdict(self):
        if self.esd > 0.15:
            return "the data do not tell the hands apart"
        near = max(3 * self.esd, 0.1)               # a tenth hardly shows in the structure
        if abs(self.x) < near:
            return "this hand"
        if abs(self.x - 1) < near:
            return "the other hand"
        return "a twin of both hands" if 0 < self.x < 1 else "neither hand: is the model right?"


def opposites(group, H):
    """For every reflection the number of its set of equivalents, opposites apart, and the numbers
    of the two sets of every pair of opposites."""
    H = np.rint(H).astype(np.int64)
    apart, which = np.unique(group.representative(H, False), axis=0, return_inverse=True)
    together = np.unique(group.representative(apart, True), axis=0, return_inverse=True)[1].ravel()
    order = np.argsort(together, kind="stable")
    same = np.flatnonzero(together[order][1:] == together[order][:-1])
    return which.ravel(), order[same], order[same + 1]


def averaged(which, n, I, sigma, Ic):
    w = 1 / sigma**2
    total = np.bincount(which, w, n)
    return (np.bincount(which, w * I, n) / total, 1 / np.sqrt(total),
            np.bincount(which, w * Ic, n) / total)


def flack(I, sigma, Ic, first, second):
    """x from the intensities of pairs; Ic are those of the model as a single crystal of its hand.
    None if there are too few pairs or nothing that differs."""
    A, B, a, b = I[first], I[second], sigma[first], sigma[second]
    use = (A > STRONG * a) & (B > STRONG * b) & (Ic[first] + Ic[second] > 0)
    if use.sum() < FEWEST:
        return None
    A, B, a, b, one, two = (v[use] for v in (A, B, a, b, Ic[first], Ic[second]))
    seen, model = (A - B) / (A + B), (one - two) / (one + two)
    esd = 2 * np.sqrt((A * b) ** 2 + (B * a) ** 2) / (A + B) ** 2
    if not abs(model).max() > 1e-9:
        return None
    kept = np.ones(len(seen), bool)
    for _ in range(20):
        w = kept / esd**2
        slope = (w * model * seen).sum() / (w * model**2).sum()
        apart = (seen - slope * model) / esd
        spread = max(1.0, 1.4826 * float(np.median(abs(apart))))
        new = abs(apart) < FAR * spread
        if (new == kept).all():
            break
        kept = new
    if kept.sum() < FEWEST:
        return None
    return Quotients(float((1 - slope) / 2), float(spread / 2 / np.sqrt((w * model**2).sum())),
                     int(kept.sum()), int((~kept).sum()), seen[kept], model[kept], esd[kept])


def by_quotients(r):
    """Flack's parameter for a refinement as it is, or None where the data cannot give it."""
    st, data, twin = r.structure, r.data, r.twin
    if st.radiation != "xray" or data.components is not None or st.subsystems \
            or st.group.centric():
        return None
    held = dict(r.extra)
    if twin:
        law = np.asarray(twin.laws[0], float)
        if len(twin.laws) != 1 or not np.allclose(law, -np.eye(len(law))):
            return None
    which, first, second = opposites(st.group, data.H)
    if len(first) < FEWEST:
        return None
    try:
        if twin:
            r.extra["twin2"] = 0.0
        Ic = r.calculate()[0]
    finally:
        r.extra.update(held)
    I, sigma, Ic = averaged(which, which.max() + 1, data.I, data.sigma, Ic)
    return flack(I, sigma, Ic, first, second)


def independent(group, data):
    """The number of reflections if those that symmetry makes equal, and Friedel opposites, counted
    as one; of a twin by the indices in its first individual."""
    return len(np.unique(group.representative(np.rint(data.H).astype(np.int64), True), axis=0))


def suggested_weights(I, sigma, Ic, groups=10):
    """a and b of SHELXL's weights that give w (Io - Ic)^2 an average of 1 for weak and strong
    reflections alike; all intensities are on the absolute scale."""
    from scipy.optimize import minimize
    if len(I) < 10 * groups:
        return None
    P, square = (np.maximum(I, 0) + 2 * Ic) / 3, (I - Ic) ** 2
    parts = np.array_split(np.argsort(Ic, kind="stable"), groups)

    def uneven(q):
        ratio = square / (sigma**2 + (q[0] * P) ** 2 + abs(q[1]) * P)
        return sum(np.log(max(ratio[part].mean(), 1e-3)) ** 2 for part in parts)
    found = [minimize(uneven, start, method="Nelder-Mead",
                      options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 400})
             for start in ((.02, .05), (.02, 1.), (.08, .05), (.08, 1.))]
    a, b = np.abs(min(found, key=lambda f: f.fun).x)
    return round(min(float(a), 0.2), 4), round(float(b), 4)


def better_weights(r, Ic):
    """`suggested_weights` for a refinement of one crystal; None for weights of another form."""
    if len(r.weights) > 2 or r.weights_on != "mean":
        return None
    unit = np.full(len(Ic), r.extra["scale"] ** 2)
    for name, rows in r.batches.items():
        unit[rows] *= r.extra[name]
    return suggested_weights(r.data.I / unit, r.data.sigma / unit, Ic / unit)
