"""From the measured magnetic scattering of a powder to its magnetic pair distribution functions.

    d(r) = 2/pi  integral of Q I(Q) sin(Qr) dQ
    f(r) = 2/pi  integral of Q [I(Q) / (s F(Q)) - 1] sin(Qr) dQ

I is the magnetic intensity alone, in any unit: from polarised neutrons, or the difference of two
temperatures. F is the mean of the squared form factors and s F what the atoms scatter one by one. As no
two moments are nearer than rmin, f(r) is a straight line below it, that of the tails of all pairs
further out, and s is found from this by linear least squares. In a difference of temperatures the
scattering of the single atoms is gone, wholly or in part: what is left of it is found and taken away
in the same way, but says nothing of the scale of I. (Frandsen & Billinge, Acta Cryst. A71, 325 (2015); a polynomial for
what the data have wrong as in Juhas et al., J. Appl. Cryst. 46, 560 (2013).)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pairs import damped
from .scattering import magnetic_form_factor
from .total import _least, terms_of, weights

FAINT = 0.001         # the squared form factor at which dividing by it leaves noise only


@dataclass
class MagneticPairs:
    """The two functions of one measurement, with their esds."""
    q: np.ndarray
    intensity: np.ndarray
    alone: np.ndarray | None           # what is taken for the scattering of single atoms, on its scale
    r: np.ndarray
    d: np.ndarray
    dd: np.ndarray
    f: np.ndarray | None = None
    df: np.ndarray | None = None
    single: float | None = None        # s
    scale: float | None = None         # what I / F was divided by for f(r)
    left: float = 0.0                  # rms of f(r) about its line below rmin


def squared(ions, q, g=2.0):
    """The mean of the squared form factors of the ions, a list of (name, weight)."""
    whole = sum(w for _, w in ions)
    if not ions or whole <= 0 or min(w for _, w in ions) < 0:
        raise ValueError("the weights of the ions must be positive")
    return sum(w * magnetic_form_factor(ion, q / (4 * np.pi), g)**2 for ion, w in ions) / whole


def _matrix(q, r, window, width):
    return 2 / np.pi * np.sin(np.outer(r, q)) * q * weights(q) * damped(q, q[-1], window, width)


def reduce(q, y, esd, ions=(), g=2.0, difference=False, scale=None, rmin=2.0, rmax=30.0, step=0.01,
           smooth=0.0, window=None, width=0.5):
    """d(r) and, if the ions are known, f(r). `difference`: the scattering of single atoms is gone from
    I, so that f(r) comes out on an unknown scale unless `scale` (s) is given."""
    if len(q) < 20 or (np.diff(q) <= 0).any() or q[0] <= 0:
        raise ValueError("Q must be positive and increase, with 20 points or more inside the limits")
    if not 0 < rmin < rmax or not 0 < step < rmax:
        raise ValueError("rmin and the step must lie between 0 and rmax")
    if np.diff(q).max() * rmax > np.pi:
        raise ValueError(f"points {np.diff(q).max():.3f} 1/A apart do not reach r = {rmax:g} A: "
                         f"{np.pi / np.diff(q).max():.1f} A at most")
    if scale is not None and not scale > 0:
        raise ValueError("the scale must be positive")
    r = step * np.arange(1, int(round(rmax / step)) + 1)
    M = _matrix(q, r, window, width)
    out = MagneticPairs(q, y, None, r, M @ y, np.sqrt(M**2 @ esd**2))
    if not ions:
        return out
    if rmin * q[-1] < np.pi:
        raise ValueError(f"rmin = {rmin:.2f} A is too short for data that end at Q = {q[-1]:.1f} 1/A")
    F = squared(ions, q, g)
    if F.min() < FAINT * 0.999:
        raise ValueError("the form factor is too faint at the end of the data to divide by it: end them "
                         f"(--limits) at Q = {q[np.argmax(F < FAINT)]:.1f} 1/A")
    # every curve without its ripples: the constant is told by the sharp end of the data
    near = rmin * np.arange(1, 81) / 80
    N = _matrix(q, near, None, 1)
    x = 2 * q / q[-1] - 1
    terms = [x * 0 + 1, *(np.polynomial.chebyshev.Chebyshev.basis(n)(x)
                          for n in range(1, terms_of(q[-1], smooth)))]
    found = _least(np.c_[np.array([N @ t for t in terms]).T, near], N @ (y / F))
    rest = N @ (y / F) - np.array([N @ t for t in terms]).T @ found[:-1] - near * found[-1]
    alone = found[:-1] @ np.array(terms)
    single = float((alone * q**2 * weights(q)).sum() / (q**2 * weights(q)).sum())
    if scale is None and difference:
        scale = 1.0
    elif scale is None:
        scale = single
        if single <= 0:
            raise ValueError("the scattering of the single atoms comes out negative, so this is no "
                             "whole magnetic intensity; is it a difference of temperatures (--difference)?")
    out.f, out.df = M @ (y / F - alone) / scale, np.sqrt(M**2 @ (esd / F)**2) / scale
    out.alone, out.single, out.scale = alone * F, single, scale
    out.left = float(np.sqrt((rest**2).mean()) / scale)
    return out


def scattering(r, curve, q, ions=(), g=2.0):
    """The way back: I(Q) from d(r), or from f(r) if the ions are given, for s = 1."""
    if len(r) < 20 or (np.diff(r) <= 0).any() or r[0] < 0:
        raise ValueError("r must increase, with 20 points or more")
    if np.diff(r).max() * q[-1] > np.pi:
        raise ValueError(f"points {np.diff(r).max():.3g} A apart do not reach Q = {q[-1]:g} 1/A")
    S = np.sin(np.outer(q, r)) @ (weights(r) * curve) / q
    return squared(ions, q, g) * (1 + S) if ions else S
