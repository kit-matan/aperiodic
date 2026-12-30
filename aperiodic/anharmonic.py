"""Anharmonic displacements: the Gram-Charlier expansion of the displacement factor,

    T(h) = exp(-2 pi^2 h.U.h) [1 + sum_n (2 pi i)^n / n! sum c^{jk...} h_j h_k ...],   n = 3..6,

with the coefficients C, D, E, F of International Tables D, 1.9.2 and of the CIF dictionary. They
are contravariant components in fractions of the cell, like x, and are kept multiplied by 10^n
(C by 10^3, D by 10^4), as Jana does. Only the independent components of each symmetric tensor
are listed: 111 112 113 122 123 133 222 223 233 333, and so on.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from math import factorial

import numpy as np

LETTERS = {"C": 3, "D": 4, "E": 5, "F": 6}


@lru_cache
def components(n):
    """Index tuples of the independent components of a symmetric tensor of rank n."""
    return tuple(combinations_with_replacement(range(3), n))


@lru_cache
def powers(n):
    """For each component its exponents of h, k, l, and how often it occurs in the full tensor."""
    p = np.array([[c.count(k) for k in range(3)] for c in components(n)])
    times = [factorial(n) // (factorial(a) * factorial(b) * factorial(c)) for a, b, c in p]
    return p, np.array(times, float)


SIZE = {letter: len(components(n)) for letter, n in LETTERS.items()}
NAMES = [letter + "".join(str(i + 1) for i in c)
         for letter, n in LETTERS.items() for c in components(n)]
LENGTHS = tuple(np.cumsum([0, *SIZE.values()]).tolist())     # what an atom may have: 0, 10, 25...


def ranks(count):
    """(n, slice of the coefficients) of the tensors in a vector of `count` coefficients."""
    for n, start, stop in zip(LETTERS.values(), LENGTHS, LENGTHS[1:]):
        if stop <= count:
            yield n, slice(start, stop)


@lru_cache
def _places(n):
    """Where each element of the full tensor finds its component, flat."""
    out = np.zeros((3,) * n, int)
    for k, c in enumerate(components(n)):
        for p in set(permutations(c)):
            out[p] = k
    return out


def turned(values, R):
    """The coefficients after the linear map R of the displacements."""
    out = np.array(values, float)
    for n, part in ranks(len(out)):
        T = out[part][_places(n)]
        for axis in range(n):
            T = np.moveaxis(np.tensordot(R, T, (1, axis)), 0, axis)
        out[part] = [T[c] for c in components(n)]
    return out


def terms(h, count):
    """d(bracket)/d(coefficient), (len(h), count)."""
    out = np.zeros((len(h), count), complex)
    for n, part in ranks(count):
        p, times = powers(n)
        out[:, part] = (2j * np.pi / 10) ** n / factorial(n) * times * np.prod(
            h[:, None, :] ** p, axis=2)
    return out


def density(z, covariance, values):
    """The probability density at the displacements z, given in units that make the harmonic part
    a standard normal distribution, over that harmonic part; and the matrix that gives the
    fractional displacement, z @ L.T."""
    L = np.linalg.cholesky(covariance)
    c = turned(values, np.linalg.inv(L))
    hermite = [np.polynomial.hermite_e.hermeval(z, np.eye(7)[k]) for k in range(7)]
    out = np.ones(len(z))
    for n, part in ranks(len(c)):
        p, times = powers(n)
        out += np.prod([[hermite[k][:, axis] for axis, k in enumerate(row)] for row in p],
                       axis=1).T @ (times * c[part]) / (10.0 ** n * factorial(n))
    return out, L


def negative_share(covariance, values):
    """The integral of the density where it is negative: the expansion is not a density by
    construction, and with more than a few per cent of this it describes no real motion."""
    if np.linalg.eigvalsh(covariance)[0] <= 0:
        return np.nan
    axis = np.linspace(-6, 6, 49)
    z = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    p = density(z, covariance, values)[0] * np.exp(-0.5 * (z**2).sum(1))
    return float(-p[p < 0].sum() / p.sum())
