"""Molecules that spin: the atoms that they carry round, as density on a sphere.

    rho(r) = N delta(r - R) / (4 pi R^2) [1 + sum K_lm y_lm(r/|r|)]
    f(h)   = N f(|h|) [j_0(2 pi |h| R) + sum i^l j_l(2 pi |h| R) K_lm y_lm(h/|h|)]

y_lm are real spherical harmonics in Cartesian axes of the crystal (x along a, z along c*), whose
square is 1 on average over the sphere: K_lm = 0.5 means that the density goes up and down by
about half of its mean. 'K4_4+' goes with cos(4 phi), 'K4_4-' with sin(4 phi). The site symmetry
ties and forbids them as it does the coordinates; l = 1 is there only without an inversion.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import gammaln, lpmv, spherical_jn

KEYS = {"atoms", "radius", "lmax", "K"}
HIGHEST = 16


def moments(lmax):
    return [(l, m, s) for l in range(1, lmax + 1) for m in range(l + 1)
            for s in ("+-" if m else " ")]


def harmonics(directions, lmax):
    """y_lm of unit vectors (n, 3), one column for each of `moments`."""
    x, y, z = np.asarray(directions, float).T
    phi, z, out = np.arctan2(y, x), np.clip(z, -1, 1), []
    for l, m, sign in moments(lmax):
        size = np.sqrt((2 * l + 1) * (2 if m else 1)
                       * np.exp(gammaln(l - m + 1) - gammaln(l + m + 1)))
        out.append((-1) ** m * size * lpmv(m, l, z)
                   * (np.sin(m * phi) if sign == "-" else np.cos(m * phi)))
    return np.stack(out, axis=1) if out else np.zeros((len(z), 0))


@lru_cache
def _sphere(lmax):
    """Directions over which products of two of the functions average exactly, and what takes the
    values of a density there to its coefficients."""
    z, w = np.polynomial.legendre.leggauss(lmax + 1)
    phi = 2 * np.pi * np.arange(2 * lmax + 2) / (2 * lmax + 2)
    s = np.sqrt(1 - z**2)[:, None]
    v = np.stack([s * np.cos(phi), s * np.sin(phi), z[:, None] + 0 * phi], axis=-1).reshape(-1, 3)
    return v, harmonics(v, lmax).T * np.repeat(w / 2 / len(phi), len(phi))


@lru_cache(maxsize=1024)
def _rotation(R, lmax):
    v, inverse = _sphere(lmax)
    return inverse @ harmonics(v @ np.frombuffer(R).reshape(3, 3), lmax)


def rotation(R, lmax):
    """D with K' = D K for the density turned by R (which may be improper)."""
    return _rotation((np.round(R, 12) + 0.0).tobytes(), lmax)


class Shell:
    """The `shell` of an atom: what makes its form factor that of all the atoms on the sphere."""

    def __init__(self, atom, atoms=None, radius=None, lmax=None, K=None):
        where = f"{atom.label}, shell"
        for name, value in (("atoms", atoms), ("radius", radius)):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{where}: '{name}' is a number above zero")
        given = {str(k): float(v) for k, v in (K or {}).items()}
        try:
            most = max((int(k.split("_")[0]) for k in given), default=0)
        except ValueError:
            raise ValueError(f"{where}: K is written {{'4_0': 0.3, '4_4+': 0.2}}") from None
        self.lmax = most if lmax is None else lmax
        if not isinstance(self.lmax, int) or not most <= self.lmax <= HIGHEST:
            raise ValueError(f"{where}: lmax is a whole number, up to {HIGHEST} and not below "
                             "those of K")
        self.moments = moments(self.lmax)
        keys = [f"{l}_{m}{s}".strip() for l, m, s in self.moments]
        if set(given) - set(keys):
            raise ValueError(f"{where}: there is no K{sorted(set(given) - set(keys))[0]}; they "
                             "are written '4_0', '4_4+', '4_4-', from l = 1 on")
        self.atoms, self.radius = float(atoms), float(radius)
        self.K = np.array([given.get(k, 0.0) for k in keys])
        self.names = ["radius", *("K" + k for k in keys)]

    # The parameters -------------------------------------------------------------------
    def get(self):
        return np.array([self.radius, *self.K])

    def set(self, p):
        self.radius, self.K = float(p[0]), np.array(p[1:], float)

    def image(self, p, R):
        """The parameters `p` of the block after the Cartesian map R of the atom onto itself."""
        p = np.array(p, float)
        if self.lmax:
            p[1:] = rotation(R, self.lmax) @ p[1:]
        return p

    # Direct space ---------------------------------------------------------------------
    def density(self, directions):
        """The density on the sphere over its mean, along unit vectors in Cartesian axes."""
        return 1 + harmonics(directions, self.lmax) @ self.K

    def extremes(self, cell):
        """(density, direction) of the least and of the most dense direction [uvw] of the crystal
        with small numbers, and the share of the sphere where the density is negative."""
        n = range(-3, 4)
        uvw = np.array([(u, v, w) for u in n for v in n for w in n
                        if np.gcd.reduce([u, v, w]) == 1])
        # of equal ones the simplest, and that with positive numbers
        uvw = uvw[np.lexsort((-uvw.sum(1), abs(uvw).sum(1)))]
        v = uvw @ cell.direct
        value = np.round(self.density(v / np.linalg.norm(v, axis=1)[:, None]), 6)
        ends = [(float(value[k]), uvw[k].tolist()) for k in (value.argmin(), value.argmax())]
        z, w = np.polynomial.legendre.leggauss(60)
        phi = 2 * np.pi * np.arange(120) / 120
        s = np.sqrt(1 - z**2)[:, None]
        grid = np.stack([s * np.cos(phi), s * np.sin(phi), z[:, None] + 0 * phi], axis=-1)
        below = (self.density(grid.reshape(-1, 3)) < 0).reshape(60, 120).mean(1) @ w / 2
        return *ends, float(below)

    # Scattering -----------------------------------------------------------------------
    def factor(self, q, derivatives=False):
        """What multiplies the factor of one atom, for Cartesian h (|h| = 1/d), and its
        derivatives by the parameters."""
        size = np.linalg.norm(q, axis=1)
        t = 2 * np.pi * size * self.radius
        ls = np.arange(self.lmax + 1)[:, None]
        j = spherical_jn(ls, t)
        y = harmonics(np.divide(q, size[:, None], out=np.tile([0, 0, 1.0], (len(q), 1)),
                                where=size[:, None] > 1e-12), self.lmax)
        of = np.array([l for l, _, _ in self.moments], int)
        y = self.atoms * 1j ** of * y
        by_K = y * j[of].T
        f = self.atoms * j[0] + by_K @ self.K
        if not derivatives:
            return f, None
        slope = spherical_jn(ls, t, derivative=True) * 2 * np.pi * size
        return f, np.column_stack([self.atoms * slope[0] + (y * slope[of].T) @ self.K, by_K])
