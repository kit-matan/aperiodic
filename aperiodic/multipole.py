"""Aspherical atoms: the multipole model of Hansen and Coppens, Acta Cryst. A34 (1978) 909.

    rho(r) = rho_core(r) + Pv k^3 rho_val(k r)
             + sum_l k'^3 R_l(k' r) sum_m P_lm d_lm(r/|r|)
    f(h)   = f_core(h) + Pv f_val(h/k) + 4 pi sum_l i^l J_l(h/k') sum_m P_lm d_lm(h/|h|)

d_lm are real spherical harmonics in axes of the atom's own, x y z, normalised as densities: the
integral of |d_lm| is 2, and 1 for l = 0. 'P11+' goes with cos(phi), 'P11-' with sin(phi).
R_l = zeta^(n+3)/(n+2)! r^n exp(-zeta r) and J_l is its Bessel transform. zeta is in 1/bohr.

The core and the valence shell are the non-relativistic Hartree-Fock orbitals of the free atom
(orbitals.npz, made by tools/orbital_table.py). From Li on, what the tabulated scattering factor
of the neutral atom has beyond their sum is added to the core, so that a neutral spherical atom
scatters as it does without a multipole block. The densities in direct space (`density`, from
radial.npz) are the Hartree-Fock ones without that small remainder.
"""
from __future__ import annotations

import re
from functools import lru_cache
from math import factorial
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.special import gamma, hyp2f1, lpmv

from . import kernels

BOHR = 0.529177210903
KEYS = {"valence", "Pv", "kappa", "kappa1", "deformation", "axes", "symmetry", "P", "lmax"}
MOMENTS = [(l, m, sign) for l in range(5) for m in range(l + 1) for sign in ("+-" if m else " ")]
NAMES = [f"P{l}{m}{sign}".strip() for l, m, sign in MOMENTS]


# Angular functions -----------------------------------------------------------------------
@lru_cache
def _norm(l, m):
    """1 / the integral of |P_l^m cos(m phi)|, times 2 (1 for l = 0)."""
    x, w = np.polynomial.legendre.leggauss(40)
    fine = np.linspace(-1, 1, 4001)
    f = lpmv(m, l, fine)
    turn = np.flatnonzero(np.sign(f[1:-1]) != np.sign(f[2:])) + 1
    ends = [-1.0, *(fine[k] - f[k] * (fine[k + 1] - fine[k]) / (f[k + 1] - f[k]) for k in turn), 1.0]
    size = sum(abs((w * lpmv(m, l, a + (b - a) * (x + 1) / 2)).sum()) * (b - a) / 2
               for a, b in zip(ends, ends[1:]))
    return (2 if l else 1) / (size * (4 if m else 2 * np.pi))


def angular(directions, lmax):
    """d_lm of unit vectors (n, 3), one column for each of NAMES up to lmax."""
    x, y, z = np.asarray(directions, float).T
    phi, out = np.arctan2(y, x), []
    for l, m, sign in MOMENTS[:(lmax + 1) ** 2]:
        f = (-1) ** m * _norm(l, m) * lpmv(m, l, np.clip(z, -1, 1))
        out.append(f * (np.sin(m * phi) if sign == "-" else np.cos(m * phi)))
    return np.stack(out, axis=1)


@lru_cache
def _sphere(lmax):
    """Directions enough to tell the functions apart, and the inverse of their values."""
    k = np.arange(120) + 0.5
    z, phi = 1 - 2 * k / 120, np.pi * (1 + 5 ** 0.5) * k
    v = np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], axis=1)
    return v, np.linalg.pinv(angular(v, lmax))


def rotation(R, lmax):
    """D with P' = D P for the density turned by R (which may be improper)."""
    v, inverse = _sphere(lmax)
    return inverse @ angular(v @ np.asarray(R, float), lmax)


def _about(axis, order, improper=False):
    a, c, s = np.asarray(axis, float), np.cos(2 * np.pi / order), np.sin(2 * np.pi / order)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = c * np.eye(3) + s * K + (1 - c) * np.outer(a, a)
    return -R if improper else R


def _generators():
    # 'cyl': up to l = 4 a fivefold axis leaves what any rotation about it does
    x, y, z, d = (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)

    def turn(n):
        return _about(z, n)

    def bar(n):
        return _about(z, n, True)
    i, two, tx = -np.eye(3), turn(2), _about(x, 2)
    mz, mx = _about(z, 2, True), _about(x, 2, True)
    my = _about(y, 2, True)
    return {"1": [], "-1": [i], "2": [two], "m": [mz], "2/m": [two, i], "222": [two, tx],
           "mm2": [two, mx], "mmm": [two, tx, i], "cyl": [turn(5), my],
           "3": [turn(3)], "-3": [turn(3), i], "32": [turn(3), tx], "3m": [turn(3), my],
           "-3m": [turn(3), tx, i], "-6": [bar(6)], "-6m2": [bar(6), my], "-62m": [bar(6), tx],
           "4": [turn(4)], "-4": [bar(4)], "4/m": [turn(4), i], "422": [turn(4), tx],
           "4mm": [turn(4), mx], "-42m": [bar(4), tx], "4/mmm": [turn(4), tx, i],
           "6": [turn(6)], "6/m": [turn(6), i], "622": [turn(6), tx], "6mm": [turn(6), my],
           "6/mmm": [turn(6), tx, i], "23": [two, _about(d, 3)], "m-3": [two, _about(d, 3), i],
           "432": [turn(4), _about(d, 3)], "-43m": [bar(4), _about(d, 3)],
           "m-3m": [turn(4), _about(d, 3), i]}


GENERATORS = _generators()


@lru_cache
def projector(symbol, lmax):
    """Onto the populations that a point group in the local axes allows."""
    if symbol not in GENERATORS:
        raise ValueError(f"unknown point group '{symbol}' ({', '.join(GENERATORS)})")
    group = [np.eye(3)]
    for g in group:                          # grows while it is read
        for h in GENERATORS[symbol]:
            if not any(np.allclose(h @ g, k, atol=1e-6) for k in group):
                group.append(h @ g)
    P = np.mean([rotation(g, lmax) for g in group], axis=0)
    P[abs(P) < 1e-9] = 0
    return P


# Radial functions ------------------------------------------------------------------------
@lru_cache
def _table():
    with np.load(Path(__file__).with_name("orbitals.npz")) as z:
        return {k: z[k].astype(float) for k in z.files}


def orbitals(symbol):
    """{'1s': form factor on the grid, ...} of the free atom."""
    out = {k.partition("_")[2]: v for k, v in _table().items() if k.startswith(symbol + "_")}
    if not out:
        raise ValueError(f"no orbitals for '{symbol}' (H to Xe)")
    return out


ORDER = {"1s": 2, "2s": 2, "2p": 6, "3s": 2, "3p": 6, "4s": 2, "3d": 10, "4p": 6, "5s": 2,
         "4d": 10, "5p": 6}
UNUSUAL = {"Cr": {"3d": 5, "4s": 1}, "Cu": {"3d": 10, "4s": 1}, "Nb": {"4d": 4, "5s": 1},
           "Mo": {"4d": 5, "5s": 1}, "Ru": {"4d": 7, "5s": 1}, "Rh": {"4d": 8, "5s": 1},
           "Pd": {"4d": 10, "5s": 0}, "Ag": {"4d": 10, "5s": 1}}


@lru_cache
def configuration(symbol):
    """Occupancies of the subshells of the free atom, as tools/orbital_table.py has them."""
    import gemmi
    left, out = gemmi.Element(symbol).atomic_number, {}
    for shell, most in ORDER.items():
        out[shell] = min(left, most)
        left -= out[shell]
    out.update(UNUSUAL.get(symbol, {}))
    return {k: n for k, n in out.items() if n}


@lru_cache
def _radial(symbol):
    """{'1s': R(ln r)} of the free atom, in bohr^-3/2, and the ends of the table."""
    with np.load(Path(__file__).with_name("radial.npz")) as z:
        r = z["r"]
        found = {k.partition("_")[2]: make_interp_spline(np.log(r), z[k].astype(float), 5)
                 for k in z.files if k.startswith(symbol + "_")}
    if not found:
        raise ValueError(f"no orbitals for '{symbol}' (H to Xe)")
    return found, r[0], r[-1]


@lru_cache
def _pieces(symbol):
    """The functions of `_radial` as rust/src/shells.rs wants them: (their names, the polynomials
    on each step of the table, its first ln r, the step, its last r)."""
    functions, first, last = _radial(symbol)
    with np.load(Path(__file__).with_name("radial.npz")) as z:
        x = np.log(z["r"])
    powers = np.stack([np.stack([f.derivative(k)(x[:-1]) if k else f(x[:-1])
                                 for f in functions.values()], axis=1) / factorial(k)
                       for k in range(5, -1, -1)], axis=2)
    return list(functions), np.ascontiguousarray(powers), x[0], (x[-1] - x[0]) / (len(x) - 1), last


def _compiled(symbol, occupation, out, **where):
    names, pieces, first, step, last = _pieces(symbol)
    count = np.array([occupation.get(k, 0) for k in names], float)
    kernels.loops.shell_density(pieces, count, first, step, last, out, **where)
    return out


def shell_density(symbol, occupation, r):
    """Of n electrons in each subshell of {'2p': n}, at the distances r; all in bohr."""
    if kernels.loops is not None and np.ndim(r) == 1:
        return _compiled(symbol, occupation, np.empty(len(r)), r=np.ascontiguousarray(r, float))
    functions, first, last = _radial(symbol)
    x, out = np.log(np.clip(r, first, last)), np.zeros_like(r)
    for shell, n in occupation.items():
        if n:
            out += n * functions[shell](x) ** 2
    return np.where(r < last, out, 0.0) / (4 * np.pi)


def atoms_density(symbol, places, reach, X):
    """Of free atoms at `places`, at the points X in reach of each, in e/A^3 and A."""
    if kernels.loops is not None:
        return _compiled(symbol, configuration(symbol), np.empty(len(X)), atoms=(
            np.ascontiguousarray(X, float), np.ascontiguousarray(places, float), reach,
            BOHR)) / BOHR**3
    d = np.linalg.norm(X[:, None] - places, axis=2)
    n, m = np.nonzero(d < reach)
    return np.bincount(n, shell_density(symbol, configuration(symbol), d[n, m] / BOHR) / BOHR**3,
                       len(X))


def slater(k, l, n, zeta):
    """J_l(k) of zeta^(n+3)/(n+2)! r^n exp(-zeta r), and dJ/dk; k in 1/bohr."""
    a, b, c = (l + n + 3) / 2, (l + n + 4) / 2, l + 1.5
    front = np.sqrt(np.pi) * gamma(l + n + 3) / (2 ** (l + 1) * gamma(c) * factorial(n + 2)) / zeta**l
    t = -(k / zeta) ** 2
    F, slope = hyp2f1(a, b, c, t), a * b / c * hyp2f1(a + 1, b + 1, c + 1, t)
    power = k ** l
    return front * power * F, front * ((l * k ** (l - 1) * F if l else 0)
                                       - power * slope * 2 * k / zeta**2)


class Multipole:
    """The multipole block of one atom.

    valence      the subshells that Pv fills, {2s: 2, 2p: 2}, or {n: 0, zeta: 2.3} for one
                 Slater density; the outermost shells if left out
    Pv, kappa    electrons in it, and its contraction
    kappa1       that of the deformation functions
    deformation  {n: [..], zeta: ..}: powers of r for l = 0, 1, ..., and one exponent or a list
    P            {'11+': 0.05, ...}; what is not given up to `lmax` is 0
    axes         two of x, y, z with an atom (or a point [x, y, z]) each: the first points there,
                 the second lies in the plane of both
    symmetry     point group in these axes; 'cyl' for a bond along z
    """

    def __init__(self, atom, valence=None, Pv=None, kappa=1.0, kappa1=1.0, deformation=None,
                 axes=None, symmetry="1", P=None, lmax=None):
        import gemmi
        self.where = f"{atom.label}, multipole"
        self.symbol = re.match(r"[A-Za-z]{1,2}", atom.element).group(0)
        if re.search(r"[+-]", atom.element):
            raise ValueError(f"{self.where}: give the neutral element; Pv tells the charge")
        self.Z = gemmi.Element(self.symbol).atomic_number
        free = configuration(self.symbol)
        orbitals(self.symbol)
        self.valence = valence = dict(valence or self._outer(free))
        self.radial = set(valence) == {"n", "zeta"}
        if self.radial:
            if self.Z > 2:
                raise ValueError(f"{self.where}: a Slater density for the valence is for H and He")
            electrons = float(self.Z)
        elif not valence or set(valence) - set(free):
            raise ValueError(f"{self.where}: {self.symbol} has the shells {' '.join(free)}")
        else:
            electrons = float(sum(valence.values()))
            if any(not 0 < n <= free[k] for k, n in valence.items()):
                raise ValueError(f"{self.where}: more electrons in a shell than {self.symbol} has")
        self.electrons = electrons                    # of the neutral atom
        self.Pv, self.kappa, self.kappa1 = float(electrons if Pv is None else Pv), kappa, kappa1
        P = {str(k): v for k, v in (P or {}).items()}
        unknown = {k for k in P if f"P{k}" not in NAMES}
        if unknown:
            raise ValueError(f"{self.where}: no population {', '.join(sorted(unknown))}; they are "
                             "called 00, 10, 11+, 11-, 20...")
        if lmax is None and P:
            lmax = max(int(k[0]) for k in P)
        if lmax is not None and lmax not in range(5):
            raise ValueError(f"{self.where}: lmax is 0 to 4")
        self.lmax = -1 if lmax is None else int(lmax)
        count = (self.lmax + 1) ** 2
        if any(NAMES.index(f"P{k}") >= count for k in P):
            raise ValueError(f"{self.where}: a population beyond lmax")
        self.P = np.array([float(P.get(n[1:], 0.0)) for n in NAMES[:count]])
        self.symmetry, self.axes, self.frame = str(symmetry), axes, np.eye(3)
        if self.lmax < 0:
            if axes or deformation or self.symmetry != "1":
                raise ValueError(f"{self.where}: axes, symmetry and deformation need P or lmax")
            return
        projector(self.symmetry, self.lmax)
        if self.lmax > 0 and (not isinstance(axes, dict) or len(axes) != 2
                              or set(axes) - set("xyz")):
            raise ValueError(f"{self.where}: 'axes' gives two of x, y and z, as {{x: C2, y: C3}}")
        block = dict(deformation or {})
        if set(block) != {"n", "zeta"}:
            raise ValueError(f"{self.where}: 'deformation' needs n and zeta")
        self.n = [int(v) for v in block["n"]]
        self.zeta = [float(v) for v in (block["zeta"] if np.ndim(block["zeta"])
                                        else [block["zeta"]] * len(self.n))]
        if min(len(self.n), len(self.zeta)) <= self.lmax or min(self.zeta) <= 0:
            raise ValueError(f"{self.where}: n and zeta are needed for each l up to {self.lmax}")
        if any(n < l for l, n in enumerate(self.n[:self.lmax + 1])):
            raise ValueError(f"{self.where}: n must be at least l")

    @staticmethod
    def _outer(free):
        """The shells filled after the last noble gas, without a full d shell below p."""
        top = max(int(k[0]) for k in free)
        keep = {k: n for k, n in free.items() if int(k[0]) == top}
        below = f"{top - 1}d"
        if 0 < free.get(below, 0) and f"{top}p" not in keep:
            keep[below] = free[below]
        return keep or free

    @property
    def names(self):
        return ["Pv", "kappa", *(["kappa1", *NAMES[:len(self.P)]] if len(self.P) else [])]

    def get(self):
        return [self.Pv, self.kappa, *([self.kappa1, *self.P] if len(self.P) else [])]

    def set(self, p):
        self.Pv, self.kappa = float(p[0]), float(p[1])
        if len(self.P):
            self.kappa1, self.P = float(p[2]), np.array(p[3:], float)

    @property
    def charge(self):
        """Of the atom, in electrons lost."""
        return self.electrons - self.Pv - (self.P[0] if len(self.P) else 0)

    # Local axes
    def orient(self, structure, i):
        """Put the axes along the present positions; rows of `frame` are x, y, z."""
        if not self.axes or self.lmax < 1:
            return
        from .riding import parse_atom
        v, frame = [], structure.frame(structure.atoms[i])
        for target in self.axes.values():
            if isinstance(target, (list, tuple)):
                point = np.asarray(target, float)
            else:
                k, op, n = parse_atom(structure, target)
                structure.alone([i, k], self.where)
                op = frame.group.operations[op]
                point = op.R3 @ structure.atoms[k].x + op.v[:3] + n
            v.append((point - structure.atoms[i].x) @ frame.cell.direct)
        first = v[0] / max(np.linalg.norm(v[0]), 1e-12)
        second = v[1] - (v[1] @ first) * first
        if np.linalg.norm(v[0]) < 0.1 or np.linalg.norm(second) < 0.02 * np.linalg.norm(v[1]):
            raise ValueError(f"{self.where}: the axes need two directions apart from each other")
        a, b = ("xyz".index(k) for k in self.axes)
        F = np.zeros((3, 3))
        F[a], F[b] = first, second / np.linalg.norm(second)
        c = 3 - a - b
        F[c] = np.cross(F[(c + 1) % 3], F[(c + 2) % 3])
        self.frame = F

    def image(self, p, R):
        """The parameters `p` of this block after the Cartesian map R of the atom onto itself."""
        p = np.array(p, float)
        if len(self.P):
            p[3:] = rotation(self.frame @ R @ self.frame.T, self.lmax) @ p[3:]
        return p

    def allowed(self):
        """Rows r with r . parameters = 0: what the local symmetry forbids."""
        n = len(self.names)
        out = np.zeros((len(self.P), n))
        if len(self.P):
            out[:, 3:] = np.eye(len(self.P)) - projector(self.symmetry, self.lmax)
        return out[abs(out).max(axis=1) > 1e-9] if len(out) else out

    def symmetrise(self):
        if len(self.P):
            before, self.P = self.P, projector(self.symmetry, self.lmax) @ self.P
            return abs(self.P - before).max()
        return 0.0

    # Direct space
    def density(self, vectors):
        """Electrons per A^3 of the atom at rest, at Cartesian vectors (n, 3) from it, in A."""
        r = np.linalg.norm(vectors, axis=1)
        s = r / BOHR
        if self.radial:
            n, zeta = self.valence["n"], self.valence["zeta"]
            t = self.kappa * s
            out = self.Pv * self.kappa**3 * zeta ** (n + 3) / factorial(n + 2) / (4 * np.pi) \
                * t**n * np.exp(-zeta * t)
        else:
            core = {k: n - self.valence.get(k, 0) for k, n in configuration(self.symbol).items()}
            out = shell_density(self.symbol, core, s) + self.Pv / self.electrons * self.kappa**3 \
                * shell_density(self.symbol, self.valence, self.kappa * s)
        if len(self.P):
            away = np.divide(vectors, r[:, None], out=np.tile([0, 0, 1.0], (len(r), 1)),
                             where=r[:, None] > 1e-12)
            d, t = angular(away @ self.frame.T, self.lmax), self.kappa1 * s
            for k, (l, _, _) in enumerate(MOMENTS[:len(self.P)]):
                n, zeta = self.n[l], self.zeta[l]
                out = out + self.P[k] * d[:, k] * self.kappa1**3 * zeta ** (n + 3) \
                    / factorial(n + 2) * t**n * np.exp(-zeta * t)
        return out / BOHR**3

    # Scattering
    def radial_parts(self, stol):
        """What depends on |h| only: core, valence with its slopes, and the J_l."""
        table = _table()["stol"]
        if max(stol, default=0) > table[-1] * min(self.kappa, 1):
            raise ValueError(f"{self.where}: sin(theta)/lambda above {table[-1]:g} 1/A")
        shells, free = orbitals(self.symbol), configuration(self.symbol)
        core = np.zeros_like(table)
        for name, n in free.items():
            core = core + (n - (0 if self.radial else self.valence.get(name, 0))) * shells[name]
        core = CubicSpline(table, core)(stol) if not self.radial else np.zeros_like(stol)
        if self.Z > 2:
            from .scattering import scattering_factor
            whole = sum(n * shells[name] for name, n in free.items())
            core = core + (scattering_factor(self.symbol, stol).real
                           - CubicSpline(table, whole)(stol))
        k = 4 * np.pi * np.asarray(stol, float) * BOHR
        if self.radial:
            f, slope = slater(k / self.kappa, 0, self.valence["n"], self.valence["zeta"])
            slope = slope * 4 * np.pi * BOHR
        else:
            total = sum(self.valence.values())
            curve = CubicSpline(table, sum(n * shells[s] for s, n in self.valence.items()) / total)
            f, slope = curve(stol / self.kappa), curve(stol / self.kappa, 1)
        J = [slater(k / self.kappa1, l, self.n[l], self.zeta[l]) for l in range(self.lmax + 1)]
        dJ = [-s * k / self.kappa1**2 for _, s in J]
        return core, f, -self.Pv * slope * stol / self.kappa**2, [j for j, _ in J], dJ

    def factor(self, radial, cartesian, derivatives=False):
        """f without dispersion for Cartesian scattering vectors, and its derivatives."""
        core, val, by_kappa, J, dJ = radial
        f = (core + self.Pv * val).astype(complex)
        columns = [val, by_kappa]
        if len(self.P):
            local = cartesian @ self.frame.T
            size = np.linalg.norm(local, axis=1, keepdims=True)
            d = angular(np.divide(local, size, out=np.tile([0, 0, 1.0], (len(local), 1)),
                                  where=size > 1e-12), self.lmax)
            ls = np.array([l for l, _, _ in MOMENTS[:len(self.P)]])
            front = 4 * np.pi * 1j ** ls * d
            basis = front * np.stack(J, axis=1)[:, ls]
            f = f + basis @ self.P
            if derivatives:
                columns += [(front * np.stack(dJ, axis=1)[:, ls]) @ self.P, *basis.T]
        return f, np.stack(columns, axis=1).astype(complex) if derivatives else None
