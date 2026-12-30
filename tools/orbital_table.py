"""Makes aperiodic/orbitals.npz, the form factor of every subshell of the neutral atoms H to Xe, and
aperiodic/radial.npz, the radial functions R(r) themselves.

Non-relativistic Hartree-Fock for the average of the ground configuration: Slater's average
energy, minimised for orbitals expanded in Slater functions r^l exp(-zeta r) and integrated on a
logarithmic grid. Run `python tools/orbital_table.py`; it takes one to two minutes.
"""
from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

SYMBOLS = """H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se
Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe""".split()
ORDER = "1s2 2s2 2p6 3s2 3p6 4s2 3d10 4p6 5s2 4d10 5p6"
# ground configurations that do not follow the order: the last shells
EXCEPTIONS = {"Cr": "3d5 4s1", "Cu": "3d10 4s1", "Nb": "4d4 5s1", "Mo": "4d5 5s1",
              "Ru": "4d7 5s1", "Rh": "4d8 5s1", "Pd": "4d10 5s0", "Ag": "4d10 5s1"}
S_GRID = 6 * (np.arange(81) / 80) ** 1.7            # sin(theta)/lambda in 1/Angstrom
R_GRID = np.geomspace(0.002, 30, 260)               # bohr
BOHR = 0.529177210903


def configuration(symbol):
    """{'1s': 2, ...} of the neutral atom."""
    left, out = SYMBOLS.index(symbol) + 1, {}
    for name, most in re.findall(r"(\d[spd])(\d+)", ORDER):
        if left:
            out[name] = min(left, int(most))
            left -= out[name]
    for name, n in re.findall(r"(\d[spd])(\d+)", EXCEPTIONS.get(symbol, "")):
        out[name] = int(n)
    return {name: n for name, n in out.items() if n}


@lru_cache
def three_j2(a, k, b):
    """The square of the 3j symbol (a k b; 0 0 0): half the integral of P_a P_k P_b."""
    x, w = np.polynomial.legendre.leggauss(12)
    P = [np.polynomial.legendre.Legendre.basis(n)(x) for n in (a, k, b)]
    return float((w * P[0] * P[1] * P[2]).sum() / 2)


class RadialAtom:
    def __init__(self, Z, occupations, functions=22, points=3000):
        self.Z = Z
        self.shells = [(int(n[0]), "spd".index(n[1]), q) for n, q in occupations.items()]
        self.t = np.linspace(np.log(1e-5 / Z), np.log(60.0), points)
        self.r = np.exp(self.t)
        self.w = np.full(points, self.t[1] - self.t[0]) * self.r
        self.w[[0, -1]] /= 2
        self.B, self.h, self.start = {}, {}, {}
        for l in {s[1] for s in self.shells}:
            zeta = np.geomspace(0.25, 6.0 * Z, functions)[:, None]
            B = self.r ** (l + 1) * np.exp(-zeta * self.r)
            slope = ((l + 1) / self.r - zeta) * B
            norm = np.sqrt((B * B) @ self.w)[:, None]
            B, slope = B / norm, slope / norm
            size, V = np.linalg.eigh((B * self.w) @ B.T)
            V = V[:, size > 1e-9] / np.sqrt(size[size > 1e-9])
            B, slope = V.T @ B, V.T @ slope
            self.B[l] = B
            self.h[l] = ((slope * self.w) @ slope.T / 2
                         + (B * self.w * (l * (l + 1) / 2 / self.r ** 2 - Z / self.r)) @ B.T)

    def Y(self, k, density):
        """The potential of a density of multipole order k, for one or for many of them."""
        def running(f):
            step = (f[..., 1:] + f[..., :-1]) / 2 * (self.t[1] - self.t[0])
            return np.concatenate([np.zeros(f.shape[:-1] + (1,)), np.cumsum(step, axis=-1)], -1)
        inner = running(density * self.r ** (k + 1))
        outer = running(density * self.r ** -k)
        return inner / self.r ** (k + 1) + (outer[..., -1:] - outer) * self.r ** k

    def fock(self, a, P):
        """The operator of shell a in the basis, and its share of the energy."""
        _, la, qa = self.shells[a]
        B = self.B[la]
        V, X = np.zeros_like(self.r), np.zeros((len(B), len(B)))
        for b, (_, lb, qb) in enumerate(self.shells):
            direct = self.Y(0, P[b] ** 2)
            if a == b:
                V = V + (qa - 1) * direct
                for k in range(2, 2 * la + 1, 2):
                    c = (qa - 1) * (2 * la + 1) / (4 * la + 1) * three_j2(la, k, la)
                    V = V - c * self.Y(k, P[a] ** 2)
                continue
            V = V + qb * direct
            for k in range(abs(la - lb), la + lb + 1, 2):
                X -= qb / 2 * three_j2(la, k, lb) * (B * P[b] * self.w) @ self.Y(k, B * P[b]).T
        return self.h[la] + (B * V * self.w) @ B.T + (X + X.T) / 2

    def solve(self, tolerance=1e-9):
        C = []
        for n, l, _ in self.shells:                  # screened hydrogen to begin with
            e, v = np.linalg.eigh(self.h[l] + (self.B[l] * self.w * (self.Z - 1) / self.r
                                               * (1 - np.exp(-self.r * self.Z ** (1 / 3))))
                                  @ self.B[l].T)
            C.append(v[:, n - l - 1])
        last = 0.0
        for cycle in range(400):
            P = [c @ self.B[s[1]] for c, s in zip(C, self.shells)]
            energy, new = 0.0, []
            for a, (n, l, q) in enumerate(self.shells):
                F = self.fock(a, P)
                energy += q / 2 * (C[a] @ (F + self.h[l]) @ C[a])
                others = [C[b] for b, s in enumerate(self.shells) if s[1] == l and b != a]
                O = np.eye(len(F)) - sum((np.outer(c, c) for c in others), np.zeros_like(F))
                e, v = np.linalg.eigh(O @ F @ O + 1e6 * (np.eye(len(F)) - O))
                c = v[:, 0]
                new.append(c * np.sign(c @ C[a] or 1))
            mixed = [0.5 * a + 0.5 * b for a, b in zip(C, new)]
            for a, (_, l, _) in enumerate(self.shells):       # Gram-Schmidt, inner shells first
                for b in range(a):
                    if self.shells[b][1] == l:
                        mixed[a] = mixed[a] - (mixed[a] @ mixed[b]) * mixed[b]
                mixed[a] = mixed[a] / np.linalg.norm(mixed[a])
            change = max(abs(a - b).max() for a, b in zip(mixed, C))
            C = mixed
            if abs(energy - last) < tolerance * abs(energy) and change < 1e-6:
                break
            last = energy
        else:
            raise RuntimeError(f"Z = {self.Z}: no convergence")
        self.P = [c @ self.B[s[1]] for c, s in zip(C, self.shells)]
        self.energy = energy
        return self

    def slater(self, a, b, k):
        """F^k(a, b)."""
        return float((self.P[a] ** 2 * self.Y(k, self.P[b] ** 2)) @ self.w)

    def form_factors(self, stol=S_GRID):
        k = 4 * np.pi * np.asarray(stol)[:, None] * BOHR
        return [np.sinc(k * self.r / np.pi) @ (p ** 2 * self.w) for p in self.P]

    def radial(self, r=R_GRID):
        """R(r) of each shell, with the integral of R^2 r^2 equal to 1; bohr^-3/2."""
        from scipy.interpolate import CubicSpline
        inner = np.log(np.maximum(r, self.r[0]))
        return [CubicSpline(self.t, p / self.r)(inner) for p in self.P]


def main():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_one, SYMBOLS))
    for name, grid, k in (("orbitals", {"stol": S_GRID}, 0), ("radial", {"r": R_GRID}, 1)):
        out = Path(__file__).parents[1] / "aperiodic" / f"{name}.npz"
        np.savez_compressed(out, **grid, **{f"{s}_{n}": f.astype(np.float32)
                                            for s, shells in zip(SYMBOLS, rows)
                                            for n, f in shells[k].items()})
        print(f"{out}: {out.stat().st_size / 1024:.0f} kB")


def _one(symbol):
    shells = configuration(symbol)
    atom = RadialAtom(SYMBOLS.index(symbol) + 1, shells).solve()
    return dict(zip(shells, atom.form_factors())), dict(zip(shells, atom.radial()))


if __name__ == "__main__":
    sys.exit(main())
