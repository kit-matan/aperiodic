"""The static charge density in direct space and its critical points.

The density is the sum of the atoms of the model at rest: those with a `multipole` block as it
says, the others as free neutral atoms. Where its gradient vanishes it has a critical point, named
by the signs of the curvatures lambda1 <= lambda2 <= lambda3 of the Hessian:

    (3,-1)  bond      two negative: between two atoms that a line of maximum density joins
    (3,+1)  ring      one negative
    (3,+3)  cage      none negative: a minimum
    (3,-3)  maximum   away from the nuclei these are rare

A nucleus counts as a maximum. In a crystal the numbers in the cell obey
nuclei - bonds + rings - cages = 0 (Morse). At a bond point the ellipticity is
lambda1/lambda2 - 1, and the energy densities follow Abramov, Acta Cryst. A53 (1997) 264:
G = 3/10 (3 pi^2)^(2/3) rho^(5/3) + (Laplacian)/6 and V = (Laplacian)/4 - 2 G, in atomic units.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .geometry import element, images, translations
from .multipole import BOHR, atoms_density, configuration, shell_density

REACH = 7.0                          # Angstrom: what an atom further away adds is left out
H = 2e-3                             # Angstrom: step of the numerical derivatives
CORE = 0.12                          # Angstrom: closer to a nucleus nothing is searched
SAME = 0.02
KINDS = {3: "maximum", 2: "bond", 1: "ring", 0: "cage"}


class StaticDensity:
    """Electrons per A^3 at Cartesian points."""

    def __init__(self, structure):
        st = self.structure = structure
        if st.group.modulated or st.subsystems:
            raise ValueError("critical points are for ordinary crystal structures")
        if st.radiation != "xray":
            raise ValueError("critical points are of the electron density: the model needs "
                             "'radiation: xray'")
        if any(a.shell for a in st.atoms):
            raise ValueError("critical points: atoms on a shell are not supported")
        self.atoms = []
        shifts = translations(st.cell, REACH)
        found = images(st)
        x = np.array([m.x for m in found])
        # every atom within reach of a point of the cell
        points = np.array([m.x - np.floor(m.x) for m in found])
        shape = np.linalg.inv(st.cell.direct)
        away = REACH * np.linalg.norm(shape, axis=0)       # in fractions of each axis
        self.x, self.of, self.op, self.shift = [], [], [], []
        for k, m in enumerate(found):
            y = points[k] + shifts
            keep = ((y > -away) & (y < 1 + away)).all(axis=1)
            self.x.append(y[keep])
            self.of += [m.atom] * keep.sum()
            self.op += [m.op] * keep.sum()
            self.shift.append(y[keep] - x[k])
        self.x = np.concatenate(self.x)
        self.shift = np.round(np.concatenate(self.shift)).astype(int)
        self.of, self.op = np.array(self.of), np.array(self.op)
        self.places = self.x @ st.cell.direct
        self.symbols = [re.match(r"[A-Za-z]{1,2}", a.element).group(0) for a in st.atoms]
        for i, a in enumerate(st.atoms):
            if a.multipole:
                a.multipole.orient(st, i)
            else:
                configuration(self.symbols[i]), shell_density(self.symbols[i], {}, np.ones(1))
        self.turn = [st.cell.cartesian_rotation(op.R3) for op in st.group.operations]

    def reduced(self, X):
        """The same points in the cell at the origin."""
        x = X @ self.structure.cell.reciprocal.T
        return (x - np.floor(x)) @ self.structure.cell.direct

    def __call__(self, X):
        X = np.asarray(X, float)
        out = np.zeros(X.shape[:-1])
        flat = X.reshape(-1, 3)
        for start in range(0, len(flat), 4000):
            out.reshape(-1)[start:start + 4000] = self._some(self.reduced(flat[start:start + 4000]))
        return out

    def _some(self, X):
        out = np.zeros(len(X))
        for i, a in enumerate(self.structure.atoms):
            of = np.flatnonzero(self.of == i)
            if not a.multipole:
                out += a.occ * atoms_density(self.symbols[i], self.places[of], REACH, X)
                continue
            d = np.linalg.norm(X[:, None] - self.places[of], axis=2)
            n, m = np.nonzero(d < REACH)
            value, v = np.empty(len(n)), X[n] - self.places[of[m]]
            for op in np.unique(self.op[of]):
                rows = self.op[of][m] == op
                value[rows] = a.multipole.density(v[rows] @ self.turn[op])
            out += a.occ * np.bincount(n, value, len(X))
        return out

    def derivatives(self, X, hessian=True):
        """Density, gradient and Hessian (e/A^3, /A^4, /A^5), by central differences."""
        X, unit = np.atleast_2d(np.asarray(X, float)), H * np.eye(3)
        steps = [np.zeros(3), *unit, *-unit]
        pairs = [(0, 1), (0, 2), (1, 2)]
        if hessian:
            steps += [p * unit[i] + q * unit[j] for i, j in pairs
                      for p, q in ((1, 1), (-1, -1), (1, -1), (-1, 1))]
        f = self(X[:, None] + np.array(steps))
        g = (f[:, 1:4] - f[:, 4:7]) / (2 * H)
        if not hessian:
            return f[:, 0], g
        h = np.empty((len(X), 3, 3))
        for i in range(3):
            h[:, i, i] = (f[:, 1 + i] + f[:, 4 + i] - 2 * f[:, 0]) / H**2
        for k, (i, j) in enumerate(pairs):
            a = f[:, 7 + 4 * k:11 + 4 * k]
            h[:, i, j] = h[:, j, i] = (a[:, 0] + a[:, 1] - a[:, 2] - a[:, 3]) / (4 * H**2)
        return f[:, 0], g, h

    def nearest(self, X):
        """For each point the number of the nearest nucleus among `places`, its distance, and the
        lattice shift between the point and the cell in which that was found."""
        x = np.atleast_2d(X) @ self.structure.cell.reciprocal.T
        cell = np.floor(x)
        d = np.linalg.norm(((x - cell) @ self.structure.cell.direct)[:, None] - self.places, axis=2)
        k = d.argmin(axis=1)
        return k, d[np.arange(len(d)), k], cell.astype(int)

    def name(self, k, cell):
        """An atom as `place` of the command line reads it, C1:-x,y+1/2,-z."""
        import gemmi
        op = self.structure.group.operations[self.op[k]]
        shift = op.v[:3] + self.shift[k] + cell
        label = self.structure.atoms[self.of[k]].label
        if (op.R3 == np.eye(3)).all() and abs(shift).max() < 1e-6:
            return label
        code = gemmi.Op()
        code.rot = (np.asarray(op.R3, int) * gemmi.Op.DEN).tolist()
        code.tran = np.round(shift * gemmi.Op.DEN).astype(int).tolist()
        return f"{label}:{code.triplet()}"


@dataclass
class CriticalPoint:
    x: np.ndarray                    # fractional
    kind: str
    rho: float                       # e/A^3
    curvatures: np.ndarray           # e/A^5, rising
    multiplicity: int                # in the cell
    atoms: tuple = ()                # of a bond, as names
    distances: tuple = ()            # from the point to each of them, A
    path: float | None = None        # length of the bond path, A
    separation: float | None = None

    @property
    def laplacian(self):
        return float(self.curvatures.sum())

    @property
    def ellipticity(self):
        return float(self.curvatures[0] / self.curvatures[1] - 1)

    @property
    def energies(self):
        """Kinetic and potential energy density, hartree/bohr^3."""
        rho, laplacian = self.rho * BOHR**3, self.laplacian * BOHR**5
        G = 0.3 * (3 * np.pi**2) ** (2 / 3) * rho ** (5 / 3) + laplacian / 6
        return G, laplacian / 4 - 2 * G


def critical_points(structure, everything=False):
    """Bond points between atoms not further apart than their van der Waals radii allow; or
    `everything` in the cell, from a grid of starting points."""
    rho = StaticDensity(structure)
    start = _grid(rho) if everything else _between(rho)
    X = _newton(rho, start)
    found = _different(rho, X)
    out = []
    values = rho.derivatives(X[found]) if len(found) else ((), (), ())
    for k, f, _, h in zip(found, *values):
        value, vector = np.linalg.eigh(h)
        out.append((X[k], f, value, vector))
    bonds = [p for p in out if (p[2] < 0).sum() == 2]
    ends = _paths(rho, bonds) if bonds else []
    result = []
    for p in out:
        if everything or (p[2] < 0).sum() == 2:
            result.append(_describe(rho, p, ends[next(i for i, b in enumerate(bonds) if b is p)]
                                    if (p[2] < 0).sum() == 2 else None))
    order = {"bond": 0, "ring": 1, "cage": 2, "maximum": 3}
    return sorted(result, key=lambda p: (order[p.kind], -p.rho))


def morse(structure, points):
    """nuclei - bonds + rings - cages in the cell, 0 if every point was found."""
    sign = {"maximum": 1, "bond": -1, "ring": 1, "cage": -1}
    return len(images(structure)) + sum(sign[p.kind] * p.multiplicity for p in points)


def _between(rho):
    """The lowest density on the line between each atom of the asymmetric unit and its
    neighbours."""
    st, out = rho.structure, []
    radius = np.array([element(a).vdw_r for a in st.atoms])
    s = np.linspace(0.12, 0.88, 39)[:, None]
    for i, a in enumerate(st.atoms):
        here = (a.x - np.floor(a.x)) @ st.cell.direct
        v = rho.places - here
        d = np.linalg.norm(v, axis=1)
        for k in np.flatnonzero((d > 0.5) & (d < radius[i] + radius[rho.of] + 0.2)):
            line = here + s * v[k]
            out.append(line[rho(line).argmin()])
    return np.array(out).reshape(-1, 3)


def _grid(rho, step=0.45):
    st = rho.structure
    n = np.ceil(st.cell.lengths / step).astype(int)
    x = np.stack(np.meshgrid(*[(np.arange(k) + 0.31) / k for k in n], indexing="ij"),
                 axis=-1).reshape(-1, 3)
    # one of each set of equivalent points is enough: the one of the lowest number
    best = np.arange(len(x))
    for op in st.group.operations:
        y = np.floor(((x @ op.R3.T + op.v[:3]) % 1) * n + 1e-6).astype(int) % n
        best = np.minimum(best, np.ravel_multi_index(y.T, n))
    # and the points of symmetry, which a grid may miss
    special = np.array(np.meshgrid(*[np.arange(12) / 12] * 3)).reshape(3, -1).T
    fixed = np.zeros(len(special), int)
    for op in st.group.operations:
        d = special @ op.R3.T + op.v[:3] - special
        fixed += (abs(d - np.round(d)) < 1e-6).all(axis=1)
    x = np.vstack([x[np.unique(best)], special[fixed > 1]]) @ st.cell.direct
    return np.vstack([x[rho.nearest(x)[1] > 0.3], _between(rho)])


def _newton(rho, X, most=60):
    """Every start followed to a point of vanishing gradient, by steps of 0.12 A at most."""
    X, done = np.array(X, float), []
    for _ in range(most):
        if not len(X):
            break
        _, g, h = rho.derivatives(X)
        size = np.linalg.eigvalsh(h)
        flat = abs(size).min(axis=1) < 1e-9 * abs(size).max(axis=1) + 1e-14
        X, g, h = X[~flat], g[~flat], h[~flat]
        step = -np.linalg.solve(h, g[:, :, None])[:, :, 0]
        length = np.linalg.norm(step, axis=1)
        X = X + step * np.minimum(1, 0.12 / np.maximum(length, 1e-12))[:, None]
        ready = length < 1e-6
        done.append(X[ready])
        X = X[~ready]
        X = X[rho.nearest(X)[1] > CORE] if len(X) else X
    X = np.vstack([np.zeros((0, 3)), *done])
    return X[rho.nearest(X)[1] > CORE] if len(X) else X


def _different(rho, X):
    """The numbers of those that are not equivalent."""
    st, kept, out = rho.structure, np.zeros((0, 3)), []
    for k, x in enumerate(X @ st.cell.reciprocal.T):
        d = kept - x
        if (np.linalg.norm((d - np.round(d)) @ st.cell.direct, axis=1) < SAME).any():
            continue
        out.append(k)
        kept = np.vstack([kept, [op.R3 @ x + op.v[:3] for op in st.group.operations]])
    return out


def _paths(rho, bonds, step=0.03):
    """Both atoms that the lines of steepest ascent lead to from bond points, and their lengths."""
    X = np.repeat([b[0] for b in bonds], 2, axis=0)
    away = np.array([s * b[3][:, 2] for b in bonds for s in (1, -1)])
    X, length = X + step * away, np.full(len(X), step)
    active = np.ones(len(X), bool)

    def direction(X):
        g = rho.derivatives(X, False)[1]
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-300)
    for _ in range(400):
        k = np.flatnonzero(active)
        near = rho.nearest(X[k])[1]
        active[k[near < 0.2]] = False
        length[k[near < 0.2]] += near[near < 0.2]
        k = k[near >= 0.2]
        if not len(k):
            break
        half = X[k] + step / 2 * direction(X[k])
        X[k] += step * direction(half)
        length[k] += step
    nucleus, _, cell = rho.nearest(X)
    return [((nucleus[2 * k], cell[2 * k]), (nucleus[2 * k + 1], cell[2 * k + 1]),
             length[2 * k] + length[2 * k + 1] if not active[2 * k:2 * k + 2].any() else None)
            for k in range(len(bonds))]


def _describe(rho, point, ends):
    X, f, value, _ = point
    st = rho.structure
    x, group = X @ st.cell.reciprocal.T, st.group.operations
    images_ = np.array([op.R3 @ x + op.v[:3] for op in group])
    d = images_ - x
    fixed = (np.linalg.norm((d - np.round(d)) @ st.cell.direct, axis=1) < SAME).sum()
    more = {}
    if ends:
        (a, there), (b, other), path = ends
        if (rho.of[b], np.any(other)) < (rho.of[a], np.any(there)):
            (a, there), (b, other) = (b, other), (a, there)
        # moved by the operation that takes the first atom into the asymmetric unit
        op = group[rho.op[a]]
        back, shift = np.linalg.inv(op.R3), op.v[:3] + rho.shift[a] + there

        def moved(x):
            return back @ (x - shift)
        first, second = moved(rho.x[a] + there), moved(rho.x[b] + other)
        x = moved(x)
        k, _, cell = rho.nearest(second @ st.cell.direct)
        more = {"atoms": (st.atoms[rho.of[a]].label, rho.name(k[0], cell[0])), "path": path,
                "distances": tuple(float(np.linalg.norm((x - y) @ st.cell.direct))
                                   for y in (first, second)),
                "separation": float(np.linalg.norm((second - first) @ st.cell.direct))}
    else:
        x = x - np.floor(x + 1e-6)
    x = np.where(abs(x) < 1e-6, 0.0, x)
    return CriticalPoint(x, KINDS[int((value < 0).sum())], float(f), value, len(group) // fixed,
                         **more)
