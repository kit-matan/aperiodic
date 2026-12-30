"""Paths between two structures of which neither group holds the other: common subgroups.

A path takes a supercell of the first structure to an equally full one of the second, and every atom
to one of its kind, all in proportion. The symmetry it keeps on the way consists of the operations
of the first structure that the lattice of the second has, too, and that take the shift of every
atom to that of its image. The supercells with few atoms are laid on each other in all ways with a
small enough stretch, the atoms are paired so that the squares of their shifts add up to the least,
and what remains is ranked by strain and shifts. A path is a proposal of geometry: no energy is
calculated.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from types import SimpleNamespace

import numpy as np

from .cell import Cell
from .likeness import Contents, _laid, _operations, _paired, distortion, strain
from .peaks import _reduced
from .structure import Atom, Structure
from .supergroups import primitive
from .tree import Graph, in_axes, reduced

SMALL = 8                                # atoms in the primitive cells tried by default
STRETCH = 0.2                            # of a length, after the volumes are made equal
SHIFT = 1.5                              # A, root mean square
SAME = 0.005                             # A: a shift that an operation takes to another one
ONE = np.eye(3)


def sublattices(index):
    """All sublattices of this index: whole matrices with their vectors in rows."""
    for a in range(1, index + 1):
        if index % a:
            continue
        for b in range(1, index // a + 1):
            if index // a % b:
                continue
            c = index // a // b
            for u, v, w in product(range(b), range(c), range(c)):
                yield np.array([[a, u, v], [0, b, w], [0, 0, c]], float)


def _of_lattice(N):
    """The same for all bases (rows) of a lattice: its Hermite normal form."""
    N = [[int(round(x)) for x in row] for row in N]
    for i in range(3):
        while any(N[j][i] for j in range(i + 1, 3)):
            low = min((j for j in range(i, 3) if N[j][i]), key=lambda j: abs(N[j][i]))
            N[i], N[low] = N[low], N[i]
            for j in range(i + 1, 3):
                f = N[j][i] // N[i][i]
                N[j] = [x - f * y for x, y in zip(N[j], N[i])]
        if N[i][i] < 0:
            N[i] = [-x for x in N[i]]
        for j in range(i):
            f = N[j][i] // N[i][i]
            N[j] = [x - f * y for x, y in zip(N[j], N[i])]
    return tuple(map(tuple, N))


class Supercell:
    """A sublattice of a structure with a reduced basis: its atoms and operations in this basis."""

    def __init__(self, contents, N, ops):
        self.contents = contents
        rows = np.round(_reduced(N @ contents.axes) @ np.linalg.inv(contents.axes))
        self.N = rows if np.linalg.det(rows) > 0 else -rows
        self.axes = self.N @ contents.axes
        back, size = np.linalg.inv(self.N), int(round(np.linalg.det(self.N)))
        shifts = {}
        for n in product(range(size), repeat=3):
            t = np.round(n @ back * 720) / 720 % 1
            shifts.setdefault(tuple(np.round(t, 6) % 1), n @ back)
            if len(shifts) == size:
                break
        self.shifts = np.array(list(shifts.values()))
        self.X = np.vstack([contents.X @ back + t for t in self.shifts])
        self.of = np.tile(np.arange(len(contents.X)), size)
        self.kind = contents.kind[self.of]
        self.ops = []                    # those that leave the sublattice as it is
        for R, v in ops:
            S = back.T @ R @ self.N.T
            if abs(S - np.round(S)).max() < 1e-6:
                self.ops.append((np.round(S), back.T @ v))
        self.turns = list({S.tobytes(): S for S, _ in self.ops}.values())


def _supercells(contents, index):
    """One of the supercells of this index from each set that the symmetry makes equal."""
    ops = [(R.astype(float), v) for R, v, _ in _operations(contents, moments=False)]
    turns, seen = list({R.tobytes(): R for R, _ in ops}.values()), set()
    for N in sublattices(index):
        if _of_lattice(N) in seen:
            continue
        seen.update(_of_lattice(N @ R.T) for R in turns)
        yield Supercell(contents, N, ops)


def _ways(a, b, stretch):
    """The bases M b of the second supercell that resemble the first's, one from each set of equal
    ones."""
    seen, out = set(), []
    for M in _laid(a.axes, b.axes, stretch):
        if np.linalg.det(M) < 0 or tuple(np.round(M).ravel() + 0.0) in seen:
            continue
        for S in a.turns:
            for T in b.turns:
                if np.linalg.det(S) * np.linalg.det(T) > 0:
                    seen.add(tuple(np.round(S.T @ M @ T.T).ravel() + 0.0))
        out.append(M.astype(float))
    return out


@dataclass(eq=False)
class Path:
    """One way from the first structure to the second through a common subgroup."""
    first: Contents
    second: Contents
    axes: tuple                          # of the common cell in the two structures, rows, A
    P: tuple                             # the same by their own axes, columns
    origin: tuple                        # of the common cell in the two
    x: np.ndarray                        # atoms of the first
    d: np.ndarray                        # their shifts
    atoms: tuple                         # which atom of the first, of the second they are
    ops: list
    lattice: np.ndarray
    strain: np.ndarray
    rms: float = 0.0
    largest: float = 0.0

    def __post_init__(self):
        self.distortion = distortion(self.strain)
        self.volume = float(np.linalg.det(self.axes[1]) / np.linalg.det(self.axes[0]))
        size = np.linalg.det(self.lattice)
        self.indices = tuple(
            round(len(reduced(c.structure.group.operations)[0]) / len(self.ops) * size
                  * len(self.x) / len(c.X)) for c in (self.first, self.second))

    @cached_property
    def graphs(self):
        """The groups between those of the two structures and the common one, each a `Graph`."""
        return [Graph(reduced(c.structure.group.operations),
                      in_axes(self.ops, self.lattice, P, o), c.structure.cell.direct)
                for c, P, o in zip((self.first, self.second), self.P, self.origin)]

    group = property(lambda self: self.graphs[0].bottom, doc="The common subgroup.")
    symbol = property(lambda self: self.group.symbol)
    cost = property(lambda self: self.distortion / .1 + self.rms, doc="What the paths are ranked "
                    "by: 0.1 of strain counts as much as 1 A of shift.")

    def settings(self):
        """[(P, origin)]: the axes in which `at` describes the way, in those of the two
        structures."""
        g = self.group
        turn = self.P[1] @ np.linalg.inv(self.P[0])
        return [(g.P, g.origin), (turn @ g.P, self.origin[1] + turn @ (g.origin
                                                                       - self.origin[0]))]

    def at(self, t):
        """The structure at the part t of the way, in the standard setting of the common group."""
        g, P = self.group, self.P[0]
        Q, back = np.linalg.solve(P, g.P), np.linalg.inv(g.P)
        rows = Q.T @ ((1 - t) * self.axes[0] + t * self.axes[1])
        size = np.linalg.norm(rows, axis=1)
        angles = [np.degrees(np.arccos(np.clip(rows[i] @ rows[j] / size[i] / size[j], -1, 1)))
                  for i, j in ((1, 2), (0, 2), (0, 1))]
        left, atoms, seen = set(range(len(self.x))), [], Counter()
        inv = np.linalg.inv(self.lattice)
        while left:
            k = min(left)
            for R, v in self.ops:
                n = (self.x @ np.eye(3) - (R @ self.x[k] + v)) @ inv
                left -= set(np.flatnonzero(abs(n - np.round(n)).max(axis=1) < 1e-3).tolist())
            left.discard(k)
            a = self.first.structure.atoms[self.first.of[self.atoms[0][k]]]
            b = self.second.structure.atoms[self.second.of[self.atoms[1][k]]]
            U = [s.U[0] if s.isotropic else c.structure.cell.equivalent @ s.U
                 for s, c in ((a, self.first), (b, self.second))]
            seen[a.label] += 1
            x = back @ (P @ (self.x[k] + t * self.d[k]) + self.origin[0] - g.origin)
            atoms.append([a, seen[a.label], x, float((1 - t) * U[0] + t * U[1]),
                          (1 - t) * a.occ + t * b.occ])
        return Structure(Cell(*size, *angles), g.group, [
            Atom(a.label + (f"_{n}" if seen[a.label] > 1 else ""), a.element, x=x, U=U, occ=occ)
            for a, n, x, U, occ in atoms])

    def closest(self, steps=10):
        """(the smallest distance between two atoms on the way, A, and where: 0 to 1)."""
        far, out = np.array(list(product((-1, 0, 1), repeat=3)), float), (np.inf, 0.0)
        for t in np.linspace(0, 1, steps + 1):
            axes, x = (1 - t) * self.axes[0] + t * self.axes[1], self.x + t * self.d
            n = x[:, None] - x[None]
            r = np.linalg.norm((n - np.round(n))[:, :, None] @ axes + far @ axes, axis=3)
            least = float(r[r > 1e-3].min())
            if least < out[0] - 1e-6:
                out = least, float(t)
        return out


def _kept(a, b_axes, x, d):
    """The operations of the first supercell that the whole path keeps."""
    G, out = b_axes @ b_axes.T, []
    size = np.sqrt(np.diag(G))
    for S, v in a.ops:
        if abs(S.T @ G @ S - G).max() > 1e-3 * size.max()**2:
            continue
        y, moved = x @ S.T + v, d @ S.T
        for s in a.shifts:
            n = (y + s)[:, None] - x[None]
            to = np.argmin(abs(n - np.round(n)).max(axis=2), axis=1)
            if np.linalg.norm((d[to] - moved) @ b_axes, axis=1).max() < SAME:
                out.append((S, v + s))
    return out


def _turned(axes, to):
    """The axes `to` turned so that no rotation but only a stretch leads to them from `axes`."""
    u, stretch, v = np.linalg.svd(np.linalg.solve(axes, to))
    return axes @ (u * stretch) @ u.T


def _path(first, second, a, b, M, to, t, axes_b, found):
    """Puts the path among those found, if it is a new one."""
    Y = b.X @ np.linalg.inv(M)
    d = Y + t - a.X[to]
    turn = np.round(d)
    d, back = d - turn, np.argsort(to)
    d = d[back]
    middle = d.mean(axis=0)                                # of no meaning: the origin is free
    d, t = d - middle, t - middle
    kept, ops, shifts = _kept(a, axes_b, a.X, d), {}, []
    for S, v in kept:
        ops.setdefault(S.tobytes(), (S, v))
        if (S == ONE).all():
            shifts.append(v)
    real = np.linalg.norm(d @ a.axes, axis=1)
    e = strain(a.axes, axes_b)
    lattice = primitive(shifts, a.axes)
    if np.linalg.det(lattice) < 1 - 1e-6 and len(a.shifts) > 1:
        return                                             # it belongs to a smaller supercell
    key = (len(a.X), len(ops), round(distortion(e), 4),
           *np.round(np.sort(real), 2).tolist())
    if key in found:
        return
    P = (a.N @ first.K).T, (M @ b.N @ second.K).T
    found[key] = Path(first, second, (a.axes, axes_b), P, (np.zeros(3), -P[1] @ t), a.X, d,
                      (a.of, b.of[back]), list(ops.values()), lattice, e,
                      float(np.sqrt((real**2).mean())), float(real.max()))


def fillings(first, second, most=None):
    """[(index of the supercell of the first, of the second)] with equal contents."""
    count, other = Counter(first.kind.tolist()), Counter(second.kind.tolist())
    n, m = len(first.X), len(second.X)
    whole = int(np.lcm(n, m))
    if count.keys() != other.keys() or any(count[k] * m != other[k] * n for k in count):
        raise ValueError("the two structures differ in their composition: "
                         + " and ".join(" ".join(f"{k}{c[k]}" for k in sorted(c))
                                        for c in (count, other)))
    most = most or max(whole, SMALL)
    if most < whole:
        raise ValueError(f"the smallest common cell holds {whole} atoms")
    return [(k * whole // n, k * whole // m) for k in range(1, most // whole + 1)]


def paths(first, second, stretch=STRETCH, shift=SHIFT, most=None):
    """The `Path`s between two structures, the easiest first. `most`: atoms in the common primitive
    cell; without it 8, or as many as are needed. Of paths with the same strain and shifts only the
    one with the highest symmetry is kept."""
    first, second = Contents(first, moments=False), Contents(second, moments=False)
    found = {}
    for p, q in fillings(first, second, most):
        others = list(_supercells(second, q))
        for a in _supercells(first, p):
            for b in others:
                for M in _ways(a, b, stretch):
                    _pairings(first, second, a, b, M, shift, found)
    out = {}
    for w in sorted(found.values(), key=lambda w: (round(w.cost, 3), w.indices[0], len(w.x))):
        same = round(w.distortion, 4), round(w.rms, 2), round(w.largest, 2)
        out.setdefault(same, w)
    return list(out.values())


def _pairings(first, second, a, b, M, shift, found):
    axes, Y = _turned(a.axes, M @ b.axes), b.X @ np.linalg.inv(M)
    count = Counter(b.kind.tolist())
    rare = min(count, key=lambda k: (count[k], k))
    one, seen = Y[list(b.kind).index(rare)], set()
    like = SimpleNamespace(X=a.X, kind=a.kind)
    for x in a.X[a.kind == rare]:
        fit = _paired(like, b.kind, Y, x - one, a.axes, shift)
        if fit is None or fit[2] > shift or tuple(fit[0]) in seen:
            continue
        seen.add(tuple(fit[0]))
        _path(first, second, a, b, M, fit[0], fit[1], axes, found)
