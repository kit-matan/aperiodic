"""Magnetic representation analysis: which magnetic structures can order at a wave vector k.

A moment pattern with wave vector k is a complex vector S for each atom of the primitive cell,

    M(x + T) = Re[S(x) exp(2 pi i k.T)]              for every lattice translation T,

or a real one if 2k is a reciprocal-lattice vector. The operations {R|v} with R k = k act on
these patterns linearly, those with R k = -k take the complex conjugate as well. The patterns are
sorted by the irreducible representations of the first kind of operations (`Irrep`), and one
that condenses alone leaves a magnetic group, found here as the operations, combined with a shift
of the phase, that keep an amplitude of that representation (`Solution`). With a general k the
phase shift is a translation along x4 of superspace and the result a magnetic superspace group;
with k = 0 it is time reversal; with 2k in the reciprocal lattice the result is written in the
supercell. This is for one wave vector and its opposite; `several` combines more.

Displacements of the atoms (`moments=False`) are the same but for two things: they are polar
vectors, and time reversal leaves them as they are.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
import re

import numpy as np

from .commensurate import superstructure
from .structure import Atom, Structure
from .magnetic_groups import identify
from .symmetry import Operation, SuperspaceGroup

TWO_PI = 2 * np.pi
SMALL = 1e-6


def turn(x):
    return np.exp(-1j * TWO_PI * x)


def whole(x, tol=1e-4):
    return bool((abs(x - np.round(x)) < tol).all())


def _fraction(x):
    return Fraction(float(x)).limit_denominator(48)


def _null(A):
    """Orthonormal columns spanning {x : A x = 0}."""
    _, s, Vh = np.linalg.svd(A)
    return Vh[(s > SMALL * max(1.0, s.max(initial=0))).sum():].conj().T


def _clusters(values, tol=1e-6):
    order = np.argsort(values)
    cut = np.flatnonzero(np.diff(values[order]) > tol) + 1
    return np.split(order, cut)


@dataclass
class Irrep:
    number: int
    matrices: np.ndarray             # one for each operation of the little group
    count: dict = field(default_factory=dict)      # how often each atom's moments contain it

    @property
    def dimension(self):
        return self.matrices.shape[1]

    @property
    def characters(self):
        return np.trace(self.matrices, axis1=1, axis2=2)


@dataclass
class Solution:
    """A magnetic group that some amplitude of the representation leaves."""
    irreps: tuple                    # the numbers; two if they only occur together
    amplitudes: int                  # free real parameters of the amplitude
    elements: list                   # (number of the operation, phase shift over 2 pi)
    maximal: bool
    name: str = ""                   # 5a, 5b...; 2+3 if two representations are joined
    group: SuperspaceGroup = None    # with k along x4, or ordinary for k = 0
    supercell: np.ndarray = None     # rows: its axes in the parent's, once `model` was called
    moments: dict = field(default_factory=dict)    # free components of each atom: all, and
                                                   # those of this representation


class Analysis:
    """`structure` is the nuclear one; `atoms` the labels of those that carry a moment, or that
    move if `moments` is false; the groups of displacements are found by `several`."""

    def __init__(self, structure, k, atoms, moments=True):
        group = structure.group
        if group.modulated or any(op.time < 0 for op in group.operations):
            raise ValueError("representation analysis starts from an ordinary space group, without "
                             "a modulation vector and without time reversal")
        self.structure, self.k = structure, np.asarray(k, float)
        unknown = set(atoms) - {a.label for a in structure.atoms}
        if unknown or not atoms:
            raise ValueError(f"unknown atom {', '.join(sorted(unknown))}" if unknown
                             else "name the atoms that carry a moment")
        self.labels, self.moments = list(atoms), moments
        one = np.eye(3, dtype=int)
        self.centring = [op.v[:3] for op in group.operations if (op.R3 == one).all()]
        self.real = self._equivalent(2 * self.k)
        self.zero = not self.k.any()
        first = {}                       # one operation for each rotation
        for op in group.operations:
            first.setdefault(tuple(op.R3.ravel()), op)
        self.keep = [op for op in first.values() if self._equivalent(self.k @ op.R3 - self.k)]
        self.flip = [] if self.real else [
            op for op in first.values() if self._equivalent(self.k @ op.R3 + self.k)]
        self.order = len(first)
        self._actions = {}
        self.sites = {label: self._site(label) for label in self.labels}
        self.irreps = self._irreps()
        for irrep in self.irreps:
            for label in self.labels:
                n = np.mean([irrep.characters[i].conj() * np.trace(self.action(label, op))
                             for i, op in enumerate(self.keep)])
                irrep.count[label] = int(round(n.real))
        self.solutions = self._solutions() if moments else []

    def _equivalent(self, h):
        """Whether h is a reciprocal-lattice vector of the primitive cell."""
        return all(whole(h @ c) for c in [*np.eye(3), *self.centring])

    # The moments ----------------------------------------------------------------------
    def _site(self, label):
        """The atoms of the primitive cell equivalent to this one."""
        atom = next(a for a in self.structure.atoms if a.label == label)
        out = []
        for op in self.structure.group.operations:
            x = op.R3 @ atom.x + op.v[:3]
            x = x - np.floor(x + 1e-6)
            if self._find(out, x) is None:
                out.append(x)
        return np.array(out)

    def _find(self, places, x):
        """(number, translation T) of the listed atom with x = place + T."""
        if len(places):
            d = x - np.asarray(places)[:, None] - self.centring
            n = np.round(d)
            away = np.linalg.norm((d - n) @ self.structure.cell.direct, axis=2)
            j, c = np.unravel_index(np.argmin(away), away.shape)
            if away[j, c] < Structure.SITE_TOLERANCE:
                return int(j), n[j, c] + self.centring[c]
        return None

    def action(self, label, op):
        """The matrix on S (or on its complex conjugate, for an operation that reverses k), with
        moments along the cell edges in Bohr magnetons, as everywhere, or displacements along
        them in Angstrom."""
        if (label, op.key()) in self._actions:
            return self._actions[label, op.key()]
        site, lengths = self.sites[label], self.structure.cell.lengths
        R = np.diag(lengths) @ op.R3 @ np.diag(1 / lengths) * (op.det if self.moments else 1)
        out = np.zeros((3 * len(site), 3 * len(site)), complex)
        for i, x in enumerate(site):
            j, T = self._find(site, op.R3 @ x + op.v[:3])
            out[3 * j:3 * j + 3, 3 * i:3 * i + 3] = R * turn(self.k @ T)
        self._actions[label, op.key()] = out
        return out

    def _real_action(self, label, op, conjugate=False, phase=0.0):
        """The same on (Re S, Im S), or on S if it is real; `phase` moves the wave forward."""
        A = self.action(label, op) * turn(phase)
        return A.real if self.real else _real(A, conjugate)

    # Irreducible representations ------------------------------------------------------
    def _number(self, R):
        return next(i for i, op in enumerate(self.keep) if (op.R3 == R).all())

    def matrix(self, matrices, R, v):
        """The representation of any {R|v} with R k = k from those of the listed operations."""
        i = self._number(R)
        return matrices[i] * turn(self.k @ (v - self.keep[i].v[:3]))

    def _irreps(self):
        n = len(self.keep)
        D = np.zeros((n, n, n), complex)                   # the regular representation
        for i, a in enumerate(self.keep):
            for j, b in enumerate(self.keep):
                m = self._number(a.R3 @ b.R3)
                D[i, m, j] = turn(self.k @ (a.R3 @ b.v[:3] + a.v[:3] - self.keep[m].v[:3]))
        rng, found = np.random.default_rng(1), []
        X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        X = sum(d @ (X + X.conj().T) @ d.conj().T for d in D) / n     # commutes with all of them
        values, vectors = np.linalg.eigh(X)
        for columns in _clusters(values):
            V = vectors[:, columns]
            small = V.conj().T @ D @ V
            chi = np.trace(small, axis1=1, axis2=2)
            if not any(abs(chi - np.trace(d, axis1=1, axis2=2)).max() < 1e-5 for d in found):
                found.append(_simple(small))
        if sum(d.shape[1]**2 for d in found) != n:
            raise RuntimeError("the irreducible representations are not complete")

        def rank(d):                     # the most symmetric first
            chi = np.trace(d, axis1=1, axis2=2) * np.array(
                [turn(-self.k @ op.v[:3]) for op in self.keep])
            return d.shape[1], [t for c in chi for t in (-round(c.real, 4), -round(c.imag, 4))]
        return [Irrep(i, d) for i, d in enumerate(sorted(found, key=rank), 1)]

    # Magnetic groups ------------------------------------------------------------------
    def _physical(self, irrep):
        """The irreducible action on real amplitudes: matrices for `keep` and then `flip`, and
        the numbers of the irreps it contains."""
        D, d = irrep.matrices, irrep.dimension
        if self.real:
            whole_ = np.array([_real(m) for m in D])
        else:
            if not self.flip:
                whole_ = np.array([_real(m) for m in D])
                return whole_, (irrep.number,)
            a = self.flip[0]
            back = np.linalg.inv(a.R3).round().astype(int)
            zero = np.zeros((d, d))

            def pair(R, v):              # {R|v} on the two halves, the second reached by a
                other = back @ (R @ a.v[:3] + v - a.v[:3])
                return np.block([[self.matrix(D, R, v), zero],
                                 [zero, self.matrix(D, back @ R @ a.R3, other).conj()]])
            square = self.matrix(D, a.R3 @ a.R3, a.R3 @ a.v[:3] + a.v[:3])
            swap = _real(np.block([[zero, square], [np.eye(d), zero]]), True)
            whole_ = [_real(pair(op.R3, op.v[:3])) for op in self.keep]
            for op in self.flip:         # a times the rest
                whole_.append(swap @ _real(pair(back @ op.R3, back @ (op.v[:3] - a.v[:3]))))
            whole_ = np.array(whole_)
        # split it if it is reducible (over the real numbers, with the phase shifts)
        n = whole_.shape[1]
        rng = np.random.default_rng(2)
        X = rng.normal(size=(n, n))
        X = X + X.T
        X = sum(m @ X @ m.T for m in whole_) / len(whole_)
        if not self.real:
            J = _real(1j * np.eye(n // 2))
            X = (X + J @ X @ J.T) / 2
        values, vectors = np.linalg.eigh(X)
        V = vectors[:, _clusters(values)[0]]
        out = V.T @ whole_ @ V
        chi = np.trace(out[:len(self.keep)], axis1=1, axis2=2)
        if self.real:
            weight = [np.mean(chi * i.characters.conj()) for i in self.irreps]
        else:
            J = V.T @ J @ V              # the holomorphic half
            chi = np.array([np.trace(m) - 1j * np.trace(J @ m) for m in out[:len(self.keep)]]) / 2
            weight = [np.mean(chi * i.characters.conj()) for i in self.irreps]
            self._J = J
        return out, tuple(i.number for i, w in zip(self.irreps, weight) if abs(w) > .1)

    def _solutions(self):
        out, seen = [], set()
        for irrep in self.irreps:
            if not any(irrep.count.values()):
                continue
            matrices, numbers = self._physical(irrep)
            if numbers in seen:
                continue
            seen.add(numbers)
            J = None if self.real else self._J if self.flip else _real(1j * np.eye(irrep.dimension))
            found = self._isotropy(matrices, J)
            for n, (rank, elements, maximal) in enumerate(found):
                s = Solution(numbers, rank, elements, maximal)
                s.name = "+".join(map(str, numbers)) + (_letters(n) if len(found) > 1 else "")
                s.group = self._group(s)
                for label in self.labels:
                    s.moments[label] = tuple(int(round(np.trace(self._fixed(s, label, own))))
                                             for own in (False, True))
                out.append(s)
        return out

    def _isotropy(self, matrices, J):
        """Every group that is the whole symmetry of some amplitude, one of each set of domains:
        (free amplitudes, elements, whether no larger one contains it)."""
        operations = [*self.keep, *self.flip]
        n = matrices.shape[1]
        one = np.eye(n)
        if self.real:
            def shift(p):
                return one * (1 if abs(p) < .25 else -1)
            phases = [np.array([0, .5])] * len(operations)
            steps, base = [0.0], np.zeros(len(operations))
        else:
            def shift(p):                # the wave moved forward by p periods
                return np.cos(TWO_PI * p) * one - np.sin(TWO_PI * p) * J
            # phases as in superspace, where the operations have v4 = k.v + phase
            base = np.array([-self.k @ op.v[:3] for op in operations])
            own = []
            for i, m in enumerate(matrices[:len(self.keep)]):
                H = (m - 1j * (J @ m)) / 2                 # eigenvalues of the complex half, and 0
                lam = np.linalg.eigvals(H @ (one - 1j * J) / 2)
                lam = lam[abs(lam) > .5]
                own.append(sorted({_fraction(v) % 1 for v in np.angle(lam) / TWO_PI - base[i]}))
            M = int(np.lcm.reduce([2, *(f.denominator for p in own for f in p)]))
            grid = np.arange(M) / M
            phases = [np.array(p, float) + b for p, b in zip(own, base)]
            phases += [grid + b for b in base[len(self.keep):]]
            steps = np.arange(2 * M) / (2 * M)

        def projector(columns):
            return columns @ columns.T

        def key(P):
            return tuple(np.round(P + 0.0, 3).ravel() + 0.0)
        parts, seen = [], set()          # subspaces kept by one element
        for i, m in enumerate(matrices):
            for p in phases[i]:
                P = projector(_null(shift(p) @ m - one))
                if P.any() and np.trace(P) > .5 and key(P) not in seen:
                    seen.add(key(P))
                    parts.append(P)
        moves = [shift(s + b) @ m for m, b in zip(matrices, base) for s in steps]
        spaces, known, queue = [], set(), [np.eye(n)]
        while queue:
            P = queue.pop()
            if key(P) in known:
                continue
            for g in moves:
                known.add(key(g @ P @ g.T))
            spaces.append(P)
            for Q in parts:              # the intersection
                R = projector(_null(np.vstack([one - P, one - Q])))
                if .5 < np.trace(R) < np.trace(P) - .5 and key(R) not in known:
                    queue.append(R)
        out = []
        for P in spaces:
            elements = [(i, float(p)) for i, m in enumerate(matrices) for p in phases[i]
                        if abs(shift(p) @ m @ P - P).max() < 1e-5]
            back = [e for e in elements if e[0] >= len(self.keep)]
            if back:                     # put the origin of x4 on the first (an inversion, if any)
                i, p = min(back, key=lambda e: (np.trace(operations[e[0]].R3), e[0]))
                move = p - base[i]
                elements = [(j, p - move if j >= len(self.keep) else p) for j, p in elements]
            out.append((int(round(np.trace(P))), elements, P))
        # an element that keeps a larger space keeps the smaller too: maximal means that no other
        # group, in any of its domains, has a smaller space inside this one
        result = []
        for rank, elements, P in out:
            inside = any(r < rank and any(abs(P @ (g @ Q @ g.T) - g @ Q @ g.T).max() < 1e-4
                                          for g in moves) for r, _, Q in out)
            result.append((rank, elements, not inside))
        return sorted(result, key=lambda r: (not r[2], -len(r[1]), r[0]))

    def _group(self, solution):
        operations = [*self.keep, *self.flip]
        ops = []
        for i, p in solution.elements:
            op = operations[i]
            if self.zero:
                ops.append(Operation(op.R, op.v, -1 if abs(p % 1 - .5) < .1 else 1))
                continue
            eps = 1 if i < len(self.keep) else -1
            row = self.k @ op.R3 - eps * self.k
            R = op.R.copy()
            R[3, :3], R[3, 3] = np.round(row), eps
            v4 = float(_fraction(self.k @ op.v[:3] + p) % 1)
            ops.append(Operation(R, np.append(op.v[:3], v4)))
        one = np.eye(4, dtype=int)
        ops += [Operation(one, np.append(c, 0.0)) for c in self.centring]
        if self.zero:
            return SuperspaceGroup(ops)
        ops.append(Operation(one, np.array([0, 0, 0, .5]), -1))
        return SuperspaceGroup(ops, self.k, 0.0 if self.real else None)

    def _fixed(self, solution, label, own=False):
        """The projector onto the moment patterns that the group allows; with `own`, onto those
        of the representation itself."""
        n = 3 * len(self.sites[label]) * (1 if self.real else 2)
        operations, P = [*self.keep, *self.flip], np.zeros((n, n))
        for i, p in solution.elements:
            P += self._real_action(label, operations[i], i >= len(self.keep), p)
        P /= len(solution.elements)
        return P @ self.projector(label, solution.irreps) if own else P

    def projector(self, label, irreps):
        """Onto the patterns of these representations."""
        P = self.complex_projector(label, irreps)
        return P.real if self.real else _real(P)

    def complex_projector(self, label, irreps):
        return sum(self.irreps[k - 1].dimension * self.irreps[k - 1].characters[i].conj()
                   * self.action(label, op) for k in irreps for i, op in enumerate(self.keep)
                   ) / len(self.keep)

    def basis(self, label, irrep):
        """Moments S (vectors, atoms, 3) that transform as the irrep; `dimension` partners in a
        row for each time it occurs."""
        D, d = irrep.matrices, irrep.dimension
        T = [self.action(label, op) for op in self.keep]

        def partner(m):
            return d / len(T) * sum(D[i, m, 0].conj() * t for i, t in enumerate(T))
        U, s, _ = np.linalg.svd(partner(0))
        first = U[:, s > .5]
        # simple numbers: reduce to echelon form
        first = _echelon(first)
        out = [partner(m) @ v for v in first.T for m in range(d)]
        return np.reshape(out, (-1, len(self.sites[label]), 3))

    # Models ---------------------------------------------------------------------------
    def patterns(self, solution, size=1.0):
        """A pattern S for each atom label to start a refinement from: only of this representation,
        and with every free component of it different from zero."""
        rng, out = np.random.default_rng(3), {}
        for label in self.labels:
            P = self._fixed(solution, label, True)
            s = P @ rng.uniform(.4, 1, len(P))
            s = s if self.real else s[:len(s) // 2] + 1j * s[len(s) // 2:]
            out[label] = s.reshape(-1, 3)
        C = self.structure.cell.direct / self.structure.cell.lengths[:, None]
        largest = max(np.sqrt(np.linalg.norm(s.real @ C, axis=1)**2
                              + np.linalg.norm(s.imag @ C, axis=1)**2).max() for s in out.values())
        return {k: s * size / max(largest, 1e-9) for k, s in out.items()}

    def model(self, solution, size=1.0, ions=None):
        """The structure in the magnetic group, with the atoms that are no longer equivalent."""
        st, pattern = self.structure, self.patterns(solution, size)
        group, atoms = solution.group, []
        for atom, number, x, p in separate(st, group):
            more = {}
            if atom.label in self.labels:
                j, T = self._find(self.sites[atom.label], x)
                S = pattern[atom.label][j] * np.conj(turn(self.k @ T))
                more["ion"] = (ions or {}).get(atom.label) or atom.ion or atom.element
                if self.zero:
                    more["moment"] = S.real
                else:
                    z = S * turn(self.k @ x)
                    more["moment_mod"] = [[-z.imag, z.real]]
            atoms.append(copied(atom, number, x, p, **more))
        out = Structure(st.cell, group, atoms, "neutron", st.wavelength)
        ordinary = self.real and not self.zero
        solution.supercell = group.supercell if ordinary else np.eye(3, dtype=int)
        return superstructure(out) if ordinary else out


def free_moments(structure, i):
    """Columns: the moments that the site symmetry leaves to atom i, in all its waves."""
    atom, P = structure.atoms[i], structure.site_projector(i)
    own = [k for k, n in enumerate(atom.names) if re.fullmatch(r"m[xyz]([sc]\d+)?", n)]
    return own, _echelon(P[np.ix_(own, own)])


def visible(structure, supercell, places, rotations=(np.eye(3, dtype=int),), draws=3):
    """Can the magnetic group of this structure and its atoms give magnetic intensity at `places`,
    rows of indices of the parent, fractions too? `supercell`: rows, the axes of the structure in
    the parent's. A place counts if one of the domains, by the `rotations` of the parent, has it.
    Moments of random size are tried: symmetry alone then makes an intensity nothing."""
    rng, group = np.random.default_rng(1), structure.group
    orders = [np.array(m) - 2 for m in np.ndindex(*[5] * group.d)] if group.modulated else [()]
    H, which = [], []
    for n, Q in enumerate(np.asarray(places, float)):
        for R in {np.asarray(R).tobytes(): R for R in rotations}.values():
            at = np.asarray(supercell) @ (Q @ R)
            for m in orders:
                h = at - m @ group.vectors if group.modulated else at
                if abs(h - np.round(h)).max() < 1e-3:
                    H.append([*np.round(h).astype(int), *m])
                    which.append(n)
    out = np.zeros(len(places), bool)
    if not H:
        return out
    H, st = np.array(H, int), deepcopy(structure)
    free = {i: free_moments(st, i) for i, a in enumerate(st.atoms) if a.magnetic}
    for i in free:
        st.atoms[i].ion = "Fe3+"         # any: how fast it falls off does not matter
    for _ in range(draws):
        for i, (own, V) in free.items():
            p = st.atoms[i].get()
            p[own] = V @ rng.normal(size=V.shape[1])
            st.atoms[i].set(p)
        F = st.structure_factors(H, moments=True)[1]
        size = np.linalg.norm(F, axis=1)
        whole = max(np.linalg.norm(st.atoms[i].get()[own]) * st.multiplicity(i)
                    for i, (own, _) in free.items())
        for n, s in zip(which, size):
            out[n] |= s > 1e-7 * whole
    return out


def off_zero(structure, size):
    """Give every moment a little of each direction and wave that the group allows and that it
    does not have. Intensities change with the square of such a component, so from zero a
    refinement would never move it."""
    rows, first = structure.relations()[0][:, structure.lead:], 0
    for atom in structure.atoms:
        last = first + len(atom.names)
        if atom.magnetic:
            p = atom.get()
            own = np.array([bool(re.fullmatch(r"m[xyz]([sc]\d+)?", n)) for n in atom.names])
            fixed = rows[:, first:last][:, own]
            value, vector = np.linalg.eigh(fixed.T @ fixed)
            free = vector[:, value < 1e-9]
            here = free.T @ p[own]
            step = np.ones(len(here))
            if here.any():
                step -= here * here.sum() / (here @ here)
            if abs(step).max(initial=0) > 1e-6:
                p[own] += size * free @ (step / np.linalg.norm(step))
                atom.set(p)
        first = last


def separate(structure, group, supercell=None):
    """Every atom that `group` leaves independent, a subgroup of the structure's, written in the
    axes `supercell` (rows) if given: (the atom it comes from, its number among those, its place
    in the axes of `structure`, its parameters there)."""
    M = np.eye(3, dtype=int) if supercell is None else np.asarray(supercell)
    to, direct = np.linalg.inv(M).T, M @ structure.cell.direct
    cells = list(np.ndindex(*np.diag(M)))
    for atom in structure.atoms:
        taken, number = np.zeros((0, 3)), 0
        for op in structure.group.operations:
            p = structure.transform(atom, atom.get(), op)
            for n in cells:
                x = p[1:4] - np.floor(p[1:4] + 1e-6) + n
                d = taken - to @ x
                if (np.linalg.norm((d - np.round(d)) @ direct, axis=1)
                        < Structure.SITE_TOLERANCE).any():
                    continue
                taken = np.vstack([taken, [g.R3 @ to @ x + g.v[:3] for g in group.operations]])
                number += 1
                yield atom, number, x, p


def copied(atom, number, x, p, **more):
    """The atom as `separate` gives it; a supercell along the axes changes only its place."""
    label = atom.label if number == 1 else f"{atom.label}_{number}"
    return Atom(label, atom.element, x, p[4] if atom.isotropic else p[4:10], atom.occ,
                **{"anharmonic": p[10:10 + len(atom.anharmonic)], "g": atom.g,
                   "dispersion": atom.dispersion, **more})


def _simple(D):
    """The same representation in a basis that makes many matrix elements 0, 1 or real."""
    n = D.shape[1]
    if n == 1:
        return D

    def is_real(m):                      # apart from a common phase
        lam = np.linalg.eigvals(m)
        return bool(abs((lam / lam[0]).imag).max() < 1e-6)
    order = sorted(range(len(D)), key=lambda i: not is_real(D[i]))
    chosen, blocks = [], [np.eye(n, dtype=complex)]
    for i in order:                      # commuting matrices, diagonal together
        if any(abs(D[i] @ m - m @ D[i]).max() > 1e-6 for m in chosen):
            continue
        split = []
        for V in blocks:
            small = V.conj().T @ D[i] @ V
            values = np.linalg.eigvals(small)
            while len(values):
                near = abs(values - values[0]) < 1e-6
                split.append(V @ _null(small - values[0] * np.eye(len(small))))
                values = values[~near]
        if len(split) > len(blocks):
            chosen.append(D[i])
            blocks = split
        if len(blocks) == n:
            break
    V = np.hstack(blocks)
    D = V.conj().T @ D @ V
    phase = np.ones(n, complex)
    for j in range(1, n):
        i = np.argmax(abs(D[:, 0, j]) > 1e-3)
        phase[j] = np.conj(D[i, 0, j]) / abs(D[i, 0, j])
    return phase.conj()[:, None] * D * phase


def _letters(n):
    return (_letters(n // 26 - 1) if n > 25 else "") + chr(97 + n % 26)


def generators(group):
    """A few operations that generate the group, apart from its translations."""
    chosen = [op for op in group.operations if (op.R == np.eye(len(op.R))).all()]
    out, size = [], len(chosen)
    for op in sorted(group.operations, key=lambda op: op.time < 0):
        if size == len(group):
            break
        larger = len(SuperspaceGroup([*chosen, op], group.q if group.modulated else None))
        if larger > size:
            chosen, out, size = [*chosen, op], [*out, op], larger
    return out


def magnetic_group_number(structure):
    """BNS number of an ordinary structure's magnetic group; needs spglib, or gives None."""
    found = magnetic_group(structure)
    return found and found.number


def magnetic_group(structure):
    """The same with its names, as `magnetic_groups.MagneticGroup`."""
    try:
        return identify(structure.group.operations, structure.cell.direct)
    except ValueError:
        return None


def _real(A, conjugate=False):
    """A complex matrix (after complex conjugation) on (Re, Im)."""
    s = -1 if conjugate else 1
    return np.block([[A.real, -s * A.imag], [A.imag, s * A.real]])


def _echelon(V):
    """Other columns with the same span and as many zeros as elimination gives."""
    A, row = V.T.copy(), 0
    for column in range(A.shape[1]):
        if row == len(A):
            break
        best = row + int(np.argmax(abs(A[row:, column])))
        if abs(A[best, column]) < 1e-5:
            continue
        A[[row, best]] = A[[best, row]]
        A[row] /= A[row, column]
        others = np.arange(len(A)) != row
        A[others] -= np.outer(A[others, column], A[row])
        row += 1
    A[abs(A) < 1e-9] = 0
    return A.T
