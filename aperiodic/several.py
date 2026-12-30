"""Magnetic structures with several wave vectors at once: the groups they can have.

    M(x + T) = sum_a Re[S_a(x) exp(2 pi i k_a.T)]

Every wave has to be different from zero. The vectors fall into sets that the operations turn into
each other (the arms of a star, among those given), and each set brings one representation of the
first of its vectors, induced to all of them, or the direct sum of several such representations,
of which again none may be zero. The amplitudes of all sets together form a real
representation W of the operations that keep the vectors as a whole, of time reversal, and of the
free phases: one along each axis x4, x5... of superspace. A group is then found as in
`representation.py`, as everything that keeps an amplitude.

Vectors with 2k in the reciprocal lattice enlarge the cell, the others become the q of superspace:
as few of them as span the rest with whole numbers.

The same for displacements in place of moments (`moments=False`), without time reversal: the
isotropy subgroups that a structural transition with these vectors can lead to.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations, product

import numpy as np
from scipy.linalg import block_diag

from . import anharmonic, labels
from .representation import (Analysis, Solution, _letters, _real, copied, separate, turn, whole)
from .structure import Structure
from .symmetry import Operation, SuperspaceGroup

MOST = 300_000                           # elements of the group that acts on the amplitudes
AXES = 3                                 # modulation vectors


@dataclass
class Wave:
    k: np.ndarray
    orbit: int = 0
    first: Operation = None              # takes the first wave of the set to this one
    n: np.ndarray = None                 # k = n q, for the waves of superspace
    real: bool = False


@dataclass
class Combination(Solution):
    """`irreps` holds the numbers for each set of vectors, `elements` (number of the operation,
    number of the translation, time, phases u) with x4... -> E x4 + M x + u."""
    irreps: tuple
    space: np.ndarray = field(default=None, repr=False)


class Several:
    """`structure` is the nuclear one, `vectors` one or more k; `atoms` carry a moment.
    `irreps` holds, for each set of vectors, which representations to take: numbers or names, and
    for moments that mix several of them a set of numbers or a text such as 2+5. With `mix` every
    pair of them is combined as well. With `moments=False` the atoms move instead."""

    def __init__(self, structure, vectors, atoms, irreps=None, mix=False, moments=True):
        self.moments = moments
        single = Analysis(structure, np.zeros(3), atoms, moments)      # checks group and atoms
        self.centring, self._equivalent = single.centring, single._equivalent
        self.waves = [Wave(np.asarray(k, float)) for k in vectors]
        for i, a in enumerate(self.waves):
            a.real = self._equivalent(2 * a.k)
            for b in self.waves[:i]:
                if self._equivalent(a.k - b.k) or self._equivalent(a.k + b.k):
                    raise ValueError(f"{a.k.tolist()} and {b.k.tolist()} are the same wave")
        self._stabiliser(structure)
        self._orbits()
        self._axes()
        self.structure, self.roots = self._reduced(structure)
        self.labels = [a.label for a in self.structure.atoms if self.roots[a.label] in atoms]
        self.singles = [Analysis(self.structure, self.waves[o[0]].k, self.labels, moments)
                        for o in self.orbits]
        self.sites = self.singles[0].sites
        self._translations()
        if irreps and len(irreps) != len(self.orbits):
            raise ValueError(f"these vectors need {len(self.orbits)} entries of representations, "
                             "one for each set that symmetry relates")
        lower = "the vectors together have a lower symmetry than the space group"
        self.named = [labels.names(one) if len(self.operations) == self.order else ({}, lower)
                      for one in self.singles]
        self.solutions = self._solutions(irreps or [None] * len(self.orbits), mix)

    # The vectors ----------------------------------------------------------------------
    def _image(self, a, op):
        """(b, sign) with `op` turning wave a into wave b, or into its complex conjugate."""
        for b, wave in enumerate(self.waves):
            for sign in (1, -1):
                if self._equivalent(wave.k @ op.R3 - sign * self.waves[a].k):
                    return b, sign
        return None

    def _stabiliser(self, structure):
        first = {}
        for op in structure.group.operations:
            first.setdefault(tuple(op.R3.ravel()), op)
        self.order = len(first)
        self.operations, self.images = [], []
        for op in first.values():
            images = [self._image(a, op) for a in range(len(self.waves))]
            if None not in images:
                self.operations.append(op)
                self.images.append(images)

    def _orbits(self):
        self.orbits, left = [], list(range(len(self.waves)))
        while left:
            one, members = left[0], []
            for sign in (1, -1):         # the other waves with the sign that some operation gives
                for op, images in zip(self.operations, self.images):
                    b, s = images[one]
                    if s == sign and b not in members:
                        members.append(b)
                        self.waves[b].first = op
                        self.waves[b].orbit = len(self.orbits)
                        self.waves[b].k = s * self.waves[b].k
            self.orbits.append(sorted(members))
            left = [a for a in left if a not in members]
        self.images = [[self._image(a, op) for a in range(len(self.waves))]
                       for op in self.operations]

    def _axes(self):
        """The q of superspace, among the vectors, and every wave as n q."""
        q = []
        waves = [w for w in self.waves if not w.real]
        for wave in waves:
            if self._multiple(wave.k, q) is None:
                q.append(wave.k)
        if len(q) > AXES:
            raise ValueError(f"these vectors need {len(q)} modulation vectors; at most {AXES} "
                             "are possible")
        for n in product(range(-2, 3), repeat=len(q)):
            if np.count_nonzero(n) > 1 and self._equivalent(2 * np.dot(n, q)):
                raise ValueError(
                    f"{' '.join(f'{m:+d} k{i}' for i, m in enumerate(n, 1) if m)} of "
                    f"{', '.join(str(np.round(v, 5).tolist()) for v in q)} is a lattice vector or "
                    "half of one: such waves are not independent, and not supported")
        self.q, self.d = np.reshape(q, (-1, 3)), len(q)
        for wave in self.waves:
            wave.n = np.zeros(self.d, int) if wave.real else self._multiple(wave.k, q)
        self.E = []                      # of each operation: q R = M + E q
        basis = [next(a for a, w in enumerate(self.waves) if w.k is k) for k in q]
        for images in self.images:
            back = {b: (a, s) for a, (b, s) in enumerate(images)}
            self.E.append(np.array([back[b][1] * self.waves[back[b][0]].n for b in basis],
                                   int).reshape(self.d, self.d))

    def _multiple(self, k, q):
        for n in sorted(product(range(-2, 3), repeat=len(q)), key=lambda n: np.abs(n).sum()):
            if any(n) and self._equivalent(k - np.dot(n, q)):
                return np.array(n)
        return None

    def _reduced(self, structure):
        """The structure in the operations that keep the vectors."""
        group = SuperspaceGroup(self.operations + [
            Operation(np.eye(4, dtype=int), np.append(c, 0.0)) for c in self.centring])
        atoms, roots = [], {}
        for atom, number, x, p in separate(structure, group):
            atoms.append(copied(atom, number, x, p, ion=atom.ion))
            roots[atoms[-1].label] = atom.label
        return Structure(structure.cell, group, atoms, structure.radiation,
                         structure.wavelength), roots

    def _translations(self):
        """One lattice translation for each way in which the waves with 2k in the reciprocal
        lattice can change sign, those that change none, and the magnetic cell."""
        ks = [w.k for w in self.waves if w.real]
        double = np.array([2 if any(not whole(k[i]) for k in ks) else 1
                           for i in range(3)])
        for M in (np.diag(double), 2 * np.eye(3, dtype=int)):
            self.supercell, to = M, np.linalg.inv(M).T
            if all(whole(to @ op.R3 @ M.T) for op in self.operations):
                break
        self.shifts, self.signs, self.lattice = [], [], []
        for n in np.ndindex(*np.diag(self.supercell)):
            for c in self.centring:
                T = np.array(n) + c
                s = np.array([np.cos(2 * np.pi * w.k @ T) if w.real else 1 for w in self.waves])
                s = np.round(s)
                if (s == 1).all():
                    self.lattice.append(T)
                if not any((s == t).all() for t in self.signs):
                    self.shifts.append(T)
                    self.signs.append(s)

    # The amplitudes -------------------------------------------------------------------
    def _amplitudes(self, choice):
        """W of the operations without a phase shift, the generator J of the phases of each wave,
        the slice of each wave, and those of every representation in it."""
        parts = [(single, matrices, J, [*single.keep, *single.flip])
                 for single, (matrices, _, J, _) in zip(self.singles, choice)]
        size = [parts[w.orbit][1].shape[1] for w in self.waves]
        start = np.cumsum([0, *size])
        at = [slice(*start[i:i + 2]) for i in range(len(size))]
        W = np.zeros((len(self.operations), start[-1], start[-1]))
        Js = [None if w.real else parts[w.orbit][2] for w in self.waves]
        for i, op in enumerate(self.operations):
            for a, (b, _) in enumerate(self.images[i]):
                c, e = self.waves[a].first, self.waves[b].first
                single, matrices, J, listed = parts[self.waves[a].orbit]
                back = np.linalg.inv(e.R3).round().astype(int)
                R = back @ op.R3 @ c.R3
                v = back @ (op.R3 @ c.v[:3] + op.v[:3] - e.v[:3])
                m = next(j for j, g in enumerate(listed) if (g.R3 == R).all())
                x = single.k @ (v - listed[m].v[:3])
                W[i][at[b], at[a]] = _shift(x, J, len(matrices[m])) @ matrices[m]
        pieces = []
        for w, first in zip(self.waves, start):
            ends = first + np.cumsum([0, *choice[w.orbit][3]])
            pieces += [slice(*ends[i:i + 2]) for i in range(len(ends) - 1)]
        return W, Js, at, pieces

    @staticmethod
    def _possible(single, named, wanted, mix):
        """What a set of vectors can bring: (matrices, numbers, J, sizes of the parts), first the
        representations alone and then those together that are wanted."""
        alone = {}
        for irrep in single.irreps:
            if any(irrep.count.values()):
                matrices, numbers = single._physical(irrep)
                J = None if single.real else single._J if single.flip else \
                    _real(1j * np.eye(irrep.dimension))
                alone.setdefault(numbers, (matrices, J))
        if wanted is None:
            sums = [(numbers,) for numbers in alone]
        else:
            sums = []
            for w in wanted:
                w = labels.chosen(w, named) if isinstance(w, str) else \
                    frozenset([w] if isinstance(w, int) else w)
                parts = tuple(numbers for numbers in alone if w & set(numbers))
                if w <= set().union(*parts):
                    sums.append(parts)
        if mix:
            sums += combinations(dict.fromkeys(n for parts in sums for n in parts), 2)
        out = []
        for parts in dict.fromkeys(tuple(sorted(p)) for p in sums):
            J = None if single.real else block_diag(*(alone[n][1] for n in parts))
            matrices = np.array([block_diag(*m) for m in zip(*(alone[n][0] for n in parts))])
            out.append((matrices, tuple(sorted(i for n in parts for i in n)), J,
                        [alone[n][0].shape[1] for n in parts]))
        return out

    def _solutions(self, allowed, mix):
        possible = [self._possible(single, named, wanted, mix) for single, (named, _), wanted in
                    zip(self.singles, self.named, allowed)]
        out = []
        for choice in product(*possible):
            found = self._isotropy(*self._amplitudes(choice))
            irreps = tuple(c[1] for c in choice)
            for n, (rank, elements, maximal, space) in enumerate(found):
                s = Combination(irreps, rank, elements, maximal, space=space)
                s.name = "-".join("+".join(map(str, i)) for i in irreps) + (
                    _letters(n) if len(found) > 1 else "")
                s.group = self._group(s)
                s.supercell = self.supercell
                for label in self.labels:
                    s.moments[label] = tuple(int(round(np.trace(self._fixed(s, label, own))))
                                             for own in (False, True))
                out.append(s)
        return out

    def _phases(self, W, Js, at):
        """The number M of steps of a phase u, 0, 1/M..., that hold every element that keeps some
        amplitude."""
        found = [2]
        for i in range(len(self.operations)):
            base = self._turned(W[i], Js, at, -self.q @ self.operations[i].v[:3])
            for a in range(len(self.waves)):
                b, sign, n = a, 1, np.zeros(self.d, int)
                m = np.eye(W.shape[1])
                while True:
                    m = base @ m
                    b, s = self.images[i][b]
                    sign, n = sign * s, s * n + self.waves[b].n
                    if b == a:
                        break
                J = Js[a]
                if J is None or sign < 0 or not n.any():
                    continue
                m, one = m[at[a], at[a]], np.eye(len(J))
                lam = np.linalg.eigvals((m - 1j * (J @ m)) / 2 @ (one - 1j * J) / 2)
                lam = lam[abs(lam) > .5]
                times = int(np.gcd.reduce(n))
                found += [Fraction(float(v)).limit_denominator(24).denominator * times
                          for v in np.angle(lam) / (2 * np.pi)]
        return int(np.lcm.reduce(found))

    def _turned(self, m, Js, at, p):
        """The matrix (or several) followed by the phase shifts p of the axes."""
        out = np.array(m)
        for wave, J, part in zip(self.waves, Js, at):
            if J is not None:
                out[..., part, :] = _shift(p @ wave.n, J, len(J)) @ out[..., part, :]
        return out

    def _isotropy(self, W, Js, at, pieces):
        """[(free amplitudes, elements, whether no larger group exists, space)], one of each set
        of domains, in which none of the pieces is zero."""
        size, M = W.shape[1], self._phases(W, Js, at) if self.d else 1
        if len(W) * len(self.shifts) * 2 * M**self.d > MOST:
            raise ValueError("too many combinations of phases for these vectors")

        def everything(steps, times):
            """Every element with phases u in this many steps: labels and matrices."""
            labels, blocks = [], []
            grid = [np.array(u) / steps for u in np.ndindex(*[steps] * self.d)]
            for i, op in enumerate(self.operations):
                for u in grid:
                    m = self._turned(W[i], Js, at, u - self.q @ op.v[:3])
                    for t, s in enumerate(self.signs):
                        rows = np.concatenate([np.full(p.stop - p.start, x)
                                               for p, x in zip(at, s)])
                        for time in times:
                            labels.append((i, t, time, u))
                            blocks.append(time * rows[:, None] * m)
            return labels, np.array(blocks)

        def full(P):                     # does every piece have an amplitude?
            d = np.diagonal(P, axis1=1, axis2=2)
            return np.all([d[:, p].sum(1) > 1e-3 for p in pieces], axis=0)

        def kept(S):
            """The projectors onto the eigenvalue 1, the largest, of symmetric matrices."""
            values, V = np.linalg.eigh(S)
            V = V * (values > 1 - 1e-6)[:, None, :]
            return V @ V.transpose(0, 2, 1)

        def keys(P):
            return [k.tobytes() for k in np.floor(P.reshape(len(P), size**2) * 1000 + .3137)
                    .astype(np.int16)]

        def distinct(P):
            return P[sorted({k: i for i, k in reversed(list(enumerate(keys(P))))}.values())]
        labels, matrices = everything(M, (1, -1) if self.moments else (1,))
        parts = kept((matrices + matrices.transpose(0, 2, 1)) / 2)
        parts = distinct(parts[full(parts)])
        moves = distinct(everything(2 * M, (1,))[1]) if self.d else matrices
        spaces, known, queue = [], set(), [np.eye(size)]
        while queue:
            P = queue.pop()
            if keys(P[None])[0] in known:
                continue
            known.update(keys(moves @ P @ moves.transpose(0, 2, 1)))
            spaces.append(P)
            if np.trace(P) < 1.5:
                continue
            R = kept((P + parts) / 2)
            R = distinct(R[full(R) & (np.trace(R, axis1=1, axis2=2) < np.trace(P) - .5)])
            queue += [r for r, k in zip(R, keys(R)) if k not in known]
        out = []
        for P in spaces:
            rank = int(round(np.trace(P)))
            inside = False
            for Q in spaces:
                if np.trace(Q) < rank - .5:
                    g = moves @ Q @ moves.transpose(0, 2, 1)
                    if (abs(P @ g - g).max(axis=(1, 2)) < 1e-4).any():
                        inside = True
                        break
            hold = np.flatnonzero(abs(matrices @ P - P).max(axis=(1, 2)) < 1e-5)
            out.append((rank, self._origin([labels[j] for j in hold]), not inside, P))
        return sorted(out, key=lambda r: (not r[2], -len(r[1]), r[0]))

    def _origin(self, elements):
        """The same group with the origin of x4... where an inversion, or else another operation
        that reverses the waves, has no phase."""
        minus = [e for e in elements if self.d and (self.E[e[0]] == -np.eye(self.d)).all()]
        if not minus:
            return elements
        i, _, _, u = min(minus, key=lambda e: (np.trace(self.operations[e[0]].R3), e[2] < 0, e[0],
                                               e[1]))
        return [(j, t, time, w + (self.E[j] - np.eye(self.d)) @ u / 2)
                for j, t, time, w in elements]

    def _group(self, solution):
        M, to = self.supercell, np.linalg.inv(self.supercell).T
        d, q = max(self.d, 1), self.q @ self.supercell.T

        def operation(R3, v, E, u, time):
            R = np.eye(3 + d, dtype=int)
            R[:3, :3] = np.round(to @ R3 @ M.T)
            if self.d:
                R[3:, 3:], R[3:, :3] = E, np.round(q @ R[:3, :3] - E @ q)
            shift = [float(Fraction(float(x)).limit_denominator(48)) for x in u] or [0.0]
            return Operation(R, np.append(to @ v, shift) % 1.0, time)
        ops = [operation(np.eye(3), T, np.eye(self.d), np.zeros(self.d), 1) for T in self.lattice]
        ops += [operation(self.operations[i].R3, self.operations[i].v[:3] + self.shifts[t],
                          self.E[i], u, time) for i, t, time, u in solution.elements]
        waves = list(dict.fromkeys(tuple(w.n) for w in self.waves if not w.real))
        more = {"q": q[0] if d == 1 else q, "waves": waves if d > 1 else None} if self.d else {}
        group, chosen = SuperspaceGroup([], **more), []
        have = {op.key() for op in group.operations}
        for op in ops:                   # a few generators are enough, and much faster
            if op.key() not in have:
                chosen.append(op)
                group = SuperspaceGroup(chosen, **more)
                have = {op.key() for op in group.operations}
        return group

    # The moments ----------------------------------------------------------------------
    def _places(self, label):
        """The part of the pattern of this atom that belongs to each wave: (Re S, Im S) or S."""
        n = 3 * len(self.sites[label])
        start = np.cumsum([0, *(n if w.real else 2 * n for w in self.waves)])
        return [slice(*start[i:i + 2]) for i in range(len(self.waves))]

    def _action(self, label, op, b, sign):
        """The matrix of {R|v} from a wave to wave b, and to its conjugate if sign < 0."""
        site, lengths = self.sites[label], self.structure.cell.lengths
        R = np.diag(lengths) @ op.R3 @ np.diag(1 / lengths) * (op.det if self.moments else 1)
        out = np.zeros((3 * len(site), 3 * len(site)), complex)
        for i, x in enumerate(site):
            j, T = self.singles[0]._find(site, op.R3 @ x + op.v[:3])
            out[3 * j:3 * j + 3, 3 * i:3 * i + 3] = R * turn(self.waves[b].k @ T)
        return out.real if self.waves[b].real else _real(out, sign < 0)

    def _fixed(self, solution, label, own=False):
        """The projector onto the patterns that the group allows; with `own`, onto those of the
        representations themselves."""
        at = self._places(label)
        P, base = np.zeros((at[-1].stop, at[-1].stop)), {}
        for i, t, time, u in solution.elements:
            op = self.operations[i]
            for a, (b, sign) in enumerate(self.images[i]):
                if (i, a) not in base:
                    base[i, a] = self._action(label, op, b, sign)
                m = base[i, a] * time * self.signs[t][b]
                if not self.waves[b].real:
                    p = (u - self.q @ op.v[:3]) @ self.waves[b].n
                    m = _real(turn(p) * np.eye(len(m) // 2)) @ m
                P[at[b], at[a]] += m
        P /= len(solution.elements)
        if not own:
            return P
        Q = np.zeros_like(P)
        for b, wave in enumerate(self.waves):
            there = self._action(label, wave.first, b, 1)
            Q[at[b], at[b]] = there @ self.singles[wave.orbit].projector(
                label, solution.irreps[wave.orbit]) @ np.linalg.inv(there)
        return P @ Q

    def patterns(self, solution, size=1.0):
        """For each atom label a list of S (atoms, 3), one for each wave, to start a refinement
        from: only of these representations, with every free component different from zero."""
        rng, out = np.random.default_rng(3), {}
        for label in self.labels:
            P = self._fixed(solution, label, True)
            s = P @ rng.uniform(.4, 1, len(P))
            out[label] = []
            for wave, part in zip(self.waves, self._places(label)):
                x = s[part]
                x = x if wave.real else x[:len(x) // 2] + 1j * x[len(x) // 2:]
                out[label].append(x.reshape(-1, 3))
        C = self.structure.cell.direct / self.structure.cell.lengths[:, None]
        largest = max(np.sqrt(sum(np.linalg.norm(f(s) @ C, axis=1)**2 for s in waves
                                  for f in (np.real, np.imag))).max() for waves in out.values())
        return {k: [s * size / max(largest, 1e-9) for s in v] for k, v in out.items()}

    def model(self, solution, size=1.0, ions=None):
        """The structure in the group, with the atoms that are no longer equivalent."""
        st, pattern, group = self.structure, self.patterns(solution, size), solution.group
        M, count, atoms = self.supercell, {}, []
        to = np.linalg.inv(M).T
        cell = type(st.cell)(*(st.cell.lengths * np.diag(M)), *st.cell.parameters[3:])
        for atom, _, x, p in separate(st, group, M):
            root = self.roots[atom.label]
            count[root] = number = count.get(root, 0) + 1
            more = {}
            if atom.label in self.labels:
                j, T = self.singles[0]._find(self.sites[atom.label], x)
                total, waves = np.zeros(3), np.zeros((len(group.waves), 2, 3))
                for wave, S in zip(self.waves, pattern[atom.label]):
                    if wave.real:
                        total += S[j].real * np.cos(2 * np.pi * wave.k @ T)
                        continue
                    z = S[j] * np.conj(turn(wave.k @ T)) * turn(wave.n @ self.q @ x)
                    k, sign = self._row(group, wave.n)
                    while k >= len(waves):
                        waves = np.concatenate([waves, np.zeros((1, 2, 3))])
                    waves[k] += [-sign * z.imag, z.real]
                if not self.moments:
                    x = x + total / st.cell.lengths
                    if self.d:
                        more["disp"] = waves / st.cell.lengths
                else:
                    more["ion"] = (ions or {}).get(root) or atom.ion or atom.element
                    if len(waves) == 0 or any(w.real for w in self.waves):
                        more["moment"] = total
                    if self.d:
                        more["moment_mod"] = waves
            new = copied(atom, 1, to @ x, p, **more)
            new.label = root if number == 1 else f"{root}_{number}"
            new.anharmonic = np.array(anharmonic.turned(new.anharmonic, to))
            atoms.append(new)
        return Structure(cell, group, atoms, "neutron" if self.moments else st.radiation,
                         st.wavelength)

    @staticmethod
    def _row(group, n):
        """The row of the wave with the argument n.x4 among those of the group, and its sign."""
        if group.d == 1:
            return abs(int(n[0])) - 1, 1 if n[0] > 0 else -1
        for sign in (1, -1):
            hit = np.flatnonzero((group.waves == sign * n).all(axis=1))
            if len(hit):
                return int(hit[0]), sign
        raise AssertionError(n)


def _same(structure):
    """Whether a vector is in the reciprocal lattice."""
    lattice = [op.v[:3] for op in structure.group.operations
               if (op.R3 == np.eye(3, dtype=int)).all()]
    return lambda h: whole(h) and all(whole(h @ c) for c in lattice)


def star(structure, *vectors):
    """The arms of the stars of these k: the waves into which the space group turns them, each with
    its opposite counted once. The first is the first k."""
    same = _same(structure)
    arms = []
    for k, op in product(np.asarray(vectors, float), structure.group.operations):
        arm = k @ op.R3
        if not any(same(arm - a) or same(arm + a) for a in arms):
            arms.append(arm)
    return arms


def choices(structure, arms, n):
    """The ways to take n arms of a star, one of each set that the space group turns into each
    other: tuples of their numbers."""
    same = _same(structure)
    moves = {tuple(next(j for j, b in enumerate(arms) if same(a @ op.R3 - b) or
                        same(a @ op.R3 + b)) for a in arms) for op in structure.group.operations}
    out, seen = [], set()
    for which in combinations(range(len(arms)), n):
        if which not in seen:
            out.append(which)
            seen.update(tuple(sorted(m[i] for i in which)) for m in moves)
    return out


def _shift(x, J, size):
    """A wave moved forward by x periods."""
    if J is None:
        return np.eye(size) * np.round(np.cos(2 * np.pi * x))
    return np.cos(2 * np.pi * x) * np.eye(size) - np.sin(2 * np.pi * x) * J
