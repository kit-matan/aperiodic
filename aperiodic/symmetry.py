"""Superspace (3+d)-dimensional symmetry, with time reversal.

Every operation is stored in 3 + d dimensions, x4 = q.r + t. Ordinary structures use the
same code with an inert fourth coordinate, so there is one structure-factor routine and
not two. An operation acts on superspace coordinates as x' = R x + v, with

    R = [[R3, 0], [M, E]],     q R3 = M + E q.

The last identity is what makes an operation compatible with the modulation vectors, and
`SuperspaceGroup` refuses a set of operations that breaks it. With one vector, E is eps = +1 or
-1. With d > 1 of them `q` holds one in each row, and E is a matrix of whole numbers.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations, product
import re

import numpy as np

_NAMES = {"x1": 0, "x2": 1, "x3": 2, "x4": 3, "x5": 4, "x6": 5, "x": 0, "y": 1, "z": 2, "t": 3}
_TERM = re.compile(r"([+-]?)(?:((?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?)\*?)?(x[1-6]|[xyzt])?")
MOST = 6                             # dimensions


@dataclass(frozen=True)
class Operation:
    R: np.ndarray
    v: np.ndarray
    time: int = 1

    @property
    def R3(self):
        return self.R[:3, :3]

    @property
    def eps(self):
        if len(self.R) > 4:
            raise ValueError("with several modulation vectors there is no eps, but a matrix")
        return int(self.R[3, 3])

    @property
    def E(self):
        return self.R[3:, 3:]

    @property
    def det(self):
        return int(round(np.linalg.det(self.R3)))

    def __matmul__(self, other):
        return Operation(self.R @ other.R, (self.R @ other.v + self.v) % 1.0,
                         self.time * other.time)

    def key(self):
        v = np.round((self.v % 1.0) * 720).astype(int) % 720
        return tuple(self.R.ravel()) + tuple(v) + (self.time,)

    def __str__(self):
        out = []
        for row, shift in zip(self.R, self.v):
            s = ""
            for k, c in enumerate(row, 1):
                name = f"x{k}"
                if c:
                    s += ("-" if c < 0 else "+" if s else "")
                    s += (f"{abs(c)}" if abs(c) != 1 else "") + name
            f = Fraction(float(shift % 1.0)).limit_denominator(48)
            if f % 1:
                s += f"+{f}"
            out.append(s or "0")
        return ",".join(out) + (",+1" if self.time > 0 else ",-1")


def _expression(text):
    row, shift, pos = np.zeros(MOST, int), 0.0, 0
    text = text.replace(" ", "").lower()
    if not text:
        raise ValueError("empty coordinate expression")
    while pos < len(text):
        m = _TERM.match(text, pos)
        if m.end() == pos or not (m.group(2) or m.group(3)):
            raise ValueError(f"cannot read '{text}' at position {pos}")
        sign = -1 if m.group(1) == "-" else 1
        number = Fraction(m.group(2)) if m.group(2) else None
        if m.group(3):
            coefficient = number if number is not None else 1
            if coefficient != int(coefficient):
                raise ValueError(f"non-integer rotation part in '{text}'")
            row[_NAMES[m.group(3)]] += sign * int(coefficient)
        else:
            shift += sign * float(number)
        pos = m.end()
    return row, shift


def parse_operation(text, d=1):
    """'x,y,z', '-x1,x2+1/2,x3,-x4+1/2' and either of them followed by ,+1 or ,-1; `d` is the
    number of modulation vectors."""
    parts = [p.strip() for p in str(text).strip().strip("'\"").split(",")]
    time = 1
    if len(parts) > 3 and parts[-1].lower() in ("+1", "1", "-1", "m", "+m", "-m"):
        time = -1 if parts.pop().startswith("-") else 1
    if len(parts) not in (3, 3 + d):
        raise ValueError(f"operation '{text}' has {len(parts)} coordinates, expected 3 or {3 + d}")
    if len(parts) == 3:
        parts += [f"x{k}" for k in range(4, 4 + d)]
    rows, shifts = zip(*(_expression(p) for p in parts))
    R = np.array(rows, int)
    if R[:, 3 + d:].any():
        raise ValueError(f"'{text}' has more coordinates than the {3 + d} of superspace")
    R = R[:, :3 + d]
    if R[:3, 3:].any():
        raise ValueError(f"'{text}' mixes x4 into an external coordinate")
    if any(abs(round(np.linalg.det(part))) != 1 for part in (R[3:, 3:], R[:3, :3])):
        raise ValueError(f"'{text}' is not a symmetry operation")
    return Operation(R, np.array(shifts) % 1.0, time)


def alike(operations, inverted=True, apart=False):
    """The operations in lists of those with the same R or, if `inverted`, -R, and the sign of
    each: they differ in a phase for each reflection, and those of -R give the complex conjugate.
    `apart`: each by itself."""
    kinds = {}
    for number, op in enumerate(operations):
        key, sign = number, 1
        if not apart:
            R = np.asarray(op.R, int)
            sign = int(np.sign(R.flat[np.flatnonzero(R)[0]])) if inverted else 1
            key = (sign * R).tobytes()
        kinds.setdefault(key, []).append((sign, op))
    return list(kinds.values())


class Kinds:
    """`alike` for the operations of a group, as arrays for the compiled loops: the rotations of the
    indices, where the operations of each kind start, and the shift of every operation, whether it
    has -R, and its time reversal, relative to the first of its kind."""

    def __init__(self, operations, apart):
        self.of, self.apart = operations, apart
        self.lists = alike(operations, apart=apart)
        flat = [(sign != group[0][0], op, op.time * group[0][1].time)
                for group in self.lists for sign, op in group]
        self.rotations = np.array([group[0][1].R.ravel() for group in self.lists], float)
        self.start = np.cumsum([0] + [len(group) for group in self.lists]).tolist()
        self.shifts = np.array([op.v for _, op, _ in flat], float)
        self.opposite = np.array([v for v, _, _ in flat], bool)
        self.times = np.array([v for _, _, v in flat], float)


class SuperspaceGroup:
    """A closed set of operations, modulo the superspace lattice translations."""

    MAX_ORDER = 1536

    def __init__(self, generators, q=None, t0=None, supercell=None, waves=None):
        """With `t0` the structure is commensurate, see `_lock_in`; `waves`, see `harmonics`."""
        self.modulated = q is not None
        self.q = np.zeros(3) if q is None else np.array(q, float)
        if self.q.shape == (1, 3):
            self.q = self.q[0]
        if self.q.shape not in {(3,), (2, 3), (3, 3)}:
            raise ValueError("q needs three numbers, or two or three rows of them")
        self.d = len(self.vectors)
        self.dimension = 3 + self.d
        self.commensurate = t0 is not None
        if self.commensurate:
            self._rational()
        if waves is not None and self.d == 1:
            raise ValueError("'waves' are for a structure with several modulation vectors")
        self.waves = np.eye(self.d, dtype=int) if waves is None else np.array(waves)
        if self.waves.ndim != 2 or self.waves.shape[1] != self.d or \
                (self.waves != np.round(self.waves)).any() or not self.waves.any(axis=1).all() or \
                len({max(tuple(w), tuple(-w)) for w in self.waves}) < len(self.waves):
            raise ValueError(f"each of 'waves' has {self.d} whole numbers, and no wave comes twice")
        self.waves = self.waves.astype(int)
        identity = parse_operation("x1,x2,x3", self.d)
        gens = [g if isinstance(g, Operation) else parse_operation(g, self.d) for g in generators]
        ops = {identity.key(): identity}
        frontier = [identity]
        while frontier:
            new = []
            for a in frontier:
                for g in gens:
                    p = g @ a
                    if p.key() not in ops:
                        ops[p.key()] = p
                        new.append(p)
                        if len(ops) > self.MAX_ORDER:
                            raise ValueError("the operations do not close into a group")
            frontier = new
        self.operations = list(ops.values())
        self._check()
        if self.commensurate:
            self._lock_in(t0, supercell)

    @property
    def vectors(self):
        """The modulation vectors, one in each row."""
        return np.atleast_2d(self.q)

    @property
    def q_names(self):
        return [f"q{k}" if self.d == 1 else f"q{j}{k}" for j in range(1, self.d + 1)
                for k in (1, 2, 3)]

    def whole(self, H):
        """Rows of indices with zeros for the satellite indices that they lack."""
        H = np.atleast_2d(np.asarray(H))
        if H.shape[1] > self.dimension:
            raise ValueError(f"{H.shape[1]} indices, but the structure has {self.d} modulation "
                             "vector" + "s" * (self.d > 1))
        return np.pad(H, ((0, 0), (0, self.dimension - H.shape[1])))

    def scattering(self, H):
        """h + m q for rows of indices, in units of a*, b*, c*."""
        return H[:, :3] + H[:, 3:] @ self.vectors

    @property
    def combinations(self):
        """`waves`, or None when they are simply the harmonics of one modulation vector."""
        return self.waves if self.d > 1 else None

    # The harmonics of the modulation functions ------------------------------------------
    def harmonics(self, n):
        """The first n waves, as rows of whole numbers: wave k has the argument waves[k].x4."""
        if self.d == 1:
            return np.arange(1, n + 1)[:, None]
        if n > len(self.waves):
            raise ValueError(f"an atom has {n} waves, but only {len(self.waves)} are defined "
                             "under 'waves'")
        return self.waves[:n]

    def turned_waves(self, op, n):
        """Which wave an operation makes of each of the first n, and with what sign."""
        if self.d == 1:
            return np.arange(n), np.full(n, op.eps)
        waves = self.harmonics(n)
        out = np.round(waves @ np.linalg.inv(op.E)).astype(int)
        to, sign = np.zeros(n, int), np.ones(n, int)
        for k, w in enumerate(out):
            for s in (1, -1):
                hit = np.flatnonzero((waves == s * w).all(axis=1))
                if len(hit):
                    to[k], sign[k] = hit[0], s
                    break
            else:
                raise ValueError(f"{op} turns wave {waves[k].tolist()} into {w.tolist()}, so an "
                                 "atom that has the one needs the other as well")
        return to, sign

    def _check(self):
        for op in self.operations:
            if not self.modulated:
                if op.eps != 1 or op.R[3, :3].any() or op.v[3] % 1.0:
                    raise ValueError(f"{op} acts on x4 but the structure has no modulation vector")
                continue
            wanted = self.vectors @ op.R3
            if not np.allclose(wanted, op.R[3:, :3] + op.E @ self.vectors, atol=2e-4):
                raise ValueError(f"{op} is not compatible with q = {self.q.tolist()}")
        identity = np.eye(self.dimension, dtype=int)
        for op in self.operations:
            if op.time < 0 and not op.v.any() and (op.R == identity).all():
                self.grey = True
                return
        self.grey = False

    @classmethod
    def from_symbol(cls, symbol):
        import gemmi
        sg = gemmi.find_spacegroup_by_name(symbol)
        if sg is None:
            raise ValueError(f"unknown space group '{symbol}'")
        return cls([o.triplet() for o in sg.operations()])

    def __len__(self):
        return len(self.operations)

    # Commensurate structures ----------------------------------------------------------
    # With a rational q the crystal is the section x4 = q.x + t0 of superspace, x running over
    # all space. In the basic cells x + n it shows only the `period` phases q.x + t0 + q.n,
    # and h k l m and h + j period q, m - j period are the same spot. With several q there are a
    # t0 and a phase for each, and the m with m1 q1 + m2 q2 ... whole take the place of j period.
    MOST = 2_000_000                     # combinations of m1, m2 ... that are listed

    def _rational(self):
        if not self.modulated:
            raise ValueError("a commensurate structure needs q")
        parts = [[Fraction(float(v)).limit_denominator(24) for v in q] for q in self.vectors]
        if any(abs(float(f) - v) > 5e-4 for fs, q in zip(parts, self.vectors)
               for f, v in zip(fs, q)):
            raise ValueError(f"q = {self.q.tolist()} is not a simple fraction of the lattice")
        self.q = np.reshape([[float(f) for f in fs] for fs in parts], self.q.shape)
        self.common = int(np.lcm.reduce([f.denominator for fs in parts for f in fs]))
        self.whole_q = np.reshape([[int(f * self.common) for f in fs] for fs in parts],
                                  self.q.shape)
        if self.d == 1:
            self.period = self.common
            return
        # the kinds of m, by m1 q1 + m2 q2 ... but for whole numbers, each with its simplest m
        if self.common**self.d > self.MOST:
            raise ValueError(f"q = {self.q.tolist()}: too large a supercell")
        m = np.indices((self.common,) * self.d).reshape(self.d, -1).T
        kind = self._kind(m)
        _, self._number = np.unique(kind, return_inverse=True)
        self._number = self._number.reshape(-1)
        near = m - self.common * (m > self.common // 2)
        order = np.lexsort((*-near.T[::-1], abs(near).sum(1), (near**2).sum(1)))
        self.period = int(self._number.max()) + 1
        self.simplest = np.zeros((self.period, self.d), int)
        self.simplest[self._number[order[::-1]]] = near[order[::-1]]

    def _kind(self, m):
        return (m @ self.whole_q % self.common) @ self.common**np.arange(3)

    @property
    def orders(self):
        """The satellite indices that name every spot once, in rows."""
        N = self.period
        return np.arange(-((N - 1) // 2), N // 2 + 1)[:, None] if self.d == 1 else self.simplest

    def _lock_in(self, t0, supercell):
        """Find the supercell, and the operations that are symmetry of the section t0."""
        t0 = np.array(t0, float).ravel()
        if len(t0) == 1 and not t0[0]:
            t0 = np.zeros(self.d)
        if len(t0) != self.d:
            raise ValueError(f"t0 needs {self.d} numbers, one for each modulation vector")
        self.t0, L = float(t0[0]) if self.d == 1 else t0, self.common
        q = self.whole_q.reshape(self.d, 3)
        reach = [np.arange(-(n // 2), n // 2 + 1) for n in
                 (L // np.gcd.reduce([L, *column]) for column in q.T)]
        cells = np.stack([g.ravel() for g in np.meshgrid(*reach, indexing="ij")], axis=1)
        cells = cells[np.argsort((cells**2).sum(1), kind="stable")]
        steps = cells @ q.T % L
        nearest = {}
        for k, cell in zip(map(tuple, steps.tolist()), cells):
            nearest.setdefault(k, cell)
        assert len(nearest) == self.period
        self.cells = np.array([nearest[k] for k in sorted(nearest)])     # one for each phase
        self.steps = np.array(sorted(nearest)) / L
        if self.d == 1:
            self.steps = self.steps[:, 0]
        self.section = []                # (operation, its translation in physical space)
        for op in self.operations:
            k = (op.E @ t0 + op.v[3:] - self.vectors @ op.v[:3] - t0) * L
            step = tuple((np.round(k).astype(int) % L).tolist())
            if (abs(k - np.round(k)) < 0.01).all() and step in nearest:
                self.section.append((op, op.v[:3] + nearest[step]))
        self.smallest = self._supercell()
        self.supercell = self.smallest if supercell is None else np.array(supercell, int)
        M = self.supercell
        if M.shape != (3, 3) or round(np.linalg.det(M)) != self.period or (M @ q.T % L).any():
            raise ValueError(f"the supercell needs three right-handed rows of whole numbers with "
                             f"q.n whole, and the volume of {self.period} basic cells")

    def _supercell(self):
        """The smallest cell in which the modulation is periodic; multiples along the axes if
        that is as small."""
        N, L, w = self.period, self.common, self.whole_q.reshape(self.d, 3).T
        simple = [L // int(np.gcd.reduce([L, *k])) for k in w]
        if np.prod(simple) == N:
            return np.diag(simple)
        n = np.arange(-N, N + 1) if N < 13 else np.arange(-12, 13)
        cells = np.stack([g.ravel() for g in np.meshgrid(n, n, n, indexing="ij")], axis=1)
        cells = cells[(cells @ w % L == 0).all(axis=1) & cells.any(axis=1)]
        cells = cells[np.lexsort((*-cells.T[::-1], (cells**2).sum(1)))]
        first = cells[0]
        second = cells[np.cross(first, cells).any(axis=1)][0]
        volume = cells @ np.cross(first, second)
        third = cells[abs(volume) == N]
        if not len(third):               # they span too large a face: fall back
            return np.diag(simple)
        out = np.array([first, second, third[0]])
        return out if np.linalg.det(out) > 0 else -out

    def phases(self, op):
        """The t of the section that an atom shows in its image under `op`, up to `steps`."""
        if self.d == 1:
            return op.eps * (self.t0 + self.q @ op.v[:3] - op.v[3])
        return np.linalg.inv(op.E) @ (self.t0 + self.q @ op.v[:3] - op.v[3:])

    def kinds(self):
        """`alike` for the operations, with what the compiled loops need of them."""
        kept = self.__dict__.get("_kinds")
        if kept is None or kept.of is not self.operations or kept.apart != self.commensurate:
            kept = self._kinds = Kinds(self.operations, self.commensurate)
        return kept

    def section_key(self, op):
        """The same for operations that show the same phases."""
        if self.d == 1:
            return round(self.phases(op) * self.period % 1.0, 6) % 1.0
        return min(map(tuple, (np.round((self.phases(op) + self.steps) % 1.0, 6) % 1.0).tolist()))

    def sections(self):
        """Every t at which the independent atoms occur in the crystal."""
        if self.d == 1:
            t = np.add.outer([self.phases(op) for op in self.operations], self.steps).ravel()
            t = np.sort((t + 1e-7) % 1.0 - 1e-7)
            return t[np.r_[True, np.diff(t) > 1e-5]]
        first = {self.section_key(op): self.phases(op) for op in self.operations}
        t = np.concatenate([v + self.steps for v in first.values()])
        return (t + 1e-7) % 1.0 - 1e-7

    def canonical(self, H, parts=1):
        """The same name for a spot of a commensurate structure, m from -(period-1)/2 to
        period/2 or, with several modulation vectors, the simplest; H itself otherwise. H may be
        multiplied by `parts`."""
        H = np.atleast_2d(H)
        if not self.commensurate:
            return H
        out = H.copy()
        if self.d > 1:
            m = np.floor_divide(2 * H[:, 3:] + parts, 2 * parts).astype(int)
            place = (m % self.common) @ self.common**np.arange(self.d)[::-1]
            away = m - self.simplest[self._number[place]]
            out[:, :3] += (away @ self.whole_q // self.common * parts).astype(out.dtype)
            out[:, 3:] -= (away * parts).astype(out.dtype)
            return out
        N = self.period * parts
        turns = (H[:, 3] + (N - 1) // 2) // N
        out[:, :3] += turns[:, None] * self.whole_q * parts
        out[:, 3] -= turns * N
        return out

    def nearest(self, H):
        """The spot nearest to each row of indices that need not be whole, and how far away it
        is, in units of h, k and l."""
        if not self.commensurate:
            whole = np.round(H).astype(int)
            D = H - whole
            return whole, self.scattering(D)
        Q = self.scattering(H)
        nearest = np.round(Q @ self.smallest.T) @ np.linalg.inv(self.smallest).T
        return self.indices(nearest), Q - nearest

    def indices(self, Q):
        """h k l m of the spots of a commensurate structure at Q, in units of h, k and l."""
        out, left = np.zeros((len(Q), self.dimension), int), np.ones(len(Q), bool)
        for m in self.orders:
            h = Q - m @ self.vectors
            hit = left & (abs(h - np.round(h)) < 1e-6).all(axis=1)
            out[hit] = np.column_stack([np.round(h[hit]), np.tile(m, (hit.sum(), 1))]).astype(int)
            left &= ~hit
        assert not left.any()
        return out

    # Reflections ----------------------------------------------------------------------
    def little(self, H):
        """(operation, rows of H that it maps onto themselves, their phases over 2 pi)."""
        H = self.whole(H).astype(int)
        if not self.commensurate:
            for op in self.operations:
                same = (H @ op.R == H).all(axis=1)
                yield op, same, H[same] @ op.v
            return
        H = self.canonical(H)
        for op, w in self.section:
            same = (self.canonical(H @ op.R) == H).all(axis=1)
            yield op, same, self.scattering(H[same]) @ w

    def absent(self, H):
        """Systematic absences for nuclear reflections H (n, 4)."""
        out = np.zeros(len(np.atleast_2d(H)), bool)
        for _, same, phase in self.little(H):
            out[same] |= abs(phase - np.round(phase)) > 1e-6
        return out

    def centric(self):
        """Whether the structure is its own mirror image through a point."""
        return any((op.R3 == -np.eye(3)).all() for op in self.operations)

    def laue_rotations(self, friedel=True):
        ops = [op for op, _ in self.section] if self.commensurate else self.operations
        rots = {tuple(op.R.ravel()): op.R for op in ops}
        if friedel:
            for R in list(rots.values()):
                rots.setdefault(tuple((-R).ravel()), -R)
        return list(rots.values())

    def representative(self, H, friedel=True, rotations=None, parts=1):
        """The same row of indices for every member of an equivalent set. H may be multiplied by
        `parts`."""
        H = self.canonical(np.atleast_2d(H).astype(np.int64), parts)
        base = 4 * int(abs(H).max(initial=0)) + 9
        if self.commensurate:
            base += 4 * parts * self.d * int(abs(self.whole_q).max())
        weights = np.array([base**k for k in range(self.dimension)][::-1], dtype=np.int64)
        best, best_key = H.copy(), H @ weights
        for R in self.laue_rotations(friedel) if rotations is None else rotations:
            image = self.canonical(H @ R, parts)
            key = image @ weights
            better = key > best_key
            best[better], best_key[better] = image[better], key[better]
        return best

    def satellites(self, H):
        """The kind of each satellite: its indices m without signs of the operations and of
        Friedel's law, as rows; for one modulation vector just its order."""
        m = np.atleast_2d(H)[:, 3:].astype(int)
        turns = {tuple(op.E.ravel()): op.E for op in self.operations}.values()
        ways = np.stack([s * m @ E for E in turns for s in (1, -1)])
        base = 2 * int(abs(ways).max(initial=0)) + 1
        key = ways @ np.array([base**k for k in range(self.d)][::-1])
        return np.take_along_axis(ways, key.argmax(axis=0)[None, :, None], axis=0)[0]

    def turn_of(self, T):
        """(M, E) with q T = M + E q, as nearly as whole signs and exchanges of the q allow, for a
        3x3 matrix T that acts on h + m q."""
        ways = []
        for order in permutations(range(self.d)):
            for signs in product((1, -1), repeat=self.d):
                E = np.eye(self.d)[list(order)] * np.array(signs)[:, None]
                M = self.vectors @ T - E @ self.vectors
                ways.append((abs(M - np.round(M)).max(), len(ways), M, E))
        return min(ways)[2:]
