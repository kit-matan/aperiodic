"""The groups between a parent and a subgroup, and what they mean for a pair of structures.

H is the subgroup of G. The group G acts on the cosets g H, of which there are as many as the index,
and every group K between the two is a set of cosets that G moves as a whole or not at all: a block
of this action with H itself in it. The smallest block that holds H and one more coset is found by
putting together what the generators of G bring together, and joining such blocks gives all others.
No list of subgroups is needed, and the lattice may change along with the rotations.

All operations are pairs (R, v) in the axes of the parent; a lattice has its vectors in rows.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from itertools import product

import numpy as np

from .cell import Cell
from .lookup import Lookup, inside
from .supergroups import primitive, standard
from .symmetry import Operation, SuperspaceGroup
from .wyckoff import setting

MOST_COSETS = 1200                       # the largest index
MOST_GROUPS = 3000                       # groups between the two
ONE = np.eye(3)


def reduced(operations):
    """(one (R, v) for each rotation, the lattice) of the operations of a space group."""
    first, shifts = {}, []
    for op in operations:
        first.setdefault(op.R3.tobytes(), (op.R3.astype(float), op.v[:3]))
        if (op.R3 == ONE).all():
            shifts.append(op.v[:3])
    return list(first.values()), primitive(shifts, ONE)


def in_axes(ops, lattice, P, origin):
    """Operations and lattice in the axes P (columns) with their origin, in the old axes."""
    back = np.linalg.inv(P)
    out = []
    for R, v in ops:
        turned = P @ R @ back
        out.append((turned, P @ v + origin - turned @ origin))
    return out, lattice @ P.T


def group_of(ops, lattice, P, origin):
    """The `SuperspaceGroup` in the axes P with this origin."""
    back, listed = np.linalg.inv(P), []
    size = int(round(abs(np.linalg.det(P) / np.linalg.det(lattice))))
    rows = lattice @ back.T
    shifts = {}
    for n in product(range(size), repeat=3):
        t = n @ rows % 1
        t = np.where(t > 1 - 1e-6, 0, t)
        shifts.setdefault(tuple(np.round(t, 5)), t)
        if len(shifts) == size:
            break
    for R, v in ops:
        R3 = np.round(back @ R @ P)
        v3 = back @ (v + R @ origin - origin)
        for t in shifts.values():
            w = _tidy((v3 + t) % 1) % 1
            full = np.eye(4)
            full[:3, :3] = R3
            listed.append(Operation(full, np.append(w, 0)))
    return SuperspaceGroup([str(op) for op in listed])


def _tidy(v, by=48):
    near = np.round(np.asarray(v, float) * by) / by
    return np.where(abs(v - near) < 2e-5, near, v)


def _whole(n):
    return abs(n - np.round(n)) < 1e-4


def _plain(v):
    """The smaller, the plainer: few and small numbers, few minus signs, the diagonal."""
    v = np.asarray(v)
    own = float(np.trace(v)) if v.ndim == 2 else 0.0
    return (int((abs(v) > 1e-9).sum()), round(float(abs(v).sum()), 4), int((v < -1e-9).sum()),
            -round(own, 4), tuple(np.round(-v.ravel(), 4)))


@lru_cache(None)
def _turns(hexagonal):
    """The rotations of a cube, or of a hexagonal prism in its axes."""
    first = ([[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    if hexagonal:
        first = ([[1, -1, 0], [1, 0, 0], [0, 0, 1]], [[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    out = {tuple(ONE.ravel()): ONE}
    new = list(out.values())
    while new:
        new = [A @ np.array(B, float) for A in new for B in first]
        new = list({tuple(A.ravel()): A for A in new if tuple(A.ravel()) not in out}.values())
        out.update({tuple(A.ravel()): A for A in new})
    return list(out.values())


SHIFTS = np.array(sorted({*product((0, .25, .5, .75), repeat=3),
                          *product((0, 1 / 3, 2 / 3), (0, 1 / 3, 2 / 3), (0, .5))}))


@dataclass(eq=False)
class Between:
    """One group K of the tree."""
    graph: object
    block: np.ndarray                    # which cosets of H are in it
    index: int                           # in G
    own: tuple | None = None             # (P, origin) to describe it with; else the standard one
    below: list = field(default_factory=list)       # the largest groups inside it
    above: list = field(default_factory=list)
    alike: int = 1                       # how many of them the symmetry of H in G makes equal

    @cached_property
    def _content(self):
        g, shifts, ops = self.graph, [], {}
        first = np.linalg.inv(g.sub)
        for n in np.flatnonzero(self.block):
            R, v = g.reps[n]
            for S, w in g.small:
                T, u = np.round(R @ S) + 0.0, R @ w + v
                ops.setdefault(tuple(T.ravel()), (T, u))
                if (T == ONE).all():
                    shifts.append(u @ first)
        return list(ops.values()), primitive(shifts, g.sub @ g.direct) @ g.sub

    ops = property(lambda self: self._content[0], doc="One (R, v) for each rotation.")
    lattice = property(lambda self: self._content[1])
    direct = property(lambda self: self.graph.direct)

    @cached_property
    def _standard(self):
        """(number, symbol, P, origin), the axes as they come."""
        B = self.lattice if np.linalg.det(self.lattice) > 0 else -self.lattice
        back = np.linalg.inv(B.T)
        number, name, rows, origin = standard(
            B @ self.direct, [(np.round(back @ R @ B.T), back @ v) for R, v in self.ops])
        P, p = B.T @ rows.T, B.T @ origin
        if self.own:
            P, p = self.own
            known = setting(group_of(self.ops, self.lattice, P, p).operations)
            name = known.xhm() if known else f"({name})"
        return number, name, _tidy(P), _tidy(p)

    @cached_property
    def _axes(self):
        """(P, origin): of all axes along the same edges that give the same coordinate triplets the
        plainest ones."""
        _, _, P, p = self._standard
        if self.own:
            return P, p
        back, turns = np.linalg.inv(P), _turns(143 <= self.number <= 194)
        first = {tuple(np.round(back @ R @ P).ravel() + 0.0): back @ (v + R @ p - p)
                 for R, v in self.ops}
        few = [(np.array(key).reshape(3, 3), first[key]) for key in
               (tuple(np.round(back @ R @ P).ravel() + 0.0) for R, _ in Graph._few(self.ops))]
        whole = np.linalg.inv(self.lattice @ back.T)             # the lattice gets whole numbers
        free = np.mean([R for R, _ in self.ops], axis=0)
        corners = np.array(list(product((-1, 0, 1), repeat=3))) @ self.lattice
        best = None
        for A in turns:
            unturn, good = np.linalg.inv(A), np.ones(len(SHIFTS), bool)
            if not _whole(self.lattice @ back.T @ unturn.T @ whole).all():
                continue
            for R, v in few:
                other = first.get(tuple(np.round(unturn @ R @ A).ravel() + 0.0))
                if other is None:
                    good[:] = False
                    break
                gone = (SHIFTS @ (R - ONE).T + v) @ unturn.T - other
                good &= _whole(gone @ whole).all(axis=1)
            for s in SHIFTS[good]:
                q = p + P @ s
                q = P @ inside(_tidy(back @ (q - free @ q)))
                q = min((_tidy(q + c) + 0.0 for c in corners), key=_plain)
                new = _tidy(P @ A) + 0.0
                worth = (_plain(new), _plain(q))
                if best is None or worth < best[0]:
                    best = worth, (new, q)
        return best[1]

    number = property(lambda self: self._standard[0])
    name = property(lambda self: self._standard[1])
    P = property(lambda self: self._axes[0])
    origin = property(lambda self: self._axes[1])

    @property
    def symbol(self):
        """Short: without spaces and the ones of a monoclinic symbol."""
        parts = self.name.split(":")[0].split()
        if 2 < self.number < 16 and len(parts) == 4:
            parts = [parts[0], *[p for p in parts[1:] if p != "1"]]
        return "".join(parts)

    @cached_property
    def group(self):
        return group_of(self.ops, self.lattice, self.P, self.origin)

    @cached_property
    def cell(self):
        rows = self.P.T @ self.direct
        size = np.linalg.norm(rows, axis=1)
        angle = [np.degrees(np.arccos(np.clip(rows[i] @ rows[j] / size[i] / size[j], -1, 1)))
                 for i, j in ((1, 2), (0, 2), (0, 1))]
        return Cell(*np.round(size, 6), *np.round(angle, 5))

    @cached_property
    def lookup(self):
        return Lookup(self.group, self.cell)

    def step(self, other):
        """What leads from here to a largest subgroup: ("t", "k" or "i", index)."""
        times = other.index // self.index
        if len(other.ops) < len(self.ops):
            return "t", times
        return ("i" if _type(self.number) == _type(other.number) else "k"), times


PAIRS = {78: 76, 95: 91, 96: 92, 145: 144, 153: 151, 154: 152, 170: 169, 172: 171, 179: 178,
         181: 180, 213: 212}             # mirror images of each other


def _type(number):
    return PAIRS.get(number, number)


class Graph:
    """All groups from G down to H. `parent` and `child`: (operations, lattice) of `reduced`, both
    in the axes of G, whose lengths are in `direct`."""

    def __init__(self, parent, child, direct, own=None):
        (self.ops, self.lattice), (self.small, self.sub) = parent, child
        self.direct = np.asarray(direct, float)
        size = len(self.ops) / len(self.small) * abs(
            np.linalg.det(self.sub) / np.linalg.det(self.lattice))
        self.index = int(round(size))
        if abs(size - self.index) > 1e-6 or not self._inside():
            raise ValueError("the second group is no subgroup of the first in these axes")
        if self.index > MOST_COSETS:
            raise ValueError(f"the index {self.index} is too large; at most {MOST_COSETS}")
        self._cosets()
        self._blocks(own)

    def _inside(self):
        """Is H in G?"""
        first = {tuple(np.round(R).ravel()): v for R, v in self.ops}
        back = np.linalg.inv(self.lattice)
        shifts = [t for t in self.sub]
        for R, v in self.small:
            w = first.get(tuple(np.round(R).ravel() + 0.0))
            if w is None:
                return False
            shifts.append(v - w)
        n = np.array(shifts) @ back
        return abs(n - np.round(n)).max() < 2e-3

    # Cosets ------------------------------------------------------------------------------------
    def _key(self, R, v):
        """The same for all elements of g H: the one with the smallest rotation, and its shift
        modulo the lattice that H has there."""
        best = None
        for S, w in self.small:
            T = np.round(R @ S).astype(int)
            t = tuple(T.ravel().tolist())
            if best is None or t < best[0]:
                best = t, T, R @ w + v
        _, T, u = best
        n = np.linalg.solve(self.sub.T, np.linalg.solve(T.astype(float), u))
        n = np.round(n * 720).astype(int) % 720
        return best[0], tuple((np.round(n / 5).astype(int) % 144).tolist())

    def number(self, R, v):
        return self.where[self._key(R, v)]

    @staticmethod
    def _few(ops):
        """A few of the operations, whose rotations give all others."""
        out, have = [], {tuple(np.eye(3).ravel())}
        for R, v in sorted(ops, key=lambda e: (np.trace(e[0]), -abs(e[0]).sum())):
            if tuple(np.round(R).ravel() + 0.0) in have:
                continue
            out.append((R, v))
            have = {tuple(np.eye(3).ravel())}
            grown = [np.eye(3)]
            while grown:
                new = []
                for a in grown:
                    for S, _ in out:
                        b = np.round(S @ a) + 0.0
                        if tuple(b.ravel()) not in have:
                            have.add(tuple(b.ravel()))
                            new.append(b)
                grown = new
        return out

    def permutation(self, R, v):
        """What an operation makes of the cosets."""
        return np.array([self.number(R @ S, R @ w + v) for S, w in self.reps])

    def _cosets(self):
        self.reps, self.where = [(np.eye(3), np.zeros(3))], {}
        self.where[self._key(*self.reps[0])] = 0
        gens = [*self._few(self.ops), *[(ONE, t) for t in self.lattice]]
        moves, came = [[] for _ in gens], [None]
        n = 0
        while n < len(self.reps):
            R, v = self.reps[n]
            for g, (S, w) in enumerate(gens):
                A, a = np.round(S @ R), S @ v + w
                key = self._key(A, a)
                if key not in self.where:
                    self.where[key] = len(self.reps)
                    self.reps.append((A, a))
                    came.append((g, n))
                moves[g].append(self.where[key])
            n += 1
            if len(self.reps) > self.index:
                raise RuntimeError("more cosets than the index")
        if len(self.reps) != self.index:
            raise RuntimeError(f"{len(self.reps)} cosets for the index {self.index}")
        moves = np.array(moves)
        # [n, m]: the coset of (representative n) times (representative m)
        self.table = np.zeros((self.index, self.index), int)
        self.table[0] = np.arange(self.index)
        for n, (g, before) in enumerate(came[1:], 1):
            self.table[n] = moves[g][self.table[before]]

    # Blocks ------------------------------------------------------------------------------------
    def _orbit(self, turns):
        """The cosets that H becomes under these permutations: a block, if those of H are among
        them."""
        have = np.zeros(self.index, bool)
        have[0], size = True, 0
        while (now := have.sum()) > size:
            size = now
            for turn in turns:
                have[turn[have]] = True
        return have

    def _blocks(self, own):
        fixed = [self.permutation(*e) for e in self._few(self.small)] + \
            [self.permutation(ONE, t) for t in self.sub]
        # one more coset x with H; the generators found so far stand beside each block
        least = {}
        for n in range(1, self.index):
            block = self._orbit([*fixed, self.table[n]])
            least.setdefault(block.tobytes(), (block, n))
        found = {self._orbit(fixed).tobytes(): ()}
        found.update({key: (n,) for key, (_, n) in least.items()})
        new = {key: block for key, (block, _) in least.items()}
        while new:
            more = {}
            for key, block in new.items():
                for other, n in least.values():
                    if block[n]:
                        continue
                    more_of_it = (*found[key], n)
                    joined = self._orbit([*fixed, *[self.table[k] for k in more_of_it]])
                    if (name := joined.tobytes()) not in found:
                        found[name], more[name] = more_of_it, joined
                if len(found) > MOST_GROUPS:
                    raise ValueError(f"more than {MOST_GROUPS} groups lie between the two")
            new = more
        blocks = np.array([np.frombuffer(key, bool) for key in found])
        order = sorted(range(len(blocks)), key=lambda n: (-blocks[n].sum(), (~blocks[n]).tobytes()))
        blocks = blocks[order]
        self.groups = [Between(self, b, self.index // int(b.sum())) for b in blocks]
        self.top, self.bottom = self.groups[0], self.groups[-1]
        self.top.own, self.bottom.own = (np.eye(3), np.zeros(3)), own
        full = blocks.astype(np.float32)
        within = full @ (1 - full).T == 0                       # [a, b]: a lies in b
        np.fill_diagonal(within, False)
        for n, g in enumerate(self.groups):
            down = np.flatnonzero(within[:, n])
            largest = down[~within[np.ix_(down, down)].any(axis=1)]
            g.below = [self.groups[m] for m in largest]
            for h in g.below:
                h.above.append(g)
        self._classes(blocks, fixed)

    def _classes(self, blocks, fixed):
        """`classes`: groups that an operation of G that leaves H as it is turns into each other."""
        still = np.flatnonzero(np.all([turn == np.arange(self.index) for turn in fixed], axis=0))
        turns = []                                      # g H -> x g x^-1 H, coset by coset
        for x in still:
            back = int(np.flatnonzero(self.table[x] == 0)[0])
            turns.append(self.table[x][self.table[:, back]])
        self.classes, self.class_of = [], {}
        by = {b.tobytes(): g for b, g in zip(blocks, self.groups)}
        for block, g in zip(blocks, self.groups):
            if g in self.class_of:
                continue
            members = [g]
            for turn in turns:
                same = np.zeros(self.index, bool)
                same[turn[block]] = True
                other = by[same.tobytes()]
                if other not in members:
                    members.append(other)
            for m in members:
                self.class_of[m], m.alike = len(self.classes), len(members)
            self.classes.append(members)

    # Ways --------------------------------------------------------------------------------------
    def way(self, worth=None, through=()):
        """A chain of largest subgroups from G to H: of the shortest ones the best by the sum of
        `worth`, a function of the groups. `through`: tests that groups on the way must meet."""
        through = list(through)
        best = {}

        def meets(g):
            return frozenset(n for n, test in enumerate(through) if test(g))
        for g in reversed(self.groups):
            own = meets(g)
            options = defaultdict(lambda: None)
            if g is self.bottom:
                options[own] = (0, 0.0, [g])
            for h in g.below:
                for have, (steps, value, chain) in best[h].items():
                    entry = (steps + 1, value - (worth(g) if worth else 0), [g, *chain])
                    old = options[have | own]
                    if old is None or entry[:2] < old[:2]:
                        options[have | own] = entry
            best[g] = dict(options)
        found = best[self.top].get(frozenset(range(len(through))))
        return found[2] if found else None


def groups(parent, child, P=ONE, origin=(0, 0, 0), direct=None):
    """The `Graph` of two `SuperspaceGroup`; P and origin are the axes of the second in the
    first, `direct` the cell of the first, for which any that the group allows will do."""
    P, origin = np.asarray(P, float), np.asarray(origin, float)
    if direct is None:
        direct = np.linalg.cholesky(np.mean([op.R3.T @ op.R3 for op in parent.operations], axis=0))
    small = in_axes(*reduced(child.operations), P, origin)
    return Graph(reduced(parent.operations), small, direct, (P, origin))


# With structures ------------------------------------------------------------------------------
@dataclass
class Site:
    """An orbit of atoms under one group of the tree."""
    labels: list                         # of the atoms of the child in it
    parent: str                          # the atom of the parent that they come from
    letter: str
    multiplicity: int                    # in the cell of the group
    symmetry: str
    x: np.ndarray                        # of the first of `labels`, without any distortion
    moved: np.ndarray                    # with that part of it that the group allows


class Tree(Graph):
    """The groups between a structure and a distorted one; `modes` is their `Modes`."""

    def __init__(self, modes):
        self.modes = m = modes
        P, origin = m.P, m.origin
        small = in_axes(*reduced(m.child.group.operations), P, origin)
        super().__init__(reduced(m.parent.group.operations), small, m.parent.cell.direct,
                         (P, origin))
        self._field()
        self.sites = {}

    def _field(self):
        """Every atom in the primitive cell of the child: its place without distortion, in the axes
        of the parent, the shifts of the child itself and of every mode, and where each coset takes
        the atoms from."""
        m, back = self.modes, np.linalg.inv(self.sub.T)
        real = np.array([a.x for a in m.child.atoms]) - m.places
        shifts = np.stack([real, *[mode.shifts for mode in m.list]], axis=2)
        where, moves, self.of = [], [], []
        for i, x in enumerate(m.places):
            mine = []
            for R, v in self.small:
                y = R @ (m.P @ x + m.origin) + v
                if any(self._alike(y - z, back) for z in mine):
                    continue
                mine.append(y)
                where.append(y)
                moves.append(R @ m.P @ shifts[i])
                self.of.append(i)
        self.x, self.u, self.of = np.array(where), np.array(moves), np.array(self.of)
        self.first = [int(np.flatnonzero(self.of == i)[0]) for i in range(len(m.places))]
        places = self.x @ back.T
        # [n, a]: the atom that representative n brings to a; its shift comes with it
        self.source = np.zeros((self.index, len(self.x)), int)
        for n, (R, v) in enumerate(self.reps):
            now = (self.x - v) @ np.linalg.inv(R).T @ back.T
            d = now[:, None] - places[None]
            far = abs(d - np.round(d)).max(axis=2)
            self.source[n] = far.argmin(axis=1)
            if far.min(axis=1).max() > 1e-3:
                raise RuntimeError("an operation of the parent moves an atom to no place")

    @staticmethod
    def _alike(d, back):
        n = back @ d
        return abs(n - np.round(n)).max() < 1e-3

    def allowed(self, g):
        """The part of all shifts that the group allows: their mean over its cosets."""
        out = np.zeros_like(self.u)
        for n in np.flatnonzero(g.block):
            out += np.einsum("ij,ajm->aim", self.reps[n][0], self.u[self.source[n]])
        return out / g.block.sum()

    def _size(self, u):
        return ((np.einsum("aim,ix->axm", u, self.direct))**2).sum(axis=(0, 1))

    def share(self, g):
        """Which part of the sum of the squared shifts of the child the group allows, 0 to 1."""
        whole = self._size(self.u)[0]
        return float(self._size(self.allowed(g))[0] / whole) if whole > 1e-10 else 1.0

    @cached_property
    def irreps(self):
        """{group: names of the representations whose modes alone would leave just this group}."""
        own, out = defaultdict(list), defaultdict(list)
        for n, mode in enumerate(self.modes.list, 1):
            own[mode.irrep].append(n)
        kept = [(g, self._size(self.allowed(g))) for g in self.groups]
        full = self._size(self.u)
        for name, numbers in own.items():
            good = [g for g, size in kept if all(size[n] > (1 - 1e-6) * full[n] for n in numbers)]
            out[good[0]].append(name)
        return dict(out)

    def sites_of(self, g):
        if g in self.sites:
            return self.sites[g]
        up, m = list(range(len(self.modes.places))), self.modes
        for n in np.flatnonzero(g.block):
            for a, b in enumerate(self.of[self.source[n][self.first]]):
                low, high = sorted((up[a], up[int(b)]))
                up = [low if v == high else v for v in up]
        u, out = self.allowed(g)[:, :, 0], []
        back = np.linalg.inv(g.P)
        for root in dict.fromkeys(up):
            members = [i for i, v in enumerate(up) if v == root]
            k = self.first[members[0]]
            x = _tidy(back @ (self.x[k] - g.origin))
            shift = -np.floor(x + 1e-6) if g is not self.bottom else np.zeros(3)
            place = g.lookup.at(x)
            out.append(Site([m.child.atoms[i].label for i in members],
                            m.parent.atoms[m.from_[members[0]]].label, place.letter,
                            place.multiplicity, place.site, x + shift, x + shift + back @ u[k]))
        self.sites[g] = out
        return out

    def structure(self, g):
        """The child as it would be with only the shifts that the group allows, in the cell of the
        parent or, for the last group, its own."""
        from .structure import Atom, Structure
        child, atoms = self.modes.child, []
        named = {a.label: a for a in child.atoms}
        for s in self.sites_of(g):
            a = named[s.labels[0]]
            U = a.U[0] if a.isotropic else child.cell.equivalent @ a.U
            atoms.append(Atom(a.label, a.element, x=s.moved, U=float(U), occ=a.occ))
        return Structure(child.cell if g is self.bottom else g.cell, g.group, atoms)

    def shortest(self, through=()):
        """The shortest chain whose groups allow the most of the distortion."""
        return self.way(self.share, through)
