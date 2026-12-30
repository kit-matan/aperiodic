"""Layer groups and rod groups: the symmetry of what repeats in a plane or along a line only, and
the planes and lines through a crystal.

The operations of a space group that leave a plane as it is make a layer group, those that leave a
line as it is a rod group (sections and penetrations, International Tables E). Which one it is
depends on where the plane or the line lies. Each of the 80 layer groups is a space group without
the translations along c, and each of the 75 rod groups one without those along a and b; that is how
they are kept here, by a symbol whose operations need none of these translations. A group is known
by trying, over all changes of the axes and of the origin, on which of them it falls.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from itertools import product

import numpy as np

from .cell import Cell
from .lookup import Lookup, echelon, expression, inside, suited
from .normalizer import smith
from .supergroups import primitive
from .symmetry import Operation, SuperspaceGroup

LAYERS = (
    "P 1|P -1|P 1 1 2|P 1 1 m|P 1 1 a|P 1 1 2/m|P 1 1 2/a|P 2 1 1|P 21 1 1|C 2 1 1|P m 1 1|P b 1 1|"
    "C m 1 1|P 2/m 1 1|P 21/m 1 1|P 2/b 1 1|P 21/b 1 1|C 2/m 1 1|P 2 2 2|P 21 2 2|P 21 21 2|"
    "C 2 2 2|P m m 2|P m a 2|P b a 2|C m m 2|P m 2 m|P m 21 b|P b 21 m|P b 2 b|P m 2 a|P m 21 n|"
    "P b 21 a|P b 2 n|C m 2 m|C m 2 e|P m m m|P m a a|P b a n|P m a m|P m m a|P m a n|P b a a|"
    "P b a m|P b m a|P m m n|C m m m|C m m e|P 4|P -4|P 4/m|P 4/n|P 4 2 2|P 4 21 2|P 4 m m|P 4 b m|"
    "P -4 2 m|P -4 21 m|P -4 m 2|P -4 b 2|P 4/m m m|P 4/n b m|P 4/m b m|P 4/n m m|P 3|P -3|P 3 1 2|"
    "P 3 2 1|P 3 m 1|P 3 1 m|P -3 1 m|P -3 m 1|P 6|P -6|P 6/m|P 6 2 2|P 6 m m|P -6 m 2|P -6 2 m|"
    "P 6/m m m").split("|")
RODS = (
    "P 1|P -1|P 2 1 1|P m 1 1|P c 1 1|P 2/m 1 1|P 2/c 1 1|P 1 1 2|P 1 1 21|P 1 1 m|P 1 1 2/m|"
    "P 1 1 21/m|P 2 2 2|P 2 2 21|P m m 2|P c c 2|P m c 21|P 2 m m|P 2 c m|P m m m|P c c m|P m c m|"
    "P 4|P 41|P 42|P 43|P -4|P 4/m|P 42/m|P 4 2 2|P 41 2 2|P 42 2 2|P 43 2 2|P 4 m m|P 42 c m|"
    "P 4 c c|P -4 2 m|P -4 2 c|P 4/m m m|P 4/m c c|P 42/m m c|P 3|P 31|P 32|P -3|P 3 1 2|P 31 1 2|"
    "P 32 1 2|P 3 m 1|P 3 c 1|P -3 1 m|P -3 1 c|P 6|P 61|P 62|P 63|P 64|P 65|P -6|P 6/m|P 63/m|"
    "P 6 2 2|P 61 2 2|P 62 2 2|P 63 2 2|P 64 2 2|P 65 2 2|P 6 m m|P 6 c c|P 63 m c|P -6 m 2|"
    "P -6 c 2|P 6/m m m|P 6/m c c|P 63/m m c").split("|")
TABLES = {"layer": LAYERS, "rod": RODS}
ORDER = {("layer", 3): [0, 2, 1, 3, 4], ("layer", 20): [1, 2, 0, 3]}     # not of the space group
CLOSE = 1e-4                             # of an edge: a translation that counts as the same


def _name(kind, number):
    symbol = TABLES[kind][number - 1]
    return symbol[0].lower() + symbol[1:]


@lru_cache(maxsize=None)
def _operations(symbol):
    symbol = symbol.replace("C m m e", "C m m a").replace("C m 2 e", "C m 2 a")
    try:                                 # with the origin in a centre, where there is a choice
        return SuperspaceGroup.from_symbol(symbol + ":2").operations
    except ValueError:
        return SuperspaceGroup.from_symbol(symbol).operations


# Groups as they are known ---------------------------------------------------------------------
@dataclass
class Part:
    """A layer group or a rod group in its place in a crystal.

    `rows` are its standard axes in the axes of the crystal: a and b in the plane and c across it
    (one Angstrom long), or c along the line and a and b across it (also of one Angstrom)."""
    kind: str
    number: int
    rows: np.ndarray
    origin: np.ndarray
    operations: list                     # one (W, w) of the crystal for each, but translations
    others: list = field(default_factory=list)       # places of the equivalent planes or lines

    @property
    def symbol(self):
        return _name(self.kind, self.number)

    @property
    def turned_over(self):
        """Does an operation turn the plane over, or the line round?"""
        return any(e < 0 for _, _, e in self.operations)

    def __str__(self):
        return f"{self.number} {self.symbol}"


@lru_cache(maxsize=None)
def _layer(number):
    """({(A, e): w}, primitive axes K as rows by the standard ones) of a layer group."""
    ops, out = _operations(LAYERS[number - 1]), {}
    shifts = [op.v[:3] for op in ops if (op.R3 == np.eye(3)).all()]
    K = np.array([[.5, .5], [-.5, .5]]) if any(v.any() for v in shifts) else np.eye(2)
    back = np.linalg.inv(K).T                                # x of the primitive cell = back x
    for op in ops:
        A = np.round(back @ op.R3[:2, :2] @ K.T).astype(int)
        out.setdefault((A.tobytes(), int(op.R3[2, 2])), (A, back @ op.v[:2]))
    return out, K


@lru_cache(maxsize=None)
def _changes():
    """Whole 2 x 2 matrices of determinant 1 or -1, the plainest first."""
    out = [np.array(n).reshape(2, 2) for n in product(range(-2, 3), repeat=4)]
    out = [M for M in out if abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]) == 1]
    return sorted(out, key=lambda M: (abs(M).sum(), np.linalg.det(M) < 0, -np.trace(M),
                                      (-M).ravel().tolist()))


def _origin(blocks, right):
    """p with (1 - A) p = right, but for whole numbers, for all A together; or None."""
    U, d, V = smith(np.vstack([np.eye(len(A), dtype=int) - A for A in blocks]))
    c = U.astype(float) @ np.concatenate(right)
    rest = [c[k] for k in range(len(c)) if k >= len(d) or not d[k]]
    if any(abs(r - round(r)) > 10 * CLOSE for r in rest):
        return None
    return V.astype(float) @ [c[k] / d[k] if d[k] else 0.0 for k in range(len(d))]


def name_layer(ops):
    """(number, M, p): x(standard, primitive) = M x + p, for the operations {(A, e): (A, w)} on
    the two coordinates of a reduced primitive cell of the plane; e is -1 if they turn it over."""
    size = len(ops)
    count = sorted((int(np.trace(A)), round(np.linalg.det(A)), e) for (_, e), (A, _) in ops.items())
    for number in range(1, 81):
        table, _ = _layer(number)
        if len(table) != size or count != sorted((int(np.trace(A)), round(np.linalg.det(A)), e)
                                                 for (_, e), (A, _) in table.items()):
            continue
        for M in _changes():
            back, blocks, right = np.round(np.linalg.inv(M)).astype(int), [], []
            for (_, e), (A, w) in ops.items():
                B = M @ A @ back
                if (B.tobytes(), e) not in table:
                    break
                blocks.append(B)
                right.append(table[B.tobytes(), e][1] - M @ w)
            else:
                p = _origin(blocks, right)
                if p is not None:
                    return number, M, p
    raise ValueError("a layer group could not be named; please report this")


@lru_cache(maxsize=None)
def _rod(number):
    """[(Q, e, w)] of a rod group: the turn in the plane across c (in Cartesian axes), whether c is
    turned round, and the shift along it."""
    ops = _operations(RODS[number - 1])
    B = suited(ops).direct.T
    return [((B @ op.R3 @ np.linalg.inv(B))[:2, :2], int(op.R3[2, 2]), op.v[2] % 1) for op in ops]


def _mirror(Q):
    """The angle of the line that a reflection of the plane leaves, or None."""
    return np.arctan2(Q[1, 0] + Q[0, 1], Q[0, 0] - Q[1, 1]) / 2 if np.linalg.det(Q) < 0 else None


def name_rod(ops):
    """(number, T, s, p): the standard axes a and b have the directions of the rows of T, c is
    turned round if s is -1, and z(standard) = s z + p, for operations [(Q, e, w)]."""
    count = sorted((round(np.trace(Q), 3) + 0., round(np.linalg.det(Q)), e) for Q, e, _ in ops)
    lines = [a for a in (_mirror(Q) for Q, _, _ in ops) if a is not None]
    for number in range(1, 76):
        table = _rod(number)
        if len(table) != len(ops) or count != sorted(
                (round(np.trace(Q), 3) + 0., round(np.linalg.det(Q)), e) for Q, e, _ in table):
            continue
        aims = [a for a in (_mirror(Q) for Q, _, _ in table) if a is not None]
        for s in (1, -1):                # with c turned round, the plane is too: no mirror image
            F = np.diag([1.0, s])
            for angle in [b - s * lines[0] for b in aims] if lines else [0.0]:
                T = np.array([[np.cos(angle), -np.sin(angle)],
                              [np.sin(angle), np.cos(angle)]]) @ F
                pairs = []
                for Q, e, w in ops:
                    B = T @ Q @ T.T
                    like = [v for S, f, v in table if f == e and abs(S - B).max() < 1e-3]
                    if not like:
                        break
                    pairs.append((e, like[0] - s * w))
                else:
                    p = _origin([np.array([[e]]) for e, _ in pairs],
                                [np.array([v]) for _, v in pairs])
                    if p is not None:
                        return number, T, s, p[0]
    raise ValueError("a rod group could not be named; please report this")


# Planes and lines through a crystal -------------------------------------------------------------
class _Through:
    """The operations of a space group, one for each rotation, and its lattice."""

    def __init__(self, operations, direct):
        self.direct, first, shifts = np.asarray(direct, float), {}, []
        for op in operations:
            first.setdefault(op.R3.tobytes(), (op.R3.astype(float), op.v[:3]))
            if (op.R3 == np.eye(3)).all():
                shifts.append(op.v[:3])
        self.ops, self.K = list(first.values()), primitive(shifts, self.direct)

    def _length(self, x):
        return np.linalg.norm(x @ self.direct)


def _whole(v, what):
    v = np.asarray(v, float)
    if v.shape != (3,) or not v.any() or abs(v - np.round(v)).max() > 1e-6:
        raise ValueError(f"{what}: three whole numbers such as 1,1,0")
    v = np.round(v).astype(int)
    return v // np.gcd.reduce(v)


def _flat(a, b, direct, across, flat=np.eye(3)):
    """The reduced axes of the lattice of a and b, right-handed with the third one `across` and
    with an angle of 90 degrees or more; of several such pairs the one of the plainest numbers.
    `flat` takes Cartesian vectors to what is seen of them along a line."""
    G = direct @ flat @ direct.T
    while True:
        if a @ G @ a > b @ G @ b + 1e-6:
            a, b = b, a
        n = np.round(a @ G @ b / (a @ G @ a))
        if not n:
            break
        b = b - n * a
    b = -b if a @ G @ b > 1e-6 else b
    size, best = np.array([a @ G @ a, b @ G @ b, a @ G @ b]), None
    around = [m * a + n * b for m, n in product((1, 0, -1), repeat=2) if m or n]
    for c, d in product(around, repeat=2):
        if abs(np.array([c @ G @ c, d @ G @ d, c @ G @ d]) - size).max() < 1e-4 and \
                np.linalg.det(np.array([c, d, across]) @ direct) > 0:
            key = abs(c).sum() + abs(d).sum(), (c < 0).sum() + (d < 0).sum(), (-c).tolist()
            if best is None or key < best[0]:
                best = key, c, d
    if best is None:                     # an oblique lattice has one pair and its opposite
        return a, -b
    return best[1:]


class Planes(_Through):
    """The planes h x + k y + l z = s of a crystal, for one (h k l)."""

    def __init__(self, operations, direct, indices):
        super().__init__(operations, direct)
        self.h = _whole(indices, "a plane")
        n = np.round(12 * self.K @ self.h).astype(int)       # with a centring, parts of 1
        _, d, V = smith(n[None])
        rows = V.astype(float).T @ self.K                    # the lattice: one step, two in it
        self.step = d[0] / 12                                # of s, after which all is the same
        length = 1 / np.linalg.norm(np.linalg.inv(self.direct) @ self.h)
        normal = np.linalg.inv(self.direct).T @ (np.linalg.inv(self.direct) @ self.h) * length
        self.spacing = float(length * self.step)             # Angstrom from one to the next
        a, b = _flat(rows[1], rows[2], self.direct, normal)
        self.axes = np.array([a, b, normal])                 # by the axes of the crystal, in rows
        self.up = rows[0] * np.sign(rows[0] @ self.h)
        self.kept = []
        for W, w in self.ops:
            for e in (1, -1):
                if abs(self.h @ W - e * self.h).max() < 1e-6:
                    self.kept.append((W, w, e, self.h @ w))

    @cached_property
    def special(self):
        """The heights s, between 0 and the step, with operations that turn the plane over."""
        found = {round(float(v / 2 % (self.step / 2)), 6) % round(self.step / 2, 6)
                 for _, _, e, v in self.kept if e < 0}
        return sorted(s + k * self.step / 2 for s in found for k in (0, 1))

    def orbit(self, s):
        """The heights of the planes that the space group makes of this one."""
        out = []
        for _, _, e, v in self.kept:
            t = (e * s + v) % self.step
            t = 0.0 if self.step - t < CLOSE else float(t)
            if all(abs(t - u) > CLOSE for u in out):
                out.append(t)
        return sorted(out)

    def group(self, s):
        """The `Part` at this height."""
        back, ops, own = np.linalg.inv(self.axes).T, {}, []
        for W, w, e, v in self.kept:
            n = ((1 - e) * s - v) / self.step                # lattice steps that bring it back
            if abs(n - round(n)) > CLOSE:
                continue
            t = w + round(n) * self.up
            A = np.round((back @ W @ self.axes.T)[:2, :2]).astype(int)
            # the origin is where the normal through 0 meets the plane
            foot = s * self._foot()
            x = back @ (W @ foot + t - foot)
            ops[A.tobytes(), e] = A, x[:2]
            own.append((W, t, e))
        number, M, p = name_layer(ops)
        _, K = _layer(number)
        # x(standard) = K^T (M x + p); its axes are the columns of the inverse
        C = K.T @ M
        P = np.linalg.inv(C)
        across = 1 if np.linalg.det(C) > 0 else -1
        rows = np.vstack([P.T @ self.axes[:2], across * self.axes[2]])
        origin = s * self._foot() + (-np.linalg.inv(M) @ p) @ self.axes[:2]
        return Part("layer", number, *_tidy(rows, origin, self.axes[:2]), own, self.orbit(s))

    def _foot(self):
        return self.axes[2] / (self.h @ self.axes[2])

    @cached_property
    def sections(self):
        """[(s or None, `Part`)]: the special heights, one of each set, then any other."""
        out, seen = [], []
        for s in self.special:
            if not any(abs(s - t) < CLOSE for t in seen):
                out.append((s, self.group(s)))
                seen += out[-1][1].others
        out.append((None, self.group(self._between())))
        return out

    def _between(self):
        """A height with nothing special."""
        s = .1234567 * self.step
        while any(abs(s - t) < .01 * self.step for t in self.special):
            s += .0321 * self.step
        return s


def _tidy(rows, origin, lattice):
    """Simple fractions exactly, and the origin near the one of the crystal."""
    rows = np.where(abs(rows - np.round(rows * 6) / 6) < 1e-6, np.round(rows * 6) / 6, rows)
    n = np.array(list(product(range(-3, 4), repeat=len(lattice)))) @ lattice
    all_ = origin + n
    best = all_[np.argmin([(abs(x).sum() + 1e-3 * (x < -1e-6).sum()) for x in all_])]
    near = np.round(best * 48) / 48
    return rows + 0.0, np.where(abs(best - near) < 1e-5, near, best) + 0.0


class Lines(_Through):
    """The lines along one direction [u v w] of a crystal."""

    def __init__(self, operations, direct, direction):
        super().__init__(operations, direct)
        u = _whole(direction, "a direction") @ np.linalg.inv(self.K)
        n = next(np.round(u * k).astype(int) for k in range(1, 100)
                 if abs(u * k - np.round(u * k)).max() < 1e-6)
        n = n // np.gcd.reduce(n)
        _, _, V = smith(n[None])
        rows = np.round(np.linalg.inv(V.astype(float))) @ self.K
        self.u = n @ self.K                                  # one period
        self.period = float(self._length(self.u))
        e = self.u @ self.direct / self.period
        flat = np.eye(3) - np.outer(e, e)
        # the lattice seen along the line
        a, b = _flat(rows[1], rows[2], self.direct, self.u, flat)
        self.axes = np.array([a, b, self.u])
        self.seen = self.axes[:2] @ self.direct @ flat       # Cartesian, across the line
        self.frame = np.array([self.seen[0] / np.linalg.norm(self.seen[0]), np.zeros(3), e])
        self.frame[1] = np.cross(e, self.frame[0])
        back = np.linalg.inv(self.axes).T
        self.kept = []
        for W, w in self.ops:
            for s in (1, -1):
                if abs(W @ self.u - s * self.u).max() < 1e-6:
                    Q = back @ W @ self.axes.T               # in the axes a, b, u
                    self.kept.append((W, w, s, Q, back @ w))

    @cached_property
    def pattern(self):
        """`Lookup` of the plane group in which the lines lie, on its lattice of a and b."""
        ops = []
        for _, _, _, Q, v in self.kept:
            R = np.eye(4, dtype=int)
            R[:2, :2] = np.round(Q[:2, :2])
            ops.append(Operation(R, np.array([*v[:2], 0, 0])))
        lengths = np.linalg.norm(self.seen, axis=1)
        cos = self.seen[0] @ self.seen[1] / lengths.prod()
        cell = Cell(*lengths, 1.37 * lengths.sum(), 90, 90, float(np.degrees(np.arccos(cos))))
        return Lookup(SuperspaceGroup(ops), cell)

    def point(self, at):
        """A point of the crystal for x and y in the lattice of the lines, the coordinate along
        the longest component of the direction 0."""
        x = np.asarray(at, float) @ self.axes[:2]
        k = int(np.argmax(abs(self.u)))
        return x - x[..., k, None] / self.u[k] * self.u

    def group(self, point):
        """The `Part` of the line through a point of the crystal."""
        point = np.asarray(point, float)
        x = np.linalg.solve(self.axes.T, point)
        turned, own = [], []
        C = np.linalg.solve(self.frame.T, (self.axes @ self.direct).T)
        for W, w, s, Q, v in self.kept:
            y = Q @ x + v
            n = np.round(x[:2] - y[:2])
            if np.linalg.norm((x[:2] - y[:2] - n) @ self.seen) > .001:
                continue
            t = np.array([*n, 0.0])
            q = C @ Q @ np.linalg.inv(C)
            # along the line, from the foot of the point: what is across does not count
            shift = (C @ (Q @ x + v + t - x))[2] / self.period
            turned.append((q[:2, :2], s, shift % 1.0))
            own.append((W, w + t @ self.axes, s))
        number, T, s, p = name_rod(turned)
        cartesian = np.vstack([T @ self.frame[:2], s * self.period * self.frame[2]])
        rows = cartesian @ np.linalg.inv(self.direct)
        origin = point - s * p * self.u
        return Part("rod", number, *_tidy(rows, origin, self.u[None]), own, self._orbit(x))

    def _orbit(self, x):
        out = []
        for _, _, _, Q, v in self.kept:
            y = inside((Q @ x + v)[:2])
            if not any(abs(y - z - np.round(y - z)).max() < CLOSE for z in out):
                out.append(y)
        return [self.point(y) for y in out]

    @cached_property
    def sections(self):
        """[(where, `Part`)]: the special places of lines, then any other. Where is a text such
        as 1/2,y,0 with free letters."""
        out = []
        for place in self.pattern.positions:
            free = [n for n in range(len(place.rows)) if not place.rows[n][2]]
            rows = place.rows[free]
            at = place.shift + np.array([.2137, .3581])[:len(rows)] @ rows
            out.append((self._text(rows, place.shift), self.group(self.point(at[:2]))))
        return out

    def _text(self, rows, shift):
        """1/2,y,0 for a place of the pattern, in the axes of the crystal."""
        shift = self.point(shift[:2])
        k = int(np.argmax(abs(self.u)))
        near = [shift + n @ self.axes[:2] for n in product(range(-2, 3), repeat=2)]
        near = np.array([y - y[k] / self.u[k] * self.u for y in near]).round(9)
        shift = min(near, key=lambda y: ((y < 0).sum(), abs(y).sum(), (-y).tolist()))
        rows, at = echelon([self.point(r[:2]) for r in rows]) if len(rows) else (rows, [])
        for row, k in zip(rows, at):
            shift = shift - shift[k] * row
        return expression(rows, shift, ["xyz"[k] for k in at])


@dataclass
class Slab:
    part: Part
    planes: Planes
    middle: float                        # height of the middle of the atoms
    empty: float                         # Angstrom without an atom


def of_slab(operations, direct, places, indices=(0, 0, 1), near=0.1):
    """The `Slab` of atoms at these places, between planes (h k l) with nothing between them. An
    operation that turns the slab over is one through its middle, to `near` Angstrom."""
    planes = Planes(operations, direct, indices)
    s = np.sort(np.asarray(places, float) @ planes.h % planes.step)
    gaps = np.diff([*s, s[0] + planes.step])
    k, scale = int(np.argmax(gaps)), planes.spacing / planes.step
    middle = (s[k] + (gaps[k] + planes.step) / 2) % planes.step
    at = middle
    for t in planes.special:
        d = t - middle
        if abs(d - planes.step * np.round(d / planes.step)) * scale < near:
            at = t
    return Slab(planes.group(at), planes, float(at), float(gaps[k] * scale))


# The tables' description ------------------------------------------------------------------------
class PartLookup(Lookup):
    """A layer group or a rod group as in the tables: operations, positions and conditions."""

    def __init__(self, kind, number):
        self.kind, self.number = kind, number
        super().__init__(SuperspaceGroup(_operations(TABLES[kind][number - 1])), magnetic=False)

    @property
    def symbol(self):
        return _name(self.kind, self.number)

    def near(self, d, tolerance):
        """Do two points agree, but for the translations that there are?"""
        d = np.array(d, float)
        k = [0, 1] if self.kind == "layer" else [2]
        d[k] -= np.round(d[k])
        return abs(d).max() < tolerance

    def within(self, x):
        return np.where([True, True, False] if self.kind == "layer" else [False, False, True],
                        inside(x), np.where(abs(x) < 1e-9, 0.0, x))

    @cached_property
    def positions(self):
        out = []
        for p in super().positions:
            # those that need a translation that is not there, as 0,0,1/2 of a layer, are none
            x = p.shift + np.array([.1234, .2718, .3337])[:len(p.rows)] @ p.rows
            moves = [op.R3 @ x + op.v[:3] - x for op in self.ops]
            if all(self.near(d, 1e-4) for d in moves if Lookup.near(d, 1e-4)):
                out.append(p)
        if (self.kind, self.number) in ORDER:
            out = [out[n] for n in ORDER[self.kind, self.number]]
        for n, p in enumerate(out):
            p.letter = chr(ord("a") + n)
        return out

    def at(self, x):
        x = np.asarray(x, float)
        found = super().at(x)
        for p in self.positions:
            for R, v, _ in p.points:
                rows, shift = p.rows @ R.T, R @ p.shift + v
                t = np.linalg.lstsq(rows.T, x - shift, rcond=None)[0] if len(rows) else []
                near = [x - shift - n for n in product(range(-2, 3), repeat=3)]
                if any(self.near(d - (np.linalg.lstsq(rows.T, d, rcond=None)[0] @ rows
                                      if len(rows) else 0), 1e-3) for d in near) \
                        and p.multiplicity == found.multiplicity:
                    found.letter = p.letter
                    return found
        return found


def named(text):
    """The `PartLookup` of 'layer 64', 'layer p 4/n m m', 'rod 75' or 'rod p6/mcc', or None."""
    kind, _, rest = str(text).strip().partition(" ")
    if kind.lower() not in TABLES:
        return None
    kind, rest = kind.lower(), rest.strip()
    table = TABLES[kind]
    if rest.isdigit():
        if not 0 < int(rest) <= len(table):
            raise ValueError(f"the {kind} groups have the numbers 1 to {len(table)}")
        return PartLookup(kind, int(rest))
    plain = [s.replace(" ", "").lower() for s in table]
    short = [s.replace(" 1", "").replace(" ", "").lower() if s.count(" 1") == 2 and s != "P 1"
             else p for s, p in zip(table, plain)]
    wanted = rest.replace(" ", "").replace("_", "").lower()
    for names in (plain, short):
        if names.count(wanted) == 1:
            return PartLookup(kind, names.index(wanted) + 1)
    raise ValueError(f"no {kind} group is called '{rest}'; give its number, or its symbol in the "
                     f"standard setting, such as {_name(kind, len(table) - 1)}")


__all__ = ["LAYERS", "RODS", "Lines", "Part", "PartLookup", "Planes", "Slab", "named", "of_slab"]
