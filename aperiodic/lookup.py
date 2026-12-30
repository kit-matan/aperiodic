"""What International Tables and the tables of magnetic groups say about a group, worked out from
its operations: what each operation is and where, the Wyckoff positions with the moments that they
allow, and the conditions for nuclear and magnetic reflections.

A condition belongs to a zone, the reflections that some rotation leaves as they are. Whether one of
them can be there depends on the remainders of its free indices after division by a small number, so
all remainders are tried and the result is put into words. The magnetic structure factor is an axial
vector that changes sign with time; only its part across the scattering vector is seen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from itertools import product
from math import lcm

import numpy as np

from .cell import Cell
from .symmetry import Operation, SuperspaceGroup
from .transform import plain
from .wyckoff import _arrays, positions, setting

ONE = np.eye(3)
TIME = Operation(np.eye(4, dtype=int), np.zeros(4), -1)
ORDER = {3: 1, 2: 6, -1: 2, 0: 3, 1: 4}  # of a proper rotation, by its trace


def fraction(v):
    """1/4, or 0.1234 if it is no simple fraction."""
    f = Fraction(float(v)).limit_denominator(48)
    return str(f) if abs(f - v) < 1e-6 else f"{v:.5f}".rstrip("0")


def _simple(v):
    """The simple fraction from which rounded coordinates have moved it."""
    f = float(Fraction(float(v)).limit_denominator(48))
    return f if abs(f - v) < 1e-3 else float(v)


def inside(x):
    """Coordinates between 0 and 1, simple fractions exactly."""
    x = np.asarray(x, float)
    near = np.round(x * 48) / 48
    x = np.where(abs(x - near) < 1e-6, near, x) % 1.0
    return np.where(x > 1 - 1e-6, 0.0, x)


def echelon(rows):
    """The same space of rows with the first number of each 1 and alone in its column."""
    A, out, at = np.array(rows, float), 0, []
    for column in range(A.shape[1]):
        if out == len(A):
            break
        best = out + int(np.argmax(abs(A[out:, column])))
        if abs(A[best, column]) < 1e-6:
            continue
        A[[out, best]] = A[[best, out]]
        A[out] /= A[out, column]
        others = np.arange(len(A)) != out
        A[others] -= A[others, column][:, None] * A[out]
        at.append(column)
        out += 1
    A = A[:out]
    A[abs(A) < 1e-9] = 0
    return A, at


def expression(rows, shift, names):
    """x,-x,z+1/4 for the vectors `rows`, each with a name, and what is added."""
    out = []
    for j in range(len(shift)):
        text = ""
        for row, name in zip(rows, names):
            c = fraction(row[j])
            if c != "0":
                size = c.lstrip("-")
                text += ("-" if c[0] == "-" else "+" if text else "") + (
                    "" if size == "1" else size + "*" * (not size.isdigit())) + name
        s = fraction(shift[j])
        if s != "0" or not text:
            text += ("+" if s[0] != "-" and text else "") + s
        out.append(text)
    return ",".join(out)


# Operations ----------------------------------------------------------------------------------
@dataclass
class Element:
    """What a symmetry operation is: '2 (0,1/2,0) 0,y,1/4' in the way of the tables."""
    name: str                            # 1, -1, 2, 3+, m, -4-, t ...
    axis: tuple | None
    screw: np.ndarray                    # or glide
    place: str                           # of the points that it leaves, but for the screw
    centre: np.ndarray | None = None     # the point of -3, -4 and -6
    primed: bool = False

    def __str__(self):
        text = self.name + "'" * self.primed
        if self.screw.any():
            text += " (" + ",".join(map(fraction, self.screw)) + ")"
        if self.axis is not None:
            text += " [" + " ".join(map(str, self.axis)) + "]"
        if self.place:
            text += f" {self.place}"
        if self.centre is not None:
            text += f"; {','.join(map(fraction, self.centre))}"
        return text


def whole(v):
    """The shortest row of whole numbers along v, its first number positive."""
    v = np.asarray(v, float)
    v = v / abs(v[np.argmax(abs(v))])
    for n in range(1, 25):
        if abs(v * n - np.round(v * n)).max() < 1e-6:
            v = np.round(v * n).astype(int)
            return tuple(int(x) for x in (v if v[np.nonzero(v)[0][0]] > 0 else -v))
    raise ValueError("no simple direction")


def null(A):
    """Rows that A takes to nothing: A r = 0."""
    _, s, Vt = np.linalg.svd(np.atleast_2d(A))
    return echelon(Vt[(s > 1e-6).sum():])[0]


def element(op):
    """The `Element` of an operation of ordinary space."""
    W, w, primed = op.R3.astype(float), op.v[:3], op.time < 0
    if (W == ONE).all():
        return Element("t" if w.any() else "1", None, w, "", primed=primed)
    if (W == -ONE).all():
        return Element("-1", None, np.zeros(3), ",".join(map(fraction, w / 2)), primed=primed)
    proper = np.round(W * op.det).astype(int)
    n = ORDER[int(np.trace(proper))]
    axis = whole(null(proper - ONE)[0])
    sense = ""
    if n > 2:                            # counter-clockwise, seen from the end of the axis
        x = next(e for e in np.eye(3) if abs(np.linalg.det([axis, e, proper @ e])) > 1e-6)
        sense = "+" if np.linalg.det([axis, x, proper @ x]) > 0 else "-"
    if op.det > 0 or n == 2:
        order = n                        # of a mirror, 2
        power, total = ONE, np.zeros(3)
        for _ in range(order):
            total, power = total + power @ w, power @ W
        screw = total / order
        rows = null(W - ONE)
        at = np.linalg.pinv(ONE - W) @ (w - screw)
        rows, pivots = echelon(rows)
        for row, k in zip(rows, pivots):
            at = at - at[k] * row
        name = "m" if op.det < 0 else str(n) + sense
        if op.det < 0 and screw.any():
            name = "g"
            single = np.nonzero(np.round(screw, 6))[0]
            if len(single) == 1 and abs(screw[single[0]] - .5) < 1e-6:
                name = "abc"[single[0]]
        rows = [whole(r) for r in rows]                     # 2x,x,z and not x,1/2 x,z
        place = expression(rows, inside(at), ["xyz"[k] for k in pivots])
        return Element(name, axis, screw, place, primed=primed)
    centre = np.linalg.solve(ONE - W, w)
    rows, pivots = echelon([axis])
    at = centre - centre[pivots[0]] * rows[0]
    return Element(f"-{n}{sense}", axis, np.zeros(3),
                   expression(rows, inside(at), ["xyz"[k] for k in pivots]), inside(centre), primed)


# Conditions ----------------------------------------------------------------------------------
@dataclass
class Zone:
    rows: np.ndarray                     # indices of the zone = n rows
    names: list                          # of the free numbers: h, k, l
    label: str
    modulus: int
    nuclear: np.ndarray                  # is there anything for these remainders?
    magnetic: np.ndarray | None

    def holds(self, H):
        """The remainders of the free numbers of indices in this zone, or None outside it."""
        at = [int(np.nonzero(row)[0][0]) for row in self.rows]
        n = np.asarray(H)[at] // np.array([row[k] for row, k in zip(self.rows, at)])
        return tuple(n % self.modulus) if (n @ self.rows == H).all() else None


def _forms(names, modulus):
    """Conditions in words, the simplest first: [(text, function of the free numbers)]."""
    out = []
    n = len(names)
    for c in product(range(-3, 4), repeat=n):
        first = next((v for v in c if v), 0)
        if not first or np.gcd.reduce(c) != 1:
            continue
        negative = sum(v < 0 for v in c)
        if 2 * negative > np.count_nonzero(c) or first < 0 and 2 * negative == np.count_nonzero(c):
            continue
        left = ""
        for v, name in zip(c, names):
            if v:
                left += ("-" if v < 0 else "+" if left else "") + \
                    (str(abs(v)) if abs(v) != 1 else "") + name
        weight = sum(map(abs, c)) + negative / 2
        for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12):
            if modulus % m:
                continue
            kinds = [(0, f"{left}={m}n", {0}), (.5, f"{left}={m}n+{m // 2}", {m // 2})
                     if m % 2 == 0 else None,
                     (.6, f"{left} not {m}n", set(range(1, m))) if m > 2 else None]
            kinds += [(.7, f"{left}={m}n+{r} or {m}n-{r}", {r, m - r}) for r in range(1, m)
                      if 2 * r < m and m > 3]
            for more, text, left_over in filter(None, kinds):
                out.append((weight + more, text, np.array(c), m, sorted(left_over)))
    return sorted(out, key=lambda f: (f[0], -f[3], f[1]))


def in_words(there, names, modulus, known=None):
    """The conditions for a table of remainders: 'h+k=2n, l=2n'; '' without one, 'never' if there
    is never anything. `known`: a table of what other conditions leave already."""
    known = np.ones_like(there) if known is None else known
    if (there == known).all():
        return ""
    if not there.any():
        return "never"
    grid = np.stack(np.meshgrid(*[np.arange(modulus)] * len(names), indexing="ij"), axis=-1)
    fits, left = [], known.copy()
    for _, text, c, m, rest in _forms(names, modulus):
        new = np.isin((grid @ c) % m, rest)
        if (new | ~there).all() and not (new | ~left).all():
            fits.append((text, new))
            left &= new
            if (left == there).all():
                break
    if (left != there).any():
        idle = [k for k in range(len(names)) if (there == np.roll(there, 1, k)).all()]
        some = there[tuple(slice(1) if k in idle else slice(None) for k in range(len(names)))]
        return " or ".join(",".join(f"{n}={modulus}n+{r}" if r else f"{n}={modulus}n"
                                    for k, (n, r) in enumerate(zip(names, at)) if k not in idle)
                           for at in np.argwhere(some))
    for entry in list(fits):                                # those that later ones made idle
        others = [new for text, new in fits if text != entry[0]]
        if others and (np.logical_and.reduce([known, *others]) == there).all():
            fits.remove(entry)
    return ", ".join(text for text, _ in fits)


# The group -----------------------------------------------------------------------------------
@dataclass
class Position:
    letter: str
    multiplicity: int
    site: str                            # the point group of the place
    rows: np.ndarray                     # of the free coordinates
    names: list
    shift: np.ndarray
    moment: np.ndarray                   # rows of the free moment, components along the axes
    points: list = field(default_factory=list)       # (R, v, M): x' = R x + v and m' = M m

    @property
    def text(self):
        return expression(self.rows, self.shift, self.names)

    @property
    def moment_text(self):
        return moment_text(self.moment)


def moment_text(rows):
    rows, at = echelon(rows) if len(rows) else (rows, [])
    return expression([whole(r) for r in rows], np.zeros(3), ["m" + "xyz"[k] for k in at])


class Lookup:
    """A group of ordinary operations on a cell; without one, on a cell that suits it."""

    def __init__(self, group, cell=None, magnetic=None):
        if group.modulated:
            raise ValueError("only of ordinary space groups and magnetic space groups")
        self.group, self.ops = group, group.operations
        self.magnetic = any(op.time < 0 for op in self.ops) if magnetic is None else magnetic
        self.cell = cell or suited(self.ops)

    @staticmethod
    def near(d, tolerance):
        """Do two points with this difference agree, but for whole numbers?"""
        return abs(d - np.round(d)).max() < tolerance

    within = staticmethod(inside)        # the coordinates of a point as they are listed

    # translations and one operation for each rotation
    @cached_property
    def translations(self):
        """[(v, time)] of the centring and of the primed translations."""
        return sorted(((op.v[:3], op.time) for op in self.ops if (op.R3 == ONE).all()),
                      key=lambda e: (e[1] < 0, e[0].any(), tuple(-e[0])))

    @cached_property
    def representatives(self):
        out = {}
        for op in sorted(self.ops, key=lambda op: (op.time < 0, round(op.v[:3].sum(), 4),
                                                   tuple(op.v[:3]))):
            out.setdefault(op.R3.tobytes(), op)
        have = [out.pop(ONE.astype(int).tobytes())]
        order = [op for op in self.ops if op.R3.tobytes() in out]
        for op in order:
            if op.R3.tobytes() in out:
                have.append(out.pop(op.R3.tobytes()))
        # with 1' itself each rotation comes with both times
        return have

    @cached_property
    def without_primes(self):
        """The operations of the space group that is left without time."""
        seen = {}
        for op in self.ops:
            seen.setdefault(Operation(op.R, op.v).key(), Operation(op.R, op.v))
        return list(seen.values())

    @cached_property
    def standard(self):
        """(number, C, c): x(standard) = C x + c for the group without primes."""
        known = setting(self.without_primes)
        if known:
            return known.number, *_arrays(known.basisop.inverse())
        from .supergroups import standard
        number, _, rows, origin = standard(self.cell.direct, [(op.R3, op.v[:3])
                                                              for op in self.without_primes])
        C = np.linalg.inv(rows.T)
        return number, C, -C @ origin

    def moment_matrix(self, op):
        L = self.cell.lengths
        return op.time * op.det * np.diag(L) @ op.R3 @ np.diag(1 / L)

    @cached_property
    def positions(self):
        number, C, c = self.standard
        back, out = np.linalg.inv(C), []
        for letter, _, P, p in positions(number):
            rows, at = echelon((back @ P).T)
            rows = np.where(abs(rows - np.round(rows * 6) / 6) < 1e-6, np.round(rows * 6) / 6, rows)
            shift = back @ (p - c)
            for _ in range(2):                              # the free ones begin at nothing
                for row, k in zip(rows, at):
                    shift = shift - shift[k] * row
                shift = np.where([k in at for k in range(3)], 0, inside(shift))
            out.append(self._position(letter, rows, ["xyz"[k] for k in at], shift))
        return out

    def at(self, x):
        """The position of a point: (`Position` with this point in it, its letter's entry)."""
        x = np.asarray(x, float)
        keeps = self._stabiliser(x)
        P = np.mean([op.R3 for op in keeps], axis=0)
        rows, at = echelon(P.T)
        from .wyckoff import letter
        known = setting(self.without_primes)
        name = letter(known, x, self.cell)[0] if known else "?"
        return self._position(name, rows, ["xyz"[k] for k in at], x, exact=True)

    def _stabiliser(self, x, tolerance=1e-4):
        return [op for op in self.ops if self.near(op.R3 @ x + op.v[:3] - x, tolerance)]

    def _position(self, letter, rows, names, shift, exact=False):
        x = shift if exact else shift + np.array([.1234, .2718, .3337])[:len(rows)] @ rows
        keeps = self._stabiliser(x)
        M = np.mean([self.moment_matrix(op) for op in keeps], axis=0)
        moment = echelon(M.T)[0] if abs(M).max() > 1e-6 else np.zeros((0, 3))
        points, seen = [], []
        for op in self.ops:
            y = op.R3 @ x + op.v[:3]
            if any(self.near(y - z, 1e-4) for z in seen):
                continue
            seen.append(y)
            points.append((op.R3, op.v[:3], self.moment_matrix(op)))
        return Position(letter, len(points), point_group(keeps, self.magnetic), rows, names, shift,
                        moment, points)

    def orbit(self, position, free=True):
        """[(coordinates, moment)] of all points of a position, as text. Not `free`: numbers for
        the coordinates that may change."""
        out = []
        for R, v, M in position.points:
            shift = self.within(R @ position.shift + v)
            where = expression(position.rows @ R.T if free else [], shift, position.names)
            m = position.moment
            names = ["m" + "xyz"[k] for k in echelon(m)[1]] if len(m) else []
            out.append((where, expression(m @ M.T, np.zeros(3), names)))
        return out

    # Reflections
    def turning(self, op):
        """The matrix on moments with components along x, y and z."""
        C = self.cell.direct.T
        return op.time * op.det * (C @ op.R3 @ np.linalg.inv(C))

    @cached_property
    def zones(self):
        """The zones with their conditions, one of each set of equivalent ones, but none that
        says nothing new."""
        spaces = {}
        rotations = {op.R3.tobytes(): op.R3 for op in self.ops}.values()
        for R in rotations:
            rows = null(R.T - ONE)                           # H R = H
            if len(rows):
                spaces.setdefault(_space(rows), rows)
        left, out = dict(spaces), []
        while left:
            key = next(iter(left))
            family = {}
            for R in rotations:
                rows = echelon(left[key] @ R)[0]
                family[_space(rows)] = rows
            for k in family:
                left.pop(k, None)
            left.pop(key, None)
            out.append(self._zone(min(family.values(), key=_beauty)))
        out.sort(key=lambda z: (-len(z.rows), _beauty(z.rows)))
        return out

    def _zone(self, rows):
        rows = np.array([whole(r) for r in rows])
        at = [int(np.nonzero(r)[0][0]) for r in rows]
        names = ["hkl"[k] for k in at]
        ops = [op for op in self.ops if (rows @ op.R3 == rows).all()]
        phases = np.array([[_simple(p) for p in rows @ op.v[:3]] for op in ops])
        modulus = lcm(*[Fraction(float(v)).limit_denominator(48).denominator
                        for v in phases.ravel()])
        shape = (modulus,) * len(rows)
        n = np.stack(np.meshgrid(*[np.arange(modulus)] * len(rows), indexing="ij"),
                     axis=-1).reshape(-1, len(rows))
        turn = np.exp(2j * np.pi * (n @ phases.T))           # remainders, operations
        nuclear = (abs(turn.mean(axis=1)) > 1e-6)
        magnetic = None
        if self.magnetic:
            T = np.array([self.turning(op) for op in ops])
            F = np.einsum("no,oij->nij", turn, T) / len(ops)
            k = self.cell.reciprocal.T @ (np.array([1.0, 1.618, 2.303])[:len(rows)] @ rows)
            across = np.eye(3) - np.outer(k, k) / (k @ k)
            magnetic = (abs(across @ F).max(axis=(1, 2)) > 1e-6).reshape(shape)
        return Zone(rows, names, expression(rows, np.zeros(3), names).replace(",", " "), modulus,
                    nuclear.reshape(shape), magnetic)

    def on_zone(self, rows):
        """The whole condition for the magnetic reflections on one zone, in words."""
        zone = self._zone(rows)
        return in_words(zone.magnetic, zone.names, zone.modulus)

    def conditions(self, magnetic=False):
        """[(zone, condition in words)], without those that follow from the others."""
        out, zones = [], self.zones
        for zone in zones:
            table = zone.magnetic if magnetic else zone.nuclear
            if table is None or table.all():
                continue
            # what the zones that hold this one say already
            known = np.ones_like(table)
            for wider in zones:
                if len(wider.rows) <= len(zone.rows):
                    continue
                other = wider.magnetic if magnetic else wider.nuclear
                for R in {op.R3.tobytes(): op.R3 for op in self.ops}.values():
                    rows = zone.rows @ R
                    if wider.holds(rows.sum(axis=0)) is None or \
                            any(wider.holds(r) is None for r in rows):
                        continue
                    for n in np.ndindex(*table.shape):
                        # a remainder of the zone stands for several of the wider one
                        many = (np.array(n) + zone.modulus * np.array(m)
                                for m in np.ndindex(*(wider.modulus,) * len(n)))
                        known[n] &= any(other[wider.holds(m @ rows)] for m in many)
            if (known == table).all():
                continue
            text = in_words(table, zone.names, zone.modulus, known)
            out.append((zone.label, text))
        return out

    def there(self, H, magnetic=False):
        """Can the reflection be seen, from the tables of the zones? (for tests)"""
        for zone in self.zones:
            table = zone.magnetic if magnetic else zone.nuclear
            for op in self.representatives:
                at = zone.holds(np.asarray(H) @ op.R3)
                if at is not None and not table[at]:
                    return False
        return True


def _space(rows):
    return np.round(echelon(rows)[0] * 12).astype(int).tobytes()


def _beauty(rows):
    rows = np.array([whole(r) for r in rows])
    return (abs(rows).sum(), (rows < 0).sum(), (-rows).tolist() if len(rows) == 1
            else np.nonzero(rows)[1].tolist())


def suited(operations):
    """A cell that the rotations keep and that has no more symmetry than they need."""
    G = np.array([[25.0, 1.9, -2.3], [1.9, 38.7, 1.1], [-2.3, 1.1, 61.3]])
    R = [op.R3 for op in operations]
    G = np.mean([r.T @ G @ r for r in R], axis=0)
    a = np.sqrt(np.diag(G))
    cos = [G[1, 2] / a[1] / a[2], G[0, 2] / a[0] / a[2], G[0, 1] / a[0] / a[1]]
    return Cell(*a, *np.degrees(np.arccos(cos)))


def point_group(operations, magnetic=False):
    """The symbol of the rotations (and time reversals) of some operations: 4/mmm, m'm2'."""
    seen = {}
    for op in operations:
        seen.setdefault((op.R3.tobytes(), op.time if magnetic else 1), op)
    ops = [Operation(op.R, np.zeros(len(op.v)), key[1]) for key, op in seen.items()]
    if not magnetic:
        import spglib
        return spglib.get_pointgroup(np.array([op.R3 for op in ops]))[0].strip()
    from .magnetic_groups import identify
    return identify(ops, suited(ops).direct).symbol[1:].replace("_", "")


def find(text):
    """(`Lookup`, magnetic group or None) of a number, a symbol or a magnetic group's, or of a
    layer or rod group: 'layer 64'."""
    from .magnetic_groups import named
    from .subperiodic import named as part
    text = str(text).strip()
    if look := part(text):
        return look, None
    if text.isdigit() and 0 < int(text) < 231:
        import gemmi
        text = gemmi.get_spacegroup_reference_setting(int(text)).xhm()
    try:
        return Lookup(SuperspaceGroup.from_symbol(text)), None
    except ValueError:
        pass
    known = named(text)
    if known is None:
        raise ValueError(f"no space group and no magnetic group is called '{text}'; a magnetic "
                         "one has a number such as 62.448 (BNS) or 62.8.509 (OG), or a symbol "
                         "such as Pn'ma'")
    return Lookup(known.group(), magnetic=True), known


def listed(op):
    """x,-y,z+1/2 with a prime if time turns with it."""
    return plain(op) + "'" * (op.time < 0)


__all__ = ["Lookup", "element", "find", "in_words", "listed"]
