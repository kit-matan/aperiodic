"""Torsion angles, least-squares planes and stacked rings, with their uncertainties.

All of them are functions of the positions of a few atoms. Their derivatives by the positions come
from differences, those of the positions by the parameters from `geometry`, so that the
correlations, the cell and what symmetry holds enter as they do for distances.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .geometry import element
from .project import number
from .riding import atom_name, parse_atom

STEP = 1e-4                               # A, of the differences
KEYS = {"torsions", "planes", "values"}


@dataclass(frozen=True)
class Spot:
    """An atom somewhere in the crystal: `images[image]` of the geometry, moved by `n`."""
    atom: int
    image: int
    n: tuple


# Functions of positions (.., atoms, 3) -------------------------------------------------------
def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def torsion(P):
    """Of the chain A-B-C-D in degrees; clockwise is positive when one looks from B to C."""
    b1, b2, b3 = (P[..., k + 1, :] - P[..., k, :] for k in range(3))
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return np.degrees(np.arctan2((np.cross(n1, n2) * _unit(b2)).sum(-1), (n1 * n2).sum(-1)))


def normal(P):
    """Of the plane with the smallest sum of squared distances from the atoms, and their centre."""
    middle = P.mean(-2)
    d = P - middle[..., None, :]
    _, axes = np.linalg.eigh(np.swapaxes(d, -1, -2) @ d)
    return axes[..., 0], middle


def _between(u, v):
    """The angle of two lines, up to 90 degrees."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), abs((u * v).sum(-1))))


class Tables:
    """What can be said of the atoms of a `Geometry`."""

    def __init__(self, geometry):
        self.g, self.st = geometry, geometry.structure
        self.near = {}

    # Where atoms are ---------------------------------------------------------------------
    def spot(self, atom, x):
        """The spot of the image of `atom` whose average position is x."""
        for k, image in enumerate(self.g.images):
            if image.atom == atom:
                n = np.round(x - image.x)
                if abs(x - image.x - n).max() < 1e-3:
                    return Spot(atom, k, tuple(n.astype(int).tolist()))
        raise ValueError(f"no image of {self.st.atoms[atom].label} is there")

    def x(self, spot):
        return self.g.images[spot.image].x + spot.n

    def named(self, text):
        i, op, n = parse_atom(self.st, text)
        atom = self.st.atoms[i]
        o = self.st.frame(atom).group.operations[op]
        return self.spot(i, o.R3 @ atom.x + o.v[:3] + n)

    def home(self, i):
        return self.spot(i, self.st.atoms[i].x)

    def moved(self, spot, op, n):
        """The spot after an operation, given as (R, v), and a translation."""
        return self.spot(spot.atom, op[0] @ self.x(spot) + op[1] + n)

    def name(self, spot):
        return atom_name(self.st, spot.atom, self.g.images[spot.image].op, spot.n)

    def code(self, spot):
        return self.g.symmetry_code(SimpleNamespace(
            image=self.g.images[spot.image], n=np.array(spot.n), sliding=False))

    def label(self, spot):
        return self.st.atoms[spot.atom].label

    # Values ------------------------------------------------------------------------------
    def value(self, spots, f, period=None):
        """((smallest, esd), (mean, esd), (largest, esd)) over t of f(positions), or None if the
        atoms are never all there. With a `period` the values are taken nearest to their mean."""
        st, k = self.st, len(spots)
        st.alone([s.atom for s in spots], "a table")
        ours = st.atoms[spots[0].atom].subsystem
        found = [self.g.position(self.g.images[s.image], np.array(s.n), ours) for s in spots]
        P = np.stack([p for p, _, _ in found], axis=1)
        present = np.logical_and.reduce([there for _, _, there in found])
        if not present.any():
            return None
        value = f(P)
        moves = STEP * np.eye(3 * k).reshape(3 * k, 1, k, 3)
        change = f(P + moves) - f(P - moves)                               # (3 k, t)
        if period:
            change -= period * np.round(change / period)
            around = np.exp(2j * np.pi * value[present] / period).mean()
            middle = np.angle(around) * period / 2 / np.pi
            value = value - period * np.round((value - middle) / period)
        slope = (change / 2 / STEP).T.reshape(-1, k, 3)
        out = self.g._summary(value, present, self._gathered(
            spots, [np.einsum("ta,tap->tp", slope[:, j], J) for j, (_, J, _) in enumerate(found)]))
        if period:                                                 # -180 is written as 180
            out = tuple((v - period * np.ceil(v / period - .5 - 1e-9), e) for v, e in out)
        return out

    @staticmethod
    def _gathered(spots, slopes):
        """One entry for each atom, which may be there with several images."""
        total = {}
        for s, slope in zip(spots, slopes):
            total[s.atom] = total.get(s.atom, 0) + slope
        return list(total.items())

    def measure(self, spots):
        """The distance of two atoms, the angle of three or the torsion angle of four."""
        if len(spots) == 2:
            return self.value(spots, lambda P: np.linalg.norm(P[..., 1, :] - P[..., 0, :], axis=-1))
        if len(spots) == 3:
            def angle(P):
                u, v = (_unit(P[..., k, :] - P[..., 1, :]) for k in (0, 2))
                return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1),
                                             (u * v).sum(-1)))
            return self.value(spots, angle)
        if len(spots) == 4:
            return self.value(spots, torsion, 360.0)
        raise ValueError("a value is of two, three or four atoms")

    def chiral_volume(self, i):
        """Of an atom with three neighbours beside hydrogen, taken in the order of their names."""
        near = [b for b in self._bonds(i) if self._heavy(b[0].atom)]
        if len(near) != 3:
            raise ValueError(f"{self.st.atoms[i].label} has {len(near)} neighbours beside "
                             "hydrogen; a chiral volume needs three")
        spots = [self.home(i), *sorted((s for s, _ in near), key=lambda s: self.label(s).upper())]
        return spots, self.value(spots, lambda P: np.linalg.det(P[..., 1:, :] - P[..., :1, :]))

    # Torsion angles ----------------------------------------------------------------------
    def _heavy(self, i):
        return self.st.atoms[i].element.upper() not in ("H", "D")

    def _bonds(self, i):
        """[(spot, mean length)] of the neighbours of atom i as listed."""
        if i not in self.near:
            self.near[i] = [(Spot(b.image.atom, next(
                k for k, m in enumerate(self.g.images) if m is b.image), tuple(b.n.tolist())),
                b.distance[1][0]) for b in self.g.neighbours(i) if not b.sliding]
        return self.near[i]

    def around(self, spot):
        """The neighbours of an atom anywhere: those of the atom as listed, moved."""
        atom = self.st.atoms[spot.atom]
        o = self.st.frame(atom).group.operations[self.g.images[spot.image].op]
        shift = np.round(self.x(spot) - o.R3 @ atom.x - o.v[:3])
        return [(self.moved(s, (o.R3, o.v[:3]), shift), d) for s, d in self._bonds(spot.atom)]

    def chains(self, hydrogen=False, longest=1.9, widest=170.0):
        """The chains A-B-C-D of bonded atoms, each once: the bond in the middle no longer than
        `longest`, and the angles at its ends up to `widest`."""
        st, out = self.st, []

        def meets(*spots):
            return all(st.atoms[a.atom].meets(st.atoms[b.atom])
                       for a, b in itertools.combinations(spots, 2))

        def bent(a, b, c):
            u, v = (self._at(a) - self._at(b)), (self._at(c) - self._at(b))
            return np.degrees(np.arccos(np.clip(_unit(u) @ _unit(v), -1, 1))) <= widest
        for j in range(len(st.atoms)):
            if not self._heavy(j) and not hydrogen:
                continue
            b, seen = self.home(j), set()
            for c, d in self._bonds(j):
                if d > longest or c.atom < j or not hydrogen and not self._heavy(c.atom):
                    continue
                first = [s for s, _ in self._bonds(j) if s != c]
                last = [s for s, _ in self.around(c) if s != b]
                for a, e in itertools.product(first, last):
                    if a == e or not hydrogen and not (self._heavy(a.atom) and self._heavy(e.atom)):
                        continue
                    chain = a, b, c, e
                    if not meets(*chain) or not bent(a, b, c) or not bent(b, c, e):
                        continue
                    if c.atom == j and self._backwards(chain) in seen:
                        continue                              # the same one from its other end
                    seen.add(chain)
                    out.append(chain)
        return out

    def _at(self, spot):
        return self.x(spot) @ self.st.frame(self.st.atoms[spot.atom]).cell.direct

    def _backwards(self, chain):
        """The chain from its other end, moved so that this end is the atom as listed."""
        c = chain[2]
        atom = self.st.atoms[c.atom]
        o = self.st.frame(atom).group.operations[self.g.images[c.image].op]
        back = np.linalg.inv(o.R3)
        shift = np.round(self.x(c) - o.R3 @ atom.x - o.v[:3])
        return tuple(self.moved(s, (back, -back @ (o.v[:3] + shift)), 0) for s in chain[::-1])

    def torsions(self, chains=None, **limits):
        """[(chain, value)]"""
        found = ((c, self.measure(c)) for c in (self.chains(**limits) if chains is None else chains))
        return [(c, v) for c, v in found if v]

    # Planes ------------------------------------------------------------------------------
    def plane(self, atoms, others=()):
        """The least-squares plane through `atoms`, and how far they and `others` are from it."""
        if len(atoms) < 3:
            raise ValueError("a plane needs three atoms or more")
        spots, m = [*atoms, *others], len(atoms)
        P = np.stack([self._at(s) for s in spots])
        axis, middle = normal(P[:m])
        spread = np.linalg.eigvalsh((P[:m] - middle).T @ (P[:m] - middle))
        if spread[1] < 1e-3:
            raise ValueError(f"{', '.join(map(self.name, atoms))}: these atoms lie on a line")
        # the normal points away from the origin of the cell
        axis = axis * (1 if axis @ middle > 0 else -1)

        def away(k):
            def f(P):
                u, centre = normal(P[..., :m, :])
                u = u * np.where(u @ axis < 0, -1, 1)[..., None]
                return ((P[..., k, :] - centre) * u).sum(-1)
            return f
        # with three atoms these distances are zero whatever the atoms do
        rows = [(s, self.value(spots, away(k)) if k >= m or m > 3 else ((0.0, 0.0),) * 3)
                for k, s in enumerate(spots)]
        own = np.array([v[1][0] for _, v in rows[:m]])
        D = self.st.frame(self.st.atoms[atoms[0].atom]).cell.direct
        return Plane(list(atoms), rows, float(np.sqrt((own**2).mean())), D @ axis,
                     float(axis @ middle))

    def plane_angle(self, first, second):
        """Between the planes through the atoms of the two, up to 90 degrees."""
        m = len(first)
        value = self.value([*first, *second], lambda P: _between(
            normal(P[..., :m, :])[0], normal(P[..., m:, :])[0]))
        # planes that symmetry holds parallel; near zero the angle has no derivative
        return value and tuple(v if v[0] > 1e-4 else (0.0, 0.0) for v in value)

    # Rings -------------------------------------------------------------------------------
    def rings(self, sizes=(5, 6), flat=0.1):
        """The flat rings of the crystal, each once: lists of spots in the order of the bonds."""
        out, seen = [], set()
        for i in range(len(self.st.atoms)):
            start = self.home(i)
            stack = [(start,)]
            while stack:
                way = stack.pop()
                for s, _ in self.around(way[-1]):
                    if s == start and len(way) in sizes and way[1].atom <= way[-1].atom:
                        key = self._class(way)
                        if key not in seen and self._chordless(way):
                            seen.add(key)
                            P = np.stack([self._at(v) for v in way])
                            axis, middle = normal(P)
                            if abs((P - middle) @ axis).max() <= flat:
                                out.append(list(way))
                    elif s not in way and s.atom >= i and len(way) < max(sizes) \
                            and self.st.atoms[s.atom].meets(self.st.atoms[i]):
                        stack.append((*way, s))
        return out

    def _chordless(self, way):
        n = len(way)
        return all(sum(s in way for s, _ in self.around(v)) == 2 for v in way) if n > 3 else True

    def _class(self, way):
        """The same for rings that symmetry makes equal."""
        group = self.st.frame(self.st.atoms[way[0].atom]).group
        best = None
        for o in group.operations:
            x = np.array([o.R3 @ self.x(s) + o.v[:3] for s in way])
            x = x - np.floor(x.mean(0) + 1e-6)
            rows = sorted((s.atom, *np.round(v, 3).tolist()) for s, v in zip(way, x))
            best = min(best, rows) if best else rows
        return tuple((r[0], *(v + 0.0 for v in r[1:])) for r in best)

    def stacks(self, rings=None, reach=4.2, tilt=30.0):
        """The pairs of rings whose centres are closer than `reach` and whose planes are within
        `tilt`: distance of the centres, angle of the planes, distance of the second centre from
        the plane of the first, and how far they are shifted against each other."""
        rings, out = rings if rings is not None else self.rings(), []
        where = [np.mean([self.x(s) for s in ring], axis=0) for ring in rings]
        from .geometry import translations
        for (a, first), (b, second) in itertools.product(enumerate(rings), repeat=2):
            frame = self.st.frame(self.st.atoms[first[0].atom])
            if b < a or frame is not self.st.frame(self.st.atoms[second[0].atom]):
                continue
            found = []
            for o in frame.group.operations:
                middle = o.R3 @ where[b] + o.v[:3]
                whole = np.round(where[a] - middle)
                for n in translations(frame.cell, reach) + whole:
                    d = np.linalg.norm((middle + n - where[a]) @ frame.cell.direct)
                    if not 0.5 < d <= reach:
                        continue
                    ring = [self.moved(s, (o.R3, o.v[:3]), n) for s in second]
                    if set(ring) & set(first) or any(set(ring) == set(r.second) for r in found):
                        continue
                    if any({s for s, _ in self.around(v)} & set(first) for v in ring):
                        continue                              # joined by a bond
                    s = self._stack(first, ring)
                    if s.angle[1][0] <= tilt:
                        found.append(s)
            out += self._once(found) if a == b else found
        return sorted(out, key=lambda s: s.distance[1][0])

    def _once(self, found):
        """Of the neighbours of a ring that are its own images those that differ: seen from the
        neighbour the ring itself is such an image."""
        out = []
        for s in found:
            if not any(abs(s.distance[1][0] - o.distance[1][0]) < 1e-5
                       and abs(s.shift[1][0] - o.shift[1][0]) < 1e-4
                       and self._class([*s.first, *s.second]) == self._class([*o.first, *o.second])
                       for o in out):
                out.append(s)
        return out

    def _stack(self, first, second):
        m, spots = len(first), [*first, *second]

        def centres(P):
            return P[..., m:, :].mean(-2) - P[..., :m, :].mean(-2)

        def height(P):
            return abs((centres(P) * normal(P[..., :m, :])[0]).sum(-1))

        def shift(P):
            return np.sqrt(np.maximum((centres(P)**2).sum(-1) - height(P)**2, 1e-12))
        return Stack(first, second, self.value(spots, lambda P: np.linalg.norm(centres(P), axis=-1)),
                     self.plane_angle(first, second), self.value(spots, height),
                     self.value(spots, shift))


@dataclass
class Plane:
    atoms: list
    rows: list                 # [(spot, distance from the plane)], those that define it first
    rms: float
    equation: np.ndarray       # p, q, r of p x + q y + r z = s in fractional coordinates
    s: float


@dataclass
class Stack:
    first: list
    second: list
    distance: tuple
    angle: tuple
    height: tuple
    shift: tuple


# What a project asks for ----------------------------------------------------------------------
def wanted(structure, given):
    """The block `tables` of a project, checked: {torsions: all or chains, planes: [(atoms, others)],
    values: [atoms]} with the atoms as texts."""
    given = given or {}
    if not isinstance(given, dict) or set(given) - KEYS:
        raise ValueError(f"'tables' has the keys {', '.join(sorted(KEYS))}")

    def atoms(row, what):
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError(f"tables: {what}")
        for a in row:
            try:
                parse_atom(structure, a)
            except ValueError as e:
                raise ValueError(f"tables: {e}") from None
        return [str(a) for a in row]
    out = {"torsions": given.get("torsions") or [], "planes": [], "values": []}
    if out["torsions"] != "all":
        if not isinstance(out["torsions"], list):
            raise ValueError("tables: 'torsions' is `all` or a list of chains of four atoms or more")
        rows = [atoms(c, "a torsion angle has a list of atoms") for c in out["torsions"]]
        if any(len(c) < 4 for c in rows):
            raise ValueError("tables: a chain for torsion angles has four atoms or more")
        out["torsions"] = rows
    for plane in given.get("planes") or []:
        if not isinstance(plane, dict) or set(plane) - {"atoms", "with"} or "atoms" not in plane:
            raise ValueError("tables: a plane is {atoms: [C1, C2, C3, ..], with: [N1, ..]}")
        own = atoms(plane["atoms"], "the atoms of a plane are a list")
        if len(own) < 3:
            raise ValueError("tables: a plane needs three atoms or more")
        out["planes"].append((own, atoms(plane["with"], "'with' is a list of atoms")
                              if plane.get("with") else []))
    for row in given.get("values") or []:
        row = atoms(row, "'values' is a list of lists of atoms")
        if len(row) > 4:
            raise ValueError("tables: a value is of one atom (its chiral volume), two (their "
                             "distance), three (their angle) or four (their torsion angle)")
        out["values"].append(row)
    return out


def chains_of(tables, rows):
    """The chains of four spots in chains of any length."""
    return [tuple(tables.named(a) for a in row[k:k + 4]) for row in rows
            for k in range(len(row) - 3)]


def cif_parts(geometry, given, flag=None):
    """(loops, lines of text) that the block `tables` of a project adds to a CIF."""
    asked, tables = wanted(geometry.structure, given), Tables(geometry)
    ssg = "ssg_" if geometry.structure.group.modulated else ""
    parts = [("_av", 1), ("_min", 0), ("_max", 2)] if geometry.modulated else [("", 1)]
    found = tables.torsions() if asked["torsions"] == "all" else tables.torsions(
        chains_of(tables, asked["torsions"]))
    loops, more, text = [], [], []
    if asked["values"]:
        for row in asked["values"]:
            spots = [tables.named(a) for a in row]
            if len(spots) == 1:
                try:
                    _, value = tables.chiral_volume(spots[0].atom)
                except ValueError as e:
                    text.append(f"no chiral volume: {e}")
                else:
                    text.append(f"chiral volume of {row[0]}: {number(*value[1])} A^3")
                continue
            value = tables.measure(spots)
            if value is None:
                continue
            if len(spots) == 4:
                found += [(tuple(spots), value)] * (tuple(spots) not in [c for c, _ in found])
            elif len(spots) == 2:
                more.append([*map(tables.label, spots), *map(tables.code, spots),
                             *(number(*value[k]) for _, k in parts)])
            else:
                text.append(f"angle {' - '.join(row)}: {number(*value[1])} deg")
    if found:
        head = "_geom_torsion"
        loops.append(([*(f"{head}_atom_site_label_{k}" for k in (1, 2, 3, 4)),
                       *(f"{head}_site_{ssg}symmetry_{k}" for k in (1, 2, 3, 4)),
                       *(f"{head}{p}" for p, _ in parts), *([f"{head}_publ_flag"] if flag else [])],
                      [[*map(tables.label, c), *map(tables.code, c),
                        *(number(*v[k]) for _, k in parts),
                        *([flag(*map(tables.label, c))] if flag else [])] for c, v in found]))
    if more:
        head = "_geom_contact"
        loops.append(([*(f"{head}_atom_site_label_{k}" for k in (1, 2)),
                       *(f"{head}_site_{ssg}symmetry_{k}" for k in (1, 2)),
                       *(f"{head}_distance{p}" for p, _ in parts)], more))
    if asked["planes"]:
        text += plane_lines(tables, asked["planes"])
    return loops, text


def plane_lines(tables, planes, note=None):
    """The text that describes least-squares planes [(atoms, others)], given as names."""
    out, before = [], None
    for own, others in planes:
        plane = tables.plane(*([tables.named(a) for a in row] for row in (own, others)))
        p, q, r = plane.equation
        out.append(f"plane {p:.4f} x {q:+.4f} y {r:+.4f} z = {plane.s:.4f} A   through "
                   f"{', '.join(own)}")
        for k, (spot, value) in enumerate(plane.rows):
            out.append(f"  {'*' if k < len(own) else ' '} {number(*value[1]):>12s}  "
                       f"{tables.name(spot)}")
        out.append(f"    root mean square of those marked * {plane.rms:.4f} A")
        angle = tables.plane_angle(before, plane.atoms) if before else None
        if angle:
            out.append(f"    angle to the plane before {number(*angle[1])} deg")
        if note:
            note(plane, angle)
        before = plane.atoms
    return out
