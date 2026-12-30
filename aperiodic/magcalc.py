"""A project of pyMagCalc, which computes spin waves, from a magnetic structure.

A refined structure says where the moments are and how they point. The spin waves need three things
more: the space group of the crystal, since that and not the magnetic group decides which exchange
constants are equal; the length of the spins; and the exchange constants. The first is found here
from all the atoms, the second is that of the free ion unless the user says otherwise, and the third
is left to the user: every inequivalent bond gets a parameter with a starting value whose sign suits
the structure.

The cell of the project is that of the crystal and not of the magnetic order. An order with a larger
cell becomes a propagation vector and a turn about an axis, and only if it is no such turn is the whole
magnetic cell written with its bonds one by one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from .cell import Cell
from .export import neutral
from .geometry import SAME_PLACE, _Vector, images, waves_at
from .spin_groups import flatness, turn

NEAR = .005                              # Angstrom: atoms that symmetry may move to be exact
LEAST = .02                              # Bohr magnetons: a smaller moment has no direction
EVEN = .02                               # of the length of a moment: turns and lengths agree
FARTHEST = 20.0                          # Angstrom, of the search for bonds
SERIES = ("Sc Ti V Cr Mn Fe Co Ni Cu Zn").split()
HALF_FILLED = {("Gd", 3): 3.5, ("Eu", 2): 3.5, ("Tb", 4): 3.5}


def valence(ion):
    digits = "".join(c for c in ion[len(neutral(ion)):] if c.isdigit())
    return int(digits) if digits else (1 if "+" in ion else 0)


def free_spin(ion):
    """S of an ion with a half-filled shell or of the first row of transition metals, high spin;
    None for all others."""
    element, charge = neutral(ion), valence(ion)
    if (element, charge) in HALF_FILLED:
        return HALF_FILLED[element, charge]
    if element not in SERIES or charge < 2:
        return None
    electrons = SERIES.index(element) + 3 - charge
    if not 0 < electrons < 10:
        return None
    return min(electrons, 10 - electrons) / 2


def read_spins(texts):
    """{"Cu": 0.5} of Cu=1/2 or Fe3+=5/2 or the label of a site."""
    out = {}
    for text in texts or []:
        name, _, value = text.partition("=")
        try:
            S = float(Fraction(value))
        except (ValueError, ZeroDivisionError):
            S = 0
        if not name or S <= 0 or abs(2 * S - round(2 * S)) > 1e-9:
            raise ValueError(f"--spin {text}: write an ion, an element or a site and its spin, such "
                             "as Cu=1/2")
        out[name] = S
    return out


def read_path(texts):
    """[(name, point)] of points like 0,0,1/2, or X=1/2,0,0 to name them."""
    out = []
    for k, text in enumerate(texts):
        name, _, point = text.rpartition("=")
        try:
            q = [float(Fraction(v)) for v in point.split(",")]
        except (ValueError, ZeroDivisionError):
            q = []
        if len(q) != 3:
            raise ValueError(f"--path {text}: three numbers such as 0,0,1/2, or X=1/2,0,0")
        out.append((name or "Q" + str(k + 1), q))
    if len(out) < 2:
        raise ValueError("--path: at least two points")
    return out


# The crystal ---------------------------------------------------------------------------------
@dataclass
class Place:
    x: np.ndarray                        # in the cell of the structure
    kind: tuple                          # what is there, apart from its moment
    atom: object = None                  # the atom with the moment
    vector: object = None


class Order:
    """The atoms and moments of a structure in its own cell."""

    def __init__(self, structure, notes):
        if structure.subsystems:
            raise ValueError("a composite crystal has no single cell for spin waves")
        self.group, self.basic, self.basic_rows = structure.group, structure, None
        if structure.group.modulated and structure.group.commensurate:
            from .commensurate import superstructure
            self.basic_rows = np.linalg.inv(structure.group.supercell)
            structure = superstructure(structure)
        self.structure, self.wave = structure, structure.group.modulated
        if self.wave and structure.group.d > 1:
            raise ValueError("an incommensurate order with several propagation vectors has no "
                             "exact spin waves; describe it in a supercell first")
        if self.wave and any(len(a.disp) or a.crenel is not None for a in structure.atoms):
            notes.append("the displacements of the modulation: the atoms are at their average places")
        self.cell, self.places = structure.cell, []
        kinds = {}
        for im in images(structure):
            a = structure.atoms[im.atom]
            v = _Vector(a, im.p)
            near = [k for k, p in enumerate(self.places) if self._apart(p.x, v.x) < SAME_PLACE]
            if not near:
                self.places.append(Place(v.x, ()))
                near = [len(self.places) - 1]
            k = near[0]
            if a.nuclear:
                kinds.setdefault(k, []).append((neutral(a.element), a.ion or "",
                                                round(float(np.ravel(a.occ)[0]), 2)))
            if a.magnetic:
                if self.places[k].atom is not None:
                    raise ValueError(f"{a.label} and {self.places[k].atom.label} have moments at the "
                                     "same place: linear spin-wave theory needs one spin at each")
                self.places[k].atom, self.places[k].vector = a, v
        for k, p in enumerate(self.places):
            p.kind = tuple(sorted(kinds.get(k, [("moment", p.atom.ion if p.atom else "", 1.0)])))
        self.x = np.array([p.x for p in self.places]).reshape(-1, 3)
        self.magnetic = [k for k, p in enumerate(self.places) if p.atom is not None]
        if not self.magnetic:
            raise ValueError("the structure has no moments; give them to its magnetic atoms first")
        thin = sorted({p.atom.label for p in self.places if p.atom is not None and
                       (len(p.kind) > 1 or float(np.ravel(p.atom.occ)[0]) < .999)})
        if thin:
            notes.append(f"the partial occupancy of {', '.join(thin)}: the spin waves are those of "
                         "full sites")

    def _apart(self, x, y):
        d = x - y
        return np.linalg.norm((d - np.round(d)) @ self.cell.direct)

    def find(self, x):
        """The place at x, a point of any cell."""
        d = x - self.x
        far = np.linalg.norm((d - np.round(d)) @ self.cell.direct, axis=1)
        k = int(far.argmin())
        return k if far[k] < 10 * NEAR else None

    def moment(self, k, x):
        """The moment of place k in the cell where it is at x, in Bohr magnetons along x, y, z."""
        v = self.places[k].vector
        m = v.moment
        if len(v.moment_mod):
            n = np.round(x - v.x)
            m = m + waves_at(v.moment_mod, self.structure.q @ (v.x + n),
                             self.group.combinations)
        return (m / self.cell.lengths) @ self.cell.direct

    def operations(self, notes):
        """(number of the space group, axes of a primitive cell as rows, [(R, t)] on those axes) of the
        crystal without its moments. The magnetic cell need not have the symmetry of the crystal, so
        that is sought in the primitive cell."""
        import spglib

        from .supergroups import primitive
        direct = self.cell.direct
        if all(p.atom is not None for p in self.places):
            notes.append("the crystal around the moments: only magnetic atoms are in the model, so the "
                         "symmetry is that of its magnetic group. With all atoms fewer bonds may differ")
            ops = [(op.R3, op.v[:3] % 1) for op in self.structure.group.operations]
            prim = primitive([t for R, t in ops if (R == np.eye(3)).all()], direct)
            back = np.linalg.inv(prim.T)
            ops = {np.round(back @ R @ prim.T).astype(int).tobytes(): (back @ R @ prim.T, back @ t)
                   for R, t in ops}.values()
        else:
            kinds = sorted({p.kind for p in self.places})
            number = np.array([kinds.index(p.kind) + 1 for p in self.places])
            found = spglib.get_symmetry((direct, self.x, number), symprec=NEAR)
            if found is None:
                raise ValueError("the symmetry of the crystal was not found; do atoms overlap?")
            prim = primitive([t for R, t in zip(found["rotations"], found["translations"])
                              if (R == np.eye(3)).all()], direct)
            x = self.x @ np.linalg.inv(prim)
            keep = []
            for i in range(len(x)):
                d = x[keep] - x[i]
                if not len(d) or np.linalg.norm((d - np.round(d)) @ prim @ direct,
                                                axis=1).min() > 10 * NEAR:
                    keep.append(i)
            found = spglib.get_symmetry((prim @ direct, x[keep], number[keep]), symprec=NEAR)
            ops = zip(found["rotations"], found["translations"])
        ops = [(np.round(R).astype(int), np.asarray(t)) for R, t in ops]
        kind = spglib.get_spacegroup_type_from_symmetry(
            [R for R, _ in ops], [t for _, t in ops], lattice=prim @ direct, symprec=NEAR / 5)
        if kind is None:
            raise ValueError("the space group of the crystal could not be named; please report this")
        return kind.number, prim, ops


def _on(rows, prim, operations):
    """The operations of the primitive cell on other axes (rows, like prim by those of the
    structure) with the same origin, or None if those axes do not have the symmetry."""
    T = rows @ np.linalg.inv(prim)
    if abs(T - np.round(T)).max() > 2e-3:
        return None
    T = np.round(T)
    back = np.linalg.inv(T.T)
    most = abs(T).sum(axis=0).astype(int)
    n = np.array(list(product(*(range(-m, m + 1) for m in most)))) @ back.T
    size = round(abs(np.linalg.det(T)))
    n = np.unique(np.round(n % 1 * size).astype(int) % size, axis=0) / size
    out = []
    for R, t in operations:
        W = back @ R @ T.T
        if abs(W - np.round(W)).max() > 1e-6:
            return None
        out += [(np.round(W).astype(int), (back @ t + v) % 1) for v in n]
    return out


def _tabulated(number, operations):
    """The Hall number of the setting that has just these operations, or None."""
    import spglib
    for hall in range(1, 531):
        if spglib.get_spacegroup_type(hall).number != number:
            continue
        table = spglib.get_symmetry_from_database(hall)
        if len(table["rotations"]) != len(operations):
            continue
        t = np.array([w for _, w in operations])
        R = np.array([W for W, _ in operations])
        for W, w in zip(table["rotations"], table["translations"]):
            d = t[(R == W).all(axis=(1, 2))] - w
            if not len(d) or abs(d - np.round(d)).max(axis=1).min() > 3e-3:
                break
        else:
            return hall
    return None


# The project ---------------------------------------------------------------------------------
@dataclass
class Spins:
    """The magnetic atoms of the cell that is written, and what is around them."""
    rows: np.ndarray                     # its axes by those of the structure
    origin: np.ndarray
    number: int
    hall: int | None                     # None: no symmetry in the project, all bonds are listed
    operations: list
    cell: Cell = None
    x: np.ndarray = None
    source: list = None                  # the places
    moments: np.ndarray = None
    k: np.ndarray = None
    axis: np.ndarray = None
    cone: float = 0.0
    size: list = None                    # of the magnetic cell
    orbits: list = field(default_factory=list)
    crystal: object = None               # without symmetry: the primitive cell of the crystal, with it


def _place(order, s):
    """The atoms of the new cell, and a function for the moment of one in another cell."""
    axes = s.rows @ order.cell.direct
    lengths = np.linalg.norm(axes, axis=1)
    cosine = [axes[i] @ axes[j] / lengths[i] / lengths[j] for i, j in ((1, 2), (0, 2), (0, 1))]
    s.cell = Cell(*lengths, *np.degrees(np.arccos(cosine)))
    back = np.linalg.inv(s.rows.T)
    inside = abs(back - np.round(back)).max() < 1e-6          # the old axes are of the new lattice
    n = np.array(list(product((0,) if inside else range(-4, 5), repeat=3)))
    x, source = [], []
    for k in order.magnetic:
        for y in (order.x[k] + n - s.origin) @ back.T:
            y = y - np.floor(y + 1e-6)
            if not any(np.linalg.norm((y - z - np.round(y - z)) @ s.cell.direct) < SAME_PLACE
                       for z in x):
                x.append(y)
                source.append(k)
    s.x, s.source = np.array(x), source
    places = np.array(x)                                     # exactly as the symmetry wants them
    total, count = np.zeros_like(places), np.zeros(len(x))
    for R, t in s.operations:
        y = places @ R.T + t
        d = y[:, None] - places[None]
        d -= np.round(d)
        far = np.linalg.norm(d @ s.cell.direct, axis=2)
        k = far.argmin(axis=1)
        if far.min(axis=1).max() > 10 * NEAR:
            raise ValueError("the magnetic atoms do not have the symmetry of the crystal; please "
                             "report this")
        np.add.at(total, k, places[k] + d[np.arange(len(k)), k])
        np.add.at(count, k, 1)
    s.x = total / count[:, None] if s.operations else places
    s.x -= np.floor(s.x + 1e-6)
    s.x[abs(s.x) < 1e-6] = 0
    turned = s.cell.direct.T @ np.linalg.inv(axes.T)

    def at(shift):
        """The moments in the cell at `shift`."""
        out = []
        for y in places + shift:
            old = s.rows.T @ y + s.origin
            out.append(turned @ order.moment(order.find(old), old))
        return np.array(out)
    return at


def _spiral(order, s, at):
    """Finds the turn that takes the moments from cell to cell: True, or False if there is none."""
    first = at(np.zeros(3))
    s.moments = first
    steps = [at(e) for e in np.eye(3)]
    size = np.linalg.norm(first, axis=1).max()
    if order.wave:
        many = np.array([at(n) for n in np.vstack([
            np.zeros(3), *(j * np.eye(3) for j in range(1, 14))]).astype(int)])
        length = np.linalg.norm(many, axis=2)
        if (np.ptp(length, axis=0) > EVEN * size).any():
            i = int(np.ptp(length, axis=0).argmax())
            raise ValueError(
                f"the moment of {order.places[s.source[i]].atom.label} changes its length along the "
                f"modulation, from {length[:, i].min():.2f} to {length[:, i].max():.2f} uB. Linear "
                "spin-wave theory needs spins of constant length: refine a helix or a cycloid, or "
                "a commensurate order")
        s.k = s.rows @ order.structure.q
        v = many - many.mean(axis=0)
        candidates = [flatness(v[:, i])[0][2] for i in [int(np.ptp(v, axis=0).max(axis=1).argmax())]]
    else:
        if all(np.linalg.norm(m - first, axis=1).max() < EVEN * size for m in steps):
            s.k = np.zeros(3)
            return True
        axes, _, off = flatness(first)
        candidates = [axes[2]] if off < EVEN * size else []
        apart = np.vstack([m - first for m in steps])        # a cone: what changes is in a plane
        candidates.append(flatness(apart)[0][2])
    for n in [c * sign for c in candidates for sign in (1, -1)]:
        if s.k is None or not order.wave:
            u = np.cross(n, first)
            flat = first - np.outer(first @ n, n)
            angle = [np.arctan2((u * m).sum(), (flat * m).sum()) for m in steps]
            k = np.array(angle) / 2 / np.pi
            near = np.array([float(Fraction(v).limit_denominator(12)) for v in k])
            k = np.where(abs(near - k) < 2e-3, near, k)
            k = np.where(abs(k + .5) < 1e-9, .5, k)
        else:
            k = s.k
        if all(np.linalg.norm(first @ turn(n, 2 * np.pi * v).T - m, axis=1).max() < 1.5 * EVEN * size
               for v, m in zip(k, steps)):
            break
    else:
        if order.wave:
            raise ValueError("the moments do not all turn about one axis and in one sense: such an "
                             "order has no exact spin waves here; describe it in a supercell first")
        return False
    along = first @ n
    if abs(along).max() < EVEN * size:
        s.cone = 0.0
    else:
        angles = np.degrees(np.arccos(along / np.linalg.norm(first, axis=1)))
        if np.ptp(angles) > 1.5:
            if order.wave:
                raise ValueError("the cones of the moments differ from site to site: such an order has "
                                 "no exact spin waves here")
            return False
        s.cone = float(angles.mean())
        if s.cone > 90:
            n, k, s.cone = -n, -k, 180 - s.cone
    s.k, s.axis = k, n
    if not order.wave:
        parts = [Fraction(float(v)).limit_denominator(12) for v in k]
        if max(abs(float(p) - v) for p, v in zip(parts, k)) > 1e-6:
            return False
        s.size = [p.denominator for p in parts]
    return True


def crystal(structure, notes):
    """The cell to write with its atoms, moments and symmetry."""
    from .supergroups import _settings, standard
    order = Order(structure, notes)
    number, prim, ops = order.operations(notes)
    s = None
    trials = [np.eye(3)] if order.basic_rows is None else [order.basic_rows, np.eye(3)]
    trials += [np.diag(1 / np.array(n)) for n in sorted(product((1, 2, 3, 4), repeat=3), key=np.prod)
               if np.prod(n) > 1]
    for rows in trials:
        if np.linalg.det(rows) <= 0:
            continue
        mine = _on(rows, prim, ops)
        hall = _tabulated(number, mine) if mine else None
        if hall:
            s = Spins(rows, np.zeros(3), number, hall, _exact(hall))
            break
    if s is None:
        _, _, rows, origin = standard(prim @ order.cell.direct, ops)
        rows, origin = rows @ prim, origin @ prim
        if np.linalg.det(rows) < 0:
            raise ValueError("the axes of the tables turned out left-handed; please report this")
        hall = _settings()[number][0]
        s = Spins(rows, origin, number, hall, _exact(hall))
    at = _place(order, s)
    if not _spiral(order, s, at):
        notes.append("the space group, for symmetry_rules: from cell to cell the moments do not turn "
                     "about one axis, so the whole magnetic cell is written and every bond is listed")
        s = Spins(np.eye(3), np.zeros(3), number, None, [])
        at = _place(order, s)
        s.crystal = Spins(prim, np.zeros(3), number, None, ops)
        _place(order, s.crystal)
        s.moments = at(np.zeros(3))
        s.k = np.zeros(3)
    small = np.linalg.norm(s.moments, axis=1) < LEAST
    if small.any():
        labels = sorted({order.places[k].atom.label for k, no in zip(s.source, small) if no})
        raise ValueError(f"no moment at {', '.join(labels)}: every spin needs a direction. Refine it, or "
                         "take `moment` away from sites that have none")
    return order, s, at


def _exact(hall):
    import spglib
    table = spglib.get_symmetry_from_database(hall)
    return list(zip(table["rotations"], table["translations"]))


# Bonds ---------------------------------------------------------------------------------------
@dataclass
class Orbit:
    length: float
    bonds: list                          # (i, j, cell of j), each bond once
    along: float = 0.0                   # the mean cosine between its spins
    value: float = 0.0


def bonds_within(s, reach):
    """Every bond once, in classes of equal ones, the shortest first."""
    direct, x = s.cell.direct, s.x
    most = np.ceil(reach * s.cell.reciprocal_lengths).astype(int) + 1
    n = np.array(list(product(*(range(-m, m + 1) for m in most))))
    found = {}
    for i in range(len(x)):
        for j in range(len(x)):
            far = np.linalg.norm((x[j] + n - x[i]) @ direct, axis=1)
            for v, r in zip(n[(far <= reach) & (far > .1)], far[(far <= reach) & (far > .1)]):
                found[_bond(i, j, v)] = r
    if s.crystal is not None:
        return _as_in_the_crystal(s, found, reach)
    moves = []
    for R, t in s.operations:
        y = x @ R.T + t
        d = y[:, None] - x[None]
        k = np.linalg.norm((d - np.round(d)) @ direct, axis=2).argmin(axis=1)
        moves.append((R, k, np.round(d[np.arange(len(x)), k]).astype(int)))
    left, out = dict(sorted(found.items(), key=lambda b: (round(b[1], 4), b[0]))), []
    while left:
        i, j, v = next(iter(left))
        mine = {_bond(k[i], k[j], np.asarray(R) @ v + shift[j] - shift[i]) for R, k, shift in moves}
        mine = sorted(mine)
        out.append(Orbit(float(np.mean([found.get(b, left[i, j, v]) for b in mine])),
                         [(i, j, v), *(b for b in mine if b != (i, j, v))]))
        for b in mine:
            left.pop(b, None)
    return out


def _as_in_the_crystal(s, found, reach):
    """The bonds of a magnetic cell in the classes of the crystal."""
    c, home = s.crystal, []
    for y in s.x @ s.rows @ np.linalg.inv(c.rows):
        d = y - c.x
        k = np.linalg.norm((d - np.round(d)) @ c.cell.direct, axis=1).argmin()
        home.append((k, np.round(d[k])))
    T = s.rows @ np.linalg.inv(c.rows)
    orbits = bonds_within(c, reach + 10 * NEAR)
    which = {b: n for n, o in enumerate(orbits) for b in o.bonds}
    out = [Orbit(o.length, []) for o in orbits]
    for i, j, v in sorted(found):
        (a, m), (b, n) = home[i], home[j]
        out[which[_bond(a, b, np.round(n + v @ T - m))]].bonds.append((i, j, v))
    return [o for o in out if o.bonds]


def _bond(i, j, v):
    a = int(i), int(j), tuple(int(n) for n in v)
    b = a[1], a[0], tuple(-n for n in a[2])
    return max(a, b) if a[0] == a[1] else min(a, b)


def connected(bonds, n):
    """Do these bonds hold all n atoms together, in all three directions?"""
    near = {i: [] for i in range(n)}
    for i, j, v in bonds:
        near[i].append((j, np.array(v)))
        near[j].append((i, -np.array(v)))
    where, queue, loops = {0: np.zeros(3, int)}, [0], []
    while queue:
        i = queue.pop()
        for j, v in near[i]:
            if j not in where:
                where[j] = where[i] + v
                queue.append(j)
            else:
                loops.append(where[i] + v - where[j])
    return len(where) == n and len(loops) > 0 and np.linalg.matrix_rank(np.array(loops)) == 3


def choose_bonds(s, at, within=None):
    """The classes of bonds of the project, with starting values."""
    if within is not None and not 0 < within <= FARTHEST:
        raise ValueError(f"--within: a distance up to {FARTHEST:g} A")
    reach, far = within or 4.0, {}

    def there(v):
        if v not in far:
            m = at(np.array(v))
            far[v] = m / np.linalg.norm(m, axis=1)[:, None]
        return far[v]
    while True:
        orbits = bonds_within(s, reach)
        for o in orbits:
            o.along = float(np.mean([there((0, 0, 0))[i] @ there(v)[j] for i, j, v in o.bonds]))
        chosen, held, enough = [], False, None
        for o in orbits:
            if within is None and held and o.length > chosen[-1].length + 1e-3:
                break
            chosen.append(o)
            strong = [b for c in chosen if abs(c.along) > .05 for b in c.bonds]
            held = held or connected(strong, len(s.x))
            if enough is None and {i for b in strong for i in b[:2]} == set(range(len(s.x))) and \
                    connected([b for c in chosen for b in c.bonds], len(s.x)):
                enough = o.length
        if within is not None or held or reach >= FARTHEST:
            break
        reach = min(reach * 1.3, FARTHEST)
    if within is None and not held and enough:               # sublattices without a mean field between
        chosen = [o for o in chosen if o.length <= enough + 1e-3]
    if not chosen:
        raise ValueError(f"no two magnetic atoms are within {reach:g} A; give a larger --within")
    told = [o.length for o in chosen if abs(o.along) > .05]
    for o in chosen:
        if abs(o.along) > .05:
            o.value = -np.sign(o.along) * (1.0 if o.length <= 1.1 * told[0] else .1)
    s.orbits = chosen
    return held


def at_rest(s, at, spin):
    """Changes the starting values, but no sign, so that the field of the neighbours at each spin lies
    along it. False if that would take too much: the values are left as they were."""
    n, active = s.moments / np.linalg.norm(s.moments, axis=1)[:, None], [o for o in s.orbits if o.value]
    size, cells = np.array([abs(o.value) for o in active]), {}
    fields = np.zeros((len(active), len(n), 3))
    for f, o in zip(fields, active):
        for i, j, v in o.bonds:
            for a, b, w in ((i, j, v), (j, i, tuple(-c for c in v))):
                if w not in cells:
                    m = at(np.array(w))
                    cells[w] = m / np.linalg.norm(m, axis=1)[:, None]
                f[a] += spin[b] * cells[w][b]
    across = fields - (fields * n).sum(axis=2)[:, :, None] * n
    A = across.reshape(len(active), -1).T * size             # the unknowns are 1 at the start
    scale = np.abs(fields).max() * size.max()
    u, d, vt = np.linalg.svd(A / scale, full_matrices=False)
    rows = vt[d > .02]                                       # less is the error of the refined angles
    signs = np.sign([o.value for o in active])
    ones = signs * 1.0
    if not len(rows) or abs(rows @ ones).max() < 2e-3:
        return True
    found = lsq_linear(np.vstack([1e4 * rows, np.eye(len(active))]), np.append(np.zeros(len(rows)), ones),
                       (np.where(signs > 0, .2, -5), np.where(signs > 0, 5, -.2)), tol=1e-12)
    if abs(rows @ found.x).max() > 1e-3:
        return False
    for o, x, a in zip(active, found.x, size):
        o.value = float(round(x * a, 6))
    return True


# Writing -------------------------------------------------------------------------------------
def _n(v, digits=6):
    text = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return "0.0" if text in ("-0", "0", "") else text if "." in text else text + ".0"


def _row(v, digits=6):
    return "[" + ", ".join(_n(c, digits) for c in v) + "]"


def _whole(v):
    return "[" + ", ".join(str(int(c)) for c in v) + "]"


def _axes(rows, names="abc"):
    out = []
    for r in rows:
        text = ""
        for c, name in zip(r, names):
            if abs(c) > 1e-6:
                f = Fraction(float(c)).limit_denominator(24)
                size = "" if abs(f) == 1 else str(abs(f)) + "*"
                text += ("-" if f < 0 else "+" if text else "") + size + name
        out.append(text)
    return ", ".join(out)


def spin_of(atom, spins):
    for name in (atom.label, atom.ion, neutral(atom.ion)):
        if name in spins:
            return spins[name]
    S = free_spin(atom.ion)
    if S is None:
        raise ValueError(f"the spin of {atom.ion} depends on its surroundings: give it, such as --spin "
                         f"{neutral(atom.ion)}=1/2")
    return S


def write_magcalc(structure, path, title, spins=None, within=None, points=None):
    """Writes the project; returns what the screen says of it and what is not in the file."""
    import spglib
    notes, said = [], []
    order, s, at = crystal(structure, notes)
    held = choose_bonds(s, at, within)
    spins = read_spins(spins)
    atoms = [order.places[k].atom for k in s.source]
    unknown = set(spins) - {n for a in atoms for n in (a.label, a.ion, neutral(a.ion))}
    if unknown:
        raise ValueError(f"--spin: no magnetic {', '.join(sorted(unknown))}; there are "
                         + ", ".join(sorted({a.label for a in atoms})))
    S = [spin_of(a, spins) for a in atoms]
    rests = at_rest(s, at, S)
    count, labels = {}, []
    for a in atoms:
        count[a.label] = count.get(a.label, 0) + 1
        labels.append(f"{a.label}_{count[a.label]}")
    lengths = np.linalg.norm(s.moments, axis=1)
    for a in {id(a): a for a in atoms}.values():
        k = [i for i, b in enumerate(atoms) if b is a]
        most = 2 * S[k[0]]
        said.append(f"{a.label}: {len(k)} in the cell, {a.ion}, S = {Fraction(S[k[0]])}, refined moment "
                    f"{lengths[k].mean():.3f} uB of {most:g}")
        if lengths[k].max() > 1.1 * most:
            said.append(f"  that is more than g S = {most:g} uB: is the spin right? --spin sets it")
    kind = spglib.get_spacegroup_type(s.hall) if s.hall else None
    kept = s.hall and np.allclose(s.rows, np.eye(3)) and not s.origin.any()
    lines = [f"# {title}", "# Written by Aperiodic for pyMagCalc from a magnetic structure.",
             "# THE EXCHANGE CONSTANTS ARE NOT MEASURED. They are starting values whose signs suit the",
             "# structure. Put in your own, then: magcalc check, magcalc run.", ""]
    names = [f"J{k + 1}" for k in range(len(s.orbits))]
    lines += ["parameters:                  # meV; J > 0 is antiferromagnetic"]
    spin = np.array(S)
    for name, o in zip(names, s.orbits):
        i, j, _ = o.bonds[0]
        lines.append(f"  {name + ':':<5}{_n(o.value):<9} # {atoms[i].label}-{atoms[j].label}, "
                     f"{o.length:.4f} A, {len(o.bonds)} in the cell, mean cosine of the spins "
                     f"{o.along + 0:.2f}")
    lines += [f"parameter_order: [{', '.join(names)}]", ""]
    where = "the cell of the project" if kept else "a, b, c = " + _axes(s.rows) + \
        (f", origin {_row(s.origin, 5)}, of the project" if s.origin.any() else " of the project")
    if order.basic_rows is not None and not kept:
        rows = s.rows @ np.linalg.inv(order.basic_rows)
        where = "the cell of the project" if np.allclose(rows, np.eye(3)) and not s.origin.any() else \
            "a, b, c = " + _axes(rows) + " of the project" + (", another origin" if s.origin.any() else "")
    said.insert(0, "cell: " + where + (f"; {kind.international_full}"
                                       + (f" ({kind.choice})" if kind.choice else "")
                                       if kind else "; no space group, all bonds are listed"))
    cell = ", ".join(f"{n}: {_n(v)}" for n, v in zip(("a", "b", "c", "alpha", "beta", "gamma"),
                                                    s.cell.parameters))
    lines += ["crystal_structure:", f"  # {where}"]
    if kind:
        lines += [f"  # {kind.international_full}" + (f", setting {kind.choice}" if kind.choice else ""),
                  "  lattice_parameters: {" + cell + ",",
                  f"                       space_group: {s.number}, hall_number: {s.hall}" + "}"]
    else:
        lines += ["  # the magnetic cell: its order is no turn about one axis",
                  "  lattice_parameters: {" + cell + "}"]
    lines.append("  atom_mode: explicit")
    if s.size and max(s.size) > 1:
        lines.append(f"  magnetic_supercell: {_whole(s.size)}")
        said.append(f"order: k = {_row(s.k)}, a cell of {' x '.join(map(str, s.size))}")
    elif order.wave:
        said.append(f"order: k = {_row(s.k)}, computed in the frame that turns with the spins")
    lines.append("  atoms_uc:")
    for name, x, a, S_ in zip(labels, s.x, atoms, S):
        lines.append(f"    - {{label: {name}, pos: {_row(x, 9)}, spin_S: {S_:g}, ion: "
                     f"{neutral(a.ion)}{valence(a.ion)}+}}" if valence(a.ion) else
                     f"    - {{label: {name}, pos: {_row(x, 9)}, spin_S: {S_:g}, ion: {neutral(a.ion)}}}")
    lines += ["", "interactions:"]
    if s.hall:
        lines.append("  symmetry_rules:            # one bond of each class; the space group makes the others")
        for name, o in zip(names, s.orbits):
            i, j, v = o.bonds[0]
            lines.append(f"    - {{type: heisenberg, ref_pair: [{labels[i]}, {labels[j]}], offset: "
                         f"{_whole(v)}, distance: {o.length:.4f}, value: {name}}}")
    else:
        for name, o in zip(names, s.orbits):
            for i, j, v in o.bonds:
                for a, b, w in ((i, j, v), (j, i, [-c for c in v])):
                    lines.append(f"  - {{type: heisenberg, pair: [{labels[a]}, {labels[b]}], rij_offset: "
                                 f"{_whole(w)}, value: {name}}}")
    unit = s.moments / lengths[:, None]
    lines += ["", "magnetic_structure:          # directions along x, y, z with a along x and b in the xy "
              "plane", "  enabled: true"]
    if s.k.any():
        lines += ["  type: single_k", f"  k: {_row(s.k, 9)}", f"  axis: {_row(s.axis, 12)}"]
        if s.cone:
            lines.append(f"  cone_angle_deg: {_n(s.cone, 3)}")
        lines.append("  S0:                        # in the cell at the origin")
    else:
        lines += ["  type: pattern", "  pattern_type: generic", "  directions:"]
    lines += [f"    - {_row(u, 12)}" for u in unit]
    if points:
        points = read_path(points)
    else:
        points = [("Gamma", [0, 0, 0]), ("X", [.5, 0, 0]), ("M", [.5, .5, 0]), ("Gamma", [0, 0, 0]),
                  ("Z", [0, 0, .5])]
    lines += ["", "q_path:                      # in reciprocal lattice units of the cell above"]
    for name, q in dict((n, q) for n, q in points).items():
        lines.append(f"  {name}: {_row(q)}")
    lines += [f"  path: [{', '.join(n for n, _ in points)}]", "  points_per_segment: 60"]
    strength = np.zeros(len(s.x))
    for o in s.orbits:
        for i, j, _ in o.bonds:
            strength[i] += abs(o.value) * spin[j]
            strength[j] += abs(o.value) * spin[i]
    top = max(2 * strength.max(), 1.0)
    stem = Path(path).stem
    lines += ["", "tasks: {dispersion: true, plot_dispersion: true, sqw_map: true, plot_sqw_map: true}", "",
              "plotting:", "  save_plot: true", "  show_plot: false", "  auto_scale_disp: true",
              f"  disp_plot_filename: {stem}_dispersion.png", f"  sqw_plot_filename: {stem}_sqw.png",
              f"  energy_limits_sqw: [0, {_n(top, 2)}]", f"  broadening_width: {_n(top / 60, 3)}", "",
              "output:", f"  disp_data_filename: {stem}_dispersion.npz",
              f"  sqw_data_filename: {stem}_sqw.npz", "", "calculation:", "  cache_mode: none"]
    if max(S) > .5:
        lines.append("  # mode: SUN                # needed if you add a single-ion anisotropy")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    said.append(f"{len(s.orbits)} classes of bonds up to {s.orbits[-1].length:.2f} A, with starting "
                "values that are not measured")
    if not rests:
        said.append("  no such values keep all spins in their refined directions, and magcalc run will stop "
                    "there: your constants, a Dzyaloshinskii-Moriya vector or an anisotropy must do it")
    if not held:
        said.append("  with these values not all spins are held together in three dimensions: some spin "
                    "waves will cost no energy" + ("" if within is None else
                                                   ". A larger --within adds bonds"))
    notes += ["exchange constants from an experiment, anisotropy, Dzyaloshinskii-Moriya vectors: `magcalc "
              "symmetry` lists what each bond allows"]
    if any(a.g != 2 for a in atoms):
        notes.append("the g of the refinement, which weighs the form factor: spin waves use g = 2")
    return said, notes
