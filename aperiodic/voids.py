"""The empty space of a crystal: where a ball of a given radius finds room between the atoms.

An atom is a sphere of its van der Waals radius. The centre of the ball can be wherever the
distance to every atom is at least the two radii together; the ball then sweeps the points
within its radius of such places. This is what PLATON calls the solvent-accessible volume.
A cavity is a connected set of places of the centre. It is a channel, a layer or a net if one
gets from it to its own image in another cell.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .geometry import element, images, translations

LARGEST = 20_000_000                     # points of a grid
SMALL = 1e-9


@dataclass
class Cavity:
    accessible: float                    # A^3, for the centre of the ball
    volume: float                        # A^3, that the ball sweeps
    centre: np.ndarray                   # of the largest sphere in it
    radius: float                        # of that sphere
    ways: np.ndarray                     # lattice vectors that lead from it into itself, (n, 3)
    alike: int = 1                       # how many the symmetry makes of it in the cell

    @property
    def kind(self):
        n = len(self.ways)
        if n == 0:
            return "closed"
        if n == 1:
            return f"channel along [{' '.join(map(str, self.ways[0]))}]"
        if n == 3:
            return "open in all directions"
        normal = np.cross(*self.ways)
        normal = normal // np.gcd.reduce(normal)
        return f"layer parallel to ({' '.join(map(str, normal * _sign(normal)))})"


def _sign(v):
    return 1 if v[np.flatnonzero(v)[0]] > 0 else -1


def _independent(vectors):
    """A few of the whole-number vectors that span all of them, the shortest first."""
    out = []
    for v in sorted(vectors, key=lambda v: (np.abs(v).sum(), tuple(-np.abs(v)))):
        if np.linalg.matrix_rank(np.array([*out, v])) > len(out):
            v = np.array(v) // np.gcd.reduce(v)
            out.append(v * _sign(v))
    return np.array(out, int).reshape(-1, 3)


def connected(mask):
    """(label of every point, ways): the connected parts of a set of points of the cell, with
    the lattice vectors that lead from each part into itself."""
    label, n = ndimage.label(mask, np.ones((3, 3, 3)))
    # pairs of parts that touch through the faces, edges and corners of the cell
    links = set()
    for shift in np.ndindex(3, 3, 3):
        if shift <= (1, 1, 1):
            continue                     # the opposite ones say the same
        s = np.array(shift) - 1
        here = label[tuple(slice(-1, None) if k > 0 else slice(1) if k < 0 else slice(None)
                           for k in s)]
        there = label[tuple(slice(1) if k > 0 else slice(-1, None) if k < 0 else slice(None)
                            for k in s)]
        free = [k for k in range(3) if s[k] == 0]
        for move in np.ndindex(*(3,) * len(free)):       # neighbours along the face too
            a, b = here, there
            for axis, m in zip(free, move):
                cut = [slice(None)] * 3
                if m != 1:
                    first, second = (slice(1, None), slice(None, -1))[::1 if m == 0 else -1]
                    cut[axis] = first
                    a = a[tuple(cut)]
                    cut[axis] = second
                    b = b[tuple(cut)]
            both = (a > 0) & (b > 0)
            for pair in np.unique(np.stack([a[both], b[both]], axis=1), axis=0):
                links.add((int(pair[0]), int(pair[1]), *s.tolist()))
    near = {k: [] for k in range(1, n + 1)}
    for a, b, *s in links:
        near[a].append((b, np.array(s)))
        near[b].append((a, -np.array(s)))
    number, place, ways = np.zeros(n + 1, int), {}, []
    for first in range(1, n + 1):
        if first in place:
            continue
        place[first], todo, loops = np.zeros(3, int), [first], set()
        number[first] = len(ways) + 1
        while todo:
            a = todo.pop()
            for b, s in near[a]:
                if b not in place:
                    place[b], number[b] = place[a] + s, len(ways) + 1
                    todo.append(b)
                elif (place[a] + s != place[b]).any():
                    loops.add(tuple((place[a] + s - place[b]).tolist()))
        ways.append(_independent(loops))
    return number[label], ways


class Space:
    """How far every point of a grid through the cell is from the surface of the nearest atom."""

    def __init__(self, structure, step=0.2, radii=None, without=()):
        if structure.subsystems:
            raise ValueError("the cavities of a composite crystal change from cell to cell")
        if structure.group.commensurate:
            from .commensurate import superstructure
            structure = superstructure(structure)
        self.structure, cell = structure, structure.cell
        if not step > 0:
            raise ValueError("the step of the grid is a length in A")
        self.shape = tuple(np.maximum(np.ceil(cell.lengths / step - 1e-6).astype(int), 4).tolist())
        if np.prod(self.shape, dtype=float) > LARGEST:
            raise ValueError(f"a grid of {' x '.join(map(str, self.shape))} points is too large; "
                             "take a wider --step")
        radii = dict(radii or {})
        labels = {a.label for a in structure.atoms}
        kinds = {element(a).name for a in structure.atoms}
        for name in [*radii, *without]:
            if name not in labels | kinds:
                raise ValueError(f"there is no atom or element {name}")
        self.radii, x, r = {}, [], []
        for m in images(structure):
            a = structure.atoms[m.atom]
            kind = element(a).name
            if a.label in without or kind in without or a.occ <= 0:
                continue
            size = float(radii.get(a.label, radii.get(kind, element(a).vdw_r)))
            self.radii[a.label if a.label in radii else kind] = size
            x.append(m.x - np.floor(m.x))
            r.append(size + (a.shell.radius if a.shell else 0.0))
        if not x:
            raise ValueError("no atoms are left")
        x, r = np.array(x), np.array(r)
        # no point is further from an atom of each kind than half the way across the cell
        reach = 0.5 * np.linalg.norm(cell.direct, axis=1).sum()
        everywhere = (x[:, None] + translations(cell, reach)[None]).reshape(-1, 3)
        away = np.maximum(-everywhere, everywhere - 1).max(axis=1)
        kept = away <= reach * cell.reciprocal_lengths.max()
        of = np.repeat(r, len(everywhere) // len(r))[kept]
        places = everywhere[kept] @ cell.direct
        self.trees = [(size, cKDTree(places[of == size])) for size in np.unique(of)]
        grid = np.stack(np.meshgrid(*(np.arange(n) / n for n in self.shape), indexing="ij"), -1)
        self.points = grid.reshape(-1, 3) @ cell.direct
        self.room = self.to_surface(self.points).reshape(self.shape)
        self.unit = cell.volume / self.room.size

    def to_surface(self, points):
        out = np.full(len(points), np.inf)
        for size, tree in self.trees:
            out = np.minimum(out, tree.query(points, workers=-1)[0] - size)
        return out

    def largest(self, among=None):
        """(radius, place) of the largest sphere between the atoms, near points of the grid."""
        room = self.room if among is None else np.where(among, self.room, -np.inf)
        start = self.points[room.argmax()]
        step = max(self.structure.cell.lengths / self.shape)
        corners = start + step * np.vstack([np.zeros(3), np.eye(3)])
        found = minimize(lambda p: -self.to_surface(p[None])[0], start, method="Nelder-Mead",
                         options={"initial_simplex": corners, "xatol": 1e-5, "fatol": 1e-7})
        x = found.x @ np.linalg.inv(self.structure.cell.direct)
        x = np.round(x, 5) + 0.0
        return max(-float(found.fun), float(room.max())), np.round(x - np.floor(x), 5)

    def widest_way(self):
        """(radius, ways) of the largest ball that gets from one cell to the next, or None."""
        low, high, ways = 0.0, float(self.room.max()), None
        if not high > 0:
            return None
        while True:
            middle = low if ways is None else (low + high) / 2
            through = [w for w in connected(self.room >= middle)[1] if len(w)]
            if through:
                low, ways = middle, max(through, key=len)
            elif ways is None:
                return None
            else:
                high = middle
            if high - low < 0.002:
                return low, ways

    def cavities(self, probe=1.2):
        """(cavities, one of each kind that the symmetry makes; which of all of them every point
        of the grid is in, 0 outside)."""
        if probe < 0:
            raise ValueError("the radius of the ball cannot be negative")
        label, ways = connected(self.room >= probe)
        swept = label.ravel().copy()
        inside = np.flatnonzero(swept)
        if not len(inside):
            return [], label
        cell = self.structure.cell
        if probe > 0:
            # only points at the surface of a cavity are the nearest to one outside
            deep = label > 0
            for axis in range(3):
                for way in (1, -1):
                    deep = deep & (np.roll(label, way, axis) > 0)
            rim = np.flatnonzero((label > 0) & ~deep)
            x = self.points[rim] @ np.linalg.inv(cell.direct)
            shift = translations(cell, probe)
            margin = probe * cell.reciprocal_lengths + SMALL
            near = x[:, None] + shift[None]
            row, col = np.nonzero(((near >= -margin) & (near <= 1 + margin)).all(axis=2))
            tree = cKDTree(near[row, col] @ cell.direct)
            open_ = np.flatnonzero((swept == 0) & (self.room.ravel() > 0))
            # a place with more room than the ball needs lets its centre move by the rest, so what
            # is swept from there reaches as far as the room: this makes good for the grid
            room = np.append(self.room.ravel()[rim[row]], -np.inf)
            d, k = tree.query(self.points[open_], 16, distance_upper_bound=probe + max(
                cell.lengths / self.shape), workers=-1)
            spare = np.where(np.isfinite(d), room[k] - d, -np.inf)
            best = spare.argmax(axis=1)
            hit = spare[np.arange(len(k)), best] >= -SMALL
            swept[open_[hit]] = label.ravel()[rim[row[k[hit, best[hit]]]]]
        accessible = np.bincount(label.ravel(), minlength=len(ways) + 1) * self.unit
        volume = np.bincount(swept, minlength=len(ways) + 1) * self.unit
        out, seen = [], np.zeros(len(ways) + 1, bool)
        for k in np.argsort(-accessible[1:], kind="stable") + 1:
            if seen[k]:
                continue
            radius, centre = self.largest(label == k)
            same = {int(k)}
            for op in self.structure.group.operations:
                at = np.round((op.R3 @ centre + op.v[:3]) * self.shape).astype(int) % self.shape
                other = int(label[tuple(at)])
                if other and abs(accessible[other] / accessible[k] - 1) < 0.2:
                    same.add(other)
            same = [s for s in same if not seen[s]]
            seen[same] = True
            out.append(Cavity(float(accessible[same].mean()), float(volume[same].mean()), centre,
                              radius, ways[k - 1], len(same)))
        return out, swept.reshape(self.shape)


class RoomMap:
    """The distance to the nearest surface, as `write_map` takes a density."""
    kind, unit, superspace = "room", "A from the nearest surface", False

    def __init__(self, space):
        self.structure, self.room = space.structure, space.room

    def physical(self, shape=None, t=0.0):
        return np.pad(self.room, (0, 1), mode="wrap")


def radii_given(items):
    """{name: A} of --radii."""
    radii = {}
    for item in items or ():
        name, _, value = item.partition("=")
        try:
            radii[name] = float(value)
        except ValueError:
            raise ValueError(f"--radii {item}: write it O=1.35") from None
    return radii


def voids(args):
    from pathlib import Path

    from .fourier import write_map
    from .__main__ import ordinary_phase
    from .project import PowderProject, Project
    p = Project.load(args.project)
    st = p.structure if not isinstance(p, PowderProject) else \
        ordinary_phase(p.refinement().phases, args.phase).structure
    if st.group.modulated and not st.group.commensurate:
        print("a modulated structure: this is the space between the atoms at their mean places")
    s = Space(st, args.step, radii_given(args.radii), args.without or ())
    V = st.cell.volume
    print("radii of the atoms: " + ", ".join(f"{k} {v:g}" for k, v in s.radii.items()) + " A")
    print(f"cell {V:.1f} A^3, grid {' x '.join(map(str, s.shape))}; between the atoms "
          f"{100 * (s.room > 0).mean():.1f} %")
    radius, x = s.largest()
    if radius <= 0:
        print("no room for a sphere")
        return 0
    print(f"largest sphere: diameter {2 * radius:.2f} A at {' '.join(f'{v:.4f}' for v in x)}")
    way = s.widest_way()
    print("largest that gets from cell to cell: " + (
        "none" if way is None else f"diameter {2 * way[0]:.1f} A, "
        + Cavity(0, 0, x, 0, way[1]).kind))
    found, swept = s.cavities(args.probe)
    print(f"room for a ball of radius {args.probe:g} A: {100 * (swept > 0).mean():.1f} % of the "
          f"cell, {(swept > 0).sum() * s.unit:.1f} A^3")
    if found:
        print(f"  {'number':>6s}{'volume':>10s}{'of centre':>11s}{'diameter':>10s}  "
              f"{'at':26s}  what it is")
    for c in found:
        print(f"  {c.alike:6d}{c.volume:10.1f}{c.accessible:11.1f}{2 * c.radius:10.2f}  "
              f"{' '.join(f'{v:8.4f}' for v in c.centre)}  {c.kind}")
    if args.map:
        write_map(args.map, RoomMap(s), s.shape)
        print(f"wrote {Path(args.map)}: how far each point is from the nearest atom's surface, in "
              f"A; its surface at {args.probe:g} bounds the cavities")
    return 0


def add(sub):
    c = sub.add_parser("voids", help="cavities and channels between the atoms: their volumes, the "
                       "largest sphere in each, the largest that gets through, and a map")
    c.add_argument("project")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("--probe", type=float, default=1.2, metavar="A", help="radius of the ball that "
                   "must find room (1.2, about that of water; nitrogen 1.8)")
    c.add_argument("--step", type=float, default=0.2, metavar="A", help="of the grid (0.2)")
    c.add_argument("--radii", nargs="+", metavar="NAME=A", help="radii of elements or atoms in "
                   "place of the van der Waals radii, such as O=1.35")
    c.add_argument("--without", nargs="+", metavar="NAME", help="leave out these atoms or "
                   "elements, such as the guests in the cavities")
    c.add_argument("--map", help="write the map of the empty space to this .xsf or .ccp4 file")
    c.set_defaults(run=voids)
