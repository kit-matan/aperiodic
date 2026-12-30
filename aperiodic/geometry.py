"""Where the atoms are, and the distances and angles between them, with standard uncertainties.

In a modulated structure an atom's position depends on t, the phase of the modulation in
physical space: at x + n it is x + n + u(x4) with x4 = q.(x + n) + t. Distances and angles are
therefore functions of t, and are reported as their smallest, mean and largest value over the t
at which all the atoms concerned exist. An ordinary structure is the case of a single t.

In a composite crystal t is the phase of the subsystem of the atom from which the distances are
measured. An atom of another subsystem has no fixed place next to it; the distance is then to
the nearest of the atoms that a site makes by translation, whichever that is at each t.

Every quantity is a function of Cartesian positions, and every position carries its derivatives by
the cell, q and the parameters of its atom, so that the full covariance matrix of the refinement
goes into each uncertainty: atoms related by symmetry are correlated as they should be.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import cached_property, lru_cache
import itertools
import re

import numpy as np

from .bonding import hydrogen_loop
from .cell import Cell
from .composite import Subsystem
from .structure import _Vector
from .powder import CELL, average_cell, _projector
from .refine import null_space

STILL = ("occ", "U", "m", "C", "D", "E", "F")       # parameters that move nothing
SAME_PLACE = 0.02                    # Angstrom: images closer than this are one atom


def element(atom):
    import gemmi
    return gemmi.Element(re.match(r"[A-Za-z]{1,2}", atom.element).group(0))


def across(atom, a, x4):
    """How far x4 is from the middle of each strip of the crenel (last axis), in half widths, and
    whether the atom is there; `a` is its `_Vector`."""
    edges = np.reshape(a.crenel, (-1, 2))
    x4 = x4[..., None] if atom.strips.shape[1] == 1 else x4
    away = x4 @ atom.strips.T.astype(float) - edges[:, 0]
    away = away - np.round(away)
    inside = abs(away) <= edges[:, 1] / 2 + 1e-9
    if atom.strips.shape[1] > 1:                 # a strip of width 1 is no limit
        inside |= edges[:, 1] >= 1 - 1e-9
    return 2 * away / np.maximum(edges[:, 1], 1e-9), inside.all(axis=-1)


def polynomials(coefficients, away):
    """The sum of the Legendre polynomials of an atom at the places `away` of its strips."""
    out, m = np.zeros(away.shape[:-1] + coefficients.shape[-1:]), away.shape[-1]
    for k, pair in enumerate(coefficients):
        for j, c in enumerate(pair):
            P = np.zeros(2 * (k // m) + j + 2)
            P[-1] = 1
            out += np.polynomial.legendre.legval(away[..., k % m], P)[..., None] * c
    return out


def waves_at(coefficients, x4, waves=None):
    """The sum of the harmonic waves with these (sin, cos) coefficients; `waves` are those of the
    group if there are several modulation vectors, and x4 then has them along its last axis."""
    x4 = np.asarray(x4, float)
    out = np.zeros((x4.shape if waves is None else x4.shape[:-1]) + coefficients.shape[-1:])
    for k, (s, c) in enumerate(coefficients):
        phase = 2 * np.pi * ((k + 1) * x4 if waves is None else x4 @ waves[k])[..., None]
        out += np.sin(phase) * s + np.cos(phase) * c
    return out


def displacement(atom, p, x4, waves=None):
    """u at x4, and whether the atom exists there; `p` is laid out like its parameters. `waves`
    and x4 as in `waves_at`."""
    a = p if isinstance(p, _Vector) else _Vector(atom, p)
    x4 = np.asarray(x4, float)
    present = np.ones(x4.shape if waves is None else x4.shape[:-1], bool)
    if atom.crenel is not None:
        away, present = across(atom, a, x4)
    if atom.legendre:
        return polynomials(a.disp, away), present
    return waves_at(a.disp, x4, waves), present


@dataclass
class Image:
    """One of the symmetry-equivalent atoms in the cell."""
    atom: int
    op: int
    p: np.ndarray                    # its parameter vector
    x: np.ndarray                    # average position, in its own subsystem


def images(structure):
    """Every atom of the cell once, as the operations give them (not reduced into 0..1)."""
    out = []
    for i, atom in enumerate(structure.atoms):
        found, frame = [], structure.frame(atom)
        for k, op in enumerate(frame.group.operations):
            p = structure.transform(atom, atom.get(), op)
            x = _Vector(atom, p).x
            d = np.array(found).reshape(-1, 3) - x
            d = (d - np.round(d)) @ frame.cell.direct
            if not (np.linalg.norm(d, axis=1) < SAME_PLACE).any():
                found.append(x)
                out.append(Image(i, k, p, x))
    return out


def translations(cell, reach):
    """Lattice translations that can bring two points of neighbouring cells within `reach`."""
    return _cells(*(np.ceil(reach * cell.reciprocal_lengths).astype(int) + 1).tolist())


@lru_cache(maxsize=100)
def _cells(*n):
    out = np.array(list(itertools.product(*(range(-k, k + 1) for k in n))))
    out.flags.writeable = False
    return out


class Bonding:
    """What a project says of its bonds beside the distances: `structure.bonds`, with the keys

    join     pairs of atoms that are bonded however far apart, [[Zn1, O5], [C1, "C1 2_655"]]
    cut      pairs that are not, though near
    most     {atom: the most bonds it has}, of which the shortest count; 0 for an atom alone
    radius   {atom: its radius in A}, in place of the covalent one of its element
    """

    KEYS = {"join", "cut", "most", "radius"}

    def __init__(self, structure):
        from .riding import parse_atom
        self.structure, given = structure, dict(structure.bonds or {})
        if set(given) - self.KEYS:
            raise ValueError(f"bonds: unknown key '{sorted(set(given) - self.KEYS)[0]}'; known: "
                             f"{', '.join(sorted(self.KEYS))}")
        self.radii = np.array([element(a).covalent_r for a in structure.atoms])
        self.most, self.pairs = {}, {"join": [], "cut": []}
        for name, r in (given.get("radius") or {}).items():
            if not 0 < float(r) < 5:
                raise ValueError(f"bonds: a radius of {r} for {name}")
            self.radii[parse_atom(structure, name)[0]] = float(r)
        for name, n in (given.get("most") or {}).items():
            if int(n) != n or n < 0:
                raise ValueError(f"bonds: 'most' for {name} is a whole number")
            self.most[parse_atom(structure, name)[0]] = int(n)
        for key, pairs in self.pairs.items():
            for pair in given.get(key) or []:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"bonds: '{key}' is a list of pairs of atoms")
                (a, first, m), (b, second, n) = (parse_atom(structure, v) for v in pair)
                if first or m.any():
                    raise ValueError(f"bonds: of {pair[0]} and {pair[1]} only the second atom "
                                     "may have a symmetry code")
                structure.alone([a, b], "bonds")
                op = structure.frame(structure.atoms[b]).group.operations[second]
                back = np.linalg.inv(op.R3)
                pairs.append((a, b, op.R3, op.v[:3] + n))
                if a != b or second or n.any():
                    pairs.append((b, a, back, -back @ (op.v[:3] + n)))

    def ends(self, key, i):
        """(atom, average positions) at the other ends of the pairs of atom i, those included
        that the symmetry of its site makes."""
        st = self.structure
        x, group = st.atoms[i].x, st.frame(st.atoms[i]).group
        for a, b, R, v in self.pairs[key]:
            if a == i:
                there = R @ st.atoms[b].x + v
                yield b, np.array([op.R3 @ there + op.v[:3] + np.round(x - op.R3 @ x - op.v[:3])
                                   for op, *_ in st.stabilisers[i]])

    def named(self, key, i, j, x=None):
        """Whether atom i and the image at x of atom j, or j as listed, are such a pair."""
        x = self.structure.atoms[j].x if x is None else x
        return any(b == j and (abs(places - x) < 1e-3).all(axis=1).any()
                   for b, places in self.ends(key, i))

    def possible(self, i, image, still):
        """Whether the parts of a disorder let atom i meet this image; `still` if it is j as
        listed."""
        a, b = self.structure.atoms[i], self.structure.atoms[image.atom]
        return a.meets(b) and (still or min(a.part, b.part) >= 0)


class Geometry:
    """Neighbours, distances and angles of a structure.

    `covariance` is over `names`: the cell, q and the parameters of the atoms. Without it all
    uncertainties are zero.
    """

    def __init__(self, structure, covariance=None, steps=100):
        self.structure = structure
        self.names = [*CELL, *structure.group.q_names, *structure.names]
        n = len(self.names)
        self.covariance = np.zeros((n, n)) if covariance is None else covariance
        self.modulated = structure.group.modulated and (
            bool(structure.subsystems) or any(a.modulated for a in structure.atoms))
        self.t = np.zeros(1)
        if self.modulated:                   # a commensurate structure shows only a few t
            self.t = (structure.group.sections() if structure.group.commensurate
                      else np.arange(steps) / steps)
            d = structure.group.d
            if d > 1 and not structure.group.commensurate:       # as many steps along each phase as make 2500 points
                steps = round(2500 ** (1 / d))
                self.t = np.indices((steps,) * d).reshape(d, -1).T / steps
        starts = np.cumsum([structure.lead] + [len(a.names) for a in structure.atoms])
        self.columns = [np.r_[0:structure.lead, starts[i]:starts[i + 1]]
                        for i in range(len(structure.atoms))]
        c = np.array(structure.cell.parameters)
        self.cell_slopes = []
        for k in range(6):
            e = np.zeros(6)
            e[k] = 1e-5
            self.cell_slopes.append((Cell(*(c + e)).direct - Cell(*(c - e)).direct) / 2e-5)
        self.cache, self.moved = {}, {}

    @cached_property
    def images(self):
        return images(self.structure)

    @classmethod
    def of(cls, refinement, phase=None, cell_esd=None):
        """With the covariance of a refinement: `refinement.evaluate()` or `.refine()` first."""
        structure = phase.structure if phase else refinement.structure
        g = cls(structure)
        prefix = f"{phase.name}:" if phase else ""
        place = {name: k for k, name in enumerate(refinement.names)}
        have = [(i, place[prefix + n]) for i, n in enumerate(g.names) if prefix + n in place]
        i, k = np.array(have).T
        g.covariance[np.ix_(i, i)] = refinement.covariance[np.ix_(k, k)]
        if cell_esd is not None and not phase:
            g.covariance[:6, :6] = cell_covariance(structure, cell_esd)
        return g

    # Positions ------------------------------------------------------------------------
    def _fractional(self, i, p, op, n, q):
        atom = self.structure.atoms[i]
        a = _Vector(atom, self.structure.transform(atom, p, op))
        x = a.x + n
        u, present = displacement(atom, a, q @ x + self.t, self.structure.group.combinations)
        return x + u, present

    def _slopes(self, image, n):
        """The derivatives of the fractional position by q and the parameters, (t, .., 3), of an
        atom that moves in harmonic waves if at all."""
        st, (a, T) = self.structure, self.moved[id(image)]
        d, waves = st.group.d, st.group.harmonics(len(a.disp)) if len(a.disp) else np.zeros((0, 1))
        x, q = a.x + n, np.atleast_2d(st.q)
        first = 4 + len(a.U) + len(a.anharmonic)
        T = T[[1, 2, 3, *range(first, first + a.disp.size)]].reshape(-1, 3, len(T))
        out = np.zeros((len(self.t), 3 * d + T.shape[-1], 3))
        out[:, 3 * d:] = T[0].T
        if len(waves):
            phase = 2 * np.pi * (st.q @ x + self.t).reshape(-1, d) @ waves.T
            s, c = np.sin(phase), np.cos(phase)
            along = 2 * np.pi * np.einsum("kj,tka->tja", waves, c[..., None] * a.disp[:, 0]
                                          - s[..., None] * a.disp[:, 1])         # du/dx4, du/dx5 ..
            out[:, :3 * d] = (along[:, :, None] * x[:, None]).reshape(len(out), 3 * d, 3)
            basis = np.stack([s, c], axis=2).reshape(len(out), -1)
            out[:, 3 * d:] += np.tensordot(basis, T[1:], 1).swapaxes(1, 2)
            out[:, 3 * d:] += (q @ T[0]).T @ along
        return out

    def _phases(self, home):
        """The phases of the subsystem `home` that there are in the crystal: all of them, or in a
        commensurate composite those of its cells in the common supercell."""
        st = self.structure
        if st.group.commensurate:
            return st.frames[home - 1].group.sections()
        return self.t

    def _in_composite(self, i, p, k, n, home, cell=None, q=None):
        """Cartesian positions in a composite crystal, and presence, where the phase of the
        subsystem number `home` (None: the common q) runs over the values t; `n` may differ from one t to the next."""
        st = self.structure
        frames = st.frames
        if cell is not None:
            group = copy.copy(st.group)
            group.q = q
            frames = [Subsystem(cell, group, W) for W in st.subsystems]
        atom = st.atoms[i]
        a = _Vector(atom, st.transform(atom, p, st.frame(atom).group.operations[k]))
        frame, x = frames[atom.subsystem - 1], a.x + n
        t = frames[home - 1].common_phase(self._phases(home)) if home else self.t
        u, present = displacement(atom, a, frame.internal(x, t), st.group.combinations)
        return frame.physical(x + u, t) @ frame.cell.direct, present

    def _composite_position(self, image, n, home):
        i, st = image.atom, self.structure
        p0, c, q = st.atoms[i].get(), np.array(st.cell.parameters), st.q

        def at(p=p0, cell=None, q=None):
            return self._in_composite(i, p, image.op, n, home, cell, q)
        P, present = at()
        J = np.zeros((len(P), 3, st.lead + len(p0)))
        for k in range(6):
            e = 1e-5 * np.eye(6)[k]
            J[:, :, k] = (at(p0, Cell(*(c + e)), q)[0] - at(p0, Cell(*(c - e)), q)[0]) / 2e-5
        for k in range(q.size):
            e = 1e-6 * np.eye(q.size)[k].reshape(q.shape)
            J[:, :, 6 + k] = (at(p0, st.cell, q + e)[0] - at(p0, st.cell, q - e)[0]) / 2e-6
        for k, name in enumerate(st.atoms[i].names):
            if not name.startswith(STILL):
                e = 1e-6 * np.eye(len(p0))[k]
                J[:, :, st.lead + k] = (at(p0 + e)[0] - at(p0 - e)[0]) / 2e-6
        return P, J, present

    def position(self, image, n=(0, 0, 0), home=None):
        """Cartesian position (t, 3), its derivatives (t, 3, parameters), and presence. `home` is
        the subsystem to whose modulation t belongs, None for the common q."""
        n = np.asarray(n)
        key = (id(image), n.tobytes(), home)
        if key in self.cache:
            return self.cache[key]
        st = self.structure
        if st.subsystems:
            self.cache[key] = self._composite_position(image, n, home)
            return self.cache[key]
        i, op = image.atom, st.group.operations[image.op]
        q, p0 = st.q, st.atoms[i].get()
        if id(image) not in self.moved:
            slopes = None if st.atoms[i].legendre else st.image_slopes(i, op)
            self.moved[id(image)] = _Vector(st.atoms[i], st.transform(st.atoms[i], p0, op)), slopes
        a = self.moved[id(image)][0]
        x = a.x + n
        u, present = displacement(st.atoms[i], a, q @ x + self.t, st.group.combinations)
        x = x + u
        D = st.cell.direct
        lead = st.lead
        J = np.zeros((len(self.t), 3, lead + len(p0)))
        for k, slope in enumerate(self.cell_slopes):
            J[:, :, k] = x @ slope
        if not st.atoms[i].legendre:
            J[:, :, 6:] = np.swapaxes(self._slopes(image, n) @ D, 1, 2)
            self.cache[key] = x @ D, J, present
            return self.cache[key]
        if self.modulated:
            for k in range(q.size):
                e = np.zeros(q.size)
                e[k] = 1e-6
                e = e.reshape(q.shape)
                J[:, :, 6 + k] = (self._fractional(i, p0, op, n, q + e)[0]
                                  - self._fractional(i, p0, op, n, q - e)[0]) @ D / 2e-6
        for k, name in enumerate(st.atoms[i].names):
            if name.startswith(STILL):
                continue
            e = np.zeros(len(p0))
            e[k] = 1e-6
            J[:, :, lead + k] = (self._fractional(i, p0 + e, op, n, q)[0]
                              - self._fractional(i, p0 - e, op, n, q)[0]) @ D / 2e-6
        self.cache[key] = x @ D, J, present
        return self.cache[key]

    def _summary(self, value, present, slopes):
        """(value, esd) of the smallest, mean and largest; slopes: [(atom, d value/d its
        parameters)]."""
        t = np.flatnonzero(present)
        columns = np.concatenate([self.columns[i] for i, _ in slopes])
        J = np.concatenate([s for _, s in slopes], axis=1)[t]
        V = self.covariance[np.ix_(columns, columns)]
        v = value[t]

        def esd(g):
            s = float(np.sqrt(max(g @ V @ g, 0)))
            # fixed by symmetry, by a link or by riding: what is left is rounding
            return s if s > max(1e-9, 1e-5 * np.sqrt(g**2 @ np.diag(V))) else 0.0
        low, high = v.argmin(), v.argmax()
        return ((float(v[low]), esd(J[low])), (float(v.mean()), esd(J.mean(0))),
                (float(v[high]), esd(J[high])))

    # Neighbours -----------------------------------------------------------------------
    @cached_property
    def table(self):
        return Bonding(self.structure)

    def neighbours(self, i, reach=None, tolerance=0.4):
        """Bonds of atom i, nearest first: closer than `reach`, or, without it, than the sum of
        the covalent radii plus `tolerance`.

        In a structure with non-metals, contacts between metals count only with `reach`. Two
        sites that fill each other's gaps, by crenels or by partial occupancy, are not bonded,
        nor are different parts of a disorder. `Bonding` has what the project says beside that.
        """
        out = self._near(i, reach, tolerance)
        return out if reach is not None or not self.structure.bonds else \
            self._settled(i, out, tolerance)

    def _near(self, i, reach, tolerance):
        st = self.structure
        home = next(m for m in self.images if m.atom == i)
        metals = [element(a).is_metal for a in st.atoms]
        ionic = not all(metals)
        cell = st.frame(st.atoms[i]).cell
        swing = [np.linalg.norm(abs(a.disp).sum((0, 1)) @ abs(st.frame(a).cell.direct))
                 if len(a.disp)
                 else 0.0 for a in st.atoms]
        table, radii = self.table, self.table.radii
        atoms = np.array([m.atom for m in self.images])
        # how far every atom is in the cells around, those of other subsystems aside
        base = np.array([m.x for m in self.images]) - home.x
        whole = np.round(base)
        limits = np.full(len(atoms), reach) if reach is not None else \
            radii[i] + radii[atoms] + tolerance
        far = limits + swing[i] + np.array(swing)[atoms]
        cells = translations(cell, far.max())
        away = np.linalg.norm(((base - whole)[:, None] + cells) @ cell.direct, axis=2)
        near = away < far[:, None]
        out = []
        for k, image in enumerate(self.images):
            j, limit = image.atom, float(limits[k])
            touching = radii[i] + radii[j]
            if reach is None and ionic and metals[i] and metals[j]:
                continue
            if st.atoms[i].subsystem != st.atoms[j].subsystem:
                bond = self._bond(home, image, self._closest(home, image, limit))
                if bond is not None and bond.distance[0][0] <= limit:
                    out.append(bond)
                continue
            for n in cells[near[k]] - whole[k].astype(int):
                if image is home and not n.any():
                    continue
                if not table.possible(i, image, image.op == 0 and not n.any()):
                    continue
                bond = self._bond(home, image, n)
                if bond is None or bond.distance[0][0] > limit:
                    continue
                shared = st.atoms[i].occ + st.atoms[j].occ
                if bond.distance[1][0] < 0.6 * touching and shared < 1.001:
                    continue                          # alternatives, not neighbours
                out.append(bond)
        return sorted(out, key=lambda b: (b.distance[1][0], b.image.atom))

    def _settled(self, i, out, tolerance):
        """The bonds `out` of atom i after what the project says of them. Where an atom has too many,
        the longest are none for the atoms at their other ends either."""
        table, home = self.table, next(m for m in self.images if m.atom == i)

        def uncut(k, bonds):
            return [b for b in bonds if b.sliding
                    or not table.named("cut", k, b.image.atom, b.image.x + b.n)]
        out = uncut(i, out)[:table.most.get(i)]
        for j in {b.image.atom for b in out} & set(table.most):
            theirs = uncut(j, self._near(j, None, tolerance))[:table.most[j]]
            far = theirs[-1].distance[1][0] + 1e-6 if theirs else 0
            out = [b for b in out if b.image.atom != j or b.distance[1][0] <= far]
        for j, places in table.ends("join", i):
            for x in places:
                image = next(m for m in self.images if m.atom == j and np.allclose(
                    (m.x - x) - np.round(m.x - x), 0, atol=1e-3))
                n = np.round(x - image.x).astype(int)
                if not any(b.image is image and np.array_equal(b.n, n) for b in out):
                    bond = self._bond(home, image, n)
                    out += [bond] if bond else []
        return sorted(out, key=lambda b: (b.distance[1][0], b.image.atom))

    def occupancy(self, bond):
        """How much of the neighbour is there at each t, 1 for all of it."""
        st, j = self.structure, bond.image.atom
        atom, there = st.atoms[j], bond.present.astype(float)
        if not len(atom.occ_mod):
            return atom.occ * there
        a, x = _Vector(atom, bond.image.p), bond.image.x + bond.n
        ours = st.atoms[bond.home.atom].subsystem
        if st.subsystems:
            t = st.frames[ours - 1].common_phase(self._phases(ours))
            x4 = st.frame(atom).internal(x, t)
        else:
            x4 = st.q @ x + self.t
        return (a.occ + waves_at(a.occ_mod, x4, st.group.combinations)[..., 0]) * there

    def surroundings(self, i, reach):
        """The bonds of atom i up to `reach`; of a row that slides past it every atom."""
        out, st = [], self.structure
        for b in self.neighbours(i, reach):
            if not b.sliding:
                out.append(b)
                continue
            atom, ours = st.atoms[b.image.atom], st.atoms[i].subsystem
            here, _ = self._in_composite(i, st.atoms[i].get(), b.home.op, 0, ours)
            for n in translations(st.frame(atom).cell, reach):
                P, _ = self._in_composite(b.image.atom, atom.get(), b.image.op, b.n + n, ours)
                if np.linalg.norm(P - here, axis=1).min() <= reach:
                    other = self._bond(b.home, b.image, b.n + n)
                    if other is not None and other.distance[0][0] <= reach:
                        out.append(other)
        return out

    def _closest(self, home, image, reach):
        """The translation that brings an atom of another subsystem closest at each t: it slides
        past `home`, and one of its neighbours along the row takes over."""
        st = self.structure
        i, j = home.atom, image.atom
        ours, frame = st.atoms[i].subsystem, st.frame(st.atoms[j])
        here, _ = self._in_composite(i, st.atoms[i].get(), home.op, 0, ours)
        start, _ = self._in_composite(j, st.atoms[j].get(), image.op, 0, ours)
        base = np.round((here - start) @ frame.cell.reciprocal.T).astype(int)
        shifts, away = translations(frame.cell, reach), []
        for n in shifts:
            P, there = self._in_composite(j, st.atoms[j].get(), image.op, base + n, ours)
            away.append(np.where(there, np.linalg.norm(P - here, axis=1), np.inf))
        return base + shifts[np.argmin(away, axis=0)]

    def _bond(self, home, image, n):
        ours = self.structure.atoms[home.atom].subsystem
        P0, J0, there0 = self.position(home, home=ours)
        P1, J1, there1 = self.position(image, n, ours)
        present = there0 & there1
        if not present.any():
            return None
        r = P1 - P0
        d = np.linalg.norm(r, axis=1)
        if d[present].min() < 1e-3:
            return None
        unit = r / np.maximum(d, 1e-9)[:, None]
        slopes = [(home.atom, -np.einsum("ta,tap->tp", unit, J0)),
                  (image.atom, np.einsum("ta,tap->tp", unit, J1))]
        return Bond(home, image, np.asarray(n), self._summary(d, present, slopes), d, present,
                    slopes)

    def angle(self, first, second):
        """Smallest, mean and largest angle between two bonds of one atom; None if they never
        exist together, or if one goes to another subsystem of a composite crystal."""
        if first.sliding or second.sliding:
            return None
        ours = self.structure.atoms[first.home.atom].subsystem
        present = first.present & second.present
        if not present.any():
            return None
        P0, J0, _ = self.position(first.home, home=ours)
        ends = [self.position(b.image, b.n, ours) for b in (first, second)]
        r = [P - P0 for P, _, _ in ends]
        size = [np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None] for v in r]
        u, v = (a / s for a, s in zip(r, size))
        cos = np.clip((u * v).sum(1), -1, 1)[:, None]
        sin = np.sqrt(1 - cos**2)
        # a straight or zero angle has no first derivative
        inverse = np.divide(1, sin, out=np.zeros_like(sin), where=sin > 1e-4)
        g = [-(v - u * cos) / size[0] * inverse, -(u - v * cos) / size[1] * inverse]
        deg = 180 / np.pi
        slopes = [(b.image.atom, deg * np.einsum("ta,tap->tp", gi, J))
                  for b, gi, (_, J, _) in zip((first, second), g, ends)]
        slopes.append((first.home.atom, -deg * np.einsum("ta,tap->tp", g[0] + g[1], J0)))
        return self._summary(deg * np.arccos(cos[:, 0]), present, slopes)

    def apart(self, first, second):
        """Smallest, mean and largest distance between the far ends of two bonds of one atom;
        None as for `angle`."""
        if first.sliding or second.sliding or not (first.present & second.present).any():
            return None
        ours = self.structure.atoms[first.home.atom].subsystem
        (P0, J0, _), (P1, J1, _) = (self.position(b.image, b.n, ours) for b in (first, second))
        r = P1 - P0
        d = np.linalg.norm(r, axis=1)
        unit = r / np.maximum(d, 1e-9)[:, None]
        return self._summary(d, first.present & second.present, [
            (first.image.atom, -np.einsum("ta,tap->tp", unit, J0)),
            (second.image.atom, np.einsum("ta,tap->tp", unit, J1))])

    def cif_loops(self, tolerance=0.4, flag=None):
        """[(names, rows)] of the bonds and angles of every atom, for a CIF. `flag`, a function of
        the two or three labels, says whether they belong into a table of a publication."""
        from .project import number
        label = [a.label for a in self.structure.atoms]
        ssg = "ssg_" if self.structure.group.modulated else ""
        parts = [("_av", 1), ("_min", 0), ("_max", 2)] if self.modulated else [("", 1)]
        bonds, angles = [], []

        def last(*labels):
            return [flag(*labels)] if flag else []
        for i in range(len(label)):
            near = self.neighbours(i, tolerance=tolerance)
            for b in near:
                if b.image.atom < i and not b.sliding:
                    continue                          # listed from the other end
                bonds.append([label[i], label[b.image.atom], self.symmetry_code(b),
                              *(number(*b.distance[k]) for _, k in parts),
                              *last(label[i], label[b.image.atom])])
            for first, second in itertools.combinations(near, 2):
                a = self.angle(first, second)
                if a:
                    angles.append([label[first.image.atom], label[i], label[second.image.atom],
                                   self.symmetry_code(first), self.symmetry_code(second),
                                   *(number(*a[k]) for _, k in parts),
                                   *last(label[first.image.atom], label[i],
                                         label[second.image.atom])])
        bond, angle = "_geom_bond", "_geom_angle"
        return [([f"{bond}_atom_site_label_1", f"{bond}_atom_site_label_2",
                  f"{bond}_site_{ssg}symmetry_2", *(f"{bond}_distance{p}" for p, _ in parts),
                  *([f"{bond}_publ_flag"] if flag else [])],
                 bonds),
                ([*(f"{angle}_atom_site_label_{k}" for k in (1, 2, 3)),
                  *(f"{angle}_site_{ssg}symmetry_{k}" for k in (1, 3)),
                  *(f"{angle}{p}" for p, _ in parts),
                  *([f"{angle}_publ_flag"] if flag else [])], angles),
                *([] if self.modulated else [hydrogen_loop(self)]), *self.asked(flag)[0]]

    def asked(self, flag=None):
        """(loops, lines of text) that the block `tables` of the project adds to a CIF."""
        from .tables import cif_parts
        return cif_parts(self, self.structure.tables, flag) if self.structure.tables else ([], [])

    def cif_text(self):
        """That text as an item of a CIF."""
        text = self.asked()[1]
        return ["", "_geom_special_details", ";", *text, ";"] if text else []

    # Names ----------------------------------------------------------------------------
    def symmetry_code(self, bond):
        """n_klm of the CIF dictionaries, with a fourth 5 for x4 in superspace; '.' at home."""
        if bond.sliding:
            return "?"
        if bond.image.op == 0 and not bond.n.any():
            return "."
        digits = "".join(str(5 + k) for k in bond.n) + "5" * self.structure.group.modulated
        return f"{bond.image.op + 1}_{digits}" if abs(bond.n).max() < 5 else "?"

    def operation(self, bond):
        """The operation that gives the neighbour, as x,y,z."""
        from .symmetry import Operation
        st = self.structure
        op = st.frame(st.atoms[bond.image.atom]).group.operations[bond.image.op]
        shifted = str(Operation(op.R, op.v, op.time)).split(",")[:3]
        out = []
        for text, n in zip(shifted, [0, 0, 0] if bond.sliding else bond.n):
            out.append(text + (f"{n:+d}" if n else ""))
        s = ",".join(out)
        for old, new in (("x1", "x"), ("x2", "y"), ("x3", "z")):
            s = s.replace(old, new)
        return s


@dataclass
class Bond:
    home: Image
    image: Image
    n: np.ndarray                    # lattice translation after the operation of `image`; one
                                     # for each t if the image belongs to another subsystem
    distance: tuple                  # ((smallest, esd), (mean, esd), (largest, esd))
    along: np.ndarray                # the distance at each t
    present: np.ndarray
    slopes: list = None              # [(atom, d distance/d its parameters)], for each t

    @property
    def sliding(self):
        """To the nearest atom of a row in another subsystem, not always the same atom."""
        return self.n.ndim == 2


def cell_covariance(structure, esds):
    """Covariance of the cell from its six esds, with what the lattice symmetry makes equal
    moving together and the rest uncorrelated."""
    esds = np.asarray(esds, float)
    if esds.shape != (6,):
        raise ValueError("cell_esd needs six numbers")
    c = np.array(structure.cell.parameters)
    J = _projector(lambda p: average_cell(structure.group, p), c, 1e-4)
    C, free = null_space(np.eye(6) - J, 6)
    return C @ np.diag(esds[free] ** 2) @ C.T
