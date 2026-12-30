"""The displacements of a distorted structure as symmetry modes of its parent.

The parent has the space group G, the child a subgroup G' of it, perhaps in a larger cell, and the
place x' in the child is P x' + p in the parent. The displacements that G' allows form a space
with one dimension for each free coordinate. Written as waves, u(s + T) = sum_k S_k(s)
exp(2 pi i k.T), they fall into parts that belong to one star of k, one irreducible representation
of G and one set of equivalent atoms of the parent: the modes. There are as many modes as free
coordinates, but usually only a few of them, those of the order parameters, are large.

The amplitude of a mode is the root of the sum of the squared displacements of all atoms in the
primitive cell of the child, in Angstrom (As of ISODISTORT and AMPLIMODES).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import re

import numpy as np

from . import labels
from .equations import written
from .representation import Analysis, _echelon, turn
from .transform import axes_name

NEAR = 1.0                               # Angstrom: how far an atom may be from its first place
STRETCH, SHEAR = 0.07, 4.0               # relative length and degrees, of the axes of a child
MOST_CELLS = 64                          # times the primitive cell of the parent
SMALL = 1e-6


@dataclass
class Mode:
    irrep: str                           # its name, or its number at k if no name is known
    k: np.ndarray                        # the first arm of the star
    atom: str                            # of the parent
    number: int                          # among those of the same representation and atom, or 0
    amplitude: float                     # that the child has, in Angstrom
    shifts: np.ndarray                   # (atoms of the child, 3): of its coordinates, for 1 A

    @property
    def name(self):
        return f"{self.irrep}_{self.atom}" + (f"_{self.number}" if self.number else "")


def _element(atom):
    return re.match(r"[A-Za-z]{1,2}", atom.element).group(0).capitalize()


def _centring(group):
    one = np.eye(3, dtype=int)
    return np.unique([np.round(op.v[:3] % 1.0, 9) % 1.0 for op in group.operations
                      if (op.R3 == one).all()], axis=0)


def _away(d, lattice):
    """d less the nearest translation of a lattice given by its centring vectors."""
    d = np.asarray(d, float)[..., None, :] - lattice
    d = d - np.round(d)
    best = np.argmin((d**2).sum(-1), axis=-1)
    return np.take_along_axis(d, best[..., None, None], -2)[..., 0, :]


# How the child lies in the parent ---------------------------------------------------------------
def _axes(parent, child):
    """The cells of the parent's lattice like that of the child, one of each set that the parent's
    rotations turn into each other."""
    lengths, target = child.cell.lengths, child.cell.direct @ child.cell.direct.T
    reach = (np.ceil(1.1 * lengths.max() * np.linalg.norm(
        np.linalg.inv(parent.cell.direct), axis=0)) + 1).astype(int)
    cells = np.array(list(product(*(range(-r, r + 1) for r in reach))), float)
    lattice = (cells[:, None] + _centring(parent.group)).reshape(-1, 3)
    real = lattice @ parent.cell.direct
    size = np.linalg.norm(real, axis=1)
    pick = [np.flatnonzero(abs(size / w - 1) < STRETCH) for w in lengths]

    def fits(i, j, a, b):
        c = (real[a] * real[b]).sum(-1) / size[a] / size[b]
        wanted = target[i, j] / lengths[i] / lengths[j]
        return abs(np.arccos(np.clip(c, -1, 1)) - np.arccos(wanted)) < np.radians(SHEAR)
    out, seen = [], set()
    turns = {tuple(op.R3.ravel()): op.R3 for op in parent.group.operations}.values()
    for a in pick[0]:
        for b in pick[1][fits(0, 1, a, pick[1])]:
            for c in pick[2][fits(0, 2, a, pick[2]) & fits(1, 2, b, pick[2])]:
                P = np.array([lattice[a], lattice[b], lattice[c]]).T
                key = tuple(np.round(P, 4).ravel() + 0.0)
                if np.linalg.det(P) > SMALL and key not in seen:
                    alike = [R @ P for R in turns if np.linalg.det(R @ P) > 0]
                    seen.update(tuple(np.round(Q, 4).ravel() + 0.0) for Q in alike)
                    out.append(min(alike, key=lambda Q: (
                        (Q < -SMALL).sum(), np.round(-Q, 4).ravel().tolist())))
    return out


def _origin(parent, child, P, p):
    """The origin nearest p for which every operation of the child is one of the parent, and the
    directions along which it is free; None if there is none near."""
    back, lattice = np.linalg.inv(P), _centring(parent.group)
    first = {tuple(op.R3.ravel()): op.v[:3] for op in parent.group.operations}
    rows, right = [], []
    for op in child.group.operations:
        R = P @ op.R3 @ back
        v = first.get(tuple(np.round(R).astype(int).ravel()))
        if v is None or abs(R - np.round(R)).max() > 1e-4:
            return None
        rows.append(np.eye(3) - R)
        right.append(-_away(P @ op.v[:3] + p - R @ p - v, lattice))
    A, b = np.vstack(rows), np.concatenate(right)
    shift = np.linalg.lstsq(A, b, rcond=1e-6)[0]
    if abs(A @ shift - b).max() > 1e-3 or \
            np.linalg.norm(shift @ parent.cell.direct) > NEAR:
        return None
    _, s, V = np.linalg.svd(A)
    return p + shift, V[s < 1e-6]


def _places(parent, child, P, p):
    """For every atom of the child (the number of the parent's atom, its undistorted place in the
    child), or None if some atom has no partner."""
    back, out = np.linalg.inv(P), []
    lattice = _centring(parent.group)
    every = [(i, op.R3 @ a.x + op.v[:3]) for i, a in enumerate(parent.atoms)
             for op in parent.group.operations]
    who, where = np.array([i for i, _ in every]), np.array([x for _, x in every])
    kinds = np.array([_element(parent.atoms[i]) for i in who])
    for atom in child.atoms:
        d = _away(where - (P @ atom.x + p), lattice)
        far = np.linalg.norm(d @ parent.cell.direct, axis=1)
        far[kinds != _element(atom)] = np.inf
        best = int(np.argmin(far))
        if not far[best] < NEAR:
            return None
        out.append((int(who[best]), atom.x + back @ d[best]))
    return out


def _matched(parent, child, P, p):
    """(places, root mean square displacement) if the parent, in the child's axes, has as many
    atoms as the child."""
    places = _places(parent, child, P, p)
    if places is None:
        return None
    volume = np.linalg.det(P)
    counted = np.zeros(len(parent.atoms))
    square = total = 0.0
    for i, (atom, (j, x)) in enumerate(zip(child.atoms, places)):
        n = child.multiplicity(i)
        counted[j] += n
        square += n * ((P @ (atom.x - x) @ parent.cell.direct)**2).sum()
        total += n
    wanted = volume * np.array([parent.multiplicity(j) for j in range(len(parent.atoms))])
    if abs(counted - wanted).max() > .01:
        return None
    return places, float(np.sqrt(square / total))


def find_setting(parent, child):
    """(P, p): the axes and origin of the child in the parent for which the atoms move least."""
    best = None
    rare = min(range(len(child.atoms)), key=lambda i: (
        child.multiplicity(i), sum(_element(a) == _element(child.atoms[i])
                                   for a in parent.atoms)))
    atom, tried = child.atoms[rare], 0
    for P in _axes(parent, child):
        tried += 1
        done = []
        for a in parent.atoms:
            if _element(a) != _element(atom):
                continue
            for op in parent.group.operations:
                found = _origin(parent, child, P, op.R3 @ a.x + op.v[:3] - P @ atom.x)
                if found is None:
                    continue
                p, free = found
                if any(abs(_away(p - q, _centring(parent.group))).max() < 1e-4 for q in done):
                    continue
                done.append(p)
                for _ in range(2 if len(free) else 1):
                    match = _matched(parent, child, P, p)
                    if match is None or not len(free):
                        break
                    # where the origin is free, the atoms together stay where they are
                    moved = sum(child.multiplicity(i) * (P @ (c.x - x)) for i, (c, (_, x)) in
                                enumerate(zip(child.atoms, match[0])))
                    moved = moved / sum(map(child.multiplicity, range(len(child.atoms))))
                    p = p - np.linalg.pinv(free) @ (free @ moved)
                if match and (best is None or match[1] < best[0] - 1e-6):
                    best = match[1], P, p
    if best is None:
        raise ValueError("the distorted structure fits in no cell of the parent"
                         + (f" ({tried} tried)" if tried else ": the axes are too different")
                         + "; are they the same compound, with all atoms in both? --axes and "
                           "--origin name the cell")
    _, P, p = best
    p = np.round(p * 48) / 48 if abs(p * 48 - np.round(p * 48)).max() < 1e-3 else p
    return P, p - np.floor(p + 1e-9)


# The modes ---------------------------------------------------------------------------------------
class Modes:
    """`list` holds the modes, `places` the undistorted coordinates of the child's atoms."""

    def __init__(self, parent, child, P=None, origin=None):
        for structure, what in ((parent, "parent"), (child, "distorted structure")):
            if structure.group.modulated:
                raise ValueError(f"the {what} is modulated; modes are for ordinary structures")
        if P is None:
            P, found = find_setting(parent, child)
            origin = found if origin is None else np.asarray(origin, float)
        else:
            origin = np.zeros(3) if origin is None else np.asarray(origin, float)
        self.parent, self.child, self.P, self.origin = parent, child, np.asarray(P, float), origin
        if len(_centring(parent.group)) * np.linalg.det(self.P) > MOST_CELLS + .5:
            raise ValueError(f"the cell is more than {MOST_CELLS} times that of the parent")
        settled = _origin(parent, child, self.P, origin)
        match = _matched(parent, child, self.P, origin)
        if settled is None or abs(settled[0] - origin).max() > 1e-3 or match is None:
            raise ValueError(f"in the axes {axes_name(self.P)} from "
                             f"{np.round(origin, 5).tolist()} the "
                             + ("symmetry" if match else "atoms")
                             + " of the distorted structure cannot come from the parent")
        self.places = np.array([x for _, x in match[0]])
        self.from_ = [j for j, _ in match[0]]
        self.free = [self._free(i) for i in range(len(child.atoms))]
        self.analyses, self.unnamed = {}, None
        self.list = self._modes()

    def _free(self, i):
        """The coordinates of an atom that its site leaves free, in columns: the first of each set
        moves by one."""
        names = self.child.atoms[i].names
        own = [names.index(n) for n in "xyz"]
        S = self.child.site_projector(i)[np.ix_(own, own)]
        value, vector = np.linalg.eigh(S @ S.T)
        return _echelon(vector[:, value > 1e-6]) if (value > 1e-6).any() else np.zeros((3, 0))

    def _field(self, label):
        """For the atoms of one label of the parent: (places s, translations T, displacements along
        the parent's edges in Angstrom, for each free coordinate of the child in turn)."""
        parent, child, P = self.parent, self.child, self.P
        j = next(k for k, a in enumerate(parent.atoms) if a.label == label)
        analysis = self._analysis(np.zeros(3))
        members = [i for i, k in enumerate(self.from_) if k == j]
        width = sum(self.free[i].shape[1] for i in members)
        where, cells, moves, first = [], [], [], 0
        for i in members:
            taken = np.zeros((0, 3))
            n = self.free[i].shape[1]
            for op in child.group.operations:
                x = op.R3 @ self.places[i] + op.v[:3]
                if len(taken) and (np.linalg.norm(
                        (taken - x - np.round(taken - x)) @ child.cell.direct, axis=1) < .05).any():
                    continue
                taken = np.vstack([taken, x])
                s, T = analysis._find(analysis.sites[label], P @ x + self.origin)
                u = np.zeros((3, width))
                u[:, first:first + n] = parent.cell.lengths[:, None] * (P @ op.R3 @ self.free[i])
                where.append(s), cells.append(T), moves.append(u)
            first += n
        return members, np.array(where), np.array(cells), np.array(moves)

    def _analysis(self, k):
        key = tuple(np.round(k, 6) + 0.0)
        if key not in self.analyses:
            self.analyses[key] = Analysis(self.parent, k, [a.label for a in self.parent.atoms],
                                          moments=False)
        return self.analyses[key]

    def _vectors(self):
        """The k of the parent that the child's lattice allows, one of k and -k, by stars: the
        star's first k and for each arm (k, operation R, sign), k R^-1 = sign times the first."""
        zero = self._analysis(np.zeros(3))
        lattice = np.vstack([np.eye(3), _centring(self.child.group)]) @ self.P.T
        back = np.linalg.inv(self.P)
        size = int(np.lcm.reduce([Fraction(float(v)).limit_denominator(1000).denominator
                                  for v in back.ravel()]))
        arms = []

        def plainest(k):
            k = np.round(k, 6) + 0.0
            return round(abs(k).sum(), 5), (k < 0).sum(), (-k).tolist()
        for m in sorted(product(range(-size, size + 1), repeat=3),
                        key=lambda m: (sum(map(abs, m)), [-v for v in m])):
            k = m @ back
            if abs(lattice @ k - np.round(lattice @ k)).max() < 1e-6 and not any(
                    zero._equivalent(k - a) or zero._equivalent(k + a) for a in arms):
                arms.append(min((sign * (k + h) for sign in (1, -1) for h in
                                 product(range(-size, size + 1), repeat=3)
                                 if zero._equivalent(np.array(h, float))), key=plainest))
        arms.sort(key=plainest)
        stars = []
        for k in arms:
            for first, members in stars:
                way = next(((op, sign) for sign in (1, -1) for op in self.parent.group.operations
                            if zero._equivalent(sign * first @ op.R3 - k)), None)
                if way:
                    members.append((k, *way))
                    break
            else:
                one = next(op for op in self.parent.group.operations
                           if (op.R3 == np.eye(3)).all() and not op.v.any())
                stars.append((k, [(k, one, 1)]))
        return stars

    def _modes(self):
        stars, out = self._vectors(), []
        metric = self.parent.cell.direct / self.parent.cell.lengths[:, None]
        content = len(_centring(self.child.group))
        for a in self.parent.atoms:
            members, where, cells, u = self._field(a.label)
            if not u.shape[2]:
                continue
            flat = u.reshape(-1, u.shape[2])
            real = np.einsum("aic,ij->ajc", u, metric).reshape(-1, u.shape[2])
            norm = real.T @ real / content                      # of the primitive cell
            now = np.concatenate([np.linalg.lstsq(self.free[i], self.child.atoms[i].x
                                                  - self.places[i], rcond=None)[0]
                                  for i in members])
            back = np.linalg.pinv(flat)
            for k0, arms in stars:
                waves = [self._wave(k, where, cells, u) for k, _, _ in arms]
                if max(abs(w).max() for w in waves) < SMALL:
                    continue
                analysis = self._analysis(k0)
                names, why = labels.names(analysis)
                self.unnamed = self.unnamed or (None if names else why)
                done = set()
                for irrep in analysis.irreps:
                    if irrep.number in done or not irrep.count[a.label]:
                        continue
                    joined = analysis._physical(irrep)[1]
                    done.update(joined)
                    P = analysis.complex_projector(a.label, joined)
                    part = sum(self._part(analysis, a.label, P, S, arm, where, cells)
                               for S, arm in zip(waves, arms))
                    C = back @ part.reshape(flat.shape)         # of the free coordinates
                    value, vector, _ = np.linalg.svd(C)
                    rank = int((vector > .1).sum())
                    if not rank:
                        continue
                    basis = _echelon(value[:, :rank])
                    own = "+".join(names.get(n, str(n)) for n in joined)
                    if not names:
                        own = "k" + "_".join(str(Fraction(float(v)).limit_denominator(48))
                                             for v in k0) + "_" + own
                    chosen = np.zeros((len(basis), 0))
                    for v in basis.T:                           # orthonormal displacements
                        v = v - chosen @ (chosen.T @ norm @ v)
                        chosen = np.column_stack([chosen, v / np.sqrt(v @ norm @ v)])
                    for n, v in enumerate(chosen.T, 1):
                        shifts, first = np.zeros((len(self.child.atoms), 3)), 0
                        for i in members:
                            m = self.free[i].shape[1]
                            shifts[i] = self.free[i] @ v[first:first + m]
                            first += m
                        out.append(Mode(own, k0, a.label, n if rank > 1 else 0,
                                        float(v @ norm @ now), shifts))
        if len(out) != sum(f.shape[1] for f in self.free):
            raise RuntimeError(f"{len(out)} modes for {sum(f.shape[1] for f in self.free)} "
                               "free coordinates")
        return out

    def _wave(self, k, where, cells, u):
        S = np.zeros((where.max() + 1, *u.shape[1:]), complex)
        np.add.at(S, where, u * turn(cells @ k)[:, None, None])
        return S * len(S) / len(where)

    def _part(self, analysis, label, P, S, arm, where, cells):
        """The displacements that the projector P at the star's first k leaves of a wave at an arm,
        and at its opposite."""
        k, op, sign = arm
        S = S if sign > 0 else S.conj()
        A = analysis.action(label, op)
        flat = S.reshape(-1, S.shape[2])
        flat = np.linalg.solve(A, P @ (A @ flat))
        S = flat.reshape(S.shape)
        S = S if sign > 0 else S.conj()
        u = S[where] * turn(-(cells @ k))[:, None, None]
        return u.real * (1 if analysis.real else 2)

    # Refining them --------------------------------------------------------------------------
    def rest(self):
        """The largest shift, in Angstrom, that the modes do not give: rounding only."""
        x = self.places + sum(m.amplitude * m.shifts for m in self.list)
        return max(np.linalg.norm((a.x - y) @ self.child.cell.direct)
                   for a, y in zip(self.child.atoms, x))

    def equations(self, prefix="", chosen=None):
        """(equations of the coordinates, {name of the amplitude: value}); `chosen` are the names
        of the representations that stay, the others are zero."""
        kept = [m for m in self.list if chosen is None or m.irrep in chosen]
        out = []
        for i, atom in enumerate(self.child.atoms):
            for column in self.free[i].T:
                n = int(np.flatnonzero(abs(column) > 1e-9)[0])
                terms = [f"{float(m.shifts[i, n]):+.8f}*{written(prefix + m.name)}"
                         for m in kept if abs(m.shifts[i, n]) > 5e-9]
                text = " ".join([f"{float(self.places[i, n]):.8f}", *(
                    f"{t[0]} {t[1:]}" for t in terms)])
                name = f"{prefix}{atom.label}.{'xyz'[n]}"
                out.append(f"{written(name)} = {text}")
        used = {m.name for m in kept}
        return out, {prefix + m.name: round(m.amplitude, 6) for m in kept if m.name in used}
