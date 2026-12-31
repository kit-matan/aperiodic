"""A structure in a supercell written as a modulated one.

The atoms of the supercell that a translation of the basic cell brings near each other are one
atom of the modulated structure, seen at the phases t = q.n of its cells n. With q of order N
these are N equal steps, and the waves up to order N/2 through them are the positions exactly, not
a fit. Where an atom is missing from some cells, those that it is in make a crenel. The operations
of the supercell become superspace operations: R turns q into e q + H, and the translation w
moves x4 by q.w, so that the section t0 = 0 has the symmetry that was there before. This is the
way back of `commensurate.superstructure`.
"""
from __future__ import annotations

import copy
import fnmatch
import re
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from math import gcd

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse.csgraph import connected_components

from .cell import Cell
from .fourier import element
from .geometry import images
from .solve import lattice_rotations
from .structure import Atom, Structure, _Vector, _shift_harmonics, u_matrix, u_vector
from .symmetry import Operation, SuperspaceGroup

NEAR = 1.0           # A: atoms further apart than this are not one modulated atom
LACK = 0.12          # the share of the electrons that a shorter axis may miss
LIKE = 0.4           # A, rms: atoms repeat with a shorter axis if they come as near as this
MOST = 48            # basic cells in the supercell
ZERO = 1e-7


@dataclass
class Unfolded:
    structure: Structure
    axes: np.ndarray                 # basic axes in columns, by those of the supercell
    away: float                      # the largest displacement, A
    notes: list = field(default_factory=list)


class Contents:
    """Every atom of the supercell, in the axes of the basic cell."""

    def __init__(self, structure, P):
        self.structure, self.P = structure, np.asarray(P, float)
        group = structure.group
        if group.modulated:
            raise ValueError("the structure is modulated already")
        M = np.linalg.inv(self.P).T                  # rows: the supercell by the basic cell
        self.M = np.round(M).astype(int)
        if abs(M - self.M).max() > 1e-4 or np.linalg.det(M) < 0.5:
            raise ValueError("--axes: the basic cell must be a part of the present one, right-handed, "
                             "such as a,b/3,c")
        self.size = round(np.linalg.det(M))
        if self.size > MOST:
            raise ValueError(f"the present cell holds {self.size} such basic cells; at most {MOST} "
                             "are possible")
        for atom in structure.atoms:
            if atom.multipole or atom.shell or len(atom.anharmonic) or atom.part:
                raise ValueError(f"{atom.label}: multipoles, shells, anharmonic tensors and parts of "
                                 "a disorder cannot be written as a modulation")
        self.cell = Cell.from_reciprocal(np.linalg.inv(self.P.T @ structure.cell.direct).T)
        self.images = images(structure)
        self.y = np.array([im.x for im in self.images])          # in the supercell
        self.x = self.y @ self.M                                 # in the basic cell
        kinds = [(a.element, a.ion, a.magnetic, a.nuclear, a.g, a.dispersion)
                 for a in structure.atoms]
        self.kind = np.array([kinds.index(kinds[im.atom]) for im in self.images])
        self.power = np.array([element(structure.atoms[im.atom]).atomic_number
                               for im in self.images])
        away = self.x[:, None] - self.x
        self.steps = np.round(away).astype(int)                  # basic cells between two atoms
        self.apart = np.linalg.norm((away - self.steps) @ self.cell.direct, axis=2)
        self.apart[self.kind[:, None] != self.kind] = np.inf
        inverse = np.linalg.inv(self.M)
        part = np.round(self.steps @ inverse * self.size).astype(int) % self.size
        self.coset = part @ self.size**np.arange(3)              # the same for the same cell

    def sites(self, near=NEAR):
        """Lists of atoms, each of which is one atom of the basic cell and in every cell at most
        once."""
        out, todo = [], [(np.arange(len(self.x)), near)]
        while todo:
            members, limit = todo.pop()
            _, part = connected_components(self.apart[np.ix_(members, members)] < limit)
            for k in range(part.max() + 1):
                own = members[part == k]
                if len(set(self.coset[own, own[0]])) == len(own):
                    out.append(own)
                elif limit < 1e-3:
                    raise ValueError("two atoms of the same element lie on one place")
                else:
                    todo.append((own, limit * 0.9))
        return sorted(out, key=lambda own: own[0])

    def repeats(self):
        """How far, rms in A, the atoms are from repeating with the basic cell; infinite if they do
        not. Atoms with few electrons may be missing in some of the cells, for a crenel."""
        sites = self.sites(2 * NEAR)
        power = np.array([self.power[s[0]] for s in sites])
        full = np.array([len(s) for s in sites]) / self.size
        trust = 1 - (1 - power @ full / power.sum()) / LACK
        if full.min() < 0.5 or trust <= 0:
            return np.inf
        away = np.mean([(self.apart[np.ix_(s, s)]**2).mean() / 2 for s in sites])
        return float(np.sqrt(away) / trust)          # the more is missing, the nearer the rest


def basic_axes(structure):
    """The shortest axes along those of the cell with which all atoms nearly repeat."""
    P = np.eye(3)
    for j in range(3):
        for n in range(min(24, MOST), 1, -1):
            trial = P.copy()
            trial[j, j] = 1 / n
            if round(1 / np.linalg.det(trial)) <= MOST and Contents(structure, trial).repeats() < LIKE:
                P = trial
                break
    if np.allclose(P, np.eye(3)):
        raise ValueError("no axis of this cell is nearly a multiple of a shorter one: say with --axes "
                         "which basic cell is meant, such as a,b/3,c or a/2+b/2,b,c")
    return P


def vectors(contents):
    """Each q, up to its sign, that takes a different phase in every basic cell of the supercell."""
    N, inverse, out = contents.size, np.linalg.inv(contents.M), {}
    same = [op.v[:3] @ contents.M for op in contents.structure.group.operations
            if op.time > 0 and np.array_equal(op.R3, np.eye(3))]
    same = [np.round(t) for t in same if np.allclose(t, np.round(t), atol=1e-4)]
    cosets = {tuple(np.round(t @ inverse * N).astype(int) % N) for t in same}
    order = N // len(cosets)
    for k in product(range(N), repeat=3):
        q = inverse @ k
        w = np.round(q * N).astype(int) % N
        if N // gcd(N, *w.tolist()) != order or any(abs(q @ t - round(q @ t)) > 1e-6 for t in same):
            continue
        q = w / N - (w > N / 2)
        first = q[np.flatnonzero(q)[0]] if q.any() else 0
        if first < 0:
            q = np.where(q == -0.5, 0.5, -q)
        q = np.where(q == -0.5, 0.5, q)
        out.setdefault(tuple(np.round(q, 9)), q)
    return order, sorted(out.values(), key=lambda q: (np.count_nonzero(q), abs(q).sum(), tuple(-q)))


def through(t, values, most=None):
    """The mean and the waves (n, sin/cos, width) of lowest order through the values at the phases
    t; of all such, the one with the smallest waves. With `most` no higher orders than this."""
    values = np.asarray(values, float).reshape(len(t), -1)
    orders = np.arange(1, len(t) // 2 + 1)
    if most is not None:
        orders = orders[:most]
    A = [np.full(len(t), 1e4)]                       # the mean costs nothing
    for n in orders:
        A += [np.sin(2 * np.pi * n * t) / n, np.cos(2 * np.pi * n * t) / n]
    c = np.linalg.lstsq(np.array(A).T, values, rcond=1e-10)[0]
    waves = c[1:].reshape(len(orders), 2, -1) / orders[:, None, None]
    waves[abs(waves) < ZERO] = 0
    while len(waves) and not waves[-1].any():
        waves = waves[:-1]
    return c[0] * 1e4, waves


def runs(present, N):
    """The parts of a circle of N places without a gap: lists of places in their order."""
    present = sorted(present)
    if len(present) == N:
        return [present]
    out = []
    for k in present:
        if (k - 1) % N not in present:
            out.append([k])
            while (out[-1][-1] + 1) % N in present:
                out[-1].append((out[-1][-1] + 1) % N)
    return out


def lifted(structure, contents, q, start=0.0):
    """The superspace operations of those of the supercell for the section t0 = start, and how many
    have none."""
    out, lost = [], 0
    turn, back = contents.M.T, np.linalg.inv(contents.M.T)       # x = turn y
    for op in structure.group.operations:
        R, w = turn @ op.R3 @ back, turn @ op.v[:3]
        rows = [(e, q @ R - e * q) for e in (1, -1)]
        rows = [(abs(H).sum(), -e, np.round(H)) for e, H in rows if abs(H - np.round(H)).max() < 1e-4]
        if abs(R - np.round(R)).max() > 1e-4 or not rows:
            lost += 1
            continue
        _, e, H = min(rows, key=lambda row: row[:2])
        R4 = np.eye(4, dtype=int)
        R4[:3, :3], R4[3, :3], R4[3, 3] = np.round(R), H, -e
        out.append(Operation(R4, _simple(np.append(w, q @ w + start * (1 + e))), op.time))
    return out, lost


def _simple(v):
    v = np.asarray(v, float) % 1.0
    near = np.round(v * 720) / 720
    return np.where(abs(v - near) < 1e-6, near, v) % 1.0


def _whole(v):
    return tuple((np.round(np.asarray(v) * 720).astype(int) % 720).tolist())


class Flat:
    """The modulated atoms of one basic cell, without any symmetry: what operations are tried on.
    Atoms of one kind have the same parameters."""

    def __init__(self, contents, sites, q, N, start, harmonics, tolerance):
        self.contents, self.q, self.N, self.start = contents, q, N, start
        atoms, self.notes, self.away = contents.structure.atoms, [], 0.0
        source = [im.atom for im in contents.images]
        old, new = contents.structure.cell, contents.cell
        turn = np.diag(new.lengths) @ contents.M.T @ np.diag(1 / old.lengths)
        values = [_values(contents, k) for k in range(len(source))]
        pieces, self.kind = [], []
        for own in sites:
            step = np.round(contents.steps[own, own[0]] @ q * N).astype(int) % N
            by_step = dict(zip(step.tolist(), own))
            for run in runs(by_step, N):
                members, t = [by_step[s] for s in run], np.array(run) / N
                place = contents.x[members] - contents.steps[members, own[0]]
                x, disp = through(t, place, harmonics)
                self.away = max(self.away, np.linalg.norm((place - x) @ new.direct, axis=1).max())
                v = [values[k] for k in members]
                U = np.array([a["U"] for a in v])
                plain = np.array([atoms[source[k]].U[0] if atoms[source[k]].isotropic else np.nan
                                  for k in members])
                middle = (run[0] + (len(run) - 1) / 2) / N
                pieces.append({"source": source[members[0]], "x": x, "disp": disp,
                               "occ": through(t, [a["occ"] for a in v], harmonics),
                               "U": through(t, U, harmonics),
                               "mean U": (U.mean(0), np.zeros((0, 2, 6))),
                               "off": abs(U - U.mean(0)).max(),
                               "m": through(t, np.array([a["moment"] for a in v]) @ turn.T, harmonics),
                               "plain": plain,
                               "strip": None if len(run) == N else (middle, len(run) / N)})
                self.kind.append(int(contents.kind[own[0]]))
        self.kind = np.array(self.kind)
        self.group = SuperspaceGroup([Operation(np.eye(4, dtype=int), np.zeros(4))], q, t0=start)
        self.atoms = [None] * len(pieces)
        for kind in sorted(set(self.kind.tolist())):
            rows = np.flatnonzero(self.kind == kind)
            off = max(pieces[i]["off"] for i in rows)
            if ZERO < off < tolerance / 5:
                self.notes.append(f"{atoms[kind].label}: its U, which differ by up to {off:.2g} A^2 "
                                  "from cell to cell, are averaged")
                for i in rows:
                    pieces[i]["U"] = pieces[i]["mean U"]
                    pieces[i]["plain"] = np.full(1, pieces[i]["plain"].mean())
            iso = all(np.ptp(pieces[i]["plain"]) < ZERO for i in rows)       # nan is no
            if not iso and any(np.isfinite(pieces[i]["plain"]).any() for i in rows):
                self.notes.append(f"{atoms[kind].label}: U differs from cell to cell, so it became "
                                  "anisotropic with waves")
            size = {"disp": max(len(pieces[i]["disp"]) for i in rows),
                    **{k: max(len(pieces[i][k][1]) for i in rows) for k in ("occ", "U", "m")}}
            for i in rows:
                self.atoms[i] = self._atom(atoms[kind], pieces[i], size, iso)
                self.atoms[i].label = str(i)
        self.labels = [atoms[piece["source"]].label for piece in pieces]
        self.structure = Structure(contents.cell, self.group, self.atoms, contents.structure.radiation,
                                   contents.structure.wavelength)
        self.p = [a.get() for a in self.atoms]
        self.weights = [self._weights(a) for a in self.atoms]

    def _atom(self, a, piece, size, iso):
        shift = np.array([self.q @ piece["x"] + self.start])

        def moved(waves, n):
            """filled up to n orders, and from the phases t to x4 = q.x + t + t0"""
            waves = np.concatenate([waves, np.zeros((n - len(waves), *waves.shape[1:]))])
            same = Operation(np.eye(4, dtype=int), np.zeros(4))
            return _shift_harmonics(waves, self.group, same, shift) if n else None
        more = {}
        if a.magnetic:
            more = {"moment": piece["m"][0], "moment_mod": moved(piece["m"][1], size["m"])}
        if piece["strip"]:
            more["crenel"] = (float((piece["strip"][0] + shift[0]) % 1.0), piece["strip"][1])
        return Atom(a.label, a.element, piece["x"], float(piece["plain"][0]) if iso else piece["U"][0],
                    float(piece["occ"][0][0]), a.ion, a.g, a.dispersion, moved(piece["disp"], size["disp"]),
                    None if iso else moved(piece["U"][1], size["U"]),
                    moved(piece["occ"][1], size["occ"]), nuclear=a.nuclear, **more)

    def _weights(self, atom):
        """What makes A of each parameter, for one tolerance: 0.01 A stands for 0.05 in an
        occupancy, 0.005 A^2 in a U and 0.05 Bohr magnetons."""
        a, b, c = self.contents.cell.lengths
        per = {"x": a, "y": b, "z": c, "o": 0.2, "U": 2.0, "m": 0.2}
        return np.array([0.5 if n in ("x40", "delta") else per[n[0]] for n in atom.names])

    def misfit(self, i, j, p):
        """How far atom j is from p, an image of atom i, in A. The edges of a crenel are only known
        to lie between two cells, so it may be off by half a step at nearly no cost."""
        away = abs(self.near(j, p) - self.p[j]) * self.weights[j]
        cost = 0.0
        if self.atoms[j].crenel is not None:
            k = self.atoms[j].names.index("x40")
            cost = away[k] * self.N * 1e-3 if away[k] < 0.25 / self.N + 1e-6 else away[k]
            away[k] = 0
        return away.max() + cost

    def near(self, i, p):
        """p for atom i with its place and its crenel moved by whole numbers to those of the atom."""
        p, own = p.copy(), self.p[i]
        names = self.atoms[i].names
        k = [1, 2, 3] + ([names.index("x40")] if "x40" in names else [])
        p[k] -= np.round(p[k] - own[k])
        return p

    def image(self, i, op, close):
        """How far off, and which, the atom is that `op` makes of atom i; or None."""
        p = self.structure.transform(self.atoms[i], self.p[i], op)
        best = None
        for j in np.flatnonzero(self.kind == self.kind[i]):
            if self.atoms[j].names != self.atoms[i].names:
                continue
            away = self.misfit(i, j, p)
            if away < close and (best is None or away < best[0]):
                best = away, j
        if best is None:
            return None
        j = best[1]
        gap = self.p[j][1:4] - self.p[i][1:4]
        if j != i and np.linalg.norm((gap - np.round(gap)) @ self.contents.cell.direct) \
                < Structure.SITE_TOLERANCE:
            return None                              # two parts of an atom that share a place
        return best

    def images(self, op, close):
        """How far off the atoms are, all together, and which `op` makes of each; None if the
        structure does not have the operation."""
        total, out = 0.0, {}
        for i in self.order:
            found = self.image(i, op, close)
            if found is None:
                return None
            total, out[i] = total + found[0], found[1]
        return total, out

    @property
    def order(self):
        """The atoms, those first that tell the most."""
        if not hasattr(self, "_order"):
            said = [sum(abs(v * u) for v, u, n in zip(p, w, a.names) if n[-2:-1] in "sc")
                    for a, p, w in zip(self.atoms, self.p, self.weights)]
            self._order = np.argsort(np.negative(said), kind="stable").tolist()
        return self._order

    def higher(self, close, known=(), reverse=False):
        """Superspace operations that the supercell does not show, because they take its section to
        another one. With `reverse` only one that reverses x4 is looked for, whatever its shift."""
        cell, x = self.contents.cell, np.array([p[1:4] for p in self.p])
        counts = {k: int((self.kind == k).sum()) for k in set(self.kind.tolist())}
        first = min(self.order, key=lambda i: counts[self.kind[i]])
        times = (1, -1) if any(a.magnetic for a in self.atoms) else (1,)
        steps = sorted({Fraction(k, n) for n in (24, 2 * self.N) for k in range(n)})
        out, have = [], {(op.R3.tobytes(), op.time, *_whole(op.v[:3])) for op in known}
        turns = lattice_rotations(cell, self.q)
        for R in sorted(turns, key=lambda R: (np.trace(R) != -4, )):         # the inversion first
            if reverse and R[3, 3] > 0:
                continue
            for j in np.flatnonzero(self.kind == self.kind[first]):
                w = x[j] - R[:3, :3] @ x[first]
                near = np.round(w * 24) / 24
                if abs((w - near) * cell.lengths).max() > 2 * close:
                    continue
                w = near % 1.0
                if not self._average(R[:3, :3], w, x, close):
                    continue
                for time in times:
                    if reverse:
                        v4 = self._shift(R, w, time, close)
                        if v4 is not None:
                            return v4
                        continue
                    if (R[:3, :3].tobytes(), time, *_whole(w)) in have:
                        continue
                    best = None
                    for v4 in steps:
                        op = Operation(R, np.append(w, float(v4)), time)
                        found = self.images(op, close)
                        if found and (best is None or found[0] < best[0] - 1e-9):
                            best = found[0], op
                    if best:
                        out.append(best[1])
        return None if reverse else out

    def _average(self, R, w, x, close):
        for kind in set(self.kind.tolist()):
            own = x[self.kind == kind]
            away = (own @ R.T + w)[:, None] - own
            away = np.linalg.norm((away - np.round(away)) @ self.contents.cell.direct, axis=2)
            if (away.min(axis=1) > 2 * close).any():
                return False
        return True

    def _shift(self, R, w, time, close):
        """The v4 with which an operation holds, if there is one."""
        def misfit(v4, i):
            p = self.structure.transform(self.atoms[i], self.p[i], Operation(R, np.append(w, v4), time))
            return min(self.misfit(i, j, p) for j in np.flatnonzero(self.kind == self.kind[i])
                       if self.atoms[j].names == self.atoms[i].names)
        i, step = self.order[0], 1 / 24 / self.N
        grid = np.arange(0, 1, step)
        value = [misfit(v, i) for v in grid]
        for k in np.argsort(value)[:4]:
            best = minimize_scalar(misfit, bounds=(grid[k] - step, grid[k] + step), args=(i,),
                                   method="bounded", options={"xatol": 1e-9})
            if best.fun < close and self.images(Operation(R, np.append(w, best.x), time), close):
                return float(best.x)
        return None

    def atoms_of(self, group, close):
        """The independent atoms, each the mean of what its equivalents say of it, or None if an
        operation does not hold."""
        maps = []
        for op in group.operations:
            found = self.images(op, close)
            if found is None:
                return None
            back = np.round(np.linalg.inv(op.R)).astype(int)
            maps.append((Operation(back, -back @ op.v, op.time), found[1]))
        out, taken, used = [], set(), {}
        for i, atom in enumerate(self.atoms):
            if i in taken:
                continue
            p = [self.near(i, self.structure.transform(self.atoms[to[i]], self.p[to[i]], op))
                 for op, to in maps]
            taken |= {to[i] for _, to in maps}
            atom = copy.deepcopy(atom)
            p = np.mean(p, axis=0)
            p[abs(p) < ZERO] = 0
            p[1:4] -= np.floor(p[1:4] + 1e-6)
            atom.set(p)
            label = self.labels[i]
            used[label] = used.get(label, 0) + 1
            others = {a.label for a in out} | (set(self.labels) if used[label] > 1 else set())
            tail = "" if used[label] == 1 else f"_{used[label]}"
            while label + tail in others:
                tail += "'"
            atom.label = label + tail
            for name in ("disp", "U_mod", "occ_mod", "moment_mod"):
                waves = getattr(atom, name)
                while len(waves) and abs(waves[-1]).max() < 1e-6:
                    waves = waves[:-1]
                setattr(atom, name, waves)
            atom.names = atom._names()
            out.append(atom)
        return out


def modulated(structure, P=None, q=None, harmonics=None, tolerance=0.01):
    """The structure as an `Unfolded`: modulated with q (of the basic cell; the strongest if not
    given) in the basic cell whose axes, by those of the present cell, are the columns of P.
    Operations of superspace that hold within `tolerance`, in A, are symmetry of the result."""
    contents = Contents(structure, basic_axes(structure) if P is None else P)
    if contents.size == 1:
        raise ValueError("--axes: the basic cell must be smaller than the present one, such as a,b/3,c")
    N, possible = vectors(contents)
    if N == 1:
        raise ValueError("the structure repeats exactly with this basic cell: it is not modulated")
    if not possible:
        raise ValueError(f"no single q tells the {N} basic cells of the present cell apart; choose a "
                         "larger basic cell with --axes, so that one is enough")
    sites = contents.sites()
    q = _strongest(contents, sites, possible) if q is None else _asked(contents, q, N, possible)
    start, flat = 0.0, Flat(contents, sites, q, N, 0.0, harmonics, tolerance)
    known, lost = lifted(structure, contents, q)
    if all(op.eps > 0 for op in known):              # the origin of x4 is still free
        v4 = flat.higher(tolerance, reverse=True)
        if v4 is not None:
            start = -v4 / 2 % 0.5
            flat = Flat(contents, sites, q, N, start, harmonics, tolerance)
            known, lost = lifted(structure, contents, q, start)
    notes = list(flat.notes)
    if lost:
        notes.append(f"{lost} of the {len(structure.group)} operations do not suit the basic cell "
                     "and q, and are no longer symmetry")
    loose = max(tolerance, 0.01)
    sure = [op for op in known if flat.images(op, loose) is not None]
    for operations in (sure + flat.higher(tolerance, sure), sure, []):
        group = _group(operations, q, start)
        atoms = flat.atoms_of(group, 3 * loose) if group else None
        if atoms:
            break
    if len(group.section) < len(known):
        notes.append("part of the symmetry is left out: it exchanges parts of an atom that share a "
                     "place in the basic cell")
    cell = Cell(*[round(v, 7) for v in contents.cell.parameters])
    out = Structure(cell, group, atoms, structure.radiation, structure.wavelength)
    return Unfolded(out, contents.P, float(flat.away), notes)


def _strongest(contents, sites, possible):
    """The q whose first satellites are strongest: of displacements, moments and missing atoms."""
    values = [_values(contents, k) for k in range(len(contents.x))]
    total = []
    for q in possible:
        total.append(0.0)
        for own in sites:
            f = np.exp(2j * np.pi * contents.steps[own, own[0]] @ q)
            u = (contents.x[own] - contents.steps[own, own[0]]) @ contents.cell.direct
            total[-1] += (abs(f @ (u - u.mean(0)))**2).sum() + abs(f.sum())**2 \
                + abs(f @ [values[k]["occ"] for k in own])**2 \
                + (abs(f @ [values[k]["moment"] for k in own])**2).sum()
    return possible[int(np.argmax(np.round(total, 6)))]


def _asked(contents, q, N, possible):
    given = np.asarray(q, float).ravel()
    if len(given) != 3:
        raise ValueError("--modulated: q has three numbers, such as 0,1/3,0")
    q = np.round(given * N) / N
    away = [min(abs((s * q - k) - np.round(s * q - k)).max() for s in (1, -1)) for k in possible]
    if abs(given - q).max() > 5e-3 or min(away) > 1e-6:
        raise ValueError("--modulated: this q does not repeat after exactly the present cell; "
                         "possible are " + "; ".join(",".join(f"{v:.5g}" for v in k)
                                                     for k in possible[:8]))
    return q


def _values(contents, k):
    """occ, the tensor U and the moment of an atom of the supercell; U in the basic axes."""
    im = contents.images[k]
    atom, old, new = contents.structure.atoms[im.atom], contents.structure.cell, contents.cell
    p = _Vector(atom, im.p)
    turn = contents.M.T
    U = p.U
    if atom.isotropic:                               # U_ij of a sphere, by the reciprocal metric
        G = np.linalg.inv(old.direct @ old.direct.T)
        U = u_vector(p.U[0] * G / np.outer(old.reciprocal_lengths, old.reciprocal_lengths))
    T = u_matrix(U) * np.outer(old.reciprocal_lengths, old.reciprocal_lengths)
    return {"occ": float(p.occ), "moment": p.moment if atom.magnetic else np.zeros(3),
            "U": u_vector(turn @ T @ turn.T / np.outer(new.reciprocal_lengths,
                                                       new.reciprocal_lengths))}


def _group(operations, q, start):
    """The group with its section, or None if the operations are not closed."""
    for one_way in (False, True):                    # q = 1/2: x4 can always be kept as it is
        ops = operations or [Operation(np.eye(4, dtype=int), np.zeros(4))]
        if one_way:
            if abs(2 * q - np.round(2 * q)).max() > 1e-6 or start:
                return None
            ops = []
            for op in operations:
                R = op.R.copy()
                R[3, :3], R[3, 3] = np.round(q @ op.R3 - q), 1
                ops.append(Operation(R, op.v, op.time))
        group = SuperspaceGroup(ops, q, t0=start)
        if len({(op.R3.tobytes(), op.time, *_whole(op.v[:3]))
                for op in group.operations}) == len(group):
            return group                             # no translation along x4 alone
    return None


def index_matrix(axes, group):
    """The matrix T with which rows h k l of the supercell become h k l m, by K T."""
    M = np.linalg.inv(axes).T
    q, N = group.q, group.period
    found = []
    for K in sorted(product(range(-N, N + 1), repeat=3), key=lambda k: (np.square(k).sum(), k)):
        s = np.linalg.solve(M, np.array(K, float))
        for m in sorted(range(-(N // 2), N // 2 + 1), key=abs):
            h = s - m * q
            if abs(h - np.round(h)).max() < 1e-4:
                trial = [*found, (K, (*np.round(h), m))]
                if np.linalg.matrix_rank([k for k, _ in trial]) == len(trial):
                    found = trial
                break
        if len(found) == 3:
            break
    first, second = (np.array([row[i] for row in found], float) for i in (0, 1))
    return np.linalg.solve(first, second)


def file_matrix(T, axes, group):
    """The 4x4 matrix for the rows of a file that T turned into h k l of the supercell. Indices that
    differ by `none`, h + m q = 0, are the same reflection: of these the matrix has the smallest,
    and it can be inverted, as `transform` of the data wants it."""
    none = np.append(-group.period * group.q, group.period)
    out = T @ index_matrix(axes, group)
    out -= np.round(out @ none / (none @ none))[:, None] * none
    if len(out) == 3:                                # the list has no fourth index
        spare = np.linalg.svd(out)[2][-1]
        return np.vstack([out, np.eye(4)[np.argmax(abs(spare))]])
    if abs(np.linalg.det(out)) < 1e-6:
        out[3] += none
    return out


def difference(before, after, axes, count=400, seed=0):
    """The largest difference of |F| between a supercell and its modulated description, by the
    strongest: random reflections of the supercell."""
    K = np.random.default_rng(seed).integers(-7, 8, (count, 3))
    H = K @ index_matrix(axes, after.group)
    there = abs(H - np.round(H)).max(axis=1) < 1e-4  # the others are extinct
    K, H = K[there], after.group.canonical(np.round(H[there]).astype(int))
    I = before.intensity(np.column_stack([K, np.zeros(len(K), int)]))[0]
    J = after.intensity(H)[0] / np.linalg.det(axes)**2
    return float(abs(np.sqrt(I) - np.sqrt(J)).max() / max(np.sqrt(I).max(), 1e-9))


def document(doc, before, found, phase=None):
    """The project with the modulated structure, and what was left out of it."""
    from .project import subgroup_document
    after = found.structure
    new, notes = subgroup_document(doc, before, after, found.axes.T, phase,
                                   indices=lambda T: file_matrix(T, found.axes, after.group))
    return _refined(new, before, after, phase, notes), notes


def folded(doc, structure, phase=None):
    """The other way: the project of a commensurate structure as an ordinary one in its supercell,
    that structure, and what was left out."""
    from .commensurate import superstructure
    from .project import subgroup_document
    if not structure.group.commensurate:
        raise ValueError("--supercell: only a structure with 'commensurate' in its project has a "
                         "supercell; write q as simple fractions and add commensurate: {t0: 0}")
    after = superstructure(structure)
    new, notes = subgroup_document(doc, structure, after, structure.group.supercell, phase,
                                   structure.group.vectors)
    return _refined(new, structure, after, phase, notes), after, notes


def _refined(new, before, after, phase, notes):
    """Without what the powder project refines of atoms that are no more, and with the waves where it
    refines the places."""
    settings = new.get("refine") or {}
    if phase is None or not settings:
        return new
    were, are = ([f"{phase}:{a.label}.{name}" for a in st.atoms for name in a.names]
                 for st in (before, after))

    def stays(row):
        words = [w.strip(":") for w in re.findall(r"[^\s'\"{},]+", str(row))
                 if "." in w and re.search(r"[A-Za-z*]", w)]
        if all(fnmatch.filter(are, w) or not fnmatch.filter(were, w) for w in words):
            return True
        notes.append(f"of 'refine' {row}: the independent atoms are others now")
        return False
    settings = dict(settings)
    if settings.get("free"):
        settings["free"] = [names for names in (
            [n for n in ([s] if isinstance(s, str) else s) if stays(n)] for s in settings["free"])
            if names]
    free = [str(n) for row in settings.get("free") or [] for n in row]
    waves = f"{phase}:*.[xyz][sc]*"
    if after.group.modulated and fnmatch.filter(are, waves) and any(
            fnmatch.filter(are, n) and fnmatch.filter([n], "*.*x*") for n in free) and not any(
            fnmatch.filter(fnmatch.filter(are, waves), n) for n in free):
        settings["free"].append([waves])
    for key in ("links", "equations", "bounds", "fix"):
        if settings.get(key):
            rows = settings[key]
            settings[key] = {k: v for k, v in rows.items() if stays(f"{k}: {v}")} if isinstance(rows, dict) \
                else [row for row in rows if stays(row)]
    return {**new, "refine": settings}
