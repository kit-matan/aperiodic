"""A higher symmetry that a structure has within a tolerance.

The places of all atoms of one primitive cell are compared with their images under every rotation
that nearly keeps the lattice. An operation is then a rotation and a permutation of the atoms, and
a set of operations is a group exactly when the products of its permutations stay in it. Averaged
over such a group the structure has the symmetry exactly: about the centroid c of the atoms, an
operation R that moves atom i to the place of another plus a lattice vector n(i) becomes
x -> R(x - c) + c + <n>, and these obey the products of the group without any fitting."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from .cell import Cell
from .solve import lattice_rotations
from .structure import Atom, Structure, u_matrix, u_vector
from .symmetry import Operation, SuperspaceGroup

MOST = 192                  # operations of which every subgroup is looked at
SAME = 1e-4                 # A, relative for lengths; what differs less is the same


@dataclass
class Higher:
    """A structure averaged over a group that contains the present one."""
    structure: Structure
    number: int
    symbol: str
    rows: np.ndarray        # new axes by the old ones, as rows
    origin: np.ndarray      # new origin in the old axes
    merged: dict            # label: the labels that became this atom
    highest: bool = False
    shift: float = 0.0      # largest shift of an atom, A
    mean: float = 0.0       # root mean square shift, A
    strain: float = 0.0     # largest relative change of a length in any direction
    cells: float = 1.0      # volume of the primitive cell by the present one

    def measured(self, before):
        """With the shifts and the strain that lead from the structure `before` to this one."""
        after = self.structure
        E = np.linalg.inv(before.cell.direct) @ np.linalg.inv(self.rows) @ after.cell.direct
        self.strain = float(abs(np.linalg.svd(E, compute_uv=False) - 1).max())
        from .rmc import cell_atoms
        new = [(after.atoms[i], x) for i, _, x in cell_atoms(after)]
        places = np.array([x for _, x in new])
        found, back = [], np.linalg.inv(self.rows)
        for i, _, x in cell_atoms(before):
            a, d = before.atoms[i], (x - self.origin) @ back - places
            d = (d - np.round(d)) @ after.cell.direct
            far = [np.linalg.norm(v) if (n.element, n.ion) == (a.element, a.ion) else np.inf
                   for v, (n, _) in zip(d, new)]
            found.append(d[int(np.argmin(far))])
        found = np.array(found) - np.mean(found, axis=0)     # the origin of polar groups is free
        away = np.linalg.norm(found, axis=1)
        self.shift, self.mean = float(away.max()), float(np.sqrt(np.mean(away**2)))
        points = [sum((op.R3 == np.eye(3)).all() for op in st.group.operations)
                  for st in (before, after)]
        self.cells = float(abs(np.linalg.det(self.rows)) * points[0] / points[1])
        return self

    def turns(self):
        """The rotations, in the axes of the structure before."""
        back = np.linalg.inv(self.rows)
        return frozenset(tuple(np.round(self.rows.T @ op.R3 @ back.T, 3).ravel() + 0.0)
                         for op in self.structure.group.operations)

    @property
    def size(self):
        """Operations for each primitive cell of the structure before."""
        return len(self.turns()) / self.cells


def check(structure):
    if structure.group.modulated or structure.subsystems:
        raise ValueError("a modulated structure: try its average or a supercell of it")
    if any(a.magnetic for a in structure.atoms):
        raise ValueError("a magnetic structure: try it without its moments")
    if any(len(a.anharmonic) for a in structure.atoms):
        raise ValueError("anharmonic displacements cannot be averaged; leave them out first")
    if not structure.atoms:
        raise ValueError("the structure has no atoms")


def cartesian_u(structure, atom, op):
    """U of an atom moved by an operation, in Cartesian axes."""
    if atom.isotropic:
        return np.eye(3) * float(np.ravel(atom.U)[0])
    M = structure.cell.direct.T @ op.R3 @ np.diag(structure.cell.reciprocal_lengths)
    return M @ u_matrix(atom.U) @ M.T


def primitive(shifts, direct):
    """Axes, as rows by the old ones, of the reduced primitive cell of a lattice with these
    centring translations."""
    from .peaks import _reduced
    rows = np.array([*np.eye(3), *[v % 1.0 for v in shifts if (v % 1.0).any()]])
    size = next((n for n in range(1, 1000) if abs(rows * n - np.round(rows * n)).max() < 1e-3),
                None)
    if size is None:
        raise ValueError("a centring translation is no simple fraction of the cell")
    M, k = np.round(rows * size).astype(int), 0
    for column in range(3):                                 # to a triangle, by whole rows
        while (rest := np.nonzero(M[k:, column])[0]).size:
            i = k + rest[np.argmin(abs(M[k:, column][rest]))]
            M[[k, i]] = M[[i, k]]
            M[k + 1:] -= (M[k + 1:, column] // M[k, column])[:, None] * M[k]
            if not M[k + 1:, column].any():
                break
        k += 1
    whole = M[:3] / size
    return np.round(_reduced(whole @ direct) @ np.linalg.inv(direct) * size) / size


class Contents:
    """The atoms of one primitive cell. Their first places are those of the project."""

    def __init__(self, structure):
        from .rmc import cell_atoms
        check(structure)
        self.present = structure
        operations = structure.group.operations
        shifts = [op.v[:3] for op in operations if (op.R3 == np.eye(3)).all()]
        self.rows = primitive(shifts, structure.cell.direct)      # by the axes of the project
        self.axes = self.rows @ structure.cell.direct
        back, X, self.of, U = np.linalg.inv(self.rows), [], [], []
        for i, op, x in cell_atoms(structure):
            new = i not in self.of
            y = (structure.atoms[i].x if new else x) @ back
            if not new and any(i == j and np.linalg.norm((y - z - np.round(y - z)) @ self.axes)
                               < structure.SITE_TOLERANCE for j, z in zip(self.of, X)):
                continue
            X.append(y)
            self.of.append(i)
            U.append(cartesian_u(structure, structure.atoms[i], op))
        self.X, self.U, self.of = np.array(X), np.array(U), np.array(self.of)
        atoms, kinds = [structure.atoms[i] for i in self.of], {}
        self.kind = np.array([kinds.setdefault((a.element, a.ion), len(kinds)) for a in atoms])
        self.occ = np.array([float(np.ravel(a.occ)[0]) for a in atoms])
        self.isotropic = np.array([a.isotropic for a in atoms])


class Search:
    """The groups that the atoms have when each may shift by `tolerance` (A), and so be twice as
    far from an image of another, and the lattice by the part `lattice` of its lengths."""

    def __init__(self, contents, tolerance, lattice=0.02, occupancy=0.1):
        self.c, self.tolerance, self.occupancy = contents, 2 * tolerance, occupancy
        c = contents
        self.rotations = [R[:3, :3].astype(int) for R in lattice_rotations(
            Cell.from_reciprocal(np.linalg.inv(c.axes).T), tolerance=2 * lattice)]
        self.elements, self.where = [], {}
        rare = np.argmin([np.sum(c.kind == k) for k in range(c.kind.max() + 1)])
        some = np.nonzero(c.kind == rare)[0]
        for R in self.rotations:
            Y = c.X @ R.T
            for j in some:
                self._add(R, self._assign(Y, c.X[j] - Y[some[0]]))
        self.present = frozenset(self._present())
        n = len(self.elements)
        self.table = np.array([[self.where.get(((R @ S).tobytes(), p[q].tobytes()), -1)
                                for S, q, _ in self.elements] for R, p, _ in self.elements])
        self.translations = frozenset(k for k in range(n)
                                      if (self.elements[k][0] == np.eye(3)).all())

    def _add(self, R, found):
        if found is None:
            return None
        key = R.tobytes(), found[0].tobytes()
        if key not in self.where:
            self.where[key] = len(self.elements)
            self.elements.append((R, *found))
        return self.where[key]

    def _assign(self, Y, t):
        """(the atom whose place each image takes, the lattice vector between them), for images
        moved by about t; None if one is too far from every place."""
        c, rows = self.c, np.arange(len(Y))
        for _ in range(4):
            d = Y[:, None] + t - c.X[None]
            n = np.round(d)
            far = np.linalg.norm((d - n) @ c.axes, axis=2)
            far = np.where(c.kind[:, None] == c.kind[None], far, 1e3)
            to = np.argmin(far, axis=1)
            if len(np.unique(to)) < len(to):
                to = linear_sum_assignment(far**2)[1]
            if far[rows, to].max() > 3 * self.tolerance + SAME:
                return None
            more = (d - n)[rows, to].mean(axis=0)
            t = t - more
            if abs(more).max() < 1e-9:
                break
        d = Y + t - c.X[to]
        n = np.round(d)
        if np.linalg.norm((d - n) @ c.axes, axis=1).max() > self.tolerance + SAME or \
                abs(c.occ - c.occ[to]).max() > self.occupancy + 1e-9:
            return None
        return to, n

    def _present(self):
        c, back = self.c, np.linalg.inv(self.c.rows)
        for op in c.present.group.operations:
            R = np.round(back.T @ op.R3 @ c.rows.T).astype(int)
            yield self._add(R, self._assign(c.X @ R.T, op.v[:3] @ back))

    def closure(self, members):
        """The group that they generate, or None if one of its operations is no symmetry within
        the tolerance."""
        out = frozenset(members)
        while True:
            m = np.fromiter(out, int)
            more = np.unique(self.table[np.ix_(m, m)])
            if more[0] < 0:
                return None
            if len(more) == len(out):
                return out
            out = frozenset(more.tolist())

    def groups(self):
        """All groups above the present one, the largest first. Where there are very many
        translations, only those with all of them."""
        start = self.present
        if len(self.elements) > MOST:
            start = self.closure(start | self.translations) or start
        single = {self.closure(start | {k}) for k in range(len(self.elements))} - {None, start}
        found, frontier = set(single), set(single)
        while frontier:
            frontier = {self.closure(a | b) for a in frontier for b in single if not b <= a} \
                - found - {None}
            found |= frontier
        if start != self.present:
            found.add(start)
        return sorted(found, key=lambda g: (-len(g), sorted(g)))

    def operation(self, k):
        """(R, t) of an element, exact for every group that has it."""
        R, _, n = self.elements[k]
        middle = self.c.X.mean(axis=0)
        return R, middle - R @ middle + n.mean(axis=0)

    def average(self, group):
        """The structure averaged over a group; None if it then has more symmetry than that."""
        c, members, count = self.c, sorted(group), len(group)
        G = np.mean([R.T @ c.axes @ c.axes.T @ R for R, *_ in map(self.elements.__getitem__,
                                                                 members)], axis=0)
        axes = np.linalg.cholesky(G)
        u, _, vt = np.linalg.svd(axes.T @ c.axes)
        axes = axes @ u @ vt                                # lying as the present ones
        X, U, occ = np.zeros_like(c.X), np.zeros_like(c.U), np.zeros(len(c.X))
        for k in members:
            (R, t), (_, to, n) = self.operation(k), self.elements[k]
            X[to] += (c.X @ R.T + t - n) / count
            turn = axes.T @ R @ np.linalg.inv(axes.T)
            U[to] += turn @ c.U @ turn.T / count
            occ[to] += c.occ / count
        for k in set(range(len(self.elements))) - group:
            (R, t), (_, to, n) = self.operation(k), self.elements[k]
            if abs(R.T @ G @ R - G).max() < SAME * abs(G).max():
                d = X @ R.T - n - X[to]
                if np.linalg.norm((d - d.mean(axis=0)) @ axes, axis=1).max() < SAME:
                    return None
        images = np.array([self.elements[k][1] for k in members])
        first = [i for i in range(len(X)) if images[:, i].min() == i]
        orbits = {i: set(images[:, i].tolist()) for i in first}
        return axes, X, U, occ, orbits, [self.operation(k) for k in members]

    def higher(self, group):
        """The averaged structure in the setting of the International Tables."""
        found = self.average(group)
        if found is None:
            return None
        c = self.c
        axes, X, U, occ, orbits, operations = found
        number, symbol, rows, origin = standard(axes, operations)
        cell = Cell.from_reciprocal(np.linalg.inv(rows @ axes).T)
        cell = Cell(*[round(v, 7) for v in cell.parameters])
        turned, inverse, old, atoms, merged = \
            rows @ axes, np.linalg.inv(rows), c.present.atoms, [], {}
        places = np.array([(X[i] - origin) @ inverse for i in orbits])
        move = np.floor(places.mean(axis=0) + 1e-6)
        for (i, orbit), x in zip(orbits.items(), places):
            a = old[c.of[i]]
            xs = x - move
            near = np.round(xs * 24) / 24
            xs = np.where(abs(xs - near) < 1e-6, near, xs)
            if c.isotropic[sorted(orbit)].all():
                u = float(np.trace(U[i]) / 3)
            else:
                back = np.linalg.inv(turned.T) / cell.reciprocal_lengths[:, None]
                u = u_vector(back @ U[i] @ back.T)
            atoms.append(Atom(a.label, a.element, xs, u, float(occ[i]), a.ion, a.g, a.dispersion))
            merged[a.label] = list(dict.fromkeys(old[c.of[j]].label for j in sorted(orbit)))
        structure = Structure(cell, SuperspaceGroup.from_symbol(symbol), atoms,
                              radiation=c.present.radiation)
        return Higher(structure, number, symbol, rows @ c.rows, (origin + move @ rows) @ c.rows,
                      merged).measured(c.present)


@lru_cache
def _settings():
    """{number of a space group: its setting to write}, by the numbers of S. R. Hall: the second
    origin and hexagonal axes where there is a choice, otherwise the first of the tables."""
    import spglib
    out = {}
    for k in range(1, 531):
        kind = spglib.get_spacegroup_type(k)
        if kind.number not in out or kind.choice in ("2", "H"):
            out[kind.number] = k, kind.hall_symbol
    return out


def standard(axes, operations):
    """The setting of the International Tables: (number, symbol, axes as rows by the present ones,
    origin in the present axes). It is found from points in general places, which have the
    symmetry of the group and no more."""
    import gemmi
    import spglib
    rng = np.random.default_rng(1)
    points = rng.uniform(size=(4, 3))
    places = np.array([(R @ x + t) % 1.0 for x in points for R, t in operations])
    cell = axes, places, np.repeat(np.arange(1, 5), len(operations))
    data = spglib.get_symmetry_dataset(cell, symprec=1e-4)
    if data is None:
        raise ValueError("a space group could not be named; please report this")
    hall, name = _settings()[data.number]
    data = spglib.get_symmetry_dataset(cell, symprec=1e-4, hall_number=hall)
    M = np.array(data.transformation_matrix)                 # x(standard) = M x + shift
    rows = np.linalg.inv(M).T
    rows = np.round(rows * 24) / 24
    group = gemmi.find_spacegroup_by_ops(gemmi.symops_from_hall(name))
    return data.number, group.xhm(), rows, -np.linalg.inv(M) @ np.array(data.origin_shift)


def supergroups(structure, tolerance=0.3, lattice=0.02, occupancy=0.1):
    """All structures of higher symmetry within the tolerances, the highest first."""
    check(structure)
    search = Search(Contents(structure), tolerance, lattice, occupancy)
    groups, out = search.groups(), []
    for g in groups:
        new = search.higher(g)
        if new is not None:
            new.highest = not any(g < other for other in groups)
            out.append((search.translations <= g, new))
    # a smaller cell may have rotations that the lattice of the present one has not
    whole = [new for all_of_them, new in out if all_of_them]
    if len(search.translations) > 1 and whole:
        middle = min(whole, key=lambda n: n.size)
        have = {(n.number, n.turns()) for n in whole}
        for more in supergroups(middle.structure, tolerance, lattice, occupancy):
            more.origin = middle.origin + more.origin @ middle.rows
            more.rows = more.rows @ middle.rows
            more.merged = {k: list(dict.fromkeys(o for m in v for o in middle.merged[m]))
                           for k, v in more.merged.items()}
            if (more.number, more.turns()) in have:
                continue
            more.measured(structure)
            for n in whole:
                n.highest &= not n.turns() < more.turns()
            out.append((True, more))
    return sorted((n for _, n in out), key=lambda n: (-round(n.size, 6), n.shift))
