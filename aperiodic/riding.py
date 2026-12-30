"""Hydrogen atoms that ride: their positions are computed from the atoms they hang on.

A ridden atom has no coordinates of its own to refine. After every shift it is put where the
geometry wants it, and the derivatives of that construction by the positions of its parents, the
cell and q join the linear relations of the refinement, so that its scattering counts for the
parents and its uncertainty follows from theirs.

In a modulated structure the geometry holds at every t. The hydrogen gets as many displacement
waves as its parents, with coefficients fitted to its ideal position over t. In a composite crystal
all this is in the cell and q of the subsystem that the atoms belong to.
"""
from __future__ import annotations

import numpy as np

from .cell import Cell

TETRAHEDRAL = np.degrees(np.arccos(-1 / 3))
SHAPES = {"tetrahedral": {(3, 1), (2, 1), (2, 2), (1, 1), (1, 2), (1, 3), (1, 6)},
          "planar": {(2, 1), (1, 1), (1, 2)}}         # (neighbours, hydrogens); apical: any, 1.
#                      With six, a methyl group in two orientations, the second turned by 60 degrees
STEPS = 32                                            # points along t, and with several modulation
SEVERAL = {2: 12, 3: 8}                               # vectors along each


def parse_atom(structure, text):
    """'C9' or 'C9 3_655' -> (atom index, operation index, lattice translation). The code is the
    CIF's: number of the operation, and 5 plus the translation along each axis."""
    label, *code = str(text).split()
    labels = [a.label for a in structure.atoms]
    if label not in labels:
        raise ValueError(f"no atom '{label}'")
    op, n = 0, np.zeros(3, int)
    if code:
        number, _, digits = code[0].partition("_")
        if len(code) > 1 or not (number + digits).isdigit() or len(digits) not in (0, 3, 4) \
                or not 1 <= int(number) <= len(structure.group):
            raise ValueError(f"'{text}': expected a symmetry code such as 3_655")
        op = int(number) - 1
        if digits:
            n = np.array([int(c) - 5 for c in digits[:3]])
    return labels.index(label), op, n


def atom_name(structure, i, op=0, n=(0, 0, 0)):
    """The text that `parse_atom` reads."""
    if op == 0 and not np.any(n):
        return structure.atoms[i].label
    digits = np.asarray(n) + 5
    if digits.min() < 0 or digits.max() > 9:
        raise ValueError(f"{structure.atoms[i].label}: too many cells away for a symmetry code")
    return f"{structure.atoms[i].label} {op + 1}_{''.join(str(int(d)) for d in digits)}"


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _across(v, axis):
    """The part of v perpendicular to the unit vectors `axis`."""
    return v - (v * axis).sum(-1, keepdims=True) * axis


def _turn(v, axis, angle):
    """v, perpendicular to `axis`, turned about it."""
    return np.cos(angle) * v + np.sin(angle) * np.cross(axis, v)


def _along(q, x):
    """q . x for each variant, or q x where q is a matrix."""
    return np.einsum("v...i,vi->v...", q, x)


class Riding:
    """`atoms` ride on the atom `on`, whose other `neighbours` give the direction. Without
    neighbours only U rides.

    shape       tetrahedral, planar, or apical: opposite the sum of the unit vectors to the
                neighbours; or given: in the direction it now has, with one neighbour or none
    distance    from `on`, in Angstrom; the present one if left out
    angle       hydrogen - `on` - neighbour with one neighbour, hydrogen - `on` - hydrogen with
                two; tetrahedral or 120 degrees if left out. 'shelx' for a CH2 opens it a little
                when the neighbours close up, as SHELXL does
    U           Uiso of the hydrogens over the equivalent U of `on`
    torsion     with one neighbour: 'held', or 'free' to refine the turn about the bond
    length      'held', or 'free' to refine the distance, one for all atoms of the group
    """

    def __init__(self, structure, atoms, on, neighbours=(), shape=None, distance=None,
                 angle=None, U=None, torsion="held", length="held"):
        self.structure = st = structure
        atoms = [atoms] if isinstance(atoms, str) else list(atoms)
        neighbours = [neighbours] if isinstance(neighbours, str) else list(neighbours)
        self.where = f"riding {', '.join(map(str, atoms))}"
        images = [parse_atom(st, a) for a in (on, *atoms, *neighbours)]
        if any(op or n.any() for _, op, n in images[:1 + len(atoms)]):
            raise ValueError(f"{self.where}: only the neighbours may be symmetry-equivalent")
        self.pivot, self.neighbours = images[0][0], images[1 + len(atoms):]
        self.hydrogens = [i for i, _, _ in images[1:1 + len(atoms)]]
        self.parents = list(dict.fromkeys([self.pivot, *(i for i, _, _ in self.neighbours)]))
        if set(self.parents) & set(self.hydrogens) or len(set(self.hydrogens)) < len(atoms):
            raise ValueError(f"{self.where}: an atom is named twice")
        st.alone([*self.hydrogens, *self.parents], self.where)
        if not neighbours and shape != "given":
            if U is None or any(v is not None for v in (shape, distance, angle)) \
                    or length != "held":
                raise ValueError(f"{self.where}: the geometry needs 'neighbours'")
            self.shape, self.factor, self.turns = None, U, False
            self.free = self.stretches = False
            for i in self.hydrogens:
                self._isotropic(st.atoms[i])
            return
        shape = shape or "tetrahedral"
        kind = len(neighbours), len(atoms)
        if shape not in ("apical", "given") and shape not in SHAPES:
            raise ValueError(f"{self.where}: shape is tetrahedral, planar, apical or given")
        if not (kind[0] and kind[1] == 1 if shape == "apical" else kind[0] < 2 if shape == "given"
                else kind in SHAPES[shape]):
            raise ValueError(f"{self.where}: {shape} with {kind[0]} neighbours and {kind[1]} "
                             "riding atoms is not possible")
        if torsion not in ("held", "free"):
            raise ValueError(f"{self.where}: torsion is held or free")
        if length not in ("held", "free"):
            raise ValueError(f"{self.where}: length is held or free")
        self.stretches = length == "free"
        self.turns = kind[0] == 1 and shape != "apical"
        if torsion == "free" and not self.turns:
            raise ValueError(f"{self.where}: only a group with one neighbour has a torsion")
        if angle is not None and shape == "given":
            raise ValueError(f"{self.where}: the present positions fix the angles")
        if angle is not None and (kind[0] != 2 or kind[1] != 2) and not self.turns:
            raise ValueError(f"{self.where}: the neighbours fix the angles")
        if isinstance(angle, str) and (angle != "shelx" or kind != (2, 2)):
            raise ValueError(f"{self.where}: angle is a number, or shelx for a CH2")
        self.shape, self.angle, self.factor = shape, angle, U
        self.free = torsion == "free"
        pivot = st.atoms[self.pivot]
        for i in self.hydrogens:
            self._prepare(st.atoms[i], pivot)
        r = [self._cartesian(st.atoms[i].x - pivot.x) for i in self.hydrogens]
        self.away = [np.linalg.norm(v) for v in r]
        if max(self.away) > 2.5:
            raise ValueError(f"{self.where}: not next to {pivot.label}")
        self.distance = float(np.mean(self.away) if distance is None else distance)
        if not self.distance > 0.3:
            raise ValueError(f"{self.where}: a distance of {self.distance:g}")

    def basis(self, *given):
        """The cell and q of the subsystem that the atoms belong to."""
        return self.structure.basis(self.structure.atoms[self.pivot], *given)

    def _cartesian(self, v):
        return v @ self.basis()[0].direct

    def _isotropic(self, h):
        if self.factor is not None and not h.isotropic:
            raise ValueError(f"{self.where}: a riding U is isotropic")

    def _prepare(self, h, pivot):
        """Give a hydrogen the waves and the crenel its parents have."""
        st = self.structure
        self._isotropic(h)
        if h.crenel is not None and pivot.crenel is None:
            raise ValueError(f"{h.label} has a crenel but {pivot.label} has none")
        if h.disp.any() and h.legendre != pivot.legendre:
            raise ValueError(f"{h.label} and {pivot.label} need the same kind of modulation")
        if pivot.crenel is not None:
            if h.crenel is None:
                h.strips = pivot.strips.copy()
                h.crenel = self._crenel(pivot.edges, pivot, h.x - pivot.x, self.basis()[1])
                h.crenel = h.crenel if st.group.d > 1 else tuple(h.crenel[0])
            elif not np.array_equal(h.strips, pivot.strips):
                raise ValueError(f"{h.label} and {pivot.label} need the same strips")
        h.legendre = pivot.legendre
        n = max(len(st.atoms[i].disp) for i in self.parents)
        if len(h.disp) < n:
            h.disp = np.concatenate([h.disp, np.zeros((n - len(h.disp), 2, 3))])
        h.names = h._names()

    @staticmethod
    def _crenel(edges, pivot, step, q):
        """The crenel, in rows, of an atom that exists together with the pivot, `step` from it."""
        return edges + np.column_stack([pivot.strips @ np.atleast_2d(q) @ step,
                                        np.zeros(len(edges))])

    # Parameters -----------------------------------------------------------------------
    def own(self, i):
        """Which parameters of hydrogen i are computed."""
        names = self.structure.atoms[i].names
        return [k for k, n in enumerate(names)
                if self.shape and (n[0] in "xyz" or n.startswith("delta"))
                or (n == "Uiso" and self.factor is not None)]

    def _t(self, p, q):
        """Points along t where the pivot exists, for each of the variants."""
        st, d = self.structure, self.structure.group.d
        involved, x = self.parents + self.hydrogens, p[self.pivot][:, 1:4]
        if not (st.group.modulated and any(st.atoms[i].modulated for i in involved)):
            return np.zeros((len(x), 1) if d == 1 else (len(x), 1, d))
        pivot = st.atoms[self.pivot]
        strips = st.limits(pivot)
        if d > 1:
            highest = abs(st.group.waves).max(initial=1)
            n = max(SEVERAL[d], 2 * highest + 2)
            t = (np.indices((n,) * d).reshape(d, -1).T + 0.5) / n + np.zeros((len(x), 1, 1))
            if not len(strips):
                return t
            back, images = st.strip_axes(pivot, strips)
            x40, width = np.moveaxis(self._edges(p)[:, None, strips], -1, 0)
            t[..., :len(strips)] = x40 + width * (t[..., :len(strips)] - 0.5)
            return np.concatenate([t @ back.T + z for z in images], axis=1) - _along(q, x)[:, None]
        k = (np.arange(STEPS) + 0.5) / STEPS + np.zeros((len(x), 1))
        if not len(strips):
            return k
        x40, width = self._edges(p)[:, 0].T[..., None]
        return x40 + width * (k - 0.5) - _along(q, x)[:, None]

    def _edges(self, p):
        """The crenel of the pivot in rows, for each of the variants."""
        pivot = self.structure.atoms[self.pivot]
        first = pivot.names.index("x40")
        return p[self.pivot][:, first:first + pivot.edges.size].reshape(len(p[self.pivot]), -1, 2)

    def _position(self, p, i, op, n, t, direct, q):
        """Cartesian positions of atom i, moved by an operation, and where along t it exists."""
        from .geometry import polynomials
        from .structure import _shift_harmonics, _turned_strips
        st = self.structure
        atom, group = st.atoms[i], st.frame(st.atoms[i]).group
        v, x, op = len(p[i]), p[i][:, 1:4], group.operations[op]
        delta = x @ op.R[3:, :3].T + op.v[3:]
        first = 4 + len(atom.U) + len(atom.anharmonic)
        disp = p[i][:, first:first + atom.disp.size].reshape(v, *atom.disp.shape)
        present = np.ones(t.shape[:2], bool)
        if atom.crenel is not None:
            first = atom.names.index("x40")
            strips, signs = _turned_strips(atom.strips, op)
            old = p[i][:, first:first + atom.edges.size].reshape(v, -1, 2)
            edges = np.empty_like(old)
            edges[:, strips, 0] = signs * old[..., 0] + delta @ atom.strips[strips].T
            edges[:, strips, 1] = old[..., 1]
        if not atom.legendre:
            disp = _shift_harmonics(disp, group, op, delta)
        elif len(disp[0]):
            m, was = len(strips), disp
            disp = np.empty_like(was)
            for k in range(was.shape[1]):
                disp[:, strips[k % m] + k // m * m] = was[:, k] * np.array([[signs[k % m]], [1]])
        R = op.R3.astype(float)
        x = x @ R.T + op.v[:3] + n
        u = np.zeros((*t.shape[:2], 3))
        x4 = (_along(q, x)[:, None] + t).reshape(*t.shape[:2], -1)
        if atom.crenel is not None:
            away = x4 @ atom.strips.T.astype(float) - edges[:, None, :, 0]
            away = away - np.round(away)
            width = edges[:, None, :, 1]
            inside = abs(away) <= width / 2 + 1e-9
            if group.d > 1:
                inside |= width >= 1 - 1e-9
            present, away = inside.all(axis=-1), 2 * away / np.maximum(width, 1e-9)
        if atom.legendre:
            u = np.array([polynomials(a, b) for a, b in zip(disp @ R.T, away)])
        elif disp.shape[1]:
            phase = 2 * np.pi * x4 @ group.harmonics(disp.shape[1]).T
            u = (np.sin(phase) @ disp[:, :, 0] + np.cos(phase) @ disp[:, :, 1]) @ R.T
        return (x[:, None] + u) @ direct, present

    def references(self, p, direct):
        """Present directions to the hydrogens; they tell the torsion and which is which."""
        return np.array([_along(np.swapaxes(direct, 1, 2), p[i][:, 1:4] - p[self.pivot][:, 1:4])
                         for i in self.hydrogens])

    def ideal(self, p, refs, cells, q, turn=0.0, distance=None):
        """The computed parameters of every hydrogen, one after another, in one row for each of
        several variants: of the parameter vectors p[i], the present directions, the cells, q,
        the turn and the distance."""
        if not self.shape:
            return np.repeat(self._U(p, cells), len(self.hydrogens), axis=1)
        direct = np.array([c.direct for c in cells])
        t = self._t(p, q)
        centre, here = self._position(p, self.pivot, 0, 0, t, direct, q)
        rays = []
        for i, op, n in self.neighbours:
            x, there = self._position(p, i, op, n, t, direct, q)
            rays.append(_unit(x - centre))
            here = here & there
        here = here.all(axis=0)                  # the same points for all of them
        rays = np.array(rays).reshape(-1, *centre.shape)
        turn = np.zeros((len(t), 1, 1)) + np.reshape(turn, (-1, 1, 1))
        distance = np.reshape(self.distance if distance is None else distance, (-1, 1, 1))
        r = centre + distance * self._directions(rays, refs[:, :, None], turn)  # (H, variant, t, 3)
        r = r @ np.linalg.inv(direct)
        return np.concatenate([self._parameters(i, p, target[:, here], t[:, here], cells, q)
                               for i, target in zip(self.hydrogens, r)], axis=1)

    def _U(self, p, cells):
        n = len(self.structure.atoms[self.pivot].U)
        return np.array([[self.factor * equivalent_u(U, c)]
                         for U, c in zip(p[self.pivot][:, 4:4 + n], cells)])

    def _directions(self, rays, refs, turn):
        """Unit vectors (hydrogen, variant, t, 3) from the rays (neighbour, variant, t, 3)."""
        n = len(refs)
        if self.shape == "given":
            out = _unit(refs) + np.zeros(rays.shape[1:])
            if self.turns:
                axis = _unit(rays[0].mean(-2, keepdims=True))
                out = out + _turn(_across(out, axis), axis, turn) - _across(out, axis)
            return out
        if self.shape == "apical" or (self.shape == "planar" and len(rays) == 2):
            return -_unit(rays.sum(0))[None]
        if len(rays) == 3:                                # the same angle to all three
            return _unit(np.linalg.solve(np.moveaxis(rays, 0, -2),
                                         -np.ones((*rays.shape[1:], 1)))[..., 0])[None]
        if len(rays) == 2:
            back, side = -_unit(rays.sum(0)), _unit(np.cross(rays[0], rays[1]))
            if self.angle is None:                        # tetrahedral to both neighbours
                half = np.sqrt((1 + (rays[0] * rays[1]).sum(-1, keepdims=True)) / 2)
                cos = np.clip(1 / (3 * half), 0, 1)
            elif self.angle == "shelx":
                cos = np.cos((1.9356 + 0.1396 * (rays[0] * rays[1]).sum(-1, keepdims=True)) / 2)
            else:
                cos = np.cos(np.radians(self.angle) / 2)
            up = (refs * side.mean(-2, keepdims=True)).sum(-1, keepdims=True)
            sign = np.where(up[0] >= (up[1] if n == 2 else 0), 1, -1)
            return np.array([cos * back + s * sign * np.sqrt(1 - cos**2) * side
                             for s in (1, -1)[:n]])
        axis = rays[0]
        planar = self.shape == "planar"
        opening = np.radians(self.angle or (120 if planar else TETRAHEDRAL))
        step = np.pi if planar else 2 * np.pi / 3
        mean = axis.mean(-2, keepdims=True)
        flat = [_across(v, _unit(mean)) for v in refs]
        hand = np.ones_like(turn)
        if n > 1:
            hand[(np.cross(flat[0], flat[1]) * mean).sum(-1, keepdims=True) < 0] = -1
        at = [hand * k * step for k in range(n)]
        if n == 6:                                    # the second three, turned by 60, 180 or 300
            cos = (flat[3] * flat[0]).sum(-1, keepdims=True)
            sin = (np.cross(flat[0], flat[3]) * _unit(mean)).sum(-1, keepdims=True)
            third = np.round((np.arctan2(sin, cos) - np.pi / 3) / step) * step + np.pi / 3
            at[3:] = [third + a for a in at[:3]]
        first = sum(_turn(_across(v, axis), axis, -a) for a, v in zip(at, refs))
        if np.linalg.norm(first, axis=-1).min() < 0.05:
            raise ValueError(f"{self.where}: the present positions do not tell the torsion")
        first = _unit(first)
        return np.array([np.cos(opening) * axis + np.sin(opening)
                         * _turn(first, axis, turn + a) for a in at])

    def _parameters(self, i, p, target, t, cells, q):
        """Mean position and waves fitted to the position along t."""
        atom, pivot = self.structure.atoms[i], self.structure.atoms[self.pivot]
        width = 1 + 2 * len(atom.disp)
        steps, home = t.shape[1], p[self.pivot][:, 1:4]
        if steps < width:
            raise ValueError(f"{self.where}: its parents hardly exist together")
        x = target.mean(1)
        for _ in range(0 if width == 1 else 1 if atom.legendre else 4):
            if atom.legendre:
                x40, size = np.moveaxis(self._edges(p)[:, None], -1, 0)
                away = (_along(q, home)[:, None] + t).reshape(len(t), steps, -1) @ pivot.strips.T
                away = away - x40
                away = 2 * (away - np.round(away * (1 - 1e-9))) / size
                m = size.shape[-1]
                B = [np.ones(t.shape[:2])]
                for k in range(len(atom.disp)):
                    P = np.polynomial.legendre.legvander(away[..., k % m], 2 * (k // m) + 2)
                    B += [P[..., -2], P[..., -1]]
                B = np.stack(B, axis=-1)
            else:
                x4 = (_along(q, x)[:, None] + t).reshape(len(t), steps, -1)
                k = 2 * np.pi * x4 @ self.structure.group.harmonics(len(atom.disp)).T
                B = np.concatenate([np.ones((len(t), steps, 1)), np.stack(
                    [np.sin(k), np.cos(k)], axis=-1).reshape(len(t), steps, -1)], axis=-1)
            c = np.linalg.pinv(B, rcond=steps * 2.2e-16) @ target
            x = c[:, 0]
        out = [x]
        if self.factor is not None:
            out.append(self._U(p, cells))
        if width > 1:
            out.append(c[:, 1:].reshape(len(t), -1))
        if atom.crenel is not None:
            edges = self._edges(p).copy()
            edges[..., 0] += _along(q, x - home).reshape(len(t), -1) @ pivot.strips.T
            out.append(edges.reshape(len(t), -1))
        return np.concatenate(out, axis=1)

    def place(self):
        st, (cell, q) = self.structure, self.basis()
        for _ in range(3 if self.turns and st.group.modulated else 1):
            p = {i: st.atoms[i].get()[None] for i in self.parents + self.hydrogens}
            refs = self.references(p, cell.direct[None])
            if self.stretches:
                self.distance = float(np.mean(np.linalg.norm(refs, axis=-1)))
            new = self.ideal(p, refs, [cell], np.asarray(q)[None])[0]
            for i in self.hydrogens:
                own = self.own(i)
                p[i][0, own], new = new[:len(own)], new[len(own):]
                st.atoms[i].set(p[i][0])

    def relations(self, starts):
        """Rows r with r . shift = 0 over the cell, q and the parameters of the structure, atom i
        starting at column starts[i]; the columns of the ridden parameters; and which of them
        stay free with a free torsion and a free length."""
        st, (cell, q) = self.structure, self.basis()
        now = {i: st.atoms[i].get() for i in self.parents + self.hydrogens}
        columns = np.array([starts[i] + k for i in self.hydrogens for k in self.own(i)])
        J = np.zeros((len(columns), starts[-1]))
        # every step forward and back is one variant of `ideal`: (column, step), and what changes
        steps, cells, qs = [], [], []
        given, wave = np.array(st.cell.parameters), st.q
        for k in range(st.lead if st.group.modulated else 6):
            h = 1e-5 if k < 6 else 1e-6
            for e in (h, -h):
                if k < 6:
                    basis = self.basis(Cell(*(given + e * np.eye(6)[k])))
                else:
                    basis = self.basis(None, wave + e * np.eye(wave.size)[k - 6].reshape(wave.shape))
                cells.append(basis[0])
                qs.append(basis[1])
            steps.append((k, h))
        lattice, moved = len(cells), []
        for i in self.parents:
            for k, name in enumerate(st.atoms[i].names):
                if name[0] in "xyz" or name.startswith("delta") or (
                        name[0] == "U" and i == self.pivot and self.factor is not None):
                    steps.append((starts[i] + k, 1e-6))
                    moved += [(i, k, 1e-6), (i, k, -1e-6)]
        moves = [None] * (self.free + self.stretches)
        n = lattice + len(moved) + 2 * len(moves)
        p = {i: np.repeat(v[None], n, axis=0) for i, v in now.items()}
        for v, (i, k, h) in enumerate(moved, lattice):
            p[i][v, k] += h
        cells += [cell] * (n - lattice)
        q = np.array(qs + [q] * (n - lattice))
        refs = self.references({i: np.repeat(v[None], n, axis=0) for i, v in now.items()},
                               np.array([c.direct for c in cells]))
        turn, distance = np.zeros(n), np.full(n, self.distance if self.shape else 0.0)
        last = lattice + len(moved)
        if self.free:
            turn[last:last + 2] = 1e-5, -1e-5
        if self.stretches:
            distance[-2:] += (1e-5, -1e-5)
        value = self.ideal(p, refs, cells, q, turn, distance)
        value = value[::2] - value[1::2]
        for (column, h), change in zip(steps, value):
            J[:, column] = change / (2 * h)
        moves = list(value[len(steps):])
        rows = -J
        rows[np.arange(len(columns)), columns] += 1
        left = []
        for m, move in enumerate(moves):       # one column takes each move, and leaves the others
            k = int(np.argmax(abs(move)))
            left.append(k)
            rows -= np.outer(move / move[k], rows[k])
            for n in range(m + 1, len(moves)):
                moves[n] = moves[n] - move * moves[n][k] / move[k]
        return np.delete(rows, left, axis=0), columns, [columns[k] for k in left]


def equivalent_u(U, cell):
    """A third of the trace of U, in Cartesian axes."""
    if len(U) == 1:
        return U[0]
    from .structure import u_matrix
    G = cell.direct @ cell.direct.T
    rec = cell.reciprocal_lengths
    return float((u_matrix(U) * np.outer(rec, rec) * G).sum() / 3)
