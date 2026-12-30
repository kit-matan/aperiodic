"""The spin group of a magnetic structure: its symmetry while the spins do not know the directions
of the crystal, that is without spin-orbit coupling.

An operation is a pair: a symmetry of the crystal, x' = W x + t, and an orthogonal matrix S that
acts on the moments alone. S with determinant -1 contains time reversal, since that turns every
moment round. In a magnetic group S is not free: it is the rotation W itself, times its determinant
and the sense of time. The operations that leave all places alone are the spin-only group: every
turn about the common line of collinear moments and every mirror that contains it; the mirror of
the plane of coplanar ones; for others only the identity.

Everything is found from the structure itself, without a table of the groups.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, combinations_with_replacement, product

import numpy as np

from .cell import Cell
from .lookup import Lookup, echelon, fraction, inside, null
from .symmetry import Operation
from .tensors import Form, Kind

PLACES = .005                            # Angstrom
MOMENTS = .02                            # Bohr magnetons
WAVES = "spdfghijkl"
MOST_WAVE = 9                            # Elcoro et al., Acta Cryst. A83 (2027), found none higher


@dataclass(frozen=True)
class SpinOperation(Operation):
    """An operation of space with the matrix `spin` on moments along x, y and z; its determinant
    is `time`."""
    spin: np.ndarray = None

    def key(self):
        return super().key() + tuple(np.round(self.spin * 1000).astype(int).ravel() + 0)


def polar(H):
    """The orthogonal matrix nearest to H; if H has less than three dimensions, the rotation."""
    U, s, Vt = np.linalg.svd(H)
    S = U @ Vt
    if s[2] < 1e-6 * s[0] and np.linalg.det(S) < 0:
        S = U @ np.diag([1, 1, -1]) @ Vt
    return S


def turn(axis, angle):
    n = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def flatness(m):
    """(axes in rows, the largest distance of the moments from the line along the first, that from
    the plane of the first two)."""
    _, _, axes = np.linalg.svd(m)
    along = m @ axes.T
    return axes, np.linalg.norm(along[:, 1:], axis=1).max(), abs(along[:, 2]).max()


# Symmetry of points --------------------------------------------------------------------------
class Points:
    """Points of some kinds in a cell, and what takes them into each other."""

    def __init__(self, direct, x, kinds, tolerance):
        self.direct, self.x, self.kinds, self.tolerance = direct, x, np.asarray(kinds), tolerance
        names, count = np.unique(self.kinds, return_counts=True)
        self.rare = np.nonzero(self.kinds == names[np.argmin(count)])[0]

    def image(self, W, t):
        """(k, t) if point i comes to point k[i], or None; with the best translation."""
        d = (self.x @ W.T + t)[:, None] - self.x[None]
        d -= np.round(d)
        far = np.linalg.norm(d @ self.direct, axis=2)
        far[self.kinds[:, None] != self.kinds[None]] = np.inf
        k = far.argmin(axis=1)
        if far[np.arange(len(k)), k].max() > 2 * self.tolerance or len(set(k.tolist())) < len(k):
            return None
        off = d[np.arange(len(k)), k]
        better = off.mean(axis=0)
        if np.linalg.norm((off - better) @ self.direct, axis=1).max() > self.tolerance:
            return None
        return k, t - better

    def translations(self, W=np.eye(3)):
        """[(k, t)] for all translations with which W is a symmetry."""
        out = []
        for j in self.rare:
            found = self.image(W, self.x[j] - W @ self.x[self.rare[0]])
            if found is not None and not any((found[0] == k).all() for k, _ in out):
                out.append(found)
        return out


def shortest(rows, translations):
    """Three short axes (rows, in those of the cell) of the lattice with these translations."""
    n = np.array(list(product((-1, 0, 1), repeat=3)))
    all_ = (np.asarray(translations)[:, None] + n).reshape(-1, 3)
    length = np.linalg.norm(all_ @ rows, axis=1)
    order = np.argsort(length, kind="stable")
    all_ = all_[order[length[order] > 1e-3]]
    chosen = []
    for v in all_:
        trial = np.array([*chosen, v])
        if np.linalg.matrix_rank(trial @ rows, tol=1e-3) == len(trial):
            chosen.append(v)
        if len(chosen) == 3:
            break
    want = 1 / len(translations)
    if abs(abs(np.linalg.det(np.array(chosen))) - want) > .1 * want:
        chosen = next(c for c in combinations(all_[:60], 3)
                      if abs(abs(np.linalg.det(np.array(c))) - want) < .1 * want)
    P = np.array(chosen)
    return P if np.linalg.det(P) > 0 else -P


def rotations(direct, tolerance):
    """Every matrix of whole numbers on coordinates that keeps the lattice, to `tolerance`."""
    n = np.array(list(product((-2, -1, 0, 1, 2), repeat=3)))
    v = n @ direct
    length = np.linalg.norm(v, axis=1)
    a = np.linalg.norm(direct, axis=1)
    G = direct @ direct.T
    pick = [np.nonzero(abs(length - a[k]) <= tolerance)[0] for k in range(3)]

    def fits(p, q, i, j):
        return abs(v[p] @ v[q] - G[i, j]) <= tolerance * (a[i] + a[j])
    out = []
    for p in pick[0]:
        for q in pick[1]:
            if not fits(p, q, 0, 1):
                continue
            for r in pick[2]:
                if fits(p, r, 0, 2) and fits(q, r, 1, 2):
                    M = n[[p, q, r]]
                    if abs(round(np.linalg.det(M))) == 1:
                        out.append(M.T)                      # columns: where the axes go
    return out


# The group -----------------------------------------------------------------------------------
class SpinGroup:
    """The spin group of points with moments. `operations`: `SpinOperation` on the given axes, one
    of each set that differs only by the spin-only group. `x`, `m`, `labels`: the points of a
    primitive magnetic cell with rows `axes`, their moments made exactly symmetric."""

    def __init__(self, cell, x, kinds, moments, labels, places=PLACES, spread=MOMENTS):
        self.cell, self.places, self.spread = cell, places, spread
        moments = np.asarray(moments, float)
        if np.linalg.norm(moments, axis=1).max(initial=0) <= spread:
            raise ValueError("no atom has a magnetic moment")
        self._primitive(np.asarray(x, float), kinds, moments, labels)
        self._shape()
        self._search()
        self._made_exact()
        self._on_the_cell()

    @classmethod
    def of(cls, structure, places=PLACES, spread=MOMENTS):
        from .geometry import _Vector, images
        if structure.group.commensurate:
            from .commensurate import superstructure
            structure = superstructure(structure)
        if structure.group.modulated:
            raise ValueError("the spin group of an incommensurate structure is not found here; give "
                             "it as a commensurate one")
        unit = structure.cell.direct / structure.cell.lengths[:, None]
        x, kinds, moments, labels = [], [], [], []
        for image in images(structure):
            atom = structure.atoms[image.atom]
            x.append(image.x)
            kinds.append((atom.element, atom.ion if atom.magnetic else None,
                          round(float(atom.occ), 3)))
            moments.append(_Vector(atom, image.p).moment @ unit if atom.magnetic else np.zeros(3))
            labels.append(atom.label)
        names = {k: n for n, k in enumerate(dict.fromkeys(kinds))}
        return cls(structure.cell, x, [names[k] for k in kinds], moments, labels, places, spread)

    # Search
    def _primitive(self, x, kinds, moments, labels):
        points = Points(self.cell.direct, x, kinds, self.places)
        same = [(k, t) for k, t in points.translations()
                if np.linalg.norm(moments[k] - moments, axis=1).max() <= self.spread]
        self.centring = np.array([t for _, t in same])
        if len(x) % len(same):
            raise ValueError("the translations within this tolerance are no group: choose another "
                             "tolerance")
        self.axes = shortest(self.cell.direct, self.centring) if len(same) > 1 else np.eye(3)
        first, left = [], set(range(len(x)))
        for i in range(len(x)):
            if i in left:
                first.append(i)
                left -= {int(k[i]) for k, _ in same}
        self.first = first                                   # of the points that were given
        self.x = x[first] @ np.linalg.inv(self.axes)
        self.points = Points(self.axes @ self.cell.direct, self.x, np.asarray(kinds)[first],
                             self.places)
        self.given = moments[first]
        self.labels = [labels[i] for i in first]
        self.magnetic = np.linalg.norm(self.given, axis=1) > self.spread

    def _shape(self):
        """Do the moments lie on a line (1), in a plane (2) or neither (3)?"""
        frame, line, plane = flatness(self.given)
        self.dimension = 1 if line <= self.spread else 2 if plane <= self.spread else 3
        self.off = {1: line, 2: plane, 3: 0.0}[self.dimension]
        self.next_off = {1: 0.0, 2: line, 3: plane}[self.dimension]
        # the present line or normal, positive in its largest component
        n = frame[0] if self.dimension == 1 else frame[2]
        self.normal = n * np.sign(n[np.argmax(abs(n) > .5 * abs(n).max())])

    @cached_property
    def spin_only(self):
        """The projector on what the spin-only group leaves of a moment."""
        nn = np.outer(self.normal, self.normal)
        return {1: nn, 2: np.eye(3) - nn, 3: np.eye(3)}[self.dimension]

    def _matching(self, k, m):
        """The best S for S m[i] = m[k[i]]."""
        if self.dimension == 1:
            sign = 1 if (m[k] * m).sum() >= 0 else -1
            return sign * np.eye(3)
        return polar(m[k].T @ m)

    def _search(self):
        m = self.given @ self.spin_only
        self.space, self.k, self.nuclear = [], [], 0
        for W in rotations(self.points.direct, self.places):
            for k, t in self.points.translations(W):
                self.nuclear += 1
                S = self._matching(k, m)
                if np.linalg.norm(m @ S.T - m[k], axis=1).max() <= 2 * self.spread:
                    self.space.append((W, t))
                    self.k.append(k)
        self.k = np.array(self.k)
        self._closed()

    def _closed(self):
        """Rounded places and moments can keep some operations and lose their products."""
        Ws = np.array([W for W, _ in self.space])
        have = {W.tobytes() + k.tobytes() for W, k in zip(Ws, self.k)}
        done = np.array([0])
        W, k = np.eye(3, dtype=int)[None], np.arange(len(self.x))[None]
        made = {W.tobytes() + k.tobytes()}
        for j in range(len(Ws)):
            if Ws[j].tobytes() + self.k[j].tobytes() in made:
                continue
            done = np.append(done, j)
            new = [(Ws[j] @ A, self.k[j][p]) for A, p in zip(W, k)]
            while new:                                       # the group with one generator more
                A, p = new.pop()
                key = A.tobytes() + p.tobytes()
                if key in made:
                    continue
                if key not in have:
                    raise ValueError("the operations within these tolerances are no group: choose "
                                     "larger or smaller ones")
                made.add(key)
                W, k = np.append(W, A[None], 0), np.append(k, p[None], 0)
                new += [(Ws[g] @ A, self.k[g][p]) for g in done[1:]]
        if len(made) != len(Ws):
            raise ValueError("the operations within these tolerances are no group: choose larger or "
                             "smaller ones")

    def _made_exact(self):
        """The nearest moments that have the symmetry exactly, and with them its matrices."""
        m = self.given @ self.spin_only
        for _ in range(500):
            S = np.array([self._matching(k, m) for k in self.k])
            new = np.mean([m[k] @ s for k, s in zip(self.k, S)], axis=0)
            step = abs(new - m).max()
            m = new
            if step < 1e-14:
                break
        else:
            raise ValueError("the moments could not be made symmetric; please report this")
        self.m = m
        self.spin = np.array([self._matching(k, m) for k in self.k])
        self.moved = float(np.linalg.norm(m - self.given, axis=1).max())
        if self.dimension == 2:
            n = null(m)[0]
            self.normal = n / np.linalg.norm(n) * np.sign(n @ self.normal)
            vars(self).pop("spin_only", None)

    def _on_the_cell(self):
        """The operations on the axes that were given, or, if the symmetry does not keep these, on
        those of the primitive cell."""
        A = self.axes.T
        back = np.linalg.inv(A)
        turned = [A @ W @ back for W, _ in self.space]
        self.own_axes = any(abs(W - np.round(W)).max() > 1e-6 for W in turned)
        if self.own_axes:
            self.old_cell, centring, A = self.cell, np.zeros((1, 3)), np.eye(3)
            direct = self.points.direct
            self.cell = Cell.from_reciprocal(np.linalg.inv(direct).T)
            turned = [W for W, _ in self.space]
        else:
            centring = self.centring
        self.to_cell = A
        self.operations = []
        for W, (_, t), S in zip(turned, self.space, self.spin):
            R = np.eye(4, dtype=int)
            R[:3, :3] = np.round(W)
            for c in centring:
                v = _tidy(A @ t + c, self.places / self.cell.lengths, len(self.space))
                self.operations.append(SpinOperation(R, np.append(v, 0.0),
                                                     int(round(np.linalg.det(S))), S))
        self.operations.sort(key=lambda op: (not (op.R3 == np.eye(3)).all(), op.v.any()))

    # The other groups
    @cached_property
    def with_coupling(self):
        """The operations of the magnetic group: those whose spin part may be the rotation itself."""
        C = self.cell.direct.T
        back = np.linalg.inv(C)
        out, m = [], self.given
        for op, k in zip(self.operations, self._which):
            R = C @ op.R3 @ back * op.det
            for time in (1, -1):
                if np.linalg.norm(time * m @ R.T - m[self.k[k]], axis=1).max() <= 2 * self.spread:
                    out.append((Operation(op.R, op.v, time), k))
                    break
        return out

    @cached_property
    def _which(self):
        """The number in `k` for each of `operations`."""
        A, back = self.to_cell, np.linalg.inv(self.to_cell)
        rows = [((A @ W @ back).round().astype(int).tobytes(), n)
                for n, (W, _) in enumerate(self.space)]
        out = []
        for op in self.operations:
            t = back @ op.v[:3]
            for key, n in rows:
                if key != op.R3.astype(int).tobytes():
                    continue
                d = t - self.space[n][1]
                d -= np.round(d)
                if np.linalg.norm(d @ self.points.direct) < 3 * self.places + 1e-6:
                    out.append(n)
                    break
            else:
                raise ValueError("an operation was lost; please report this")
        return out

    @cached_property
    def quiet(self):
        """The operations that need no turn of the moments."""
        return [op for op in self.operations
                if abs(op.spin @ self.spin_only - self.spin_only).max() < 1e-6]

    @cached_property
    def indices(self):
        """(it, ik): by how much `quiet` has less rotations, and less translations."""
        def rot(ops):
            return len({op.R3.tobytes() for op in ops})
        it = rot(self.operations) // rot(self.quiet)
        return it, len(self.operations) // len(self.quiet) // it

    @cached_property
    def full(self):
        """[(S, W)] of the point group, with the mirror of the spin-only group and a turn that
        stands for all."""
        out = {}
        more = [np.eye(3)]
        if self.dimension == 1:
            across = null(self.normal[None])[0]
            across /= np.linalg.norm(across)
            more += [np.eye(3) - 2 * np.outer(across, across), turn(self.normal, 1.0)]
        elif self.dimension == 2:
            more.append(np.eye(3) - 2 * np.outer(self.normal, self.normal))
        for op in self.operations:
            for extra in more:
                S = op.spin @ extra
                out[op.R3.tobytes(), np.round(S, 6).tobytes()] = (S, op.R3)
        return list(out.values())

    # What it allows
    def free_moments(self, coupling=False):
        """[(points, rows)] of the sets of magnetic points that the group connects: the free
        directions of the first one's moment, along x, y and z."""
        m = np.nonzero(self.magnetic)[0]
        if coupling:
            C = self.cell.direct.T
            back = np.linalg.inv(C)
            pairs = [(op.time * op.det * (C @ op.R3 @ back), self.k[k])
                     for op, k in self.with_coupling]
            P0 = np.eye(3)
        else:
            pairs, P0 = list(zip(self.spin, self.k)), self.spin_only
        out, left = [], set(m.tolist())
        for i in m.tolist():
            if i not in left:
                continue
            members = sorted({int(k[i]) for _, k in pairs})
            left -= set(members)
            keeps = [S for S, k in pairs if k[i] == i]
            P = np.mean(keeps, axis=0) @ P0
            out.append((members, echelon(P.T)[0] if abs(P).max() > 1e-6 else np.zeros((0, 3))))
        return out

    def relations(self):
        """[(label, first label, matrix)] for atoms of the structure that only the spin group ties:
        components along a, b and c of the one from those of the other."""
        unit = (self.cell_given.direct / self.cell_given.lengths[:, None]).T
        out = []
        for members, _ in self.free_moments():
            seen = {self.labels[members[0]]}
            for j in members[1:]:
                if self.labels[j] in seen:
                    continue
                seen.add(self.labels[j])
                S = next(S for S, k in zip(self.spin, self.k) if k[members[0]] == j)
                out.append((self.labels[j], self.labels[members[0]],
                            np.linalg.inv(unit) @ S @ unit))
        return out

    @property
    def cell_given(self):
        return self.old_cell if self.own_axes else self.cell

    def net(self):
        """Rows: the net moments that the group allows, along x, y and z."""
        P = np.mean([op.spin for op in self.operations], axis=0) @ self.spin_only
        return echelon(P.T)[0] if abs(P).max() > 1e-6 else np.zeros((0, 3))

    @cached_property
    def reciprocal_action(self):
        """[(S, Q)]: s(Q k) = S s(k) for the spin s of an electron, or of a magnon, at k along x,
        y and z. Time reversal, which is in every S with determinant -1, takes k to -k."""
        C = self.cell.direct.T
        back = np.linalg.inv(C)
        return [(S, round(np.linalg.det(S)) * (C @ W @ back)) for S, W in self.full]

    @cached_property
    def spin_at_k(self):
        """The projector on the spins that a state at a general k may have; without any the bands
        are degenerate everywhere."""
        same = [S for S, Q in self.reciprocal_action if abs(Q - np.eye(3)).max() < 1e-6]
        return _kept(same)

    def splitting(self, order):
        """The polynomials of this order in kx, ky, kz by which the energy of a spin may change:
        rows over (component of the spin, monomial), and the monomials."""
        places = np.array(list(combinations_with_replacement(range(3), order)), dtype=int)
        k = np.random.default_rng(1).normal(size=(2 * len(places) + 4, 3))
        k /= np.linalg.norm(k, axis=1)[:, None]

        def values(k):
            return k[:, places].prod(axis=2)
        solve = np.linalg.pinv(values(k))
        total = np.zeros((3 * len(places),) * 2)
        for S, Q in self.reciprocal_action:
            D = np.kron(S, solve @ values(k @ Q)) - np.eye(len(total))
            total += D.T @ D
        value, vector = np.linalg.eigh(total)
        rows = vector[:, value < 1e-8 * max(1.0, value[-1])].T
        return (echelon(rows)[0] if len(rows) else rows), places

    @cached_property
    def waves(self):
        """[(order, rows, monomials)]: the lowest even and the lowest odd order that is allowed."""
        out = []
        if not abs(self.spin_at_k).max() > 1e-6:
            return out
        for parity in (0, 1):
            for order in range(parity, MOST_WAVE + 1, 2):
                rows, places = self.splitting(order)
                if len(rows):
                    out.append((order, rows, places))
                    break
        return out

    def tensor(self, kind, coupling=False, letter="t"):
        """The `Form` of a property, with M for an index of spins."""
        frame = self.cell.direct.T
        if coupling:
            return Form(Kind(kind), [op for op, _ in self.with_coupling], frame, letter)
        ops = {}
        for S, W in self.full:
            R = np.eye(4, dtype=int)
            R[:3, :3] = W
            op = SpinOperation(R, np.zeros(4), int(round(np.linalg.det(S))), S)
            ops[op.key()] = op
        return Form(Kind(kind), list(ops.values()), frame, letter)

    def lookup(self, coupling=False):
        """A `Lookup` for the reflection conditions."""
        if coupling:
            return _Plain([op for op, _ in self.with_coupling], self.cell)
        return _Spins(self.operations, self.cell, self.spin_only)


class _Plain(Lookup):
    def __init__(self, ops, cell):
        self.group, self.ops, self.cell, self.magnetic = None, ops, cell, True


class _Spins(_Plain):
    def __init__(self, ops, cell, spin_only):
        super().__init__(ops, cell)
        self.spin_only = spin_only

    def turning(self, op):
        return op.spin @ self.spin_only


def _kept(matrices):
    """The projector on what all of these orthogonal matrices leave alone."""
    total = sum((S - np.eye(3)).T @ (S - np.eye(3)) for S in matrices)
    value, vector = np.linalg.eigh(total)
    V = vector[:, value < 1e-8]
    return V @ V.T


def _tidy(v, tolerance, n):
    """Coordinates in 0..1, as simple fractions if they are no farther from them than allowed."""
    for parts in (48, 5, 7, 9, 10, n):
        near = np.round(v * parts) / parts
        v = np.where(abs(v - near) < np.minimum(tolerance, .002) + 1e-6, near, v)
    return inside(v)


# Names ---------------------------------------------------------------------------------------
def direction(n, cell):
    """[u v w] if a direction has simple indices, or its components along x, y and z."""
    u = np.asarray(n, float) @ np.linalg.inv(cell.direct)
    u = u / abs(u).max()
    for k in range(1, 9):
        if abs(u * k - np.round(u * k)).max() < 1e-3 * k:
            u = np.round(u * k).astype(int)
            u = u // np.gcd.reduce(u)
            u = u if u[np.nonzero(u)[0][0]] > 0 else -u
            return "[" + " ".join(map(str, u.tolist())) + "]"
    return "(" + ", ".join(f"{v:.3f}" for v in n) + ") along x, y, z"


def spin_part(S, cell):
    """'120 about [0 0 1]' or, with time reversal, the same with a prime."""
    time = np.linalg.det(S) < 0
    R = -S if time else S
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if angle < 1e-3:
        return "1'" if time else "1"
    axis = null(R - np.eye(3))[0]
    text = direction(axis, cell)
    if 1e-3 < angle < 179.999:
        shown = axis if text[0] == "(" else np.array(text[1:-1].split(), float) @ cell.direct
        a = np.cross(shown, null(shown[None])[0])
        if np.cross(a, R @ a) @ shown < 0:
            angle = 360 - angle
    return f"{angle:.4g} about {text}" + ("'" if time else "")


def spin_rotations(matrices):
    """The name of the point group of the turns of the moments, without time reversal: 1, 2, 222,
    32, 622, 23, 432 ..., n for a cyclic group and n22 or n2 for one with twofold axes across."""
    proper = {}
    for S in matrices:
        R = S * np.sign(np.linalg.det(S))
        proper[np.round(R, 5).tobytes()] = R + 0.0
    n = len(proper)
    angles = [np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
              for R in proper.values()]
    small = min((a for a in angles if a > 1e-3), default=360)
    top = round(360 / small)
    if top == n:
        return str(n)
    if n == 2 * top:
        return "222" if top == 2 else f"{top}2" + "2" * (top % 2 == 0)
    return {12: "23", 24: "432", 60: "235"}.get(n, f"of order {n}")


def polynomial(row, places):
    """kx^2-ky^2 for coefficients of monomials, divided by the first."""
    row = np.where(abs(row) < 1e-6, 0, row)
    out = ""
    for c, p in zip(row, places):
        if not c:
            continue
        name = "*".join(f"k{'xyz'[a]}" + (f"^{n}" if n > 1 else "")
                        for a in range(3) if (n := int((p == a).sum())))
        size = fraction(abs(c))
        out += ("-" if c < 0 else "+" if out else "")
        out += size + "*" * bool(name) + name if size != "1" or not name else name
    return out
