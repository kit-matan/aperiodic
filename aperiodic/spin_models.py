"""All magnetic structures that a spin group allows: candidates to refine, from the nuclear
structure and the size of the magnetic cell alone.

Without spin-orbit coupling an operation g of the crystal acts on the moments by an orthogonal
matrix D(g) that has nothing to do with the rotation in g. The D(g) are a real representation of
the group G of the crystal, and every pattern of moments with

    m(g x) = D(g) m(x)                               for all operations g and magnetic atoms x

gives all atoms of one site moments of the same size, which the representations of a magnetic
group do not. The patterns are thus as many as the representations of one dimension (moments on a
line), two (in a plane) or three that the permutations of the magnetic atoms contain; `kernel`,
the operations that turn no moment, tells them apart. Then the weak spin-orbit coupling chooses
the directions. Whatever it is, its energy has the symmetry of the crystal, so it is stationary at
every turn Q of the whole pattern that a magnetic group fixes, that is, from which no small turn
keeps the group. These are listed first (`Turned`). Then come the groups that leave one angle
free: along the way from one of the former to the next, or all there is if there are none.

After Nomoto, Shinohara, Watanabe and Arita, Phys. Rev. X (2026), doi 10.1103/8n3w-h2t1; found
here by numbers from the permutations, without tables. Their list of directions is another one:
for each axis of a rotation as the line or the normal of the plane, or for moments in space as a
whole, the magnetic groups that are in no larger one, each once (`SpinModel.published`). Both lists
are shown. More than there, the group may be that of one arm of a star, and several sites may
order together.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, count, product
from math import prod

import numpy as np

from .representation import copied, separate
from .structure import Structure
from .symmetry import Operation, SuperspaceGroup

SMALL = 1e-6
DIAGONAL = sorted(product((1, 2, 3, 4, 6, 8, 12), repeat=3), key=prod)
KINDS = {1: "collinear", 2: "coplanar", 3: "non-coplanar"}
MOST = 60000                             # operations times magnetic atoms


def _modulo(x):
    x = np.asarray(x, float)
    return x - np.floor(x + SMALL)


def _axis(R):
    """(axis, angle between 0 and 180 degrees) of a rotation; the sign of the axis of a twofold
    one means nothing."""
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if angle > np.pi - 1e-4:
        w, v = np.linalg.eigh((R + R.T) / 2)
        return v[:, -1], np.pi
    n = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return n / np.linalg.norm(n), angle


def about(n, angle):
    n = np.asarray(n, float)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _frame(a, b):
    c = np.cross(a, b)
    c /= np.linalg.norm(c)
    return np.array([a, np.cross(c, a), c]).T


# Lattices of the magnetic cell -----------------------------------------------------------------
def sublattices(primitive, times):
    """All lattices of `times` primitive cells: rows, axes in those of the cell."""
    out = []
    for a in range(1, times + 1):
        for b in range(1, times // a + 1):
            if times % (a * b):
                continue
            c = times // (a * b)
            out += [np.array([[a, i, j], [0, b, k], [0, 0, c]]) @ primitive
                    for i in range(b) for j in range(c) for k in range(c)]
    return out


def distinct(lattices, structure):
    """One of each set of lattices that rotations of the crystal turn into each other."""
    rotations = {op.R3.tobytes(): op.R3 for op in structure.group.operations}.values()
    out = []
    for rows in lattices:
        if not any(_whole(rows @ R.T @ np.linalg.inv(o)) for o in out for R in rotations):
            out.append(rows)
    return out


def of_vectors(primitive, vectors):
    """The translations that these propagation vectors leave alone: rows, as before."""
    phases = np.asarray(vectors, float) @ np.asarray(primitive).T          # k.T of each axis
    for n in range(1, 49):
        if abs(n * phases - np.round(n * phases)).max() < 1e-4 * n:
            break
    else:
        raise ValueError("-k: the magnetic cell of these vectors is longer than 48 cells; give "
                         "fractions such as 1/3")
    whole = np.round(n * phases).astype(int)

    def first(rows):
        return next(m for m in rows if not ((whole @ m) % n).any())
    m = [first((a, b, c) for a in range(1, n + 1) for b in range(n) for c in range(n)),
         first((0, b, c) for b in range(1, n + 1) for c in range(n)),
         first((0, 0, c) for c in range(1, n + 1))]
    return np.array(m) @ primitive


# The patterns ----------------------------------------------------------------------------------
@dataclass
class SpinModel:
    """A spin group: `D`, the matrices of `Family.operations` on the moments, that are found in
    `dimension` directions; `basis`, patterns (n, dimension) of the magnetic atoms, any sum of
    which has it; `sites`, the number in `Family.labels` of the atom that each is about."""
    family: "Family"
    D: np.ndarray
    basis: list
    sites: list
    name: str = ""

    @property
    def dimension(self):
        return self.D.shape[1]

    @property
    def kind(self):
        return KINDS[self.dimension]

    @cached_property
    def kernel(self):
        """The numbers of the operations that turn no moment."""
        return np.nonzero(abs(self.D - np.eye(self.dimension)).max(axis=(1, 2)) < SMALL)[0]

    @property
    def index(self):
        return len(self.D) // len(self.kernel)

    @property
    def net(self):
        """Can it have a net moment?"""
        return bool(abs(self.D.mean(axis=0)).max() > SMALL)

    def sizes(self, moment=1.0):
        """Weights of the patterns in `basis` with which every atom has this moment, and that no
        special symmetry connects."""
        out = np.zeros(len(self.basis))
        for s in set(self.sites):
            own = np.array(self.sites) == s
            i = np.arange(own.sum())                     # sites in directions of their own
            w = .8 ** i * np.cos(1.1 * s * i)
            out[own] = moment * w / np.linalg.norm(w)
        return out

    def pattern(self, sizes=None):
        """Moments of all atoms in the directions of `D`."""
        return np.einsum("i,ijk", self.sizes() if sizes is None else sizes, np.array(self.basis))

    @cached_property
    def turned(self):
        return _turned(self)

    @property
    def published(self):
        """The directions of the method of Nomoto and others alone."""
        return [t for t in self.turned if t.published]


@dataclass
class Turned:
    """A pattern with its directions in the crystal: `Q` (3, dimension), whose columns are the
    directions of `D` along x, y and z; `kept` [(number, time)] the operations of its magnetic
    group; `free`: 0, or the number of angles that no symmetry determines, with `about` the axis if
    it is one; `between`: a turn by that angle passes one of the directions without; `published`: in
    the list of Nomoto and others; `like`: an earlier one with the same magnetic group."""
    model: SpinModel
    Q: np.ndarray
    kept: list
    free: int = 0
    about: np.ndarray = None
    between: bool = False
    published: bool = False
    like: "Turned" = None
    name: str = ""

    def moments(self, sizes=None):
        return self.model.pattern(sizes) @ self.Q.T

    @property
    def basis(self):
        return [b @ self.Q.T for b in self.model.basis]

    @property
    def direction(self):
        """The line of collinear moments, the normal of the plane of coplanar ones, or None."""
        d = self.model.dimension
        return self.Q[:, 0] if d == 1 else np.cross(*self.Q.T) if d == 2 else None

    def missing(self, places):
        """Those of `places`, rows of indices of the crystal, that have no magnetic intensity in
        any domain, whatever the sizes of the moments (and the angle, if one is free)."""
        f = self.model.family
        x, moments = np.array(f.x), np.array(self.basis)
        rotations = {op.R3.tobytes(): op.R3 for op in f.structure.group.operations}.values()
        out = []
        for place in places:
            for q in (np.asarray(place, float) @ R for R in rotations):
                if not _whole(f.rows @ q):
                    continue
                F = np.einsum("j,ijk", np.exp(2j * np.pi * (x @ q)), moments)
                Q = q @ f.structure.cell.reciprocal
                if not self.free and Q.any():
                    F = F - np.outer(F @ Q, Q) / (Q @ Q)
                if abs(F).max() > 1e-6 * len(x):
                    break
            else:
                out.append(place)
        return out

    @cached_property
    def supercell(self):
        """Rows: the smallest cell along the axes that has the moments' translations and that the
        operations keep."""
        f = self.model.family
        back = np.linalg.inv(f.rows)
        step = [next(n for n in count(1) if _whole(n * back[i])) for i in range(3)]
        rotations = [f.operations[g][0] for g, _ in self.kept]
        for n in DIAGONAL:
            M = np.diag(np.multiply(n, step))
            if all(_whole(M @ R.T @ np.linalg.inv(M)) for R in rotations):
                return M
        raise ValueError("no cell along the axes was found; please report this")

    @cached_property
    def group(self):
        """The magnetic group, in the axes `supercell`."""
        f, M = self.model.family, self.supercell
        to = np.linalg.inv(M).T
        inside = translations(f.rows, M)
        out = []
        for g, time in self.kept:
            W, v = f.operations[g]
            R = np.eye(4, dtype=int)
            R[:3, :3] = np.round(to @ W @ M.T).astype(int)
            out += [Operation(R, np.append(_modulo(to @ (v + t)), 0), time) for t in inside]
        return SuperspaceGroup(out)

    def structure(self, moment=1.0, ions=None):
        """The magnetic structure, and for each magnetic atom of it (its number, what a weight 1
        of each pattern gives it along the axes of the cell, in rows, the same after a turn by 90
        degrees about `about`, and the part of it along that axis)."""
        f = self.model.family
        old, atoms, rows = f.structure, [], []
        edges = old.cell.direct / np.linalg.norm(old.cell.direct, axis=1)[:, None]
        along = np.array(self.basis)
        n = np.zeros(3) if self.about is None else self.about
        axial = (along @ n)[..., None] * n
        along, turned, axial = (m @ np.linalg.inv(edges)
                                for m in (along, np.cross(n, along) + axial, axial))
        sizes = self.model.sizes(moment)
        for atom, number, x, p in separate(old, self.group, self.supercell):
            more = {}
            if atom.label in f.atom:
                j = f.find(x)
                own = along[:, j]
                rows.append((len(atoms), own, turned[:, j], axial[:, j]))
                more = {"ion": (ions or {}).get(atom.label) or atom.ion or atom.element,
                        "moment": sizes @ own}
            atoms.append(copied(atom, number, np.linalg.inv(self.supercell).T @ x, p, **more))
        cell = type(old.cell)(*_lengths(self.supercell @ old.cell.direct))
        return Structure(cell, self.group, atoms, "neutron", old.wavelength), rows


class Family:
    """The crystal with its magnetic atoms `labels` and a lattice of the magnetic cell, `rows` in
    the axes of the cell. `operations`: those that keep the lattice, one for each set that differs
    by its translations; `k[g, i]`: the atom to which operation g takes atom i."""

    def __init__(self, structure, labels, rows):
        self.structure, self.rows = structure, np.asarray(rows, float)
        back = np.linalg.inv(self.rows)
        first = {}
        for op in structure.group.operations:
            first.setdefault(op.R3.tobytes(), op)
        self.parent = list(first.values())
        whole = [op for op in self.parent if _whole(self.rows @ op.R3.T @ back)]
        shifts = translations(primitive_cell(structure), self.rows)
        self.times = len(shifts)
        self.operations = [(op.R3, op.v[:3] + t) for op in whole for t in shifts]
        self.shifts = np.array([(R == np.eye(3)).all() for R, _ in self.operations])
        C = structure.cell.direct.T
        self.R = np.array([C @ R @ np.linalg.inv(C) for R, _ in self.operations])
        self.det = np.round(np.linalg.det(self.R)).astype(int)
        self.x, self.atom = [], []
        for label in labels:
            atom = next(a for a in structure.atoms if a.label == label)
            for op in structure.group.operations:
                for t in shifts:
                    x = op.R3 @ atom.x + op.v[:3] + t
                    if self.find(x) is None:
                        self.x.append(x)
                        self.atom.append(label)
        if len(self.operations) * len(self.x) > MOST:
            raise ValueError(f"{len(self.x)} magnetic atoms in the cell and {len(self.operations)} "
                             "operations are too many: name fewer --atoms or a smaller cell")
        self.k = np.array([[self.find(R @ x + v) for x in self.x] for R, v in self.operations])
        self._sites()

    def find(self, x):
        """The number of the magnetic atom at x, or None."""
        if not self.x:
            return None
        d = (np.asarray(self.x) - x) @ np.linalg.inv(self.rows)
        far = np.linalg.norm((d - np.round(d)) @ self.rows @ self.structure.cell.direct, axis=1)
        j = int(far.argmin())
        return j if far[j] < self.structure.SITE_TOLERANCE else None

    def _sites(self):
        """`labels` of the sets of atoms that the operations connect, `site[i]` the number of it."""
        self.site, self.labels, self.first = np.full(len(self.x), -1), [], []
        for i in range(len(self.x)):
            if self.site[i] < 0:
                self.site[np.unique(self.k[:, i])] = len(self.first)
                self.first.append(i)
        for i in self.first:
            n = sum(self.atom[j] == self.atom[i] for j in self.first)
            m = sum(self.atom[j] == self.atom[i] for j in self.first if j <= i)
            self.labels.append(self.atom[i] + (f"({m})" if n > 1 else ""))

    @cached_property
    def conjugate(self):
        """[a, g]: the number of the operation a g a^-1."""
        back, fine = np.linalg.inv(self.rows), 60480
        W, v = (np.array(o) for o in zip(*self.operations))
        W = np.round(W).astype(int)
        rotation = {w.tobytes(): n for n, w in enumerate(np.unique(W, axis=0))}

        def key(w, t):
            t = np.round(_modulo(t @ back) * fine).astype(np.int64) % fine
            n = np.array([rotation[x.tobytes()] for x in w])
            return ((n * fine + t[:, 0]) * fine + t[:, 1]) * fine + t[:, 2]
        known = key(W, v)
        order = np.argsort(known)
        out = np.empty((len(W), len(W)), int)
        for a in range(len(W)):
            w = np.round(W[a] @ W @ np.linalg.inv(W[a])).astype(int)
            out[a] = order[np.searchsorted(known[order], key(w, v @ W[a].T + v[a] - w @ v[a]))]
        return out

    # Representations
    @cached_property
    def irreducible(self):
        """[(matrices, how often)] of the real irreducible representations of up to three
        dimensions in the permutations of the atoms."""
        n = len(self.x)
        X = np.random.default_rng(5).normal(size=(n, n))
        X = X + X.T
        A = np.zeros((n, n))
        for k in self.k:
            A += X[np.ix_(k, k)]
        A /= len(self.k)
        value, V = np.linalg.eigh(A)
        cuts = np.nonzero(np.diff(value) > 1e-7 * max(1, abs(value).max()))[0] + 1
        out = []
        for part in np.split(np.arange(n), cuts):
            if len(part) > 3:
                continue
            v = V[:, part]
            D = np.array([v[k].T @ v for k in self.k])
            # m(k[i]) = D m(i) for the rows of v
            trace = np.trace(D, axis1=1, axis2=2)
            for entry in out:
                if len(part) == entry[0].shape[1] and abs(entry[2] - trace).max() < 1e-5:
                    entry[1] += 1
                    break
            else:
                out.append([_tidy(D), 1, trace])
        out.sort(key=lambda e: (e[0].shape[1], -e[2].sum(), tuple(-np.round(e[2], 4))))
        return [(D, m) for D, m, _ in out]

    def models(self, dimensions=(1, 2, 3)):
        """All spin groups whose magnetic cell is this one and no smaller."""
        out = []
        for d in dimensions:
            for number in product(*[range(min(m, d // D.shape[1]) + 1)
                                    for D, m in self.irreducible]):
                if sum(n * D.shape[1] for n, (D, _) in zip(number, self.irreducible)) != d:
                    continue
                D, at = np.zeros((len(self.k), d, d)), 0
                for n, (part, _) in zip(number, self.irreducible):
                    for _ in range(n):
                        e = part.shape[1]
                        D[:, at:at + e, at:at + e] = part
                        at += e
                still = abs(D - np.eye(d)).max(axis=(1, 2)) < SMALL
                if (still & self.shifts).sum() > 1:
                    continue                             # a smaller cell
                basis, sites = self._patterns(D)
                if basis:
                    out.append(SpinModel(self, D, basis, sites))
        return out

    def _patterns(self, D):
        """All patterns with the matrices D: a basis, one set for each site."""
        basis, sites = [], []
        for s, i in enumerate(self.first):
            keeps = self.k[:, i] == i
            value, u = np.linalg.eigh(D[keeps].mean(axis=0))
            to = np.zeros(len(self.x), int) - 1
            to[self.k[:, i]] = np.arange(len(self.k))
            for w in _tidy_rows(u[:, value > .5].T):
                m = np.zeros((len(self.x), D.shape[1]))
                own = self.site == s
                m[own] = D[to[own]] @ w
                basis.append(m)
                sites.append(s)
        return basis, sites


def primitive_cell(structure):
    from .spin_groups import shortest
    one = np.eye(3, dtype=int)
    centring = [op.v[:3] for op in structure.group.operations if (op.R3 == one).all()]
    return shortest(structure.cell.direct, centring) if len(centring) > 1 else np.eye(3)


def translations(primitive, rows):
    """The translations of the lattice `primitive` that are different modulo that of `rows`."""
    back = np.linalg.inv(rows)
    n = int(round(abs(np.linalg.det(rows @ np.linalg.inv(primitive)))))
    out, new = [np.zeros(3)], [np.zeros(3)]
    while new:
        t = new.pop()
        for axis in primitive:
            x = _modulo((t + axis) @ back)
            if not any(abs(_near(x - o @ back)).max() < 1e-5 for o in out):
                out.append(x @ rows)
                new.append(x @ rows)
    if len(out) != n:
        raise ValueError("the translations could not be counted; please report this")
    return out


def _near(d):
    return d - np.round(d)


def _lengths(direct):
    a = np.linalg.norm(direct, axis=1)
    c = direct @ direct.T / np.outer(a, a)
    return [*a, *np.degrees(np.arccos([c[1, 2], c[0, 2], c[0, 1]]))]


def _whole(M):
    return abs(M - np.round(M)).max() < 1e-6


def _tidy(D):
    near = np.round(2 * D) / 2
    return np.where(abs(D - near) < 1e-9, near, D)


def _tidy_rows(V):
    from .lookup import echelon
    if not len(V):
        return V
    rows = echelon(V)[0]
    if len(rows) == 1:
        return rows / np.linalg.norm(rows)
    q, _ = np.linalg.qr(rows.T)
    return q.T * np.sign((q.T * rows).sum(axis=1))[:, None]


# The directions --------------------------------------------------------------------------------
def _turned(model):
    f = model.family
    proper = f.R * f.det[:, None, None]
    out = []
    for Q, kept, *free in (_lines if model.dimension == 1 else _frames)(model, proper):
        t = Turned(model, Q[:, :model.dimension], kept, *free)
        if not any(_same(t, other) for other in out):
            out.append(t)
    for t in _published(model, proper, out):
        n = next((n for n, other in enumerate(out) if _same(t, other)), None)
        if n is None:
            out.append(t)
        elif out[n].free:                                # at the angle of that list
            t.between, out[n] = out[n].between, t
        out[n if n is not None else -1].published = True
    out.sort(key=lambda t: (t.free, not t.published, -len(t.kept)))
    classes = [_class(t) for t in out]
    for n, t in enumerate(out):
        t.like = next((o for o, c in zip(out[:n], classes) if classes[n] & c), None)
    return out


# The directions of Nomoto and others
def _published(model, proper, found):
    rotations = [_axis(R)[0] for R in proper if np.trace(R) < 3 - 1e-6]
    if model.dimension == 3 or not rotations:
        return _largest(found) if rotations else []
    axes = []
    for n in _different(rotations):
        if not any(abs(n @ R @ o) > 1 - 1e-6 for o in axes for R in proper):
            axes.append(n)
    if model.dimension == 1:
        return [t for t in found if not t.free and any(abs(t.Q[:, 0] @ R @ n) > 1 - 1e-6
                                                       for n in axes for R in proper)]
    # a mirror in the plane that commutes with D makes the two senses of a pattern one
    mirror = any(abs(D[0, 1]) > 1e-6 or abs(D[0, 0] - D[1, 1]) > 1e-6 for D in model.D)
    one_sense = not mirror or _reducible(model.D)
    out = []
    for n in axes:
        senses = [_planes(model, proper, s * n) for s in (1, -1)]
        for some in [senses[0] + senses[1]] if one_sense else senses:
            out += _largest(some)
    return out


def _reducible(D):
    """Do matrices in the plane have lines that all of them keep?"""
    A = np.einsum("gji,jk,gkl->il", D, np.array([[.3, .7], [.7, -.4]]), D) / len(D)
    return np.ptp(np.linalg.eigvalsh(A)) > 1e-6


def _planes(model, proper, n):
    """Coplanar moments across the axis n, at the angles where operations come in."""
    x = _in_plane(model.family, n)
    frame = np.array([x, np.cross(n, x), n]).T
    inside = np.einsum("ji,gjk,kl->gil", frame, proper, frame)
    keeps = abs(abs(inside[:, 2, 2]) - 1) < 1e-6
    angles = []
    for D, R in zip(model.D[keeps], inside[keeps]):
        for time in (1, -1):                             # time D is R, turned by the angle
            r = time * R[:2, :2]
            if np.linalg.det(D) < 0 and np.linalg.det(r) < 0:
                a = (np.arctan2(r[1, 0], r[0, 0]) - np.arctan2(D[1, 0], D[0, 0])) / 2
                a = np.mod(a + 1e-7, np.pi) - 1e-7
                if all(abs(a - b) > 1e-5 for b in angles):
                    angles.append(a)
    out = []
    for a in angles or [None]:
        Q = frame @ about([0, 0, 1], a or 0.)
        if a is None:
            Q = _best_angle(model, n, Q)
        kept = _kept(model, proper, Q)
        turns = [_axis(proper[g])[0] for g, _ in kept if np.trace(proper[g]) < 3 - 1e-6]
        free = 3 if not turns else int(len(_different(turns)) == 1)
        out.append(Turned(model, Q[:, :2], kept, free, turns[0] if free == 1 else None))
    return out


def _kept(model, proper, Q):
    out = []
    for g, D in enumerate(model.D):
        for third in (1, -1):
            S = np.block([[D, np.zeros((2, 1))], [np.zeros((1, 2)), np.array([[third]])]])
            time = int(round(np.linalg.det(S)))
            if abs(Q @ S @ Q.T * time - proper[g]).max() < 1e-5:
                out.append((g, time))
    return out


def _largest(turned):
    """Those whose magnetic group is in no larger one of the list, each group once."""
    classes = [_class(t) for t in turned]
    out = []
    for n, t in enumerate(turned):
        own = next(iter(classes[n]))
        if any(own < o for c in classes for o in c) or \
                any(own in c for c in classes[:n]):
            continue
        out.append(t)
    return out


def _class(turned):
    """The magnetic group and all into which operations of the crystal take it."""
    table = turned.model.family.conjugate
    return {frozenset((int(row[g]), time) for g, time in turned.kept) for row in table}


def _lines(model, proper):
    """The arguments of `Turned` for collinear moments."""
    sign = np.round(model.D[:, 0, 0]).astype(int)
    still = np.trace(proper, axis1=1, axis2=2) > 3 - 1e-6
    axes = [_axis(R) for R in proper[~still]]
    two = _different([n for n, angle in axes if angle > np.pi - 1e-3])
    fixed = _different([n for n, _ in axes] + [
        c / np.linalg.norm(c) for c in (np.cross(a, b) for a, b in combinations(two, 2))
        if np.linalg.norm(c) > 1e-3])
    found = [(n, np.ones(len(proper), bool), 0) for n in fixed]
    for u in two:                                        # any line across a twofold axis
        half = abs(proper - about(u, np.pi)).max(axis=(1, 2)) < 1e-6
        x = _in_plane(model.family, u)
        y = np.cross(u, x)
        passed = [np.arctan2(n @ y, n @ x) for n in fixed if abs(n @ u) < 1e-6]
        angle = _farthest(passed, np.pi)
        found.append((np.cos(angle) * x + np.sin(angle) * y, still | half, 1, u, bool(passed)))
    if not found:
        found.append((_general(model.family), still, 2))
    out = []
    for n, some, *free in found:
        along = proper @ n @ n
        kept = [(int(g), int(sign[g] * np.round(along[g])))
                for g in np.nonzero(some & (abs(along) > 1 - 1e-5))[0]]
        out.append((n[:, None], kept, *free))
    return out


def _farthest(angles, period):
    """The middle of the widest gap between angles that repeat with this period; 0 if none."""
    if not len(angles):
        return 0.
    a = np.sort(np.mod(np.asarray(angles) + 1e-9, period))
    gaps = np.diff([*a, a[0] + period])
    n = int(np.argmax(gaps > gaps.max() - 1e-5))
    return float(a[n] + gaps[n] / 2)


def _different(lines):
    """One of each set of parallel lines."""
    out = []
    for n in lines:
        if not any(abs(n @ o) > 1 - 1e-6 for o in out):
            out.append(n)
    return out


def _frames(model, proper):
    """The arguments of `Turned` for coplanar and other moments."""
    d = model.dimension
    ways = []                                            # (g, S as a rotation, its sense of time)
    for g, D in enumerate(model.D):
        for third in ((1, -1) if d == 2 else (None,)):
            S = D if third is None else np.block([[D, np.zeros((2, 1))],
                                                  [np.zeros((1, 2)), np.array([[third]])]])
            time = int(round(np.linalg.det(S)))
            ways.append((g, S * time, time))
    G = np.array([g for g, _, _ in ways])
    S, times, R = np.array([s for _, s, _ in ways]), np.array([t for *_, t in ways]), proper[G]

    def kept(Q, some=None):
        fits = abs(Q @ S @ Q.T - R).max(axis=(1, 2)) < 1e-5
        if some is not None:
            fits &= some
        return [(int(g), int(t)) for g, t in zip(G[fits], times[fits])]
    fixed = np.trace(S, axis1=1, axis2=2) > 3 - 1e-6
    pairs = {}                                           # which rotations can be the same one
    for s, r in zip(S, R):
        if abs(np.trace(s) - np.trace(r)) < 1e-5 and np.trace(r) < 3 - 1e-6:
            pairs.setdefault((np.round(s, 4) + 0.).tobytes() + (np.round(r, 4) + 0.).tobytes(),
                             (s, r))
    axes = []
    for s, r in pairs.values():
        (a, angle), (b, _) = _axis(s), _axis(r)
        axes += [(a, b), (a, -b)] if angle > np.pi - 1e-3 else [(a, b)]
    Qs = {}
    for (a, b), (a2, b2) in combinations(axes, 2):
        c = a @ a2
        if abs(c) < 1 - 1e-6 and abs(c - b @ b2) < 1e-5:
            Q = _frame(b, b2) @ _frame(a, a2).T
            Qs.setdefault((np.round(Q, 4) + 0.).tobytes(), Q)
    out = [(Q, kept(Q), 0) for Q in Qs.values()]
    lines = {}
    for a, b in axes:
        lines.setdefault((np.round([a, b], 4) + 0.).tobytes(), (a, b))
    for a, b in lines.values():
        across, start = _across(a), _across(b)
        Q = _frame(b, start) @ _frame(a, across).T
        # nothing but what holds at any angle about b
        some = np.array([abs(s @ a - a).max() < 1e-6 and abs(r @ b - b).max() < 1e-6
                         for s, r in zip(S, R)])
        test = kept(about(b, .7347) @ Q, some)
        passed = [np.arctan2(np.cross(start, P @ across) @ b, P @ across @ start)
                  for P in Qs.values() if np.linalg.norm(P @ a - b) < 1e-5]
        if passed:
            Q = about(b, _farthest(passed, 2 * np.pi)) @ Q
        else:
            Q = _best_angle(model, b, Q)
        out.append((Q, test, 1, b, bool(passed)))
    if not out:
        out.append((np.eye(3), kept(about([.36, .48, .8], 1.234),
                                fixed & (np.trace(R, axis1=1, axis2=2) > 3 - 1e-6)), 3))
    return out


def _across(a):
    n = np.cross(a, np.eye(3)[abs(a).argmin()])
    return n / np.linalg.norm(n)


def _short(cell):
    rows = np.array([n for n in product((-1, 0, 1), repeat=3) if any(n)]) @ cell
    length = np.linalg.norm(rows, axis=1)
    order = np.argsort(length, kind="stable")
    return rows[order] / length[order, None]


def _in_plane(family, u):
    """The shortest lattice direction across u, or any."""
    for v in _short(family.structure.cell.direct):
        if abs(v @ u) < 1e-5:
            return v
    return _across(u)


def _general(family):
    return _short(family.structure.cell.direct)[0]


def _best_angle(model, b, Q):
    """Of the free turns about b, one that puts the moment of the first atom near an axis."""
    m = next(v for v in model.pattern() if np.linalg.norm(v) > 1e-3)
    n = Q[:, :model.dimension] @ m
    n = n - n @ b * b
    if np.linalg.norm(n) < 1e-6:
        return Q
    n /= np.linalg.norm(n)
    v = _in_plane(model.family, b)
    return about(b, np.arctan2(np.cross(n, v) @ b, n @ v)) @ Q


def _same(one, other):
    """Do operations of the crystal turn all patterns of the one into those of the other?"""
    f = one.model.family
    if len(one.kept) != len(other.kept) or one.free != other.free:
        return False
    A = np.array([b.ravel() for b in one.basis]).T
    B = np.linalg.qr(np.array([b.ravel() for b in other.basis]).T)[0]
    m = A @ np.random.default_rng(2).normal(size=A.shape[1])
    m = m.reshape(-1, 3) / np.linalg.norm(m)
    turns = [np.eye(3)]
    if one.free:                                         # the angle shown is only one of many
        turns = [about(other.about, v) for v in np.linspace(0, 2 * np.pi, 361)[:-1]]
    for g, k in enumerate(f.k):
        proper = f.R[g] * f.det[g]
        if one.free and abs(proper @ one.about @ other.about) < 1 - 1e-6:
            continue
        new = np.zeros_like(m)
        new[k] = m @ proper.T
        inside = np.linalg.norm(np.array([(new @ T).ravel() for T in turns]) @ B, axis=1)
        if one.free:                                     # its square is a sum up to cos(2 angle)
            top = int(inside.argmax())
            fine = np.linspace(-1, 1, 41) * 2 * np.pi / 360 + 2 * np.pi * top / 360
            inside = [np.linalg.norm((new @ about(other.about, v)).ravel() @ B) for v in fine]
        if max(inside) > 1 - 1e-6:
            return True
    return False
