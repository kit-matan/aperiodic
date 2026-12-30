"""Rigid bodies: groups of atoms that move as one, copies of a group, and TLS motion.

Nothing here has parameters of its own. A body is the set of parameter vectors its rules allow,
and `project` takes any vector to one in that set: the best rotation and translation, the best
T, L and S, the best rotation waves. After every shift the atoms are projected; the derivative of
the projection gives the linear relations of the refinement, as it does for site symmetry. So
six of the coordinates of a body stay free, whichever they are, and every atom has an esd.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import gemmi
import numpy as np

from .local import LocalSymmetry

SPECIAL = 1e4              # weight of an atom on a special position in the fit of a body
LEVI = np.zeros((3, 3, 3))
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    LEVI[_i, _j, _k], LEVI[_i, _k, _j] = 1, -1
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))              # the order of U11...U23
# motion alike in all directions: how the 21 numbers of T, L and S follow from T and L, or T alone
ROUND = {"libration": np.eye(21)[:, :9].reshape(21, 3, 3).sum(axis=2)[:, [0, 2]],
         "one": np.eye(21)[:, :3].sum(axis=1)[:, None]}


def superpose(model, target, weights, hand=1):
    """The rotation R (times -1 if hand is -1) and the centres c and d that bring
    (model - c) R^T + d closest to `target`; any leading axes run over many bodies."""
    share = weights / weights.sum()
    c, d = share @ model, share @ target
    H = np.einsum("i,...ia,...ib->...ab", share, target - d[..., None, :],
                  model - c[..., None, :])
    U, _, V = np.linalg.svd(H)
    U[..., :, 2] *= (hand * np.linalg.det(U @ V))[..., None]
    return U @ V, c, d


def cross_matrix(r):
    """A(r) with A w = w x r."""
    return np.einsum("jki,...k->...ij", LEVI, r)


def tls_matrix(r):
    """What multiplies T11 T22 T33 T12 T13 T23, L11..., S11 S12 ... S33 to give the six U of
    atoms at r, in Cartesian axes: (..., atoms, 6, 21). S is <w t>, as in Schomaker & Trueblood."""
    A = cross_matrix(r)
    out = np.zeros(r.shape[:-1] + (6, 21))
    for row, (i, j) in enumerate(PAIRS):
        out[..., row, row] = 1
        for col, (k, m) in enumerate(PAIRS):
            v = A[..., i, k] * A[..., j, m]
            out[..., row, 6 + col] = v if k == m else v + A[..., i, m] * A[..., j, k]
        for k in range(3):
            out[..., row, 12 + 3 * k + j] += A[..., i, k]
            out[..., row, 12 + 3 * k + i] += A[..., j, k]
    return out


def _unpack(v):
    """Six numbers -> symmetric matrix."""
    return v[..., [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]


def _pack(m):
    return np.stack([m[..., i, j] for i, j in PAIRS], axis=-1)


def dihedral(X):
    """The torsion angle, in radians, of four atoms (..., 4, 3)."""
    a, b, c = (X[..., i + 1, :] - X[..., i, :] for i in range(3))
    m, n = np.cross(a, b), np.cross(b, c)
    return np.arctan2((np.cross(m, n) * b).sum(-1) / np.linalg.norm(b, axis=-1), (m * n).sum(-1))


@dataclass
class Hinge:
    """A bond about which a part of a body turns."""
    ends: list            # an atom next to the bond, the two of the bond, one next to it
    side: np.ndarray      # the atoms that turn


def hinges(X, elements, wanted, where="rigid body"):
    """The hinges of a molecule at Cartesian X: for the bonds `wanted`, or 'all'."""
    radii = np.array([gemmi.Element(re.match("[A-Za-z]+", e)[0]).covalent_r for e in elements])
    far = np.linalg.norm(X[:, None] - X[None], axis=2)
    bonded = (far < radii[:, None] + radii + .3) & ~np.eye(len(X), dtype=bool)

    def reached(a, b):
        """The atoms on the side of b when the bond a-b is cut."""
        seen, new = {b}, [b]
        while new:
            i = new.pop()
            for j in np.flatnonzero(bonded[i]):
                if j not in seen and {i, j} != {a, b}:
                    seen.add(int(j))
                    new.append(int(j))
        return seen

    out = []
    for a, b in np.argwhere(np.triu(bonded)).tolist() if wanted == "all" else wanted:
        name = f"{where}: the bond between atoms {a + 1} and {b + 1}"
        if not bonded[a, b]:
            raise ValueError(f"{name} is {far[a, b]:.2f} A long, so it is none")
        side, before, after = reached(a, b), bonded[a].copy(), bonded[b].copy()
        before[b] = after[a] = False
        if a in side or not before.any() or not after.any():
            if wanted == "all":
                continue
            raise ValueError(f"{name} " + ("is in a ring" if a in side else
                                           "has no atoms on one of its sides"))
        out.append(Hinge([int(np.argmax(before)), a, b, int(np.argmax(after))],
                         np.array(sorted(side - {b}))))
    if not out:
        raise ValueError(f"{where}: no bond can turn")
    return out


def fold(X, hinged, angles):
    """X (atoms, 3) with each hinge turned by its angle, in radians: (many, atoms, 3)."""
    out = np.repeat(X[None], len(angles), axis=0)
    for h, angle in zip(hinged, angles.T):
        a, b = out[:, h.ends[1]], out[:, h.ends[2]]
        axis = ((b - a) / np.linalg.norm(b - a, axis=1)[:, None])[:, None]
        r = out[:, h.side] - a[:, None]
        c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
        out[:, h.side] = a[:, None] + c * r + s * np.cross(axis, r) \
            + (1 - c) * (r * axis).sum(-1, keepdims=True) * axis
    return out


class Rigid:
    """`atoms` form a body; every list in `copies` names, in the same order, the atoms of another
    body of the same shape, turned, shifted and perhaps mirrored.

    shape   'fixed': the bodies keep the shape they have now; 'free' (the default with copies):
            the shape is refined, and is the same in all; or the shape itself, Cartesian
            coordinates in Angstrom, one row for each atom
    torsions   with a fixed shape: the bonds, as pairs of atoms of the first body, about which the
            body can turn, each body for itself; or 'all', every bond outside rings that has
            atoms on both sides
    U       'free' (the default), 'same': the copies have the U of the first body, turned with
            it; 'tls': the U of every body follow from its own T, L and S; 'libration': from one
            number for T and one for L, alike in all directions; 'one': one isotropic U
    size    with a fixed shape: 'held', or 'free' to let each body grow and shrink as a whole
    motion  which bodies share their U or T, L and S, turned with the body, as numbers from 1:
            [1, 2, 1, 2] for a third like the first and a fourth like the second. By default all
            bodies are alike with 'same', and none with 'tls'
    occ     'same': the occupancies within a body keep their ratios
    symmetry   the point group of the shape, such as 'mmm' or '-5m', or 'highest'; {group: 2, maps:
            {C1: C4}} if there is a choice of axes. The axes are found from the atoms. With
            'U: same' equivalent atoms of a body also have the same U, turned
    within  how far, in Angstrom (rms), the atoms may lie from the shape at the start: more than
            0.9 mostly means that they are in the wrong order
    waves   'body' (the default): the displacement waves move each body as a whole; 'free': each
            atom has its own
    """

    def __init__(self, structure, atoms, copies=(), shape=None, U="free", occ="free",
                 motion=None, size="held", waves="body", symmetry=None, torsions=(),
                 within=.9):
        self.structure = st = structure
        copies = [list(c) for c in copies]
        self.where = f"rigid body {', '.join(map(str, atoms))}"
        labels = {a.label: i for i, a in enumerate(st.atoms)}
        bodies = [list(atoms), *copies]
        for name in (n for b in bodies for n in b):
            if name not in labels:
                raise ValueError(f"{self.where}: no atom '{name}'")
        if any(len(b) != len(atoms) for b in bodies) or len(atoms) < 2:
            raise ValueError(f"{self.where}: a body has at least two atoms, and its copies as many")
        self.bodies = np.array([[labels[n] for n in b] for b in bodies])
        self.atoms = [int(i) for i in self.bodies.ravel()]
        if len(set(self.atoms)) < len(self.atoms):
            raise ValueError(f"{self.where}: an atom is named twice")
        st.alone(self.atoms, self.where)
        given = shape if shape is not None and not isinstance(shape, str) else None
        shape = "fixed" if given is not None else shape or (
            "free" if copies or symmetry else "fixed")
        if shape not in ("fixed", "free") or U not in ("free", "same", "tls", *ROUND) \
                or occ not in ("free", "same"):
            raise ValueError(f"{self.where}: shape is fixed, free or a list of coordinates; U is "
                             "free, same, tls, libration or one; occ is free or same")
        if torsions and (shape != "fixed" or size == "free" or symmetry):
            raise ValueError(f"{self.where}: torsions belong to a fixed shape, without symmetry "
                             "and with a size that is held")
        if size not in ("held", "free") or size == "free" and shape != "fixed":
            raise ValueError(f"{self.where}: size is held or free, and belongs to a fixed shape")
        if waves not in ("body", "free"):
            raise ValueError(f"{self.where}: waves is body or free")
        self.grows, self.loose = size == "free", waves == "free"
        if U == "same" and not copies and not symmetry:
            raise ValueError(f"{self.where}: 'U: same' needs copies or a symmetry")
        n = len(bodies)
        self.motion = list(motion) if motion is not None else \
            [1] * n if U == "same" else list(range(1, n + 1))
        if len(self.motion) != n or not set(self.motion) <= set(range(1, n + 1)) \
                or motion is not None and U == "free":
            raise ValueError(f"{self.where}: 'motion' needs a U that is not free, and a number "
                             "for each body")
        if torsions and (U == "same" or U == "tls" and len(set(self.motion)) < n):
            raise ValueError(f"{self.where}: bodies whose bonds turn cannot share anisotropic "
                             "motion; use 'U: libration' or 'U: one'")
        self.leader = [self.motion.index(m) for m in self.motion]
        if shape == "free" and U == "free" and occ == "free" and not copies \
                and not symmetry and not any(len(st.atoms[i].disp) for i in self.bodies[0]):
            raise ValueError(f"{self.where}: nothing is held")
        self.fixed, self.U, self.occ = shape == "fixed", U, occ == "same"
        members = [st.atoms[i] for i in self.atoms]
        self._prepare(members)
        self._index(members)
        self.weights = np.where([[len(st.stabilisers[i]) > 1 for i in b] for b in self.bodies],
                                SPECIAL, 1.0)
        X = self._gather()[None][:, self.x][0] @ self.basis()[0].direct
        self.reference = X[0]
        if given is not None:
            self.reference = np.array(given, float)
            if self.reference.shape != X[0].shape:
                raise ValueError(f"{self.where}: the shape needs three numbers for each atom")
        self.local = self._local(symmetry, bodies[0]) if symmetry else None
        self.hinges = hinges(self.reference, [a.element for a in members[:len(atoms)]],
                             torsions if torsions == "all" else self._pairs(torsions, atoms),
                             self.where) if torsions else []
        width = np.linalg.svd(self.reference - self.reference.mean(0), compute_uv=False)
        if U != "free" and not (len(atoms) > 2 and width[1] > 1e-3 * width[0]):
            raise ValueError(f"{self.where}: the atoms are in line, so their U cannot be tied")
        self.hands = np.ones(len(self.bodies))
        for k, target in enumerate(X):
            away = []
            for hand in (1, -1):
                Y, _ = self._fitted(target[None], self.weights[k], hand)
                away.append(np.sqrt(((Y[0] - target)**2).sum(axis=1).mean()))
            # a body and its own given shape have the same hand unless it does not fit at all
            self.hands[k] = 1 if away[0] <= away[1] + 1e-3 else -1
            if min(away) > within:
                raise ValueError(f"{self.where}: body {k + 1} is {min(away):.2f} A (rms) away "
                                 "from the shape; are its atoms in the right order?")
        # the turned U of an atom is averaged over its site symmetry
        self.sites = [(self.u[k, j], st.site_projector(i)[4:10, 4:10])
                      for k, b in enumerate(self.bodies) for j, i in enumerate(b)
                      if len(st.stabilisers[i]) > 1 and not self.isotropic[k, j]]
        occ = self._gather()[self.o]
        if self.occ and (occ <= 0).any():
            raise ValueError(f"{self.where}: 'occ: same' needs occupancies above zero")
        self.ratio = occ / occ[:, :1] if self.occ else None

    def _local(self, symmetry, labels):
        """The local symmetry; the reference then has it, about its centre."""
        spec = dict(symmetry) if isinstance(symmetry, dict) else {"group": symmetry}
        if set(spec) - {"group", "maps", "tolerance"} or "group" not in spec:
            raise ValueError(f"{self.where}: symmetry is a point group, or has group, maps and "
                             "tolerance")
        maps = {}
        for a, b in (spec.get("maps") or {}).items():
            if a not in labels or b not in labels:
                raise ValueError(f"{self.where}: symmetry maps {a} to {b}, which are not both in "
                                 "the body")
            maps[labels.index(a)] = labels.index(b)
        atoms = [self.structure.atoms[i] for i in self.bodies[0]]
        try:
            local = LocalSymmetry(self.reference, [a.element for a in atoms], spec["group"], maps,
                                  **({"tolerance": float(spec["tolerance"])}
                                     if "tolerance" in spec else {}))
        except ValueError as e:
            raise ValueError(f"{self.where}: {e}") from None
        self.reference = local.ideal
        orbit = local.orbits
        for k in range(len(self.bodies)):        # equivalent atoms count alike
            self.weights[k] = [self.weights[k][orbit == o].max() for o in orbit]
        if self.U == "same" and any(len(set(self.isotropic[0][orbit == o])) > 1 for o in orbit):
            raise ValueError(f"{self.where}: equivalent atoms need the same kind of U")
        return local

    def _pairs(self, torsions, labels):
        if isinstance(torsions, str) or any(
                isinstance(t, str) or len(t) != 2 or not set(t) <= set(labels) for t in torsions):
            raise ValueError(f"{self.where}: torsions is all, or a list of bonds between two atoms "
                             "of the first body, as [C1, C2]")
        return [tuple(labels.index(name) for name in t) for t in torsions]

    def _prepare(self, members):
        n = 0 if self.loose else max(len(a.disp) for a in members)
        for a in members:
            if a.crenel is not None:
                raise ValueError(f"{self.where}: {a.label} has a crenel; that is not supported")
            if self.U != "free" and (len(a.U_mod) or len(a.anharmonic)):
                raise ValueError(f"{self.where}: {a.label} has a modulated or anharmonic U, "
                                 "which cannot be tied")
            if len(a.disp) < n:
                a.disp = np.concatenate([a.disp, np.zeros((n - len(a.disp), 2, 3))])
                a.names = a._names()
        self.waves = n
        if self.U != "free":
            for column in np.reshape(members, self.bodies.shape).T:
                if len({a.isotropic for a in column}) > 1:
                    raise ValueError(f"{self.where}: {column[0].label} and its copies need the "
                                     "same kind of U")

    def _index(self, members):
        """Where the coordinates and the rest are among the parameters of all members."""
        starts = np.cumsum([0] + [len(a.names) for a in members])
        self.size = int(starts[-1])
        shape = self.bodies.shape
        at = starts[:-1].reshape(shape)
        self.o, self.x = at, at[..., None] + 1 + np.arange(3)
        self.isotropic = np.reshape([a.isotropic for a in members], shape)
        # an isotropic atom has its one U in all three diagonal places
        diagonal = np.array([0, 0, 0, -1, -1, -1])
        self.u = at[..., None] + 4 + np.where(self.isotropic[..., None], diagonal, np.arange(6))
        first = [a.names.index("xs1") if self.waves else 0 for a in members]
        self.d = (at + np.reshape(first, shape))[..., None, None, None] \
            + np.arange(6 * self.waves).reshape(self.waves, 2, 3)

    def basis(self, *given):
        """The cell and q of the subsystem that the bodies belong to."""
        return self.structure.basis(self.structure.atoms[self.atoms[0]], *given)

    def _gather(self):
        return np.concatenate([self.structure.atoms[i].get() for i in self.atoms])

    @property
    def tied(self):
        """The columns, among the parameters of the members, that the projection may change."""
        out = [self.x.ravel()]
        if self.U != "free":
            out += [np.unique(np.where(self.isotropic[..., None], self.u[..., :1], self.u))]
        if self.waves:
            out += [self.d.ravel()]
        if self.occ:
            out += [self.o.ravel()]
        return np.concatenate(out)

    # The projection -------------------------------------------------------------------
    def _fitted(self, target, weights, hand):
        """The fixed shape, its bonds turned, where it is closest to each of `target` (many,
        atoms, 3), and its rotations."""
        n = len(self.hinges)
        if not n:
            R, c, d = superpose(self.reference, target, weights, hand)
            return (self.reference - c) @ np.swapaxes(R, 1, 2) + d[:, None], R
        angles = np.zeros((len(target), n))
        for j, h in enumerate(self.hinges):          # what the atoms next to the bond say
            angles[:, j] = hand * dihedral(target[:, h.ends]) - dihedral(self.reference[h.ends])
        for _ in range(60):
            model = fold(self.reference, self.hinges, angles)
            R, c, d = superpose(model, target, weights, hand)
            out = (model - c[..., None, :]) @ np.swapaxes(R, 1, 2) + d[:, None]
            slopes = np.zeros(out.shape + (n + 6,))
            for j, h in enumerate(self.hinges):
                a, b = out[:, h.ends[1]], out[:, h.ends[2]]
                axis = hand * (b - a) / np.linalg.norm(b - a, axis=1)[:, None]
                slopes[..., j][:, h.side] = np.cross(axis[:, None], out[:, h.side] - a[:, None])
            slopes[..., n:n + 3] = cross_matrix(out - d[:, None])
            slopes[..., n + 3:] = np.eye(3)
            weighted = slopes * weights[:, None, None]
            A = np.einsum("mixp,mixq->mpq", weighted, slopes)
            g = np.einsum("mixp,mix->mp", weighted, target - out)
            step = np.linalg.solve(A, g[..., None])[:, :n, 0]
            if abs(step).max() < 1e-13:
                break
            angles += step * np.minimum(
                1, .5 / np.maximum(abs(step).max(axis=1), 1e-300))[:, None]
        return out, R

    def _poses(self, X):
        """(positions, rotations from the first body to each) for Cartesian X (many, bodies,
        atoms, 3)."""
        out, turns = np.empty_like(X), []
        for k in range(X.shape[1]):
            if k == 0 and not self.fixed:
                if self.local is None:
                    out[:, 0] = X[:, 0]
                    turns.append(np.broadcast_to(np.eye(3), (len(X), 3, 3)))
                    continue
                R, c, d = superpose(self.reference, X[:, 0], self.weights[0], self.hands[0])
                shape = self.local.symmetrise((X[:, 0] - d[:, None]) @ R)
                out[:, 0] = shape @ np.swapaxes(R, 1, 2) + d[:, None]
                turns.append(R)
                continue
            if self.fixed and not self.grows:
                out[:, k], R = self._fitted(X[:, k], self.weights[k], self.hands[k])
                turns.append(R)
                continue
            model = self.reference if self.fixed else out[:, 0]
            R, c, d = superpose(model, X[:, k], self.weights[k], self.hands[k])
            turned = (model - c[..., None, :]) @ np.swapaxes(R, 1, 2)
            if self.grows:
                w = self.weights[k][:, None]
                turned = turned * ((w * turned * (X[:, k] - d[:, None])).sum((1, 2))
                                   / (w * turned**2).sum((1, 2)))[:, None, None]
            out[:, k] = turned + d[:, None]
            turns.append(R)
        first = np.swapaxes(turns[0], 1, 2)
        if self.local is not None and not self.fixed:      # the copies were turned from the first
            turns[1:] = [R @ turns[0] for R in turns[1:]]
        self._own = turns[0]                               # from the reference to the first body
        return out, np.stack([R @ first for R in turns], axis=1)

    def _cartesian_u(self, P, cell):
        """U of all atoms in Cartesian axes, an isotropic one as a multiple of the unit matrix."""
        S = cell.direct * cell.reciprocal_lengths[:, None]
        M = np.swapaxes(S, 0, 1) @ _unpack(P[:, self.u]) @ S
        iso = P[:, self.u[..., 0]][..., None, None] * np.eye(3)
        return np.where(self.isotropic[..., None, None], iso, M)

    def project(self, P, cell, q):
        """The nearest allowed parameters to each row of P."""
        P, out = np.atleast_2d(P), np.array(np.atleast_2d(P))
        D, back = cell.direct, np.linalg.inv(cell.direct)
        X, turns = self._poses(P[:, self.x] @ D)
        out[:, self.x] = X @ back
        r = X - X.mean(axis=2, keepdims=True)
        if self.U != "free":
            M = self._cartesian_u(P, cell)
            if self.U in ROUND:
                M = self._from_tls(self._fit_tls(M, r)[:, self.leader], r)
            elif self.U == "tls":
                M = self._from_tls(self._fit_tls(M, r), r)
            elif self.local is not None:
                R = turns @ self._own[:, None]
                R = R[:, :, None]
                M = R @ self.local.symmetrise_u(np.swapaxes(R, 3, 4) @ M @ R) @ np.swapaxes(R, 3, 4)
            if self.U not in ROUND:
                R = (turns @ np.swapaxes(turns[:, self.leader], 2, 3))[:, :, None]
                M = R @ M[:, self.leader] @ np.swapaxes(R, 3, 4)
            back_u = np.linalg.inv(cell.direct * cell.reciprocal_lengths[:, None])
            aniso = _pack(np.swapaxes(back_u, 0, 1) @ M @ back_u)
            yes = self.isotropic
            out[:, self.u[~yes]] = aniso[:, ~yes]
            out[:, self.u[yes][:, 0]] = np.trace(M[:, yes], axis1=2, axis2=3) / 3
            for columns, average in self.sites:
                out[:, columns] = out[:, columns] @ average.T
        if self.waves:
            out[:, self.d] = self._waves(P[:, self.d] @ D, r, out[:, self.x], q) @ back
        if self.occ:
            out[:, self.o] = P[:, self.o[:, :1]] * self.ratio
        return out

    def _rows(self, r):
        """tls_matrix with one row, the mean of the diagonal, for an isotropic atom."""
        A = tls_matrix(r)                                     # (many, bodies, atoms, 6, 21)
        yes = self.isotropic
        A[:, yes, 0] = A[:, yes, :3].mean(axis=2)
        A[:, yes, 1:] = 0
        return A

    def _fit_tls(self, M, r):
        """T, L and S of every body: (many, bodies, 21)."""
        A, b = self._rows(r), _pack(M)
        b[:, self.isotropic, 1:] = 0
        shape = A.shape[:2]
        # U12 counts twice, as U12 and U21: the same fit whatever way the axes point
        w = np.sqrt([1, 1, 1, 2, 2, 2])
        A, b = (A * w[:, None]).reshape(*shape, -1, 21), (b * w).reshape(*shape, -1)
        scale = np.r_[np.ones(6), np.full(6, .1), np.full(9, .3)]        # sizes alike, for rcond
        if self.U in ROUND:
            alike = scale[:, None] * ROUND[self.U]
            return (alike @ np.linalg.pinv(A @ alike, rcond=1e-7) @ b[..., None])[..., 0]
        return scale * (np.linalg.pinv(A * scale, rcond=1e-7) @ b[..., None])[..., 0]

    def _from_tls(self, tls, r):
        U = np.einsum("...auk,...k->...au", tls_matrix(r), tls)
        return _unpack(U)

    def _waves(self, u, r, x, q):
        """Displacement waves of a body as a whole: u = t + w x r at every phase of its centre."""
        # x4 from the centre to an atom
        phase = (x - x.mean(axis=2, keepdims=True)) @ np.atleast_2d(q).T
        waves = self.structure.group.harmonics(self.waves)
        G = np.concatenate([np.broadcast_to(np.eye(3), r.shape + (3,)), cross_matrix(r)], axis=-1)
        G = G.reshape(*r.shape[:2], -1, 6)
        H = G @ np.linalg.pinv(G, rcond=1e-7)
        out = np.empty_like(u)
        for n in range(self.waves):
            turn = np.exp(2j * np.pi * phase @ waves[n])[..., None]
            z = (u[..., n, 1, :] - 1j * u[..., n, 0, :]) * turn     # c - i s
            z = (H @ z.reshape(*r.shape[:2], -1, 1)).reshape(z.shape) / turn
            out[..., n, 1, :], out[..., n, 0, :] = z.real, -z.imag
        return out

    # For Structure ---------------------------------------------------------------------
    def place(self, tolerance=1e-4):
        """Put the atoms where the rules, and their sites, want them."""
        st = self.structure
        special = [i for i in self.atoms if len(st.stabilisers[i]) > 1]
        p = self._gather()
        for _ in range(50):
            new = self.project(p, *self.basis())[0]
            self._scatter(new)
            for i in special:
                st.symmetrise(i)
            now = self._gather()
            gap = abs(now - new).max()
            if gap < 1e-10:
                return
            p = now
        if gap > tolerance:
            raise ValueError(f"{self.where}: the atoms cannot keep their shape and their special "
                             "positions")

    def _scatter(self, p):
        i = 0
        for k in self.atoms:
            a = self.structure.atoms[k]
            a.set(p[i:i + len(a.names)])
            i += len(a.names)

    def _columns(self, starts):
        """Where the parameters of the members are among those of the structure."""
        return np.concatenate([np.arange(starts[i], starts[i + 1]) for i in self.atoms])

    def vibrating(self, starts):
        """The columns of the U that follow from T, L and S, and with them from the coordinates."""
        if self.U in ("free", "same"):
            return []
        return self._columns(starts)[np.unique(
            np.where(self.isotropic[..., None], self.u[..., :1], self.u))]

    def relations(self, starts):
        """Rows r with r . shift = 0 over the cell, q and the parameters of the structure, atom i
        starting at column starts[i]."""
        st = self.structure
        p, tied, h = self._gather(), self.tied, 1e-5
        cell, q = self.basis()
        columns = self._columns(starts)
        steps = np.zeros((len(tied), len(p)))
        steps[np.arange(len(tied)), tied] = h

        def difference(P, cell, q):
            return self.project(P, cell, q)[:, tied]
        J = np.zeros((len(tied), starts[-1]))
        J[:, columns[tied]] = np.eye(len(tied)) - (difference(p + steps, cell, q)
                                                   - difference(p - steps, cell, q)).T / 2 / h
        rank = np.linalg.svd(J[:, columns[tied]])
        keep = rank[0][:, rank[1] > .5].T
        J[:, :st.lead] = -st.basis_slopes(st.atoms[self.atoms[0]],
                                          lambda cell, q: difference(p, cell, q)[0], (h, h))
        rows = keep @ J
        rows[abs(rows) < 1e-10] = 0
        return rows

    def report(self):
        """Lines that say how each copy is turned, and the T, L and S of each body."""
        st, cell = self.structure, self.basis()[0]
        P = self._gather()[None]
        X, turns = self._poses(P[:, self.x] @ cell.direct)
        lines = []
        name = [st.atoms[b[0]].label for b in self.bodies]
        for k in range(1, len(self.bodies)):
            R = turns[0, k] * self.hands[k] * self.hands[0]
            angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
            value, vector = np.linalg.eig(R)
            axis = np.real(vector[:, np.argmin(abs(value - 1))])
            if axis @ np.einsum("ijk,jk", LEVI, R) > 0:
                axis = -axis
            axis = axis @ np.linalg.inv(cell.direct)
            axis = axis / max(abs(axis))
            lines.append(f"{name[k]}...: the body {name[0]}..."
                         + (" inverted and" if self.hands[k] * self.hands[0] < 0 else "")
                         + f" turned by {angle:.2f} degrees about "
                         f"[{', '.join(f'{v:.3f}' for v in axis)}]")
        for k, b in enumerate(self.bodies):
            for h in self.hinges:
                chain = [st.atoms[b[e]].label for e in h.ends]
                lines.append(f"{name[k]}...: turns about {chain[1]}-{chain[2]}, torsion angle "
                             f"{'-'.join(chain)} {np.degrees(dihedral(X[0, k, h.ends])):.2f} "
                             "degrees")
        if self.U in ("tls", *ROUND):
            r = X - X.mean(axis=2, keepdims=True)
            for k, tls in enumerate(self._fit_tls(self._cartesian_u(P, cell), r)[0]):
                if self.leader[k] != k:
                    continue
                if self.U in ROUND:
                    lines.append(f"{name[k]}...: " + (
                        f"T {tls[0]:.4f} A^2, L {tls[6] * 180**2 / np.pi**2:.2f} degrees^2, in all "
                        "directions" if self.U == "libration" else f"U {tls[0]:.4f} A^2"))
                    continue
                T, L = (np.linalg.eigvalsh(_unpack(tls[s:s + 6])) for s in (0, 6))
                lines.append(f"{name[k]}...: T {', '.join(f'{v:.4f}' for v in T)} A^2, "
                             f"L {', '.join(f'{v * 180**2 / np.pi**2:.2f}' for v in L)} degrees^2 "
                             "(principal values, at the centre of the atoms)")
        return lines
