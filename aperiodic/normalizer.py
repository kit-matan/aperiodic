"""The other descriptions of a structure in the same cell: the Euclidean normaliser of its group.

A motion x' = R x + t that keeps the lattice turns the operations (W, w) of the group into
(R W R^-1, R w + t - R W R^-1 t). It belongs to the normaliser if these are the same operations,
that is if (1 - W') t = w' - R w up to lattice translations for each of them. In the axes of a
primitive cell these are equations between whole numbers, and the normal form of Smith gives all
their solutions. Two motions that differ by an operation of the group give the same description.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .cell import Cell
from .solve import lattice_rotations
from .supergroups import primitive

NEAR = 2e-3                              # of a cell edge: a translation that counts as the same


def smith(A):
    """(U, d, V): U A V is diagonal with d on it, U and V being whole with determinants +-1."""
    A = np.array(A, dtype=object)
    m, n = A.shape
    U, V = np.eye(m, dtype=object).astype(object), np.eye(n, dtype=object)
    U, V = np.vectorize(int, otypes=[object])(U), np.vectorize(int, otypes=[object])(V)
    d = [0] * n
    for k in range(min(m, n)):
        while True:
            rest = [(abs(A[i, j]), i, j) for i in range(k, m) for j in range(k, n) if A[i, j]]
            if not rest:
                return U, d, V
            _, i, j = min(rest)
            A[[k, i]], U[[k, i]] = A[[i, k]], U[[i, k]]
            A[:, [k, j]], V[:, [k, j]] = A[:, [j, k]], V[:, [j, k]]
            for i in range(k + 1, m):
                if f := A[i, k] // A[k, k]:
                    A[i], U[i] = A[i] - f * A[k], U[i] - f * U[k]
            for j in range(k + 1, n):
                if f := A[k, j] // A[k, k]:
                    A[:, j], V[:, j] = A[:, j] - f * A[:, k], V[:, j] - f * V[:, k]
            if not A[k + 1:, k].any() and not A[k, k + 1:].any():
                break
        d[k] = abs(A[k, k])
        if A[k, k] < 0:
            U[k] = -U[k]
    return U, d, V


@dataclass
class Description:
    """x' = R x + t, in the axes of the structure."""
    R: np.ndarray
    t: np.ndarray
    mirrored: bool = False               # it describes the other enantiomorph

    @property
    def setting(self):
        """(P, p): the new axes, in columns, and the new origin, in the old axes."""
        P = np.linalg.inv(self.R)
        return P, -P @ self.t


class Normalizer:
    """All descriptions of a structure with the group of its operations, in its cell."""

    def __init__(self, group, cell, tolerance=0.003):
        if group.modulated:
            raise ValueError("a modulated structure: only the average one can be described anew")
        ops = group.operations
        one = np.eye(3)
        shifts = [op.v[:3] for op in ops if op.time > 0 and (op.R3 == one).all()]
        self.K = primitive(shifts, cell.direct)              # rows, by the axes of the cell
        back = np.linalg.inv(self.K).T                       # x of the primitive cell = back x
        self.back, axes = back, self.K @ cell.direct
        self.ops = {}
        for op in ops:
            W = np.round(back @ op.R3 @ self.K.T).astype(int)
            w = back @ op.v[:3]
            near = np.round(w * 48) / 48
            self.ops.setdefault((W.tobytes(), op.time), (W, np.where(abs(w - near) < 1e-3, near, w)))
        keys = list(self.ops)
        self.U, self.d, self.V = smith(np.vstack([np.eye(3, dtype=int) - self.ops[k][0]
                                                  for k in keys]))
        self.inverse = np.round(np.linalg.inv(self.V.astype(float)))
        self.keys, self.cell = keys, cell
        self.free = self.K.T @ self.V.astype(float)[:, [k for k in range(3) if not self.d[k]]]
        self.descriptions = self._classes(
            [R[:3, :3].astype(int) for R in lattice_rotations(
                Cell.from_reciprocal(np.linalg.inv(axes).T), tolerance=tolerance)])

    def _translations(self, R):
        """All t for the rotation R that make the group the same; along free axes only 0."""
        back, right = np.round(np.linalg.inv(R)).astype(int), []
        turned = {}
        for (_, time), (W, w) in self.ops.items():
            turned[(R @ W @ back).tobytes(), time] = w
        for key in self.keys:
            if key not in turned:
                return
            right.append(self.ops[key][1] - R @ turned[key])
        c = self.U.astype(float) @ np.concatenate(right)
        rest = c[[k for k in range(len(c)) if k > 2 or not self.d[k]]]
        if abs(rest - np.round(rest)).max(initial=0) > NEAR:
            return
        for n in product(*[range(max(d, 1)) for d in self.d]):
            y = [(c[k] + n[k]) / self.d[k] if self.d[k] else 0.0 for k in range(3)]
            yield self.V.astype(float) @ y

    def _key(self, R, t):
        y = self.inverse @ t
        y = [0 if not d else round(v * 720) % 720 for v, d in zip(y, self.d)]
        return R.tobytes(), tuple(y)

    def _classes(self, rotations):
        out, seen = [], set()
        for R in sorted(rotations, key=lambda R: (np.linalg.det(R) < 0, not (R == np.eye(3)).all(),
                                                  -np.trace(R))):
            for t in self._translations(R) or ():
                if self._key(R, t) in seen:
                    continue
                # the same description, by the plainest motion that leads to it
                members = [(R @ W, R @ w + t) for (_, time), (W, w) in self.ops.items() if time > 0]
                seen.update(self._key(*m) for m in members)
                S, s = min(members, key=self._plainness)
                out.append(Description(np.round(self.K.T @ S @ self.back, 9) + 0.0,
                                       self._near(self.K.T @ s),
                                       all(np.linalg.det(S) < 0 for S, _ in members)))
        return sorted(out, key=lambda d: (d.mirrored, -np.trace(d.R), abs(d.t).sum().round(6),
                                          d.t.round(6).tolist()[::-1]))

    def _near(self, t):
        """t in the cell, without what the lattice or the free origin can take away."""
        cells = np.array(list(product(range(-1, 3), repeat=3))) @ self.K
        t = t % 1.0 if not self.free.size else t
        near = np.round(t * 48) / 48
        t = np.where(abs(t - near) < NEAR, near, t)
        all_ = (t + cells) if not self.free.size else (t + cells) @ self._fixed().T
        all_ = np.round(all_, 9) + 0.0
        inside = all_[((all_ > -1e-6) & (all_ < 1 - 1e-6)).all(axis=1)]
        return min(inside if len(inside) else all_,
                   key=lambda v: (abs(v).sum().round(6), (-v).tolist()))

    def _fixed(self):
        """Takes away what lies along the free axes (a projection along them)."""
        F = self.free
        G = self.cell.direct @ self.cell.direct.T
        return np.eye(3) - F @ np.linalg.inv(F.T @ G @ F) @ F.T @ G

    def _plainness(self, motion):
        R, t = motion
        t = self._near(self.K.T @ t)
        R = self.K.T @ R @ self.back
        return (np.linalg.det(R) < 0, round(-np.trace(R), 6), abs(t).sum().round(6),
                (-R).round(6).ravel().tolist(), t.tolist())

    def __len__(self):
        return sum(not d.mirrored for d in self.descriptions)
