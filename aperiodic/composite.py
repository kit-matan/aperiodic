"""Composite crystals: subsystems with lattices of their own in one superspace.

The reciprocal vectors a*, b*, c* and q (one or several) of the crystal are common to all
subsystems. The matrix W of a subsystem gives its own a*, b*, c* and q in terms of them, one in each row, as in
the CIF dictionary for modulated structures. Then

    indices       H = H' W           symmetry      R' = W R W^-1,  v' = W v
    superspace    x' = W x           amplitude     F = sum over subsystems of F'(H') V / V'

with primes for what refers to the subsystem, V the volumes of the cells and F for one cell of
the common basis. In its own terms a subsystem is an ordinary modulated structure, so the
parameters of an atom (x, U, the waves) are those of its own subsystem.

A phase t of the crystal moves the section through superspace, and with it a subsystem whose
lattice contains q: a point x' of superspace lies at x'[:3] - W[:3, 3:] t in physical space, and
the phase of the subsystem's own modulation is t' = (W[3:, 3:] - q' W[:3, 3:]) t.
"""
from __future__ import annotations

import copy
from functools import cached_property

import numpy as np

from .cell import Cell
from .symmetry import Operation


def matrix(rows, size=4):
    """W as an array of whole numbers with determinant +1 or -1."""
    W = np.array(rows, float)
    if W.shape != (size, size) or (W != np.round(W)).any() or abs(round(np.linalg.det(W))) != 1:
        raise ValueError(f"the matrix W of a subsystem has {size} rows of {size} whole numbers "
                         "and the determinant 1 or -1")
    return W.astype(int)


class Subsystem:
    """The cell and the symmetry in which the atoms of one subsystem are described."""

    def __init__(self, cell, group, W=None):
        self.common = W is None or (W == np.eye(len(W), dtype=int)).all()
        self.W = np.eye(group.dimension, dtype=int) if self.common else W
        self.cell, self.group = cell, group
        self.share = 1.0                         # V / V'
        self.slide, self.rate = np.zeros((3, group.d)), np.eye(group.d)
        if self.common:
            return
        self.inverse = np.round(np.linalg.inv(W)).astype(int)
        basis = W[:, :3] + W[:, 3:] @ group.vectors        # in units of a*, b*, c*
        self.share = float(abs(np.linalg.det(basis[:3])))
        if self.share < 1e-6:
            raise ValueError("W gives a subsystem whose a*, b* and c* lie in a plane")
        self.cell = Cell.from_reciprocal(basis[:3] @ cell.reciprocal)
        q = basis[3:] @ np.linalg.inv(basis[:3])
        self.slide = W[:3, 3:].astype(float)
        self.rate = W[3:, 3:] - q @ self.slide
        self.q = q if group.d > 1 else q[0]
        self._common_group = group
        del self.group

    @cached_property
    def group(self):
        out = copy.copy(self._common_group)
        out.q = self.q
        out.operations = []
        for op in self._common_group.operations:
            R = self.W @ op.R @ self.inverse
            if R[:3, 3:].any():
                raise ValueError(f"{op} does not turn a subsystem into itself")
            out.operations.append(Operation(R, self.W @ op.v, op.time))
        out._check()
        if out.commensurate:                     # the section t0 of the crystal, in its own terms
            out._rational()
            out._lock_in(self.rate @ np.atleast_1d(self._common_group.t0), None)
        return out

    def own(self, H):
        """The indices of reflections in this subsystem."""
        return H if self.common else H @ self.inverse

    def own_phase(self, t):
        """t' for the phases t; with several modulation vectors they are along the last axis."""
        return t * self.rate[0, 0] if self._single else t @ self.rate.T

    def common_phase(self, t):
        """The phases t at which the subsystem has the phases t' of its own."""
        return t / self.rate[0, 0] if self._single else t @ np.linalg.inv(self.rate).T

    def internal(self, x, t):
        """x4', x5' ... of the points of physical space that are at x in this subsystem."""
        return x @ self.group.q.T + self.own_phase(t)

    def moved(self, t):
        """How far the section has slid along the lattice of the subsystem at the phases t."""
        return np.multiply.outer(t, self.slide[:, 0]) if self._single else t @ self.slide.T

    def physical(self, x, t):
        """The fractional coordinates, in this subsystem, of the points of superspace with the
        first three coordinates x."""
        return x if self.common else x - self.moved(t)

    @property
    def _single(self):
        return len(self.rate) == 1


def kinds(structure, H):
    """'main' if a reflection has no satellite index in any subsystem, 'subsystem 1' ... if it is a
    main reflection of that one alone, 'satellites' if it is of none."""
    H = structure.group.whole(H).astype(int)
    main = np.array([(frame.own(H)[:, 3:] == 0).all(axis=1) for frame in structure.frames])
    out = np.array([f"subsystem {k + 1}" for k in main.argmax(axis=0)], dtype=object)
    out[main.sum(axis=0) == 0] = "satellites"
    out[main.sum(axis=0) > 1] = "main"
    return out
