"""Unit cell: Cartesian frame, reciprocal lattice, sin(theta)/lambda."""
from __future__ import annotations

import numpy as np

CELL = ("a", "b", "c", "alpha", "beta", "gamma")


class Cell:
    """Lattice with a along x and b in the xy plane. No 2*pi in the reciprocal lattice."""

    def __init__(self, a, b, c, alpha=90.0, beta=90.0, gamma=90.0):
        self.parameters = tuple(float(v) for v in (a, b, c, alpha, beta, gamma))
        ca, cb, cg = np.cos(np.radians([alpha, beta, gamma]))
        sg = np.sin(np.radians(gamma))
        cz2 = 1 - cb**2 - ((ca - cb * cg) / sg) ** 2
        if cz2 <= 0:
            raise ValueError(f"impossible cell angles {alpha}, {beta}, {gamma}")
        # direct lattice vectors as rows, Angstrom
        self.direct = np.array([[a, 0, 0], [b * cg, b * sg, 0],
                                [c * cb, c * (ca - cb * cg) / sg, c * np.sqrt(cz2)]])
        # reciprocal lattice vectors as rows, 1/Angstrom
        self.reciprocal = np.linalg.inv(self.direct).T
        self.lengths = np.linalg.norm(self.direct, axis=1)
        self.reciprocal_lengths = np.linalg.norm(self.reciprocal, axis=1)
        self.volume = float(abs(np.linalg.det(self.direct)))

    @classmethod
    def from_reciprocal(cls, rows):
        """The cell with these reciprocal vectors, in the Cartesian frame in which they are given
        and not with a along x."""
        direct = np.linalg.inv(rows).T
        lengths = np.linalg.norm(direct, axis=1)
        unit = direct / lengths[:, None]
        cos = np.clip([unit[1] @ unit[2], unit[0] @ unit[2], unit[0] @ unit[1]], -1, 1)
        out = cls(*lengths, *np.degrees(np.arccos(cos)))
        out.direct, out.reciprocal = direct, np.array(rows, float)
        return out

    @property
    def equivalent(self):
        """Six weights: with them U11 U22 U33 U12 U13 U23 add up to the equivalent isotropic U."""
        N = np.linalg.norm(self.reciprocal, axis=1)
        share = np.outer(N, N) * (self.direct @ self.direct.T) / 3
        return np.array([share[0, 0], share[1, 1], share[2, 2], 2 * share[0, 1], 2 * share[0, 2],
                         2 * share[1, 2]])

    def cartesian_q(self, hq):
        """Cartesian h for real-valued indices (|h| = 1/d)."""
        return np.asarray(hq, float) @ self.reciprocal

    def stol(self, hq):
        """sin(theta)/lambda = 1/(2d)."""
        return 0.5 * np.linalg.norm(self.cartesian_q(hq), axis=-1)

    def cartesian_rotation(self, r3):
        """A rotation given on fractional coordinates, as a Cartesian matrix."""
        return self.direct.T @ np.asarray(r3, float) @ np.linalg.inv(self.direct.T)
