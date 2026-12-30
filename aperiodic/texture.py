"""Texture: how the crystallites of a sample are oriented, by spherical harmonics.

The density of the planes h that face the direction y of the sample, over that of a sample without
texture, is

    A(h, y) = 1 + sum_l 4 pi / (2 l + 1) sum_mn C_l^mn K_l^m(h) k_l^n(y),       l = 2, 4, 6 ...

(Bunge, Texture Analysis in Materials Science, 1982). K are the combinations of real spherical
harmonics that have the symmetry of the crystal, k those with that of the sample, and both are
normalised on the sphere. Diffraction sees the even orders only. The C are those of the
distribution of the orientations as well,

    f(g) = 1 + sum C_l^mn T_l^mn(g),       J = <f^2> = 1 + sum C^2 / (2 l + 1),

where J is the texture index: 1 without texture. Direction y is that of the diffraction vector in
axes that turn with the sample, see `directions`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SYMMETRIES = {"cylindrical": "fibre or wire: any turn about z", "2/m": "a twofold axis along z",
              "mmm": "a rolled sheet: twofold axes along x, y and z", "none": "none but the centre"}
KEYS = {"symmetry", "order", "terms", "positive"}
ANGLES = ("azimuth", "omega", "chi", "phi")


def harmonics(v, order):
    """Real spherical harmonics of the unit vectors v for l = 0 ... order: a list of (n, 2 l + 1)
    arrays, their columns m = 0, then cos and sin of phi, 2 phi, 3 phi ..."""
    x, y, z = np.asarray(v, float).T
    # sin(theta)^m cos(m phi) and sin(m phi) by powers of x + i y; the rest is a polynomial in z
    turn, out = np.ones(len(z), complex), [np.empty((len(z), 2 * l + 1)) for l in range(order + 1)]
    first = np.full(len(z), np.sqrt(1 / (4 * np.pi)))
    for m in range(order + 1):
        if m:
            turn = turn * (x + 1j * y)
            first = first * np.sqrt((2 * m + 1) / (2 * m))
        low, high = np.zeros(len(z)), first
        for l in range(m, order + 1):
            if l > m:
                a = np.sqrt((4 * l * l - 1) / (l * l - m * m))
                b = np.sqrt(((l - 1)**2 - m * m) / (4 * (l - 1)**2 - 1))
                low, high = high, a * (z * high - b * low)
            if m:
                out[l][:, 2 * m - 1] = np.sqrt(2) * high * turn.real
                out[l][:, 2 * m] = np.sqrt(2) * high * turn.imag
            else:
                out[l][:, 0] = high
    return out


def of_crystal(rotations, order):
    """For l = 2, 4 ... order the combinations of `harmonics` that these rotations (Cartesian,
    each a matrix) leave as they are: (functions, 2 l + 1), orthonormal, low m first."""
    v = np.random.default_rng(1).normal(size=(4 * order + 8, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    here = harmonics(v, order)
    there = [harmonics(v @ R, order) for R in rotations]
    out = {}
    for l in range(2, order + 1, 2):
        P = np.linalg.lstsq(here[l], np.mean([t[l] for t in there], axis=0), rcond=None)[0]
        count = int(round(np.trace(P)))
        rows, left = [], (P + P.T) / 2
        for m in range(2 * l + 1):              # what the symmetry makes of each function
            if len(rows) < count and left[m] @ left[m] > 1e-9:
                row = left[m] / np.linalg.norm(left[m])
                rows.append(np.where(abs(row) > 1e-12, row, 0.0))
                left = left - np.outer(left @ row, row)
        out[l] = np.array(rows).reshape(-1, 2 * l + 1)
    return out


def of_sample(symmetry, l):
    """The columns of `harmonics` that the symmetry of the sample allows."""
    if symmetry == "cylindrical":
        return [0]
    if symmetry == "none":
        return list(range(2 * l + 1))
    return [0] + [k for m in range(2, l + 1, 2)
                  for k in ((2 * m - 1, 2 * m) if symmetry == "2/m" else (2 * m - 1,))]


@dataclass
class Texture:
    """The coefficients for one phase. `mark` begins the names of its parameters: odf4_1 is the
    first function of the crystal of order 4, odf4_1_2 that with the second of the sample."""
    symmetry: str = "cylindrical"
    order: int = 4
    terms: dict = field(default_factory=dict)
    mark: str = "odf"
    positive: float | bool = False       # hold densities below zero back, with this esd (0.05)
    crystal: dict = field(default=None, repr=False)

    def __post_init__(self):
        if self.symmetry not in SYMMETRIES:
            raise ValueError(f"texture: the symmetry of the sample is {', '.join(SYMMETRIES)}")
        if self.order != int(self.order) or not 2 <= self.order <= 34 or self.order % 2:
            raise ValueError("texture: the order is an even number from 2 to 34")
        self.order, self.terms = int(self.order), dict(self.terms or {})
        if self.positive is True:
            self.positive = 0.05
        if self.positive and not self.positive > 0:
            raise ValueError("texture: positive is true, or an esd in multiples of a random "
                             "distribution")

    @classmethod
    def read(cls, block, mark="odf"):
        if not isinstance(block, dict) or set(block) - KEYS or "order" not in block:
            raise ValueError("texture: a block with 'order', and 'symmetry', 'terms' and "
                             "'positive' if wanted")
        if mark == "po" and "symmetry" in block:
            raise ValueError("texture: that of one pattern alone has no symmetry of the sample")
        return cls(mark=mark, **block)

    def settle(self, structure, name=""):
        """Find the functions for the crystal, and every term of them."""
        cell, group = structure.cell, structure.group
        to = np.linalg.inv(cell.reciprocal)
        turns = [to @ R[:3, :3] @ cell.reciprocal for R in group.laue_rotations()]
        if max(abs(R @ R.T - np.eye(3)).max() for R in turns) > 1e-4:
            raise ValueError(f"{name}: texture needs a cell with the symmetry of the group")
        self.crystal = of_crystal(turns, self.order)
        names = [f"{self.mark}{l}_{i}" + ("" if self.symmetry == "cylindrical" else f"_{j}")
                 for l, i, j in self._each()]
        if set(self.terms) - set(names):
            raise ValueError(f"{name}: the terms of this texture are {', '.join(names)}, not "
                             + ", ".join(sorted(set(self.terms) - set(names))))
        self.terms = {n: float(self.terms.get(n, 0.0)) for n in names}

    def _each(self):
        for l, rows in self.crystal.items():
            for i in range(len(rows)):
                for j in range(len(of_sample(self.symmetry, l))):
                    yield l, i + 1, j + 1

    @property
    def names(self):
        return list(self.terms)

    @property
    def values(self):
        return np.array(list(self.terms.values()))

    def assign(self, values):
        self.terms = dict(zip(self.terms, map(float, values)))

    def along(self, y):
        """Where to look with these terms. Those of one pattern alone (`po`) are about the
        diffraction vector itself, wherever it points in the sample."""
        return np.broadcast_to([0.0, 0.0, 1.0], np.shape(y)) if self.mark == "po" else y

    def functions(self, h, y):
        """What one unit of each term adds to A for planes h that face y (n, terms). Either is one
        direction or many."""
        h, y = (np.atleast_2d(np.asarray(v, float)) for v in (h, y))
        K, k = (harmonics(v / np.linalg.norm(v, axis=1)[:, None], self.order) for v in (h, y))
        out = []
        for l, rows in self.crystal.items():
            a, b = K[l] @ rows.T, k[l][:, of_sample(self.symmetry, l)]
            both = 4 * np.pi / (2 * l + 1) * a[:, :, None] * b[:, None, :]
            out.append(both.reshape(len(both), -1))
        return np.hstack(out)

    def density(self, h, y):
        """A(h, y), in multiples of a random distribution."""
        return 1 + self.functions(h, y) @ self.values

    def everywhere(self, cell):
        """`functions` for the planes with indices up to 2 and a grid of directions they face."""
        h = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
        h = cell.cartesian_q(h[len(h) // 2 + 1:])            # one of h and -h
        same = self.functions(h, [[0.2, 0.5, 0.8]]).round(9)
        h = h[np.unique(same, axis=0, return_index=True)[1]]
        v = hemisphere(10.0)[2]
        v = v[:, :1] if self.symmetry == "cylindrical" else v[:, :-1]
        v = self.along(v.reshape(-1, 3))
        v = np.unique(v.round(12), axis=0)
        return self.functions(np.repeat(h, len(v), axis=0), np.tile(v, (len(h), 1)))

    def index(self, covariance=None):
        """The texture index J, and its esd from the covariance matrix of the terms."""
        weight = np.array([1 / (2 * l + 1) for l, _, _ in self._each()])
        J, slope = 1 + weight @ self.values**2, 2 * weight * self.values
        return J, 0.0 if covariance is None else float(np.sqrt(slope @ covariance @ slope))

    def block(self):
        out = {"order": self.order, "terms": {n: round(v, 6) for n, v in self.terms.items()}}
        if self.positive:
            out["positive"] = self.positive
        return out if self.symmetry == "cylindrical" and self.mark == "po" \
            else {"symmetry": self.symmetry, **out}


def directions(theta, azimuth=0.0, omega=0.0, chi=0.0, phi=0.0, follows=False):
    """Where the diffraction vector points in the axes of the sample, for each Bragg angle theta
    (radians); the others are in degrees.

    The azimuth goes round the primary beam. With all angles at zero the sample's z points to
    azimuth 0, its x to azimuth 90 and its y along the beam. Then phi turns the sample about its
    z, chi turns that about the beam towards azimuth 90, and omega turns everything about azimuth
    90, so that z lies along the diffraction vector of azimuth 0 when omega is theta. With
    `follows` that is so at every theta, as in a theta-2 theta scan, and omega is added."""
    theta = np.atleast_1d(np.asarray(theta, float))
    a, x, f = np.radians([azimuth, chi, phi])
    q = np.stack([np.cos(theta) * np.cos(a), np.cos(theta) * np.sin(a), -np.sin(theta)], axis=1)
    w = np.radians(omega) + (theta if follows else 0 * theta)
    # the frame of omega: along azimuth 0, azimuth 90 and the beam before it turned
    q = np.stack([np.cos(w) * q[:, 0] - np.sin(w) * q[:, 2], q[:, 1],
                  np.sin(w) * q[:, 0] + np.cos(w) * q[:, 2]], axis=1)
    z = np.cos(x) * q[:, 0] + np.sin(x) * q[:, 1]
    side, beam = -np.sin(x) * q[:, 0] + np.cos(x) * q[:, 1], q[:, 2]
    return np.stack([np.cos(f) * side + np.sin(f) * beam, np.cos(f) * beam - np.sin(f) * side, z],
                    axis=1)


def fit(texture, h, y, density, esd):
    """Fit the terms to densities A(h, y) that were measured one by one. Returns the covariance
    matrix, scaled by the misfit, and the calculated densities."""
    J = texture.functions(h, y)
    if len(J) <= J.shape[1]:
        raise ValueError(f"texture: {len(J)} intensities are not enough for {J.shape[1]} terms")
    w = 1 / np.asarray(esd, float)
    found, _, rank, _ = np.linalg.lstsq(J * w[:, None], (density - 1) * w, rcond=1e-8)
    if rank < J.shape[1]:
        raise ValueError(f"texture: these directions fix {rank} of the {J.shape[1]} terms only; "
                         "take a lower order")
    texture.assign(found)
    made = texture.density(h, y)
    chi2 = (((density - made) * w)**2).sum() / (len(J) - J.shape[1])
    return chi2 * np.linalg.inv((J * w[:, None]).T @ (J * w[:, None])), made


def hemisphere(step=2.0):
    """Tilts from z and azimuths of a grid over half a sphere, degrees, and its unit vectors."""
    tilt, turn = np.arange(0, 90 + step / 2, step), np.arange(0, 360 + step / 2, step)
    a, b = np.radians(tilt)[:, None], np.radians(turn)[None]
    v = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a) + 0 * b], axis=2)
    return tilt, turn, v
