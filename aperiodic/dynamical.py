"""Electron diffraction with dynamical scattering: Bloch waves, frame by frame.

A frame is one orientation of the crystal, about which the beam precesses or the crystal turns
(precession electron diffraction, or a few frames of continuous rotation put together). The
intensity of a reflection is the mean over that movement and over the thickness of the crystal.

Coordinates are Cartesian and those of the orientation matrix, whose columns are a*, b* and c*.
The beam comes from the direction of the zone axis; the crystal turns about x, or an axis `omega`
degrees from it in the xy plane; z is the normal of a crystal shaped as a plate.

A modulated crystal has its satellites among the beams, with indices h k l m; a composite one the
beams of every subsystem. A commensurate structure gives each spot one name. The domains of a twin
are crystals beside each other, each with its own orientation: their intensities add up.

The matrix of the beams has their excitation errors on its diagonal and elsewhere the structure
factors, half the potential over the wave number. `absorption` adds to it i times that of the
potential that makes the elastic wave fade because the atoms vibrate. `bethe` leaves the weakly
excited beams out and corrects the potential of the others for them. The moments of a magnetic
structure act through their vector potential along the beam.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial

import numpy as np
import scipy.sparse
import scipy.special

from .cell import Cell
from .data import absent_in_twin, full_law, on_lattice
from .refine import LeastSquares, Link, Refinement
from .scattering import MAGNETIC_LENGTH

SHAPES = ("plate", "wedge", "cylinder")
GEOMETRIES = ("precession", "rotation")
KEYS = {"orientation", "frames", "geometry", "omega", "shape", "tilt", "resolution", "excitation",
        "steps", "rsg", "dsg", "satellites", "bethe", "absorption"}
REST = 510998.95                     # electron volts
HC = 12398.42                        # electron volts Angstrom
RADIUS = 2.8179403e-5                # Angstrom, of the electron: e mu0 mu_B / h
BETHE = (0.3, 0.05, 0.01)


def mass_ratio(wavelength):
    """Relativistic mass over the rest mass, for electrons of this wavelength."""
    return float(np.sqrt((HC / wavelength / REST) ** 2 + 1))


def centred(group, H, magnetic=False):
    """Which indices the centring of the lattice allows. Glide planes and screw axes forbid nothing
    here: beams scattered twice reach their reflections too. A translation that also turns the
    moments round forbids nothing to them."""
    good, n = np.ones(len(H), bool), H.shape[1]
    locked = getattr(group, "commensurate", None)
    for op, w in group.section if locked else [(op, op.v) for op in group.operations]:
        if (op.R == np.eye(len(op.R))).all() and not (magnetic and op.time < 0):
            phase = group.scattering(H) @ w if locked else H @ w[:n]
            good &= abs(phase - np.round(phase)) < 1e-6
    return good


def turned(vectors, by):
    """Each vector (n, 3) turned by a rotation vector (n, 3) in degrees."""
    by = np.radians(by)
    angle = np.linalg.norm(by, axis=1, keepdims=True)
    axis = np.divide(by, angle, out=np.zeros_like(by), where=angle > 0)
    return vectors * np.cos(angle) + np.cross(axis, vectors) * np.sin(angle) \
        + axis * (axis * vectors).sum(1, keepdims=True) * (1 - np.cos(angle))


@lru_cache(maxsize=16)
def _scatter(n):
    """n pairs of normal deviates that fill the plane evenly together with 0..n-1."""
    out = np.empty((n, 2))
    for column, base in enumerate((2, 3)):
        k, share = np.arange(1, n + 1), 1.0
        out[:, column] = 0
        while k.any():
            share /= base
            out[:, column] += share * (k % base)
            k = k // base
    out = scipy.special.ndtri(out)
    return (out - out.mean(axis=0)) / out.std(axis=0) if n > 2 else out


@dataclass
class Experiment:
    """How the frames were measured, and how finely to calculate them.

    frames: {number: (u, v, w, angle)}, the zone axis and the angle in degrees by which the beam or
    the crystal goes to either side of it. `tilt` 1 lengthens the way through a plate that stands
    at an angle to the beam, 0 does not. `resolution` (1/A) and `excitation` (1/A) limit the beams
    that take part: |g| and the least excitation error during the frame. A measured reflection
    always takes part; it is used if |g| is within `resolution`, its excitation error in the middle
    is below `rsg` of the most that the movement can change it by, and at least `dsg` (1/A) less.
    `satellites` is the highest order among the beams of a modulated crystal, by default the
    highest measured. `turns` {number: (a, b)} corrects the zone axes, see `aside`.

    `bethe` (strong, weak, measured) compares for every beam and step c = wavelength |U| / |S|, U
    being the largest coupling to another beam. Beams with c above `strong` are calculated, those
    above `weak` correct the potential and the others are dropped; a measured beam is calculated if
    c is above `measured`. `absorption` multiplies the absorption by thermal diffuse scattering.
    """

    orientation: np.ndarray
    frames: dict
    geometry: str = "precession"
    omega: float = 0.0
    shape: str = "plate"
    tilt: float = 1.0
    resolution: float = 1.6
    excitation: float = 0.01
    steps: int = 64
    rsg: float = 0.66
    dsg: float = 0.0
    satellites: int | None = None
    bethe: tuple | None = None
    absorption: float = 0.0
    turns: dict = field(default_factory=dict)

    def __post_init__(self):
        self.orientation = np.array(self.orientation, float)
        if self.orientation.shape != (3, 3) or not np.linalg.det(self.orientation) > 0:
            raise ValueError("dynamical: 'orientation' is a right-handed 3 x 3 matrix whose "
                             "columns are a*, b* and c*")
        self.frames = {int(k): tuple(map(float, v)) for k, v in dict(self.frames).items()}
        if not self.frames or any(len(v) != 4 or not any(v[:3]) or not 0 < v[3] < 45
                                  for v in self.frames.values()):
            raise ValueError("dynamical: a frame is given as number: [u, v, w, angle], with the "
                             "angle between 0 and 45 degrees")
        if self.geometry not in GEOMETRIES:
            raise ValueError(f"dynamical: 'geometry' is {' or '.join(GEOMETRIES)}")
        if self.shape not in SHAPES:
            raise ValueError(f"dynamical: 'shape' is {', '.join(SHAPES[:-1])} or {SHAPES[-1]}")
        if not 0 <= self.tilt <= 1:
            raise ValueError("dynamical: 'tilt' is between 0 and 1")
        for name in ("resolution", "excitation", "rsg"):
            if not getattr(self, name) > 0:
                raise ValueError(f"dynamical: '{name}' must be positive")
        if not (self.steps == int(self.steps) and self.steps >= 1):
            raise ValueError("dynamical: 'steps' is a whole number from 1")
        if self.satellites is not None and not (self.satellites == int(self.satellites)
                                                and self.satellites >= 0):
            raise ValueError("dynamical: 'satellites' is a whole number from 0")
        if self.bethe is not None and self.bethe is not False:
            given = () if self.bethe is True else tuple(map(float, self.bethe))
            self.bethe = given + BETHE[len(given):]
            strong, weak, measured = self.bethe if len(given) <= 3 else (0, 0, 0)
            if not (strong >= weak > 0 and strong >= measured > 0):
                raise ValueError("dynamical: 'bethe' has the limits for strong, weak and measured "
                                 "beams, such as [0.3, 0.05, 0.01]")
        else:
            self.bethe = None
        self.absorption = float(self.absorption)
        if not 0 <= self.absorption <= 100:
            raise ValueError("dynamical: 'absorption' is true or a factor from 0 to 100")
        if self.tilt:
            for k in self.frames:
                if abs(self.axis(k)[2]) < 0.05:
                    raise ValueError(f"dynamical: in frame {k} the beam runs along the plate; "
                                     "set 'tilt: 0'")

    def axis(self, k):
        """Unit vector from the crystal towards where the beam comes from."""
        b = np.linalg.inv(self.orientation).T @ self.frames[k][:3]
        return b / np.linalg.norm(b)

    def turning(self):
        omega = np.radians(self.omega)
        return np.array([np.cos(omega), np.sin(omega), 0.0])

    def aside(self, k):
        """(2, 3): the two axes about which a frame can be turned, at right angles to the beam. The
        first is the axis of the crystal's rotation as far as possible."""
        b = self.axis(k)
        t = self.turning() - b * (self.turning() @ b)
        if np.linalg.norm(t) < 0.1:
            t = np.cross(b, [0.0, 0.0, 1.0])
        t /= np.linalg.norm(t)
        return np.array([t, np.cross(b, t)])

    def middle(self, k):
        """The axis of the frame after the correction by `turns`."""
        turn = np.array(self.turns.get(k, (0.0, 0.0)), float) @ self.aside(k)
        return turned(self.axis(k)[None], turn[None])[0]

    def lengthening(self, k):
        """The way through the crystal over its thickness."""
        return 1 - self.tilt + self.tilt / abs(self.axis(k)[2]) if self.tilt else 1.0

    def beams(self, k, turn=None, mosaicity=0.0):
        """(steps, 3) directions towards the source during frame k. `turn` (2) in degrees is for
        this frame, by default that of `turns`. `mosaicity`, in degrees, is the spread of the
        blocks of the crystal about each axis: every step sees another block."""
        turn = np.array(self.turns.get(k, (0.0, 0.0)) if turn is None else turn, float)
        by = turn + mosaicity * _scatter(self.steps)
        still = self._path(k)
        return turned(still, by @ self.aside(k)) if by.any() else still

    def _path(self, k):
        b, angle = self.axis(k), np.radians(self.frames[k][3])
        middle = (np.arange(self.steps) + 0.5) / self.steps
        if self.geometry == "precession":
            e1 = np.cross(b, [1.0, 0, 0] if abs(b[0]) < 0.9 else [0, 1.0, 0])
            e1 /= np.linalg.norm(e1)
            phi = 2 * np.pi * middle[:, None]
            return np.cos(angle) * b + np.sin(angle) * (np.cos(phi) * e1
                                                        + np.sin(phi) * np.cross(b, e1))
        a, t = self.turning(), (angle * (2 * middle - 1))[:, None]
        return a * (a @ b) + np.cos(t) * (b - a * (a @ b)) + np.sin(t) * np.cross(a, b)

    def excitation_errors(self, g, beam, wavelength):
        """For vectors g (n, 3) and directions `beam` (..., 3): shape (..., n), in 1/A."""
        return beam @ g.T - (g**2).sum(axis=1) * wavelength / 2

    def reach(self, k, g):
        """The most by which the movement changes the excitation errors."""
        b, angle = self.middle(k), np.sin(np.radians(self.frames[k][3]))
        if self.geometry == "precession":
            return np.linalg.norm(g - np.outer(g @ b, b), axis=1) * angle
        return abs(g @ np.cross(self.turning(), b)) * angle

    def usable(self, H, frame, wavelength, G=None):
        """Which reflections pass the limits given by `resolution`, `rsg` and `dsg`. The columns
        of G are the vectors that belong to the indices: a*, b*, c* and perhaps q."""
        g = H @ (self.orientation if G is None else G).T
        good = np.zeros(len(H), bool)
        for k in np.unique(frame):
            mine = np.flatnonzero(frame == k)
            s = abs(self.excitation_errors(g[mine], self.middle(k), wavelength))
            most = self.reach(k, g[mine])
            good[mine] = (s < self.rsg * most) & (most - s > self.dsg)
        return good & (np.linalg.norm(g, axis=1) <= self.resolution * (1 + 1e-9))


# Thickness -------------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _quadrature(n):
    """Nodes u and weights on [0, 1], and the matrix that turns values at the nodes into the
    integral from each node to 1."""
    x, w = np.polynomial.legendre.leggauss(n)
    P = np.polynomial.legendre.legvander(x, n)
    order = np.arange(n)
    coefficients = (order + 0.5)[:, None] * P[:, :n].T * w
    tail = np.empty((n, n))
    tail[:, 0] = 1 - x
    tail[:, 1:] = (P[:, :n - 1] - P[:, 2:]) / (2 * order[1:] + 1)
    return (x + 1) / 2, w / 2, tail @ coefficients / 2


def _profile(shape, n):
    """Thickness h(u) as a share of the largest, its slope, and how much of the crystal has it."""
    u = _quadrature(n)[0]
    if shape == "plate":
        return u, np.ones(n), None
    if shape == "wedge":
        return u, np.ones(n), np.ones(n)
    a = np.pi / 2 * u
    return np.sin(a), np.pi / 2 * np.cos(a), np.pi / 2 * np.sin(a)


# One frame -------------------------------------------------------------------------------
class Frame:
    """The beams of one frame and the matrices that couple them.

    `allowed(H)` says which indices the lattice has; `measured` are the indices wanted. `G` has a*,
    b*, c* and the modulation vectors, up to `satellites` of which are taken, as columns. `bases`
    are the matrices W of the subsystems of a composite; `canonical` gives the spots of a
    commensurate structure their names.
    """

    def __init__(self, experiment, number, wavelength, volume, measured, allowed, G=None,
                 satellites=0, bases=(None,), canonical=lambda H: H):
        self.experiment, self.number, self.wavelength = experiment, number, wavelength
        self.shape = experiment.shape
        self.lengthening = experiment.lengthening(number)
        G = experiment.orientation if G is None else G
        d = G.shape[1] - 3
        orders = np.stack(np.meshgrid(*[np.arange(-satellites, satellites + 1)] * d,
                                      indexing="ij"), axis=-1).reshape(-1, d) if d else \
            np.zeros((1, 0), int)
        H = []
        for W in bases:
            own = G if W is None else G @ W.T
            inverse = np.linalg.inv(own[:, :3])
            n = np.floor(experiment.resolution * np.linalg.norm(inverse, axis=1)).astype(int)
            for m in orders[abs(orders).sum(axis=1) <= satellites]:
                away = inverse @ own[:, 3:] @ m
                h = np.stack(np.meshgrid(*[
                    np.arange(np.ceil(-k - v), np.floor(k - v) + 1, dtype=int)
                    for k, v in zip(n + 1, away)], indexing="ij"), axis=-1).reshape(-1, 3)
                h = np.column_stack([h, np.tile(m, (len(h), 1))])
                H.append(canonical(h if W is None else h @ W))
        H = np.vstack(H)
        H = H[np.linalg.norm(H @ G.T, axis=1) <= experiment.resolution]
        H = H[allowed(H)]
        s = experiment.excitation_errors(H @ G.T, experiment.middle(number), wavelength)
        # the outermost orientations are half a step inside the limits of the movement
        reach = experiment.reach(number, H @ G.T) * (1 - 1 / experiment.steps)
        H = H[abs(s) < experiment.excitation + reach]
        self.H, first = np.unique(np.vstack([np.zeros((1, 3 + d), int), measured, H]), axis=0,
                                  return_index=True)
        order = np.argsort(first, kind="stable")
        self.H = self.H[order]                                  # the direct beam, the measured ones
        self.g = self.H @ G.T
        place = {tuple(h): k for k, h in enumerate(self.H.tolist())}
        self.rows = np.array([place[tuple(h)] for h in measured.tolist()], int)
        if (self.rows == 0).any():
            raise ValueError(f"frame {number}: the data hold the direct beam 0 0 0")
        self.turn()
        apart = canonical((self.H[:, None] - self.H[None]).reshape(-1, 3 + d))
        self.differences, back = np.unique(apart, axis=0, return_inverse=True)
        back = back.ravel()
        self.back = back.reshape(len(self.H), -1)
        self.collect = scipy.sparse.csr_matrix(
            (np.ones(len(back)), (back, np.arange(len(back)))),
            shape=(len(self.differences), len(back))).astype(np.complex64)
        # what turns a structure factor in Angstrom into half the potential over the wave number
        self.strength = mass_ratio(wavelength) * wavelength / (2 * np.pi * volume)

    def turn(self, turn=None, mosaicity=0.0):
        """Take the orientation from here, see Experiment.beams."""
        self.S = self.experiment.excitation_errors(
            self.g, self.experiment.beams(self.number, turn, mosaicity), self.wavelength)

    def turning(self, turn=None, mosaicity=None):
        """(steps, 2 or 3, beams): the excitation errors by the two turns and the mosaicity."""
        start = np.array([*(self.experiment.turns.get(self.number, (0.0, 0.0)) if turn is None
                            else turn), mosaicity or 0.0], float)
        out = []
        for step in np.eye(3)[:3 if mosaicity is not None else 2] * 1e-3:
            up, down = start + step, start - step
            out.append((self.experiment.beams(self.number, up[:2], up[2])
                        - self.experiment.beams(self.number, down[:2], down[2])) @ self.g.T / 2e-3)
        return np.stack(out, axis=1)

    def _nodes(self, spread, thickness):
        """How many points along the beam follow the fastest oscillation."""
        turns = float(spread) * thickness * (np.pi / 2 if self.shape == "cylinder" else 1)
        return 8 * int(np.ceil((1.75 * turns + 12) / 8))

    def _strong_and_weak(self, M):
        """For each step the beams to calculate and those that only correct the potential."""
        every = np.arange(len(M))
        if self.experiment.bethe is None:
            return [(every, every[:0])] * len(self.S)
        strong, weak, measured = self.experiment.bethe
        size = abs(M)
        np.fill_diagonal(size, 0)
        reach, wanted = 2 * size.max(axis=1), np.zeros(len(M), bool)
        wanted[self.rows] = True
        out = []
        for s in abs(self.S):
            taken = reach > np.where(wanted, measured, strong) * s
            taken[0] = True
            out.append((np.flatnonzero(taken), np.flatnonzero(~taken & ~wanted
                                                              & (reach > weak * s))))
        return out

    def waves(self, F, absorptive=None):
        """At each step of the movement: which beams are calculated, eigenvalues, eigenvectors in
        columns and their inverse; and the weak beams with what turns the wave of the others into
        theirs, from either side."""
        def matrix(F):
            M = self.strength * F.conj()[self.back]
            return (M + M.conj().T) / 2
        M = matrix(F)
        np.fill_diagonal(M, 0)           # the mean potential is a phase that all beams share
        if absorptive is not None:
            M = M + 1j * matrix(absorptive)
        for s, (strong, weak) in zip(self.S, self._strong_and_weak(M)):
            A = M[np.ix_(strong, strong)]
            A[np.diag_indices(len(A))] += s[strong]
            before = after = None
            if len(weak):
                before = -M[np.ix_(strong, weak)] / s[weak]
                after = -M[np.ix_(weak, strong)] / s[weak, None]
                A += before @ M[np.ix_(weak, strong)]
            if absorptive is None:
                value, C = np.linalg.eigh(A)
                inverse = C.conj().T
            else:
                value, C = np.linalg.eig(A)
                inverse = np.linalg.inv(C)
            yield strong, value, C, inverse, weak, before, after

    def _own(self, strong, C):
        """The rows of C for the measured beams; 0 for one that is not calculated now."""
        place = np.full(len(self.H), -1)
        place[strong] = np.arange(len(strong))
        place = place[self.rows]
        return np.where(place[:, None] >= 0, C[place], 0)

    def at(self, F, thicknesses, absorptive=None):
        """Intensities (thickness, measured reflection), the direct beam before the crystal 1."""
        out = np.zeros((len(thicknesses), len(self.rows)))
        way = np.asarray(thicknesses, float) * self.lengthening
        for strong, value, C, inverse, *_ in self.waves(F, absorptive):
            wave = self._own(strong, C) * inverse[:, 0]
            if self.shape == "plate":
                out += abs(np.exp(2j * np.pi * np.outer(way, value)) @ wave.T) ** 2
                continue
            n = self._nodes(np.ptp(value.real), way.max())
            h, _, share = _profile(self.shape, n)
            weight = share * _quadrature(n)[1]
            for j, t in enumerate(way):
                psi = np.exp(2j * np.pi * t * np.outer(h, value)) @ wave.T
                out[j] += weight @ abs(psi) ** 2
        return out / len(self.S)

    def derivatives(self, F, thickness, dS=None, absorptive=None):
        """(I, dI/dthickness, B, D): B (measured, differences) with dI = 2 Re(B dF*), and i B is the
        same for the absorptive F; D (measured, parameters) belongs to `dS`, the excitation errors
        by parameters as from `turning`."""
        T = thickness * self.lengthening
        I, by_t = np.zeros(len(self.rows)), np.zeros(len(self.rows))
        size, m = len(self.H), len(self.rows)
        total = np.zeros((m, size * size), np.complex64)
        D = np.zeros((m, 0 if dS is None else dS.shape[1]))
        # what fades grows on the way back, which needs all the digits
        kind = np.complex64 if absorptive is None else np.complex128
        for step, (strong, value, C, inverse, weak, before, after) in enumerate(
                self.waves(F, absorptive)):
            n = self._nodes(np.ptp(value.real), T)
            _, w, tail = _quadrature(n)
            h, slope, share = _profile(self.shape, n)
            own, start = self._own(strong, C), inverse[:, 0]
            if self.shape == "plate":
                end = np.exp(2j * np.pi * T * value)
                psi = own @ (end * start)
                rate = own @ (2j * np.pi * value * end * start)
                I += abs(psi) ** 2
                by_t += 2 * (psi.conj() * rate).real
                # the wave carried back from the lower surface to depth T h
                later = psi.conj()[:, None, None] * own[:, None] \
                    * np.exp(2j * np.pi * T * np.outer(1 - h, value))
            else:
                run = np.exp(2j * np.pi * T * np.outer(h, value))
                psi = (run * start) @ own.T
                rate = (run * (2j * np.pi * value * start)) @ own.T
                I += (w * share) @ abs(psi) ** 2
                by_t += 2 * ((w * share * h) @ (psi.conj() * rate).real)
                # the same from every thickness beyond the depth: the integral from there on
                part = (share[:, None] * psi.conj()).T[:, None, :] * tail
                run = run.astype(kind)
                later = part.astype(kind) @ run
                later *= run.conj() if absorptive is None else 1 / run
                later *= own[:, None].astype(kind)
            # d psi = 2 pi i integral of (later part of the way) dM (wave at that depth)
            now = np.exp(2j * np.pi * T * np.outer(h, value)) * start @ C.T
            now = (now * (2j * np.pi * T * w * slope)[:, None]).astype(np.complex64)
            # (measured, depth, beam)
            later = (later.astype(kind) @ inverse.astype(kind)).astype(np.complex64)
            if len(strong) == size:
                total += np.matmul(later.transpose(0, 2, 1), now).reshape(m, -1)
            else:
                pairs = [(strong, later, strong, now)]
                if len(weak):
                    aside = later @ before.astype(np.complex64), now @ after.T.astype(np.complex64)
                    pairs += [(strong, later, weak, aside[1]), (weak, aside[0], strong, now)]
                for rows, left, columns, right in pairs:
                    total[:, (rows[:, None] * size + columns).ravel()] += np.matmul(
                        left.transpose(0, 2, 1), right).reshape(m, -1)
            if dS is not None:
                D += 2 * np.einsum("mdb,db->mb", later, now).real @ dS[step][:, strong].T
                if len(weak):
                    D += 2 * np.einsum("mdb,db->mb", *aside).real @ dS[step][:, weak].T
        B = (self.collect @ total.T).T * (self.strength / len(self.S))
        return I / len(self.S), by_t * self.lengthening / len(self.S), B, D / len(self.S)


# Refinement ------------------------------------------------------------------------------
class DynamicalRefinement(Refinement):
    """The batch of a reflection is its frame. Every frame has its own scale of |F|, and all have
    one thickness, in Angstrom. With `turns` ({frame: (a, b)} in degrees, or {}) the orientations
    of the frames are parameters too, turn1a, turn1b, ..; with `mosaicity`, so is that."""

    def __init__(self, structure, data, experiment, thickness=400.0, scales=None, fix=(), links=(),
                 weights=(0.0, 0.0), observed=3.0, weights_on="mean", twin=None, turns=None,
                 mosaicity=None):
        if structure.radiation != "electron" or not structure.wavelength:
            raise ValueError("dynamical scattering needs 'radiation: electron' and a wavelength")
        group = structure.group
        if data.components is not None or twin and twin.laws is None:
            raise ValueError("for dynamical scattering a twin is described by its laws")
        if any(weights[1:]):
            raise ValueError("with dynamical scattering the weights have no second coefficient")
        if mosaicity is not None and not 0 < mosaicity < 5:
            raise ValueError("refine: 'mosaicity' is between 0 and 5 degrees")
        cell = Cell.from_reciprocal(experiment.orientation.T)
        if not np.allclose(cell.reciprocal @ cell.reciprocal.T, structure.cell.reciprocal
                           @ structure.cell.reciprocal.T, rtol=0.03,
                           atol=0.03 * structure.cell.reciprocal_lengths.min() ** 2):
            raise ValueError("dynamical: the orientation matrix belongs to another cell: "
                             + " ".join(f"{v:.3f}" for v in cell.parameters))
        if turns is not None:
            turns = {int(k): tuple(map(float, v)) for k, v in turns.items()}
            if any(len(v) != 2 or max(map(abs, v)) > 10 for v in turns.values()):
                raise ValueError("refine: 'frame_turns' has two angles below 10 degrees for a frame")
            experiment = replace(experiment, turns=turns)
        self.experiment, wavelength = experiment, structure.wavelength
        unknown = set(np.unique(data.batch)) - set(experiment.frames)
        if unknown:
            raise ValueError(f"the data name the frame {min(unknown)}, which 'dynamical' lacks")
        n = 3 + (group.d if group.modulated else 0)
        laws = twin.laws if twin else []
        whole = on_lattice(data.H - np.round(data.H))
        if not whole.all() and (n > 3 or not laws):
            raise ValueError("dynamical: fractional indices are for the spots of the other domains "
                             "of a twin, and not for modulated crystals")
        if n > 3:
            data = replace(data, H=group.canonical(group.whole(data.H).astype(int)))
        canonical = group.canonical if n > 3 else lambda H: H
        bases = [None, *(frame.W for frame in structure.frames if not frame.common)]
        G = experiment.orientation @ np.column_stack(
            [np.eye(3), np.reshape(structure.q, (-1, 3)).T] if n > 3 else [np.eye(3)])
        used = experiment.usable(data.H[:, :n], data.batch, wavelength, G)
        magnetic = structure.magnetic
        allowed = partial(centred, group, magnetic=magnetic)
        used &= ~absent_in_twin(data.H, laws, lambda H: ~allowed(H), group)
        if not used.any():
            raise ValueError("dynamical: no reflection passes 'resolution', 'rsg' and 'dsg'")
        data = data[used]
        numbers = [int(k) for k in np.unique(data.batch)]
        pairs = np.column_stack([data.batch, data.H])
        if len(np.unique(pairs, axis=0)) < len(pairs):
            raise ValueError("a frame holds a reflection twice")
        orders = experiment.satellites
        if orders is None:
            orders = int(abs(data.H[:, 3:n]).sum(axis=1).max(initial=0))
        self.frames = {k: np.flatnonzero(data.batch == k) for k in numbers}
        self.parts = {}                              # (frame, domain): (rows of the data, Frame)
        for j, law in enumerate([np.eye(3), *laws]):
            rows, whole, own = np.arange(len(data)), data.H, G
            if laws:
                rows, whole = twin.spots(data.H, law, structure)
            if j:
                # the vector of an index is that of the first domain's index it comes from
                own = G @ np.linalg.inv(full_law(law, group)[:n, :n].T)
            for k in numbers:
                mine = data.batch[rows] == k
                if mine.any():
                    self.parts[k, j] = rows[mine], Frame(
                        experiment, k, wavelength, structure.cell.volume,
                        canonical(whole[mine][:, :n].astype(int)), allowed, own, orders, bases,
                        canonical)
        every = np.unique(np.vstack([f.differences for _, f in self.parts.values()]), axis=0)
        # F(-h) is the conjugate of F(h), of the potential as of what absorbs and of the moments
        half, lookup = [], {}
        for h, opposite in zip(map(tuple, every.tolist()), map(tuple, canonical(-every).tolist())):
            if opposite not in lookup:
                lookup[h] = len(half), False
                half.append(h)
            elif h != opposite:
                lookup[h] = lookup[opposite][0], True
        self.H_all = np.pad(np.array(half, int), ((0, 0), (0, data.H.shape[1] - n)))
        self.where, self.along = {}, {}
        for part, (_, f) in self.parts.items():
            both = np.array([lookup[tuple(h)] for h in f.differences.tolist()])
            self.where[part] = both[:, 0], both[:, 1].astype(bool)
            if magnetic:
                own = G if not part[1] else G @ np.linalg.inv(
                    full_law(twin.laws[part[1] - 1], group)[:n, :n].T)
                self.along[part] = self._along(structure, f.differences @ own.T, own,
                                               experiment.middle(part[0]))
        scales = {int(k): float(v) for k, v in (scales or {}).items()}
        self.inverted = False
        super().__init__(structure, data, scale=1.0, weights=weights, fix=fix, observed=observed,
                         weights_on=weights_on, twin=twin)
        self.extra = {"thickness": float(thickness),
                      **{f"frame{k}": scales.get(k, 1.0) for k in numbers},
                      **{f"twin{j + 2}": v for j, v in enumerate(twin.fractions if twin else [])}}
        self.moving = turns is not None or mosaicity is not None
        if turns is not None:
            for k in numbers:
                self.extra |= {f"turn{k}{c}": v for c, v in zip("ab", turns.get(k, (0.0, 0.0)))}
        if mosaicity is not None:
            self.extra["mosaicity"] = float(mosaicity)
        self.links = [ln if isinstance(ln, Link) else Link(**ln) for ln in links]
        self._apply_links()
        if set(numbers) - set(scales):
            self.fit_scales(self.calculate()[0])

    def shares(self):
        """The fraction of each domain."""
        others = [self.extra[f"twin{j + 2}"] for j in range(len(self.twin.fractions)
                                                            if self.twin else 0)]
        return [1 - sum(others), *others]

    def _turn(self, k):
        """(a, b) of a frame, or None; and the mosaicity, or None."""
        turn = (self.extra[f"turn{k}a"], self.extra[f"turn{k}b"]) if f"turn{k}a" in self.extra \
            else None
        return turn, self.extra.get("mosaicity")

    def fit_scales(self, Ic):
        """The best scale of each frame, for intensities calculated with the present ones."""
        w = 1 / self.data.sigma**2
        for k, rows in self.frames.items():
            up, down = (w * self.data.I * Ic)[rows].sum(), (w * Ic**2)[rows].sum()
            if not up > 0:
                raise ValueError(f"cannot scale frame {k}: the model does not follow its data")
            self.extra[f"frame{k}"] *= float(np.sqrt(up / down))

    def _weights(self, Ic):
        P = np.maximum(self.data.I, 0)
        if self.weights_on == "mean":
            P = (P + 2 * Ic) / 3
        return 1 / (self.data.sigma**2 + (self.weights[0] * P) ** 2)

    def _over_frames(self, work):
        def turned_first(part):
            if self.moving:
                turn, mosaicity = self._turn(part[0])
                self.parts[part][1].turn(turn, mosaicity or 0.0)
            return work(part)
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            return dict(zip(self.parts, pool.map(turned_first, self.parts)))

    @staticmethod
    def _along(structure, g, G, beam):
        """(n, 3): multiplied by the magnetic amplitudes (fm, in the axes of the cell) and by i it
        gives, in Angstrom, what the vector potential along the beam adds to the structure factors
        of the vectors g; the columns of G are a*, b*, c* and perhaps q."""
        left, _, right = np.linalg.svd(G[:, :3] @ np.linalg.inv(structure.cell.reciprocal.T))
        rotation = left @ right                              # from the axes of the cell
        size = np.linalg.norm(g, axis=1, keepdims=True)
        w = np.divide(np.cross(g, beam), size**2, out=np.zeros_like(g), where=size > 1e-9)
        return w @ rotation * np.linalg.det(rotation) * RADIUS / (
            MAGNETIC_LENGTH * mass_ratio(structure.wavelength) * structure.wavelength)

    def _structure_factors(self, derivatives=False):
        """(F, that of the absorption or None, the magnetic amplitudes or None), and the same for
        their derivatives."""
        group = self.structure.group
        phase = None
        if group.modulated and group.commensurate and np.any(group.t0):
            # h k l m and the other names of a spot have amplitudes that differ by the phase of
            # the section; without it they are those of the atoms
            phase = np.exp(-2j * np.pi * self.H_all[:, 3:] @ np.atleast_1d(group.t0))

        def amplitudes(**which):
            found = self.structure.structure_factors(self.H_all, derivatives, **which)
            return found if phase is None else [
                v if v is None else v * phase.reshape(-1, *[1] * (v.ndim - 1)) for v in found]
        F, M, dF, dM = amplitudes(moments=True)
        A = dA = None
        if self.experiment.absorption:
            A, _, dA, _ = amplitudes(absorption=True)
            factor = self.experiment.absorption * mass_ratio(self.structure.wavelength) \
                * self.structure.wavelength
            A, dA = A * factor, dA if dA is None else dA * factor
        return (F, A, M), (dF, dA, dM)

    def _factors(self, part, factors):
        """Those of the differences between the beams of a part, of the potential and of the
        absorption. The other hand of the structure has the conjugates."""
        index, other = self.where[part]
        conjugate = other != self.inverted
        F, A, M = (v if v is None else np.where(conjugate[(...,) + (None,) * (v.ndim - 1)],
                                                v[index].conj(), v[index]) for v in factors)
        if M is not None:
            F = F + 1j * (self.along[part] * M).sum(1)
        return F, A

    def _intensities(self, part, factors, thicknesses):
        F, A = self._factors(part, factors)
        return self.parts[part][1].at(F, thicknesses, A)

    slopes, ahead = LeastSquares.slopes, False

    def calculate(self, derivatives=False):
        if "thickness" not in self.extra:                       # while the base class sets up
            return np.ones(len(self.data)), None
        thickness = self.extra["thickness"]
        if not 1 <= thickness <= 1e5:
            raise ValueError(f"the thickness has become {thickness:.4g} A")
        factors, slopes = self._structure_factors(derivatives)
        names, n = self.names, len(self.structure.names)
        I, shares = np.zeros(len(self.data)), self.shares()
        if not derivatives:
            parts = self._over_frames(lambda p: self._intensities(p, factors, [thickness])[0])
            for (k, j), (rows, _) in self.parts.items():
                I[rows] += shares[j] * parts[k, j]
            for k, rows in self.frames.items():
                I[rows] *= self.extra[f"frame{k}"] ** 2
            return I, None
        J, column = np.zeros((len(I), len(names))), {name: j for j, name in enumerate(names)}
        slim, slim_A, slim_M = (v if v is None else v.astype(np.complex64) for v in slopes)

        def work(p):
            f, dS = self.parts[p][1], None
            if self.moving:
                turn, mosaicity = self._turn(p[0])
                dS = f.turning(turn, mosaicity)
            F, A = self._factors(p, factors)
            value, by_t, B, D = f.derivatives(F, thickness, dS, A)
            index, other = self.where[p]
            conjugate = other != self.inverted
            # sum the conjugates of both kinds, so that each needs only one product
            def project(B, slim):
                return (B[:, ~conjugate] @ slim[index[~conjugate]].conj()
                        + B[:, conjugate] @ slim[index[conjugate]]).real
            grad = project(B, slim)
            if slim_A is not None:
                grad = grad + project(1j * B, slim_A)
            if slim_M is not None:
                for a in range(3):
                    grad = grad + project(-1j * B * self.along[p][:, a], slim_M[:, a])
            return value, by_t, 2 * grad, D
        parts = self._over_frames(work)
        for (k, j), (rows, _) in self.parts.items():
            value, by_t, grad, D = parts[k, j]
            I[rows] += shares[j] * value
            J[rows, :n] += shares[j] * grad
            J[rows, column["thickness"]] += shares[j] * by_t
            if self.twin:
                for i in range(1, len(shares)):
                    J[rows, column[f"twin{i + 1}"]] += value * ((i == j) - (j == 0))
            for i, name in enumerate((f"turn{k}a", f"turn{k}b", "mosaicity")):
                if name in column:
                    J[rows, column[name]] += shares[j] * D[:, i]
        for k, rows in self.frames.items():
            scale = self.extra[f"frame{k}"]
            J[rows] *= scale**2
            J[rows, column[f"frame{k}"]] = 2 * scale * I[rows]
            I[rows] *= scale**2
        return I, J

    def scan(self, thicknesses, inverted=False):
        """wR2 of every thickness, with the best scale of each frame; the model stays."""
        self.inverted = bool(inverted)
        try:
            factors = self._structure_factors()[0]
            parts = self._over_frames(lambda p: self._intensities(p, factors, thicknesses))
        finally:
            self.inverted = False
        shares, every = self.shares(), np.zeros((len(thicknesses), len(self.data)))
        for (k, j), (rows, _) in self.parts.items():
            every[:, rows] += shares[j] * parts[k, j]
        w = 1 / (self.data.sigma**2 + (self.weights[0] * np.maximum(self.data.I, 0)) ** 2)
        left, scales = 0.0, {}
        for k, rows in self.frames.items():
            I, wk, y = every[:, rows], w[rows], self.data.I[rows]
            scale = np.maximum(I @ (wk * y) / (I**2 @ wk), 0)
            left = left + ((scale[:, None] * I - y) ** 2) @ wk
            scales[k] = np.sqrt(scale)
        return np.sqrt(left / (w * self.data.I**2).sum()), scales

    def set_thickness(self, thickness, scales):
        self.extra["thickness"] = float(thickness)
        for k, v in scales.items():
            self.extra[f"frame{k}"] = float(v)

    def best_thickness(self, low=20.0, high=2000.0, count=100, inverted=False):
        """Scan and take the best, then once more around it. Returns the first scan."""
        grid = np.linspace(low, high, count)
        wR, scales = self.scan(grid, inverted)
        j = int(wR.argmin())
        fine = np.linspace(grid[max(j - 1, 0)], grid[min(j + 1, count - 1)], 21)
        closer, scales = self.scan(fine, inverted)
        j = int(closer.argmin())
        self.set_thickness(fine[j], {k: v[j] for k, v in scales.items()})
        return grid, wR

    def compare_hands(self, thicknesses=(20.0, 2000.0, 100)):
        """The model and its inverse, each with its own best thickness and scales. Returns wR2, R1
        of the observed reflections and thickness of both, on how many reflections with a
        difference each is nearer to the data, and how many standard deviations the difference
        between these numbers is from chance. The refinement is left as it was."""
        before, out, misfit = dict(self.extra), [], []
        try:
            for inverted in (False, True):
                self.best_thickness(*thicknesses, inverted=inverted)
                self.inverted = inverted
                Ic = self.calculate()[0]
                s = self.statistics(Ic)
                out.append((s["wR2"], s["R1"], self.extra["thickness"]))
                misfit.append(abs(self.data.I - Ic) / self.data.sigma)
        finally:
            self.inverted, self.extra = False, before
        gap = misfit[1] - misfit[0]
        nearer = int((gap > 1e-6).sum()), int((gap < -1e-6).sum())
        return out, nearer, (nearer[0] - nearer[1]) / max(np.sqrt(sum(nearer)), 1)

    def frame_table(self, Ic):
        """(frame, reflections, observed ones, their R1) of every frame."""
        d, out = self.data, []
        Fo, Fc = np.sqrt(np.maximum(d.I, 0)), np.sqrt(np.maximum(Ic, 0))
        seen = d.I > self.observed * d.sigma
        for k, rows in self.frames.items():
            mine = rows[seen[rows]]
            total = Fo[mine].sum()
            out.append((k, len(rows), len(mine),
                        float(abs(Fo - Fc)[mine].sum() / total) if total else float("nan")))
        return out

