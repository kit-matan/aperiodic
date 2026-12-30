"""Reverse Monte Carlo: a large box of atoms, moved at random until its scattering is what was
measured, diffuse part included.

What is measured depends on the numbers h of pairs of atoms at each distance, one histogram for
each pair of elements, in straight lines (Keen, J. Appl. Cryst. 34, 172 (2001)):

    G(r) = sum over i, j of c_i c_j b_i b_j [g_ij(r) - 1]                               barn
    F(Q) = rho  integral of 4 pi r^2 G(r) sin(Qr)/(Qr) dr                               barn

and D(r) = 4 pi r rho G(r) / (sum c b)^2 is what `pairs.py` fits. Each curve is a matrix times h.
Its many points say far less than their number, since a curve that ends at Q and is known up to r
holds about Q r / pi numbers, so matrix and data are first brought to that many rows. A move
then changes chi^2 by a few hundred short sums.

The Bragg peaks come from the structure factors of the box at the nodes of the average lattice,
averaged over the operations of the average structure: the atoms, folded into one cell and seen by
all its operations. The profile of each reflection is that of a refinement of the average
structure.

A move is kept if it lowers chi^2/2 + E/kT, and otherwise with the probability exp(-increase). E is
that of bonds and angles, if they are given strengths; distances may also have hard limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import kernels
from .scattering import scattering_factor

BOLTZMANN = 8.617333262e-5       # eV/K
SMALL = 1e-7                     # of the largest: parts of a matrix that are left out


class Box:
    """Atoms at `x` (fractions of the box) of the elements `kind`, numbers into `elements`."""

    def __init__(self, direct, x, kind, elements, step=0.02, reach=None):
        self.direct = np.asarray(direct, float)
        self.x = np.asarray(x, float) % 1.0
        self.kind = np.asarray(kind, np.int64)
        self.elements = list(elements)
        self.volume = abs(np.linalg.det(self.direct))
        half = 0.5 / np.linalg.norm(np.linalg.inv(self.direct), axis=0).max()
        if reach is not None and reach > half * (1 + 1e-9):
            raise ValueError(f"the box is too small for distances up to {reach:g} A: they are "
                             f"counted up to {half:.3f}, half its smallest width")
        self.step = step
        self.bins = int((reach or half) / step + 1e-9)
        self.reach = self.bins * step
        self.r = (np.arange(self.bins) + 0.5) * step
        n = len(self.elements)
        self.pairs = [(a, b) for a in range(n) for b in range(a, n)]
        self.pair = np.zeros((n, n), np.int64)
        for p, (a, b) in enumerate(self.pairs):
            self.pair[a, b] = self.pair[b, a] = p

    def __len__(self):
        return len(self.x)

    @property
    def shares(self):
        return np.bincount(self.kind, minlength=len(self.elements)) / len(self)

    def name(self, p):
        return "-".join(self.elements[k] for k in self.pairs[p])

    def between(self, i, j):
        """The shortest vectors from atoms i to atoms j."""
        d = self.x[j] - self.x[i]
        return (d - np.round(d)) @ self.direct

    def histogram(self):
        """Pairs of atoms at each distance: (pairs of elements, bins)."""
        h = np.zeros(len(self.pairs) * self.bins)
        for i in range(len(self) - 1):
            j = np.arange(i + 1, len(self))
            r = np.linalg.norm(self.between(i, j), axis=1)
            at = (r / self.step).astype(np.int64)
            on = at < self.bins
            h += np.bincount(self.pair[self.kind[i], self.kind[j[on]]] * self.bins + at[on],
                             minlength=len(h))
        return h.reshape(-1, self.bins)

    def partial(self, h):
        """g_ij(r) from the histogram."""
        n = self.shares * len(self)
        shell = 4 / 3 * np.pi * self.step**3 * np.diff(np.arange(self.bins + 1.0) ** 3)
        many = np.array([n[a] * n[b] / (2 if a == b else 1) for a, b in self.pairs])
        return h * self.volume / (np.maximum(many, 1e-30)[:, None] * shell)


# What was measured ----------------------------------------------------------------------------
@dataclass
class Curve:
    """A measured curve, and what makes it from the histogram: data = scale (matrix h + rest)."""
    name: str
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    matrix: np.ndarray                   # (points, pairs of elements x bins)
    rest: np.ndarray
    scale: float = 1.0
    span: tuple | None = None            # in which the scale is fitted
    kind: str = "G"

    def __post_init__(self):
        whole = np.column_stack([self.matrix, self.rest, self.y]) / self.sigma[:, None]
        short = compressed(whole)
        self.short, self.short_rest, self.target = short[:, :-2], short[:, -2], short[:, -1]

    def start(self, box, h):
        return self.short @ h.ravel() + self.short_rest

    def curve(self, h):
        return self.scale * (self.matrix @ h.ravel() + self.rest)


@dataclass
class Bragg:
    """The Bragg peaks of a powder pattern: data = background + scale x profiles I, with the
    intensity I of each reflection from the amplitudes of the box at the indices `waves` of
    its own lattice, `turns` of these to the amplitude and `back` of their conjugates."""
    name: str
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    background: np.ndarray
    profiles: object                     # sparse (points, reflections)
    multiplicity: np.ndarray
    waves: np.ndarray                    # (waves, 3) integers
    of: np.ndarray                       # the reflection of each, in rising order
    turns: np.ndarray                    # complex
    back: np.ndarray
    factors: np.ndarray                  # (elements, reflections)
    scale: float = 1.0
    span: tuple | None = None
    kind: str = "Bragg"

    def __post_init__(self):
        weighted = self.profiles.multiply(self.multiplicity[None] / self.sigma[:, None]).tocsc()
        whole = np.column_stack([weighted.toarray(), (self.y - self.background) / self.sigma])
        short = compressed(whole)
        self.short, self.target = short[:, :-1], short[:, -1]

    def amplitudes(self, box):
        """Of the box, for each wave: the sum over its atoms, a cell's share of it."""
        out = np.zeros(len(self.waves), complex)
        for i in range(0, len(box), 256):
            f = self.factors[box.kind[i:i + 256]][:, self.of]
            out += (f * np.exp(2j * np.pi * (box.x[i:i + 256] @ self.waves.T))).sum(0)
        return out

    def structure_factors(self, waves):
        F = self.turns * waves + self.back * waves.conj()
        n = len(self.multiplicity)
        return np.bincount(self.of, F.real, n) + 1j * np.bincount(self.of, F.imag, n)

    def intensity(self, waves):
        return np.abs(self.structure_factors(waves)) ** 2

    def curve(self, box):
        return self.background + self.scale * (self.profiles @ (
            self.multiplicity * self.intensity(self.amplitudes(box))))


def compressed(A):
    """R of as few rows as possible with R^T R = A^T A, to `SMALL`."""
    A = np.asarray(A, float)
    size, n = np.linalg.norm(A), min(A.shape)
    rng, rank, B = np.random.default_rng(0), 100, A
    while rank < 0.7 * n:                         # beyond, a guess gains nothing
        Q = np.linalg.qr(A @ rng.standard_normal((A.shape[1], rank)))[0]
        short = Q.T @ A
        if np.linalg.norm(A - Q @ short) < SMALL * size:
            B = short
            break
        rank *= 2
    if B.shape[0] > B.shape[1]:
        B = np.linalg.qr(B, mode="r")
    w, V = np.linalg.eigh(B @ B.T)
    return np.ascontiguousarray(V[:, w > SMALL**2 * w[-1]].T @ B)


# Matrices of the curves -----------------------------------------------------------------------
KINDS = ("G", "D", "F", "S")


def lengths(box, radiation, q=None):
    """b of each element: 10^-12 cm for neutrons, electrons for X-rays; (elements, q) or
    (elements,)."""
    f = np.array([scattering_factor(e, np.zeros(1) if q is None else q / (4 * np.pi),
                                    radiation).real for e in box.elements])
    f = f / 10 if radiation == "neutron" else f
    return f[:, 0] if q is None else f


def _waves(box, q, spread):
    """sin(q r)/(q r) for each pair of elements at the middle of each bin, as an average over the
    bin and over the Gaussians of mean square width `spread`: (pairs, q, bins)."""
    waves = np.sinc(np.outer(q, box.r) / np.pi) * np.sinc(q * box.step / 2 / np.pi)[:, None]
    return np.array([waves * np.exp(-0.5 * spread[a] * q**2 - 0.5 * spread[b] * q**2)[:, None]
                     for a, b in box.pairs])


def _ball(q, R):
    """The integral of 4 pi r^2 sin(qr)/(qr) up to R."""
    t = q * R
    return 4 * np.pi * R**3 * np.where(t > 1e-2, (np.sin(t) - t * np.cos(t))
                                       / np.maximum(t, 1e-2) ** 3, 1 / 3 - t * t / 30)


def reciprocal(box, q, radiation, spread, normal=False):
    """(matrix, rest) of F(Q), or of S(Q) - 1 = F(Q) / <b>^2 without the atoms themselves."""
    b, c, n = lengths(box, radiation, q), box.shares, len(box)
    waves = _waves(box, q, spread)
    mean = c @ b
    unit = 1 / mean**2 if normal else np.ones(len(q))
    matrix = np.hstack([(2 / n * b[i] * b[j] * unit)[:, None] * w
                        for (i, j), w in zip(box.pairs, waves)])
    return matrix, -n / box.volume * mean**2 * unit * _ball(q, box.reach)


def real(box, r, radiation, spread, qmax=None, qdamp=0.0, normal=False):
    """(matrix, rest) of G(r), or of D(r). With `qmax` as a measurement that ended there."""
    b, c, n = lengths(box, radiation), box.shares, len(box)
    if qmax:
        # through Q and back, with as many nodes as the fastest wave needs
        nodes = int(np.ceil(qmax * (box.reach + r[-1]) / np.pi)) + 24
        q, w = np.polynomial.legendre.leggauss(nodes)
        q, w = qmax / 2 * (q + 1), qmax / 2 * w
        waves = _waves(box, q, spread)
        back = np.sinc(np.outer(r, q) / np.pi) * w * q**2 / (2 * np.pi**2)
        shells = [box.volume / n * (back @ v) for v in waves]
        whole = back @ _ball(q, box.reach)
    else:
        shells = [_direct(box, r, spread[i] + spread[j]) for i, j in box.pairs]
        whole = np.ones(len(r))
    mean = c @ b
    unit = np.ones(len(r))
    if normal:
        unit = 4 * np.pi * r * n / box.volume / mean**2
    unit = unit * np.exp(-0.5 * (qdamp * r) ** 2)
    matrix = np.hstack([(2 / n * b[i] * b[j] * unit)[:, None] * v
                        for (i, j), v in zip(box.pairs, shells)])
    return matrix, -mean**2 * unit * whole


def _direct(box, r, width):
    """V/N over the shell of each bin, drawn at r: as a line between the bins, or as Gaussians."""
    shell = 4 * np.pi * box.r * box.step
    if width > 0:
        g = np.exp(-0.5 * (r[:, None] - box.r) ** 2 / width) \
            - np.exp(-0.5 * (r[:, None] + box.r) ** 2 / width)
        g *= box.step / np.sqrt(2 * np.pi * width) / r[:, None]
    else:
        g = np.maximum(0, 1 - np.abs(r[:, None] - box.r) / box.step) / box.r
    return box.volume / len(box) * g / shell


def within_box(q, y, R):
    """F(Q) as it would be if G(r) ended at R: what a box can answer for. Below the first point the
    curve is taken to stay as it is there, and to be zero beyond the last."""
    step = min(np.diff(q).min(), np.pi / R / 12)
    fine = np.arange(0, q[-1] + step / 2, step)
    value = np.interp(fine, q, y)
    weight = np.full(len(fine), step)
    weight[[0, -1]] /= 2
    less = np.subtract.outer(q, fine)
    more = np.add.outer(q, fine)
    kernel = R / np.pi * (np.sinc(less * R / np.pi) - np.sinc(more * R / np.pi))
    return kernel @ (weight * fine * value) / q


# The walk -------------------------------------------------------------------------------------
@dataclass
class Movers:
    """What moves as one: an atom, or a molecule. `shift` is the largest step in A of each, `turn`
    the largest angle in radians; `swap` holds the atoms of two elements that may change places,
    which they do in the part `share` of the moves."""
    members: list
    shift: np.ndarray
    turn: np.ndarray
    swap: tuple = ((), ())
    share: float = 0.0

    def arrays(self):
        start = np.cumsum([0] + [len(m) for m in self.members])
        return (np.asarray(start, np.int64), np.concatenate(self.members).astype(np.int64),
                np.asarray(self.shift, float), np.asarray(self.turn, float),
                np.asarray(self.swap[0], np.int64), np.asarray(self.swap[1], np.int64),
                float(self.share))


@dataclass
class Bonds:
    """Pairs of atoms that stay together: (i, j) with least and greatest distance, and strength,
    steepness and length of a Morse potential D [1 - exp(-a (r - r0))]^2, in units of kT."""
    pairs: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int64))
    terms: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))


@dataclass
class Angles:
    """(centre, i, j) with K and cos(angle) of K/2 (cos - cos0)^2, K in units of kT."""
    triples: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))
    terms: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))


class Walk:
    """A box on its way to the measured curves `data`; `closest` are the least distances, elements
    by elements. Each scale with a span is fitted after every `refit` accepted moves."""

    def __init__(self, box, data, movers, closest=None, bonds=None, angles=None, seed=0,
                 refit=100):
        self.box, self.data, self.movers = box, list(data), movers
        self.bonds, self.angles = bonds or Bonds(), angles or Angles()
        n = len(box.elements)
        self.closest = np.zeros((n, n)) if closest is None else np.asarray(closest, float)
        self.rng, self.refit = np.random.default_rng(seed), int(refit)
        self.tried = self.accepted = self.refused = 0
        curves = [d for d in self.data if isinstance(d, Curve)]
        peaks = [d for d in self.data if isinstance(d, Bragg)]
        self.order = curves + peaks
        self.ends = np.cumsum([0] + [len(d.target) for d in self.order])
        self.target = np.concatenate([d.target for d in self.order] or [np.zeros(0)])
        self.split = int(self.ends[len(curves)])
        self.columns = np.ascontiguousarray(np.vstack(
            [d.short for d in curves] or [np.zeros((0, len(box.pairs) * box.bins))]).T, np.float32)
        self.scale = np.array([d.scale for d in self.order], float)
        self.span = np.array([d.span or (d.scale, d.scale) for d in self.order],
                             float).reshape(-1, 2)
        self._join(peaks)
        self.reset()

    def _join(self, peaks):
        """The reflections of all patterns one after the other."""
        n, at = sum(len(d.multiplicity) for d in peaks), 0
        self.rows = np.zeros((n, len(self.target) - self.split), np.float32)
        for d, start in zip(peaks, self.ends[len(self.order) - len(peaks):] - self.split):
            m = len(d.multiplicity)
            self.rows[at:at + m, start:start + len(d.target)] = d.short.T
            at += m
        starts = np.cumsum([0] + [len(d.multiplicity) for d in peaks])
        self.waves = np.concatenate([d.waves for d in peaks] or [np.zeros((0, 3))]).astype(np.int64)
        self.of = np.concatenate([d.of + a for d, a in zip(peaks, starts)]
                                 or [np.zeros(0)]).astype(np.int64)
        turns = [np.stack([d.turns.real, d.turns.imag, d.back.real, d.back.imag], axis=1)
                 for d in peaks]
        self.turns = np.concatenate(turns or [np.zeros((0, 4))])
        self.factors = np.ascontiguousarray(np.hstack(
            [d.factors for d in peaks] or [np.zeros((len(self.box.elements), 0))]))

    def reset(self):
        """Everything that follows from the atoms, afresh."""
        self.h = self.box.histogram().ravel()
        F = [d.structure_factors(d.amplitudes(self.box)) for d in self.order
             if isinstance(d, Bragg)]
        self.F = np.concatenate(F or [np.zeros(0, complex)]).view(float).reshape(-1, 2).copy()
        rest = [d.short_rest for d in self.order if isinstance(d, Curve)]
        self.m = np.concatenate([self.h @ self.columns + np.concatenate(rest or [np.zeros(0)]),
                                 (self.F**2).sum(1) @ self.rows])

    @property
    def costs(self):
        """chi^2 of each curve, as far as the curve could be better or worse with these atoms."""
        return np.add.reduceat(self._left(self.m) ** 2, self.ends[:-1]) if len(self.order) \
            else np.zeros(0)

    def _left(self, m):
        return np.repeat(self.scale, np.diff(self.ends)) * m - self.target

    def fit_scales(self):
        for k, (a, b) in enumerate(zip(self.ends, self.ends[1:])):
            low, high = self.span[k]
            if high > low:
                m = self.m[a:b]
                self.scale[k] = np.clip(m @ self.target[a:b] / (m @ m), low, high)

    def energy(self):
        """Of all bonds and angles, in units of kT."""
        return self._energy(np.arange(len(self.bonds.pairs)), np.arange(len(self.angles.triples)))

    def _energy(self, bonds, angles):
        total = 0.0
        if len(bonds):
            (i, j), (_, _, D, a, r0) = self.bonds.pairs[bonds].T, self.bonds.terms[bonds].T
            r = np.linalg.norm(self.box.between(i, j), axis=1)
            total += np.sum(D * (1 - np.exp(-a * (r - r0))) ** 2)
        if len(angles):
            (c, i, j), (K, cos0) = self.angles.triples[angles].T, self.angles.terms[angles].T
            u, v = self.box.between(c, i), self.box.between(c, j)
            cos = (u * v).sum(1) / np.sqrt((u * u).sum(1) * (v * v).sum(1))
            total += np.sum(0.5 * K * (cos - cos0) ** 2)
        return total

    def run(self, moves):
        """Try so many moves."""
        u = self.rng.random((moves, 7))
        if kernels.loops is not None:
            b, t = self.box, self
            accepted, refused = kernels.loops.walk(
                (b.x, b.kind, np.ascontiguousarray(b.direct), b.pair, b.step, b.bins,
                 np.ascontiguousarray(t.closest)),
                (t.h, t.columns, t.F, t.waves, t.of, t.turns, t.factors, t.rows),
                (t.m, t.target, t.ends.astype(np.int64), t.scale, t.span, t.refit,
                 self.accepted % t.refit),
                (t.bonds.pairs, t.bonds.terms, t.angles.triples, t.angles.terms),
                t.movers.arrays(), u)
        else:
            accepted, refused = self._run(u)
        self.tried += moves
        self.accepted += accepted
        self.refused += refused

    # The same in NumPy
    def _run(self, u):
        box, movers = self.box, self.movers
        into = np.linalg.inv(box.direct)
        accepted = refused = 0
        for row in u:
            if row[0] < movers.share:
                a, b = movers.swap
                M = np.array([a[int(row[1] * len(a))], b[int(row[3] * len(b))]])
                new = box.x[M[::-1]]
            else:
                k = int(row[1] * len(movers.members))
                M = np.asarray(movers.members[k])
                shift, turn = movers.shift[k], movers.turn[k]
                if shift > 0 and (turn <= 0 or row[2] < 0.5):
                    new = box.x[M] + _in_ball(row[3:6], shift) @ into
                else:
                    centre = box.x[M].mean(0)
                    new = centre + (box.x[M] - centre) @ (
                        box.direct @ _rotation(_in_ball(row[3:6], turn)).T @ into)
            done = self._try(M, new, row[6])
            accepted += done > 0
            refused += done < 0
            if done > 0 and (self.accepted + accepted) % self.refit == 0:
                self.fit_scales()
        return accepted, refused

    def _distances(self, x, others):
        d = self.box.x[others] - x
        return np.linalg.norm((d - np.round(d)) @ self.box.direct, axis=1)

    def _try(self, M, new, chance):
        """1: the move is made; 0: it is not; -1: it is against the limits."""
        box, bonds = self.box, self.bonds
        others = np.setdiff1d(np.arange(len(box)), M)
        change = np.zeros(len(self.h))
        old = box.x[M].copy()
        for i, a, b in zip(M, old, new):
            before, after = self._distances(a, others), self._distances(b, others)
            least = self.closest[box.kind[i], box.kind[others]]
            if ((after < least) & (after < before)).any():
                return -1
            pair = box.pair[box.kind[i], box.kind[others]] * box.bins
            for r, sign in ((before, -1.0), (after, 1.0)):
                at = (r / box.step).astype(np.int64)
                on = at < box.bins
                change += np.bincount(pair[on] + at[on], minlength=len(change)) * sign
        mine = np.flatnonzero(np.isin(bonds.pairs, M).any(1))
        around = np.flatnonzero(np.isin(self.angles.triples, M).any(1))
        low, high = bonds.terms[mine, 0], bonds.terms[mine, 1]

        def outside():
            r = np.linalg.norm(box.between(*bonds.pairs[mine].T), axis=1)
            return np.maximum(np.maximum(low - r, r - high), 0)
        was, energy = outside(), self._energy(mine, around)
        box.x[M] = new
        now = outside()
        if ((now > 0) & (now > was)).any():
            box.x[M] = old
            return -1
        rise = self._energy(mine, around) - energy
        F = self.F[:, 0] + 1j * self.F[:, 1]
        turns, back = self.turns.view(complex).T
        for i, a, b in zip(M, old, new):
            e = np.exp(2j * np.pi * (self.waves @ b)) - np.exp(2j * np.pi * (self.waves @ a))
            e = turns * e + back * e.conj()
            n = len(F)
            F += self.factors[box.kind[i]] * (np.bincount(self.of, e.real, n)
                                              + 1j * np.bincount(self.of, e.imag, n))
        I = np.abs(F) ** 2 - (self.F**2).sum(1)
        m = self.m + np.concatenate([change.astype(np.float32) @ self.columns,
                                     I.astype(np.float32) @ self.rows])
        rise += (np.sum(self._left(m) ** 2) - np.sum(self._left(self.m) ** 2)) / 2
        if rise > 0 and chance >= np.exp(-rise):
            box.x[M] = old
            return 0
        self.m[:], self.F[:] = m, np.stack([F.real, F.imag], axis=1)
        self.h += change
        return 1


def _in_ball(u, radius):
    """A point in a ball from three numbers between 0 and 1."""
    r, z, phi = radius * np.cbrt(u[0]), 1 - 2 * u[1], 2 * np.pi * u[2]
    s = np.sqrt(max(0.0, 1 - z * z))
    return r * np.array([s * np.cos(phi), s * np.sin(phi), z])


def _rotation(w):
    """The matrix of the rotation about w by |w|."""
    angle = np.linalg.norm(w)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = w / angle
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
