"""Diffuse scattering of single crystals: what the pairs of neighbours do together that the
average structure does not show.

The intensity of a unit cell beyond the Bragg peaks is a sum over pairs of places a and b,

    I(h) = sum  Re f_i f_j* exp(2 pi i h.(x_i - x_j)) [ P_ij exp(-2 pi i h.s_ij - D/2)
                                                       - c_i c_j exp(-2 pi^2 h(U_i + U_j)h) ],

where i and j are the kinds of atoms on a and b, c_i their occupancies, P_ij = c_i c_j + K_ij how
often they are there together, s_ij what is added to the vector from a to b, and
D/2 = 2 pi^2 h (U_i + U_j - 2 C) h, with C = <u_a u_b> the covariance of the displacements
(T. Weber, A. Simonov, Z. Krist. 227 (2012) 238). Moments add, for neutrons,

    p^2 f_i f_j S_kl (d_kl - q_k q_l),   S_kl = <M_ak M_bl> - <M_ak><M_bl>

(N. Roth et al., IUCrJ 5 (2018) 410). A pair stands for all that the space group makes of it; the
symmetry that it keeps limits K, s, C and S. The pair of a place with itself is always there: it
gives what atoms scatter that know nothing of each other.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .lookup import echelon
from .scattering import MAGNETIC_LENGTH, magnetic_form_factor
from .structure import Structure, u_matrix, u_vector

NEAR = 0.3                       # A: closer sites are one place
SAME = 0.02                      # A
BLOCK = 20000                    # points at a time
SIX = ("11", "22", "33", "12", "13", "23")


def _quadratic(v):
    """The numbers that six components of a symmetric tensor are multiplied with."""
    x, y, z = v.T
    return np.stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z], axis=1)


@dataclass
class Place:
    """The atoms that share a place, or stand in for each other there."""
    atoms: list                      # their numbers in the structure
    x: np.ndarray                    # of the first
    full: bool                       # one of them is always there


def places_of(structure):
    """The places of the asymmetric unit."""
    if structure.group.modulated or structure.subsystems:
        raise ValueError("diffuse scattering needs an average structure without modulation: "
                         "describe it in a larger cell")
    out, cell = [], structure.cell
    for i, a in enumerate(structure.atoms):
        if a.aspherical or len(a.anharmonic):
            raise ValueError(f"{a.label}: the average structure may have neither multipoles nor "
                             "anharmonic atoms here")
        for p in out:
            d = a.x - p.x
            if np.linalg.norm(d @ cell.direct) < NEAR:
                p.atoms.append(i)
                break
        else:
            out.append(Place([i], a.x.copy(), False))
    for p in out:
        share = sum(structure.atoms[i].occ for i in p.atoms)
        if share > 1.001:
            raise ValueError(f"{structure.atoms[p.atoms[0]].label}: its place is taken "
                             f"{share:.3f} times")
        p.full = share > 0.999
    return out


class Pair:
    """A place, a place at a vector from it, and what the two have to do with each other.

    `raw` holds K, s, C and S as far as they are asked for; `free` are the few numbers that symmetry
    leaves of them, named in `names`."""

    def __init__(self, structure, places, a, b, vector, occupation=False, shift=False,
                 together=None, spins=None):
        self.structure, self.a, self.b = structure, a, b
        cell, ops = structure.cell, structure.group.operations
        A, B = places[a], places[b]
        want = A.x + np.asarray(vector, float)
        best = None
        for op in ops:
            x = op.R3 @ B.x + op.v[:3]
            n = np.round(want - x)
            d = np.linalg.norm((x + n - want) @ cell.direct)
            if best is None or d < best[0] - 1e-6:
                best = d, op, n
        self.off, self.op, self.lattice = best
        self.x1, self.x2 = A.x, self.op.R3 @ B.x + self.op.v[:3] + self.lattice
        self.vector = self.x2 - self.x1
        self.distance = float(np.linalg.norm(self.vector @ cell.direct))
        self.itself = self.distance < SAME
        atoms = structure.atoms
        self.first, self.second = [atoms[i] for i in A.atoms], [atoms[i] for i in B.atoms]
        self.p1 = [a.get() for a in self.first]
        self.p2 = [structure.transform(a, a.get(), self.op, -self.lattice) for a in self.second]
        self.name = f"{self.first[0].label}-{self.second[0].label}(" \
            + ",".join(f"{v:.4g}" for v in self.vector + 0.0) + ")"
        self.together, self.spins = together, spins
        n, m = len(self.first), len(self.second)
        self.c1 = np.array([a.occ for a in self.first])
        self.c2 = np.array([a.occ for a in self.second])
        spread = np.outer(self.c1 * (1 - self.c1), self.c2 * (1 - self.c2)) ** .5
        self.spread = np.where(spread > 1e-9, spread, 0)
        if self.itself:
            self.K = np.diag(self.c1) - np.outer(self.c1, self.c2)
        self.filled = A.full and B.full          # then the mean vector is that between the places
        sizes = [n * m if occupation and self.spread.any() else 0,
                 3 * n * m if shift and (n * m > 1 or not self.filled) else 0,
                 {None: 0, "same": 1, "tensor": 6}[together],
                 {None: 0, "same": 1, "tensor": 6}[spins]]
        ends = np.cumsum([0, *sizes])
        self.of = {k: slice(ends[i], ends[i + 1]) for i, k in enumerate("KsCS")}
        self.count = int(ends[-1])
        self._symmetry(places, A, B)
        self.raw = np.zeros(self.count)

    # Symmetry --------------------------------------------------------------------------------
    def _symmetry(self, places, A, B):
        """The operations that keep the pair, straight or reversed, and what they leave free."""
        ops, cell, n, m = self.structure.group.operations, self.structure.cell, \
            len(self.first), len(self.second)
        self.kept, reverse, maps = 0, False, []
        for op in ops:
            y1, y2 = (op.R3 @ x + op.v[:3] for x in (self.x1, self.x2))
            for back in (False, True):
                if back and self.a != self.b:
                    continue
                t1, t2 = (self.x2, self.x1) if back else (self.x1, self.x2)
                shift = np.round(t1 - y1)
                if max(np.linalg.norm((y1 + shift - t1) @ cell.direct),
                       np.linalg.norm((y2 + shift - t2) @ cell.direct)) < SAME:
                    self.kept += not back
                    reverse |= back
                    maps.append((op, back))
        self.images = 1 if reverse else 2
        P = np.zeros((self.count, self.count))
        lengths, rec = cell.lengths, cell.reciprocal_lengths
        for op, back in maps:
            R = op.R3.astype(float)
            RU = R * rec / rec[:, None]
            RM = op.time * op.det * R * lengths[:, None] / lengths
            M = np.zeros_like(P)
            for e in range(self.count):
                v = np.zeros(self.count)
                v[e] = 1
                K, s = v[self.of["K"]], v[self.of["s"]].reshape(-1, 3)
                C, S = v[self.of["C"]], v[self.of["S"]]
                if back:
                    K = K.reshape(n, m).T.ravel() if len(K) else K
                    s = -s.reshape(n, m, 3).transpose(1, 0, 2).reshape(-1, 3) if len(s) else s
                if len(C) == 6:
                    C = u_vector(RU @ u_matrix(C) @ RU.T)
                if len(S) == 6:
                    S = u_vector(RM @ u_matrix(S) @ RM.T)
                M[:, e] = np.concatenate([K, (s @ R.T).ravel(), C, S])
            P += M / len(maps)
        if self.of["K"].stop:                    # a full place: one atom more is another less
            left = np.eye(n) - (np.ones((n, n)) / n if A.full else 0)
            right = np.eye(m) - (np.ones((m, m)) / m if B.full else 0)
            P[self.of["K"], self.of["K"]] = np.kron(left, right) @ P[self.of["K"], self.of["K"]]
        if self.of["s"].stop > self.of["s"].start and self.filled:
            c = np.outer(self.c1, self.c2).ravel()       # only the differences count
            block = self.of["s"]
            P[block, block] = np.kron(np.eye(n * m) - np.ones(n * m)[:, None] * c, np.eye(3)) \
                @ P[block, block]
        rows, at = echelon(P.T) if self.count else (np.zeros((0, 0)), [])
        names, units = [], []
        for k in at:
            if k < self.of["K"].stop:
                i, j = divmod(k, m)
                names.append(f"correlation[{self.first[i].label}-{self.second[j].label}]")
                units.append(self.spread[i, j] or 1.0)
            elif k < self.of["s"].stop:
                ij, c = divmod(k - self.of["s"].start, 3)
                i, j = divmod(ij, m)
                names.append(f"shift[{self.first[i].label}-{self.second[j].label}].{'xyz'[c]}")
                units.append(1.0)
            else:
                kind = "C" if k < self.of["C"].stop else "S"
                word = {"C": "together", "S": "spins"}[kind]
                block = self.of[kind]
                names.append(word + (SIX[k - block.start] if block.stop - block.start == 6 else ""))
                units.append(1.0)
        self.names, self.basis = names, (rows * np.array(units)[:, None]).T
        self.lead, self.units = at, np.array(units)

    @property
    def free(self):
        return self.raw[self.lead] / self.units if self.count else np.zeros(0)

    @free.setter
    def free(self, values):
        self.raw = self.basis @ np.asarray(values, float)

    def joint(self):
        """How often each kind of atom on the first place is there with each on the second."""
        K = self.K if self.itself else np.zeros((len(self.first), len(self.second)))
        block = self.of["K"]
        if block.stop > block.start:
            K = self.raw[block].reshape(K.shape)
        return np.outer(self.c1, self.c2) + K

    def shifts(self):
        """What is added to the vector of each combination of atoms. Between places that are always
        filled the mean over all combinations, as often as they occur, is zero."""
        block = self.of["s"]
        if block.stop == block.start:
            return np.zeros((len(self.first) * len(self.second), 3))
        s = self.raw[block].reshape(-1, 3)
        return s - self.joint().ravel() @ s if self.filled else s

    # Intensity -------------------------------------------------------------------------------
    def term(self, H, f, fm, slopes):
        """The pair's own part of the sum at the points H, as real numbers, and its derivatives by
        `raw`. `f` and `fm`: the form factors of each atom by its label."""
        cell = self.structure.cell
        q4 = np.sum((H @ cell.reciprocal) ** 2, axis=1)              # |Q|^2 / 4 pi^2
        six = _quadratic(H * cell.reciprocal_lengths)
        def damping(a, p):
            U = p[4:5] if a.isotropic else p[4:10]
            return -2 * np.pi ** 2 * (q4 * U[0] if a.isotropic else six @ U)
        w1 = [damping(a, p) for a, p in zip(self.first, self.p1)]
        w2 = [damping(a, p) for a, p in zip(self.second, self.p2)]
        P, m, moves = self.joint(), len(self.second), self.shifts()
        out = np.zeros(len(H))
        d = np.zeros((len(H), self.count)) if slopes else None
        K, s, C, S = (self.of[k] for k in "KsCS")
        ways = 4 * np.pi ** 2 * (q4[:, None] if C.stop - C.start == 1 else six)
        tied = ways @ self.raw[C] if C.stop > C.start else 0.0
        if S.stop > S.start:
            q = H @ cell.reciprocal
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            if S.stop - S.start == 1:
                across = np.full((len(H), 1), 2 / 3)
            else:                                # e_k.e_l - (q.e_k)(q.e_l), e along the axes
                e = cell.direct / cell.lengths[:, None]
                g = e @ e.T
                across = np.array([g[0, 0], g[1, 1], g[2, 2], 2 * g[0, 1], 2 * g[0, 2],
                                   2 * g[1, 2]]) - _quadratic(q @ e.T)
            spins = MAGNETIC_LENGTH ** 2 * (across @ self.raw[S])
        for i, a in enumerate(self.first):
            for j, b in enumerate(self.second):
                ff = f[a.label] * np.conj(f[b.label])
                x = self.p1[i][1:4] - self.p2[j][1:4]
                if self.itself:
                    if i == j:
                        out += ff.real * P[i, j]
                    apart, both = np.exp(2j * np.pi * (H @ x)), np.exp(w1[i] + w2[j])
                    out -= (ff * apart).real * self.c1[i] * self.c2[j] * both
                    continue
                k = i * m + j
                move = moves[k]
                still = np.exp(w1[i] + w2[j])
                wave = np.exp(2j * np.pi * (H @ x))
                now = wave * np.exp(-2j * np.pi * (H @ move)) if move.any() else wave
                damp = still * np.exp(tied)
                one = (ff * now).real * damp
                out += P[i, j] * one - self.c1[i] * self.c2[j] * still * (ff * wave).real
                mm = fm[a.label] * fm[b.label] if S.stop > S.start and a.ion and b.ion else None
                if mm is not None:
                    waves = now.real * damp * mm
                    out += P[i, j] * waves * spins
                if not slopes:
                    continue
                if K.stop > K.start:
                    d[:, K.start + k] += one + (0 if mm is None else waves * spins)
                if s.stop > s.start:
                    turned = (ff * now).imag * damp
                    if mm is not None:
                        turned = turned + now.imag * damp * mm * spins
                    d[:, s.start + 3 * k:s.start + 3 * k + 3] += \
                        (2 * np.pi * P[i, j] * turned)[:, None] * H
                if C.stop > C.start:
                    whole = one if mm is None else one + waves * spins
                    d[:, C] += (P[i, j] * whole)[:, None] * ways
                if mm is not None:
                    d[:, S] += (MAGNETIC_LENGTH ** 2 * P[i, j] * waves)[:, None] * across
        if slopes and s.stop > s.start and self.filled:      # of the mean that is taken away
            whole = d[:, s].reshape(len(H), -1, 3).sum(1)
            d[:, s] -= (whole[:, None, :] * P.ravel()[:, None]).reshape(len(H), -1)
            if K.stop > K.start:
                d[:, K] -= whole @ self.raw[s].reshape(-1, 3).T
        return out, d


@dataclass
class Model:
    """The diffuse scattering of a structure with its pairs, in e^2 or fm^2 for a unit cell."""
    structure: Structure
    pairs: list
    moments: dict = field(default_factory=dict)      # the paramagnetic moment of each ion

    def __post_init__(self):
        self.places = places_of(self.structure)
        self.own = [Pair(self.structure, self.places, k, k, np.zeros(3))
                    for k in range(len(self.places))]
        known = []
        for p in self.pairs:
            for other in known:
                if self.same(p, other):
                    raise ValueError(f"pairs: {p.name} and {other.name} are the same by symmetry; "
                                     "give one of them")
            known.append(p)
        self.magnetic = bool(self.moments) or any(p.spins for p in self.pairs)
        if self.magnetic and self.structure.radiation != "neutron":
            raise ValueError("the scattering of moments needs neutrons")
        turns = {}
        real = not any(abs(np.imag(v)).max() > 1e-9
                       for v in self.factors(np.array([[0.5, 0, 0]]))[0].values())
        for op in self.structure.group.operations:
            R = op.R3.astype(int)
            key = tuple(R.ravel())
            if real:                                 # h and -h are the same then
                key = max(key, tuple((-R).ravel()))
            turns[key] = turns.get(key, 0) + 1
        self.turns = [(np.array(k).reshape(3, 3), n) for k, n in turns.items()]

    def same(self, p, other):
        """Whether symmetry makes one pair of the other."""
        if {p.a, p.b} != {other.a, other.b} or abs(p.distance - other.distance) > SAME:
            return False
        for op in self.structure.group.operations:
            y1, y2 = (op.R3 @ x + op.v[:3] for x in (p.x1, p.x2))
            for t1, t2 in ((other.x1, other.x2), (other.x2, other.x1)):
                n = np.round(t1 - y1)
                if max(np.linalg.norm((y1 + n - t1) @ self.structure.cell.direct),
                       np.linalg.norm((y2 + n - t2) @ self.structure.cell.direct)) < SAME:
                    return True
        return False

    @property
    def names(self):
        return [f"{p.name}.{n}" for p in self.pairs for n in p.names]

    def get(self):
        return np.concatenate([p.free for p in self.pairs]) if self.pairs else np.zeros(0)

    def set(self, values):
        at = 0
        for p in self.pairs:
            p.free = values[at:at + len(p.names)]
            at += len(p.names)

    def factors(self, H):
        """The form factors of the atoms, of the nucleus or electrons and of the moment."""
        st = self.structure
        stol = np.linalg.norm(H @ st.cell.reciprocal, axis=1) / 2
        f = {a.label: st._form_factor(a, stol) for a in st.atoms}
        fm = {a.label: magnetic_form_factor(a.ion, stol, a.g) for a in st.atoms if a.ion} \
            if self.magnetic else {}
        return f, fm

    def intensity(self, H, slopes=False):
        """At points H of reciprocal space, any numbers. With `slopes`, also the derivatives by
        the values of `get`."""
        H = np.atleast_2d(np.asarray(H, float))
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            parts = list(pool.map(lambda k: self._some(H[k:k + BLOCK], slopes),
                                  range(0, len(H), BLOCK)))
        I = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)
        return (I, np.concatenate([p[1] for p in parts])) if slopes else I

    def _some(self, H, slopes):
        f, fm = self.factors(H)
        out, d = np.zeros(len(H)), np.zeros((len(H), len(self.names))) if slopes else None
        for p in self.own:
            for R, n in self.turns:
                out += n / p.kept * p.term(H @ R, f, fm, False)[0]
            for a in p.first if self.magnetic else ():
                if a.ion:
                    mean = np.linalg.norm(a.moment / self.structure.cell.lengths
                                          @ self.structure.cell.direct)
                    m2 = max(self.moment_of(a) ** 2 - mean ** 2, 0)
                    out += len(self.structure.group) / p.kept * a.occ * m2 * 2 / 3 \
                        * (MAGNETIC_LENGTH * fm[a.label]) ** 2
        at = 0
        for p in self.pairs:
            for R, n in self.turns:
                y, dy = p.term(H @ R, f, fm, slopes)
                out += n * p.images / p.kept * y
                if slopes and p.count:
                    d[:, at:at + len(p.names)] += n * p.images / p.kept * (dy @ p.basis)
            at += len(p.names)
        return out, d

    def moment_of(self, atom):
        if atom.ion in self.moments:
            return float(self.moments[atom.ion])
        from .magnetic_pairs import effective_moment
        return effective_moment(atom.ion, atom.g)


def neighbours(structure, within):
    """The different pairs up to a distance, as (a, b, vector), nearest first."""
    places, cell, ops = places_of(structure), structure.cell, structure.group.operations
    reach = np.ceil(within * cell.reciprocal_lengths).astype(int) + 1
    steps = np.stack(np.meshgrid(*[np.arange(-n, n + 1) for n in reach], indexing="ij"),
                     -1).reshape(-1, 3)
    found, done = [], set()
    def key(a, x1, b, x2):
        n = np.floor(x1 + 1e-6)
        return a, b, *np.round(np.concatenate([x1 - n, x2 - n]) * 1999.37).astype(int).tolist()
    for a, A in enumerate(places):
        for b, B in enumerate(places[a:], a):
            seen = []
            for op in ops:
                x = op.R3 @ B.x + op.v[:3]
                if any(np.linalg.norm((x - y - np.round(x - y)) @ cell.direct) < SAME
                       for y in seen):
                    continue
                seen.append(x)
                v = x + steps - np.round(x - A.x) - A.x
                r = np.linalg.norm(v @ cell.direct, axis=1)
                found += [(d, a, b, tuple(w)) for d, w in zip(r, v) if SAME < d <= within]
    out = []
    for d, a, b, v in sorted(found, key=lambda t: (round(t[0], 4), t[1], t[2],
                                                    tuple(-np.round(t[3], 4)))):
        x1, x2 = places[a].x, places[a].x + v
        if key(a, x1, b, x2) in done:
            continue
        for op in ops:
            y1, y2 = (op.R3 @ x + op.v[:3] for x in (x1, x2))
            done.add(key(a, y1, b, y2))
            done.add(key(b, y2, a, y1))
        out.append((a, b, np.array(v)))
    return out
