"""The lattice vibrations of a crystal, as far as symmetry tells them: how many modes of each
representation there are, which of them light and neutrons see, and what becomes of them in a
transition.

At a wave vector k the displacements of all atoms are sorted by the irreducible representations of
the little group (`Analysis`). Operations that turn k round act too, with complex conjugation,
because the force constants are real; they join two representations in one frequency, or one with
itself (`joined`). At k = 0 a mode absorbs infrared light if it transforms as a vector and scatters
light (Raman) if it transforms as a symmetric tensor.

Neutrons scatter from a phonon of k at Q = G + k with the structure factor

    F = sum_a  b_a / sqrt(m_a)  (Q . e_a) exp(-2 pi i Q . x_a),

and e, the eigenvector, lies in the space of its representation. The part of the vector
b_a / sqrt(m_a) Q exp(2 pi i Q . x_a) in that space is therefore all that the modes of this
representation can show: if it is zero, they are extinct, and otherwise its square is the sum of
|F|^2 over them, whatever the forces are.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
import re

import gemmi
import numpy as np

from . import labels
from .lookup import echelon, expression
from .representation import Analysis, _clusters, _real
from .scattering import scattering_factor
from .tensors import Kind

SMALL = 1e-6
LETTERS = "abcdefghijklmnopqrstuvwxyz"


# Mulliken's symbols --------------------------------------------------------------------------
def _turned(op):
    """The order of the rotation, or of the one in a rotoinversion: 2 of a mirror."""
    return {3: 1, -1: 2, 0: 3, 1: 4, 2: 6}[int(np.trace(op.R3 * op.det))]


def _axis(op, frame):
    """The direction, x y z, of the axis of a rotation or the normal of a mirror."""
    R = frame @ (op.R3 * op.det) @ np.linalg.inv(frame)
    value, vector = np.linalg.eig(R)
    v = vector[:, np.argmin(abs(value - 1))].real
    v = v / np.linalg.norm(v)
    return v if v[np.flatnonzero(abs(v) > 1e-6)[-1]] > 0 else -v


def mulliken(ops, characters, frame):
    """The symbol of a real representation at k = 0, `characters` for one operation of each
    rotation. Where the books differ: the axes of 222, mm2 and mmm are x along a, y, z along c or
    nearest to that, with z along the twofold axis of mm2; B1 of 422 and 622 keeps its sign
    under the twofold axis along a, and of 4mm and 6mm under the mirror across it."""
    chi = np.asarray(characters).real
    one = next(i for i, op in enumerate(ops) if op.det > 0 and _turned(op) == 1)
    d = int(round(chi[one]))
    own = [(op.det, _turned(op), _axis(op, frame), c) for op, c in zip(ops, chi)
           if op.det < 0 or _turned(op) > 1]
    proper = [r for r in own if r[0] > 0]
    inversion = next((c for det, n, _, c in own if det < 0 and n == 1), None)
    end = "" if inversion is None else "g" if inversion > 0 else "u"
    threes = {tuple(np.round(r[2], 3)) for r in proper if r[1] == 3}

    def sign(wanted):
        c = next((c for *r, c in own if wanted(*r)), None)
        return None if c is None else 1 if c > 0 else 2
    if len(threes) > 1:                                             # cubic
        turn = sign(lambda det, n, v: n == 4)
        letter = {1: "A", 2: "E", 3: "T"}[d]
        return letter + (str(turn) if turn and d != 2 else "") + end
    most = max([r[1] for r in proper], default=1)
    if most == 1:
        c = sign(lambda det, n, v: det < 0 and n == 2)
        return "A" + end + ({1: "'", 2: "''"}[c] if c else "")
    improper = most == 2 and any(r[1] == 4 for r in own)            # -4 and -42m
    main = next(r[2] for r in own if r[1] == (4 if improper else most))
    twos = [r for r in proper if r[1] == 2 and abs(r[2] @ main) < .01]
    mirrors = [r for r in own if r[0] < 0 and r[1] == 2]
    if most == 2 and not improper and twos:                         # 222 and mmm
        axes = [r[2] for r in proper]
        order = max(permutations(range(3)), key=lambda p: sum(abs(axes[i][j])
                                                              for j, i in enumerate(p)))
        kept = [j for j, i in enumerate(order) if proper[i][3] > 0]
        return ("A" if len(kept) == 3 else f"B{3 - kept[0]}") + end
    flat = next((c for det, n, v, c in mirrors if abs(v @ main) > .99), None)
    prime = "" if flat is None or end else "'" if flat > 0 else "''"
    if d == 2:
        six = next((c for det, n, v, c in proper if n == 6), None)
        return "E" + ("" if six is None else "1" if six > 0 else "2") + end + prime
    c = next(c for det, n, v, c in own if n == (4 if improper else most)
             and (det > 0 or improper))
    letter = "A" if c > 0 else "B"
    x = frame[:, 0] / np.linalg.norm(frame[:, 0])
    x = x - (x @ main) * main
    if np.linalg.norm(x) < .3:
        x = frame[:, 1] - (frame[:, 1] @ main) * main
    second = sorted(twos or [r for r in mirrors if abs(r[2] @ main) < .01],
                    key=lambda r: -round(abs(r[2] @ x), 3))
    if not second or (most == 2 and not improper and letter == "A" and not mirrors):
        return letter + end + prime
    if most == 2 and not improper and letter == "B":                # mm2: B1 as x is, mirror y
        return letter + ("1" if second[0][3] < 0 else "2")
    return letter + ("1" if second[0][3] > 0 else "2") + end + prime


# Modes ---------------------------------------------------------------------------------------
@dataclass
class Family:
    """The modes of one representation, or of two that the reality of the forces joins."""
    irreps: tuple                        # numbers in the `Analysis`
    name: str
    dimension: int                       # how many modes share one frequency
    count: int                           # how many frequencies
    atoms: dict                          # the same for each atom
    acoustic: int = 0
    infrared: bool = False
    raman: bool = False
    directions: np.ndarray = None        # of the dipole: (vectors, x y z, partner)
    tensors: np.ndarray = None           # (free, 3, 3, partner)
    symbol: str = ""                     # Mulliken's, at k = 0


@dataclass
class Vibrations:
    """`structure` is an ordinary one; `k` in reciprocal-lattice units of its cell."""
    structure: object
    k: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        st, self.k = self.structure, np.asarray(self.k, float)
        self.labels, self.shared = [], {}
        for a in st.atoms:               # one of those that share a place
            other = next((b for b in self.labels if self._together(a, b)), None)
            self.shared.setdefault(other or a.label, []).append(a)
            if other is None:
                self.labels.append(a.label)
        self.analysis = A = Analysis(st, self.k, self.labels, moments=False)
        self.zero = A._equivalent(self.k)
        self.frame = st.cell.direct.T
        self.names, self.why = labels.names(A)
        self.families = self._families()
        if self.zero:
            self._activity()

    def _together(self, atom, label):
        st = self.structure
        other = next(a for a in st.atoms if a.label == label)
        return any(np.linalg.norm((d - np.round(d)) @ st.cell.direct) < .05 for d in (
            op.R3 @ other.x + op.v[:3] - atom.x for op in st.group.operations))

    def joined(self):
        """[(numbers of the representations, 1 or 2)]: those that have one frequency; 2 if it is
        one representation that comes twice with it. By Wigner's sum over the squares of the
        operations that turn k round."""
        A, out, done = self.analysis, [], set()
        first = {}
        for op in A.structure.group.operations:
            first.setdefault(op.R3.tobytes(), op)
        back = [op for op in first.values() if A._equivalent(self.k @ op.R3 + self.k)]
        for irrep in A.irreps:
            if irrep.number in done:
                continue
            both, times = (irrep.number,), 1
            if back:
                kind = round(np.mean([np.trace(A.matrix(
                    irrep.matrices, a.R3 @ a.R3, self._twice(a))) for a in back]).real)
                if kind == 0:
                    a = back[0]
                    turned = np.array([np.trace(self._between(irrep.matrices, a, op))
                                       for op in A.keep]).conj()
                    other = next(i for i in A.irreps if abs(i.characters - turned).max() < 1e-4)
                    both = irrep.number, other.number
                times = 2 if kind < 0 else 1
            done.update(both)
            out.append((both, times))
        return out

    def _twice(self, a):
        """The translation of a a, for a wave that a first turns round: a T a = conjugate."""
        return a.R3 @ a.v[:3] + a.v[:3]

    def _between(self, matrices, a, op):
        """The matrix of a^-1 op a."""
        back = np.linalg.inv(a.R3).round().astype(int)
        R = back @ op.R3 @ a.R3
        v = back @ (op.R3 @ a.v[:3] + op.v[:3] - a.v[:3])
        return self.analysis.matrix(matrices, R, v)

    def _families(self):
        A, out = self.analysis, []
        for both, times in self.joined():
            irreps = [A.irreps[n - 1] for n in both]
            d = sum(i.dimension for i in irreps) * times
            atoms = {label: irreps[0].count[label] // times for label in self.labels}
            name = "".join(sorted(self.names[n] for n in both)) if self.names else \
                "+".join(map(str, both))
            out.append(Family(both, name, d, sum(atoms.values()), atoms))
        total = 3 * sum(len(s) for s in A.sites.values())
        if sum(f.count * f.dimension for f in out) != total:
            raise RuntimeError("the modes are not as many as the coordinates")
        return out

    # k = 0 ------------------------------------------------------------------------------------
    def _activity(self):
        A, vector, tensor = self.analysis, Kind("V"), Kind("[V2]")
        for f in self.families:
            M = self._matrices(f)
            f.symbol = mulliken(A.keep, np.trace(M, axis1=1, axis2=2), self.frame)
            polar = self._maps(M, vector)
            f.acoustic = len(polar) // len(f.irreps)
            f.infrared = len(polar) > 0 and f.count > f.acoustic
            f.tensors = self._maps(M, tensor).reshape(-1, 3, 3, f.dimension)
            f.raman = len(f.tensors) > 0 and f.count > f.acoustic
            f.directions = polar.reshape(-1, 3, f.dimension)
            if not self.names:
                f.name = f.symbol

    def _matrices(self, family):
        """Real orthogonal matrices of the operations. The partners are chosen by the signs that
        twofold axes and mirrors along the edges give them, if there are such."""
        A = self.analysis
        D = [A.irreps[n - 1].matrices for n in family.irreps]
        n = len(A.keep)
        if len(D) == 1 and D[0].shape[1] == family.dimension:
            # real already but for the basis, which S with M S = S conj(M) gives
            M = D[0]
            rng = np.random.default_rng(1)
            X = rng.normal(size=M.shape[1:]) + 1j * rng.normal(size=M.shape[1:])
            S = sum(m @ X @ m.T for m in M) / n
            S = S / np.sqrt(np.linalg.norm(S)**2 / len(S))
            # S is unitary and symmetric: S = W W^T, and W^+ m W is real
            vector = np.linalg.eigh(S.real + np.pi * S.imag)[1]
            phases = np.diag(vector.T @ S @ vector)
            W = vector * np.sqrt(phases)
            whole = W.conj().T @ M @ W
            if abs(whole.imag).max() > 1e-6:
                raise RuntimeError("a representation did not become real")
            M = whole.real
        else:
            M = np.array([_real(m) for m in D[0]])
        first = np.linalg.inv(self.frame)
        signs = [i for i, op in enumerate(A.keep)
                 if self._diagonal(self.frame @ op.R3 @ first)]
        mark = sum((M[i] * w for i, w in zip(signs, (1, .61, .37, .23, .14, .09, .05, .03))),
                   np.zeros(M.shape[1:]))
        value, vector = np.linalg.eigh((mark + mark.T) / 2)
        if len(_clusters(value)) == 1 and len(M[0]) > 1:        # any other twofold or mirror
            other = next((m for m, op in zip(M, A.keep) if (op.R3 @ op.R3 == np.eye(3)).all()
                          and abs(np.trace(m)) < len(m) - .5), None)
            if other is not None:
                value, vector = np.linalg.eigh((other + other.T) / 2)
        M = np.array([vector.T @ m @ vector for m in M])
        for j in range(1, len(M[0])):      # the sign of a partner is free, but the same everywhere
            if next(m[0, j] for m in M if abs(m[0, j]) > 1e-3) > 0:
                M[:, j] *= -1
                M[:, :, j] *= -1
        return M

    @staticmethod
    def _diagonal(R):
        return abs(R - np.diag(np.diag(R))).max() < 1e-3

    def _maps(self, M, kind):
        """Rows: the independent ways in which a tensor can depend on the amplitudes of the
        partners and change with them, components by partners."""
        B = kind.basis
        width, d = B.shape[1], M.shape[1]
        total = np.zeros((width * d, width * d))
        for m, op in zip(M, self.analysis.keep):
            total += np.kron(B.T @ kind.turned(op, self.frame) @ B, m)
        value, vector = np.linalg.eigh((total + total.T) / 2 / len(M))
        V = vector[:, value > 1 - 1e-5]
        if not V.shape[1]:
            return np.zeros((0, len(B) * d))
        V = np.kron(B, np.eye(d)) @ V
        order = sorted(range(len(V)), key=lambda n: (n % d, _rank(n // d, kind.rank)))
        rows = echelon(V.T[:, order])[0]
        out = np.zeros_like(rows)
        out[:, order] = rows
        return out

    # Light ------------------------------------------------------------------------------------
    def tensor_text(self, family):
        """One matrix of text for each partner, with a letter for each free number."""
        out = []
        for p in range(family.dimension):
            rows = family.tensors[..., p].reshape(len(family.tensors), 9)
            out.append(np.array(expression(rows, np.zeros(9), list(LETTERS[:len(rows)]))
                                .split(",")).reshape(3, 3))
        return out

    def scattered(self, family, first, second, partners=None):
        """The Raman intensity for polarisations `first` and `second`, x y z, as a quadratic form
        in the free numbers of the tensor; of all partners or of those that a projector keeps."""
        e = [np.asarray(v, float) / np.linalg.norm(v) for v in (first, second)]
        amplitude = np.einsum("i,nijp,j->np", e[1], family.tensors, e[0])
        return amplitude @ (np.eye(family.dimension) if partners is None else partners) \
            @ amplitude.T

    # Neutrons -----------------------------------------------------------------------------------
    def reachable(self, Q):
        """Whether Q, in indices of the cell, is a point where phonons of this k scatter."""
        return self.analysis._equivalent(np.asarray(Q, float) - self.k)

    def neutron(self, Q, lengths=None):
        """For every family the sum of |F|^2 over its modes at Q, in units of the sum over all."""
        A, st, Q = self.analysis, self.structure, np.asarray(Q, float)
        if not self.reachable(Q):
            raise ValueError(f"{Q} is not k plus a reflection")
        # along the edges, in units in which the action of the operations is unitary
        metric = st.cell.direct / st.cell.lengths[:, None]             # unit vectors along a, b, c
        covariant = Q / st.cell.lengths                                # Q . u for u along them
        back = np.linalg.inv(metric @ metric.T)
        out, total = np.zeros(len(self.families)), 0.0
        for label in self.labels:
            b, m = self._weight(label, lengths)
            wave = np.exp(2j * np.pi * (A.sites[label] @ Q))
            v = np.outer(wave, back @ covariant).ravel() * b / np.sqrt(m)
            G = np.kron(np.eye(len(wave)), metric @ metric.T)
            total += (v.conj() @ G @ v).real
            for n, f in enumerate(self.families):
                part = A.complex_projector(label, f.irreps) @ v
                out[n] += (part.conj() @ G @ part).real
        return out / total if total else out

    def _weight(self, label, lengths=None):
        """(scattering length, mass) of the atoms on a place."""
        atoms = self.shared[label]
        occupied = [max(float(a.occ), 0) or 1.0 for a in atoms]
        element = [re.match(r"[A-Za-z]{1,2}", a.element).group(0).capitalize() for a in atoms]
        share = np.array(occupied) / sum(occupied)
        b = sum(w * ((lengths or {}).get(a.label) or complex(np.ravel(
            scattering_factor(a.element, np.zeros(1), "neutron"))[0]).real)
            for a, w in zip(atoms, occupied))
        return b, sum(w * gemmi.Element(e).weight for e, w in zip(element, share))


# Through a transition ------------------------------------------------------------------------
class Followed:
    """What the vibrations of a parent become in a distorted structure at its k = 0: those of
    every k that the larger cell brings there. `modes` is their `Modes`, with the axes between
    the two; `table`: {(number of the star, of the family of the parent): counts in the
    families of the child}."""

    def __init__(self, modes):
        self.modes, self.child = modes, Vibrations(modes.child)
        self.stars = [(Vibrations(modes.parent, k), arms) for k, arms in modes._vectors()]
        self.table = {}
        places = self._places()
        A, own = self.child.analysis, []
        for f in self.child.families:
            P = [A.complex_projector(label, f.irreps).real for label in self.child.labels]
            own.append((f, _blocks(P)))
        for n, (v, arms) in enumerate(self.stars):
            for m, f in enumerate(v.families):
                if not f.count:
                    continue
                B = np.hstack([self._patterns(v, f, arm, places) for arm in arms])
                U, s, _ = np.linalg.svd(B, full_matrices=False)
                U = U[:, s > 1e-6 * s[0]]
                parts = [np.sum(U * (P @ U)) / g.dimension / f.count for g, P in own]
                if abs(np.array(parts) - np.round(parts)).max() > 1e-3:
                    raise RuntimeError("a mode does not go over in whole ones")
                self.table[n, m] = [int(round(p)) for p in parts]

    def _places(self):
        """For every place of the child's primitive cell, label by label: the atom of the parent
        (label, number) and the translation."""
        m, out, zero = self.modes, [], self.stars[0][0]
        for label in self.child.labels:
            i = next(j for j, a in enumerate(m.child.atoms) if a.label == label)
            before = m.parent.atoms[m.from_[i]].label
            before = next(k for k, atoms in zero.shared.items()
                          if before in [a.label for a in atoms])
            sites = self.child.analysis.sites[label]
            found = [None] * len(sites)
            for op in m.child.group.operations:
                j, T = self.child.analysis._find(sites, op.R3 @ m.child.atoms[i].x + op.v[:3])
                x = op.R3 @ m.places[i] + op.v[:3] - T
                found[j] = (before, *zero.analysis._find(zero.analysis.sites[before],
                                                         m.P @ x + m.origin))
            out += found
        return out

    def _patterns(self, v, family, arm, places):
        """Columns: displacements of the child's atoms, along its edges, for each amplitude."""
        k, op, sign = arm
        A, m, columns = v.analysis, self.modes, []
        for label in v.labels:
            if not family.atoms[label]:
                continue
            P = A.complex_projector(label, family.irreps)
            U, s, _ = np.linalg.svd(P)
            S = np.linalg.solve(A.action(label, op), U[:, s > .5])
            S = S.reshape(-1, 3, S.shape[1])
            u = np.zeros((len(places), 3, S.shape[2]), complex)
            for n, (other, j, T) in enumerate(places):
                if other == label:
                    u[n] = (S[j] if sign > 0 else S[j].conj()) * np.exp(2j * np.pi * (k @ T))
            columns += [u.real, u.imag]
        u = np.concatenate(columns, axis=2) / m.parent.cell.lengths[:, None]
        u = np.einsum("ij,njc->nic", np.linalg.inv(m.P), u) * m.child.cell.lengths[:, None]
        return u.reshape(3 * len(places), -1)


def _blocks(parts):
    size = sum(len(p) for p in parts)
    out, at = np.zeros((size, size)), 0
    for p in parts:
        out[at:at + len(p), at:at + len(p)] = p
        at += len(p)
    return out


def _rank(n, rank):
    """The diagonal of a tensor first."""
    place = np.unravel_index(n, (3,) * rank)
    return len(set(place)) > 1, n
