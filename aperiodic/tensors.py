"""The physical properties that symmetry allows, by Neumann's principle: the tensor of a property
stays as it is under every operation of the point group, those with time reversal included.

What kind of tensor a property has is written as by Jahn (Acta Cryst. 2, 30, 1949): V for each
index, [V2] symmetric and {V2} antisymmetric in two, [[V2][V2]] symmetric in two pairs, e in front
of one that the inversion changes the other way round (axial), a of one that changes sign with
time. M is an index that belongs to spins: with spin-orbit coupling the same as aeV, without it
turned by the spin part of an operation, see spin_groups.py. Only the average over the group is
taken, so no table is needed and any axes will do.

Axes x, y, z of the components: x along a, z along c*, y to make them right-handed.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import re

import numpy as np

from .lookup import echelon, expression

PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))     # in the order of Voigt


@dataclass(frozen=True)
class Property:
    name: str
    jahn: str
    letter: str
    meaning: str


PROPERTIES = [Property(*row) for row in (
    ("polarisation", "V", "P", "electric polarisation: P_i; also pyroelectric"),
    ("magnetisation", "aeV", "M", "net magnetic moment: M_i"),
    ("toroidal", "aV", "T", "toroidal moment: T_i"),
    ("dielectric", "[V2]", "e", "permittivity, susceptibility, thermal expansion, strain: e_ij"),
    ("gyration", "e[V2]", "g", "optical activity: g_ij"),
    ("hall", "a{V2}", "s", "anomalous Hall conductivity: j_i = s_ij E_j, antisymmetric"),
    ("magnetoelectric", "aeV2", "a", "linear magnetoelectric effect: P_i = a_ij H_j"),
    ("piezoelectric", "V[V2]", "d", "piezoelectric, second harmonic, electro-optic: P_i = d_ijk s_jk"),
    ("piezomagnetic", "aeV[V2]", "q", "piezomagnetic effect: M_i = q_ijk s_jk"),
    ("elastic", "[[V2][V2]]", "c", "elastic stiffness: s_ij = c_ijkl e_kl"),
    ("photoelastic", "[V2][V2]", "p", "photoelastic, electro- and magnetostriction: "
     "de_ij = p_ijkl e_kl"),
)]


# Kinds ---------------------------------------------------------------------------------------
def _space(M):
    """An orthonormal basis, as columns, of what the columns of a projector span."""
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > 1e-6]


class Kind:
    """A Jahn symbol: `rank`, `axial`, `odd` in time, `letters`, V or M for every index, and
    `basis`, whose columns span the tensors with this symmetry of their indices, components in the
    order 111, 112 ... 333."""

    def __init__(self, text):
        self.text = text = re.sub(r"[\s^]", "", text)
        head = re.match(r"[ae]*", text)[0]
        self.odd, self.axial = head.count("a") % 2 == 1, head.count("e") % 2 == 1
        self._left = text[len(head):]
        parts = self._sequence()
        if self._left or not parts:
            raise ValueError(f"'{text}' is no Jahn symbol: V for every index, [V2] symmetric, {{V2}} "
                             "antisymmetric, a in front if odd in time, e if axial, as in ae[V2]V; "
                             "M for an index of spins")
        self.rank, self.basis = self._product(parts)
        self.letters = "".join(p[2] for p in parts)

    def _product(self, parts):
        rank, B = sum(p[0] for p in parts), np.ones((1, 1))
        if rank > 6:
            raise ValueError(f"'{self.text}': at most 6 indices")
        for _, more, _ in parts:
            B = np.kron(B, more)
        return rank, B

    def _sequence(self):
        parts = []
        while self._left and self._left[0] in "VM[{":
            first, self._left = self._left[0], self._left[1:]
            if first in "VM":
                part = 1, np.eye(3), first
            else:
                inner, close = self._sequence(), "]" if first == "[" else "}"
                if self._left[:1] != close or not inner or len({p[2] for p in inner}) > 1:
                    raise ValueError(f"'{self.text}': {first}{close} holds equal parts, as in "
                                     "[V2] or [[V2][V2]]")
                self._left = self._left[1:]
                part = *self._exchanged(inner, 1 if first == "[" else -1), "".join(
                    p[2] for p in inner)
            count = re.match(r"\d*", self._left)[0]
            self._left = self._left[len(count):]
            if len(parts) + int(count or 1) > 6:
                raise ValueError(f"'{self.text}': at most 6 indices")
            parts += [part] * int(count or 1)
        return parts

    def _exchanged(self, parts, sign):
        """Those of a product that stay as they are, or change sign, when two parts change places."""
        rank, B = self._product(parts)
        each, many = parts[0][0], len(parts)
        total = np.zeros_like(B)
        for order in permutations(range(many)):
            swaps = round(np.linalg.det(np.eye(many)[list(order)]))
            axes = [each * k + i for k in order for i in range(each)]
            moved = B.reshape((3,) * rank + (-1,)).transpose(*axes, rank).reshape(B.shape)
            total += moved * (1 if sign > 0 else swaps)
        return rank, _space(total)

    def turned(self, op, frame):
        """The matrix by which an operation acts on all components; `frame`: columns a, b, c. An
        operation that the cell has only nearly, as one lost in a transition, is made a rotation."""
        U, stretch, Vt = np.linalg.svd(frame @ op.R3 @ np.linalg.inv(frame))
        if abs(stretch - 1).max() > .1:
            raise ValueError("this operation would deform the cell by more than a tenth: is it "
                             "written in the axes of the group?")
        R = U @ Vt
        spin = getattr(op, "spin", None)
        turns = {"V": R, "M": op.time * op.det * R if spin is None else spin}
        D = np.ones((1, 1)) * (op.det if self.axial else 1) * (op.time if self.odd else 1)
        for letter in self.letters:
            D = np.kron(D, turns[letter])
        return D


# Forms ---------------------------------------------------------------------------------------
def point_operations(operations):
    """One operation for every rotation with its sense of time."""
    return list({(op.R3.tobytes(), op.time): op for op in operations}.values())


class Form:
    """What a group leaves of a tensor. `free`: rows, the independent tensors, all components;
    `named`: the component by which each is called."""

    def __init__(self, kind, operations, frame, letter="t"):
        self.kind = kind if isinstance(kind, Kind) else Kind(kind)
        self.letter, self.frame = letter, frame
        ops, B = point_operations(operations), self.kind.basis
        # one generator after the other: only what each leaves goes on to the next
        for op in ops:
            if not B.shape[1]:
                break
            kept = B.T @ self.kind.turned(op, frame) @ B
            value, vector = np.linalg.eigh((kept + kept.T) / 2)
            B = B @ vector[:, value > 1 - 1e-6]
        order = self._reading()
        rows, at = echelon(B.T[:, order]) if B.shape[1] else (np.zeros((0, len(order))), [])
        self.free = np.zeros_like(rows)
        self.free[:, order] = rows
        self.named = [order[k] for k in at]

    def __len__(self):
        return len(self.free)

    def _reading(self):
        """The components in the order in which they give their names: the diagonal first."""
        places = list(np.ndindex(*(3,) * self.kind.rank))
        pairs = self._pairs()
        if pairs is None:
            return list(range(len(places)))

        def key(n):
            return [k for part in pairs(places[n]) for k in part]
        return sorted(range(len(places)), key=key)

    def _pairs(self):
        """How the indices are written two by two, or None."""
        tail = {3: (1,), 4: (0, 2)}.get(self.kind.rank)
        if tail is None:
            return None
        B = self.kind.basis.reshape((3,) * self.kind.rank + (-1,))
        if any(abs(B - B.swapaxes(k, k + 1)).max() > 1e-9 for k in tail):
            return None

        def split(place):
            out = [(k,) for k in place[:tail[0]]]
            for k in tail:
                a, b = map(int, place[k:k + 2])
                out.append((PAIRS.index((min(a, b), max(a, b))), a > b))
            return out
        return split

    def name(self, n):
        """d112; with two pairs c12, 1 to 6 for 11, 22, 33, 23, 13, 12."""
        place = np.unravel_index(n, (3,) * self.kind.rank)
        if self.kind.rank == 4 and self._pairs() is not None:
            place = [k for k, _ in self._pairs()(place)]
        return self.letter + "".join(str(k + 1) for k in place)

    def components(self, op=None):
        """The text of every component; `op`: in the domain that this operation makes."""
        rows = self.free if op is None else self.free @ self.kind.turned(op, self.frame).T
        return expression(rows, np.zeros(3**self.kind.rank),
                          [self.name(n) for n in self.named]).split(",")

    def lines(self, op=None):
        """The tensor as a row, a matrix, a matrix by pairs of indices, or the list of what is not
        zero."""
        if not len(self):
            return ["0"]
        text, rank = np.array(self.components(op)).reshape((3,) * self.kind.rank), self.kind.rank
        head, side = None, None
        if rank == 1:
            text = text[None]
        elif self._pairs() is not None:
            a, b = zip(*PAIRS)
            two = [f"{i + 1}{j + 1}" for i, j in PAIRS]
            text, side = (text[:, a, b], list("123")) if rank == 3 else (text[a, b][:, a, b], two)
            head = two
        elif rank > 2:
            flat = text.ravel()
            return [f"{self.name(n)} = {t}" for n, t in enumerate(flat)
                    if t != "0" and t != self.name(n)] + [
                "free: " + ", ".join(self.name(n) for n in self.named)]
        width = max(map(len, text.ravel()))
        out = [] if head is None else ["    " + " ".join(f"{h:>{width}s}" for h in head)]
        for k, row in enumerate(text):
            out.append((f"{side[k]:>2s}  " if side else "") + " ".join(f"{t:>{width}s}" for t in row))
        return out


def together(operations, more):
    """The rotations of a group and those that `more` operations add to it."""
    def key(op):
        return np.round(op.R3 * 12).astype(int).tobytes()
    out = {key(op): op for op in [*operations, *more]}
    todo = list(out.values())
    while todo:
        op = todo.pop()
        for other in [*operations, *more]:
            new = op @ other
            if key(new) not in out:
                out[key(new)] = new
                todo.append(new)
        if len(out) > 48:
            raise ValueError("with this operation the rotations are no point group: is it written "
                             "in the axes of the group?")
    return list(out.values())


def allowed(name, operations, frame):
    """The `Form` of one of `PROPERTIES`, or of a Jahn symbol."""
    known = next((p for p in PROPERTIES if p.name == name), None)
    return Form(known.jahn, operations, frame, known.letter) if known else \
        Form(name, operations, frame)


def orders(operations, frame):
    """What an ordered phase may show, in words, for a list of groups."""
    words = {"magnetisation": "net moment", "polarisation": "polarisation",
             "magnetoelectric": "magnetoelectric"}
    return [w for name, w in words.items() if len(allowed(name, operations, frame))]
