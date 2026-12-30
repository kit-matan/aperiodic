"""How alike two crystal structures are, whatever cells and origins describe them.

Each structure is reduced to the atoms of one primitive cell. The primitive cells of the second one
that resemble the reduced cell of the first are laid on it, and for each of them the shifts that
bring an atom of the rarest element onto one of the same element are tried. The atoms are then
paired so that the squares of their distances add up to the least, and the shift is their mean, so
the origin needs no symmetry. The result is the second structure in the axes of the first.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import permutations, product
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from .supergroups import primitive

STRETCH = 0.1                            # of a length, after the volumes are made equal
MOST = 5000                              # atoms in a primitive cell, times places to try
CLOSE = 0.01                             # A: fits that differ by less are equally good


def element(atom):
    return re.match(r"[A-Za-z]{1,2}", atom.element).group(0).capitalize()


def strain(before, after):
    """The symmetric strain tensor, in Cartesian axes of `before`, that takes the axes `before`
    (rows) to `after`: 1 + 2 e is the change of the squared lengths."""
    F = np.linalg.inv(before) @ after
    return (F @ F.T - np.eye(3)) / 2


def distortion(e):
    """The degree of lattice distortion S = (sum of the squared principal strains)^1/2 / 3."""
    return float(np.sqrt((np.linalg.eigvalsh(e)**2).sum()) / 3)


def strain_lines(e, volume=None):
    """The tensor (in Cartesian axes: x along a, z along c*), its principal values and the volume."""
    values, axes = np.linalg.eigh(e)
    at = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    yield "  " + "  ".join(f"e{i + 1}{j + 1} {e[i, j]:+.5f}" for i, j in at) + \
        "   (x along a, z along c*)"
    for v, axis in zip(values[::-1], axes.T[::-1]):
        axis = axis * np.sign(axis[np.argmax(abs(axis) > .9 * abs(axis).max())])
        yield f"  principal {v:+.5f} along " + " ".join(f"{u:+.3f}" for u in axis)
    more = f"; volume {100 * (volume - 1):+.3f} %" if volume is not None else ""
    yield f"  degree of lattice distortion S = {distortion(e):.5f}{more}"


def parts(e, structure):
    """(the part that the point group of the structure allows, the rest that breaks it)."""
    C = structure.cell.direct.T
    turns = [C @ R @ np.linalg.inv(C)
             for R in {op.R3.tobytes(): op.R3 for op in structure.group.operations}.values()]
    keeps = np.mean([R @ e @ R.T for R in turns], axis=0)
    return keeps, e - keeps


class Contents:
    """The atoms of one primitive cell, with their moments in Cartesian axes. The lattice is that
    of the moments, too, unless they are to be left out."""

    def __init__(self, structure, moments=True):
        if structure.group.modulated or structure.subsystems:
            raise ValueError("a modulated structure cannot be compared; try its average, or a "
                             "supercell if it is commensurate")
        if not structure.atoms:
            raise ValueError("a structure without atoms")
        self.structure = st = structure
        self.moments = moments and any(a.magnetic for a in st.atoms)
        one = np.eye(3)
        self.ops = st.group.operations
        shifts = [op.v[:3] for op in self.ops
                  if (op.R3 == one).all() and (op.time > 0 or not self.moments)]
        self.K = primitive(shifts, st.cell.direct)
        self.axes = self.K @ st.cell.direct
        back, X, self.of, M = np.linalg.inv(self.K), [], [], []
        for i, a in enumerate(st.atoms):
            for op in self.ops:
                x = (op.R3 @ a.x + op.v[:3]) @ back
                if any(j == i and np.linalg.norm((x - y - np.round(x - y)) @ self.axes)
                       < st.SITE_TOLERANCE for j, y in zip(self.of, X)):
                    continue
                X.append(x)
                self.of.append(i)
                m = np.zeros(3)
                if a.magnetic:
                    m = op.time * op.det * (op.R3 @ (a.moment / st.cell.lengths)) @ st.cell.direct
                M.append(m)
        self.X, self.M, self.of = np.array(X), np.array(M), np.array(self.of)
        # a place with only a moment on it is no atom of its own
        self.kind = np.array([element(st.atoms[i]) + ("" if st.atoms[i].nuclear else "'")
                              for i in self.of])
        self.volume = float(abs(np.linalg.det(self.axes)))

    def label(self, k):
        return self.structure.atoms[self.of[k]].label


@dataclass
class Pair:
    first: str
    second: str
    x: np.ndarray                        # of the first, in its own axes
    y: np.ndarray                        # of its partner in the second, in the same axes
    away: float                          # A, in the cell of the first
    occ: float = 0.0                     # what the second has more
    moment: np.ndarray | None = None     # of the second, along the axes of the first
    turned: float = 0.0                  # muB: between the two moments


@dataclass
class Match:
    """The second structure laid on the first: x(first) = R x(second) + t."""
    P: np.ndarray                        # the axes of the first in those of the second, columns
    origin: np.ndarray                   # of the first in the second
    pairs: list
    mean: float                          # A, over all atoms of the cell
    largest: float
    rms: float
    strain: np.ndarray                   # from the first to the second, in the Cartesian axes
    volume: float                        # the second's by the first's
    mirrored: bool = False               # only the mirror image of the second fits
    taken: dict = field(default_factory=dict)      # elements of the second taken for others
    symmetry: str = ""
    reversed_: bool = False              # all moments the other way round
    moments: float | None = None         # muB: root mean square difference

    @property
    def distortion(self):
        return distortion(self.strain)


def _replacements(a, b):
    """The ways to take the elements of b for those of a: [{b: a}], the plainest first."""
    if a == b:
        return [{k: k for k in b}]
    if sorted(a.values()) != sorted(b.values()):
        return []
    same = {k for k in b if a.get(k) == b[k]}
    out = []
    for keep in (same, set()):
        left, right = [k for k in b if k not in keep], [k for k in a if k not in keep]
        if len(left) > 6:
            continue
        for order in permutations(right):
            if all(b[k] == a[n] for k, n in zip(left, order)):
                out.append({**{k: k for k in keep}, **dict(zip(left, order))})
        if out:
            return out
    return []


def _laid(a, b, stretch):
    """Whole matrices M for which the rows M b resemble those of a, both made of equal volume."""
    b = b * abs(np.linalg.det(a) / np.linalg.det(b))**(1 / 3)
    G, rows = a @ a.T, np.array(list(product(range(-2, 3), repeat=3)))
    real = rows @ b
    size, want = np.linalg.norm(real, axis=1), np.sqrt(np.diag(G))
    near = [np.nonzero(abs(size / w - 1) < stretch)[0] for w in want]
    D, limit, out = real @ real.T, 2 * stretch * np.outer(want, want), []
    for i in near[0]:
        for j in near[1][abs(D[i, near[1]] - G[0, 1]) < limit[0, 1]]:
            for k in near[2][(abs(D[i, near[2]] - G[0, 2]) < limit[0, 2])
                             & (abs(D[j, near[2]] - G[1, 2]) < limit[1, 2])]:
                M = rows[[i, j, k]]
                if abs(round(np.linalg.det(M))) == 1:
                    out.append(M)
    return out


def _paired(a, kind, Y, t, axes, best):
    """(partners in a of the atoms at Y + t, the shift, root mean square distance), or None if the
    distance is certainly larger than `best`."""
    rows = np.arange(len(Y))
    for _ in range(6):
        d = Y[:, None] + t - a.X[None]
        d = d - np.round(d)
        far = ((d @ axes)**2).sum(axis=2)
        far[kind[:, None] != a.kind[None]] = 1e6
        to = np.argmin(far, axis=1)
        if len(np.unique(to)) < len(to):
            if np.sqrt(far[rows, to].mean()) > best + 1.0:
                return None
            to = linear_sum_assignment(far)[1]
        more = d[rows, to].mean(axis=0)
        t = t - more
        if abs(more).max() < 1e-9:
            break
    d = Y + t - a.X[to]
    d = (d - np.round(d)) @ axes
    return to, t, float(np.sqrt((d**2).sum(axis=1).mean()))


def _operations(cell, S=np.eye(3), back=np.eye(3), t=np.zeros(3), moments=True):
    """Its operations in the axes of its primitive cell, or in others: x' = S x + t; each once,
    whatever the lattice translations with it."""
    K, out = np.linalg.inv(cell.K).T, {}
    for op in cell.ops:
        R = S @ K @ op.R3 @ cell.K.T @ back
        v = S @ K @ op.v[:3] + t - R @ t
        R, time = np.round(R).astype(int), op.time if moments else 1
        near = out.setdefault((R.tobytes(), time), [])
        if not any(np.allclose(v - w, np.round(v - w), atol=1e-3) for _, w, _ in near):
            near.append((R, v, time))
    return [entry for near in out.values() for entry in near]


def _symmetry(a, b, S, t):
    """(a sentence on the groups, the small shift of t with which they are the same)."""
    both = a.moments and b.moments
    first = _operations(a, moments=both)
    second = _operations(b, S, np.linalg.inv(S), t, moments=both)
    table = {}
    for R, v, s in first:
        table.setdefault((R.tobytes(), s), []).append(v)
    rows, right, common = [], [], 0
    for R, v, s in second:
        d = [w - v - np.round(w - v) for w in table.get((R.tobytes(), s), [])]
        if not d:
            continue
        d = min(d, key=lambda d: np.linalg.norm(d @ a.axes))
        if np.linalg.norm(d @ a.axes) < 0.15:
            common += 1
            rows.append(np.eye(3) - R)
            right.append(d)
    shift = np.linalg.lstsq(np.vstack(rows), np.concatenate(right), rcond=1e-6)[0]
    na, nb = len(first), len(second)
    name = "magnetic group" if both else "space group"
    if common == nb and na == nb:
        return f"the same {name}, its elements in the same places", shift
    if common == nb and na > nb:
        return f"the {name} of the second is a subgroup of the first's, of index {na // nb}", shift
    if common == na and nb > na:
        return f"the {name} of the first is a subgroup of the second's, of index {nb // na}", shift
    return (f"different {name}s; {common} operations of the first's {na} and the second's {nb} "
            "are common to both"), shift


def compare(first, second, stretch=STRETCH, replace=None, moments=True):
    """The best `Match` of two structures. `replace`: {element of the second: of the first}."""
    a, b = Contents(first, moments), Contents(second, moments)
    if a.moments != b.moments:
        raise ValueError("only one of the structures has moments; --nuclear leaves them out")
    count, other = Counter(a.kind.tolist()), Counter(b.kind.tolist())
    if replace is not None:
        unknown = set(replace) - set(other)
        if unknown:
            raise ValueError(f"--replace: the second structure has no {', '.join(unknown)}")
        full = {k: replace.get(k, k) for k in other}
        ways = [full] if Counter(full[k] for k in b.kind.tolist()) == count else []
    else:
        ways = _replacements(count, other)
    if not ways:
        def text(c):
            return " ".join(f"{k}{n}" for k, n in sorted(c.items()))
        na, nb = len(a.X), len(b.X)
        more = ""
        if na != nb and max(na, nb) % min(na, nb) == 0:
            more = "; if one is a superstructure of the other, see `modes`, `distort` and `symmetry`"
        raise ValueError("the primitive cells have different contents: "
                         f"{text(count)} and {text(other)}{more}")
    laid = _laid(a.axes, b.axes, stretch)
    if not laid:
        raise ValueError(f"no cell of the second lattice comes within {100 * stretch:g} % of the "
                         "first; --lattice allows more")
    found, best = [], np.inf
    for way in ways:
        kind = np.array([way[k] for k in b.kind.tolist()])
        rare = min(set(kind.tolist()), key=lambda k: ((kind == k).sum(), k))
        start, places = np.nonzero(kind == rare)[0][0], np.nonzero(a.kind == rare)[0]
        if len(a.X) * len(places) * len(ways) > MOST:
            raise ValueError("too many atoms to pair")
        for M in laid:
            back = np.linalg.inv(M)
            Y = b.X @ back
            for j in places:
                got = _paired(a, kind, Y, a.X[j] - Y[start], a.axes, best)
                if got is None:
                    continue
                best = min(best, got[2])
                if got[2] < best + CLOSE:
                    found.append((got[2], M, *got[:2], way))
        if best < CLOSE:
            break
    if not found:
        raise ValueError("the atoms could not be paired")
    found = [f for f in found if f[0] < best + CLOSE]
    return min((_match(a, b, *f) for f in found), key=lambda m: (
        round((m.moments or 0) + 10 * m.rms, 2), m.mirrored, m.reversed_,
        round(abs(m.P - np.eye(3)).sum(), 3), np.round(abs(m.origin).sum(), 3),
        (-m.P).round(3).ravel().tolist(), m.origin.round(3).tolist()))


def _match(a, b, rms, M, to, t, way):
    S = np.linalg.inv(M).T                                   # x(first, primitive) = S x + t
    laid = M @ b.axes
    mirrored = np.linalg.det(laid) * np.linalg.det(a.axes) < 0
    if mirrored:                                             # does it have a mirror image itself?
        for R, v, _ in _operations(b):
            if np.linalg.det(R) < 0:                         # no: the same with an operation first
                turned = S @ np.round(np.linalg.inv(R))
                move = t - turned @ v
                order = {}
                X = b.X @ turned.T + move
                full = b.X @ S.T + t
                for i, x in enumerate(X):
                    d = full - x
                    order[i] = int(np.argmin((((d - np.round(d)) @ a.axes)**2).sum(axis=1)
                                             + 1e3 * (b.of != b.of[i])))
                M, S, t = np.round(np.linalg.inv(turned.T)), turned, move
                to, laid, mirrored = to[[order[i] for i in range(len(X))]], M @ b.axes, False
                break
    text, shift = _symmetry(a, b, S, t)
    t = t + shift
    d = b.X @ S.T + t - a.X[to]
    n = np.round(d)
    away = np.linalg.norm((d - n) @ a.axes, axis=1)
    Q, back = a.K.T, np.linalg.inv(b.K).T                    # to the axes of the first
    R = Q @ S @ back
    P = np.linalg.inv(R)
    origin = -P @ (Q @ t)
    P = np.round(P * 48) / 48 if abs(P * 48 - np.round(P * 48)).max() < 1e-3 else P
    near = np.round(origin * 48) / 48
    origin = np.where(abs(origin - near) < 1e-6, near, origin)
    origin = origin - np.floor(origin + 1e-6) + 0.0
    # moments: the frame of the second is turned into that of the first, without its strain
    reversed_, rest, m = False, None, None
    if a.moments:
        u, _, vt = np.linalg.svd(np.linalg.inv(laid) @ a.axes)
        turn = u @ vt
        m = np.linalg.det(turn) * b.M @ turn
        plus, minus = ((m - a.M[to])**2).sum(), ((m + a.M[to])**2).sum()
        reversed_ = bool(minus < plus - 1e-9)
        m = -m if reversed_ else m
        carrying = max(1, int((abs(a.M).max(axis=1) > 0).sum()))
        rest = float(np.sqrt(min(plus, minus) / carrying))
    pairs, along = [], np.linalg.inv(a.structure.cell.direct / a.structure.cell.lengths[:, None])
    who = {int(j): i for i, j in enumerate(to)}
    for k, atom in enumerate(a.structure.atoms):
        j = int(np.nonzero(a.of == k)[0][0])                 # its first place is that of the file
        i = who[j]
        x, y = a.X[j] @ a.K, (a.X[j] + d[i] - n[i]) @ a.K
        partner = b.structure.atoms[b.of[i]]
        pairs.append(Pair(atom.label, partner.label, x, y, float(away[i]),
                          float(np.ravel(partner.occ)[0] - np.ravel(atom.occ)[0])))
        if m is not None and (atom.magnetic or partner.magnetic):
            pairs[-1].moment = m[i] @ along
            pairs[-1].turned = float(np.linalg.norm(m[i] - a.M[j]))
    return Match(P, origin, pairs, float(away.mean()), float(away.max()),
                 float(np.sqrt((away**2).mean())), strain(a.axes, laid), b.volume / a.volume,
                 bool(mirrored), {k: v for k, v in way.items() if k != v}, text, reversed_, rest)
