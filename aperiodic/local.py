"""Local symmetry: the point group of a molecule or of a cluster of atoms, whatever the crystal
around it does. It need not be crystallographic: 5m (C5v) and -5m (D5d), or 235 (I), are as good."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import re

import numpy as np

TOLERANCE = 0.35                       # Angstrom an atom may be away from the image of another


def _turn(n, axis=(0, 0, 1)):
    axis = np.array(axis, float) / np.linalg.norm(axis)
    K = np.cross(np.eye(3), axis)
    a = 2 * np.pi / n
    return np.eye(3) - np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _generators(symbol):
    X, Y, Z, D = (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)
    minus = -np.eye(3)
    gold = (1 + 5**0.5) / 2
    cubic = {"23": [_turn(2), _turn(3, D)], "432": [_turn(4), _turn(3, D)],
             "-43m": [minus @ _turn(4), _turn(3, D)], "m-3": [_turn(2), _turn(3, D), minus],
             "m-3m": [_turn(4), _turn(3, D), minus],
             "235": [_turn(2), _turn(3, D), _turn(5, (0, 1, gold))]}
    cubic["532"] = cubic["235"]
    cubic["m-3-5"] = cubic["-3-5m"] = [*cubic["235"], minus]
    low = {"1": [], "-1": [minus], "m": [minus @ _turn(2)], "222": [_turn(2), _turn(2, X)],
           "mm2": [_turn(2), minus @ _turn(2, X)],
           "mmm": [minus @ _turn(2, v) for v in (X, Y, Z)]}
    s = symbol.replace(" ", "")
    if s in low or s in cubic:
        return (low.get(s) or cubic.get(s)) or []
    if s.isdigit():                              # 12 is one axis; 32, 52 and 112 are two
        two = "22" if s.endswith("22") else "2" if s[-1] == "2" and len(s) > 1 \
            and int(s[:-1]) % 2 and int(s[:-1]) > 1 else ""
        s = s[:len(s) - len(two)] + (" " + two if two else "")
    m = re.fullmatch(r"(-?)(\d+?)(/m)?(| 22?|mm?|2m|m2)", s)
    n = int(m[2]) if m else 0
    if not m or not 2 <= n <= 24 or m[1] and m[3]:
        raise ValueError(f"unknown point group '{symbol}'")
    out = [(minus if m[1] else np.eye(3)) @ _turn(n)]
    if m[3]:
        out.append(minus @ _turn(2))
    if m[4].strip().startswith("2"):
        out.append(_turn(2, X))
    elif m[4]:
        out.append(minus @ _turn(2, X))
    return out


def point_group(symbol):
    """All matrices of a point group by its Hermann-Mauguin symbol, z along the main axis."""
    out = [np.eye(3)]
    generators = _generators(symbol)
    k = 0
    while k < len(out):
        for g in generators:
            new = g @ out[k]
            if min(abs(new - v).max() for v in out) > 1e-6:
                out.append(new)
        k += 1
        if len(out) > 240:
            raise ValueError(f"'{symbol}' is not a point group")
    return np.array(out)


def _kind(R):
    return round(float(np.linalg.det(R))), round(float(np.trace(R)), 2) + 0.0


def _fit(model, target):
    """The two best orthogonal matrices, proper and improper, that take model to target."""
    U, _, V = np.linalg.svd(target.T @ model)
    s = np.sign(np.linalg.det(U @ V))
    return [U @ np.diag([1, 1, s * hand]) @ V for hand in (1, -1)]


def self_symmetries(X, kinds, tolerance=TOLERANCE):
    """[(R, images)] for every turn or mirror that brings the atoms X (Cartesian, about their
    centre) onto atoms of the same kind: R X[j] is near X[images[j]]."""
    n = len(X)
    kinds = np.array(list(kinds))
    away = np.linalg.norm(X, axis=1)
    if n < 3 or np.linalg.svd(X, compute_uv=False)[1] < 0.1:
        raise ValueError("local symmetry needs three atoms or more that are not in line")
    many = Counter(kinds.tolist())
    # three atoms well apart, of the rarest kinds
    rank = sorted(range(n), key=lambda i: (many[kinds[i]], -away[i]))[:12]
    three = max(combinations(rank, 3), key=lambda t: np.linalg.norm(
        np.cross(X[t[1]] - X[t[0]], X[t[2]] - X[t[0]]))
        / (many[kinds[t[0]]] * many[kinds[t[1]]] * many[kinds[t[2]]]) ** 0.5)
    three = list(three)
    distance = np.linalg.norm(X[:, None] - X[None], axis=2)
    like = [np.flatnonzero((kinds == kinds[i]) & (abs(away - away[i]) < 2 * tolerance))
            for i in three]
    found = {}
    a, b, c = (v.ravel() for v in np.meshgrid(*like, indexing="ij"))
    fits = (a != b) & (a != c) & (b != c)
    for v, w, i, j in (a, b, 0, 1), (a, c, 0, 2), (b, c, 1, 2):
        fits &= abs(distance[v, w] - distance[three[i], three[j]]) <= 2 * tolerance
    for a, b, c in np.c_[a, b, c][fits]:
        for R in _fit(X[three], X[[a, b, c]]):
            if abs(X[three] @ R.T - X[[a, b, c]]).max() > 2 * tolerance:
                continue
            for _ in range(2):                   # then with all atoms
                d = np.linalg.norm((X @ R.T)[:, None] - X[None], axis=2)
                d[kinds[:, None] != kinds[None]] = np.inf
                to = d.argmin(axis=1)
                if len(set(to)) < n or d[np.arange(n), to].max() > 2 * tolerance:
                    break
                R = _fit(X, X[to])[0 if np.linalg.det(R) > 0 else 1]
            else:
                if np.linalg.norm(X @ R.T - X[to], axis=1).max() <= tolerance:
                    found[(tuple(to.tolist()), round(float(np.linalg.det(R))))] = R
    return [(R, np.array(key[0])) for key, R in sorted(found.items())]


def _table(found):
    """Which of the operations is the product of two others; -1 if none is."""
    names = {(tuple(to.tolist()), round(float(np.linalg.det(R)))): k
             for k, (R, to) in enumerate(found)}
    hands = [round(float(np.linalg.det(R))) for R, _ in found]
    return np.array([[names.get((tuple(b[a].tolist()), i * j), -1)
                      for (_, a), j in zip(found, hands)] for (_, b), i in zip(found, hands)])


def _closed(members, table):
    """The group that some operations generate, as a frozenset; None if it is not complete."""
    out = np.array(sorted(members), int)
    while True:
        more = np.union1d(out, table[np.ix_(out, out)])
        if more[0] < 0:
            return None
        if len(more) == len(out):
            return frozenset(out.tolist())
        out = more


def _exact(matrices, table):
    """The nearest true representation: matrices that multiply as the table says."""
    G = np.array(matrices)
    for _ in range(20):
        new = np.einsum("ghab,hcb->gac", G[table], G) / len(G)
        U, _, V = np.linalg.svd(new)
        new = U @ V
        if abs(new - G).max() < 1e-14:
            break
        G = new
    return new


class LocalSymmetry:
    """The operations of a point group on a set of atoms, found from where the atoms are.

    symbol      Hermann-Mauguin, or 'highest' for everything that the atoms show
    maps        {atom: its image}, to choose between several axes; positions in X
    """

    def __init__(self, X, kinds, symbol="highest", maps=None, tolerance=TOLERANCE):
        X = np.asarray(X, float)
        self.centre = X.mean(axis=0)
        X = X - self.centre
        found = self_symmetries(X, kinds, tolerance)
        table = _table(found)
        candidates = self._subgroups(found, table, str(symbol))
        if maps:
            candidates = [c for c in candidates if all(
                any(found[k][1][a] == b for k in c) for a, b in maps.items())]
        if not candidates:
            seen = Counter(_name(R) for R, _ in found if _name(R) != "1")
            raise ValueError(f"the atoms do not have the local symmetry {symbol}"
                             + (" that takes these atoms to each other" if maps else "")
                             + f" within {tolerance} A; they show "
                             + (", ".join(f"{n} of {k}" for k, n in sorted(seen.items())) or "none"))
        best = None
        for c in candidates:
            members = sorted(c)
            where = {k: i for i, k in enumerate(members)}
            small = np.array([[where[int(table[i, j])] for j in members] for i in members])
            G = _exact([found[k][0] for k in members], small)
            to = np.array([found[k][1] for k in members])
            ideal = self.average(X, G, to)
            away = np.linalg.norm(ideal - X, axis=1)
            if best is None or (away**2).sum() < best[0] - 1e-9:
                best = (away**2).sum(), G, to, ideal, away
        _, self.matrices, self.images, self.ideal, self.away = best

    @staticmethod
    def average(X, G, to):
        """The symmetrical shape nearest to X; any leading axes run over many shapes."""
        out = np.zeros(np.shape(X))
        for R, t in zip(G, to):
            out[..., t, :] += X @ R.T
        return out / len(G)

    def symmetrise(self, X):
        """X about the centre."""
        return self.average(X, self.matrices, self.images)

    def symmetrise_u(self, M):
        """Cartesian U (..., atoms, 3, 3) that the operations take into each other."""
        out = np.zeros(np.shape(M))
        for R, t in zip(self.matrices, self.images):
            out[..., t, :, :] += R @ M @ R.T
        return out / len(self.matrices)

    @property
    def orbits(self):
        """Which atoms are equivalent, as the lowest of them."""
        return self.images.min(axis=0)

    @staticmethod
    def _subgroups(found, table, symbol):
        if symbol == "highest":
            whole = _closed(range(len(found)), table)
            if whole is None:
                raise ValueError("the atoms show more symmetry than fits together; name the point "
                                 "group")
            return [whole]
        want = Counter(_kind(R) for R in point_group(symbol))
        size = sum(want.values())
        kinds = [_kind_near(R, want) for R, _ in found]
        use = [k for k, v in enumerate(kinds) if v is not None]
        if len(use) == len(found) == size and Counter(kinds) == want:
            return [g for g in [_closed(use, table)] if g is not None]
        if size == 1:
            return [_closed([k for k, (R, _) in enumerate(found) if _name(R) == "1"], table)]
        groups = {_closed([k], table) for k in use} - {None}
        for _ in range(2):                       # three generators are enough
            groups |= {_closed({*g, k}, table) for g in groups if len(g) < size
                       for k in use if k not in g} - {None}
            groups = {g for g in groups if size % len(g) == 0}
        return sorted((g for g in groups if len(g) == size
                       and Counter(kinds[k] for k in g) == want), key=sorted)


def _kind_near(R, want):
    """The kind among those wanted that a fitted matrix is: its angle is not exact."""
    det, trace = round(float(np.linalg.det(R))), float(np.trace(R))
    near = [(abs(trace - t), (d, t)) for d, t in want if d == det]
    return min(near)[1] if near and min(near)[0] < 0.12 else None


def _name(R):
    """2, 3, -1, m ... of a fitted matrix."""
    det = np.linalg.det(R)
    c = np.clip((np.trace(R) * np.sign(det) - 1) / 2, -1, 1)
    angle = np.degrees(np.arccos(c))
    n = 1 if angle < 6 else min(range(2, 13), key=lambda k: min(
        abs(angle - 360 * j / k) + 0.2 * k for j in range(1, k)))
    return str(n) if det > 0 else {1: "-1", 2: "m"}.get(n, f"-{n}")
