"""The standard names of irreducible representations (GM2+, X3, DT5...), as ISODISTORT, Jana2020
and the Bilbao server use them.

The characters behind the names are read from tables the user has (`irtables`). The space group is
brought to the standard setting of those tables, and a name is given only if every operation and
every character agrees.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import re

import gemmi
import numpy as np

from . import irtables

MISSING = ("they need ISOTROPY's table CIR_data.txt, free at https://iso.byu.edu, in the folder "
           "Aperiodic of the home folder")
BEYOND = ("this k is none of the special points, all that the package irreptables has; others "
          "need ISOTROPY's table CIR_data.txt, free at https://iso.byu.edu, in the folder "
          "Aperiodic of the home folder")


def _standard(analysis):
    """(number of the space group, P, p) with P x + p the place x in the standard setting."""
    listed = []
    for op in analysis.structure.group.operations:
        g = gemmi.Op()
        g.rot = (24 * op.R3).tolist()
        g.tran = [int(round(24 * v)) % 24 for v in op.v[:3]]
        if abs(24 * op.v[:3] - np.round(24 * op.v[:3])).max() > 1e-3:
            return None
        listed.append(g)
    ops = gemmi.GroupOps(listed)
    found = gemmi.find_spacegroup_by_ops(ops)
    if found is None:
        return None
    table_ops = {tuple(R.ravel()): v for R, v in irtables.table(found.number)[0]}
    centred = _centring(found.number)
    for change in (found.basisop, found.basisop.inverse()):
        P, p = np.array(change.rot) / 24, np.array(change.tran) / 24
        lattice = np.array([*np.eye(3), *analysis.centring]) @ P.T
        away = lattice[:, None] - centred
        if abs(np.linalg.det(P) * len(centred) - len(analysis.centring)) > 1e-6 or \
                (abs(away - np.round(away)).max(axis=2).min(axis=1) > 1e-4).any():
            continue                     # another lattice
        back = np.linalg.inv(P)
        for op in analysis.structure.group.operations:
            R = P @ op.R3 @ back
            v = table_ops.get(tuple(np.round(R).astype(int).ravel()))
            if v is None or abs(R - np.round(R)).max() > 1e-6 or not _lattice(
                    analysis, back @ (P @ op.v[:3] + p - R @ p - v)):
                break
        else:
            return found.number, P, p
    return None


def _centring(number):
    return np.array(gemmi.get_spacegroup_reference_setting(number).operations().cen_ops) / 24


def _lattice(analysis, T):
    return any(abs(T - c - np.round(T - c)).max() < 1e-4 for c in analysis.centring)


@dataclass
class _Way:
    """One way to see a k as one of the kinds of k of the tables."""
    point: irtables.Point
    numbers: np.ndarray           # the free numbers of the point
    g: tuple                      # the operation: k g is the point, but for the reciprocal lattice
    sign: int                     # -1: it is -k
    plain: bool                   # k itself is the point

    @property
    def rank(self):
        """Lowest for the way to choose: k as given, or else small numbers, rather positive."""
        return (not self.plain, round(float(abs(self.numbers).sum()), 4),
                int((self.numbers < -1e-6).sum()), -self.sign)


def _ways(k, number, operations, points):
    """All ways, for the most special kind of k that fits."""
    near = np.array(list(product(range(-2, 3), repeat=3)))
    centred, out, level = _centring(number), [], None
    for point in points:
        if level is not None and len(point.free) > level:
            break
        project = np.linalg.pinv(point.free) if len(point.free) else np.zeros((3, 0))
        for sign, g in product((1, -1), operations):
            q = sign * k @ g[0] - point.K
            h = np.vstack([np.zeros(3), np.round(q) + near])
            h = h[(abs(h @ centred.T - np.round(h @ centred.T)) < 1e-6).all(axis=1)]
            numbers = (q - h) @ project
            for i in np.flatnonzero(abs(numbers @ point.free - q + h).max(axis=1) < 1e-4):
                level = len(point.free)
                out.append(_Way(point, numbers[i], g, sign, bool(
                    sign == 1 and not h[i].any() and (g[0] == np.eye(3)).all())))
    return sorted(out, key=lambda way: way.rank)


def _order(way, keep, operations, own):
    """Which representation of the point each of the characters `own` is, or None if they do not
    agree one to one. In the tables a translation T at k is exp(+2 pi i k.T): only so are all 230
    groups consistent. The amplitudes S of a wave k take exp(-2 pi i k.T), so it is their complex
    conjugates, which the moments contain just as much, that belong to k, and they themselves to
    -k."""
    point, (G, t) = way.point, way.g
    K = point.K + way.numbers @ point.free
    listed, inverse = point.characters(way.numbers), np.linalg.inv(G).round().astype(int)
    places = {tuple(operations[n][0].ravel()): i for i, n in enumerate(point.keep)}
    chi = []
    for R, v in keep:                    # the operation as it acts at the point
        i = places.get(tuple((inverse @ R @ G).ravel()))
        if i is None:
            return None
        T = inverse @ (R @ t + v - t) - operations[point.keep[i]][1]
        chi.append(listed[:, i] * np.exp(2j * np.pi * K @ T))
    characters = own.conj() if way.sign == 1 else own
    same = abs(characters[:, None] - np.array(chi).T).max(axis=2) < 1e-2
    if not ((same.sum(0) == 1).all() and (same.sum(1) == 1).all()):
        return None
    return tuple(same.argmax(axis=1).tolist())


def names(analysis):
    """({number of the representation: its name}, what k is in the tables) for an `Analysis`, or
    ({}, why there are none)."""
    if irtables.isotropy() is None and irtables.bilbao() is None:
        return {}, MISSING
    try:
        standard = _standard(analysis)
        if standard is None:
            return {}, "the space group is in no tabulated setting"
        number, P, p = standard
        operations, points = irtables.table(number)
    except ValueError as e:
        return {}, str(e)
    back = np.linalg.inv(P)
    keep = [(np.round(P @ op.R3 @ back).astype(int), P @ op.v[:3] + p - P @ op.R3 @ back @ p)
            for op in analysis.keep]
    own = np.array([irrep.characters for irrep in analysis.irreps])
    ways = _ways(analysis.k @ back, number, operations, points)
    if not ways:
        return {}, BEYOND
    order = _order(ways[0], keep, operations, own)
    if order is None:
        return {}, "the characters are not those of the tables"
    setting = "" if (P == np.eye(3)).all() and not p.any() else \
        " of " + gemmi.get_spacegroup_reference_setting(number).xhm()
    point = ways[0].point
    text = f"k is {_symbol(point)}{setting}" + _numbers(ways[0], ", ")
    seen = {}                            # the same k with other numbers, not far out
    for way in ways:
        if (abs(way.numbers) <= .5).all():
            seen.setdefault(_numbers(way, ""), set()).add(_order(way, keep, operations, own))
    other = next((numbers for numbers, orders in seen.items() if order not in orders), None)
    if other:
        text += f"; seen as {other}, the same wave, they are in another order"
    return {irrep.number: point.irreps[i][0] for irrep, i in zip(analysis.irreps, order)}, text


def _symbol(point):
    """Such as DT (0 0 g) or P (1/3 1/3 g)."""
    parts = []
    for i in range(3):
        text = str(Fraction(point.K[i]).limit_denominator(24)) if abs(point.K[i]) > 1e-6 else ""
        for letter, row in zip(point.letters, point.free):
            part = Fraction(row[i]).limit_denominator(24)
            if part:
                size = "" if abs(part) == 1 else str(abs(part))
                text += ("-" if part < 0 else "+" if text else "") + size + letter
        parts.append(text or "0")
    return f"{point.name} ({' '.join(parts)})"


def _numbers(way, before):
    text = ", ".join(f"{a} = {x + 0.0:.5g}" for a, x in zip(way.point.letters, way.numbers))
    return before + text if text else ""


def chosen(text, named):
    """The numbers in an entry such as 5, 2+5 or mGM2+mGM5+; `named` as `names` gives it."""
    numbers, rest = [], text.strip() or "?"
    by_name = {name: number for number, name in named.items()}
    while rest:
        hit = re.match(r"(\d+)|m?([A-Z]+\d+)([+-]?)", rest)
        if not hit:
            raise ValueError("--irreps needs numbers or names of representations, such as 2 or "
                             f"mGM5+; '{text}' is neither")
        end = hit.end()
        if hit[1]:
            numbers.append(int(hit[1]))
        else:
            name = hit[2] + hit[3]
            if name not in by_name and hit[3] == "+" and hit[2] in by_name:
                name, end = hit[2], end - 1                # the + only joins it to the next
            if name not in by_name:
                raise ValueError(f"no representation '{hit[0]}'" + (
                    "" if named else ": no standard names are known here, only numbers"))
            numbers.append(by_name[name])
            also = re.match(r"([A-Z]+)(\d+)", rest[end:])       # LD1LE1: E is the name at -k
            if also and also[0] not in by_name and also[2] == re.sub("[A-Z+-]", "", name) \
                    and also[1][0] == name[0]:
                end += also.end()
        rest = rest[end:]
        if rest[:1] == "+":
            rest = rest[1:]
            if not rest:
                raise ValueError(f"no representation '{text}'")
        elif rest and hit[1]:
            raise ValueError(f"no representation '{text}'")
    return frozenset(numbers)
