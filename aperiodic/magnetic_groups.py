"""The 1651 magnetic space groups by name: which one a list of operations is, its symbols by Belov,
Neronova & Smirnova (BNS) and by Opechowski & Guccione (OG), its operations in the setting of the
BNS tables, and the way from any other setting to that one.

spglib has the groups and finds them; the symbols, and what has to change from its settings to those
of the tables, are in magnetic_groups.txt (tools/magnetic_table.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from .symmetry import Operation, SuperspaceGroup

UNIT = 48


@dataclass(frozen=True)
class MagneticGroup:
    uni: int                             # 1 to 1651, in the order of the BNS numbers
    number: str                          # BNS: 62.448
    symbol: str
    og_number: str
    og_symbol: str
    R: np.ndarray                        # x(tables) = R x(spglib) + t
    t: np.ndarray

    def __str__(self):
        return f"{self.symbol} (BNS {self.number}; OG {self.og_number} {self.og_symbol})"

    @property
    def family(self):
        """The number of the space group that is left if time reversal is taken off (that of the
        lattice of the tables, for a group with primed translations)."""
        return int(self.number.split(".")[0])

    @property
    def kind(self):
        """1: no primes; 2: 1' itself; 3: primed rotations; 4: primed translations."""
        return _spglib().get_magnetic_spacegroup_type(self.uni).type

    def group(self):
        """Its operations in the setting of the tables."""
        d = _spglib().get_magnetic_symmetry_from_database(self.uni)
        back = np.linalg.inv(self.R)
        out = []
        for W, w, primed in zip(d["rotations"], d["translations"], d["time_reversals"]):
            W = np.round(self.R @ W @ back).astype(int)
            w = self.R @ w + self.t - W @ self.t
            out.append(_operation(W, w, -1 if primed else 1))
        return SuperspaceGroup(sorted(out, key=lambda op: (op.time < 0, _far(op))))


def _far(op):
    """The identity first, the lattice translations last."""
    one = (op.R3 == np.eye(3)).all()
    return one and bool(op.v.any())


def _operation(W, w, time):
    near = np.round(w * UNIT) / UNIT
    w = np.where(abs(w - near) < 1e-3, near, w) % 1.0
    R = np.eye(4, dtype=int)
    R[:3, :3] = W
    return Operation(R, np.append(w, 0.0), time)


def _spglib():
    try:
        import spglib
    except ImportError:
        raise ValueError("this needs the package spglib: pip install spglib") from None
    if tuple(int(n) for n in spglib.__version__.split(".")[:2]) < (2, 8):
        raise ValueError(f"spglib {spglib.__version__} gives some magnetic groups wrong names (those "
                         "of family 37): pip install --upgrade spglib")
    return spglib


@lru_cache(maxsize=1)
def table():
    out = []
    text = Path(__file__).with_name("magnetic_groups.txt").read_text(encoding="utf-8")
    for uni, line in enumerate(text.splitlines(), 1):
        number, symbol, og, og_symbol, *change = line.split("\t")
        R, t = np.eye(3), np.zeros(3)
        if change:
            values = np.array(change[0].split(), float)
            R, t = values[:9].reshape(3, 3), values[9:]
        out.append(MagneticGroup(uni, number, symbol, og, og_symbol, R, t))
    return out


def plain_name(symbol):
    """Spaces, braces and the case of a subscript do not matter: P_C m c a, P_Cmca."""
    return re.sub(r"[\s{}]", "", symbol).replace("’", "'")


def named(text):
    """The magnetic group of a BNS number (62.448), an OG number (62.8.509) or a symbol of either
    kind, or None. A symbol that means different groups in the two notations is that of BNS."""
    text = plain_name(str(text))
    for kind in ("number", "og_number", "symbol", "og_symbol"):
        for row in table():
            if plain_name(getattr(row, kind)) == text:
                return row
    return None


def identify(operations, direct, symprec=1e-5):
    """The magnetic group of ordinary operations (of time and space) on the axes `direct` (rows)."""
    spglib = _spglib()
    found = spglib.get_magnetic_spacegroup_type_from_symmetry(
        [op.R3 for op in operations], [op.v[:3] for op in operations],
        [op.time < 0 for op in operations], lattice=direct, symprec=symprec)
    if found is None:
        raise ValueError("the magnetic group could not be named; please report this")
    return table()[found.uni_number - 1]


def standard(operations, direct):
    """(group, P, p): the axes of the BNS tables in the present ones, in columns, and their
    origin. It is found from points in general places with moments in general directions."""
    spglib = _spglib()
    group = identify(operations, direct)
    if any((op.R3 == np.eye(3)).all() and op.time < 0 and not op.v[:3].any() for op in operations):
        from .supergroups import standard as ordinary
        _, _, rows, origin = ordinary(direct, [(op.R3, op.v[:3]) for op in operations
                                               if op.time > 0])
        P, p = rows.T, origin
        for t in [np.zeros(3)]:
            if _agrees(group, operations, P, p):
                return group, P, p
        raise ValueError(f"{group.number}: the setting of the tables was not found; please "
                         "report this")
    rng = np.random.default_rng(1)
    places, moments, numbers = [], [], []
    C = direct.T
    for k in range(3):
        x, m = rng.uniform(size=3), rng.uniform(-3, 3, 3)
        for op in operations:
            places.append((op.R3 @ x + op.v[:3]) % 1.0)
            moments.append(op.time * op.det * (C @ op.R3 @ np.linalg.inv(C) @ m))
            numbers.append(k + 1)
    found = spglib.get_magnetic_symmetry_dataset((direct, places, numbers, moments), symprec=1e-4)
    if found is None or found.uni_number != group.uni:
        raise ValueError(f"{group.number}: the setting of the tables was not found; please "
                         "report this")
    M = group.R @ found.transformation_matrix                # x(tables) = M x + s
    s = group.R @ found.origin_shift + group.t
    P = np.linalg.inv(M)
    P = np.round(P * 24) / 24
    p = -P @ s
    near = np.round(p * UNIT) / UNIT
    p = np.where(abs(p - near) < 1e-4, near, p)
    if not _agrees(group, operations, P, p):
        raise ValueError(f"{group.number}: the setting of the tables was not found; please "
                         "report this")
    return group, P, p


def _agrees(group, operations, P, p):
    """Are these operations, in the new axes, those of the tables?"""
    M, new = np.linalg.inv(P), set()
    for op in operations:
        W = M @ op.R3 @ P
        if abs(W - np.round(W)).max() > 1e-3:
            return False
        new.add(_key(np.round(W), M @ (op.R3 @ p + op.v[:3] - p), op.time))
    return new <= {_key(op.R3, op.v[:3], op.time) for op in group.group().operations}


def _key(W, w, time):
    return (tuple(np.asarray(W).astype(int).ravel().tolist()),
            tuple((np.round(np.asarray(w) * UNIT).astype(int) % UNIT).tolist()), time)
