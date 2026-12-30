"""Wyckoff letters of atoms, after the space group has been brought to its standard setting.

The positions of the 230 groups come from cctbx (tools/wyckoff_table.py). A letter can depend on
which of several equivalent origins or axes is taken (a and b of P -1 change places when the
origin moves by c/2): the ones given here belong to the coordinates as they are.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gemmi
import numpy as np

ON = 0.01                            # Angstrom from a position that count as on it


def _arrays(op):
    return np.array(op.rot) / op.DEN, np.array(op.tran) / op.DEN


@lru_cache(maxsize=None)
def positions(number):
    """[(letter, multiplicity, P, p)] of a space group, special ones first; P x + p is the point
    of the position nearest in kind to x."""
    with np.load(Path(__file__).with_name("wyckoff.npz")) as z:
        row = str(z["positions"][number])
    out = []
    for entry in row.split(";")[::-1]:
        letter, m, op = entry.split()
        P, p = np.empty((3, 3)), np.empty(3)
        for i, part in enumerate(op.split(",")):
            P[i], p[i] = _linear(part)
        out.append((letter.replace("@", "A"), int(m), P, p))       # the 27th, of P m m m
    return sorted(out, key=lambda row: row[1])


def _linear(text):
    """The factors of x, y and z in '1/2*x-1/2*y+1/4', and the constant."""
    values, constant = np.zeros(3), 0.0
    for term in text.replace("-", "+-").split("+"):
        if not term:
            continue
        sign, term = (-1, term[1:]) if term[0] == "-" else (1, term)
        factor, _, name = term.rpartition("*")
        if name in "xyz":
            number, axis = factor or "1", "xyz".index(name)
        else:
            number, axis = name, None
        a, _, b = number.partition("/")
        value = sign * float(a) / float(b or 1)
        if axis is None:
            constant += value
        else:
            values[axis] += value
    return values, constant


def setting(operations):
    """gemmi's space group for the rotations and translations of ordinary space, or None."""
    listed = {}
    for op in operations:
        v = gemmi.Op.DEN * op.v[:3]
        if abs(v - np.round(v)).max() > 1e-3:
            return None
        g = gemmi.Op()
        g.rot = (gemmi.Op.DEN * op.R3).astype(int).tolist()
        g.tran = (np.round(v).astype(int) % gemmi.Op.DEN).tolist()
        listed[g.triplet()] = g
    try:
        return gemmi.find_spacegroup_by_ops(gemmi.GroupOps(list(listed.values())))
    except (RuntimeError, ValueError):
        return None


def letter(group, x, cell):
    """(letter, multiplicity in the standard cell) of a place in a setting known to gemmi."""
    C, c = _arrays(group.basisop.inverse())      # from this setting to the standard one
    back = np.linalg.inv(C)
    metric = back.T @ cell.direct
    y = C @ x + c
    operations = [_arrays(op) for op in
                  gemmi.get_spacegroup_reference_setting(group.number).operations()]
    points = np.array([R @ y + v for R, v in operations]) % 1
    shifts = np.array(list(np.ndindex(3, 3, 3))) - 1
    points = (points[:, None] + shifts).reshape(-1, 3)
    for name, m, P, p in positions(group.number):
        if (np.linalg.norm((points @ P.T + p - points) @ metric, axis=1) < ON).any():
            return name, m
    raise AssertionError("every place is on the general position")


def wyckoff_letters(structure):
    """The letter of every atom, for its average place in a modulated structure; None where the
    setting of the space group is not a listed one."""
    found, out = {}, []
    for atom in structure.atoms:
        frame = structure.frame(atom)
        key = id(frame.group)
        if key not in found:
            found[key] = setting(frame.group.operations)
        out.append(letter(found[key], atom.x, frame.cell)[0] if found[key] else None)
    return out
