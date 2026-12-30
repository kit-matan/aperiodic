"""Makes aperiodic/magnetic_groups.txt: the symbols of the 1651 magnetic space groups by Belov,
Neronova & Smirnova (BNS) and by Opechowski & Guccione (OG), and how the settings of the BNS tables
lie in those that spglib takes.

The source is `symm_data_magnetic.sqlite` of pymatgen-core (MIT licence), whose data come from the
tables of magnetic space groups by H. T. Stokes and B. J. Campbell, https://iso.byu.edu.

    python tools/magnetic_table.py symm_data_magnetic.sqlite

Each row is: BNS number, BNS symbol, OG number, OG symbol and, if it is not a,b,c;0,0,0, the change
from spglib's setting to that of the tables, x' = R x + t written as x,y,z. Every group is checked:
the operations of spglib, so changed, are those of the table.
"""
from ast import literal_eval
from itertools import permutations, product
from pathlib import Path
import sqlite3
import sys

import numpy as np
import spglib

UNIT = 48


def key(operations):
    return {(tuple(np.round(R).astype(int).ravel()), tuple(np.round(t * UNIT).astype(int) % UNIT),
             bool(s)) for R, t, s in operations}


def lattice(blob):
    rows = np.frombuffer(blob, np.uint8).reshape(-1, 4)
    return [r[:3] / r[3] for r in rows]


def of_table(db, points, row):
    """The operations of the table with its lattice translations."""
    number, symops, cell = row
    hexagonal = int(143 <= number <= 194)
    out = []
    for r in np.frombuffer(symops, np.uint8).reshape(-1, 6):
        W = points[r[0] - 1, hexagonal]
        for v in lattice(cell):
            out.append((W, r[1:4] / r[4] + v, r[5] != 1))
    return key(out)


def change(ours, wanted):
    """(R, t) that makes `ours` the operations `wanted`."""
    turns = [np.eye(3, dtype=int)]
    for p in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            R = np.zeros((3, 3), int)
            R[range(3), p] = signs
            if np.linalg.det(R) > 0:
                turns.append(R)
    grid = sorted(product(range(0, 8), repeat=3), key=sum)
    for R in turns:
        back = np.linalg.inv(R)
        new = [(R @ W @ back, R @ w, s) for W, w, s in ours]
        if {(k[0], k[2]) for k in key(new)} != {(k[0], k[2]) for k in wanted}:
            continue
        for t in grid:
            t = np.array(t) / 8
            if all(next(iter(key([(W, w + t - W @ t, s)]))) in wanted for W, w, s in new):
                return R, t
    return None


def main():
    db = sqlite3.connect(sys.argv[1])

    def blob(text):
        return literal_eval(text) if isinstance(text, str) else text
    points = {}
    for idx, hexagonal, matrix in db.execute("select idx, hex, matrix from point_operators"):
        points[idx, hexagonal] = np.array(
            [int(v) for v in matrix.strip("[]").replace("[", " ").replace("]", " ")
             .replace(",", " ").split()]).reshape(3, 3)
    out, changed = [], 0
    for uni in range(1, 1652):
        kind = spglib.get_magnetic_spacegroup_type(uni)
        major, minor = map(int, kind.bns_number.split("."))
        symops, cell, bns, *og, name = db.execute(
            "select BNS_symops, BNS_lattice, BNS_label, OG1, OG2, OG3, OG_label from space_groups "
            "where BNS1 = ? and BNS2 = ?", (major, minor)).fetchone()
        assert ".".join(map(str, og)) == kind.og_number
        wanted = of_table(db, points, (major, blob(symops), blob(cell)))
        d = spglib.get_magnetic_symmetry_from_database(uni)
        ours = list(zip(d["rotations"], d["translations"], d["time_reversals"]))
        row = [kind.bns_number, bns, kind.og_number, name]
        if key(ours) != wanted:
            found = change(ours, wanted)
            if found is None:
                raise SystemExit(f"{kind.bns_number} {bns}: no change of setting found "
                                 f"({len(key(ours))} and {len(wanted)} operations)")
            R, t = found
            row.append(" ".join(f"{v:g}" for v in (*R.ravel(), *t)))
            changed += 1
        out.append("\t".join(row))
    path = Path(__file__).parents[1] / "aperiodic" / "magnetic_groups.txt"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{path}: {len(out)} groups, {changed} in another setting than spglib's")


if __name__ == "__main__":
    main()
