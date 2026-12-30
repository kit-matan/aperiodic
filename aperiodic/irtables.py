"""Published tables of the irreducible representations of the space groups, from files the user
has: none comes with this program, and nothing but numbers is read from them.

- ISO-IR of the ISOTROPY Software Suite: the file CIR_data.txt, or the CIR_data.zip it comes in,
  from https://iso.byu.edu. All kinds of k: points, lines, planes and the general k.
  H. T. Stokes, B. J. Campbell & R. Cordes, Acta Cryst. A69, 388-395 (2013).
- The tables of the Bilbao Crystallographic Server in the package `irreptables` (GPL), if it is
  installed. Only the points of highest symmetry.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
import os
import re
import zipfile

import numpy as np

VARIABLE = "APERIODIC_IRREPS"
PLACES = ("CIR_data.txt", "CIR_data.zip", "CIR_data/CIR_data.txt")


@dataclass
class Point:
    """A kind of k: a point (no free numbers), a line, a plane or the general k."""
    name: str
    K: np.ndarray                 # k = K + the free numbers @ free
    free: np.ndarray              # a row for each free number
    letters: str                  # its letters, of a, b, g
    keep: list                    # numbers of the operations that keep k
    irreps: list                  # (name, characters / exp(2 pi i k.shift), shift), by operation

    def characters(self, numbers):
        """Those of its representations at these free numbers, for the operations as listed; a
        lattice translation T has exp(+2 pi i k.T)."""
        k = self.K + np.asarray(numbers) @ self.free
        return np.array([c * np.exp(2j * np.pi * shift @ k) for _, c, shift in self.irreps])


def isotropy():
    """The user's copy of ISO-IR: the file named by APERIODIC_IRREPS, or one in ~/Aperiodic."""
    given = os.environ.get(VARIABLE)
    places = [Path(given)] if given else [Path.home() / "Aperiodic" / p for p in PLACES]
    return next((p for p in places if p.is_file()), None)


def bilbao():
    found = find_spec("irreptables")
    path = Path(found.origin).parent / "data" / "tables" if found and found.origin else None
    return path if path and path.is_dir() else None


def table(number):
    """(operations (R, v) of a space group in its standard setting, [Point]), from the best of
    the tables at hand; None if there are none."""
    file = isotropy()
    if file:
        try:
            return _isotropy(file, file.stat().st_mtime, number)
        except (ValueError, IndexError, OSError, zipfile.BadZipFile) as e:
            raise ValueError(f"{file} is not a whole CIR_data.txt of ISO-IR, or its zip ({e})")
    return _bilbao(bilbao(), number) if bilbao() else None


# ISO-IR -----------------------------------------------------------------------------------
_HEAD = r'^ *\d+ +(%d) +"[^"\n]*" +"([^"\n]*)" +(\d+) +\d+ +(\d+) +\d+ +(\d+)'


def _text(file):
    if not zipfile.is_zipfile(file):
        return file.read_bytes()
    with zipfile.ZipFile(BytesIO(file.read_bytes())) as z:
        inside = [n for n in z.namelist() if n.rpartition("/")[2] == "CIR_data.txt"]
        if not inside:
            raise ValueError("no CIR_data.txt in it")
        return z.read(inside[0])


@lru_cache(maxsize=8)
def _isotropy(file, _, number):
    """The file has a record for each representation: a line with the numbers of the group and of
    the representation, their names, the dimension d, the type, the numbers of k in its star
    (with -k and without) and of operations; the star, 16 whole numbers for each k; then, for
    each operation, its 4x4 matrix, the translation the matrix of the representation goes with
    (only where k has free numbers), and that matrix, d x d, with exp(2 pi i k.t) taken out.

    The first arm of the star owns the first block of the matrices; the operations that keep it
    are those where the block is not empty."""
    text = _text(file)
    heads = list(re.finditer((_HEAD % number).encode(), text, re.M))
    if not heads:
        raise ValueError(f"nothing about space group {number}")
    operations, points = None, {}
    for head in heads:
        name = head[2].decode().strip()
        d, arms, count = (int(head[i]) for i in (3, 4, 5))
        size = d // arms
        *star, rest = text[head.end():_end(text, head.end())].split(None, 16 * arms)
        first = np.array(star[:16], int).reshape(4, 4)     # x, y, z, their denominator: the fixed
        rows = [i for i in (1, 2, 3) if first[i, :3].any()]    # part, then a, b and g
        words = re.sub(rb"\s*,\s*", b",", rest).split()
        lead = 20 if rows else 16
        if len(words) != count * (lead + d * d):
            raise ValueError(f"the record of {name} of group {number} is not whole")
        listed, keep, characters, shifts = [], [], [], []
        for i in range(count):
            own = words[i * (lead + d * d):]
            M = np.array(own[:16], int).reshape(4, 4)
            v = M[:3, 3] / M[3, 3]
            listed.append((M[:3, :3] // M[3, 3], v))
            block = np.array([[complex(*map(float, w.strip(b"()").split(b",")))
                               for w in own[lead + d * r:lead + d * r + size]]
                              for r in range(size)])
            if abs(block).max() < 1e-6:
                continue
            shift = np.array(own[16:20], int) if rows else np.array([0, 0, 0, 1])
            keep.append(i)
            characters.append(np.trace(block))
            shifts.append(shift[:3] / shift[3])
        if operations is None:
            operations = listed
        elif not all((R == S).all() and abs(v - w).max() < 1e-6
                     for (R, v), (S, w) in zip(operations, listed)):
            raise ValueError(f"the operations of {name} of group {number} are in another order")
        kind = re.match("[A-Z]+", name)[0]
        if kind not in points:
            free = np.array([first[i, :3] / first[i, 3] for i in rows]).reshape(-1, 3)
            points[kind] = Point(kind, first[0, :3] / first[0, 3], free,
                                 "".join("abg"[i - 1] for i in rows), keep, [])
        points[kind].irreps.append((name, np.array(characters), np.array(shifts)))
    return operations, sorted(points.values(), key=lambda p: len(p.free))


def _end(text, start):
    """Where the record ends: before the next line that has names in quotes."""
    quote = text.find(b'"', start)
    return len(text) if quote < 0 else text.rfind(b"\n", start, quote)


# Bilbao -----------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _bilbao(folder, number):
    operations, points = [], []
    for line in (folder / f"irreps-SG={number}-scal.dat").read_text(encoding="utf-8").splitlines():
        words = line.split()
        if words[:1] == ["kpoint"]:
            name, k, which = line.split(":")
            k = np.array(k.split(), float)
            points.append(Point(name.split()[1], np.round(12 * k) / 12, np.zeros((0, 3)), "",
                                [int(w) - 1 for w in which.split()], []))
            if abs(points[-1].K - k).max() > 1e-4:
                raise ValueError(f"unexpected k point {k} in the table of group {number}")
        elif points and words:
            n, values = len(points[-1].keep), np.array(words[2:], float)
            if len(values) == 2 * n:                       # sizes, and phases over pi
                values = values[:n] * np.exp(1j * np.pi * values[n:])
            points[-1].irreps.append((words[0], values, np.zeros((n, 3))))
        elif len(words) == 12:
            values = np.array(words, float)
            operations.append((values[:9].reshape(3, 3).round().astype(int), values[9:]))
    return operations, points
