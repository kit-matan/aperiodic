"""Structures from files that hold little more than a cell and atoms: the DIF text of RRUFF and
the American Mineralogist database, PDB, XYZ, and the boxes of RMCProfile."""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np

from .structure import U_NAMES

ALIKE = {"WA": "O", "WAT": "O", "OH": "O", "OW": "O", "D": "H"}   # names that are not elements
B8 = 8 * math.pi**2


def _element(name):
    import gemmi
    letters = re.match(r"[A-Za-z]*", name).group(0)
    if letters.upper() in ALIKE:
        return ALIKE[letters.upper()]
    for n in (2, 1):                    # Oh, Oa, O1w: oxygen; Co, Ca as they are
        found = gemmi.Element(letters[:n].capitalize())
        if len(letters) >= n and found.atomic_number > 0:
            return found.name
    raise ValueError(f"'{name}' is no element")


def _group(symbol, cell, atoms, notes):
    """The operations of a symbol such as I4_1/amd or Fd3m. Where the group has two origins, the
    one that keeps the atoms further apart."""
    import gemmi
    symbol = symbol.strip()
    text = symbol.lstrip("*").replace("_", "")
    found, m = None, re.fullmatch(r"([PABCI])\s*(21|2|m|[abcn]|(?:21|2)/[mabcn])", text)
    askew = [abs(v - 90) > 1e-3 for v in cell[3:]]
    if m and sum(askew) < 2 and not askew[1]:   # monoclinic, but b is not the axis
        axes = [("1", "1", m[2]), (m[2], "1", "1")]
        for one in axes[::-1] if askew[0] else axes if askew[2] else ():
            found = found or gemmi.find_spacegroup_by_name(" ".join((m[1], *one)))
    found = found or gemmi.find_spacegroup_by_name(text, cell[3], cell[5])
    if found is None and (m := re.fullmatch(r"([PABCIFR])\s*(.+)", text)):
        found = gemmi.find_spacegroup_by_name(f"{m[1]} {m[2]}", cell[3], cell[5])
    if found is None:
        short = [g for g in gemmi.spacegroup_table()
                 if g.hm.replace(" ", "") == text.replace(" ", "")
                 or g.short_name() == text.replace(" ", "")]
        found = short[0] if short else None
    if found is None:
        raise ValueError(f"unknown space group '{symbol}'")
    choices = [g for g in gemmi.spacegroup_table() if g.hm == found.hm and g.ext in "12"
               and g.ext] if found.ext in ("1", "2") else []
    if len(choices) == 2:
        near = [_nearest(cell, atoms, g) for g in choices]
        found = choices[int(near[1] >= near[0])]
        notes.append(f"{found.hm} has two origins: taken as choice {found.ext}, with "
                     f"{max(near):.2f} A between the nearest atoms, not {min(near):.2f} A")
    elif atoms and (near := _nearest(cell, atoms, found)) < 0.8:
        notes.append(f"two atoms are only {near:.2f} A apart: the file may mean another origin or "
                     f"setting than {found.xhm()}")
    return [op.triplet() for op in found.operations()]


def _nearest(cell, atoms, group):
    """The shortest distance of two atoms that are not on one place."""
    import gemmi
    x = np.array([a["x"] for a in atoms], float)
    all_x = np.concatenate([(x @ (np.array(op.rot).T / 24) + np.array(op.tran) / 24)
                            for op in group.operations()])
    ortho = np.array(gemmi.UnitCell(*cell).orth.mat.tolist())
    steps = np.array(np.meshgrid(*[(-1, 0, 1)] * 3)).reshape(3, -1).T
    best = np.inf
    for one in x:
        d = all_x - one
        d = (d - np.round(d))[:, None] + steps
        d = np.linalg.norm(d @ ortho.T, axis=2)
        best = min(best, d[d > 0.1].min())
    return best


def _named(rows):
    """Atoms with labels of their own from (element as given, x, occupancy, U)."""
    count, out = {}, []
    for name, x, occ, U in rows:
        element = _element(name)
        count[element] = count.get(element, 0) + 1
        out.append({"label": f"{element}{count[element]}", "element": element,
                    "x": [round(float(v), 6) for v in x], "occ": round(float(occ), 5), "U": U})
    return out


def read_dif(path):
    """The text files of RRUFF and of the American Mineralogist crystal structure database."""
    text = Path(path).read_text(encoding="latin-1")
    if text.startswith("{\\rtf"):               # some are saved with formatting
        text = re.sub(r"\\pard?\b *\n?", "\n", text)
        text = re.sub(r"\\[a-z]+-?\d* ?|[{}]", "", text)
    lines = [ln.strip() for ln in text.splitlines()]
    cell = re.search(r"CELL PARAMETERS:(.*)", text)
    group = re.search(r"SPACE GROUP:(.*)", text)
    head = next((k for k, ln in enumerate(lines) if ln.split()[:1] == ["ATOM"]), None)
    if not cell or not group or head is None:
        raise ValueError(f"{path}: no cell, space group or atoms")
    cell = [float(v) for v in cell[1].split()[:6]]
    thermal = lines[head].upper().split()[-1]
    rows, more = [], lines[head].upper().split()[4:]
    for ln in lines[head + 1:]:
        words = ln.split()
        try:
            values = [float(v) for v in words[1:]]
        except ValueError:
            break
        if len(values) < 3 or not re.match("[A-Za-z]", words[0]):
            break
        rest = dict(zip(more, values[3:]))
        B = rest.get("ISO(B)", rest.get(thermal, 0.0))
        # a third printed as .33333 is one
        x = [round(v * 12) / 12 if abs(v * 12 - round(v * 12)) < 1e-3 else v for v in values[:3]]
        rows.append((words[0], x, rest.get("OCCUPANCY", rest.get("OCC", 1.0)),
                     round(B / B8, 6) if B > 0 else 0.01))
    title = next((ln for ln in lines if ln and "PARAMETERS" not in ln), Path(path).stem)
    notes, atoms = [], _named(rows)
    return {"title": title, "cell": cell, "symmetry": _group(group[1], cell, atoms, notes),
            "atoms": atoms}, notes


def read_pdb(path, cell=None, group=None):
    import gemmi
    entry = gemmi.read_structure(str(path))
    if cell is None:
        if not entry.cell.is_crystal():
            raise ValueError(f"{path}: has no cell; give --cell and --group")
        cell = list(entry.cell.parameters)
    box, rows = gemmi.UnitCell(*cell), []
    for cra in entry[0].all():
        a = cra.atom
        if a.aniso.nonzero():
            U = _to_axes(np.array(a.aniso.as_mat33().tolist()), box)
        else:
            U = round(a.b_iso / B8, 6) if a.b_iso > 0 else 0.01
        rows.append((a.element.name, box.fractionalize(a.pos).tolist(), a.occ, U))
    notes, atoms = [], _named(rows)
    symbol = group or entry.spacegroup_hm or "P 1"
    return {"title": entry.name or Path(path).stem, "cell": list(cell),
            "symmetry": _group(symbol, cell, atoms, notes), "atoms": atoms}, notes


def read_xyz(path, cell=None, group=None):
    """Element and x, y, z in Angstrom. The cell is that of an extended XYZ file, or given."""
    import gemmi
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    n = int(lines[0])
    rows = [ln.split()[:4] for ln in lines[2:2 + n]]
    if len(rows) != n or any(len(r) < 4 for r in rows):
        raise ValueError(f"{path}: {n} atoms are promised")
    X = np.array([r[1:] for r in rows], float)
    lattice = re.search(r'Lattice="([^"]*)"', lines[1])
    if cell is None and lattice:
        axes = np.array(lattice[1].split(), float).reshape(3, 3)
        long = np.linalg.norm(axes, axis=1)
        u = axes / long[:, None]
        cell = [*long, *np.degrees(np.arccos([u[1] @ u[2], u[0] @ u[2], u[0] @ u[1]]))]
        cell = [round(float(v), 6) for v in cell]
        x = X @ np.linalg.inv(axes)
    elif cell is None:
        raise ValueError(f"{path}: has no cell; give --cell and --group")
    else:
        x = X @ np.array(gemmi.UnitCell(*cell).frac.mat.tolist()).T
    notes = []
    atoms = _named([(r[0], v, 1.0, 0.01) for r, v in zip(rows, x)])
    return {"title": Path(path).stem, "cell": list(cell),
            "symmetry": _group(group or "P 1", cell, atoms, notes), "atoms": atoms}, notes


def read_rmc(path, whole=False):
    """A box of RMCProfile: all atoms laid into one cell, their mean places and how far they
    spread about them; or the box as it is, without symmetry."""
    import gemmi
    size, cell, rows, on = None, None, [], False
    for ln in Path(path).read_text(encoding="latin-1").splitlines():
        key, _, value = ln.partition(":")
        key, words = key.strip().lower(), ln.split()
        if on and len(words) >= 5:
            rest = [w for w in words[2:] if not w.startswith("[")]
            rows.append((words[1], [float(v) for v in rest[:3]], [int(v) for v in rest[3:7]]))
        elif key.startswith("supercell"):
            size = np.array(value.split()[:3], int)
        elif key.startswith("cell"):
            cell = [float(v) for v in value.split()[:6]]
        on = on or key == "atoms"
    if cell is None or not rows:
        raise ValueError(f"{path}: no cell or no atoms")
    if whole:
        atoms = _named([(e, x, 1.0, 0.005) for e, x, _ in rows])
        return {"title": Path(path).stem, "cell": cell, "symmetry": ["x,y,z"],
                "atoms": atoms}, []
    if size is None or any(len(where) < 4 for *_, where in rows):
        raise ValueError(f"{path}: does not say which atom of which cell each one is; only "
                         "--whole can be used")
    small = [round(float(v), 6) for v in (*np.array(cell[:3]) / size, *cell[3:])]
    box, places = gemmi.UnitCell(*small), {}
    for element, x, (number, *at) in rows:
        places.setdefault((number, element), []).append(np.array(x) * size - at)
    cells, found = int(np.prod(size)), []
    for (number, element), x in sorted(places.items()):
        x = np.array(x)
        x -= np.round((x - x[0]) / size) * size         # over the edge of the box
        mean = x.mean(0)
        d = (x - mean) @ np.array(box.orth.mat.tolist()).T
        found.append((element, mean % 1, len(x) / cells,
                      _to_axes(d.T @ d / len(d), box) if len(x) > 6 else 0.01))
    return {"title": Path(path).stem, "cell": small, "symmetry": ["x,y,z"],
            "atoms": _named(found)}, [
                f"{len(rows)} atoms of {cells} cells laid into one: `aperiodic symmetry` finds the "
                "group of their mean places"]


def _to_axes(U, cell):
    """U, a mean square displacement in A^2 along x, y, z, on the axes of the cell."""
    back = np.array(cell.frac.mat.tolist())
    star = np.linalg.norm(back, axis=1)
    U = back @ U @ back.T / np.outer(star, star)            # 1 / a* for each axis
    at = {"U11": (0, 0), "U22": (1, 1), "U33": (2, 2), "U12": (0, 1), "U13": (0, 2),
          "U23": (1, 2)}
    return [round(float(U[at[n]]), 6) for n in U_NAMES]


def convert(path, cell=None, group=None, radiation="xray", whole=False):
    """A project without data, and notes on what to check."""
    kind = Path(path).suffix.lower()
    text = Path(path).read_text(encoding="latin-1")
    if "CELL PARAMETERS:" in text and "SPACE GROUP:" in text:
        doc, notes = read_dif(path)
    elif kind == ".rmc6f":
        doc, notes = read_rmc(path, whole)
    elif kind in (".pdb", ".ent"):
        doc, notes = read_pdb(path, cell, group)
    elif kind == ".xyz":
        doc, notes = read_xyz(path, cell, group)
    else:
        raise ValueError(f"{path}: a structure is a .pdb, .xyz, .rmc6f or a DIF text of RRUFF; "
                         "for others see import-cif, import-shelx, import-jana and import-gsas")
    return {"title": doc.pop("title"), "radiation": radiation, **doc}, notes
