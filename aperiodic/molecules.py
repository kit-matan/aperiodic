"""Molecules from files, put into a structure as rigid bodies."""
from __future__ import annotations

import copy
from pathlib import Path
import re

import gemmi
import numpy as np

from .model import _anisotropic
from .project import structure_from


def read_molecule(path, hydrogens=False):
    """(elements, Cartesian coordinates) of the atoms in an .xyz, .mol, .sdf or .pdb file."""
    elements, X = _atoms(Path(path))
    keep = [i for i, e in enumerate(elements) if hydrogens or e not in ("H", "D")]
    return [elements[i] for i in keep], X[keep]


def _atoms(path):
    kind = path.suffix.lower()
    if kind == ".pdb":
        entry = gemmi.read_structure(str(path))     # its atoms are gone when this is
        atoms = [cra.atom for cra in entry[0].all()]
        return [a.element.name for a in atoms], np.array([a.pos.tolist() for a in atoms])
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        if kind == ".xyz":
            n = int(lines[0])
            rows = [ln.split()[:4] for ln in lines[2:2 + n]]
        elif kind in (".mol", ".sdf"):
            n = int(lines[3][:3])
            rows = [[ln[31:34].strip(), *(ln[k:k + 10] for k in (0, 10, 20))]
                    for ln in lines[4:4 + n]]
        else:
            raise ValueError(f"{path}: a molecule is an .xyz, .mol, .sdf or .pdb file")
        out = [r[0].capitalize() for r in rows], np.array([r[1:] for r in rows], float)
        if not 0 < len(rows) == n or any(gemmi.Element(e).atomic_number == 0 for e in out[0]):
            raise IndexError
    except (IndexError, ValueError) as e:
        raise ValueError(str(e) if "a molecule is" in str(e) else
                         f"{path}: its atoms cannot be read") from None
    return out


def runs_of(elements, atoms):
    """The labels of consecutive `atoms` with these elements, one list for each molecule."""
    have, out, i = [re.match("[A-Za-z]+", a.element)[0] for a in atoms], [], 0
    while i + len(elements) <= len(have):
        if have[i:i + len(elements)] == list(elements):
            out.append([a.label for a in atoms[i:i + len(elements)]])
            i += len(elements)
        else:
            i += 1
    return out


def _pairs(torsions, names):
    """`all`, or pairs of atoms by their numbers in the file, as the labels `names`."""
    if list(torsions) == ["all"]:
        return "all"
    out = [t.split(",") for t in torsions]
    if any(len(t) != 2 or not all(v.isdigit() and 0 < int(v) <= len(names) for v in t)
           for t in out):
        raise ValueError("torsions: all, or pairs of atoms of the file, counted from 1 without the "
                         "hydrogens left out, such as 5,7")
    return [[names[int(v) - 1] for v in t] for t in out]


def put(doc, structure, molecule, phase=None, atoms=None, torsions=None, U=None,
        anisotropic=False, within=1.5):
    """The project `doc` with the molecule (elements, coordinates) in place of `atoms`, a list of
    labels for each time that it occurs, or wherever the elements follow each other as in the
    file; and lines that tell where it went. `within` is how far the atoms may be from it."""
    elements, X = molecule
    doc = copy.deepcopy(doc)
    block = next(b for b in doc["phases"] if b["name"] == phase) if phase else doc
    groups = atoms or runs_of(elements, structure.atoms)
    if not groups:
        raise ValueError(f"the structure has no atoms {' '.join(elements)}, one after the other; "
                         "name them in the order of the file")
    spec = {"atoms": groups[0], "copies": groups[1:],
            "shape": np.round(X - X.mean(axis=0), 5).tolist(),
            "torsions": _pairs(torsions, groups[0]) if torsions else None, "U": U}
    spec = {k: v for k, v in spec.items() if v}
    named = {n for g in groups for n in g}
    rows = {a["label"]: a for a in block["atoms"]}
    if anisotropic:
        for n in named:
            if np.ndim(rows[n].get("U", .02)) == 0:
                rows[n]["U"] = _anisotropic(structure.cell, rows[n].get("U", .02))
    block["rigid"] = [b for b in block.get("rigid") or []
                      if not named & set(sum(b.get("copies") or [], list(b["atoms"])))] \
        + [{**spec, "within": within}]
    after = structure_from({k: v for k, v in block.items()
                            if k not in ("name", "lebail", "mmax", "satellites", "texture")})
    block["rigid"][-1] = spec
    before, now = ({a.label: a for a in st.atoms} for st in (structure, after))
    told = []
    for g in groups:
        far = [np.linalg.norm((now[n].x - before[n].x) @ structure.cell.direct) for n in g]
        told.append(f"{g[0]}...{g[-1]}: the atoms moved by {np.sqrt(np.mean(np.square(far))):.2f} "
                    f"A (rms), {g[int(np.argmax(far))]} most, by {max(far):.2f} A")
    for n in named:
        rows[n]["x"] = [round(float(v), 6) for v in now[n].x]
        rows[n]["U"] = float(now[n].U[0]) if now[n].isotropic else [float(v) for v in now[n].U]
    return doc, told + [f"  {line}" for line in after.bodies[-1].report()]
