"""A distorted or magnetic structure from a CIF, such as ISODISTORT writes, in a project of its
parent: the data, the U and the settings stay, the symmetry, moments and displacements are the CIF's."""
from __future__ import annotations

from fractions import Fraction
import re

import numpy as np

from .cif import convert
from .project import structure_from
from .symmetry import Operation
from .transform import axes_name, parse_axes, plain, transformed

MOVED = 0.002                          # Angstrom: less is the rounding of the file
FAR = 0.8                              # and more is another atom


def setting(path):
    """(P with the new axes in its columns, origin) from the comments of ISODISTORT, or None."""
    number = r"-?\d+(?:/\d+|\.\d*)?"
    row = rf"\(({number}),({number}),({number})\)"
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("#"):
                continue
            m = re.search(rf"basis=\{{{row},{row},{row}\}},\s*origin={row}", line.replace(", ", ","))
            if m:
                v = [float(Fraction(t)) for t in m.groups()]
                return np.reshape(v[:9], (3, 3)).T, np.array(v[9:])
    return None


def adopt(doc, path, phase=None, axes=None, origin=None, ions=None):
    """(the project, lines that tell what happened, notes)."""
    child, notes = convert(path)
    notes = [n for n in notes if not re.search("displacement parameters|no charge", n)]
    if child.get("q"):
        raise ValueError(f"{path}: only structures without modulation can be adopted")
    found = setting(path)
    P, shift = found or (np.eye(3), np.zeros(3))
    P = P if axes is None else parse_axes(axes)
    shift = shift if origin is None else np.asarray(origin, float)
    if not found and axes is None:
        notes.append("the file does not say how its cell lies in the parent's: taken as the same "
                     "(--axes, --origin)")
    new = structure_from(child)
    kept = list({Operation(op.R3, op.v[:3]).key(): plain(op) for op in new.group.operations}.values())
    try:
        out, before, after, change, more = transformed(doc, P, shift, None, kept, phase=phase)
    except ValueError as e:
        raise ValueError(f"{path} does not fit the project, in the cell {axes_name(P)} from "
                         f"{shift.tolist()}: {e}") from None
    if after.group.modulated:
        raise ValueError("a modulated parent cannot take another structure")
    away = np.array(after.cell.parameters) - new.cell.parameters
    if abs(away[:3]).max() > .02 * after.cell.lengths.max() or abs(away[3:]).max() > 2:
        raise ValueError(f"{path}: its cell {np.round(new.cell.parameters, 4).tolist()} is not that "
                         f"of the project, {np.round(after.cell.parameters, 4).tolist()}, in the "
                         f"axes {axes_name(P)}")
    block = out if phase is None else next(b for b in out["phases"] if b["name"] == phase)
    direct, taken, most, magnetic = after.cell.direct, {}, 0.0, []
    for a, row in zip(after.atoms, block["atoms"]):
        best = (FAR, None)
        for i, c in enumerate(new.atoms):
            if c.element.rstrip("+-0123456789") != a.element.rstrip("+-0123456789"):
                continue
            for op in new.group.operations:
                x = op.R3 @ c.x + op.v[:3]
                n = np.round(x - a.x)
                d = np.linalg.norm((x - a.x - n) @ direct)
                if d < best[0] - 1e-6:
                    best = d, (i, op, n)
        if best[1] is None or best[1][0] in taken:
            raise ValueError(f"{path}: nothing in it corresponds to {a.label}"
                             + ("" if best[1] is None else f" ({new.atoms[best[1][0]].label} is "
                                f"already {taken[best[1][0]]})")
                             + "; is its cell set as in the project?")
        i, op, n = best[1]
        c = new.atoms[i]
        taken[i] = a.label
        p = new.transform(c, c.get(), op)
        most = max(most, best[0])
        if best[0] > MOVED:
            row["x"] = [round(float(v), 6) for v in p[1:4] - n]
        if c.magnetic and np.any(c.moment):
            at = c.names.index("mx")
            row["moment"] = [round(float(v), 5) for v in p[at:at + 3]]
            ion = (ions or {}).get(a.label) or row.get("ion") or \
                (a.element if re.search(r"\d", a.element) else c.ion)
            row["ion"] = ion
            magnetic.append(a.label)
            if not re.search(r"\d", str(ion)):
                notes.append(f"{a.label}: the form factor is that of the neutral atom {ion}; name the "
                             f"ion with --ions {a.label}=...")
    left = [c.label for i, c in enumerate(new.atoms) if i not in taken]
    if left:
        raise ValueError(f"{path}: {', '.join(left)} correspond to nothing in the project")
    told = [f"cell {axes_name(P)}, origin {', '.join(f'{v:g}' for v in shift)}: "
            f"{len(new.group)} operations, {len(after.atoms)} independent atoms, of "
            f"{len(before.atoms)} in the parent",
            f"largest displacement {most:.3f} A" if most > MOVED else "no displacements"]
    if magnetic:
        block["symmetry"] = [f"{plain(op)},{op.time:+d}" for op in new.group.operations]
        told.append("moments on " + ", ".join(magnetic))
        beams = {b.get("radiation", "xray") for b in
                 (doc["patterns"] if phase else [doc] if not isinstance(doc.get("data"), list)
                  else doc["data"])}
        if "neutron" not in beams:
            notes.append("the data are not of neutrons, which alone see the moments")
        free = (out.get("refine") or {}).get("free")
        if phase and free:
            groups = [[g] if isinstance(g, str) else list(g) for g in free]
            out["refine"] = {**out["refine"], "free": [*groups, [f"{phase}:*.m[xyz]"]]}
    structure_from({**{k: block[k] for k in ("cell", "symmetry", "atoms")},
                    "radiation": "neutron" if magnetic else "xray"})          # does it hold together?
    return out, told, [*more, *notes]
