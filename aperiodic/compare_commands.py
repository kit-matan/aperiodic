"""aperiodic compare: is it the same structure? And the standard and the equivalent descriptions of
one, for `aperiodic transform`."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .cif import convert
from .likeness import STRETCH, compare, distortion, strain_lines
from .modes_commands import phase_of, structure_of
from .normalizer import Normalizer
from .project import PowderProject, Project, dump, with_paths
from .transform import Setting, axes_name, transformed
from .wyckoff import wyckoff_letters


def place(p):
    """1/4,0,0.1234"""
    out = []
    for v in np.asarray(p, float) + 0.0:
        f = Fraction(v).limit_denominator(48)
        out.append(str(f) if abs(f - v) < 1e-6 else f"{v:.5f}")
    return ",".join(out)


# A structure described anew ------------------------------------------------------------------
def described_anew(args, doc, structure, change, phase):
    """--standard and --equivalent of `transform`: (project, structure, the whole change, this
    change, notes), or None if the descriptions were only listed."""
    group = structure.group
    if group.modulated:
        raise ValueError("--standard and --equivalent: only of an ordinary structure")
    P, origin, notes = np.eye(3), np.zeros(3), []
    if args.standard:
        P, origin = standard_setting(structure)
        if not (np.allclose(P, np.eye(3)) and np.allclose(origin, 0)):
            doc, _, structure, _, notes = transformed(doc, P, origin, phase=phase)
    if args.equivalent is not None:
        found = Normalizer(structure.group, structure.cell)
        ours = [d for d in found.descriptions if not d.mirrored]
        if not args.equivalent:
            _listed(structure, found, ours)
            return None
        if not 0 < args.equivalent <= len(ours):
            raise ValueError(f"--equivalent: there are {len(ours)}")
        Q, p = ours[args.equivalent - 1].setting
        doc, _, structure, _, more = transformed(doc, Q, p, phase=phase)
        P, origin, notes = P @ Q, origin + P @ p, notes + more
    second = Setting(group, P, origin)
    whole = Setting(change.group, change.P @ P, change.origin[:3] + change.P @ origin)
    return doc, structure, whole, second, notes


def standard_setting(structure):
    """(P, p) of the International Tables, or of the BNS tables for a magnetic group."""
    ops = structure.group.operations
    if structure.magnetic or any(op.time < 0 for op in ops):
        from .magnetic_groups import standard
        return standard(ops, structure.cell.direct)[1:]
    from .supergroups import standard
    _, _, rows, origin = standard(structure.cell.direct, [(op.R3, op.v[:3]) for op in ops])
    near = np.round(origin * 48) / 48
    return rows.T, np.where(abs(origin - near) < 1e-4, near, origin)


def _listed(structure, found, ours):
    print(f"{len(ours)} equivalent description{'s' * (len(ours) != 1)}: the operations are the "
          "same in each, and the coordinates differ")
    if found.free.size:
        axes = ["(" + " ".join(f"{v:g}" for v in col) + ")" for col in found.free.T]
        print("the origin is free along " + " and ".join(axes))
    away = len(found.descriptions) - len(ours)
    if away:
        print(f"{away} more would show the mirror image, which is another crystal")
    names = [a.label for a in structure.atoms[:4]]
    print("axes and origin, then " + ", ".join(names)
          + ("..." if len(structure.atoms) > 4 else ""))
    for n, d in enumerate(ours, 1):
        P, p = d.setting
        rows = []
        for a, letter in zip(structure.atoms, _letters(structure, d)):
            x = (d.R @ a.x + d.t) % 1.0
            x = np.where(x > 1 - 1e-6, 0, x)
            rows.append((letter or "") + "(" + " ".join(f"{v:.4g}" for v in x) + ")")
        print(f"{n:4d}  {axes_name(P)}; {place(p % 1.0)}   " + "  ".join(rows))
    print("take one with --equivalent N")


def _letters(structure, description):
    atoms = [SimpleNamespace(x=(description.R @ a.x + description.t) % 1.0)
             for a in structure.atoms[:4]]
    return wyckoff_letters(SimpleNamespace(atoms=atoms, frame=lambda a: structure))


# compare -------------------------------------------------------------------------------------
def _pairs(entries):
    out = {}
    for entry in entries or ():
        second, sign, first = entry.partition("=")
        if not sign or not first or not second:
            raise ValueError(f"--replace {entry}: the element of the second structure and the one "
                             "of the first whose place it has, such as Ba=Sr")
        out[second.capitalize()] = first.capitalize()
    return out or None


def _document(path):
    """(project document, its folder) of a project or a CIF."""
    if Path(path).suffix.lower() in (".yaml", ".yml"):
        p = Project.load(path)
        return p, deepcopy(p.doc)
    return None, convert(path)[0]


def run(args):
    first = structure_of(args.first, args.phase)
    second = structure_of(args.second, args.second_phase)
    m = compare(first, second, args.lattice, _pairs(args.replace), not args.nuclear)
    print(f"the second structure in the axes {axes_name(m.P)}, with the origin at "
          f"{place(m.origin)}" + (", as its mirror image" if m.mirrored else ""))
    if m.taken:
        print("taking " + ", ".join(f"{k} for {v}" for k, v in m.taken.items()))
    print(m.symmetry)
    alike = m.largest < 1e-3 and distortion(m.strain) < 1e-5
    print("strain of the second against the first:" if not alike else "the cells are the same")
    if not alike:
        print("\n".join(strain_lines(m.strain, m.volume)))
    print(f"distances between the atoms, laid in the cell of the first: {m.mean:.4f} A on average, "
          f"{m.largest:.4f} A at most")
    print("  atom           x        y        z    x' - x   y' - y   z' - z  distance/A")
    for p in m.pairs:
        name = p.first + ("" if p.first == p.second else f" {p.second}")
        print(f"  {name:10s} " + " ".join(f"{v:8.5f}" for v in p.x) + "  "
              + " ".join(f"{v:+8.5f}" for v in p.y - p.x) + f"  {p.away:.4f}"
              + (f"  occupancy {p.occ:+.3f}" if abs(p.occ) > 5e-4 else ""))
    if m.moments is not None:
        print("moments" + (", all turned round (the same but for time reversal)"
                           if m.reversed_ else "") + f": they differ by {m.moments:.3f} muB")
        for p in m.pairs:
            if p.moment is not None:
                own = next(a for a in first.atoms if a.label == p.first).moment
                print(f"  {p.first:10s} ({' '.join(f'{v:.3f}' for v in own + 0.0)})  second "
                      f"({' '.join(f'{v:.3f}' for v in p.moment.round(4) + 0.0)})  apart "
                      f"{p.turned:.3f} muB")
    if alike and not m.moments:
        print("the same structure" + (", but of the other hand" if m.mirrored else ""))
    if args.output:
        if m.mirrored:
            raise ValueError("-o: the second would have to be mirrored, which is another crystal")
        p, doc = _document(args.second)
        phase = None
        if isinstance(p, PowderProject):
            phase = phase_of(p, args.second_phase).name
        new, _, _, _, notes = transformed(doc, m.P, m.origin, phase=phase)
        if p is not None:
            new = with_paths(new, p.folder, Path(args.output).parent)
        dump(new, args.output)
        print(f"wrote {args.output}: the second structure in the axes of the first")
        for note in notes:
            print(f"  {note}")
    return 0


def add(sub):
    c = sub.add_parser("compare", help="are two structures the same, whatever cells and origins "
                       "describe them, and how far do they differ")
    c.add_argument("first", help="CIF or project")
    c.add_argument("second", help="CIF or project")
    c.add_argument("--lattice", type=float, default=STRETCH, metavar="PART",
                   help="how much a length of the primitive cell may differ, after both are made "
                   "of equal volume (0.1)")
    c.add_argument("--replace", nargs="+", metavar="ELEMENT=ELEMENT", help="which element of the "
                   "second stands for which of the first: Ba=Sr; without it, by their numbers")
    c.add_argument("--nuclear", action="store_true", help="without the moments")
    c.add_argument("--phase", help="of the first project, if it has several")
    c.add_argument("--second-phase", help="of the second one")
    c.add_argument("-o", "--output", help="a project of the second structure in the axes and with "
                   "the origin of the first")
    c.set_defaults(run=run)
