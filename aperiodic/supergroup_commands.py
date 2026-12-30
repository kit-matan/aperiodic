"""aperiodic symmetry: a higher symmetry that a structure has within a tolerance."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .project import PowderProject, Project, _updated_atoms, dump, subgroup_document, with_paths
from .supergroups import supergroups
from .transform import _symmetry, axes_name, transformed

ATOMS = ("fix", "free", "links", "equations", "bounds")       # settings that name parameters of atoms


def document(doc, before, higher, phase=None):
    """(the project with the structure of higher symmetry, what was left out)."""
    after, notes = higher.structure, []
    same_lattice = abs(higher.cells - 1) < 1e-6
    if phase is None and same_lattice and doc.get("data"):
        # the reflections change their indices with the axes, and then only the atoms are others
        new, _, _, _, notes = transformed(doc, higher.rows.T, higher.origin)
    else:
        new, notes = subgroup_document({**doc, "data": None} if phase is None else doc, before,
                                       after, higher.rows, phase)
        if phase is None and doc.get("data"):
            notes.append("the data: the cell is smaller, and the reflections need other indices")
    block = new if phase is None else next(b for b in new["phases"] if b["name"] == phase)
    block["cell"] = [float(v) for v in after.cell.parameters]
    block["symmetry"] = _symmetry(after.group)
    block["atoms"] = _updated_atoms(
        [{"label": a.label, "element": a.element, "x": None, "U": None, "occ": None,
          **({"part": a.part} if a.part else {}),
          **({"ion": a.ion, "g": a.g} if a.ion else {}),
          **({"dispersion": list(a.dispersion)} if a.dispersion else {})} for a in after.atoms],
        after.atoms)
    block.pop("cell_esd", None)
    for key in ("riding", "restraints", "rigid", "bonds"):
        if block.pop(key, None):
            notes.append(f"'{key}': there are other independent atoms")
    settings = new.get("refine")
    if settings:
        gone = [k for k in ATOMS if settings.get(k)]
        new["refine"] = {k: v for k, v in settings.items() if k not in gone}
        notes += [f"'{k}' of the refinement: look which still hold" for k in gone]
    # `transformed` and `subgroup_document` say of these that there are more atoms; here fewer
    return new, list(dict.fromkeys(n for n in notes if "more independent atoms" not in n))


def symmetry(args):
    p, phase = Project.load(args.project), None
    if isinstance(p, PowderProject):
        from .__main__ import ordinary_phase
        phase = ordinary_phase(p.phases, args.phase, True)
        structure, phase = phase.structure, phase.name
    else:
        structure = p.structure
    if args.shift <= 0 or not 0 < args.cell <= 0.2:
        raise ValueError("--shift is a length above 0 in A, --cell a part of the lengths up to 0.2")
    found = supergroups(structure, args.shift, args.cell, args.occ)
    if args.take is not None and not 0 < args.take <= len(found):
        raise ValueError(f"--take {args.take}: there are {len(found)} structures")
    name = _symmetry(structure.group)
    print(f"{name if isinstance(name, str) else 'the present symmetry'}: "
          f"{len(structure.atoms)} independent atoms; atoms may shift by {args.shift:g} A, "
          f"lengths of the cell by {100 * args.cell:g} %")
    if not found:
        print("no higher symmetry")
        return 0
    print("     space group      atoms   shift, A        cell      volume of the\n"
          "                              largest   rms    changes   primitive cell")
    for k, n in enumerate(found, 1):
        print(f"{k:3d}{'*' if n.highest else ' '} {n.symbol:16s} "
              f"{len(n.structure.atoms):4d}  {n.shift:7.3f} {n.mean:7.3f}  "
              f"{100 * n.strain:6.2f} %   "
              + ("the same" if abs(n.cells - 1) < 1e-6 else f"{n.cells:.4g} of the present"))
    print("* contained in no other of the list")
    shown = found if args.take is None else [found[args.take - 1]]
    if args.take is not None:
        n = shown[0]
        print(f"\n{n.symbol}: axes {axes_name(n.rows.T)}, origin "
              + ", ".join(f"{v:.5g}" for v in np.round(n.origin, 6) + 0.0) + "\ncell "
              + " ".join(f"{v:.5g}" for v in n.structure.cell.parameters))
        for a in n.structure.atoms:
            also = [m for m in n.merged[a.label] if m != a.label]
            print(f"  {a.label:8s} " + " ".join(f"{v:9.5f}" for v in a.x)
                  + (f"   with {', '.join(also)}" if also else ""))
    if args.output:
        folder = Path(args.output)
        paths, used = [], {}
        for n in shown:
            name = f"{Path(args.project).stem}_{_plain_name(n)}"
            used[name] = used.get(name, 0) + 1
            paths.append(folder / (f"{name}_{used[name]}" if used[name] > 1 else name))
        paths = [path.with_name(path.name + ".yaml") for path in paths]
        taken = next((path for path in paths if path.exists()), None)
        if taken:
            raise ValueError(f"{taken} exists; choose another folder")
        folder.mkdir(parents=True, exist_ok=True)
        notes = []
        for n, path in zip(shown, paths):
            doc, left = document(p.doc, structure, n, phase)
            dump(with_paths(doc, p.folder, folder), path)
            notes += left
        print(f"wrote {', '.join(path.name for path in paths)} to {folder}")
        if notes:
            print("left out:\n" + "\n".join(f"  {n}" for n in dict.fromkeys(notes)))
    return 0


def _plain_name(higher):
    return higher.symbol.split(":")[0].replace(" ", "").replace("/", "_")


def add(sub):
    s = sub.add_parser("symmetry", help="a higher symmetry that a structure has within a tolerance")
    s.add_argument("project", help="with the structure, of a crystal or a powder")
    s.add_argument("--shift", type=float, default=0.5,
                   help="an atom may move so far, Angstrom (0.5)")
    s.add_argument("--cell", type=float, default=0.02,
                   help="the axes may differ by this part of their lengths, and the angles "
                        "accordingly (0.02)")
    s.add_argument("--occ", type=float, default=0.1,
                   help="occupancies of equivalent places may differ by this (0.1)")
    s.add_argument("--take", type=int, metavar="N",
                   help="show the atoms of this structure of the list, and write only it")
    s.add_argument("--phase", help="powder: which phase")
    s.add_argument("-o", "--output", help="folder for the projects with the averaged structures")
    s.set_defaults(run=symmetry)
