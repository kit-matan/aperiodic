"""aperiodic modes: a distorted structure as symmetry modes of its parent."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np

from .cif import convert
from .distortion import setting
from .likeness import parts, strain, strain_lines
from .modes import Modes
from .project import PowderProject, Project, dump, structure_from, with_paths
from .transform import axes_name, parse_axes


def structure_of(path, name=None):
    """The structure of a CIF, or of a project or one of its phases."""
    if Path(path).suffix.lower() in (".yaml", ".yml"):
        p = Project.load(path)
        if not isinstance(p, PowderProject):
            return p.structure
        return phase_of(p, name).structure
    return structure_from(convert(path)[0])


def phase_of(project, name):
    having = [ph for ph in project.phases if ph.structure.atoms and not ph.stacked]
    if name is None and len(having) == 1:
        return having[0]
    for phase in having:
        if phase.name == name:
            return phase
    raise ValueError("name the phase with --phase: " + ", ".join(ph.name for ph in having))


def _origin(text):
    try:
        out = [float(Fraction(v)) for v in str(text).split(",")]
    except ValueError:
        out = []
    if len(out) != 3:
        raise ValueError(f"--origin '{text}': three numbers such as 0,1/2,0")
    return np.array(out)


def spontaneous(found, parent, child):
    """The lines on the strain that takes the cell of the parent, as large as the child's, to the
    child's, for `aperiodic modes`."""
    e = strain(found.P.T @ parent.cell.direct, child.cell.direct)
    keeps, breaks = parts(e, parent)
    volume = child.cell.volume / parent.cell.volume / abs(np.linalg.det(found.P))
    yield "strain from the parent's cell to the distorted one, in the axes of the parent:"
    yield from strain_lines(e, volume)
    size = [float(np.sqrt((v**2).sum())) for v in (keeps, breaks)]
    yield (f"  of it {size[0]:.5f} keeps the symmetry of the parent and {size[1]:.5f} breaks it "
           "(root of the sum of the squares)")


def modes(args):
    """The amplitudes of the modes, and a project that refines them in place of coordinates."""
    if args.irreps and not args.output:
        raise ValueError("--irreps is for the project that -o writes")
    path, is_project = Path(args.project), \
        Path(args.project).suffix.lower() in (".yaml", ".yml")
    if args.output and not is_project:
        raise ValueError("-o needs a project of the distorted structure, with its data: "
                         "`aperiodic import-cif` makes one")
    child, parent = structure_of(path, args.phase), structure_of(args.parent, args.parent_phase)
    P = args.axes and parse_axes(args.axes)
    origin = args.origin and _origin(args.origin)
    if P is None and origin is None and not is_project:
        P, origin = setting(path) or (None, None)
    found = Modes(parent, child, P, origin)
    many = len(found.list)
    print(f"cell {axes_name(found.P)}, origin "
          + ", ".join(f"{v:.6g}" for v in found.origin) + " of the parent; "
          f"{many} mode{'s' * (many != 1)}, as many as free coordinates")
    wide = max((len(m.name) for m in found.list), default=0)
    print(f"  {'':{wide}s}  {'k':17s}  amplitude (A)")
    for m in found.list:
        k = " ".join(str(Fraction(float(v)).limit_denominator(48)) for v in m.k)
        print(f"  {m.name:{wide}s}  {k:17s}  {m.amplitude:+.4f}")
    totals = {}
    for m in found.list:
        totals[m.irrep] = totals.get(m.irrep, 0) + m.amplitude**2
    print("together: " + ", ".join(f"{n} {v**.5:.4f}" for n, v in totals.items())
          + f"; all {sum(totals.values())**.5:.4f} A")
    if found.unnamed:
        print(f"no names of the representations: {found.unnamed}")
    print("\n".join(spontaneous(found, parent, child)))
    if not args.output:
        return 0
    p = Project.load(path)
    doc = deepcopy(p.doc)
    powder = isinstance(p, PowderProject)
    prefix = f"{phase_of(p, args.phase).name}:" if powder else ""
    unknown = set(args.irreps or ()) - set(totals)
    if unknown:
        raise ValueError(f"--irreps: no mode of {', '.join(sorted(unknown))}; there are "
                         + ", ".join(totals))
    equations, amplitudes = found.equations(prefix, args.irreps)
    refine = doc.setdefault("refine", {})
    refine["equations"] = [*(refine.get("equations") or []), *equations]
    refine["parameters"] = {**(refine.get("parameters") or {}), **amplitudes}
    if powder:
        free = [g for g in refine.get("free") or []]
        names = list(amplitudes)
        refine["free"] = [*free, *([names] if free and isinstance(free[0], list) else names)]
    doc = with_paths(doc, p.folder, Path(args.output).parent)
    dump(doc, args.output)
    Project.load(args.output).refinement()                  # does it hold together?
    print(f"wrote {args.output}: {len(amplitudes)} amplitudes in place of the coordinates")
    return 0


def add(sub):
    c = sub.add_parser("modes", help="the displacements of a distorted structure as symmetry modes "
                       "of its parent, to look at or to refine")
    c.add_argument("project", help="of the distorted structure, or its CIF")
    c.add_argument("parent", help="CIF or project of the undistorted structure")
    c.add_argument("-o", "--output", help="a project whose parameters are the amplitudes of the "
                   "modes; the coordinates follow from them")
    c.add_argument("--irreps", nargs="+", help="with -o: only the modes of these representations; "
                   "the others stay zero")
    c.add_argument("--axes", help="of the distorted cell in those of the parent, such as "
                   "a+c,a-c,2b; without it the cell with the smallest displacements is found")
    c.add_argument("--origin", help="of that cell in the parent, such as 1/2,0,1/2")
    c.add_argument("--phase", help="of the project, if it has several")
    c.add_argument("--parent-phase", help="the same for a project of the parent")
    c.set_defaults(run=modes)
