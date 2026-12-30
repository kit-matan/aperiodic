"""aperiodic spin-models: every magnetic structure that a spin group allows, ready to refine."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np

from .equations import written
from .magnetic_groups import identify
from .project import PowderProject, Project, dump, subgroup_document, with_paths
from .representation import free_moments, off_zero
from .spin_groups import direction
from .spin_models import KINDS, Family, distinct, of_vectors, primitive_cell, sublattices
from .symmetry import Operation
from .transform import symbol

SHOWN = 12                                   # reflections named in one line


def spin_models(args):
    from .__main__ import ordinary_phase, with_one_set
    p = Project.load(args.project)
    powder = isinstance(p, PowderProject)
    with_one_set(p, "`spin-models`")
    phase = ordinary_phase(p.phases, args.phase, True) if powder else None
    st = phase.structure if powder else p.structure
    if st.group.modulated or st.magnetic:
        raise ValueError("spin-models starts from the nuclear structure in an ordinary space "
                         "group; remove the modulation or the moments")
    ions = _ions(st, args.atoms, args.output)
    if not args.moment > 0:
        raise ValueError("--moment is a length in Bohr magnetons")
    seen, absent = _indices(args.seen, "--seen"), _indices(args.absent, "--absent")
    dimensions = [d for d, name in KINDS.items() if name in (args.kinds or KINDS.values())]
    folder = Path(args.output) if args.output else None
    lattices = _lattices(st, args)
    several, number, written_, refused = len(lattices) > 1, 0, [], 0
    for rows in lattices:
        family = Family(st, list(ions), rows)
        found = family.models(dimensions)
        if several and not found:
            continue
        print(f"magnetic cell {_cell(rows, st)}: {family.times} primitive cell"
              f"{'s' * (family.times > 1)}, {len(family.x)} magnetic atoms, "
              f"{len(family.operations) // family.times} rotations keep it")
        for model in found:
            number += 1
            model.name = str(number)
            turned = [(t, t.missing(seen)) for t in model.turned
                      if args.angles or t.published or not t.between]
            between = len(model.turned) - len(turned)
            if all(lost for _, lost in turned):
                refused += 1
                print(f"  {number:3d}  {model.kind}: not possible, nothing at "
                      + _places(min((lost for _, lost in turned), key=len)))
                continue
            print(f"  {number:3d}  {model.kind}, no moment turns in {_kernel(model)}; "
                  + _sizes(model) + ("; a net moment is possible" if model.net else ""))
            for n, (t, lost) in enumerate(turned, 1):
                t.name = f"{number}.{n}"
                print(f"       {t.name:6s} {_group(t, st)}, {_how(t, st.cell)}"
                      + (f"; the magnetic group of {t.like.name} again" if t.like and t.like.name
                         else "")
                      + (f"; not possible, nothing at {_places(lost)}" if lost else "")
                      + _absences(absent, t.missing(absent)))
                if folder and not lost:
                    written_.append((t, *t.structure(args.moment, ions)))
            if between:
                print(f"       and {between} between these, with a free angle: --angles")
    if not number:
        raise ValueError("no spin group has all atoms of a site with moments of one size in this "
                         "cell: name another -k or --times, or fewer --atoms"
                         + (", or more --kinds" if args.kinds else ""))
    if refused == number:
        print("none of these gives all reflections of --seen: try another -k or --times")
        return 1
    if folder:
        _write(args, p, st, phase, folder, written_)
    return 0


def _write(args, p, st, phase, folder, found):
    folder.mkdir(parents=True, exist_ok=True)
    where = [folder / f"spin_{t.name}.yaml" for t, _, _ in found]
    taken = [n for n in where if n.exists()]
    if taken:
        raise ValueError(f"{taken[0]} exists; choose another folder")
    prefix, notes, tied = f"{phase.name}:" if phase else "", [], 0
    for (turned, structure, atoms), name in zip(found, where):
        equations, parameters = ([], {}) if args.relaxed else \
            relations(turned, structure, atoms, args.moment, prefix)
        if args.relaxed:
            off_zero(structure, args.moment / 50)
        doc, notes = subgroup_document(p.doc, st, structure, turned.supercell,
                                       phase.name if phase else None, _vectors(turned))
        if equations:
            tied += 1
            refine = doc["refine"] = dict(doc.get("refine") or {})
            refine["equations"] = [*(refine.get("equations") or []), *equations]
            refine["parameters"] = {**(refine.get("parameters") or {}), **parameters}
            if phase:
                free, names = list(refine.get("free") or []), list(parameters)
                refine["free"] = [*free, *([names] if free and isinstance(free[0], list)
                                           else names)]
        dump(with_paths(doc, p.folder, folder), name)
    print(f"wrote {len(found)} project{'s' * (len(found) != 1)} spin_*.yaml to {folder}, with "
          f"moments of {args.moment:g} muB")
    if tied:
        print(f"in {tied} of them equations keep the relations of the spin group, where the "
              "magnetic group has fewer; --relaxed leaves these out")
    if notes:
        print("not carried over:\n" + "\n".join(f"  {n}" for n in notes))


def relations(turned, structure, atoms, moment, prefix=""):
    """(equations, {parameter: value}) that keep the pattern of a spin group: the moments as sums
    of a few sizes, turned as a whole by an angle if one is free. Nothing if the magnetic group
    alone leaves no more."""
    model = turned.model
    left = sum(int(abs(free_moments(structure, i)[1]).any(axis=0).sum()) for i, *_ in atoms)
    if left == len(model.basis) + (turned.free == 1):
        return [], {}
    names, count = [], {}
    for s in model.sites:
        count[s] = count.get(s, 0) + 1
        names.append(f"M{count[s] if model.sites.count(s) > 1 else ''}_"
                     + model.family.labels[s])
    angle = written(prefix + "turn")
    out = []
    for i, along, after, axial in atoms:
        for n, axis in enumerate("xyz"):
            parts = [(along[:, n], "")] if turned.free != 1 else [
                (axial[:, n], ""), ((along - axial)[:, n], f"*cos({angle})"),
                ((after - axial)[:, n], f"*sin({angle})")]
            terms = " ".join(f"{'-' if c < 0 else '+'} {abs(c):.8f}*{written(prefix + name)}{how}"
                             for part, how in parts for c, name in zip(part, names)
                             if abs(c) > 5e-9)
            if terms:
                target = written(f"{prefix}{structure.atoms[i].label}.m{axis}")
                out.append(f"{target} = " + (terms[2:] if terms[0] == "+" else "0 " + terms))
    parameters = {prefix + n: round(float(v), 6) for n, v in zip(names, model.sizes(moment))}
    return out, {**parameters, **({prefix + "turn": 0.0} if turned.free == 1 else {})}


# Input ------------------------------------------------------------------------------------------
def _ions(st, entries, needed):
    known = {a.label: a.ion for a in st.atoms}
    out = {}
    for entry in entries:
        label, _, ion = entry.partition("=")
        if label not in known:
            raise ValueError(f"--atoms: no atom {label}; there are {', '.join(known)}")
        out[label] = ion or known[label]
        if needed and not out[label]:
            raise ValueError(f"name the ion for the form factor: --atoms {label}=Fe3+")
    return out


def _indices(entries, option):
    from .__main__ import _indices as read
    return read(entries, option)


def _lattices(st, args):
    primitive = primitive_cell(st)
    if args.k and args.times:
        raise ValueError("-k or --times, not both: -k fixes the magnetic cell")
    if args.times is None:
        from .__main__ import _vectors as read
        return [of_vectors(primitive, read(args.k or [["0", "0", "0"]]))]
    if not 1 <= args.times <= 12:
        raise ValueError("--times: the number of primitive cells in the magnetic one, up to 12")
    return distinct(sublattices(primitive, args.times), st)


def _vectors(turned):
    """Propagation vectors for the indices of data: those of the magnetic cell."""
    rows = turned.model.family.rows
    primitive = primitive_cell(turned.model.family.structure)
    dual = np.linalg.inv(rows).T
    out = [dual[i] for i in range(3)
           if abs(primitive @ dual[i] - np.round(primitive @ dual[i])).max() > 1e-6]
    return out or [np.zeros(3)]


# Text -------------------------------------------------------------------------------------------
def _cell(rows, st):
    if np.allclose(rows, primitive_cell(st)):
        return "that of the crystal"
    terms = []
    for row in rows:
        text = ""
        for v, name in zip(row, "abc"):
            v = Fraction(float(v)).limit_denominator(48)
            if v:
                size = "" if abs(v) == 1 else str(abs(v)) if v.denominator == 1 else f"{abs(v)} "
                text += ("-" if v < 0 else "+" if text else "") + size + name
        terms.append(text)
    return ", ".join(terms)


def _kernel(model):
    f = model.family
    M, inverse = f.rows, np.linalg.inv(f.rows)
    out = []
    for g in model.kernel:
        W, v = f.operations[g]
        R = np.eye(4, dtype=int)
        R[:3, :3] = np.round(inverse.T @ W @ M.T).astype(int)
        out.append(Operation(R, np.append(inverse.T @ v, 0)))
    return symbol(out)[0]


def _sizes(model):
    f = model.family
    count = {f.labels[s]: model.sites.count(s) for s in dict.fromkeys(model.sites)}
    missing = [n for n in f.labels if n not in count]
    text = "free: " + ", ".join(f"{n} {name}" for name, n in count.items())
    return text + (f"; {', '.join(missing)} without moment" if missing else "")


def _group(turned, st):
    known = identify(turned.group.operations, turned.supercell @ st.cell.direct)
    return f"BNS {known.number} {known.symbol}" if known else "magnetic group without a name"


def _how(turned, cell):
    n = turned.direction
    text = "" if n is None else ("along " if turned.model.dimension == 1 else "across ") \
        + direction(n, cell)
    if turned.free:
        free = "any direction" if turned.free > 1 else "one angle is free, this one is an example"
        return f"{text}; {free}" if text else free
    return text or "directions fixed"


def _places(places):
    text = "; ".join(" ".join(f"{v:g}" for v in q) for q in places[:SHOWN])
    return text + f"; and {len(places) - SHOWN} more" * (len(places) > SHOWN)


def _absences(absent, there):
    if not absent:
        return ""
    rest = [q for q in absent if q not in there]
    if not rest:
        return "; explains " + ("all absences" if len(absent) > 1 else "the absence")
    return "; does not explain the absence of " + _places(rest)


def add(sub):
    c = sub.add_parser("spin-models", help="all magnetic structures that a spin group allows, with "
                       "equal moments on the atoms of a site, and a project to start from for each")
    c.add_argument("project", help="with the nuclear structure in an ordinary space group")
    c.add_argument("--atoms", nargs="+", required=True, metavar="ATOM",
                   help="the magnetic atoms, with their ions if the project has none: Mn1=Mn2+")
    c.add_argument("-k", nargs=3, action="append", metavar=("KX", "KY", "KZ"),
                   help="propagation vectors that are seen, such as 1/2 0 0, again for each "
                   "further one; without -k and --times the magnetic cell is that of the crystal")
    c.add_argument("--times", type=int, metavar="N", help="instead of -k: every magnetic cell of N "
                   "primitive cells of the crystal")
    c.add_argument("--kinds", nargs="+", choices=list(KINDS.values()),
                   help="only these (all three)")
    c.add_argument("--angles", action="store_true", help="also the lower magnetic groups that "
                   "leave one angle of the moments free")
    c.add_argument("--seen", nargs="+", metavar="H,K,L", help="magnetic reflections that were "
                   "seen, in the indices of the nuclear cell: 1/2,0,1. Spin groups that cannot "
                   "have one of them are left out")
    c.add_argument("--absent", nargs="+", metavar="H,K,L", help="magnetic reflections that are "
                   "missing: does the spin group explain it?")
    c.add_argument("--moment", type=float, default=1.0, help="starting moments, muB (1)")
    c.add_argument("--relaxed", action="store_true", help="with -o: only the magnetic group, "
                   "without the relations that the spin group adds")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("-o", "--output", help="folder for the projects")
    c.set_defaults(run=spin_models)
