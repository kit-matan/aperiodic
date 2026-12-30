"""aperiodic section: the layer groups of planes and the rod groups of lines through a crystal, and
the layer group of a slab."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np

from .group_commands import looked_up
from .lookup import expression, fraction
from .rmc import cell_atoms
from .subperiodic import CLOSE, Lines, Planes, of_slab
from .supergroups import supergroups
from .symmetry import Operation

ON = 0.05                                # Angstrom from a plane or a line that count as on it


def _numbers(text, option, count=3):
    try:
        x = [float(Fraction(v)) for v in str(text).split(",")]
    except (ValueError, ZeroDivisionError):
        x = []
    if len(x) != count:
        raise ValueError(f"{option} {text}: " + ("three numbers such as 0,1/4,0.13" if count == 3
                                                 else "a number such as 0.13 or 1/4"))
    return np.array(x)


def _indices(h):
    return " ".join(str(int(v)) for v in h)


def _whole(v):
    v = np.round(12 * np.asarray(v)).astype(int)
    return v // np.gcd.reduce(v)


def _sum(row, names="abc"):
    """a-b for (1, -1, 0)."""
    return expression(np.array(row, float)[:, None], [0.0], list(names))


def _in_plane(part):
    """The standard axes in words; the one across the plane or the line only in its sense."""
    k = [0, 1] if part.kind == "layer" else [2]
    return ", ".join(_sum(part.rows[n]) for n in k)


def _origin(part):
    return expression([], part.origin, [])


def _words(numbers):
    return ", ".join(fraction(v) for v in numbers)


def _atoms(structure):
    if structure is None:
        return [], np.zeros((0, 3))
    found = [(structure.atoms[i].label, x) for i, _, x in cell_atoms(structure)]
    return [label for label, _ in found], np.array([x for _, x in found])


def _listed(labels):
    return " ".join(dict.fromkeys(labels)) or "-"


def _in(planes, labels, places, heights):
    """The labels of the atoms in a plane at one of the heights."""
    s = places @ planes.h
    scale = planes.spacing / planes.step
    out = []
    for label, v in zip(labels, s):
        d = np.array(heights) - v
        if (abs(d - planes.step * np.round(d / planes.step)) * scale < ON).any():
            out.append(label)
    return _listed(out)


def _planes(args, ops, direct, labels, places):
    planes = Planes(ops, direct, _numbers(args.plane, "--plane"))
    print(f"planes ({_indices(planes.h)}): {_sum(planes.h, 'xyz')} = s; after {fraction(planes.step)} in s, "
          f"{planes.spacing:.4f} A, the same comes again")
    if args.at is None:
        rows = planes.sections
    else:
        s = float(_numbers(args.at, "--at", 1)[0])
        rows = [(s, planes.group(s))]
    axes = [_in_plane(p) + ("" if s is None else "; " + _origin(p)) for s, p in rows]
    width = max(len("axes; origin"), *map(len, axes))
    print(f"  {'s':10s} {'layer group':18s} {'faces':10s} {'axes; origin':{width}s}  equivalent "
          "planes" + ("; atoms in them" if labels else ""))
    for (s, part), text in zip(rows, axes):
        others = [t for t in part.others if s is None or abs(t - s % planes.step) > CLOSE]
        same = str(len(others) - 1 or "-") if s is None else _words(others) or "-"
        print(f"  {'any other' if s is None else fraction(s):10s} {str(part):18s} "
              f"{'alike' if part.turned_over else 'different':10s} "
              f"{text:{width}s}  {same}"
              + (f"; {_in(planes, labels, places, part.others)}" if labels and s is not None
                 else ""))
    if args.operations and args.at is not None:
        _operations(rows[0][1])


def _lines(args, ops, direct, labels, places):
    lines = Lines(ops, direct, _numbers(args.line, "--line"))
    print(f"lines along [{_indices(_whole(lines.u))}]: after {lines.period:.4f} A the same comes "
          "again")
    if args.at is None:
        rows = lines.sections
    else:
        rows = [(args.at, lines.group(_numbers(args.at, "--at")))]
    width = max(len("through"), *(len(w) for w, _ in rows))
    print(f"  {'through':{width}s} {'rod group':18s} {'ends':10s} equivalent lines in all"
          + ("; atoms on them" if labels else ""))
    for where, part in rows:
        on = _on(lines, labels, places, part.others)
        print(f"  {where:{width}s} {str(part):18s} "
              f"{'alike' if part.turned_over else 'different':10s} {len(part.others)}"
              + (f"; {on}" if labels and not set(where) & set("xyz") or args.at and labels else ""))
    if args.operations and args.at is not None:
        _operations(rows[0][1])


def _on(lines, labels, places, points):
    back, out = np.linalg.inv(lines.axes), []
    for label, x in zip(labels, places):
        for p in points:
            d = ((x - p) @ back)[:2]
            if np.linalg.norm((d - np.round(d)) @ lines.seen) < ON:
                out.append(label)
                break
    return _listed(out)


def _operations(part):
    print("operations, in the axes of the crystal")
    for W, w, e in part.operations:
        text = expression(np.round(12 * W).T / 12, np.round(w, 9), list("xyz"))
        turned = "over" if part.kind == "layer" else "round"
        print(f"  {text}" + ("" if e > 0 else f"   turned {turned}"))


def _back(part, rows, origin):
    """A `Part` in the axes `rows` from `origin`, in those that these are given in."""
    P, ops, axes = rows.T, [], part.rows @ rows

    def plain(x):
        """Without translations of the layer, and to four figures: a search has its tolerance."""
        k = np.floor(np.linalg.solve(axes.T, x) + 1e-3)
        x = x - k[:2] @ axes[:2]
        near = np.round(24 * x) / 24
        return np.where(abs(x - near) < 1e-4, near, x.round(4))

    for W, w, e in part.operations:
        R = P @ W @ np.linalg.inv(P)
        ops.append((R, plain(P @ w + origin - R @ origin), e))
    return replace(part, rows=axes, origin=plain(P @ part.origin + origin), operations=ops)


def _slab(args, st):
    if st is None:
        raise ValueError("--slab is for a structure, a CIF or a project with atoms")
    h = across = _whole(_numbers(args.plane or "0,0,1", "--plane"))
    rows, origin = np.eye(3), np.zeros(3)
    if args.shift and h.any():
        found = supergroups(st, args.shift)
        if found:
            best = found[0]
            print(f"with shifts of the atoms up to {args.shift:g} A, its cell with the empty space "
                  f"has {best.symbol} instead of the group given")
            st, rows, origin = best.structure, best.rows, best.origin
            h = _whole(rows @ h)
    labels, places = _atoms(st)
    slab = of_slab(_space(st.group.operations), st.cell.direct, places, h)
    planes, part = slab.planes, _back(slab.part, rows, origin)
    print(f"slab between planes ({_indices(across)}), {planes.spacing - slab.empty:.3f} A thick, "
          f"and {slab.empty:.3f} A without an atom")
    if slab.empty < args.empty:
        print(f"  ! this is less than {args.empty:g} A: the slabs may touch, and then the space "
              "group counts")
    print(f"layer group {part}: axes {_in_plane(part)}; origin {_origin(part)}")
    print("  its two faces are " + ("alike" if part.turned_over else "different"))
    a, b = slab.part.rows[:2] @ st.cell.direct
    angle = np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    print(f"  a = {np.linalg.norm(a):.4f}, b = {np.linalg.norm(b):.4f} A, gamma = {angle:.3f}")
    print(f"  for its positions and properties: aperiodic group \"layer {part.number}\", "
          f"aperiodic tensor \"layer {part.number}\"")
    if args.operations:
        _operations(part)


def _space(ops):
    """The operations without time, each once."""
    seen = {}
    for op in ops:
        op = Operation(op.R, op.v)
        seen.setdefault(op.key(), op)
    return list(seen.values())


def run(args):
    look, name, st = looked_up(args.group, args.phase)
    print(name)
    if look.magnetic:
        print("  here without time reversal and moments")
    if args.slab:
        if args.line or args.at:
            raise ValueError("--slab goes with --plane only")
        _slab(args, st)
        return 0
    if bool(args.plane) == bool(args.line):
        raise ValueError("give --plane h,k,l or --line u,v,w, or --slab for a slab")
    ops, direct = _space(look.ops), look.cell.direct
    (_planes if args.plane else _lines)(args, ops, direct, *_atoms(st))
    return 0


def add(sub):
    c = sub.add_parser("section", help="the symmetry of planes and lines through a crystal: layer "
                       "groups and rod groups, and the layer group of a slab")
    c.add_argument("group", help="a symbol or number of a space group, or a CIF or project")
    c.add_argument("--plane", metavar="H,K,L", help="the layer groups of the planes with these "
                   "indices, for each height")
    c.add_argument("--line", metavar="U,V,W", help="the rod groups of the lines along this "
                   "direction, for each place")
    c.add_argument("--at", metavar="PLACE", help="only the plane at this height s = h x + k y + "
                   "l z, or the line through this point x,y,z")
    c.add_argument("--slab", action="store_true", help="the structure is a slab or a "
                   "two-dimensional crystal with empty space above it: its own layer group. --plane "
                   "says across what, without it across c")
    c.add_argument("--shift", type=float, default=0.05, metavar="A", help="with --slab: look for "
                   "the symmetry that the atoms have to this distance in Angstrom (0.05); 0 takes "
                   "the group that is given")
    c.add_argument("--empty", type=float, default=4.0, metavar="A", help="with --slab: warn if the "
                   "empty space is thinner (4 A)")
    c.add_argument("--operations", action="store_true", help="with --at or --slab: every operation")
    c.add_argument("--phase", help="of a project with several")
    c.set_defaults(run=run)
