"""aperiodic group: a space group or a magnetic group, as the tables describe it; and aperiodic
tensor: the physical properties that it allows."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import re

import numpy as np

from .lookup import TIME, Lookup, element, expression, find, listed, suited
from .modes_commands import structure_of
from .subperiodic import PartLookup
from .symmetry import Operation
from .tensors import PROPERTIES, allowed, together
from .wyckoff import _linear, setting


GROUP = ("a symbol or number, such as Pnma, 62 or \"P 1 21/n 1\"; of a magnetic group the BNS or "
         "OG number or symbol, such as 62.448 or \"Pn'ma'\"; \"layer 64\" or \"rod 75\"; or a CIF or "
         "project, for its own group")


SOURCES = (".yaml", ".yml", ".cif", ".mcif")


def looked_up(text, phase=None):
    """(`Lookup`, title, structure or None) of a symbol, a number, a CIF or a project."""
    if Path(text).suffix.lower() in SOURCES:
        st = structure_of(text, phase)
        if st.group.modulated:
            raise ValueError("the group is one of superspace, which this command does not describe")
        look = Lookup(st.group, st.cell, st.magnetic or None)
        return look, title(look), st
    look, known = find(text)
    return look, title(look, known), None


def title(look, known=None):
    if isinstance(look, PartLookup):
        return f"{look.kind} group {look.number}, {look.symbol}"
    if look.magnetic:
        from .magnetic_groups import identify
        known = known or identify(look.ops, look.cell.direct)
        kind = ["", "no primes", "grey: every operation with and without time reversal",
                "primed rotations, no primed translation", "primed translations"][known.kind]
        return f"magnetic group {known}, type {'I II III IV'.split()[known.kind - 1]} ({kind})"
    known = setting(look.ops)
    if known:
        return f"space group {known.number}, {known.xhm()}"
    from .supergroups import standard
    number, name = standard(look.cell.direct, [(op.R3, op.v[:3]) for op in look.ops])[:2]
    return f"space group {number}, {name}, in other axes"


def _place(text):
    try:
        x = [float(Fraction(v)) for v in text.split(",")]
        if len(x) != 3:
            raise ValueError
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"--at {text}: three numbers such as 0,1/4,0.13") from None
    return x


def run(args):
    look, name, st = looked_up(args.group, args.phase)
    print(name)
    if args.at:
        for text in args.at:
            _one(look, _place(text), text)
        return 0
    _operations(look)
    _positions(look, args.points)
    _conditions(look)
    if st is not None:
        print("atoms")
        for a in st.atoms:
            p = look.at(a.x)
            print(f"  {a.label:6s} {p.multiplicity:3d} {p.letter}  " + (
                f"{p.site:9s} moment {p.moment_text}" if look.magnetic else p.site))
    return 0


def _operations(look):
    print(f"{len(look.ops)} operations in the cell"
          + (f", with {len(look.translations)} translations" if len(look.translations) > 1 else ""))
    for v, time in look.translations[1:]:
        print("  t " + expression([], v, []) + "'" * (time < 0))
    rows = [(listed(op), str(element(op))) for op in look.representatives]
    width = max(len(a) for a, _ in rows)
    for n, (a, b) in enumerate(rows, 1):
        print(f"  {n:3d}  {a:{width}s}  {b}")


def _positions(look, points):
    rows = look.positions[::-1]
    width = max(len(p.text) for p in rows)
    print("positions" + (", with the moments along the axes that they allow" if look.magnetic
                         else ""))
    for p in rows:
        print(f"  {p.multiplicity:3d} {p.letter}  {p.site:9s} " + (
            f"{p.text:{width}s}  {p.moment_text}" if look.magnetic else p.text))
        if points:
            for x, m in look.orbit(p):
                print(f"        {x}" + (f"  {m}" if look.magnetic else ""))


def _conditions(look):
    for magnetic in (False, True)[:1 + look.magnetic]:
        rows = look.conditions(magnetic)
        print(("magnetic" if magnetic else "nuclear" if look.magnetic else "")
              + " reflections"[not look.magnetic:] + (" are possible for" if rows else
                                                      ": no conditions"))
        for zone, words in rows:
            print(f"  {zone:9s} {words}")


def _one(look, x, text):
    p = look.at(x)
    print(f"{text}: {p.multiplicity} {p.letter}, site symmetry {p.site}"
          + (f", free along {expression(p.rows, np.zeros(3), p.names)}" if len(p.rows) else "")
          + (f", moment {p.moment_text}" if look.magnetic else ""))
    for where, m in look.orbit(p, False):
        print(f"  {where}" + (f"  {m}" if look.magnetic else ""))


# Tensors -------------------------------------------------------------------------------------
def tensor(args):
    domains = [_domain(text) for text in args.domain or ()]
    if Path(args.group).suffix.lower() in SOURCES:
        st = structure_of(args.group, args.phase)
        ops, frame, magnetic = st.group.operations, st.cell.direct.T, st.magnetic
        if st.group.modulated:
            print(f"point group of the superspace group, {len(st.group)} operations")
        else:
            print(title(Lookup(st.group, st.cell, magnetic or None)))
    else:
        look, name, _ = looked_up(args.group)
        ops, magnetic = look.ops, look.magnetic
        frame = suited(together(ops, domains)).direct.T
        print(name)
    if not magnetic and all(op.time > 0 for op in ops):
        ops = [*ops, TIME]
        print("no magnetic order: time reversal belongs to the group")
    known = {p.name: p for p in PROPERTIES}
    names = args.property or list(known)
    if not args.property:
        print("property          kind         free components")
    forms = [(name, allowed(name, ops, frame)) for name in names]
    for name, form in () if args.property else forms:
        print(f"  {name:15s} {form.kind.text:12s} {len(form)}  {known[name].meaning}")
    print("axes: x along a, z along c*, y perpendicular to both")
    shown = [e for e in forms if args.property or 0 < len(e[1]) and e[1].kind.rank < 3]
    if any(form.kind.rank == 3 and form._pairs() for _, form in shown):
        print("columns 23, 13, 12: components of the tensor itself, without the factor 2 that "
              "matrix notation puts into some of them")
    for name, form in shown:
        what = known.get(name)
        print(f"{name}, {len(form)} free" + (f"; {what.meaning}" if what and args.property else ""))
        for line in form.lines():
            print(f"  {line}")
        for text, op in zip(args.domain or (), domains):
            print(f"  in the domain {text}:")
            for line in form.lines(op):
                print(f"  {line}")
    return 0


def _domain(text):
    """An operation, whose numbers may be fractions: 1/2x-3/2y,1/2x+1/2y,z turns the axes of an
    orthorhombic cell by 60 degrees if they are those of a hexagonal one."""
    R = np.eye(4)
    try:
        R[:3, :3] = [_linear(re.sub(r"([\d.])([xyz])", r"\1*\2", part))[0]
                     for part in text.replace("'", "").replace(" ", "").split(",")]
        if abs(abs(np.linalg.det(R)) - 1) > 1e-6:
            raise ValueError
    except (ValueError, KeyError, IndexError, TypeError):
        raise ValueError(f"--domain {text}: an operation such as -y,x,z, or -y,x,z' with time "
                         "reversal") from None
    return Operation(R, np.zeros(4), -1 if "'" in text else 1)


def add(sub):
    c = sub.add_parser("group", help="a space group or a magnetic group as in the tables: "
                       "operations, Wyckoff positions, allowed moments and reflection conditions")
    c.add_argument("group", help=GROUP)
    c.add_argument("--points", action="store_true", help="every point of every position, with its "
                   "moment")
    c.add_argument("--at", nargs="+", metavar="X,Y,Z", help="only these places: site symmetry, "
                   "allowed moment and equivalent points")
    c.add_argument("--phase", help="of a project with several")
    c.set_defaults(run=run)
    c = sub.add_parser("tensor", help="the physical properties that a space group or a magnetic "
                       "group allows, and the form of their tensors")
    c.add_argument("group", help=GROUP)
    c.add_argument("property", nargs="*", help="which tensors to print: " + ", ".join(
        p.name for p in PROPERTIES) + "; or a Jahn symbol for any other, such as \"ae[V2]V\". "
        "Without one, a list of all")
    c.add_argument("--domain", action="append", metavar="OPERATION", help="the tensors in another "
                   "domain too, made by an operation of the parent that the group has lost: "
                   "--domain=-y,x,z or, for time reversal, --domain=\"x,y,z'\". Again for further ones")
    c.add_argument("--phase", help="of a project with several")
    c.set_defaults(run=tensor)
