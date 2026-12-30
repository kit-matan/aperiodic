"""aperiodic tree: the groups between a structure and a distorted one, the splitting of the places
along a chain of them, and the common subgroups of two structures that are not so related."""
from __future__ import annotations

from pathlib import Path

from .common import SHIFT, SMALL, STRETCH, paths
from .export import write_model
from .modes import Modes
from .modes_commands import _origin, structure_of
from .symmetry import SuperspaceGroup
from .transform import axes_name, parse_axes
from .tree import Tree, groups
from .tree_drawing import draw_graph, draw_tree, number, step_text, triple

MOST_SHOWN = 60
INDEX = 12


def _chosen(tree, text, option):
    """A test for the groups that a symbol or a number of the list means."""
    if text.isdigit():
        n = int(text)
        if not 1 <= n <= len(tree.classes):
            raise ValueError(f"{option} {text}: the list has the numbers 1 to {len(tree.classes)}")
        return lambda g: tree.class_of[g] == n - 1
    name = text.replace(" ", "")
    if not any(c[0].symbol == name for c in tree.classes):
        raise ValueError(f"{option} {text}: no such group lies between the two; the symbols are "
                         "those of the list, or give its number there")
    return lambda g: g.symbol == name


def _table(tree, explained=True):
    index, few = tree.index, tree.classes[:MOST_SHOWN]
    print(f"{len(tree.groups)} groups from {tree.top.symbol} to {tree.bottom.symbol}, "
          f"index {index}")
    shown = isinstance(tree, Tree)
    print("  no  group      index  alike" + ("  shifts" if shown else "")
          + "  axes and origin                      largest subgroups below")
    for n, (g, *_) in enumerate(few, 1):
        origin = "" if abs(g.origin).max() < 1e-6 else f"; {triple(g.origin)}"
        below = {}
        for h in g.below:
            below.setdefault(tree.class_of[h] + 1, g.step(h))
        text = ", ".join(f"{k}{i} to {m}" for m, (k, i) in sorted(below.items()))
        extra = f"  {100 * tree.share(g):5.1f}%" if shown else ""
        names = tree.irreps.get(g, []) if shown else []
        print(f"  {n:2d}  {g.symbol:9s}  {g.index:5d}  {g.alike:5d}{extra}  "
              f"{axes_name(g.P) + origin:35s}  {text}"
              + (f"   [{', '.join(names)}]" if names else ""))
    if len(tree.classes) > MOST_SHOWN:
        print(f"  ... and {len(tree.classes) - MOST_SHOWN} more")
    if explained:
        print("alike: groups that the symmetry makes equal; t, k, i: a loss of rotations, of "
              "translations, of translations with the type of the group kept, and the index")
        if shown:
            print("shifts: which part of the distortion the group allows, by the squares of the "
                  "shifts; [ ]: the modes of this representation alone leave this group")


def _line(chain):
    return chain[0].symbol + "".join(" -{0}{1}-> ".format(*a.step(b)) + b.symbol
                                     for a, b in zip(chain, chain[1:]))


def _chain(tree, chain):
    print(_line(chain))
    for n, g in enumerate(chain):
        if n:
            step, axes, p = step_text(chain[n - 1], g)
            print(f"{step}: axes {axes}, origin {triple(p)}")
        print(f"{g.symbol} (No. {g.number})")
        for s in tree.sites_of(g):
            names = s.parent if n == 0 else " ".join(s.labels)
            text = f"  {names:14s} {s.multiplicity:4d}{s.letter} {s.symmetry:8s}"
            text += " ".join(f"{number(v):>7s}" for v in s.x)
            if n:
                text += "   now " + " ".join(f"{v:8.4f}" for v in s.moved)
            print(text)


def _files(args, tree, chain):
    if args.output:
        draw_tree(args.output, tree, chain)
        print(f"{args.output}: the family tree")
    if args.graph:
        draw_graph(args.graph, tree, chain, tree.share)
        print(f"{args.graph}: all groups")
    if args.model:
        text, path = args.model
        test = _chosen(tree, text, "--model")
        options = [g for g in chain if test(g)] or [g for g in tree.groups if test(g)]
        g = options[0]
        write_model(tree.structure(g), path, f"with the distortion that {g.symbol} allows")
        print(f"{path}: {g.symbol} with the shifts that it allows, "
              f"{100 * tree.share(g):.1f} % of the squares, in the cell of "
              + ("the distorted structure" if g is tree.bottom else "the parent"))


# Two structures that are not related so ----------------------------------------------------------
def _common(args, first, second):
    found = paths(first, second, args.stretch, args.shift, args.atoms)
    few = [p for p in found if min(p.indices) <= args.index]
    if not few:
        more = f"{len(found)} have a larger index than {args.index}; try --index" if found else \
            "try a larger --stretch, --shift or --atoms"
        raise ValueError(f"no common subgroup within these limits; {more}")
    print(f"{len(few)} paths with an index up to {args.index}"
          + (f", {len(found) - len(few)} with a larger one" if len(found) > len(few) else ""))
    print("  no  group      index in the two  atoms       S  volume  shift rms  largest  closest")
    for n, p in enumerate(few[:args.most], 1):
        print(f"  {n:2d}  {p.symbol:9s}  {p.indices[0]:6d} {p.indices[1]:8d}  {len(p.x):5d}  "
              f"{p.distortion:6.4f}  {p.volume:6.3f}  {p.rms:9.3f}  {p.largest:7.3f}  "
              f"{p.closest()[0]:7.3f}")
    if len(few) > args.most:
        print(f"  ... and {len(few) - args.most} more (--most)")
    print("atoms: in the common primitive cell; S: the degree of lattice distortion; shifts and "
          "the smallest distance of two atoms on the way in A")
    if not 1 <= args.choose <= len(few):
        raise ValueError(f"--choose {args.choose}: there are {len(few)} paths")
    p = few[args.choose - 1]
    start, end = p.at(0), p.at(1)
    print(f"\npath {args.choose} through {p.group.symbol} (No. {p.group.number})")
    for graph, what, (P, origin) in zip(p.graphs, ("first", "second"), p.settings()):
        print(f"  from the {what}: {_line(graph.way())}")
        print(f"    axes {axes_name(P)}, origin {triple(origin)}")
    for s, what in ((start, "first"), (end, "second")):
        print(f"  cell of the {what}: " + " ".join(f"{v:.4f}" for v in s.cell.lengths)
              + "  " + " ".join(f"{v:.3f}" for v in s.cell.parameters[3:]))
    for a, b in zip(start.atoms, end.atoms):
        place = p.group.lookup.at(a.x)
        print(f"  {a.label:6s} {place.multiplicity:3d}{place.letter}  "
              + " ".join(f"{v:8.4f}" for v in a.x) + "  to "
              + " ".join(f"{v:8.4f}" for v in b.x))
    if args.write:
        folder, count = Path(args.write), args.images + 1
        folder.mkdir(parents=True, exist_ok=True)
        for n in range(count + 1):
            write_model(p.at(n / count), folder / f"path_{n:02d}.cif",
                        f"{n}/{count} of the way in {p.group.symbol}")
        print(f"{folder}: path_00.cif (the first structure) to path_{count:02d}.cif (the second), "
              f"all in {p.group.symbol}")
    if args.graph:
        draw_graph(args.graph, p.graphs[0], p.graphs[0].way())
        print(f"{args.graph}: the groups from the first structure to the common one")


def _of_symbols(args):
    """Two space groups in place of two structures."""
    first, second = (SuperspaceGroup.from_symbol(t) for t in (args.parent, args.child))
    if args.common or args.output or args.model:
        raise ValueError("--common, --model and -o need structures, not the symbols of groups")
    t = groups(first, second, parse_axes(args.axes or "a,b,c"), _origin(args.origin or "0,0,0"))
    _table(t)
    chain = t.way(through=[_chosen(t, name, "--through") for name in args.through or ()])
    if chain is None:
        raise ValueError("no chain leads through all of these groups")
    print("\n" + _line(chain))
    if args.graph:
        draw_graph(args.graph, t, chain)
        print(f"{args.graph}: all groups")


def tree(args):
    if not Path(args.parent).exists() and not Path(args.child).exists() \
            and not Path(args.parent).suffix:
        return _of_symbols(args)
    first = structure_of(args.parent, args.phase)
    second = structure_of(args.child, args.to_phase)
    if args.common:
        if args.axes or args.origin or args.output or args.model or args.through:
            raise ValueError("--common goes without --axes, --origin, --through, --model and -o; "
                             "with --write, the command can be used on the files it writes")
        return _common(args, first, second)
    if args.write or args.images:
        raise ValueError("--write and --images belong to --common")
    P = parse_axes(args.axes) if args.axes else None
    if P is None and args.origin:
        raise ValueError("--origin needs --axes")
    t = Tree(Modes(first, second, P, _origin(args.origin) if args.origin else None))
    _table(t)
    chain = t.shortest([_chosen(t, name, "--through") for name in args.through or ()])
    if chain is None:
        raise ValueError("no chain leads through all of these groups")
    print("\nthe shortest chain" + (" through them" if args.through else "")
          + ", of equally short ones that whose groups allow the most of the distortion:"
          if len(chain) > 2 or args.through else "")
    _chain(t, chain)
    _files(args, t, chain)


def add(sub):
    s = sub.add_parser(
        "tree", help="the groups between a structure and a distorted one, the splitting of the "
        "atomic places along a chain (a Baernighausen tree), and common subgroups of two "
        "structures")
    s.add_argument("parent", help="the structure of higher symmetry: a CIF or a project; with "
                                  "--common any structure. Or the symbol of a space group")
    s.add_argument("child", help="the distorted structure; with --common any other one. "
                                 "Or a space group, with --axes and --origin")
    s.add_argument("--phase", help="the phase of the first project")
    s.add_argument("--to-phase", help="the phase of the second project")
    s.add_argument("--axes", help="axes of the distorted structure in those of the parent, such "
                                  "as a-b,a+b,2c; searched for without it")
    s.add_argument("--origin", help="origin of the distorted structure in the parent, such as "
                                    "0,0,1/2")
    s.add_argument("--through", action="append", metavar="GROUP",
                   help="a group that the chain must contain: its symbol without spaces or its "
                        "number in the list; may be given several times")
    s.add_argument("-o", "--output", metavar="FILE", help="draw the family tree with the atomic "
                                                          "places (.svg, .pdf, .png)")
    s.add_argument("--graph", metavar="FILE", help="draw the graph of all groups")
    s.add_argument("--model", nargs=2, metavar=("GROUP", "FILE"),
                   help="write a CIF of the structure with the shifts that this group allows")
    s.add_argument("--common", action="store_true",
                   help="neither structure is a distortion of the other: search for common "
                        "subgroups through which one can be turned into the other")
    s.add_argument("--stretch", type=float, default=STRETCH,
                   help=f"with --common: the largest change of a length after the volumes are made "
                        f"equal (default {STRETCH})")
    s.add_argument("--shift", type=float, default=SHIFT,
                   help=f"with --common: the largest root mean square shift, A (default {SHIFT})")
    s.add_argument("--atoms", type=int, help="with --common: atoms in the common primitive cell "
                   f"at most (default {SMALL}, or as many as are needed)")
    s.add_argument("--index", type=int, default=INDEX,
                   help="with --common: the largest index, in the structure where it is smaller "
                        f"(default {INDEX})")
    s.add_argument("--most", type=int, default=12, help="with --common: paths to list (default 12)")
    s.add_argument("--choose", type=int, default=1, metavar="NO",
                   help="with --common: the path to describe and write (default 1)")
    s.add_argument("--write", metavar="FOLDER", help="with --common: write both structures in the "
                                                     "common subgroup as CIF files")
    s.add_argument("--images", type=int, default=0, metavar="N",
                   help="with --write: also N structures between the two")
    s.set_defaults(run=tree)
