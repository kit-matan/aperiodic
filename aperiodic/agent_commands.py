"""Commands for those who read instead of looking at a window: AI agents and scripts."""
from __future__ import annotations

from pathlib import Path
import re

from . import answers, handbook

GUIDE = Path(__file__).with_name("guide.md")
EXAMPLES = ("powder", "crystal", "magnetic", "modulated")


def init(args):
    from . import starter
    from .__main__ import Project, check
    path = Path(args.output)
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError(f"{path}: the name of a project ends in .yaml")
    if path.exists():
        raise ValueError(f"{path} exists already; choose another name")
    if args.example:
        if args.phase or args.pattern or args.hkl:
            raise ValueError("--example makes its own structure and data")
        doc, notes = starter.example(args.example, path), []
    elif not args.phase:
        raise ValueError("give the structure with --phase FILE, or --example "
                         + " | ".join(EXAMPLES) + " for something to look at")
    elif args.pattern:
        if args.hkl:
            raise ValueError("--pattern is of a powder and --hkl of a crystal: one of them")
        doc, notes = starter.powder(args.phase, args.pattern, args.wavelength or [],
                                    args.radiation or "xray", args.format or "auto", args.lebail,
                                    path.parent)
    elif len(args.phase) > 1 or args.lebail:
        raise ValueError("several phases and --lebail need a --pattern")
    else:
        doc, notes = starter.crystal(args.phase[0], args.hkl, args.format,
                                     (args.wavelength or [None])[0], args.radiation, path.parent)
    starter.write(doc, path)
    print(f"wrote {path}")
    answers.note(notes=notes)
    if notes:
        print("please check:\n" + "\n".join(f"  {n}" for n in notes))
    args.project = str(path)
    code = check(args)
    if not isinstance(Project.load(path), Project) or doc.get("data"):
        print(f"next: aperiodic refine {path}")
    return code


def _found(rows, words):
    words = [w.lower() for w in words]
    return [r for r in rows if all(any(w in str(v).lower() for v in r) for w in words)]


def keys(args):
    out = {}
    blocks = handbook.keys()
    asked = [w for w in args.words if w.lower() not in blocks]
    chosen = {w.lower() for w in args.words} & set(blocks)
    for block, rows in blocks.items():
        if chosen and block not in chosen:
            continue
        rows = _found(rows, asked)
        if rows:
            out[block] = {name: told for name, told in rows}
            print(f"{block}:")
            for name, told in rows:
                print(f"  {name}: {told}")
    if not out:
        raise ValueError(f"no key with {' '.join(args.words)}; `keys` alone lists all, "
                         "`manual WORDS` looks through the manual")
    answers.note(keys=out)
    return 0


def _catalogue(parser):
    from .gui import commands as fields
    return fields(parser, ())


def commands(args):
    from .__main__ import parser
    known = _catalogue(parser())
    if len(args.words) == 1 and args.words[0] in known:
        name, about = args.words[0], known[args.words[0]]
        print(f"aperiodic {name}: {about['help']}")
        for f in about["fields"]:
            print(f"  {f['option'] or f['name']}{' ' + f['hint'] if f['hint'] else ''}: "
                  + f["help"] + (f" ({', '.join(map(str, f['choices']))})" if f["choices"] else ""))
        answers.note(command=name, **about)
        return 0
    rows = _found([(name, v["help"]) for name, v in known.items()], args.words)
    if not rows:                                         # the options have more words
        rows = [(n, v["help"]) for n, v in known.items() if _found(
            [[n, v["help"], *(f["help"] for f in v["fields"])]], [" ".join(args.words)])]
    if not rows:
        raise ValueError(f"no command with {' '.join(args.words)}; `commands` alone lists all")
    for name, told in rows:
        print(f"{name}: {told}")
    answers.note(commands=dict(rows))
    return 0


def manual(args):
    if not args.words:
        print(handbook.contents())
        return 0
    found = handbook.look_up(args.words)
    if not found:
        raise ValueError(f"nothing in the manual has all of: {' '.join(args.words)}; `manual` "
                         "alone lists its sections")
    if args.titles:
        print("\n".join(s.path for s in found))
    else:
        asked = " ".join(args.words).lower()
        shown = found[:3]
        if found[0].title.lower() == asked:      # with what stands below it, and, of a command,
            shown = [s for s in found if asked in s.path.lower().split(" > ")]      # its use
            shown += [s for s in found if s not in shown and re.search(
                rf"aperiodic {re.escape(asked)}(?![\w-])", s.text)][:3]
        print(handbook.printed(shown, answers.LONGEST - 2000))
        if len(found) > len(shown):
            print("Also in: " + "; ".join([s.path for s in found if s not in shown][:12]))
    return 0


def guide(args):
    print(GUIDE.read_text(encoding="utf-8"))
    return 0


def serve(args):
    from .mcp import serve as start
    return start(args.folder)


def add(sub):
    c = sub.add_parser("init", help="write a new project from a structure and data, or an example "
                       "to be refined")
    c.add_argument("output", help="the project to write, .yaml; one that exists is not replaced")
    c.add_argument("--phase", action="append", metavar="FILE", help="the structure: a CIF, another "
                   "project, PDB, XYZ or RMCProfile; for a mixture once for each phase")
    c.add_argument("--pattern", action="append", metavar="FILE", help="a measured powder pattern; "
                   "several times for several patterns")
    c.add_argument("--hkl", metavar="FILE", help="the intensities of a crystal")
    c.add_argument("--wavelength", action="append", metavar="A", help="in A, or an X-ray tube such "
                   "as Cu, with both its lines; once for all patterns or once for each")
    c.add_argument("--radiation", choices=["xray", "neutron", "electron"], help="xray if left out")
    c.add_argument("--format", help="of the data, if it is not recognised: see `keys format`")
    c.add_argument("--lebail", action="store_true", help="only the cells and space groups of the "
                   "phases: extract the intensities")
    c.add_argument("--example", choices=EXAMPLES, help="a small project with simulated data")
    c.set_defaults(run=init)
    c = sub.add_parser("keys", help="what can be written into a project file, with the meanings")
    c.add_argument("words", nargs="*", help="only what has all of these words; a block is one too: "
                   + ", ".join(handbook.BLOCKS))
    c.set_defaults(run=keys)
    c = sub.add_parser("commands", help="the list of commands, or the arguments of one")
    c.add_argument("words", nargs="*", help="a command, or words that its description has")
    c.set_defaults(run=commands)
    c = sub.add_parser("manual", help="the manual as text: its contents, a section, or what has "
                       "some words")
    c.add_argument("words", nargs="*", help="the title of a section, or words to look for")
    c.add_argument("--titles", action="store_true", help="only the titles of what was found")
    c.set_defaults(run=manual)
    c = sub.add_parser("guide", help="how to work with this program, in short, for AI agents")
    c.set_defaults(run=guide)
    c = sub.add_parser("mcp", help="let an AI app use this program directly: a server of the Model "
                       "Context Protocol over standard input and output")
    c.add_argument("folder", nargs="?", default=".", help="the only folder it may use")
    c.set_defaults(run=serve)
