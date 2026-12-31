"""aperiodic plot: a powder fit drawn for a publication, or for other plotting programs."""
from __future__ import annotations

from pathlib import Path

import yaml

from . import figures
from .beside import powders
from .project import PowderProject, Project, dump


def fitted(project):
    """(refinement, calculated points of all patterns) of a project as it is. Only the intensities
    of phases without atoms are found anew, for the project does not hold them."""
    r = project.refinement()
    if any(ph.lebail for ph in r.phases):
        _, free = r.constraints()
        held = next((n for n in free if n.split(":")[-1].startswith("b")), free[0])
        doc = {**project.doc, "refine": {**project.doc["refine"], "free": [held]}}
        r = type(project)(doc, project.folder).refinement()
        r.refine(cycles=20)
        return r, r.yc
    return r, r.calculate()[0]


def _style(args):
    given = {}
    if args.style:
        given = yaml.safe_load(Path(args.style).read_text(encoding="utf-8")) or {}
        if not isinstance(given, dict):
            raise ValueError(f"{args.style}: a style is a list of keys with their values")
    for key in ("limits", "axis", "intensity", "difference", "text", "title", "size", "magnify"):
        value = getattr(args, key)
        if value is not None:
            given[key] = value
    return figures.style_of(given)


def plot(args):
    path = Path(args.project)
    p = Project.load(path)
    if not isinstance(p, PowderProject):
        raise ValueError(f"{path}: not a powder project")
    style = _style(args)
    outputs = [Path(o) for o in args.output or [path.with_suffix(".pdf")]]
    for out in outputs:
        if out.suffix.lower() not in (*figures.PICTURES, *figures.OTHERS):
            raise ValueError(f"{out}: the ending names the format: "
                             + " ".join((*figures.PICTURES, *figures.OTHERS)))
    r, yc = fitted(p)
    chosen = [i for i, pat in enumerate(r.patterns) if args.pattern in (None, pat.name)
              and powders([pat])]
    if not chosen:
        raise ValueError("--pattern: of powders there are "
                         + ", ".join(pat.name for pat in powders(r.patterns)))
    written = []
    for i in chosen:
        start = sum(len(pat.x) for pat in r.patterns[:i])
        pat = r.patterns[i]
        drawn = figures.drawing(r, i, yc[start:start + len(pat.x)], style)
        for out in outputs:
            name = out if len(chosen) == 1 else out.with_name(f"{out.stem}_{pat.name}{out.suffix}")
            figures.write(name, drawn, style)
            written.append(str(name))
    if args.write_style:
        names = {ph.name: ph.name for ph in r.phases}
        colors = {n: figures.PHASES[k % len(figures.PHASES)] for k, n in enumerate(names)}
        dump({**style, "labels": {**style["labels"], **{
            n: style["labels"].get(n, n) for n in names}}, "colors": {**style["colors"], **{
                n: style["colors"].get(n, c) for n, c in colors.items()}},
            "magnify": [list(m) for m in style["magnify"]]}, args.write_style)
        written.append(args.write_style)
    print("wrote " + ", ".join(written))
    return 0


def add(sub):
    c = sub.add_parser("plot", help="draw a refined powder pattern for a publication, or for "
                       "other plotting programs, without refining it again")
    c.add_argument("project", help="the refined project")
    c.add_argument("--style", metavar="FILE", help="what the drawing looks like; the options here "
                   "go before it")
    c.add_argument("--write-style", metavar="FILE", help="write the style, with every key, to "
                   "change it and use it again")
    c.add_argument("--pattern", help="only this one of several")
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"), help="of the "
                   "horizontal axis, in its units")
    c.add_argument("--magnify", type=float, nargs=2, action="append", metavar=("FROM", "TIMES"),
                   help="draw the intensities so many times higher from here on; repeat it for "
                   "further regions, with 1 to end one")
    c.add_argument("--difference", choices=figures.CHOICES["difference"], help="observed less "
                   "calculated: a curve below (the default), a panel with it over sigma, both or "
                   "none")
    c.add_argument("--intensity", choices=figures.CHOICES["intensity"], help="scale (linear)")
    c.add_argument("--axis", choices=figures.CHOICES["axis"], help="as measured (own), d or Q")
    c.add_argument("--size", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"), help="inches (7 5)")
    c.add_argument("--text", type=float, help="size of the letters, points (10)")
    c.add_argument("--title", help="above the drawing")
    c.add_argument("-o", "--output", nargs="+", help="files, whose endings name the formats: .pdf "
                   ".svg .eps .png .tif, or .csv, .agr for Grace and .itx for Igor Pro (a .pdf "
                   "beside the project)")
    c.set_defaults(run=plot)
