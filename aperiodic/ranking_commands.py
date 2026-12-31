"""The command `rank`: several models against the same data."""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np

from . import answers, ranking
from .integrate import workers
from .project import Project

COLUMNS = ("model", "data", "parameters", "converged", "last shift / esd", "figure", "S", "chi2",
           "worse", "said", "doubts", "project")


def _figure(m):
    name = next(k for k in ("Rwp", "wR2", "R1") if k in m.figures)
    return name, m.figures[name]


def _progress(m):
    if m.failed:
        print(f"  {m.name}: no result: {m.failed}", flush=True)
        return
    name, value = _figure(m)
    print(f"  {m.name}{f' with {Path(m.data).name}' if m.data else ''}: {name} {value:.4f}, "
          f"S {m.figures['S']:.3f}, {m.parameters} parameters"
          + ("" if m.converged else f"  NOT CONVERGED (last shift {m.shift:.2g} esds)"), flush=True)


def _told(found, title):
    """Print one table, the best first."""
    done = [m for m in found.models if not m.failed]
    if title:
        print(f"\n{title}")
    if not done:
        print("no model has a result")
        return
    wide = max(max(len(m.name) for m in done), 5)
    name = _figure(done[0])[0]
    if not found.comparable:
        print("the models were not refined against the same points, so chi^2 cannot be compared; "
              "in the order of S:")
        print(f"  {'model':{wide}s}  {name:>7s}  {'S':>7s}  param.  points")
        for m in done:
            print(f"  {m.name:{wide}s}  {_figure(m)[1]:7.4f}  {m.figures['S']:7.3f}  "
                  f"{m.parameters:6d}  {len(m.misfit):6d}" + ("" if m.converged else "  not converged"))
        answers.warn("the models were not refined against the same points: their figures cannot be "
                     "compared. Crystals: 'merge: false' under 'data' keeps the same reflections for "
                     "every symmetry; powders: the same files, limits and exclude")
        return
    print(f"  {'model':{wide}s}  {name:>7s}  {'S':>7s}  param.  {'chi^2':>10s}  {'worse by':>8s}")
    for m in done:
        print(f"  {m.name:{wide}s}  {_figure(m)[1]:7.4f}  {m.figures['S']:7.3f}  "
              f"{m.parameters:6d}  {m.chi2:10.1f}  {m.worse:8.1f}  {m.said}")
    if found.runs > 1.5:
        print(f"the misfit goes up and down in runs: {found.points} points tell as much as "
              f"{found.points / found.runs:.0f} independent ones, and a useless parameter takes "
              f"{found.unit:.1f} from chi^2")
    _verdict(found, done)
    for m in done:
        for doubt in m.doubts:
            print(f"  look at {m.name}: {doubt}")


def _verdict(found, done):
    best = found.best
    close = [m for m in done if m is not best and m.converged and m.worse < ranking.WORDS[0][0]]
    if not any(m.converged for m in done):
        print("no model has converged: this order means little")
        answers.warn("no model has converged: the order means little")
        return
    print(f"{best.name} fits best for its number of parameters"
          + (f"; the data do not tell it from {', '.join(m.name for m in close)}" if close else ""))
    better = [m for m in done if m.converged and m.chi2 < best.chi2]
    for m in better:
        if m.parameters > best.parameters:
            print(f"  {m.name} fits better, but each of its {m.parameters - best.parameters} more "
                  f"parameters takes only {found.gain(best, m):.1f} times what a useless one would")
    others = [m for m in done if m is not best and m.converged and m.parameters < best.parameters
              and m.chi2 > best.chi2]
    if others:
        m = min(others, key=lambda m: m.worse)
        print(f"  against {m.name}, each of its {best.parameters - m.parameters} more parameters takes "
              f"{found.gain(m, best):.1f} times what a useless one would")
    rival = next((m for m in done if m is not best and m.converged), None)
    if rival is not None:
        places, half = found.where(best, rival)
        if places:
            print(f"  where {rival.name} is worse than {best.name}: " + ", ".join(
                f"{f'{name} ' if len(best.parts) > 1 else ''}{a:.6g}-{b:.6g} {unit} ({100 * share:.0f} %)"
                for name, unit, a, b, share in places))
            if half <= 2:
                told = (f"half of what tells {best.name} from {rival.name} comes from {half} of "
                        f"{ranking.PARTS} parts of the pattern: look whether a line there belongs to "
                        "something else")
                print("  " + told)
                answers.warn(told)
    if best.doubts:
        answers.warn(*(f"{best.name}, the best: {d}" for d in best.doubts))
    waiting = [m.name for m in done if not m.converged]
    if waiting:
        answers.warn(f"not converged, and so not judged: {', '.join(waiting)}")


def rank(args):
    projects = [Project.load(p) for p in args.projects]
    names = ranking.names_of(args.projects)
    powders = {"patterns" in p.doc for p in projects}
    if len(powders) > 1:
        raise ValueError("either powders or single crystals, not both in one list")
    if len(projects) < 2 and not args.data:
        raise ValueError("name two projects or more")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for data in args.data or [""]:
        docs = [ranking.with_data(p.doc, p.folder, data) if data else copy.deepcopy(p.doc)
                for p in projects]
        folders = [p.folder for p in projects]
        for name, limits, left in [] if args.own_range else ranking.common_range(docs, folders):
            print(f"{name}: all models get " + " and ".join(
                ([f"the limits {limits[0]:g} to {limits[1]:g}"] if limits else [])
                + ([f"{len(left)} ranges left out"] if left else [])))
        for path, name, doc, folder in zip(args.projects, names, docs, folders):
            stem = f"{name}_{Path(data).stem}" if data else name
            tasks.append((name, path, doc, folder, args.cycles, str(out / stem), data, args.plot))
    count = min(args.processes or workers(), len(tasks))
    print(f"refining {len(tasks)} models" + (f", {count} at a time" if count > 1 else ""))
    models = ranking.refine_all(tasks, count, _progress)
    ok = True
    with open(out / "ranking.csv", "w", newline="", encoding="utf-8") as fh:
        table = csv.writer(fh)
        table.writerow(COLUMNS)
        for data in args.data or [""]:
            found = ranking.rank([m for m in models if m.data == data])
            _told(found, f"{Path(data).name}:" if data else "")
            ok = ok and found.best is not None and found.best.converged
            for m in found.models:
                figure = np.nan if m.failed else _figure(m)[1]
                table.writerow([m.name, m.data, m.parameters, m.converged, f"{m.shift:.3g}",
                                f"{figure:.5f}", f"{m.figures.get('S', np.nan):.4f}", f"{m.chi2:.2f}",
                                f"{m.worse:.2f}", m.failed or m.said, "; ".join(m.doubts), m.written])
            answers.note(rankings=[{
                "data": data or None, "comparable": found.comparable,
                "best": found.best.name if found.best else None,
                "useless_parameter_takes": found.unit, "points_in_a_run": found.runs,
                "models": [{"model": m.name, "failed": m.failed or None, "converged": m.converged,
                            "parameters": m.parameters, **m.figures, "chi2": m.chi2,
                            "worse_by": m.worse, "said": m.said, "doubts": m.doubts,
                            "project": m.written} for m in found.models]}])
    failed = [m for m in models if m.failed]
    if failed:
        answers.warn(*(f"{m.name} has no result: {m.failed}" for m in failed))
    print(f"wrote {out / 'ranking.csv'} and {len(models) - len(failed)} refined projects to {out}")
    return 0 if ok else 1


def add(sub):
    c = sub.add_parser("rank", help="refine several models against the same data, side by side, and "
                       "tell which fits best for its number of parameters")
    c.add_argument("projects", nargs="+", help="two projects or more; they are not changed")
    c.add_argument("-o", "--output", default="ranked", help="folder for the refined projects and the "
                   "table (ranked)")
    c.add_argument("--data", nargs="+", metavar="FILE", help="refine every model against each of these "
                   "files in place of its own, one table for each: several temperatures, say")
    c.add_argument("--own-range", action="store_true", help="leave each model its own limits and "
                   "exclude; otherwise all get the range that they have in common")
    c.add_argument("--cycles", type=int, help="most cycles of each refinement")
    c.add_argument("--processes", type=int, help="how many at a time (as many as there are "
                   "processors)")
    c.add_argument("--plot", action="store_true", help="write what `refine --plot` writes for each "
                   "model, not only its project")
    c.set_defaults(run=rank)
