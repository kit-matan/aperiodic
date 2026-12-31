"""aperiodic fit-check: what is wrong with a fit, and what might mend it."""
from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from . import answers
from .beside import CrystalPattern
from .diagnose import (EXPECTED, attempt, impacts, normal, reached, shells, smoothed, stretches,
                       systematic, wilson)
from .joint import JointRefinement
from .plots import plot_check
from .powder import PowderRefinement
from .project import PowderProject, Project, dump, with_paths


def _powder_parts(r, yc):
    """(name, pattern, rows, differences) of each pattern."""
    start = 0
    for i, pat in enumerate(r.patterns):
        rows = slice(start, start + len(pat.x))
        start = rows.stop
        yield i, pat, rows, (pat.y - yc[rows]) / pat.sigma


def _lines(r, i, pat, yc, start, end):
    """The reflections in a stretch of a pattern that differ most, in words."""
    found = []
    for ph in r.placed(pat):
        table = r.reflection_table(i, ph, yc, esd=False)
        if not len(table["Io"]):
            continue
        H = table["H"] if table["H"][:, 3:].any() else table["H"][:, :3]
        reach = (end - start) / 2
        for k in np.flatnonzero((table["position"] > start - reach / 2)
                                & (table["position"] < end + reach / 2)):
            found.append((abs(table["Io"][k] - table["Ic"][k]) * table["m"][k],
                          f"{ph.name + ' ' if len(r.phases) > 1 else ''}"
                          f"{' '.join(f'{v:g}' for v in H[k])}"))
    return ", ".join(name for _, name in sorted(found, reverse=True)[:3])


def _show_normal(plot):
    print(f"  normal probability plot, from -1 to 1: slope {plot.slope:.3f}, intercept "
          f"{plot.intercept:.3f}; {plot.far} of {len(plot.found)} beyond 4 esds of it "
          f"({plot.chance:.2g} expected)")


def _show_powder(r, yc):
    parts = []
    for i, pat, rows, delta in _powder_parts(r, yc):
        name = pat.name or "pattern"
        if isinstance(pat, CrystalPattern):
            delta = np.sqrt(pat.refinement._weights(yc[rows])) * (pat.y - yc[rows])
            parts.append(_show_crystal(name, pat.project.structure, pat.data, yc[rows], delta))
            continue
        plot = normal(delta)
        print(f"{name}: {len(delta)} points, S {np.sqrt(np.mean(delta**2)):.3f}")
        _show_normal(plot)
        for s in stretches(pat.x, delta):
            print(f"  {100 * s.share:4.1f} % of chi^2 from {s.start:.6g} to {s.end:.6g} "
                  f"({100 * s.points:.0f} % of the points), {'above' if s.mean > 0 else 'below'} "
                  f"the model by {abs(s.mean):.2g} esds on average"
                  + (f": {text}" if (text := _lines(r, i, pat, yc[rows], s.start, s.end)) else ""))
        parts.append((name, plot, pat.axis_name, pat.x, pat.y, delta))
    return parts


def _show_shells(title, format, found):
    print(f"  {title:<19s}     n  sum Io / Ic     R1      S")
    for s in found:
        print(f"  {format % s.start:>8s} - {format % s.end:<8s} {s.count:5d}  {s.ratio:10.3f} "
              f"{s.R1:8.4f} {s.goof:6.2f}")


def _show_crystal(name, st, data, Ic, delta):
    stol = st.cell.stol(st.group.scattering(data.H))
    plot = normal(delta)
    print(f"{name}: {len(delta)} reflections, S {np.sqrt(np.mean(delta**2)):.3f}")
    _show_normal(plot)
    _show_shells("sin(theta)/lambda", "%.3f", shells(stol, data.I, Ic, delta))
    _show_shells("Ic", "%.3g", shells(Ic, data.I, Ic, delta))
    worst = np.argsort(-abs(delta))[:8]
    print("  furthest from the model: " + "; ".join(
        f"{' '.join(f'{v:g}' for v in data.H[k])} by {delta[k]:.1f} esds (Io {data.I[k]:.4g}, "
        f"Ic {Ic[k]:.4g})" for k in worst))
    order = np.argsort(stol, kind="stable")
    return name, plot, "sin(theta) / lambda (1/Å)", stol[order], None, delta[order]


def _show_systematic(r, data, Ic, weights, n):
    """Errors that are not chance, by the sigmas of the data themselves."""
    try:
        s = systematic(data.I, Ic, data.sigma, weights, n)
    except ValueError:
        return
    answers.note(systematic={
        "wR2": s.wR2, "wR2_predicted": s.predicted, "gap": s.gap, "variance_added": s.share,
        "mean": s.mean, "mean_over_esd": s.mean_z, "excess": s.excess,
        "excess_over_esd": s.excess_z})
    a, b = r.weights[:2]
    print(f"  with the sigmas of the data alone wR2 would be {s.predicted:.4f} at best; it is "
          f"{s.wR2:.4f}, {s.gap:.2f} times as much")
    if s.share > 5e-4:
        print(f"  the weights take the variances for larger: {100 * s.share:.0f} % of them on "
              "average is not in the sigmas")
    print(f"  mean difference {s.mean:+.3f} esds, {s.mean_z:+.1f} times its uncertainty; "
          f"{100 * (1 + s.excess) / 2:.1f} % are above the model ({s.excess_z:+.1f} esds of chance)")
    if s.mean_z < -3 and s.excess_z > 3:
        print("  NOTE: more differences above the model, yet the mean below it: the sigmas are too "
              "small, and\n  the weights" + (" with b" if b else "") + " pull the model towards "
              "weak intensities; displacements come out too large")
    elif s.mean_z > 3:
        print("  NOTE: the intensities are too high on the whole: a background that is too low, "
              "spots of\n  another crystal, a missing twin or disorder"
              + ("" if s.left_out else "; or the negative ones were left out"))
    elif s.mean_z < -3:
        print("  NOTE: the intensities are too low on the whole: a background that is too high, or "
              "sigmas\n  that are too small")


def _show_wilson(st, data, strict):
    try:
        found = wilson(st, data)
    except ValueError as e:
        if strict:
            raise
        print(f"no Wilson statistics: {e}")
        return None
    spread, L, twin = EXPECTED[found.centric]
    print(f"Wilson's plot: B {found.B:.2f}({found.esd[1]:.2f}) A^2, that is U "
          f"{found.B / (8 * np.pi**2):.4f}; scale of |F| {np.sqrt(found.scale):.4g}")
    print(f"  mean |E^2 - 1| {found.spread:.3f}: 0.968 with a centre of symmetry, 0.736 without; "
          f"the group has {'one' if found.centric else 'none'}")
    if np.isfinite(found.L):
        print(f"  mean |L| {found.L:.3f}: {L:g} for this group, {twin:g} for a twin of two equal "
              "parts")
        if found.L < (L + twin) / 2 and found.spread < 0.93 * spread:
            print("  NOTE: such even intensities mean a twin, or multiple scattering")
    return found


def _show_impacts(r, args):
    found, same = impacts(r, args.only and (
        lambda name: any(fnmatchcase(name, p) for p in args.only)))
    strong = [v for v in found if v.gain >= 9][:args.most]
    ratio = "Rwp" if isinstance(r, PowderRefinement) else "wR2"
    if not strong:
        print(f"none of the {len(found)} parameters that are held would change by 3 esds")
    else:
        print(f"held parameters that would lower chi^2 most ({len(found)} looked at), each if it "
              "alone is freed,\nestimated from the slopes:")
        width = max(9, *(len(v.name) for v in strong))
        print(f"  {'parameter':<{width}s} {'now':>11s} {'then':>11s} {'esd':>8s} "
              f"{'chi^2 / S^2':>12s} {ratio:>8s}")
        for v in strong:
            part = reached(r, v)
            print(f"  {v.name:<{width}s} {v.value:11.5g} {v.value + v.shift:11.5g} {v.esd:8.2g} "
                  f"{-v.gain:12.1f} {v.wR:8.4f}" + ("  beyond its bounds" if v.beyond else "")
                  + ("" if part is None or 0.5 < part < 1.5 else "  too far for an estimate: see --try"))
    if same:
        print("not to be told from the free ones: " + " ".join(same[:12])
              + (f" and {len(same) - 12} more" if len(same) > 12 else ""))
    if args.attempt and strong:
        print("refined, one after the other:")
        for v in strong[:args.attempt]:
            try:
                a = attempt(r, v.name)
            except (ValueError, np.linalg.LinAlgError) as e:
                print(f"  {v.name}: {e}")
                continue
            print(f"  {a.name:<{width}s} {v.value:11.5g} {a.value:11.5g} {a.esd:8.2g} "
                  f"{-a.gain:12.1f} {a.wR:8.4f}" + ("" if a.converged else "  NOT CONVERGED"),
                  flush=True)


def _show_steps(p, r, result, args, out):
    """Of crenels: whether a smooth wave of the occupancy, which has as many parameters or one
    more, fits better than their sharp steps."""
    found = smoothed(p.updated(r))
    if found is None:
        if args.waves:
            print("no crenel that a wave could stand for: those with polynomials or in links or "
                  "conditions are left alone")
        return
    doc, labels = found
    if not args.waves:
        print(f"{', '.join(labels)}: there or not, in sharp steps (crenel). Whether a smooth wave "
              "of the occupancy fits better is told by --waves")
        return
    path = Path(f"{out}_waves.yaml")
    dump(with_paths(doc, p.folder, path.parent), path)
    other = Project.load(path)
    s = other.refinement() if isinstance(other, PowderProject) else \
        other.refinement(other.reflections()[0])
    if hasattr(s, "quiet"):
        s.quiet = True
    new = s.refine(cycles=p.settings.get("cycles", 50))
    dump(with_paths(other.updated(s), other.folder, path.parent), path)
    rows = [("steps", result, r), ("waves", new, s)]
    print(f"the occupancy of {', '.join(labels)} in steps, or as a wave of one harmonic:")
    print(f"  {'':8s}{'chi^2':>12s} {'parameters':>11s} {'BIC':>12s} "
          f"{'Rwp' if hasattr(new, 'Rwp') else 'R1':>8s}")
    w = r._weights(r.calculate()[0])         # of both, or a worse fit could look as good
    unit = None
    for name, found, one in rows:
        y, n = one.calculate()[0], found.n_parameters
        chi2 = float((w * (one.y - y)**2).sum())
        unit = unit or chi2 / max(len(y) - n, 1)
        print(f"  {name:8s}{chi2:12.1f} {n:11d} {chi2 / unit + n * np.log(len(y)):12.1f} "
              f"{found.Rwp if hasattr(found, 'Rwp') else found.R1:8.4f}"
              + ("" if found.converged else "  NOT CONVERGED"))
    print("the lower BIC is the likelier, by a difference of 10 or more clearly")
    H = getattr(getattr(r, "data", None), "H", None)
    if H is None:
        return
    n = np.arange(2, abs(H[:, 3:]).max() + 1)
    widths = [a.crenel[1] for a in r.structure.atoms if np.size(a.crenel) == 2]
    if all((abs(np.sin(np.pi * n * w)) / n < 0.05).all() for w in widths):
        print(f"satellites up to order {n[-1] if len(n) else 1} see of such steps the first "
              "harmonic only: they tell how high the wave is, not whether it goes in steps")
    print(f"wrote {path}, with the waves")


def fit_check(args):
    """Where a fit is bad, whether the esds of the data are right, and which held parameters would
    mend it."""
    p = Project.load(args.project)
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_check")
    out = out.with_suffix("") if out.suffix == ".png" else out
    statistics = None
    if isinstance(p, PowderProject):
        r = p.refinement()
    else:
        data = p.reflections()[0]
        if args.wilson:
            sets = p.sets or {"": p}
            for name in sets:
                if name:
                    print(f"{name}:")
                    p._illuminate(name)
                statistics = _show_wilson(p.structure, data.sets[name] if name else data, True)
            return 0
        r = p.refinement(data)
    if args.wilson:
        raise ValueError("--wilson is for crystals")
    if args.as_is:
        if isinstance(r, PowderRefinement):
            r.released = sum(r.stages, [])
        result = r.evaluate()
    else:
        result = r.refine(cycles=p.settings.get("cycles", 50))
        if not result.converged:
            print("NOT CONVERGED: what follows is of no use until the refinement does")
    ratio = f"Rwp {result.Rwp:.4f}" if hasattr(result, "Rwp") else \
        f"R1 {result.R1:.4f}, wR2 {result.wR2:.4f}"
    print(f"{ratio}, S {result.goof:.3f}, {result.n_parameters} parameters")
    yc = r.calculate()[0]
    if isinstance(r, PowderRefinement):
        parts = _show_powder(r, yc)
    else:
        delta = (r.y - yc) * np.sqrt(r._weights(yc))
        if isinstance(r, JointRefinement):
            parts = []
            for name, rows in r.rows.items():
                r.illuminate(name)
                parts.append(_show_crystal(name, r.structure, r.sets[name].data, yc[rows],
                                           delta[rows]))
            r.illuminate()
        else:
            parts = [_show_crystal(p.doc.get("title", "data"), r.structure, r.data, yc, delta)]
            _show_systematic(r, r.data, yc, r._weights(yc), result.n_parameters)
            statistics = _show_wilson(r.structure, r.data, False)
    plot_check(f"{out}.png", parts, statistics)
    print(f"wrote {out}.png", flush=True)
    _show_steps(p, r, result, args, out)
    if args.most:
        _show_impacts(r, args)
    return 0 if result.converged else 1


def add(sub):
    c = sub.add_parser("fit-check", help="where a fit is bad, whether its esds are right, and "
                       "which held parameters would mend it")
    c.add_argument("project", help="refined, or it is refined first; nothing but the drawing is "
                   "written")
    c.add_argument("--as-is", action="store_true", help="do not refine first")
    c.add_argument("--only", nargs="+", metavar="NAME", help="look at these parameters, such as "
                   "'*.occ'")
    c.add_argument("--most", type=int, default=15, metavar="N", help="how many parameters to list "
                   "(15); 0 leaves them out, which is quicker with 'dynamical'")
    c.add_argument("--try", type=int, default=0, metavar="N", dest="attempt", help="refine with "
                   "each of the first N of them, to see what they really do (0)")
    c.add_argument("--waves", action="store_true", help="refine also with a wave of the occupancy "
                   "in place of every crenel, and compare")
    c.add_argument("--wilson", action="store_true", help="only the statistics of a crystal's "
                   "intensities")
    c.add_argument("-o", "--output", help="name of the drawing (PROJECT_check.png)")
    c.set_defaults(run=fit_check)
