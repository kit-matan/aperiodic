"""aperiodic find-k --profile: the propagation vector from the whole pattern."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np

from . import answers, peaks
from .beside import powders
from .plots import plot_vector
from .powder import PairPattern
from .project import PowderProject, Project
from .satellites import Search, of_pattern, simple


def _number(v, esd=None):
    """0.3128(2), or a simple fraction as such."""
    if esd is None or not np.isfinite(esd) or esd <= 0:
        f = Fraction(float(v)).limit_denominator(6)
        return str(f) if abs(float(f) - v) < 1e-6 else f"{v:.4f}"
    digits = int(np.clip(-np.floor(np.log10(esd)), 0, 8))
    if round(esd * 10**digits) == 1:
        digits += 1
    return f"{v:.{digits}f}({round(esd * 10**digits)})"


def _vector(k, esd=None):
    k = np.where(abs(np.asarray(k)) < 1e-9, 0, k)
    return "(" + " ".join(_number(v, e) for v, e in zip(k, [None] * 3 if esd is None else esd)) + ")"


def _parts(args):
    """The search over the patterns of a project, and the patterns."""
    from .__main__ import pick, place_of
    p = Project.load(args.source)
    if not isinstance(p, PowderProject):
        raise ValueError("find-k --profile needs a refined powder project")
    r = p.refinement()
    use = [pat for pat in powders(r.patterns) if not isinstance(pat, PairPattern)]
    if args.pattern:
        use = [pick(use, args.pattern, "pattern")]
    if not use:
        raise ValueError("no pattern of this project has reflections")
    phases = [ph for ph in r.phases if any(ph in r.phases_in(pat) for pat in use)]
    phase = pick(phases, args.phase, "phase")
    use = [pat for pat in use if phase in r.phases_in(pat)]
    parts = []
    for pat in use:
        length = np.geomspace(1e-3, 1 / args.dmin, 20000)
        with np.errstate(all="ignore"):
            at = pat.nominal_position(length)
            low, high = args.range or (-np.inf, np.inf)
            inside = (at > max(pat.x[0], low)) & (at < min(pat.x[-1], high))
        if inside.sum() < 2:
            if len(use) == 1:
                raise ValueError("no line of this phase can lie in the range")
            continue
        span = length[inside].min(), length[inside].max()
        parts.append((pat, of_pattern(r, place_of(r.patterns, pat), phase, span)))
        q = parts[-1][1]
        print(f"{pat.name or 'pattern'}: {len(q.x)} points, d from {1 / span[1]:.2f} to "
              f"{1 / span[0]:.2f} A; chi^2 per point {(q.z**2).mean():.2f} as refined, "
              f"{q.total / len(q.x):.2f} with free heights of the main lines")
    if not parts:
        raise ValueError("no line of this phase can lie in the range")
    st = phase.structure
    shifts = np.array([op.v[:3] for op in st.group.operations
                       if np.array_equal(op.R3, np.eye(3)) and op.time > 0], float)
    H = np.array(list(np.ndindex(7, 7, 7))) - 3
    letter = args.centring or peaks.centring(
        H[(abs(H @ shifts.T - np.rint(H @ shifts.T)) < 1e-6).all(axis=1)])
    return Search([q for _, q in parts], st.cell.parameters, letter), [pat for pat, _ in parts]


def _along(search, args):
    """The vectors on the line that was asked for."""
    along, start = np.array(args.along, float), np.array(args.start or (0, 0, 0), float)
    if not along.any():
        raise ValueError("--along: a direction is needed, such as 0 1 0")
    t = np.arange(0, args.end + 1e-9, args.end / np.ceil(args.end / search.step(along)))
    return start + t[:, None] * along


def _compare(search, k, along, args):
    """Whether a simple fraction would do as well."""
    chi2 = search.cost(k)[0]
    out = []
    for near in simple(k, along)[:2]:
        q = np.array([float(v) for v in near])
        if np.allclose(q, k, atol=1e-9):
            continue
        drop = search.cost(q)[0] - chi2
        line = f"{_vector(q)}: chi^2 higher by {drop:.1f}"
        note = {"k": q.tolist(), "chi2_higher": drop}
        if args.draws and drop < 40:
            drawn = np.array([d for d, _ in search.drawn(q, k, along, args.draws)])
            n = int((drawn >= drop).sum())
            note["drawn"], note["as_much"] = args.draws, n
            line += f"; of {args.draws} patterns drawn with it, {n} prefer another vector as much"
            if n > .05 * args.draws:
                line += ": it is as good"
        else:
            line += ": it is excluded"
        print(line)
        out.append(note)
    return out


def profile(args):
    search, patterns = _parts(args)
    if args.along:
        found = []
        line = np.array([args.along], float)
        got = sorted(search.scan(_along(search, args)), key=lambda v: -v[0])
        search.settle(search.refine(got[0][1], line)[0])
        for k in search.hills(got, args.best):
            k = search.refine(k, line)[0]
            if all(np.linalg.norm((k - f[1]) @ search.F) > search.fine for f in found):
                found.append((search.merit(*search.cost(k)), k, *search.cost(k), line))
        tried = len(got)
        search.settle(max(found, key=lambda v: v[0])[1])
        found = [(search.merit(*search.cost(k)), k, *search.cost(k), a) for _, k, _, _, a in found]
        found.sort(key=lambda v: -v[0])
    else:
        ks, more = search.special(), []
        coarse = search.coarse(None if args.whole else 60)
        if coarse is None and args.whole:
            raise ValueError("the whole zone has too many vectors for lines as narrow as these: "
                             "shorten --range, raise --dmin or look --along a line")
        if coarse is not None:
            n = len(coarse[1])
            more = search.everywhere(coarse)
            last = coarse[0].parts[0].last
            print(f"tried {len(ks)} vectors on lines of symmetry and {n} in the whole zone" + (
                f", these with the lines beyond d = {1 / last:.2f} A only; --whole takes all of them, "
                "and longer" if np.isfinite(last) else ""))
        else:
            print(f"tried {len(ks)} vectors on lines of symmetry only; --whole tries all others "
                  "too, which takes longer")
        found = search.best(ks, more, args.best)
        tried = len(ks) + (n if len(more) else 0)
    near = [v for v in found if search.near_main(v[1])]
    found = [v for v in found if not any(v is u for u in near)] + near
    points = sum(len(p.x) for p in search.parts)
    print("stands out  k" + " " * 35 + "chi^2 per point  lines")
    rows = []
    for merit, k, chi2, n, along in found:
        C = search.errors(k, along)
        esd = np.sqrt(np.clip(np.diag(along.T @ C @ along), 0, None)) if len(along) else np.zeros(3)
        rows.append({"stands_out": merit, "k": k.tolist(), "esd": esd.tolist(),
                     "chi2_per_point": chi2 / points, "lines": int(n),
                     "within_the_main_lines": any(k is v[1] for v in near)})
        print(f"{merit:10.1f}  {_vector(k, esd):36s}{chi2 / points:15.3f}  {n:5d}"
              + ("  within the width of the main lines" if rows[-1]["within_the_main_lines"] else ""))
    if near:
        print("the profile of the main lines, if it is not quite right, makes such a vector as well")
    merit, k, _, _, along = found[0]
    out = Path(args.output or Path(args.source).with_suffix("").as_posix() + "_k")
    compared = []
    chance = search.chance(*search.cost(k), tried)
    if chance > .01:
        print(f"none of them stands out: of {tried} vectors {chance:.2g} would fit noise as well as "
              "the first")
        answers.warn("no vector stands out from chance")
    else:
        if len(found) > 1 and found[1][0] > .7 * merit:
            print("the next one fits nearly as well: other data or a model have to decide")
            answers.warn("several vectors fit about as well")
        if len(along):
            compared = _compare(search, k, along, args)
    way = along[0] if len(along) else next(
        np.eye(3)[i] for i in range(3) if abs(k[i]) > 1e-9 or i == 2)
    t, curve = _curve(search, k, way)
    np.savetxt(f"{out}.txt", np.c_[k + t[:, None] * way, curve],
               fmt=["%.6f"] * 3 + ["%.3f", "%d"], header="k1 k2 k3 chi2 lines")
    plot_vector(f"{out}.png", search, k, way, t, curve[:, 0], patterns, [
        np.array(c["k"]) for c in compared])
    print(f"wrote {out}.txt, {out}.png")
    answers.note(vectors=rows, commensurate=compared, by_chance=chance)
    return 0


def _curve(search, k, way):
    """chi^2 along a line through k: all of it, and finer near k."""
    i = int(np.flatnonzero(way)[0])
    low, high = min(0, k[i]), max(.5, k[i])
    ends = np.sort((np.array([low, high]) - k[i]) / way[i])
    step = search.step(way)
    t = np.unique(np.r_[np.arange(*ends, step / 2), ends[1], np.linspace(-2, 2, 81) * step])
    return t, np.array([search.cost(k + v * way) for v in t])


def add_options(c):
    c.add_argument("--profile", action="store_true", help="use the whole pattern instead of single "
                   "lines: free heights at every trial vector")
    c.add_argument("--along", type=float, nargs=3, metavar=("K1", "K2", "K3"), help="with "
                   "--profile: only vectors along this line, such as 0 1 0")
    c.add_argument("--start", type=float, nargs=3, metavar=("K1", "K2", "K3"), help="where that "
                   "line begins (0 0 0)")
    c.add_argument("--end", type=float, default=.5, help="so many times --along is its length "
                   "(0.5)")
    c.add_argument("--whole", action="store_true", help="with --profile: try the whole zone also "
                   "if that takes long")
    c.add_argument("--dmin", type=float, default=1.4, help="with --profile: lines down to this d in "
                   "A (1.4)")
    c.add_argument("--draws", type=int, default=100, metavar="N", help="with --profile: patterns to "
                   "draw for the comparison with simple fractions (100); 0 for none")
    c.add_argument("-o", "--output", help="with --profile: name of the table and the drawing "
                   "(PROJECT_k)")
