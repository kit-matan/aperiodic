"""Several models against the same data: refined beside each other, and which of them the data ask
for.

More parameters always fit better, so chi^2 alone cannot choose. For independent points with right
errors a useless parameter lowers it by 1 on average. Profiles are not like that: the misfit goes
up and down in runs of many points, and S is above 1. A useless parameter then takes S^2 t from it,
where t = 1 + 2 (r1 + r2 + ..) adds up the correlations r of the misfit of points that are 1, 2, ..
apart: the variance of a mean of correlated numbers, after Bartlett. With this as the unit, and
n / t as the number of points that count, the criterion of Schwarz (Ann. Stat. 6, 461 (1978)) is

    B = chi^2 / (S^2 t) + p ln(n / t),

and the words for its differences are those of Kass and Raftery (J. Am. Stat. Assoc. 90, 773
(1995)). It needs no model to be a special case of another.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import dataclass, field
import multiprocessing
import os
from pathlib import Path

import numpy as np

from . import review
from .beside import CrystalPattern
from .script import Job

WORDS = ((2, "as good"), (6, "somewhat worse"), (10, "worse"), (np.inf, "much worse"))
PARTS = 40                               # of the data, to see where two models differ


@dataclass
class Fitted:
    """One model after its refinement."""
    name: str
    path: str
    data: str = ""
    failed: str = ""                     # why there is no result
    parameters: int = 0
    converged: bool = False
    shift: float = 0.0
    figures: dict = field(default_factory=dict)      # Rwp and S, or R1, wR2 and S
    doubts: list = field(default_factory=list)
    written: str = ""
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    sigma: np.ndarray | None = None
    weights: np.ndarray | None = None
    misfit: np.ndarray | None = None                 # y - calculated
    parts: list = field(default_factory=list)        # (name, unit, first, last) of each pattern
    chi2: float = np.nan
    worse: float = np.nan                # the criterion above that of the best
    said: str = ""


# One refinement ---------------------------------------------------------------------------
def names_of(paths):
    """A short name for each file: its stem, with the folder before it where stems repeat."""
    paths = [Path(p) for p in paths]
    stems = [p.stem for p in paths]
    names = [s if stems.count(s) == 1 else f"{p.resolve().parent.name}_{s}"
             for p, s in zip(paths, stems)]
    return [n if names.count(n) == 1 else f"{n}_{names[:k].count(n) + 1}"
            for k, n in enumerate(names)]


def with_data(doc, folder, data):
    """The same model with another file of data, for projects that have only one."""
    doc, path = copy.deepcopy(doc), str(Path(data).resolve())
    if "patterns" in doc:
        if len(doc["patterns"]) != 1 or "crystal" in doc["patterns"][0]:
            raise ValueError("--data is for projects with one pattern or one set of reflections")
        doc["patterns"][0]["file"] = path
    elif isinstance(doc.get("data"), dict):
        doc["data"]["file"] = path
    else:
        raise ValueError("--data is for projects with one pattern or one set of reflections")
    return doc


def _sampled(r, result, powder):
    """The data as they entered chi^2, and what is left of them."""
    if not powder:
        d = r.data
        w = r._weights(result.Ic)
        return (np.asarray(d.H, float), d.I, d.sigma, w, d.I - result.Ic,
                [("", "", 0, len(d.I))])
    parts, i0 = [], 0
    for pat in r.patterns:
        crystal = isinstance(pat, CrystalPattern)
        parts.append((pat.name, "" if crystal else pat.unit, i0, i0 + len(pat.x)))
        i0 += len(pat.x)
    x = np.concatenate([np.arange(len(p.x)) if isinstance(p, CrystalPattern) else p.x
                        for p in r.patterns])
    return x, r.y, r.sigma, r._weights(r.yc), r.y - r.yc, parts


def refine_one(task):
    """`task`: name, path, document, folder, cycles, output (or None), data."""
    name, path, doc, folder, cycles, output, data, plot = task
    out = Fitted(name, str(path), data)
    try:
        job = Job(doc, folder)
        result = job.refine(cycles)
        r = job.refinement
        out.x, out.y, out.sigma, out.weights, out.misfit, out.parts = _sampled(
            r, result, job.powder)
        out.shift = float(result.max_shift)
        # a combination that the data do not determine takes nothing from chi^2: it does not count,
        # and a fit that is at rest but for it is a result
        out.parameters = result.n_parameters - len(result.singular)
        out.converged = bool(result.converged or result.singular and out.shift < max(r.settled, .05))
        out.figures = {k: float(getattr(result, k)) for k in ("Rwp", "R1", "wR2")
                       if hasattr(result, k)} | {"S": float(result.goof)}
        structures = {ph.name: ph.structure for ph in r.phases if not ph.lebail} \
            if job.powder else {"": r.structure}
        out.doubts = [d for d in review.doubts_after(result, structures)
                      if not d.startswith(("the refinement has not converged", "S is "))]
        if output:
            if plot:
                out.written = job.write(output, True)[0]
            else:
                job.save(f"{output}.yaml")
                out.written = f"{output}.yaml"
    except (ValueError, KeyError, OSError, np.linalg.LinAlgError) as e:
        out.failed = " ".join(str(e.args[0] if e.args else e).split()) or type(e).__name__
    return out


def _alone():
    os.environ["RAYON_NUM_THREADS"] = "1"                 # the processes share the processors


def refine_all(tasks, processes, report=None):
    """All of them, in the order in which they were given."""
    out = []
    if processes < 2 or len(tasks) < 2:
        for t in tasks:
            out.append(refine_one(t))
            if report:
                report(out[-1])
        return out
    # new processes, not copies of this one: the threads of the compiled loops do not come along
    with ProcessPoolExecutor(min(processes, len(tasks)), multiprocessing.get_context("spawn"),
                             _alone) as pool:
        for fitted in pool.map(refine_one, tasks):
            out.append(fitted)
            if report:
                report(fitted)
    return out


# A range for all --------------------------------------------------------------------------
def common_range(docs, folders):
    """Give all powder projects the same `limits` and `exclude`, pattern by pattern, where they
    measure the same files: [(pattern, limits, exclude)] of what had to change."""
    if not all("patterns" in d for d in docs):
        return []
    count = {len(d["patterns"]) for d in docs}
    if len(count) > 1:
        return []
    changed = []
    for i in range(count.pop()):
        blocks = [d["patterns"][i] for d in docs]
        files = {(str((Path(f) / str(b.get("file"))).resolve()), b.get("bank"))
                 for b, f in zip(blocks, folders)}
        if len(files) > 1 or any("crystal" in b for b in blocks):
            continue
        limits = {tuple(b.get("limits") or (-np.inf, np.inf)) for b in blocks}
        exclude = {tuple(sorted(tuple(map(float, e)) for e in b.get("exclude") or []))
                   for b in blocks}
        if len(limits) == 1 and len(exclude) == 1:
            continue
        low, high = max(v[0] for v in limits), min(v[1] for v in limits)
        if low >= high:
            raise ValueError(f"pattern {blocks[0].get('name', i + 1)}: the limits of the models have no "
                             "range in common")
        left = sorted({e for some in exclude for e in some})
        for b in blocks:
            if np.isfinite(low) or np.isfinite(high):
                b["limits"] = [float(low) if np.isfinite(low) else -1e9,
                               float(high) if np.isfinite(high) else 1e9]
            if left:
                b["exclude"] = [list(e) for e in left]
        changed.append((blocks[0].get("name", str(i + 1)), blocks[0].get("limits"), left))
    return changed


# The comparison ---------------------------------------------------------------------------
def runs(misfit, parts):
    """t = 1 + 2 (r1 + r2 + ..) of the weighted misfit: how many points say the same thing. The sum
    ends where the correlations have died away, at 5 t."""
    n, spectrum = len(misfit), 0
    longest = max(b - a for a, b in parts)
    size = 2 ** int(np.ceil(np.log2(2 * longest)))
    for a, b in parts:                                    # not across the gap between two patterns
        spectrum = spectrum + abs(np.fft.rfft(misfit[a:b], size)) ** 2
    r = np.fft.irfft(spectrum, size)[:max(longest // 4, 1)]
    if not r[0] > 0:
        return 1.0
    t = 2 * np.cumsum(r / r[0]) - 1
    ends = np.flatnonzero(np.arange(len(t)) >= 5 * t)
    return float(np.clip(t[ends[0] if len(ends) else -1], 1.0, max(n / 10, 1)))


def same_data(models):
    """Whether chi^2 of these can be compared: the same points with the same values and errors."""
    a = models[0]
    return all(m.x.shape == a.x.shape and np.allclose(m.x, a.x, atol=1e-6, rtol=1e-9)
               and np.allclose(m.y, a.y, rtol=1e-6, atol=1e-6 * abs(a.y).max())
               and np.allclose(m.sigma, a.sigma, rtol=1e-6) for m in models[1:])


@dataclass
class Ranking:
    models: list                         # the best first; those without a result last
    comparable: bool
    unit: float = 1.0                    # S^2 t: what a useless parameter takes from chi^2
    runs: float = 1.0
    points: int = 0
    best: Fitted | None = None

    def gain(self, small, large):
        """What the additional parameters of `large` take from chi^2, each, where a useless one
        takes 1."""
        return (small.chi2 - large.chi2) / self.unit / (large.parameters - small.parameters)

    def where(self, a, b, most=3):
        """The parts of the data where b is worse than a: ([(name, unit, from, to, share)], the
        number of parts that hold half of it). Shares are of the sum of all that speaks for a."""
        d = a.weights * (b.misfit**2 - a.misfit**2)
        rows = []
        for name, unit, i, j in a.parts:
            if not unit:
                continue
            for part in np.array_split(np.arange(i, j), max(1, round(PARTS * (j - i) / len(d)))):
                if len(part):
                    rows.append((name, unit, a.x[part[0]], a.x[part[-1]], d[part].sum()))
        rows = sorted((r for r in rows if r[-1] > 0), key=lambda r: -r[-1])
        total = sum(r[-1] for r in rows)
        if not total:
            return [], 0
        half = int(np.searchsorted(np.cumsum([r[-1] for r in rows]) / total, .5)) + 1
        return [(*r[:-1], r[-1] / total) for r in rows[:most]], half


def rank(models):
    """Order models that were refined against the same data."""
    done = [m for m in models if not m.failed]
    failed = [m for m in models if m.failed]
    if not done:
        return Ranking(failed, False)
    if not same_data(done):
        for m in done:
            m.chi2 = float((m.weights * m.misfit**2).sum())
        return Ranking(sorted(done, key=lambda m: m.figures["S"]) + failed, False)
    # weights that depend on the model would favour the one with the smaller weights
    weights = np.median([m.weights for m in done], axis=0)
    for m in done:
        m.weights = weights
        m.chi2 = float((weights * m.misfit**2).sum())
    n = len(weights)
    trusted = [m for m in done if m.converged] or done
    full = min(trusted, key=lambda m: m.chi2)
    S2 = full.chi2 / max(n - full.parameters, 1)
    edges = [(i, j) for _, unit, i, j in full.parts if unit]
    t = runs(np.sqrt(weights) * full.misfit, edges) if edges else 1.0
    unit = max(S2, 1e-300) * t
    for m in done:
        m.worse = m.chi2 / unit + m.parameters * np.log(n / t)
    best = min(trusted, key=lambda m: m.worse)
    zero = best.worse
    for m in done:
        m.worse -= zero
        m.said = "the best" if m is best else "not converged" if not m.converged else \
            next(word for least, word in WORDS if m.worse < least)
    done.sort(key=lambda m: (not m.converged and m.worse < 0, m.worse))
    return Ranking(done + failed, True, unit, t, n, best)
