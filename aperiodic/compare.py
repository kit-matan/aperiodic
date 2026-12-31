"""Many patterns beside each other, and how far the parameters of one fit hang together."""
from __future__ import annotations

import re

import numpy as np

from .beside import powders
from .figures import across
from .project import PowderProject, Project
from .readers import read

POINTS = 1600                        # of each curve: about as many as a screen shows
WHAT = ("observed", "calculated", "difference")
AXES = ("own", "d", "Q")


def natural(name):
    """What to sort names by, so that 9K comes before 10K."""
    return [(0, float(part), "") if part[:1].isdigit() else (1, 0.0, part.lower())
            for part in re.findall(r"\d+(?:\.\d+)?|\D+", str(name))]


def curves(path, what="observed", axis="own", wavelength=None):
    """[(name, x, y, name of the axis)] of the patterns of a powder project or a file of data.

    A file does not say its wavelength: without one it can only be shown as it was measured."""
    if what not in WHAT or axis not in AXES:
        raise ValueError(f"choose of {', '.join(WHAT)} and of {', '.join(AXES)}")
    if path.suffix.lower() in (".yaml", ".yml"):
        project = Project.load(path)
        if not isinstance(project, PowderProject):
            raise ValueError(f"{path.name}: not a powder project")
        if what != "observed" and not project.phases:
            raise ValueError(f"{path.name}: without a phase only what was observed can be shown")
        if what == "observed":
            patterns = powders(project.patterns())
            ys = [pat.y for pat in patterns]
        else:
            r = project.refinement()
            patterns, yc = r.patterns, r.calculate()[0]
            ys = np.split(yc, np.cumsum([len(pat.x) for pat in patterns])[:-1])
            kept = powders(patterns)
            patterns, ys = kept, [y for pat, y in zip(patterns, ys) if pat in kept]
            if what == "difference":
                ys = [pat.y - y for pat, y in zip(patterns, ys)]
        out = []
        for k, (pat, y) in enumerate(zip(patterns, ys)):
            move, label = across(pat, axis)
            name = path.stem if len(patterns) == 1 else \
                f"{path.stem} {getattr(pat, 'name', None) or k + 1}"
            out.append((name, move(pat.x), np.asarray(y, float), label))
        return out
    if what != "observed":
        raise ValueError(f"{path.name} holds no fit: only what was observed can be shown")
    x, y = read(path)[:2]
    label = "as measured"
    if axis != "own":
        if not wavelength or wavelength <= 0:
            raise ValueError(f"{path.name}: give the wavelength, for d or Q")
        x = np.asarray(x, float)
        if x.max() > 180:
            raise ValueError(f"{path.name}: its positions are no angles; make a project for it")
        on = x > 0
        Q = 4 * np.pi * np.sin(np.radians(x[on] / 2)) / wavelength
        x, y = (Q if axis == "Q" else 2 * np.pi / Q), np.asarray(y, float)[on]
        label = "Q (1/Å)" if axis == "Q" else "d (Å)"
    return [(path.name, np.asarray(x, float), np.asarray(y, float), label)]


def beside(patterns, limits=None, most=POINTS):
    """(grid, rows): curves [(x, y)] on the same points, for drawing. Where a curve has more
    points than the grid each row holds the highest within a step, so that no peak is lost; it is
    nan where the curve has no data."""
    low = min(np.min(x) for x, _ in patterns)
    high = max(np.max(x) for x, _ in patterns)
    if limits is not None:
        a, b = sorted(map(float, limits))
        low, high = max(low, a), min(high, b)
    inside = max(int(((x >= low) & (x <= high)).sum()) for x, _ in patterns)
    if inside < 2 or not high > low:
        raise ValueError(f"there are no points between {low:g} and {high:g}")
    n = min(most, inside)
    grid = np.linspace(low, high, n)
    step = grid[1] - grid[0]
    rows = np.full((len(patterns), n), np.nan)
    for row, (x, y) in zip(rows, patterns):
        order = np.argsort(x, kind="stable")
        x, y = np.asarray(x, float)[order], np.asarray(y, float)[order]
        if len(x) < 2:
            continue
        after = np.clip(np.searchsorted(x, grid), 1, len(x) - 1)
        usual = np.median(np.diff(x))
        near = np.diff(x)[after - 1] <= 6 * max(usual, 1e-12)
        # the steps of times of flight and of d grow along the pattern
        near |= np.diff(x)[after - 1] <= 3 * np.diff(x)[np.clip(after - 2, 0, len(x) - 2)]
        covered = near & (grid >= x[0] - step / 2) & (grid <= x[-1] + step / 2)
        row[covered] = np.interp(grid[covered], x, y)
        here = (x >= low - step / 2) & (x < high + step / 2)
        at = np.floor((x[here] - low) / step + 0.5).astype(int)
        top = np.full(n, -np.inf)
        np.maximum.at(top, np.clip(at, 0, n - 1), y[here])
        several = np.bincount(np.clip(at, 0, n - 1), minlength=n) > 1
        row[several] = top[several]
    return grid, rows


def correlations(r):
    """(names, matrix, undetermined): the correlations of what is refined, at the parameters as
    they are, and the combinations of parameters that the data do not determine at all."""
    free = r.constraints()[1]
    if not free:
        raise ValueError("nothing is refined")
    result = r.evaluate()
    names = list(r.names)
    at = [names.index(name) for name in free]
    V = r.covariance[np.ix_(at, at)]
    esd = np.sqrt(np.clip(np.diag(V), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        matrix = np.where(np.outer(esd, esd) > 0, V / np.outer(esd, esd), 0.0)
    np.fill_diagonal(matrix, 1.0)
    return list(free), np.clip(matrix, -1, 1), [list(s) for s in result.singular]


def strongest(names, matrix, least=0.5, most=30):
    """[(name, name, correlation)] of the pairs that hang together most."""
    i, j = np.triu_indices(len(names), 1)
    size = abs(matrix[i, j])
    order = [k for k in np.argsort(-size, kind="stable")[:most] if size[k] >= least]
    return [(names[i[k]], names[j[k]], float(matrix[i[k], j[k]])) for k in order]
