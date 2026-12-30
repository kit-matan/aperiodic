"""Drawings of the groups between two structures: the family tree with the atoms on their places,
as Baernighausen draws it, and the graph of all groups."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction

import numpy as np

from .transform import axes_name

INK, SOFT, STRONG = "#1a1a1a", "#777777", "#1f4e9c"
BOX, GAP = (0.92, 1.12), 0.14            # inches: one atom, and between two
DOWN, LEFT = 0.8, 2.6                   # between two groups, and for their symbols


def number(x):
    """A coordinate: as a fraction if it is a simple one."""
    f = Fraction(round(float(x) * 24), 24)
    return str(f) if abs(float(x) - float(f)) < 2e-5 else f"{x:.4g}"


def triple(v):
    return ", ".join(number(x) for x in v)


def symbol(text):
    """A space-group or point-group symbol for matplotlib: overlined numbers and screw axes."""
    out, i, axes = "", 0, "12346"
    while i < len(text):
        c = text[i]
        if c == "-" and i + 1 < len(text):
            out += r"\bar{" + text[i + 1] + "}"
            i += 2
            continue
        if out and c in axes[1:] and i + 1 < len(text) and text[i + 1] in "12345" \
                and int(text[i + 1]) < int(c) and text[0].isupper() and "/" not in text[i:i + 2]:
            out += c + "_{" + text[i + 1] + "}"
            i += 2
            continue
        out += c if not c.isalpha() else r"\mathit{" + c + "}"
        i += 1
    return f"$\\mathregular{{{out}}}$"


def step_text(upper, lower):
    kind, index = upper.step(lower)
    P = np.linalg.solve(upper.P, lower.P)
    p = np.linalg.solve(upper.P, lower.origin - upper.origin)
    p = np.where(abs(p - np.round(p * 24) / 24) < 2e-5, np.round(p * 24) / 24, p) + 0.0
    return f"{kind}{index}", axes_name(P), p


def _figure(width, height):
    try:
        from matplotlib.figure import Figure
    except ImportError as e:
        raise ValueError("drawings need matplotlib") from e
    fig = Figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(-height, 0))
    ax.axis("off")
    return fig, ax


def _step(ax, x, y0, y1, upper, lower):
    name, axes, p = step_text(upper, lower)
    ax.annotate("", (x, y1), (x, y0), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1,
                                                  "shrinkA": 0, "shrinkB": 0})
    middle = (y0 + y1) / 2
    ax.text(x - .08, middle, name, ha="right", va="center", fontsize=9, color=INK)
    lines = [axes] if axes != "a,b,c" else []
    if abs(p).max() > 1e-6:
        lines.append(triple(p))
    ax.text(x + .08, middle, "\n".join(lines), ha="left", va="center", fontsize=8, color=INK)


def draw_tree(path, tree, chain):
    """The groups of the chain from top to bottom with the step between them (t or k and the index,
    the new axes and their origin in the axes above), and beside each group the atoms:
    multiplicity, letter, site symmetry and coordinates, without distortion except in the last."""
    rows = [tree.sites_of(g) for g in chain]
    widest = max(len(r) for r in rows)
    width = LEFT + widest * (BOX[0] + GAP) + .2
    height = len(chain) * BOX[1] + (len(chain) - 1) * DOWN + .4
    fig, ax = _figure(width, height)
    place = {}
    for n, sites in enumerate(rows):                       # the last row evenly, others above
        for k, s in enumerate(sites):
            place[n, k] = LEFT + (k + .5) * (BOX[0] + GAP)
    for n in range(len(rows) - 2, -1, -1):
        middle = [np.mean([place[n + 1, m] for m, low in enumerate(rows[n + 1])
                           if set(low.labels) <= set(s.labels)]) for s in rows[n]]
        order = np.argsort(middle)
        at = -np.inf
        for k in order:
            at = max(at + BOX[0] + GAP, middle[k])
            place[n, k] = at
        over = max(place[n, k] for k in order) + BOX[0] / 2 - (width - .1)
        if over > 0:
            for k in order:
                place[n, k] -= over
    top = [-.2 - n * (BOX[1] + DOWN) for n in range(len(chain))]
    for n, (g, sites) in enumerate(zip(chain, rows)):
        y, last = top[n], n == len(chain) - 1
        ax.text(LEFT / 2 - .35, y - BOX[1] / 2 + .1, symbol(g.symbol), ha="center", va="center",
                fontsize=14, color=INK)
        ax.text(LEFT / 2 - .35, y - BOX[1] / 2 - .14, f"No. {g.number}", ha="center", va="center",
                fontsize=8, color=SOFT)
        if not last:
            _step(ax, LEFT / 2 - .35, y - BOX[1] / 2 - .27, top[n + 1] - BOX[1] / 2 + .27, g,
                  chain[n + 1])
        for k, s in enumerate(sites):
            x = place[n, k]
            ax.add_patch(_box(x - BOX[0] / 2, y - BOX[1]))
            names = ", ".join(s.labels) if n else s.parent
            lines = [names if len(names) < 14 else names[:11] + "...",
                     f"{s.multiplicity}{s.letter}  {symbol(s.symmetry)}",
                     *[number(v) for v in (s.moved if last else s.x)]]
            for i, line in enumerate(lines):
                ax.text(x, y - .13 - .205 * i, line, ha="center", va="center", fontsize=8,
                        color=INK, weight="bold" if i == 0 else "normal")
            if last:
                continue
            for m, low in enumerate(rows[n + 1]):
                if set(low.labels) <= set(s.labels):
                    ax.plot([x, place[n + 1, m]], [y - BOX[1], top[n + 1]], color=SOFT, lw=.8)
    fig.savefig(path, dpi=200)


def _box(x, y):
    from matplotlib.patches import Rectangle
    return Rectangle((x, y), *BOX, fill=False, ec=SOFT, lw=.8)


def draw_graph(path, graph, chain=(), share=None):
    """All groups, those with the smallest index on top; those that the symmetry of the subgroup
    makes equal stand as one with their number."""
    classes = [c[0] for c in graph.classes]
    of = {g: graph.classes[n][0] for g, n in graph.class_of.items()}
    levels = defaultdict(list)
    for g in classes:
        levels[g.index].append(g)
    widest = max(len(v) for v in levels.values())
    width, height = max(3.2, 1.25 * widest + 1.1), 1.05 * len(levels) - .15
    if width > 60:
        raise ValueError(f"{len(classes)} groups are too many for a drawing")
    fig, ax = _figure(width, height)
    links = {(g, of[h]) for g in classes for h in g.below}
    # neighbours beside each other: a few sweeps to the mean of the linked ones
    column = {g: (k + .5) / len(v) for v in levels.values() for k, g in enumerate(v)}
    joined = defaultdict(list)
    for g, h in links:
        joined[g].append(h)
        joined[h].append(g)
    for _ in range(12):
        for v in levels.values():
            v.sort(key=lambda g: np.mean([column[h] for h in joined[g]] or [column[g]]))
            for k, g in enumerate(v):
                column[g] = (k + .5) / len(v)
    row = {index: -.4 - 1.05 * k for k, index in enumerate(sorted(levels))}
    at = {g: (.9 + column[g] * (width - 1.0), row[g.index]) for g in classes}
    way = {(of[a], of[b]) for a, b in zip(chain, chain[1:])}
    for g, h in links:
        (x0, y0), (x1, y1), strong = at[g], at[h], (g, h) in way
        ax.plot([x0, x1], [y0 - .2, y1 + .2], color=STRONG if strong else SOFT,
                lw=2 if strong else .8, zorder=1)
    for index, y in row.items():
        ax.text(.12, y, str(index), va="center", fontsize=9, color=SOFT)
    ax.text(.12, -.13, "index", va="center", fontsize=8, color=SOFT)
    for g in classes:
        x, y = at[g]
        text = symbol(g.symbol) + (f" ×{g.alike}" if g.alike > 1 else "")
        ax.text(x, y + (.06 if share else 0), text, ha="center", va="center", fontsize=10,
                color=INK)
        if share:
            ax.text(x, y - .12, f"{100 * share(g):.0f} %", ha="center", va="center", fontsize=7.5,
                    color=SOFT)
    fig.savefig(path, dpi=200)
