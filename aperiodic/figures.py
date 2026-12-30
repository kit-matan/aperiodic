"""The drawing of a powder fit for a publication, by a style that can be kept in a file, and the
same drawing as input of other plotting programs."""
from __future__ import annotations

import csv
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .calibration import position

STYLE = {
    "size": [7.0, 5.0],              # inches
    "text": 10.0,                    # points
    "font": None,
    "title": None,
    "xlabel": None,                  # by the axis
    "ylabel": None,
    "axis": "own",                   # own (as measured), d or Q
    "intensity": "linear",           # linear, sqrt or log
    "limits": None,                  # of the horizontal axis, in its units
    "heights": None,                 # of the vertical axis
    "magnify": [],                   # [[from, times], ...]
    "difference": "curve",           # curve, weighted (a panel with (obs-calc)/sigma), both, none
    "background": True,
    "difference_at": None,           # where its zero lies, in shares of the highest point
    "ticks_at": None,                # where the first row of reflections lies, likewise
    "row": 0.04,                     # from one row to the next
    "legend": ["observed", "calculated", "background", "difference", "phases"],
    "place": None,                   # of the legend: upper right, but outside if it is magnified
    "labels": {"observed": "observed", "calculated": "calculated", "background": "background",
               "difference": "difference"},      # and a label for each phase
    "colors": {"observed": "black", "calculated": "#d62728", "background": "#2ca02c",
               "difference": "#1f77b4"},         # and a colour for each phase
    "symbol": "+",                   # + x o . s d ^ v
    "symbol_size": 4.0,              # points
    "symbol_width": 0.6,
    "line": 1.0,                     # width of the curves, points
    "tick": 1.0,                     # width of the marks of the reflections
    "tick_length": 7.0,
    "dpi": 400,
}
CHOICES = {"axis": ("own", "d", "Q"), "intensity": ("linear", "sqrt", "log"),
           "difference": ("curve", "weighted", "both", "none"),
           "symbol": ("+", "x", "o", ".", "s", "d", "^", "v"),
           "place": ("upper right", "upper left", "upper center", "center right", "center left",
                     "lower left", "lower right", "outside")}
PHASES = ("#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22")
PICTURES = (".png", ".pdf", ".svg", ".tif", ".tiff", ".eps")
OTHERS = (".csv", ".agr", ".itx")


def style_of(given=None):
    """The whole style, from the keys that differ from the usual ones."""
    out = deepcopy(STYLE)
    for key, value in (given or {}).items():
        if key not in out:
            raise ValueError(f"style: unknown key '{key}' ({', '.join(out)})")
        if key in ("labels", "colors"):
            if not isinstance(value, dict):
                raise ValueError(f"style: '{key}' holds one for each curve or phase")
            out[key].update(value)
        elif value is not None:
            if key in CHOICES and value not in CHOICES[key]:
                raise ValueError(f"style: '{key}' is one of {' '.join(CHOICES[key])}")
            out[key] = value
    for key in ("size", "text", "symbol_size", "symbol_width", "line", "tick", "tick_length",
                "dpi", "row"):
        if not np.all(np.asarray(out[key], float) > 0):
            raise ValueError(f"style: '{key}' must be positive")
    regions = [tuple(map(float, r)) for r in out["magnify"]]
    if any(f <= 0 for _, f in regions):
        raise ValueError("style: a magnification is more than zero")
    out["magnify"] = sorted(regions)
    if isinstance(out["legend"], str) or out["legend"] is True:
        raise ValueError("style: 'legend' is a list of curves, and 'phases'; [] for none")
    out["legend"] = list(out["legend"] or [])
    return out


@dataclass
class Curve:
    name: str
    label: str
    x: np.ndarray
    y: np.ndarray
    color: str
    symbols: bool = False            # points in place of a line


@dataclass
class Drawing:
    """What is to be seen, already in the units of the axes."""
    curves: list
    ticks: list                      # Curves whose points are the marks of a phase
    xlabel: str
    ylabel: str
    limits: tuple
    heights: tuple
    regions: list                    # (from, to, times) of the magnified ones
    weighted: Curve | None
    columns: dict = field(default_factory=dict)      # as measured, for tables

    def __getitem__(self, name):
        return next(c for c in self.curves if c.name == name)


def across(pat, axis):
    """The function from the pattern's own positions to those of the axis, and its label."""
    if axis == "own":
        return (lambda x: np.asarray(x, float)), pat.across
    if pat.signed:
        raise ValueError("distances have no other axis")
    lo, hi = pat.x[0], pat.x[-1]
    if pat.unit == "us":
        d = np.geomspace(0.05, 100, 40001)
    else:
        d = pat.wavelength[0] / 2 / np.sin(np.radians(np.linspace(
            max(lo - 2, 0.02), min(hi + 2, 179.9), 20001)) / 2)
    seen = position(pat, d)
    order = np.argsort(seen, kind="stable")
    order = order[np.isfinite(seen[order])]

    def spacing(x):
        return np.interp(x, seen[order], d[order])
    if axis == "d":
        return spacing, "d (Å)"
    return (lambda x: 2 * np.pi / spacing(x)), "Q (1/Å)"


def _broken(x, times, *columns):
    """The columns with a gap where points were left out, and where the magnification changes."""
    if len(x) < 4:
        return x, *columns
    step = np.diff(x)
    near = np.minimum(np.r_[step[1:], step[-1]], np.r_[step[0], step[:-1]])
    at = np.flatnonzero((step > 6 * near) | (np.diff(times) != 0)) + 1
    return tuple(np.insert(np.asarray(c, float), at, np.nan) for c in (x, *columns))


def drawing(r, i, yc, style):
    """The Drawing of pattern i of a powder refinement, whose calculated points are yc."""
    pat, b = r.patterns[i], r.patterns[i].background_curve()
    phases = [] if pat.signed else r.phases_in(pat)
    known = {"observed", "calculated", "background", "difference", *(ph.name for ph in r.phases)}
    for key in "labels", "colors":
        if set(style[key]) - known:
            raise ValueError(f"style: '{key}' names {', '.join(sorted(set(style[key]) - known))}; "
                             f"there are {', '.join(sorted(known))}")
    if set(style["legend"]) - known - {"phases"}:
        raise ValueError("style: 'legend' takes " + ", ".join(sorted(known | {"phases"})))
    if pat.signed and style["intensity"] != "linear":
        raise ValueError("style: what can be negative has a linear scale")
    turn, xlabel = across(pat, style["axis"])
    x, yo, yb = turn(pat.x), pat.y, b
    columns = {"x": x, "observed": yo, "calculated": yc, "background": yb,
               "difference": yo - yc, "sigma": pat.sigma, "weighted": (yo - yc) / pat.sigma}
    places = {}
    for ph in phases:
        t = r.reflection_table(i, ph, yc, esd=False)
        places[ph.name] = np.unique(turn(t["position"]))
    order = np.argsort(x, kind="stable")
    x, yo, yc, yb, off = (v[order] for v in (x, yo, yc, yb, columns["weighted"]))
    lo, hi = sorted(style["limits"]) if style["limits"] else (x[0], x[-1])
    inside = (x >= lo) & (x <= hi)
    if inside.sum() < 2:
        raise ValueError(f"style: no points between {lo:g} and {hi:g}")
    x, yo, yc, yb, off = (v[inside] for v in (x, yo, yc, yb, off))
    if style["intensity"] == "sqrt":
        yo, yc, yb = (np.sqrt(np.maximum(v, 0)) for v in (yo, yc, yb))
    elif style["intensity"] == "log":
        least = max(yc.min(), 1e-6 * yc.max()) / 10
        yo, yc, yb = (np.log10(np.maximum(v, least)) for v in (yo, yc, yb))
    regions = [(max(a, lo), min(z, hi), f) for (a, f), z in zip(
        style["magnify"], [*(a for a, _ in style["magnify"][1:]), np.inf]) if a < hi and z > lo]
    if regions and style["intensity"] == "log":
        raise ValueError("style: a logarithmic scale is not magnified")
    times = np.ones(len(x))
    for a, z, f in regions:
        times[(x >= a) & (x <= z)] = f
    yo, yc, yb = yo * times, yc * times, yb * times

    top, low = max(yo.max(), yc.max()), min(yo.min(), yc.min())
    span = (top - low) or 1.0
    rows = low - (style["row"] + 0.01) * span if style["ticks_at"] is None else \
        style["ticks_at"] * top
    ticks = [Curve(ph.name, style["labels"].get(ph.name, ph.name), t[(t >= lo) & (t <= hi)],
                   np.full(((t >= lo) & (t <= hi)).sum(), rows - k * style["row"] * span),
                   style["colors"].get(ph.name, PHASES[k % len(PHASES)]))
             for k, (ph, t) in enumerate(zip(phases, places.values()))]
    bottom = rows - len(phases) * style["row"] * span if phases else low - 0.02 * span
    diff, label, color = yo - yc, style["labels"], style["colors"]
    gx, gc, gb, gd, gw = _broken(x, times, yc, yb, diff, off)
    curves = [Curve("observed", label["observed"], x, yo, color["observed"], True)]
    if style["background"] and (yb.any() or not pat.signed):
        curves.append(Curve("background", label["background"], gx, gb, color["background"]))
    curves.append(Curve("calculated", label["calculated"], gx, gc, color["calculated"]))
    if style["difference"] in ("curve", "both"):
        at = bottom - diff.max() if style["difference_at"] is None else \
            style["difference_at"] * top
        curves.append(Curve("difference", label["difference"], gx, gd + at, color["difference"]))
        bottom = at + diff.min()
    heights = tuple(style["heights"] or (bottom - 0.03 * span, top + (0.12 if regions else 0.04)
                                         * span))
    ylabel = {"linear": "{}", "sqrt": "square root of the {}", "log": "log10 of the {}"}[
        style["intensity"]].format(pat.upward)
    weighted = Curve("weighted", "(obs - calc)/σ", gx, gw, color["difference"]) \
        if style["difference"] in ("weighted", "both") else None
    columns.update({f"{name} reflections": t for name, t in places.items()})
    return Drawing(curves, ticks, style["xlabel"] or xlabel, style["ylabel"] or ylabel,
                   (lo, hi), heights, regions, weighted, columns)


def _in_legend(name, style, phases):
    return name in style["legend"] or name in phases and "phases" in style["legend"]


def picture(path, drawing, style):
    try:
        import matplotlib
        from matplotlib.figure import Figure
    except ImportError as e:
        raise ValueError("drawings need matplotlib") from e
    s = style
    settings = {"font.size": s["text"], "axes.titlesize": s["text"], "axes.labelsize": s["text"],
                "legend.fontsize": 0.9 * s["text"], "xtick.labelsize": 0.9 * s["text"],
                "ytick.labelsize": 0.9 * s["text"], "pdf.fonttype": 42, "svg.fonttype": "none"}
    if s["font"]:
        settings["font.family"] = [s["font"], *matplotlib.rcParams["font.family"]]
    with matplotlib.rc_context(settings):
        fig = Figure(figsize=s["size"], layout="constrained")
        fig.get_layout_engine().set(hspace=0.02)
        if drawing.weighted is None:
            ax = below = fig.add_subplot()
        else:
            ax, below = fig.subplots(2, 1, sharex=True, height_ratios=(4, 1))
        width = max(0.6, 0.08 * s["text"])
        for c in drawing.curves:
            shown = c.label if _in_legend(c.name, s, ()) else "_"
            if c.symbols:
                filled = s["symbol"] not in "+x."
                ax.plot(c.x, c.y, ls="none", marker=s["symbol"], ms=s["symbol_size"],
                        mew=s["symbol_width"], color=c.color, label=shown, zorder=2,
                        **({"mfc": "none"} if filled else {}))
            else:
                ax.plot(c.x, c.y, color=c.color, lw=s["line"], label=shown, zorder=3)
        names = [t.name for t in drawing.ticks]
        for t in drawing.ticks:
            ax.plot(t.x, t.y, "|", color=t.color, ms=s["tick_length"], mew=s["tick"],
                    label=t.label if _in_legend(t.name, s, names) else "_")
        for a, _, f in drawing.regions:
            if a > drawing.limits[0]:
                ax.axvline(a, color="0.4", lw=width, ls=(0, (4, 3)), zorder=1)
            ax.annotate(f"×{f:g}", (a, 1), xycoords=("data", "axes fraction"),
                        xytext=(0.4 * s["text"], -0.4 * s["text"]), textcoords="offset points",
                        va="top")
        ax.set(ylabel=drawing.ylabel, xlim=drawing.limits, ylim=drawing.heights)
        if s["title"]:
            ax.set_title(s["title"], loc="left")
        if drawing.weighted is not None:
            w = drawing.weighted
            below.axhline(0, color="0.6", lw=0.8 * width)
            below.plot(w.x, w.y, color=w.color, lw=s["line"])
            below.set_ylabel(w.label)
        below.set_xlabel(drawing.xlabel)
        for each in {ax, below}:
            each.tick_params(direction="in", top=True, right=True, width=width)
            for spine in each.spines.values():
                spine.set_linewidth(width)
        if s["legend"]:
            place = s["place"] or ("outside" if drawing.regions else "upper right")
            if place == "outside":
                fig.legend(loc="outside upper center", ncols=4, frameon=False)
            else:
                ax.legend(loc=place, frameon=False)
        small = {"pil_kwargs": {"compression": "tiff_lzw"}} if Path(path).suffix.lower() in (
            ".tif", ".tiff") else {}
        fig.savefig(path, dpi=s["dpi"], **small)


def table(path, drawing):
    """Comma-separated columns, unshifted and unmagnified."""
    names = list(drawing.columns)
    longest = max(len(c) for c in drawing.columns.values())
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow([drawing.xlabel, *names[1:]])
        for k in range(longest):
            out.writerow([f"{c[k]:.8g}" if k < len(c) else "" for c in drawing.columns.values()])


def _rgb(color):
    from matplotlib.colors import to_rgb
    return tuple(int(round(255 * v)) for v in to_rgb(color))


def _nice(lo, hi, most=7):
    """A round step for about so many marks on an axis."""
    raw = (hi - lo) / most
    power = 10.0 ** np.floor(np.log10(raw))
    return next(k * power for k in (1, 2, 5, 10) if k * power >= raw)


def _plain(text):
    """Without what only this program understands: mathematics of LaTeX."""
    for a, b in (("$", ""), ("\\rm", ""), ("\\alpha", "α"), ("\\beta", "β"), ("\\gamma", "γ"),
                 ("\\theta", "θ"), ("_", ""), ("{", ""), ("}", "")):
        text = text.replace(a, b)
    return text


GREEK = {"α": "a", "β": "b", "γ": "g", "δ": "d", "θ": "q", "λ": "l", "σ": "s",
         "µ": "m", "μ": "m", "χ": "c", "π": "p"}
OF_GRACE = {"+": 8, "x": 9, "o": 1, ".": 1, "s": 2, "d": 3, "^": 4, "v": 6}
OF_IGOR = {"+": 0, "x": 1, "o": 8, ".": 19, "s": 5, "d": 7, "^": 6, "v": 22}


def _for_grace(text):
    out = _plain(text).replace("\\", "\\\\").replace('"', "'")
    out = "".join(f"\\x{GREEK[c]}\\f{{}}" if c in GREEK else c for c in out)
    out = out.replace("log10", "log\\s10\\N")
    return out.encode("latin-1", "replace").decode("latin-1")


def grace(path, drawing, style):
    """A project file of Grace (.agr), with the points, the curves and the style."""
    s, big = style, style["size"]
    all_curves = [*drawing.curves, *drawing.ticks]
    colors = list(dict.fromkeys(_rgb(c.color) for c in all_curves + (
        [drawing.weighted] if drawing.weighted else [])))
    number = {c: k + 2 for k, c in enumerate(colors)}
    wide, high = (big[0] / min(big), big[1] / min(big))
    char = s["text"] / 72 / min(big) / 0.0283
    out = ["# Grace project file", "@version 50122", f"@page size {72 * big[0]:.0f}, "
           f"{72 * big[1]:.0f}", '@map color 0 to (255, 255, 255), "white"',
           '@map color 1 to (0, 0, 0), "black"']
    out += [f'@map color {k} to ({", ".join(map(str, c))}), "color{k}"'
            for c, k in number.items()]
    left, right, split = 0.16 * wide, 0.97 * wide, 0.13 * high
    middle = split + (0.18 * high if drawing.weighted else 0)

    def frame(g, view, world, xlabel, ylabel, numbers):
        xs, ys = _nice(world[0], world[2]), _nice(world[1], world[3], 7 if g == 0 else 3)
        rows = [f"g{g} on", f"with g{g}", "world " + ", ".join(f"{v:.8g}" for v in world),
                "view " + ", ".join(f"{v:.5f}" for v in view)]
        for axis, step, label, on in (("xaxis", xs, xlabel, numbers), ("yaxis", ys, ylabel, True)):
            rows += [f"{axis} tick major {step:.8g}", f"{axis} tick minor ticks 1",
                     f"{axis} ticklabel {'on' if on else 'off'}",
                     f"{axis} ticklabel format general", f"{axis} ticklabel prec 7",
                     f"{axis} ticklabel char size {0.9 * char:.3f}",
                     f'{axis} label "{_for_grace(label) if on else ""}"',
                     f"{axis} label char size {char:.3f}"]
        return ["@" + row for row in rows]

    def as_set(g, k, c, symbol=None, legend=""):
        color = number[_rgb(c.color)]
        rows = [f"s{k} type xy", f"s{k} line color {color}",
                f'{f"s{k} legend"} "{_for_grace(legend)}"']
        if symbol:
            size = s["symbol_size"] / 72 / min(big) / 0.02
            rows += [f"s{k} line type 0", f"s{k} symbol {symbol}", f"s{k} symbol color {color}",
                     f"s{k} symbol size {size:.3f}",
                     f"s{k} symbol linewidth {max(0.5, s['symbol_width']):.1f}"]
        else:
            rows += [f"s{k} line type 1", f"s{k} line linewidth {s['line']:.1f}"]
        return ["@    " + row for row in rows]

    def points(g, k, x, y):
        good = np.isfinite(x) & np.isfinite(y)
        return [f"@target G{g}.S{k}", "@type xy",
                *(f"{a:.8g} {b:.8g}" for a, b in zip(x[good], y[good])), "&"]

    (x0, x1), (y0, y1) = drawing.limits, drawing.heights
    out += frame(0, (left, middle, right, 0.95 * high), (x0, y0, x1, y1), drawing.xlabel,
                 drawing.ylabel, drawing.weighted is None)
    top = 0.93 * high - (2 * s["text"] / 72 / min(big) if drawing.regions else 0)
    out.append(f"@    legend {right - 0.27 * wide:.4f}, {top:.4f}")
    out += [f"@    legend char size {0.9 * char:.3f}", "@    legend box linestyle 0",
            "@    legend " + ("on" if s["legend"] else "off")]
    data, names = [], [t.name for t in drawing.ticks]
    for k, c in enumerate(drawing.curves):
        out += as_set(0, k, c, OF_GRACE[s["symbol"]] if c.symbols else None,
                      c.label if _in_legend(c.name, s, ()) else "")
        data += points(0, k, c.x, c.y)
    for k, t in enumerate(drawing.ticks, len(drawing.curves)):
        # a mark is the letter |
        color = number[_rgb(t.color)]
        out += [f"@    s{k} type xy", f"@    s{k} line type 0", f"@    s{k} symbol 11",
                f"@    s{k} symbol char 124", f"@    s{k} symbol color {color}",
                f"@    s{k} symbol size {s['tick_length'] / 72 / min(big) / 0.02:.3f}",
                f"@    s{k} symbol linewidth {s['tick']:.1f}",
                f'@    s{k} legend "{_for_grace(t.label if _in_legend(t.name, s, names) else "")}"']
        data += points(0, k, t.x, t.y)
    for a, _, f in drawing.regions:
        if a > x0:
            out += ["@with line", "@    line on", "@    line loctype world", "@    line g0",
                    f"@    line {a:.8g}, {y0:.8g}, {a:.8g}, {y1:.8g}", "@    line linestyle 3",
                    "@    line color 1", "@line def"]
        out += ["@with string", "@    string on", "@    string loctype world", "@    string g0",
                f"@    string {a + 0.01 * (x1 - x0):.8g}, {y1 - 0.06 * (y1 - y0):.8g}",
                "@    string just 0", f"@    string char size {char:.3f}", "@    string color 1",
                f'@    string def "{_for_grace(f"×{f:g}")}"']
    if s["title"]:
        out += ["@with g0", f'@    title "{_for_grace(s["title"])}"',
                f"@    title size {char:.3f}"]
    if drawing.weighted:
        w = drawing.weighted
        most = 1.05 * np.nanmax(abs(w.y)) or 1.0
        out += frame(1, (left, split, right, middle), (x0, -most, x1, most), drawing.xlabel,
                     w.label, True)
        out += ["@    legend off", *as_set(1, 0, w)]
        data += points(1, 0, w.x, w.y)
    Path(path).write_text("\n".join(out + data) + "\n", encoding="latin-1")


def igor(path, drawing, style):
    """Waves and the commands that draw them, a text file of Igor Pro (.itx)."""
    s, out = style, ["IGOR"]

    def waves(names, *columns):
        out.append(f"WAVES/D/O\t{', '.join(names)}")
        out.append("BEGIN")
        out.extend("\t" + "\t".join("NaN" if not np.isfinite(v) else f"{v:.8g}" for v in row)
                   for row in zip(*columns))
        out.append("END")

    def color(c):
        return "(" + ",".join(str(257 * v) for v in _rgb(c)) + ")"

    def words(text):
        return _plain(text).replace('"', "'")
    commands, legend = [], []
    for k, c in enumerate([*drawing.curves, *drawing.ticks]):
        name, marks = ("" if k < len(drawing.curves) else "phase_") + "".join(
            ch if ch.isascii() and ch.isalnum() else "_" for ch in c.name), k >= len(
                drawing.curves)
        waves([f"{name}_x", f"{name}_y"], c.x, c.y)
        commands.append(f"{'AppendToGraph' if k else 'Display'} {name}_y vs {name}_x")
        commands.append(f"ModifyGraph rgb({name}_y)={color(c.color)}")
        if c.symbols:
            commands.append(f"ModifyGraph mode({name}_y)=3,marker({name}_y)={OF_IGOR[s['symbol']]}"
                            f",msize({name}_y)={s['symbol_size'] / 2:.2g},mrkThick({name}_y)="
                            f"{s['symbol_width']:.2g}")
        elif marks:
            commands.append(f"ModifyGraph mode({name}_y)=3,marker({name}_y)=10,msize({name}_y)="
                            f"{s['tick_length'] / 2:.2g},mrkThick({name}_y)={s['tick']:.2g}")
        else:
            commands.append(f"ModifyGraph lsize({name}_y)={s['line']:.2g}")
        if _in_legend(c.name, s, [t.name for t in drawing.ticks]):
            legend.append(f"\\\\s({name}_y) {words(c.label)}")
    if drawing.weighted:
        w = drawing.weighted
        waves(["weighted_x", "weighted_y"], w.x, w.y)
        commands += ["AppendToGraph/L=lower weighted_y vs weighted_x",
                     f"ModifyGraph rgb(weighted_y)={color(w.color)},lsize(weighted_y)="
                     f"{s['line']:.2g}", "ModifyGraph axisEnab(left)={0.25,1},axisEnab(lower)="
                     "{0,0.2},freePos(lower)={0,kwFraction}",
                     f'Label lower "{words(w.label)}"', "ModifyGraph lblPos(lower)=50"]
    (x0, x1), (y0, y1) = drawing.limits, drawing.heights
    commands += [f"SetAxis bottom {x0:.8g},{x1:.8g}", f"SetAxis left {y0:.8g},{y1:.8g}",
                 f'Label bottom "{words(drawing.xlabel)}"', f'Label left "{words(drawing.ylabel)}"',
                 f"ModifyGraph gFont=\"{s['font'] or 'Helvetica'}\",gfSize={s['text']:g},mirror=2,"
                 "tick=2"]
    for a, _, f in drawing.regions:
        commands.append("SetDrawEnv xcoord=bottom,ycoord=prel,textxjust=0,textyjust=2")
        commands.append(f'DrawText {a + 0.01 * (x1 - x0):.8g},0.02,"x{f:g}"')
        if a > x0:
            commands.append("SetDrawEnv xcoord=bottom,ycoord=prel,dash=3")
            commands.append(f"DrawLine {a:.8g},0,{a:.8g},1")
    if s["title"]:
        commands.append(f'TextBox/A=MT/E/F=0 "{words(s["title"])}"')
    if legend:
        commands.append('Legend/A=RT/F=0 "' + "\\r".join(legend) + '"')
    commands.append(f"ModifyGraph width={72 * s['size'][0]:g},height={72 * s['size'][1]:g}")
    out += [f"X {c}" for c in commands]
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def write(path, drawing, style):
    """The drawing in the format that the ending of the file names."""
    kind = Path(path).suffix.lower()
    if kind == ".csv":
        table(path, drawing)
    elif kind == ".agr":
        grace(path, drawing, style)
    elif kind == ".itx":
        igor(path, drawing, style)
    elif kind in PICTURES:
        picture(path, drawing, style)
    else:
        raise ValueError(f"{path}: the ending names the format: "
                         + " ".join((*PICTURES, *OTHERS)))
