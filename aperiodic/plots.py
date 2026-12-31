"""Drawings: powder patterns, sections of a density, and distances against t."""
from __future__ import annotations

import math

import numpy as np

from .fourier import Surroundings
from .geometry import displacement

LAYER = 0.4                          # Angstrom: atoms this close to a section are marked on it


def _figure(size):
    try:
        from matplotlib.figure import Figure
    except ImportError as e:
        raise ValueError("drawings need matplotlib") from e
    return Figure(figsize=size, layout="constrained")


def plot_pattern(path, r, i, yc):
    """Observed, calculated, difference and the reflection positions of every phase."""
    pat = r.patterns[i]
    fig = _figure((9, 5))
    ax = fig.add_subplot()
    ax.plot(pat.x, pat.y, "k+", ms=3, mew=0.5, label="observed")
    ax.plot(pat.x, yc, "C3", lw=0.9, label="calculated")
    if pat.background_curve().any() or not pat.signed:
        ax.plot(pat.x, pat.background_curve(), "C2", lw=0.8, label="background")
    span = pat.y.max() - pat.y.min()
    phases = [] if pat.signed else r.phases_in(pat)
    bottom = pat.y.min()
    for k, ph in enumerate(phases):
        t = r.reflection_table(i, ph, yc, esd=False)["position"]
        ax.plot(t, np.full(len(t), bottom - (0.05 + 0.04 * k) * span), "|", color=f"C{k + 4}",
                ms=6, label=ph.name)
    diff = pat.y - yc
    offset = bottom - (0.05 + 0.04 * len(phases)) * span - diff.max()
    ax.plot(pat.x, diff + offset, "C0", lw=0.6, label="difference")
    ax.set(xlabel=pat.across, ylabel=pat.upward, xlim=(pat.x[0], pat.x[-1]))
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)


def plot_vector(path, search, k, way, t, chi2, patterns, near=()):
    """chi^2 against the propagation vector along a line, and the lines of the best one on what
    the model leaves over."""
    n = len(patterns)
    fig = _figure((7.5, 3 + 2.1 * n))
    axes = fig.subplots(n + 1, 1, height_ratios=[1.3] + [1] * n)
    i = int(np.flatnonzero(way)[0])
    ax = axes[0]
    ax.plot(k[i] + t * way[i], chi2 / sum(len(p.x) for p in search.parts), "C0", lw=.9)
    ax.axvline(k[i], color="C3", lw=.8, label=f"best: {k[i]:.4f}")
    for m, q in enumerate(near):
        ax.axvline(q[i], color="0.45", lw=.8, ls="--" if m == 0 else ":", label=f"{q[i]:.4f}")
    names = [f"{k[j]:.3f}".rstrip("0").rstrip(".") for j in range(3)]
    for j in np.flatnonzero(way):
        names[j] = "k" if j == i else ("k" if way[j] == way[i] else f"{way[j] / way[i]:.3g}k")
    ax.set(xlabel=f"k in ({' '.join(names)})", ylabel=r"$\chi^2$ per point")
    ax.margins(x=0)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5))
    for ax, p, pat, (curve, at, height) in zip(axes[1:], search.parts, patterns, search.fitted(k)):
        ax.plot(p.x, p.z0, color="0.55", lw=.6, label="left over")
        ax.plot(p.x, curve, "C3", lw=.9, label="satellites")
        on = height > 0
        where = p.x[np.argmax(p.column(at[on]), axis=0)] if on.any() else np.zeros(0)
        ax.plot(where, np.full(len(where), p.z0.min() - .08 * np.ptp(p.z0)), "|", color="C3", ms=5)
        ax.set(xlabel=pat.across, ylabel="difference / $\\sigma$", title=pat.name if n > 1 else "",
               xlim=(p.x.min(), p.x.max()))
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5))
    fig.savefig(path, dpi=200)


def plot_crystal(path, H, I, sigma, Ic):
    """Observed against calculated intensities of the reflections of a crystal."""
    fig = _figure((5, 5))
    ax = fig.add_subplot()
    order = abs(H[:, 3:]).sum(axis=1)
    for k, m in enumerate(np.unique(order)):
        one = order == m
        ax.errorbar(Ic[one], I[one], sigma[one], fmt="os^vD"[k % 5], ms=3, lw=.6, color=f"C{k}",
                    label="main reflections" if m == 0 else f"satellites of order {m}")
    top = 1.05 * max(Ic.max(), I.max())
    ax.plot([0, top], [0, top], "k", lw=.6)
    ax.set(xlabel="calculated intensity", ylabel="observed intensity")
    if order.any():
        ax.legend(frameon=False)
    fig.savefig(path, dpi=200)


def plot_backgrounds(path, curves):
    """(title, pattern, places, levels, curve) of each pattern, one below the other."""
    shown = curves[:8]
    fig = _figure((9, 1 + 2.4 * len(shown)))
    for ax, (title, pat, at, level, curve) in zip(fig.subplots(len(shown), squeeze=False)[:, 0],
                                                  shown):
        ax.plot(pat.x, pat.y, "k", lw=0.5, label="observed")
        ax.plot(at, level, "C1o", ms=2.5, label="background found")
        ax.plot(pat.x, curve, "C3", lw=1, label="functions")
        low, high = level.min(), level.max()
        ax.set(title=title, ylabel="intensity", xlim=(pat.x[0], pat.x[-1]),
               ylim=(low - 0.15 * (high - low + abs(low) * 0.1), high + 0.6 * (high - low)
                     + abs(high) * 0.1))
    ax.set_xlabel(pat.across)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150)


def plot_calibration(path, pat, x, esds, found):
    """How far the lines lie from where the calibrated instrument has them, beside one step."""
    fig = _figure((8, 4))
    ax = fig.add_subplot()
    tof = pat.unit == "us"
    size = 1e3 / x if tof else np.ones(len(x))
    across = found.d if tof else x
    step = np.interp(x, pat.x[1:], np.diff(pat.x)) * size
    order = np.argsort(across)
    for sign in (-1, 1):
        ax.plot(across[order], sign * step[order], "C0--", lw=0.7)
    ax.axhline(0, color="k", lw=0.6)
    for some, style, label in ((found.used, "C3o", "used"), (~found.used, "ko", "left out")):
        if some.any():
            ax.errorbar(across[some], (found.missed * size)[some], (np.array(esds) * size)[some],
                        fmt=style, ms=3, lw=0.8, mfc="none" if style[0] == "k" else None,
                        label=label)
    sharp = found.used & (np.asarray(esds) < 0.5 * step / size)       # the others may lie outside
    reach = 1.3 * max(abs((found.missed * size)[sharp]).max(initial=0), step.max())
    ax.set(ylim=(-reach, reach), xlabel="d (Å)" if tof else "2θ (degrees)",
           ylabel="(observed − calculated) / T × 1000" if tof
           else "observed − calculated (degrees)")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)


def plot_profile(path, fit):
    """Isolated lines, each in a frame of its own: as calculated, and as fitted."""
    at = np.array([v.x for v in fit.lines])
    columns = min(len(at), 5)
    rows = -(-len(at) // columns)
    fig = _figure((2.2 * columns, 1.9 * rows))
    widths = fit.widths()
    for k, (x0, w) in enumerate(zip(at, widths), 1):
        ax = fig.add_subplot(rows, columns, k)
        near = abs(fit.pat.x - x0) < 8 * w
        x, y, yc = fit.pat.x[near], fit.y[near], fit.yc[near]
        ax.plot(x, y, "k.", ms=2, label="fundamental")
        ax.plot(x, yc, "C3-", lw=0.8, label="fitted")
        ax.plot(x, y - yc - 0.12 * y.max(), "C0-", lw=0.7, label="difference")
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
        if k == 1:
            ax.legend(frameon=False, fontsize=6)
    fig.supxlabel("2θ (degrees)")
    fig.savefig(path, dpi=200)


def plot_lines(path, fit):
    """A fit of single lines, with the place of each."""
    pat, yc = fit.pat, fit.yc
    fig = _figure((9, 5))
    ax = fig.add_subplot()
    ax.plot(pat.x, pat.y, "k+", ms=3, mew=0.5, label="observed")
    ax.plot(pat.x, yc, "C3", lw=0.9, label="calculated")
    ax.plot(pat.x, pat.background_curve(), "C2", lw=0.8, label="background")
    span, bottom, diff = np.ptp(pat.y), pat.y.min(), pat.y - yc
    ax.plot([v.x for v in fit.lines], [bottom - 0.05 * span] * len(fit.lines), "|", color="C4",
            ms=6, label="lines")
    ax.plot(pat.x, diff + bottom - 0.09 * span - diff.max(), "C0", lw=0.6, label="difference")
    ax.set(xlabel=pat.across, ylabel=pat.upward, xlim=(pat.x[0], pat.x[-1]))
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)


def plot_simulation(path, r, i, curve, noise=False):
    """A simulated pattern, with the noise that was added, and the reflections of each phase."""
    pat = r.patterns[i]
    fig = _figure((9, 4.5))
    ax = fig.add_subplot()
    if noise:
        ax.plot(pat.x, pat.y, ".", color="0.6", ms=2, label="with noise")
    ax.plot(pat.x, curve, "C0", lw=0.9, label="calculated")
    span = curve.max() - curve.min()
    for k, ph in enumerate(() if pat.signed else r.phases_in(pat)):
        t = r.reflection_table(i, ph, curve, esd=False)["position"]
        ax.plot(t, np.full(len(t), curve.min() - (0.05 + 0.04 * k) * span), "|",
                color=f"C{k + 4}", ms=6, label=ph.name)
    ax.set(xlabel=pat.across, ylabel=pat.upward, xlim=(pat.x[0], pat.x[-1]))
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)


def plot_layer(path, layer, cell, seen, made=None, title="", most=160.0):
    """A layer of reciprocal space: discs for measured reflections, their area going as |F|, small
    crosses for those below 3 sigma, and rings for calculated ones on the same scale."""
    fig = _figure((7.5, 7))
    ax = fig.add_subplot()
    ax.set_aspect("equal")
    spots = [s for s in (seen, made) if s is not None and len(s.H)]
    if not spots:
        raise ValueError("there is no reflection in this layer")
    reach = 1.05 * max(np.linalg.norm(s.place, axis=1).max() for s in spots) + 1e-6
    (a, b), _ = layer.axes(cell)
    corners = np.array([[x, y] for x in (-reach, reach) for y in (-reach, reach)])
    n = np.ceil(abs(corners @ np.linalg.inv([a, b])).max(axis=0)).astype(int)
    for count, along, across in ((n[0], a, b * n[1]), (n[1], b, a * n[0])):
        step = max(1, int(np.ceil(0.02 * reach / np.linalg.norm(along))))
        for k in range(-count, count + 1, step):
            ends = np.array([k * along - across, k * along + across])
            ax.plot(*ends.T, color="0.88" if k else "0.6", lw=0.6, zorder=0)
    top = max(s.I.max() for s in spots)
    if not top > 0:
        raise ValueError("no reflection of this layer has a positive intensity")

    def shades(order):
        return [f"C{min(int(m), 4)}" if m else "0.1" for m in order]
    if seen is not None and len(seen.H):
        weak = seen.I < 3 * seen.sigma
        for m in np.unique(seen.order):
            part = ~weak & (seen.order == m)
            if part.any():
                ax.scatter(*seen.place[part].T, s=most * np.sqrt(seen.I[part] / top), lw=0,
                           c=shades([m])[0], label=f"measured, order {m}" if m else "measured")
        ax.scatter(*seen.place[weak].T, s=5, marker="x", c="0.55", lw=0.6, label="below 3σ")
    if made is not None and len(made.H):
        # rings around discs of the same area
        ax.scatter(*made.place.T, s=most * np.sqrt(np.maximum(made.I, 0) / top), facecolors="none",
                   edgecolors="C6" if seen is not None else shades(made.order), lw=0.8,
                   label="calculated")
    names = "hkl"
    for v, k in zip((a, b), layer.free):
        v = v / np.linalg.norm(v)
        ax.annotate(f"{names[k]}", 0.97 * reach * v / max(abs(v)), ha="center", va="center",
                    bbox={"fc": "white", "ec": "none", "pad": 1}, style="italic")
    ax.set(xlim=(-reach, reach), ylim=(-reach, reach), xlabel="1/Å", ylabel="1/Å",
           title=" ".join(filter(None, (title, f"({layer.name})"))))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False,
               markerscale=0.7)
    fig.savefig(path, dpi=200)


def _draw(ax, fig, m, a, b, rho):
    """Filled levels with contour lines; zero is white in a difference map."""
    signed, cmap = m.kind == "difference", "Blues"
    if m.kind == "potential":                    # white where nothing is known
        rho = np.where(np.isfinite(rho), rho, np.nan)
        if np.isnan(rho).all():
            raise ValueError("no atom is ever found in this part, so it has no potential")
        cmap = "Blues_r"
    top = abs(rho).max() if signed else np.nanmax(rho)
    levels = np.linspace(-top, top, 17) if signed else np.linspace(0, top, 13)
    if m.kind in ("probability", "entropy") and top > 0:      # finer where there is little
        levels = np.r_[0, top * np.array([.01, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])]
        if rho.min() < -0.001 * top:             # the expansion is not a density there
            levels = np.r_[-0.01 * top, -0.001 * top, levels[1:]]
    filled = ax.contourf(a, b, rho.T, levels, cmap="RdBu_r" if signed else cmap,
                         extend="neither" if signed else "min")
    lines = levels[abs(levels) > 1e-9 * top]
    ax.contour(a, b, rho.T, lines, colors="k", linewidths=0.4,
               linestyles=["dashed" if v < 0 else "solid" for v in lines])
    unit = m.unit.replace("A^", "Å$^").replace("^2/", "$^2$/")
    unit += "$" if unit.count("$") % 2 else ""
    name = {"potential": "potential", "probability": "probability"}.get(m.kind,
                                                                        f"{m.kind} density")
    fig.colorbar(filled, ax=ax, label=f"{name} ({unit})", format="%.3g",
                 ticks=np.linspace(0, top, 6) if m.kind == "probability" else None)


def _mark(ax, points):
    for label, u, v in points:
        ax.plot(u, v, "+", color="k", ms=7, mew=1.2)
        ax.annotate(label, (u, v), xytext=(4, 4), textcoords="offset points", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))


def plot_path(path, m, places, labels):
    """The probability, or with a temperature the potential, along straight lines."""
    s, value, stops = m.path(places)
    fig = _figure((6, 4))
    ax = fig.add_subplot()
    ax.plot(s, np.where(np.isfinite(value), value, np.nan), color="#1f5fa8", lw=1.6)
    if m.kind == "probability":
        ax.axhline(0, color="0.6", lw=0.8)
    else:
        ax.set_ylim(bottom=0)
    for stop, label in zip(stops, labels):
        ax.axvline(stop, color="0.8", lw=0.8, zorder=0)
        ax.annotate(label.split(":")[0], (stop, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set(xlim=(0, s[-1]), xlabel="way (Å)",
           ylabel="potential (meV)" if m.kind == "potential" else "probability (1/Å$^3$)")
    fig.savefig(path, dpi=200)
    return s, value


def plot_plane(path, m, centre, first, second, span=6.0, t=0.0, title=""):
    """The density in a plane of physical space at the phase t: through `centre` (fractional),
    along the Cartesian vector `first` and, at right angles to it, towards `second`."""
    st = m.structure
    if np.linalg.norm(np.cross(first, second)) < 1e-6:
        raise ValueError("the plane is not defined: its directions are parallel")
    e1 = first / np.linalg.norm(first)
    e2 = second - (second @ e1) * e1
    e2 = e2 / np.linalg.norm(e2)

    def full(cartesian, phase=0.0):
        x = cartesian @ st.cell.reciprocal.T
        return np.append(x, st.group.vectors @ x + phase)
    origin = full(np.asarray(centre, float) @ st.cell.direct, t)
    a = np.linspace(-span / 2, span / 2, 201)
    rho = m.section(origin, full(e1), full(e2), a, a)
    fig = _figure((6, 5))
    ax = fig.add_subplot()
    _draw(ax, fig, m, a, a, rho)
    marks = []
    normal = np.cross(e1, e2)
    for label, r, _ in Surroundings(st).within(origin, span):
        u, v = r @ e1, r @ e2
        if abs(r @ normal) < LAYER and max(abs(u), abs(v)) < 0.97 * span / 2:
            marks.append((label, u, v))
    _mark(ax, marks)
    ax.set(aspect="equal", xlabel="Å", ylabel="Å")
    ax.set_title(title + (f", t = {_phase(t)}" if m.superspace else ""), loc="left", fontsize=10)
    fig.savefig(path, dpi=200)


def _phase(t):
    return ", ".join(f"{v:g}" for v in np.atleast_1d(t))


def plot_superspace(path, m, centre, axis, span=3.0, title="", internal=0, t=0.0):
    """The density along x1, x2 or x3 (`axis` 0..2) and x4, through `centre`; the curves are the
    positions of the model's atoms. With several modulation vectors `internal` 1 is x5 instead of
    x4, and the others stay at the values that they have in `centre` at the phases `t`."""
    st = m.structure
    centre = np.asarray(centre, float)
    length = st.cell.lengths[axis]
    a = np.linspace(-span / 2, span / 2, 161) / length
    x4 = np.linspace(0, 2, 201)
    group = st.group
    unit = np.eye(group.dimension)
    start = np.append(centre, (group.vectors @ centre + t) * (np.arange(group.d) != internal))
    rho = m.section(start, unit[axis], unit[3 + internal], a, x4)
    fig = _figure((6, 5))
    ax = fig.add_subplot()
    _draw(ax, fig, m, (centre[axis] + a) * length, x4, rho)
    s = np.linspace(-0.5, 2.5, 601)
    others = [k for k in range(3) if k != axis]
    for image in Surroundings(st).images:
        atom = st.atoms[image.atom]
        if st.subsystems:
            if group.d > 1:              # no curves: the atoms are surfaces there
                continue
            _composite_curves(ax, st, image, start, axis, span / length)
            continue
        base = np.round(centre - image.x)
        for n in np.ndindex(3, 3, 3):
            x = image.x + base + np.array(n) - 1
            off = np.zeros(3)
            off[others] = (x - centre)[others]
            along = np.arange(group.d) == internal
            at = np.where(along, s[:, None], start[3:])
            for _ in range(1 if group.d == 1 else 5):
                u, there = displacement(atom, image.p, s if group.d == 1 else at,
                                        group.combinations)
                at = np.where(along, at, start[3:] - u @ group.vectors.T)    # stay in the plane
            # the atom is at x + u, where the fourth coordinate is q.(x + u) + t
            where, height = (x + u)[:, axis] * length, s + u @ group.vectors[internal]
            inside = there & (abs(where - centre[axis] * length) < span / 2)
            if np.linalg.norm(off @ st.cell.direct) > LAYER or not inside.any():
                continue
            ax.plot(np.where(there, where, np.nan), height, "k", lw=1.3)
            k = np.flatnonzero(inside & (height > 0.05) & (height < 1.9))
            if len(k):
                k = k[len(k) // 2]
                ax.annotate(atom.label, (where[k], height[k]), xytext=(5, 0),
                            textcoords="offset points", fontsize=8,
                            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    others = ", ".join(f"x{k + 1} = {centre[k]:.4f}" for k in others)
    ax.set(xlabel=f"x{axis + 1} × {'abc'[axis]} (Å)", ylabel=f"x{4 + internal}", ylim=(0, 2),
           xlim=((centre[axis] + a[0]) * length, (centre[axis] + a[-1]) * length))
    ax.set_title(f"{title}, {others}" if title else others, loc="left", fontsize=10)
    fig.savefig(path, dpi=200)


def _composite_curves(ax, st, image, start, axis, span):
    """Where an atom of a composite crystal crosses the plane of `plot_superspace`."""
    atom = st.atoms[image.atom]
    frame = st.frame(atom)
    D, others = st.cell.direct, [k for k in range(3) if k != axis]
    corners = np.array([start + a * np.eye(4)[axis] + [0, 0, 0, b - start[3]]
                        for a in (-span / 2, span / 2) for b in (0, 2)]) @ frame.W.T
    low, high = corners.min(axis=0), corners.max(axis=0)
    s = np.linspace(low[3] - 1, high[3] + 1, 1201)
    first = np.floor(low[:3] - image.x).astype(int)
    shape = np.ceil(high[:3] - image.x).astype(int) - first + 1
    u, there = displacement(atom, image.p, s)
    named = False
    for n in np.ndindex(*shape):
        x = image.x + first + n
        own = np.column_stack([x + u, s + u @ frame.group.q])
        X = own if frame.common else own @ frame.inverse.T
        off = X[:, :3] - start[:3]
        away = np.linalg.norm(off[:, others] @ D[others], axis=1)
        inside = there & (away < LAYER) & (abs(off[:, axis]) < span / 2) & \
            (X[:, 3] > 0) & (X[:, 3] < 2)
        if not inside.any():
            continue
        where = X[:, axis] * st.cell.lengths[axis]
        ax.plot(np.where(inside, where, np.nan), X[:, 3], "k", lw=1.3)
        if not named:
            k = np.flatnonzero(inside)[inside.sum() // 2]
            ax.annotate(atom.label, (where[k], X[k, 3]), xytext=(5, 0), fontsize=8,
                        textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
            named = True


def plot_distances(path, geometry, i, bonds):
    """Distances of atom i against t."""
    st = geometry.structure
    if st.group.d > 1:
        raise ValueError("distances are drawn against t for one modulation vector only")
    fig = _figure((6.5, 4))
    ax = fig.add_subplot()
    styles = ["-", "--", "-.", ":"]
    for k, b in enumerate(bonds):
        d = np.where(b.present, b.along, np.nan)
        ax.plot(np.r_[geometry.t, 1.0], np.r_[d, d[0]], styles[(k // 8) % 4], color=f"C{k % 8}",
                label=f"{st.atoms[b.image.atom].label}  {geometry.operation(b)}")
    ax.set(xlabel="t", ylabel=f"distance from {st.atoms[i].label} (Å)", xlim=(0, 1))
    fig.legend(loc="outside right upper", frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)


def plot_valences(path, geometry, sums):
    """Bond valence sums against t, with the charges as thin lines."""
    st = geometry.structure
    if st.group.d > 1:
        raise ValueError("valences are drawn against t for one modulation vector only")
    fig = _figure((6.5, 4))
    ax = fig.add_subplot()
    styles = ["-", "--", "-.", ":"]
    for k, s in enumerate(sums):
        v = np.where(s.present, s.along, np.nan)
        t = np.arange(len(v)) / len(v) if len(v) != len(geometry.t) else geometry.t
        ax.plot(np.r_[t, 1.0], np.r_[v, v[0]], styles[(k // 8) % 4], color=f"C{k % 8}",
                label=st.atoms[s.atom].label)
        ax.axhline(abs(s.charge), color=f"C{k % 8}", lw=0.6, alpha=0.6)
    ax.set(xlabel="t", ylabel="bond valence sum", xlim=(0, 1))
    fig.legend(loc="outside right upper", frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)


def plot_series(path, table, names, label, curves=None):
    """Columns of the table of a series against what varies, one panel each, with esds and the
    functions fitted to them."""
    x_name = next(iter(table))
    x = table[x_name]
    columns = min(3, len(names))
    rows = -(-len(names) // columns)
    fig = _figure((3.4 * columns, 2.6 * rows))
    axes = np.atleast_1d(fig.subplots(rows, columns, squeeze=False)).ravel()
    for ax, name in zip(axes, names):
        esd = table.get(f"esd {name}")
        esd = None if esd is None else np.nan_to_num(esd)
        ax.errorbar(x, table[name], yerr=esd, fmt="o", ms=4, lw=1, capsize=2)
        free = esd > 0 if esd is not None else np.ones(len(x), bool)
        if not free.all():                       # held there, so not measured
            ax.plot(x[~free], table[name][~free], "o", ms=4, mfc="white", mec="C0")
        if name in (curves or {}):
            ax.plot(*curves[name], "C3", lw=1)
        ax.set(xlabel=label, ylabel=name)
        ax.ticklabel_format(axis="y", useOffset=False)
    for ax in axes[len(names):]:
        ax.set_visible(False)
    fig.savefig(path, dpi=200)


def plot_stack(path, patterns, pat, label):
    """[(value, x, observed, calculated)] of a series, patterns like `pat`, one above the other:
    square roots, but of what can be negative the thing itself."""
    fig = _figure((9, max(5, 0.55 * len(patterns) + 2)))
    ax = fig.add_subplot()
    roots = patterns if pat.signed else [
        (v, x, np.sqrt(np.maximum(yo, 0)), np.sqrt(np.maximum(yc, 0))) for v, x, yo, yc in patterns]
    step = (0.7 if pat.signed else 0.35) * max(yo.max() - np.median(yo) for _, _, yo, _ in roots)
    for k, (value, x, yo, yc) in enumerate(roots):
        base = k * step - np.median(yo)
        ax.plot(x, yo + base, "k", lw=0.5, label=None if k else "observed")
        ax.plot(x, yc + base, "C3", lw=0.5, label=None if k else "calculated")
        ax.annotate(f"{value:g}", (x[-1], k * step), xytext=(4, 0), textcoords="offset points",
                    va="center", annotation_clip=False)
    ax.set(xlabel=pat.across,
           ylabel=("" if pat.signed else "square root of the ") + f"{pat.upward}, shifted",
           xlim=(min(p[1][0] for p in patterns), max(p[1][-1] for p in patterns)), yticks=[],
           title=label)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(path, dpi=200)


def plot_folded(path, h, n, ok, q, most=40000):
    """All peaks of a crystal folded into one reciprocal cell, seen along its axes, with the
    vectors `q`: main reflections, satellites and what is not indexed."""
    if len(h) > most:
        pick = np.random.default_rng(0).choice(len(h), most, False)
        h, n, ok = h[pick], n[pick], ok[pick]
    f = (h + 0.25) % 1 - 0.25
    main = ok & (n[:, 3:] == 0).all(axis=1)
    kinds = [("not indexed", ~ok, "C3"), ("satellites", ok & ~main, "C0"), ("main", main, "k")]
    fig = _figure((11, 4.2))
    names = ("h", "k", "l")
    for ax, (a, b) in zip(fig.subplots(1, 3), ((0, 1), (0, 2), (1, 2))):
        for name, rows, colour in kinds:
            ax.plot(f[rows, a], f[rows, b], ".", ms=1.2, alpha=.35, color=colour, label=name,
                    rasterized=True)
        for k, v in enumerate(q, 1):
            v = (np.asarray(v) + 0.25) % 1 - 0.25
            ax.plot(v[a], v[b], "o", ms=11, mfc="none", mec="C1")
            ax.annotate(f"q{k}", (v[a], v[b]), xytext=(6, 6), textcoords="offset points",
                        color="C1")
        ax.set(xlabel=names[a], ylabel=names[b], xlim=(-.25, .75), ylim=(-.25, .75),
               aspect="equal")
    legend = ax.legend(loc="upper right", fontsize=8, markerscale=8)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.savefig(path, dpi=200)


def plot_integrated(scans, spots, found, result, path):
    """The image with most spots and the reflections found; how far off the spots are;
    and how strong the intensities are against the resolution."""
    from .integrate import adjusted, detectors, reciprocal
    k = int(np.argmax([len(p) for p in spots]))
    p, s = spots[k], scans[k]
    good = (p.I > 10 * p.sigma) & ~p.edge
    n = int(np.bincount(np.clip(p.z, 0, len(s) - 1).astype(int), good).argmax())
    picture = np.array(s.read(s.frames[n]), float)
    if s.bad is not None:
        picture[s.bad] = np.nan
    fig = _figure((11, 6.2))
    grid = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(grid[:, :2])
    # several pixels to a point of the picture: the brightest of them is shown
    c = max(1, round(max(picture.shape) / 900))
    high, wide = (v // c * c for v in picture.shape)
    small = picture[:high, :wide].reshape(high // c, c, wide // c, c)
    small = np.where(np.isfinite(small), small, -np.inf).max(axis=(1, 3))
    small[~np.isfinite(small)] = np.nan
    low = np.nanmedian(small)
    top = max(np.nanquantile(small, .998), low + 5)
    ax.imshow(small, cmap="gray_r", vmin=low, vmax=top, extent=(0, wide, high, 0),
              interpolation="nearest")
    m = result.raw[k]
    d = detectors(scans)
    # half the images on which it shines, as the crystal passes through it at this speed
    wide = .5 + 1.5 * result.shapes[d[k]].rock / (m.turn * abs(s.step))
    now = (abs(m.z - n - .5) < wide) & (m.I > 3 * m.sigma)
    first = ~m.H[:, 3:].any(axis=1)
    kinds = [(now & first, "o", "C0", "main reflections"), (now & ~first, "o", "C3", "satellites")]
    made = result.components
    if made is not None:
        start = sum(len(r) for r in result.raw[:k])
        mine = (made.spot >= start) & (made.spot < start + len(m))
        several = np.bincount(made.spot[mine] - start, minlength=len(m)) > 1
        part = np.zeros(len(m), int)
        part[made.spot[mine] - start] = made.domain[mine]
        kinds = [(now & (part == n) & ~several, mark, f"C{n - 1}", f"part {n}")
                 for n, mark in zip(np.unique(made.domain), "osD^v<>p*h")]
        kinds.append((now & several, "h", "C3", "of several parts"))
    for rows, mark, colour, label in kinds:
        if rows.any():
            ax.plot(m.i[rows], m.j[rows], mark, mfc="none", mec=colour, ms=7, mew=.8, label=label)
    ax.legend(frameon=True, loc="upper right", fontsize=8)
    ax.set(title=f"{s.name}, image {n + 1}", xlabel="pixel", ylabel="pixel")
    ax = fig.add_subplot(grid[0, 2])
    for k, (a, b, h, g, e) in enumerate(zip(scans, spots, found.H, found.good, d)):
        a = adjusted(a, found.setting, e)
        one = np.linalg.norm(a.fast) * a.wavelength**-1 / abs(a.origin @ a.normal)
        x = reciprocal(a, b.i[g], b.j[g], b.z[g])
        want = found.setting.vectors(k, h[g], found.part[k][g])
        ax.plot(np.linalg.norm(x, axis=1), np.linalg.norm(x - want, axis=1) / one, ".", ms=1.5,
                alpha=.4)
    ax.set(xlabel=r"1/d (1/$\mathrm{\AA}$)", ylabel="spot from its place (pixels)",
           ylim=(0, 3), title="Spots against the lattice")
    ax = fig.add_subplot(grid[1, 2])
    order = abs(result.H[:, 3:]).max(axis=1) if result.H.shape[1] > 3 else np.zeros(len(result.H))
    far = np.linalg.norm(result.H @ np.vstack([np.eye(3), found.setting.q])
                         @ found.setting.UB.T, axis=1)
    edges = np.linspace(0, far.max(), 16)
    for m in np.unique(order):
        rows = order == m
        w = np.clip(np.digitize(far[rows], edges) - 1, 0, 14)
        count = np.bincount(w, minlength=15)
        mean = np.bincount(w, (result.I / result.sigma)[rows], minlength=15)
        yes = count > 5
        ax.plot((edges[1:] + edges[:-1])[yes] / 2, mean[yes] / count[yes], "o-", ms=3, lw=1,
                label="main" if m == 0 else f"order {m:.0f}")
    ax.set(xlabel=r"1/d (1/$\mathrm{\AA}$)", ylabel=r"mean I / $\sigma$", yscale="log",
           title="Strength of the intensities")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)


def plot_scales(out, raw, path):
    """The scales of the frames, and how far equivalents are apart along the measurement, before
    and after the corrections."""
    kept = raw[out.rows]
    fig = _figure((9, 5.6))
    top, low = fig.subplots(2, 1, sharex=True)
    starts, at, ticks = 0.0, np.zeros(len(kept.run)), []
    single = kept.frame is None
    for k, run in enumerate(out.knots.runs):
        rows, p = kept.run == run, out.knots.places[k]
        first, wide = p[0], max(np.ptp(kept.frame[rows]) if not single and rows.any() else 1, 1)
        at[rows] = starts + (0.5 if single else kept.frame[rows] - first)
        x = starts + p - first if len(p) > 1 else starts + np.array([0, wide])
        for n, scales in enumerate(out.scales):
            y = scales[out.knots.first[k]:out.knots.first[k + 1]]
            top.plot(x, y if len(p) > 1 else np.repeat(y, 2), f"C{n}" + ("o-" if len(p) > 1 else "-"),
                     ms=3, lw=1, label=None if k or len(out.scales) == 1 else f"part {n + 1}")
        ticks.append((starts + wide / 2, run))
        starts += wide * 1.03
        for ax in (top, low):
            ax.axvline(starts - 0.015 * wide, color="0.85", lw=0.8)
    top.set(ylabel="scale of the frames")
    if len(out.scales) > 1:
        top.legend(frameon=False)
    bins = np.linspace(0, starts, 61)
    where = np.clip(np.digitize(at, bins) - 1, 0, 59)
    for I, label, colour in ((kept.refl.I, "as measured", "0.6"), (out.refl.I, "corrected", "C3")):
        mean = np.bincount(out.group, I) / np.bincount(out.group)
        total = np.bincount(where, abs(I), minlength=60)
        apart = np.bincount(where, abs(I - mean[out.group]), minlength=60)
        yes = total > 0
        low.plot((bins[1:] + bins[:-1])[yes] / 2, apart[yes] / total[yes], color=colour, lw=1.2,
                 label=label)
    low.set(xlabel="run", ylabel="R$_{int}$ of each stretch", ylim=(0, None))
    low.set_xticks([t for t, _ in ticks], [str(r) for _, r in ticks])
    low.legend(frameon=False)
    fig.savefig(path, dpi=200)


def _show_image(ax, counts, detector, use=None):
    """An area detector's image, coarser and with a logarithmic scale; pixels left out in red."""
    from matplotlib.colors import LogNorm
    k = max(math.ceil(max(counts.shape) / 900), 1)
    rows, cols = (n // k * k for n in counts.shape)

    def coarse(a):
        return a[:rows, :cols].reshape(rows // k, k, cols // k, k).mean((1, 3))
    shown = coarse(np.nan_to_num(np.asarray(counts, np.float32)))
    low, high = np.percentile(shown, (5, 99.8))
    low = max(low, high * 1e-4, 1e-6)
    w, h = cols * detector.pixel[0], rows * detector.pixel[1]
    ax.imshow(np.maximum(shown, low), origin="lower", extent=(0, w, 0, h), cmap="Greys",
              norm=LogNorm(low, max(high, low * 1.01)), interpolation="nearest")
    if use is not None and not use.all():
        out = coarse((~use).astype(np.float32))
        ax.imshow(np.ma.masked_less(out, 0.5), origin="lower", extent=(0, w, 0, h), cmap="autumn",
                  vmin=0, vmax=2, alpha=0.5, interpolation="nearest")
    ax.plot(detector.x, detector.y, "C0+", ms=10)
    ax.set(xlim=(0, w), ylim=(0, h), xlabel="along the rows (mm)", ylabel="along the columns (mm)")


def plot_calibrated_image(path, counts, detector, fit, lines):
    """The image with the rings of its sample, and how far they are from where they should be."""
    fig = _figure((11, 5))
    left, right = fig.subplots(1, 2, width_ratios=(1, 1.1))
    _show_image(left, counts, detector)
    picks, used = fit.picks[0], fit.weights[0] > 0
    a = np.linspace(0, 360, 361)
    for k in np.unique(picks.line):
        t = np.degrees(2 * np.arcsin(detector.wavelength / (2 * lines[k])))
        x, y = detector.locate(np.full(len(a), t), a)
        left.plot(x, y, "C3", lw=0.4)
    if not used.all():
        right.plot(picks.tth[~used], fit.missed[0][~used], "o", color="0.75", ms=2,
                   label="left out")
    dots = right.scatter(picks.tth[used], fit.missed[0][used], c=picks.azimuth[used],
                         cmap="twilight", s=3, vmin=0, vmax=360)
    fig.colorbar(dots, ax=right, label="azimuth (degrees)")
    right.axhline(0, color="k", lw=0.6)
    reach = 1.1 * max(np.abs(fit.missed[0][used]).max(initial=0), 0.1)
    right.set(xlabel="2θ (degrees)", ylabel="seen farther out than calculated (pixels)",
              ylim=(-reach, reach))
    if not used.all():
        right.legend(frameon=False)
    fig.savefig(path, dpi=180)


def plot_response(path, value, esd):
    """How strongly each pixel of a detector answers, and how many answer so."""
    fig = _figure((11, 4.6))
    left, right = fig.subplots(1, 2, width_ratios=(1, 1))
    ok = np.isfinite(value)
    low, high = np.percentile(value[ok], (1, 99))
    reach = max(abs(low - 1), abs(high - 1), 1e-3)
    shown = left.imshow(value, cmap="RdBu_r", vmin=1 - reach, vmax=1 + reach, origin="lower",
                        interpolation="nearest")
    left.set_facecolor("0.6")
    left.set(xlabel="pixel along the rows", ylabel="pixel along the columns")
    fig.colorbar(shown, ax=left, label="response")
    edges = np.linspace(1 - 1.5 * reach, 1 + 1.5 * reach, 121)
    right.hist(value[ok], edges, color="0.7", label="measured")
    sure = float(np.median(esd[ok]))
    middle = (edges[1:] + edges[:-1]) / 2
    right.plot(middle, ok.sum() * (edges[1] - edges[0]) / sure / np.sqrt(2 * np.pi)
               * np.exp(-((middle - 1) / sure)**2 / 2), "C3", lw=1, label="if only chance made it")
    right.set(xlabel="response", ylabel="pixels", xlim=(edges[0], edges[-1]))
    right.legend(frameon=False)
    fig.savefig(path, dpi=180)


def plot_slices(path, counts, detector, use, slices):
    """The image with what was left out of it, and the pattern of each slice."""
    fig = _figure((12, 5))
    left, right = fig.subplots(1, 2, width_ratios=(1, 1.4))
    _show_image(left, counts, detector, use)
    seen = [s for s in slices if len(s.tth) > 1]
    if not seen:
        raise ValueError("no pixels are left between these limits")
    a = np.linspace(slices[0].azimuth - slices[0].width / 2,
                    slices[-1].azimuth + slices[-1].width / 2, 361)
    for t in (min(s.tth[0] for s in seen), max(s.tth[-1] for s in seen)):
        left.plot(*detector.locate(np.full(len(a), t), a), "C0", lw=0.7)
    if len(seen) > 1:
        ends = np.array([seen[0].tth[0], max(s.tth[-1] for s in seen)])
        for s in slices:
            left.plot(*detector.locate(ends, np.full(2, s.azimuth - s.width / 2)), "C0--", lw=0.5)
    step = 0.12 * max(np.percentile(s.intensity, 99.5) for s in seen) if len(seen) > 1 else 0
    from matplotlib import colormaps
    for k, s in enumerate(seen):
        right.plot(s.tth, s.intensity + k * step, lw=0.7,
                   color=colormaps["viridis"](0.85 * k / max(len(seen) - 1, 1)))
        if len(seen) <= 12 and len(seen) > 1:
            right.annotate(f"{s.azimuth:g}°", (s.tth[-1], s.intensity[-1] + k * step),
                           xytext=(3, 0), textcoords="offset points", fontsize=8, va="center")
    first, last = min(s.tth[0] for s in seen), max(s.tth[-1] for s in seen)
    right.set(xlim=(first, last + (0.1 if 1 < len(seen) <= 12 else 0) * (last - first)))
    right.set(xlabel="2θ (degrees)", ylabel="counts per pixel"
              + (", each slice a step higher" if step else ""))
    fig.savefig(path, dpi=180)


def plot_line(path, x, y, esds, line, xlabel, ylabel):
    """Points and the straight line (slope, intercept) through them."""
    fig = _figure((6, 4))
    ax = fig.add_subplot()
    ends = np.array([min(x), max(x)])
    ax.plot(ends, line[0] * ends + line[1], "C3", lw=1)
    ax.errorbar(x, y, esds, fmt="ko", ms=4, lw=1)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.ticklabel_format(axis="y", useOffset=False)
    fig.savefig(path, dpi=180)


def plot_energies(path, x, curves, total, extra, unit):
    """Attenuation of a substance, and f', f'' of its elements, against energy or, without
    these, wavelength."""
    fig = _figure((7, 6.5 if extra else 4))
    axes = np.atleast_1d(fig.subplots(1 + bool(extra), sharex=True))
    axes[0].plot(x, total, "k", lw=1.4, label="all")
    if len(curves) > 1:
        for k, v in curves.items():
            axes[0].plot(x, v, lw=.9, label=k)
    axes[0].set(yscale="log", ylabel=f"attenuation ({unit})")
    axes[0].legend(frameon=False, ncols=3)
    for i, (k, (fp, fpp)) in enumerate(extra.items()):
        axes[1].plot(x, fp, f"C{i}--", lw=1, label=f"{k} f'")
        axes[1].plot(x, fpp, f"C{i}", lw=1, label=f"{k} f''")
    if extra:
        axes[1].set(ylabel="electrons")
        axes[1].legend(frameon=False, ncols=3)
    axes[-1].set(xlabel="energy (keV)" if extra else "wavelength (A)", xlim=(x[0], x[-1]))
    fig.savefig(path, dpi=180)


def plot_strain(path, images, names, loads, lines, wavelength):
    """The spacing round every ring in each image, and the strains over the load."""
    given = list(dict.fromkeys(q.given for found in images for q in found))
    columns = min(len(given), 4)
    count = len(given) + (4 if lines else 0)
    rows = -(-count // columns)
    fig = _figure((3 * columns + 1, 2.4 * rows))
    axes = fig.subplots(rows, columns, squeeze=False).ravel()
    a = np.linspace(0, 360, 181)
    last = len(images) - 1
    shown = range(last + 1) if last < 6 else (0, last // 2, last)
    for ax, d in zip(axes, given):
        for n, k in enumerate(shown):
            for q in images[k]:
                if q.given == d:
                    colour = f"C{n}"
                    label = f"load {loads[k]:g}" if loads else names[k]
                    ax.plot(q.azimuth[q.used], 1e6 * (q.d[q.used] / d - 1), ".", ms=3,
                            color=colour, label=label)
                    ax.plot(a, 1e6 * (q.curve(a, wavelength) / d - 1), color=colour, lw=0.9)
        ax.set(title=f"d = {d:.4f} Å", xlim=(0, 360), xticks=(0, 90, 180, 270, 360))
    for ax in axes[max(len(given) - columns, 0):len(given)]:
        ax.set_xlabel("azimuth (degrees)")
    axes[0].set_ylabel("Δd/d × 10⁶")
    axes[0].margins(y=0.25)
    axes[0].legend(fontsize=7, framealpha=0.9, edgecolor="none")
    if lines:
        for i, name in enumerate(("e₁₁", "e₁₂", "e₂₂")):
            ax = axes[len(given) + i]
            for n, (d, fits) in enumerate(lines.items()):
                at = [(loads[k], q) for k, found in enumerate(images) for q in found
                      if q.given == d]
                x = np.array([v for v, _ in at])
                colour = f"C{n % 10}"
                ax.errorbar(x, [q.strain[i] for _, q in at], [q.esds[i] for _, q in at],
                            fmt="osD^"[n // 10 % 4], ms=3, lw=0.8, color=colour, label=f"{d:.4f} Å")
                ends = np.array([x.min(), x.max()])
                ax.plot(ends, fits[i][0][0] * ends + fits[i][1][0], color=colour, lw=0.7)
            ax.set(title=name + " × 10⁶", xlabel="load")
        axes[count - 1].axis("off")
        axes[count - 1].legend(*axes[count - 2].get_legend_handles_labels(), frameon=False,
                               fontsize=7, ncols=2, loc="center")
    for ax in axes[count:]:
        ax.set_visible(False)
    fig.savefig(path, dpi=150)


def plot_texture(path, phases):
    """Pole figures, seen along the z of the sample, and which planes of the crystal face an axis
    of it, seen along c*: equal areas, for {phase: (cell, tilt, turn, {what: densities})}."""
    columns = max(len(maps) for *_, maps in phases.values())
    fig = _figure((3 * columns, 3.1 * len(phases)))
    axes = fig.subplots(len(phases), columns, squeeze=False)
    around = np.linspace(0, 2 * np.pi, 181)
    for row, (name, (cell, tilt, turn, maps)) in zip(axes, phases.items()):
        away = np.sqrt(2) * np.sin(np.radians(tilt) / 2)[:, None]
        x, y = (away * f(np.radians(turn)) for f in (np.cos, np.sin))
        for ax, (what, m) in zip(row, maps.items()):
            top = max(m.max(), 1.0)
            shown = ax.contourf(x, y, np.clip(m, 0, None), np.linspace(0, top, 21),
                                cmap="viridis")
            fig.colorbar(shown, ax=ax, shrink=0.7, ticks=np.floor(10 * np.linspace(0, top, 5)) / 10)
            ax.plot(np.cos(around), np.sin(around), "k", lw=0.8)
            if isinstance(what, str):
                _poles(ax, cell)
                ax.set_title(f"{name}: planes that face {what}", fontsize=9)
            else:
                ax.set_title(f"{name}: poles of {' '.join(map(str, what))}", fontsize=9)
                ax.annotate("x", (1.03, 0), va="center", annotation_clip=False)
                ax.annotate("y", (0, 1.03), ha="center", annotation_clip=False)
            ax.set(aspect="equal", xlim=(-1.1, 1.1), ylim=(-1.1, 1.1))
        for ax in row:
            ax.axis("off")
    fig.savefig(path, dpi=150)


def _poles(ax, cell):
    """The simplest planes of a crystal in its pole figure."""
    for h in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (-1, 1, 0), (1, 1, 1), (-1, 1, 1)):
        q = cell.cartesian_q(np.array([h]))[0]
        q = q / np.linalg.norm(q)
        at = q[:2] / np.sqrt(1 + q[2])
        ax.plot(*at, "o", ms=3, mfc="w", mec="k", mew=0.6)
        edge = q[2] < 0.1                       # its name goes outside the circle
        ax.annotate("".join(str(i) if i >= 0 else f"{-i}\u0305" for i in h), at,
                    xytext=7 * at if edge else (3, 3), textcoords="offset points", fontsize=7,
                    color="k" if edge else "w", ha="center" if edge else "left",
                    va="center" if edge else "bottom", annotation_clip=False)


def plot_small_angle(path, data, calculated, model, parts):
    """Small-angle data with the model and its parts, and what is left over the esds."""
    fig = _figure((6.5, 6))
    ax, low = fig.subplots(2, 1, sharex=True, height_ratios=(4, 1))
    good = data.y > 0
    ax.errorbar(data.q[good], data.y[good], np.minimum(data.esd, 0.9 * data.y)[good], fmt="k.",
                ms=3, lw=0.6, label="observed")
    if len(parts) > 1:
        for n, (c, y) in enumerate(zip(model.components, parts)):
            ax.plot(data.q, y, "--", color=f"C{n % 10}", lw=0.9, label=c.name)
    if model.background > 0:
        ax.axhline(model.background, color="0.6", lw=0.8, label="background")
    ax.plot(data.q, calculated, "C3", lw=1.1, label="calculated")
    span = data.y[good].min(), data.y[good].max()
    ax.set(xscale="log", yscale="log", ylabel="intensity (cm⁻¹)", ylim=(span[0] / 3, span[1] * 3))
    ax.legend(frameon=False)
    low.axhline(0, color="0.6", lw=0.8)
    low.plot(data.q, (data.y - calculated) / data.esd, "k.", ms=3)
    low.set(xlabel="Q (Å⁻¹)", ylabel="left / esd")
    fig.savefig(path, dpi=180)


def plot_sizes(path, data, found, background):
    """A distribution of sizes, and the fit that it gives."""
    fig = _figure((9.5, 4))
    ax, right = fig.subplots(1, 2)
    width = np.diff(found.edges)
    ax.bar(found.edges[:-1], found.density, width, align="edge", color="C0", lw=0)
    if found.esd is not None:
        ax.errorbar(found.middle, found.density, found.esd / width, fmt="none", ecolor="0.4", lw=0.6)
        ax.set_ylim(0, 1.25 * found.density.max())
    ax.set(xscale="log", xlabel="diameter (Å)", ylabel="volume per Å of the diameter")
    good = data.y > 0
    right.errorbar(data.q[good], data.y[good], np.minimum(data.esd, 0.9 * data.y)[good], fmt="k.",
                   ms=3, lw=0.6, label="observed")
    right.plot(data.q, found.calculated, "C3", lw=1.1, label="calculated")
    if background > 0:
        right.axhline(background, color="0.6", lw=0.8, label="background")
    right.set(xscale="log", yscale="log", xlabel="Q (Å⁻¹)", ylabel="intensity (cm⁻¹)")
    right.legend(frameon=False)
    fig.savefig(path, dpi=180)


def plot_reflectivity(path, data, calculated, depths, fourth=False):
    """Reflectivities with those of the model, each a decade below the one before, what is left
    over the esds, and the profile of the scattering length density."""
    fig = _figure((10, 5.5))
    grid = fig.add_gridspec(4, 2, width_ratios=(5, 4))
    ax = fig.add_subplot(grid[:3, 0] if calculated else grid[:, 0])
    low = fig.add_subplot(grid[3, 0], sharex=ax) if calculated else None
    right = fig.add_subplot(grid[:, 1])
    lowest, highest = np.inf, 0
    drawn = []
    for n, (name, d) in enumerate(data.items()):
        times = 10.0**-n * (d.q**4 if fourth else 1)
        good = d.y > 0
        color = f"C{n % 10}"
        label = name + (f" / 10$^{{{n}}}$" if n else "")
        seen = (d.y * times)[good]
        lowest, highest = min(lowest, seen.min()), max(highest, seen.max())
        if name in calculated:
            esd = np.minimum(d.esd, 0.9 * np.abs(d.y))
            ax.errorbar(d.q[good], seen, (esd * times)[good], fmt=".", color=color, ms=3, lw=0.6,
                        label=label)
            ax.plot(d.q, calculated[name] * times, "k", lw=1, zorder=5)
            low.plot(d.q, (d.y - calculated[name]) / d.esd, ".", color=color, ms=3)
        else:
            ax.plot(d.q, d.y * times, color=color, lw=1.2, label=label)
        for color, names, same in drawn:                # one line for all that see the same
            if all(np.array_equal(a, b) for a, b in zip(same, depths[name])):
                names.append(name)
                break
        else:
            drawn.append((color, [name], depths[name]))
    for color, names, (z, rho, along, across) in drawn:
        names = ", ".join(names)
        right.plot(z, rho.real, color=color, lw=1.4, label=names)
        for y, dash in ((along, "--"), (across, ":")):
            if y.any():
                right.plot(z, y, dash, color=color, lw=1.1, label=("magnetic, along the field"
                           if dash == "--" else "magnetic, across it")
                           + (f" ({names})" if len(drawn) > 1 else ""))
    ax.set(yscale="log", ylabel="R Q⁴ (Å⁻⁴)" if fourth else "reflectivity",
           ylim=(lowest / 3, highest * 3))
    ax.legend(frameon=False)
    if low is not None:
        ax.tick_params(labelbottom=False)
        low.axhline(0, color="0.6", lw=0.8)
        low.set(ylabel="left / esd")
    (low or ax).set(xlabel="Q (Å⁻¹)")
    right.set(xlabel="depth (Å)", ylabel="scattering length density (10⁻⁶ Å⁻²)")
    bottom, top = right.get_ylim()                      # room for the legend above the curves
    right.set_ylim(bottom, top + 0.06 * (top - bottom) * (1 + len(right.lines)))
    right.legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=180)


def plot_fringes(path, d, height, found):
    """The transform of the fringes, its maxima marked."""
    fig = _figure((7, 4))
    ax = fig.add_subplot()
    ax.plot(d, height, "C0", lw=1.2)
    for x, h in found:
        ax.annotate(f"{x:.0f} Å", (x, h), (0, 4), textcoords="offset points", ha="center")
    end = min(d[-1], 2.5 * max((x for x, _ in found), default=d[-1]))
    ax.set(xlabel="distance between interfaces (Å)", ylabel="height", xlim=(0, end),
           ylim=(0, 1.15 * height.max()))
    fig.savefig(path, dpi=180)


def plot_total(path, out, density):
    """From the intensity to G(r)."""
    fig = _figure((8, 9 if out.measured is not None else 6.5))
    axes = list(fig.subplots(3 if out.measured is not None else 2, 1))
    if out.measured is not None:
        ax = axes.pop(0)
        ax.plot(out.q, out.measured, "k", lw=0.7, label="measured, on the scale of one atom")
        ax.plot(out.q, out.expected, "C3", lw=1, label="atoms without order")
        ax.set(xlabel="Q (1/Å)", ylabel="intensity", xlim=(0, out.qmax),
               ylim=(0, 2 * out.expected.max()))
        ax.legend(frameon=False)
    ax = axes.pop(0)
    ax.axhline(0, color="0.7", lw=0.7)
    ax.plot(out.q, out.F, "C0", lw=0.7)
    ax.set(xlabel="Q (1/Å)", ylabel="F(Q) (1/Å)", xlim=(0, out.qmax))
    ax = axes.pop(0)
    ax.plot(out.r, out.G, "C0", lw=0.8, label="G(r)")
    ax.plot(out.r, -4 * np.pi * density * out.r, "C3--", lw=0.8, label="no pairs of atoms")
    ax.axvline(out.rmin, color="0.7", lw=0.7)
    top, bottom = out.G[out.r > out.rmin].max(), out.G[out.r > out.rmin].min()
    ax.set(xlabel="r (Å)", ylabel="G(r) (1/Å²)", xlim=(0, out.r[-1]),
           ylim=(1.15 * bottom, 1.08 * top))
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(path, dpi=180)


def plot_magnetic_total(path, out, rmin):
    """From the magnetic intensity to d(r) and f(r)."""
    curves = [("d(r)", out.d, "C0")] + ([("f(r)", out.f, "C2")] if out.f is not None else [])
    fig = _figure((8, 3 + 3 * len(curves)))
    axes = list(np.atleast_1d(fig.subplots(1 + len(curves), 1)))
    ax = axes.pop(0)
    ax.axhline(0, color="0.7", lw=0.7)
    ax.plot(out.q, out.intensity, "k", lw=0.7, label="measured")
    if out.alone is not None:
        ax.plot(out.q, out.alone, "C3--", lw=1, label="single atoms")
        ax.legend(frameon=False)
    ax.set(xlabel="Q (1/Å)", ylabel="magnetic intensity", xlim=(0, out.q[-1]))
    for ax, (name, y, colour) in zip(axes, curves):
        ax.axhline(0, color="0.7", lw=0.7)
        ax.plot(out.r, y, colour, lw=0.8)
        ax.axvline(rmin, color="0.7", lw=0.7)
        beyond = y[out.r > rmin]
        room = 0.1 * np.ptp(beyond)
        ax.set(xlabel="r (Å)", ylabel=name, xlim=(0, out.r[-1]),
               ylim=(beyond.min() - room, beyond.max() + room))
    fig.savefig(path, dpi=180)


def plot_check(path, parts, wilson=None):
    """For each (name, normal probability plot, axis, x, intensities, differences) that plot and
    how chi^2 grows through the data; and Wilson's plot, with the distribution of E^2."""
    rows = len(parts) + (wilson is not None)
    fig = _figure((9.5, 3.3 * rows))
    axes = fig.subplots(rows, 2, squeeze=False, width_ratios=(1, 1.7) if wilson is None else None)
    for (left, right), (name, plot, axis, x, y, delta) in zip(axes, parts):
        ends = np.array([plot.expected[0], plot.expected[-1]])
        left.plot(ends, ends, color="0.6", lw=0.8, label="normal, right esds")
        left.plot(ends, plot.intercept + plot.slope * ends, "C3", lw=0.8,
                  label=f"slope {plot.slope:.2f}, intercept {plot.intercept:.2f}")
        left.plot(plot.expected, plot.found, "k.", ms=2)
        left.set(xlabel="expected difference (esds)", ylabel="difference (esds)", title=name)
        left.legend(frameon=False, fontsize=8)
        grown = np.cumsum(delta**2)
        if y is not None:
            right.plot(x, y / y.max(), color="0.6", lw=0.5, label="intensity")
        right.plot(x, grown / grown[-1], "C0", lw=1.2, label="how it adds up")
        right.plot(x, np.arange(1, len(x) + 1) / len(x), "C0:", lw=0.8,
                   label="if the misfit were the same everywhere")
        right.set(xlabel=axis, ylabel="part of chi$^2$", ylim=(-0.02, 1.04), xlim=(x[0], x[-1]))
        right.legend(frameon=False, fontsize=8, loc="upper left")
    if wilson is not None:
        left, right = axes[-1]
        left.plot(wilson.s2, wilson.log, "k.", ms=5)
        ends = np.array([0, wilson.s2[-1]])
        left.plot(ends, np.log(wilson.scale) - 2 * wilson.B * ends, "C3", lw=0.9,
                  label=f"B = {wilson.B:.2f} Å$^2$")
        left.set(xlabel="(sin $\\theta$ / $\\lambda$)$^2$ (1/Å$^2$)",
                 ylabel="ln (mean I / $\\Sigma$ f$^2$)", title="Wilson's plot")
        left.legend(frameon=False)
        z = np.linspace(0, 1, 51)
        right.plot(z, np.searchsorted(np.sort(wilson.E2), z) / len(wilson.E2), "k", lw=1.2,
                   label="measured")
        right.plot(z, [math.erf(math.sqrt(v / 2)) for v in z], "C0--", lw=0.9, label="with a centre")
        right.plot(z, 1 - np.exp(-z), "C3--", lw=0.9, label="without a centre")
        right.set(xlabel="E$^2$", ylabel="part of the reflections below", ylim=(0, None))
        right.legend(frameon=False)
    fig.savefig(path, dpi=180)


def plot_curves(path, curves):
    """(name, kind, x, observed, calculated) of each measured curve of a box, and what is left."""
    labels = {"G": ("r (Å)", "G(r) (barn)"), "D": ("r (Å)", "D(r) (Å⁻²)"),
              "F": ("Q (Å⁻¹)", "F(Q) (barn)"), "S": ("Q (Å⁻¹)", "S(Q) − 1"),
              "Bragg": ("position in the pattern", "intensity")}
    fig = _figure((9, 0.6 + 2.6 * len(curves)))
    for ax, (name, kind, x, y, calculated) in zip(fig.subplots(len(curves), squeeze=False)[:, 0],
                                                  curves):
        ax.plot(x, y, "k+", ms=3, mew=0.5, label="observed")
        ax.plot(x, calculated, "C3", lw=1, label="box")
        left = y - calculated
        ax.plot(x, left + min(y.min(), calculated.min()) - 1.1 * left.max(), "C0", lw=0.7,
                label="difference")
        ax.set(title=name, xlabel=labels[kind][0], ylabel=labels[kind][1], xlim=(x[0], x[-1]))
        ax.legend(frameon=False, ncols=3)
    fig.savefig(path, dpi=180)


def plot_box(path, r, partials, bonds, angles):
    """The pairs of a box at each distance, its bonds and its angles."""
    small = [(bonds, "bond (Å)", 40), (angles, "angle (°)", 60)]
    small = [s for s in small if s[0]]
    fig = _figure((9, 1.2 + 1.5 * len(partials) + 2.8 * bool(small)))
    parts = fig.subfigures(1 + bool(small), 1, squeeze=False,
                           height_ratios=[1.5 * len(partials) + 0.6] + [2.8] * bool(small))[:, 0]
    axes = parts[0].subplots(len(partials), 1, sharex=True, squeeze=False)[:, 0]
    for ax, (name, g) in zip(axes, partials.items()):
        # the shells next to zero have next to no volume: one pair there would hide the rest
        far = g[r > 1]
        ax.plot(r, g, "k", lw=0.7)
        ax.axhline(1, color="0.7", lw=0.7, zorder=0)
        ax.set(ylim=(0, 1.1 * far.max() if len(far) and far.max() > 0 else 1), xlim=(0, r[-1]))
        ax.set_title(name, loc="left", fontsize="medium")
        ax.set_ylabel("g(r)")
    axes[-1].set_xlabel("r (Å)")
    if small:
        for ax, (values, label, bins) in zip(parts[1].subplots(1, len(small), squeeze=False)[0],
                                             small):
            every = np.concatenate(list(values.values()))
            edges = np.linspace(every.min(), every.max() + 1e-6, bins + 1)
            for name, v in values.items():
                ax.hist(v, edges, histtype="step", label=name)
            ax.set(xlabel=label, ylabel="number")
            ax.legend(frameon=False)
    fig.savefig(path, dpi=180)


def plot_rods(path, rods):
    """(h, k, l, intensity) of rods of reciprocal space, one below the other."""
    fig = _figure((9, 0.8 + 2.2 * len(rods)))
    for ax, (h, k, x, y) in zip(fig.subplots(len(rods), squeeze=False)[:, 0], rods):
        ax.semilogy(x, np.maximum(y, 1e-6 * y.max()), "k", lw=0.8)
        ax.set(title=f"{h} {k} l", xlim=(x[0], x[-1]), ylabel="|F|² per layer")
    ax.set_xlabel("l")
    fig.savefig(path, dpi=180)


def plot_area(path, rods, height, title, decades=4.0):
    """An electron diffraction pattern of rods (distance from the centre, l, intensity), `height`
    being the length of c*: spots and streaks, their blackness going as the logarithm."""
    step = min((abs(a[0] - b[0]) for a, b in zip(rods, rods[1:])), default=height)
    wide = max(abs(d) for d, *_ in rods) + step / 2
    y = rods[0][1] * height
    x = np.linspace(-wide, wide, 1000)
    picture = np.zeros((len(y), len(x)))
    for d, _, value in rods:
        value = np.where(abs(y) < 0.2 * height, 0, value) if d == 0 else value    # the beam
        picture += np.outer(value, np.exp(-0.5 * ((x - d) / (0.03 * step)) ** 2))
    top = picture.max()
    if not top > 0:
        raise ValueError("no intensity here")
    fig = _figure((7, 7 * min(2.0, y[-1] / wide) + 0.6))
    ax = fig.add_subplot()
    ax.imshow(np.log10(np.maximum(picture / top, 10**-decades)), origin="lower", cmap="Greys",
              extent=(-wide, wide, y[0], y[-1]), aspect="equal", interpolation="bilinear")
    ax.plot(0, 0, "o", mfc="none", mec="C3", ms=8)
    ax.set(xlabel="distance from c* (Å⁻¹)", ylabel="along c* (Å⁻¹)", title=title)
    fig.savefig(path, dpi=180)


def plot_layers(path, stacked, sequences, view, wide=16.0):
    """Sequences [(title, kinds)] of the layers of a Stacked, seen along u a + v b, `view`, the
    stacking running to the right."""
    from scipy.spatial import cKDTree

    from .geometry import element
    c = stacked.cell
    direct, thick = c.direct, c.lengths[2]
    look = view @ direct[:2]
    across = np.cross(direct[2], look)
    across /= np.linalg.norm(across)
    corners = np.array([[i, j] for i in range(-12, 13) for j in range(-12, 13)])
    near = corners[np.linalg.norm(corners @ direct[:2], axis=1) < wide]
    longest = max(len(kinds) for _, kinds in sequences)
    fig = _figure((min(16, max(6, 0.12 * thick * longest + 1.5)),
                   0.4 + len(sequences) * 0.16 * wide))
    for ax, (title, kinds) in zip(fig.subplots(len(sequences), squeeze=False)[:, 0], sequences):
        places, points, radius, colour = stacked.places(kinds), [], [], []
        for k, at in zip(kinds, places):
            layer = stacked.layers[stacked.source[k]]
            for a in layer.atoms:
                for sign, _ in layer.images(a):
                    x = at + sign * a.x
                    x[:2] -= np.floor(x[:2])
                    points.append(np.c_[near + x[:2], np.full(len(near), x[2])] @ direct)
                    radius += [element(a).covalent_r] * len(near)
                    colour += [k] * len(near)
        points, radius, colour = np.vstack(points), np.array(radius), np.array(colour)
        flat = np.c_[points[:, 2], points @ across]
        pairs = cKDTree(points).query_pairs(2 * radius.max() + 0.3, output_type="ndarray")
        far = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
        pairs = pairs[(far < radius[pairs].sum(1) + 0.3) & (far > 0.4)]
        pairs = pairs[(abs(flat[pairs][:, :, 1]) < wide / 2 + 2).any(1)]
        ends = np.unique(np.round(flat[pairs], 2), axis=0)
        gap = np.full((len(ends), 1), np.nan)
        ax.plot(np.hstack([ends[:, :, 0], gap]).ravel(), np.hstack([ends[:, :, 1], gap]).ravel(),
                color="0.6", lw=0.8, zorder=1)
        shown, first = np.unique(np.round(np.c_[flat, colour], 2), axis=0, return_index=True)
        for k in sorted(set(kinds)):
            pick = shown[:, 2] == k
            ax.scatter(shown[pick, 0], shown[pick, 1], s=14 * radius[first[pick]] ** 2,
                       color=f"C{k}", zorder=2, label=stacked.layers[k].name)
        for k, at in zip(kinds, places):
            if longest * max(len(la.name) for la in stacked.layers) <= 80:
                ax.annotate(stacked.layers[k].name, (at[2] * thick, 0), xytext=(0, -9),
                            xycoords=("data", "axes fraction"), textcoords="offset points",
                            ha="center", fontsize="small", color=f"C{k}", annotation_clip=False)
        ax.set(aspect="equal", ylim=(-wide / 2, wide / 2), xticks=[], yticks=[],
               xlim=(points[:, 2].min() - 1, points[:, 2].max() + 1))
        ax.set_title(title, loc="left", fontsize="medium")
    fig.savefig(path, dpi=180)


def plot_faults(path, x, values, curves, across, label):
    """Patterns for several values of a probability, one above the other, as square roots."""
    from matplotlib import colormaps
    roots = [np.sqrt(np.maximum(y, 0)) for y in curves]
    step = 0.3 * max(y.max() - y.min() for y in roots)
    fig = _figure((9, max(5, 0.45 * len(roots) + 2)))
    ax = fig.add_subplot()
    for k, (value, y) in enumerate(zip(values, roots)):
        ax.plot(x, y - y.min() + k * step, lw=0.8,
                color=colormaps["viridis"](0.85 * k / max(len(roots) - 1, 1)))
        ax.annotate(f"{value:g}", (x[-1], k * step), xytext=(4, 0), textcoords="offset points",
                    va="center", annotation_clip=False)
    ax.set(xlabel=across, ylabel="square root of the intensity, shifted", yticks=[],
           xlim=(x[0], x[-1]), title=f"numbers at the right: {label}")
    fig.savefig(path, dpi=180)


def plot_clusters(path, found, outlying):
    """Distances between patterns, the patterns as points, the tree and the steps in the order
    given. A cluster has one colour, a pattern that lies outside of all a black ring."""
    from scipy.cluster.hierarchy import dendrogram
    fig = _figure((11, 9))
    (one, two), (three, four) = fig.subplots(2, 2)
    n = len(found.labels)
    image = one.imshow(found.distances, cmap="viridis", interpolation="nearest",
                       extent=(0.5, n + 0.5, n + 0.5, 0.5))
    one.set(xlabel="pattern", ylabel="pattern", title="distances")
    fig.colorbar(image, ax=one)
    x = np.pad(found.places, ((0, 0), (0, max(0, 2 - found.places.shape[1]))))
    shares = [*found.shares, 0, 0]
    marks = "osD^v<>Pp*hX"
    for c in range(1, found.number + 1):
        m = found.members(c)
        style = {"color": f"C{(c - 1) % 10}", "marker": marks[(c - 1) % len(marks)]}
        two.scatter(x[m, 0], x[m, 1], s=30, label=f"{c}: {len(m)}", **style)
        k = m[m > 0]
        four.scatter(k + 1, found.distances[k, k - 1], s=20, **style)
    if outlying is not None and outlying.any():
        two.scatter(x[outlying, 0], x[outlying, 1], s=110, facecolors="none", edgecolors="k",
                    label="outliers")
    named = {found.typical(c) for c in range(1, found.number + 1)}
    if outlying is not None and outlying.sum() <= 12:
        named |= set(np.flatnonzero(outlying))
    for k in named:
        two.annotate(str(k + 1), x[k, :2], xytext=(7, 6), textcoords="offset points", fontsize=8)
    two.set(xlabel=f"first direction, {100 * shares[0]:.0f} % of the variation",
            ylabel=f"second, {100 * shares[1]:.0f} %", title="patterns as points")
    two.legend(title="clusters", frameon=False, fontsize=8)
    dendrogram(found.tree, ax=three, orientation="right", labels=[str(k + 1) for k in range(n)],
               color_threshold=0, above_threshold_color="0.3", leaf_font_size=7 if n <= 60 else 3)
    for tick in three.get_yticklabels():
        tick.set_color(f"C{(found.labels[int(tick.get_text()) - 1] - 1) % 10}")
    three.set(xlabel="distance", ylabel="pattern", title="tree")
    four.plot(np.arange(2, n + 1), np.diag(found.distances, -1), color="0.6", lw=0.8, zorder=0)
    four.set(xlabel="pattern", ylabel="distance", title="from the pattern before",
             ylim=(0, None))
    for ax in (two, four):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200)


def plot_layers_of_maps(path, cell, panels, across):
    """Layers of maps of reciprocal space, and of three-dimensional pair functions, in their true
    shape: (map, (which axis, where on it), title) each."""
    down = -(-len(panels) // across)
    fig = _figure((4.4 * across, 4.0 * down))
    spots, tops = fig.subplots(down, across, squeeze=False).ravel(), {}
    drawn = []
    for m, (axis, at), title in panels:
        direct = hasattr(m, "u")
        axes = m.u if direct else m.axes()
        k = int(np.argmin(abs(axes[axis] - at)))
        a, b = (i for i in range(3) if i != axis)
        basis = cell.direct if direct else cell.reciprocal * 2 * np.pi
        long = np.linalg.norm(basis, axis=1)
        angle = np.arccos(np.clip(basis[a] @ basis[b] / long[a] / long[b], -1, 1))
        A, B = np.meshgrid(axes[a], axes[b], indexing="ij")
        x = A * long[a] + B * long[b] * np.cos(angle)
        y = B * long[b] * np.sin(angle)
        v = np.take(m.values, k, axis=axis)
        signed = direct or "difference" in title
        seen = abs(v[np.isfinite(v)])
        if direct:                       # the origin is far stronger than all the rest
            seen = abs(v[np.hypot(x, y) > 1.5])
        top = np.quantile(seen, 0.999 if signed else 0.99) if len(seen) else 1.0
        if direct or not signed:
            top = tops.setdefault(direct, top)           # all of a kind on the scale of the first
        elif False in tops:
            top = tops[False] / 4
        where = f"{'uvw'[axis] if direct else 'hkl'[axis]} = {axes[axis][k]:g}"
        drawn.append((x, y, v, top or 1.0, signed, direct, f"{title}, {where}", (axis, a, b)))
    for ax, (x, y, v, top, signed, direct, title, (axis, a, b)) in zip(spots, drawn):
        shown = ax.pcolormesh(x, y, v, cmap="RdBu_r" if signed else "Blues", shading="nearest",
                              vmin=-top if signed else 0, vmax=top, rasterized=True)
        unit = "Å" if direct else "Å⁻¹"
        names = "abc" if direct else ("a*", "b*", "c*")
        ax.set(aspect="equal", title=title, xlabel=f"along {names[a]} ({unit})",
               ylabel=f"across ({unit})")
        fig.colorbar(shown, ax=ax, shrink=0.85, extend="both" if signed else "max")
    for ax in spots[len(drawn):]:
        ax.set_visible(False)
    fig.savefig(path, dpi=180)
