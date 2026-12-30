"""A film of a modulated structure: what an atom's surroundings go through from cell to cell.

In a modulated crystal every value of the phase t occurs somewhere, so running through t shows
all that the structure does.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .plots import _figure
from .views import Scene

AXES = "abc"


def view(cell, along):
    """Rows: right, up and towards the eye, looking down a lattice vector with the next one
    pointing right."""
    k = AXES.index(along)
    z = cell[k] / np.linalg.norm(cell[k])
    x = cell[(k + 1) % 3] - z * (cell[(k + 1) % 3] @ z)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def frames(structure, number=50, vector=1, cells=(1, 1, 1), complete=False):
    """The atoms at phases that cover a period of one modulation vector evenly."""
    d = structure.group.d
    if not structure.group.modulated:
        raise ValueError("only a modulated structure moves with t")
    if not 1 <= vector <= d:
        raise ValueError(f"there are {d} modulation vectors, not {vector}")
    for k in range(number):
        yield k / number, Scene(structure, k / number * np.eye(d)[vector - 1], cells,
                                complete).drawing()


def _draw(ax, scene, turn, scale):
    """The scene in Angstrom; `scale` is how many points one Angstrom has on paper."""
    from matplotlib.collections import EllipseCollection, LineCollection
    cell = np.array(scene["cell"])
    corners = np.array(np.meshgrid(*[[0, n] for n in scene["cells"]], indexing="ij"),
                       float).reshape(3, -1).T
    edges = [(corners[i] @ cell @ turn.T, corners[j] @ cell @ turn.T)
             for i in range(8) for j in range(i) if (corners[i] != corners[j]).sum() == 1]
    ax.add_collection(LineCollection([[p[:2], q[:2]] for p, q in edges], colors="0.6",
                                     linewidths=.8, zorder=0))
    places = np.array(scene["places"], float).reshape(-1, 3) @ turn.T
    sites = [scene["sites"][i] for i in scene["atoms"]]
    # from the back to the front: each atom with the halves of the bonds that end on it
    halves = {}
    for i, j in scene["bonds"]:
        middle = (places[i] + places[j]) / 2
        halves.setdefault(i, []).append(middle)
        halves.setdefault(j, []).append(middle)
    moments = np.array(scene["moments"], float).reshape(-1, 3) @ turn.T
    longest = np.linalg.norm(moments, axis=1).max(initial=0)
    for order, i in enumerate(np.argsort(places[:, 2])):
        p, site = places[i], sites[i]
        if i in halves:
            ax.add_collection(LineCollection([[p[:2], m[:2]] for m in halves[i]], zorder=order + 1,
                                             colors=site["colour"], linewidths=.16 * scale))
        r = .34 * site["radius"]
        ax.add_collection(EllipseCollection(
            [2 * r], [2 * r], [0], units="xy", offsets=[p[:2]], offset_transform=ax.transData,
            facecolors=site["colour"], edgecolors="0.2", linewidths=.6, zorder=order + 1.5,
            alpha=1 if site["occ"] > .999 else .6))
        if longest > 1e-3 and np.linalg.norm(moments[i]) > 1e-3:
            m = moments[i][:2] / longest * 1.6
            ax.annotate("", p[:2] + m / 2, p[:2] - m / 2, zorder=len(places) + 2,
                        arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5))


def film(path, structure, number=50, vector=1, cells=(1, 1, 1), along="b", complete=False,
         rate=15, width=6.0, title=""):
    """Write the film as .gif, or in any format that ffmpeg makes, such as .mp4."""
    from matplotlib.animation import FFMpegWriter, PillowWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Patch
    path = Path(path)
    pictures = list(frames(structure, number, vector, cells, complete))
    turn = view(structure.cell.direct, along)
    seen = [np.array(np.meshgrid(*[[0, n] for n in cells], indexing="ij"),
                     float).reshape(3, -1).T @ structure.cell.direct]
    seen += [np.array(s["places"], float).reshape(-1, 3) for _, s in pictures]
    flat = np.vstack(seen) @ turn.T[:, :2]
    low, high = flat.min(axis=0) - .8, flat.max(axis=0) + .8       # the same for all pictures
    size = width / max(high - low) * (high - low)
    fig = _figure((max(size[0], 2.5), size[1] + .6))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    writer = PillowWriter(fps=rate) if path.suffix.lower() == ".gif" else FFMpegWriter(fps=rate)
    if not writer.isAvailable():
        raise ValueError(f"{path.name}: films other than .gif need ffmpeg")
    kinds = {s["element"]: s["colour"] for _, p in pictures for s in p["sites"]}
    with writer.saving(fig, str(path), 100):
        for t, scene in pictures:
            ax.clear()
            _draw(ax, scene, turn, 72 * size[0] / (high - low)[0])
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal",
                   xticks=[], yticks=[])
            ax.set_frame_on(False)
            ax.set_title(f"{title + ', ' if title else ''}along {along}, t = {t:.2f}", fontsize=10)
            ax.legend(handles=[Patch(color=c, label=e) for e, c in kinds.items()], fontsize=8,
                      loc="upper center", bbox_to_anchor=(.5, 0), ncols=len(kinds), frameon=False)
            writer.grab_frame()
