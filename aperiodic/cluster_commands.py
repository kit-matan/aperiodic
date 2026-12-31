"""aperiodic clusters: which of many patterns are alike, and which are like none."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import clusters
from .beside import powders
from .plots import plot_clusters
from .project import PowderProject, Project
from .readers import read


def _patterns(args):
    """[(name, x, y)] of files of patterns and of powder projects."""
    found = []
    for file in args.files:
        path = Path(file)
        if path.suffix.lower() in (".yaml", ".yml"):
            project = Project.load(path)
            if not isinstance(project, PowderProject):
                raise ValueError(f"{path}: not a powder project")
            found += [(pat.name, pat.x, pat.y) for pat in powders(project.patterns())]
        else:
            x, y, _ = read(path, bank=args.bank, tof=args.tof)
            found.append((path.name, x, y))
    return found


def _listed(numbers, most=20):
    """1-4, 7, 9 for a list of numbers."""
    runs = []
    for k in numbers:
        if runs and k == runs[-1][1] + 1:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    text = [f"{a}" if a == b else f"{a}-{b}" if b > a + 1 else f"{a}, {b}" for a, b in runs]
    return ", ".join(text[:most]) + (" ..." if len(text) > most else "")


def find_clusters(args):
    patterns = _patterns(args)
    grid, rows = clusters.together([p[1:] for p in patterns], args.limits, args.scale)
    method = "means" if args.means else args.method
    found = clusters.groups(rows, args.distance, args.linkage, args.number, method, args.most,
                            args.width, args.neighbours)
    n = len(patterns)
    print(f"{n} patterns, {len(grid)} points from {grid[0]:g} to {grid[-1]:g}, "
          f"{args.distance} distances")
    print("the patterns vary in " + ("one direction" if len(found.shares) == 1 or
                                     found.shares[0] > 0.9995 else "directions with shares of "
                                     + ", ".join(f"{100 * s:.1f}" for s in found.shares[:3])
                                     + " %"))
    if found.tried:
        merit = "what one more would cut" if method == "spectral" else "its silhouette"
        print(f"number of clusters and {merit}: "
              + ", ".join(f"{k} {v:.3f}" for k, v in found.tried.items()))
    score = "" if np.isnan(found.silhouette) else f", silhouette {found.silhouette:.3f}"
    print(f"{found.number} clusters{score}")
    for c in range(1, found.number + 1):
        m = found.members(c)
        print(f"  {c}: {len(m)} of {n}, typical {patterns[found.typical(c)][0]}: "
              f"{_listed(m + 1)}")
    if found.silhouette < 0.25 and method != "spectral":
        print("note: the clusters are hardly apart; the patterns may change without a step")
    factor = out = None
    if n >= clusters.LEAST:
        if args.outliers == "density":
            factor = clusters.outlying(found.distances, args.neighbours)
        elif args.outliers == "forest":
            factor = clusters.lonely(rows)
        else:
            factor = clusters.outside(found.distances, args.share)
        limit = clusters.OUTLYING[args.outliers] if args.outside is None else args.outside
        out = factor > limit
        print(f"outliers, above {limit:g}: " + (", ".join(
            f"{patterns[k][0]} ({k + 1}) {factor[k]:.{1 if args.outliers == 'density' else 2}f}"
            for k in np.flatnonzero(out)[np.argsort(-factor[out], kind="stable")]) or "none"))
    elif args.neighbours is not None:
        clusters.outlying(found.distances, args.neighbours)
    if args.output:
        _write(Path(args.output), patterns, found, factor, out)
    return 0


def _write(path, patterns, found, factor, out):
    path = path.with_suffix("") if path.suffix in (".txt", ".png") else path
    x = np.pad(found.places, ((0, 0), (0, max(0, 3 - found.places.shape[1]))))[:, :3]
    with open(f"{path}.txt", "w", encoding="utf-8") as f:
        f.write("# pattern cluster outlying first second third file\n")
        for k, (name, *_) in enumerate(patterns):
            f.write(f"{k + 1:4d} {found.labels[k]:3d} "
                    + (f"{factor[k]:8.3f} " if factor is not None else "       - ")
                    + " ".join(f"{v:12.5g}" for v in x[k]) + f"  {name}\n")
    np.savetxt(f"{path}.distances.txt", found.distances, fmt="%.6g")
    plot_clusters(f"{path}.png", found, out)
    print(f"wrote {path}.txt, {path}.distances.txt, {path}.png")


def add(sub):
    c = sub.add_parser("clusters", help="groups and outliers among many patterns of the same "
                       "kind, before any of them is refined")
    c.add_argument("files", nargs="+", help="patterns, or projects with patterns")
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"),
                   help="the range that is compared, in the units of the files")
    c.add_argument("--scale", default="none", choices=clusters.SCALES, help="bring the patterns "
                   "to the same sum or highest point first (none)")
    c.add_argument("--distance", default="euclidean", choices=clusters.DISTANCES,
                   help="between two patterns (euclidean); correlation and cosine do not see their "
                   "scales")
    c.add_argument("--linkage", default="average", choices=clusters.LINKAGES,
                   help="the distance between two groups of the tree (average)")
    c.add_argument("--number", type=int, help="of clusters; without it, the one with the largest "
                   "silhouette")
    c.add_argument("--most", type=int, default=10, help="without --number: look for so many at "
                   "most (10)")
    c.add_argument("--method", default="tree", choices=clusters.METHODS, help="branches of the "
                   "tree (tree), clusters about their means (k-means), about patterns that stand for "
                   "others (affinity propagation), about the densest places (mean shift), or of "
                   "patterns linked through others (spectral)")
    c.add_argument("--means", action="store_true", help="the same as --method means")
    c.add_argument("--width", type=float, help="--method shift: patterns so near count as one place")
    c.add_argument("--outliers", default="density", choices=clusters.OUTLYING, help="found by how "
                   "thin the patterns lie about one (density), how easily random cuts part it from "
                   "the others (isolation forest), or by a border about most of them (one-class "
                   "support vectors)")
    c.add_argument("--share", type=float, default=0.1, metavar="PART", help="--outliers border: "
                   "about so many of them lie outside (0.1)")
    c.add_argument("--neighbours", type=int, help="outliers by density: compare each "
                   "pattern with so many (a third of the patterns, 20 at most); --method spectral: "
                   "link it to so many (4 at most)")
    c.add_argument("--outside", type=float, help="outliers: so many times farther from their "
                   "neighbours than these from theirs (1.5); for the forest its value, 0.5 to 1 "
                   "(0.6), and for the border 1 on it")
    c.add_argument("--bank", type=int, help="of GSAS files with several")
    c.add_argument("--tof", action="store_true", help="GSAS files hold times of flight")
    c.add_argument("-o", "--output", help="name of the table, the distances and the drawing, "
                   "without ending")
    c.set_defaults(run=find_clusters)
