"""Which of many patterns are alike: distances between them, groups and outliers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.cluster.vq import ClusterError, kmeans2
from scipy.spatial.distance import pdist, squareform

DISTANCES = ("euclidean", "correlation", "cosine", "cityblock", "chebyshev", "canberra",
             "braycurtis")
LINKAGES = ("average", "complete", "single", "ward", "weighted", "centroid", "median")
SCALES = ("none", "sum", "max")
METHODS = ("tree", "means", "affinity", "shift", "spectral")
OUTLYING = {"density": 1.5, "forest": 0.6, "border": 1.001}        # above these a pattern is outside
LEAST = 5                            # patterns, to say that one of them is an outlier


def together(patterns, limits=None, scale="none"):
    """(x, intensities) of patterns [(x, y)] on the points of the first between the limits, those
    of the others interpolated if they lie elsewhere, in the range that all of them cover."""
    first = np.asarray(patterns[0][0], float)
    low = max(min(x) for x, _ in patterns)
    high = min(max(x) for x, _ in patterns)
    if limits is not None:
        low, high = max(low, limits[0]), min(high, limits[1])
    grid = np.sort(first[(first >= low) & (first <= high)])
    if len(grid) < 2:
        raise ValueError(f"the patterns share fewer than two points between {low:g} and {high:g}")
    rows = []
    for x, y in patterns:
        order = np.argsort(x, kind="stable")
        rows.append(np.interp(grid, np.asarray(x, float)[order], np.asarray(y, float)[order]))
    rows = np.array(rows)
    if scale != "none":
        by = rows.sum(axis=1) if scale == "sum" else rows.max(axis=1)
        if not (by > 0).all():
            raise ValueError(f"pattern {np.argmin(by) + 1} has no positive {scale} to scale it by")
        rows *= (by.mean() / by)[:, None]
    return grid, rows


def distances(rows, kind="euclidean"):
    """The distance between every two patterns."""
    if kind not in DISTANCES:
        raise ValueError(f"unknown distance '{kind}' ({', '.join(DISTANCES)})")
    if kind in ("correlation", "cosine"):
        flat = np.ptp(rows, axis=1) if kind == "correlation" else abs(rows).max(axis=1)
        if (flat == 0).any():
            raise ValueError(f"pattern {np.argmin(flat) + 1} is flat: it has no {kind}")
    return np.maximum(squareform(pdist(rows, kind), checks=False), 0.0)


def places(D):
    """(coordinates, shares): the points whose distances are nearest to these, their axes in the
    order of the variation along them, and the share of each. For euclidean distances these are the
    principal components of the patterns."""
    n = len(D)
    centre = np.eye(n) - 1 / n
    w, V = np.linalg.eigh(-centre @ D**2 @ centre / 2)
    w, V = w[::-1], V[:, ::-1]
    keep = w > 1e-12 * max(w[0], 1e-300)
    x = V[:, keep] * np.sqrt(w[keep])
    x *= np.where(x[abs(x).argmax(axis=0), np.arange(x.shape[1])] < 0, -1.0, 1.0)
    return x, w[keep] / max(w[keep].sum(), 1e-300)


def silhouettes(D, labels):
    """How much nearer each pattern is to its own cluster than to the next one, from -1 to 1; 0 for
    one that is alone (P. J. Rousseeuw, J. Comput. Appl. Math. 20 (1987) 53)."""
    names = np.unique(labels)
    member = labels[:, None] == names
    size = member.sum(axis=0)
    total = D @ member
    own = member.argmax(axis=1)
    row = np.arange(len(D))
    inside = total[row, own] / np.maximum(size[own] - 1, 1)
    mean = total / size
    mean[row, own] = np.inf
    outside = mean.min(axis=1)
    top = np.maximum(inside, outside)
    return np.where((size[own] > 1) & (top > 0) & np.isfinite(top),
                    (outside - inside) / np.where(top > 0, top, 1), 0.0)


def _ordered(labels):
    """Numbers from 1 on, the largest cluster first, of equal ones that with the first member."""
    names, first, count = np.unique(labels, return_index=True, return_counts=True)
    order = np.lexsort((first, -count))
    rank = np.empty(len(names), int)
    rank[order] = np.arange(1, len(names) + 1)
    return rank[np.searchsorted(names, labels)]


def means(rows, number, starts=50, seed=0):
    """Clusters about their means: the best of so many random starts."""
    best = None
    rng = np.random.default_rng(seed)
    for _ in range(starts):
        try:
            centres, labels = kmeans2(rows, number, minit="++", missing="raise", seed=rng)
        except ClusterError:                             # a cluster lost all its members
            continue
        spread = ((rows - centres[labels])**2).sum()
        if best is None or spread < best[0] * (1 - 1e-12):
            best = spread, labels
    if best is None:
        raise ValueError(f"the patterns do not fall into {number} clusters")
    return _ordered(best[1])


def affinity(D, preference=None, damping=0.5, cycles=1000, steady=15):
    """Clusters about patterns that stand for others: messages of how well one would do for another
    go to and fro until they agree on who does (B. J. Frey & D. Dueck, Science 315 (2007) 972). The
    likeness is minus the distance squared, that of a pattern with itself the median; one that is
    more negative gives fewer clusters."""
    n = len(D)
    S = -D**2
    away = S[~np.eye(n, dtype=bool)]
    if not np.ptp(away):
        raise ValueError("affinity: every two patterns are equally far from each other")
    S[np.diag_indices(n)] = np.median(S) if preference is None else preference
    # equal likenesses would make the messages swing for ever
    S = S + 1e-12 * abs(away).max() * np.random.default_rng(0).standard_normal((n, n))
    fit, room, row, held, last = np.zeros((n, n)), np.zeros((n, n)), np.arange(n), 0, None
    for _ in range(cycles):
        both = room + S
        best = both.argmax(axis=1)
        top = both[row, best]
        both[row, best] = -np.inf
        rival = np.repeat(top[:, None], n, 1)
        rival[row, best] = both.max(axis=1)
        fit = damping * fit + (1 - damping) * (S - rival)
        backed = np.maximum(fit, 0)
        backed[row, row] = fit[row, row]
        new = backed.sum(axis=0) - backed
        own = new[row, row].copy()
        new = np.minimum(new, 0)
        new[row, row] = own
        room = damping * room + (1 - damping) * new
        now = np.flatnonzero(np.diag(fit) + np.diag(room) > 0)
        held = held + 1 if last is not None and np.array_equal(now, last) else 0
        last = now
        if held >= steady and len(now):
            break
    else:
        raise ValueError("affinity: the patterns do not agree on which of them stand for the others")
    label = S[:, now].argmax(axis=1)
    label[now] = np.arange(len(now))
    for c in range(len(now)):                           # the best one of each, then once more
        m = np.flatnonzero(label == c)
        now[c] = m[S[np.ix_(m, m)].sum(axis=0).argmax()]
    label = S[:, now].argmax(axis=1)
    label[now] = np.arange(len(now))
    return _ordered(label)


def shifted(x, width=None, cycles=300):
    """Clusters about the places where the patterns lie densest: from every pattern to the mean of
    those within `width`, and on until it stays (D. Comaniciu & P. Meer, IEEE Trans. Pattern Anal.
    24 (2002) 603). Without a width, the mean distance to the nearest three tenths of them."""
    D = squareform(pdist(x))
    if width is None:
        width = np.sort(D, axis=1)[:, max(1, int(0.3 * len(x))) - 1].mean()
    if not width > 0:
        raise ValueError("--width is a distance above nothing")
    found = []
    for at in x:
        for _ in range(cycles):
            near = np.linalg.norm(x - at, axis=1) <= width
            new = x[near].mean(axis=0)
            far = np.linalg.norm(new - at)
            at = new
            if far <= 1e-3 * width:
                break
        found.append((int((np.linalg.norm(x - at, axis=1) <= width).sum()), tuple(at)))
    centres = []
    for _, at in sorted(found, reverse=True):
        if all(np.linalg.norm(np.subtract(at, c)) > width for c in centres):
            centres.append(at)
    return _ordered(np.linalg.norm(x[:, None] - np.array(centres)[None], axis=2).argmin(axis=1))


class Links:
    """Clusters of patterns that hang together through others, each like the next, though the ends
    of the chain are not alike: a phase whose cell changes along a series. A pattern is linked to its
    nearest neighbours and to those whose neighbour it is, by a likeness that falls off with the
    distance over that of the last neighbour (L. Zelnik-Manor & P. Perona, Adv.
    Neural Inf. Process. Syst. 17 (2004) 1601); the largest eigenvectors of its matrix, scaled by
    rows and columns, show the parts (A. Y. Ng et al., the same 14 (2001) 849)."""

    def __init__(self, D, neighbour=None):
        n = len(D)
        k = min(4, max(2, n // 6)) if neighbour is None else neighbour
        if not 1 <= k < n:
            raise ValueError(f"the neighbours of a pattern are 1 to {n - 1}")
        reach = np.maximum(np.sort(D, axis=1)[:, k], 1e-10 * max(D.max(), 1e-300))
        near = D <= reach[:, None]
        likeness = np.where(near | near.T, np.exp(-D**2 / (reach[:, None] * reach)), 0)
        likeness[np.diag_indices(n)] = 0
        by = 1 / np.sqrt(np.maximum(likeness.sum(axis=1), 1e-300))
        w, V = np.linalg.eigh(by[:, None] * likeness * by)
        self.values, self.vectors = w[::-1], V[:, ::-1]

    def gaps(self, most):
        """{number of clusters: how many times more likeness would be cut by one cluster more}:
        1 - eigenvalue is about what is cut, and next to nothing between true clusters. Steps of
        the eigenvalues themselves would be misled by a long chain, which falls off slowly."""
        cut = np.maximum(1 - self.values, 1e-4)
        return {k: float(cut[k] / cut[k - 1]) for k in range(2, most + 1)}

    def cut(self, number):
        v = self.vectors[:, :number]
        return means(v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None], number)


def lonely(rows, trees=300, most=256, seed=0):
    """How few cuts at random points of the pattern and random intensities part each pattern from
    all others: about 0.5 for one among many, towards 1 for one that is easily cut off (F. T. Liu,
    K. M. Ting & Z.-H. Zhou, ICDM 2008, 413). Points at which the patterns differ more are taken
    more often, or the many without a peak would drown the others (S. Guha et al., Proc. Mach.
    Learn. Res. 48 (2016) 2712)."""
    n = len(rows)
    size = min(n, most)
    rng = np.random.default_rng(seed)

    def usual(m):
        """The mean depth of m patterns that nothing tells apart."""
        m = np.maximum(m, 1)
        return np.where(m > 2, 2 * (np.log(np.maximum(m - 1, 1)) + np.euler_gamma) - 2 * (m - 1) / m,
                        np.where(m == 2, 1.0, 0.0))

    depth, limit = np.zeros(n), int(np.ceil(np.log2(max(size, 2))))
    for _ in range(trees):
        todo = [(rng.choice(n, size, replace=False), np.arange(n), 0)]
        while todo:
            of, going, at = todo.pop()
            if not len(going):
                continue
            part = rows[of]
            low = part.min(axis=0)
            wide = part.max(axis=0) - low
            if at >= limit or len(of) <= 1 or not wide.any():
                depth[going] += at + usual(len(of))
                continue
            up = np.cumsum(wide)
            k = min(np.searchsorted(up, rng.uniform(0, up[-1]), "right"), len(up) - 1)
            cut = low[k] + wide[k] * rng.uniform()
            left, goes = part[:, k] <= cut, rows[going, k] <= cut
            todo += [(of[left], going[goes], at + 1), (of[~left], going[~goes], at + 1)]
    return 2.0 ** (-depth / trees / usual(size))


def outside(D, share=0.1, width=None, accuracy=1e-6):
    """The smooth border that leaves about `share` of the patterns outside (B. Scholkopf et al.,
    Neural Comput. 13 (2001) 1443): above 1 outside of it, below 1 inside. The likeness of two is
    a Gaussian of their distance whose width is the root of the mean square distance."""
    n = len(D)
    if not 0 < share <= 1:
        raise ValueError("the share outside is above 0 and up to 1")
    square = (D**2).sum() / n**2 if width is None else 2 * width**2
    if not square > 0:
        raise ValueError("the patterns are all alike")
    K = np.exp(-2 * D**2 / square) if width is None else np.exp(-D**2 / square)
    weight, total = np.zeros(n), share * n
    weight[:int(total)] = 1
    if total > int(total):
        weight[int(total)] = total - int(total)
    slope = K @ weight
    for _ in range(100 * n + 10000):                    # two weights at a time, those most wrong
        up, down = weight < 1 - 1e-12, weight > 1e-12
        if not up.any() or not down.any():
            break
        i = np.flatnonzero(up)[slope[up].argmin()]
        j = np.flatnonzero(down)[slope[down].argmax()]
        if slope[j] - slope[i] < accuracy:
            break
        step = (slope[j] - slope[i]) / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        step = min(step, 1 - weight[i], weight[j])
        weight[i] += step
        weight[j] -= step
        slope += step * (K[i] - K[j])
    on = (weight > 1e-9) & (weight < 1 - 1e-9)
    if on.any():
        border = slope[on].mean()
    else:
        high = slope[weight <= 1e-9].min(initial=np.inf)
        low = slope[weight >= 1 - 1e-9].max(initial=-np.inf)
        border = (low + high) / 2 if np.isfinite(low + high) else min(max(low, -np.inf), high)
    return border / slope


def outlying(D, neighbours=None):
    """How much thinner the patterns lie about each one than about its nearest neighbours: about 1
    in a cluster, more outside of all (M. M. Breunig et al., SIGMOD Record 29 (2000) 93)."""
    n = len(D)
    if n < LEAST:
        raise ValueError(f"outliers need {LEAST} patterns at least")
    k = min(20, max(2, n // 3)) if neighbours is None else neighbours
    if not 1 <= k < n:
        raise ValueError(f"the neighbours of a pattern are 1 to {n - 1}")
    away = D + np.diag(np.full(n, np.inf))
    near = np.argsort(away, axis=1, kind="stable")[:, :k]
    reach = np.take_along_axis(away, near[:, -1:], 1)[:, 0]
    path = np.maximum(np.take_along_axis(away, near, 1), reach[near]).mean(axis=1)
    path = np.maximum(path, 1e-10 * max(D.max(), 1e-300))        # copies of one pattern
    return path * (1 / path[near]).mean(axis=1)


@dataclass
class Groups:
    distances: np.ndarray            # (n, n)
    tree: np.ndarray                 # as of scipy's linkage
    labels: np.ndarray               # the cluster of each pattern, from 1 on
    silhouette: float                # mean of the patterns; nan for one cluster
    tried: dict                      # {number of clusters: its merit}, if it was looked for
    places: np.ndarray
    shares: np.ndarray
    faithful: float                  # correlation of the distances along the tree with the true

    @property
    def number(self):
        return int(self.labels.max())

    def members(self, cluster):
        return np.flatnonzero(self.labels == cluster)

    def typical(self, cluster):
        """The pattern with the smallest sum of distances to the others of its cluster."""
        m = self.members(cluster)
        return int(m[self.distances[np.ix_(m, m)].sum(axis=1).argmin()])


def groups(rows, kind="euclidean", linkage_method="average", number=None, method="tree", most=10,
           width=None, neighbours=None):
    """The patterns in `number` clusters, or in as many as give the largest silhouette or, for
    `spectral`, the widest gap. `affinity` and `shift` find the number by themselves."""
    n = len(rows)
    if method not in METHODS:
        raise ValueError(f"unknown method '{method}' ({', '.join(METHODS)})")
    if number is not None and method in ("affinity", "shift"):
        raise ValueError(f"'{method}' finds the number of clusters by itself")
    if width is not None and method != "shift":
        raise ValueError("a width is for the method 'shift'")
    if n < 3:
        raise ValueError("clusters need three patterns at least")
    if number is not None and not 1 <= number <= n:
        raise ValueError(f"{n} patterns make 1 to {n} clusters")
    D = distances(rows, kind)
    if linkage_method in ("ward", "centroid", "median") and kind != "euclidean":
        raise ValueError(f"the linkage '{linkage_method}' needs euclidean distances")
    tree = linkage(squareform(D, checks=False), linkage_method)
    if number is None and not D.any():
        raise ValueError("the patterns are all alike")
    x, shares = places(D)
    links = Links(D, neighbours) if method == "spectral" else None

    def cut(k):
        if method == "affinity":
            return affinity(D)
        if method == "shift":
            return shifted(x, width)
        if links:
            return links.cut(k) if k > 1 else np.ones(n, int)
        if method == "means":
            return means(rows, k)
        return _ordered(fcluster(tree, k, "maxclust"))

    tried = {}
    if links and number is None:
        tried = links.gaps(min(most, n - 1))
        number = max(tried, key=tried.get)
    elif number is None and method in ("tree", "means"):
        for k in range(2, min(most, n - 1) + 1):
            labels = cut(k)
            if labels.max() == k:
                tried[k] = float(silhouettes(D, labels).mean())
        if not tried:
            raise ValueError("the patterns are all alike")
        number = max(tried, key=tried.get)
    labels = cut(number)
    flat = squareform(D, checks=False)
    along = cophenet(tree)
    faithful = float(np.corrcoef(flat, along)[0, 1]) if np.ptp(flat) and np.ptp(along) else 1.0
    score = float(silhouettes(D, labels).mean()) if labels.max() > 1 else float("nan")
    return Groups(D, tree, labels, score, tried, x, shares, faithful)
