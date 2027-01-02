"""Crystals of several parts that share a lattice: how the parts are turned against each other,
and which of their spots fall together."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .peaks import lattice_rotations

NEAR = .1                       # an index may be off by this much while parts are looked for
CLOSE = .04                     # and that of most spots of a part is off by less than this
TOGETHER = .3                   # spots whose profiles overlap more than this are taken as one


def _frames(a, b):
    """Right-handed frames [n, 3, 3], in columns, with a along the first axis and b in the plane."""
    e = a / np.linalg.norm(a, axis=1)[:, None]
    g = np.cross(a, b)
    g /= np.linalg.norm(g, axis=1)[:, None]
    return np.stack([e, np.cross(g, e), g], axis=2)


def _whole(x, R, inverse, allowed, near=NEAR):
    """The indices of x on a lattice turned by R, and which are close to whole and allowed."""
    h = x @ R @ inverse.T
    n = np.rint(h)
    return n, (abs(h - n) < near).all(axis=-1) & allowed(n.reshape(-1, 3)).reshape(n.shape[:-1])


def angle(R):
    """Of a rotation, in degrees."""
    s = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return np.degrees(np.arctan2(np.linalg.norm(s) / 2, (np.trace(R) - 1) / 2))


def symmetries(UB, within=.003):
    """The rotations [n, 3, 3] of space that leave the lattice as it is."""
    out = []
    for M in lattice_rotations(UB, within):
        u, _, v = np.linalg.svd(UB @ M @ np.linalg.inv(UB))
        out.append(u @ v)
    return np.array(out)


def apart(R, S, turns):
    """The smallest angle (degrees) between two parts, whichever of its equivalents is meant."""
    return min(angle(S.T @ R @ T) for T in turns)


def further(x, I, UB, allowed, known, least=20, share=.1, candidates=60000):
    """The rotation R of one more part whose lattice, R UB h, holds most of the spots `x` (1/A) of
    intensity I that the parts `known` leave over: (R, which of them), or None if there is none:
    if it holds less than `least` spots or the share `share` of them, or no more than chance, or if
    most of them are only roughly in place: satellites near their main reflections lie so on a
    lattice that is turned a little."""
    x = np.asarray(x, float)
    if len(x) < least:
        return None
    inverse, turns = np.linalg.inv(UB), symmetries(UB)
    far = np.linalg.norm(x, axis=1)
    # the bright ones first, which are seldom satellites, those near the origin before others
    order = np.lexsort((far, I < np.quantile(I, .6)))
    x, far = x[order], far[order]
    # each once: a few bright ones that others disturb may come back in every scan
    pairs = cKDTree(np.r_[x, -x]).query_pairs(.006, output_type="ndarray") % len(x)
    once = np.ones(len(x), bool)
    once[pairs.max(axis=1)[pairs[:, 0] != pairs[:, 1]]] = False
    once = np.flatnonzero(once)
    # pairs of spots near the origin and pairs of lattice points with their lengths and angle
    first = once[:40]
    top = far[first].max() * 1.02 + .01
    reach = np.ceil(np.linalg.norm(inverse, axis=1) * top).astype(int)
    grid = np.array(np.meshgrid(*[np.arange(-n, n + 1) for n in reach], indexing="ij")) \
        .reshape(3, -1).T
    v = grid @ UB.T
    size = np.linalg.norm(v, axis=1)
    keep = (size < top) & (size > 1e-6) & allowed(grid)
    v, size = v[keep], size[keep]
    fits = [np.flatnonzero(abs(size - r) < .003 + .003 * r) for r in far[first]]
    pairs = sorted((len(fits[m]) * len(fits[n]), m, n) for m in range(len(first)) for n in range(m)
                   if len(fits[m]) and len(fits[n])
                   and np.linalg.norm(np.cross(x[first[m]], x[first[n]]))
                   > .3 * far[first[m]] * far[first[n]])
    found, total = [], 0
    for _, m, n in pairs:
        if total > candidates:
            break
        a, b = first[m], first[n]
        p, q = (g.ravel() for g in np.meshgrid(fits[m], fits[n], indexing="ij"))
        want = np.arccos(np.clip(x[a] @ x[b] / far[a] / far[b], -1, 1))
        have = np.arccos(np.clip((v[p] * v[q]).sum(axis=1) / size[p] / size[q], -1, 1))
        yes = abs(want - have) < .015
        if yes.any():
            F = _frames(x[a:a + 1], x[b:b + 1])[0]
            found.append(F @ _frames(v[p[yes]], v[q[yes]]).swapaxes(1, 2))
            total += yes.sum()
    if not found:
        return None
    found = np.concatenate(found)
    near = x[once[:150]]
    score = np.concatenate([_whole(near, part, inverse, allowed)[1].sum(axis=1)
                            for part in np.array_split(found, len(found) // 2000 + 1)])
    chance = (2 * NEAR)**3 * allowed(grid).mean()
    best, tried = None, []
    for k in np.argsort(-score, kind="stable")[:400]:
        R = found[k]
        if any(apart(R, S, turns) < 1 for S in tried):
            continue
        tried.append(R)
        for part in (150, 400, 1000, len(x), len(x)):   # more of it as it gets better
            some = x[:part]
            n, ok = _whole(some, R, inverse, allowed)
            if ok.sum() < 6:
                break
            u, _, w = np.linalg.svd(some[ok].T @ (n[ok] @ UB.T))
            R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ w))]) @ w
        ok, close = (_whole(x, R, inverse, allowed, near)[1] for near in (NEAR, CLOSE))
        if best is None or close.sum() > best[2].sum():
            best = R, ok, close
        if len(tried) == 12:
            break
    R, ok, close = best
    if ok.sum() < max(least, share * len(x), 4 * chance * len(x)) or close.sum() < ok.sum() / 2 \
            or min(apart(R, S, turns) for S in known) < .4:
        return None
    out = np.zeros(len(x), bool)
    out[order] = ok
    return R, out


def through(x, I, UB, finer, allowed, known, least=10, within=.04):
    """The rotation R of one more part whose lattice, R UB h, lies on one of the lattices `finer`,
    which have points between those of UB as well (halves of its vectors): (R, which of the
    spots `x` it holds), or None. A twin by a rotation that the finer lattice has and the crystal's own lacks,
    as 120 degrees where two axes are nearly as 1 to the root of 3, puts half of its spots there,
    and these pass for satellites with half a lattice vector. Only such rotations are tried, so
    that a part is found which is too faint for `further`: `least` spots well in place, and
    eight times what chance puts there, are enough."""
    x = np.asarray(x, float)
    if len(x) < least:
        return None
    inverse, turns, own = np.linalg.inv(UB), symmetries(UB), symmetries(UB, within)
    far = np.linalg.norm(x, axis=1)
    order = np.lexsort((far, I < np.quantile(I, .6)))
    x = x[order]
    grid = np.array(np.meshgrid(*[np.arange(-4, 5)] * 3, indexing="ij")).reshape(3, -1).T
    chance = (2 * CLOSE)**3 * allowed(grid).mean()
    best, tried = None, []
    for R in [R for lattice in finer for R in symmetries(lattice, within)]:
        if apart(R, np.eye(3), own) < 1 or any(apart(R, S, turns) < 1 for S in tried):
            continue
        tried.append(R)
        for part in (150, 400, 1000, len(x), len(x)):
            some = x[:part]
            n, ok = _whole(some, R, inverse, allowed)
            if ok.sum() < 6:                        # the part's spots may not be the bright ones
                continue
            u, _, w = np.linalg.svd(some[ok].T @ (n[ok] @ UB.T))
            R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ w))]) @ w
        ok, close = (_whole(x, R, inverse, allowed, near)[1] for near in (NEAR, CLOSE))
        # not a known part, nor one that differs from it by what the lattice nearly allows
        if min(apart(R, S, own) for S in known) >= .4 and (best is None
                                                          or close.sum() > best[2].sum()):
            best = R, ok, close
    if best is None:
        return None
    R, ok, close = best
    if close.sum() < max(least, 8 * chance * len(x)) or close.sum() < ok.sum() / 2:
        return None
    out = np.zeros(len(x), bool)
    out[order] = ok
    return R, out


def simplest(R, UB, turns=None):
    """(R turned by a symmetry of the lattice, words that describe it): half a turn about a short
    vector of the crystal or its reciprocal lattice if there is one, or else the smallest angle."""
    turns = symmetries(UB) if turns is None else turns
    grid = np.array(np.meshgrid(*[np.arange(-4, 5)] * 3, indexing="ij")).reshape(3, -1).T
    grid = grid[(np.gcd.reduce(grid, axis=1) == 1)]
    A = np.linalg.inv(UB)
    axes = [(v / np.linalg.norm(v, axis=1)[:, None], np.linalg.norm(v, axis=1), kind)
            for v, kind in ((grid @ A, "[]"), (grid @ UB.T, "()"))]
    choice = None
    for T in turns:
        S = R @ T
        a = angle(S)
        w, vec = np.linalg.eig(S)
        axis = np.real(vec[:, np.argmin(abs(w - 1))])
        s = np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]])
        axis = axis * (-1 if axis @ s < 0 else 1)
        for v, size, kind in axes:
            off = np.degrees(np.arccos(np.clip(v @ axis, -1, 1)))
            cost = off + .1 * abs(grid).sum(axis=1)
            k = int(np.argmin(cost))
            half = 0 if abs(a - 180) < .7 else 1
            key = (half + (off[k] > .7), cost[k] if half == 0 else a, a)
            if choice is None or key < choice[0]:
                m = grid[k] * (-1 if half == 0 and grid[k][np.flatnonzero(grid[k])[0]] < 0 else 1)
                choice = key, S, a, off[k], kind[0] + " ".join(map(str, m)) + kind[1]
    _, S, a, off, name = choice
    return S, f"{a:.2f} degrees about {name}" + (f" ({off:.1f} degrees from it)" if off > .3 else "")


def overlaps(i, j, z, domain, wide, deep):
    """Pairs of spots of different parts and the overlap of their profiles, 0 to 1: `wide` is the
    width of a spot in pixels and `deep` that of each in images (standard deviations)."""
    if not len(i) or domain.max(initial=0) == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    # the images are compressed so that no pair with an overlap of 0.05 is missed
    scale = 4 * wide / (4 * np.maximum(np.quantile(deep, .99), 1e-9))
    pairs = cKDTree(np.c_[i, j, z * scale]).query_ball_point(np.c_[i, j, z * scale], 5 * wide)
    count = np.array([len(p) for p in pairs])
    a = np.repeat(np.arange(len(i)), count)
    b = np.concatenate([np.asarray(p, int) for p in pairs])
    keep = (a < b) & (domain[a] != domain[b])
    a, b = a[keep], b[keep]
    s = deep[a]**2 + deep[b]**2
    r = np.exp(-((i[a] - i[b])**2 + (j[a] - j[b])**2) / 4 / wide**2) \
        * np.sqrt(2 * deep[a] * deep[b] / s) * np.exp(-(z[a] - z[b])**2 / 2 / s)
    keep = r > .05
    return np.c_[a, b][keep], r[keep]
