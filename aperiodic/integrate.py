"""From detector images to intensities: spots, orientation, geometry and integration."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cached_property
import math
import os

import numpy as np
from scipy import ndimage, optimize, sparse, special
import scipy.linalg
import scipy.sparse.linalg
from scipy.sparse.csgraph import connected_components

from . import answers, domains, kernels
from .data import Components, Reflections
from .images import Scan, cross, turn, without

WINDOW = 7                      # half the side of the square a background is taken from
STRONG, TOGETHER = 4.0, 5.0     # sigmas of a pixel, and of the 3 x 3 pixels round it
ODD = 3.0                       # times the usual misfit: no example of the shape of a spot


def workers():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


# Spots -----------------------------------------------------------------------------------------
@dataclass
class Spots:
    """Where images are bright: centre (pixels from the outer edge of the first, and images from
    the beginning of the first), counts above the background, pixels, their share of overloads."""
    i: np.ndarray
    j: np.ndarray
    z: np.ndarray
    I: np.ndarray
    sigma: np.ndarray
    pixels: np.ndarray
    images: np.ndarray
    spread: np.ndarray                  # standard deviations of i, j, z
    edge: np.ndarray                    # touches the first or the last image

    def __len__(self):
        return len(self.i)

    def __getitem__(self, key):
        return Spots(*(getattr(self, k)[key] for k in self.__dataclass_fields__))


def dead(scan):
    """Pixels without a use: marked as such by the reader, or negative."""
    return np.zeros(scan.size[::-1], bool) if scan.bad is None else scan.bad


def background(image, valid, half=WINDOW):
    """The mean of the valid pixels in a square round each pixel, and their number."""
    size = 2 * half + 1
    n = ndimage.uniform_filter(valid.astype(np.float32), size, mode="constant")
    total = ndimage.uniform_filter(np.where(valid, image, 0).astype(np.float32), size,
                                   mode="constant")
    return total / np.maximum(n, .5 / size**2), n * size**2


def hot_pixels(scan, images=9):
    """Pixels that stand out in most of a few images far apart, as no spot can."""
    some = np.unique(np.linspace(0, len(scan) - 1, images).astype(int))
    if len(some) < 5 or abs(scan.step) * (some[1] - some[0]) < 1:
        return dead(scan)
    count = np.zeros(scan.size[::-1], int)
    for k in some:
        stack, valid = _stack(scan, k, k + 1)
        base, _ = _ground(stack, valid, WINDOW, 0, scan.gain or 1, scan.noise)
        limit = base + 8 * np.sqrt(scan.noise**2 + (scan.gain or 1)
                                   * np.maximum(base, .1)) + 2 * (scan.gain or 1)
        count.ravel()[_above(stack, limit)] += 1
    return dead(scan) | (count > .35 * len(some))


def shaded(scan, images=24):
    """Pixels that get far less than others at the same angle and than others near by, all
    through the scan: gaps between modules, the beam stop and its arm. Spots there would be
    measured as absent."""
    bad = dead(scan)
    some = np.unique(np.linspace(0, len(scan) - 1, images).astype(int))
    total = sum(np.where(bad, 0, np.minimum(scan.read(scan.frames[k]), scan.top)).astype(float)
                for k in some)
    total = np.minimum(total, 20 * np.median(total[~bad]) + 20)
    j, i = np.indices(total.shape)
    x = scan.origin + (i[..., None] + .5) * scan.fast + (j[..., None] + .5) * scan.slow
    x /= np.linalg.norm(x, axis=2)[..., None]
    angle = np.arccos(np.clip(x @ scan.beam, -1, 1))
    ring = (angle / np.linalg.norm(scan.fast) * np.linalg.norm(scan.origin) / 6).astype(int)
    wanted = np.zeros(ring.max() + 1)                   # what a pixel should have
    coarse = ndimage.uniform_filter(np.where(bad, 0, total), 5) \
        / np.maximum(ndimage.uniform_filter((~bad).astype(float), 5), .04)
    order = np.argsort(ring[~bad], kind="stable")
    ends = np.cumsum(np.bincount(ring[~bad], minlength=len(wanted)))
    each = np.split(coarse[~bad][order], ends[:-1])
    for n, v in enumerate(each):
        if len(v) > 30:
            wanted[n] = np.quantile(v, .6)
    # some detectors take off a little too much; near their zero a share means nothing
    known = max(4 * -np.quantile(wanted, .2), 0)
    # behind the beam stop a whole ring is dark, and the rings round it tell
    for n in range(min(20, len(wanted))):
        wanted[n] = max(wanted[n], .3 * wanted[n:2 * n + 20].max())
    wanted = wanted[ring]
    broad = ndimage.uniform_filter(np.where(bad, 0, total), 15) \
        / np.maximum(ndimage.uniform_filter((~bad).astype(float), 15), .3)
    wanted = np.minimum(wanted, ndimage.maximum_filter(broad, 81))
    # squares large enough for the counts to mean something
    gain = scan.gain or 1.0
    out = np.zeros(total.shape, bool)
    left = np.ones(total.shape, bool)
    for size in (5, 9, 17, 33):
        n = ndimage.uniform_filter((~bad).astype(float), size, mode="constant") * size**2
        have = ndimage.uniform_filter(np.where(bad, 0, total), size, mode="constant") * size**2
        enough = left & (n > .3 * size**2) & (wanted * n > 80 * gain)
        out |= enough & (have < .4 * wanted * n) & (wanted > known)
        left &= ~enough
    # nothing of a few pixels, and the edges a little further
    label, count = ndimage.label(out)
    if count:
        large = np.bincount(label.ravel(), minlength=count + 1) >= 50
        large[0] = False
        out = large[label]
    near = ndimage.binary_dilation(out, iterations=6)
    fine = ndimage.uniform_filter(np.where(bad, 0, total), 3, mode="constant") * 9
    out |= near & (fine < .7 * wanted * 9)
    return ndimage.binary_dilation(out) if out.mean() < .4 else np.zeros_like(out)


def noise_of(scan, images=6):
    """(counts, sigma): the variance of a pixel is sigma^2 + counts x background. Both are read
    off the images away from spots: electronics add to what the photons do, and a detector that
    spreads a photon over several pixels scatters less than its gain says."""
    if scan.gain == 1:
        return 1.0, scan.noise
    bad = dead(scan)
    at, var = [], []
    for k in np.unique(np.linspace(0, len(scan) - 1, images).astype(int)):
        image = scan.read(scan.frames[k])
        base, n = background(image, ~bad)
        some = np.nonzero((~bad & (n > 100)).ravel())[0]
        some = some[np.argsort(base.ravel()[some], kind="stable")]
        for part in np.array_split(some, 40):
            d = (image - base).ravel()[part]
            at.append(np.median(base.ravel()[part]))
            var.append((1.4826 * np.median(abs(d - np.median(d)))) ** 2)
    at, var = np.maximum(np.array(at), 0), np.array(var)
    A = np.c_[at, np.ones(len(at))]
    w = np.ones(len(at))
    for _ in range(10):
        c = np.linalg.lstsq(A * w[:, None], var * w, rcond=None)[0]
        r = abs(var - A @ c)
        w = 1 / np.sqrt(1 + (r / (1.5 * np.median(r) + 1e-9)) ** 2)
    slope = max(c[0], (scan.gain or 1) * .1)
    return float(slope), float(np.sqrt(max(c[1], 0)))


def _spots_of(job):
    scan, first, last, gain, noise = job
    found = []
    for a in range(first, last, 4):
        images, valid = _stack(scan, a, min(a + 4, last))
        base, _ = _ground(images, valid, WINDOW, 0, gain, noise)
        limit = base + STRONG * np.sqrt(noise**2 + gain * np.maximum(base, .02 * gain))
        at = _above(images, limit)
        k, j, i = np.unravel_index(at, images.shape)
        level = _read(base, at, images.shape)
        around = np.zeros(len(at))                      # what the 3 x 3 pixels hold
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                v, u = j + dj, i + di
                ok = (v >= 0) & (v < images.shape[1]) & (u >= 0) & (u < images.shape[2])
                k_, v, u = k[ok], v[ok], u[ok]
                around[ok] += np.where(valid[k_, v, u], images[k_, v, u] - level[ok], 0)
        # an overloaded pixel is part of its spot, if a pixel beside it is good
        sigma = np.sqrt(noise**2 + gain * np.maximum(level, .02 * gain))
        good = (around > TOGETHER * 3 * sigma) & ~dead(scan)[j, i]
        value = np.minimum(images[k, j, i], scan.top) - level
        for n in range(len(images)):
            m = good & (k == n)
            found.append(np.c_[np.full(m.sum(), a + n), j[m], i[m], value[m], level[m]]
                         .astype(np.float32))
    return found


def _basins(key, w, wide, high):
    """Pixels of one spot: each belongs to the summit reached by always going to the brightest
    neighbour, in the image or the ones beside it; a summit that hardly stands above the pass to
    the next is part of it."""
    order = np.arange(len(key))
    up, best = order.copy(), w.copy()
    pairs = []
    for dk in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                if dk == dj == di == 0:
                    continue
                other = key + (dk * (high + 2) + dj) * (wide + 2) + di
                at = np.minimum(np.searchsorted(key, other), len(key) - 1)
                hit = key[at] == other
                pairs.append((order[hit], at[hit]))
                better = hit & (w[at] > best)
                up[better], best[better] = at[better], w[at[better]]
    while True:
        far = up[up]
        if (far == up).all():
            break
        up = far
    a, b = (np.concatenate(p) for p in zip(*pairs))
    a, b, low = up[a], up[b], np.minimum(w[a], w[b])
    joined = (a != b) & (low > .85 * np.minimum(w[a], w[b]))
    tie = sparse.coo_matrix((np.ones(joined.sum(), bool), (a[joined], b[joined])),
                            (len(key), len(key)))
    _, group = connected_components(tie, False)
    _, label = np.unique(group[up], return_inverse=True)
    return label.max() + 1, label


def find_spots(scan, pool=None, least=3, noise=None):
    """The spots of a scan: bright pixels that touch, in an image or from one to the next.
    `noise` is what `noise_of` says, if known."""
    gain, noise = noise or noise_of(scan)
    n = len(scan)
    edges = np.unique(np.linspace(0, n, max(1, min(n, 4 * workers())) + 1).astype(int))
    jobs = [(scan, a, b, gain, noise) for a, b in zip(edges, edges[1:])]
    parts = pool.map(_spots_of, jobs) if pool else map(_spots_of, jobs)
    lists = [f for part in parts for f in part]
    px = np.concatenate(lists) if lists else np.zeros((0, 5), np.float32)
    if not len(px):
        return Spots(*([np.zeros(0)] * 7), np.zeros((0, 3)), np.zeros(0, bool))
    k, j, i = px[:, :3].astype(np.int64).T
    wide, high = scan.size
    key = (k * (high + 2) + j + 1) * (wide + 2) + i + 1         # rising
    w = px[:, 3].astype(float)
    m, label = _basins(key, w, wide, high)
    total = np.bincount(label, w, m)
    count = np.bincount(label, minlength=m)

    def mean(v):
        return np.bincount(label, w * v, m) / total
    centre = [mean(v + .5) for v in (i, j, k)]
    spread = [np.sqrt(np.maximum(mean((v + .5 - c[label])**2), 0))
              for v, c in zip((i, j, k), centre)]
    low, high_ = (np.full(m, n), np.zeros(m, int))
    np.minimum.at(low, label, k)
    np.maximum.at(high_, label, k)
    sigma = np.sqrt(np.bincount(label, gain * (w + 2 * np.maximum(px[:, 4], 0))
                                + noise**2, m))
    out = Spots(*centre, total, sigma, count, high_ - low + 1, np.array(spread).T,
                (low == 0) | (high_ == n - 1))
    return out[(count >= least) & (total > 5 * sigma)]


def reciprocal(scan, i, j, z):
    """Positions on the images to vectors of the crystal in 1/A."""
    p = scan.place(np.asarray(i, float), np.asarray(j, float))
    r = (p / np.linalg.norm(p, axis=1)[:, None] - scan.beam) / scan.wavelength
    G = scan.goniometer(scan.start + scan.step * np.asarray(z, float))
    return np.einsum("nji,nj->ni", G, r)


# Geometry --------------------------------------------------------------------------------------
def strike(scan, s1):
    """Where rays from the crystal along `s1` meet the detector, in pixels; nan if never."""
    M = np.linalg.inv(np.array([scan.fast, scan.slow, scan.normal]).T)
    a, at = s1 @ M.T, M @ scan.origin
    with np.errstate(all="ignore"):
        t = np.where(a[:, 2] > 1e-6, at[2] / a[:, 2], np.nan)
    i, j = a[:, 0] * t - at[0], a[:, 1] * t - at[1]
    if scan.warp is not None:
        far = (abs(i / scan.size[0] - .5) > 1) | (abs(j / scan.size[1] - .5) > 1)
        di, dj = scan.bend(i, j)
        i, j = i + np.where(far, 0, di), j + np.where(far, 0, dj)
    return i, j


def crossings(scan, x):
    """The two angles (degrees) at which each vector x of the crystal crosses the Ewald sphere;
    nan where it does not."""
    a = scan.axis
    y = x @ scan.inner.T
    s0 = scan.outer.T @ scan.beam / scan.wavelength
    along = y @ a
    across = y - np.outer(along, a)
    A, B = across @ s0, np.cross(a, y) @ s0
    C = -(y * y).sum(axis=1) / 2 - along * (a @ s0)
    size = np.hypot(A, B)
    with np.errstate(all="ignore"):
        half = np.arccos(np.where(abs(C) < size, C / size, np.nan))
    middle = np.arctan2(B, A)
    return np.degrees(np.array([middle - half, middle + half]))


def rays(scan, x, phi):
    """The diffracted beams (1/A) of x at the angles phi."""
    a = scan.axis
    y, t = x @ scan.inner.T, np.radians(phi)[:, None]
    along = np.outer(y @ a, a)
    turned = along + np.cos(t) * (y - along) + np.sin(t) * np.cross(a, y)
    return turned @ scan.outer.T + scan.beam / scan.wavelength


def predict(scan, x, near):
    """(i, j, z) of each x at the crossing closest to the image position `near`."""
    if kernels.loops is not None:
        M = np.linalg.inv(np.array([scan.fast, scan.slow, scan.normal]).T)
        return tuple(kernels.loops.predict(
            scan.axis, scan.inner.ravel(), scan.outer.ravel(), scan.beam / scan.wavelength,
            scan.start, scan.step, M.ravel(), M @ scan.origin, scan.size,
            None if scan.warp is None else np.ravel(scan.warp),
            np.ascontiguousarray(x, float), np.ascontiguousarray(near, float)).T)
    phi = crossings(scan, x)
    z = (phi - scan.start) / scan.step
    round_ = 360 / abs(scan.step)
    z += round_ * np.rint((near - z) / round_)
    pick = np.argmin(np.where(np.isnan(z), np.inf, abs(z - near)), axis=0)
    at = np.arange(len(x))
    i, j = strike(scan, rays(scan, x, phi[pick, at]))
    return i, j, z[pick, at]


SYSTEMS = {                              # which of a b c alpha beta gamma are free, by system
    "a": (6, lambda p: p),
    "m": (4, lambda p: [p[0], p[1], p[2], 90, p[3], 90]),
    "o": (3, lambda p: [p[0], p[1], p[2], 90, 90, 90]),
    "t": (2, lambda p: [p[0], p[0], p[1], 90, 90, 90]),
    "h": (2, lambda p: [p[0], p[0], p[1], 90, 90, 120]),
    "c": (1, lambda p: [p[0], p[0], p[0], 90, 90, 90])}
FREE = {"a": range(6), "m": (0, 1, 2, 4), "o": (0, 1, 2), "t": (0, 2), "h": (0, 2), "c": (0,)}


def b_matrix(cell):
    """Rows of reciprocal axes to Cartesian: x = B h, a* along x and b* in the plane xy."""
    a, b, c, *angles = cell
    ca, cb, cg = np.cos(np.radians(angles))
    G = np.array([[a * a, a * b * cg, a * c * cb], [a * b * cg, b * b, b * c * ca],
                  [a * c * cb, b * c * ca, c * c]])
    return np.linalg.cholesky(np.linalg.inv(G)).T


@dataclass
class Setting:
    """The crystal and what is wrong with the geometry the headers state."""
    cell: np.ndarray
    system: str                         # one letter: a m o t h c
    U: np.ndarray                       # x = turns[k] U B(cell) (h + m q)
    q: np.ndarray                       # d x 3
    turns: np.ndarray                   # degrees about x, y, z, one row for each scan
    shift: np.ndarray                   # mm along fast, slow and the normal, by detector
    tilt: np.ndarray                    # degrees about fast, slow and the normal, by detector
    axes: np.ndarray                    # where the headers have the axes of the scans, [n, 3]
    lean: np.ndarray                    # degrees they are off: from the beam, and about it, [n, 2]
    pace: float = 0.0                   # per cent the spindle turns too fast
    warp: np.ndarray = None             # detectors x 2 x 7, see Scan.bend
    # the parts of a twin: x = turns[k] parts[n] U B(cell) (h + m q); the first is not turned
    parts: np.ndarray = field(default_factory=lambda: np.eye(3)[None])
    drift: list = None                  # how each part moves during each scan: scans x parts, `Drift`

    @cached_property
    def UB(self):
        return self.U @ b_matrix(self.cell)

    def vectors(self, k, H, part=0):
        """The reciprocal vectors of H in scan k, all of one part or `part` for each."""
        ways = np.concatenate([np.eye(3), self.q]) @ self.UB.T
        turned = spin(self.turns[k]).T
        if np.ndim(part) == 0:
            return H @ (ways @ self.parts[part].T @ turned)
        return np.einsum("nij,nj->ni", self.parts[part], H @ ways) @ turned


@dataclass
class Drift:
    """What the constant orientation misses during a scan: the crystal turns a little, and what is
    off the axis moves the spots. Between the images `nodes` it changes linearly."""
    nodes: np.ndarray
    turns: np.ndarray                   # degrees about x, y, z at each node
    shift: np.ndarray                   # pixels along fast and slow

    def turned(self, x, z):
        """The reciprocal vectors x, seen in the images z."""
        w = np.radians([np.interp(z, self.nodes, v) for v in self.turns.T]).T
        size = np.linalg.norm(w, axis=1)[:, None]
        n = w / np.maximum(size, 1e-12)
        return (np.cos(size) * x + np.sin(size) * np.cross(n, x)
                + (1 - np.cos(size)) * (n * x).sum(axis=1)[:, None] * n)

    def moved(self, i, j, z):
        return tuple(v + np.interp(z, self.nodes, s) for v, s in zip((i, j), self.shift.T))


def spin(v):
    size = math.sqrt(v @ v)
    return turn(v, size) if size > 0 else np.eye(3)


def electrons(scan):
    return scan.wavelength < .06


def detectors(scans):
    """The number of the detector position of each scan."""
    names = list(dict.fromkeys(s.detector for s in scans))
    return np.array([names.index(s.detector) for s in scans])


def adjusted(scan, setting, d):
    """The scan with the geometry of `setting`, d being its detector's number."""
    e1, e2 = (v / math.sqrt(v @ v) for v in (scan.fast, scan.slow))
    n = scan.normal
    own = np.array([e1, e2, n])
    centre = scan.place(scan.size[0] / 2, scan.size[1] / 2)
    if electrons(scan):                                 # lenses stretch and shear the image
        long, skew = setting.tilt[d][:2] / 100
        fast = (1 + long) * scan.fast + skew * np.linalg.norm(scan.fast) * e2
        slow = (1 - long) * scan.slow + skew * np.linalg.norm(scan.slow) * e1
        scan = replace(scan, fast=fast, slow=slow,
                       origin=centre - scan.size[0] / 2 * fast - scan.size[1] / 2 * slow)
        R = spin(setting.tilt[d][2] * n)
    else:
        R = spin(setting.tilt[d] @ own)
    origin = centre + R @ (scan.origin - centre) + setting.shift[d] @ own
    axis = scan.outer @ scan.axis
    side = cross(scan.beam, axis)
    a, b = setting.lean[np.argmax(setting.axes @ axis)]
    outer = turn(scan.beam, b) @ (turn(side, a) if side @ side > 1e-12 else np.eye(3)) \
        @ scan.outer
    step = scan.step * (1 + setting.pace / 100)
    return replace(scan, start=scan.start + (scan.step - step) * len(scan) / 2, step=step,
                   origin=origin, fast=R @ scan.fast, slow=R @ scan.slow, outer=outer,
                   warp=None if setting.warp is None else setting.warp[d])


def _parts(setting, scans, what):
    """The free parameters as a vector, the size of a step of each, the scans that each moves
    (None: all of them), whether it changes more than the crystal, and the way back."""
    flat = electrons(scans[0])          # its sphere is so flat that distance and cell are one
    n, m = len(scans), len(setting.shift)
    free = list(FREE[setting.system])
    blocks = [("cell", len(free)), ("turns", 3 * n)]
    if len(setting.q) and "q" in what:
        blocks.append(("q", setting.q.size))
    if "shift" in what:
        blocks.append(("shift", 3 * m))
    if "tilt" in what:
        blocks += [("tilt", 3 * m), ("lean", setting.lean.size)]
    if flat and "shift" in what:                        # the stage of a microscope
        blocks.append(("pace", 1))
    if "warp" in what:
        blocks.append(("warp", 14 * m))
    if len(setting.parts) > 1:
        blocks.append(("parts", 3 * len(setting.parts) - 3))
    start = {"cell": setting.cell[free], "turns": setting.turns, "q": setting.q,
             "shift": setting.shift, "tilt": setting.tilt, "lean": setting.lean,
             "pace": [setting.pace], "parts": np.zeros((len(setting.parts) - 1, 3)),
             "warp": np.zeros((m, 2, 7)) if setting.warp is None else setting.warp}
    p0 = np.concatenate([np.ravel(start[k]) for k, _ in blocks])

    def back(p):
        new, at = {}, 0
        for k, size in blocks:
            v = p[at:at + size]
            at += size
            if k == "cell":
                v = np.array(SYSTEMS[setting.system][1](v), float)
            elif k == "pace":
                v = float(v[0])
            else:
                v = v.reshape(np.shape(start[k]))
                if k == "lean":                         # the detector turns for the first one
                    v[0, 1] = 0
                if flat and k == "shift":
                    v = np.c_[v[:, :2], setting.shift[:, 2]]
                if k == "parts":
                    v = np.array([np.eye(3)] + [spin(a) @ R for a, R in zip(v, setting.parts[1:])])
            new[k] = v
        return replace(setting, **new)
    # a step of one changes the position of a spot by something like a pixel
    scale = {"cell": .01, "turns": .05, "q": .002, "shift": .1, "tilt": .2, "lean": .1, "pace": .1,
             "warp": .5, "parts": .05}
    which = detectors(scans)
    moves, scene = [], []
    for k, size in blocks:
        scene += [k not in ("cell", "turns", "q", "parts")] * size
        for a in range(size):
            if k == "turns":
                moves.append([a // 3])
            elif k in ("shift", "tilt", "warp"):
                moves.append(np.flatnonzero(which == a // (size // m)).tolist())
            else:
                moves.append(None)
    return p0, np.concatenate([np.full(size, scale[k]) for k, size in blocks]), moves, scene, back


def refine_geometry(scans, spots, H, setting, what=("shift", "tilt", "q"), use=None, cycles=12,
                    part=None, sure=None):
    """Least squares on the positions of the spots, indexed as H (one array for each scan) on the
    lattices of the parts numbered `part`: (setting, residuals of each scan as i, j in pixels and
    z in images). With `sure`, the components of each q that symmetry fixes, also the standard
    deviations of the cell and of the vectors, from the scatter of the spots themselves."""
    which = detectors(scans)
    use = [np.ones(len(s), bool) for s in spots] if use is None else use
    part = [np.zeros(len(s), int) for s in spots] if part is None else part
    at = [np.nonzero(u)[0] for u in use]
    # a spot in one image is somewhere within it
    wz = [1 / np.hypot(.15 / abs(s.step), np.where(q.images[a] < 2, .3, .15))
          for s, q, a in zip(scans, spots, at)]

    def seen_at(k, a):
        """What is known of the spots `a` of scan k: indices, part, place."""
        own = part[k][a] if len(setting.parts) > 1 else 0
        return (H[k][a].astype(float), own,
                np.stack([spots[k].i[a], spots[k].j[a], spots[k].z[a]], axis=1).astype(float))

    def off(k, now, setting, known):
        """How far these spots are from where they should be; `now` is the scan with the geometry
        of the setting."""
        H, part, place = known
        return place - np.stack(predict(now, setting.vectors(k, H, part), place[:, 2]), axis=1)

    p, scale, moves, scene, back = _parts(setting, scans, what)
    weigh = [np.c_[np.full(len(a), 4.), np.full(len(a), 4.), w] for a, w in zip(at, wz)]
    ends = np.cumsum([0] + [3 * len(a) for a in at])
    known = [seen_at(k, a) for k, a in enumerate(at)]
    whole = ends[-1] + ("warp" in what) * 14 * len(setting.shift)

    def f(p, some=None, seen=None):
        """The weighted residuals, those of the scans `some` alone; `seen` are the scans with this
        geometry, if known."""
        new, out = back(p), np.zeros(whole)
        for k in range(len(scans)) if some is None else some:
            now = adjusted(scans[k], new, which[k]) if seen is None else seen[k]
            out[ends[k]:ends[k + 1]] = (off(k, now, new, known[k]) * weigh[k]).ravel()
        if "warp" in what:                              # held where no spots are
            out[ends[-1]:] = new.warp.ravel()
        return np.nan_to_num(out, nan=30.0)             # it does not cross the sphere
    damp, r = 1e-3, f(p)

    def cost(r):                                        # Cauchy: far spots hardly count
        return np.log1p((r / 3) ** 2).sum()
    now = cost(r)

    def slopes(p):
        J = np.empty((whole, len(p)))
        new = back(p)
        seen = [adjusted(scan, new, d) for scan, d in zip(scans, which)]
        for n in range(len(p)):
            e = np.zeros(len(p))
            e[n] = scale[n] * .02
            same = moves[n], None if scene[n] else seen
            J[:, n] = (f(p + e, *same) - f(p - e, *same)) / .04
        return J
    for _ in range(cycles):
        J = slopes(p)
        w = 1 / (1 + (r / 3) ** 2)
        N, g = J.T @ (J * w[:, None]), J.T @ (w * r)
        D = np.maximum(np.diag(N), 1e-6 * np.diag(N).max() + 1e-12)
        for _ in range(8):
            step = np.linalg.solve(N + np.diag(damp * D), g)
            new = p - step * scale
            rn = f(new)
            if cost(rn) < now:
                break
            damp *= 10
        else:
            break
        done = now - cost(rn) < 1e-5 * now
        p, r, now, damp = new, rn, cost(rn), max(damp / 10, 1e-7)
        if done:
            break
    found = back(p)
    if sure is not None:
        cells = len(FREE[setting.system])
        at_q = cells + 3 * len(scans)
        free = np.ones(len(p), bool)
        free[[at_q + 3 * n + c for n, fixed in enumerate(sure) for c in fixed]] = False
        J, w = slopes(p)[:, free], 1 / (1 + (r / 3) ** 2)
        inverse = np.linalg.pinv(J.T @ (J * w[:, None]), hermitian=True)
        # each spot tells of its own error: pixels and images scatter differently
        G = (J * (w * r)[:, None])[:ends[-1]]
        G = G.reshape(-1, 3, G.shape[1]).sum(axis=1)
        spread = np.zeros(len(p))
        spread[free] = np.sqrt(np.maximum(np.diag(inverse @ (G.T @ G) @ inverse), 0)
                             * (ends[-1] / max(ends[-1] - free.sum(), 1)))
        spread *= scale
        cell = np.zeros(6)
        cell[list(FREE[setting.system])] = spread[:cells]
        same = {"t": (0, 0, 2), "h": (0, 0, 2), "c": (0, 0, 0)}.get(setting.system, (0, 1, 2))
        cell[:3] = cell[list(same)]
        return found, cell, spread[at_q:at_q + setting.q.size].reshape(-1, 3)
    return found, [off(k, adjusted(scan, found, which[k]), found, seen_at(k, slice(None)))
                   for k, scan in enumerate(scans)]


KNOTS = 4.0                     # degrees from one node of a drift to the next
STIFF = (1e6, 1e4, 1e3, 1e2, 10, 1)     # weights of its second differences that are tried


def followed(scans, spots, found):
    """The setting with a `Drift` for each part in each scan, as far as the spots left out of a
    fit agree with it better than with the constant orientation. The parts of a crystal move
    together: only what is left is looked for in each."""
    setting, which = replace(found.setting, drift=None), detectors(scans)
    out = []
    for k, scan in enumerate(scans):
        now, p, H = adjusted(scan, setting, which[k]), spots[k], found.H[k]
        own = [np.flatnonzero(found.good[k] & ~found.shared[k] & (found.part[k] == n))
               for n in range(len(setting.parts))]
        x = [setting.vectors(k, H[g], n) for n, g in enumerate(own)]
        drift = _drift(now, np.concatenate(x), p[np.concatenate(own)])
        out.append([_drift(now, v, p[g], drift) for v, g in zip(x, own)] if len(x) > 1
                   else [drift])
    return replace(setting, drift=out)


def _drift(scan, x, spots, known=None):
    """The `Drift` seen by the spots of the vectors x, on top of the `known` one; that itself if
    there is no more."""
    seen = np.c_[spots.i, spots.j, spots.z]
    sigma = np.c_[np.full((len(seen), 2), .25), np.hypot(.15 / abs(scan.step), np.where(
        spots.images < 2, .3, .15))]
    if len(seen) < 30:
        return known
    if known:
        x = known.turned(x, spots.z)
        seen[:, :2] -= np.c_[known.moved(0, 0, spots.z)]

    def off(x):
        return (seen - np.c_[predict(scan, x, spots.z)]) / sigma
    r, unit = off(x), .05                               # degrees; a tenth of a pixel
    J = np.zeros((len(x), 3, 5))
    for n, e in enumerate(np.eye(3)):
        J[:, :, n] = r - off(x + np.radians(unit) * np.cross(e, x))
    J[:, 0, 3], J[:, 1, 4] = .1 / sigma[:, 0], .1 / sigma[:, 1]
    ok = np.isfinite(r).all(axis=1) & np.isfinite(J).all(axis=(1, 2))
    r, J, z = r[ok], J[ok], spots.z[ok]
    if len(r) < 30:
        return known
    m = max(2, round(len(scan) * abs(scan.step) / KNOTS)) + 1
    nodes = np.linspace(0, len(scan), m)
    if kernels.loops is None:
        B = np.array([np.interp(z, nodes, e) for e in np.eye(m)]).T
        A = (J[:, :, :, None] * B[:, None, None, :]).reshape(len(r), 3, -1)
    else:
        share = np.clip(z / len(scan) * (m - 1), 0, m - 1)
        at = np.minimum(share.astype(int), m - 2)
        rest = at, share - at, np.ascontiguousarray(J), np.ascontiguousarray(r)
    D = np.kron(np.eye(5), np.diff(np.eye(m), 2, axis=0))
    D = D.T @ D * len(r) / 1000

    def equations(rows, c):
        """Normal equations; far spots hardly count."""
        if kernels.loops is not None:
            return kernels.loops.moves(m, *rest, np.flatnonzero(rows), c, False)[1]
        a, y = A[rows], r[rows]
        w = 1 / (1 + ((y - a @ c)**2).sum(axis=1) / 9)
        wa = (a * w[:, None, None]).reshape(-1, 5 * m)
        return wa.T @ a.reshape(-1, 5 * m), wa.T @ y.ravel()

    def fit(rows, stiff):
        c = np.zeros(5 * m)
        for _ in range(6):
            N, g = equations(rows, c)
            c = np.linalg.solve(N + stiff * D + .05 * np.eye(5 * m), g)
        return c

    def cost(rows, c):
        if kernels.loops is not None:
            return kernels.loops.moves(m, *rest, np.flatnonzero(rows), c, True)[0]
        return np.log1p(((r[rows] - A[rows] @ c)**2).sum(axis=1) / 9).sum()
    fold = np.arange(len(r)) % 5
    tried = [sum(cost(fold == n, fit(fold != n, s)) for n in range(5)) for s in STIFF]
    if min(tried) > cost(fold >= 0, np.zeros(5 * m)):
        return known
    c = fit(fold >= 0, STIFF[int(np.argmin(tried))]).reshape(5, m).T
    turns, shift = unit * c[:, :3], .1 * c[:, 3:]
    return Drift(nodes, turns + known.turns, shift + known.shift) if known else \
        Drift(nodes, turns, shift)


# Integration -----------------------------------------------------------------------------------
REACH = 5.0                     # how far a spot goes, in its standard deviations
FINE = 0.3                      # step of the table of its shape, in the same
SPINDLE = 0.03                  # reflections with a smaller Lorentz angle are left out
LONG = 5.0                      # and those that take more degrees than this on either side
CELL = 4                        # pixels along the side of the mesh a background is kept on
AMPLE, FOOT = 2.0, 1.0          # a spot is summed over this many half widths of its curve, or
                                # this many degrees more than one
SUM = 2e4                       # electrons in a spot from which on it is summed, not fitted
WHOLE = 0.7                     # share of a spot that must have been seen


@dataclass
class Shape:
    """The mean spot: what a pixel gets of it at a distance of (di, dj) pixels from its centre,
    on a fine square mesh for each of 3 x 3 places on the detector, and the share of the
    intensity that has come by the angle e3 = `turn` x (phi - phi0), in degrees: how far a block
    of the crystal is turned away from the mean one. Blocks that shine up to the angle eta do so
    over eta sin(2 theta) / Lorentz degrees of the scan."""
    half: int                           # pixels on either side the tables cover
    step: float                         # of the mesh, pixels
    tables: np.ndarray                  # 9 x n x n, [region, dj, di]
    size: tuple                         # of the detector, pixels
    angle: np.ndarray                   # rising
    come: np.ndarray                    # 0 ... 1
    thick: float = 0.0                  # the sphere has this thickness as well, as a sin(2 theta)
    broad: np.ndarray = None            # width in each scan, for each part, relative to the mean

    def across(self, s1, beam, k, part=0):
        """What the Lorentz factor is divided by for `turn`: blocks turned by eta cross the
        sphere eta sin(2 theta) / Lorentz from the mean one, whatever is due to the size of the
        crystal or the wavelength comes on top."""
        wide = np.hypot(np.linalg.norm(np.cross(s1, beam), axis=-1), self.thick)
        return wide * (1.0 if self.broad is None else self.broad[k][part])

    @staticmethod
    def gauss(scan, wide, rock):
        """A first guess from the standard deviations of spots: pixels and degrees."""
        half = int(np.ceil(REACH * wide))
        step = 1 / np.ceil(1 / (FINE * wide))
        a = np.arange(-round(half / step), round(half / step) + 1) * step
        t = np.exp(-(a[None]**2 + a[:, None]**2) / 2 / wide**2)
        angle = np.linspace(-6, 6, 49) * rock
        come = special.ndtr(angle / rock)
        return Shape(half, step, np.repeat(t[None] / t.sum() / step**2, 9, axis=0), scan.size,
                     angle, (come - come[0]) / (come[-1] - come[0]))

    def places(self, i, j):
        """How much of each of the nine tables counts at (i, j)."""
        out = []
        for v, n in ((j, self.size[1]), (i, self.size[0])):
            t = np.clip(np.asarray(v) / n * 3 - .5, 0, 2)
            out.append(np.maximum(1 - abs(t[..., None] - np.arange(3)), 0))
        return (out[0][..., :, None] * out[1][..., None, :]).reshape(*np.shape(i), 9)

    def nodes(self, di, dj):
        """The mesh points round (di, dj): numbers [4, ...] in a table and their weights, zero
        outside it."""
        n = self.tables.shape[1]
        a, b = di / self.step + (n - 1) / 2, dj / self.step + (n - 1) / 2
        a0, b0 = np.floor(a).astype(int), np.floor(b).astype(int)
        u, v = a - a0, b - b0
        off = (a0 < 0) | (b0 < 0) | (a0 >= n - 1) | (b0 >= n - 1)
        a0, b0 = np.where(off, 0, a0), np.where(off, 0, b0)
        at = np.array([b0 * n + a0, b0 * n + a0 + 1, (b0 + 1) * n + a0, (b0 + 1) * n + a0 + 1])
        w = np.array([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v])
        return at, np.where(off, 0, w)

    def at(self, di, dj, i, j):
        """Shares of pixels at (di, dj) [n, ...] from spots at (i, j) [n]."""
        t = np.tensordot(self.places(i, j), self.tables, 1).reshape(len(i), -1)
        at, w = self.nodes(di, dj)
        k = np.arange(len(i)).reshape(-1, *[1] * (di.ndim - 1))
        return sum(t[k, a] * b for a, b in zip(at, w))

    def rocked(self, e3):
        return np.interp(e3, self.angle, self.come)

    def parts(self):
        """As the kernels want it."""
        return (self.half, self.step, np.ascontiguousarray(self.tables), self.size,
                np.ascontiguousarray(self.angle), np.ascontiguousarray(self.come))

    @property
    def width(self):
        """The standard deviations of the spot, in pixels, and of the crystal angle."""
        t = self.tables.mean(axis=0)
        a = (np.arange(len(t)) - (len(t) - 1) / 2) * self.step
        flat = np.sqrt((t.sum(axis=0) @ a**2 + t.sum(axis=1) @ a**2) / 2 / t.sum())
        w, at = np.diff(self.come), (self.angle[1:] + self.angle[:-1]) / 2
        return flat, np.sqrt(w @ (at - w @ at)**2)

    @property
    def rock(self):
        """The crystal angle on either side of the middle that leaves out 1 per cent."""
        return max(-np.interp(.005, self.come, self.angle), np.interp(.995, self.come, self.angle))

    @property
    def radius(self):
        """The distance from the centre, in pixels, within which all but 1 per cent falls."""
        t = self.tables.mean(axis=0)
        a = (np.arange(len(t)) - (len(t) - 1) / 2) * self.step
        r = np.hypot(a[None], a[:, None]).ravel()
        order = np.argsort(r)
        share = np.cumsum(t.ravel()[order]) / t.sum()
        return r[order][np.searchsorted(share, .99)]


@dataclass
class Predicted:
    """Reflections of one scan; the arrays with a second axis have a column for each wavelength."""
    H: np.ndarray
    i: np.ndarray                       # pixels
    j: np.ndarray
    z: np.ndarray                       # images
    s1: np.ndarray                      # unit vectors [n, wave, 3]
    lorentz: np.ndarray                 # signed: + when leaving the sphere with rising angle
    turn: np.ndarray                    # how fast the angle e3 of `Shape` goes with the scan's
    weights: np.ndarray                 # of the wavelengths
    part: np.ndarray = None             # which part of a twin it comes from
    lead: np.ndarray = None             # the first of those it cannot be told from, by number
    alone: np.ndarray = None            # no spot of another part is near

    def __len__(self):
        return len(self.H)

    def __getitem__(self, key):
        rows = (getattr(self, k)[key] for k in ("H", "i", "j", "z", "s1", "lorentz", "turn"))
        return Predicted(*rows, self.weights, *(None if v is None else v[key]
                                                for v in (self.part, self.lead, self.alone)))

    def centre(self, name):
        return getattr(self, name) @ self.weights


def reflections(scan, setting, k, dmin, limits, shape, allowed=None, margin=0.0):
    """All that cross the sphere during the scan and hit the detector, of every part of the
    crystal. Spots of different parts that lie on each other have the same `lead`."""
    each = [_reflections(scan, setting, k, dmin, limits, shape, allowed, margin, n)
            for n in range(len(setting.parts))]
    out = Predicted(*(np.concatenate([getattr(p, name) for p in each])
                      for name in ("H", "i", "j", "z", "s1", "lorentz", "turn")), each[0].weights,
                    np.repeat(np.arange(len(each)), [len(p) for p in each]))
    out.lead, out.alone = np.arange(len(out)), np.ones(len(out), bool)
    if len(each) > 1 and len(out):
        deep = np.hypot(shape.width[1] / abs(out.centre("turn") * scan.step), 12**-.5)
        pairs, share = domains.overlaps(out.centre("i"), out.centre("j"), out.centre("z"),
                                        out.part, shape.width[0], deep)
        out.alone[pairs[share > .1]] = False
        tie = pairs[share > domains.TOGETHER].T
        _, label = connected_components(sparse.coo_matrix(
            (np.ones(tie.shape[1], bool), tuple(tie)), (len(out),) * 2), False)
        first = np.full(label.max() + 1, len(out))
        np.minimum.at(first, label, out.lead)
        out.lead = first[label]
    return out


def _reflections(scan, setting, k, dmin, limits, shape, allowed, margin, part):
    from .peaks import distinct
    UB = spin(setting.turns[k]) @ setting.UB
    top = 1 / dmin
    size = np.linalg.norm(np.linalg.inv(UB), axis=1)
    reach = np.ceil(size * top).astype(int) + 1
    grid = np.array(np.meshgrid(*[np.arange(-n, n + 1) for n in reach], indexing="ij")) \
        .reshape(3, -1).T
    parts = []
    # each place once: two sets of indices for one spot would share its intensity as they please
    for m in distinct(setting.q, limits, allowed) if len(limits) else [()]:
        H = np.c_[grid, np.tile(np.array(m, int), (len(grid), 1))].astype(int)
        if allowed is not None:                         # the centring may shift the satellites
            H = H[allowed(H)]
        x = setting.vectors(k, H, part)
        r = np.linalg.norm(x, axis=1)
        parts.append(H[(r < top) & (r > 1e-6)])
    H = np.concatenate(parts)
    waves = scan.alpha or (scan.wavelength,)
    least = SPINDLE / (20 if electrons(scan) else 1)    # there all angles are small
    x = setting.vectors(k, H, part)
    drift = setting.drift[k][part] if setting.drift else None
    phi0 = crossings(scan, x)
    n = len(scan)
    found = []
    for side in range(2):
        z = (phi0[side] - scan.start) / scan.step
        round_ = 360 / abs(scan.step)
        z = z - round_ * np.floor((z + margin) / round_)
        while True:                                     # a scan of more than a full turn
            ok = np.nonzero(z < n + margin)[0]          # nan is not
            if not len(ok):
                break
            i, j, zz, s1, L = [], [], [], [], []
            y = x[ok] if drift is None else drift.turned(x[ok], z[ok])
            for wave in waves:
                now = replace(scan, wavelength=wave)
                a = crossings(now, y)[side]
                w = (a - scan.start) / scan.step
                w += round_ * np.rint((z[ok] - w) / round_)
                ray = rays(now, y, a)
                ray /= np.linalg.norm(ray, axis=1)[:, None]
                a, b = strike(now, ray)
                if drift is not None:
                    a, b = drift.moved(a, b, w)
                i.append(a), j.append(b), zz.append(w), s1.append(ray)
                L.append(np.cross(ray, scan.beam) @ (scan.outer @ scan.axis))
            i, j, zz, L = (np.array(v).T for v in (i, j, zz, L))
            s1 = np.array(s1).swapaxes(0, 1)
            turn = abs(L) / shape.across(s1, scan.beam, k, part)
            on = ((i > -margin) & (i < scan.size[0] + margin) & (j > -margin)
                  & (j < scan.size[1] + margin) & np.isfinite(zz)).all(axis=1) \
                & (abs(L) > least).all(axis=1) & (turn > shape.rock / LONG).all(axis=1)
            found.append((H[ok][on], i[on], j[on], zz[on], s1[on], L[on], turn[on]))
            z = z + round_
    weights = np.array([2, 1]) / 3 if len(waves) == 2 else np.ones(1)
    if not found:
        return Predicted(H[:0], *[np.zeros((0, len(waves)))] * 3, np.zeros((0, len(waves), 3)),
                         *[np.zeros((0, len(waves)))] * 2, weights)
    return Predicted(*(np.concatenate(v) for v in zip(*found)), weights)


def _box(pred, half):
    """The pixels round each reflection, i and j [n, side, side], and how far their middles are
    from the spot of each wavelength [n, wave, side, side]."""
    a = np.arange(-half, half + 1)
    i = np.floor(pred.centre("i")).astype(int)[:, None, None] + a[None, None, :]
    j = np.floor(pred.centre("j")).astype(int)[:, None, None] + a[None, :, None]
    i, j = np.broadcast_arrays(i, j)
    return (i, j, i[:, None] + .5 - pred.i[:, :, None, None],
            j[:, None] + .5 - pred.j[:, :, None, None])


def _slices(scan, pred, shape):
    """First and last image a reflection is summed over."""
    wide = shape.rock / pred.turn
    wide = np.minimum(AMPLE * wide, wide + FOOT) / abs(scan.step)
    return (np.floor((pred.z - wide).min(axis=1)).astype(int),
            np.floor((pred.z + wide).max(axis=1)).astype(int))


def _rocked(scan, pred, shape, first, count):
    """The share of each reflection in the images first ... first + count - 1, by wavelength."""
    k = first[:, None] + np.arange(count + 1)[None]
    e3 = (k[:, None, :] - pred.z[:, :, None]) * (abs(scan.step) * pred.turn)[:, :, None]
    return np.diff(shape.rocked(e3), axis=2)


def _parts_of(scan, pred, lo, count, look):
    """The reflections as the kernels want them: `lo` the first image of each, `count` over how
    many it is summed, `look` how many are looked at."""
    return (*(np.ascontiguousarray(v, float) for v in (
        pred.weights, pred.i, pred.j, pred.z, abs(scan.step) * pred.turn)),
        *(np.ascontiguousarray(v, np.int64) for v in (lo, count, look)))


def _stack(scan, first, last):
    """Images first ... last - 1, and which of their pixels may be used."""
    bad = dead(scan)
    images = np.empty((last - first, *bad.shape), np.float32)
    for n, k in enumerate(range(first, last)):
        images[n] = scan.read(scan.frames[k])
    return images, ~bad[None] & (images < scan.top)


def _profiles(scan, pred, shape, first, last, cut=2e-3):
    """The model as a sparse matrix, pixels of the images first ... last - 1 by reflections:
    what one unit of intensity puts in each pixel; shares under `cut` of the highest are
    left out. The pixels a strong spot is summed over are all there, with next to nothing if the
    mean spot does not reach them."""
    lo, hi = _slices(scan, pred, shape)
    radius = shape.radius
    wide, high = scan.size
    shape_ = ((last - first) * high * wide, len(pred))
    if kernels.loops is not None and shape_[0] < 2**31 - 1:
        parts = _parts_of(scan, pred, lo, hi - lo + 1, hi - lo + 1)
        return sparse.csc_matrix(kernels.loops.profiles(
            parts, shape.parts(), first, last, scan.size, cut, radius), shape_)
    rows, columns, values = [], [], []
    for part in np.array_split(np.arange(len(pred)), len(pred) // 1000 + 1):
        if not len(part):
            continue
        some = pred[part]
        i, j, di, dj = _box(some, shape.half)
        g = shape.at(di, dj, some.centre("i"), some.centre("j"))
        count = int((hi - lo)[part].max()) + 1
        f = _rocked(scan, some, shape, lo[part], count)
        # only the images it is summed over
        f *= np.arange(count) <= (hi - lo)[part][:, None, None]
        P = np.einsum("w,nwyx,nwk->nkyx", some.weights, g, f).astype(np.float32)
        top = P.max(axis=(1, 2, 3))[:, None, None, None]
        close = ((di**2 + dj**2).min(axis=1) <= radius**2)[:, None] \
            & (np.arange(count)[None] <= (hi - lo)[part][:, None])[:, :, None, None]
        P = np.where(P >= cut * top, P, np.where(close, 1e-6 * top, 0))
        k = lo[part][:, None, None, None] + np.arange(count)[None, :, None, None]
        n, a, b, c = np.nonzero((P > 0) & (k >= first) & (k < last) & (i >= 0)[:, None]
                                & (i < wide)[:, None] & (j >= 0)[:, None] & (j < high)[:, None])
        rows.append(((lo[part][n] + a - first) * high + j[n, b, c]) * wide + i[n, b, c])
        columns.append(part[n])
        values.append(P[n, a, b, c])
    if not rows:
        return sparse.csc_matrix(shape_, dtype=np.float32)
    return sparse.csc_matrix((np.concatenate(values), (np.concatenate(rows),
                                                       np.concatenate(columns))), shape_)


def _level(images, free, half, deep):
    """The background: the mean of the pixels without spots in a square round each pixel, over
    `deep` images on either side. Returns it and the number of pixels it is from, both on a
    mesh of CELL x CELL pixels (`_read` takes them off it)."""
    m, high, wide = images.shape
    rows, columns = -(-high // CELL), -(-wide // CELL)
    n = np.empty((m, rows, columns), np.float32)
    total = np.empty_like(n)
    v = np.zeros((rows * CELL, columns * CELL), np.float32)
    inside = v[:high, :wide]

    def cells():
        part = sum(v[c::CELL] for c in range(CELL))
        return sum(part[:, c::CELL] for c in range(CELL))
    for k in range(m):
        inside[:] = free[k]
        n[k] = cells()
        np.multiply(inside, images[k], out=inside)
        total[k] = cells()
    size = 2 * max(1, round(half / CELL)) + 1
    for axis, length in ((1, size), (2, size), (0, 2 * deep + 1 if m > 1 else 1)):
        n = ndimage.uniform_filter1d(n, length, axis=axis, mode="constant") * length
        total = ndimage.uniform_filter1d(total, length, axis=axis, mode="constant") * length
    return total / np.maximum(n, .5), n


def _read(mesh, at, shape):
    """Values of a mesh of `_level` at pixels, given as positions in the flat stack."""
    if kernels.loops is not None:
        return kernels.loops.read_mesh(np.ascontiguousarray(mesh, np.float32),
                                       np.ascontiguousarray(at, np.int64), shape)
    k, j, i = np.unravel_index(at, shape)
    out = np.zeros(len(at), np.float32)
    v, u = (np.clip((x + .5) / CELL - .5, 0, n - 1) for x, n in zip((j, i), mesh.shape[1:]))
    a = np.minimum(v.astype(int), max(mesh.shape[1] - 2, 0))
    b = np.minimum(u.astype(int), max(mesh.shape[2] - 2, 0))
    v, u = v - a, u - b
    for da in range(min(2, mesh.shape[1])):
        for db in range(min(2, mesh.shape[2])):
            out += (v if da else 1 - v) * (u if db else 1 - u) * mesh[k, a + da, b + db]
    return out


def _spread(mesh, shape):
    """The mesh as images, without interpolation."""
    return np.repeat(np.repeat(mesh, CELL, axis=1), CELL, axis=2)[:, :shape[1], :shape[2]]


def _above(images, limit):
    """The positions in the stack of the pixels above a mesh of limits."""
    if kernels.loops is not None:
        return kernels.loops.above(images, np.ascontiguousarray(limit, np.float32))
    return np.flatnonzero(images > _spread(limit, images.shape))


def _ground(images, free, half, deep, gain, noise):
    """The background as a mesh, after dropping bright pixels nobody has predicted."""
    if kernels.loops is not None:
        reach, far = (max(1, round(v / CELL)) for v in (half, 3 * half))
        return kernels.loops.ground(images, free, reach, far, deep, gain, noise)
    base, n = _level(images, free, half, deep)
    for _ in range(2):
        limit = base + 4 * np.sqrt(noise**2 + gain * np.maximum(base, .02 * gain)) + gain
        base, n = _level(images, free & (images < _spread(limit, images.shape)), half, deep)
    few = n < 40
    if few.any():
        far, m = _level(images, free, 3 * half, deep)
        base, n = np.where(few, far, base), np.where(few, m, n)
    return base, n


@dataclass
class Measured:
    """Integrated reflections of a scan, before Lorentz and the other corrections."""
    H: np.ndarray
    number: np.ndarray                  # in the list of predicted reflections
    I: np.ndarray                       # profile fit and, without a twin, sum combined
    sigma: np.ndarray
    fit: np.ndarray
    fit_sigma: np.ndarray
    total: np.ndarray
    total_sigma: np.ndarray
    seen: np.ndarray                    # share of the spot on usable pixels
    agree: np.ndarray                   # correlation of the counts with the profile
    base: np.ndarray                    # background, counts a pixel
    i: np.ndarray
    j: np.ndarray
    z: np.ndarray
    s1: np.ndarray
    lorentz: np.ndarray
    turn: np.ndarray

    def __len__(self):
        return len(self.H)

    def __getitem__(self, key):
        return Measured(*(getattr(self, k)[key] for k in self.__dataclass_fields__))

    @staticmethod
    def join(parts):
        return Measured(*(np.concatenate([getattr(p, k) for p in parts])
                          for k in Measured.__dataclass_fields__))


class _Overlapping:
    """Least squares for the intensities of spots, all that overlap together, where G says what
    each puts into the pixels."""
    def __init__(self, G):
        self.G = G
        self.loops = None if kernels.loops is None else kernels.loops.Overlaps(
            G.data.astype(float), G.indices.astype(np.int32), G.indptr.astype(np.int32),
            G.shape[0])

    def __call__(self, d, var, inverse=False):
        """The intensities, the diagonal of their normal matrix and, if wanted, that of its
        inverse, for the counts d with the variances var."""
        out = self.loops and self.loops.solve(d, 1 / var, inverse)
        if out:
            return out
        I, N = _solve(self.G, d, var)
        return I, N.diagonal(), _inverse_diagonal(N) if inverse else None


def _solve(G, d, var):
    """The intensities and the normal matrix."""
    W = sparse.diags(1 / var)
    N = (G.T @ W @ G).tocsc()
    b = G.T @ (d / var)
    diagonal = N.diagonal()
    empty = diagonal <= 0
    # neighbours that cannot be told apart share what there is
    N = N + sparse.diags(np.where(empty, 1.0, 1e-3 * diagonal))
    return sparse.linalg.splu(N.tocsc()).solve(np.asarray(b, float)), N


def _rows(G, keep):
    """The rows `keep` (rising) of a sparse matrix kept by columns."""
    if kernels.loops is None:
        return G.tocsr()[keep].tocsc()
    to = np.full(G.shape[0], -1, np.int32)
    to[keep] = np.arange(len(keep), dtype=np.int32)
    return sparse.csc_matrix(kernels.loops.choose(
        G.data, G.indices.astype(np.int32), G.indptr.astype(np.int32), to),
        (len(keep), G.shape[1]))


def _pixel_sums(R, I, counts, rest, level, n, plain, var):
    """Sums over the pixels of each spot: the profile; what is found, where what the fit leaves
    over (`rest`) goes to the spots of a pixel by what each puts there; background; pixels it is
    from; variances without spots, and with them by the same shares; squares and product of counts
    and profile less their means; and the number of pixels."""
    m = R.shape[1]
    p = R.data.astype(float)
    if kernels.loops is not None:
        return kernels.loops.pixel_sums(
            p, R.indices.astype(np.int32), R.indptr.astype(np.int32),
            np.array([counts, rest, level, n, plain, var], float), np.asarray(I, float)).T
    r, c = R.indices, np.repeat(np.arange(m), np.diff(R.indptr))
    part = np.maximum(I, 1e-6 * abs(I).max(initial=1e-9))[c] * p
    part = part / np.bincount(r, part, R.shape[0])[r]
    pixels = np.bincount(c, minlength=m)
    x, y = counts[r], p
    with np.errstate(all="ignore"):
        x, y = (v - (np.bincount(c, v, m) / pixels)[c] for v in (x, y))
    return [*(np.bincount(c, v, m) for v in (
        p, rest[r] * part + I[c] * p, level[r], n[r], plain[r], var[r] * part, x * x, x * y,
        y * y)), pixels]


def _integrate_block(job):
    scan, pred, shape, first, last, gain, noise, deep = job
    lo, hi = _slices(scan, pred, shape)
    z = pred.centre("z")
    mine = (z >= first) & (z < last)
    if first == 0:
        mine |= z < 0
    if last == len(scan):
        mine |= z >= last
    a, b = (min(first, lo[mine].min()), max(last, hi[mine].max() + 1)) if mine.any() \
        else (first, last)
    a, b = max(0, a - deep), min(len(scan), b + deep)
    near = np.nonzero((hi >= a) & (lo < b))[0]
    twin = pred.part is not None and pred.part.any()
    pred, mine = pred[near], mine[near]
    images, valid = _stack(scan, a, b)
    G = _profiles(scan, pred, shape, a, b)
    covered = np.zeros(images.size, bool)
    covered[G.indices] = True
    free = valid & ~covered.reshape(images.shape)
    wide = max(WINDOW, shape.half)
    base, n = _ground(images, free, wide, deep, gain, noise)
    keep = np.flatnonzero(covered & valid.ravel())
    R = _rows(G, keep)
    level, n = _read(base, keep, images.shape), _read(n, keep, images.shape)
    d = (images.ravel()[keep] - level).astype(float)
    level = np.maximum(level, 0).astype(float)
    var = noise**2 + gain * np.maximum(level, .02 * gain)
    solve = _Overlapping(R)
    for _ in range(3):
        I, *_ = solve(d, var)
        model = np.asarray(R @ np.maximum(I, 0)).ravel()
        var = noise**2 + gain * np.maximum(level + model, .02 * gain)
    if (pred.lead != near).any():       # spots nobody can tell apart are measured as one
        lead, group = np.unique(pred.lead, return_inverse=True)
        share = np.maximum(I, 0) + 1e-6 * abs(I).max(initial=1e-9)
        share = share / np.bincount(group, share)[group]
        R = (R @ sparse.csc_matrix((share, (np.arange(len(near)), group)))).tocsc()
        first = np.unique(group, return_index=True)[1]
        mine = mine[first] & (near[first] == lead)
        near, pred = near[first], pred[first]
        solve = _Overlapping(R)
    I, N, sig = solve(d, var, inverse=True)
    rest = d - np.asarray(R @ I).ravel()
    inside, got, level, nb, vb, much, xx, xy, yy, pixels = _pixel_sums(
        R, I, d, rest, level, n, noise**2 + gain * np.maximum(level, .02 * gain), var)
    with np.errstate(all="ignore"):
        total, level_, nb, vb = got / inside, level / pixels, nb / pixels, vb / pixels
        tsig = np.sqrt((much + pixels**2 * vb / np.maximum(nb, 1)) / inside**2
                       + np.maximum(sig - 1 / N, 0))
        fsig = np.sqrt(sig + vb / np.maximum(nb, 1))
        seen = np.asarray(R.sum(axis=0)).ravel()
        agree = xy / np.sqrt(xx * yy)
        # the fit knows where to look; the sum of a very strong spot needs no shape, but takes what
        # the many neighbours in a twin leave over
        w = 1 / (1 + (SUM * gain / np.maximum(total, 1e-9)) ** 2)
    w = np.where((total > 0) & np.isfinite(total) & (not twin), w, 0)
    both = w * np.nan_to_num(total) + (1 - w) * I
    sigma = w * np.nan_to_num(tsig) + (1 - w) * fsig
    out = Measured(pred.H, near, both, sigma, I, fsig, total, tsig, seen, np.nan_to_num(agree), level_,
                   pred.centre("i"), pred.centre("j"), pred.centre("z"),
                   np.einsum("nwc,w->nc", pred.s1, pred.weights), pred.lorentz @ pred.weights,
                   pred.turn @ pred.weights)
    return out[mine & (pixels > 0)]


def _inverse_diagonal(N):
    """The diagonal of N^-1 for a matrix of many small blocks."""
    N = N.tocsr()
    count, label = connected_components(N, False)
    order = np.argsort(label, kind="stable")
    size = np.bincount(label, minlength=count)
    ends = np.cumsum(size)
    out = np.empty(N.shape[0])
    single = size == 1
    lone = order[(ends - 1)[single]]
    out[lone] = 1 / N.diagonal()[lone]
    P = N[order][:, order]
    for e, s in zip(ends[~single], size[~single]):
        out[order[e - s:e]] = np.diag(np.linalg.inv(P[e - s:e, e - s:e].toarray()))
    return out


def _shape_block(job):
    """What a block of images says about the shape: normal equations of the tables, and of the
    share that comes in each step of the crystal angle."""
    scan, pred, I, shape, first, last, gain, noise, least = job
    lo, hi = _slices(scan, pred, shape)
    near = np.nonzero((hi >= first) & (lo < last))[0]
    pred, I, lo, hi = pred[near], I[near], lo[near], hi[near]
    n = shape.tables.shape[1]
    N = [sparse.csr_matrix((n * n, n * n)) for _ in range(9)]
    r = np.zeros((9, n * n))
    m = len(shape.angle) - 1
    M, s = np.zeros((m, m)), np.zeros(m)
    if not len(pred):
        return N, r, M, s
    images, valid = _stack(scan, first, last)
    G = _profiles(scan, pred, shape, first, last)
    covered = np.zeros(images.size, bool)
    covered[G.indices] = True
    free = valid & ~covered.reshape(images.shape)
    base, _ = _ground(images, free, max(WINDOW, shape.half), 1, gain, noise)
    model = np.asarray(G @ np.maximum(I, 0))
    z = pred.centre("z")
    good = np.nonzero((I > least) & (lo >= first) & (hi < last) & (z >= first) & (z < last)
                      & pred.alone)[0]
    if kernels.loops is not None:
        i, j, values, r, M, s = kernels.loops.shape_sums(
            _parts_of(scan, pred, lo, hi - lo + 1, hi - lo + 1), shape.parts(),
            np.ascontiguousarray(I, float), good, images, valid, base, model.astype(float),
            first, gain, noise)
        twice = i != j
        both = np.r_[i, j[twice]], np.r_[j, i[twice]]
        return [sparse.csr_matrix((np.r_[v, v[twice]], both), (n * n, n * n))
                for v in values.T], r, M, s
    high, wide = images.shape[1:]
    steps = np.diff(shape.angle)
    for part in np.array_split(good, len(good) // 200 + 1):
        if not len(part):
            continue
        some = pred[part]
        i, j, di, dj = _box(some, shape.half)
        ok = (i >= 0) & (i < wide) & (j >= 0) & (j < high)
        ic, jc = np.clip(i, 0, wide - 1), np.clip(j, 0, high - 1)
        at, w = shape.nodes(di, dj)                             # [4, n, wave, y, x]
        w = w * some.weights[None, None, :, None, None]
        g = shape.at(di, dj, some.centre("i"), some.centre("j"))
        count = int((hi - lo)[part].max()) + 1
        f = _rocked(scan, some, shape, lo[part], count)          # [n, wave, k]
        where = shape.places(some.centre("i"), some.centre("j"))
        # the share of each angular step in each image
        k = lo[part][:, None] + np.arange(count + 1)[None]
        e3 = (k[:, None, :] - some.z[:, :, None]) * (abs(scan.step) * some.turn)[:, :, None]
        upto = np.clip((e3[..., None] - shape.angle[:-1]) / steps, 0, 1)
        part_of = np.diff(upto, axis=2)                          # [n, wave, k, step]
        for c in range(count):
            t = lo[part] + c
            inside = ok & (t <= hi[part])[:, None, None]
            tt = np.clip(t, first, last - 1)[:, None, None] - first
            inside &= valid[tt, jc, ic]
            pixel = ((tt * high + jc) * wide + ic).ravel()
            b = _read(base, pixel, images.shape)
            e = model[pixel]
            d = (images.ravel()[pixel] - b - e).reshape(tt.shape[:1] + jc.shape[1:])
            weight = 1 / (noise**2 + gain * np.maximum(b + e, .02 * gain) + (.02 * e)**2)
            weight = np.where(inside, weight.reshape(d.shape), 0)
            much = (I[part][:, None] * f[:, :, c])[None, :, :, None, None]
            a = w * much                                         # shares of the mesh points
            # the residual plus what the present table put there
            y = d + np.einsum("nw,nwyx->nyx", much[0, :, :, 0, 0], g
                              * some.weights[None, :, None, None])
            row = np.arange(y.size).reshape(y.shape)
            row = np.broadcast_to(row[None, :, None], at.shape)
            keep = a != 0
            A = sparse.csr_matrix((a[keep], (row[keep], at[keep])), (y.size, n * n))
            for q in range(9):
                v = (weight * where[:, q][:, None, None]).ravel()
                use = np.nonzero(v)[0]
                if len(use):
                    B = A[use]
                    N[q] = N[q] + B.T @ sparse.diags(v[use]) @ B
                    r[q] += B.T @ (v[use] * y.ravel()[use])
            # the rocking curve: the same pixels, the table fixed
            h = I[part][:, None, None, None] * some.weights[None, :, None, None] * g
            now = np.diff(shape.come)
            yr = d + np.einsum("nwyx,nw->nyx", h, part_of[:, :, c] @ now)
            uu = np.einsum("nayx,nbyx,nyx->nab", h, h, weight)
            M += np.einsum("nap,nab,nbq->pq", part_of[:, :, c], uu, part_of[:, :, c])
            s += np.einsum("nap,nayx,nyx,nyx->p", part_of[:, :, c], h, weight, yr)
    return N, r, M, s


def _smooth(n, two=False):
    """Second differences of values on a line, or on a square mesh."""
    D = sparse.diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n))
    if not two:
        return D.T @ D
    E = sparse.eye(n)
    return sparse.kron(E, D.T @ D) + sparse.kron(D.T @ D, E)


def _solve_band(A, b):
    """The solution for a positive definite sparse matrix that is zero far from the diagonal."""
    A = sparse.triu(A, format="coo")
    A.sum_duplicates()
    wide = (A.col - A.row).max()
    band = np.zeros((wide + 1, A.shape[0]))
    band[wide + A.row - A.col, A.col] = A.data
    return scipy.linalg.solveh_banded(band, b, check_finite=False)


def new_shape(shape, sums, firm=1e-3):
    """The shape from the normal equations of the blocks."""
    N = [sum(b[0][q] for b in sums) for q in range(9)]
    r = sum(b[1] for b in sums)
    M, s = sum(b[2] for b in sums), sum(b[3] for b in sums)
    n = shape.tables.shape[1]
    S = _smooth(n, True)
    a = np.linspace(-1, 1, n)
    radius = np.hypot(a[None], a[:, None]).ravel()
    ring = np.rint(radius * (n - 1) / 4).astype(int)

    def table(N, r, prior=None, pull=0.0):
        size = N.diagonal().max()
        A = N + firm * size * S + 1e-9 * size * sparse.eye(n * n)
        if prior is not None:
            A, r = A + pull * sparse.eye(n * n), r + pull * prior
        t = _solve_band(A, r)
        faint = t < .02 * t.max()                   # its foot is noise: the mean of each ring
        t[faint] = (np.bincount(ring[faint], t[faint], ring.max() + 1)
                    / np.maximum(np.bincount(ring[faint], minlength=ring.max() + 1), 1))[ring[faint]]
        t = np.where(radius <= 1, np.maximum(t, 0), 0)
        return t / (t.sum() * shape.step**2)
    whole = table(sum(N), r.sum(axis=0))
    # places with few spots follow the whole detector
    pull = .02 * sum(N).diagonal().max()
    tables = np.array([table(N[q], r[q], whole, pull) if N[q].nnz else whole for q in range(9)])
    size = np.diag(M).max()
    # images are wide compared with the steps: many curves would do, the smoothest is wanted
    U = np.linalg.cholesky(M + 1e-2 * size * _smooth(len(M)).toarray()
                           + 1e-9 * size * np.eye(len(M))).T
    c, _ = optimize.nnls(U, scipy.linalg.solve_triangular(U, s, trans=1))
    # one summit, the one with the most in it, and what is left on its sides
    label, _ = ndimage.label(c > .004 * c.max())
    a, b = np.flatnonzero(label == 1 + np.argmax(np.bincount(label, c)[1:]))[[0, -1]] + [0, 1]
    c[:a], c[b:] = 0, 0
    come = np.r_[0, np.cumsum(c)] / c.sum()
    # the mesh follows the width
    new = replace(shape, tables=tables.reshape(9, n, n), come=come)
    reach = 1.5 * max(-shape.angle[a], shape.angle[b])
    angle = np.linspace(-reach, reach, len(shape.angle))
    return replace(new, angle=angle, come=np.interp(angle, shape.angle, come))


# The whole way ---------------------------------------------------------------------------------
@dataclass
class Rule:
    """Reflections a centred lattice allows: those whose product with each vector is whole."""
    letter: str
    vectors: np.ndarray                 # n x (3 + d)

    def __call__(self, H):
        if not len(self.vectors):
            return np.ones(len(H), bool)
        v = H @ self.vectors.T
        return (abs(v - np.rint(v)) < .01).all(axis=1)


CENTRED = {"P": [], "A": [[0, .5, .5]], "B": [[.5, 0, .5]], "C": [[.5, .5, 0]],
           "I": [[.5, .5, .5]], "F": [[0, .5, .5], [.5, 0, .5], [.5, .5, 0]],
           "R": [[2 / 3, 1 / 3, 1 / 3], [1 / 3, 2 / 3, 2 / 3]]}


def lattice_rule(H):
    """The centring the indexed spots obey; satellites may do so with a shift of 1/2 in phase."""
    from .peaks import centring
    d = H.shape[1] - 3
    main = (H[:, 3:] == 0).all(axis=1)
    letter = centring(H[main, :3])
    out = []
    for t in CENTRED[letter]:
        best = max(((Rule("", np.array([[*t, *np.array(p) / 2]]))(H).mean(), -sum(p), p)
                    for p in np.ndindex(*[2] * d)), default=(1, 0, ()))
        if best[0] < .95:                               # the satellites know nothing of it
            return Rule("P", np.zeros((0, 3 + d)))
        out.append([*t, *np.array(best[2]) / 2])
    return Rule(letter, np.reshape(out, (-1, 3 + d)))


def on_known_cell(UB, cell, within=.08):
    """The cell `cell` turned as the lattice UB is, or an error if it is not in that lattice. A
    lattice that takes in satellites near a half or a third has cells so much larger."""
    from .geometry import Cell
    A = np.linalg.inv(UB)
    want = Cell(*cell).direct
    size = np.linalg.norm(want, axis=1)
    reach = int(np.ceil(size.max() / np.linalg.norm(A, axis=1).min())) + 1
    for part, near in ((1, within), (2, within / 4), (3, within / 4)):
        best = (np.inf, None)
        steps = np.arange(-reach * part, reach * part + 1)
        n = np.array(np.meshgrid(*[steps] * 3)).reshape(3, -1).T
        v = n @ A / part
        length = np.linalg.norm(v, axis=1)
        some = [np.nonzero(abs(length - s) < near * s)[0] for s in size]
        G = want @ want.T
        for a in some[0]:
            for b in some[1][abs(v[some[1]] @ v[a] - G[0, 1]) < near * size[0] * size[1]]:
                for c in some[2]:
                    M = v[[a, b, c]]
                    if np.linalg.det(M) < 0:
                        continue
                    miss = abs((M @ M.T - G) / np.outer(size, size)).max()
                    if miss < best[0]:
                        best = miss, M
        if best[0] <= near:
            break
    else:
        raise ValueError("the spots do not lie on the cell that was given; without one the "
                         "program looks for it")
    # the axes of the lattice may be off a little: only their directions are taken
    a, _, b = np.linalg.svd(best[1].T @ np.linalg.inv(want).T)
    return a @ b @ np.linalg.inv(want)


def crystal_system(cell):
    """The letter of the system whose metric a cell has that somebody wrote down; the axes of the
    conventional setting only. An angle of 90.1 degrees is meant: it is no right angle."""
    (a, b, c), angles = cell[:3], np.array(cell[3:])
    right = abs(angles - 90) < .005
    alike = abs(a - b) < 2e-4 * a
    if right.all():
        if alike:
            return "c" if abs(a - c) < 2e-4 * a else "t"
        return "o"
    if right[:2].all() and abs(angles[2] - 120) < .005 and alike:
        return "h"
    return "m" if right[0] and right[2] else "a"


@dataclass
class Orientation:
    setting: Setting
    H: list                             # of the spots of each scan
    good: list                          # which of them are indexed
    limits: list                        # highest satellite order of each vector
    rule: Rule
    misfit: np.ndarray                  # medians: pixels, pixels, images
    fixed: list                         # components of each q the lattice fixes
    lines: list
    share: float                        # of the spots, without those the scans cut, is indexed
    part: list                          # the part of the crystal each spot belongs to
    shared: list                        # and whether it may belong to several
    cell_esd: np.ndarray = None
    q_esd: np.ndarray = None


def orient(scans, spots, cell=None, q=None, vectors=3, order=4, fixed_geometry=False, parts=4):
    """(scans, Orientation): the cell, the modulation vectors, the orientation and the geometry
    from the spots, and of a twin those of up to `parts` parts. The scans come back changed only if
    their files left the axis open."""
    if sum(len(p) for p in spots) < 20:
        raise ValueError(f"only {sum(len(p) for p in spots)} spots were found")
    if any(s.guesses for s in scans):
        scans = _guessed(scans, spots)
    out = _best_orientation(scans, spots, cell, q, vectors, order, fixed_geometry, parts)
    if cell is not None and out[1].share < .7:
        # it may have been laid into the lattice the wrong way: the cell found without it knows
        try:
            free = orient(scans, spots, None, q, vectors, order, fixed_geometry, parts)[1]
            other = _orient(scans, spots, cell, q, vectors, order, fixed_geometry, parts,
                            on_known_cell(free.setting.UB, cell))
            if other[1].share > out[1].share + .1:
                out = other
        except (ValueError, np.linalg.LinAlgError):
            pass
    found = out[1].setting.q
    have = len(out[1].setting.parts)
    if q is None and parts > have and len(found) > 1:
        # one of the vectors may only stand for a further part of the crystal
        begin = out[1].setting.UB if cell is None else None
        for fewer, known in ((len(found) - 1, None), *((0, np.delete(found, k, 0))
                                                       for k in range(len(found)))):
            try:
                other = _orient(scans, spots, cell, known, fewer, order, fixed_geometry, parts,
                                begin)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if len(other[1].setting.parts) > have and other[1].share > out[1].share - .02:
                out = other
                break
    found = out[1].setting.q
    if q is None and len(out[1].setting.parts) > 1 and len(found) == 1 and out[1].limits[0] > 1:
        # half a vector takes up spots of the other parts by chance: the whole one needs none
        twice = 2 * found - np.rint(2 * found)
        try:
            other = _orient(scans, spots, cell, twice, 0, order, fixed_geometry, parts,
                            out[1].setting.UB if cell is None else None)
            if abs(twice).max() > .02 and other[1].share > out[1].share - .005:
                out = other
        except (ValueError, np.linalg.LinAlgError):
            pass
    setting = out[1].setting
    if cell is None and q is None and setting.system == "o" and len(setting.parts) > 1 \
            and out[1].misfit.max() > .06:
        # a twin hides an angle a little off 90 degrees: its parts lean to both sides
        tries = []
        for b, c, a in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            length = setting.cell
            try:
                tries.append(orient(scans, spots, [length[a], length[b], length[c], 90, 90.15, 90],
                                    q, vectors, order, fixed_geometry, parts))
            except (ValueError, np.linalg.LinAlgError):
                continue
        for other in sorted(tries, key=lambda t: t[1].misfit.sum())[:1]:
            if other[1].misfit.sum() < .6 * out[1].misfit.sum() \
                    and other[1].share > out[1].share - .01:
                out = other
    return out


def _best_orientation(scans, spots, cell, q, vectors, order, fixed_geometry, parts):
    """That of the first cell, or of a smaller one that explains the spots better."""
    rest = q, vectors, order, fixed_geometry, parts
    out = _orient(scans, spots, cell, *rest)
    if cell is None and parts > 1:
        # one large cell may take in both parts of a twin, which leaves many of its nodes empty
        begin = _cell_of_twin(out[1])
        if begin is not None:
            try:
                other = _orient(scans, spots, None, *rest, begin)
                if len(other[1].setting.parts) > 1 and other[1].share > out[1].share - .02:
                    return other
            except (ValueError, np.linalg.LinAlgError):
                pass
    if cell is None and q is None:
        # satellites near a third (or a quarter...) of a lattice vector lead to a cell that many
        # times too long: its main reflections are then all on every third node
        begin = _cell_within(out[1])
        if begin is not None:
            try:
                other = _orient(scans, spots, None, *rest, begin)
                whole = any(abs(n * v - np.rint(n * v)).max() < .02
                            for v in other[1].setting.q for n in range(2, 7))
                if other[1].share > out[1].share - .02 and not whole:
                    out = other
            except (ValueError, np.linalg.LinAlgError):
                pass
    if cell is None and q is None and vectors and \
            (_doubts(out[1].setting.q) or out[1].share < .9):
        # in a twin the satellites of all parts bend such a cell until they fit: then only the
        # brightest spots tell, which lie on every third node more often than the others
        tried = []
        for begin in _thirds(out[1], spots):
            try:
                other = _orient(scans, spots, None, *rest, begin)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if other[1].share > out[1].share - .02:
                if not _doubts(other[1].setting.q):
                    return other
                tried.append(other)
        if tried:                       # still in doubt, but in the cell that the intensities show
            return max(tried, key=lambda o: o[1].share)
    if cell is None and q is None and vectors and \
            out[1].share < (.95 if len(out[1].setting.parts) == 1 else .7):
        # a large cell takes in many satellites by chance; the strongest spots know better
        try:
            begin = _first_cell(scans, [p[p.I > np.quantile(p.I, .75)] for p in spots], None)[0]
            if begin is None or np.linalg.det(begin) < 1.4 * np.linalg.det(out[1].setting.UB):
                return out                              # not a smaller cell
            other = _orient(scans, spots, None, *rest, begin)
        except (ValueError, np.linalg.LinAlgError):
            return out
        if other[1].share > out[1].share + .02:
            return other
    return out


def _sublattices(n):
    """The lattices that hold every n-th node of one, as matrices of whole numbers."""
    return [np.array([[a, 0, 0], [d, b, 0], [e, f, n // a // b]])
            for a in range(1, n + 1) if n % a == 0 for b in range(1, n // a + 1)
            if n // a % b == 0
            for d in range(b) for e in range(n // a // b) for f in range(n // a // b)]


def _cell_within(found, most=6):
    """The reciprocal lattice of a smaller cell if nearly all main reflections that were found
    are on every n-th node of the lattice, which no centring does, and None if they are not."""
    from .peaks import _reduced
    H = np.concatenate([h[g & (k == 0) & ~h[:, 3:].any(axis=1), :3]
                        for h, g, k in zip(found.H, found.good, found.part)])
    if len(H) < 50:
        return None
    size = 12
    grid = np.array(np.meshgrid(*[np.arange(size)] * 3, indexing="ij")).reshape(3, -1).T
    grid = grid[Rule(found.rule.letter, found.rule.vectors[:, :3])(grid)]
    for n in range(most, 1, -1):                        # the smallest cell first
        for M in _sublattices(n):
            inside, nodes = ((abs(k - np.rint(k)) < .01).all(axis=1).mean() for k in
                             (h @ np.linalg.inv(M).T for h in (H, grid)))
            if inside > .97 and nodes < .6:
                return np.linalg.inv(_reduced(np.linalg.inv(found.setting.UB @ M)))
    return None


def _thirds(found, spots, least=1.15):
    """The reciprocal lattices with a third of one axis of the cell, for the axes on whose every
    third node the main reflections have `least` times the intensity that chance gives them,
    the most likely first."""
    from .peaks import _reduced
    rows = [g & (k == 0) & ~h[:, 3:].any(axis=1) for h, g, k in zip(found.H, found.good,
                                                                    found.part)]
    H = np.concatenate([h[r, :3] for h, r in zip(found.H, rows)])
    I = np.concatenate([p.I[r] for p, r in zip(spots, rows)])
    if len(H) < 50:
        return []
    gain = [I[H[:, c] % 3 == 0].sum() / I.sum() * 3 for c in range(3)]
    return [np.linalg.inv(_reduced(np.linalg.inv(found.setting.UB @ np.diag(np.where(
        np.arange(3) == c, 3, 1))))) for c in np.argsort(gain)[::-1] if gain[c] > least]


def _cell_of_twin(found, most=6):
    """The reciprocal lattice of a smaller cell if the indices are those of two such lattices in
    different directions, and None if they are not."""
    from .peaks import _reduced
    H = np.concatenate([h[g & (k == 0) & ~h[:, 3:].any(axis=1), :3]
                        for h, g, k in zip(found.H, found.good, found.part)])
    if len(H) < 100:
        return None
    size = 12                                           # of a block of nodes
    grid = np.array(np.meshgrid(*[np.arange(size)] * 3, indexing="ij")).reshape(3, -1).T
    grid = grid[Rule(found.rule.letter, found.rule.vectors[:, :3])(grid)]
    for n in range(2, most + 1):
        cells = _sublattices(n)
        inside, nodes = (np.array([(abs(k - np.rint(k)) < .01).all(axis=1) for k in
                                   (h @ np.linalg.inv(M).T for M in cells)], float) for h in (H, grid))
        both, by_chance = (v.mean(axis=1)[:, None] + v.mean(axis=1) - v @ v.T / v.shape[1]
                           for v in (inside, nodes))
        alone = inside.mean(axis=1)
        both[(alone > .9)[:, None] | (alone > .9) | (by_chance > .8) | (both < .95)] = 0
        if both.any():
            i, j = np.unravel_index(both.argmax(), both.shape)
            UB = found.setting.UB @ cells[i if alone[i] >= alone[j] else j]
            return np.linalg.inv(_reduced(np.linalg.inv(UB)))
    return None


def _orient(scans, spots, cell, q, vectors, order, fixed_geometry, parts=1, begin=None):
    from . import peaks
    which = detectors(scans)
    m = which.max() + 1
    I = np.concatenate([p.I for p in spots])
    setting, limits, part, shared, taken = None, [], [], [], []

    def positions():
        """The spots in reciprocal space, all as if in the first scan."""
        return [reciprocal(adjusted(s, setting, d), p.i, p.j, p.z) @ spin(t)
                for s, p, d, t in zip(scans, spots, which, setting.turns)]

    def fractions():
        return [x @ np.linalg.inv(setting.UB).T for x in positions()]

    def indexed(within, brightest, far=np.inf):
        nonlocal part, shared, taken
        H, use, part, shared, taken = [], [], [], [], []
        for x, p in zip(positions(), spots):
            faint = np.quantile(p.I, .2 if brightest else 0) if len(p) else 0
            H.append(np.zeros((len(p), 3 + len(setting.q)), int))
            best, ways = np.full(len(p), np.inf), np.zeros(len(p), int)
            part.append(np.zeros(len(p), int))
            for k, R in enumerate(setting.parts):
                h = x @ R @ np.linalg.inv(setting.UB).T
                n, ok = peaks.index(h, setting.q, limits, within)
                miss = np.linalg.norm((n[:, :3] + n[:, 3:] @ setting.q - h) @ setting.UB.T, axis=1)
                better = ok & (miss < best) | (k == 0)
                H[-1][better], part[-1][better] = n[better], k
                best[ok & better] = miss[ok & better]
                # two spots that touch are found as one, in a place that is neither's
                ways += ok | (abs(h - np.rint(h)) < .15).all(axis=1)
                if len(setting.parts) > 1 and len(setting.q):
                    ways += ~ok & (abs(h - np.rint(h)) >= .15).any(axis=1) \
                        & peaks.index(h, setting.q, limits, .1)[1]
            shared.append(ways > 1)
            taken.append(np.isfinite(best))
            use.append(taken[-1] & (np.linalg.norm(x, axis=1) < far) & ~p.edge
                       & (p.I > brightest * p.sigma)
                       & (p.I >= faint))
        clear = [u & ~v for u, v in zip(use, shared)]
        if len(setting.parts) > 1 and min(sum((c & (n == k)).sum() for c, n in zip(clear, part))
                                          for k in range(len(setting.parts))) >= 30:
            use = clear
        return H, use

    def look_for_parts(share, halves=None):
        """Further parts of the crystal, whose lattices hold what those known leave over: any,
        or those on a lattice that has the given halves of lattice vectors as well (a list of
        vectors for each such lattice)."""
        nonlocal setting
        while len(setting.parts) < parts:
            before = setting
            H, _ = indexed(.1, 0)
            main = [(h[:, 3:] == 0).all(axis=1) for h in H]
            rule = lattice_rule(np.concatenate([h[m & (n == 0), :3] for h, m, n
                                                in zip(H, main, part)]))
            x = positions()
            clear = 10 if halves is None else 5
            fair = [~p.edge & (p.I > clear * p.sigma) for p in spots]
            left, I = (np.concatenate([y[f & ~t] for y, f, t in zip(v, fair, taken)])
                       for v in (x, [p.I for p in spots]))
            most = max(20, .03 * sum(f.sum() for f in fair))
            if halves is None:
                new = domains.further(left, I, setting.UB, rule, setting.parts, most, share)
            else:
                new = domains.through(left, I, setting.UB, [_with(setting.UB, v) for v in halves],
                                      rule, setting.parts)
            if new is None:
                return
            setting = replace(setting, parts=np.concatenate([setting.parts, new[0][None]]))
            _, use, _ = refined(.05, 10, free)
            if sum((u & (n == len(setting.parts) - 1)).sum() for u, n in zip(use, part)) \
                    < (20 if halves is None else 10):
                setting = before
                return

    def refined(within, brightest, what, far=np.inf):
        nonlocal setting
        H, use = indexed(within, brightest, far)
        if sum(u.sum() for u in use) < 12:
            raise ValueError("the spots do not fit one lattice: more than one crystal, or a "
                             "geometry the headers do not describe")
        setting, r = refine_geometry(scans, spots, H, setting, what, use, 8, part)
        return H, use, r

    def parts_the_right_way_round():
        """With beta near 90 degrees half a turn about a nearly leaves the lattice as it is: which
        of the two a part has, only its finer places tell."""
        nonlocal setting
        axis = np.linalg.inv(setting.UB)[0]
        other = turn(axis / np.linalg.norm(axis), 180.)
        indexed(.05, 0)
        fair = [t & ~v & ~p.edge & (p.I > 8 * p.sigma) for t, v, p in zip(taken, shared, spots)]
        x, own = (np.concatenate([a[f] for a, f in zip(v, fair)]) for v in (positions(), part))
        new = setting.parts.copy()
        for k in range(1, len(new)):
            miss = []
            for R in (new[k], new[k] @ other):
                h = x[own == k] @ R @ np.linalg.inv(setting.UB).T
                n, ok = peaks.index(h, setting.q, limits, .06)
                d = (n[:, :3] + n[:, 3:] @ setting.q - h) @ setting.UB.T
                miss.append(np.where(ok, np.linalg.norm(d, axis=1), .06))
            if len(miss[0]) >= 20 and miss[1].mean() < miss[0].mean():
                new[k] = new[k] @ other
        changed = (new != setting.parts).any()
        setting = replace(setting, parts=new)
        return changed

    def misfit(r, use):
        return np.nanmedian(abs(np.concatenate([a[u] for a, u in zip(r, use)])), axis=0)

    def unclaimed():
        """The fractional indices of the spots no other part of the crystal takes, and which."""
        nonlocal setting, limits
        rows = np.ones(len(I), bool)
        if len(setting.parts) > 1:      # the satellites of the others need a first vector
            indexed(.1, 0)
            some = ~np.concatenate(taken) | (np.concatenate(part) == 0)
            _, found, *_ = peaks.find_q(np.concatenate(fractions())[some] @ setting.UB.T,
                                        setting.UB, I[some], 1, order, .04)
            before = setting
            if found:
                setting, limits = replace(setting, q=found[0].q[None]), [found[0].order]
            indexed(.15, 0)             # and spots that touch lie between their places
            rows = ~np.concatenate(taken)
            indexed(.05, 0)
            rows |= np.concatenate(taken)
            setting, limits = before, []
        else:
            indexed(.05, 0)
        rows &= np.concatenate(part) == 0
        return np.concatenate(fractions())[rows], rows

    def vectors_found():
        h, rows = unclaimed()
        if len(setting.parts) > 1:      # what a twin leaves over may be spots that touch
            fair = np.concatenate([~p.edge & (p.I > 10 * p.sigma) for p in spots])
            if (abs(h - np.rint(h)) > .1).any(axis=1)[fair[rows]].sum() < .03 * fair.sum():
                return []
        _, found, *_ = peaks.find_q(h @ setting.UB.T, setting.UB, I[rows], vectors, order, .04)
        return [v for v in found if not beside(v.q)]

    def beside(q):
        """Whether a vector leads from spots to their own edges."""
        near = 2 * max(np.linalg.norm(s.fast) / (s.wavelength * abs(s.origin @ s.normal))
                       for s in scans)
        away = q - np.rint(q)
        return abs(away).max() < .05 or np.linalg.norm(setting.UB @ away) < near

    def in_system(UB, system):
        now = np.array(peaks.cell_of(UB))
        now = np.array(SYSTEMS[system][1](now[list(FREE[system])]), float)
        u, _, v = np.linalg.svd(UB @ np.linalg.inv(b_matrix(now)))
        return replace(setting, cell=now, system=system, U=u @ v)
    axes = []
    for s in scans:
        axis = s.outer @ s.axis
        if not axes or max(a @ axis for a in axes) < 1 - 1e-6:
            axes.append(axis)
    axes = np.array(axes)
    setting = Setting(None, "a", None, np.zeros((0, 3)), np.zeros((len(scans), 3)),
                      np.zeros((m, 3)), np.zeros((m, 3)), axes, np.zeros((len(axes), 2)))
    flat = electrons(scans[0])
    free = () if fixed_geometry else ("shift",) if flat else ("shift", "tilt")
    first, k = _first_cell(scans, spots, cell) if begin is None else (begin, None)
    steps = ((.25, 30, free[:1], np.inf), (.1, 20, free, np.inf), (.05, 10, free, np.inf))
    if k is None:
        setting = in_system(first, "a")
    else:                               # the scans do not agree yet: one of them leads the way
        lead = _orient(scans[k:k + 1], spots[k:k + 1], cell, None, 0, order,
                       fixed_geometry)[1].setting
        setting = replace(setting, shift=setting.shift.copy(), tilt=setting.tilt.copy())
        setting.shift[which[k]], setting.tilt[which[k]] = lead.shift[0], lead.tilt[0]
        setting = in_system(spin(lead.turns[0]) @ lead.UB, "a")
        setting.lean[np.argmax(axes @ (scans[k].outer @ scans[k].axis))] = lead.lean[0]
        size = np.linalg.norm(setting.UB, axis=0).max()
        steps = ((.3, 10, (), 5 * size), (.2, 10, (), 10 * size), (.15, 10, (), 20 * size)) + steps
    for within, brightest, what, far in steps:
        _, use, r = refined(within, brightest, what, far)
    if cell is not None and crystal_system(cell) == "m" and \
            (peaks.cell_of(setting.UB)[4] - 90) * (cell[4] - 90) < 0:
        # near 90 degrees a and c fit both ways round: take beta on the side that was given
        setting = in_system(setting.UB @ np.diag([1., -1, -1]), setting.system)
        _, use, r = refined(within, brightest, what, far)
    # as much symmetry as the spots bear
    plain, before = setting, misfit(r, use)
    if flat and not fixed_geometry:                     # only right angles tell of distortion
        free += ("tilt",)
    for within in (.02, .007, .003) if cell is None else (None,):
        if within is None:
            UB, system = plain.UB, crystal_system(cell)
        else:
            UB, lattice, _ = peaks.conventional(plain.UB, within)
            system = lattice[0]
        setting = in_system(UB, system)
        for near in (.2, .1) if flat else ():
            refined(near, 10, free)
        _, use, r = refined(.05, 10, free)
        if cell is not None or (misfit(r, use) < 1.2 * before + .03).all():
            break
    # what a second lattice holds of the rest is no satellite; few of these fall on one by chance
    look_for_parts(.15 if q is not None or vectors else .1)
    if q is not None:
        setting = replace(setting, q=np.reshape(np.array(q, float), (-1, 3)))
        limits = [min(order, 2)] * len(setting.q)
        free += ("q",)
        # the lattice looks the same from several sides, the satellites need not
        ways = []
        for T in peaks.lattice_rotations(setting.UB, .003):
            h = np.concatenate(fractions()) @ T
            ways.append((peaks.index(h, setting.q, limits, .05)[1].mean() + 1e-3 * (T == np.eye(3))
                         .all(), T))
        T = max(ways, key=lambda w: w[0])[1]
        if (T != np.eye(3)).any():
            setting = in_system(setting.UB @ np.linalg.inv(T).T, setting.system)
    elif vectors:
        found = vectors_found()
        # spots at half a lattice vector are more often those of a twin than satellites: where
        # the lattice with such points has a rotation of its own, a part turned so is tried first
        near = [np.rint(2 * v.q) / 2 for v in found if abs(2 * v.q - np.rint(2 * v.q)).max() < .1]
        if near and len(setting.parts) < parts:
            have = len(setting.parts)
            look_for_parts(0, [near])
            if len(setting.parts) > have:
                found = vectors_found()
        half = [v for v in found if abs(2 * v.q - np.rint(2 * v.q)).max() < .02]
        if half and cell is None:                       # a larger cell
            setting = in_system(_with(setting.UB, [np.rint(2 * v.q) / 2 for v in half]), "a")
            _, use, r = refined(.05, 10, free)
            best = setting, misfit(r, use)
            UB, lattice, _ = peaks.conventional(setting.UB, .003)
            setting = in_system(UB, lattice[0])
            _, use, r = refined(.05, 10, free)
            if (misfit(r, use) > 1.2 * best[1] + .03).any():
                setting = best[0]
            found = vectors_found()
        def halved(v):                  # twice the vector has fewer components: (x 0 1/2)
            return v.order > 1 and (abs(2 * v.q - np.rint(2 * v.q)) > .05).sum() < \
                (abs(v.q - np.rint(v.q)) > .05).sum()
        while len(setting.parts) < parts and (len(found) > 1 or any(map(halved, found)) or
                                              found and _doubts(np.array([v.q for v in found]))):
            # the spots of a further part of the crystal pass for satellites of more vectors, or
            # of one of which the true vector is the double: with one vector alone, and then
            # with its double, such a part is looked for first
            before, have = setting, len(setting.parts)
            twice = [(2 * v.q - np.rint(2 * v.q), max(1, v.order // 2)) for v in found
                     if v.order > 1]
            for q1, n in [(v.q, v.order) for v in found] + [t for t in twice if not beside(t[0])]:
                setting, limits = replace(before, q=q1[None]), [n]
                try:
                    refined(.04, 10, free + ("q",))
                    look_for_parts(.05)
                    if len(setting.parts) == have:      # one too faint for that: the twins that
                        look_for_parts(0, HALVES)       # a lattice with halves allows
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if len(setting.parts) > have:
                    break
            if len(setting.parts) == have:
                setting, limits = before, []
                break
            setting, limits = replace(setting, q=np.zeros((0, 3))), []
            found = vectors_found()
        if found:
            setting = replace(setting, q=np.array([v.q for v in found]))
            limits = [v.order for v in found]
            free += ("q",)
    refined(.04, 10, free)
    if q is None and any(beside(v) for v in setting.q):
        limits = [n for n, v in zip(limits, setting.q) if not beside(v)]
        setting = replace(setting, q=np.array([v for v in setting.q if not beside(v)])
                          .reshape(-1, 3))
        free = tuple(w for w in free if w != "q" or limits)
        refined(.04, 10, free)
    if q is not None or vectors:
        look_for_parts(.1)
    H, use, r = refined(.025, 8, free)
    if len(setting.parts) > 1 and setting.system == "m" and abs(setting.cell[4] - 90) < 1:
        for _ in range(3):
            if not parts_the_right_way_round():
                break
            H, use, r = refined(.025, 8, free)
    if not fixed_geometry and sum(u.sum() for u in use) > 1000:
        H, use, r = refined(.025, 8, (*free, "warp"))
    fixed = []
    if len(setting.q):                                  # what the lattice's symmetry fixes
        rotations = peaks.lattice_rotations(setting.UB, .003)
        exact = [peaks.settle(v, np.full(3, 5e-4), rotations) for v in setting.q]
        fixed = [f for _, f in exact]
        setting = replace(setting, q=np.array([e for e, _ in exact]))
        H, use, r = refined(.025, 8, tuple(w for w in free if w != "q")
                            + (("warp",) if setting.warp is not None else ()))
    rule = lattice_rule(np.concatenate(H)[np.concatenate(use)])
    end = misfit(r, use)
    _, cell_esd, q_esd = refine_geometry(
        scans, spots, H, setting, tuple(dict.fromkeys((*free, "q")))
        + (("warp",) if setting.warp is not None else ()), use, 0, part,
        fixed or [[] for _ in setting.q])
    H, _ = indexed(.05, 0)
    # the largest part is the first
    size = sum(np.bincount(n[t & ~v], p.I[t & ~v], len(setting.parts))
               for n, t, v, p in zip(part, taken, shared, spots))
    if len(size) > 1:
        new = np.argsort(-size, kind="stable")
        lead = setting.parts[new[0]]
        setting = replace(setting, U=lead @ setting.U, parts=setting.parts[new] @ lead.T)
        part = [np.argsort(new)[n] for n in part]
    good = [t & ~p.edge for t, p in zip(taken, spots)]
    whole = np.concatenate([~p.edge for p in spots])
    share = np.concatenate(good)[whole].mean() if whole.any() else 0.0
    lines = []
    for s, g in zip(scans, good):
        if len(g) and g.mean() < .7:
            lines.append(f"{s.name}: only {100 * g.mean():.0f} % of its spots are indexed: other "
                         "crystals, ice or powder, satellites of a further vector, or a cell "
                         "that is not the crystal's (give --cell if it is known)")
    if q is None:
        lines += _doubts(setting.q)
    return scans, Orientation(setting, H, good, limits, rule, end, fixed, lines, share,
                              part, shared, cell_esd, q_esd)


# the halves of lattice vectors: each alone gives a lattice with twice as many points
HALVES = [[np.array(v) / 2] for v in np.ndindex(2, 2, 2) if any(v)]


def _doubts(q):
    """What to say of modulation vectors that were found and not given, where the spots of a
    twin or of a larger cell would have led to the same."""
    advice = "look at the picture, and give --cell, --q or --vectors where they are known"
    near = [k for k, v in enumerate(q, 1)
            if (abs(2 * v - np.rint(2 * v)) < .06).all() and abs(v - np.rint(v)).max() > .1]
    if near:
        return [" and ".join(f"q{k}" for k in near) + (" is" if len(near) == 1 else " are")
                + " close to half a lattice vector. Such spots belong more often to a further "
                "part of a twin, or to a cell twice as large, than to a modulation: " + advice]
    if len(q) > 1:
        return [f"{len(q)} modulation vectors were found. Few crystals have more than one, and "
                "the spots of a further part of a twin, or of a larger cell, look the same: "
                + advice]
    return []


def _with(UB, vectors):
    """The reciprocal lattice with halves of its vectors added."""
    from .peaks import _reduced
    rows = np.vstack([2 * np.eye(3, dtype=int), np.rint(2 * np.array(vectors)).astype(int)])
    for c in range(3):                                  # to steps
        while (rest := np.nonzero(rows[c:, c])[0] + c).size > 1:
            low = rest[np.argmin(abs(rows[rest, c]))]
            rows[[c, low]] = rows[[low, c]]
            rows[c + 1:] -= (rows[c + 1:, c] // rows[c, c])[:, None] * rows[c]
        if not rows[c, c]:
            rows[[c, rest[0]]] = rows[[rest[0], c]]
    new = UB @ rows[:3].T / 2
    if np.linalg.det(new) < 0:
        new[:, 2] *= -1
    A = _reduced(np.linalg.inv(new))
    return np.linalg.inv(A)


def _first_cell(scans, spots, cell):
    """(UB, None), or (None, the scan to begin with) if the scans together form no lattice."""
    from . import peaks

    def found(some):
        x = np.concatenate([reciprocal(scans[k], spots[k].i, spots[k].j, spots[k].z)
                            for k in some])
        try:
            UB = peaks.find_cell(x, np.concatenate([spots[k].I for k in some]))
            if cell is not None:
                UB = on_known_cell(UB, cell)
        except ValueError as e:
            return None, 0.0, e
        h = x @ np.linalg.inv(UB).T
        return UB, (abs(h - np.rint(h)) < .1).all(axis=1).mean(), None
    everything = range(len(scans))
    UB, share, e = found(everything)
    if share > .5 or len(scans) == 1:
        if UB is None:
            raise e
        return UB, None
    single = [found([k])[1] if len(spots[k]) > 100 else 0.0 for k in everything]
    if max(single) > max(share, .1):
        return None, int(np.argmax(single))
    if UB is None:
        raise e
    return UB, None


def _guessed(scans, spots):
    """The scans with the axis that lets one lattice take most spots."""
    from . import peaks
    k = int(np.argmax([len(p) for p in spots]))
    best = (-1, None)
    for guess in [{}, *scans[k].guesses]:
        s, p = replace(scans[k], **guess), spots[k]
        x = reciprocal(s, p.i, p.j, p.z)
        try:
            UB = peaks.find_cell(x, p.I)
        except ValueError:
            continue
        h = x @ np.linalg.inv(UB).T
        share = (abs(h - np.rint(h)) < .08).all(axis=1).mean() * np.linalg.det(UB)**.25
        if share > best[0]:
            best = share, guess
    if best[1] is None:
        raise ValueError("no axis of rotation lets the spots form a lattice")
    return [replace(s, **best[1], guesses=[]) if s.guesses else s for s in scans]


def _blocks(scan, step):
    n = len(scan)
    edges = np.unique(np.linspace(0, n, max(1, round(n / step)) + 1).astype(int))
    return list(zip(edges, edges[1:]))


def _length(scan, degrees):
    """How many images go into one piece of work."""
    slow = max(10, int(degrees / abs(scan.step)))
    room = int(1.2e8 / (scan.size[0] * scan.size[1]))   # in memory
    return min(max(slow, 4), max(room, 4))


@dataclass
class Integrated:
    H: np.ndarray
    I: np.ndarray
    sigma: np.ndarray
    scan: np.ndarray
    frame: np.ndarray                   # image, from 1
    source: np.ndarray                  # unit vectors seen from the crystal, towards the source
    beam: np.ndarray                    # and along the diffracted beam
    components: Components | None       # of a twin: what each spot is made of
    raw: list                           # Measured, by scan
    shapes: list
    lost: dict                          # what was left out, and why


def correction(scan, s1, lorentz):
    """What turns counts into intensities on a common scale: Lorentz factor, polarisation, what
    air, window and sensor take, and the time spent on a degree."""
    cos = s1 @ scan.beam
    share, normal = scan.polarization
    if normal is None:
        P = (1 + cos**2) / 2
    else:
        n = np.asarray(normal, float) / np.linalg.norm(normal)
        e = np.cross(n, scan.beam)
        P = (1 + share) / 2 * (1 - (s1 @ e)**2) + (1 - share) / 2 * (1 - (s1 @ n)**2)
    steep = 1 / abs(s1 @ scan.normal)
    caught = np.ones(len(s1))
    if scan.sensor:
        caught = -np.expm1(-scan.sensor * steep) / -np.expm1(-scan.sensor)
    caught = caught * np.exp(-scan.window * (steep - 1))
    far = abs(scan.origin @ scan.normal) * steep
    caught = caught * np.exp(-scan.air * (far - far.min(initial=0)))
    return abs(lorentz) / P / caught * abs(scan.step) / scan.exposure


def _first_shape(scans, spots, found, mine):
    """The `Shape` for the scans numbered `mine`, all with one detector, to begin with: normal
    distributions as wide as the spots found."""
    fair = [found.good[k] & ~found.shared[k] for k in mine]
    fair = [g & (spots[k].I > 30 * spots[k].sigma) for k, g in zip(mine, fair)]
    fair = [g if g.sum() > 20 else found.good[k] for k, g in zip(mine, fair)]
    flat, square, across, whose = [], [], [], []
    for k, g in zip(mine, fair):
        scan, p = scans[k], spots[k][g]
        r = reciprocal(scan, p.i, p.j, p.z)
        G = scan.goniometer(scan.start + scan.step * p.z)
        s1 = np.einsum("nij,nj->ni", G, r) * scan.wavelength + scan.beam
        c = np.cross(s1, scan.beam)
        flat.append(p.spread[:, :2].ravel())
        # the width of an image itself does not count
        square.append(np.maximum(p.spread[:, 2]**2 - 1 / 12, .01)
                      * (scan.step * (c @ (scan.outer @ scan.axis)))**2)
        across.append((c**2).sum(axis=1))
        whose.append(np.c_[np.full(len(p), k), found.part[k][g]])
    square, across, whose = (np.concatenate(v) for v in (square, across, whose))
    # square = eta^2 (sin(2 theta)^2 + thick^2), from the medians of spots at like angles
    thick = 0.0
    if len(square) >= 100:
        bins = np.array_split(np.argsort(across), min(len(square) // 25, 20))
        x, y = (np.array([np.median(v[b]) for b in bins]) for v in (across, square))
        (slope, start), _ = optimize.nnls(np.c_[x, np.ones(len(x))] / x[:, None], y / x)
        thick = float(np.sqrt(start / max(slope, 1e-3 * start / across.max(), 1e-30)))
    each = square / (across + thick**2)
    eta = np.median(each)
    broad = np.ones((len(scans), len(found.setting.parts)))
    for k, part in np.unique(whose, axis=0):
        some = each[(whose == (k, part)).all(axis=1)]
        broad[k, part] = (np.median(some) / eta)**(.5 * len(some) / (len(some) + 25))
    least, most = (.0005, 1.0) if electrons(scans[mine[0]]) else (.02, 1.0)
    typical = np.sqrt(np.median(across) + thick**2)
    rock = float(np.clip(np.sqrt(eta) * typical, least, most) / typical)
    return replace(Shape.gauss(scans[mine[0]], max(np.median(np.concatenate(flat)), .5), rock),
                   thick=thick, broad=broad)


def integrate(scans, spots, found, dmin, order=None, pool=None, noise=None):
    """The intensities of all reflections, satellites up to `order`. `noise` is what `noise_of`
    says of each scan, if known."""
    run = pool.map if pool else map
    which = detectors(scans)
    found = replace(found, setting=followed(scans, spots, found))
    now = [adjusted(s, found.setting, d) for s, d in zip(scans, which)]
    limits = found.limits if order is None else [order] * len(found.limits)
    noise = noise or [noise_of(s) for s in scans]
    shapes = {}
    for d in range(which.max() + 1):
        mine = [k for k in range(len(scans)) if which[k] == d]
        shape = _first_shape(now, spots, found, mine)
        # a dozen pieces spread over the scans are enough
        for cycle in range(3):
            pieces = [(k, a, b) for k in mine for a, b in _blocks(now[k], _length(now[k],
                                                                                 6 * shape.rock))]
            pieces = [pieces[n] for n in np.unique(np.linspace(0, len(pieces) - 1, 16)
                                                   .astype(int))]
            pred = {k: reflections(now[k], found.setting, k, dmin, limits, shape,
                                   found.rule) for k in {k for k, *_ in pieces}}
            part = list(run(_integrate_block, [(now[k], pred[k], shape, a, b, *noise[k],
                                                _deep(now[k])) for k, a, b in pieces]))
            jobs = []
            for (k, a, b), M in zip(pieces, part):
                I = np.zeros(len(pred[k]))
                I[M.number] = M.fit
                jobs.append((now[k], pred[k], I, shape, a, b, *noise[k]))
            # what does not look like the others may lie on a spot nobody has predicted
            usual = [M.agree[M.fit > 30 * M.fit_sigma] for M in part]
            usual = np.median(np.concatenate(usual)) if sum(map(len, usual)) else 0.0
            for (k, *_), M in zip(pieces, part):
                odd = (M.fit > 30 * M.fit_sigma) & (1 - M.agree > ODD * (1 - usual))
                pred[k].alone[M.number[odd]] = False
            clear = [M.fit[pred[k].alone[M.number]] for (k, *_), M in zip(pieces, part)]
            if sum((v > 0).sum() for v in clear) < 100:     # all lie on another part's
                clear = [M.fit for M in part]
                for p in pred.values():
                    p.alone[:] = p.lead == np.arange(len(p))
            top = np.sort(np.concatenate(clear))[::-1]
            least = max(top[min(len(top) - 1, 1500)], 100 * noise[mine[0]][0]) if len(top) else 0
            least = min(least, top[min(len(top) - 1, 100)]) if len(top) else 0
            shape = new_shape(shape, list(run(_shape_block, [(*j, least) for j in jobs])))
        shapes[d] = shape
    out, made, lost = [], [], {"half seen": 0}
    for k, s in enumerate(now):
        shape = shapes[which[k]]
        pred = reflections(s, found.setting, k, dmin, limits, shape, found.rule)
        M = Measured.join(list(run(_integrate_block, [
            (s, pred, shape, a, b, *noise[k], _deep(s))
            for a, b in _blocks(s, _length(s, 2 * LONG))])))
        good = np.isfinite(M.I) & (M.sigma > 0) & (M.seen > WHOLE)
        lost["half seen"] += int((~good).sum())
        out.append(M[good])
        made.append(_made_of(pred, out[-1].number))
    H, I, S, n, frame, u, v = [], [], [], [], [], [], []
    for k, (s, M) in enumerate(zip(now, out)):
        c = correction(s, M.s1, M.lorentz)
        G = s.goniometer(s.start + s.step * M.z) @ spin(found.setting.turns[k])
        H.append(M.H), I.append(M.I * c), S.append(M.sigma * c)
        n.append(np.full(len(M), k + 1)), frame.append(np.clip(np.floor(M.z), 0, len(s) - 1) + 1)
        u.append(np.einsum("nji,j->ni", G, -s.beam)), v.append(np.einsum("nji,nj->ni", G, M.s1))
    components = None
    if len(found.setting.parts) > 1:
        starts = np.cumsum([0] + [len(M) for M in out])
        components = Components(*(np.concatenate(w) for w in zip(*[
            (spot + a, part + 1, h) for (spot, part, h), a in zip(made, starts)])))
    return Integrated(*(np.concatenate(w) for w in (H, I, S, n, frame, u, v)), components, out,
                      list(shapes.values()), lost)


def _made_of(pred, number):
    """(spot, part, indices) of all that the measured spots `number` are made of, by spot."""
    order = np.argsort(pred.lead, kind="stable")
    start, end = (np.searchsorted(pred.lead[order], number, side) for side in ("left", "right"))
    count = end - start
    spot = np.repeat(np.arange(len(number)), count)
    rows = order[np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
                 + np.repeat(start, count)]
    return spot, pred.part[rows], pred.H[rows]


def _deep(scan):
    """Images on either side a background is averaged over: about a degree in all."""
    return int(np.clip(round(.5 / abs(scan.step)), 1, 5))


# Output ----------------------------------------------------------------------------------------
def write_cosines(path, found):
    """HKLF 4 lines with direction cosines, as `scaling.read_cosines` reads them."""
    top = max(found.I.max(), -10 * found.I.min(), found.sigma.max())
    factor = min(1.0, 99999. / top) if top > 0 else 1.0
    while top * factor < 9999 and top > 0:              # small counts keep their digits
        factor *= 10
    I, s = found.I * factor, np.maximum(found.sigma * factor, .01)
    both = np.stack([found.source, found.beam], axis=2).reshape(-1, 6)
    ij = [(m.i, m.j, m.z) for m in found.raw]
    i, j, z = (np.concatenate(v) for v in zip(*ij))
    with open(path, "w", encoding="utf-8") as fh:
        for row in zip(found.H.tolist(), I, s, found.scan, both.tolist(), i, j, z):
            H, a, b, run, c, x, y, w = row
            fh.write("".join(f"{h:4d}" for h in H) + _eight(a) + _eight(b) + f"{run:4d}"
                     + "".join(f"{v:8.5f}" for v in c)
                     + f" 00000 {x:7.2f} {y:7.2f} {w + .5:8.2f}\n")


TWIN = "sigma domain run frame sx sy sz dx dy dz"   # what follows the indices and I


def write_twin(path, found):
    """The spots of a twin, a line for each part that adds to one, as HKLF 5 has them; the
    directions are seen from the first part. Returns the names of the columns."""
    from .data import write_free
    names = " ".join("hklmnp"[:found.H.shape[1]]) + " I " + TWIN
    refl = Reflections(found.H, found.I, found.sigma, found.scan, found.components)
    write_free(path, refl, np.c_[found.scan, found.frame, found.source, found.beam], names)
    return names


def _eight(v):
    """A number in eight characters, with a decimal point and as many digits as fit."""
    for digits in (2, 1, 0):
        text = f"{v:8.{digits}f}"
        if len(text) == 8:
            break
    return text if digits else f"{v:7.0f}."[:8]


def adapted(scan, wavelength=None, distance=None, centre=None, axis=None, polarization=None,
            masks=()):
    """The scan with what the user knows better than its header."""
    if wavelength:
        scan = replace(scan, wavelength=float(wavelength), alpha=None)
    if distance:
        n = scan.normal
        scan = replace(scan, origin=scan.origin + (distance - scan.origin @ n) * n)
    if centre is not None:
        hit = scan.beam * (scan.origin @ scan.normal) / (scan.beam @ scan.normal)
        scan = replace(scan, origin=hit - centre[0] * scan.fast - centre[1] * scan.slow,
                       guesses=[g for g in ({k: v for k, v in g.items() if k != "origin"}
                                            for g in scan.guesses) if g])
    if axis is not None:
        a = np.asarray(axis, float)
        if not np.linalg.norm(a):
            raise ValueError("--axis: a vector of length zero")
        scan = replace(scan, axis=a / np.linalg.norm(a), outer=np.eye(3), guesses=[])
    if polarization is not None:
        normal = scan.polarization[1]
        if normal is None and polarization:
            up = scan.slow / np.linalg.norm(scan.slow)
            normal = up - up @ scan.beam * scan.beam
        scan = replace(scan, polarization=(polarization, normal if polarization else None))
    return without(scan, masks) if masks else scan


def reach(scans, spots, found):
    """The d to integrate to: a little beyond the farthest spots."""
    d = []
    for s, p, g, k in zip(scans, spots, found.good, detectors(scans)):
        d.append(1 / np.linalg.norm(reciprocal(adjusted(s, found.setting, k), p.i[g], p.j[g],
                                               p.z[g]), axis=1))
    return .95 * np.quantile(np.concatenate(d), .01)


def as_twin(found, result):
    """(Orientation, Integrated, shares of the parts, lines) of a crystal of several parts. Which
    of its equivalent directions an axis of a part has, the lattice does not say if it has more
    symmetry than the crystal: the intensities of the spots that belong to one part alone do."""
    from .cell import Cell
    from .solve import diffraction_groups, lattice_rotations
    setting, made = found.setting, result.components
    q, n = setting.q, made.H.shape[1]
    alone = np.bincount(made.spot, minlength=len(result.I))[made.spot] == 1
    rotations = [R[:n, :n] for R in lattice_rotations(Cell(*setting.cell), q if len(q) else None)]
    H, parts, shares, lines = made.H.copy(), setting.parts.copy(), [1.0], []
    first = [h.copy() for h in found.H]

    def measured(k):
        rows = alone & (made.domain == k + 1)
        spot = made.spot[rows]
        return averaged(H[rows], result.I[spot], result.sigma[spot])

    def one_of_each(h, group):
        every = np.stack([h @ R for R in group])
        key = every @ (1000 ** np.arange(n)[::-1])
        return key.max(axis=0)
    h1, I1 = measured(0)
    enough = min(np.bincount(made.domain[alone], minlength=len(parts) + 1)[1:]) >= 20
    group = diffraction_groups(h1, I1, rotations)[0][0] if enough else rotations[:1]
    names, at = np.unique(one_of_each(h1, group), return_inverse=True)
    mean = np.bincount(at.ravel(), I1) / np.bincount(at.ravel())
    for k in range(1, len(parts) if enough else 1):
        h, I = measured(k)
        ways = []                                       # (agreement, share, operation, turn)
        for R in rotations:
            at = np.searchsorted(names, key := one_of_each(h @ R, group)).clip(max=len(names) - 1)
            both = names[at] == key
            a, b = (np.sqrt(np.maximum(v[both], 0)) for v in (I, mean[at]))
            fit = np.corrcoef(a, b)[0, 1] if both.sum() > 20 else 0.0
            sign = round(np.linalg.det(R[:3, :3]))
            u, _, v = np.linalg.svd(setting.UB @ np.linalg.inv(R[:3, :3].T * sign)
                                    @ np.linalg.inv(setting.UB))
            ways.append((fit, I[both].sum() / max(mean[at][both].sum(), 1e-9), R * sign, u @ v))
        top = max(w[0] for w in ways)
        ways = [w for w in ways if w[0] > top - .02]
        S, words = domains.simplest(parts[k], setting.UB, [w[3] for w in ways])
        fit, share, R, _ = min(ways, key=lambda w: domains.angle((parts[k] @ w[3]).T @ S))
        rows = made.domain == k + 1
        H[rows], parts[k] = H[rows] @ R, S
        for a, p in zip(first, found.part):
            a[p == k] = a[p == k] @ R
        shares.append(share if share > 0 else 1.0)
        lines.append(f"part {k + 1}: turned by {words}; as rows of indices "
                     + "  ".join(" ".join(f"{v:.3f}" for v in row) for row in
                                 (np.linalg.inv(setting.UB) @ S @ setting.UB).T))
    last = np.empty_like(result.H)
    last[made.spot] = H
    shares = np.array(shares if enough else np.ones(len(parts))) / (sum(shares) if enough
                                                                    else len(parts))
    kinds = np.bincount(np.bincount(made.spot))
    lines.append("shares of the parts, from the spots of one alone: "
                 + " ".join(f"{v:.3f}" for v in shares) if enough else
                 "the parts have too few spots of their own to tell their shares")
    lines.append(f"{kinds[1]} spots belong to one part and {kinds[2:].sum()} to several, too close "
                 "to be told apart")
    return (replace(found, setting=replace(setting, parts=parts), H=first),
            replace(result, H=last, components=replace(made, H=H)), shares, lines)


def averaged(H, I, sigma):
    """(indices, mean) of what was measured more than once."""
    kinds, group = np.unique(H, axis=0, return_inverse=True)
    w = 1 / np.maximum(sigma, .02 * abs(I).mean())**2
    return kinds, np.bincount(group.ravel(), w * I) / np.bincount(group.ravel(), w)


def symmetry_of(found, result, shares=(1.0,)):
    """The operations for `scale`, rotations of the intensities and the lattice's centring, and
    lines that tell which rotations of the lattice they obey.
    `shares` are those of the parts of a twin, whose spots count if they belong to one alone, and
    to a part with at least half the share of the largest: what a neighbour leaks into a small
    part is large beside its own intensity, and looks like a symmetry that is broken."""
    from .cell import Cell
    from .solve import diffraction_groups, lattice_rotations
    from .symmetry import Operation
    q = found.setting.q
    H, I, sigma, made = result.H, result.I, result.sigma, result.components
    if made is not None:
        size = np.asarray(shares)[made.domain - 1]
        one = (np.bincount(made.spot, minlength=len(I))[made.spot] == 1) & (size >= max(shares) / 2)
        spot, size = made.spot[one], size[one]
        H, I, sigma = made.H[one], I[spot] / size, sigma[spot] / size
    H, I = averaged(H, I, sigma)
    n = H.shape[1]
    rotations = [R[:n, :n] for R in lattice_rotations(Cell(*found.setting.cell),
                                                      q if len(q) else None)]
    groups, R = diffraction_groups(H, I, rotations)
    shifts = [np.zeros(n)] + ([np.asarray(v, float) for v in found.rule.vectors])
    held = {m.tobytes() for m in groups[0]}
    lines = [f"the intensities obey {len(groups[0])} of the {len(rotations)} rotations and "
             "reflections of the lattice, the inversion taken for granted"]
    told = set()
    for m, r in zip(rotations, R):
        if np.array_equal(abs(m), np.eye(n)) and len(set(np.diag(m)[:3])) == 1 \
                or (-m).tobytes() in told or not np.isfinite(r):
            continue
        told.add(m.tobytes())
        proper = m if np.linalg.det(m[:3, :3]) > 0 else -m
        name = str(Operation(proper, np.zeros(n))).removesuffix(",+1")
        for old, new in zip(("x1", "x2", "x3"), "xyz"):
            name = name.replace(old, new)
        lines.append(f"  {name:20s} R {r:.3f}"
                     + ("" if m.tobytes() in held else "   not obeyed"))
    if len(lines) > 13:
        lines = lines[:1] + sorted(lines[1:], key=lambda x: x.endswith("obeyed"))[:12]
    large = [str(k + 1) for k, v in enumerate(shares) if v >= max(shares) / 2]
    if made is not None and len(large) < len(shares):
        lines.append(f"  told by the spots of part{'s' * (len(large) > 1)} {', '.join(large)}: "
                     "the other parts are too small to tell")
    return [str(Operation(m, v % 1)) for v in shifts for m in groups[0]], lines


def summary(result, limits):
    """Lines that tell how much was measured, by satellite order and by resolution."""
    order = abs(result.H[:, 3:]).max(axis=1) if len(limits) else np.zeros(len(result.H), int)
    x = result.I / result.sigma
    lines = ["order   measured   different   I > 3 sigma   mean I / sigma"]
    for m in np.unique(order):
        g = order == m
        lines.append(f"{m:5d} {g.sum():10d} {len(np.unique(result.H[g], axis=0)):11d}"
                     f" {100 * (x[g] > 3).mean():11.1f} % {x[g].mean():14.1f}")
    made = result.components
    if made is not None and made.domain.max() > 1:
        # a twin: the table takes all parts together, and the small ones make it look weak
        alone = np.bincount(made.spot, minlength=len(x))[made.spot] == 1
        lines.append("mean I / sigma of the spots of one part alone, by order")
        for k in np.unique(made.domain):
            g = alone & (made.domain == k)
            own = abs(made.H[g][:, 3:]).max(axis=1) if len(limits) else np.zeros(g.sum(), int)
            lines.append(f"  part {k}:" + "".join(f"   {m}: {x[made.spot[g]][own == m].mean():.1f}"
                                                  for m in np.unique(own)))
    return lines


def weak_main_reflections(result):
    """Nothing if the main reflections are the strong ones, as they are in every modulated
    crystal. A line to say if the satellites are stronger, and an error if the main reflections
    have no intensity at all besides: then the indices are not those of the crystal."""
    if result.H.shape[1] == 3:
        return []
    main = ~result.H[:, 3:].any(axis=1)
    x = result.I / result.sigma
    if main.sum() < 10 or (~main).sum() < 10:
        return []
    a, b = x[main].mean(), x[~main].mean()
    if a < 1 and a < b:
        raise ValueError(
            f"the main reflections have no intensity (mean I / sigma {a:.1f}; the satellites "
            f"{b:.1f}): the cell and the modulation vectors that were found are not those of the "
            "crystal, and the intensities are of no use. Give the cell with --cell, and the "
            "vector with --q or the number of vectors with --vectors")
    if a < b:
        return [f"the main reflections are weaker than the satellites (mean I / sigma {a:.1f} "
                f"against {b:.1f}): the cell or the vectors may not be those of the crystal. Give "
                "--cell, --q or --vectors where they are known"]
    return []


def process(scans, cell=None, q=None, vectors=3, order=None, dmin=None, pool=None, tell=print,
            parts=4):
    """(scans, spots, Orientation, Integrated, d, shares of up to `parts` parts of a twin):
    everything from images to intensities."""
    from .project import number
    bad = {}
    for k, d in enumerate(detectors(scans)):
        if d not in bad:
            most = max((s for s, e in zip(scans, detectors(scans)) if e == d), key=len)
            bad[d] = hot_pixels(most)
            dark = shaded(replace(most, bad=bad[d])) & ~bad[d]
            if dark.any():
                tell(f"{100 * dark.mean():.1f} % of the detector is left out: the beam stop, or "
                     "gaps between its parts")
            bad[d] |= dark
        scans[k] = replace(scans[k], bad=bad[d] | dead(scans[k]))
    noise, spots = list((pool.map if pool else map)(noise_of, scans)), []
    for s, n in zip(scans, noise):
        spots.append(find_spots(s, pool, noise=n))
        tell(f"{s.name}: {len(s)} images of {abs(s.step):g} degrees, {len(spots[-1])} spots")
    scans, found = orient(scans, spots, cell, q, vectors, 4 if order is None else max(order, 1),
                          parts=parts)
    doubts = list(found.lines)
    for line in doubts:
        tell(line)
    tell("cell " + " ".join(number(v, e) if e else f"{v:.4g}" for v, e in
                            zip(found.setting.cell, found.cell_esd)) + ", centring "
         f"{found.rule.letter}")
    for k, (v, fixed, m) in enumerate(zip(found.setting.q, found.fixed, found.limits), 1):
        tell(f"q{k} = " + " ".join(number(c, e) if e and n not in fixed else f"{c:.5g}"
                                   for n, (c, e) in enumerate(zip(v, found.q_esd[k - 1])))
             + f"   (satellites to order {m})")
    if len(found.setting.parts) > 1:
        tell(f"the crystal has {len(found.setting.parts)} parts, a twin or crystals grown together")
    tell(f"{100 * found.share:.1f} % of the spots are indexed; the strong ones are predicted to "
         f"{found.misfit[0]:.2f} and {found.misfit[1]:.2f} pixels and {found.misfit[2]:.2f} images")
    if dmin is None:
        dmin = reach(scans, spots, found)
    result = integrate(scans, spots, found, dmin, order, pool, noise)
    if not len(result.H):
        raise ValueError("no reflection could be integrated")
    shares = np.ones(1)
    if result.components is not None:
        found, result, shares, lines = as_twin(found, result)
        for line in lines:
            tell(line)
    tell(f"{len(result.H)} reflections to d = {dmin:.3f} A; {result.lost['half seen']} left out, "
         "overloaded or not wholly on usable pixels")
    for line in summary(result, found.limits):
        tell(line)
    doubts += weak_main_reflections(result)
    for line in doubts[len(found.lines):]:
        tell(line)
    answers.warn(*doubts)
    return scans, spots, found, result, dmin, shares
