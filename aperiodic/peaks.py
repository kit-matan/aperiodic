"""Peak lists: the cell of a crystal, and modulation vectors nobody knows yet.

A peak search on a diffractometer gives positions in reciprocal space. Three questions are
answered from them, each on its own if the answers before it are known:

* the cell: directions in which the peaks repeat, found as the strongest frequencies of the
  peaks projected on every direction (Steller, Bolotovsky and Rossmann, J. Appl. Cryst. 30,
  1036 (1997)), made into a reduced cell and then into the conventional one;
* the modulation vectors: the peaks the cell leaves out are folded into one reciprocal cell,
  where the satellites of all main reflections fall on top of each other, and the vectors
  are taken that put more peaks on satellites than chance would;
* for a powder, where only the lengths are known, the vectors k for which every extra line
  has a satellite, on a mesh through the reciprocal cell.
"""

import itertools
from dataclasses import dataclass

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from . import kernels

WAVELENGTHS = {"Cu": 1.54184, "Mo": 0.71073, "Ag": 0.56087, "Ga": 1.34139, "Co": 1.79026,
               "Cr": 2.29100, "Fe": 1.93736, "In": 0.51359}
WITHIN = 0.05                   # a peak is indexed when each index is this close to a whole one


@dataclass
class Peaks:
    x: np.ndarray                       # positions in reciprocal space, 1/A, n x 3
    I: np.ndarray
    UB: np.ndarray | None = None        # x = UB h, as the file had it
    notes: tuple = ()                   # what else the file says, line by line

    def __len__(self):
        return len(self.x)


def wavelength(value):
    """A wavelength in A, from a number or the anode's name."""
    if value is None:
        return None
    name = str(value).strip().capitalize()
    for anode in WAVELENGTHS:
        if name in (anode, anode + "ka", anode + "kalpha", anode + "-ka"):
            return WAVELENGTHS[anode]
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"wavelength {value}: a number in A or one of "
                         f"{', '.join(WAVELENGTHS)}") from None
    if not number > 0:
        raise ValueError("the wavelength must be above zero")
    return number


def read(path, lam=None):
    """The peaks of a CrysAlis .tabbin table, a Bruker .p4p, or of a text file with x y z (1/A)
    and perhaps an intensity on each line. With `lam`, a text file holds positions times the
    wavelength, as diffractometers write them."""
    data = open(path, "rb").read()
    if data[:3] == b"*?\x02" or str(path).lower().endswith(".tabbin"):
        if lam is None:
            raise ValueError("a .tabbin table holds positions times the wavelength: give the "
                             "wavelength")
        return _tabbin(data, lam)
    if str(path).lower().endswith((".p4p", ".spin")) or data[:6] == b"FILEID":
        return _p4p(data.decode("latin-1"), path)
    rows = []
    for line in data.decode("utf-8", "replace").splitlines():
        words = line.split("#")[0].replace(",", " ").split()
        try:
            numbers = [float(w) for w in words]
        except ValueError:
            continue                    # a heading
        if len(numbers) >= 3:
            rows.append(numbers[:4] if len(numbers) > 3 else [*numbers, 1.0])
    if not rows:
        raise ValueError(f"{path}: no line with x y z")
    rows = np.array(rows)
    return Peaks(rows[:, :3] / (lam or 1.0), rows[:, 3])


def _p4p(text, path):
    """Bruker's list: named lines, the orientation matrix in ORT1 to ORT3 (1/A), and a REF line for
    each peak with h k l, four angles, x and y on the detector, the intensity and its
    signal-to-noise ratio, and the position in reciprocal space (1/A)."""
    named, rows = {}, []
    for line in text.splitlines():
        if not line.startswith("REF"):
            words = line.split()
            named.setdefault("".join(words[:1]), words[1:])
            continue
        numbers = []
        for word in line[5:].split():    # after the flags, which are letters
            try:
                numbers.append(float(word))
            except ValueError:
                numbers = []
        if len(numbers) >= 14 and np.any(numbers[11:14]):
            rows.append([*numbers[11:14], numbers[9]])
    if not rows:
        raise ValueError(f"{path}: no REF line holds a position in reciprocal space")

    def numbers(name, n):
        try:
            return [float(w) for w in named[name][:n]]
        except (KeyError, ValueError):
            return []
    UB = [numbers(f"ORT{k}", 3) for k in (1, 2, 3)]
    UB = np.array(UB) if all(len(r) == 3 for r in UB) else None
    notes = []
    cell, esd = numbers("CELL", 6), numbers("CELLSD", 6)
    if len(cell) == 6:
        notes.append("cell " + " ".join(f"{v:.4f}" for v in cell) + (
            " +- " + " ".join(f"{v:.4f}" for v in esd) if len(esd) == 6 else ""))
    if "BRAVAIS" in named:
        notes.append("lattice " + " ".join(named["BRAVAIS"]))
    if len(q := numbers("QVEC", 3)) == 3:
        notes.append("q " + " ".join(f"{v:.5f}" for v in q))
    source = named.get("SOURCE", [])
    if len(source) > 1:
        notes.append(f"source {source[0].capitalize()}, wavelength {source[1]}")
    rows = np.array(rows)
    good = UB is not None and abs(np.linalg.det(UB)) > 1e-9
    return Peaks(rows[:, :3], rows[:, 3], UB if good else None, tuple(notes))


HEAD, RECORD = 312, 168                 # bytes of a .tabbin before its first peak, and of a peak


def _tabbin(data, lam):
    """CrysAlis' table, as far as one file shows its layout: after the heading a record for
    each peak begins with x, y, z and the length of that vector, all times the wavelength,
    and its first whole number is the intensity. The length tells where the peaks end; the
    orientation matrix follows them."""
    n = max(len(data) - HEAD, 0) // RECORD
    records = np.frombuffer(data, np.dtype(("V", RECORD)), n, HEAD)
    v = np.ndarray((n, 4), "<f8", records.tobytes(), strides=(RECORD, 8))
    with np.errstate(all="ignore"):
        length = np.sqrt((v[:, :3] ** 2).sum(axis=1))
        good = (abs(length - v[:, 3]) < 1e-6) & (length > 0)
    n = n if good.all() else int(np.argmin(good))
    if not n:
        raise ValueError("this .tabbin has another layout than the one known here")
    I = np.ndarray((n,), "<i4", records.tobytes(), offset=32, strides=(RECORD,)).astype(float)
    tail, UB = data[HEAD + n * RECORD:][:72], None
    if len(tail) == 72:
        m = np.frombuffer(tail, "<f8").reshape(3, 3)
        if np.isfinite(m).all() and abs(m).max() < 5 and abs(np.linalg.det(m)) > 1e-9:
            UB = m / lam
    return Peaks(v[:n, :3] / lam, I, UB)


# -- the cell ---------------------------------------------------------------------------------

def cell_of(UB):
    """a, b, c, alpha, beta, gamma of an orientation matrix."""
    A = np.linalg.inv(UB)               # rows: the axes of the crystal
    a = np.linalg.norm(A, axis=1)
    cos = [A[i] @ A[j] / a[i] / a[j] for i, j in ((1, 2), (0, 2), (0, 1))]
    return np.r_[a, np.degrees(np.arccos(np.clip(cos, -1, 1)))]


def _directions(step):
    """Directions over half a sphere, about `step` radians apart."""
    out = []
    for theta in np.arange(0, np.pi / 2 + step / 2, step):
        n = max(int(round(2 * np.pi * np.sin(theta) / step)), 1)
        phi = 2 * np.pi * np.arange(n) / n
        out.append(np.c_[np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                         np.full(n, np.cos(theta))])
    return np.concatenate(out)


def _climbed(t, x, w):
    """`_climb` for many vectors: (vectors, shares)."""
    share = np.full(len(t), np.nan)
    if kernels.loops is not None:
        t, share = kernels.loops.climb(np.ascontiguousarray(t), np.ascontiguousarray(x),
                                       np.ascontiguousarray(w), WITHIN)
    t = np.array(t, float)
    for k in np.flatnonzero(np.isnan(share)):
        t[k], share[k] = _climb(t[k], x, w)
    return t, share


def _climb(t, x, w):
    """The nearest vector t (A) with the most peaks on whole x.t, by Newton's method with the
    misfit capped, and the share of the weight that then lies there."""
    for width in (.2, .12, .06, .04, .04):
        p = x @ t
        d = p - np.rint(p)
        use = (abs(d) < width)
        if use.sum() < 6:
            return t, 0.0
        X, W = x[use], w[use]
        step = np.linalg.lstsq(X * W[:, None], -(d[use]) * W, rcond=None)[0]
        t = t + step
    p = x @ t
    return t, float(w[abs(p - np.rint(p)) < WITHIN].sum() / w.sum())


def find_cell(x, I=None, longest=60.0, shortest=2.0, peaks=3000):
    """The orientation matrix of a reduced primitive cell from peak positions `x` (1/A).

    The strongest peaks are used, which in a modulated crystal are mostly main reflections.
    `longest` and `shortest` bound the axes, in A."""
    x = np.asarray(x, float)
    if len(x) < 10:
        raise ValueError("ten peaks at least are needed to find a cell")
    I = np.ones(len(x)) if I is None else np.asarray(I, float)
    order = np.argsort(-I, kind="stable")[:max(peaks, 10)]
    x, w = x[order], np.sqrt(np.clip(I[order], 1e-9, None))
    w = np.minimum(w, 4 * np.median(w))
    # a long axis is only sharp within a narrow range of directions; short vectors suffice
    near = np.linalg.norm(x, axis=1)
    reach = min(near.max(), max(np.quantile(near, .3), 0.35))
    small = near <= reach
    if small.sum() < 200:
        small = np.argsort(near, kind="stable")[:200]
    X, W = x[small], w[small]
    reach = np.linalg.norm(X, axis=1).max()
    step = min(.5 / (longest * reach), .05)
    step = max(step, .012)
    grid = 4 * reach                                        # 1/A covered by the projections
    size = int(2 ** np.ceil(np.log2(max(2 * grid * longest, 256))))
    first, last = int(shortest * grid), int(longest * grid) + 1
    height, found = [], []
    directions = _directions(step)
    for part in np.array_split(directions, max(len(directions) // 500, 1)):
        bins = np.floor((part @ X.T + reach) / grid * size).astype(int)
        rows = np.arange(len(part))
        hist = np.bincount((bins + size * rows[:, None]).ravel(), np.tile(W, len(part)),
                           size * len(part)).reshape(-1, size)
        power = np.fft.rfft(hist, axis=1)[:, max(first - 1, 0):last + 1]
        power = np.sqrt(power.real**2 + power.imag**2)
        inner = power[:, 1:-1]
        top = (inner >= power[:, :-2]) & (inner > power[:, 2:])
        value = np.where(top, inner, 0)
        for k in range(4):
            best = value.argmax(axis=1)
            height.append(value[rows, best])
            found.append(part * ((best + max(first, 1)) / grid)[:, None])
            value[rows, best] = 0
    height, found = np.concatenate(height), np.concatenate(found)
    order = np.argsort(-height, kind="stable")[:600]
    found, share = _climbed(found[order[height[order] > 0]], x, w)
    length = np.linalg.norm(found, axis=1)
    vectors = np.zeros((0, 3))
    for k in np.flatnonzero((length >= shortest) & (length <= longest * 1.05) & (share >= .25)):
        t = found[k]
        if (np.minimum(np.linalg.norm(vectors - t, axis=1),
                       np.linalg.norm(vectors + t, axis=1)) > .05).all():
            vectors = np.r_[vectors, [t]]
    if len(vectors) < 3:
        raise ValueError("no cell found: the peaks repeat in fewer than three directions")
    order = np.argsort(np.linalg.norm(vectors, axis=1), kind="stable")[:40]
    vectors = vectors[order]
    h = x @ vectors.T
    on = abs(h - np.rint(h)) < WITHIN                       # which peaks each vector fits
    trios = np.array(list(itertools.combinations(range(len(vectors)), 3)))
    A = vectors[trios]
    volume = abs(np.linalg.det(A))
    trios = trios[volume >= .15 * np.prod(np.linalg.norm(A, axis=2), axis=1)]
    choice = None
    for (i, j), some in itertools.groupby(trios, key=lambda t: (t[0], t[1])):
        k = [t[2] for t in some]
        both = on[:, i] & on[:, j]
        share = w[both] @ on[both][:, k] / w.sum()
        # a multiple cell never loses peaks, and one large enough takes in satellites as well:
        # n times the volume has to bring n^1/4 times the peaks
        A = [np.array([vectors[i], vectors[j], vectors[n]]) for n in k]
        rank = share / abs(np.linalg.det(A))**.25
        best = int(np.argmax(rank))
        if choice is None or rank[best] > choice[0]:
            choice = rank[best], A[best], share[best]
    if choice is None:
        raise ValueError("no cell found: the repeats lie in one plane")
    A = _undivided(choice[1], x, w, shortest)
    UB = np.linalg.inv(_reduced(A))
    return refine(x, UB, [], [], w)[0]


def _undivided(A, x, w, shortest):
    """The axes `A` or, if hardly fewer peaks lie on it, a cell with a part of their volume:
    satellites can weaken the repeat along an axis so much that only a multiple is found. No axis
    gets shorter than `shortest`: all peaks lie on a cell that is small enough."""
    def share(A):
        h = x @ A.T
        return w[(abs(h - np.rint(h)) < WITHIN).all(axis=1)].sum() / w.sum()
    now, found = share(A), True
    while found:
        found = False
        for p in (2, 3, 5):
            for n in itertools.product(range(p), repeat=3):
                if not any(n):
                    continue
                i = next(i for i in range(3) if n[i])
                B = A.copy()
                B[i] = np.array(n) @ A / p              # a new axis in place of one it holds
                other = share(B)
                if (n[i] == 1 and other * p**.25 > now
                        and np.linalg.norm(_reduced(B), axis=1).min() >= shortest):
                    A, now, found = B, other, True
                    break
            if found:
                break
    return A


def _reduced(A):
    """Axes (rows) of the Niggli cell of the same lattice, right-handed."""
    cell = gemmi.UnitCell(*cell_of(np.linalg.inv(A)))
    v = gemmi.GruberVector(cell, "P", True)
    v.niggli_reduce()
    change = np.array(v.change_of_basis.rot) / gemmi.Op.DEN if v.change_of_basis else np.eye(3)
    for M in (change.T, change, np.linalg.inv(change).T, np.linalg.inv(change)):
        B = M @ A
        if np.allclose(cell_of(np.linalg.inv(B)), v.cell_parameters(), atol=1e-3):
            break
    else:
        B = A
    return B if np.linalg.det(B) > 0 else -B


def conventional(UB, within=0.01):
    """(orientation matrix of the conventional cell, its Bravais lattice as in 'mC', number of
    lattice points), the axes agreeing within `within` of their length."""
    import spglib
    A = np.linalg.inv(UB)
    symprec = within * np.linalg.norm(A, axis=1).min()
    data = spglib.get_symmetry_dataset((A, [[0, 0, 0]], [1]), symprec=symprec,
                                       angle_tolerance=np.degrees(within))
    if data is None:
        return UB, "aP", 1
    # columns: the axes of the input cell in the conventional one, (a b c) = (as bs cs) P
    P = np.array(data.transformation_matrix)
    B = np.linalg.inv(P).T @ A
    number, letter = data.number, data.international[0]
    system = ("a" if number < 3 else "m" if number < 16 else "o" if number < 75 else
              "t" if number < 143 else "h" if number < 195 else "c")
    points = int(round(abs(np.linalg.det(B) / np.linalg.det(A))))
    return np.linalg.inv(B), system + letter, points


# -- modulation vectors -----------------------------------------------------------------------

def orders(limits, mixed=None):
    """Satellite orders m of several vectors, one of each pair +-m, the main reflections
    first: every m with |m_i| <= limits_i, but where two vectors meet only up to `mixed` in
    all (None: no such bound)."""
    out = []
    for m in itertools.product(*[range(-k, k + 1) for k in limits]):
        lead = next((k for k in m if k), 0)
        if lead >= 0 and (mixed is None or sum(map(bool, m)) < 2 or sum(map(abs, m)) <= mixed):
            out.append(m)
    return sorted(out, key=lambda m: (sum(map(abs, m)), sum(map(bool, m)), [-k for k in m]))


def distinct(q, limits, allowed=None, within=.02):
    """The satellite orders of both signs that have places of their own, the main reflections
    first. With a vector that is a fraction of a lattice vector some orders lie where others do
    (m = -1 on m = 1 for a half, m = 2 on a main reflection): of those the lowest stays. Places
    closer than `within` of the lattice's steps count as one, since no detector tells them apart,
    and a vector that was found is a half only within its error.
    `allowed` says which indices (3 + d of them) the centring leaves."""
    q = np.reshape(q, (-1, 3))
    out = []
    for m in orders(limits):
        for sign in (1, -1) if any(m) else (1,):
            now = sign * np.array(m, int)
            d = (now - np.array(out, int).reshape(len(out), len(q))) @ q
            same = (abs(d - np.rint(d)) < within).all(axis=1)
            if allowed is not None and same.any():
                step = np.c_[np.rint(d), np.array(out, int).reshape(len(out), len(q)) - now]
                same[same] = allowed(step[same].astype(int))
            if not same.any():
                out.append(tuple(int(k) for k in now))
    return out


def index(h, q, limits, within=WITHIN):
    """Which satellite each peak is: (whole indices n x (3+d), indexed or not). `h` are the
    indices on the cell; the satellite nearest to a peak wins, a lower order before a higher
    one at (nearly) the same distance."""
    q = np.reshape(q, (-1, 3))
    seen = [[sign * k for k in m] for m in orders(limits) for sign in ((1, -1) if any(m) else (1,))]
    seen = np.array(seen, int).reshape(len(seen), len(q))
    margin = np.where(seen.any(axis=1), within / 5, 0)
    if kernels.loops is not None:
        whole, which, close = kernels.loops.index(np.ascontiguousarray(h, float), seen @ q,
                                                  margin, within)
        return np.concatenate([whole, np.where(which[:, None] < 0, 0, seen[which])], axis=1), close
    best = np.full(len(h), np.inf)
    out = np.zeros((len(h), 3 + len(q)), int)
    for s, least in zip(seen, margin):
        d = h - s @ q
        n = np.rint(d)
        miss = abs(d - n).max(axis=1)
        better = miss < best - least
        best[better] = miss[better]
        out[better] = np.c_[n[better], np.tile(s, (better.sum(), 1))]
    return out, best < within


def refine(x, UB, q, limits, w=None, within=WITHIN, cycles=6):
    """Least squares for the orientation matrix and the vectors together, on the peaks they
    index: (UB, q, standard deviations of q, indices, indexed or not). The model is linear:
    x = UB h + sum m_i Q_i, with Q_i = UB q_i."""
    q = np.reshape(np.array(q, float), (-1, 3))
    for cycle in range(cycles):
        n, ok = index(x @ np.linalg.inv(UB).T, q, limits, within * (1.5 if cycle < 2 else 1))
        used = [i for i in range(len(q)) if n[ok, 3 + i].any()]
        columns = [0, 1, 2] + [3 + i for i in used]
        N = n[ok][:, columns].astype(float)
        if np.linalg.matrix_rank(N) < len(columns):
            break
        B, *_ = np.linalg.lstsq(N, x[ok], rcond=None)
        new = B[:3].T
        qs = q.copy()
        qs[used] = np.linalg.solve(new, B[3:].T).T
        done = abs(new - UB).max() < 1e-9 and (not len(q) or abs(qs - q).max() < 1e-7)
        UB, q = new, qs
        if done:
            break
    n, ok = index(x @ np.linalg.inv(UB).T, q, limits, within)
    s = np.zeros_like(q)
    used = [i for i in range(len(q)) if n[ok, 3 + i].any()]
    N = n[ok][:, [0, 1, 2] + [3 + i for i in used]].astype(float)
    if used and np.linalg.matrix_rank(N) == N.shape[1] and len(N) > N.shape[1]:
        E = np.linalg.inv(UB)
        # misfit in the crystal's own indices; the vectors are at the small end of h, where
        # the error of UB hardly matters
        d = (x[ok] @ E.T) - n[ok][:, :3] - n[ok][:, 3:] @ q
        C = np.linalg.inv(N.T @ N)
        for k, i in enumerate(used):
            s[i] = np.sqrt((d**2).sum(axis=0) / (len(N) - N.shape[1]) * C[3 + k, 3 + k])
    return UB, q, s, n, ok


def _short(q, ops=()):
    """The vector -q, q or q less a whole one that lies nearest the origin, turned by the
    lattice's symmetry `ops` to where most components are positive."""
    forms = [np.array(q)] + [R @ q for R in ops]
    forms = [s * f for f in forms for s in (1, -1)]
    forms = [np.round(f - np.rint(f), 12) for f in forms]
    return max(forms, key=lambda f: (np.sum(f > -1e-6), *np.round(f, 4)))


def lattice_rotations(UB, within=0.01):
    """The rotations (acting on indices) under which the cell's lattice is its own image."""
    G = np.linalg.inv(np.linalg.inv(UB) @ np.linalg.inv(UB).T)      # reciprocal metric
    size = np.sqrt(np.diag(G))
    R = np.array(list(itertools.product((-1, 0, 1), repeat=9))).reshape(-1, 3, 3)
    R = R[np.rint(np.linalg.det(R)) == 1]
    same = abs(R.transpose(0, 2, 1) @ G @ R - G) < 2 * within * np.outer(size, size)
    return list(R[same.all(axis=(1, 2))])


def _clumps(f, radius, most=40):
    """Centres of the places where folded positions crowd, strongest first: (centre, number
    of points within `radius` of it). The cell wraps round."""
    f = f - np.floor(f)
    f[f >= 1] = 0.0
    tree = cKDTree(f, boxsize=1.0)
    take = f if len(f) <= 6000 else f[np.random.default_rng(0).choice(len(f), 6000, False)]
    count = np.array(tree.query_ball_point(take, radius, return_length=True))
    out = []
    left = np.ones(len(take), bool)
    while left.any() and len(out) < most:
        k = int(np.argmax(np.where(left, count, -1)))
        centre = take[k]
        for _ in range(5):
            inside = f[tree.query_ball_point(centre, radius)]
            d = inside - centre
            centre = (centre + (d - np.rint(d)).mean(axis=0)) % 1.0 % 1.0
        d = take - centre
        d -= np.rint(d)
        near = np.linalg.norm(d, axis=1) < 2.5 * radius
        near[k] = True
        left &= ~near
        n = tree.query_ball_point(centre, radius, return_length=True)
        if all(np.linalg.norm((centre - c + .5) % 1 - .5) > radius for c, _ in out):
            out.append((centre, int(n)))
    return out


@dataclass
class Vector:
    q: np.ndarray
    s: np.ndarray
    order: int                          # highest order that is seen
    found: list                         # (order, share of all peaks)


def _touched(f, shifts, within):
    """Which of the points f lie on whole ones after one of the shifts or its opposite."""
    if kernels.loops is not None:
        return kernels.loops.touched(np.ascontiguousarray(f), shifts, within)
    hit = np.zeros(len(f), bool)
    for v in np.r_[shifts, -shifts]:
        d = f - v
        hit |= (abs(d - np.rint(d)) < within).all(axis=1)
    return hit


def _gain(h, rest, q, limits, trial, order, within):
    """How many of the peaks `rest` the satellites of a further vector `trial` take up beyond
    chance, up to `order` alone or first order with the vectors known."""
    f = h[rest]
    shifts = []
    known = [m for m in orders(limits)] if len(q) else [()]
    for k in range(1, order + 1):
        for m in known if k == 1 else known[:1]:
            for sign in (1, -1) if any(m) else (1,):
                shifts.append(k * trial + (sign * np.array(m) @ q if len(m) else 0))
    hit = _touched(f, np.array(shifts), within)
    chance = min(2 * len(shifts) * (2 * within) ** 3, 1.0)
    return hit.sum() - chance * len(f), hit


def find_q(x, UB, I=None, most=3, highest=4, within=WITHIN, least=0.02, peaks=30000):
    """Modulation vectors for the peaks a cell leaves out: (UB refined, [Vector], indices of
    all peaks, indexed or not).

    Each vector is the one that explains most of what is left, a lower order before a higher
    one; further ones are looked for while they take up `least` of all peaks. `highest` is
    the highest order tried."""
    x = np.asarray(x, float)
    pick = np.arange(len(x))
    if len(x) > peaks:
        pick = np.sort(np.random.default_rng(1).choice(len(x), peaks, False))
    X = x[pick]
    UB = refine(X, UB, [], [], within=within)[0]
    rotations = lattice_rotations(UB)
    q, limits = np.zeros((0, 3)), []
    while len(q) < most:
        h = X @ np.linalg.inv(UB).T
        n, ok = index(h, q, limits, within)
        rest = ~ok
        if rest.sum() < max(10, least * len(X)):
            break
        f = h[rest]
        ranked = []
        for centre, count in _clumps(np.r_[f, -f], within / 2):
            for part in (1, 2, 3):              # the clump may be a satellite of higher order
                for shift in itertools.product(range(part), repeat=3):
                    v = (centre + np.array(shift)) / part
                    v -= np.rint(v)
                    if abs(v).max() < within / part:
                        continue
                    if part > 1:
                        d = np.r_[f, -f] - v    # its own first order has to be there
                        d -= np.rint(d)
                        if (abs(d) < within / 2).all(axis=1).sum() < .1 * count:
                            continue
                    gain, _ = _gain(h, rest, q, limits, v, highest, within / 2)
                    ranked.append((gain, v, part))
        if not ranked:
            break
        top = max(g for g, *_ in ranked)
        if top < max(6, least * len(X)):
            break
        # many vectors explain the same peaks (3q for q when q is near 1/3...): of those
        # within a few per cent the one whose lowest orders hold most
        close = [r for r in ranked if r[0] > .93 * top]
        first = [_gain(h, rest, q[:0], [], v, 1, within / 2)[0] for _, v, _ in close]
        v = close[int(np.argmax(first))][1]
        trial = np.r_[q, [_short(v, rotations)]]
        UB_, q_, *_ = refine(X, UB, trial, [*limits, 1], within=within)
        limit = 1
        for k in range(2, highest + 1):
            now = refine(X, UB_, q_, [*limits, k], within=within)
            m = abs(now[3][now[4]][:, 3 + len(q)])
            extra = (m == k).sum()
            boxes = 2 * np.prod([2 * i + 1 for i in limits], dtype=float)
            if extra < max(5, .005 * len(X)) or \
                    extra < 2 * boxes * (2 * within) ** 3 * (~now[4]).sum():
                break
            UB_, q_, limit = now[0], now[1], k
        UB, q, limits = UB_, q_, [*limits, limit]
    if not len(q):
        n, ok = index(x @ np.linalg.inv(UB).T, q, limits, within)
        return UB, [], n, ok
    q = _simplest(X, UB, q, limits, rotations, within)
    for i in range(len(q)):                     # orders hidden until all vectors were known
        while limits[i] < highest:
            more = [*limits[:i], limits[i] + 1, *limits[i + 1:]]
            now = refine(X, UB, q, more, within=within)
            plain = (now[3][:, 3:] != 0).sum(axis=1) == 1
            extra = (now[4] & plain & (abs(now[3][:, 3 + i]) == more[i])).sum()
            if extra < max(5, .005 * len(X), 4 * (2 * within) ** 3 * (~now[4]).sum()):
                break
            UB, q, limits = now[0], now[1], more
    q = _on_lattice(X, UB, q, limits, within)
    UB, q, s, n, ok = refine(x, UB, q, limits, within=within)
    vectors = []
    for i, limit in enumerate(limits):
        m = abs(n[ok][:, 3 + i])
        vectors.append(Vector(q[i], s[i], limit,
                              [(k, float((m == k).sum() / len(x))) for k in range(limit + 1)]))
    return UB, vectors, n, ok


def _kept(q, rotations, within=.004):
    """How many of the lattice's rotations turn q into itself or its opposite."""
    out = 0
    for R in rotations:
        d = np.array([R @ q - q, R @ q + q])
        out += bool((abs(d - np.rint(d)) < within).all(axis=1).any())
    return out


def _simplest(x, UB, q, limits, rotations, within):
    """The later vectors with multiples of the earlier ones taken off, where that puts them on
    a symmetry element: satellites at q2 + q1 are as good a start as q2 but a worse choice."""
    h = x @ np.linalg.inv(UB).T
    for i in range(1, len(q)):
        best = (_kept(q[i], rotations), index(h, q, limits, within)[1].mean())
        for m in itertools.product(range(-2, 3), repeat=i):
            v = q[i] + np.array(m) @ q[:i]
            v = v - np.rint(v)
            trial = np.r_[q[:i], [v], q[i + 1:]]
            kept = _kept(v, rotations)
            if kept > best[0] and abs(v).max() > within:
                share = index(h, trial, limits, within)[1].mean()
                if share > best[1] - .1:
                    best, q = (kept, share), trial
    return q


CENTRINGS = "FIABCR"


def centring(n):
    """The lattice letter the whole indices n (main reflections) obey."""
    for letter in CENTRINGS:
        if len(n) and _allowed(n, letter).mean() > .97:
            return letter
    return "P"


def _on_lattice(x, UB, q, limits, within):
    """On a centred cell q and q + (1,0,0) are different vectors: the one is taken whose
    satellites belong to reflections the centring allows, the shortest if several do."""
    n, ok = index(x @ np.linalg.inv(UB).T, q, limits, within)
    n = n[ok]
    letter = centring(n[(n[:, 3:] == 0).all(axis=1), :3])
    if letter == "P":
        return q
    G = UB.T @ UB
    q = q.copy()
    for i in range(len(q)):
        others = np.delete(n[:, 3:], i, axis=1)
        mine = n[(abs(n[:, 3 + i]) == 1) & (others == 0).all(axis=1)]
        if not len(mine):
            continue
        choices = []
        for shift in itertools.product((0, 1, -1), repeat=3):
            hkl = mine[:, :3] - mine[:, 3:4 + i][:, -1:] * np.array(shift)
            if _allowed(hkl, letter).mean() > .9:
                v = q[i] + shift
                choices.append((round(float(v @ G @ v), 8), tuple(v)))
        if choices:
            q[i] = min(choices)[1]
    return q


def settle(q, s, rotations, sigmas=4.0, within=0.002):
    """The vector with the components a lattice symmetry fixes put on their exact values:
    0 or 1/2 where a turn or its mirror maps q onto itself or its opposite, equal ones made
    equal. Returns (q, [what was fixed])."""
    q = np.array(q, float)
    limit = np.maximum(sigmas * np.asarray(s), within)
    keep = []
    for R in rotations:
        for sign in (1, -1):
            M = sign * R
            d = M @ q - q
            if (abs(d - np.rint(d)) < 2 * limit.max()).all():
                keep.append((M, np.rint(d)))
    # the mean over the group that leaves q alone (mod whole vectors)
    exact = np.mean([M @ q - n for M, n in keep], axis=0) if keep else q
    if sum(1 for M, _ in keep if np.array_equal(M, np.eye(3))) and \
            (abs(exact - q) <= limit).all():
        # -1 maps q onto itself only at half-whole vectors
        fixed = [i for i in range(3) if abs(exact[i] * 2 - round(exact[i] * 2)) < 1e-6]
        for i in fixed:
            exact[i] = round(exact[i] * 2) / 2
        return exact, fixed
    return q, []


# -- powders ----------------------------------------------------------------------------------

def on_cell(d, cell, centring="P", within=1.5e-3):
    """Which lines (A) lie on a reflection of the cell, within `within` 1/A."""
    lines = 1 / np.asarray(d, float)
    if not len(lines):
        return np.zeros(0, bool)
    unit = gemmi.UnitCell(*np.asarray(cell, float))
    F = np.array(unit.frac.mat)
    top = [int(np.ceil(lines.max() * a)) + 1 for a in (unit.a, unit.b, unit.c)]
    hkl = np.array(list(itertools.product(*[range(-n, n + 1) for n in top])))
    hkl = hkl[_allowed(hkl, centring) & hkl.any(axis=1)]
    Q = np.linalg.norm(hkl @ F, axis=1)
    return np.array([abs(Q - q).min() < within for q in lines])


def find_k(d, cell, sigma=None, centring="P", step=0.02, best=10, special=True):
    """The vectors k of the lattice `cell` whose satellites +-k fall on every extra powder
    line. `d` are the lines' spacings (A). Returns [(merit, k, mean misfit in 1/A)], best
    first: the merit is the misfit chance would give over the misfit found (as de Wolff's
    figure for indexed powders), so 1 means nothing."""
    lines = np.sort(1 / np.asarray(d, float))
    if len(lines) < 2:
        raise ValueError("two extra lines at least are needed to look for k")
    unit = gemmi.UnitCell(*np.asarray(cell, float))
    F = np.array(unit.frac.mat)
    G = F @ F.T                                             # reciprocal metric
    reach = lines[-1] * 1.02
    top = [int(np.ceil(reach * a)) + 1 for a in (unit.a, unit.b, unit.c)]
    hkl = np.array(list(itertools.product(*[range(-n, n + 1) for n in top])))
    hkl = hkl[_allowed(hkl, centring)]
    short = np.sqrt(np.einsum("ni,ij,nj->n", hkl, G, hkl))
    hkl = hkl[short < reach + np.sqrt(np.trace(G))]
    axis = np.arange(0, .5 + step / 2, step)
    full = np.r_[-axis[1:][::-1], axis]
    if centring != "P":
        axis, full = np.arange(0, 1 + step / 2, step), np.arange(-1, 1 + step / 2, step)
    mesh = np.array(list(itertools.product(full, full, axis)))
    if special:
        thirds = [0, .5, 1 / 3, -1 / 3, .25, -.25, 2 / 3, 1, .75]
        mesh = np.r_[mesh, list(itertools.product(thirds, repeat=3))]
    rotations = lattice_rotations(np.linalg.inv(np.array(unit.orth.mat)).T)
    mesh = _asymmetric(mesh, rotations, centring == "P")
    # how far the nearest satellite may lie: no closer than the lines are measured
    floor = 2e-4 if sigma is None else float(np.mean(sigma))

    def merit(ks):
        out = []
        for part in np.array_split(ks, max(len(ks) * len(hkl) // 400_000, 1)):
            v = (hkl[None] + part[:, None])
            Q = np.sort(np.sqrt(np.einsum("kni,ij,knj->kn", v, G, v)), axis=1)
            for k, row in zip(part, Q):
                i = np.searchsorted(row, lines)
                low, high = row[np.maximum(i - 1, 0)], row[np.minimum(i, len(row) - 1)]
                miss = np.minimum(abs(lines - low), abs(high - lines))
                seen = row[row < reach]
                distinct = 1 + (np.diff(seen) > floor).sum() if len(seen) else 1
                actual = np.sqrt((miss**2).mean() + floor**2)
                out.append((reach / (4 * distinct) / actual, tuple(k), float(miss.mean())))
        return out

    found = sorted(merit(mesh), reverse=True)
    kept = []

    def misfit(k):
        v = hkl + k
        Q = np.sqrt(np.einsum("ni,ij,nj->n", v, G, v))
        return float(np.minimum(abs(Q[:, None] - lines).min(axis=0), .01).__pow__(2).sum())
    for _, k, _ in found[:12 * best]:
        k = np.array(k)
        best_k = _slide(misfit, k, np.eye(3), step / 2)
        kept.append(max(merit(np.array([k, best_k]))))
        # on a special line or point nearby, if that is as good within the errors
        near = np.array([min((0, .5, 1, -.5, -1, 1 / 3, -1 / 3, 2 / 3), key=lambda v: abs(v - c))
                         for c in best_k])
        close = abs(near - best_k) < .015
        if close.any():
            start = np.where(close, near, best_k)
            special_k = _slide(misfit, start, np.eye(3)[~close], step / 4)
            m = merit(np.array([special_k]))[0]
            if m[0] > .75 * kept[-1][0]:
                kept[-1] = max(m[0], kept[-1][0]), *m[1:]
    kept.sort(reverse=True)
    out = []
    for m, k, miss in kept:
        k = np.array(k)
        if any(_same(k, u, rotations, centring) for _, u, _ in out):
            continue
        out.append((m, _shortest(k, G, centring), miss))
        if len(out) == best:
            break
    return out


def _shortest(k, G, centring):
    """The shortest of the vectors that differ from k by one of the reciprocal lattice."""
    n = np.array(list(itertools.product((-2, -1, 0, 1, 2), repeat=3)))
    v = k + n[_allowed(n, centring)]
    size = np.sqrt(np.einsum("ni,ij,nj->n", v, G, v))
    v = v[size < size.min() + 1e-6]
    return v[np.lexsort(-np.round(v, 6).T[::-1])[0]]         # of equal ones, that along +a, +b, +c


def _slide(misfit, k, along, step):
    """The least misfit from k along the rows of `along`."""
    from scipy.optimize import minimize
    if not len(along):
        return k
    start = np.zeros(len(along))
    got = minimize(lambda p: misfit(k + p @ along), start, method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-14, "maxfev": 250,
                            "initial_simplex": step * np.r_[start[None], np.eye(len(along))]})
    return k + got.x @ along


def _allowed(hkl, centring):
    h, k, l = hkl.T
    rule = {"P": h * 0, "A": k + l, "B": h + l, "C": h + k, "I": h + k + l}
    if centring == "F":
        return ((h + k) % 2 == 0) & ((k + l) % 2 == 0)
    if centring == "R":
        return (-h + k + l) % 3 == 0
    if centring not in rule:
        raise ValueError(f"centring {centring}: use P, A, B, C, I, F or R")
    return rule[centring] % 2 == 0


def _asymmetric(mesh, rotations, primitive=False):
    """One vector for each set that the lattice's rotations (and -1) turn into each other, and in a
    primitive lattice also those that differ by whole vectors."""
    best, kept = np.full(len(mesh), -np.inf), np.array(mesh, float)
    weights = np.array([1.0, np.pi, np.pi**2])
    for R in rotations:
        for s in (1, -1):
            turned = mesh @ (s * R).T
            if primitive:
                turned = turned - np.ceil(turned - .5 - 1e-9)
            size = np.round(turned, 9) @ weights
            better = size > best + 1e-9
            best[better], kept[better] = size[better], turned[better]
    _, first = np.unique(np.round(kept, 8), axis=0, return_index=True)
    return kept[np.sort(first)]


def _same(k, u, rotations, centring, within=.004):
    for R in rotations:
        for s in (1, -1):
            d = s * (R @ k) - u
            n = np.rint(d)
            if (abs(d - n) < within).all() and _allowed(n[None].astype(int), centring)[0]:
                return True
    return False


def leftover(pat, yc, least=5.0):
    """Lines of a powder pattern the calculated curve `yc` leaves out: [(position, height over
    its uncertainty)], and the width used to look for them. A line has to be about as wide as
    the lines around it and to stand out by `least` standard deviations of what is left over.
    The position is the centre of gravity; `spacings` turns it into d."""
    x, step = pat.x, np.median(np.diff(pat.x))
    noise = pat.sigma * max(1.0, 1.4826 * np.median(abs((pat.y - yc) / pat.sigma)))
    z = (pat.y - yc) / noise
    found = []
    width = _line_width(x, yc - pat.background_curve())
    n = max(int(round(width / 2.355 / step)), 1)            # sigma of the line in points
    kernel = _bell(n)
    # over a wide stretch the difference should vanish; a crooked background is no line
    wide = np.ones(24 * n + 1) / (24 * n + 1)
    z = z - np.convolve(np.clip(z, -3, 3), wide, "same") / np.convolve(
        np.ones(len(z)), wide, "same")
    s = np.convolve(z, kernel, "same") / np.sqrt((kernel**2).sum())
    # where strong lines of the model stand, their misfit is larger than any weak line
    strong = np.convolve(np.maximum(yc - pat.background_curve(), 0) / noise, kernel, "same") \
        / np.sqrt((kernel**2).sum())
    top = np.flatnonzero((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])) + 1
    for i in top[np.argsort(-s[top])]:
        if s[i] < least or s[i] < .15 * strong[max(i - 3 * n, 0):i + 3 * n + 1].max():
            continue
        if any(abs(x[i] - p) < 1.5 * width for p, _ in found):
            continue
        found.append((_centre(x, pat.y - yc, i, n), float(s[i])))
    return sorted(found), n


def spacings(x, position, curves, length, n):
    """d of lines at the positions `position`, as `leftover` measures them with `n`. `curves` are
    the lines the pattern would have at each 1/d of `length`, one a column: they are measured in
    the same way, so that zero, offsets and a lopsided shape shift both alike."""
    kernel, there, at = _bell(n), [], []
    for k, column in enumerate(curves.T):
        i = int(np.argmax(np.convolve(column, kernel, "same")))
        if 2 * n < i < len(x) - 2 * n - 1 and column[i] > 0:
            there.append(_centre(x, column, i, n))
            at.append(length[k])
    order = np.argsort(there)
    there, at = np.array(there)[order], np.array(at)[order]
    if len(at) < 2:
        raise ValueError("the profile gives no lines inside the pattern")
    # beyond the ends the first and last stretch go on
    q = np.interp(position, there, at)
    for end, (i, j) in ((position < there[0], (0, 1)), (position > there[-1], (-1, -2))):
        slope = (at[i] - at[j]) / (there[i] - there[j])
        q = np.where(end, at[i] + slope * (position - there[i]), q)
    return 1 / q


def _bell(n):
    return np.exp(-.5 * (np.arange(-4 * n, 4 * n + 1) / n) ** 2)


def _centre(x, y, i, n):
    """The centre of gravity of a line with its top at point i."""
    near = slice(max(i - 2 * n, 0), i + 2 * n + 1)
    w = np.maximum(y[near], 0)
    return float((w * x[near]).sum() / w.sum()) if w.any() else float(x[i])


def _line_width(x, y):
    """Full width at half height of a typical line of a calculated curve."""
    top = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    top = top[np.argsort(-y[top])][:12]
    widths = []
    for i in top:
        a = b = i
        while a > 0 and y[a] > y[i] / 2:
            a -= 1
        while b < len(y) - 1 and y[b] > y[i] / 2:
            b += 1
        widths.append(x[b] - x[a])
    return float(np.median(widths)) if widths else 10 * float(np.median(np.diff(x)))
