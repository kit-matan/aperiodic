"""The unit cell of a powder pattern from the positions of its lines alone.

With g the reciprocal metric, 1/d^2 = Q(hkl) is linear in it. Many random cells of the volumes
that the density of lines allows are put to the lines: each line takes the nearest hkl, least
squares give the cell again, and so on until nothing changes, as in Coelho, J. Appl. Cryst. 36
(2003) 86. What fits is refined to all lines, with the zero of the angles if wanted, and ranked by
de Wolff's figure of merit

    M_n = Q_n / (2 <|Q_obs - Q_calc|> N_n)

n the number of lines (20, or all there are), N_n the lines possible up to the last.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os

import numpy as np

from .cell import Cell
from .peaks import _allowed, conventional

DEG = 180 / np.pi
WORKERS = min(os.cpu_count() or 1, 8)
# the free terms of (h^2, k^2, l^2, hk, hl, kl) in each system
TERMS = {
    "c": np.array([[1, 1, 1, 0, 0, 0]]),
    "t": np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]]),
    "h": np.array([[1, 1, 0, 1, 0, 0], [0, 0, 1, 0, 0, 0]]),
    "o": np.eye(6)[:3], "m": np.eye(6)[[0, 1, 2, 4]], "a": np.eye(6)}
LATTICES = ("cP", "cI", "cF", "tP", "tI", "hP", "hR", "oP", "oC", "oI", "oF", "mP", "mC", "aP")
# rows: the axes of a primitive cell in those of the centred one
PRIMITIVE = {"P": np.eye(3), "C": np.array([[.5, .5, 0], [-.5, .5, 0], [0, 0, 1]]),
             "I": np.array([[-.5, .5, .5], [.5, -.5, .5], [.5, .5, -.5]]),
             "F": np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]),
             "R": np.array([[2, 1, 1], [-1, 1, 1], [-1, -2, 1]]) / 3}
# turns that make the equivalent indices of each system, as (h k l) @ R
TURNS = {k: [np.array(R) for R in v] for k, v in {
    "a": [], "m": [np.diag([1, -1, 1])], "o": [np.diag([1, -1, 1]), np.diag([1, 1, -1])],
    "t": [np.diag([1, -1, 1]), np.diag([1, 1, -1]), [[0, 1, 0], [1, 0, 0], [0, 0, 1]]],
    "c": [np.diag([1, -1, 1]), [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
          [[0, 1, 0], [0, 0, 1], [1, 0, 0]]],
    "h": [np.diag([1, 1, -1]), [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
          [[0, -1, 0], [1, -1, 0], [0, 0, 1]]],
    "r": [[[0, 1, 0], [1, 0, 0], [0, 0, -1]], [[0, -1, 0], [1, -1, 0], [0, 0, 1]]]}.items()}
POINTS = {"P": 1, "A": 2, "B": 2, "C": 2, "I": 2, "F": 4, "R": 3}
DENSITY = {"c": 0.2, "t": 0.35, "h": 0.28, "o": 0.65, "m": 1.3, "a": 2.3}     # n d^3 / V of n lines
TRIALS = {"c": 2000, "t": 10000, "h": 10000, "o": 30000, "m": 120000, "a": 300000}
BATCH = 500


@dataclass
class Found:
    """A cell that explains the lines."""
    cell: Cell
    lattice: str                     # as in 'mC'
    M: float                         # de Wolff's figure of merit
    possible: int                    # lines possible up to the last of the first n
    hkl: np.ndarray                  # the nearest index of each line
    missed: np.ndarray               # observed - calculated, in the units of the positions
    indexed: np.ndarray              # which of the lines it explains
    zero: float = 0.0
    times: int = 1                   # how often it was found
    esd: list = field(default_factory=list)


def _products(hkl):
    h, k, l = np.asarray(hkl, float).T
    return np.stack([h * h, k * k, l * l, h * k, h * l, k * l], axis=-1)


def _indices(system, centring, most, total):
    """One of each set of equivalent hkl, up to `most` and with |h| + |k| + |l| <= total."""
    r = np.arange(-most, most + 1)
    hkl = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    h, k, l = hkl.T
    keep = np.abs(hkl).sum(axis=1) <= total
    if system in "ctoh":
        keep &= (h >= 0) & (k >= 0) & (l >= 0)
        if system != "o":
            keep &= h >= k
        if system == "c":
            keep &= k >= l
        if system == "h" and centring == "R":        # hkl and khl are not both there: obverse
            return _unique(hkl[(np.abs(hkl).sum(axis=1) <= total) & _allowed(hkl, "R") & (l >= 0)],
                           system)
    elif system == "m":
        keep &= (k >= 0) & ((l > 0) | (l == 0) & (h >= 0))
    else:
        keep &= (l > 0) | (l == 0) & ((k > 0) | (k == 0) & (h > 0))
    keep &= hkl.any(axis=1) & _allowed(hkl, centring)
    return hkl[keep]


def _unique(hkl, system):
    """One hkl of each set with the same d whatever the cell."""
    hkl = hkl[hkl.any(axis=1)]
    terms = _products(hkl) @ TERMS[system].T
    return hkl[np.unique(np.round(terms).astype(int), axis=0, return_index=True)[1]]


def _metric(p, system):
    """Reciprocal metric tensors (n, 3, 3) of the free terms p."""
    a, b, c, d, e, f = (np.atleast_2d(p) @ TERMS[system]).T
    return np.stack([a, d / 2, e / 2, d / 2, b, f / 2, e / 2, f / 2, c], -1).reshape(-1, 3, 3)


def _starts(rng, n, system, volume, longest):
    """Free terms of n random cells, their volumes evenly over the logarithm of a range."""
    V = np.exp(rng.uniform(*np.log(volume), n))
    shape = np.exp(rng.uniform(-0.9, 0.9, (n, 3)))
    angles = np.full((n, 3), 90.0)
    if system in "ct":
        shape[:, 1] = shape[:, 0]
    if system == "c":
        shape[:] = 1.0
    if system == "h":
        shape[:, 1], angles[:, 2] = shape[:, 0], 120.0
    if system == "m":
        angles[:, 1] = rng.uniform(90, 125, n)
    if system == "a":
        angles = rng.uniform(65, 115, (n, 3))
    c = np.cos(angles / DEG)
    unit = np.sqrt(np.maximum(1 - (c**2).sum(axis=1) + 2 * c.prod(axis=1), 0.05))
    axes = shape * np.cbrt(V / (shape.prod(axis=1) * unit))[:, None]
    axes = np.minimum(axes, longest)
    G = np.stack([axes[:, 0]**2, axes[:, 0] * axes[:, 1] * c[:, 2],
                  axes[:, 0] * axes[:, 2] * c[:, 1], axes[:, 0] * axes[:, 1] * c[:, 2],
                  axes[:, 1]**2, axes[:, 1] * axes[:, 2] * c[:, 0],
                  axes[:, 0] * axes[:, 2] * c[:, 1], axes[:, 1] * axes[:, 2] * c[:, 0],
                  axes[:, 2]**2], -1).reshape(-1, 3, 3)
    G = np.linalg.inv(G)
    six = np.stack([G[:, 0, 0], G[:, 1, 1], G[:, 2, 2], 2 * G[:, 0, 1], 2 * G[:, 0, 2],
                    2 * G[:, 1, 2]], -1)
    return six @ np.linalg.pinv(TERMS[system].astype(float))


def _settle(p, Q, terms, spare, cycles=8):
    """Free terms after giving each line its nearest hkl and fitting, some times over; and the
    mean |Q_obs - Q_calc| of each, without the `spare` lines that fit worst."""
    n, few = len(Q), Q.astype(np.float32)
    single = terms.astype(np.float32)
    base = 1 / Q**3                                  # the first lines tell most: found by trial
    kept = n - spare
    for cycle in range(cycles + 1):
        calc = p.astype(np.float32) @ single.T                      # (cells, hkl)
        near = np.empty((len(p), n), int)
        for i, q in enumerate(few):
            near[:, i] = np.abs(calc - q).argmin(axis=1)
        M = terms[near]                                             # (cells, lines, terms)
        off = Q - np.einsum("cij,cj->ci", M, p)
        size = np.abs(off)
        if cycle == cycles:
            return p, np.sort(size, axis=1)[:, :kept].mean(axis=1)
        w = np.broadcast_to(base, size.shape)
        if spare and cycle > 3:
            w = np.where(size <= np.partition(size, kept - 1, axis=1)[:, [kept - 1]], w, 0.0)
        N = np.einsum("cij,ci,cik->cjk", M, w, M)
        g = np.einsum("cij,ci,ci->cj", M, w, off)
        N += 1e-9 * np.trace(N, axis1=1, axis2=2)[:, None, None] * np.eye(N.shape[1])
        p = p + np.linalg.solve(N, g[..., None])[..., 0]


def positions(d, wavelength):
    return 2 * DEG * np.arcsin(np.clip(wavelength / (2 * d), 0, 1))


def index(x, wavelength, sigma=None, zero=False, lattices=LATTICES, n=20, spare=0, longest=30.0,
          volume=None, trials=1.0, seed=0, least=5.0, enough=50.0, most=12, say=None):
    """The cells that explain lines at the angles x (2theta in degrees), best first.

    `sigma` are their uncertainties; `zero` refines the zero of the scale (its largest value, or
    True for 0.1 degree). `spare` of the first n lines may belong to something else. `volume`
    limits that of the primitive cell; without it the density of the lines does. `trials`
    multiplies the number of random cells. After a crystal system with a merit of `enough` the lower
    ones are left out."""
    x = np.sort(np.asarray(x, float))
    n = min(n, len(x))
    if n < 4:
        raise ValueError("a cell needs at least four lines")
    Q = (2 * np.sin(x / 2 / DEG) / wavelength) ** 2
    d = 1 / np.sqrt(Q[n - 1])
    widest = 0.1 if zero is True else float(zero)
    out, before, rng = [], None, np.random.default_rng(seed)
    with ThreadPoolExecutor(WORKERS) as pool:
        for lattice in lattices:
            system, centring = lattice
            if system != before and any(f.M >= enough for f in out):
                break
            before = system
            if n - spare < len(TERMS[system]) + 2:
                continue
            some = n * d**3 / DENSITY[system]
            limits = np.array(volume if volume else (0.6 * some, 3.0 * some)) * POINTS[centring]
            hkl = _indices(system, centring, most=8, total=10 if system != "a" else 9)
            terms = _products(hkl) @ TERMS[system].T.astype(float)
            total = int(TRIALS[system] * trials)
            jobs = [_starts(rng, min(BATCH, total - k), system, limits, longest)
                    for k in range(0, total, BATCH)]
            found = pool.map(lambda p: _settle(p, Q[:n], terms, spare), jobs)
            p, miss = (np.concatenate(v) for v in zip(*found))
            out += _best(p, miss, x, wavelength, sigma, widest, lattice, n, spare, limits,
                         longest, least)
            if say:
                say(lattice, limits, [f for f in out if f.lattice == lattice])
    given = (x, wavelength, sigma, widest, n, spare)
    out = [standard(f, *given) for f in _distinct(out)[:3 * most]]
    out += [f for f in (smaller(f, *given) for f in out) if f is not None]
    return _distinct(out)[:most]


def _best(p, miss, x, wavelength, sigma, widest, lattice, n, spare, limits, longest, least):
    """The refined cells of the trials that came out best."""
    system, centring = lattice
    G = _metric(p, system)
    det = np.linalg.det(G)
    good = (det > 0) & (G[:, 0, 0] > 0) & (np.linalg.eigvalsh(G)[:, 0] > 0)
    V = 1 / np.sqrt(np.where(good, det, 1.0))
    good &= (V > 0.5 * limits[0]) & (V < 2 * limits[1])
    # few lines per volume, small misses
    merit = np.where(good, 1 / (np.maximum(miss, 1e-12) * V), 0.0)
    out, seen = [], []
    for k in np.argsort(-merit, kind="stable")[:400]:
        if not merit[k]:
            break
        key = np.array([1 / V[k] ** (2 / 3), miss[k]])
        same = [i for i, (v, m) in enumerate(seen) if abs(v / key[0] - 1) < 1e-5
                and abs(m - key[1]) < 1e-3 * key[1] + 1e-9]
        if same:
            if out[same[0]] is not None:
                out[same[0]].times += 1
            continue
        if len(seen) >= 40:
            break
        seen.append(key)
        out.append(fit(p[k], x, wavelength, sigma, widest, lattice, n, spare))
    return [f for f in out if f is not None and f.M >= least
            and max(f.cell.parameters[:3]) <= 1.05 * longest]


def fit(p, x, wavelength, sigma=None, widest=0.0, lattice="aP", n=20, spare=0, cycles=12):
    """Refine a cell (its free terms) to all lines that it explains; a Found, or None."""
    system, centring = lattice
    x = np.asarray(x, float)
    n = min(n, len(x))
    sigma = np.full(len(x), 1.0) if sigma is None else np.maximum(np.asarray(sigma, float), 1e-9)
    zero, use, before = 0.0, np.arange(len(x)) < n, None
    for cycle in range(cycles):
        hkl = _within(p, system, centring, x[-1] - zero, wavelength)
        if hkl is None or not len(hkl):
            return None
        terms = _products(hkl) @ TERMS[system].T
        d = 1 / np.sqrt(terms @ p)
        calc = positions(d, wavelength)
        near = np.abs(calc[None] - (x - zero)[:, None]).argmin(axis=1)
        off = x - zero - calc[near]
        # the lines that belong: within a few times the usual miss
        usual = np.sort(np.abs(off[:n]))[:max(n - spare, 1)]
        limit = max(4 * usual.mean(), 1e-5 * DEG)
        use = np.abs(off) <= limit
        # d(2theta)/dp, by Q = 4 sin^2 / lambda^2
        slope = DEG * wavelength**2 / (2 * np.sin(np.radians(calc[near])))
        J = terms[near] * slope[:, None]
        if widest:
            J = np.column_stack([J, np.ones(len(x))])
        if use.sum() <= J.shape[1]:
            return None
        w = use / (sigma**2 + usual.mean() ** 2)
        N = (J * w[:, None]).T @ J
        try:
            inverse = np.linalg.inv(N)
        except np.linalg.LinAlgError:
            return None
        shift = inverse @ (J.T @ (w * off))
        if before is not None and np.array_equal(before, near) and \
                (abs(shift[:len(p)]) < 1e-9 * abs(p).max()).all():
            break
        before = near
        p = p + shift[:len(p)]
        if widest:
            zero += shift[-1]
            if abs(zero) > widest:
                return None
        if np.linalg.eigvalsh(_metric(p, system)[0])[0] <= 0:
            return None
    chi2 = float((w * off**2).sum() / max(use.sum() - J.shape[1], 1))
    G = np.linalg.inv(_metric(p, system)[0])
    cell = _cell(G)
    first = 1 / np.sqrt(terms @ p)
    Q = (2 * np.sin((x - zero) / 2 / DEG) / wavelength) ** 2
    Qc = 1 / first[near] ** 2
    possible = _count(1 / first**2, Q[n - 1])
    least = np.sort(np.abs(Q - Qc)[:n])[:n - spare].mean()
    M = Q[n - 1] / (2 * max(least, 1e-12) * max(possible, 1))
    out = Found(cell, lattice, float(M), possible, hkl[near], off, use, float(zero))
    out.esd = _errors(p, inverse[:len(p), :len(p)] * chi2, system)
    return out


def _within(p, system, centring, last, wavelength):
    """The hkl possible up to the angle `last`."""
    G = _metric(p, system)[0]
    try:
        cell = np.sqrt(np.diag(np.linalg.inv(G)))
    except np.linalg.LinAlgError:
        return None
    Q = (2 * np.sin(min(last, 180) / 2 / DEG) / wavelength) ** 2 * 1.02
    most = np.floor(cell * np.sqrt(Q)) + 1
    if not np.isfinite(most).all() or (2 * most + 1).prod() > 4e6:
        return None
    axes = [np.arange(-m, m + 1).astype(int) for m in most]
    hkl = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    hkl = hkl[hkl.any(axis=1) & _allowed(hkl, centring)]
    hkl = hkl[_products(hkl) @ (TERMS[system].T @ p) <= Q]
    if not len(hkl):
        return hkl
    # of the equivalent ones the one with the most positive indices
    hkl = hkl[np.lexsort([hkl[:, 2], hkl[:, 1], hkl[:, 0], (hkl < 0).sum(axis=1) * -1])[::-1]]
    return _unique(hkl, system)


def _count(Q, last):
    """Lines at different places up to `last`."""
    Q = np.sort(Q[Q <= last * (1 + 1e-6)])
    return 1 + int((np.diff(Q) > 1e-7 * last).sum()) if len(Q) else 0


def _cell(G):
    a = np.sqrt(np.diag(G))
    cos = [G[1, 2] / (a[1] * a[2]), G[0, 2] / (a[0] * a[2]), G[0, 1] / (a[0] * a[1])]
    return Cell(*a, *np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _errors(p, covariance, system):
    """Standard uncertainties of the cell parameters."""
    def six(p):
        return np.array(_cell(np.linalg.inv(_metric(p, system)[0])).parameters)
    J = []
    for k in range(len(p)):
        h = np.zeros(len(p))
        h[k] = 1e-6 * abs(p).max()
        J.append((six(p + h) - six(p - h)) / (2 * h[k]))
    J = np.array(J).T
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, covariance, J), 0)).tolist()


def standard(found, x, wavelength, sigma=None, widest=0.0, n=20, spare=0):
    """The same lattice on its conventional axes; it may turn out to be of a higher system."""
    direct = PRIMITIVE[found.lattice[1]] @ found.cell.direct
    better = _on_axes(direct, x, wavelength, sigma, widest, n, spare)
    if better is None or better.M < 0.7 * found.M:
        return found
    better.times = found.times
    return better


def smaller(found, x, wavelength, sigma=None, widest=0.0, n=20, spare=0):
    """The smaller cell that explains the same lines, as where all their l are even; or None."""
    system, centring = found.lattice
    basis = np.zeros((0, 3), int)
    more = found.hkl[found.indexed]
    turns = TURNS["r" if centring == "R" else system]
    if found.lattice == "hP":                         # h k l and k h l lie at the same place, and
        h, k, l = more.T                              # a rhombohedral lattice has one of the two
        if (((h - k + l) % 3 == 0) | ((h - k - l) % 3 == 0)).all():
            more = np.where(((h - k - l) % 3 == 0)[:, None], more, more[:, [1, 0, 2]])
            turns = TURNS["r"]
    while True:                                       # what the indices and their equivalents span
        wider = _span(np.vstack([basis, more]))
        if np.array_equal(wider, basis):
            break
        basis = wider
        more = np.vstack([basis, *(basis @ R for R in turns)])
    if len(basis) < 3 or abs(np.linalg.det(basis)) < POINTS[centring] + 0.5:
        return None
    direct = np.linalg.inv(basis).T @ found.cell.direct
    return _on_axes(direct, x, wavelength, sigma, widest, n, spare)


def _span(rows):
    """Whole-numbered rows of which all the given ones are sums, in echelon form."""
    rows, out = np.array(rows, int), []
    for c in range(3):
        while (rows[:, c] != 0).sum() > 1:
            size = np.where(rows[:, c] != 0, abs(rows[:, c]), np.iinfo(int).max)
            k = int(size.argmin())
            times = rows[:, c] // rows[k, c]
            times[k] = 0
            rows = rows - times[:, None] * rows[k]
        for k in np.flatnonzero(rows[:, c]):
            out.append(rows[k] * np.sign(rows[k, c]))
            rows = np.delete(rows, k, axis=0)
        rows = rows[rows.any(axis=1)]
    for i, row in enumerate(out):                     # one form for each lattice
        lead = np.flatnonzero(row)[0]
        for j in range(i):
            out[j] = out[j] - out[j][lead] // row[lead] * row
    return np.array(out, int).reshape(-1, 3)


def _on_axes(direct, x, wavelength, sigma, widest, n, spare):
    """The fit of a lattice, given by axes of a primitive cell, in its conventional cell."""
    UB, lattice, _ = conventional(np.linalg.inv(direct), 0.002)
    A = np.linalg.inv(UB)
    if lattice[1] in "AB":
        lattice = lattice[0] + "C"
    R = np.linalg.inv(A @ A.T)
    six = np.array([R[0, 0], R[1, 1], R[2, 2], 2 * R[0, 1], 2 * R[0, 2], 2 * R[1, 2]])
    p = six @ np.linalg.pinv(TERMS[lattice[0]].astype(float))
    return fit(p, x, wavelength, sigma, widest, lattice, n, spare)


def absences(found, x, wavelength, n=20, spare=0):
    """[(merit, lines possible up to the last of the first n, lines that it forbids, names)] of the
    space groups of the lattice, those with the same absences together, the best first."""
    import gemmi

    from .solve import settings
    system, centring = found.lattice
    systems = {"c": "Cubic", "t": "Tetragonal", "o": "Orthorhombic", "m": "Monoclinic",
               "a": "Triclinic"}
    x = np.sort(np.asarray(x, float)) - found.zero
    G = np.linalg.inv(found.cell.direct @ found.cell.direct.T)
    six = np.array([G[0, 0], G[1, 1], G[2, 2], 2 * G[0, 1], 2 * G[0, 2], 2 * G[1, 2]])
    p = six @ np.linalg.pinv(TERMS[system].astype(float))
    hkl = _within(p, system, centring, x[min(n, len(x)) - 1] * 1.05, wavelength)
    Q = _products(hkl) @ TERMS[system].T @ p
    seen = (2 * np.sin(x[:n] / 2 / DEG) / wavelength) ** 2
    usual = np.abs(Q[None] - seen[:, None]).min(axis=1)
    limit = 4 * np.sort(usual)[:max(len(usual) - spare, 1)].mean()
    classes = {}
    for name, rows, points, standard in settings():
        sg = gemmi.SpaceGroup(name)
        if system == "h":
            if sg.crystal_system_str() not in ("trigonal", "hexagonal") or sg.ext == "R":
                continue
        elif sg.crystal_system_str() != systems[system].lower():
            continue
        if sg.centring_type() != centring or not all(
                np.allclose(r @ G @ r.T, G, atol=1e-6 * np.trace(G)) for r, _ in rows):
            continue
        gone = np.zeros(len(hkl), bool)
        for r, v in rows:
            turn = hkl @ v
            gone |= (hkl @ r == hkl).all(axis=1) & (np.abs(turn - np.round(turn)) > 1e-6)
        classes.setdefault(gone.tobytes(), (gone, []))[1].append((not standard, name))
    out = []
    for gone, names in classes.values():
        if gone.all():
            continue
        miss = np.abs(Q[~gone][None] - seen[:, None]).min(axis=1)
        possible = _count(Q[~gone], seen[-1])
        mean = np.sort(miss)[:max(len(miss) - spare, 1)].mean()
        out.append((float(seen[-1] / (2 * max(mean, 1e-12) * max(possible, 1))), possible,
                    int(((miss > limit) & (usual <= limit)).sum()),
                    [name for _, name in sorted(names)]))
    return sorted(out, key=lambda row: -row[0])


def _distinct(found):
    """Each lattice once, and none that only has more points than another that fits as well."""
    found = sorted(found, key=lambda f: -f.M)
    kept = []
    for f in found:
        size = f.cell.volume / POINTS[f.lattice[1]]
        if any(abs(size / (g.cell.volume / POINTS[g.lattice[1]]) - 1) < 2e-4
               and abs(f.M / g.M - 1) < 0.02 for g in kept):
            continue
        if any(size > 1.5 * g.cell.volume / POINTS[g.lattice[1]]
               and not (f.indexed & ~g.indexed).any() and np.allclose(
                   f.missed[g.indexed], g.missed[g.indexed], rtol=0,
                   atol=0.1 * np.abs(g.missed[g.indexed]).mean()) for g in kept):
            continue
        kept.append(f)
    return kept
