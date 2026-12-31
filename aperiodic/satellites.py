"""The propagation vector of a powder from the whole profile: at every trial vector the satellites
have free intensities, and what they take off chi^2 tells the vectors apart."""
import itertools
from copy import copy
from fractions import Fraction

import gemmi
import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import logsumexp
from scipy.stats import binom
from scipy.stats import chi2 as chi2_law

from . import peaks

PER_WIDTH = 10                  # lines calculated in advance for each full width at half maximum
LEAST = 1e-3               # of a line has to be free of main lines; with a larger part the lines that
                           # come and go make steps in chi^2, and k jumps from one to the next


class Remainder:
    """What a refined model leaves of one pattern, and the lines that could be in it. A smooth
    background and the heights of the main lines are free as well, so that a misfit of the model
    or a line under a main line counts for no vector."""

    def __init__(self, x, y, sigma, curves, span, main, terms=4):
        """`y` is what is left. `curves(length)` gives the lines at 1/d as columns, `span` the
        range of 1/d to look at and `main` 1/d of the main lines, those of other phases as pairs of
        such a function and the places."""
        self.x, self.sigma = np.asarray(x, float), np.asarray(sigma, float)
        self.z = np.asarray(y, float) / self.sigma
        self.grid, self.width = _grid(self.x, curves, span)
        self.lines = curves(self.grid) / self.sigma[:, None]
        size = np.sqrt((self.lines**2).sum(axis=0))
        if not (size > 0).all():
            raise ValueError("the profile gives no lines in a part of the range")
        self.size = size
        self.lines = self.lines / size
        t = np.linspace(-1, 1, len(self.x))
        smooth = np.polynomial.chebyshev.chebvander(t, terms - 1) / self.sigma[:, None]
        known = []
        for shape, at in main if len(main) and isinstance(main[0], tuple) else [(curves, main)]:
            at = np.sort(np.asarray(at, float))
            at = at[(at > span[0]) & (at < span[1])]
            if len(at):                         # those that nobody can tell apart are one
                at = at[np.r_[True, np.diff(np.floor(self.place(at) / 2)) > 0]]
                A = shape(at) / self.sigma[:, None]
                A = A[:, A.any(axis=0)]
                known.append(A / np.sqrt((A**2).sum(axis=0)))
        fixed = np.hstack([smooth / np.sqrt((smooth**2).sum(axis=0)), *known])
        u, s, _ = np.linalg.svd(fixed, full_matrices=False)
        self.fixed = u[:, s > 1e-6 * s[0]]
        self.z0 = self.z - self.fixed @ (self.fixed.T @ self.z)
        self.free = self.lines - self.fixed @ (self.fixed.T @ self.lines)
        self.gram = self.free.T @ self.free
        self.seen = np.diag(self.gram)          # the part of a line that no main line hides
        self.set_data(self.z0)
        spread = 1.4826 * np.median(abs(self.z0 - np.median(self.z0)))
        self.scale = max(spread**2, 1.0)        # chi^2 of a point, until a fit gives it
        self.apart = .3 * PER_WIDTH             # nearer lines count as one
        self.last = np.inf                      # 1/d of the last satellites to look at

    def set_data(self, z0):
        self.b, self.total = self.free.T @ z0, float(z0 @ z0)

    def wider(self, times):
        """The same with lines so many times as wide, for a coarse search."""
        far = np.arange(len(self.grid))
        s = PER_WIDTH / 2.355 * np.sqrt(times**2 - 1)
        K = np.exp(-.5 * ((far[:, None] - far) / s) ** 2)
        size = np.sqrt(np.einsum("ij,ij->j", self.lines @ K, self.lines @ K))
        K, out = K / size, copy(self)
        out.lines = out.free = None             # chi^2 needs the products only
        out.gram, out.b = K.T @ self.gram @ K, K.T @ self.b
        out.seen, out.apart = np.diag(out.gram), self.apart * times
        return out

    def place(self, length):
        """Where a line lies among those calculated in advance."""
        return np.interp(length, self.grid, np.arange(len(self.grid)))

    def weights(self, length):
        """Four neighbours of every line and their parts (Lagrange)."""
        at = self.place(length)
        i = np.clip(np.floor(at).astype(int) - 1, 0, len(self.grid) - 4)
        nodes = self.grid[i[:, None] + np.arange(4)]
        w = np.ones((len(at), 4))
        for a, b in itertools.permutations(range(4), 2):
            w[:, a] *= (length - nodes[:, b]) / (nodes[:, a] - nodes[:, b])
        return i[:, None] + np.arange(4), w

    def column(self, length, of=None):
        of = self.lines if of is None else of
        i, w = self.weights(np.asarray(length, float))
        return np.einsum("nja,ja->nj", of[:, i], w)

    def fit(self, length, quick=False):
        """Heights >= 0 of lines at `length`: (chi^2, lines told apart, heights, which). `quick`
        takes the nearest of the lines calculated in advance, a 20th of the width away at most."""
        length = np.asarray(length, float)
        length = length[(length > self.grid[0]) & (length < min(self.grid[-1], self.last))]
        at = self.place(length)
        order = np.argsort(np.rint(at) if quick else at)
        apart = np.diff(np.rint(at[order]) if quick else at[order], prepend=-9) > 1e-3
        length, at = length[order][apart], at[order][apart]
        ok = np.interp(length, self.grid, self.seen) > LEAST
        length, at = length[ok], at[ok]
        if not len(length):
            return self.total, 0, np.zeros(0), length
        count = (np.diff(np.floor(np.sort(at) / self.apart), prepend=-9) > 0).sum()
        if quick:
            i = np.rint(at).astype(int)
            H, b = self.gram[np.ix_(i, i)], self.b[i]
        else:
            i, w = self.weights(length)
            H = np.einsum("ja,jakb,kb->jk", w, self.gram[i[:, :, None, None], i[None, None]], w,
                          optimize=True)
            b = (w * self.b[i]).sum(axis=1)
        H = H + 1e-9 * np.eye(len(H))
        try:
            L = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(H + 1e-5 * np.eye(len(H)))
        height, _ = nnls(L.T, np.linalg.solve(L, b), maxiter=30 * len(b))
        return self.total - 2 * b @ height + height @ H @ height, count, height, length


def _grid(x, curves, span):
    """1/d of lines so near to each other that every place between them can be interpolated."""
    coarse = np.linspace(*span, 120)
    A = curves(coarse)
    step = np.gradient(x)
    top = A.max(axis=0)
    ok = top > 0
    if ok.sum() < 5:
        raise ValueError("the profile gives no lines in this range")
    full = ((A > top / 2) * step[:, None]).sum(axis=0)[ok]
    centre = (A * (x * step)[:, None]).sum(axis=0)[ok] / (A * step[:, None]).sum(axis=0)[ok]
    coarse = coarse[ok]
    width = full / np.maximum(abs(np.gradient(centre, coarse)), 1e-12)
    middle = slice(2, -2)                       # those at the ends are cut off
    width = np.polyval(np.polyfit(coarse[middle], np.log(width[middle]), 3), coarse)
    width = np.exp(np.clip(width, width[middle].min(), width[middle].max()))
    count = np.r_[0, np.cumsum(np.diff(coarse) * .5 * (1 / width[1:] + 1 / width[:-1]))]
    n = int(np.ceil(count[-1] * PER_WIDTH)) + 1
    if n > 12000:
        raise ValueError("the range has more than a thousand line widths: give a shorter --range")
    grid = np.interp(np.linspace(0, count[-1], max(n, 8)), count, coarse)
    return grid, np.interp(grid, coarse, width)


class Search:
    """Trial vectors of one phase in one or more patterns."""

    def __init__(self, parts, cell, centring="P"):
        self.parts, self.centring = parts, centring
        unit = gemmi.UnitCell(*np.asarray(cell, float))
        self.F = np.array(unit.frac.mat)
        self.G = self.F @ self.F.T
        self.rotations = peaks.lattice_rotations(np.linalg.inv(np.array(unit.orth.mat)).T)
        far = max(p.grid[-1] for p in parts)
        top = [int(np.ceil(far * a)) + 2 for a in (unit.a, unit.b, unit.c)]
        H = np.array(list(itertools.product(*[range(-n, n + 1) for n in top])))
        H = H[peaks._allowed(H, centring)]
        reach = far + 1.5 * np.sqrt(np.trace(self.G))
        self.H = H[np.linalg.norm(H @ self.F, axis=1) < reach]
        # a step moves no satellite by more than about half its width
        self.fine = .4 * min(p.width.min() for p in parts)

    def satellites(self, k):
        """1/d of H + k; H - k are the same ones."""
        return np.linalg.norm((self.H + np.asarray(k, float)) @ self.F, axis=1)

    def cost(self, k, quick=False):
        """chi^2 in units of what a point has, and the number of lines."""
        length, chi2, n = self.satellites(k), 0.0, 0
        for p in self.parts:
            c, m, _, _ = p.fit(length, quick)
            chi2, n = chi2 + c / p.scale, n + m
        return chi2, n

    @property
    def nothing(self):
        return sum(p.total / p.scale for p in self.parts)

    def merit(self, chi2, n):
        """How far the drop of chi^2 stands above that of n lines which are not there. A height
        that cannot be negative takes 1/2 off on average, with the variance 5/4."""
        return (self.nothing - chi2 - n / 2) / np.sqrt(1.25 * n) if n else -1.0

    def chance(self, chi2, n, tried):
        """How many of so many vectors would take as much off chi^2 if there were no lines at
        all: n heights that cannot be negative follow a mixture of chi^2 distributions."""
        if not n:
            return float(tried)
        j = np.arange(1, n + 1)
        each = binom.logpmf(j, n, .5) + chi2_law.logsf(max(self.nothing - chi2, 0), j)
        return float(min(tried * np.exp(logsumexp(each)), tried))

    def step(self, along):
        return self.fine / np.linalg.norm(np.asarray(along, float) @ self.F)

    def special(self):
        """Points on the lines of symmetry of the zone, or on what would be lines of symmetry
        in a lattice of higher symmetry."""
        ways = [w for w in itertools.product((0, 1, -1), repeat=3)
                if any(w) and next(v for v in w if v) > 0]
        end = .5 if self.centring == "P" else 1.0
        out = []
        for along in ways:
            t = np.arange(0, end + 1e-9, end / np.ceil(end / self.step(along)))
            for start in itertools.product((0, .5, 1 / 3, 2 / 3), repeat=3):
                if any(s and w for s, w in zip(start, along)):
                    continue
                out.append(np.array(start) + t[:, None] * np.array(along))
        return self.different(np.concatenate(out))

    def wider(self, times):
        out = copy(self)
        out.parts, out.fine = [p.wider(times) for p in self.parts], self.fine * times
        return out

    def mesh(self):
        """The whole zone in steps twice as long as `step`: what is found has to be refined."""
        end = .5 if self.centring == "P" else 1.0
        n = [int(np.ceil(end / self.step(e) / 2)) for e in np.eye(3)]
        if 4 * np.prod(np.array(n, float)) > 3e6:
            return None
        full = [np.linspace(-end, end, 2 * m + 1) for m in n]
        full[2] = full[2][n[2]:]
        return self.different(np.array(list(itertools.product(*full))))

    def hills(self, found, tries):
        """The best vectors of a scan, one from each hill."""
        out = []
        for _, k, _, _ in sorted(found, key=lambda v: -v[0]):
            if all(np.linalg.norm((k - u) @ self.F) > 3 * self.fine for u in out):
                out.append(k)
            if len(out) == tries:
                break
        return out

    def coarse(self, seconds=None):
        """What the whole zone is tried with: (this search with lines twice as wide, the vectors,
        how many lines each has), or None if there are too many. With `seconds` it looks at no
        more lines, those of the largest d, than can be done in about that time."""
        wide = self.wider(2)
        ks = wide.mesh()
        if ks is None or len(ks) > 400_000:
            return None
        length = np.sort(self.satellites((.213, .137, .371)))
        length = length[(length > min(p.grid[0] for p in self.parts))
                        & (length < max(p.grid[-1] for p in self.parts))]
        n = len(length)
        if seconds is not None:                 # 11 ms for 190 lines
            most = int(190 * (seconds / len(ks) / .011) ** (1 / 1.6))
            if most < min(n, 40):
                return None
            if most < n:
                n = most
                for p in wide.parts:
                    p.last = length[n]
                wide.H = self.H[np.linalg.norm(self.H @ self.F, axis=1)
                                < length[n] + 1.5 * np.sqrt(np.trace(self.G))]
        return wide, ks, n

    def everywhere(self, coarse, tries=10):
        """Places in the whole zone worth a look, from what `coarse` gave."""
        wide, ks, _ = coarse
        return [wide.refine(k, np.eye(3), True)[0] for k in wide.hills(wide.scan(ks), tries)]

    def best(self, ks, more=(), most=8, tries=10):
        """The vectors that explain the lines best, refined along the directions their symmetry
        leaves free: [(merit, k, chi^2, lines, directions)], best first. `more` are vectors that
        are refined in any case."""
        found = sorted(self.scan([*ks, *more]), key=lambda v: -v[0])
        self.settle(self.refine(found[0][1], self.directions(found[0][1]))[0])
        starts = [*self.hills(self.scan([v[1] for v in found[:30 * tries]]), tries), *more]
        starts = [v[1] for v in sorted(self.scan(starts), key=lambda v: -v[0])[:tries + 3]]
        first = []
        for k in starts:
            along = self.directions(k)
            q, chi2, n = self.refine(k, along, True)
            first.append((self.merit(chi2, n), q, chi2, n, along))
        first.sort(key=lambda v: -v[0])
        out = []
        for merit, q, chi2, n, along in first[:most]:
            if len(out) < 4 and len(along) < 3:     # lower symmetry has to be worth its lines
                q3, c3, n3 = self.refine(q + .05 * self.fine, np.eye(3), True)
                if self.merit(c3, n3) > merit and chi2 - c3 > 12 + (n3 - n) / 2:
                    q, chi2, n, merit, along = q3, c3, n3, self.merit(c3, n3), np.eye(3)
            if len(along) > 1:
                q, chi2, n, along = self._higher(q, chi2, n, along)
            q, chi2, n = self.refine(q, along)
            out.append((self.merit(chi2, n), q, chi2, n, along))
        out.sort(key=lambda v: -v[0])
        kept = []
        for v in out:
            if not any(peaks._same(v[1], u[1], self.rotations, self.centring) for u in kept):
                kept.append((v[0], peaks._shortest(v[1], self.G, self.centring), *v[2:]))
        kept = [(m, k, c, n, self.directions(k) if len(a) < 3 else a) for m, k, c, n, a in kept]
        self.settle(kept[0][1])
        return [(self.merit(*self.cost(k)), k, *self.cost(k), a) for _, k, _, _, a in kept[:most]]

    def near_main(self, k):
        """Whether the satellites lie within the width of the main lines."""
        return self.satellites(k).min() < 1.5 * min(p.width.min() for p in self.parts)

    def different(self, ks):
        return peaks._asymmetric(np.asarray(ks, float), self.rotations, self.centring == "P")

    def scan(self, ks):
        """[(merit, k, chi^2, lines)] of every vector, in the order given."""
        out = []
        for k in ks:
            chi2, n = self.cost(k, True)
            out.append((self.merit(chi2, n), np.array(k, float), chi2, n))
        return out

    def directions(self, k):
        """Along which k can move without losing one of its symmetry operations."""
        P = np.zeros((3, 3))
        count = 0
        for R in self.rotations:
            for sign in (1, -1):
                M = sign * R
                d = M @ k - k
                n = np.rint(d)
                if (abs(d - n) < 1e-4).all() and peaks._allowed(n[None], self.centring)[0]:
                    P, count = P + M, count + 1
        P = P / max(count, 1)
        # the invariant space, in small whole numbers where that can be
        ways = [np.array(w, float) for w in itertools.product((0, 1, -1), repeat=3)
                if any(w) and next(v for v in w if v) > 0]
        ways.sort(key=lambda w: (abs(w).sum(), (w < 0).sum(), *(-w)))
        rank, kept = np.linalg.matrix_rank(P, tol=1e-6), []
        for w in ways + list(P.T):
            if abs(P @ w - w).max() < 1e-6 and \
                    np.linalg.matrix_rank(np.array([*kept, w]), tol=1e-6) > len(kept):
                kept.append(w)
            if len(kept) == rank:
                break
        return np.array(kept).reshape(-1, 3)

    def raised(self, k):
        """Vectors of higher symmetry within a line's width of k, the highest first."""
        near = [k]
        for v in (0, .5, 1, 1 / 3, 2 / 3):
            for i, sign in itertools.product(range(3), (1, -1)):
                if abs(k[i] - sign * v) < 1.5 * self.step(np.eye(3)[i]):
                    near += [np.r_[u[:i], sign * v, u[i + 1:]] for u in near if u[i] == k[i]]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            for sign in (1, -1):
                if 0 < abs(k[i] - sign * k[j]) < 1.5 * self.step(np.eye(3)[i]):
                    u = k.copy()
                    u[i] = (k[i] + sign * k[j]) / 2
                    u[j] = sign * u[i]
                    near.append(u)
        near = {tuple(np.round(u, 9)): u for u in near[1:]}.values()
        return sorted(near, key=lambda u: len(self.directions(u)))

    def _higher(self, k, chi2, n, along):
        """A vector of higher symmetry nearby that explains the lines as well, or the same."""
        for near in self.raised(k):
            ways = self.directions(near)
            if len(ways) < len(along):
                q, c, m = self.refine(near, ways, True)
                if c - chi2 < 12 + (n - m) / 2:
                    return q, c, m, ways
        return k, chi2, n, along

    def refine(self, k, along, rough=False):
        """The least chi^2 from k along the rows of `along`: (k, chi^2, lines)."""
        along = np.asarray(along, float).reshape(-1, 3)
        k = np.asarray(k, float)
        if not len(along):
            return (k, *self.cost(k))
        steps = np.array([self.step(a) for a in along])
        got = minimize(lambda p: self.cost(k + (p * steps) @ along)[0], np.zeros(len(along)),
                       method="Nelder-Mead", options={
                           "xatol": .02 if rough else 1e-4, "fatol": .02 if rough else 1e-5,
                           "maxfev": (40 if rough else 150) * len(along),
                           "initial_simplex": .5 * np.r_[np.zeros((1, len(along))),
                                                         np.eye(len(along))]})
        k = k + (got.x * steps) @ along
        return (k, *self.cost(k))

    def settle(self, k):
        """chi^2 of a point from the fit with k, once k is known to explain the lines."""
        length = self.satellites(k)
        for p in self.parts:
            chi2, _, height, _ = p.fit(length)
            free = len(p.x) - p.fixed.shape[1] - (height > 0).sum()
            p.scale = max(chi2 / max(free, 1), 1.0)

    def errors(self, k, along):
        """Covariance of k along the rows of `along`, with the heights free."""
        along = np.asarray(along, float).reshape(-1, 3)
        A = np.zeros((len(along),) * 2)
        v = (self.H + k) @ self.F
        length = np.linalg.norm(v, axis=1)
        for p in self.parts:
            _, _, height, at = p.fit(length)
            on = height > 0
            if not on.any():
                continue
            columns = p.column(at[on], p.free)
            slope = np.gradient(p.free, p.grid, axis=1)
            tilt = p.column(at[on], slope)
            J = np.zeros((len(p.x), len(along)))
            for j, (a, h) in enumerate(zip(at[on], height[on])):
                same = abs(length - a) < 1e-9 + 1e-6 * a
                d = (v[same] / np.maximum(length[same], 1e-12)[:, None]) @ self.F.T @ along.T
                J += np.outer(tilt[:, j] * h, d.mean(axis=0))
            J -= columns @ np.linalg.lstsq(columns, J, rcond=None)[0]
            A += J.T @ J / p.scale
        if not len(along):
            return A
        if np.linalg.eigvalsh(A)[0] <= 1e-12 * max(np.trace(A), 1e-300):
            return np.full(A.shape, np.inf)
        return np.linalg.inv(A)

    def fitted(self, k):
        """Every pattern with the satellites of k, in units of sigma, and its lines."""
        out = []
        for p in self.parts:
            _, _, height, at = p.fit(self.satellites(k))
            on = height > 0
            out.append((p.column(at[on], p.free) @ height[on] if on.any()
                        else np.zeros(len(p.x)), at, height))
        return out

    def drawn(self, k, start, along, times, seed=1, reach=6):
        """Data drawn with the vector k: how much better the best vector near `start` along
        `along` fits them than k does. [(drop of chi^2, vector)]."""
        rng = np.random.default_rng(seed)
        curves = [c for c, _, _ in self.fitted(k)]
        kept = [(p.b, p.total) for p in self.parts]
        t = np.arange(-reach, reach + 1) * 1.0
        steps = np.array([self.step(a) for a in along])
        out = []
        try:
            for _ in range(times):
                for p, c in zip(self.parts, curves):
                    z = c + np.sqrt(p.scale) * rng.standard_normal(len(p.x))
                    p.set_data(z - p.fixed @ (p.fixed.T @ z))
                base = self.cost(k)[0]
                if len(along) == 1:
                    tried = [start + u * steps[0] * along[0] for u in t]
                    first = min(tried, key=lambda v: self.cost(v)[0])
                else:
                    first = start
                best = [self.refine(first, along), self.refine(k, along)]
                q, chi2, _ = min(best, key=lambda v: v[1])
                out.append((base - chi2, q))
        finally:
            for p, (b, total) in zip(self.parts, kept):
                p.b, p.total = b, total
        return out


def simple(k, along, most=6, within=.04):
    """The commensurate vectors with small denominators nearest to k along `along`."""
    along = np.asarray(along, float).reshape(-1, 3)
    if not len(along):
        return []
    found = {}
    numbers = sorted({Fraction(a, b) for b in range(1, most + 1) for a in range(-b, 2 * b + 1)})
    t0 = np.zeros(len(along))
    each = []
    for a in along:                             # t that puts the moving component on a fraction
        i = int(np.flatnonzero(a)[0])
        each.append([(float(f) - k[i]) / a[i] for f in numbers
                     if abs(float(f) - k[i]) < within])
    if any(not e for e in each):
        return []
    for t in itertools.product(*each):
        q = k + np.array(t) @ along
        near = [Fraction(float(v)).limit_denominator(most) for v in q]
        if max(abs(float(n) - v) for n, v in zip(near, q)) < 2e-3:
            q = np.array([float(n) for n in near])
            found[tuple(near)] = float(np.linalg.norm(q - k - t0[0]))
    return sorted(found, key=found.get)[:3]


def of_pattern(r, i, phase, span):
    """What pattern i of a refined project leaves within `span` in 1/d, for vectors of `phase`."""
    pat = r.patterns[i]
    yc = r.calculate()[0]
    start = sum(len(q.x) for q in r.patterns[:i])
    left = pat.y - yc[start:start + len(pat.x)]
    ends = np.sort(pat.nominal_position(np.array(span, float)))
    rows = np.flatnonzero((pat.x >= ends[0]) & (pat.x <= ends[1]))
    if len(rows) < 50:
        raise ValueError(f"{pat.name or 'the pattern'}: fewer than 50 points in this range")
    middle = r.curves(i, phase, np.linspace(*span, 9)[1:-1])
    points = np.median((middle > middle.max(axis=0) / 2).sum(axis=0))
    m = max(int(min(points / 8, np.ceil(len(rows) / 3000))), 1)     # points to make one of
    rows = rows[:len(rows) // m * m]

    def mean(v):
        return v[rows].reshape(-1, m, *v.shape[1:]).mean(axis=1)

    def shape(ph):
        def curves(length):
            parts = np.array_split(np.asarray(length, float), max(len(length) // 200, 1))
            return np.hstack([mean(r.curves(i, ph, part)) for part in parts])
        return curves
    main = [(shape(ph), r._length(ph, r.peaks[i, ph.name].H)) for ph in r.phases_in(pat)]
    sigma = np.sqrt(mean(pat.sigma**2) / m)
    return Remainder(mean(pat.x), mean(left), sigma, shape(phase), span, main)
