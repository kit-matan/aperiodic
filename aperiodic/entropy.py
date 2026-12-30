"""Maximum-entropy densities, in three dimensions and in superspace.

A Fourier map ends where the reflections end, and shows ripples for it. The maximum-entropy
density is instead the least structured one that agrees with the measured structure factors: with
p the density at the points of a grid divided by its sum, and tau a reference density (flat, or
that of the model's free atoms),

    S = -sum p ln(p/tau)  is largest while  sum_H |Fo - F(p)|^2 / sigma^2 = aim N

for N measured reflections, none of them equivalent, with Fo the coefficients of the "observed"
map of `fourier`: phased by the model, without anomalous dispersion, extinction and overlap.
The answer has the form ln(p/tau) = const + Re sum a_H exp(-2 pi i H.x), a_H proportional to
(Fo - F)/sigma^2. The coefficients a_H are found here as the minimum of a convex function (the
Lagrange dual), so that there is one answer and it does not depend on the way to it; the
Sakata-Sato iteration that most programs use approaches the same density.

With neutrons, nuclei of negative scattering length get a second density of their own (the
two-channel method), and the map is the difference of both.
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, lcm

import numpy as np

from .commensurate import superstructure, supercell_indices
from .fourier import MAX_POINTS, UNITS, Map, without_dispersion

GRID = 0.1                           # Angstrom
PRIORS = ("flat", "atoms")
FAINT = 1e-9                         # of the mean density: the reference is nowhere lower


def grid_for(structure, step, order=0):
    """Points along each axis, `step` Angstrom apart at most, that the symmetry maps on each
    other; `order` is that of the highest satellites."""
    group, dim = structure.group, 3 + (structure.group.d if order else 0)
    least = [int(np.ceil(v / step - 1e-9)) for v in structure.cell.lengths]
    least += [max(16, 8 * order)] * (dim - 3)
    divisor, same = [2] * dim, {i: {i} for i in range(dim)}
    for op in group.operations:
        for i in range(dim):
            divisor[i] = lcm(divisor[i], Fraction(float(op.v[i])).limit_denominator(24).denominator)
            for j in np.flatnonzero(op.R[i, :dim]):
                if (i < 3) == (j < 3) and i != j:
                    joined = same[i] | same[j]
                    for k in joined:
                        same[k] = joined
    out = []
    for i in range(dim):
        n, d = max(least[k] for k in same[i]), lcm(*(divisor[k] for k in same[i]))
        n = d * int(np.ceil(n / d))
        while _rough(n):
            n += d
        out.append(n)
    if np.prod(out, dtype=float) > MAX_POINTS / 4:
        raise ValueError(f"the density would have {'x'.join(map(str, out))} points; give a "
                         "coarser --grid")
    return tuple(out)


def _rough(n):
    """Whether n has a prime factor above 7, for which Fourier transforms are slow."""
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n > 1


class Observed:
    """The independent structure factors of a map with their uncertainties, and the reflections
    equivalent to each: `H` (n, dim), `F`, `sigma`; and one row for each different equivalent
    `K`, not both of a Friedel pair, with the number `of` its reflection: F(K) = turn F, or its
    conjugate where `flip`."""

    def __init__(self, structure, amplitudes, stol=None):
        A, group = amplitudes, structure.group
        if A.sigma is None:
            raise ValueError("maximum entropy needs the uncertainties of the structure factors")
        s = structure.cell.stol(group.scattering(A.H))
        use = (s > 1e-9) & ~group.absent(A.H) & np.isfinite(A.sigma) & (A.sigma > 0)
        if stol:
            use &= s <= stol
        if not use.any():
            raise ValueError("no reflections for the map")
        H, sigma = A.H[use].astype(int), A.sigma[use]
        F0 = without_dispersion(structure, H)
        size = abs(F0)
        F = F0 + (A.Fo - A.Fc)[use] * np.divide(F0, size, out=np.zeros_like(F0), where=size > 1e-9)
        rotations = {op.R.tobytes(): op for op in group.operations}.values()
        K = np.stack([H @ op.R for op in rotations])
        turn = np.stack([np.exp(-2j * np.pi * (H @ op.v)) for op in rotations])
        base = 2 * int(abs(K).max()) + 3
        key = K @ np.array([base**k for k in range(K.shape[2])][::-1], dtype=np.int64)
        flip = key < 0
        key = abs(key)
        best = key.argmax(axis=0)
        row = np.arange(len(H))
        # everything on the equivalent with the highest key
        F = F * turn[best, row]
        F = np.where(flip[best, row], F.conj(), F)
        _, first, back = np.unique(key[best, row], return_index=True, return_inverse=True)
        weight = 1 / sigma**2
        total = np.bincount(back, weight)
        self.F = (np.bincount(back, weight * F.real) + 1j * np.bincount(back, weight * F.imag)) / total
        self.sigma = 1 / np.sqrt(total)
        H = K[best, row][first] * np.where(flip[best, row][first], -1, 1)[:, None]
        self.H = H
        K = np.vstack([H @ op.R for op in rotations])
        turn = np.concatenate([np.exp(-2j * np.pi * (H @ op.v)) for op in rotations])
        of = np.tile(np.arange(len(H)), len(rotations))
        key = K @ np.array([base**k for k in range(K.shape[1])][::-1], dtype=np.int64)
        flip = key < 0
        K[flip], turn[flip] = -K[flip], turn[flip].conj()
        _, first = np.unique(abs(key), return_index=True)
        self.K, self.of, self.turn, self.flip = K[first], of[first], turn[first], flip[first]
        self.count = np.bincount(self.of, minlength=len(H))      # Friedel pairs
        self.stol = structure.cell.stol(group.scattering(H))

    def spread(self, a):
        """Values of the independent reflections, on all rows of K."""
        a = a[self.of]
        return self.turn * np.where(self.flip, a.conj(), a)

    def gather(self, f):
        """The transpose: the mean over the equivalents of each reflection."""
        f = self.turn.conj() * f
        f = np.where(self.flip, f.conj(), f)
        return (np.bincount(self.of, f.real) + 1j * np.bincount(self.of, f.imag)) / self.count


class Grid:
    """Sums over a grid and their Fourier coefficients at the rows K."""

    def __init__(self, shape, K):
        self.shape = shape
        n = np.array(shape)
        K = K[:, :len(shape)]
        if not (2 * abs(K) < n).all():
            raise ValueError(f"a grid of {'x'.join(map(str, shape))} points is too coarse for "
                             "the reflections")
        self.half = (*shape[:-1], shape[-1] // 2 + 1)
        # irfftn sums exp(+2 pi i k.x) over both signs of k, and holds only the last k >= 0
        self.places = []
        for sign in (1, -1):
            inside = sign * K[:, -1] >= 0
            self.places.append((np.ravel_multi_index(((sign * K[inside]) % n).T, self.half), inside))

    def field(self, c):
        """Re sum over K and -K of c exp(-2 pi i K.x)."""
        import scipy.fft
        a = np.zeros(int(np.prod(self.half)), complex)
        for (place, inside), value in zip(self.places, (c.conj(), c)):
            a[place] = value[inside]
        return scipy.fft.irfftn(a.reshape(self.half), self.shape, overwrite_x=True, workers=-1) \
            * np.prod(self.shape, dtype=float)

    def coefficients(self, p):
        """sum over the grid of p exp(+2 pi i K.x)."""
        import scipy.fft
        a = scipy.fft.rfftn(p, workers=-1).ravel()
        out = np.empty(len(self.places[0][1]), complex)
        for (place, inside), turn in zip(self.places, (np.conj, np.asarray)):
            out[inside] = turn(a[place])
        return out


class Entropy(Map):
    """The maximum-entropy density of a structure's measured reflections, as a map.

    If no density comes near `aim`, `reached` is False, and the density is the last before
    further steps stopped paying. `chi2` is sum |Fo - F|^2/sigma^2 / N, `F` the structure factors of the density for the
    reflections `seen.H`, and `entropy` its S. With `weighting` n, the deviations count
    as (sin theta/lambda)^-n in the condition, which spreads them more evenly over the reflections.
    """

    def __init__(self, structure, amplitudes, step=GRID, prior="flat", aim=1.0, stol=None,
                 weighting=0.0, progress=None):
        if prior not in PRIORS:
            raise ValueError(f"unknown reference density '{prior}' ({', '.join(PRIORS)})")
        if not aim > 0:
            raise ValueError("--aim must be positive")
        if structure.group.commensurate:             # the density of the supercell
            A, period = amplitudes, structure.group.period
            amplitudes = type(A)(supercell_indices(structure, A.H), A.Fo * period, A.Fc * period,
                                 A.weight, None if A.sigma is None else A.sigma * period)
            structure = superstructure(structure)
        self.structure, self.kind, self.unit = structure, "entropy", UNITS[structure.radiation]
        self.seen = seen = Observed(structure, amplitudes, stol)
        self.stol = float(seen.stol.max())
        self.aim, self.prior = aim, prior
        self.superspace = bool(seen.H[:, 3:].any())
        self.shape_ = grid_for(structure, step, int(abs(seen.H[:, 3:]).max()))
        self.grid_ = Grid(self.shape_, seen.K)
        self.content = self._content()
        self.reference = [self._reference(sign, total) for sign, total in self.content]
        weight = seen.stol ** -float(weighting)
        self.weight_ = weight / weight.mean()
        self._solve(progress)

    def _content(self):
        """[(sign, what the cell holds of it)]: electrons, or scattering lengths of each sign."""
        zero = np.zeros((1, self.structure.group.dimension), int)
        parts = {1: 0.0, -1: 0.0}
        for i in range(len(self.structure.atoms)):
            f = without_dispersion(self.structure, zero, only=[i])[0].real
            parts[1 if f >= 0 else -1] += f
        return [(sign, abs(total)) for sign, total in parts.items() if abs(total) > 1e-9]

    # The reference -----------------------------------------------------------------------
    def _reference(self, sign, total):
        """ln tau on the grid."""
        points = np.prod(self.shape_, dtype=float)
        if self.prior == "flat":
            return np.full(self.shape_, -np.log(points))
        st, group = self.structure, self.structure.group
        zero = np.zeros((1, group.dimension), int)
        chosen = [i for i in range(len(st.atoms))
                  if sign * without_dispersion(st, zero, only=[i])[0].real > 0]
        # all indices that the grid holds, as far as the thermal motion leaves anything
        n = np.array(self.shape_)
        axes = [np.arange(-m, m + 1) for m in (n - 1) // 2]
        axes[-1] = axes[-1][axes[-1] >= 0]
        H = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(n))
        H = np.pad(H, ((0, 0), (0, group.dimension - len(n))))
        s = st.cell.stol(group.scattering(H))
        U = min(0.5 * min(a.U[:3 if len(a.U) > 1 else 1]) for a in st.atoms)
        reach = np.sqrt(np.log(1e6) / (8 * np.pi**2 * max(U, 1e-3)))
        H = H[s <= min(reach, (n[:3] / 4 / st.cell.lengths).min())]
        a = np.zeros(self.grid_.half, complex)
        for k in range(0, len(H), 20000):
            part = H[k:k + 20000]
            a[tuple((part[:, :len(n)] % n).T)] = sign * without_dispersion(
                st, part, spherical=True, only=chosen).conj()
        import scipy.fft
        tau = scipy.fft.irfftn(a, self.shape_, workers=-1)          # sums to F(000)
        tau = np.maximum(tau / total, FAINT / points)
        return np.log(tau / tau.sum())

    # The solution --------------------------------------------------------------------------
    def _state(self, a):
        """ln Z of each channel, the densities p of each, and their joint F over F(000)."""
        u = self.grid_.field(self.seen.spread(a))
        logs, parts, f = [], [], 0.0
        for (sign, share), tau in zip(self.shares, self.reference):
            v = tau + sign * u
            top = v.max()
            p = np.exp(v - top)
            z = p.sum()
            logs.append(share * (np.log(z) + top))
            parts.append(p / z)
            f = f + sign * share * parts[-1]
        return sum(logs), parts, self.seen.gather(self.grid_.coefficients(f))

    def _solve(self, progress):
        from scipy.optimize import minimize
        seen = self.seen
        total = sum(q for _, q in self.content)
        self.shares = [(sign, q / total) for sign, q in self.content]
        fo = seen.F / total
        # u = sum over all equivalents of Re(a exp) = 2 m Re(a exp) for m Friedel pairs
        m = 2.0 * seen.count
        var = seen.sigma**2 / total**2 / self.weight_
        n = len(fo)

        def misfit(f):
            return float((abs(fo - f) ** 2 / var).sum() / n)

        def solve(a, lam):
            scale = 1 / np.sqrt(m / 2 + m**2 * var / lam)

            def dual(x):
                b = scale * (x[:n] + 1j * x[n:])
                logs, _, f = self._state(b)
                value = logs - (m * (b.conj() * fo).real).sum() \
                    + (m**2 * var * abs(b) ** 2).sum() / (2 * lam)
                g = scale * (m * (f - fo) + m**2 * var * b / lam)
                return value, np.r_[g.real, g.imag]
            x = a / scale
            r = minimize(dual, np.r_[x.real, x.imag], jac=True, method="L-BFGS-B",
                         options={"maxiter": 3000, "maxfun": 4000, "maxcor": 30, "ftol": 1e-15,
                                  "gtol": 1e-8})
            a = scale * (r.x[:n] + 1j * r.x[n:])
            _, parts, f = self._state(a)
            return a, parts, f, misfit(f)

        a = np.zeros(n, complex)
        _, parts, f = self._state(a)
        chi2, tried = misfit(f), []
        lam = 0.1 / max(abs(fo - f) / (m * var)) if chi2 > self.aim else 0.0
        a = lam * (fo - f) / (m * var)
        self.reached = chi2 <= self.aim              # by the reference alone
        while not self.reached and len(tried) < 60:
            a, parts, f, chi2 = solve(a, lam)
            tried.append((np.log(lam), np.log(chi2), a))
            if progress:
                progress(len(tried), chi2)
            if abs(chi2 / self.aim - 1) < 0.003:
                self.reached = True
                break
            below = [t for t in tried if t[1] < np.log(self.aim)]
            above = [t for t in tried if t[1] >= np.log(self.aim)]
            if below:                                # between the two nearest
                (x1, y1, a1), (x0, y0, a0) = min(below, key=lambda t: t[0]), \
                    max(above, key=lambda t: t[0], default=(lam, chi2, a))
                part = float(np.clip((y0 - np.log(self.aim)) / (y0 - y1), 0.05, 0.95))
                lam, a = np.exp(x0 + part * (x1 - x0)), a0 + part * (a1 - a0)
            else:
                drop = -np.diff([t[1] for t in above])
                if len(drop) and drop[-1] < 0.3 < 0.5 < drop.max() and chi2 > 1.5 * self.aim \
                        or len(drop) > 12 and drop[-6:].sum() < 0.05:
                    # little is left to gain, and the density would be torn apart for it
                    lam, a = np.exp(above[-2][0]), above[-2][2]
                    _, parts, f = self._state(a)
                    chi2 = misfit(f)
                    break
                lam *= 4
        self.multipliers, self.lam, self.chi2 = a, lam, chi2
        self.F = f * total
        volume = self.structure.cell.volume
        points = np.prod(self.shape_, dtype=float)
        self.channels = [(sign, q * points / volume * p) for (sign, q), p in zip(self.content, parts)]
        self.rho = sum(sign * p for sign, p in self.channels)
        self.entropy = -sum(share * float((p * (np.log(np.maximum(p, 1e-300)) - tau)).sum())
                            for (_, share), p, tau in zip(self.shares, parts, self.reference))
        self._splines = None

    # As a map --------------------------------------------------------------------------------
    @property
    def rms(self):
        return float(self.rho.std())

    def shape(self, step=None):
        return self.shape_

    def grid(self, shape):
        if tuple(shape) != self.shape_:
            raise ValueError("a maximum-entropy density has the grid that it was made on")
        return self.rho

    def at(self, X, derivatives=False):
        """Between the grid points: cubic splines of the logarithm."""
        from scipy.ndimage import map_coordinates, spline_filter
        if self._splines is None:
            self._splines = [(sign, spline_filter(np.log(np.maximum(p, 1e-30)), 3, mode="grid-wrap"))
                             for sign, p in self.channels]
        X = np.atleast_2d(np.asarray(X, float))
        dim, n = len(self.shape_), np.array(self.shape_)
        full = np.pad(X, ((0, 0), (0, max(0, dim - X.shape[1]))))

        def value(X):
            places = ((X[..., :dim] % 1) * n).reshape(-1, dim).T
            return sum(sign * np.exp(map_coordinates(s, places, order=3, mode="grid-wrap",
                                                     prefilter=False))
                       for sign, s in self._splines).reshape(X.shape[:-1])
        if not derivatives:
            return value(full)
        # differences over a tenth of the distance between the points
        size = full.shape[1]
        h = np.zeros(size)
        h[:dim] = 0.1 / n
        steps = np.diag(h)
        here = value(full)
        plus, minus = (value(full[:, None] + sign * steps) for sign in (1, -1))
        gradient, hessian = np.zeros((len(X), size)), np.zeros((len(X), size, size))
        gradient[:, :dim] = (plus - minus)[:, :dim] / (2 * h[:dim])
        for i in range(dim):
            hessian[:, i, i] = (plus[:, i] + minus[:, i] - 2 * here) / h[i] ** 2
            for j in range(i):
                corners = [value(full + p * steps[i] + q * steps[j]) for p, q in
                           ((1, 1), (-1, -1), (1, -1), (-1, 1))]
                hessian[:, i, j] = hessian[:, j, i] = (corners[0] + corners[1] - corners[2]
                                                       - corners[3]) / (4 * h[i] * h[j])
        return here, gradient, hessian

    def _full(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return np.pad(X, ((0, 0), (0, max(0, self.structure.group.dimension - X.shape[1]))))

    def section(self, origin, first, second, a, b):
        origin, first, second = (self._full(v)[0] for v in (origin, first, second))
        a, b = np.asarray(a, float), np.asarray(b, float)
        X = origin + a[:, None, None] * first + b[None, :, None] * second
        return self.at(X.reshape(-1, X.shape[-1])).reshape(len(a), len(b))

    def physical(self, shape, t=0.0):
        if not self.superspace:
            return np.pad(self.rho, [(0, 1)] * 3, mode="wrap")
        axes = [np.arange(n + 1) / n for n in shape[:3]]
        X = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        q = self.structure.group.vectors
        X = np.hstack([X, X @ q.T + np.zeros(len(q)) + t])
        return self.at(X).reshape([len(v) for v in axes])


# A file for BayMEM ---------------------------------------------------------------------------
def write_baymem(path, structure, amplitudes, title, step=GRID, stol=None, weighting=0.0, aim=1.0):
    """The same task as an input file of the program BayMEM."""
    if structure.group.commensurate:
        raise ValueError("a BayMEM file is not written for a commensurate structure")
    seen = Observed(structure, amplitudes, stol)
    group = structure.group
    shape = grid_for(structure, step, int(abs(seen.H[:, 3:]).max()))
    dim = len(shape)
    origin = np.zeros((1, group.dimension), int)
    parts = [without_dispersion(structure, origin, only=[i])[0].real
             for i in range(len(structure.atoms))]
    identity = np.eye(group.dimension, dtype=int)
    centers = [op.v[:dim] % 1 for op in group.operations if (op.R == identity).all()]
    centers = [v for v in centers if np.minimum(v, 1 - v).max() > 1e-6]
    inverted = [op.v[:dim] % 1 for op in group.operations
                if (op.R == -identity)[:dim, :dim].all()]
    at_origin = any(np.minimum(v, 1 - v).max() < 1e-6 for v in inverted)
    base = str(path).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    rows = [f"title {title}"[:132], f"outputfile {base}.m81", "outputformat jana",
            f"dimension {dim}", "realdimension 3",
            "cell " + " ".join(f"{v:.5f}" for v in structure.cell.parameters)]
    if dim > 3:
        rows += ["qvectors", *("  " + " ".join(f"{v:.6f}" for v in q) for q in group.vectors),
                 "endqvectors"]
    rows += ["voxel " + " ".join(map(str, shape)), f"centro {'yes' if at_origin else 'no'}"]
    if centers:
        rows += ["centers", *("  " + " ".join(f"{v:.6f}" for v in c) for c in centers),
                 "endcenters"]
    rows += ["symmetry"]
    done = set()
    for op in group.operations:
        if op.R.tobytes() not in done:
            done.add(op.R.tobytes())
            rows.append("  " + " ".join(str(op).split(",")[:dim]))
    rows += ["endsymmetry", f"algorithm S-S AUTO {aim:g}", "initialdensity flat"]
    if min(parts) < 0:
        rows.append("2channel yes")
    if weighting:
        if not float(weighting).is_integer():
            raise ValueError("BayMEM takes a whole number for --weighting")
        rows.append(f"conweight H{weighting:g}")
    rows += [f"electrons {sum(parts):.4f}", "fbegin"]
    for k in np.argsort(seen.stol, kind="stable"):
        rows.append(" ".join(f"{h:4d}" for h in seen.H[k][:dim])
                    + f" {seen.F[k].real:13.5f} {seen.F[k].imag:13.5f} {seen.sigma[k]:11.5f}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows + ["endf", ""]))
    return shape, len(seen.F)
