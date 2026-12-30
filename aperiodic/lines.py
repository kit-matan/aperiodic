"""Single lines of a powder pattern: found, and fitted without a cell.

    y(x) = background(x) + sum_i area_i sum_lambda w_lambda profile(x - x_i(lambda))

x_i is where the strongest wavelength puts the line in the pattern as it was measured: a zero
shift is not taken off. The widths and the asymmetry follow from the terms of the profile (U, V,
W, X, Y, SHL; alpha0 to gam2 for time of flight), which can be refined with the lines, or a line
has its own.

Parameter names: 'line3.x', 'line3.area' and, if it has its own widths, 'line3.G' and 'line3.L'
(FWHMs in the units of x), for time of flight also 'line3.alpha' and 'line3.beta'; beside them
those of the profile and the background of the pattern.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch

import numpy as np

from .kernels import normal_equations, times
from .pattern import InPattern, Pattern, TofPattern
from .profile import (peak_ranges, profile_matrices, pseudo_voigt_parameters, tof_matrices,
                      tof_ranges)
from .refine import LeastSquares

DEG = 180 / np.pi
NARROWEST = 0.3                  # times the step: a line cannot be narrower
AROUND = 3.0                     # widths on both sides in which a line is looked for
NEAR = 2.5                       # widths within which one line is on the shoulder of another


@dataclass
class Line:
    x: float
    area: float = 0.0
    own: dict = field(default_factory=dict)         # widths that do not follow the profile

    @classmethod
    def of(cls, row, tof):
        row = {k: float(v) for k, v in row.items()}
        widths = ("alpha", "beta", "G", "L") if tof else ("G", "L")
        if "x" not in row or set(row) - {"x", "area", *widths}:
            raise ValueError(f"lines: each has x, area and perhaps {', '.join(widths)}")
        return cls(row.pop("x"), row.pop("area", 0.0), {k: row[k] for k in widths if k in row})

    def row(self):
        return {"x": float(f"{self.x:.9g}"), "area": float(f"{self.area:.8g}"),
                **{k: float(f"{v:.8g}") for k, v in self.own.items()}}


@dataclass
class LineResult:
    Rwp: float
    Rexp: float
    goof: float
    n_data: int
    n_parameters: int
    cycles: int
    converged: bool
    values: dict
    esds: dict
    singular: list
    history: list
    at_bounds: dict = field(default_factory=dict)
    restraints: tuple = ()
    by_square: dict = field(default_factory=dict)


class LineFit(LeastSquares):
    """The fit of the lines of one pattern. `free` lists what to refine, as names or patterns."""

    headline = ("Rwp", "goof")
    FREE = ("b[0-9]*", "*.x", "*.area")

    def __init__(self, pattern, lines=(), free=None):
        self.pat = pattern
        self.tof = isinstance(pattern, TofPattern)
        self.lines = [v if isinstance(v, Line) else Line.of(v, self.tof) for v in lines]
        self.free = list(free or self.FREE)
        self.y, self.sigma = pattern.y, pattern.sigma
        self.hold, self.reach = False, {}
        if pattern.auto_background:
            pattern.start_background()
        self._bound()

    def _bound(self):
        """No line can be narrower than the steps, or have a negative width; nor can the opening
        be negative that makes lines asymmetric."""
        least = NARROWEST * np.median(np.diff(self.pat.x))
        names = self.names
        self.bounds = [(k, *ends) for k, ends in self.natural_bounds().items()]
        self.at_bound = ()
        for i, line in enumerate(self.lines, 1):
            for k in line.own:
                low = {"G": least, "L": 0.0}.get(k, 1e-6)
                line.own[k] = max(line.own[k], low)
                self.bounds.append((names.index(f"line{i}.{k}"), low, np.inf))

    # Parameters -----------------------------------------------------------------------
    @property
    def names(self):
        return [*self.pat.profile, *self._ratios(), *self.pat._background_parameters(),
                *(f"line{i}.{k}" for i, v in enumerate(self.lines, 1)
                  for k in ("x", "area", *v.own))]

    def get(self):
        return np.array([*self.pat.profile.values(), *(self.pat.ratio if self._ratios() else ()),
                         *self.pat._background_parameters().values(),
                         *(u for v in self.lines for u in (v.x, v.area, *v.own.values()))], float)

    def _assign(self, p):
        p = p.tolist()
        shape, behind = list(self.pat.profile), list(self.pat._background_parameters())
        self.pat.profile = dict(zip(shape, p))
        if self._ratios():
            self.pat.ratio = tuple(p[len(shape):len(shape) + len(self.pat.ratio)])
            shape += self._ratios()
        n = len(shape) + len(behind)
        self.pat._assign_background(dict(zip(behind, p[len(shape):n])))
        for line in self.lines:
            line.x, line.area = p[n:n + 2]
            line.own = dict(zip(line.own, p[n + 2:]))
            n += 2 + len(line.own)

    def _ratios(self):
        return [] if self.tof else self.pat.ratio_names()

    def relations(self):
        return [np.zeros((0, len(self.names)))]

    def fixed(self, rows=None):
        free = {k for pattern in self.free for k in self.matching(pattern, "free")
                if self.lines or not pattern.startswith("*.")}
        return [k for k in range(len(self.names)) if k not in free]

    def matching(self, pattern, what="fix"):
        if not self.lines and pattern.startswith(("*.", "line")):
            return []
        return super().matching(pattern, what)

    # The pattern ----------------------------------------------------------------------
    def _shape(self, x, which=0, check=True):
        """Position, two further numbers of the shape, and the widths G and L that the profile
        gives to lines at x: for angles (position, 2theta, None, G, L), for time of flight
        (position, alpha, beta, G, L)."""
        pat = self.pat
        if self.tof:
            alpha, beta, variance, L = pat.shape(pat._d(x), InPattern(), check)
            return x, alpha, beta, np.sqrt(8 * np.log(2) * np.maximum(variance, 1e-12)), L
        wave = pat.wavelength[which]
        s = np.sin((x - pat.zero) / 2 / DEG) * wave / pat.wavelength[0]
        theta = np.arcsin(np.clip(s, -1, 1))
        position = x + 2 * DEG * theta - (x - pat.zero) if which else x
        c, tan, cos = pat.profile, np.tan(theta), np.cos(theta)
        G2 = c["U"] * tan**2 + c["V"] * tan + c["W"]
        L = c["X"] / cos + c["Y"] * tan + c.get("Z", 0.0) + np.zeros(len(x))
        if pat.line_width:
            L = L + 2e-3 * DEG * pat.line_width[which] / wave * tan
        if check and (G2 < 0).any():
            raise ValueError("the Gaussian width squared U tan^2 + V tan + W is negative at "
                             f"2theta = {x[np.argmin(G2)]:.2f}")
        if check and (L < 0).any():
            raise ValueError(f"the Lorentzian width is negative at 2theta = {x[np.argmin(L)]:.2f}")
        return position, 2 * DEG * theta, None, np.sqrt(np.maximum(G2, 1e-10)), L

    def _all_shapes(self, which, check=True):
        x = np.array([v.x for v in self.lines])
        given = [np.array(v) if v is not None else None for v in self._shape(x, which, check)]
        h = 1e-5 * np.maximum(abs(x), 1e-3)
        ends = self._shape(x + h, which, False), self._shape(x - h, which, False)
        slopes = [None if a is None else (a - b) / (2 * h) for a, b in zip(*ends)]
        for k, name in ((1, "alpha"), (2, "beta"), (3, "G"), (4, "L")):
            for i, v in enumerate(self.lines):
                if name in v.own:
                    given[k][i], slopes[k][i] = v.own[name], 0.0
        return given, slopes

    def matrices(self, which, given, derivatives, optics=None, reach=None):
        position, a, b, G, L = given
        pat = self.pat
        width = pseudo_voigt_parameters(G, L)[0]
        if self.tof:
            reach = reach or tof_ranges(pat.x, position, a, b, width, pat.window,
                                        mirrored=pat.gsas_shape)
            return tof_matrices(pat.x, position, a, b, G, L, reach, derivatives,
                                pat.gsas_shape), reach
        optics = pat.aberrations() if optics is None else optics
        reach = reach or peak_ranges(pat.x, position, a, width, optics, pat.window)
        skew = [pat.profile[k] for k in pat.SKEW] if pat.SKEW[0] in pat.profile else None
        return profile_matrices(pat.x, position, a, G, L, optics, reach, derivatives, skew), reach

    def calculate(self, derivatives=False):
        pat, names = self.pat, self.names
        y = pat.background_curve()
        J = np.zeros((len(y), len(names)), order="F") if derivatives else None
        if derivatives:
            for name, column in pat.background_columns().items():
                J[:, names.index(name)] = column
        self.parts = []
        if not self.lines:
            return y, J
        area = np.array([v.area for v in self.lines])
        n = len(names) - sum(2 + len(v.own) for v in self.lines)
        first = n + np.cumsum([0] + [2 + len(v.own) for v in self.lines])[:-1]
        waves = 1 if self.tof else len(pat.wavelength)
        for which in range(waves):
            share = (1.0, *(() if self.tof else pat.ratio))[which]
            given, slopes = self._all_shapes(which)
            mats, reach = self.matrices(which, given, derivatives,
                                        reach=self.reach.get(which) if self.hold else None)
            self.reach[which] = reach
            P = mats[0] if derivatives else mats
            self.parts.append((share, P))
            I = share * area
            y = y + times(P, I)
            if not derivatives:
                continue
            if self.tof:
                _, dpos, da, db, dG, dL = mats
            else:
                (_, dpos, dG, dL, da, *skewed), db = mats, None
            moved = [(dpos, slopes[0]), (da, slopes[1]), (db, slopes[2]), (dG, slopes[3]),
                     (dL, slopes[4])]
            along = sum(m.toarray() * (I * s) for m, s in moved if m is not None)
            J[:, first] += along
            J[:, first + 1] += share * P.toarray()
            for i, v in enumerate(self.lines):
                for k, name in enumerate(v.own, 2):
                    m = {"alpha": da, "beta": db, "G": dG, "L": dL}[name]
                    J[:, first[i] + k] += I[i] * m[:, [i]].toarray()[:, 0]
            if which and not self.tof:
                J[:, names.index(self._ratios()[which - 1])] += times(P, area)
            free = {name for name, on in zip(names, self.active) if on}
            for m, own, name, value in self._terms(which, given, mats):
                if name in free:
                    use = np.array([own not in v.own for v in self.lines])
                    J[:, names.index(name)] += times(m, I * value * use)
            if self.tof:
                continue
            for name, column in zip(pat.SKEW, skewed):
                J[:, names.index(name)] += times(column, I)
            for name, values, options in pat.trials():
                if name in free:
                    up, down = (self.matrices(which, given, False, v, None)[0] for v in options)
                    J[:, names.index(name)] += times(up, I / (values[0] - values[1])) \
                        - times(down, I / (values[0] - values[1]))
        return y, J

    def _terms(self, which, given, mats):
        """(matrix, the width it is about, term of the profile, derivative of the width by it)."""
        if self.tof:
            d = self.pat._d(given[0])
            _, _, da, db, dG, dL = mats
            wide = 4 * np.log(2) / given[3]
            return [(da, "alpha", "alpha0", 1.0), (da, "alpha", "alpha1", 1 / d),
                    (db, "beta", "beta0", 1.0), (db, "beta", "beta1", d**-4),
                    (db, "beta", "betaq", d**-2),
                    *((dG, "G", k, wide * v) for k, v in (
                        ("sig0", 1.0), ("sig1", d**2), ("sig2", d**4), ("sigq", 1 / d),
                        ("sigd", d**-2))),
                    (dL, "L", "gam0", 1.0), (dL, "L", "gam1", d), (dL, "L", "gam2", d**2)]
        tan, cos = np.tan(given[1] / 2 / DEG), np.cos(given[1] / 2 / DEG)
        dG, dL = mats[2:4]
        return [*((dG, "G", k, v / (2 * given[3])) for k, v in (
                    ("U", tan**2), ("V", tan), ("W", 1.0))),
                (dL, "L", "X", 1 / cos), (dL, "L", "Y", tan), (dL, "L", "Z", 1.0)]

    def spacing(self, x):
        """d of lines at x, without the zero shift and the displacement of the sample."""
        x, pat = np.asarray(x, float), self.pat
        if self.tof:
            return pat._d(x)
        return pat.wavelength[0] / (2 * np.sin(self.angle(x) / 2 / DEG))

    def angle(self, x):
        """2theta as it would be without the zero shift and the displacement of the sample."""
        from .calibration import position
        x, pat = np.asarray(x, float), self.pat
        out = x - pat.zero
        for _ in range(3 if pat.displacement or pat.transparency or pat.offset else 0):
            d = pat.wavelength[0] / (2 * np.sin(out / 2 / DEG))
            out = out + x - position(pat, d)
        return out

    # Least squares --------------------------------------------------------------------
    @property
    def patterns(self):
        return [self.pat]

    def _weights(self, yc):
        return 1 / self.sigma**2

    def trial(self):
        self.hold = True
        try:
            return self.calculate()[0]
        finally:
            self.hold = False

    def statistics(self, yc, n_parameters=0):
        w = 1 / self.sigma**2
        chi2 = float((w * (self.y - yc) ** 2).sum())
        total, dof = float((w * self.y**2).sum()), max(len(self.y) - n_parameters, 1)
        return {"Rwp": np.sqrt(chi2 / total), "Rexp": np.sqrt(dof / total),
                "goof": np.sqrt(chi2 / dof), "chi2": chi2}

    def refine(self, cycles=30, tolerance=0.01, damping=1e-3):
        self.at_bound = ()
        return self._result(*self._least_squares(cycles, tolerance, damping))

    def approach(self, cycles=10):
        """First fits with some of the terms of the profile, where all are free: from a poor start
        a fit of them all goes astray. Not for time of flight."""
        if self.tof:
            return
        free = self.free
        for first in (("W", "Y"), ("U", "V", "W", "X", "Y", "Z")):
            some = [k for k in free if k in first or k not in self.pat.profile]
            if len(some) < len(free) and set(some) & set(first):
                self.free = some
                self.refine(cycles)
        self.free = free

    def _result(self, yc, D, C, free, cycle, converged, worst, history):
        N = normal_equations(D, self._weights(yc), self.y - yc)[0]
        s = self.statistics(yc, len(free))
        cov, bad = self._covariance(N)
        full = C @ cov @ C.T * self._scale(s["chi2"], len(free))
        self.covariance, self.yc, names = full, yc, self.names
        singular = [[free[k] for k in np.argsort(-abs(v))[:6] if abs(v[k]) > 0.1] for v in bad]
        return LineResult(
            s["Rwp"], s["Rexp"], s["goof"], len(self.y), len(free), cycle,
            converged and not singular, dict(zip(names, self.get().tolist())),
            dict(zip(names, np.sqrt(np.maximum(np.diag(full), 0)).tolist())), singular, history,
            {names[k]: float(self.get()[k]) for k in self.at_bound},
            by_square=dict(self.by_square))

    # Finding them ---------------------------------------------------------------------
    def add(self, x, area=None):
        """One more line, with the area that the pattern leaves over there."""
        given = Line(float(x), 0.0 if area is None else float(area))
        if area is None:
            yc = self.calculate()[0]
            probe = LineFit(self.pat, [Line(float(x), 1.0)])
            P = probe.calculate()[0] - self.pat.background_curve()
            near = P > 0.3 * P.max()
            given.area = float(max((P * (self.y - yc))[near].sum() / (P * P)[near].sum(), 0.0))
        self.lines.append(given)
        self.sort()

    def place(self, positions):
        """Lines at all these positions, one for those closer than half a width, in place of the
        lines so far; with the areas that fit."""
        kept = []
        for x in np.sort(np.asarray(positions, float)):
            if kept and x - kept[-1] < 0.5 * self.width_at(x)[0]:
                kept[-1] = (kept[-1] + x) / 2
            else:
                kept.append(float(x))
        self.lines = [Line(x) for x in kept]
        self.sort()
        free, self.free = self.free, ["b[0-9]*", "*.area"]
        self.refine(3)
        self.free = free

    def own(self, names):
        """Free widths of these kinds for every line, starting from those of the profile."""
        if not self.tof and set(names) & {"alpha", "beta"}:
            raise ValueError("alpha and beta are for time of flight")
        given = dict(zip(("alpha", "beta", "G", "L"), self._all_shapes(0)[0][1:]))
        for i, line in enumerate(self.lines):
            line.own = {**{k: float(given[k][i]) for k in names}, **line.own}
        instead = {"G": ("U", "V", "W", "sig*"), "L": ("X", "Y", "Z", "gam*"),
                   "alpha": ("alpha*",), "beta": ("beta*",)}
        useless = {p for k in names for p in instead[k]}
        self.free = [f for f in self.free if not any(fnmatch(f, p) for p in useless)]
        self.free += [f"line*.{k}" for k in names]
        self._bound()

    def drop(self, x):
        """Take away the line nearest to x."""
        if not self.lines:
            raise ValueError("there is no line to drop")
        k = int(np.argmin([abs(v.x - x) for v in self.lines]))
        self._forget({k})
        return k

    def _forget(self, which):
        self.lines = [v for k, v in enumerate(self.lines) if k not in which]
        self._bound()

    def sort(self):
        self.lines.sort(key=lambda v: v.x)
        self._bound()

    def widths(self):
        """FWHM of the lines of the fit, their own if they have one."""
        return self._fwhm(self._all_shapes(0)[0]) if self.lines else np.zeros(0)

    def width_at(self, x):
        """FWHM of a line at x, by the profile: with the decay for time of flight."""
        return self._fwhm(self._shape(np.atleast_1d(np.asarray(x, float))))

    def _fwhm(self, shape):
        _, a, b, G, L = shape
        width = pseudo_voigt_parameters(G, L)[0]
        if self.tof:
            width = np.sqrt(width**2 + (np.log(2) * (1 / a + 1 / b)) ** 2)
        return width

    def left_over(self, misfit=0.05):
        """How well a line at each point would explain what the lines so far leave: its area over
        its uncertainty, and the area, both beside a constant: a background that bends slowly is
        no line. Where lines stand, `misfit` of their height is allowed for a shape that is not
        quite right."""
        pat = self.pat
        yc = self.calculate()[0]
        net = np.maximum(yc - pat.background_curve(), 0)
        noise = max(1.0, 1.4826 * np.median(abs(self.y - yc) / self.sigma))
        w = 1 / ((noise * self.sigma) ** 2 + (misfit * net) ** 2)
        shape = self._shape(pat.x, 0, False)
        width = self.width_at(pat.x)
        reach = (np.searchsorted(pat.x, pat.x - AROUND * width),
                 np.searchsorted(pat.x, pat.x + AROUND * width))
        if not self.tof:
            reach = (*reach, np.ones(len(pat.x), int))
        P = self.matrices(0, shape, False, None if self.tof else 0.0, reach)[0]
        first, last = reach[:2]
        total, left = (np.r_[0, np.cumsum(v)] for v in (w, w * (self.y - yc)))
        total, left = total[last] - total[first], left[last] - left[first]
        along = P.T @ w
        size = np.maximum(P.multiply(P).T @ w - along**2 / total, 1e-300)
        found = P.T @ (w * (self.y - yc)) - along * left / total
        return found / np.sqrt(size), found / size


def conventional(pattern, first=3.0, last=123.0, count=13, wide=2.0, step=None,
                 free=("U", "V", "W", "Y", "SHL"), height=1e4):
    """The terms of an empirical profile that come nearest to fundamental parameters: isolated
    lines, `height` counts high, are calculated with the emission spectrum and the optics of the
    pattern, each over `wide` degrees, and fitted with U to SHL. The wavelengths are the strongest
    of each group of emission lines, without satellites below 5 %. Returns (fit, result)."""
    if pattern.line_width is None and pattern.instrument is None:
        raise ValueError("this pattern has an empirical profile already; it needs 'emission' or "
                         "'instrument'")
    if count < 2 or not 0 < first - wide / 2 < last + wide / 2 < 180:
        raise ValueError("the lines must lie between 0 and 180 degrees")
    if (last - first) / (count - 1) <= wide:
        raise ValueError("the lines overlap: take fewer, or a smaller range for each")
    at = np.linspace(first, last, count)
    keep = {k: getattr(pattern, k) for k in ("radiation", "polarization", "radius")}
    spectrum = {"emission": pattern.emission} if pattern.line_width is not None else {
        "wavelength": pattern.wavelength, "ratio": pattern.ratio}
    own = {k: v for k, v in pattern.profile.items() if v or k == "W"}

    def exact(step):
        around = np.arange(-round(wide / 2 / step), round(wide / 2 / step) + 1) * step
        x = (at[:, None] + around).ravel()
        given = Pattern(x, np.ones(len(x)), np.ones(len(x)), background=np.zeros(1),
                        instrument=dict(pattern.instrument.terms) if pattern.instrument else None,
                        profile=own, **spectrum, **keep)
        y = LineFit(given, [Line(v, 1.0) for v in at]).calculate()[0].reshape(count, -1)
        top = y.max(1, keepdims=True)
        return x, y / top * height, (y > top / 2).sum(1) * step

    x, y, width = exact(wide / 400)
    if step is None:                              # ten points over half height, in round numbers
        step = 10.0 ** np.floor(np.log10(width.min() / 10))
        step *= max(k for k in (1, 2, 5) if k * step <= width.min() / 10)
        x, y, width = exact(step)
    y, waves = y.ravel(), []
    order = np.argsort(pattern.wavelength)
    shares = np.array([1.0, *pattern.ratio])
    for k in order:                               # [strongest wavelength, its share, the sum]
        lam, share = pattern.wavelength[k], shares[k]
        if waves and lam - waves[-1][3] < 1.5e-3 * lam:
            best = waves[-1]
            best[:2] = max((best[1], best[0]), (share, lam))[::-1]
            best[2:] = best[2] + share, lam
        else:
            waves.append([lam, share, share, lam])
    waves = sorted((v for v in waves if v[2] > 0.05 * shares.sum()), key=lambda v: -v[2])
    out = Pattern(x, y, np.sqrt(np.maximum(y, 1)), wavelength=[v[0] for v in waves],
                  ratio=[v[2] / waves[0][2] for v in waves[1:]], background=np.zeros(1),
                  profile={"W": float(np.median(width)) ** 2 / 2, "Y": float(width.min()) / 2,
                           "SHL": 0.01}, **keep)
    fit = LineFit(out, [Line(v) for v in at], ["*.area"])
    fit.refine(3)
    fit.free = ["*.x", "*.area", "W", *(k for k in ("Y", "SHL") if k in free)]
    fit.refine(20)
    fit.free = ["*.x", "*.area", *free]
    if "SHL" in free:                        # at zero it has no slope, and would never leave it
        out.profile["SHL"] = max(out.profile["SHL"], 0.02)
    result = fit.refine(60)
    if "SHL" in free and out.profile["SHL"] == 0:
        fit.free.remove("SHL")
        result = fit.refine(60)
    return fit, result


def search(fit, least=6.0, faintest=0.002, shoulder=0.1, shape=None, passes=12, say=None,
           limit=200):
    """Find the lines of a pattern and fit them: the strong ones first, then what they leave.

    A line stands out by `least` of its uncertainties, and has at least `faintest` of the height
    of the highest one; close to another, where a shape that is not quite right leaves something
    over too, at least the part `shoulder` of the height of that. `shape` lists the terms of the
    profile to refine with them; as it is, the width that all have and the Lorentzian part. The
    result of the last fit."""
    pat = fit.pat
    kept = fit.free
    shape = shape if shape is not None else [k for k in (
        ("sig1", "gam1") if fit.tof else ("W", "X")) if k in pat.profile]
    result, floor, refused = None, 0.2, []
    for n in range(passes):
        strength, area = fit.left_over()
        width = fit.width_at(pat.x)
        height = area / width
        top = max([v.area / w for v, w in zip(fit.lines, fit.width_at(
            [v.x for v in fit.lines]) if fit.lines else ())] + [height.max()])
        is_top = np.r_[False, (strength[1:-1] > strength[:-2])
                       & (strength[1:-1] >= strength[2:]), False]
        there = np.array([v.x for v in fit.lines])
        tall = np.array([v.area for v in fit.lines]) / (fit.width_at(there) if len(there) else 1)
        new = []
        for k in np.flatnonzero(is_top)[np.argsort(-height[is_top])]:
            if strength[k] < least or height[k] < max(floor, faintest) * top:
                continue
            away = abs(np.array([*there, *(pat.x[j] for j in new)]) - pat.x[k]) / width[k]
            heights = np.array([*tall, *height[new]])
            if (away < 0.75).any() or (height[k] < shoulder * heights[away < NEAR]).any():
                continue
            if any(abs(x - pat.x[k]) < 0.5 * width[k] for x in refused):
                continue
            new.append(k)
        if not new and floor <= faintest:
            break
        floor = 0 if floor <= faintest else max(floor / 8, faintest)
        if not new and result is not None:
            continue
        fit.lines += [Line(float(pat.x[k]), float(area[k])) for k in new]
        if len(fit.lines) > limit:
            raise ValueError(f"more than {limit} lines: narrow the limits or raise --least")
        fit.sort()
        fit.free = [*fit.FREE, *shape] if fit.lines else ["b[0-9]*"]
        fit.quiet = True
        result = fit.refine(20)
        refused += _weed(fit, result, least, faintest, shoulder)
        if say:
            say(n, len(new), len(fit.lines), result)
    fit.free, fit.quiet = kept, False
    return result


def _weed(fit, result, least, faintest, shoulder):
    """Leave out lines that came to nothing, or on top of another; where they were."""
    x = np.array([v.x for v in fit.lines])
    width = fit.width_at(x) if len(x) else x
    height = np.array([v.area for v in fit.lines]) / width
    bad = {k for k, v in enumerate(fit.lines)
           if v.area < 0.5 * least * result.esds[f"line{k + 1}.area"]
           or height[k] < 0.5 * faintest * height.max()
           or not fit.pat.x[0] <= v.x <= fit.pat.x[-1]}
    order = [k for k in np.argsort(-height) if k not in bad]
    kept = []
    for k in order:
        away = [(abs(x[k] - x[j]) / width[k], height[k] / height[j]) for j in kept]
        if any(d < 0.4 or d < NEAR and part < 0.7 * shoulder for d, part in away):
            bad.add(k)
        else:
            kept.append(k)
    if bad:
        fit._forget(bad)
    return [x[k] for k in bad]
