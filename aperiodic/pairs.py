"""The pair distribution function G(r) of a phase: how much more or less often than on average
two atoms are found at the distance r.

    G(r) = E(r) [N / (sum b)^2  sum over pairs of b_i b_j g(r - r_ij) / r_ij  -  4 pi r rho]

for atoms i of one cell and all their neighbours j, with b times the occupancy, N atoms in a cell
and rho of them in a cubic Angstrom. g is a Gaussian whose variance is that of the distance: the
two mean square displacements along it, less for near neighbours, which move together, and more at
long distances through the resolution,

    s^2 = (u_i + u_j) (1 - delta1/r - delta2/r^2 + qbroad^2 r^2) ,

E(r) = exp(-(qdamp r)^2 / 2) times the overlap of a sphere with itself shifted by r, for particles
of one diameter. Then G(r) loses everything beyond qmax, where the measurement ended. (Farrow et
al., J. Phys.: Condens. Matter 19, 335219 (2007); Jeong et al., Phys. Rev. B 67, 104301 (2003).)

`PairPattern` stands beside the patterns of `pattern.py` in a powder refinement, so that G(r) can be
fitted along with diffraction patterns, by the same phases.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .magnetic_pairs import MODES
from .scattering import scattering_factor
from .structure import U_INDEX, u_matrix

NEAREST = 0.5            # Angstrom: atoms nearer than this are alternatives, not a pair
REACH = 5.5              # standard deviations of the Gaussians that are drawn
FINEST = 0.02            # Angstrom: the narrowest Gaussian that the grid must carry
CHUNK = 20000            # pairs handled at a time


def damped(q, qmax, window, width=0.5):
    """The windows that end a Fourier transform more softly than a step at qmax."""
    if window == "lorch":
        return np.sinc(q / qmax)
    if window == "fermi":                    # as the occupation of electrons, but zero at qmax
        return np.clip(np.tanh((qmax - q) / (2 * width)), 0, 1)
    return np.ones(len(q))


@dataclass
class InPairs:
    """What a phase has of its own in each pair distribution function."""
    scale: float | None = None
    delta1: float = 0.0              # A: how the peaks of near neighbours are narrower
    delta2: float = 0.0              # A^2
    sratio: float | None = None      # or: the width of the peaks nearer than rcut, over the others
    rcut: float | None = None
    diameter: float | None = None    # A, of particles that are spheres
    cell: list | bool | None = None  # of this pattern alone; True starts from the phase's
    # of the moments, see `magnetic_pairs.py`
    xi: float | None = None          # A: how far they are ordered; None: everywhere
    xi_axial: float | None = None    # A, along xi_axis; then xi is the length across it
    xi_axis: tuple | None = None     # a direction [u, v, w] in the cell
    xi_side: float | None = None     # A, across xi_axis towards xi_side_axis; then xi is the third
    xi_side_axis: tuple | None = None
    para: float | None = None        # of the scattering of each moment alone; 1 unless given
    mu_eff: dict | None = None       # {ion, element or label: effective moment, Bohr magnetons}
    correlations: object = None      # {distance: m_i.m_j / mu^2} of moments that are not ordered

    # which a phase has in patterns of other kinds
    harmonics = strain = axis = extinction = width_axis = None

    def __post_init__(self):
        self.profile = {}
        if (self.sratio is None) != (self.rcut is None):
            raise ValueError("sratio and rcut go together")
        if self.sratio is not None and not (self.sratio > 0 and self.rcut > 0):
            raise ValueError("sratio and rcut must be positive")
        if self.diameter is not None and not self.diameter > 0:
            raise ValueError("the diameter of the particles must be positive")
        if self.xi_axial is not None and self.xi is None:
            raise ValueError("xi_axial needs xi, the correlation length across the axis")
        if (self.xi_axial is None) != (self.xi_axis is None):
            raise ValueError("xi_axial and xi_axis, the direction [u, v, w] in the cell, go together")
        if (self.xi_side is None) != (self.xi_side_axis is None) or (
                self.xi_side is not None and self.xi_axial is None):
            raise ValueError("xi_side, the correlation length along a second direction, goes together with "
                             "xi_side_axis, xi_axial and xi_axis")
        for k in "xi", "xi_axial", "xi_side":
            v = getattr(self, k)
            if v is not None and not v > 0:
                raise ValueError(f"{k}, a correlation length, must be positive")
        for k in "xi_axis", "xi_side_axis":
            v = getattr(self, k)
            if v is not None and (np.shape(v) != (3,) or not np.any(v)):
                raise ValueError(f"{k} is a direction, such as [0, 0, 1]")
        if isinstance(self.correlations, dict):
            self.correlations = sorted((float(d), float(v)) for d, v in self.correlations.items())

    @property
    def asks(self):
        """Whether anything is given that only moments have."""
        return any(v is not None for v in (self.xi, self.para, self.mu_eff, self.correlations))

    @property
    def correlation_names(self):
        return [f"corr{n}" for n in range(1, 1 + len(self.correlations or ()))]

    def __getattr__(self, name):
        if name.startswith("corr") and name[4:].isdigit():
            return self.correlations[int(name[4:]) - 1][1]
        raise AttributeError(name)

    def put(self, name, value):
        if name in self.correlation_names:
            n = int(name[4:]) - 1
            self.correlations[n] = self.correlations[n][0], value
        else:
            setattr(self, name, value)

    @property
    def names(self):
        return ["scale", "delta1", "delta2", *(["sratio"] if self.sratio is not None else []),
                *(k for k in ("diameter", "xi", "xi_axial", "xi_side", "para") if getattr(self, k) is not None),
                *self.correlation_names]


@dataclass
class PairPattern:
    x: np.ndarray                    # r, Angstrom
    y: np.ndarray                    # G(r), A^-2
    sigma: np.ndarray
    radiation: str = "xray"
    qmax: float | None = None        # 1/A, where the Fourier transform ended; None: nowhere
    qdamp: float = 0.0               # 1/A
    qbroad: float = 0.0
    name: str | None = None
    limits: tuple = (-np.inf, np.inf)
    exclude: tuple = ()
    phases: dict = field(default_factory=dict)
    weight: float = 1.0
    qmin: float | None = None        # 1/A, where the measurement began
    window: str | None = None        # "lorch" or "fermi": what S(Q) - 1 was multiplied with
    window_width: float = 0.5        # 1/A: how softly the window "fermi" ends
    magnetic: object = None          # True, False, "only", "normalised"; None: if there are moments

    axis_name, unit = "r", "A"
    across, upward, signed = "r (Å)", "G(r) (Å⁻²)", True
    nominal, orientation, auto_background = None, None, False

    def __post_init__(self):
        keep = (self.x >= max(self.limits[0], 1e-9)) & (self.x <= self.limits[1])
        for a, b in self.exclude:
            keep &= (self.x < a) | (self.x > b)
        self.x, self.y, self.sigma = (np.asarray(v, float)[keep]
                                      for v in (self.x, self.y, self.sigma))
        if len(self.x) < 2:
            raise ValueError("no data points inside the limits")
        if (np.diff(self.x) <= 0).any():
            raise ValueError("the distances r must increase")
        if (self.sigma <= 0).any():
            raise ValueError("every point needs a positive sigma")
        if not 0 < self.weight < np.inf:
            raise ValueError("the weight of a pattern must be positive")
        if self.radiation not in ("xray", "neutron"):
            raise ValueError("a pair distribution function is measured with xray or neutron")
        if self.qmax is not None and not self.qmax > 0:
            raise ValueError("qmax must be positive")
        if self.qmin is not None and not 0 <= self.qmin < (self.qmax or 0):
            raise ValueError("qmin must be below qmax, and needs it")
        if self.window not in (None, "lorch", "fermi"):
            raise ValueError("window is lorch or fermi, or left out")
        if not self.window_width > 0:
            raise ValueError("window_width must be positive")
        if self.window and self.qmax is None:
            raise ValueError("a window needs qmax")
        if self.magnetic is not None and self.magnetic not in MODES:
            raise ValueError("magnetic is true, false, only or normalised")
        if self.magnetic and self.radiation != "neutron":
            raise ValueError("only neutrons show the magnetic part of G(r)")
        self.phases = {k: v if isinstance(v, InPairs) else InPairs(**(v or {}))
                       for k, v in self.phases.items()}
        self.basis, self.background = np.zeros((len(self.x), 0)), np.zeros(0)
        self._grid()

    def _grid(self):
        """The distances at which the model is calculated, and what then takes away all that is
        beyond qmax: a sum of sine waves. qmax lies half-way between two of them, which makes
        their sum the integral up to qmax."""
        self.forms = None
        if self.qmax is None:
            self.r, self.waves = self.x, None
            return
        self.r, self.q, *self.waves, self.per_q = self._transform(self.qmax)

    def _transform(self, qmax):
        half = np.pi / qmax
        n = int(np.ceil((self.x[-1] + 16 * half + (10 if self.qmin else 0)) / half - 0.5))
        end = (n + 0.5) * half
        points = int(np.ceil(end * (qmax + 6 / FINEST) / (2 * np.pi)))
        r = end / points * np.arange(1, points)
        step = np.pi / end
        q = step * np.arange(1, n + 1)
        weight = 2 / points * np.ones(n)
        if self.qmin:
            weight *= np.clip((q - self.qmin) / step + 0.5, 0, 1)
        if self.window:
            weight *= damped(q, qmax, self.window, self.window_width)
        return r, q, weight * np.sin(np.outer(self.x, q)), np.sin(np.outer(q, r)), points / end

    def magnetic_grid(self):
        """Distances, Q, the matrices from one to the other and back, and what turns Q I(Q) into the
        first. Form factors need the way through Q even where the measurement had no end."""
        from .magnetic_pairs import END
        if self.waves is not None:
            return self.r, self.q, self.waves[1], self.waves[0], self.per_q
        if self.magnetic == "normalised":
            return self.x, None, None, None, None
        if self.forms is None:
            self.forms = self._transform(END)
        r, q, back, forward, per_q = self.forms
        return r, q, forward, back, per_q

    def ended(self, curves):
        """Curves on the grid, as they are at the measured distances without what is beyond qmax."""
        return curves if self.waves is None else self.waves[0] @ (self.waves[1] @ curves)

    # What a refinement asks of any pattern ---------------------------------------------
    def background_curve(self):
        return np.zeros(len(self.x))

    beside = background_curve

    def background_columns(self):
        return {}

    def parameters(self, phases):
        p = {"qdamp": self.qdamp, "qbroad": self.qbroad}
        for ph in phases:
            own = self.phases[ph.name]
            p.update({f"{ph.name}:{k}": getattr(own, k) for k in own.names})
            if own.cell is not None:
                p.update({f"{ph.name}:{k}": v
                          for k, v in zip(("a", "b", "c", "alpha", "beta", "gamma"), own.cell)})
        return p

    def assign(self, p, phases):
        self.qdamp, self.qbroad = p["qdamp"], p["qbroad"]
        for ph in phases:
            own = self.phases[ph.name]
            for k in own.names:
                own.put(k, p[f"{ph.name}:{k}"])
            if own.cell is not None:
                own.cell = [p[f"{ph.name}:{k}"]
                            for k in ("a", "b", "c", "alpha", "beta", "gamma")]

    # The model ---------------------------------------------------------------------------
    def narrowing(self, own, r):
        """What the variance of a distance is multiplied with, its slope by r, and by the
        parameters."""
        f = 1 - own.delta1 / r - own.delta2 / r**2 + (self.qbroad * r) ** 2
        slope = own.delta1 / r**2 + 2 * own.delta2 / r**3 + 2 * self.qbroad**2 * r
        by = {"delta1": -1 / r, "delta2": -1 / r**2, "qbroad": 2 * self.qbroad * r**2}
        if own.sratio is not None:
            near = np.where(r < own.rcut, own.sratio**2, 1.0)
            by = {k: v * near for k, v in by.items()}
            by["sratio"] = np.where(r < own.rcut, 2 * own.sratio * f, 0.0)
            f, slope = f * near, slope * near
        if (f <= 0).any():
            raise ValueError(f"delta1, delta2 leave no width to the distance {r[f.argmin()]:.2f} A")
        return f, slope, by

    def envelope(self, own, r=None):
        """E(r) and its slopes."""
        r = self.r if r is None else r
        damp = np.exp(-(self.qdamp * r) ** 2 / 2)
        whole, slopes = damp, {"qdamp": -self.qdamp * r**2 * damp}
        if own.diameter is not None:
            t = np.minimum(r / own.diameter, 1.0)
            sphere = 1 - 1.5 * t + 0.5 * t**3
            slopes = {"qdamp": slopes["qdamp"] * sphere,
                      "diameter": damp * 1.5 * (t - t**3) / own.diameter}
            whole = damp * sphere
        return whole, slopes

    def curve(self, own, neighbours, wanted=(), cells=()):
        """(G(r) for a scale of 1, {name: its slope}) of a phase. `wanted` are names of the pattern,
        of `own` and of the structure; `cells` yields (name, step, setter) of cell parameters."""
        wanted, whole, sides = set(wanted), self.magnetic in ("only", "normalised"), []
        for name, h, put in cells:
            two = []
            for sign in (1, -1):
                put(sign)
                st = neighbours.structure
                two.append((st.cell.direct.copy(), st.cell.reciprocal_lengths.copy(),
                            np.array(st.group.q, float).copy()))
            put(0)
            sides.append((name, h, two))
        G, columns = (np.zeros(len(self.x)), {}) if whole else \
            self._nuclear(own, neighbours, wanted, sides)
        there = any(a.magnetic for a in neighbours.structure.atoms)
        if self.magnetic is False or self.radiation != "neutron" or not there:
            if whole or own.asks:
                raise ValueError(f"{neighbours.name}: "
                                 + ("the magnetic part of G(r) needs atoms with 'ion' and 'moment'"
                                    if not there else "xi, para, mu_eff and correlations are of the "
                                    "magnetic part of G(r), which is not in this pattern"))
            return G, columns
        from .magnetic_pairs import magnetic_curve
        M, more = magnetic_curve(self, own, neighbours, wanted, sides, neighbours.name)
        s = 1.0 if own.scale is None else own.scale
        for name, column in more.items():
            columns[name] = columns.get(name, 0) + s * column
        if "scale" in wanted:
            columns["scale"] = columns.get("scale", 0) + M
        return G + M, columns

    def _nuclear(self, own, neighbours, wanted, cells):
        keep = [k for k, name in enumerate(neighbours.names) if name in wanted]
        steps = [(name, h, [(D, rec, abs(np.linalg.det(D))) for D, rec, _ in sides])
                 for name, h, sides in cells]
        sloping = bool(wanted or steps)
        reach = self.r[-1] + 1.0
        neighbours.find(reach)
        n = len(self.r)
        total, slopes = np.zeros(n), np.zeros((n, len(keep) + len(steps)))
        widths = {k: np.zeros(n) for k in ("delta1", "delta2", "sratio", "qbroad") if k in wanted}
        for part in neighbours.parts():
            r, msd, w = part.r, part.msd, part.w
            group, first = _alike(r, msd)
            r, msd = r[first], msd[first]
            f, bend, by = self.narrowing(own, r)
            if (msd <= 0).any():
                raise ValueError("the atoms leave no width to the distance "
                                 f"{r[msd.argmin()]:.2f} A: their U must be positive")
            shapes = _gaussians(self.r, r, msd * f, sloping)

            def summed(v):
                """Sums over the pairs that are alike, one row for each kind."""
                if v.ndim == 1:
                    return np.bincount(group, v, len(first))
                return np.stack([np.bincount(group, c, len(first)) for c in v.T], axis=1)
            weight = summed(w)
            if not sloping:
                total += shapes[0] @ weight
                continue
            P, by_r, by_v = shapes
            total += P @ weight
            for name in widths:
                widths[name] += by_v @ (weight * msd * by[name])
            if keep or steps:
                dr, dm, dw = part.slopes(keep, steps)
                dr, dm = summed(w[:, None] * dr), summed(w[:, None] * dm)
                slopes += by_r @ dr + by_v @ ((msd * bend)[:, None] * dr + f[:, None] * dm)
                if dw is not None:
                    slopes[:, :len(keep)] += P @ summed(dw)
        N, B, dN, dB = neighbours.amounts(keep)
        V = neighbours.structure.cell.volume
        inside = N / B**2 * total - 4 * np.pi * N / V * self.r
        E, dE = self.envelope(own)
        out = [E * inside]
        names = []
        if "scale" in wanted:
            names, out = ["scale"], out + [out[0]]
        s = 1.0 if own.scale is None else own.scale
        for name, column in widths.items():
            names.append(name)
            out.append(s * E * N / B**2 * column)
        for name, column in dE.items():
            if name in wanted:
                names.append(name)
                out.append(s * column * inside)
        if keep or steps:
            slopes = N / B**2 * slopes
            m = len(keep)
            slopes[:, :m] += np.outer(total, dN / B**2 - 2 * N * dB / B**3) \
                - 4 * np.pi / V * np.outer(self.r, dN)
            for c, (name, h, ((*_, up), (*_, down))) in enumerate(steps, m):
                slopes[:, c] += 4 * np.pi * N / V**2 * (up - down) / (2 * h) * self.r
            names += [neighbours.names[k] for k in keep] + [name for name, *_ in steps]
            out += list((s * E[:, None] * slopes).T)
        out = self.ended(np.stack(out, axis=1))
        return out[:, 0], dict(zip(names, out[:, 1:].T))


def _alike(r, msd):
    """(the kind of each pair, one pair of each kind): pairs alike in distance and width."""
    a, b = np.round(r, 8), np.round(msd, 10)
    order = np.lexsort((b, a))
    new = np.r_[True, (np.diff(a[order]) != 0) | (np.diff(b[order]) != 0)]
    group = np.empty(len(r), int)
    group[order] = np.cumsum(new) - 1
    return group, order[new]


def _gaussians(x, r, v, slopes):
    """Sparse matrices (points, distances): the Gaussians of variance v about r, over r, and their
    slopes by r and by v."""
    from scipy.sparse import csc_matrix
    half = REACH * np.sqrt(v)
    lo, hi = np.searchsorted(x, r - half), np.searchsorted(x, r + half)
    count = np.maximum(hi - lo, 0)
    ends = np.r_[0, np.cumsum(count)]
    rows = np.arange(ends[-1]) + np.repeat(lo - ends[:-1], count)
    d = x[rows] - np.repeat(r, count)
    over = np.repeat(1 / v, count)
    p = np.exp(-0.5 * d * d * over) * np.repeat(1 / (np.sqrt(2 * np.pi * v) * r), count)

    def matrix(values):
        return csc_matrix((values, rows, ends), shape=(len(x), len(r)))
    if not slopes:
        return matrix(p),
    z = d * over
    return matrix(p), matrix(p * (z - np.repeat(1 / r, count))), matrix(0.5 * p * (z * z - over))


class Neighbours:
    """The atoms around each atom of the asymmetric unit of a structure."""

    def __init__(self, structure, radiation, name="phase"):
        self.structure, self.names, self.name = structure, structure.names, name
        self.moments = None              # what `magnetic_pairs` knows of them
        if structure.subsystems or structure.group.modulated and (
                structure.group.commensurate or any(
                    len(a.disp) or len(a.U_mod) or len(a.occ_mod) or a.crenel is not None
                    for a in structure.atoms)):
            raise ValueError(f"{name}: a pair distribution function needs a structure without "
                             "modulation, but for incommensurate waves of the moments; describe "
                             "it in a larger cell")
        if any(a.shell for a in structure.atoms):
            raise ValueError(f"{name}: a pair distribution function knows no shells; describe "
                             "the molecules by their atoms")
        self.b, self.start, self.images = [], [], []
        at = 0
        for i, a in enumerate(structure.atoms):
            if len(a.anharmonic):
                raise ValueError(f"{name}: the peaks of G(r) are Gaussians, so {a.label} cannot "
                                 "be anharmonic")
            self.b.append(length(a.element, radiation) if a.nuclear else 0.0)
            self.start.append(at)
            at += len(a.names)
            seen = []
            for op in structure.group.operations:
                x = op.R3 @ a.x + op.v[:3]
                if any(np.linalg.norm((x - y - np.round(x - y)) @ structure.cell.direct)
                       < structure.SITE_TOLERANCE for y in seen):
                    continue
                seen.append(x)
                S = structure.image_slopes(i, op)
                self.images.append((i, op, S[4:4 + len(a.U), 4:4 + len(a.U)]))
        self.count = np.bincount([i for i, *_ in self.images], minlength=len(structure.atoms))
        if not any(b * a.occ or a.magnetic for b, a in zip(self.b, structure.atoms)):
            raise ValueError(f"{name}: no atom scatters")

    def amounts(self, keep=()):
        """Atoms in a cell, their scattering lengths, and the slopes of both."""
        occ = np.array([a.occ for a in self.structure.atoms])
        n, b = self.count.astype(float), np.array(self.b)
        dN, dB = np.zeros((2, len(keep)))
        for c, k in enumerate(keep):
            if k in self.start:
                i = self.start.index(k)
                dN[c], dB[c] = n[i], n[i] * b[i]
        return n @ occ, n @ (b * occ), dN, dB

    def find(self, reach):
        """All pairs up to the distance `reach`: atom, image, and the vector in the cell."""
        cell = self.structure.cell
        atoms = self.structure.atoms
        places = np.array([op.R3 @ atoms[i].x + op.v[:3] for i, op, _ in self.images])
        size = np.ceil(reach * cell.reciprocal_lengths + 0.5).astype(int)
        T = np.stack(np.meshgrid(*[np.arange(-s, s + 1) for s in size], indexing="ij"),
                     axis=-1).reshape(-1, 3)
        shift = T @ cell.direct
        out = []
        for i, a in enumerate(atoms):
            d = places - a.x
            d -= np.round(d)
            for k in range(len(places)):
                if not self.b[i] * self.b[self.images[k][0]]:
                    continue
                v = shift + d[k] @ cell.direct
                r2 = (v * v).sum(1)
                near = np.flatnonzero((r2 < reach**2) & (r2 > NEAREST**2))
                out.append((np.full(len(near), i), np.full(len(near), k), d[k] + T[near],
                            r2[near]))
        self.i, self.k, self.vector, r2 = (np.concatenate(v) for v in zip(*out))
        order = np.argsort(r2, kind="stable")
        self.i, self.k, self.vector = self.i[order], self.k[order], self.vector[order]

    def parts(self):
        for start in range(0, len(self.i), CHUNK):
            chosen = slice(start, start + CHUNK)
            yield _Pairs(self, self.i[chosen], self.k[chosen], self.vector[chosen])


class _Pairs:
    """Some of the pairs: distances, mean square changes of these, weights."""

    def __init__(self, of, i, k, vector):
        self.of, self.i, self.k, self.vector = of, i, k, vector
        atoms = of.structure.atoms
        self.j = np.array([j for j, *_ in of.images])[k]
        self.iso = np.array([a.isotropic for a in atoms])
        U = [np.array([a.U[0], 0, 0, 0, 0, 0]) if a.isotropic else a.U for a in atoms]
        self.U_i = np.array(U)[i]
        self.U_k = np.array([U[j] if atoms[j].isotropic else S @ U[j]
                             for j, _, S in of.images])[k]
        cell = of.structure.cell
        self.r, self.msd, self.u, self.t = self.measure(cell.direct, cell.reciprocal_lengths)
        self.occ, self.b = np.array([a.occ for a in atoms]), np.array(of.b)
        self.n = of.count.astype(float)
        self.w = self.n[i] * self.occ[i] * self.b[i] * self.occ[self.j] * self.b[self.j]

    def measure(self, direct, reciprocal):
        v = self.vector @ direct
        r = np.sqrt((v * v).sum(1))
        u = v / r[:, None]
        t = u @ direct.T * reciprocal             # U is of displacements in units of 1/a*
        return r, self.along(self.U_i, self.iso[self.i], t) + \
            self.along(self.U_k, self.iso[self.j], t), u, t

    @staticmethod
    def along(U, iso, t):
        squares = _squares(t)
        return np.where(iso, U[:, 0], (U * squares).sum(1))

    def slopes(self, keep, steps):
        """(pairs, parameters): slopes of the distance, of its mean square change, and of the
        weight (None if no occupancy is among them)."""
        of, cell = self.of, self.of.structure.cell
        atoms, D = of.structure.atoms, cell.direct
        n = len(self.r)
        dr, dm = np.zeros((2, n, len(keep) + len(steps)))
        by_x = self.u @ D.T                       # of r, by the vector in the cell
        U = np.where(self.iso[self.i], 0, 1)[:, None] * self.U_i \
            + np.where(self.iso[self.j], 0, 1)[:, None] * self.U_k
        g = 2 * np.einsum("nab,nb->na", u_matrix(U), self.t) * cell.reciprocal_lengths @ D
        g -= (g * self.u).sum(1)[:, None] * self.u
        turn = g @ D.T / self.r[:, None]          # of the mean square, as the vector turns
        squares = _squares(self.t)
        place = {k: c for c, k in enumerate(keep)}
        dw = None
        for a, atom in enumerate(atoms):
            at = of.start[a]
            own = [(place[at + m], m) for m in range(4 + len(atom.U)) if at + m in place]
            if not own:
                continue
            centre = np.flatnonzero(self.i == a)
            others = [(np.flatnonzero(self.k == k), op, S)
                      for k, (j, op, S) in enumerate(of.images) if j == a]
            for c, m in own:
                if m == 0:
                    dw = np.zeros((n, len(keep))) if dw is None else dw
                    front = self.n[self.i] * self.b[self.i] * self.b[self.j]
                    dw[centre, c] += (front * self.occ[self.j])[centre]
                    for rows, *_ in others:
                        dw[rows, c] += (front * self.occ[self.i])[rows]
                elif m < 4:
                    dr[centre, c] -= by_x[centre, m - 1]
                    dm[centre, c] -= turn[centre, m - 1]
                    for rows, op, _ in others:
                        dr[rows, c] += by_x[rows] @ op.R3[:, m - 1]
                        dm[rows, c] += turn[rows] @ op.R3[:, m - 1]
                elif atom.isotropic:
                    dm[centre, c] += 1
                    for rows, *_ in others:
                        dm[rows, c] += 1
                else:
                    dm[centre, c] += squares[centre, m - 4]
                    for rows, _, S in others:
                        dm[rows, c] += squares[rows] @ S[:, m - 4]
        for c, (_, h, (up, down)) in enumerate(steps, len(keep)):
            (r1, m1, *_), (r0, m0, *_) = self.measure(*up[:2]), self.measure(*down[:2])
            dr[:, c], dm[:, c] = (r1 - r0) / (2 * h), (m1 - m0) / (2 * h)
        return dr, dm, dw


def _squares(t):
    """What each of the six U adds to the mean square along the directions t."""
    return np.stack([t[:, a] * t[:, b] * (1 if a == b else 2) for a, b in U_INDEX], axis=1)


def length(element, radiation):
    """What an atom scatters: fm for neutrons, the number of its electrons for X-rays."""
    if radiation == "neutron":
        return float(np.real(scattering_factor(element, np.zeros(1), "neutron")[0]))
    import gemmi
    symbol = re.match(r"[A-Za-z]{1,2}", element).group(0)
    number = gemmi.Element(symbol).atomic_number
    if not number:
        raise ValueError(f"'{element}' is no element")
    return float(number)


# Files -------------------------------------------------------------------------------------
def read_pairs(path):
    """(r, G, sigma, qmax or None) of a file with two columns, r and G, three with the error, or
    four: r, G, dr, dG, as PDFgetN and PDFgetX write it after a long header."""
    from .readers import _lines, _numbers
    lines = _lines(path)
    start = next((k for k, ln in enumerate(lines) if "start data" in ln.lower()), 0)
    rows = []
    for ln in lines[start:]:
        words = ln.replace(",", " ").split()
        row = _numbers(ln)
        if len(row) >= 2 and len(row) == len(words) and (not rows or len(row) == len(rows[0])):
            rows.append(row)
        elif rows and words and words[0][0] not in "#!":
            raise ValueError(f"{path}: {len(rows[0])} columns, but the line '{ln.strip()[:40]}'")
    if len(rows) < 2:
        raise ValueError(f"{path}: expected columns with r and G(r)")
    rows = np.array(rows)
    sigma = rows[:, 3 if rows.shape[1] > 3 else 2] if rows.shape[1] > 2 else np.ones(len(rows))
    if not (sigma > 0).any():
        sigma = np.ones(len(rows))
    sigma = np.where(sigma > 0, sigma, sigma[sigma > 0].min())
    ends = [float(m.group(1)) for ln in lines[:start or len(lines)]
            for m in [re.search(r"(?<![A-Za-z])qmax\s*=\s*([\d.]+)", ln, re.IGNORECASE)] if m]
    return rows[:, 0], rows[:, 1], sigma, ends[-1] if ends else None
