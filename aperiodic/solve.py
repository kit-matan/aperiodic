"""Structure solution: charge flipping in three dimensions and in superspace.

The method is that of Oszlanyi and Suto, Acta Cryst. A60, 134 (2004) and A61, 147 (2005), carried
over to superspace by Palatinus, Acta Cryst. A60, 604 (2004). From the measured |F| alone, with
random phases and no symmetry, a density is changed over and over: where it is below a small
positive level its sign is changed, and its Fourier coefficients are given back the measured
sizes. The symmetry is then looked for in the phases, as by Palatinus and van der Lee,
J. Appl. Cryst. 41, 975 (2008): an operation {R|v} of the crystal means

    F(H R) = F(H) exp(-2 pi i H.v),

so that for each rotation R of the lattice the sum over H of F(H) conj(F(H R)) exp(-2 pi i H.v),
divided by that of |F(H) F(H R)|, is a map of v with a peak near 1 at the translation of the
operation. The space group is the setting of the tables whose operations fit best with one origin.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations, product

import numpy as np
import scipy.fft
from scipy.special import log_ndtr

from .cell import Cell
from .fourier import Map
from .scattering import scattering_factor
from .structure import Atom, Structure
from .symmetry import Operation, SuperspaceGroup

TWO_PI = 2 * np.pi


# The lattice and the diffraction symmetry -----------------------------------------------------
def lattice_rotations(cell, vectors=None, tolerance=0.01):
    """The rotations, as matrices of superspace, that keep the lattice and turn the modulation
    vectors (rows) into sums of themselves, up to a reciprocal-lattice vector."""
    G = cell.direct @ cell.direct.T
    size = np.sqrt(np.outer(np.diag(G), np.diag(G)))
    rows = np.array(list(product((-1, 0, 1), repeat=3)))
    length = np.einsum("na,ab,nb->n", rows, G, rows)     # of the lattice vectors made of columns
    out = []
    near = [rows[abs(length - G[k, k]) < 2 * tolerance * G[k, k]] for k in range(3)]
    for columns in product(*near):
        R = np.array(columns).T
        if abs(round(np.linalg.det(R))) != 1 or (abs(R.T @ G @ R - G) > tolerance * size).any():
            continue
        if vectors is None:
            full = np.eye(4, dtype=int)
            full[:3, :3] = R
            out.append(full)
            continue
        q, d = np.atleast_2d(vectors), len(np.atleast_2d(vectors))
        E = []
        for turned in q @ R:
            for n in sorted(product((-1, 0, 1), repeat=d), key=lambda n: np.abs(n).sum()):
                left = turned - np.array(n) @ q
                if any(n) and np.allclose(left, np.round(left), atol=2e-3):
                    E.append((n, np.round(left).astype(int)))
                    break
        if len(E) < d or abs(round(np.linalg.det([n for n, _ in E]))) != 1:
            continue
        full = np.zeros((3 + d, 3 + d), int)
        full[:3, :3], full[3:, :3], full[3:, 3:] = R, [m for _, m in E], [n for n, _ in E]
        out.append(full)
    return sorted(out, key=lambda R: (-int((R == np.eye(len(R))).all()), -np.trace(R)))


class Index:
    """Finds rows of whole numbers in a table of them."""

    def __init__(self, H):
        H = np.asarray(H, int)
        self.low, high = H.min(axis=0), H.max(axis=0)
        self.span = high - self.low + 1
        self.order = np.argsort(self._key(H), kind="stable")
        self.keys = self._key(H)[self.order]

    def _key(self, H):
        return np.ravel_multi_index((H - self.low).T, self.span)

    def of(self, H):
        """The row of each, or -1."""
        inside = ((H >= self.low) & (H < self.low + self.span)).all(axis=1)
        out = np.full(len(H), -1)
        key = self._key(H[inside])
        at = np.searchsorted(self.keys, key).clip(max=len(self.keys) - 1)
        out[inside] = np.where(self.keys[at] == key, self.order[at], -1)
        return out


def equivalent(H, I, rotations, sigma=None):
    """For each rotation, the R value of the intensities that it relates, or nan if no two of
    them can be compared, as when the data were already averaged with it. With `sigma` the
    differences that these errors make on average do not count."""
    index, out, own = Index(H), [], np.arange(len(H))
    for R in rotations:
        there = index.of(H @ R)
        there = np.where(there >= 0, there, index.of(-(H @ R)))
        use = (there >= 0) & (there != own)
        a, b = I[use], I[there[use]]
        noise = 0 if sigma is None else 0.8 * np.hypot(sigma[use], sigma[there[use]]).sum()
        out.append(float(max(abs(a - b).sum() - noise, 0)
                         / max((abs(a) + abs(b)).sum() / 2, 1e-30))
                   if use.sum() > 5 else np.nan)
    return np.array(out)


def closed(matrices):
    """The matrices and all their products, which must be finite in number."""
    out = {m.tobytes(): m for m in matrices}
    todo = list(out.values())
    while todo:
        new = [a @ b for a in todo for b in matrices]
        todo = []
        for m in new:
            if m.tobytes() not in out:
                out[m.tobytes()] = m
                todo.append(m)
        if len(out) > 192:
            raise ValueError("the rotations do not close into a group")
    return list(out.values())


def diffraction_groups(H, I, rotations, limit=None, sigma=None):
    """([groups of rotations that the intensities obey, the inversion among them], R values).

    Of the rotations that can be tested, those are taken whose R value is below `limit`: by
    default 0.12, or 2.5 times the lowest one. What cannot be tested may be there or not; there
    is one group for each largest set that is possible.
    """
    names = {m.tobytes(): k for k, m in enumerate(rotations)}
    R = equivalent(H, I, rotations, sigma)
    one = np.eye(len(rotations[0]), dtype=int)
    base = closed([one, -one])
    inside = {m.tobytes() for m in base}
    tested = [r for r, m in zip(R, rotations) if m.tobytes() not in inside and np.isfinite(r)]
    if not limit:
        limit = min(max(0.12, 2.5 * min(tested, default=0)), 0.3)
    good = [m for m, r in zip(rotations, R) if not r > limit]

    def extended(group, m):
        """The group with m, or None if that brings in a rotation that is not there."""
        larger = closed([*group, m])
        return larger if all(g.tobytes() in names and not R[names[g.tobytes()]] > limit
                             for g in larger) else None

    # first what the data show, best first, and then every way to add what they do not
    for k in np.argsort(np.nan_to_num(R, nan=9.0), kind="stable"):
        if np.isfinite(R[k]) and R[k] <= limit:
            base = extended(base, rotations[k]) or base
    found, todo = {}, [base]
    while todo:
        group = todo.pop()
        key = frozenset(m.tobytes() for m in group)
        if key in found:
            continue
        found[key] = group
        for m in good:
            if m.tobytes() not in key:
                larger = extended(group, m)
                if larger:
                    todo.append(larger)
    largest = [g for k, g in found.items() if not any(k < other for other in found)]
    return sorted(largest, key=len, reverse=True), R


def expanded(H, I, group):
    """Every equivalent of the reflections, with the mean intensity of its set."""
    images = np.array([H @ R for R in group])
    base = 2 * int(abs(images).max()) + 3
    weights = np.array([base**k for k in range(H.shape[1])][::-1], dtype=np.int64)
    first = (images @ weights).argmax(axis=0)
    rows, inverse = np.unique(images[first, np.arange(len(H))], axis=0, return_inverse=True)
    mean = np.bincount(inverse.ravel(), I) / np.bincount(inverse.ravel())
    every, at = np.unique(np.vstack([rows @ R for R in group]), axis=0, return_index=True)
    return every, np.maximum(np.tile(mean, len(group))[at], 0)


# Intensities that several reflections share ---------------------------------------------------
@dataclass
class Profile:
    """A pattern as a function of the sums S of its peaks: whatever the background is, the squares
    of the weighted differences add up to |target - factor @ S|^2 + rest. Unlike the sums one by
    one, this says how those of peaks that overlap go together."""
    factor: np.ndarray
    target: np.ndarray
    rest: float
    points: int

    @classmethod
    def of(cls, shapes, basis, y, esd):
        """From the shapes of the peaks, the functions of the background and the counts."""
        shapes, basis, y = shapes / esd[:, None], basis / esd[:, None], y / esd
        back = np.linalg.qr(basis)[0]
        shapes, y = shapes - back @ (back.T @ shapes), y - back @ (back.T @ y)
        turn, factor = np.linalg.qr(shapes)
        target = turn.T @ y
        return cls(factor, target, float(max(y @ y - target @ target, 0)), len(y))


@dataclass
class Shared:
    """What was measured are sums: the intensity of spot number `spot` is the sum of
    `weight` * I(H) over its rows. The peaks of a powder that lie on each other are such sums, and
    the spots of a twin."""
    H: np.ndarray
    spot: np.ndarray
    weight: np.ndarray
    I: np.ndarray                    # one of each spot
    peaks: bool = False              # the sums are the peaks of a powder
    fitted: np.ndarray = None        # the first spots of a powder by least squares, so that empty
    esd: np.ndarray = None           # ones can be negative, and how well each is known
    profile: Profile = None          # the pattern they were taken from
    domain: np.ndarray = None        # of each row, 1, 2 ... (a twin)
    fractions: list = None           # of the domains after the first

    def __post_init__(self):
        self.H, self.I = np.asarray(self.H, int), np.maximum(np.asarray(self.I, float), 0)
        self.spot, self.weight = np.asarray(self.spot, int), np.asarray(self.weight, float)

    @classmethod
    def twin(cls, refl, laws, fractions, group):
        """From measured spots, of which domain k has the indices H @ laws[k]; if the spots have
        `components`, these say it."""
        from .data import full_law, on_lattice
        share = np.r_[1 - sum(fractions), fractions]
        if refl.components is not None:
            c = refl.components
            if c.domain.max() > len(share):
                raise ValueError("the data have more domains than the project has fractions")
            return cls(c.H, c.spot, share[c.domain - 1], refl.I, domain=c.domain,
                       fractions=list(fractions))
        H, spot, weight, domain = [], [], [], []
        for n, law in enumerate([np.eye(group.dimension), *(full_law(m, group) for m in laws)]):
            whole, away = group.nearest(refl.H @ law)
            k = np.flatnonzero(on_lattice(away))
            H.append(whole[k]), spot.append(k), weight.append(np.full(len(k), share[n]))
            domain.append(np.full(len(k), n + 1))
        return cls(np.vstack(H), np.concatenate(spot), np.concatenate(weight), refl.I,
                   domain=np.concatenate(domain), fractions=list(fractions))

    @classmethod
    def powder(cls, refinement, i, phase, alike=0.7):
        """From the extracted intensities of a phase in pattern i. Peaks whose shapes agree to
        `alike` or more (1 is the same shape at the same place; half a FWHM apart are 0.7) are one
        spot. Reflections that the group of the extraction forbids are spots of no intensity.
        Returns it and the number of peaks."""
        if refinement.patterns[i].signed:
            raise ValueError("a pair distribution function has no reflections")
        with refinement.at(refinement.patterns[i], phase):
            return cls._powder(refinement, i, phase, alike)

    @classmethod
    def _powder(cls, refinement, i, phase, alike):
        peaks, group = refinement.peaks[i, phase.name], phase.structure.group
        A, _ = refinement.parts[i, phase.name]
        A = A.tocsc()
        size = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel())
        seen = np.flatnonzero(size > 0)
        position = refinement.patterns[i].nominal_position(refinement._length(phase, peaks.H))
        x = refinement.patterns[i].x
        seen = seen[(position[seen] >= x[0]) & (position[seen] <= x[-1])]
        seen = seen[np.argsort(position[seen], kind="stable")]
        spot, first = np.zeros(len(seen), int), 0
        for n in range(1, len(seen)):
            a, b = seen[first], seen[n]
            if (A[:, [a]].T @ A[:, [b]])[0, 0] < alike * size[a] * size[b]:
                first = n
            spot[n] = spot[n - 1] + (first == n)
        fitted = cls._fitted(refinement, i, A[:, seen], peaks.intensity[seen],
                             peaks.multiplicity[seen], spot)
        rotations = group.laue_rotations(True)
        H, where, I = [], [], np.bincount(spot, peaks.intensity[seen])
        for h, k in zip(peaks.H[seen], spot):
            H.append(np.unique([h @ R for R in rotations], axis=0))
            where.append(np.full(len(H[-1]), k))
        H, where = np.vstack(H), np.concatenate(where)
        cell, reach = phase.structure.cell, refinement._length(phase, peaks.H[seen])
        most = np.floor(reach.max() * np.array(cell.parameters[:3])).astype(int)
        box = np.array(list(product(*[range(-n, n + 1) for n in most])))
        box = np.pad(box, ((0, 0), (0, H.shape[1] - 3)))
        length = refinement._length(phase, box)
        box = box[(length > reach.min() * 0.999) & (length < reach.max()) & group.absent(box)]
        return cls(np.vstack([H, box]), np.r_[where, len(I) + np.arange(len(box))],
                   np.ones(len(H) + len(box)), np.r_[I, np.zeros(len(box))], True,
                   *fitted), len(seen)

    @staticmethod
    def _fitted(refinement, i, A, I, multiplicity, spot):
        """(intensities, esds, profile) of the spots by least squares, all at once: an extraction
        divides what lies together evenly and has nothing negative, so it cannot say that a spot
        is empty."""
        from scipy.sparse import csr_matrix
        pattern = refinement.patterns[i]
        start = sum(len(p.x) for p in refinement.patterns[:i])
        rest = refinement.yc[start:start + len(pattern.x)] - A @ I
        total = np.bincount(spot, multiplicity)
        B = (A @ csr_matrix((multiplicity / total[spot], (np.arange(len(spot)), spot)))).toarray()
        w = pattern.sigma**-2.0
        M = B.T @ (B * w[:, None])
        inverse = np.linalg.pinv(M)
        fitted = inverse @ (B.T @ (w * (pattern.y - rest)))
        misfit = np.sqrt(np.mean(w * (pattern.y - rest - B @ fitted) ** 2))
        size = np.diag(M)
        # the shapes are not exact: a few percent of what the neighbours have there is not known
        beside = abs(M - np.diag(size)) @ abs(fitted) / size
        esd = np.hypot(np.sqrt(np.diag(inverse)) * max(misfit, 1), 0.03 * beside)
        # nothing is really negative, so what comes out negative shows how far off the values are
        below = (fitted / esd)[fitted < 0]
        esd = esd * max(1, np.sqrt(np.mean(below**2)) if len(below) else 1)
        # an error of 5 % in the shapes keeps the few strong peaks from deciding everything
        uncertain = np.hypot(pattern.sigma, 0.05 * np.maximum(A @ I, 0))
        return fitted, esd, Profile.of(B, pattern.basis, pattern.y - rest, uncertain)

    def rows(self, names):
        """The matrix from the intensities numbered in `names` (one for each row) to the spots."""
        from scipy.sparse import csr_matrix
        return csr_matrix((self.weight, (self.spot, names)), (len(self.I), names.max() + 1))

    def without(self, gone):
        """The same with nothing in the reflections `gone`, which the space group forbids."""
        n = len(self.I)
        spot = self.spot.copy()
        spot[gone] = n + np.arange(np.count_nonzero(gone))
        out = replace(self, spot=spot, I=np.r_[self.I, np.zeros(np.count_nonzero(gone))])
        # what had only such reflections is noise
        out.I[:n][np.bincount(spot, minlength=n)[:n] == 0] = 0
        return out

    def names(self, group):
        """(one reflection of each set of equivalents, the number of the set of each row)."""
        images = np.array([self.H[:, :len(group[0])] @ R for R in group])
        base = 2 * int(abs(images).max()) + 3
        weights = np.array([base**k for k in range(len(group[0]))][::-1], dtype=np.int64)
        first = (images @ weights).argmax(axis=0)
        rows, names = np.unique(images[first, np.arange(len(first))], axis=0, return_inverse=True)
        return rows, names.ravel()

    def sets(self, group):
        """(every equivalent of the reflections, the number of the set each belongs to, the matrix
        from the intensities of the sets to the spots)."""
        rows, names = self.names(group)
        every, at = np.unique(np.vstack([rows @ R for R in group]), axis=0, return_index=True)
        return every, at % len(rows), self.rows(names)


def divide(A, y, start, turns=20):
    """Intensities that add up to the spots y, A @ I = y, and are as close to `start` as that
    allows: each is multiplied again and again by what its spots lack (the method of Richardson
    and Lucy, which in a powder pattern is Le Bail's)."""
    norm = np.maximum(np.asarray(A.sum(axis=0)).ravel(), 1e-30)
    I = np.maximum(start, 1e-4 * max(start.mean(), 1e-30))
    for _ in range(turns):
        sums = A @ I
        I = I * (A.T @ np.divide(y, sums, out=np.zeros(len(y)), where=sums > 0)) / norm
    return I


def subgroups(rotations):
    """All groups made of the rotations (themselves a group) that contain the inversion."""
    one = np.eye(len(rotations[0]), dtype=int)
    todo, found = [closed([one, -one])], {}
    while todo:
        group = todo.pop()
        key = frozenset(m.tobytes() for m in group)
        if key not in found:
            found[key] = group
            todo += [closed([*group, m]) for m in rotations if m.tobytes() not in key]
    return sorted(found.values(), key=len, reverse=True)


def twin_symmetry(refl, laws, fractions, group, rotations):
    """What the spots of a twin say: ([groups of rotations that the intensities of one domain can
    obey, the largest first], fractions). With two domains the fraction is the largest that asks
    for no negative intensity, as Britton had it."""
    names = {m.tobytes() for m in rotations}
    rotations = [m for m in rotations if (-m).tobytes() in names]
    from .data import full_law
    d = rotations[0].shape[0]
    whole = {np.round(full_law(m, group)[:d, :d]).astype(int).tobytes() for m in laws
             if np.allclose(m, np.round(m))}

    def misfit(shared, g):
        A = shared.sets(g)[2]
        return abs(A @ divide(A, shared.I, np.ones(A.shape[1]), 100) - shared.I).sum() \
            / shared.I.sum()

    # a rotation that makes the twin is no symmetry of the domain
    possible = [g for g in subgroups(rotations)
                if not any(m.tobytes() in whole for m in g)]

    def judged(fractions):
        shared = Shared.twin(refl, laws, fractions, group)
        R = np.array([misfit(shared, g) for g in possible])
        limit = max(0.06, 2 * R.min())
        good = [g for g, r in zip(possible, R) if r <= limit]
        keys = [{m.tobytes() for m in g} for g in good]
        return [g for g, k in zip(good, keys) if not any(k < other for other in keys)]

    groups = judged(fractions)
    if len(fractions) == 1:
        for _ in range(2):
            steps = np.arange(0.02, 0.501, 0.02)
            R = np.array([misfit(Shared.twin(refl, laws, [f], group), groups[0]) for f in steps])
            fractions = [float(steps[R <= 1.15 * R.min() + 0.004].max())]
            groups = judged(fractions)
    return groups, list(fractions)


# Charge flipping ------------------------------------------------------------------------------
class Flipping:
    """Amplitudes F of the reflections H (both of every Friedel pair) on a grid of `shape`.
    With `sets`, a matrix A and the spots y as `Shared.sets` gives them, only the sums A @ F^2 = y
    are known, and what each reflection has of its sum is taken from the density.

    `fine`: how many times finer the grid is than the reflections need; 2 finds more.
    `sharp`, for atoms of about the same weight in data that end near 1 Angstrom: the amplitudes
    are divided by their mean at that angle, so that the atoms are points, and the weakest fifth
    of the reflections keep the size that the density gives them, with the phase turned by a
    quarter (Palatinus and Chapuis, 2007).

    `signed`, for neutrons: what these nuclei scatter together with its sign, if some of them do so
    with a negative length. Then all that is small changes its sign, not all that is negative
    (Oszlanyi and Suto, 2007), and the phases are those with a skewness of that sign."""

    def __init__(self, cell, vectors, H, F, shape=None, sets=None, sharp=False, fine=1, signed=0):
        self.signed = signed
        self.cell, self.vectors = cell, None if vectors is None else np.atleast_2d(vectors)
        self.H = H = np.asarray(H, int)
        self.sharp, self.fine, self.norm = sharp, fine, np.ones(len(H))
        if sharp:
            self.norm = self.local_mean(np.asarray(F, float), self.stol(H))
            F = F / self.norm
        self.shape = tuple(shape or self.default_shape(H, fine))
        self.half = (*self.shape[:-1], self.shape[-1] // 2 + 1)
        size = np.array(self.shape)
        self.inside = H[:, -1] % size[-1] < self.half[-1]
        self.at = tuple((H[self.inside] % size).T)
        self.F = np.zeros(self.half)
        self.F[self.at] = F[self.inside]
        self.measured = np.zeros(self.half, bool)
        self.measured[self.at] = True
        self.weight = np.full(self.half, 2.0)            # of the two of a Friedel pair
        self.weight[..., 0] = 1
        if size[-1] % 2 == 0:
            self.weight[..., -1] = 1
        self.total = float((self.weight * self.F).sum())
        self.F, self.weight = self.F.astype(np.float32), self.weight.astype(np.float32)
        self.scale = np.ones(self.half, np.float32)      # from these amplitudes to the measured
        self.scale[self.at] = self.norm[self.inside]
        self.weak = None
        if sharp:
            self.weak = self.measured & (self.F < np.quantile(self.F[self.at], 0.2))
        # unmeasured ones inside the sphere keep what the density gives them, others are zero
        K = np.stack(np.meshgrid(*[np.fft.fftfreq(n, 1 / n) for n in self.shape[:-1]],
                                 np.arange(self.half[-1]), indexing="ij"), axis=-1)
        reach = self.stol(H).max()
        self.free = (self.stol(K) <= reach * (1 + 1e-9)) & ~self.measured
        self.free &= (abs(K[..., 3:]) <= abs(H[:, 3:]).max(axis=0, initial=0)).all(axis=-1)
        self.origin = (0,) * len(self.shape)
        self.free[self.origin], self.measured[self.origin] = True, False
        self.sets = None
        if sets is not None and sets[1].getnnz(axis=1).max() > 1:
            self.sets = (sets[0][self.inside], *sets[1:])
            self.members = np.maximum(np.bincount(self.sets[0], minlength=sets[1].shape[1]), 1)

    def stol(self, H):
        h = H[..., :3] + (0 if self.vectors is None else H[..., 3:] @ self.vectors)
        return self.cell.stol(h)

    @staticmethod
    def default_shape(H, fine=1):
        most = abs(H).max(axis=0)
        return [scipy.fft.next_fast_len(int(fine * (2 * m + 1)), real=True) for m in most[:3]] + \
            [int(2.5 * m) + 4 for m in most[3:]]

    @staticmethod
    def local_mean(F, stol):
        """The root mean square of F among the reflections of about the same angle."""
        order = np.argsort(stol, kind="stable")
        width = min(len(F), max(len(F) // 30, 60))
        sums = np.cumsum(np.r_[0, F[order] ** 2])
        first = np.clip(np.arange(len(F)) - width // 2, 0, len(F) - width)
        out = np.empty(len(F))
        out[order] = np.sqrt((sums[first + width] - sums[first]) / width)
        return np.maximum(out, 1e-6 * max(out.max(), 1e-30))

    def start(self, rng):
        return self._sized(scipy.fft.rfftn(rng.standard_normal(self.shape, np.float32)))

    def _sized(self, G, size=None):
        """G with the measured sizes, and what it was elsewhere if it may be there."""
        size = abs(G) if size is None else size
        return np.where(self.measured, G * (self.F / np.where(size > 0, size, 1)),
                        np.where(self.free, G, 0))

    def share(self, size):
        """Divide the intensities of the spots anew, in the proportions of the density."""
        name, A, y = self.sets
        scale = self.scale[self.at]
        now = np.bincount(name, (size[self.at] * scale).astype(float) ** 2, len(self.members)) \
            / self.members
        self.F[self.at] = np.sqrt(divide(A, y, now, 5))[name] / scale

    def cycle(self, G, level, share=False, weak=False):
        """One turn: (coefficients with the measured sizes, R value before they got them)."""
        rho = scipy.fft.irfftn(G, self.shape)
        rho = np.where((abs(rho) if self.signed else rho) < level * rho.std(), -rho, rho)
        G = scipy.fft.rfftn(rho)
        size = abs(G)
        if share:
            self.share(size)
        R = float((self.weight * abs(size - self.F))[self.measured].sum() / self.total)
        if weak and self.weak is not None:
            return np.where(self.weak, 1j * G, self._sized(G, size)), R
        return self._sized(G, size), R

    def run(self, rng, cycles=300, level=1.0, polish=30):
        """The coefficients after `cycles` turns from random phases and `polish` gentler ones,
        with the last R value."""
        sums, first = self.sets is not None, self.F.copy()
        G, low = self.start(rng), 0
        for k in range(cycles):
            G, R = self.cycle(G, level, sums and k % 5 == 4, True)
            # all of the density below the level: it only changes its sign for ever
            low = low + 1 if R < 2e-3 else 0
            if low > 20:
                self.F = first
                return G, 0.0
        for _ in range(polish):
            G, R = self.cycle(G, 0.5, sums)
        self.F = first
        if self.signed and self.signed * (scipy.fft.irfftn(G, self.shape) ** 3).sum() < 0:
            G = -G
        return G, R

    def factors(self, G):
        """F(H) of every row of H, in the sense rho(x) = sum F exp(-2 pi i H.x)."""
        size = np.array(self.shape)
        out = np.empty(len(self.H), complex)
        out[self.inside] = G[self.at].conj()
        other = ~self.inside
        out[other] = G[tuple((-self.H[other] % size).T)]
        return out * self.norm


# The symmetry of the phases -------------------------------------------------------------------
@dataclass
class Candidate:
    """A space group that may be that of the crystal."""
    name: str
    operations: list
    origin: np.ndarray               # of the group, in the coordinates of the phases
    scores: np.ndarray               # of each rotation but the identity: 1 is exact
    satellites: np.ndarray           # the same from the satellites alone
    centring: int = 1
    standard: bool = True
    absent: int = 0                  # how many reflections it forbids

    @property
    def order(self):
        return len(self.operations)

    @property
    def score(self):
        return float(np.r_[self.scores, self.satellites, 1.0].min())

    @property
    def mean(self):
        return float(self.scores.mean()) if len(self.scores) else 1.0

    def same_as(self, other):
        """Whether both are the same operations of the crystal, with another choice of origin."""
        if self.order != other.order:
            return False
        shifts = []
        for c in (self, other):
            found = {}
            for op in c.operations:
                found.setdefault(op.R3.tobytes(), []).append(
                    op.v[:3] + c.origin[:3] - op.R3 @ c.origin[:3])
            shifts.append(found)
        if shifts[0].keys() != shifts[1].keys():
            return False
        for key, mine in shifts[0].items():
            d = np.array(shifts[1][key]) - mine[0]
            if abs(d - np.round(d)).max(axis=1).min() > 0.04:
                return False
        return True


def settings():
    """(name, operations as (R, v) with whole R, number of centring translations, whether the
    setting is the standard one) of every setting in the tables."""
    import gemmi
    seen = set()
    for sg in gemmi.spacegroup_table():
        ops = sg.operations()
        rows = [(np.array(o.rot) // o.DEN, np.array(o.tran) / o.DEN % 1.0) for o in ops]
        key = frozenset((R.tobytes(), tuple(np.round(v * 24).astype(int) % 24)) for R, v in rows)
        if key not in seen:
            seen.add(key)
            yield sg.xhm(), rows, len(ops.cen_ops), sg.is_reference_setting()


class Phases:
    """Factors F(H) of a crystal whose origin and symmetry are unknown."""

    MOST = 2500                      # reflections that are used to place the origin

    def __init__(self, H, F, rotations):
        """`rotations`: those of the lattice, in superspace, that the intensities obey."""
        self.H, self.F = np.asarray(H, int), F
        self.dim = self.H.shape[1]
        self.rotations = {R[:3, :3].tobytes(): R[:self.dim, :self.dim] for R in rotations}
        self.main = ~self.H[:, 3:].any(axis=1)
        self.orders, self.order = np.unique(self.H[:, 3:], axis=0, return_inverse=True)
        self.order = self.order.ravel()
        self.centrings = {}
        index = Index(self.H)
        size = abs(F)
        shown = np.zeros(len(size), bool)            # the strongest of either kind
        for kind in (self.main, ~self.main):
            shown[np.argsort(-np.where(kind, size, -1), kind="stable")[:2 * self.MOST]] = True
        self.pairs = {}
        for key, R in self.rotations.items():
            there = index.of(self.H @ R)
            use = np.flatnonzero((there >= 0) & shown)
            self.pairs[key] = use, F[use] * F[there[use]].conj()
        order = np.argsort(-np.where(self.main, size, -1), kind="stable")[:self.MOST]
        self.strong = np.zeros(len(size), bool)
        self.strong[order] = True
        self.strong &= self.main
        most = abs(self.H[self.main][:, :3]).max(axis=0)
        self.shape = tuple(int(24 * n) for n in np.ceil(np.clip(4 * most, 24, 144) / 24))

    def allowed(self, rows):
        return all(R.tobytes() in self.rotations for R, _ in rows)

    def centred(self, v, limit=0.97):
        """Whether the sizes of the factors allow the translation v of all of space, with the
        translation along the internal coordinates that goes with it (or None)."""
        key = tuple(v)
        if key not in self.centrings:
            w = abs(self.F) ** 2
            best = self._internal(np.arange(len(w)), w.astype(complex), v)
            self.centrings[key] = best[1] if best[0] >= limit else None
        return self.centrings[key]

    @staticmethod
    def _climb(value, K, x):
        """From a point of a grid to the maximum of the sum of value * exp(-2 pi i K.x) that is
        next to it; directions in which nothing changes are left alone."""
        for _ in range(5):
            wave = value * np.exp(-1j * TWO_PI * (K @ x))
            slope = TWO_PI * wave.imag @ K
            size, axes = np.linalg.eigh(TWO_PI**2 * (K.T * wave.real) @ K)
            use = size > 1e-3 * max(size.max(), 1e-30)
            x = x + np.clip(axes[:, use] @ (axes[:, use].T @ slope / size[use]), -0.02, 0.02)
        return x

    def _internal(self, rows, value, v):
        """(largest agreement, internal translation) of an operation with external part v."""
        value = value * np.exp(-1j * TWO_PI * (self.H[rows, :3] @ v))
        total = max(abs(value).sum(), 1e-30)
        d = self.dim - 3
        if not d:
            return value.sum().real / total, np.zeros(0)
        order, n = self.order[rows], len(self.orders)
        sums = np.bincount(order, value.real, n) + 1j * np.bincount(order, value.imag, n)
        steps = np.array(list(product(np.arange(120 if d == 1 else 24), repeat=d))) \
            / (120 if d == 1 else 24)
        S = (np.exp(-1j * TWO_PI * (steps @ self.orders.T)) @ sums).real / total
        best = self._climb(sums, self.orders, steps[int(np.round(S, 9).argmax())])
        wave = sums * np.exp(-1j * TWO_PI * (self.orders @ best))
        return wave.sum().real / total, best

    def place(self, rows):
        """The origin at which the operations (R, v) fit best."""
        box = np.zeros(self.shape, complex)
        done = {np.eye(3, dtype=int).tobytes()}
        values, K = [], []
        for R, v in rows:
            if R.tobytes() in done:
                continue
            done.add(R.tobytes())
            use, value = self.pairs[R.tobytes()]
            pick = self.strong[use]
            use, value = use[pick], value[pick]
            H = self.H[use, :3]
            values.append(value * np.exp(-1j * TWO_PI * (H @ v)) / max(abs(value).sum(), 1e-30))
            K.append(H - H @ R)
            np.add.at(box, tuple((K[-1] % np.array(self.shape)).T), values[-1])
        if len(done) == 1:
            return np.zeros(3)
        S = scipy.fft.fftn(box, overwrite_x=True).real
        S = np.round(S / max(abs(S).max(), 1e-30), 6)
        return self._climb(np.concatenate(values), np.vstack(K),
                           np.array(np.unravel_index(S.argmax(), self.shape)) / self.shape)

    def fit(self, name, rows, centring, standard, least=0.5, even=0.7):
        """The candidate for one setting, or None if its centring is not there, if an operation
        fits less than `least`, or if one fits the average structure less than `even` times as
        well as another: a true group has all or nothing."""
        one = np.eye(3, dtype=int)
        inner = {}
        for R, v in rows:
            if (R == one).all():
                inner[tuple(v)] = self.centred(v)
                if inner[tuple(v)] is None:
                    return None
        origin = self.place(rows)
        d = self.dim - 3
        first = {}
        for R, v in rows:
            first.setdefault(R.tobytes(), (R, v))
        found, scores, satellites = [], [], []
        for key, (R, v) in first.items():
            if (R == one).all():
                continue
            use, value = self.pairs[key]
            H = self.H[use]
            value = value * np.exp(-1j * TWO_PI * ((H[:, :3] - H @ self.rotations[key][:, :3])
                                                   @ origin))
            _, inside = self._internal(use, value, v)
            fit = (value * np.exp(-1j * TWO_PI * (H[:, :3] @ v + H[:, 3:] @ inside))).real
            main = self.main[use]
            scores.append(fit[main].sum() / max(abs(value[main]).sum(), 1e-30))
            if d and (~main).any():
                satellites.append(fit[~main].sum() / max(abs(value[~main]).sum(), 1e-30))
            found.append((self.rotations[key], v, inside))
        # with several modulation vectors more of the satellites are weak, with phases of noise
        if min(scores, default=1) < least or \
                min(satellites, default=1) < least * (1 if d < 2 else 0.8) or \
                min(scores, default=1) < even * max(scores, default=1):
            return None
        origin = np.r_[origin, np.zeros(d)]
        eye = np.eye(d)
        found.sort(key=lambda op: not (op[0] == -np.eye(self.dim)).all())   # from -1 if it is there
        for R, _, inside in found if d else ():
            if abs(np.linalg.det(eye - R[3:, 3:])) > 0.5:         # it has a centre inside
                origin[3:] = np.linalg.solve(eye - R[3:, 3:], inside) % 1.0
                found = [(R, v, w - (eye - R[3:, 3:]) @ origin[3:]) for R, v, w in found]
                break
        whole = [(self.rotations[one.tobytes()], np.array(v), w) for v, w in inner.items()]
        ops = []
        for R, v, w in whole + found:
            full = np.eye(max(4, self.dim), dtype=int)
            full[:self.dim, :self.dim] = R
            ops.append(Operation(full, np.r_[v, np.round(w * 12) / 12 if d else 0.0] % 1.0))
        return Candidate(name, ops, origin, np.array(scores), np.array(satellites), centring,
                         standard)


def full_name(name):
    import gemmi
    sg = gemmi.find_spacegroup_by_name(name)
    if sg is None:
        raise ValueError(f"unknown space group '{name}'")
    return sg.xhm()


def space_groups(phases, vectors=None, only=None, least=0.5):
    """The candidates among the settings of the tables, unsorted; each is a closed group. `only`:
    the name of the one to try, or a list of them. `least`: how well each operation has to fit;
    with 0 the group `only` is placed where it fits best, whatever the fit."""
    if isinstance(only, str):
        only = [full_name(only)]
    out = []
    for name, rows, centring, standard in settings():
        if only and name not in only or not phases.allowed(rows):
            continue
        c = phases.fit(name, rows, centring, standard, least, 0.7 if least else 0.0)
        if c is None:
            continue
        try:
            group = SuperspaceGroup(c.operations, vectors)
        except ValueError:
            continue
        if len(group) != len(rows):
            continue
        gone = group.absent(np.pad(phases.H, ((0, 0), (0, group.dimension - phases.dim))))
        size = abs(phases.F) ** 2
        # one or two of them can be plainly wrong in measured data
        left = np.sort(size[gone])[:max(1, int(0.9 * gone.sum()))]
        if least and gone.any() and left.mean() > 0.15 * size.mean():
            continue
        c.operations, c.absent = group.operations, int(gone.sum())
        out.append(c)
    return out


def ranked(candidates, same=0.02):
    """The most symmetrical first. Among those of one order the best fit; where that decides
    nothing, the group that explains more absences, and then a standard setting."""
    best = {}
    for c in candidates:
        best[c.order] = max(best.get(c.order, 0), c.mean)
    return sorted(candidates, key=lambda c: (
        -c.order, *((0, -c.absent, 0) if c.mean >= best[c.order] - same else (1, 0, -c.mean)),
        not c.standard, not c.name.endswith(":2")))


def extinctions(cell, shared, rotations):
    """What the empty peaks of a powder say about the group: [(evidence, how many peaks it leaves
    empty, names of the groups that do)], the likeliest first. The evidence is the logarithm of a
    likelihood: a peak that a group forbids is noise about nothing, or by a chance of 1 % something
    else, and one that it allows is of the size of its neighbours, with the exponential
    distribution of many atoms. `rotations`: those the group can have."""
    n = len(shared.fitted)
    # what satellites lie on says nothing about the group of the average structure
    mixed = np.bincount(shared.spot, shared.H[:, 3:].any(axis=1))[:n] > 0
    near = shared.spot < n
    near[near] &= ~mixed[shared.spot[near]]
    H, spot = shared.H[near][:, :3], (np.cumsum(~mixed) - 1)[shared.spot[near]]
    n = int((~mixed).sum())
    I, s = shared.fitted[~mixed], shared.esd[~mixed]
    stol = np.zeros(n)
    stol[spot] = cell.stol(H)
    kinds, rotations = {}, {R[:3, :3].tobytes() for R in rotations}
    for name, rows, _, _ in settings():
        if any(R.tobytes() not in rotations for R, _ in rows):
            continue
        gone = np.zeros(len(H), bool)
        for R, v in rows:
            turn = H @ v
            gone |= (H @ R == H).all(axis=1) & (abs(turn - np.round(turn)) > 1e-6)
        left = np.bincount(spot[~gone], minlength=n)
        kinds.setdefault((left == 0).tobytes(), (left, []))[1].append(name)
    return empty_peaks(I, s, stol, kinds.values())


def empty_peaks(I, s, stol, kinds, main=None):
    """[(evidence, how many peaks are empty, names)], the likeliest first, for the intensities I
    with esds s; each of `kinds` is (how many reflections it leaves each peak, names). Peaks with
    `main` reflections are not compared with those of satellites alone."""
    close, out = np.exp(-0.5 * ((stol[:, None] - stol) / 0.03) ** 2), []
    if main is not None:
        close *= main[:, None] == main
    for left, names in kinds:
        empty = left == 0
        share = close * ~empty
        mean = share @ np.maximum(I, 0) / np.maximum(share @ left, 1e-30) * np.maximum(left, 1)
        mean = np.maximum(mean, 1e-3 * I.max())
        there = -np.log(mean) + s**2 / (2 * mean**2) - I / mean + log_ndtr(I / s - s / mean)
        none = -0.5 * (I / s) ** 2 - np.log(s * np.sqrt(TWO_PI))
        out.append((there[~empty].sum() + np.logaddexp(none + np.log(0.99),
                                                       there + np.log(0.01))[empty].sum(),
                    int(empty.sum()), names))
    return sorted(out, key=lambda t: -t[0])


# The atoms ------------------------------------------------------------------------------------
class Solved(Map):
    """The density of the solved structure, averaged over its space group."""

    def __init__(self, cell, group, radiation, wavelength, H, F, origin):
        self.structure = Structure(cell, group, [], radiation, wavelength)
        self.kind, self.unit = "observed", "relative"
        H, dim = np.asarray(H, int), H.shape[1]
        F = F * np.exp(-1j * TWO_PI * (H @ origin[:dim]))
        H = np.pad(H, ((0, 0), (0, group.dimension - dim)))
        use = H.any(axis=1) & ~group.absent(H)
        self.H, self.c, self.weight = self._expand(H[use], F[use], np.ones(use.sum()))
        self.stol = float(cell.stol(group.scattering(self.H)).max())
        self.superspace = bool(self.H[:, 3:].any())

    def average(self):
        """The density of the average structure: the main reflections alone."""
        out, main = object.__new__(Solved), ~self.H[:, 3:].any(axis=1)
        out.__dict__.update(self.__dict__)
        out.H, out.c, out.weight = self.H[main], self.c[main], self.weight[main]
        out.superspace = False
        return out

    def charge(self, X, radius=0.6):
        """What the density holds within `radius` Angstrom of the points."""
        a = TWO_PI * 2 * self.structure.cell.stol(
            self.structure.group.scattering(self.H)) * radius
        ball = 4 * np.pi * radius**3 * (np.sin(a) - a * np.cos(a)) / a**3
        out = object.__new__(Solved)
        out.__dict__.update(self.__dict__)
        out.c = self.c * ball
        return out.at(X)


def formula(text):
    """'Na2 C O3' or {Na: 2, C: 1, O: 3} as a dictionary."""
    import re
    if isinstance(text, dict):
        out = {str(k): float(v) for k, v in text.items()}
    else:
        parts = re.findall(r"([A-Z][a-z]?)\s*(\d+(?:\.\d+)?)?", str(text))
        if re.sub(r"[A-Z][a-z]?|[\d.\s]", "", str(text)) or not parts:
            raise ValueError(f"cannot read the formula '{text}'")
        out = {}
        for name, n in parts:
            out[name] = out.get(name, 0.0) + float(n or 1)
    if not out or min(out.values()) <= 0:
        raise ValueError("the formula needs a positive number of each element")
    for name in out:
        scattering_factor(name, 0.0)                 # an unknown element is an error
    return out


def units(contents, volume, order, least=7.0, most=30.0):
    """The numbers of formula units that the cell can hold: each atom but hydrogen takes between
    `least` and `most` A^3, from dense oxides to loose molecular crystals."""
    heavy = sum(n for name, n in contents.items() if name not in ("H", "D"))
    if not heavy:
        raise ValueError("the formula has no atom but hydrogen")
    # a general position, or a sum of special ones
    choices = {order // k for k in range(1, order + 1) if order % k == 0}
    choices |= {k * order // part for part in (1, 2, 3) for k in range(1, 50) if order % part == 0}
    room = {z: volume / (z * heavy) for z in choices}
    return sorted(z for z in choices if least <= room[z] <= most) or \
        [min(sorted(choices), key=lambda z: abs(np.log(room[z] / 17)))]


def forbidden(names, H):
    """Which main reflections none of these space groups allows."""
    out = ~H[:, 3:].any(axis=1)
    main = np.flatnonzero(out)
    rows = {name: rows for name, rows, *_ in settings()}
    for name in names:
        gone = np.zeros(len(main), bool)
        for R, v in rows[name]:
            turn = H[main, :3] @ v
            gone |= (H[main, :3] @ R == H[main, :3]).all(axis=1) & \
                (abs(turn - np.round(turn)) > 1e-6)
        out[main] &= gone
    return out


def disagreement(structure, H, size, shared=None):
    """R of |F| for the main reflections, with the scale and one displacement factor fitted; of
    the spots of main reflections alone, if they are `shared`."""
    main = ~H[:, 3:].any(axis=1) & H.any(axis=1)
    if shared is not None:
        main = np.bincount(shared.spot, ~main, len(size)) == 0
        use = main[shared.spot]
        number = np.cumsum(main) - 1
        shared = Shared(H[use], number[shared.spot[use]], shared.weight[use], shared.I[main])
        A, H, size = shared.rows(np.arange(use.sum())), shared.H, size[main]
    else:
        H, size = H[main], size[main]
    full = np.pad(H, ((0, 0), (0, structure.group.dimension - H.shape[1])))
    calculated = abs(structure.structure_factors(full)[0])
    best = np.inf
    s2 = structure.cell.stol(H[:, :3]) ** 2
    for B in np.arange(-1.5, 6.1, 0.5):              # beside the U that the atoms have
        c = calculated * np.exp(-B * s2)
        if shared is not None:
            c = np.sqrt(A @ c**2)
        if c.any():
            c = c * (c @ size) / (c @ c)
            best = min(best, abs(c - size).sum() / size.sum())
    return best


def sites(density, wanted, signs=(1,), apart=0.9):
    """([(place, multiplicity)] of the `wanted` highest maxima, and with -1 in `signs` deepest minima,
    each on the special position that it is close to; what the density holds around each)."""
    structure = density.structure
    peaks = [p for sign in (1, -1) if sign in signs for p in density.peaks(wanted, sign=sign)]
    if not peaks:
        raise ValueError("the density has no maxima")
    trial = []
    for p in peaks:
        x = np.asarray(p["x"][:3], float)
        for _ in range(3):                           # onto the site that it is close to
            images = [op.R3 @ x + op.v[:3] for op in structure.group.operations]
            images = [y - np.round(y - x) for y in images]
            near = [y for y in images
                    if np.linalg.norm((y - x) @ structure.cell.direct) < apart / 2 + 0.05]
            x = np.mean(near, axis=0)
        trial.append((x, len(images) / len(near)))
    return trial, density.charge(np.array([x for x, _ in trial]))


def find_atoms(density, contents, apart=0.9, U=0.02):
    """Atoms at the maxima of the density, the strongest scatterer at the strongest.

    `contents`: how many of each element are in the cell. Hydrogen is left out unless neutrons see
    it, and nuclei that scatter with a negative length are at the minima. A peak closer than
    `apart` Angstrom to a stronger one is not taken.
    """
    structure = density.structure
    length = {name: complex(scattering_factor(name, 0.2, structure.radiation)).real
              for name in seen(contents, structure.radiation)}
    size = {name: abs(b) for name, b in length.items()}
    left = {name: contents[name] for name in sorted(size, key=lambda k: -size[k])}
    flat = density.average() if density.superspace else density
    wanted = int(np.ceil(sum(left.values()) / len(structure.group))) * 6 + 20
    signs = {np.sign(b) for b in length.values()}
    trial, charge = sites(flat, wanted, signs, apart)
    atoms, taken, number = [], np.zeros((0, 3)), {}
    for k in np.argsort(-abs(charge), kind="stable"):
        x, multiplicity = trial[k]
        d = taken - x
        if (np.linalg.norm((d - np.round(d)) @ structure.cell.direct, axis=1) < apart).any():
            continue
        name = next((n for n, m in left.items() if m >= multiplicity / 2
                     and length[n] * charge[k] > 0), None)
        if name is None:
            if len(signs) > 1:
                continue
            break
        left[name] -= multiplicity
        number[name] = number.get(name, 0) + 1
        taken = np.vstack([taken] + [op.R3 @ x + op.v[:3] for op in structure.group.operations])
        atoms.append(Atom(f"{name}{number[name]}", name, x - np.floor(x + 1e-6), U))
    return atoms, {n: m for n, m in left.items() if m > 0.5}


def seen(contents, radiation):
    """The elements that a density shows: hydrogen only with neutrons."""
    return [name for name in contents if radiation == "neutron" or name not in ("H", "D")]


def numbers(atoms, group):
    """How many atoms of each element the cell holds."""
    out = {}
    for a in atoms:
        images = np.array([op.R3 @ a.x + op.v[:3] for op in group.operations])
        out[a.element] = out.get(a.element, 0) + float(a.occ) * \
            len(np.unique(np.round(images, 3) % 1.0 % 1.0, axis=0))
    return out


def surplus(atoms, group, wanted):
    """{element: how many atoms more than the formula has}."""
    return {k: n - wanted.get(k, 0) for k, n in numbers(atoms, group).items()
            if n - wanted.get(k, 0) > 0.5}


def trimmed(atoms, group, wanted, misfit):
    """Without the sites that the formula has no atoms for: a map with the phases of heavy atoms
    in nearly symmetric places also shows light atoms where there are none. Of the ways to
    take away exactly what is too much, the one that `misfit` (of a list of atoms) likes best."""
    for name, extra in surplus(atoms, group, wanted).items():
        own = [a for a in atoms if a.element == name]
        size = [numbers([a], group)[name] for a in own]
        ways = [c for n in (1, 2, 3) for c in combinations(range(len(own)), n)
                if sum(size[i] for i in c) == extra][:12]
        if not ways:
            continue
        kept = [[a for a in atoms if not any(a is own[i] for i in way)] for way in ways]
        atoms = min(kept, key=misfit) if len(kept) > 1 else kept[0]
    return atoms


def follow(density, atom, waves, steps=24):
    """The displacement waves of an atom, from the maxima of the density in physical space at
    phases t all around; also how much the height of the maximum changes, lowest over highest."""
    group = density.structure.group
    q, d = group.vectors, group.d
    grid = np.array(list(product(np.arange(steps if d == 1 else 8), repeat=d))) \
        / (steps if d == 1 else 8)
    limit = 0.15                                     # Angstrom in one step
    direct = density.structure.cell.direct
    chain = np.vstack([np.eye(3), q])                # of (x, q.x + t) to x
    x = np.tile(atom.x, (len(grid), 1))
    for _ in range(25):
        X = np.hstack([x, x @ q.T + grid])
        height, g, h = density.at(X, True)
        g, h = g @ chain, np.einsum("ai,nab,bj->nij", chain, h, chain)
        # Cartesian, so that the length of a step means something
        back = np.linalg.inv(direct)
        g, h = g @ back.T, np.einsum("ia,nab,jb->nij", back, h, back)
        value, vector = np.linalg.eigh(h)
        size = np.maximum(abs(value), 1e-3 * abs(value).max(axis=1, keepdims=True))
        step = np.einsum("nab,nb,ncb,nc->na", vector, 1 / size, vector, g)
        long = np.linalg.norm(step, axis=1, keepdims=True)
        step *= np.minimum(1, limit / np.maximum(long, 1e-12))
        x = x + step @ back
        if long.max() < 1e-4:
            break
    height = density.at(np.hstack([x, x @ q.T + grid]))
    away = np.linalg.norm((x - atom.x) @ direct, axis=1)
    use = (away < 1.0) & (height > 0.25 * height.max())
    phase = TWO_PI * ((atom.x @ q.T + grid) @ np.array(waves).T)
    design = np.hstack([np.ones((len(grid), 1)), np.sin(phase), np.cos(phase)])
    n = len(waves)
    low = float(max(height.min(), 0) / height.max())
    if use.sum() < 2 * (2 * n + 1):
        return np.zeros((n, 2, 3)), np.zeros(3), low
    fit = np.linalg.lstsq(design[use], (x - atom.x)[use], rcond=None)[0]
    return np.stack([fit[1:n + 1], fit[n + 1:]], axis=1), fit[0], low


# A project from the data alone ----------------------------------------------------------------
RANDOM = 0.28            # a model of a powder that disagrees by more says nothing
HIGH = 0.40              # and one of a crystal that is refined little


@dataclass
class Solution:
    candidates: list                 # that fit, the chosen one first
    undecided: list                  # groups of the same order that fit as well
    density: Solved
    structure: Structure
    R: float                         # of the flipping
    missing: dict                    # contents that found no peak
    changes: dict                    # label: lowest over highest density along t
    formula_units: int
    tested: list                     # (R value, order of the Laue group) of every run
    doubt: str = ""                  # why this is hardly the structure
    pairs: list = field(default_factory=list)        # labels of the atoms that share a site
    steps: dict = field(default_factory=dict)        # label: how the atom comes, goes or jumps
    reached: float = np.inf          # wR2 of the modulated model of a crystal
    fractions: list = None           # of the domains of a twin after the first, refined with it

    @property
    def group(self):
        return self.candidates[0]


def powder_groups(rotations):
    """The Laue groups of the crystal system of a lattice with these rotations: which of them it
    is, a powder does not tell."""
    full = len(rotations)
    return [g for g in subgroups(rotations) if len(g) == full or full == 48 and len(g) == 24 and
            _has_order(g, 3) or full in (12, 24) and _has_order(g, 3) or
            full == 16 and _has_order(g, 4)]


def _has_order(group, n):
    one = np.eye(3, dtype=int)
    return any((np.linalg.matrix_power(m[:3, :3], n) == one).all() and
               not any((np.linalg.matrix_power(m[:3, :3], k) == one).all() for k in range(1, n))
               for m in group)


def solve(cell, H, I, contents, q=None, radiation="xray", wavelength=None, Z=None, name=None,
          tries=12, cycles=300, level=1.0, seed=0, harmonics=None, waves=None, log=None,
          shared=None, laue=None, models=None, again=3, sigma=None):
    """A structure from the intensities I of the reflections H and the formula of the crystal.

    For a powder or a twin, `shared` stands for H and I, and `laue` are the groups of rotations that
    the intensities of a single crystal can have.

    Random starts are made until one gives phases with the full symmetry of the intensities, or
    three do but for the inversion, at most `tries` of them. `contents` of a single crystal can
    also be a list of its elements, without their numbers. `name`: the space group (of the
    average structure), if it is known, or a list of those that it can be. In a dictionary
    `models` the best model of a powder is kept for each group and number of formula units, and
    starts that fell flat do not count. `again`: with several modulation vectors, how
    many more searches there can be while the model does not fit."""
    cell = cell if isinstance(cell, Cell) else Cell(*cell)
    contents, given = list(contents) if isinstance(contents, (list, tuple)) else \
        formula(contents), Z
    twin = q is None and shared is not None and shared.domain is not None and sigma is not None
    if isinstance(contents, list) and not twin and (shared is not None or q is not None):
        raise ValueError("a powder and a modulated crystal need the formula (--contents), not "
                         "only the elements")
    vectors = None if q is None else np.atleast_2d(np.asarray(q, float))
    dim = 3 if q is None else 3 + len(vectors)
    if q is not None and shared is not None and shared.peaks:
        from .modulate import solve_modulated
        return solve_modulated(cell, contents, q, shared, radiation, wavelength, Z, name, tries,
                               cycles, level, seed, harmonics, waves, log)
    H = np.asarray(H if shared is None else shared.H)
    H = H.round().astype(int)[:, :dim]
    if q is not None and not H[:, 3:].any():
        raise ValueError("there are no satellites, so leave q out")
    if laue is None:
        rotations = [R[:dim, :dim] for R in lattice_rotations(cell, vectors)]
        laue, _ = diffraction_groups(H, np.asarray(I, float), rotations)
    if q is None and shared is None:
        from .single import solve_crystal
        return solve_crystal(cell, H, I, contents, laue, radiation, wavelength, Z, name, tries,
                             cycles, level, seed, log, sigma)
    apart = None
    if twin:
        from .twinned import RIGHT, solve_twin
        apart, R = solve_twin(cell, shared, contents, laue, sigma, radiation, wavelength, Z, name,
                              tries, cycles, level, seed, log)
        if R < RIGHT or isinstance(contents, list):
            return apart
        if log:
            log("that is not certain; now the spots are divided while the phases are found")
    # the group of a powder is mostly known from what is absent: it is put where it fits best
    placed, names = shared is not None and shared.peaks, name or None
    if placed:
        kind = {sg: {(sign * R).tobytes() for R, _ in rows for sign in (1, -1)}
                for sg, rows, *_ in settings()}
        of = [{R[:3, :3].tobytes() for R in group} for group in laue]
        if name:
            names = [full_name(n) for n in ([name] if isinstance(name, str) else name)]
        elif shared.fitted is not None:
            kinds = extinctions(cell, shared, [R for group in laue for R in group])
            kinds = [(e, n, [sg for sg in some if kind[sg] in of]) for e, n, some in kinds]
            kinds = [k for k in kinds if k[2]]
            kinds = [k for k in kinds if k[0] > kinds[0][0] - 7]
            names = [sg for *_, some in kinds for sg in some]
            if log:
                for _, n, some in kinds:
                    log(f"{n} peaks are empty in " + ", ".join(some[:8]) +
                        (f" and {len(some) - 8} more groups" if len(some) > 8 else ""))
        placed = bool(names)
        if placed:
            shared = shared.without(forbidden(names, H))
            H = shared.H[:, :dim]
    best, tested, judged, alike, laue_groups = None, [], [], 0, laue
    heavy = sum(n for k, n in contents.items() if k not in ("H", "D"))
    lengths = {k: complex(scattering_factor(k, 0.0, radiation)).real for k in contents}
    signed = np.sign(sum(n * lengths[k] ** 3 for k, n in contents.items())) \
        if radiation == "neutron" and min(lengths.values()) < 0 else 0
    setups, settled = [], 0
    for group in laue:
        if shared is None:
            every, mean = expanded(H, I, group)
            flip = Flipping(cell, vectors, every, np.sqrt(mean), signed=signed)
        else:
            one = Shared(H, shared.spot, shared.weight, shared.I, shared.peaks)
            every, number, A = one.sets(group)
            mean = divide(A, one.I, np.full(A.shape[1], one.I.mean()), 50)[number]
            flip = Flipping(cell, vectors, every, np.sqrt(mean), sets=(number, A, one.I),
                            fine=2 if shared.peaks else 1, signed=signed)
            # light atoms alone need the sharper way, heavy ones are lost in it
            sharper = (group, every, Flipping(cell, vectors, every, np.sqrt(mean),
                                              sets=(number, A, one.I), sharp=True, fine=2,
                                              signed=signed))
            if shared.peaks:
                setups.append(sharper)
        setups.append((group, every, flip))
        if shared is not None and not shared.peaks and q is None:
            setups.append(sharper)
    size = {k: abs(complex(scattering_factor(k, 0.0, radiation))) * n for k, n in contents.items()}

    def modelled(every, F, chosen):
        """[(disagreement, formula units, atoms, what is missing)], the density, the group."""
        group = SuperspaceGroup(chosen.operations, q)
        density = Solved(cell, group, radiation, wavelength, every, F, chosen.origin)
        out = []
        for z in [Z] if Z else units(contents, cell.volume, len(group)):
            atoms, missing = find_atoms(density, {k: n * z for k, n in contents.items()})
            if shared is not None and shared.peaks:
                atoms = exact(group, atoms, z)
                out.append((judged_fit(Structure(cell, group, atoms, radiation, wavelength),
                                       missing, z), z, atoms, missing))
                continue
            trial = Structure(cell, group, atoms, radiation, wavelength)
            misfit = disagreement(trial, every, abs(F)) if shared is None else \
                disagreement(trial, H, np.sqrt(shared.I), shared)
            # atoms that found no peak count against it
            misfit *= 1 + sum(size[k] * n / (contents[k] * z) for k, n in missing.items()) \
                / sum(size.values())
            out.append((misfit, z, atoms, missing))
        return out, density, group

    def recycled(group, z, atoms, missing, misfit, rounds=8):
        """Atoms from maps with the phases of the atoms before, as long as they fit the sums
        better: the intensities of each sum are divided as these atoms have them. This finds
        the light atoms beside heavy ones."""
        wanted = {k: n * z for k, n in contents.items()}
        rows = shared.rows(np.arange(len(H)))
        both, at = np.unique(np.vstack([H, -H]), axis=0, return_index=True)
        atoms = polished(group, atoms)
        misfit = min(misfit, judged_fit(Structure(cell, group, atoms, radiation, wavelength),
                                        missing, z))
        for _ in range(rounds):
            trial = Structure(cell, group, atoms, radiation, wavelength)
            Fc = trial.structure_factors(np.pad(H, ((0, 0), (0, group.dimension - dim))))[0]
            size = abs(Fc)
            sums = rows @ size**2
            Fo = size * np.sqrt((shared.I / np.where(sums > 0, sums, 1))[shared.spot])
            Fo *= (size @ Fo) / max(Fo @ Fo, 1e-30)
            F = np.maximum(2 * Fo - size, 0) * np.exp(1j * np.angle(Fc))
            density = Solved(cell, group, radiation, wavelength, both, np.r_[F, F.conj()][at],
                             np.zeros(dim))
            try:
                new, lost = find_atoms(density, wanted)
            except ValueError:
                break
            new = polished(group, exact(group, new, z))
            now = judged_fit(Structure(cell, group, new, radiation, wavelength), lost, z)
            if now >= misfit - 1e-4:
                break
            atoms, missing, misfit = new, lost, now
        return atoms, missing, misfit

    def polished(group, atoms, rounds=8):
        """The atoms moved to where they fit the sums best, by least squares on the square roots
        of the sums with a scale and one displacement factor: a maximum of a map with rough
        phases can lie a few tenths of an Angstrom off."""
        import copy
        trial = Structure(cell, group, copy.deepcopy(atoms), radiation, wavelength)
        moved = np.array([n.rsplit(".", 1)[1] in ("x", "y", "z") for n in trial.names])
        full = np.pad(H, ((0, 0), (0, group.dimension - dim)))
        rows, s2 = shared.rows(np.arange(len(H))), cell.stol(H[:, :3]) ** 2
        observed, lengths = np.sqrt(shared.I), np.tile(cell.lengths, moved.sum() // 3)

        def residual(B, derivatives=False):
            I, dI = trial.intensity(full, derivatives)
            damp = np.exp(-2 * B * s2)
            S = np.maximum(rows @ (I * damp), 1e-12)
            c = np.sqrt(S) @ observed / S.sum()
            r = observed - c * np.sqrt(S)
            if not derivatives:
                return r, None
            J = np.column_stack([rows @ (dI[:, moved] * damp[:, None]) / lengths,
                                 rows @ (I * damp * -2 * s2)])
            return r, c * J / (2 * np.sqrt(S))[:, None]

        B, damping = 0.0, 1e-2
        p = trial.get()
        r, J = residual(B, True)
        for _ in range(rounds):
            N = J.T @ J
            step = np.linalg.lstsq(N + damping * np.diag(np.diag(N) + 1e-12), J.T @ r, rcond=None)[0]
            shift = step[:-1].reshape(-1, 3)                       # in Angstrom along the axes
            shift *= np.minimum(1, 0.25 / np.maximum(abs(shift).max(axis=1, keepdims=True), 1e-12))
            new = p.copy()
            new[moved] += shift.ravel() / lengths
            trial.set(new)
            r_new, _ = residual(B + step[-1])
            if r_new @ r_new < r @ r:
                p, B, damping = trial.get(), B + step[-1], damping / 3
                if (r @ r - r_new @ r_new) < 1e-4 * (r @ r):
                    break
                r, J = residual(B, True)
            else:
                trial.set(p)
                damping *= 10
        trial.set(p)
        return trial.atoms

    def judged_fit(trial, missing, z):
        """The disagreement, more for atoms that found no peak and those that the formula has not."""
        if models is not None:                       # occupancies may be modulated
            from .modulate import shared_sites
            atoms, _ = shared_sites(trial.atoms, {k: n * z for k, n in contents.items()}, trial)
            trial = Structure(cell, trial.group, atoms, radiation, wavelength)
            missing = {k: n for k, n in missing.items() if k not in {a.element for a in atoms}}
        misfit = disagreement(trial, H, np.sqrt(shared.I), shared)
        wrong = {**surplus(trial.atoms, trial.group, {k: n * z for k, n in contents.items()}),
                 **missing}
        return misfit * (1 + sum(size[k] * n / (contents[k] * z) for k, n in wrong.items())
                         / sum(size.values()))

    def exact(group, atoms, z):
        """The atoms without those that the formula has no room for."""
        return trimmed(atoms, group, {k: n * z for k, n in contents.items()},
                       lambda some: disagreement(Structure(cell, group, some, radiation, wavelength),
                                                 H, np.sqrt(shared.I), shared))

    if placed:
        wanted = {frozenset(kind[sg]) for sg in names or ()}
        setups = [t for t in setups if {R[:3, :3].tobytes() for R in t[0]} in wanted] or setups
    rng, model = np.random.default_rng(seed), None
    rivals = []                                      # the best model of each group, for a twin
    flat = 0
    for turn in range(tries if models is None else 4 * tries):
        if models is not None and turn - flat >= tries:
            break
        laue, every, flip = setups[turn % len(setups)]
        G, R = flip.run(rng, max(cycles, 1500) if flip.fine > 1 else cycles, level)
        if R == 0:
            tested.append((R, len(laue)))
            flat += 1
            if log:
                log(f"start {turn + 1}: the density fell flat")
            continue
        F = flip.factors(G)
        phases = Phases(every, F, laue)
        found = ranked(space_groups(phases, vectors, names, 0.0 if placed else 0.5))
        # the inversion always is among the rotations of the intensities, in the crystal it need
        # not be
        turned = len({op.R[:3, :3].tobytes() for op in found[0].operations}) if found else 0
        both = {(sign * op.R[:3, :3]).tobytes() for op in found[0].operations
                for sign in (1, -1)} if found else ()
        # as good as another group of the same order: these phases do not decide
        open_ = [c.name for c in found[1:] if c.order == found[0].order and
                 c.mean >= found[0].mean - 0.02 and not c.same_as(found[0])]
        full = len(both) == len({R[:3, :3].tobytes() for R in laue}) and not open_
        tested.append((R, len(laue)))
        if log:
            log(f"start {turn + 1}: R = {R:.3f}, " +
                (f"{found[0].name}, agreement {found[0].score:.2f}"
                 + (f", or {', '.join(open_)}" if open_ else "") if found else "no symmetry"))
        if shared is not None:
            # sums tell less about the phases: the atoms that a group leads to have to decide
            trying = sorted(found, key=lambda c: -c.mean) if placed else \
                [c for c in found if c.same_as(found[0]) or c.name in open_ or
                 c.order < found[0].order and c.mean > found[0].mean + 0.05]
            for c in trying[:8]:
                trials, density, group = modelled(every, F, c)
                misfit, z, atoms, missing = min(trials, key=lambda t: t[:2])
                if shared.peaks:
                    # what the maps add can tell the numbers of formula units apart
                    grown = [(*recycled(group, z, atoms, missing, misfit), z)
                             for misfit, z, atoms, missing in sorted(trials, key=lambda t: t[:2])[:3]]
                    atoms, missing, misfit, z = min(grown, key=lambda t: (t[2], t[3]))
                    for one in grown if models is not None else ():
                        if one[2] < models.get((c.name, one[3]), (np.inf,))[0]:
                            models[c.name, one[3]] = one[2], one[0], one[1], c, group
                # a group with half the operations has twice the freedom
                key = -misfit / c.order**0.2
                judged.append((key, c))
                rest = [other for other in found if other is not c]
                one = (key, every, F, [c, *rest], R, []), \
                    ((misfit, z, atoms, missing), trials, density, group)
                if q is not None:
                    same = [k for k, (b, _) in enumerate(rivals) if b[3][0].same_as(c)
                            or b[3][0].name == c.name]
                    if not same:
                        rivals.append(one)
                    elif key > rivals[same[0]][0][0]:
                        rivals[same[0]] = one
                if best is None or key > best[0]:
                    best, model = one
                    if log:
                        log(f"  the best so far: {c.name}, its atoms disagree by {misfit:.3f}")
            alike = sum(c.same_as(best[3][0]) or c.name == best[3][0].name for key, c in judged
                        if key > 1.1 * best[0]) if best else 0
            if alike >= 3 and turn + 1 >= 2 * len(setups) and models is None and not (
                    shared.peaks and model and model[0][0] > RANDOM):
                break
            continue
        key = (full, turned, not open_, found[0].mean if found else 0, -R)
        if best is None or key > best[0]:
            best = key, every, F, found, R, open_
        # noise can hide the inversion in one start, so that a group without it needs three
        settled += full
        if best[0][0] and turn + 1 >= len(setups) and \
                (settled >= 3 or best[0][1] == len(both) and full):
            break
    if shared is None and q is None and not (best and best[0][0]):
        from .dual import solve_dual
        z = Z or min(units(contents, cell.volume, len(laue_groups[0]) // 2),
                     key=lambda z: abs(np.log(cell.volume / (17 * z * heavy))))
        other = solve_dual(cell, H, np.asarray(I, float), laue_groups, z * heavy, rng, name,
                           log=log)
        if other is not None:
            value, sg, operations, every, F = other
            best = 0, every, F, [Candidate(sg, operations, np.zeros(3), np.ones(1), np.ones(0),
                                           sum((op.R3 == np.eye(3)).all() for op in operations))], \
                1 - value, []
    _, every, F, found, R, open_ = best or (0, None, None, [], 1, [])
    if not found:
        raise ValueError(f"no solution in the space group {name}" if isinstance(name, str) else
                         "no solution was found; try more starts")
    chosen = found[0]
    if model:                                        # as it was judged, with what the maps added
        kept, trials, density, group = model
    else:
        trials, density, group = modelled(every, F, chosen)
    if log and not Z:
        for misfit, z, atoms, _ in trials:
            log(f"{z:g} formula units: {len(atoms)} atoms, disagreement {misfit:.3f}")
    _, Z, atoms, missing = min(trials, key=lambda t: t[:2])
    if model:
        _, Z, atoms, missing = kept
        if missing and not shared.peaks and q is None:      # light atoms beside heavy ones
            atoms, missing, _ = recycled(group, Z, atoms, missing, kept[0])
    changes, steps, reached, fractions = {}, {}, np.inf, None
    if q is None:
        structure = Structure(cell, group, atoms, radiation, wavelength)
        for i in range(len(atoms)):
            structure.symmetrise(i)
    else:
        from .crenels import GOOD, POOR, Trials, TwinTrials, discontinuous, path

        def waved(chosen, density, group, atoms, z, missing, below=np.inf):
            """The atoms with waves, or what describes them better, refined against the data.
            Nothing more is tried if waves alone fit worse than `below`."""
            highest = int(abs(H[:, 3:]).max())
            if group.d > 1:
                group = SuperspaceGroup(chosen.operations, q, waves=np.eye(group.d, dtype=int)
                                        if waves is None else waves)
                orders = np.asarray(group.waves)
            else:
                orders = np.arange(1, (harmonics or min(highest, 2)) + 1)[:, None]
            changes = {}
            for a in atoms:
                a.disp, shift, changes[a.label] = follow(density, a, orders)
                a.x = a.x + shift
                a.names = a._names()
            structure = Structure(cell, group, atoms, radiation, wavelength)
            for i in range(len(atoms)):
                structure.symmetrise(i)
            trials = Trials(structure, H, I) if shared is None else TwinTrials(structure, shared)
            if below < np.inf and trials.fit(structure)[0] > below:
                return None
            structure, steps, missing = discontinuous(
                density, structure, trials, len(orders), {k: n * z for k, n in contents.items()},
                missing, log=log)
            for a in structure.atoms:                # they may be others now
                height = path(density, a.x).height
                changes[a.label] = float(height.min() / height.max())
            return (trials.reached, structure, changes, steps, missing, trials.fractions,
                    trials.alone)

        if shared is None:
            reached, structure, changes, steps, missing, fractions, _ = waved(
                chosen, density, group, atoms, Z, missing)
        else:
            # the average structures hardly tell the groups of a twin apart, but the models with
            # satellites do; among those that fit alike the one with the highest symmetry
            fits, below = [], np.inf
            rivals = sorted(rivals, key=lambda t: -t[0][0])[:3]
            for (_, every, F, found, R, _), (kept, _, density, group) in sorted(
                    rivals, key=lambda t: -t[0][3][0].order):
                if log and len(rivals) > 1:
                    log(f"{found[0].name}:")
                result = waved(found[0], density, group, *kept[2:3], kept[1], kept[3], below)
                if result is None:                      # its freedom explains little
                    continue
                fits.append((result, found, density, R, kept[1]))
                if result[0] < GOOD:
                    break
                below = 0.75 * result[-1]
            least = min(fit[0][0] for fit in fits)
            best, found, density, R, Z = next(f for f in fits if f[0][0] <= 1.1 * least)
            reached, structure, changes, steps, missing, fractions, _ = best
            chosen, open_ = found[0], []
            alike = sum(c.same_as(chosen) or c.name == chosen.name for _, c in judged)
    doubt = ""
    if shared is not None:
        if len(chosen.operations) == chosen.centring:
            doubt = "no symmetry was found"
        elif alike < 2 and tries > 1 and (q is None or reached > POOR) and not (
                shared.peaks and model and model[0][0] < RANDOM / 2):
            doubt = "only one of the starts gave this group"
        elif shared.peaks and model and model[0][0] > RANDOM:
            doubt = f"the atoms disagree with the intensities by {model[0][0]:.2f}, nearly as " \
                    "atoms anywhere would"
        elif sigma is not None and q is None and model and model[0][0] > HIGH:
            doubt = f"the atoms disagree with the intensities by {model[0][0]:.2f}"
    solution = Solution(found, open_, density, structure, R, missing, changes, int(Z), tested,
                        doubt, steps=steps, fractions=fractions, reached=reached)
    if q is None:
        return solution
    for more in range(1, 1 + again if len(vectors) > 1 else 1):
        if solution.reached <= POOR:
            break
        if log:
            log(f"the model does not fit (wR2 = {solution.reached:.3f}): another search")
        try:
            other = solve(cell, H, I, contents, q, radiation, wavelength, given, name, tries,
                          cycles, level, seed + more, harmonics, waves, log, shared, laue_groups,
                          again=0)
        except ValueError:
            continue
        if other.reached < solution.reached:
            solution = other
    return solution
