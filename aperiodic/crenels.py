"""Atoms that come, go or jump along t, from the density of a solved modulated structure.

`solve` follows each atom along t and describes what it sees with harmonic waves. Those are slow to
describe an atom that is there for a part of x4 only (a crenel), one that jumps between two places
that a symmetry operation relates, or one whose displacement grows evenly and then jumps back (a
sawtooth, here a crenel of width 1). The density along t suggests which atoms these are and where
the steps lie; each suggestion is refined for a few cycles against all intensities beside the
model with waves, and taken if it fits clearly better.

With several modulation vectors a step can lie across x4, x5 or a sum of them: a strip in the plane
of x4 and x5. An atom can be limited by as many strips as there are vectors. The intensities are
those of a single crystal (`Trials`), of a twin (`TwinTrials`) or the pattern of a powder
(`modulate.PowderTrials`).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.polynomial import legendre as polynomials

from .data import Components, Reflections, merge
from .kernels import wave_sums
from .refine import Refinement, Twin
from .scattering import scattering_factor
from .solve import Solved, follow
from .structure import TWO_PI, Atom, Structure
from .symmetry import SuperspaceGroup

STEPS = {1: 48, 2: 24, 3: 12}            # phases t along each modulation vector
GOOD = 0.05                              # wR2 with nothing left to explain, at Trials' esds
POOR = 0.15                              # and one that calls for a second look
REACH = 0.8                              # Angstrom around the atom in which it may move
FINE = 0.1                               # Angstrom between the points where it is looked for
SHARE = 0.5                              # of the changes of the density that a crenel explains


@dataclass
class Path:
    """An atom along t: x4 ... of the average position, in rows, the highest density near it, and
    where."""
    x4: np.ndarray
    height: np.ndarray
    x: np.ndarray

    def between(self, strips, edges):
        """Which phases lie in all the strips, and where across each, from -1 to 1."""
        edges = np.reshape(edges, (-1, 2))
        away = self.x4 @ np.asarray(strips).T - edges[:, 0]
        xi = 2 * ((away + 0.5) % 1 - 0.5) / edges[:, 1]
        return (abs(xi) < 1).all(axis=1), xi


def path(density, x):
    """How the density near the position x changes along t. What lies nearer to an equivalent
    position than to x belongs to that one."""
    group, direct = density.structure.group, density.structure.cell.direct
    back, q = np.linalg.inv(direct), group.vectors
    n = int(round(REACH / FINE))
    ball = np.array(list(product(np.arange(-n, n + 1), repeat=3)))
    images = np.array([op.R3 @ x + op.v[:3] for op in group.operations]) - x
    images = (images - np.round(images)) @ direct
    images = images[np.linalg.norm(images, axis=1) > 0.05]
    size = np.linalg.norm(ball * FINE, axis=1)
    use = size <= REACH
    for y in images:
        use &= np.linalg.norm(ball * FINE - y, axis=1) > size - 0.05
    steps = STEPS[group.d]
    t = np.array(list(product(np.arange(steps), repeat=group.d))) / steps
    height = np.full((len(ball), len(t)), -np.inf)
    height[use] = Layers(density, t).at(x + ball[use] * FINE @ back)
    top, every = height.argmax(axis=0), np.arange(len(t))
    best, highest = ball[top].astype(float), height[top, every]
    for axis, one in enumerate(((2 * n + 1)**2, 2 * n + 1, 1)):      # a parabola along each axis
        inner = abs(best[:, axis]) < n - 0.5
        lower = height[np.where(inner, top - one, top), every]
        upper = height[np.where(inner, top + one, top), every]
        good = inner & np.isfinite(lower) & np.isfinite(upper)
        lower, upper = np.where(good, lower, 0), np.where(good, upper, 0)
        bend = 2 * height[top, every] - lower - upper
        good &= bend > 0
        slope = np.where(good, upper - lower, 0) / 2
        best[:, axis] += slope / np.where(good, bend, 1)
        highest += slope**2 / (2 * np.where(good, bend, 1))
    best, top = best * FINE, highest
    return Path((q @ x + t) % 1, np.maximum(top, 0), x + best @ back)


class Layers:
    """The density in physical space at phases t, one sum for each kind of satellites."""

    def __init__(self, density, t):
        orders, of = np.unique(density.H[:, 3:], axis=0, return_inverse=True)
        rows = np.argsort(of.ravel(), kind="stable")
        self.start = np.searchsorted(of.ravel()[rows], np.arange(len(orders))).tolist()
        self.K = density.structure.group.scattering(density.H)[rows]
        self.c = (density.weight * density.c)[rows]
        self.turn = np.exp(-1j * TWO_PI * orders @ t.T)

    def at(self, y):
        """At points y (n, 3), for all phases."""
        return (wave_sums(self.K, self.c, y, self.start) @ self.turn).real


# Strips ---------------------------------------------------------------------------------------
def directions(d):
    """Along which combinations of x4, x5 ... steps are looked for, the simple ones first."""
    rows = [n for n in product((1, 0, -1), repeat=d) if next((k for k in n if k), 0) == 1]
    return np.array(sorted(rows, key=lambda n: sum(map(abs, n))))


def strip(p):
    """(strips, edges, share): the parts of x4, x5 ... that hold most of the density along a path,
    (centre, width) of each, and the share of the changes of the density that they explain."""
    d = p.x4.shape[1]
    steps = STEPS[d]
    centres, widths = np.arange(2 * steps) / (2 * steps), np.arange(3, steps - 2) / steps
    if d == 3:
        widths = np.arange(2, steps - 1) / steps
    h = p.height - p.height.mean()

    def across(n, within):
        """The best strip along n beside the others, `within` which the atom is."""
        off = abs((p.x4 @ n - centres[:, None] + 0.5) % 1 - 0.5)
        inside = 1.0 * (off < widths[:, None, None] / 2) * within
        inside -= inside.mean(axis=2, keepdims=True)
        got = inside @ h
        share = got * abs(got) / np.maximum((inside**2).sum(axis=2) * (h @ h), 1e-30)
        w, c = np.unravel_index(share.argmax(), share.shape)
        return float(share[w, c]), (float(centres[c]), float(widths[w]))

    found = []
    for n in directions(d):
        share, edge = across(n, 1.0)
        found.append((share, [n], [edge]))
    best = max(found, key=lambda f: f[0])
    for m in range(2, d + 1):                        # two strips where one is not enough
        more = []
        for _, strips, edges in sorted(found, key=lambda f: -f[0])[:4]:
            for n in directions(d):
                if np.linalg.matrix_rank([*strips, n]) < m:
                    continue
                rows, sides = [*strips, n], [*edges, (0.0, 1.0)]
                for k in [m - 1, *range(m), *range(m)]:
                    rest = [i for i in range(m) if i != k]
                    within, _ = p.between([rows[i] for i in rest], [sides[i] for i in rest])
                    share, sides[k] = across(rows[k], within)
                more.append((share, rows, sides))
        found = more
        new = max(found, key=lambda f: f[0], default=(0,))
        if 1 - new[0] > 0.6 * (1 - best[0]) or new[0] < SHARE:
            break
        best = new
    share, strips, edges = best
    return np.array(strips), np.array(edges), share


def closed(group, x, strips, edges, direct, whole=False):
    """The strips with those that the operations of the group turn them into. Another atom of the
    orbit has these, so this one gets them with width 1, which limits nothing; but if the operation
    keeps the place x, it is the same atom and has the same width along both. `whole`: also what
    it takes to have a direction across each of x4, x5 ..."""
    strips, edges = [np.array(n) for n in strips], [tuple(e) for e in edges]

    def add(k):
        while k < len(strips):
            for op in group.operations:
                n = np.round(strips[k] @ np.linalg.inv(op.E)).astype(int)
                away = op.R3 @ x + op.v[:3] - x
                same = np.linalg.norm((away - np.round(away)) @ direct) < 0.02
                at = next((i for i, m in enumerate(strips) if (m == n).all() or (m == -n).all()),
                          None)
                edge = (0.0, 1.0)
                if same and edges[k][1] < 1:
                    edge = (edges[k][0] + n @ (op.R[3:, :3] @ x + op.v[3:])) % 1, edges[k][1]
                if at is None:
                    strips.append(n), edges.append(edge)
                elif edges[at][1] == 1 and edge[1] < 1:
                    sign = 1 if (strips[at] == n).all() else -1
                    edges[at] = (sign * edge[0]) % 1, edge[1]
            k += 1
    add(0)
    for n in np.eye(group.d, dtype=int) if whole else ():
        if np.linalg.matrix_rank([*strips, n]) > np.linalg.matrix_rank(strips):
            strips.append(n), edges.append((0.0, 1.0))
            add(len(strips) - 1)
    return np.array(strips), np.array(edges)


def _limited(strips, edges):
    """The arguments of an `Atom` for these strips."""
    if strips.shape[1] == 1:
        return {"crenel": tuple(edges[0])}
    return {"crenel": edges, "strips": strips}


def along(p, strips, edges, rows, direct):
    """(x, Legendre waves, misfit): polynomials through the path of an atom across its strips."""
    inside, xi = p.between(strips, edges)
    xi, m = xi[inside], len(strips)
    if m > strips.shape[1] or np.linalg.matrix_rank(strips) < m:
        return p.x[inside].mean(axis=0), np.zeros((0, 2, 3)), np.inf
    terms = min(2 * rows, max(int(round(inside.sum() ** (1 / m))) // 3 - 1, 0))
    x, w = p.x[inside], np.sqrt(p.height[inside] + 1e-3 * p.height.max())
    design = np.hstack([np.ones((len(x), 1))] + [
        polynomials.legvander(xi[:, k], terms)[:, 1:] for k in range(m)])
    fit = np.linalg.lstsq(design * w[:, None], x * w[:, None], rcond=None)[0]
    waves = np.zeros((m, 2 * rows, 3))
    waves[:, :terms] = fit[1:].reshape(m, terms, 3)
    off = ((design @ fit - x) @ direct) * w[:, None]
    # P1 and P2 of each strip, then P3 and P4
    waves = waves.reshape(m, rows, 2, 3).transpose(1, 0, 2, 3).reshape(m * rows, 2, 3)
    return fit[0], waves, float((off**2).sum() / (w**2).sum())


def _halves(structure, atom, n):
    """Whether an operation that keeps the average position relates two halves of x4, or of the
    combination n of x4, x5 ..."""
    return any(abs(n @ op.v[3:] % 1 - 0.5) < 1e-6 and (n @ np.round(np.linalg.inv(op.E)) == n).all()
               and np.linalg.norm(_nearest(op.R3 @ atom.x + op.v[:3] - atom.x)
                                  @ structure.cell.direct) < 0.02
               for op in structure.group.operations)


def suggestions(density, atom, rows):
    """[(what, atom)]: other ways to describe an atom with waves, from its density along t."""
    group, direct = density.structure.group, density.structure.cell.direct
    d, waves = group.d, group.harmonics(rows)
    p = path(density, atom.x)
    U, out = float(atom.U[0]), []

    def add(what, x, **modulation):
        out.append((what, Atom(atom.label, atom.element, x, U, **modulation)))

    def limited(what, strips, edges, rows, whole=False):
        strips, edges = closed(group, atom.x, strips, edges, direct, whole)
        x, disp, off = along(p, strips, edges, rows, direct)
        if np.isfinite(off):
            add(what, x, disp=disp, legendre=True, **_limited(strips, edges))
        else:                                        # too many strips for polynomials on each
            add(what, atom.x, disp=atom.disp, **_limited(strips, edges))

    strips, edges, share = strip(p)
    if p.height.min() < 0.4 * p.height.max() and share > SHARE:
        limited("a crenel", strips, edges, 1)
        if d > 1:
            closed_too, _ = closed(group, atom.x, strips, edges, direct)
            if len(closed_too) < d:                  # and moves along the others
                limited("a crenel", strips, edges, 1, True)
        occ = np.zeros((len(waves), 2))
        for n, (centre, width) in zip(strips, edges):
            for k, sign in ((k, s) for k, m in enumerate(waves) for s in (1, -1)
                            if (m == s * n).all()):
                occ[k] = np.array([sign * np.sin(TWO_PI * centre), np.cos(TWO_PI * centre)]) \
                    * np.sin(np.pi * width) * 2 / np.pi
        add("an occupational wave", atom.x, occ=float(np.prod(edges[:, 1])), disp=atom.disp,
            occ_mod=occ[:1] if d == 1 else occ)
        return out
    centres = np.arange(STEPS[d]) / STEPS[d]
    phase = TWO_PI * p.x4 @ waves.T
    design = np.hstack([np.ones((len(phase), 1)), np.sin(phase), np.cos(phase)])
    w = np.sqrt(p.height + 1e-3 * p.height.max())[:, None]
    fit = np.linalg.lstsq(design * w, p.x * w, rcond=None)[0]
    smooth = (((design @ fit - p.x) @ direct * w) ** 2).sum() / (w**2).sum()
    order = rows if d == 1 else 1

    def best(width, use):
        """(misfit, x, strips, edges, waves) of the best place for the step."""
        tried = []
        for n in use:
            for c in centres:
                strips, edges = closed(group, atom.x, [n], [(c, width)], direct, d > 1)
                x, disp, off = along(p, strips, edges, order, direct)
                tried.append((off, len(tried), x, strips, edges, disp))
        return min(tried, default=(np.inf, 0, atom.x, None, None, None))

    # two halves of the strip on both sides of the special position
    off, _, x, strips, edges, disp = best(0.5, [n for n in directions(d)
                                                if _halves(density.structure, atom, n)])
    if off < 3 * smooth + 1e-3 and np.linalg.norm((x - atom.x) @ direct) > 0.05:
        add("a jump between two places", x, disp=disp, legendre=True, **_limited(strips, edges))
    if np.ptp((p.x - p.x.mean(axis=0)) @ direct, axis=0).max() > 0.15:
        off, _, x, strips, edges, disp = best(1.0, directions(d))
        if off < 2 * smooth:
            add("a sawtooth", x, disp=disp, legendre=True, **_limited(strips, edges))
    return out


def _nearest(d):
    return d - np.round(d)


def sites(density, wanted, rows, turns=False):
    """(atoms, what is missing) from the maxima of the density in superspace, some of them there
    for a part of x4 only. The average structure shows half an atom for one that is there for half
    of x4; the height of the maximum is that of the whole atom, and tells its element.
    `turns`: two elements can take turns on one site."""
    group, direct = density.structure.group, density.structure.cell.direct
    size = {k: float(abs(scattering_factor(k, 0.0))) for k in wanted}
    left = {k: wanted[k] for k in sorted(wanted, key=lambda k: -size[k])}
    atoms, taken, number = [], np.zeros((0, 3)), {}
    count = int(np.ceil(sum(wanted.values()) / len(group))) * 4 + 8
    shape = None
    if group.d > 1:                                  # a coarse grid is enough to start from
        shape = (*density.average().shape(),
                 *(max(8, 2 * int(m) + 2) for m in abs(density.H[:, 3:]).max(axis=0)))
    for peak in density.peaks(count, shape):
        x = peak["x"][:3]
        for _ in range(3):                           # onto the site that it is close to
            images = np.array([op.R3 @ x + op.v[:3] for op in group.operations])
            images = x + _nearest(images - x)
            own = np.linalg.norm((images - x) @ direct, axis=1) < 0.5
            x = images[own].mean(axis=0)
        if (np.linalg.norm(_nearest(taken - x) @ direct, axis=1) < 0.9).any():
            continue
        p = path(density, x)
        strips, edges, share = strip(p)
        width = float(np.prod(edges[:, 1]))
        whole = p.height.min() > 0.4 * p.height.max() or share < SHARE
        full = len(images) / own.sum()               # atoms in the cell, if it is there for all t
        some = full * (1 if whole else width)
        name = next((n for n, m in left.items() if m > 0.6 * some), None)
        if turns and share > 0.6 and len(strips) == 1:
            pairs = [(abs(left[a] / full - width) + abs(left[b] / full - 1 + width), a, b)
                     for k, a in enumerate(left) for b in list(left)[k + 1:]]
            off, a, b = min(pairs, default=(1, None, None))
            if off < 0.2:
                centre = edges[0, 0]
                for name, c, w in ((a, centre, width), (b, centre + 0.5, 1 - width)):
                    number[name] = number.get(name, 0) + 1
                    atoms.append(_strip_atom(density, p, f"{name}{number[name]}", name, x, strips,
                                             np.array([[c % 1, w]])))
                    left[name] -= full * w
                taken = np.vstack([taken] + [op.R3 @ x + op.v[:3] for op in group.operations])
                continue
        if name is None:
            continue
        number[name] = number.get(name, 0) + 1
        label = f"{name}{number[name]}"
        if whole:
            atom = Atom(label, name, x, 0.02)
            atom.disp, shift, _ = follow(density, atom, group.harmonics(rows))
            atom = Atom(label, name, x + shift, 0.02, disp=atom.disp)
        else:
            atom = _strip_atom(density, p, label, name, x, strips, edges)
        taken = np.vstack([taken] + [op.R3 @ atom.x + op.v[:3] for op in group.operations])
        left[name] -= some
        atoms.append(atom)
        if not any(m > 0.5 for m in left.values()):
            break
    return atoms, {n: m for n, m in left.items() if m > 0.5}


def _strip_atom(density, p, label, name, x, strips, edges):
    structure = density.structure
    strips, edges = closed(structure.group, x, strips, edges, structure.cell.direct)
    y, waves, off = along(p, strips, edges, 1, structure.cell.direct)
    if not np.isfinite(off):
        return Atom(label, name, y, 0.02, **_limited(strips, edges))
    return Atom(label, name, y, 0.02, disp=waves, legendre=True, **_limited(strips, edges))


class Trials:
    """Models of one crystal refined for a few cycles against its intensities."""

    fractions = None                                 # of the domains of a twin

    def __init__(self, structure, H, I, cycles=6):
        H, I = np.asarray(H, int), np.asarray(I, float)
        use = H.any(axis=1) & ~structure.group.absent(H)
        self._prepare(structure, Reflections.make(H[use], I[use], np.ones(use.sum())), H, cycles)

    def _prepare(self, structure, data, H, cycles):
        self.cycles, self.orders = cycles, int(abs(H[:, 3:]).max())
        self.wild = []                               # the atoms that ran away in the last fit
        self.reached = np.inf                        # wR2 of the model that was chosen
        # as well as a model from a map can be asked to fit: 5 % of each intensity
        least = 0.02 * data.I.mean()
        data.sigma = np.hypot(0.05 * np.maximum(data.I, 0), least)
        self.data, _ = merge(data, structure.group)
        self.data.sigma = np.hypot(0.05 * np.maximum(self.data.I, 0), least)
        # those of the lowest angles are enough to compare models, and quicker
        stol = structure.cell.stol(structure.group.scattering(self.data.H))
        least = max(1500, 30 * len(structure.names))
        self.few = self.data[np.sort(np.argsort(stol, kind="stable")[:least])]

    def fit(self, model, every=False):
        """(wR2 as if all models had the same number of parameters, refined structure)."""
        held, self.wild = kept(model), []
        try:
            data = self.data if every else self.few
            model.grid = {1: 64, 2: 16, 3: 12}[model.group.d] if every else \
                {1: 32, 2: 12, 3: 8}[model.group.d]
            twin = self.fractions and Twin(fractions=self.fractions)
            ref = Refinement(model, data, twin=twin, fix=held)
            ref.quiet = True                                     # one of many
            with np.errstate(over="ignore", invalid="ignore"):   # where an atom runs away
                result = ref.refine(self.cycles)
        except (ValueError, np.linalg.LinAlgError):              # not on this site
            return np.inf, None
        full = [a for a in ref.structure.atoms if (abs(a.edges[:, 1] - 1.05) < 0.05).any()
                and f"{a.label}.delta" not in held] if every else []
        if full:                                     # a crenel that turns out to leave no gap
            for a in full:
                a.crenel = np.minimum(a.edges, 1) if np.ndim(a.crenel) == 2 else \
                    (a.crenel[0], min(a.crenel[1], 1.0))
            return self.fit(ref.structure, True)
        self.wild = wild(ref.structure)
        if self.wild or not np.isfinite(result.wR2):
            return np.inf, None
        if twin and every:                           # with the model that was chosen
            self.fractions = [ref.extra[f"twin{k + 2}"] for k in range(len(self.fractions))]
        n = len(data)
        return result.wR2 * np.sqrt(n / max(n - result.n_parameters, 1)), ref.structure

    def density(self, model):
        """The density with the phases of a model, and amplitudes 2 Fo - Fc."""
        F = model.structure_factors(self.data.H)[0]
        observed = np.sqrt(np.maximum(self.data.I, 0))
        observed *= (abs(F) @ abs(F)) / max(abs(F) @ observed, 1e-30)
        F = np.maximum(2 * observed - abs(F), 0) * np.exp(1j * np.angle(F))
        return Solved(model.cell, model.group, model.radiation, model.wavelength, self.data.H, F,
                      np.zeros(self.data.H.shape[1]))


class TwinTrials(Trials):
    """Models of a twin, of which each spot is the sum of what its domains have there."""

    def __init__(self, structure, shared, cycles=6):
        self.fractions = list(shared.fractions)
        H = np.zeros((len(shared.I), shared.H.shape[1]), int)
        H[shared.spot] = shared.H
        data = Reflections.make(H, shared.I, np.ones(len(H)))
        data.components = Components(shared.spot, shared.domain, shared.H)
        self._prepare(structure, data, shared.H, cycles)

    def density(self, model):
        """As for a single crystal; each spot is divided as the model has it, and what a
        reflection has in several spots is averaged."""
        parts = self.data.components
        share = np.r_[1 - sum(self.fractions), self.fractions][parts.domain - 1]
        H, number = np.unique(parts.H, axis=0, return_inverse=True)
        number = number.ravel()
        F = model.structure_factors(H)[0]
        I = share * abs(F[number]) ** 2
        S = np.maximum(np.bincount(parts.spot, I, len(self.data)), 1e-30)
        observed = np.sqrt(np.maximum(self.data.I, 0))
        ratio = observed * (observed @ np.sqrt(S)) / max(observed @ observed, 1e-30) / np.sqrt(S)
        weight = I / S[parts.spot] + 1e-6            # a spot tells most of its largest part
        ratio = np.bincount(number, weight * ratio[parts.spot]) / np.bincount(number, weight)
        F = F * np.clip(2 * ratio - 1, 0, 5)
        return Solved(model.cell, model.group, model.radiation, model.wavelength, H, F,
                      np.zeros(H.shape[1]))


def kept(model):
    """The parameters that are not refined: a strip of the whole width or of half of it often has
    to meet its image, and one that limits nothing and carries nothing has no place."""
    held = [f"{a.label}.occ" for a in model.atoms if not len(a.occ_mod)]
    for a in model.atoms:
        limits = set(model.limits(a))
        for k, (_, width) in enumerate(a.edges):
            end = f"_{k + 1}" if k else ""
            if width in (0.5, 1):
                held.append(f"{a.label}.delta{end}")
            if k not in limits:
                held.append(f"{a.label}.x40{end}")
    return held


def wild(model):
    """The atoms that ran away in a refinement."""
    return [a.label for a in model.atoms
            if (a.edges[:, 1] <= 0.02).any() or (a.edges[:, 1] > 1).any()
            or abs(a.disp).max(initial=0) > 0.3]


def absent(structure, wanted):
    """How many atoms of each element there should be more in the cell."""
    left = dict(wanted)
    for i, a in enumerate(structure.atoms):
        left[a.element] -= structure.multiplicity(i) * a.occ * np.prod(a.edges[:, 1])
    return {k: float(m) for k, m in left.items() if m > 0.5}


def like(structure, atoms):
    return Structure(structure.cell, structure.group, copy.deepcopy(atoms), structure.radiation,
                     structure.wavelength)


def longer(atom, orders):
    """The atom with displacement waves up to this order, the new ones zero."""
    more = np.zeros((max(orders - len(atom.disp), 0), 2, 3))
    return Atom(atom.label, atom.element, atom.x, float(atom.U[0]), atom.occ, crenel=atom.crenel,
                disp=np.concatenate([atom.disp, more]), occ_mod=atom.occ_mod,
                legendre=atom.legendre)


def finer(trials, structure, orders, better=0.03, log=None):
    """(structure, {label: what}): more waves for all atoms, and with these jumps that are too
    small to be seen beside a coarser model of the other atoms. For one modulation vector."""
    old = trials.fit(structure)[0]
    R, model = trials.fit(like(structure, [longer(a, orders) for a in structure.atoms]))
    if log:
        log(f"with {orders} orders of waves: {R:.3f} (now {old:.3f})")
    if R > (1 - better) * old:
        return structure, {}
    taken, density = {}, trials.density(model)
    for i, a in enumerate(model.atoms):
        if a.crenel is not None or not _halves(model, a, np.ones(1)):
            continue

        def put(atom):
            return trials.fit(like(model, [atom if k == i else b
                                           for k, b in enumerate(model.atoms)]))
        p, direct = path(density, a.x), model.cell.direct
        tried = []
        for centre in np.arange(8) / 16:             # the other half is the image
            x, waves, _ = along(p, np.eye(1), np.array([[centre, 0.5]]), orders, direct)
            tried.append(put(Atom(a.label, a.element, x, float(a.U[0]), crenel=(centre, 0.5),
                                  disp=waves, legendre=True)))
        new, found = min(tried, key=lambda t: t[0])
        rival = min(R, put(longer(a, orders + 1))[0])
        if log:
            log(f"  {a.label} as a jump between two places: {new:.3f}; with one more wave: "
                f"{rival:.3f}")
        if new < (1 - better) * rival:
            R, model = new, found
            taken[a.label] = "a jump between two places"
    return model, taken


def one_more(structure, i, n):
    """The structure with another harmonic for atom i: the next one, or with several modulation
    vectors those of twice n and of what the group makes of it."""
    a, group, atoms = structure.atoms[i], structure.group, list(structure.atoms)
    more = 1
    if group.d > 1:
        have = [tuple(w) for w in group.waves]
        want = []
        for op in group.operations:
            w = tuple(int(k) for k in np.round(2 * n @ np.linalg.inv(op.E)))
            if not {w, tuple(-k for k in w)} & {*have, *want}:
                want.append(w)
        group = SuperspaceGroup(group.operations, group.q, waves=[*have, *want])
        more = len(group.waves) - len(a.disp)
    atoms[i] = Atom(a.label, a.element, a.x, float(a.U[0]), a.occ,
                    disp=np.concatenate([a.disp, np.zeros((more, 2, 3))]))
    return Structure(structure.cell, group, copy.deepcopy(atoms), structure.radiation,
                     structure.wavelength)


def together(trials, structure, single, R, better, log=None):
    """(wR2, structure, {label: what}): where nothing alone is worth it, the best suggestions for
    several atoms at once. `single`: [(wR2 with it alone, index of the atom, what, atom)], the
    best first. They have to beat another wave for each of the atoms too."""
    new, model, use = R, structure, {}
    for _, i, what, atom in single:
        if i in use or what == "an occupational wave":
            continue
        one = trials.fit(like(model, [atom if k == i else a for k, a in enumerate(model.atoms)]))
        if one[0] < 0.99 * new:
            (new, model), use[i] = one, what
    if len(use) < 2 or new > (1 - better) * R:
        return R, structure, {}
    names = {structure.atoms[i].label: what for i, what in use.items()}
    rival = structure
    if structure.group.d == 1:
        rival = like(structure, [longer(a, len(a.disp) + 1) if k in use and a.crenel is None else a
                                 for k, a in enumerate(structure.atoms)])
    least = min(R, trials.fit(rival)[0])
    if log:
        log(f"  together, {', '.join(f'{k} as {what}' for k, what in names.items())}: {new:.3f}; "
            f"with one more wave for each: {least:.3f}")
    return (new, model, names) if new < (1 - better) * least else (R, structure, {})


def discontinuous(density, structure, trials, rows, wanted, missing=(), rounds=4, better=0.05,
                  log=None):
    """(structure, {label: what}, what is missing) with the atoms that waves describe badly
    described otherwise. `trials` fits models to what was measured. `wanted`: how many atoms of
    each element the cell holds; `missing`: those that the structure has not. `better`: by how much
    of its value a suggestion has to lower wR2."""
    taken, smooth = {}, set()
    density.structure.group = structure.group        # which knows the waves
    R, model = trials.fit(structure)
    trials.alone = R
    structure = model or structure
    if log:
        log(f"with waves alone wR2 = {R:.3f}")
    ideas = [idea for a in structure.atoms for idea in suggestions(density, a, rows)]
    if not ideas and not missing:
        trials.reached = R
        if R < POOR:
            return structure, {}, missing
        density = trials.density(structure)          # its phases may be better
        ideas = [idea for a in structure.atoms for idea in suggestions(density, a, rows)]
    if missing or R > 2 * POOR or any(what == "a crenel" for what, _ in ideas):
        # the map as it was found, then one with the phases of the atoms that are there for all t
        whole = [a for a in structure.atoms
                 if (h := path(density, a.x).height).min() > 0.4 * h.max()]
        maps = [density]
        if whole:
            whole = like(structure, whole)
            maps.append(trials.density(trials.fit(whole)[1] or whole))
        seen = {}                                    # the models so far, by what they consist of

        def named(atoms):
            return " ".join(a.label + "*" * (a.crenel is not None) for a in atoms)
        for _ in range(rounds + 3):
            source, tried, asked = maps.pop(0), [], set()
            if all(a.crenel is None for a in structure.atoms):
                asked.add(named(structure.atoms))    # these have been fitted
            for turns in (False, True):
                atoms, lost = sites(source, wanted, rows, turns)
                kinds = named(atoms)
                if kinds in asked:
                    continue
                asked.add(kinds)
                new, model = trials.fit(like(structure, atoms))
                if model is None and trials.wild:    # maxima that are no atoms: without them
                    atoms = [a for a in atoms if a.label not in trials.wild]
                    if atoms:
                        kinds = named(atoms)
                        new, model = trials.fit(like(structure, atoms))
                        lost = absent(model, wanted) if model else lost
                tried.append((new, model, lost, kinds))
                if log:
                    log(f"  with atoms from the maxima in superspace ({kinds.replace(' ', ', ')}): "
                        f"{tried[-1][0]:.3f}")
            new, model, lost, kinds = min(tried, key=lambda t: t[0], default=(np.inf, None, 0, 0))
            if model is None:
                if not maps:
                    break
                continue
            # crenels in place of waves in a complete model have to be worth it
            complete = not missing and all(a.crenel is None for a in structure.atoms)
            if new < (1 - better if complete else 0.98) * R:
                R, structure, missing, density = new, model, lost, trials.density(model)
                taken = {a.label: "a crenel" for a in model.atoms if a.crenel is not None}
                maps = []
            # the next map may show more, with the phases of a model that is no better yet too
            if new < 0.98 * seen.get(kinds, np.inf):
                maps.append(trials.density(model))
            seen[kinds] = min(new, seen.get(kinds, np.inf))
            if not maps or R < GOOD:
                break
    for again in (True, False):
        for _ in range(rounds if R > GOOD else 0):
            def exchanged(i, atom):
                return [atom if k == i else a for k, a in enumerate(structure.atoms)]
            ideas = [(i, what, atom) for i, a in enumerate(structure.atoms)
                     if a.label not in taken and a.label not in smooth
                     for what, atom in suggestions(density, a, rows)]
            before, start, single = len(taken), R, []
            while ideas:
                # nothing but more cycles is what the others have to beat
                R, structure = min((R, structure), trials.fit(structure), key=lambda t: t[0])
                tried = [(*trials.fit(like(structure, exchanged(i, atom))), i, what)
                         for i, what, atom in ideas]
                tried.sort(key=lambda t: t[0])
                single = single or [(other, *next(a for a in ideas if a[:2] == (k, name)))
                                    for other, _, k, name in tried if other < R]
                new, model, i, what = tried[0]
                # a wave of the occupancy describes a strip almost as well, with more freedom
                for other in tried[1:]:
                    if other[2] == i and what == "an occupational wave" and other[0] < 1.02 * new:
                        new, model, i, what = other
                if log:
                    for other, _, k, name in tried:
                        if np.isfinite(other):
                            log(f"  {structure.atoms[k].label} as {name}: {other:.3f} "
                                f"(now {R:.3f})")
                if new > (1 - better) * R:
                    break
                if what in ("a sawtooth", "a jump between two places"):
                    # a smooth wave with sharp turns looks like one: then another harmonic does as
                    # well
                    a = structure.atoms[i]
                    step = next(np.ones(1) if b.strips is None else b.strips[0]
                                for k, name, b in ideas if k == i and name == what)
                    rival = trials.fit(one_more(structure, i, step))[0]
                    if log:
                        log(f"  {a.label} with one more wave: {rival:.3f}")
                    if new > (1 - better) * rival:
                        ideas = [idea for idea in ideas if idea[0] != i]
                        smooth.add(a.label)
                        continue
                before_it, R, structure = R, new, model
                taken[structure.atoms[i].label] = what
                # what was no use now is no use until there is a better density
                useful = {(k, name) for other, _, k, name in tried if other < 0.99 * before_it}
                ideas = [idea for idea in ideas if idea[0] != i and idea[:2] in useful]
            if len(taken) == before and R >= POOR:
                R, structure, more = together(trials, structure, single, R, better, log)
                taken.update(more)
            if len(taken) == before and (R < POOR or R > 0.9 * start):
                break
            density = trials.density(structure)          # better phases may show more
        if not (again and taken and R > GOOD and structure.group.d == 1 and trials.orders >= 3):
            break
        coarser = structure
        structure, more = finer(trials, structure, 3, log=log)
        taken.update(more)
        if structure is coarser:
            break
        # what jumps besides moving in waves shows with more of them
        rows, density = 3, trials.density(structure)
        R, structure = min((R, structure), trials.fit(structure), key=lambda t: t[0])
    trials.reached, model = trials.fit(structure, True)
    structure = model or structure
    if missing:                                      # with the widths as they are now
        missing = absent(structure, wanted)
    return structure, taken, missing
