"""A magnetic structure from the data: the moments of each group that representation analysis
allows are fitted from several starts, and the groups are compared by how well they do.

Everything nuclear stays as it is in the project. Fitted are the moments, the scale, and for a
powder the background. In a single crystal without nuclear reflections the scale and the size of
the moments are the same thing, so there the scale is held.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import re

import numpy as np

from .arrangements import ALIKE
from .refine import Refinement, Twin
from .restraints import Restraints

MOMENT = re.compile(r"m[xyz]([sc]\d+)?")


@dataclass
class Fit:
    figure: float                    # wR2 of a single crystal, Rwp of a powder
    chi2: float
    n_data: int
    n_moments: int
    hits: int                        # how many of the starts came to this figure
    starts: int
    values: np.ndarray               # of all parameters
    settled: bool                    # whether the last refinement converged
    scale_held: bool = False
    failed: list = field(default_factory=list)
    off: float = 0.0                 # the most by which the waves miss the kind they are held to
    others: list = field(default_factory=list)       # other minima that fit nearly as well

    def limit(self, within):
        """The chi^2 up to which another arrangement counts: this part more, and never less than
        three standard deviations, which matters where the data are few."""
        unit = max(1.0, self.chi2 / max(self.n_data - self.n_moments, 1))
        return self.chi2 + max(within * self.chi2, 9 * unit)


def moment_names(structure, prefix=""):
    return [f"{prefix}{a.label}.{n}" for a in structure.atoms if a.magnetic
            for n in a.names if MOMENT.fullmatch(n)]


def moment_sizes(structure, atom):
    """The sizes of an atom's moment over all phases of its waves, in Bohr magnetons."""
    unit = structure.cell.direct / structure.cell.lengths[:, None]
    waves = structure.group.harmonics(len(atom.moment_mod))
    t = np.array(list(product(np.linspace(0, 1, 24, endpoint=False), repeat=waves.shape[1])))
    phase = 2 * np.pi * t @ waves.T
    m = atom.moment + np.sin(phase) @ atom.moment_mod[:, 0] + np.cos(phase) @ atom.moment_mod[:, 1]
    return np.linalg.norm(m @ unit, axis=1)


def largest_moment(structure):
    """In Bohr magnetons, over all atoms and phases."""
    return float(max((moment_sizes(structure, a).max() for a in structure.atoms if a.magnetic),
                     default=0.0))


def domain_laws(kept, group, supercell=None):
    """Matrices for index rows, H -> H T, that take the first domain to each of the others that
    form when the crystal orders: one for each kind of rotation of `kept` (those of the nuclear
    structure that leave the propagation vectors as a whole) that `group` has lost."""
    M = np.eye(3) if supercell is None else np.asarray(supercell, float)
    to = np.linalg.inv(M).T
    own = [op.R3 for op in group.operations]
    own = {tuple(np.round(s * R).astype(int).ravel()) for R in own for s in (1, -1)}
    laws, seen = [], set(own)
    for R in kept:
        T = to @ R @ M.T                             # acts on columns x of the larger cell
        if not np.allclose(T, np.round(T), atol=1e-6):
            continue                                 # it does not keep the lattice of the supercell
        T = np.round(T).astype(int)
        if tuple(T.ravel()) in seen:
            continue
        laws.append(T)
        seen |= {tuple((np.reshape(g, (3, 3)) @ T).ravel()) for g in own}
    return laws


class Search:
    """The fits to one set of data. `refinement` has every parameter; those that are not fitted
    here are held."""

    def __init__(self, refinement, names, others, structure, seed=0):
        self.r, self.rng = refinement, np.random.default_rng(seed)
        self.structure = structure                   # the one that has the moments
        self.names = names
        self.own = np.isin(refinement.names, names)
        wanted = self.own | np.isin(refinement.names, others)
        self.powder = not isinstance(refinement, Refinement)
        self._release(wanted)
        self.start = np.array([np.nan if v is None else v for v in refinement.get()], float)
        C, _ = refinement.constraints()
        self.C = C[:, (C[self.own] != 0).any(axis=0)] * self.own[:, None]
        # an orthonormal set, so that no direction is favoured
        self.C = np.linalg.svd(self.C, full_matrices=False)[0][:, :np.linalg.matrix_rank(self.C)]
        self.atom = np.unique([n.rsplit(".", 1)[0] for n in refinement.names], return_inverse=True)[1]

    def _release(self, wanted):
        """Refine these parameters, a mask, and no others."""
        names = [n for n, w in zip(self.r.names, wanted) if w == self.powder]
        if self.powder:
            self.r.stages, self.r.released = [names], names
        else:
            self.r.fix = names
        self.wanted = wanted

    def random(self, size, uneven=False):
        """A start with moments up to about `size`. `uneven`: the atoms get different sizes, since
        a rare earth beside a transition metal has a far larger moment and a start with equal
        ones can end in the minimum with the two exchanged."""
        p = self.start.copy()
        step = self.C @ self.rng.standard_normal(self.C.shape[1])
        if uneven:
            share = self.rng.uniform(0.1, 1.0, self.atom.max() + 1)[self.atom]
            step = self.C @ (self.C.T @ (share * step))
        p[self.own] = 0
        return p + size * self.rng.uniform(0.5, 1.5) * step / max(abs(step).max(), 1e-9)

    def run(self, p, cycles):
        self.r.set(p)
        result = self.r.refine(cycles=cycles)
        figure = result.Rwp if self.powder else result.wR2
        return figure, np.array(self.r.get(), float), result

    def _missed(self):
        """(How far in Bohr magnetons the moments are from the kind of waves that they are held
        to, how many of their parameters that takes away.)"""
        st = self.structure
        held = [b for b in st.restraints if "waves" in b]
        if not held:
            return 0.0, 0
        every, st.restraints = st.restraints, held
        try:
            r = Restraints(st)
            J = r.evaluate()[2][:, st.lead:]
        finally:
            st.restraints = every
        prefix = self.names[0].rsplit(":", 1)[0] + ":" if self.powder else ""
        own = [self.r.names.index(prefix + n) for n in moment_names(st)]
        J = J[:, [st.names.index(n) for n in moment_names(st)]] @ self.C[own]
        long = np.linalg.svd(J, compute_uv=False)
        return max((f[2] for f in r.found), default=0.0), int((long > .05 * max(long.max(), 1e-9)).sum())

    def fit(self, starts=8, size=2.0, cycles=12, within=None, arrangement=None):
        """The best of so many starts. With `within`, a part of chi^2, also the other minima up to
        there whose arrangement of moments, `arrangement()` of the structure as it is, differs."""
        found, failed, free = [], [], []
        for k in range(starts):
            try:
                figure, p, result = self.run(self.random(size, k % 2 == 0) if k else self.start, cycles)
            except (ValueError, np.linalg.LinAlgError) as e:
                failed.append(str(e))
                continue
            if np.isfinite(figure) and not (self.powder and self._folded(result)):
                (found if self._missed()[0] < 0.1 else free).append((figure, k, p))
        found = found or free                        # none has kept to its kind: say so later
        if not found:
            raise ValueError("no start could be refined: " + failed[0] if failed else
                             "no start could be refined")
        best = min(found, key=lambda t: t[:2])
        figure, p, result = best[0], best[2], None
        try:
            figure, p, result = self.run(best[2], 60)
        except (ValueError, np.linalg.LinAlgError) as e:
            failed.append(str(e))
        # held to a kind of wave it is not the figure alone that is made small
        if figure > best[0] * (1.002 if self._missed()[1] else 1):
            figure, p, result = best[0], best[2], None
        near = sum(f[0] < best[0] * 1.02 + 1e-4 for f in found)
        fit = self._as_fit(figure, p, result, near, starts, failed)
        if within is None:
            return fit
        seen = [arrangement()]
        for other, k, p in sorted(found, key=lambda t: t[:2]):
            # not yet at its minimum after a few cycles, so a wider limit here
            if k == best[1] or other > best[0] * np.sqrt(3 * fit.limit(within) / fit.chi2 - 2) + 1e-4:
                continue
            self.r.set(p)
            if self._known(arrangement(), seen):
                continue
            try:
                other, p, result = self.run(p, 60)
            except (ValueError, np.linalg.LinAlgError):
                continue
            more, now = self._as_fit(other, p, result, 1, starts, []), arrangement()
            if self._known(now, seen):
                continue
            if more.chi2 <= fit.limit(within) and more.off < 0.1:
                seen.append(now)
                fit.others.append(more)
        self.r.set(fit.values)
        fit.others.sort(key=lambda f: f.chi2)
        return fit

    @staticmethod
    def _known(now, seen):
        return any(now.likeness(s) > ALIKE for s in seen)

    def _as_fit(self, figure, p, result, near, starts, failed):
        self.r.set(p)
        yc = self.r.calculate()[0]
        chi2 = float((self.r._weights(yc) * (self.r.y - yc) ** 2).sum())
        off, fewer = self._missed()
        return Fit(float(figure), chi2, len(self.r.y), self.C.shape[1] - fewer, near, starts, p,
                   bool(result and result.converged), failed=failed, off=off)

    @staticmethod
    def _folded(result):
        return any(v < 0 for n, v in result.values.items() if n.endswith(":scale"))

    def without(self):
        """The figure with every moment zero."""
        p = self.start.copy()
        p[self.own] = 0
        wanted = self.wanted
        try:
            self._release(wanted & ~self.own)
            return self.run(p, 12)[0]
        except (ValueError, np.linalg.LinAlgError):
            return None                              # no intensity at all, or nothing to fit
        finally:
            self._release(wanted)


def of_crystal(project, data, laws, seed=0):
    """(Search, whether the scale is held) for the reflections of a single crystal."""
    s = project.settings
    st = project.structure
    twin = Twin(laws, [1 / (len(laws) + 1)] * len(laws)) if laws else None
    names = moment_names(st)
    p = st.get()
    index = [st.names.index(n) for n in names]
    bare = p.copy()
    bare[index] = 0
    try:
        st.set(bare)
        nuclear = st.intensity(
            data.H, waves=data.wavelength if st.resonant() else None)[0]
    finally:
        st.set(p)
    # a scale needs measured nuclear intensity
    held = not (nuclear[data.I > 5 * data.sigma] > 1e-6 * max(nuclear.max(), 1e-12)).sum() > 2
    r = Refinement(st, data, scale=s.get("scale") or (1.0 if held else None),
                   extinction=s.get("extinction"), twin=twin,
                   weights=tuple(s.get("weights", (0.0, 0.0))),
                   observed=s.get("observed", 3.0),
                   extinction_model=s.get("extinction_model", "shelx"),
                   weights_on=s.get("weights_on", "mean"),
                   half_wave=s.get("half_wave"), third_wave=s.get("third_wave"))
    return Search(r, names, () if held else ("scale",), st, seed), held


def of_powder(project, phase, seed=0):
    from .powder import PowderRefinement
    st = next(ph.structure for ph in project.phases if ph.name == phase)
    names = moment_names(st, f"{phase}:")
    r = PowderRefinement(project.phases, project.patterns(), names, [])
    # a difference has no nuclear lines, and so nothing that tells the scale from the moments
    held = {f"{r._prefix(i)}{ph.name}:scale" for i, pat in enumerate(r.patterns)
            if getattr(pat, "difference", None) for ph in r.phases_in(pat)}
    others = [n for n in r.names if n.endswith(":scale") and n not in held or
              re.fullmatch(r"(.*/)?b\d+", n)]
    return Search(r, names, others, st, seed)
