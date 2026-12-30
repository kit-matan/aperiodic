"""Distorted structures that a parent can turn into with a wave vector: its isotropy subgroups.

Atoms that shift with the wave vector k as one irreducible representation leave a subgroup of the
parent's space group. `candidates` lists them, for one arm of the star of k and for several arms
together, and `Trials` refines them against a powder pattern to find the one that fits.
"""
from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase

import numpy as np

from .project import PowderProject, subgroup_document
from .several import Several, choices, star

MOST_ARMS = 4                            # stars with more are taken one arm at a time
ALIKE = 1.03                             # figures of merit that the data hardly tell apart


@dataclass
class Candidate:
    name: str
    analysis: Several
    solution: object
    vectors: list


def candidates(structure, vectors, atoms=None, arms=None, irreps=None):
    """([Candidate], what was not possible). One k is taken with every choice of `arms` arms of its
    star, or of any number of them; several k as they are."""
    atoms = list(atoms or [a.label for a in structure.atoms])
    sets, lost, out = [("", [np.asarray(k, float) for k in vectors])], [], []
    if len(vectors) == 1:
        every = star(structure, *vectors)
        if arms is not None and not 0 < arms <= len(every):
            raise ValueError(f"--star N: this star has {len(every)} arms")
        numbers = [arms] if arms else range(1, len(every) + 1 if len(every) <= MOST_ARMS else 2)
        which = [c for n in numbers for c in choices(structure, every, n)]
        sets = [("k" + "k".join(str(i + 1) for i in c) + "-" if len(every) > 1 else "",
                 [every[i] for i in c]) for c in which]
    for prefix, ks in sets:
        try:
            a = Several(structure, ks, atoms, irreps, moments=False)
        except ValueError as e:
            if len(sets) == 1:
                raise
            lost.append(f"{prefix[:-1]}: {e}")
            continue
        out += [Candidate(prefix + s.name, a, s, ks) for s in a.solutions]
    return out, lost


@dataclass
class Trial:
    figure: float                        # Rwp
    parameters: int                      # free coordinates
    largest: float                       # shift from the parent, in Angstrom
    hits: int                            # starts that end in the best fit
    starts: int
    converged: bool
    doc: dict


class Trials:
    """Refinements of a phase of the powder project `doc` in its subgroups."""

    def __init__(self, doc, folder, phase, size=0.05, seed=0):
        self.doc, self.folder, self.phase, self.size = doc, folder, phase, size
        self.rng = np.random.default_rng(seed)

    def document(self, candidate, before, size):
        """(the project with the distorted structure and its coordinates free, what was left out,
        the structure)."""
        a, s = candidate.analysis, candidate.solution
        model = a.model(s, size)
        doc, notes = subgroup_document(self.doc, before, model, s.supercell, self.phase,
                                       candidate.vectors)
        settings = dict(doc.get("refine") or {})
        if self.phase is None:
            return doc, notes, model
        free = settings.get("free") or [["b[0-9]*", "*:scale"]]
        free = [[g] if isinstance(g, str) else list(g) for g in free]
        shifts = [f"{self.phase}:*.[xyz]"]
        if model.group.modulated:
            shifts.append(f"{self.phase}:*.[xyz][sc][0-9]*")
        return {**doc, "refine": {**settings, "free": [*free, shifts]}}, notes, model

    def parent(self):
        """Rwp of the parent."""
        return PowderProject(self.doc, self.folder).refinement().refine().Rwp

    def _largest(self, model, parent, r):
        """The largest shift of an atom. One that went to an equivalent place is as far from the
        parent as the nearest of its images."""
        now, out = dict(zip(r.names, r.get())), 0.0
        for a in model.atoms:
            x, old = (np.array([v[f"{self.phase}:{a.label}.{c}"] for c in "xyz"])
                      for v in (now, parent))
            d = np.array([op.R3 @ x + op.v[:3] - old for op in model.group.operations])
            out = max(out, np.linalg.norm((d - np.round(d)) @ model.cell.direct, axis=1).min())
        return float(out)

    def fit(self, candidate, before, starts):
        """The best of several refinements, the first from the shifts of the representation and
        the others from shifts at random."""
        doc, _, model = self.document(candidate, before, self.size)
        lengths = dict(zip("xyz", model.cell.lengths))
        parent = {f"{self.phase}:{a.label}.{c}": v for a in candidate.analysis.model(
            candidate.solution, 0.0).atoms for c, v in zip("xyz", a.x)}
        found = []
        for k in range(starts):
            p = PowderProject(doc, self.folder)
            r = p.refinement()
            r.stages = [sum(r.stages, [])]
            own = np.array([any(fnmatchcase(n, w) for w in doc["refine"]["free"][-1])
                            for n in r.names])
            per = np.array([lengths[n.rsplit(".", 1)[1][0]] if o else 1.0
                            for n, o in zip(r.names, own)])
            C = r.constraints()[0]
            C = C[:, (C[own] != 0).any(axis=0)] * own[:, None]
            zero = np.array([parent.get(n, 0.0) if o else 0.0 for n, o in zip(r.names, own)])
            if k:
                step = C @ self.rng.standard_normal(C.shape[1])
                at = r.get()
                at[own] = (zero + self.size * step / max(abs(step * per).max(), 1e-9))[own]
                r.set(at)
            try:
                result = r.refine()
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.isfinite(result.Rwp):
                away = (r.get() - zero)[own]
                largest = abs((away - np.round(away)) * per[own]).max(initial=0) \
                    if model.group.modulated else self._largest(model, parent, r)
                found.append((result.Rwp, k, result, p.updated(r), np.linalg.matrix_rank(C),
                              largest))
        if not found:
            raise ValueError(f"{candidate.name}: no start could be refined")
        figure, _, result, new, free, largest = min(found, key=lambda t: t[:2])
        return Trial(figure, int(free), float(largest), sum(f[0] < figure * 1.005 for f in found),
                     starts, bool(result.max_shift < .05), new)
