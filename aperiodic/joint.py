"""One structure refined against several sets of single-crystal data, such as X-rays and neutrons.

Every set has its own radiation, wavelength, scale, extinction, twin and weights; its parameters are
called name/scale, name/extinction... The atoms are common. Neutrons see no multipoles, and X-rays
no moments.
"""
from __future__ import annotations

import numpy as np

from .refine import Link, Refinement
from .restraints import Restraints


class JointData:
    """The reflections of several sets, by name."""

    def __init__(self, sets):
        self.sets = sets
        self.H, self.I, self.sigma = (np.concatenate([getattr(d, k) for d in sets.values()])
                                      for k in ("H", "I", "sigma"))
        self.batch = np.repeat(np.arange(1, len(sets) + 1), [len(d) for d in sets.values()])

    def __len__(self):
        return len(self.I)


class JointRefinement(Refinement):
    """`sets` maps a name to (radiation, wavelength, a function that makes the `Refinement` of the
    set for the common `structure`)."""
    ahead = False

    def __init__(self, structure, sets, fix=(), links=()):
        self.structure = structure
        self.beams = {name: beam for name, (*beam, _) in sets.items()}
        self.sets, self.own = {}, {}
        for name, (*_, make) in sets.items():
            self.illuminate(name)
            self.sets[name] = make()
        self.illuminate()
        self.data = JointData({name: r.data for name, r in self.sets.items()})
        self.y = self.data.I
        ends = np.cumsum([0] + [len(r.data) for r in self.sets.values()])
        self.rows = {name: slice(a, b) for name, a, b in zip(self.sets, ends, ends[1:])}
        self.restrain = Restraints(structure) if structure.restraints else None
        self.links = [ln if isinstance(ln, Link) else Link(**ln) for ln in links]
        self.fix = [fix] if isinstance(fix, str) else list(fix)
        self._apply_links()

    def illuminate(self, name=None):
        """Put the structure into the beam of a set, by default the first; returns its
        `Refinement`, if that exists already."""
        name = name or next(iter(self.beams))
        self.structure.radiation, self.structure.wavelength = self.beams[name]
        return self.sets.get(name)

    @property
    def extra(self):
        return {f"{name}/{k}": v for name, r in self.sets.items() for k, v in r.extra.items()} \
            | self.own

    def _start_local(self, values):
        self.own = dict(values)

    def _assign(self, p):
        n = len(self.structure.names)
        self.structure.set(p[:n])
        for r in self.sets.values():
            m = len(r.extra)
            r.extra = dict(zip(r.extra, (None if np.isnan(v) else float(v) for v in p[n:n + m])))
            n += m
        self.own = dict(zip(self.own, p[n:].tolist()))

    def calculate(self, derivatives=False):
        shared, total = len(self.structure.names), len(self.names)
        I = np.empty(len(self.data))
        J = np.zeros((len(self.data), total)) if derivatives else None
        column = shared
        for name, rows in self.rows.items():
            r = self.illuminate(name)
            I[rows], own = r.calculate(derivatives)
            if derivatives:
                J[rows, :shared] = own[:, :shared]
                J[rows, column:column + len(r.extra)] = own[:, shared:]
            column += len(r.extra)
        self.illuminate()
        return I, J

    def slopes(self, C):
        column = shared = len(self.structure.names)
        I, D = np.empty(len(self.data)), np.zeros((len(self.data), C.shape[1]))
        for name, rows in self.rows.items():
            r = self.illuminate(name)
            own = slice(column, column + len(r.extra))
            I[rows], D[rows] = r.slopes(np.vstack([C[:shared], C[own]]))
            column = own.stop
        self.illuminate()
        return I, self._cleaned(D, C)

    def _weights(self, Ic):
        return np.concatenate([r._weights(Ic[self.rows[name]]) for name, r in self.sets.items()])

    def domains(self):
        raise ValueError("choose one of the data sets: " + ", ".join(self.sets))

    def statistics(self, Ic, n_parameters=0):
        """Those of each set under `sets`. R1 is the mean over the sets, each counted by its number
        of reflections, because their amplitudes have different units."""
        each = {name: r.statistics(Ic[self.rows[name]]) for name, r in self.sets.items()}
        for name, r in self.sets.items():
            each[name]["n"] = len(r.data)
        chi2 = sum(s["chi2"] for s in each.values())
        size = float((self._weights(Ic) * self.y**2).sum())

        def mean(key, count):
            counted = [(s[key], s[count]) for s in each.values() if s[count]]
            total = sum(n for _, n in counted)
            return sum(v * n for v, n in counted) / total if total else float("nan")
        return {"R1": mean("R1", "n_observed"), "R1_all": mean("R1_all", "n"),
                "wR2": float(np.sqrt(chi2 / size)),
                "goof": float(np.sqrt(chi2 / max(len(self.data) - n_parameters, 1))),
                "n_observed": sum(s["n_observed"] for s in each.values()), "chi2": chi2,
                "by_order": {}, "sets": each}
