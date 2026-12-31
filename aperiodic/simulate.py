"""Powder patterns of a structure that has not been measured, or as it would be measured."""
from __future__ import annotations

import numpy as np

from .beside import powders
from .pairs import InPairs, Neighbours
from .pattern import InPattern, TofPattern
from .powder import PowderRefinement
from .project import PHASE, PowderProject, Project

RANGE = 5.0, 120.0                   # degrees 2theta
RANGE_TOF = 0.5, 4.0                 # d in Angstrom, turned into times of flight
RANGE_PAIRS = 1.0, 30.0              # Angstrom
STEP, STEP_TOF, STEP_PAIRS = 0.02, 5e-4, 0.01    # degrees; relative; Angstrom


def powder_project(project, wavelength=None, radiation=None, width=0.1, order=None, pairs=False,
                   qmax=None, magnetic=None):
    """The powder project for a single crystal's: its structure as the only phase."""
    doc = project.doc
    st = project.structure
    phase = {k: doc[k] for k in PHASE & set(doc) if k != "name"}
    if st.group.modulated:
        found = max((int(abs(st.group.harmonics(len(c))).max(initial=0)) for a in st.atoms
                     for c in (a.disp, a.U_mod, a.occ_mod, a.moment_mod)), default=0)
        phase["mmax"] = order if order is not None else max(found, 1)
    radiation = radiation or doc.get("radiation", "xray")
    wavelength = wavelength or doc.get("wavelength")
    if qmax is not None and not pairs:
        raise ValueError("--qmax is for --pairs")
    if magnetic is not None and not pairs:
        raise ValueError("--magnetic is for --pairs")
    if not (wavelength or pairs):
        raise ValueError("give the wavelength with --wavelength")
    pattern = {"pairs": True, "qmax": qmax, "magnetic": magnetic} if pairs else {"wavelength": wavelength,
                                                           "profile": {"W": width**2}}
    return PowderProject({
        **({"title": doc["title"]} if "title" in doc else {}),
        "phases": [{"name": "phase", **phase}],
        "patterns": [{"name": "", "radiation": radiation, **pattern}]}, project.folder)


def scattering_shares(phases, radiation, weights):
    """What each phase gives to a pair distribution function, from its share by weight: with x
    atoms of mean amplitude b, x b^2 over the square of the mean amplitude of all."""
    x, b = [], []
    for ph in phases:
        N, B, *_ = Neighbours(ph.structure, radiation, ph.name).amounts()
        x.append(weights.get(ph.name, 1) * N / ph.mass())
        b.append(B / N)
    x, b = np.array(x) / sum(x), np.array(b)
    return dict(zip([ph.name for ph in phases], (x * b**2 / (x @ b) ** 2).tolist()))


class Simulation:
    """The patterns of a project calculated on points of their own.

    `limits` and `step` are in the units of the pattern, the step of a time-of-flight one relative.
    Without them come the limits of the project, the points of its data file if that is there, or
    usual ones. `peak` is the height that the strongest peak gets where the project has no scale;
    phases without one get equal weights, or those of `weights`, {phase: share by weight}.
    `measured` are single-crystal intensities to be used in place of calculated ones.
    """

    def __init__(self, project, limits=None, step=None, peak=None, background=None, seed=None,
                 measured=None, weights=None, **options):
        single = isinstance(project, Project)
        if single:
            project = powder_project(project, **options)
        elif measured is not None:
            raise ValueError("measured intensities can be taken from a single-crystal project only")
        self.project, self.limits, self.step = project, limits, step
        if step is not None and not step > 0 or limits and not limits[0] < limits[1]:
            raise ValueError("the range must rise and the step be positive")
        patterns = powders(project.patterns(self._points))
        if not patterns:
            raise ValueError("there is no powder pattern to simulate")
        phases = project.phases
        if measured is not None:
            phases[0].lebail = True
        elif any(ph.lebail for ph in phases):
            raise ValueError("a phase without atoms (lebail) has no intensities to simulate")
        weights, given = dict(weights or {}), []
        if weights and (set(weights) != {ph.name for ph in phases}
                        or min(weights.values()) < 0 or not sum(weights.values()) > 0):
            raise ValueError("weights: give a share for each phase: "
                             + ", ".join(ph.name for ph in phases))
        for pat in patterns:
            shown = [ph for ph in phases if not pat.phases or ph.name in pat.phases]
            pat.phases = pat.phases or {ph.name: InPairs() if pat.signed else InPattern()
                                        for ph in shown}
            if pat.signed and (background is not None or seed is not None):
                raise ValueError("a pair distribution function has neither a background nor "
                                 "counting statistics")
            if weights:
                for ph in shown:
                    pat.phases[ph.name].scale = None
            given.append([ph.name for ph in shown if pat.phases[ph.name].scale is not None])
            part = scattering_shares(shown, pat.radiation, weights) if pat.signed else {}
            for ph in shown:
                own = pat.phases[ph.name]
                if pat.signed:
                    own.scale = part[ph.name] if own.scale is None else own.scale
                elif own.scale is None and measured is None:
                    PowderRefinement._illuminate(pat, ph)
                    own.scale = weights.get(ph.name, 1) / (ph.mass() * ph.structure.cell.volume)
            if background is not None or pat.auto_background:
                pat.background = np.r_[float(background or 0), np.zeros(pat.basis.shape[1] - 1)]
                pat.auto_background = False
        self.refinement = r = PowderRefinement(phases, patterns, [])
        self.missing = None
        if measured is not None:
            self._take(measured, r.peaks[0, phases[0].name], phases[0].structure.group)
        curves, start = [], 0
        y = r.calculate()[0]
        for i, (pat, names) in enumerate(zip(patterns, given)):
            part, floor = y[start:start + len(pat.x)], pat.background_curve()
            start += len(pat.x)
            top = (part - floor).max()
            if not top > 0:
                raise ValueError("there is nothing in this range")
            if peak is not None or not (names or pat.signed):
                factor = (peak or 1000.0) / top
                part = floor + factor * (part - floor)
                for name, own in pat.phases.items():
                    if own.scale is not None:
                        own.scale *= factor
                    peaks = r.peaks[i, name]
                    if peaks.intensity is not None:
                        peaks.intensity = peaks.intensity * factor
            curves.append(part)
        self.curves = curves                 # without noise
        r.calculate()
        rng = np.random.default_rng(seed)
        for pat, curve in zip(patterns, curves):
            pat.y = curve if seed is None else rng.poisson(np.maximum(curve, 0)).astype(float)
            pat.sigma = np.ones(len(curve)) if pat.signed else np.sqrt(np.maximum(pat.y, 1.0))
        r.y = np.concatenate([p.y for p in patterns])

    @property
    def patterns(self):
        return self.refinement.patterns

    def _points(self, block, path, read):
        """The x of a pattern that is still to be calculated."""
        tof, pairs = "two_theta" in block, "wavelength" not in block and "emission" not in block
        if self.step is None and self.limits is None and path is not None and path.exists():
            return read()[0]
        limits, step = block.pop("limits", None), self.step
        limits = self.limits or limits
        if tof:
            profile = block.get("profile") or {}
            low, high = limits or [float(profile["difC"]) * d for d in RANGE_TOF]
            count = int(np.floor(np.log(high / low) / np.log1p(step or STEP_TOF) + 1e-6)) + 1
            return low * (1 + (step or STEP_TOF)) ** np.arange(count)
        low, high = limits or (RANGE_PAIRS if pairs else RANGE)
        step = step or (STEP_PAIRS if pairs else STEP)
        if not pairs:
            high = min(high, 179.0)
        return low + step * np.arange(int(np.floor((high - low) / step + 1e-6)) + 1)

    def _take(self, data, peaks, group):
        """Gives each peak the mean |F|^2 of those of its reflections that were measured."""
        total, known = np.zeros(len(peaks.H)), np.zeros(len(peaks.H))
        have = {tuple(h): f for h, f in zip(np.asarray(data.H).tolist(), data.I)}
        seen = [set() for _ in peaks.H]
        for op in group.operations:
            for sign in (1, -1):
                for k, h in enumerate((sign * peaks.H @ op.R).astype(int).tolist()):
                    h = tuple(h)
                    if h in have and h not in seen[k]:
                        seen[k].add(h)
                        total[k] += have[h]
                        known[k] += 1
        self.missing = int((known == 0).sum())
        if not known.any():
            raise ValueError("none of the reflections in this range was measured")
        peaks.intensity = peaks.multiplicity * np.maximum(total / np.maximum(known, 1), 0)
