"""Powder patterns: Le Bail extraction and Rietveld refinement.

    y(x) = background(x) + sum_phases S sum_H m |F(H)|^2 L P(theta) A(theta) O(H)
                                  sum_lambda w_lambda profile(x - x_H(lambda))

m counts H and -H separately, |F|^2 is per unit cell and includes the magnetic part, L P is
the Lorentz-polarisation factor, A absorption and O preferred orientation. Main reflections,
satellites and magnetic reflections of a phase come from one coherent structure factor.

Parameter names: 'zero', 'U', 'b0' for a pattern (with 'name/' in front when there are several
patterns), 'phase:scale', 'phase:X' for a phase in a pattern, 'phase:a', 'phase:q1' and
'phase:atom.x' for what the patterns share.

Widths are FWHMs in degrees 2theta: Gaussian^2 = U tan^2 + V tan + W, Lorentzian = X / cos + Y
tan, where the X and Y of the instrument and of the phase add up.

Time of flight (`TofPattern`) replaces 2theta by the time, L P by d^4 sin(theta), and adds
extinction, y(x |F|^2 lambda^2) with |F|^2 in fm^2. Its peak shape is described there.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import scipy.linalg
from scipy.sparse import coo_array, hstack

from .cell import CELL, Cell
from .data import generate
from .dynamical import mass_ratio
from .kernels import normal_equations, times
from .neutrons import atomic_weight
from .beside import CrystalPattern
from .pairs import InPairs, Neighbours, PairPattern
from .pattern import InPattern, TofPattern, blackman, extinction, mended, monomials, quartic
from .profile import (peak_ranges, profile_matrices, pseudo_voigt_parameters, tof_matrices,
                      tof_ranges)
from .refine import Extracted, LeastSquares
from .restraints import Restraints
from .structure import Structure
from .texture import Texture

DEG = 180 / np.pi


# Models -------------------------------------------------------------------------------
@dataclass
class Phase:
    """A crystal in the sample. Without atoms its intensities are extracted (Le Bail)."""
    name: str
    structure: Structure
    lebail: bool = False
    mmax: int = 0
    satellites: list | None = None       # only those with these indices m, instead of up to mmax
    texture: Texture | dict | None = None    # of the sample, seen by all patterns

    stacked = False                      # whether it is a StackedPhase, of layers with faults

    def __post_init__(self):
        self.lebail = self.lebail or not self.structure.atoms
        if (self.mmax or self.satellites) and not self.structure.group.modulated:
            raise ValueError(f"{self.name}: satellites asked for, but there is no q")
        if self.satellites is not None:
            if self.mmax:
                raise ValueError(f"{self.name}: either 'mmax' or 'satellites'")
            if self.structure.subsystems or self.structure.group.commensurate:
                raise ValueError(f"{self.name}: 'satellites' is for an incommensurate structure "
                                 "without subsystems")
            d = self.structure.group.d
            if any(np.size(m) != d or np.any(np.mod(m, 1)) for m in self.satellites):
                raise ValueError(f"{self.name}: 'satellites' needs {d} whole numbers for each")
        self.cell = np.array(self.structure.cell.parameters)
        moved = self.average_cell(self.cell) - self.cell
        if abs(moved).max() > 1e-3:
            raise ValueError(f"{self.name}: the cell does not have the symmetry of the group "
                             f"({CELL[abs(moved).argmax()]} should be "
                             f"{(self.cell + moved)[abs(moved).argmax()]:.5f})")
        self.set_cell(self.average_cell(self.cell))
        if self.texture is not None:
            if self.lebail:
                raise ValueError(f"{self.name}: extracted intensities say nothing of the texture")
            if not isinstance(self.texture, Texture):
                self.texture = Texture.read(self.texture)
            self.texture.settle(self.structure, self.name)

    @property
    def moving_q(self):
        """Whether q is a parameter; that of a commensurate structure is not."""
        group = self.structure.group
        return group.modulated and not group.commensurate

    @property
    def names(self):
        q = self.structure.group.q_names if self.moving_q else []
        texture = self.texture.names if self.texture else []
        atoms = [] if self.lebail else self.structure.names
        return [f"{self.name}:{n}" for n in [*CELL, *q, *texture, *atoms]]

    def get(self):
        q = self.structure.q.ravel() if self.moving_q else []
        texture = self.texture.values if self.texture else []
        return np.concatenate([self.cell, q, texture,
                               [] if self.lebail else self.structure.get()])

    def assign(self, p):
        self.set_cell(self.average_cell(p[:6]))
        p = p[6:]
        if self.moving_q:
            group = self.structure.group
            n = group.q.size
            group.q = self._average_q(p[:n]).reshape(group.q.shape)
            p = p[n:]
        if self.texture:
            n = len(self.texture.names)
            self.texture.assign(p[:n])
            p = p[n:]
        if not self.lebail:
            self.structure.set(p)

    def set_cell(self, parameters):
        self.cell = np.asarray(parameters, float)
        self.structure.cell = Cell(*parameters)

    # The lattice has the symmetry of the group: average the metric, and q, over it.
    def average_cell(self, p):
        return average_cell(self.structure.group, p)

    def _average_q(self, q):
        q = np.reshape(q, (-1, 3))
        return np.mean([np.linalg.inv(op.E) @ (q @ op.R3 - op.R[3:, :3])
                        for op in self.structure.group.operations], axis=0).ravel()

    def relations(self):
        out = [_projector(self.average_cell, self.cell, 1e-4)]
        if self.moving_q:
            out.append(_projector(self._average_q, self.structure.q.ravel(), 1e-4))
        if self.texture:
            out.append(np.eye(len(self.texture.names)))
        lattice = scipy.linalg.block_diag(*out)
        rows = np.eye(len(lattice)) - lattice
        rows = rows[abs(rows).max(axis=1) > 1e-7]
        n = len(self.names)
        if self.lebail:
            return rows, [], []
        atoms, dependent, turning = self.structure.relations()
        k = len(lattice)
        return (np.vstack([np.pad(rows, ((0, 0), (0, n - k))), self.spread(atoms)]),
                [k + i for i in dependent], [k + i for i in turning])

    def spread(self, J):
        """Columns for the cell, q and the parameters of the structure, as columns for `names`."""
        lead = self.structure.lead
        n = lead if self.moving_q else 6
        own = np.zeros((len(J), len(self.texture.names) if self.texture else 0))
        return np.hstack([J[:, :n], own, J[:, lead:]])

    def mass(self):
        """Atomic mass units in one cell."""
        import gemmi
        from .commensurate import superstructure
        from .geometry import waves_at
        st, cells = self.structure, 1
        if st.group.commensurate:
            st, cells = superstructure(st), st.group.period

        def present(a):
            """The occupancy, averaged over x4."""
            if a.crenel is None:
                return a.occ
            if st.group.d > 1:
                x4, w, _ = st._nodes(a, 2)
                return w @ (a.occ + waves_at(a.occ_mod, x4, st.group.combinations)[:, 0])
            centre, width = a.crenel
            x4 = centre + width * ((np.arange(1000) + .5) / 1000 - .5)
            k = 2 * np.pi * np.arange(1, len(a.occ_mod) + 1)[:, None] * x4
            wave = np.sin(k).T @ a.occ_mod[:, 0] + np.cos(k).T @ a.occ_mod[:, 1]
            return min(width, 1) * (a.occ + wave.mean())
        return sum(present(a) / cells * st.multiplicity(k) * st.frame(a).share
                   * atomic_weight(a.element) * a.count
                   for k, a in enumerate(st.atoms))


def average_cell(group, p):
    """The cell parameters `p` with the metric averaged over the group."""
    ang = np.cos(np.radians(p[3:]))
    a, b, c = p[:3]
    G = np.array([[a * a, a * b * ang[2], a * c * ang[1]],
                  [a * b * ang[2], b * b, b * c * ang[0]],
                  [a * c * ang[1], b * c * ang[0], c * c]])
    G = np.mean([op.R3.T @ G @ op.R3 for op in group.operations], axis=0)
    n = np.sqrt(np.diag(G))
    G = G / np.outer(n, n)
    return np.array([*n, *DEG * np.arccos([G[1, 2], G[0, 2], G[0, 1]])])


def _projector(average, p, h):
    J = np.stack([(average(p + h * e) - average(p - h * e)) / (2 * h) for e in np.eye(len(p))],
                 axis=1)
    J[abs(J) < 1e-8] = 0
    return J


@dataclass
class PowderResult:
    Rwp: float
    Rp: float
    Rexp: float
    goof: float
    n_data: int
    n_parameters: int
    cycles: int
    converged: bool
    max_shift: float
    values: dict
    esds: dict
    singular: list
    patterns: dict                   # R values of each pattern, and R_Bragg of its phases
    history: list
    restraints: list = field(default_factory=list)    # (what, target, value, esd) of each
    n_restraints: int = 0
    at_bounds: dict = field(default_factory=dict)     # {name: value} of what ended at a bound
    by_square: dict = field(default_factory=dict)     # {name: esd} of those at zero


@dataclass
class _Peaks:
    """The reflections of one phase in one pattern."""
    H: np.ndarray
    multiplicity: np.ndarray
    intensity: np.ndarray | None = None        # m |F|^2 as extracted, for Le Bail


class PowderRefinement(LeastSquares):
    """Whole-pattern refinement of any number of phases against any number of patterns.

    `free` lists the parameters to refine, as names or patterns such as 'PbSO4:*.x'. A list
    of lists is a strategy: each stage adds its parameters to those before.
    """

    headline = ("Rwp", "goof")

    def __init__(self, phases, patterns, free, links=(), equations=(), parameters=None):
        self.phases, self.patterns, self.links = list(phases), list(patterns), list(links)
        self.stages = [[s] if isinstance(s, str) else list(s) for s in free] \
            if any(not isinstance(s, str) for s in free) else [list(free)]
        if not self.patterns or not self.phases:
            raise ValueError("a powder refinement needs a pattern and a phase")
        if len({p.name for p in self.phases}) < len(self.phases):
            raise ValueError("phase names must be unique")
        if len(self.patterns) > 1 and (len({p.name for p in self.patterns}) < len(self.patterns)
                                       or not all(p.name for p in self.patterns)):
            raise ValueError("several patterns need a unique name each")
        for pat in self.patterns:
            unknown = set(pat.phases) - {ph.name for ph in self.phases}
            if unknown:
                raise ValueError(f"unknown phase(s) in a pattern: {', '.join(sorted(unknown))}")
            if not pat.phases:
                own = InPairs if isinstance(pat, PairPattern) else InPattern
                pat.phases = {ph.name: own() for ph in self.phases}
        for pat in self.patterns:
            for ph in self.phases_in(pat):
                harmonics = pat.phases[ph.name].harmonics
                if harmonics is not None:
                    if ph.lebail:
                        raise ValueError(f"{ph.name}: extracted intensities say nothing of the "
                                         "texture")
                    harmonics.settle(ph.structure, ph.name)
                if ph.stacked:
                    self._only_for_layers(pat, ph)
                if getattr(pat, "difference", None) is not None:
                    self._only_moments(pat, ph, links, equations)
        self.own = {}                # parameters that only the equations know
        self.restrain = {ph.name: Restraints(ph.structure) for ph in self.phases
                         if ph.structure.restraints and not ph.lebail}
        self.above = {}              # {(phase, mark) of the names of a texture that stays positive:
        for ph in self.phases:       #  (itself, what its terms make in all directions)}
            if ph.texture is not None and ph.texture.positive:
                self.above[f"{ph.name}:", "odf"] = ph.texture, ph.texture.everywhere(ph.structure.cell)
        for i, pat in enumerate(self.patterns):
            for ph in self.phases_in(pat):
                own = pat.phases[ph.name].harmonics
                if own is not None and own.positive:
                    self.above[f"{self._prefix(i)}{ph.name}:", "po"] = \
                        own, own.everywhere(ph.structure.cell)
        self._start_cells()
        self._start_strain()
        self.y = np.concatenate([p.y for p in self.patterns])
        self.sigma = np.concatenate([p.sigma / np.sqrt(p.weight) for p in self.patterns])
        self.released = sum(self.stages, [])
        # Inside a step every peak keeps its range of points: points that enter and leave as it
        # moves would make chi^2 jump.
        self.hold, self.ranges, self.seen = False, {}, {}
        self.nodes = {}              # of the many peaks of a stacked phase: see `Through`
        self.neighbours, self.parts = {}, {}
        self._generate()
        self._start()
        if equations or parameters:
            self.relate(equations, parameters)
        self._apply_links()
        self.constraints()           # so that a misspelt name fails now

    @staticmethod
    def _only_moments(pattern, phase, links, equations):
        """What the difference of two patterns can say of a phase."""
        where, own = f"difference {pattern.name}: {phase.name}", pattern.phases[phase.name]
        if phase.stacked:
            raise ValueError(f"{where}: not for stacked layers")
        if getattr(own, "extinction", None):
            raise ValueError(f"{where}: its extinction depends on the nuclear intensity too; "
                             "refine the pattern itself")
        if phase.lebail or own.scale is not None:
            return
        if not phase.structure.magnetic:
            own.scale = 1.0                      # nothing is left of it
            return
        name = f"{phase.name}:scale"
        if not any(name in str(vars(ln)) for ln in links) and name not in str(equations or ""):
            raise ValueError(f"{where}: give its scale, from the refinement of a pattern with the "
                             "nuclear lines; the size of the moments hangs on it, and a difference "
                             "has no nuclear lines to find it")

    @staticmethod
    def _only_for_layers(pattern, phase):
        """What a phase of stacked layers cannot have."""
        own = pattern.phases[phase.name]
        if isinstance(pattern, PairPattern):
            raise ValueError(f"{phase.name}: no pair distribution function of stacked layers")
        if own.harmonics is not None or getattr(own, "thickness", None):
            raise ValueError(f"{phase.name}: stacked layers have neither a texture of harmonics "
                             "nor dynamical diffraction")
        for axis in own.axis, own.width_axis:
            if axis is not None and np.any(np.asarray(axis, float)[:2]):
                raise ValueError(f"{phase.name}: the only axis of stacked layers is 0 0 1")

    def structure_of(self, prefix):
        return next(ph.structure for ph in self.phases if ph.name == prefix)

    # Reflections ----------------------------------------------------------------------
    def phases_in(self, pattern):
        return [ph for ph in self.phases if ph.name in pattern.phases]

    @contextmanager
    def at(self, pattern, phase):
        """The phase with the cell that it has in this pattern."""
        own = pattern.phases[phase.name].cell
        try:
            if own is not None:
                phase.structure.cell = Cell(*own)
            yield phase
        finally:
            phase.structure.cell = Cell(*phase.cell)

    def placed(self, pattern):
        for ph in self.phases_in(pattern):
            with self.at(pattern, ph):
                yield ph

    def _start_cells(self):
        """Cells of single patterns: complete, and with the symmetry of the phase."""
        for pat in self.patterns:
            for ph in self.phases_in(pat):
                own = pat.phases[ph.name]
                if own.cell is None or own.cell is False:
                    own.cell = None
                    continue
                if len(self.patterns) == 1:
                    raise ValueError(f"{ph.name}: a cell for one pattern needs several patterns")
                if ph.moving_q:
                    raise ValueError(f"{ph.name}: a modulated phase has one cell in all patterns")
                own.cell = list(ph.cell if own.cell is True else map(float, own.cell))
                if len(own.cell) != 6:
                    raise ValueError(f"{ph.name}: the cell of a pattern needs six numbers")
                there = ph.average_cell(np.array(own.cell))
                if abs(there - own.cell).max() > 1e-3:
                    raise ValueError(f"{ph.name}: the cell in {pat.name} does not have the "
                                     "symmetry of the group")
                own.cell = there.tolist()

    def _shares_cell(self, phase):
        """Whether any pattern shows the phase with the common cell."""
        return any(ph is phase and pat.phases[ph.name].cell is None
                   for pat in self.patterns if not isinstance(pat, CrystalPattern) for ph in self.phases_in(pat))

    @staticmethod
    def _illuminate(pattern, phase):
        phase.structure.radiation = pattern.radiation
        phase.structure.wavelength = pattern.nominal     # for f' and f'', which stay fixed
        phase.structure.sine = np.sin(np.radians(pattern.two_theta / 2)) \
            if isinstance(pattern, TofPattern) else None

    def _generate(self):
        """Reflections up to the end of each pattern, for the present cells."""
        old = getattr(self, "peaks", {})
        self.peaks = {}
        for i, pat in enumerate(self.patterns):
            if isinstance(pat, PairPattern):
                self._find_pairs(i, pat)
                continue
            if isinstance(pat, CrystalPattern):
                for ph in self.placed(pat):
                    self._illuminate(pat, ph)
                    pat.start()
                    none = np.zeros((0, 3 + ph.structure.group.d), int)
                    self.peaks[i, ph.name] = _Peaks(none, np.zeros(0))
                    self.parts[i, ph.name] = np.zeros((len(pat.x), 0)), np.zeros(0)
                continue
            smax = pat.smax()
            for ph in self.placed(pat):
                self._illuminate(pat, ph)
                if ph.stacked:
                    low = 1 / pat.d_range()[1] if isinstance(pat, TofPattern) else \
                        2 * np.sin(pat.x[0] / 2 / DEG) / max(pat.wavelength)
                    self.peaks[i, ph.name] = _Peaks(*ph.structure.rods(
                        0.9 * low, 2 * smax, self._sharpest(pat, pat.phases[ph.name])))
                    continue
                # f'' makes H and -H differ, as the absorption of neutrons does
                friedel = ph.lebail or pat.radiation != "xray" and not ph.structure.absorbers()
                # without atoms, time reversal in the symmetry is what tells of magnetism
                magnetic = True if ph.lebail and any(
                    op.time < 0 for op in ph.structure.group.operations) else None
                H, m = generate(ph.structure, smax, ph.mmax, friedel, True, magnetic,
                                ph.satellites)
                if isinstance(pat, TofPattern):         # the terms of the shape may turn
                    near = self._length(ph, H) >= 1 / pat.d_range()[1]     # negative beyond
                    H, m = H[near], m[near]
                k = np.argsort(self._length(ph, H), kind="stable")
                peaks = _Peaks(H[k], m[k])
                if ph.lebail:
                    before = old.get((i, ph.name))
                    known = {} if before is None else \
                        dict(zip(map(tuple, before.H), before.intensity / before.multiplicity))
                    peaks.intensity = np.array(
                        [known.get(tuple(h), np.nan) for h in peaks.H]) * peaks.multiplicity
                    if known:
                        peaks.intensity = np.nan_to_num(
                            peaks.intensity, nan=float(np.nanmean(peaks.intensity)))
                self.peaks[i, ph.name] = peaks

    @staticmethod
    def _sharpest(pat, own):
        """The smallest FWHM of a peak anywhere in a pattern, in units of 1/d."""
        if isinstance(pat, TofPattern):
            d = np.geomspace(*pat.d_range(), 50)
            _, _, variance, L = pat.shape(d, own, False)
            width = pseudo_voigt_parameters(np.sqrt(8 * np.log(2) * np.maximum(variance, 0)),
                                            np.maximum(L, 0))[0]
            return (width / (pat.profile["difC"] * d * d)).min()
        prof, theta = pat.terms(own), np.linspace(pat.x[0], min(pat.x[-1], 179), 50) / 2 / DEG
        tan, cos = np.tan(theta), np.cos(theta)
        G2 = np.maximum(prof["U"] * tan**2 + prof["V"] * tan + prof["W"], 1e-10)
        L = np.maximum((prof["X"] + own.X) / cos + (prof["Y"] + own.Y) * tan, 0)
        return (pseudo_voigt_parameters(np.sqrt(G2), L)[0] / DEG * cos).min() / max(pat.wavelength)

    def _find_pairs(self, i, pat):
        """Of a pair distribution function: the atoms of each phase, and no reflections."""
        for ph in self.placed(pat):
            if ph.lebail:
                raise ValueError(f"{ph.name}: a pair distribution function needs its atoms")
            self.neighbours[i, ph.name] = Neighbours(ph.structure, pat.radiation, ph.name)
            none = np.zeros((0, 3 + ph.structure.group.d), int)
            self.peaks[i, ph.name] = _Peaks(none, np.zeros(0))
            self.parts[i, ph.name] = np.zeros((len(pat.x), 0)), np.zeros(0)

    def _pairs(self, i, phase, derivatives=False, active=()):
        """G(r) of a phase with a scale of 1, and {parameter: its slope}."""
        pat, prefix = self.patterns[i], self._prefix(i)
        own, wanted, full = pat.phases[phase.name], set(), {}
        for front, names in ((f"{phase.name}:", phase.structure.names),
                             (prefix, ("qdamp", "qbroad")), (f"{prefix}{phase.name}:", own.names)):
            for name in names:
                if front + name in active:
                    full[name] = front + name
        G, slopes = pat.curve(own, self.neighbours[i, phase.name], full,
                              self._displaced(i, phase, active) if derivatives else ())
        return G, {full.get(name, name): column for name, column in slopes.items()}

    @staticmethod
    def _length(phase, H):
        st = phase.structure
        return 2 * st.cell.stol(st.group.scattering(H))

    # Anisotropic strain ----------------------------------------------------------------
    def _start_strain(self):
        """Every term of each strain tensor, checked against the symmetry of the phase."""
        self.tensor = {}                 # phase: names, exponents, projector on the symmetry
        for pat in self.patterns:
            for ph in self.placed(pat):
                own = pat.phases[ph.name]
                if own.strain is None:
                    continue
                if not 0 <= own.eta <= 1:
                    raise ValueError(f"{ph.name}: eta must be between 0 and 1")
                names, powers, P = self.tensor.setdefault(ph.name, strain_symmetry(ph.structure.group))
                if isinstance(own.strain, dict):
                    if set(own.strain) - set(names):
                        raise ValueError(f"{ph.name}: the terms of strain are {', '.join(names)}")
                    s = np.array([float(own.strain.get(k, 0.0)) for k in names])
                    if abs(P @ s - s).max() > 2e-3 * abs(s).max():
                        want = ", ".join(f"{k}: {v:.5g}" for k, v in zip(names, P @ s)
                                         if abs(v) > 1e-9)
                        raise ValueError(f"{ph.name}: this strain does not have the symmetry of "
                                         f"the group; its average over it is {want}")
                else:                    # 1/d^2 squared, as a polynomial
                    if float(own.strain) <= 0:
                        raise ValueError(f"{ph.name}: a strain to start from must be positive")
                    H = _indices(powers)
                    H4 = ph.structure.group.whole(H)
                    square = (2 * float(own.strain) * self._length(ph, H4) ** 2) ** 2
                    s = np.linalg.lstsq(monomials(H, powers), square, rcond=None)[0]
                own.strain = dict(zip(names, (P @ s).tolist()))

    def _spread(self, pat, phase, H):
        """100 times the FWHM of 1/d^2 from strain, and its slope by each term of the tensor."""
        own = pat.phases[phase.name]
        if own.strain is None:
            return None, None
        powers = self.tensor[phase.name][1]
        st = phase.structure
        terms = monomials(st.group.scattering(H) if st.group.commensurate
                          else H[:, :powers.shape[1]], powers)
        square = terms @ np.array(list(own.strain.values()))
        floor = 1e-6 * (self._length(phase, H) ** 4).clip(1e-12)     # a strain of 0.0005 %
        if not pat.abs_width and (square < -floor).any():
            worst = H[np.argmin(square / floor)].tolist()
            raise ValueError(f"{phase.name}: the strain tensor is negative for reflection {worst}")
        spread = np.sqrt(np.maximum(abs(square), floor))
        turn = np.where(square < 0, -1.0, 1.0)
        return spread, terms * (turn / (2 * spread))[:, None]

    def _add_strain(self, i, phase, active, add, dG, dL, G, width, spread, slope, I):
        """Derivatives by the strain terms, where `width` is the FWHM the strain gives."""
        own, prefix = self.patterns[i].phases[phase.name], self._prefix(i) + phase.name
        rise = I * (1 - own.eta) * width / G              # dG by the Gaussian strain width
        for k, name in enumerate(own.strain):
            if f"{prefix}:{name}" in active:
                by = width / spread * slope[:, k]
                add(f"{prefix}:{name}", times(dG, rise * (1 - own.eta) * by)
                    + times(dL, I * own.eta * by))
        if f"{prefix}:eta" in active:
            add(f"{prefix}:eta", times(dL, I * width) - times(dG, rise * width))

    def _intensity(self, pattern, phase, H, derivatives=False):
        self._illuminate(pattern, phase)
        if phase.stacked and derivatives:
            phase.structure.wanted = {n for n, on in zip(phase.structure.names,
                                                         self._active_of(phase)) if on}
        value, grad = phase.structure.intensity(H, derivatives)
        if getattr(pattern, "difference", None) is not None:     # the nuclei are gone from it
            bare, slope = phase.structure.intensity(H, derivatives, moments=False)
            value, grad = value - bare, grad - slope if derivatives else None
        return value, grad

    def _active_of(self, phase):
        """Of each parameter of the phase's structure, whether it may change."""
        at = {n: on for n, on in zip(self.names, self.active)}
        return [at[f"{phase.name}:{n}"] for n in phase.structure.names]

    def _width_name(self, i, phase, name):
        """The parameter that holds this term of the profile for the phase."""
        own = name in self.patterns[i].phases[phase.name].profile
        return self._prefix(i) + (f"{phase.name}:{name}" if own else name)

    # Pattern calculation --------------------------------------------------------------
    def _phase_pattern(self, i, phase, derivatives, active):
        """Profile matrix (points, reflections) for unit m|F|^2, and everything needed for
        derivatives: {parameter: column} for the parameters of `active`."""
        pat, peaks = self.patterns[i], self.peaks[i, phase.name]
        if isinstance(pat, TofPattern):
            return self._tof_pattern(i, phase, derivatives, active)
        own = pat.phases[phase.name]
        prof = pat.terms(own)
        optics = pat.aberrations()
        lines = pat.line_width or (0.0,) * len(pat.wavelength)
        skew = [prof[k] for k in pat.SKEW] if pat.SKEW[0] in prof else None
        n = len(peaks.H)
        length = self._length(phase, peaks.H)
        orient, dorient = self._orientation(pat, phase, own, peaks.H)
        weights = np.array([1.0, *pat.ratio])
        A = 0
        columns = {}
        spread, slope = self._spread(pat, phase, peaks.H)
        along = self._along(phase, own, peaks.H)
        dimmed, dlog, f = 1.0, 0.0, None            # by dynamical diffraction, of electrons
        if own.thickness and not phase.lebail:
            f = self._intensity(pat, phase, peaks.H, derivatives)
            dimmed, dlog = blackman(self._passage(pat, phase, own, f[0]))
        strength = orient * dimmed
        few = phase.stacked and along is None and spread is None

        def geometry(k, wavelength, line, seen, check=True):
            s = np.minimum(k * wavelength / 2, 0.99999999)
            theta = np.arcsin(s)
            pos = 2 * DEG * theta + pat.zero
            if pat.displacement is not None:
                pos = pos - 2 * DEG * pat.displacement / pat.radius * np.cos(theta)
            if pat.transparency is not None:         # <e> of fundamental.py, with d = 1/mu
                pos = pos - DEG * pat.transparency / (2 * pat.radius) * np.sin(2 * theta)
            if pat.offset is not None:
                pos = pos + DEG / pat.radius * (pat.offset[0] * np.cos(2 * theta)
                                                + pat.offset[1] * np.sin(2 * theta))
            tan, cos = np.tan(theta), np.cos(theta)
            G2 = prof["U"] * tan**2 + prof["V"] * tan + prof["W"]
            if pat.abs_width:
                G2 = mended(G2, pat.abs_width, 1e-10, pat.narrow)[0]
            elif not check or pat.line_width and (G2 >= 0).all():
                G2 = np.maximum(G2, 1e-10)
            if (G2 <= 0).any():
                raise ValueError("the Gaussian width squared U tan^2 + V tan + W is not positive "
                                 f"at 2theta = {pos[np.argmin(G2)]:.1f}")
            X, Y = own.widths(None if along is None else along[seen])[0]
            L = (prof["X"] + X) / cos + (prof["Y"] + Y) * tan + prof.get("Z", 0.0) \
                + 2e-3 * DEG * line / wavelength * tan
            if check and (L < 0).any():
                raise ValueError("the Lorentzian width is negative at 2theta = "
                                 f"{pos[np.argmin(L)]:.1f}")
            if prof.get("SHL", 0) < 0:
                raise ValueError("the asymmetry SHL is negative")
            if spread is not None:
                strain = 0.01 * DEG * tan / k**2 * spread[seen]
                G2 = G2 + ((1 - own.eta) * strain) ** 2
                L = L + own.eta * strain
            return theta, pos, np.sqrt(G2), L, pat.lorentz(theta) * pat.sample(theta, own)

        parts = []
        for which, (wavelength, share, line) in enumerate(zip(pat.wavelength, weights, lines)):
            key = i, phase.name, which
            if not self.hold:
                self.seen[key] = np.flatnonzero(length * wavelength / 2 < 0.99999)
            seen = self.seen[key]
            theta, pos, G, L, factor = geometry(length[seen], wavelength, line, seen)
            seen_factor = share * factor * strength[seen]
            peak, between = (theta, pos, G, L), None
            if few:                     # drawn at some angles, and interpolated between them
                if not self.hold:
                    self.nodes[key] = nodes_between(theta, pseudo_voigt_parameters(G, L)[0])
                peak = geometry(2 * np.sin(self.nodes[key]) / wavelength, wavelength, line,
                                slice(0), False)[:4]
            if not self.hold:
                self.ranges[key] = peak_ranges(pat.x, peak[1], 2 * DEG * peak[0],
                                               pseudo_voigt_parameters(*peak[2:])[0], optics,
                                               pat.window)
            mats = profile_matrices(pat.x, peak[1], 2 * DEG * peak[0], *peak[2:], optics,
                                    self.ranges[key], derivatives, skew)
            if few:
                between = interpolation(self.nodes[key], theta)
                mats = [Through([(m, between)]) for m in (mats if derivatives else [mats])]
            P = mats[0] if derivatives or few else mats
            A = A + (P.placed if few else partial(_scatter, P))(seen, seen_factor, n)
            parts.append((wavelength, share, line, seen, theta, pos, G, L, factor, mats, peak,
                          between))
        if not derivatives:
            return A, None
        if phase.lebail:
            F2, grad, scale = peaks.intensity, None, 1.0
        else:
            f, g = f or self._intensity(pat, phase, peaks.H, True)
            F2, grad, scale = peaks.multiplicity * f, g, own.scale
        prefix = self._prefix(i)

        def add(name, column):
            columns[name] = columns[name] + column if name in columns else column

        for which, (wavelength, share, line, seen, theta, pos, G, L, factor, mats, peak,
                    between) in enumerate(parts):
            P, dpos, dG, dL, dtt, *dskew = mats
            base = scale * F2[seen] * share * strength[seen]
            I = base * factor
            tan, cos = np.tan(theta), np.cos(theta)
            if prefix + "zero" in active:
                add(prefix + "zero", times(dpos, I))
            if which and prefix + pat.ratio_names()[which - 1] in active:
                add(prefix + pat.ratio_names()[which - 1],
                    times(P, scale * F2[seen] * strength[seen] * factor))
            if prefix + "displacement" in active:
                add(prefix + "displacement", times(dpos, -2 * DEG / pat.radius * cos * I))
            if prefix + "transparency" in active:
                add(prefix + "transparency",
                    times(dpos, -DEG / (2 * pat.radius) * np.sin(2 * theta) * I))
            turn = mended(prof["U"] * tan**2 + prof["V"] * tan + prof["W"],
                          pat.abs_width, 1e-10, pat.narrow)[1]
            for name, value in (("U", tan**2), ("V", tan), ("W", 1.0)):
                full = self._width_name(i, phase, name)
                if full in active:
                    add(full, times(dG, I * turn * value / (2 * G)))
            for name, mat in zip(pat.SKEW, dskew):
                if prefix + name in active:
                    add(prefix + name, times(mat, I))
            for name, value in (("offset_x", np.cos(2 * theta)), ("offset_y", np.sin(2 * theta))):
                if prefix + name in active:
                    add(prefix + name, times(dpos, DEG / pat.radius * value * I))
            for name, value in (("X", 1 / cos), ("Y", tan), ("Z", np.ones(len(seen)))):
                if prefix + name in active:
                    add(prefix + name, times(dL, I * value))
            by = own.widths(None if along is None else along[seen])[1]
            for name, value in zip(("X", "XA", "Y", "YA"), (by[0] / cos, by[1] / cos,
                                                             by[2] * tan, by[3] * tan)):
                if f"{prefix}{phase.name}:{name}" in active:
                    add(f"{prefix}{phase.name}:{name}", times(dL, I * value))
            if spread is not None:
                self._add_strain(i, phase, active, add, dG, dL, G,
                                 0.01 * DEG * tan / length[seen] ** 2 * spread[seen],
                                 spread[seen], slope[seen], I)
            for name, values, options in pat.trials():
                if prefix + name not in active:
                    continue
                angle, where, *widths = peak
                width = pseudo_voigt_parameters(*widths)[0]
                span = peak_ranges(pat.x, where, 2 * DEG * angle, width, options[0], pat.window)
                hi, lo = (profile_matrices(pat.x, where, 2 * DEG * angle, *widths, v, span,
                                           skew=skew) for v in options)
                add(prefix + name, (hi - lo) @ (I if between is None else between @ I)
                    / (values[0] - values[1]))

            for full, put, value in self._sample_terms(prefix, pat, phase, own):
                if full in active:          # terms of the correction for the sample
                    h = 1e-5
                    up, down = (put(value + e) or pat.sample(theta, own) for e in (h, -h))
                    put(value)
                    add(full, times(P, I * np.log(up / down) / (2 * h)))

            # anything that moves the peak through |k| or the wavelength
            def moved(k_seen, lam):
                theta_, pos, G_, L_, f_ = geometry(k_seen, lam, line, seen, False)
                return pos, G_, L_, f_, 2 * DEG * theta_

            def shift(dk, dlam):
                e = 1e-5 * min(wavelength, 1.0)
                p1 = moved(length[seen] + e * dk, lam=wavelength + e * dlam)
                p0 = moved(length[seen] - e * dk, lam=wavelength - e * dlam)
                d = [(a - b) / (2 * e) for a, b in zip(p1, p0)]
                return times(dpos, I * d[0]) + times(dG, I * d[1]) + times(dL, I * d[2]) \
                    + times(P, base * d[3]) + times(dtt, I * d[4])
            if prefix + "wavelength" in active:
                add(prefix + "wavelength",
                    shift(np.zeros(len(seen)), wavelength / pat.wavelength[0]))
                if own.thickness and not phase.lebail:
                    wave = pat.wavelength[0]
                    more = np.broadcast_to(dlog, n)[seen] / (wave * mass_ratio(wave) ** 2)
                    add(prefix + "wavelength", times(P, I * more))
            for name, dlength in self._lattice_shifts(i, phase, peaks.H, active):
                add(name, shift(dlength[seen], 0.0))
        if own.thickness and not phase.lebail:
            I = scale * F2 * dlog
            if f"{prefix}{phase.name}:thickness" in active:
                add(f"{prefix}{phase.name}:thickness", times(A, I / own.thickness))
            volume = phase.structure.cell.volume
            for name, h, put in self._displaced(i, phase, active):
                put(1)
                up = phase.structure.cell.volume
                put(-1)
                down = phase.structure.cell.volume
                put(0)
                add(name, times(A, -I * (up - down) / (2 * h * volume)))
        self._add_intensity(i, phase, A, F2, grad, orient, dorient, active, add, 1 + dlog / 2)
        return A, columns

    @staticmethod
    def _along(phase, own, H):
        """Squared cosines of the angles between reflections and the axis of the crystallites."""
        if own.width_axis is None:
            return None
        st = phase.structure
        axis = np.asarray(own.width_axis, float)
        for op in st.group.operations:
            turned = axis @ op.R3
            if min(abs(turned - axis).max(), abs(turned + axis).max()) > 1e-9:
                raise ValueError(f"{phase.name}: the symmetry turns the width_axis, so the "
                                 "crystallites cannot have it as their only axis")
        a, k = st.cell.cartesian_q(axis), st.cell.cartesian_q(st.group.scattering(H))
        return np.minimum((k @ a) ** 2 / ((k * k).sum(1) * (a @ a)), 1.0)

    @staticmethod
    def _passage(pat, phase, own, f):
        """lambda |F| t / V of the electrons, with their relativistic mass."""
        wave = pat.wavelength[0]
        return wave * mass_ratio(wave) * np.sqrt(np.maximum(f, 0)) * own.thickness \
            / phase.structure.cell.volume

    @staticmethod
    def _sample_terms(prefix, pat, phase, own):
        """Name, setter and value of what `Pattern.sample` depends on."""
        if pat.plate:
            yield prefix + "mut", lambda v: setattr(pat, "mut", v), pat.mut
        if own.roughness:
            for key in "rough1", "rough2":
                yield (f"{prefix}{phase.name}:{key}", lambda v, key=key: setattr(own, key, v),
                       getattr(own, key))

    def curves(self, i, phase, length):
        """The lines pattern i would have at each 1/d of `length`, one a column, with the profile
        of a phase and heights of no meaning."""
        key, bare = (i, phase.name), copy(phase)
        bare.lebail = True                      # no atoms: their factors are for whole indices
        axis = np.zeros(self.peaks[key].H.shape[1])
        axis[2] = 1.0
        H = np.outer(np.asarray(length, float) / self._length(phase, axis[None])[0], axis)
        kept = self.peaks[key], dict(self.seen), dict(self.ranges), self.hold
        try:
            self.peaks[key] = _Peaks(H, np.ones(len(H)), np.ones(len(H)))
            self.hold = False
            A = self._phase_pattern(i, bare, False, ())[0]
        finally:
            self.peaks[key], self.seen, self.ranges, self.hold = kept
        return A.toarray() if hasattr(A, "toarray") else np.asarray(A)

    def _tof_pattern(self, i, phase, derivatives, active):
        """The same for one bank of a time-of-flight instrument."""
        pat, peaks = self.patterns[i], self.peaks[i, phase.name]
        own = pat.phases[phase.name]
        d = 1 / self._length(phase, peaks.H)
        orient, dorient = self._orientation(pat, phase, own, peaks.H)
        spread, slope = self._spread(pat, phase, peaks.H)
        along = self._along(phase, own, peaks.H)
        alpha, beta, variance, L = pat.shape(d, own, spread=spread, along=along)
        G = np.sqrt(8 * np.log(2) * variance)
        key = i, phase.name, 0
        if not self.hold:
            self.ranges[key] = tof_ranges(pat.x, pat.position(d), alpha, beta,
                                          pseudo_voigt_parameters(G, L)[0], pat.window,
                                          mirrored=pat.gsas_shape)
        grad, f = None, None
        if not phase.lebail:
            f = self._intensity(pat, phase, peaks.H, derivatives)
            f, grad = f if derivatives else (f[0], None)

        def dimmed(d, f):                   # Sabine's y, and x dy/dx
            if own.extinction is None or phase.lebail:
                return np.ones(len(d)), np.zeros(len(d))
            x = own.extinction * pat.wavelengths(d) ** 2 * f
            y, slope = extinction(x, pat.two_theta)
            return y, x * slope
        y, xdy = dimmed(d, f)
        factor = pat.factor(d) * y * orient
        mats = tof_matrices(pat.x, pat.position(d), alpha, beta, G, L, self.ranges[key],
                            derivatives, pat.gsas_shape)
        P = mats[0] if derivatives else mats
        A = _scatter(P, np.arange(len(d)), factor, len(d))
        if not derivatives:
            return A, None
        F2 = peaks.intensity if phase.lebail else own.scale * peaks.multiplicity * f
        I = F2 * factor
        _, dpos, dalpha, dbeta, dG, dL = mats
        wide, broad = 4 * np.log(2) / G, 1.0          # dG/d variance, dL/dL
        if pat.abs_width:                             # the slope turns with the sign
            c = pat.terms(own)
            wide = wide * mended(pat.variance(d, own), pat.abs_width, 1e-3, 1.0)[1]
            X, Y = own.widths(along)[0]
            broad = mended(c["gam0"] + (c["gam1"] + Y) * d + (c["gam2"] + X) * d**2,
                           pat.abs_width)[1]
        by = own.widths(along)[1]
        prefix, columns = self._prefix(i), {}

        def add(name, column):
            columns[name] = columns[name] + column if name in columns else column
        edges = [(dpos, {"zero": 1.0, "difC": d, "difA": d**2, "difB": 1 / d}),
                 (dalpha, {"alpha0": 1.0, "alpha1": 1 / d}),
                 (dbeta, {"beta0": 1.0, "beta1": d**-4, "betaq": d**-2})]
        if pat.mixed:
            names = [n for _, terms in edges for n in terms] + list(pat.THERMAL)
            slopes = {n: pat.edge_slopes(n, d) for n in names if prefix + n in active}
            edges = [(mat, {n: v[k] for n, v in slopes.items()})
                     for k, mat in enumerate((dpos, dalpha, dbeta))]
        for mat, terms in (
                *edges,
                (dG, {"sig0": wide, "sig1": wide * d**2, "sig2": wide * d**4, "sigq": wide / d,
                      "sigd": wide / d**2,
                      f"{phase.name}:S": wide * d**4}),
                (dL, {"gam0": broad, "gam1": broad * d, "gam2": broad * d**2,
                      f"{phase.name}:X": broad * d**2 * by[0],
                      f"{phase.name}:XA": broad * d**2 * by[1],
                      f"{phase.name}:Y": broad * d * by[2],
                      f"{phase.name}:YA": broad * d * by[3]})):
            for name, value in terms.items():
                full = self._width_name(i, phase, name)
                if full in active:
                    add(full, times(mat, I * value))
        if spread is not None:
            width = pat.strain_width(d, spread)
            self._add_strain(i, phase, active, add, dG, dL, G, width, spread, slope, I)
            if prefix + "difC" in active:             # which turns d into time
                g = (1 - own.eta) ** 2 * width**2 / G
                add(prefix + "difC", (times(dG, I * g) + times(dL, I * own.eta * width))
                    / pat.profile["difC"])
        if prefix + "muR" in active:
            h, wave = 1e-5, pat.wavelengths(d)
            up, down = (pat.transmission((pat.muR + e) * wave) for e in (h, -h))
            add(prefix + "muR", times(P, I * np.log(up / down) / (2 * h)))
        if f"{prefix}{phase.name}:extinction" in active:
            x = own.extinction * pat.wavelengths(d) ** 2 * f
            slope = extinction(x, pat.two_theta)[1] * pat.wavelengths(d) ** 2 * f
            add(f"{prefix}{phase.name}:extinction", times(P, I * slope / y))
        shifts = list(self._lattice_shifts(i, phase, peaks.H, active))
        if shifts:                          # everything that follows d, at constant |F|^2
            h = 1e-6 * d

            def follow(d):
                alpha, beta, variance, L = pat.shape(d, own, False, spread, along)
                return (pat.position(d), alpha, beta, np.sqrt(8 * np.log(2) * variance), L,
                        pat.factor(d) * dimmed(d, f)[0])
            slopes = [(a - b) / (2 * h) for a, b in zip(follow(d + h), follow(d - h))]
            slopes[-1] = slopes[-1] / (factor / orient)
            for name, dlength in shifts:
                dd = -d * d * dlength
                add(name, sum(times(mat, I * s * dd) for mat, s in
                              zip((dpos, dalpha, dbeta, dG, dL, P), slopes)))
        self._add_intensity(i, phase, A, F2 if phase.lebail else peaks.multiplicity * f, grad,
                            orient, dorient, active, add, 1 + xdy / y)
        return A, columns

    def _add_intensity(self, i, phase, A, F2, grad, orient, dorient, active, add, follows=1.0):
        """Derivatives through m|F|^2 and the orientation. `follows` is d ln I / d ln|F|^2,
        which extinction makes less than 1."""
        pat, peaks, prefix = self.patterns[i], self.peaks[i, phase.name], self._prefix(i)
        own, st = pat.phases[phase.name], phase.structure
        scale = 1.0 if phase.lebail else own.scale
        for name, value in self._lattice_intensity(i, phase, own, peaks, active, F2, orient,
                                                   follows):
            add(name, scale * (times(A, value)))
        if not phase.lebail:
            if f"{prefix}{phase.name}:scale" in active:
                add(f"{prefix}{phase.name}:scale", times(A, F2))
            keep = [k for k, name in enumerate(st.names) if f"{phase.name}:{name}" in active]
            if keep:
                weight = scale * peaks.multiplicity * follows
                block = times(A, weight[:, None] * grad[:, keep])
                for c, k in enumerate(keep):
                    add(f"{phase.name}:{st.names[k]}", block[:, c])
        if dorient is not None and f"{prefix}{phase.name}:r" in active:
            add(f"{prefix}{phase.name}:r", times(A, scale * F2 * dorient / orient))
        for front, texture in (("", phase.texture), (prefix, own.harmonics)):
            names = [f"{front}{phase.name}:{n}" for n in texture.names] if texture else []
            if set(names) & active:
                keep = [k for k, name in enumerate(names) if name in active]
                slopes = self._facing(pat, phase, texture, peaks.H)
                share = scale * F2 / _apart(1 + slopes @ texture.values)
                block = times(A, share[:, None] * slopes[:, keep])
                for c, k in enumerate(keep):
                    add(names[k], block[:, c])
        if own.random is not None and f"{prefix}{phase.name}:random" in active:
            h, share, values = 1e-4, own.random, []
            for own.random in share + h, share - h:
                values.append(self._orientation(pat, phase, own, peaks.H)[0])
            own.random = share
            add(f"{prefix}{phase.name}:random",
                times(A, scale * F2 * (values[0] - values[1]) / (2 * h * orient)))

    def _displaced(self, i, phase, active):
        """Call for each active lattice parameter: yields its name, step, and a setter."""
        st, cell = phase.structure, self.patterns[i].phases[phase.name].cell
        front = "" if cell is None else self._prefix(i)
        cell = np.array(phase.cell if cell is None else cell)
        for k, name in enumerate(CELL):
            if f"{front}{phase.name}:{name}" in active:
                h = 1e-4 if k < 3 else 1e-3

                def put(sign, k=k, h=h):
                    p = cell.copy()
                    p[k] += sign * h
                    st.cell = Cell(*p)
                yield f"{front}{phase.name}:{name}", h, put
        if phase.moving_q:
            for k, name in enumerate(st.group.q_names):
                if f"{phase.name}:{name}" in active:
                    q = st.group.q.copy()

                    def put(sign, k=k, q=q):
                        st.group.q = q + sign * 1e-5 * np.eye(q.size)[k].reshape(q.shape)
                    yield f"{phase.name}:{name}", 1e-5, put

    def _lattice_shifts(self, i, phase, H, active):
        for name, h, put in self._displaced(i, phase, active):
            put(1)
            up = self._length(phase, H)
            put(-1)
            down = self._length(phase, H)
            put(0)
            yield name, (up - down) / (2 * h)

    def _lattice_intensity(self, i, phase, own, peaks, active, F2, orient, follows):
        """Change of O m|F|^2 with the lattice, at constant peak position, over O."""
        pat = self.patterns[i]
        for name, h, put in self._displaced(i, phase, active):
            f, o = [], []
            for sign in (1, -1):
                put(sign)
                f.append(F2 if phase.lebail else
                         peaks.multiplicity * self._intensity(pat, phase, peaks.H)[0])
                o.append(self._orientation(pat, phase, own, peaks.H)[0])
            put(0)
            yield name, (follows * (f[0] - f[1]) + F2 * (o[0] - o[1]) / orient) / (2 * h)

    def _facing(self, pat, phase, texture, H):
        """What each term of a texture adds to the reflections in this pattern."""
        st = phase.structure
        return texture.functions(st.cell.cartesian_q(st.group.scattering(H)),
                                 texture.along(pat.facing(self._length(phase, H))))

    def _orientation(self, pat, phase, own, H):
        """What the orientation of the crystallites makes of each reflection, and d/dr."""
        value, slope = self._march(phase, own, H)
        for texture in filter(None, (phase.texture, own.harmonics)):
            factor = _apart(1 + self._facing(pat, phase, texture, H) @ texture.values)
            value, slope = value * factor, None if slope is None else slope * factor
        return value, slope

    @staticmethod
    def _march(phase, own, H):
        """March-Dollase factor, averaged over the equivalent reflections, and d/dr."""
        if own.axis is None:
            return np.ones(len(H)), None
        march = own.texture == "march"
        if own.r <= 0 and march:
            raise ValueError(f"{phase.name}: the March-Dollase r must be positive")
        st, r = phase.structure, own.r
        axis = st.cell.cartesian_q(np.asarray(own.axis, float))
        axis = axis / np.linalg.norm(axis)
        value, slope, rotations = 0, 0, st.group.laue_rotations()
        for R in rotations:
            h = H @ R
            k = st.cell.cartesian_q(st.group.scattering(h))
            c2 = (k @ axis) ** 2 / (k * k).sum(1)
            if not march:
                a2 = np.arccos(np.sqrt(np.clip(c2, 0, 1))) ** 2
                value = value + np.exp(-r * a2)
                slope = slope - a2 * np.exp(-r * a2)
                continue
            t = r * r * c2 + (1 - c2) / r
            value = value + t**-1.5
            slope = slope - 1.5 * t**-2.5 * (2 * r * c2 - (1 - c2) / r**2)
        value, slope = value / len(rotations), slope / len(rotations)
        if own.random is not None:
            return own.random + (1 - own.random) * value, (1 - own.random) * slope
        return value, slope

    def calculate(self, derivatives=False):
        names = self.names
        active = {n for n, on in zip(names, self.active) if on} if derivatives else set()
        out, blocks = [], []
        self.parts = {}
        for i, pat in enumerate(self.patterns):
            y = pat.background_curve()
            J = np.zeros((len(pat.x), len(names)), order="F") if derivatives else None
            if derivatives:
                for name, column in pat.background_columns().items():
                    J[:, names.index(self._prefix(i) + name)] = column
            for ph in self.placed(pat):
                peaks = self.peaks[i, ph.name]
                if isinstance(pat, PairPattern):
                    G, columns = self._pairs(i, ph, derivatives, active)
                    y = y + pat.phases[ph.name].scale * G
                    self.parts[i, ph.name] = np.zeros((len(pat.x), 0)), np.zeros(0)
                    for name, column in columns.items():
                        J[:, names.index(name)] += column
                    continue
                if isinstance(pat, CrystalPattern):
                    self._illuminate(pat, ph)
                    I, shared, own = pat.intensities(derivatives)
                    y = y + I
                    self.parts[i, ph.name] = np.zeros((len(pat.x), 0)), np.zeros(0)
                    for front, columns in (f"{ph.name}:", shared), (self._prefix(i), own):
                        for name, column in columns.items():
                            if front + name in active:
                                J[:, names.index(front + name)] += column
                    continue
                A, columns = self._phase_pattern(i, ph, derivatives, active)
                if ph.lebail:
                    I = peaks.intensity
                else:
                    I = pat.phases[ph.name].scale * peaks.multiplicity \
                        * self._intensity(pat, ph, peaks.H)[0]
                y = y + times(A, I)
                self.parts[i, ph.name] = A, I
                for name, column in (columns or {}).items():
                    J[:, names.index(name)] += column
            out.append(y)
            blocks.append(J)
        return np.concatenate(out), np.vstack(blocks) if derivatives else None

    # Parameters -----------------------------------------------------------------------
    def _prefix(self, i):
        return f"{self.patterns[i].name}/" if len(self.patterns) > 1 else ""

    @property
    def names(self):
        out = list(self.own)
        out += [self._prefix(i) + n for i, p in enumerate(self.patterns)
               for n in p.parameters(self.phases_in(p))]
        return out + [n for ph in self.phases for n in ph.names]

    def get(self):
        own = [np.array([np.nan if v is None else v
                         for v in p.parameters(self.phases_in(p)).values()], float)
               for p in self.patterns]
        return np.concatenate([list(self.own.values()), *own] + [ph.get() for ph in self.phases])

    def _start_local(self, values):
        self.own = dict(values)

    def _assign(self, p):
        i = len(self.own)
        self.own = dict(zip(self.own, p[:i].tolist()))
        for pat in self.patterns:
            phases = self.phases_in(pat)
            keys = list(pat.parameters(phases))
            pat.assign(dict(zip(keys, p[i:i + len(keys)].tolist())), phases)
            for ph in phases:
                own = pat.phases[ph.name]
                if own.cell is not None:
                    own.cell = ph.average_cell(np.array(own.cell)).tolist()
            i += len(keys)
        for ph in self.phases:
            n = len(ph.names)
            ph.assign(p[i:i + n])
            i += n

    def relations(self):
        n = len(self.names)
        i = n - sum(len(ph.names) for ph in self.phases)
        rows, self._dependent, self.turning = [np.zeros((0, n))], [], []
        for ph in self.phases:
            block, dependent, turning = ph.relations()
            rows.append(np.pad(block, ((0, 0), (i, n - i - len(ph.names)))))
            self._dependent += [i + k for k in dependent]
            self.turning += [i + k for k in turning]
            i += len(ph.names)
        i = len(self.own)
        for pat in self.patterns:
            keys = list(pat.parameters(self.phases_in(pat)))
            for ph in self.phases_in(pat):
                if pat.phases[ph.name].cell is not None:
                    P = _projector(ph.average_cell, np.array(pat.phases[ph.name].cell), 1e-4)
                    block = np.zeros((6, n))
                    block[:, [i + keys.index(f"{ph.name}:{k}") for k in CELL]] = np.eye(6) - P
                    rows.append(block[abs(block).max(axis=1) > 1e-7])
                if pat.phases[ph.name].strain is not None:
                    P = self.tensor[ph.name][2]
                    block = np.zeros((len(P), n))
                    at = [i + keys.index(f"{ph.name}:{k}") for k in self.tensor[ph.name][0]]
                    block[:, at] = np.eye(len(P)) - P
                    rows.append(block[abs(block).max(axis=1) > 1e-9])
            i += len(keys)
        return rows

    def dependent(self):
        return self._dependent

    def floating(self):
        n = len(self.names)
        i, out = n - sum(len(ph.names) for ph in self.phases), []
        for ph in self.phases:
            if not ph.lebail:
                m = len(ph.structure.names)
                j = i + len(ph.names) - m
                out.append(tuple(np.pad(v, ((0, 0), (j, n - j - m)))
                                 for v in ph.structure.floating()))
            i += len(ph.names)
        return out

    def ridden(self):
        return {f"{ph.name}:{name}" for ph in self.phases if not ph.lebail
                for name in ph.structure.ridden}

    def restraints(self):
        if not self.restrain and not self.above:
            return None
        names = self.names
        n = len(names)
        i = n - sum(len(ph.names) for ph in self.phases)
        out = []
        for ph in self.phases:
            if ph.name in self.restrain:
                delta, esd, J, share = self.restrain[ph.name].evaluate()
                J = ph.spread(J)
                out.append((delta, esd, np.pad(J, ((0, 0), (i, n - i - J.shape[1]))), share))
            i += len(ph.names)
        for (front, _), (texture, functions) in self.above.items():
            # Every direction where the density is below zero counts as one observation, and all of
            # them stay on the list, or chi^2 would jump as they come and go.
            density = 1 + functions @ texture.values
            below = density < 0
            J, count = np.zeros((len(density), n)), len(density)
            J[:, [names.index(front + k) for k in texture.names]] = functions * below[:, None]
            out.append((np.where(below, -density, 0.0),
                        np.full(count, texture.positive / np.sqrt(count)), J,
                        np.full(count, 1 / count)))
        return tuple(np.concatenate(v) for v in zip(*out))

    def fixed(self, rows=None):
        """Everything that was not released. A released parameter takes with it those that
        symmetry or a link ties to it, so 'phase:a' is enough for a cubic cell. A coordinate
        is not taken along by a modulation whose phase depends on it; the reverse holds.
        What rides is never held, but a free torsion is, until a coordinate of its hydrogens is
        released."""
        names = self.names
        n = len(names)
        free = {k for pattern in self.released for k in self.matching(pattern, "free")}
        free -= {names.index(f"{ph.name}:{k}") for ph in self.phases if not self._shares_cell(ph)
                 for k in CELL}
        ties = np.vstack(self.relations() if rows is None else rows)
        ridden = self.ridden()
        follows = {k for k, name in enumerate(names) if name in ridden}
        turned = set()
        for k in self.turning:
            mine = [r for ph in self.phases if not ph.lebail for r in
                    ({f"{ph.name}:{ph.structure.atoms[i].label}.{ph.structure.atoms[i].names[j]}"
                      for i in g.hydrogens for j in g.own(i)} for g in ph.structure.riders)
                    if names[k] in r][0]
            if not any(names[j] in mine for j in free):
                turned.add(k)
        ties = ties[~(abs(ties[:, sorted(follows)]) > 1e-7).any(axis=1)]
        for ln in self.links:
            r = np.zeros(n)
            r[[self._end(ln.target).column, self._end(ln.source).column]] = 1
            ties = np.vstack([ties, r])
        given = [(self._end(eq.target).column, {self._end(s).column for s in eq.sources})
                 for eq in self.equations]
        place = {k for k, name in enumerate(names) if name.endswith((".x", ".y", ".z"))}
        grown = True
        while grown:
            grown = False
            for target, sources in given:        # it follows them; alone, it frees them
                more = ({target} if sources & free else sources if target in free
                        else set()) - free
                free |= more
                grown |= bool(more)
            for row in ties:
                members = set(np.flatnonzero(abs(row) > 1e-7).tolist())
                if not members & place & free and not members <= place:
                    members -= place
                if len(members) > 1 and members & free and not members <= free:
                    free |= members
                    grown = True
        return [k for k in range(n) if k in turned or k not in free and k not in follows]

    def _start(self):
        """Scale factors and a background where none were given, by linear least squares."""
        for i, pat in enumerate(self.patterns):
            phases = self.phases_in(pat)
            columns, unknown = [], []
            y = pat.y - pat.beside()
            pairs = isinstance(pat, PairPattern)
            if isinstance(pat, CrystalPattern):
                continue
            if pat.auto_background:
                pat.start_background()
            y = y - pat.basis @ pat.background
            for ph in self.placed(pat):
                peaks, own = self.peaks[i, ph.name], pat.phases[ph.name]
                if ph.lebail:
                    if np.isnan(peaks.intensity).any():
                        A = self._phase_pattern(i, ph, False, ())[0]
                        total = max(y.sum(), 1e-3 * pat.y.sum()) / len(phases)
                        peaks.intensity = np.full(len(peaks.H), total / A.sum())
                elif own.scale is None:
                    if pairs:
                        columns.append(self._pairs(i, ph)[0])
                    else:
                        A = self._phase_pattern(i, ph, False, ())[0]
                        columns.append(A @ (peaks.multiplicity
                                            * self._intensity(pat, ph, peaks.H)[0]))
                    unknown.append(own)
            if unknown:
                B = np.stack(columns, axis=1)
                if not (B > 0).any(axis=0).all():
                    raise ValueError("a phase predicts no intensity in this pattern")
                from scipy.optimize import nnls
                size = B.max(0)
                scales = nnls(B / size / pat.sigma[:, None], y / pat.sigma)[0]
                for own, s, b in zip(unknown, scales, size):
                    own.scale = float(max(s, 1e-3 * y.max()) / b)

    # Refinement -----------------------------------------------------------------------
    def _weights(self, yc):
        w, i0 = 1 / self.sigma**2, 0
        for pat in self.patterns:
            if isinstance(pat, CrystalPattern):
                w[i0:i0 + len(pat.x)] = pat.weights(yc[i0:i0 + len(pat.x)])
            i0 += len(pat.x)
        return w

    def statistics(self, yc, n_parameters=0):
        w = self._weights(yc)
        chi2 = float((w * (self.y - yc) ** 2).sum())
        seen, i0 = self.y.copy(), 0
        for pat in self.patterns:                # the background of a difference is no signal
            if getattr(pat, "difference", None) is not None:
                seen[i0:i0 + len(pat.x)] -= pat.background_curve()
            i0 += len(pat.x)
        total = float((w * seen**2).sum())
        dof = max(len(self.y) - n_parameters, 1)
        return {"Rwp": np.sqrt(chi2 / total), "Rexp": np.sqrt(dof / total),
                "Rp": float(abs(self.y - yc).sum() / abs(seen).sum()),
                "goof": np.sqrt(chi2 / dof), "chi2": chi2}

    def _extract(self, cycles):
        """Le Bail's partition: share the net counts among the peaks as the model does. It starts
        the intensities; least squares finishes them."""
        for peaks in self.peaks.values():
            if peaks.intensity is not None:      # a zero could not grow back
                peaks.intensity = np.maximum(peaks.intensity, 1e-3 * peaks.intensity.mean())
        for _ in range(cycles):
            yc = self.calculate()[0]
            i0 = 0
            for i, pat in enumerate(self.patterns):
                b = pat.background_curve()
                model = yc[i0:i0 + len(pat.x)] - b
                i0 += len(pat.x)
                ratio = np.divide(pat.y - b, model, out=np.zeros(len(b)), where=model > 0)
                ratio = np.clip(ratio, 0, 1e3)
                for ph in self.phases_in(pat):
                    if ph.lebail:
                        A, I = self.parts[i, ph.name]
                        norm = np.asarray(A.sum(0)).ravel()
                        peaks = self.peaks[i, ph.name]
                        peaks.intensity = np.where(
                            norm > 0, I * (A.T @ ratio) / np.where(norm > 0, norm, 1), I)
                        peaks.intensity = np.minimum(peaks.intensity, self._ceiling(i, ph))

    def _ceiling(self, i, phase):
        """The most each extracted peak may have. One centred outside the pattern shows a tail at
        best, which would give it any intensity; it gets no more than ten times the strongest
        peak inside. Otherwise a small shift of the lattice brings an enormous peak into view."""
        pat, peaks = self.patterns[i], self.peaks[i, phase.name]
        out = _unmeasured(pat.x, pat.nominal_position(self._length(phase, peaks.H)))
        inside = peaks.intensity[~out]
        return np.where(out & (len(inside) > 0), 10 * inside.max(initial=0), np.inf)

    def refine(self, cycles=50, tolerance=None, damping=1e-3, report=None):
        """Run the stages in turn; the result is that of the last one."""
        for k in range(len(self.stages)):
            self.released = sum(self.stages[:k + 1], [])
            self._generate()
            self._leave_corner()
            result = self._stage(cycles, tolerance, damping)
            if report:
                report(k, self.stages[k], result)
        return result

    def _leave_corner(self):
        """With no Gaussian strain, or no Lorentzian, chi^2 has no slope that tells eta from the
        size of the strain: start beside it."""
        free = {n for n, on in zip(self.names, self.active) if on}
        for i, pat in enumerate(self.patterns):
            for ph in self.phases_in(pat):
                own = pat.phases[ph.name]
                if own.strain is not None and f"{self._prefix(i)}{ph.name}:eta" in free:
                    own.eta = min(max(own.eta, .1), .9)

    def _stage(self, cycles, tolerance, damping):
        if any(ph.lebail for ph in self.phases):
            self._extract(10)
        return self._result(*self._least_squares(cycles, tolerance, damping))

    def trial(self):
        self.hold = True
        try:
            return self.calculate()[0]
        finally:
            self.hold = False

    def extracted(self, D, w, residual):
        if not any(ph.lebail for ph in self.phases):
            return None
        blocks, ceiling, start = [], [], 0
        for i, pat in enumerate(self.patterns):
            for ph in self.phases_in(pat):
                if ph.lebail:
                    A = coo_array(self.parts[i, ph.name][0])
                    blocks.append(coo_array((A.data, (A.row + start, A.col)),
                                            (len(self.y), A.shape[1])))
                    ceiling.append(self._ceiling(i, ph))
            start += len(pat.x)
        A = hstack(blocks, format="csc")
        self.before = {k: p.intensity for k, p in self.peaks.items() if p.intensity is not None}
        self.ceiling = np.concatenate(ceiling)
        I, slope = np.concatenate(list(self.before.values())), A.T @ (w * residual)
        return Extracted(A, D, w, residual,
                         (I <= 0) & (slope <= 0) | (I >= self.ceiling) & (slope >= 0),
                         (-I, self.ceiling - I))

    def shift_extracted(self, shift):
        k = 0
        for key, before in self.before.items():
            after = before
            if shift is not None:
                part = slice(k, k + len(before))
                after = np.clip(before + shift[part], 0.0, self.ceiling[part])
                k += len(before)
            self.peaks[key].intensity = after

    def _result(self, yc, D, C, free, cycle, converged, worst, history):
        w = self._weights(yc)
        N = normal_equations(D, w, self.y - yc)[0]
        extra = self.extracted(D, w, self.y - yc)
        if extra is not None:
            N = extra.eliminate(N, np.zeros(len(free)))[0]
        s = self.statistics(yc, len(free))
        scale = self._scale(s["chi2"], len(free), self.restraints())
        cov, bad = self._covariance(self._restrained(N, C, scale))
        full = C @ cov @ C.T * scale
        self.covariance, self.yc = full, yc
        names = self.names
        singular = [[free[k] for k in np.argsort(-abs(v))[:6] if abs(v[k]) > 0.1] for v in bad]
        return PowderResult(
            s["Rwp"], s["Rp"], s["Rexp"], s["goof"], len(self.y), len(free), cycle,
            converged and not singular, worst, dict(zip(names, self.get().tolist())),
            dict(zip(names, np.sqrt(np.maximum(np.diag(full), 0)).tolist())), singular,
            self.pattern_statistics(yc), history,
            [(f"{name}: {what}", *rest) for name, r in self.restrain.items()
             for what, *rest in r.report()] + self._lowest(), self.count_restraints(), self.held_at_bounds(),
            dict(self.by_square))

    # What to report ---------------------------------------------------------------------
    def _lowest(self):
        """The lowest density of planes of each texture that is held above zero."""
        return [(f"{front}{mark}*: lowest density", 0.0,
                 float(min(0, 1 + (functions @ texture.values).min())), texture.positive)
                for (front, mark), (texture, functions) in self.above.items()]

    def texture_index(self, phase):
        """The texture index of a phase and its esd, after a refinement."""
        names = self.names
        at = [names.index(f"{phase.name}:{n}") for n in phase.texture.names]
        return phase.texture.index(self.covariance[np.ix_(at, at)])

    def pattern_statistics(self, yc):
        """Rwp, Rp, background-corrected Rwp and the Durbin-Watson d of each pattern, and for
        each phase R_Bragg and the weight fraction."""
        out, i0 = {}, 0
        for i, pat in enumerate(self.patterns):
            c = yc[i0:i0 + len(pat.x)]
            i0 += len(pat.x)
            if isinstance(pat, CrystalPattern):
                out[pat.name or "pattern"] = pat.statistics(c)
                continue
            b, w = pat.background_curve(), 1 / pat.sigma**2
            res = np.sqrt(w) * (pat.y - c)
            phases = {}
            if isinstance(pat, PairPattern):
                phases = self._shares(i)
            mass = {}
            for ph in () if phases else self.placed(pat):
                table = self.reflection_table(i, ph, c, esd=False)
                total = table["Io"].sum()
                phases[ph.name] = {"R_Bragg": float(abs(table["Io"] - table["Ic"]).sum() / total)
                                   if total > 0 else float("nan"), "reflections": len(table["Io"])}
                if ph.stacked:           # these are the highest points of its rods
                    H = self.peaks[i, ph.name].H
                    phases[ph.name] = {"rods": len(np.unique(H[:, :2], axis=0)),
                                       "points": len(H)}
                spread = self._spread(pat, ph, table["H"])[0]
                if spread is not None:       # FWHM of delta d / d in per cent
                    strain = spread * table["d"] ** 2 / 2
                    phases[ph.name]["strain"] = [(float(strain[k]), table["H"][k].tolist())
                                                 for k in (strain.argmin(), strain.argmax())]
                if not ph.lebail and getattr(pat, "difference", None) is None:
                    mass[ph.name] = pat.phases[ph.name].scale * ph.mass() \
                        * ph.structure.cell.volume
            if mass and len(mass) == len(phases):
                for name, value in mass.items():
                    phases[name]["weight_fraction"] = value / sum(mass.values())
            taken = getattr(pat, "difference", None)
            seen = pat.y - b if taken is not None else pat.y
            out[pat.name or "pattern"] = {
                "Rwp": float(np.sqrt((res**2).sum() / (w * seen**2).sum())),
                "Rp": float(abs(pat.y - c).sum() / abs(seen).sum()),
                "cRwp": float(np.sqrt((res**2).sum() / (w * (pat.y - b) ** 2).sum())),
                "durbin_watson": float((np.diff(res) ** 2).sum() / (res**2).sum()),
                "phases": phases}
            if taken is not None:
                out[pat.name or "pattern"]["difference"] = {
                    **vars(taken), "rms_misfit": float(np.sqrt(np.mean(res**2))),
                    "rms_without_moments": float(np.sqrt(np.mean(w * seen**2)))}
        return out

    def _shares(self, i):
        """What a pair distribution function says of each phase: its share of the mass. The scale
        is the share of the scattering power, (sum of b)^2 / N for each cell."""
        pat, mass = self.patterns[i], {}
        phases = self.phases_in(pat)
        if len(phases) == 1:
            return {phases[0].name: {}}
        for ph in self.placed(pat):
            N, B, *_ = self.neighbours[i, ph.name].amounts()
            mass[ph.name] = pat.phases[ph.name].scale * N / B**2 * ph.mass()
        return {name: {"weight_fraction": v / sum(mass.values())} for name, v in mass.items()}

    def reflection_table(self, i, phase, yc=None, esd=True):
        """H, multiplicity, d, position (2theta or time of flight), |F|^2 calculated and
        partitioned, and the uncertainty of the latter (see `_uncertainty`), unless `esd` is
        false. Of a phase of stacked layers come the maxima along its rods."""
        pat, peaks = self.patterns[i], self.peaks[i, phase.name]
        if isinstance(pat, (PairPattern, CrystalPattern)):
            return {"H": peaks.H, **{k: np.zeros(0) for k in ("m", "d", "position", "Io", "Ic",
                                                              *(["sigma"] if esd else []))}}
        if yc is None:
            i0 = sum(len(p.x) for p in self.patterns[:i])
            yc = self.calculate()[0][i0:i0 + len(pat.x)]
        A, I = self.parts[i, phase.name]
        b = pat.background_curve()
        norm = np.asarray(A.sum(0)).ravel()
        with self.at(pat, phase):
            length = self._length(phase, peaks.H)
        position = pat.nominal_position(length)
        ratio = np.divide(pat.y - b, yc - b, out=np.zeros(len(b)), where=yc - b > 1e-12)
        inside = (position >= pat.x[0]) & (position <= pat.x[-1]) & (norm > 0)
        back = A.back(ratio) if isinstance(A, Through) else A.T @ ratio
        Io = I * back / np.where(norm > 0, norm, 1)
        scale = 1.0 if phase.lebail else pat.phases[phase.name].scale
        if phase.stacked:
            inside &= crests(peaks.H, I * norm, 1.6 / phase.structure.thickness)
        if getattr(pat, "difference", None) is not None:    # only where magnetism scatters
            inside &= I > 1e-6 * max(I.max(initial=0), 1e-300)
        k = np.flatnonzero(inside)
        m = peaks.multiplicity[k]
        out = {"H": peaks.H[k], "m": m, "d": 1 / length[k], "position": position[k],
               "Io": Io[k] / m / scale, "Ic": I[k] / m / scale}
        if esd:
            misfit = max(1.0, np.sqrt(np.mean(((pat.y - yc) / pat.sigma) ** 2)))
            sigma = _uncertainty(A, I, pat.sigma * misfit, position)
            out["sigma"] = sigma[k] / m / scale
        return out


def crests(H, I, reach, least=5e-3):
    """Which points of the rods (h, k) are the highest within `reach` along l, so that the fringes
    beside a peak do not count, and higher than `least` of the highest of all."""
    from scipy.ndimage import maximum_filter1d
    out = np.zeros(len(H), bool)
    ends = np.flatnonzero((H[1:, :2] != H[:-1, :2]).any(axis=1)) + 1
    for rod in np.split(np.arange(len(H)), ends):
        if len(rod) > 2:
            far = 2 * int(np.ceil(reach / (H[rod[1], 2] - H[rod[0], 2]))) + 1
            out[rod] = I[rod] == maximum_filter1d(I[rod], far, mode="constant", cval=np.inf)
    return out & (I > least * I.max(initial=0))


def _uncertainty(A, I, sigma, position, size=600, margin=150):
    """Of the intensities I of peaks with the profiles A, as if they were fitted to the pattern
    all at once, knowing beforehand no more than their size: this is what the counts allow for a
    peak that stands alone, and nearly I for one that lies under another. In overlapping windows of
    neighbouring peaks."""
    order = np.argsort(position, kind="stable")
    W = A.tocsr().multiply((1 / sigma)[:, None]).tocsc()
    # in units of the intensities, the weakest of which are then known as 0 +- a little
    unit = np.maximum(I, 1e-6 * I.max()) if len(I) else I
    out = np.empty(len(I))
    for start in range(0, len(order), size):
        first = max(0, start - margin)
        k = order[first:start + size + margin]
        B = W[:, k]
        M = (B.T @ B).toarray() * np.outer(unit[k], unit[k])
        variance = np.diag(np.linalg.inv(M + np.eye(len(k))))
        out[order[start:start + size]] = (unit[k] * np.sqrt(variance))[start - first:][:size]
    return out


def _unmeasured(x, position):
    """Which peaks are centred beyond the pattern or in a gap of it."""
    if len(x) < 4:
        return np.zeros(len(position), bool)
    gap = np.diff(x)
    padded = np.concatenate([gap[1:2], gap, gap[-2:-1]])
    wide = gap > 3 * np.minimum(padded[:-2], padded[2:])
    k = np.clip(np.searchsorted(x, position) - 1, 0, len(gap) - 1)
    return ~((position >= x[0]) & (position <= x[-1])) | wide[k]


def _apart(factor):
    """Not quite zero, because it is divided by. Harmonics may well be negative."""
    return np.where(abs(factor) < 1e-6, 1e-6, factor)


def _indices(powers):
    """Index rows enough to tell the terms of a quartic form apart."""
    return np.random.default_rng(1).integers(-4, 5, (4 * len(powers), powers.shape[1]))


def strain_symmetry(group):
    """Names and exponents of the strain tensor, and the projector on what the group allows."""
    n = 4 if group.modulated and not group.commensurate else 3
    names, powers = quartic(n)
    H = _indices(powers)
    turned = np.mean([monomials(H @ R[:n, :n], powers) for R in group.laue_rotations()], axis=0)
    P = np.linalg.lstsq(monomials(H, powers), turned, rcond=None)[0]
    return names, powers, np.round(P, 10)


class Through:
    """The profile matrix of very many peaks, which are interpolated between the profiles at a few
    angles: a sum of products P W, of the (points, nodes) matrix P and the (nodes, peaks) matrix
    W. It is never multiplied out."""

    def __init__(self, parts):
        self.parts = parts
        self.shape = parts[0][0].shape[0], parts[0][1].shape[1]

    def __matmul__(self, v):
        return sum(times(P, W @ v) for P, W in self.parts)

    def __add__(self, other):
        return self if np.isscalar(other) and other == 0 else Through(self.parts + other.parts)

    __radd__ = __add__

    def placed(self, columns, values, n):
        """Like _scatter()."""
        from scipy.sparse import csr_matrix
        return Through([(P, W @ csr_matrix((values, (np.arange(len(values)), columns)),
                                           shape=(len(values), n))) for P, W in self.parts])

    def sum(self, axis):
        return sum(W.T @ np.asarray(P.sum(0)).ravel() for P, W in self.parts)

    def back(self, v):
        """The transposed matrix times v."""
        return sum(W.T @ (P.T @ v) for P, W in self.parts)


def nodes_between(theta, width):
    """Bragg angles between which those of the peaks are, a twentieth of the smallest FWHM apart
    (that of 2theta, in degrees)."""
    if not len(theta):
        return np.array([0.1, 0.2, 0.3, 0.4])
    step = width.min() / 20 / DEG / 2
    count = int((theta.max() - theta.min()) / step) + 1
    return theta.min() + step * np.arange(-1.0, count + 3)


def interpolation(nodes, theta):
    """The (nodes, peaks) matrix of cubic interpolation between equidistant nodes."""
    from scipy.sparse import csr_matrix
    u = (theta - nodes[0]) / (nodes[1] - nodes[0])
    k = np.clip(np.floor(u).astype(int), 1, len(nodes) - 3)
    t = u - k
    weights = (-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2,
               -(t + 1) * t * (t - 2) / 2, (t + 1) * t * (t - 1) / 6)
    rows = np.concatenate([k - 1, k, k + 1, k + 2])
    return csr_matrix((np.concatenate(weights), (rows, np.tile(np.arange(len(theta)), 4))),
                      shape=(len(nodes), len(theta)))


def _scatter(P, columns, values, n):
    """P times the sparse (peaks, n) matrix that puts peak j, times its value, into reflection
    columns[j], which rise."""
    from scipy.sparse import csc_matrix
    size = np.zeros(n + 1, P.indptr.dtype)
    size[np.asarray(columns) + 1] = np.diff(P.indptr)
    out = csc_matrix((P.data * np.repeat(values, np.diff(P.indptr)), P.indices,
                      np.cumsum(size, dtype=P.indptr.dtype)),
                     shape=(P.shape[0], n))
    out.has_sorted_indices = out.has_canonical_format = True
    return out
