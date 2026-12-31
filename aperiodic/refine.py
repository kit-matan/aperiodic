"""Full-matrix least squares on intensities.

Symmetry constraints, fixed parameters and user links are all linear relations among the
parameters. They are stacked into one matrix whose null space gives the shifts that keep
every relation, with ordinary named parameters as its coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from difflib import get_close_matches
from fnmatch import fnmatchcase
import logging
import re

import numpy as np
import scipy.linalg
from scipy.sparse import csc_array, csr_array, diags_array

from . import kernels
from .cell import CELL
from .composite import kinds
from .data import Reflections, full_law, on_lattice
from .equations import NAME, Equation, written
from .friedel import independent
from .restraints import Restraints
from .structure import Structure

log = logging.getLogger(__name__)


@dataclass
class Link:
    """target = factor * source + offset"""
    target: str
    source: str
    factor: float = 1.0
    offset: float = 0.0


@dataclass
class Twin:
    """Domain fractions; `laws` are (3+d)x(3+d) (or 3x3) matrices acting on index rows, H -> H T. Without
    laws the data must say what each spot is made of.

    The first domain is the untransformed one and takes what the others leave. Spots of two
    domains count as one when their indices agree within 0.02, or, if `overlap` is given, when
    they lie closer than that many 1/A.
    """
    laws: list | None = None
    fractions: list = ()
    overlap: float | None = None

    def __post_init__(self):
        self.fractions = [float(v) for v in self.fractions]
        if self.laws is not None and len(self.laws) != len(self.fractions):
            raise ValueError("one fraction per twin law")

    def spots(self, H, law, structure):
        """The rows of H that are spots of the domain, and their indices on its own lattice."""
        group, cell = structure.group, structure.cell
        whole, away = group.nearest(H @ full_law(law, group))
        near = on_lattice(away) if self.overlap is None else 2 * cell.stol(away) < self.overlap
        rows = np.flatnonzero(near)
        return rows, whole[rows]


def null_space(relations, n, tol=1e-6, dependent=()):
    """Columns spanning {d : relations d = 0}, and which parameters are its coordinates.

    Later parameters are eliminated first, so the earlier of two linked ones stays free; those
    in `dependent` before all others.
    """
    if len(dependent):
        last = set(dependent)
        order = [k for k in range(n) if k not in last] + sorted(last)
        C, free = null_space(np.reshape(relations, (-1, n))[:, order], n, tol)
        out = np.empty_like(C)
        out[order] = C
        return out, [order[k] for k in free]
    A = np.array(relations, float).reshape(-1, n)[:, ::-1]
    pivots, row = [], 0
    for col in range(n):
        if row == len(A):
            break
        k = row + int(np.argmax(abs(A[row:, col])))
        if abs(A[k, col]) < tol:
            A[row:, col] = 0
            continue
        A[[row, k]] = A[[k, row]]
        A[row] /= A[row, col]
        others = np.flatnonzero(A[:, col])
        others = others[others != row]
        A[others] -= np.outer(A[others, col], A[row])
        pivots.append(col)
        row += 1
    free = [c for c in range(n) if c not in set(pivots)]
    C = np.zeros((n, len(free)))
    for j, c in enumerate(free):
        C[c, j] = 1
        for r, p in enumerate(pivots):
            C[p, j] = -A[r, c]
    C[abs(C) < 1e-9] = 0
    order = np.argsort([n - 1 - c for c in free])
    return C[::-1][:, order], [n - 1 - free[k] for k in order]


WAVES = (2, "half_wave"), (3, "third_wave")      # parts of the beam with a fraction of the wavelength


@dataclass
class Result:
    R1: float
    wR2: float
    goof: float
    n_data: int
    n_observed: int
    n_parameters: int
    cycles: int
    converged: bool
    max_shift: float
    values: dict
    esds: dict
    Ic: np.ndarray
    singular: list
    by_order: dict
    history: list = field(default_factory=list)
    restraints: list = field(default_factory=list)    # (what, target, value, esd) of each
    n_restraints: int = 0
    sets: dict = field(default_factory=dict)          # the figures of each of several data sets
    at_bounds: dict = field(default_factory=dict)     # {name: value} of what ended at a bound
    by_square: dict = field(default_factory=dict)     # {name: esd} of those at zero, see _squares
    flack: object = None                              # friedel.Quotients
    suggested_weights: tuple | None = None


def _shelx(x, cosine):
    """SHELXL: y = (1 + x)^(-1/2), and dy/dx."""
    if (x <= -1).any():
        raise ValueError("the extinction parameter became unphysical (negative)")
    y = 1 / np.sqrt(1 + x)
    return y, -y**3 / 2


def _becker_coppens(kind):
    """y(x) and dy/dx of Becker & Coppens, Acta Cryst. A30, 129 (1974), for a sphere, averaged over
    the two polarisations of X-rays (as Jana does for neutrons too):
    y = (1 + k x + A x^2 / (1 + B x))^(-1/2). `kind` is 'gaussian' or 'lorentzian', the spread of
    the blocks in secondary extinction, or 'primary'."""
    linear = 2.12 if kind == "gaussian" else 2.0

    def shape(c):
        if kind == "gaussian":
            return .58 + .48 * c + .24 * c**2, .02 - .025 * c
        if kind == "lorentzian":
            return .025 + .285 * c, np.where(c > 0, .15 - .2 * (.75 - c) ** 2, -.45 * c)
        return .20 + .45 * c, .22 - .12 * (.5 - c) ** 2

    def weaken(x, cosine):
        if (x < 0).any():
            raise ValueError("the extinction parameter became negative")
        A, B = shape(cosine)

        def one(x):
            t = 1 + B * x
            whole = 1 + linear * x + A * x * x / t
            if (t <= 0).any() or (whole <= 0).any():
                raise ValueError("the extinction is too strong for the Becker-Coppens "
                                 "correction: start from a smaller one")
            y = 1 / np.sqrt(whole)
            return y, -y**3 / 2 * (linear + A * x * (1 + t) / t**2)
        k = cosine**2
        (y, slope), (y2, slope2) = one(x), one(k * x)
        return (y + k * y2) / (1 + k), (slope + k * k * slope2) / (1 + k)
    return weaken


PATH = 0.015                                  # cm through the crystal, if the data have none


def _by_turn(structure, s, wavelength, path=PATH):
    """x / (g I) of blocks that are turned against each other (type I), with Jana's g."""
    return _by_size(structure, s, wavelength, path) * wavelength / (2 * s * np.sqrt(1 - s * s))


def _by_size(structure, s, wavelength, path=PATH):
    """The same if the small size of the blocks spreads their reflections (type II)."""
    length = 1 if structure.radiation == "neutron" else 0.2817940326
    return 1e4 * path * (length * wavelength / structure.cell.volume) ** 2


def _in_a_block(structure, s, wavelength, path=PATH):
    """Primary extinction, within a block: g is 1.5e-6 times the square of its radius in A over
    the square of 1e4 A, whatever the way through the crystal."""
    return _by_size(structure, s, wavelength, 1.0)


def _shelx_front(structure, s, wavelength, path=PATH):
    if path is not PATH:
        raise ValueError("SHELXL's extinction does not use the paths of the data; set an "
                         "extinction_model of Becker and Coppens")
    return 0.001 * wavelength**3 / (2 * s * np.sqrt(1 - s * s))


# for each model: x / (parameter times I) at s = sin(theta), and y(x)
EXTINCTION = {
    "shelx": (_shelx_front, _shelx),
    "becker-coppens": (_by_turn, _becker_coppens("gaussian")),
    "becker-coppens-lorentzian": (_by_turn, _becker_coppens("lorentzian")),
    "becker-coppens-2": (_by_size, _becker_coppens("gaussian")),
    "becker-coppens-2-lorentzian": (_by_size, _becker_coppens("lorentzian")),
    "becker-coppens-primary": (_in_a_block, _becker_coppens("primary"))}


@dataclass
class End:
    """One end of a link: the parameter in `column`, or t40 = x40 - n.(q.x), which says where in t
    the strip n of a crenel is: it lies in `column` but for q.x at the atom."""
    column: int
    structure: object = None
    atom: object = None
    strip: np.ndarray = None
    place: list = ()
    lead: list = ()                  # the cell and q, -1 for those that are no parameters

    def slide(self, p):
        """n.(q.x)"""
        if self.strip is None:
            return 0.0
        return float(self.strip @ np.atleast_2d(self.structure.basis(self.atom)[1]) @ p[self.place])

    def row(self, n):
        """The slopes by all n parameters."""
        r = np.zeros(n)
        r[self.column] = 1
        if self.strip is not None:
            st, a = self.structure, self.atom
            r[self.place] = -self.strip @ np.atleast_2d(st.basis(a)[1])
            slopes = st.basis_slopes(a, lambda cell, q: self.strip @ np.atleast_2d(q) @ a.x)
            for k, slope in zip(self.lead, slopes):
                if k >= 0:                       # a single crystal has them fixed
                    r[k] = -slope
        return r


def alike(text, names):
    """A hint at the parameters that were probably meant: ` (did you mean ..?)`, or nothing."""
    short = {}
    for n in names:                      # what is after the phase is often given alone
        short.setdefault(re.split("[:/]", n)[-1].lower(), n)
    whole = {n.lower(): n for n in names}
    found = [whole[k] for k in get_close_matches(text.lower(), whole, 3, 0.75)] or [
        short[k] for k in get_close_matches(text.lower(), short, 3, 0.75)]
    return f" (did you mean {' or '.join(found)}?)" if found else ""


def end(name, names, structure_of):
    """The `End` called `name`; `names` are those of the parameters, and `structure_of` gives the
    structure for a prefix."""
    index = {n: k for k, n in enumerate(names)}
    if name in index:
        return End(index[name])
    edge = re.fullmatch(r"(?:(.*):)?(.+)\.t40(?:_(\d+))?", name)
    column = index.get(name.replace(".t40", ".x40"))
    if not edge or column is None:
        raise ValueError(f"a link names an unknown parameter '{name}'{alike(name, names)}")
    phase, label, strip = edge.groups()
    st, phase = structure_of(phase), f"{phase}:" if phase else ""
    if st.group.commensurate:
        raise ValueError(f"a link names {name}, but the edges of the crenels are held in a "
                         "commensurate structure")
    atom = next(a for a in st.atoms if a.label == label)
    return End(column, st, atom, atom.strips[int(strip or 1) - 1],
               [index[f"{phase}{label}.{c}"] for c in "xyz"],
               [index.get(f"{phase}{n}", -1) for n in (*CELL, *st.group.q_names)])


class LeastSquares:
    """Constrained least squares on self.y, shared by single-crystal and powder refinement.

    A subclass provides names, get(), _assign(p), relations() (rows r with r.shift = 0),
    calculate(derivatives), _weights(yc) and statistics(yc, n).
    """

    links = ()
    equations = ()                   # `Equation`s, which may use the parameters named in `local`
    local = ()
    fix = ()
    active = slice(None)             # the parameters whose derivatives are needed
    bounds = ()                      # (index of a parameter, lowest, highest)
    at_bound = ()                    # the indices of those that a refinement holds at a bound
    quiet = False                    # a trial, whose failure to converge is nobody's concern

    def set(self, p):
        self._assign(np.asarray(p, float))
        self._apply_links()

    def relate(self, equations, parameters=()):
        """Add equations between the parameters. `parameters` maps the names of further ones, which
        only the equations know, to the values they start from."""
        self.equations = [Equation(e) for e in equations or ()]
        parameters = {str(k): float(v) for k, v in dict(parameters or {}).items()}
        used = {name for eq in self.equations for name in (eq.target, *eq.sources)}
        for name in parameters:
            if name in self.names or not NAME.fullmatch(written(name)):
                raise ValueError(f"parameters: '{name}' cannot be the name of a new one")
            if name not in used:
                raise ValueError(f"parameters: '{name}' is in no equation")
        given = [eq.target for eq in self.equations] + [ln.target for ln in self.links]
        twice = sorted({t for t in given if given.count(t) > 1})
        if twice:
            raise ValueError(f"two equations or links give {twice[0]}")
        self.local = tuple(parameters)
        self._start_local(parameters)
        self._apply_links()
        self.constraints()

    def natural_bounds(self):
        """{index: (lowest, highest)} of what cannot be otherwise, whatever the settings say: the
        opening that makes peaks asymmetric, the widths of peaks of the background, and the
        probability of a step between stacked layers."""
        out = {k: (0.0, np.inf) for k, name in enumerate(self.names)
               if re.fullmatch(r"(.*/)?(SHL|peak\d+_[GL])", name)}
        return out | {k: (0.0, 1.0) for k, name in enumerate(self.names)
                      if re.fullmatch(r".*:\w+>\w+\.p", name)}

    def bound(self, bounds):
        """Keep parameters within {name or pattern: [lowest, highest]}; None is no bound. One that
        comes to a bound is held there, unless the data pull it back in the end."""
        out = self.natural_bounds()
        values = self.get()
        for pattern, ends in dict(bounds or {}).items():
            if not isinstance(ends, (list, tuple)) or len(ends) != 2:
                raise ValueError(f"bounds: '{pattern}' needs [lowest, highest]")
            low, high = (np.inf * (2 * k - 1) if v is None else float(v)
                         for k, v in enumerate(ends))
            if low >= high:
                raise ValueError(f"bounds: '{pattern}' has the lowest value first")
            for k in self.matching(str(pattern), "bounds"):
                if values[k] is not None and not low - 1e-9 <= values[k] <= high + 1e-9:
                    raise ValueError(f"bounds: {self.names[k]} is {values[k]:.6g}, not within "
                                     f"{low:g} and {high:g}")
                out[k] = low, high
        self.bounds = [(k, *ends) for k, ends in sorted(out.items())]

    def _room(self, start, shift):
        """The part of the shift, up to 1, that no bound forbids, and which parameters it brings
        to theirs."""
        part, there = 1.0, []
        for k, *ends in self.bounds:
            if k in self.at_bound or not shift[k]:
                continue
            left = (ends[int(shift[k] > 0)] - start[k]) / shift[k]
            if left < part * (1 - 1e-9):
                part, there = max(left, 0.0), []
            if left <= part * (1 + 1e-9) and left <= 1:
                there.append(k)
        return part, there

    def _pulled(self):
        """Those at a bound that would go back inside if they were free."""
        held, self.at_bound = self.at_bound, ()
        C = self.constraints()[0]
        Ic, D = self.slopes(C)
        w = self._weights(Ic)
        N, g = kernels.normal_equations(D, w, self.y - Ic)
        extra = self.extracted(D, w, self.y - Ic)
        if extra is not None:
            N, g = extra.eliminate(N, g)
        norm = np.sqrt(np.where(np.diag(N) > 0, np.diag(N), 1.0))
        shift = C @ (np.linalg.lstsq(N / np.outer(norm, norm), g / norm, rcond=1e-10)[0] / norm)
        self.at_bound = held
        now, ends = self.get(), {k: v for k, *v in self.bounds}
        # the way back is up from the lower bound and down from the upper one
        return [k for k in held
                if (shift[k] > 0) == (abs(now[k] - ends[k][0]) < abs(now[k] - ends[k][1]))]

    def held_at_bounds(self):
        """{name: value} of the parameters that ended at a bound."""
        values = self.get()
        return {self.names[k]: float(values[k]) for k in self.at_bound}

    def _apply_links(self, spread=None):
        if not self.links and not self.equations:
            return
        ends = [(ln, self._end(ln.target), self._end(ln.source)) for ln in self.links]
        given = [(eq, self._end(eq.target), [self._end(s) for s in eq.sources])
                 for eq in self.equations]
        ridden = self.ridden()
        for one, target, _ in ends + given:
            if self.names[target.column] in ridden:
                raise ValueError(f"{one.target} rides, so it cannot be linked as well")
        p = np.array([np.nan if v is None else v for v in self.get()], float)
        ends.sort(key=lambda e: e[1].strip is not None)
        for _ in range(len(given) + 1):              # one may need what another gives
            before = p.copy()
            for ln, target, source in ends:
                p[target.column] = ln.factor * (p[source.column] - source.slide(p)) + ln.offset \
                    + target.slide(p)
            for eq, target, sources in given:
                p[target.column] = eq.evaluate([p[s.column] - s.slide(p) for s in sources])[0] \
                    + target.slide(p)
            if not given or np.allclose(p, before, atol=1e-12, equal_nan=True):
                break
        else:
            raise ValueError("the equations go round in a circle")
        targets = [target.column for _, target, _ in ends + given]
        if spread is not None:                       # what symmetry ties to a target follows it
            wanted = p[targets]
            free = null_space(np.vstack(self.relations()), len(p))[0]
            p = spread + free @ np.linalg.lstsq(
                free[targets], wanted - spread[targets], rcond=1e-9)[0]
        old = np.array([np.nan if v is None else v for v in self.get()], float)
        self._assign(p)
        moved = np.array([np.nan if v is None else v for v in self.get()], float) - p
        used = np.isin(np.arange(len(p)), [e.column for _, *both in ends for e in both]
                       + [e.column for _, target, sources in given for e in (target, *sources)])
        moved = abs(np.nan_to_num(moved)) * used    # riding atoms and copies may well move
        if spread is not None:
            moved[targets] = np.maximum(moved[targets], abs(p[targets] - wanted))
        if moved.max() > 1e-6 and spread is None:
            self._assign(old)
            return self._apply_links(old)
        if moved.max() > 1e-6:
            raise ValueError("the links contradict the site symmetry or the lattice at "
                             f"{self.names[moved.argmax()]}")

    def _start_local(self, values):
        """Make room for parameters that only the equations know."""
        self.extra.update(values)

    def structure_of(self, prefix):
        """The structure whose parameters have this prefix."""
        return self.structure

    def _end(self, name):
        return end(name, self.names, self.structure_of)

    def matching(self, pattern, what="fix"):
        hits = [k for k, name in enumerate(self.names) if fnmatchcase(name, pattern)]
        if not hits:
            raise ValueError(f"'{what}: {pattern}' matches no parameter"
                             + alike(pattern, self.names))
        return hits

    def ridden(self):
        """Names of the parameters that riding computes; they cannot be held or linked."""
        return set()

    def dependent(self):
        """Indices of the parameters that follow from others by riding; after relations()."""
        return ()

    def fixed(self, rows=None):
        """Indices of the parameters that are held; `rows` are the relations, if at hand."""
        names, ridden = self.names, self.ridden()
        return sorted({k for pattern in self.fix for k in self.matching(pattern)
                       if names[k] not in ridden})

    def restraints(self):
        """Residuals (target - value), their esds, derivatives, and how many each counts for."""

    def constraints(self):
        names = self.names
        n = len(names)
        rows = self.relations()
        fixed = sorted({*self.fixed(rows), *self.at_bound})
        ends = [(ln, self._end(ln.target), self._end(ln.source)) for ln in self.links]
        for ln, target, source in ends:
            rows.append(target.row(n)[None] - ln.factor * source.row(n))
        chosen = [*fixed, *(e.column for _, *both in ends for e in both)]
        given = []
        if self.equations:
            p = np.array([np.nan if v is None else v for v in self.get()], float)
        for eq in self.equations:
            target, sources = self._end(eq.target), [self._end(s) for s in eq.sources]
            _, slopes = eq.evaluate([p[s.column] - s.slide(p) for s in sources])
            row = target.row(n)
            for s, slope in zip(sources, slopes):
                row = row - slope * s.row(n)
            rows.append(row[None])
            given.append(target.column)
            chosen += [target.column, *(s.column for s in sources)]
        rows.append(np.eye(n)[fixed])
        self.held_origins = 0
        for moves, weights, turned in self.floating():
            left = ~turned[:, chosen].any(axis=1)       # the user holds the phase by a wave
            moves, weights = moves[left], weights[left]
            # the moves of a free origin that nothing above forbids: hold the centre of mass
            _, s, V = np.linalg.svd(np.vstack(rows) @ moves.T)
            free = V[np.concatenate([s, np.zeros(len(V) - len(s))]) < 1e-5]
            rows.append(free @ weights)
            self.held_origins += len(free)
        C, free = null_space(np.vstack(rows), n,
                             dependent=[*self.dependent(), *given])
        self.active = np.any(C != 0, axis=1)
        return C, [names[k] for k in free]

    def floating(self):
        """(moves, weights, turned) of the origin of each structure."""
        return []

    # Least squares --------------------------------------------------------------------
    # Linear unknowns that are not parameters: the intensities extracted from a powder pattern.
    def extracted(self, D, w, residual):
        """An Extracted, or None."""

    def shift_extracted(self, shift):
        """Apply a shift; None goes back to the values before the last one."""

    def trial(self):
        """What calculate() gives, inside a step."""
        return self.calculate()[0]

    ahead = False                    # whether trial() gives what slopes() does, in twice its time

    by_square = {}                   # what _squares found in the last refinement

    tolerance = 0.01                 # esds; a refinement goes on until no shift is above it
    settled = 0.1                    # esds; what is left at the end may be so much

    on_cycle = None                  # called with the figures of every cycle as it ends

    def _least_squares(self, cycles=50, tolerance=None, damping=1e-3):
        """Levenberg-Marquardt. It stops when every shift is below `tolerance` esd, and has
        converged too if they are below `settled` when no cycle is left or no step helps."""
        tolerance = self.tolerance if tolerance is None else tolerance
        self.at_bound, released = (), set()
        C, free = self.constraints()
        if not free:
            raise ValueError("every parameter is fixed")
        held = self.restraints()
        if len(self.y) + (held[3].sum() if held else 0) < len(free):
            raise ValueError(f"{len(free)} parameters but only {len(self.y)} observations")
        lam, history, converged, worst, cycle, flat = damping, [], False, np.inf, 0, 0
        self.by_square, left, reached, stuck = {}, set(), [], False
        Ic, D = self.slopes(C)
        for cycle in range(1, cycles + 1):
            w = self._weights(Ic)
            chi2 = float((w * (self.y - Ic) ** 2).sum())
            if not np.isfinite(chi2):
                raise ValueError("the calculated values are not finite numbers: look at the starting "
                                 "values, and leave out the ends of the pattern (limits)")
            N, g = kernels.normal_equations(D, w, self.y - Ic)
            held, tight = self.restraints(), 0.0
            if held:         # an esd is absolute, so it must not shrink with the misfit's scale
                share = held[3] / held[1] ** 2 * self._scale(chi2, len(free), held)
                tight = float((share * held[0] ** 2).sum())
                D2 = held[2] @ C
                N += (D2 * share[:, None]).T @ D2
                g += D2.T @ (share * held[0])
            extra = self.extracted(D, w, self.y - Ic)

            def scaled(ridge):               # normal equations with the extracted intensities
                N1, g1 = (N, g) if extra is None else extra.eliminate(N, g, ridge)
                norm = np.sqrt(np.where(np.diag(N1) > 0, np.diag(N1), 1.0))
                return N1 / np.outer(norm, norm), g1 / norm, norm
            Ns, gs, norm = scaled(1e-6)
            start, stuck, known, reached, why = self.get(), False, None, [], ""

            def moved(step, inner=None):     # chi2 there; the weights stay those of this cycle
                nonlocal known, why
                try:
                    self.set(start + C @ step)
                    if inner is not None:
                        self.shift_extracted(inner)
                    if self.ahead and known is None and not reached:
                        # nearly always the first step is taken, and then this is the next start
                        there = self.constraints()
                        known = self.get(), there, self.slopes(there[0])
                        value = known[2][0]
                    else:
                        value = self.trial()
                    value = float((w * (self.y - value) ** 2).sum())
                    if held:
                        value += float((share * self.restraints()[0] ** 2).sum())
                    return value if np.isfinite(value) else np.inf
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
                    log.debug("step refused: %s", e)
                    why = why or f": {e}"
                    return np.inf
            while True:
                new = np.inf
                try:
                    if extra is not None:
                        extra.restart()
                    for _ in range(30):
                        if extra is not None:
                            Ns, gs, norm = scaled(max(lam, 1e-6))
                        shift = scipy.linalg.solve(Ns + lam * np.eye(len(free)), gs,
                                                   assume_a="pos") / norm
                        if self.bounds:
                            part, reached = self._room(start, C @ shift)
                            shift = shift * part
                        if extra is None or not extra.beyond(shift):
                            break
                    new = moved(shift, None if extra is None else extra.shift(shift))
                except (ValueError, np.linalg.LinAlgError) as e:
                    log.debug("step refused: %s", e)
                if extra is None and np.isfinite(new):
                    # Weak reflections measured below zero make chi2 steeper than J^T w J says, and
                    # full steps then swing to and fro. Go to the minimum of the parabola through
                    # the slope at the start and chi2 at both ends, if that is well short.
                    slope = float(shift * norm @ gs)
                    curve = 2 * slope - (chi2 + tight - new)
                    if 0.05 * curve < slope < 0.8 * curve and slope > 1e-9 * chi2:
                        part = moved(shift * slope / curve)
                        if part > new:
                            moved(shift)
                        else:
                            reached = []
                        new = min(new, part)
                if new <= (chi2 + tight) * (1 + 1e-9):
                    flat = flat + 1 if new > (chi2 + tight) * (1 - 1e-8) else 0
                    if flat > 2 and lam > 1e-2:      # only steps that are damped away: no use
                        stuck = True
                        shift = np.linalg.lstsq(Ns, gs, rcond=1e-10)[0] / norm
                        break
                    lam = max(lam / 10, 1e-12)
                    break
                self.set(start)
                reached = []
                if extra is not None:
                    self.shift_extracted(None)
                lam = max(lam * 10, 1e-6)
                if lam > 1e8:           # no step helps: judge by the undamped one, and stop
                    stuck = True
                    Ns, gs, norm = scaled(1e-6)
                    shift = np.linalg.lstsq(Ns, gs, rcond=1e-10)[0] / norm
                    break
            then = free
            if reached:
                self.at_bound = tuple(sorted({*self.at_bound, *reached}))
            if known is not None and np.array_equal(known[0], self.get()):
                (C, free), (Ic, D) = known[1:]
            else:
                C, free = self.constraints()
                Ic, D = self.slopes(C)
            esd = np.sqrt(np.diag(self._covariance(Ns / np.outer(1 / norm, 1 / norm))[0]))
            goof = np.sqrt(self._scale(chi2, len(then), held))
            ratio = np.divide(abs(shift), esd * goof, out=np.zeros(len(then)), where=esd > 0)
            worst = float(ratio.max())
            if extra is None and not reached and (stuck or worst < tolerance and lam <= 1e-2):
                squares = self._squares(Ic, D, C, free, esd * goof)
                # From the top of a hill down to one side of it; and to zero itself, since beside
                # it the slope is as good as none and leads the other parameters astray.
                now = dict(zip(self.names, self.get()))
                away = {k: -now[free[k]] if column is not None else h
                        for k, (h, column) in squares.items() if column is None or now[free[k]]}
                if away and not left.issuperset(away):
                    left.update(away)
                    self.set(self.get() + sum(C[:, k] * h for k, h in away.items()))
                    C, free = self.constraints()
                    Ic, D = self.slopes(C)
                    lam = damping
                    continue
                squares = {k: v for k, v in squares.items() if v[1] is not None}
                if squares:
                    for k, (h, column) in squares.items():
                        self.by_square[free[k]], D[:, k] = h, column
                    ratio = self._shifts(Ic, D, C, goof)
                    ratio[list(squares)] = 0
                    worst = float(ratio.max())
            s = self.statistics(Ic, len(free))
            history.append({"cycle": cycle, **{k: s[k] for k in self.headline},
                            "max_shift_over_esd": worst, "parameter": then[int(ratio.argmax())]})
            if self.on_cycle:
                self.on_cycle(history[-1])
            if worst < tolerance and (stuck or lam <= 1e-2) and not reached:
                back = [k for k in self._pulled() if k not in released] if self.at_bound else []
                if back:                             # once each, or it could go on for ever
                    released.update(back)
                    self.at_bound = tuple(k for k in self.at_bound if k not in back)
                    C, free = self.constraints()
                    Ic, D = self.slopes(C)
                    continue
                converged = True
                break
            if stuck:
                log.log(logging.DEBUG if self.quiet else logging.WARNING,
                        "no step lowers chi^2, although the shifts are up to %.2f esd%s", worst, why)
                break
        if not converged and not reached and (stuck or lam <= 1e-2):
            converged = worst < max(self.settled, tolerance)
        return Ic, D, C, free, cycle, converged, worst, history

    def _shifts(self, Ic, D, C, goof):
        """The undamped shifts, in esds."""
        N, g = kernels.normal_equations(D, self._weights(Ic), self.y - Ic)
        held = self.restraints()
        if held:
            N = self._restrained(N, C, goof**2)
            g = g + (held[2] @ C).T @ (held[3] / held[1]**2 * goof**2 * held[0])
        norm = np.sqrt(np.where(np.diag(N) > 0, np.diag(N), 1.0))
        shift = np.linalg.lstsq(N / np.outer(norm, norm), g / norm, rcond=1e-10)[0] / norm
        esd = np.sqrt(np.diag(self._covariance(N)[0])) * goof
        return np.divide(abs(shift), esd, out=np.zeros(len(shift)), where=esd > 0)

    def _squares(self, Ic, D, C, free, esd):
        """The parameters at zero that act on the data only by their square, as a component of a
        moment may. chi^2 then has no slope at zero, whatever the data say, and an esd from the
        slopes means nothing. {column: (h, slopes)}: with the parameter off by h, and the others
        following it, chi^2 is worse by one esd, and `slopes` are those that give h as its esd.
        Where chi^2 is lower beside zero than at zero, h leads there and `slopes` is None."""
        start, w, out = self.get(), self._weights(Ic), {}
        zero, names = ~D.any(axis=0), self.names
        bounded = {k for k, *_ in self.bounds}
        near = [k for k, name in enumerate(free) if names.index(name) not in bounded
                and (zero[k] or abs(start[names.index(name)]) < 0.03 * esd[k])]
        if not near:
            return out
        unit = self._scale(float((w * (self.y - Ic)**2).sum()), len(free), self.restraints())
        for k in near:
            E = D[:, [j for j in range(len(free)) if j != k and not zero[j]]]
            E = np.sqrt(w)[:, None] * E / np.sqrt(np.maximum(w @ E**2, 1e-300))
            inverse = np.linalg.pinv(E.T @ E, rcond=1e-10, hermitian=True)

            def beyond(v):                           # what the others cannot follow
                v = np.sqrt(w) * v
                return v - E @ (inverse @ (E.T @ v))
            rest, seen = beyond(self.y - Ic), {}

            def rise(h):                             # of chi^2, in units of one esd
                if h not in seen:
                    try:
                        self.set(start + C[:, k] * h)
                        change = beyond(self.trial() - Ic)
                        value = float(change @ change - 2 * change @ rest) / unit
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                        change, value = None, np.inf
                    seen[h] = (value if np.isfinite(value) else np.inf), change
                return seen[h][0]
            h = 0.05
            while rise(h) > 1 and h > 1e-6:
                h /= 3
            while rise(h) <= 1 and h < 1e3:
                h *= 3
            if h > 1e3 or h < 1e-6:                  # nothing depends on it
                continue
            low, high = h / 3, h
            for _ in range(12):
                h = np.sqrt(low * high)
                low, high = (low, h) if rise(h) > 1 else (h, high)
                if high < 1.02 * low:
                    break
            rise(-high), rise(-high / 2), rise(high / 2)
            best = min(seen, key=lambda q: seen[q][0])
            if seen[best][0] < -1e-6:
                out[k] = best, None
            elif (zero[k] or high < 0.5 * esd[k]) and 0.5 < seen[-high][0] < 2:
                change = seen[high][1]
                out[k] = high, change / np.sqrt(w) * np.sqrt(unit / float(change @ change)) / high
        self.set(start)
        return out

    def slopes(self, C):
        """What calculate() gives, and its derivatives by the free parameters."""
        Ic, J = self.calculate(True)
        return Ic, self._cleaned(J @ C, C)

    def _cleaned(self, D, C):
        """A column that is only rounding, as for a moment whose effect starts with its square, is
        zero: scaled up it would lead anywhere."""
        size = np.maximum(D.max(axis=0, initial=0), -D.min(axis=0, initial=0))
        size = size * np.maximum(1, abs(self.get()) @ (C != 0))
        D[:, size < 1e-13 * abs(self.y).max()] = 0
        return D

    def _scale(self, chi2, n, held=None):
        """Goodness of fit squared: what an observation of weight 1 contributes."""
        left = len(self.y) - n
        if left < 1 and held:
            left += held[3].sum()
        return chi2 / max(left, 1)

    def count_restraints(self):
        """How many observations the restraints amount to; one of a modulated distance is one."""
        held = self.restraints()
        return int(round(held[3].sum())) if held else 0

    def _restrained(self, N, C, scale):
        """N with what the restraints add."""
        held = self.restraints()
        if not held:
            return N
        D = held[2] @ C
        return N + (D * (held[3] / held[1] ** 2 * scale)[:, None]).T @ D

    def evaluate(self):
        """The result, with esds and covariance, of the parameters as they are: no shifts."""
        C, free = self.constraints()
        Ic, D = self.slopes(C)
        return self._result(Ic, D, C, free, 0, True, 0.0, [])

    @staticmethod
    def _covariance(N):
        """Inverse of the normal matrix; undetermined directions are left out and named."""
        norm = np.sqrt(np.where(np.diag(N) > 0, np.diag(N), 1.0))
        value, vector = np.linalg.eigh(N / np.outer(norm, norm))
        good = value > 1e-10 * value[-1]
        cov = (vector[:, good] / value[good]) @ vector[:, good].T / np.outer(norm, norm)
        return cov, [vector[:, k] for k in np.flatnonzero(~good)]


class Extracted:
    """Linear unknowns with design matrix A, solved for along with the parameters (design D)."""

    def __init__(self, A, D, w, residual, held, room):
        """A is sparse. `room` is how far each can go (down, up); `held` marks those that have none
        left on the side to which they are drawn."""
        root = np.sqrt(w)
        B = diags_array(root) @ csc_array(A)
        self.size = np.sqrt((B * B).sum(axis=0))
        self.keep = np.flatnonzero(self.size > 0)
        self.room = [v[self.keep] * self.size[self.keep] for v in room]
        B = B[:, self.keep] @ diags_array(1 / self.size[self.keep])
        self.S = np.zeros((len(self.keep),) * 2)
        rows = B.tocsr()
        for k in range(0, B.shape[0], 128):         # few of them are seen in one part of the data
            part = rows[k:k + 128]
            seen = np.unique(part.indices)
            part = part[:, seen].toarray()
            self.S[np.ix_(seen, seen)] += part.T @ part
        self.BD, self.Br = B.T @ (D * root[:, None]), B.T @ (residual * root)
        self.stopped, self.ends = held[self.keep], np.zeros(len(self.keep))
        self.restart()

    def restart(self):
        self.fewest, self.patience = np.inf, 3

    def eliminate(self, N, g, ridge=1e-6):
        """Schur complement: the equations of the parameters when the unknowns follow them.
        The ridge settles how peaks at one position share their counts: as they do now."""
        go, stop, ends, self.ridge = ~self.stopped, self.stopped, self.ends[self.stopped], ridge
        S = scipy.linalg.cho_factor(self.S[np.ix_(go, go)] + ridge * np.eye(go.sum()))
        BD, Br = self.BD[go], self.Br[go] - self.S[np.ix_(go, stop)] @ ends
        self.X, self.t = (scipy.linalg.cho_solve(S, v) for v in (BD, Br))
        return N - BD.T @ self.X, g - self.BD[stop].T @ ends - BD.T @ self.t

    def _step(self, shift):
        step = self.ends.copy()
        step[~self.stopped] = self.t - self.X @ shift
        return step

    def beyond(self, shift):
        """Whether, with this shift of the parameters, some pass a bound, or are held at one that
        they would leave. If so they change places, and the equations are to be solved again: block
        principal pivoting (Portugal, Judice and Vicente, 1994), for as long as that brings their
        number down, and else one at a time, so that it comes to an end."""
        step = self._step(shift)
        inside = np.clip(step, *self.room)
        slope = self.Br - self.S @ step - self.ridge * step - self.BD @ shift
        least = 1e-9 * abs(self.Br).max(initial=0)
        back = np.where(self.ends <= self.room[0], slope > least, slope < -least)
        change = np.where(self.stopped, back, abs(step - inside) > 1e-9 * abs(step))
        count = np.count_nonzero(change)
        if not count:
            return False
        if count < self.fewest:
            self.fewest, self.patience = count, 3
        elif self.patience:
            self.patience -= 1
        else:
            change[:np.flatnonzero(change)[-1]] = False
        self.stopped = self.stopped ^ change
        self.ends = np.where(change & self.stopped, inside, self.ends * self.stopped)
        return True

    def shift(self, shift):
        out = np.zeros(len(self.size))
        out[self.keep] = self._step(shift) / self.size[self.keep]
        return out


class Refinement(LeastSquares):
    """Weights are SHELXL's, 1/w = sigma^2 + (a P)^2 + b P with P = (max(Io,0) + 2 Ic)/3.

    `scale` multiplies |F|, as Jana's and SHELXL's do. `extinction` is SHELXL's x (None
    leaves it out).
    """

    headline = ("R1", "wR2", "goof")
    ahead = True
    count_opposites = True
    outliers = least = None                  # what `refine` leaves out, and what it left out
    outlying, weakened = (), 0

    def __init__(self, structure: Structure, data: Reflections, scale=None, extinction=None,
                 twin: Twin | None = None, weights=(0.0, 0.0), fix=(), links=(), observed=3.0,
                 batches=None, extinction_by_domain=False, extinction_model="shelx",
                 weights_on="mean", half_wave=None, third_wave=None, outliers=None,
                 least_extinction=None, esds="all"):
        """`half_wave` is the part of |F(2H)|^2 that a beam of half the wavelength adds to every
        reflection, `third_wave` that of |F(3H)|^2. `extinction_by_domain`: each domain of a twin
        is a crystal that weakens its own beam, not one with the others. `extinction_model`:
        one of EXTINCTION. `outliers`: reflections that end further than so many esds from the
        model are left out and the refinement goes on; `least_extinction`: so are those that
        extinction weakens to less than this share of their intensity. `weights_on`: the P of the
        weights is SHELXL's 'mean', (Io + 2 Ic)/3, or 'observed', Io. `batches`: {number: intensity
        scale over that of the first batch}, for every batch of the data but the first; {} starts
        them from the data. `esds`: 'laue' counts Friedel opposites, and equivalents that were
        not averaged, as one observation in the esds, as SHELXL does; 'all' counts every reflection."""
        self.structure, self.data, self.y = structure, data, data.I
        self.restrain = Restraints(structure) if structure.restraints else None
        if not 2 <= len(weights) <= 6:
            raise ValueError("weights: two to six numbers a, b, c, d, e, f, as of SHELXL's WGHT")
        self.twin, self.weights, self.observed = twin, weights, observed
        count = len(twin.fractions) if twin else 0
        parts = data.components
        if parts is None and twin and twin.laws is None:
            raise ValueError("the twin needs its laws, or data that name the domains of each spot")
        if parts is not None:
            if twin and twin.laws is not None:
                raise ValueError("the data name the domains of each spot, so leave out the twin "
                                 "laws")
            if parts.domain.max(initial=1) > count + 1:
                raise ValueError(f"the data name {parts.domain.max()} domains, but the twin has "
                                 f"{count} fractions for the domains after the first")
        self.links = [ln if isinstance(ln, Link) else Link(**ln) for ln in links]
        self.fix = [fix] if isinstance(fix, str) else list(fix)
        self.extra = {"scale": scale}
        if extinction is not None:
            if not structure.wavelength and data.wavelength is None:
                raise ValueError("an extinction correction needs the wavelength")
            self.extra["extinction"] = float(extinction)
        if weights_on not in ("mean", "observed"):
            raise ValueError("weights_on is mean or observed")
        self.weights_on = weights_on
        if esds not in ("all", "laue"):
            raise ValueError("esds is all or laue")
        self.count_opposites = esds == "all"
        if extinction_model not in EXTINCTION:
            raise ValueError(f"extinction_model is {', '.join(EXTINCTION)}")
        if outliers is not None and not float(outliers) >= 3:
            raise ValueError("outliers: at least 3 esds, or the refinement chooses its data")
        if least_extinction is not None and not (0 < float(least_extinction) < 1
                                                 and extinction is not None):
            raise ValueError("least_extinction: a share between 0 and 1, with 'extinction'")
        self.outliers, self.least = outliers, least_extinction
        if extinction_model != "shelx" and structure.radiation == "electron":
            raise ValueError("the Becker-Coppens correction is for X-rays and neutrons")
        self.weakening = EXTINCTION[extinction_model]
        self.apart = bool(extinction_by_domain)
        if self.apart and (extinction is None or not twin):
            raise ValueError("'extinction_by_domain' needs a twin and 'extinction'")
        for k, v in enumerate(twin.fractions if twin else []):
            self.extra[f"twin{k + 2}"] = v
        for name, part in ("half_wave", half_wave), ("third_wave", third_wave):
            if part is not None:
                self.extra[name] = float(part)
        self.batches = self._batches(batches) if batches is not None else {}
        self._apply_links()

        def ratio(rows):
            w = 1 / data.sigma[rows]**2
            value = (w * data.I[rows] * Ic[rows]).sum() / (w * Ic[rows]**2).sum()
            if not value > 0:
                raise ValueError("cannot scale the model to the data: it predicts no intensity")
            return float(value)
        if scale is None:
            self.extra["scale"] = 1.0
            Ic = self.calculate()[0]
            first = np.ones(len(data), bool)
            for rows in self.batches.values():
                first[rows] = False
            self.extra["scale"] = float(np.sqrt(ratio(first)))
        if self.batches and not batches:
            Ic = self.calculate()[0]
            for name, rows in self.batches.items():
                self.extra[name] = ratio(rows)

    def _batches(self, given):
        """The parameter of each batch after the first, and its rows of the data."""
        numbers = [int(n) for n in np.unique(self.data.batch)]
        given = {int(k): float(v) for k, v in given.items()}
        if given and set(given) != set(numbers[1:]):
            raise ValueError(f"the data have the batches {numbers}; give a scale to each after "
                             "the first, or to none")
        self.extra.update({f"batch{n}": given.get(n, 1.0) for n in numbers[1:]})
        return {f"batch{n}": np.flatnonzero(self.data.batch == n) for n in numbers[1:]}

    @property
    def names(self):
        return self.structure.names + list(self.extra)

    def get(self):
        return np.concatenate([self.structure.get(), list(self.extra.values())])

    def _assign(self, p):
        n = len(self.structure.names)
        self.structure.set(p[:n])
        self.extra = dict(zip(self.extra, (None if np.isnan(v) else float(v) for v in p[n:])))

    def relations(self):
        """Site symmetry and riding."""
        rows, self._dependent, _ = self.structure.relations()
        return [np.pad(rows[:, self.structure.lead:], ((0, 0), (0, len(self.extra))))]

    def dependent(self):
        return self._dependent

    def floating(self):
        pad = ((0, 0), (0, len(self.extra)))
        return [tuple(np.pad(v, pad) for v in self.structure.floating())]

    def ridden(self):
        return self.structure.ridden

    def restraints(self):
        if not self.restrain:
            return None
        delta, esd, J, share = self.restrain.evaluate()
        return delta, esd, np.pad(J[:, self.structure.lead:], ((0, 0), (0, len(self.extra)))), share

    # Calculated intensities -----------------------------------------------------------
    def domains(self, times=1):
        """(fraction's name, fraction, rows of the data, indices on its lattice) of each domain;
        the indices are those of the data multiplied by `times`."""
        names = [None] + [f"twin{k + 2}" for k in range(len(self.twin.fractions)
                                                        if self.twin else 0)]
        shares = [self.extra[name] for name in names[1:]]
        shares.insert(0, 1 - sum(shares))
        H, parts = times * self.data.H, self.data.components
        for k, (name, share) in enumerate(zip(names, shares)):
            if parts is not None:
                mine = parts.domain == k + 1
                rows, whole = parts.spot[mine], times * parts.H[mine]
            elif self.twin:
                law = self.twin.laws[k - 1] if k else np.eye(self.structure.group.dimension)
                rows, whole = self.twin.spots(H, law, self.structure)
            else:
                rows, whole = np.arange(len(H)), H
            yield name, share, rows, whole

    def _extinguish(self):
        """A function of I and the rows of the data it belongs to that returns the weakened
        intensity and its derivatives by I and by the extinction parameter."""
        st, H = self.structure, self.data.H
        wavelength = st.wavelength if self.data.wavelength is None else self.data.wavelength
        s = st.cell.stol(st.group.scattering(H)) * wavelength
        if (s >= 1).any():
            raise ValueError("a reflection lies beyond the wavelength's limit")
        path = PATH if self.data.path is None else self.data.path
        front, cosine = self.weakening[0](st, s, wavelength, path), 1 - 2 * s * s
        g = self.extra["extinction"]

        def weaken(I, rows=slice(None)):
            u = front[rows] * I
            y, slope = self.weakening[1](g * u, cosine[rows])
            return I * y, y + g * u * slope, I * u * slope
        return weaken

    known = None                             # what `_spots` found last

    def _spots(self, times=1):
        """What domains() gives but for the fractions, which alone change in a refinement, and with
        the different reflections of each domain: (name, rows, reflections, which of them each row
        has, whether they are just the rows of the data)."""
        if self.known is None or self.known[0] is not self.data or self.known[1] is not self.twin:
            self.known = self.data, self.twin, {}
        known = self.known[2]
        if times not in known:
            known[times], every = [], np.arange(len(self.data.H))
            for name, _, rows, whole in self.domains(times):
                unique, back = np.unique(whole, axis=0, return_inverse=True)
                if len(unique) == len(whole) or self._each_wave():
                    unique, back = whole, np.arange(len(whole))
                known[times].append((name, rows, unique, back.ravel(),
                                     len(unique) == len(rows) and np.array_equal(rows, every)))
        return known[times]

    def _each_wave(self):
        """Whether equivalents differ because each was measured at a wavelength of its own."""
        return self.data.wavelength is not None and bool(self.structure.resonant())

    def slopes(self, C):
        Ic, D = self.calculate(True, C)
        return Ic, self._cleaned(D, C)

    def calculate(self, derivatives=False, by=None):
        """The intensities and their derivatives: by all parameters, or by those whose shifts the
        columns of the matrix `by` give."""
        n, n_struct, column = len(self.data.H), len(self.structure.names), list(self.extra).index
        S = E = None                         # the derivatives by the structure and by the rest
        own = None if by is None else by[:n_struct]
        each = self._each_wave()
        if derivatives:
            E = np.zeros((n, len(self.extra)))
        weaken = self._extinguish() if "extinction" in self.extra else None
        shares = [self.extra[f"twin{k + 2}"] for k in range(len(self.twin.fractions)
                                                            if self.twin else 0)]
        shares.insert(0, 1 - sum(shares))

        def beam(times, part, weaken=None):
            """The intensity of `times` H; adds the derivatives of `part` of it."""
            nonlocal S
            total, first = np.zeros(n), np.zeros(n)
            for v, (name, rows, unique, back, plain) in zip(shares, self._spots(times)):
                value, grad = self.structure.intensity(
                    unique, derivatives, own, self.data.wavelength[rows] / times if each else None)
                value, slope = value[back], 1.0
                if weaken:
                    value, slope, by_x = weaken(value, rows)
                    if derivatives:
                        E[:, column("extinction")] += np.bincount(rows, v * by_x, n)
                total += np.bincount(rows, v * value, n)
                if name is None:
                    first = np.bincount(rows, value, n)
                if not derivatives:
                    continue
                if name:
                    E[:, column(name)] += part * (np.bincount(rows, value, n) - first)
                weight = np.broadcast_to(part * v * slope, len(rows))
                if plain:
                    grad *= weight[:, None]
                else:
                    grad = csr_array((weight, (rows, back)), (n, len(unique))) @ grad
                S = grad if S is None else np.add(S, grad, out=S)
            return total
        I = beam(1, 1.0, weaken if self.apart else None)
        if weaken and not self.apart:
            I, slope, by_x = weaken(I)
            if derivatives:
                S *= slope[:, None]
                E *= slope[:, None]
                E[:, column("extinction")] = by_x
        for times, name in WAVES:
            if name in self.extra:
                whole = beam(times, self.extra[name])
                I = I + self.extra[name] * whole
                if derivatives:
                    E[:, column(name)] = whole
        scale = self.extra["scale"]
        batch = np.ones(n)
        for name, rows in self.batches.items():
            batch[rows] = self.extra[name]
        factor = scale**2 * batch
        if derivatives:
            E *= factor[:, None]
            S *= factor[:, None]
            E[:, column("scale")] = 2 * scale * batch * I
            for name, rows in self.batches.items():
                E[rows, column(name)] = scale**2 * I[rows]
        I = I * factor
        if not derivatives:
            return I, None
        if by is None:
            return I, np.hstack([S, E])
        for k in np.flatnonzero(by[n_struct:].any(axis=0)):
            S[:, k] += E @ by[n_struct:, k]
        return I, S

    def _weights(self, Ic):
        a, b, *more = self.weights
        c, d, e, f = [*more, *(0.0, 0.0, 0.0, 1 / 3)[len(more):]]
        b *= self.extra["scale"] ** 2               # SHELXL's P is on the absolute scale
        if self.batches and b:
            b = np.full(len(Ic), b)
            for name, rows in self.batches.items():
                b[rows] *= self.extra[name]
        P = np.maximum(self.data.I, 0)
        if self.weights_on == "mean":
            P = f * P + (1 - f) * Ic
        variance = self.data.sigma**2 + (a * P) ** 2 + b * P
        if d or e:                                  # both are of absolute intensities too
            size = np.full(len(Ic), self.extra["scale"] ** 4)
            for name, rows in (self.batches or {}).items():
                size[rows] *= self.extra[name] ** 2
            variance = variance + size * (d + e * self._stol() * self._wavelengths())
            if variance.min() <= 0:
                raise ValueError("weights: with these d and e some variances are negative")
        if not c:
            return 1 / variance
        q = np.exp(c * self._stol() ** 2)
        return (q if c > 0 else 1 - q) / variance

    def _stol(self):
        return self.structure.cell.stol(self.structure.group.scattering(self.data.H))

    def _wavelengths(self):
        if self.data.wavelength is not None:
            return self.data.wavelength
        if self.structure.wavelength is None:
            raise ValueError("weights: the term with sin(theta) needs the wavelength")
        return self.structure.wavelength

    sorted = None                            # the kinds of reflections, for `statistics`

    def statistics(self, Ic, n_parameters=0):
        d = self.data
        w = self._weights(Ic)
        Fo, Fc = np.sqrt(np.maximum(d.I, 0)), np.sqrt(np.maximum(Ic, 0))
        obs = d.I > self.observed * d.sigma

        def r1(sel):
            total = Fo[sel].sum()
            return float(abs(Fo - Fc)[sel].sum() / total) if total else float("nan")
        chi2 = float((w * (d.I - Ic) ** 2).sum())
        if self.sorted is None or self.sorted[0] is not d:
            which = kinds(self.structure, d.H)[:, None].astype(str) if self.structure.subsystems \
                else self.structure.group.satellites(d.H)
            kind, order = np.unique(which, axis=0, return_inverse=True)
            self.sorted = d, [tuple(k) if len(k) > 1 else k[0] for k in kind.tolist()], \
                order.ravel()
        _, kind, order = self.sorted
        return {"R1": r1(obs), "R1_all": r1(np.ones(len(d), bool)),
                "wR2": float(np.sqrt(chi2 / (w * d.I**2).sum())),
                "goof": float(np.sqrt(chi2 / max(len(d) - n_parameters, 1))),
                "n_observed": int(obs.sum()), "chi2": chi2,
                "by_order": {m: {"n": int((order == k).sum()),
                                 "observed": int((obs & (order == k)).sum()),
                                 "R1": r1(obs & (order == k))} for k, m in enumerate(kind)}}

    def refine(self, cycles=50, tolerance=None, damping=1e-3):
        result = self._result(*self._least_squares(cycles, tolerance, damping))
        if self.outliers is None and self.least is None:
            return result
        everything, seen = self.data, {np.ones(len(self.data), bool).tobytes()}
        for _ in range(20):
            kept = self._selected(everything)
            if kept.tobytes() in seen:               # as before, or it goes round in a circle
                break
            seen.add(kept.tobytes())
            result = self._result(*self._least_squares(cycles, tolerance, damping))
        return result

    def _use(self, data):
        self.data, self.y = data, data.I
        self.batches = {name: np.flatnonzero(data.batch == int(name[5:])) for name in self.batches}

    def _selected(self, everything):
        """Which of the reflections stay in for the model as it is, and takes them as the data.
        `outlying` gets (indices, batch, Io, Ic, esds apart) of the outliers, `weakened` the number
        of those that extinction weakens too much."""
        used = self.data
        self._use(everything)
        Ic = self.calculate()[0]
        apart = (everything.I - Ic) * np.sqrt(self._weights(Ic))
        kept = np.ones(len(everything), bool)
        if self.least is not None:
            g, self.extra["extinction"] = self.extra["extinction"], 0.0
            whole = self.calculate()[0]
            self.extra["extinction"] = g
            kept = Ic >= self.least * whole
        far = kept & (abs(apart) > (np.inf if self.outliers is None else self.outliers))
        weakened, kept = int((~kept).sum()), kept & ~far
        if 2 * kept.sum() < len(kept):
            self._use(used)
            raise ValueError("'outliers' and 'least_extinction' would leave out more than half of "
                             "the reflections: refine first without them")
        self.weakened = weakened
        self.outlying = [(everything.H[k].tolist(), int(everything.batch[k]),
                          float(everything.I[k]), float(Ic[k]), float(apart[k]))
                         for k in np.flatnonzero(far)]
        if not all((everything.batch[kept] == int(name[5:])).any() for name in self.batches):
            raise ValueError("nothing is left of one of the batches")
        self._use(everything[kept])
        return kept

    def _result(self, Ic, D, C, free, cycle, converged, worst, history):
        w = self._weights(Ic)
        s = self.statistics(Ic, len(free))
        scale = self._scale(s["chi2"], len(free), self.restraints())
        cov, bad = self._covariance(self._restrained(
            kernels.normal_equations(D, w, self.y - Ic)[0], C, scale))
        full = C @ cov @ C.T * scale
        if not self.count_opposites:
            rows, fewer = len(self.data), independent(self.structure.group, self.data)
            full *= max(rows - len(free), 1) / max(fewer - len(free), 1)
        self.covariance = full
        singular = [[free[k] for k in np.argsort(-abs(v))[:6] if abs(v[k]) > 0.1] for v in bad]
        names = self.names
        return Result(R1=s["R1"], wR2=s["wR2"], goof=s["goof"], n_data=len(self.data),
                      n_observed=s["n_observed"], n_parameters=len(free), cycles=cycle,
                      converged=converged and not singular, max_shift=worst,
                      values=dict(zip(names, self.get().tolist())),
                      esds=dict(zip(names, np.sqrt(np.maximum(np.diag(full), 0)).tolist())),
                      Ic=Ic, singular=singular, by_order=s["by_order"], history=history,
                      restraints=self.restrain.report() if self.restrain else [],
                      sets=s.get("sets", {}),
                      n_restraints=self.count_restraints(), at_bounds=self.held_at_bounds(),
                      by_square=dict(self.by_square))
