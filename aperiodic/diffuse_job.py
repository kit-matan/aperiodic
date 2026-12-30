"""Projects of diffuse scattering: an average structure, maps of reciprocal space, and the pairs of
neighbours whose correlations are refined until they give the maps."""
from __future__ import annotations

import copy
import fnmatch
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .diffuse import Model, Pair, neighbours, places_of
from .diffuse_map import Grid, averaged, filled, near_bragg, read_map, transform, window
from .project import PowderProject, Project, _known, structure_from
from .structure import Structure

TOP = {"title", "structure", "phase", "radiation", "wavelength", "moments", "data", "pairs",
       "neighbours", "fix", "cycles"}
SET = {"file", "name", "radiation", "wavelength", "background", "bragg", "qmin", "qmax",
       "average", "sigma", "friedel"}
PAIR = {"from", "to", "vector", "correlation", "shift", "together", "spins"}
AROUND = {"within", "correlation", "shift", "together", "spins"}
KINDS = {"same", "tensor"}


def load(path):
    try:
        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: {e}") from None
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: not a project of diffuse scattering")
    _known(doc, TOP, "a project of diffuse scattering")
    if not doc.get("structure"):
        raise ValueError(f"{path}: 'structure' is missing: the project or CIF of the average "
                         "structure")
    return doc


def average_structure(doc, folder):
    path = Path(folder) / doc["structure"]
    if not path.exists():
        raise ValueError(f"structure: {path} does not exist")
    if path.suffix.lower() == ".cif":
        from .cif import convert
        return structure_from(convert(path)[0])
    project = Project.load(path)
    if not isinstance(project, PowderProject):
        return project.structure
    names = [p.name for p in project.refinement().phases]
    name = doc.get("phase") or (names[0] if len(names) == 1 else None)
    if name not in names:
        raise ValueError(f"phase: one of {', '.join(names)}")
    return project.refinement().phases[names.index(name)].structure


def for_beam(structure, radiation, wavelength):
    """The same atoms in another beam."""
    if radiation not in (None, "xray", "neutron", "electron"):
        raise ValueError(f"radiation '{radiation}': xray, neutron or electron")
    if radiation in (None, structure.radiation) and wavelength in (None, structure.wavelength):
        return structure
    return Structure(structure.cell, structure.group, copy.deepcopy(structure.atoms),
                     radiation or structure.radiation, wavelength or structure.wavelength)


def _numbers(value, where, many):
    v = np.atleast_1d(np.array(value, float))
    if len(v) not in many:
        raise ValueError(f"{where}: {' or '.join(str(n) for n in many)} numbers, not {len(v)}")
    return v


def _place(structure, places, label, where):
    for k, p in enumerate(places):
        if any(structure.atoms[i].label == label for i in p.atoms):
            return k
    raise ValueError(f"{where}: no atom {label}; there are "
                     + ", ".join(a.label for a in structure.atoms))


def _of_kinds(pair, value, where, width=1):
    """What a block says of each combination of atoms: {Cu-Au: ...}, or one value for the first."""
    names = [f"{a.label}-{b.label}" for a in pair.first for b in pair.second]
    if not isinstance(value, dict):
        value = {names[0]: value}
    out = {}
    for key, v in value.items():
        if key not in names:
            raise ValueError(f"{where}: no pair {key}; there are {', '.join(names)}")
        out[names.index(key)] = _numbers(0 if v is True else v, where, (width,)) \
            if v is not True else np.zeros(width)
    return out


def _plain(v):
    return "[" + ", ".join(f"{x:.5g}" for x in np.ravel(v)) + "]"


def make_pair(structure, places, block, number):
    """A `Pair` with its starting values, from its block in a project."""
    where = f"pair {number}"
    _known(block, PAIR, where)
    for key in ("from", "to", "vector"):
        if key not in block:
            raise ValueError(f"{where}: '{key}' is missing")
    a, b = (_place(structure, places, str(block[k]), where) for k in ("from", "to"))
    v = _numbers(block["vector"], f"{where}: vector", (3,))
    kinds = {}
    for key in ("together", "spins"):
        value = block.get(key)
        if value is None or value is False:
            kinds[key] = None
        elif value is True or isinstance(value, str):
            kinds[key] = "same" if value is True else value
            if kinds[key] not in KINDS:
                raise ValueError(f"{where}: {key} is a number, six numbers, 'same' or 'tensor'")
        else:
            kinds[key] = "tensor" if len(_numbers(value, f"{where}: {key}", (1, 6))) == 6 else "same"
    asked = {k: block.get(k) not in (None, False) for k in ("correlation", "shift")}
    p = Pair(structure, places, a, b, v, asked["correlation"], asked["shift"], **kinds)
    if p.off > 0.3:
        raise ValueError(f"{where}: from {block['from']} the vector {v.tolist()} ends "
                         f"{p.off:.2f} A away from the nearest {block['to']}")
    if p.itself:
        raise ValueError(f"{where}: a place with itself is always there and has no parameters")
    for key, slot in (("correlation", "K"), ("shift", "s")):
        if asked[key] and p.of[slot].stop == p.of[slot].start:
            raise ValueError(f"{where}: no {key} here: " + (
                "both places always hold the same atom" if key == "correlation" else
                "between two places that always hold the same atoms the mean vector is that of the "
                "average structure"))
    if kinds["spins"] and not (any(x.ion for x in p.first) and any(x.ion for x in p.second)):
        raise ValueError(f"{where}: spins need an 'ion' for an atom at each end")
    raw = np.full(p.count, np.nan)                   # what is said of it
    if asked["correlation"]:
        for k, x in _of_kinds(p, block["correlation"], f"{where}: correlation").items():
            raw[p.of["K"].start + k] = x[0] * p.spread.ravel()[k]
    if asked["shift"]:
        for k, x in _of_kinds(p, block["shift"], f"{where}: shift", 3).items():
            at = p.of["s"].start + 3 * k
            raw[at:at + 3] = x
    for key, slot in (("together", "C"), ("spins", "S")):
        if kinds[key] and not isinstance(block[key], (str, bool)):
            raw[p.of[slot]] = _numbers(block[key], where, (1, 6))
    for key, slot in (("correlation", "K"), ("shift", "s"), ("together", "C"), ("spins", "S")):
        said = np.flatnonzero(np.isfinite(raw[p.of[slot]])) + p.of[slot].start
        if not len(said):
            continue
        A = p.basis[said]
        if slot == "s" and p.filled:                 # only the differences count
            A = np.column_stack([A, np.eye(3)[(said - p.of[slot].start) % 3]])
        x = np.linalg.lstsq(A, raw[said], rcond=None)[0]
        if abs(A @ x - raw[said]).max() > 1e-3 * abs(raw[said]).max() + 1e-7:
            raise ValueError(f"{where}: the symmetry of the pair does not allow this {key}: "
                             f"{_plain(raw[said])}; the nearest is {_plain(A @ x)}")
        p.raw = p.raw + p.basis @ x[:len(p.names)]
    return p


def block_of(pair):
    """The block of a pair in a project."""
    def tidy(v):
        return [float(f"{x:.6g}") for x in np.ravel(v)]
    out = {"from": pair.first[0].label, "to": pair.second[0].label,
           "vector": [float(f"{x:.5f}") + 0.0 for x in pair.vector]}
    m = len(pair.second)
    names = [f"{a.label}-{b.label}" for a in pair.first for b in pair.second]
    for key, slot in (("correlation", "K"), ("shift", "s")):
        s = pair.of[slot]
        if s.stop == s.start:
            continue
        if slot == "K":
            free = [k for k in pair.lead if k < s.stop]
            values = {names[k]: tidy(pair.raw[k] / pair.spread.ravel()[k])[0] for k in free}
        else:
            values = {names[k]: tidy(v) for k, v in enumerate(pair.shifts())}
        out[key] = values
    for key, slot in (("together", "C"), ("spins", "S")):
        s = pair.of[slot]
        if s.stop > s.start:
            v = tidy(pair.raw[s])
            out[key] = v[0] if len(v) == 1 else v
    return out


@dataclass
class Data:
    """One map: what is fitted of it."""
    name: str
    grid: Grid                       # averaged
    use: np.ndarray                  # which points of it are fitted
    H: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    s: np.ndarray                    # Q / Qmax of the points
    model: Model
    scale: float = 1.0
    background: np.ndarray = field(default_factory=lambda: np.zeros(0))
    known: bool = False              # whether the file has errors
    internal: float = 0.0
    bragg: object = 0.0


def background_of(s, n):
    return s[:, None] ** (2 * np.arange(n))


class Diffuse:
    """A project of diffuse scattering."""

    def __init__(self, doc, folder="."):
        self.doc, self.folder = doc, Path(folder)
        self.structure = average_structure(doc, folder)
        self.moments = {str(k): float(v) for k, v in (doc.get("moments") or {}).items()}
        ions = {a.ion for a in self.structure.atoms if a.ion}
        for ion in self.moments:
            if ion not in ions:
                raise ValueError(f"moments: no atom has the ion {ion}"
                                 + (f"; there are {', '.join(sorted(ions))}" if ions else ""))
        places = places_of(self.structure)
        self.blocks = [dict(b) for b in doc.get("pairs") or []]
        self.pairs = [make_pair(self.structure, places, b, k) for k, b in enumerate(self.blocks, 1)]
        self._around(places)
        first = for_beam(self.structure, doc.get("radiation"), doc.get("wavelength"))
        self.model = self._model(first)
        self.data = [self._data(b, k) for k, b in enumerate(doc.get("data") or [], 1)]
        fixed = doc.get("fix") or []
        fixed = [fixed] if isinstance(fixed, str) else [str(f) for f in fixed]
        self.names = self.model.names
        self.free = np.ones(len(self.names), bool)
        for pattern in fixed:
            hit = [k for k, n in enumerate(self.names) if _like(n, pattern)]
            if not hit:
                raise ValueError(f"fix: nothing is called {pattern}; there are "
                                 + ", ".join(self.names[:12])
                                 + (" .." if len(self.names) > 12 else ""))
            self.free[hit] = False
        self.esd = np.zeros(len(self.names))
        self.correlation = None
        self.converged = None

    def _around(self, places):
        block = self.doc.get("neighbours")
        if not block:
            return
        _known(block, AROUND, "neighbours")
        if not block.get("within"):
            raise ValueError("neighbours: 'within' is missing, a distance in A")
        st, trial = self.structure, Model(self.structure, list(self.pairs), {})
        for a, b, v in neighbours(st, float(block["within"])):
            A, B = ([st.atoms[i] for i in places[k].atoms] for k in (a, b))
            many = len(A) * len(B) > 1
            mixed = all(any(1e-6 < x.occ < 1 - 1e-6 for x in s) for s in (A, B))
            ions = all(any(x.ion for x in s) for s in (A, B))
            def kind(key, there=True):
                value = block.get(key)
                if not value or not there:
                    return None
                value = "same" if value is True else value
                if value not in KINDS:
                    raise ValueError(f"neighbours: {key} is 'same' or 'tensor'")
                return value
            p = Pair(st, places, a, b, v, bool(block.get("correlation")) and mixed,
                     bool(block.get("shift")) and many, kind("together"), kind("spins", ions))
            if p.names and not any(trial.same(p, q) for q in self.pairs):
                self.pairs.append(p)

    def _model(self, structure):
        """The model in one beam. Its pairs have the parameters of `self.pairs`."""
        if structure is self.structure:
            return Model(structure, self.pairs, self.moments)
        places = places_of(structure)
        pairs = []
        for p in self.pairs:
            q = Pair(structure, places, p.a, p.b, p.vector, p.of["K"].stop > p.of["K"].start,
                     p.of["s"].stop > p.of["s"].start, p.together,
                     p.spins if structure.radiation == "neutron" else None)
            if q.names != p.names:
                raise ValueError("spins are seen by neutrons: give data of X-rays a project of "
                                 "their own, without 'spins'")
            q.raw = p.raw.copy()
            pairs.append(q)
        return Model(structure, pairs, self.moments if structure.radiation == "neutron" else {})

    def _data(self, block, number):
        where = f"data {number}"
        _known(block, SET, where)
        if "file" not in block:
            raise ValueError(f"{where}: 'file' is missing")
        grid = read_map(self.folder / block["file"])
        st = for_beam(self.structure, block.get("radiation", self.doc.get("radiation")),
                      block.get("wavelength", self.doc.get("wavelength")))
        grid.cell = st.cell.parameters
        if block.get("sigma") is not None:
            grid.sigma = np.full(grid.shape, float(block["sigma"]))
        known, internal = grid.sigma is not None, 0.0
        bragg = block.get("bragg", 0.1)
        holes = near_bragg(grid, bragg) if np.any(bragg) else np.zeros(grid.shape, bool)
        H = grid.points()
        if block.get("average", True):
            grid.values[holes] = np.nan
            grid, internal = averaged(grid, st.group, block.get("friedel", True))
            own, times = asymmetric(grid, st.group, block.get("friedel", True))
        else:
            own, times = np.ones(len(H), bool), np.ones(len(H))
        q = 2 * np.pi * np.linalg.norm(H @ st.cell.reciprocal, axis=1)
        y = grid.values.ravel()
        use = own & np.isfinite(y) & ~holes.ravel() & (q >= float(block.get("qmin", 0))) \
            & (q <= float(block.get("qmax", np.inf))) & (q > 1e-6)
        sigma = grid.sigma.ravel() if known else 1 / np.sqrt(times)
        if known:
            use &= np.isfinite(sigma) & (sigma > 0)
        if use.sum() < 20:
            raise ValueError(f"{where}: only {int(use.sum())} points are left of the map")
        n = block.get("background", 1)
        if int(n) != n or n < 0:
            raise ValueError(f"{where}: background is the number of its terms: 0, 1, 2 ...")
        out = Data(str(block.get("name") or Path(block["file"]).stem), grid, use, H[use], y[use],
                   sigma[use], q[use] / q[use].max(), self._model(st), 1.0, np.zeros(int(n)), known,
                   internal, bragg)
        if out.model.structure is self.model.structure:
            out.model = self.model
        self._linear(out, out.model.intensity(out.H))
        return out

    @staticmethod
    def _linear(d, I):
        """The best scale and background."""
        A = np.column_stack([I, background_of(d.s, len(d.background))]) / d.sigma[:, None]
        size = np.maximum(np.linalg.norm(A, axis=0), 1e-300)
        v = np.linalg.lstsq(A / size, d.y / d.sigma, rcond=None)[0] / size
        d.scale, d.background = v[0], v[1:]
        return A

    # Refinement ------------------------------------------------------------------------------
    def set(self, values):
        self.model.set(values)
        for d in self.data:
            if d.model is not self.model:
                d.model.set(values)

    def _state(self, slopes):
        """Residuals, with scale and background at their best, and their derivatives."""
        r, J = [], []
        for d in self.data:
            I = d.model.intensity(d.H, slopes)
            I, dI = I if slopes else (I, None)
            A = self._linear(d, I)
            r.append(d.y / d.sigma - A @ np.r_[d.scale, d.background])
            if slopes:
                D = d.scale * dI[:, self.free] / d.sigma[:, None]
                Q = np.linalg.qr(A)[0]               # scale and background follow
                J.append(D - Q @ (Q.T @ D))
        return np.concatenate(r), np.concatenate(J) if slopes else None

    def refine(self, cycles=None, tell=None):
        """Least squares by Levenberg and Marquardt."""
        if not self.data:
            raise ValueError("no 'data' to refine against")
        cycles = int(self.doc.get("cycles", 40) if cycles is None else cycles)
        self.converged = not self.free.any()
        r, J = self._state(True)
        if self.free.any():
            r, J = self._descend(cycles, r, J, tell)
            for sign in (1, -1):                     # off a saddle, where slopes are alike
                blind = self._blind(J)[2]
                if not blind.shape[1]:
                    break
                at, before = self.model.get(), r @ r
                size = np.sqrt(np.maximum(np.sum(J ** 2, axis=0), 1e-300))
                push = (blind / size[:, None]) @ (sign * np.ones(blind.shape[1]))
                new = at.copy()
                new[self.free] += push * 0.003 / max(abs(push).max(), 1e-300)
                self.set(new)
                r, J = self._descend(cycles, *self._state(True), None)
                if r @ r > before * (1 - 1e-6):
                    self.set(at)
                    r, J = self._state(True)
        self._errors(r, J)
        for a, b in zip(self.pairs, self.model.pairs):
            a.raw = b.raw.copy()
        return self

    def _descend(self, cycles, r, J, tell):
        p, damp, cost = self.model.get(), 1e-3, r @ r
        self.converged = False
        for cycle in range(cycles):
            N, g = J.T @ J, J.T @ r
            size = np.sqrt(np.maximum(np.diag(N), 1e-300))
            while True:
                step = np.linalg.solve(N / size[:, None] / size + damp * np.eye(len(g)),
                                       g / size) / size
                new = p.copy()
                new[self.free] += step
                self.set(new)
                trial = self._state(False)[0]
                if trial @ trial <= cost * (1 + 1e-12) or damp > 1e8:
                    break
                damp = max(damp * 8, 1e-6)
            if damp > 1e8:
                self.set(p)
                self.converged = True
                break
            fall = cost - trial @ trial
            p, damp = new, damp / 8
            r, J = self._state(True)
            cost = r @ r
            if tell:
                tell(cycle + 1, cost / max(len(r) - self.parameters, 1))
            if fall < 1e-7 * max(cost, 1e-300):
                self.converged = True
                break
        return r, J

    @staticmethod
    def _blind(J):
        """Eigenvalues and vectors of the scaled normal matrix; those that the data do not tell."""
        size = np.sqrt(np.maximum(np.sum(J ** 2, axis=0), 1e-300))
        w, V = np.linalg.eigh((J / size).T @ (J / size))
        good = w > 1e-9 * w.max()
        return w[good], V[:, good], V[:, ~good]

    @property
    def parameters(self):
        return int(self.free.sum()) + sum(1 + len(d.background) for d in self.data)

    @property
    def points(self):
        return sum(len(d.y) for d in self.data)

    def _errors(self, r, J):
        self.gof = np.sqrt(r @ r / max(len(r) - self.parameters, 1))
        self.esd[:] = 0
        if not self.free.any():
            return
        size = np.sqrt(np.maximum(np.sum(J ** 2, axis=0), 1e-300))
        w, V, none = self._blind(J)
        C = (V / w) @ V.T
        sd = np.sqrt(np.diag(C))
        by = max(self.gof, 1.0) if all(d.known for d in self.data) else self.gof
        self.esd[self.free] = sd / size * by
        blind = (none ** 2).sum(1) > 0.1      # what the data do not tell
        self.esd[np.flatnonzero(self.free)[blind]] = np.inf
        self.correlation = C / np.maximum(np.outer(sd, sd), 1e-300)

    def calculated(self, d, everywhere=False):
        """The model as measured, at the fitted points or on the whole map."""
        if not everywhere:
            return d.scale * d.model.intensity(d.H) + background_of(d.s, len(d.background)) \
                @ d.background
        H = d.grid.points()
        q = np.linalg.norm(H @ d.model.structure.cell.reciprocal, axis=1)
        top = np.linalg.norm(d.H @ d.model.structure.cell.reciprocal, axis=1).max()
        return (d.scale * d.model.intensity(H) + background_of(q / top, len(d.background))
                @ d.background).reshape(d.grid.shape)

    def agreement(self, d):
        """Rw in %, and how much of the variation of the map the model explains, in %."""
        y, w = self.calculated(d), 1 / d.sigma ** 2
        left = (w * (d.y - y) ** 2).sum()
        mean = (w * d.y).sum() / w.sum()
        return 100 * np.sqrt(left / (w * d.y ** 2).sum()), \
            100 * (1 - left / max((w * (d.y - mean) ** 2).sum(), 1e-300))

    def limits(self):
        """What cannot be: joint probabilities below 0, correlated motion beyond the motion."""
        out = []
        for p in self.pairs:
            if p.joint().min() < -1e-3:
                i, j = np.unravel_index(np.argmin(p.joint()), p.joint().shape)
                out.append(f"{p.name}: {p.first[i].label} and {p.second[j].label} are there "
                           f"together {p.joint().min():.3f} of the time, less than never")
        return out

    # Pair functions --------------------------------------------------------------------------
    def pair_maps(self, d, kind="gauss", reach=None, finer=1):
        """The three-dimensional pair functions of a map, of the model, and of what is left, on
        absolute scale: Bragg peaks punched out of the data are filled with the model."""
        calc = self.calculated(d, True)
        holes = ~np.isfinite(d.grid.values)
        if np.any(d.bragg):
            holes |= near_bragg(d.grid, d.bragg)
        seen = np.where(holes, calc, d.grid.values)
        w = window(d.grid, kind)
        q = np.linalg.norm(d.grid.points() @ d.model.structure.cell.reciprocal, axis=1)
        top = np.linalg.norm(d.H @ d.model.structure.cell.reciprocal, axis=1).max()
        ground = (background_of(q / top, len(d.background)) @ d.background).reshape(d.grid.shape)
        volume = d.model.structure.cell.volume
        out = []
        for y in (seen - ground, calc - ground, seen - calc):
            out.append(transform(d.grid.like(y / d.scale), volume, w, finer, reach))
        return out

    def document(self):
        """The project with the refined values."""
        out = {k: v for k, v in self.doc.items() if k not in ("neighbours", "pairs")}
        out["pairs"] = [block_of(p) for p in self.pairs]
        return out


def _like(name, pattern):
    """Shell patterns, in which [ stands for itself."""
    return name == pattern or fnmatch.fnmatchcase(name, pattern.replace("[", "[[]"))


def asymmetric(grid, group, friedel=True):
    """One point of each set of equivalent ones on the grid, and how many there are of them."""
    points, best = grid.points(), None
    images = [np.round(points @ np.asarray(R)[:3, :3] / grid.step * 4).astype(np.int64)
              for R in group.laue_rotations(friedel)]      # origins may be at quarters of a step
    base = 2 * max(abs(i).max(initial=0) for i in images) + 1
    for image in images:
        key = (image[:, 0] * base + image[:, 1]) * base + image[:, 2]
        best = key if best is None else np.maximum(best, key)
    _, first, times = np.unique(best, return_index=True, return_counts=True)
    own, n = np.zeros(len(points), bool), np.ones(len(points))
    own[first], n[first] = True, times
    return own, n


def pair_function(grid, structure, bragg=0.1, average=True, kind="gauss", finer=1, reach=None,
                  smooth=None):
    """The pair function of a measured map without a model: averaged by symmetry, its Bragg peaks
    punched out and filled from round them. Returns the averaged map, as filled, the function, and
    R of the averaging."""
    holes = near_bragg(grid, bragg) if np.any(bragg) else np.zeros(grid.shape, bool)
    grid = Grid(grid.origin, grid.step, np.where(holes, np.nan, grid.values), grid.sigma,
                structure.cell.parameters)
    internal = 0.0
    if average:
        grid, internal = averaged(grid, structure.group)
    full = filled(grid, holes, smooth or 1.5)
    return full, transform(full, structure.cell.volume, window(grid, kind), finer, reach), internal
