"""From measured to corrected intensities: scales of the frames, absorption by the shape of the
crystal or by what equivalent reflections tell, and the errors.

A reflection is measured at I = g <I>, and

    ln g = ln A(crystal, u, d) + sum_k s_k f_k(frame) + sum_lm c_lm [Y_lm(u) + Y_lm(d)]

with u towards the source and d along the diffracted beam, both seen from the crystal. A follows
from the faces and mu; s and c are refined so that equivalents agree (R. H. Blessing, Acta Cryst.
A51 (1995) 33)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.special import sph_harm_y

from . import kernels
from .data import Reflections, classes, generate

SCALING = {"file", "format", "columns", "harmonics", "frames", "crystal", "mu", "contents",
           "errors", "friedel", "wavelength", "reject", "parts"}
CRYSTAL = {"faces", "sphere", "cylinder", "axis", "height"}
FORMATS = ("cosines", "xds", "columns")
BENT = 0.02                    # how far u + d may be from lambda h, as a unit vector's length
STIFF_FRAMES, STIFF_HARMONICS = 0.05, 0.3      # expected ln g between knots, and coefficients


@dataclass
class Raw:
    """Measured reflections and how each was measured; the directions are Cartesian, in the frame of
    the cell: towards the source and along the diffracted beam. A frame is a number within a run."""
    refl: Reflections
    source: np.ndarray | None
    beam: np.ndarray | None
    run: np.ndarray
    frame: np.ndarray | None

    def __getitem__(self, key):
        return Raw(self.refl[key], *(None if v is None else v[key]
                                     for v in (self.source, self.beam, self.run, self.frame)))


# Reading --------------------------------------------------------------------------------
def directions(cell, q, H, u, d, wavelength, where="the file", rows=slice(None)):
    """The two directions in the frame of the cell. They may be given as cosines to the
    reciprocal or the direct axes or in any Cartesian frame, with the incident beam reversed or
    not: right is what gives u + d = lambda h, for the `rows` whose indices are the first
    domain's."""
    hq = H[:, :3] + (H[:, 3:] @ np.atleast_2d(q) if H.shape[1] > 3 and np.size(q) else 0)
    want = wavelength * cell.cartesian_q(hq)
    best = None
    for axes in (cell.reciprocal, cell.direct, None):
        M = np.eye(3) if axes is None else \
            np.linalg.inv(axes / np.linalg.norm(axes, axis=1)[:, None]).T
        for sign in (1, -1):
            a, b = sign * u @ M, d @ M
            if axes is None:
                U, _, V = np.linalg.svd((a + b)[rows].T @ want[rows])
                turn = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V
                a, b = a @ turn, b @ turn
            away = np.median(np.linalg.norm((a + b - want)[rows], axis=1))
            if best is None or away < best[0]:
                best = away, a, b
    if not best[0] <= BENT:
        raise ValueError(f"{where}: the directions of the beams do not fit the cell, the indices and "
                         f"the wavelength ({best[0]:.3f} away on average)")
    return [v / np.linalg.norm(v, axis=1)[:, None] for v in best[1:]]


def read_cosines(path, dimension):
    """HKLF 4 with six direction cosines, as CrysAlis, SAINT (.raw) and SORTAV write it: 3i4 (one
    more for each modulation vector), 2f8, i4, 6f8.5; then CrysAlis has the frame, the number of
    the run and four hexadecimal digits, and SAINT x, y and the frame. Returns H, I, sigma, batch,
    u, d, frames or None."""
    rows, frames = [], []
    n = 4 * dimension
    with open(path, encoding="utf-8", errors="replace") as fh:
        for number, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                h = [int(line[k:k + 4]) for k in range(0, n, 4)]
                if not any(h):
                    break
                rows.append(h + [float(line[n:n + 8]), float(line[n + 8:n + 16]),
                                 int(line[n + 16:n + 20])]
                            + [float(line[k:k + 8]) for k in range(n + 20, n + 68, 8)])
            except ValueError as e:
                raise ValueError(f"{path}, line {number}: not {dimension} indices, I, sigma, batch "
                                 f"and six direction cosines: {line[:80]!r}") from e
            words = line[n + 68:].split()
            try:
                if len(words) > 4 and words[3] == words[4]:      # CrysAlis
                    frames.append(int(words[3][-4:], 16))
                elif len(words) > 3:                             # SAINT: status, x, y, frame
                    frames.append(float(words[3]))
            except (ValueError, IndexError):
                pass
    if not rows:
        raise ValueError(f"{path}: no reflections")
    rows = np.array(rows, float)
    d = dimension
    frame = np.array(frames, float) if len(frames) == len(rows) else None
    return (rows[:, :d].astype(int), rows[:, d], rows[:, d + 1], rows[:, d + 2].astype(int),
            rows[:, d + 3::2], rows[:, d + 4::2], frame)


def read_columns(path, names, dimension):
    """A free table; `names` says what its columns are: h k l m n p, I, sigma, run, frame, the
    directions sx sy sz (towards the source) and dx dy dz, and - for what is not needed. Of a twin
    `domain` is the part of the crystal: a spot with several has a line for each, and all but
    its last have the number with a minus sign."""
    names = names.split() if isinstance(names, str) else [str(n) for n in names]
    known = {*"hklmnp", "I", "sigma", "domain", "run", "frame", "sx", "sy", "sz", "dx", "dy", "dz", "-"}
    twice = {n for n in names if names.count(n) > 1} - {"-"}
    if set(names) - known or twice:
        raise ValueError(f"scaling.columns: {', '.join(sorted(set(names) - known | twice))} "
                         f"unknown or named twice (known: {' '.join(sorted(known))})")
    need = [*"hklmnp"[:dimension], "I", "sigma"]
    if set(need) - set(names):
        raise ValueError(f"scaling.columns: needs {' '.join(need)}")
    table = np.loadtxt(path, comments=("#", "!"), ndmin=2, usecols=range(len(names)))
    at = {n: table[:, k] for k, n in enumerate(names)}

    def together(keys):
        return np.column_stack([at[k] for k in keys]) if set(keys) <= set(at) else None
    H = together("hklmnp"[:dimension])
    return (np.round(H).astype(int), at["I"], at["sigma"],
            at.get("run", np.ones(len(H))).astype(int), together(("sx", "sy", "sz")),
            together(("dx", "dy", "dz")), at.get("frame"), at.get("domain"))


def read_xds(path):
    """XDS_ASCII.HKL: H, I, sigma, run, the two directions in the frame of the crystal at spindle
    angle 0, frames, the wavelength."""
    head, items, rows = {}, {}, []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!END_OF_DATA"):
                break
            if line.startswith("!"):
                for key, value in re.findall(r"([A-Z][\w\-./()]*)= *((?:[^=!](?![A-Z][\w\-./()]*=))*)",
                                             line[1:]):
                    head[key] = value.split()
                    if key.startswith("ITEM_"):
                        items[key[5:]] = int(value) - 1
            elif line.strip():
                rows.append([float(v) for v in line.split()])
    if not {"H", "K", "L", "IOBS", "XD", "YD", "ZD"} <= set(items) or not rows:
        raise ValueError(f"{path}: not an XDS_ASCII.HKL file with the positions of the spots")
    sigma = next(k for k in items if k.startswith("SIGMA"))
    rows = np.array(rows)
    rows = rows[rows[:, items[sigma]] > 0]                 # negative: misfits

    def vector(key, default=None):
        if key not in head and default is None:
            raise ValueError(f"{path}: its header has no {key}")
        return np.array(head.get(key, default), float)
    wave = vector("X-RAY_WAVELENGTH")[0]
    axis, s0 = vector("ROTATION_AXIS"), vector("INCIDENT_BEAM_DIRECTION")
    axis, s0 = axis / np.linalg.norm(axis), s0 / np.linalg.norm(s0)
    ex, ey = (vector(f"DIRECTION_OF_DETECTOR_{k}-AXIS", e)
              for k, e in (("X", (1, 0, 0)), ("Y", (0, 1, 0))))
    x, y, z = (rows[:, items[k]] for k in ("XD", "YD", "ZD"))
    spot = np.outer((x - vector("ORGX")[0]) * vector("QX")[0], ex) \
        + np.outer((y - vector("ORGY")[0]) * vector("QY")[0], ey) \
        + vector("DETECTOR_DISTANCE")[0] * np.cross(ex, ey)
    spot /= np.linalg.norm(spot, axis=1)[:, None]
    angle = np.radians(vector("STARTING_ANGLE", (0,))[0] + vector("OSCILLATION_RANGE")[0]
                       * (z - vector("STARTING_FRAME", (1,))[0] + 1))

    def back(v):                                           # turned by -angle about the axis
        c, s = np.cos(angle)[:, None], np.sin(-angle)[:, None]
        return v * c + np.cross(axis, v) * s + np.outer((v @ axis) * np.ones(len(z)), axis) * (1 - c)
    H = np.round(rows[:, [items[k] for k in "HKL"]]).astype(int)
    return (H, rows[:, items["IOBS"]], rows[:, items[sigma]], np.ones(len(H), int),
            back(np.tile(-s0, (len(z), 1))), back(spot), z, wave)


def read_raw(folder, spec, cell, q, dimension, wavelength):
    """The reflections of a `scaling` block; those with sigma <= 0 are left out."""
    path, kind = folder / spec["file"], spec.get("format", "cosines")
    domain = None
    if kind not in FORMATS:
        raise ValueError(f"scaling: unknown format '{kind}' ({', '.join(FORMATS)})")
    if kind == "cosines":
        H, I, S, run, u, d, frame = read_cosines(path, dimension)
    elif kind == "xds":
        if dimension > 3:
            raise ValueError("scaling: XDS writes main reflections only")
        *found, own = read_xds(path)
        H, I, S, run, u, d, frame = found
        wavelength = wavelength or own
    else:
        if "columns" not in spec:
            raise ValueError("scaling: 'format: columns' needs 'columns'")
        H, I, S, run, u, d, frame, domain = read_columns(path, spec["columns"], dimension)
    if (u is None) != (d is None):
        raise ValueError(f"{path}: one of the two directions is missing")
    keep = S > 0
    if u is not None:
        if not wavelength:
            raise ValueError("scaling: which wavelength?")
        keep &= (abs(np.linalg.norm(d, axis=1)) > 0) | (abs(np.linalg.norm(u, axis=1)) > 0)
        if not keep.any():
            raise ValueError(f"{path}: all directions are zero")
        first = slice(None) if domain is None else abs(domain[keep]) == 1
        if not np.any(first):
            raise ValueError(f"{path}: no spot of the first domain")
        u, d = directions(cell, q, H[keep], u[keep], d[keep], wavelength, path, first)
    refl = Reflections.make(H[keep], I[keep], S[keep], run[keep])
    raw = Raw(refl, u, d, run[keep], None if frame is None else frame[keep])
    if domain is not None:              # the last line of a spot has all but its other indices
        number = domain[keep]
        raw = raw[number > 0]
        raw.refl = Reflections.overlapped(H[keep], I[keep], S[keep], number)
        raw.refl.batch = raw.run
    return raw, int((~keep).sum())


# Absorption by a crystal of known shape -------------------------------------------------
def _unit(n):
    """Gauss-Legendre points and weights on 0 to 1."""
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


class Polyhedron:
    """Faces h k l at a distance from an inner point, in mm."""

    def __init__(self, cell, faces):
        faces = np.atleast_2d(np.asarray(faces, float))
        if faces.ndim != 2 or faces.shape[1] != 4 or len(faces) < 4:
            raise ValueError("crystal: 'faces' has at least four rows: h, k, l and a distance in mm")
        normal = cell.cartesian_q(faces[:, :3])
        length = np.linalg.norm(normal, axis=1)
        if (length == 0).any() or (faces[:, 3] <= 0).any():
            raise ValueError("crystal: a face needs indices, and a distance above zero from a point "
                             "inside")
        self.normal, self.distance = normal / length[:, None], faces[:, 3]
        if self._open():
            raise ValueError("crystal: the faces do not close")
        points = HalfspaceIntersection(np.c_[self.normal, -self.distance], np.zeros(3)).intersections
        self.vertices = points[ConvexHull(points).vertices]
        hull = ConvexHull(self.vertices)
        self.volume, self._triangles = hull.volume, self.vertices[hull.simplices]
        used = [np.isclose(self.vertices @ n, d, atol=1e-9 * d + 1e-12).sum() >= 3
                for n, d in zip(self.normal, self.distance)]
        self.idle = [k for k, yes in enumerate(used) if not yes]

    def _open(self):
        """Is there a way out that no face cuts?"""
        for k in range(3):
            for sign in (1, -1):
                c = np.zeros(3)
                c[k] = -sign
                if linprog(c, self.normal, self.distance, bounds=(None, None)).status == 3:
                    return True
        return False

    def points(self, n):
        x, w = _unit(n)
        a, b, c = (v.ravel() for v in np.meshgrid(x, x, x, indexing="ij"))
        wa, wb, wc = (v.ravel() for v in np.meshgrid(w, w, w, indexing="ij"))
        # from the unit cube to a tetrahedron with one corner in the middle
        weight = 6 * wa * wb * wc * a**2 * b
        corners = np.stack([a * (1 - b), a * b * (1 - c), a * b * c], axis=1)
        X = np.einsum("pc,tcx->tpx", corners, self._triangles).reshape(-1, 3)
        volumes = abs(np.linalg.det(self._triangles)) / 6
        return X, (volumes[:, None] / volumes.sum() * weight).ravel()

    def surface(self):
        """As rust/src/absorb.rs wants it: normals and distances of planes, axes and radius of
        what is round."""
        return self.normal.tolist(), self.distance.tolist(), [], 0.0

    def way_out(self, X, v):
        """From the points X (n, 3) along each of v (m, 3): (m, n) lengths."""
        towards = v @ self.normal.T                        # (m, faces)
        left = self.distance - X @ self.normal.T           # (n, faces)
        out = np.full((len(v), len(X)), np.inf)
        for f in range(len(self.distance)):
            yes = towards[:, f] > 1e-9
            out[yes] = np.minimum(out[yes], left[:, f] / towards[yes, f, None])
        return out


class Sphere:
    def __init__(self, radius):
        self.radius = float(radius)
        if not self.radius > 0:
            raise ValueError("crystal: the sphere needs a radius above zero, in mm")
        self.volume, self.idle = 4 / 3 * np.pi * self.radius**3, []

    def points(self, n):
        x, w = _unit(n)
        m = 2 * n
        phi = 2 * np.pi * (np.arange(m) + .5) / m
        r, c, f = (v.ravel() for v in np.meshgrid(x, 2 * x - 1, phi, indexing="ij"))
        wr, wc, _ = (v.ravel() for v in np.meshgrid(w, w, phi, indexing="ij"))
        s = np.sqrt(1 - c**2)
        X = self.radius * r[:, None] * np.stack([s * np.cos(f), s * np.sin(f), c], axis=1)
        return X, 3 * wr * r**2 * wc / m

    def surface(self):
        return [], [], np.eye(3).tolist(), self.radius

    def way_out(self, X, v):
        along = v @ X.T
        return -along + np.sqrt(np.maximum(along**2 + self.radius**2 - (X**2).sum(1), 0))


class Cylinder:
    """With an axis along a direction u v w of the crystal, endless if it has no height."""

    def __init__(self, cell, radius, axis, height=None):
        self.radius, self.height = float(radius), None if height is None else float(height)
        if not self.radius > 0 or self.height is not None and not self.height > 0:
            raise ValueError("crystal: a cylinder needs a radius (and height) above zero, in mm")
        if axis is None or len(axis) != 3 or not np.any(axis):
            raise ValueError("crystal: a cylinder needs its 'axis', a direction u v w")
        self.idle = []
        z = np.asarray(axis, float) @ cell.direct
        z /= np.linalg.norm(z)
        x = np.cross(z, np.eye(3)[abs(z).argmin()])
        x /= np.linalg.norm(x)
        self.frame = np.array([x, np.cross(z, x), z])
        self.volume = np.pi * self.radius**2 * (self.height or np.inf)

    def points(self, n):
        x, w = _unit(n)
        m = 2 * n
        phi = 2 * np.pi * (np.arange(m) + .5) / m
        h, wh = (x - .5, w) if self.height else (np.zeros(1), np.ones(1))
        r, f, z = (v.ravel() for v in np.meshgrid(x, phi, h, indexing="ij"))
        wr, _, wz = (v.ravel() for v in np.meshgrid(w, phi, wh, indexing="ij"))
        X = np.stack([self.radius * r * np.cos(f), self.radius * r * np.sin(f),
                      z * (self.height or 0)], axis=1)
        return X @ self.frame, 2 * wr * r * wz / m

    def surface(self):
        x, y, z = self.frame
        ends = [z.tolist(), (-z).tolist()] if self.height else []
        return ends, [self.height / 2] * 2 if ends else [], [x.tolist(), y.tolist()], self.radius

    def way_out(self, X, v):
        X, v = X @ self.frame.T, v @ self.frame.T
        across = np.maximum((v[:, :2]**2).sum(1), 1e-12)[:, None]
        b = v[:, :2] @ X[:, :2].T
        out = (-b + np.sqrt(np.maximum(b**2 + across * (self.radius**2 - (X[:, :2]**2).sum(1)), 0))) \
            / across
        if self.height:
            with np.errstate(divide="ignore", invalid="ignore"):
                ends = (self.height / 2 - np.sign(v[:, 2:]) * X[:, 2]) / abs(v[:, 2:])
            out = np.minimum(out, np.where(abs(v[:, 2:]) > 1e-9, ends, np.inf))
        return out


def body(cell, spec):
    if not isinstance(spec, dict) or set(spec) - CRYSTAL \
            or len(set(spec) & {"faces", "sphere", "cylinder"}) != 1:
        raise ValueError("scaling.crystal has 'faces' (rows of h k l and mm), or 'sphere' (a radius) or "
                         "'cylinder' (a radius) with 'axis' and perhaps 'height'")
    if "cylinder" not in spec and set(spec) & {"axis", "height"}:
        raise ValueError("scaling.crystal: 'axis' and 'height' belong to a cylinder")
    if "faces" in spec:
        return Polyhedron(cell, spec["faces"])
    if "sphere" in spec:
        return Sphere(spec["sphere"])
    return Cylinder(cell, spec["cylinder"], spec.get("axis"), spec.get("height"))


def transmission(shape, mu, u, d, accuracy=1e-3):
    """A = <exp(-mu (way in + way out))> over the crystal, mu in 1/mm. The points are made
    finer until a sample of the reflections agrees within `accuracy`."""
    def average(n, u, d):
        X, w = shape.points(n)
        if kernels.loops is not None:
            out = np.empty(len(u))
            kernels.loops.transmission(*shape.surface(), float(mu), *(
                np.ascontiguousarray(v, float) for v in (X, w, u, d)), out)
            return out
        out, step = np.empty(len(u)), max(1, int(4e6 // len(X)))
        for k in range(0, len(u), step):
            s = slice(k, k + step)
            out[s] = np.exp(-mu * (shape.way_out(X, u[s]) + shape.way_out(X, d[s]))) @ w
        return out
    few = np.unique(np.linspace(0, len(u) - 1, 100).astype(int))
    last = average(3, u[few], d[few])
    for n in range(5, 34, 2):
        now = average(n, u[few], d[few])
        if abs(now / last - 1).max() < accuracy:
            return average(n, u, d)
        last = now
    raise ValueError("scaling: the crystal absorbs so strongly that its transmission cannot be "
                     "integrated")


@lru_cache(None)
def attenuation_table(symbol):
    """(energy in keV, mass attenuation in cm2/g) of an element; an absorption edge is two rows
    of one energy."""
    import gemmi
    z = gemmi.Element(symbol).atomic_number
    with np.load(Path(__file__).with_name("attenuation.npz")) as table:
        end, energy, mu = (table[k] for k in ("end", "energy", "mu"))
    if not 0 < z < len(end):
        raise ValueError(f"no absorption coefficient is known for '{symbol}': give 'mu'")
    own = slice(int(end[z - 1]), int(end[z]))
    return energy[own].astype(float), mu[own].astype(float)


def absorption_coefficient(contents, volume, wavelength):
    """mu in 1/mm for X-rays, of {element: number in the cell}; volume in A^3."""
    import gemmi
    total = 0.0
    keV = 12.398419843 / wavelength
    for name, n in contents.items():
        element = gemmi.Element(re.match("[A-Za-z]*", str(name)).group(0).capitalize())
        energy, mu = attenuation_table(element.name)
        if not energy[0] <= keV <= energy[-1]:
            raise ValueError(f"no absorption coefficients are known at {wavelength} A: give 'mu'")
        total += n * element.weight * np.exp(np.interp(np.log(keV), np.log(energy), np.log(mu)))
    return total / (volume * 0.602214076) / 10


# What equivalents tell ------------------------------------------------------------------
def harmonics(v, even, odd):
    """Real spherical harmonics of the even orders 2 ... even and the odd ones 1 ... odd."""
    theta, phi = np.arccos(np.clip(v[:, 2], -1, 1)), np.arctan2(v[:, 1], v[:, 0])
    out = []
    for n in sorted([*range(2, even + 1, 2), *range(1, odd + 1, 2)]):
        for m in range(n + 1):
            Y = sph_harm_y(n, m, theta, phi) * np.sqrt(4 * np.pi)
            out += [Y.real] if m == 0 else [Y.real * 2**.5, Y.imag * 2**.5]
    return np.array(out).T if out else np.zeros((len(v), 0))


class Knots:
    """Straight lines between scales every `width` frames of each run."""

    def __init__(self, run, frame, width):
        self.runs, self.places = np.unique(run), []
        for r in self.runs:
            f = frame[run == r] if frame is not None else np.zeros(1)
            n = max(int(round((f.max() - f.min()) / width)), 1) if np.ptp(f) and width else 0
            self.places.append(np.linspace(f.min(), f.max(), n + 1))
        self.first = np.cumsum([0] + [len(p) for p in self.places])

    def matrix(self, run, frame):
        rows, cols, values = [], [], []
        for k, r in enumerate(self.runs):
            at, p = np.flatnonzero(run == r), self.places[k]
            if len(p) == 1:
                rows += [at]
                cols += [np.full(len(at), self.first[k])]
                values += [np.ones(len(at))]
                continue
            t = (frame[at] - p[0]) / (p[1] - p[0])
            low = np.clip(t.astype(int), 0, len(p) - 2)
            for j, w in (0, 1 - (t - low)), (1, t - low):
                rows += [at]
                cols += [self.first[k] + low + j]
                values += [w]
        return sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                                 (len(run), self.first[-1]))

    def springs(self):
        """Rows that hold neighbours alike."""
        out = []
        for k, p in enumerate(self.places):
            for j in range(len(p) - 1):
                row = np.zeros(self.first[-1])
                row[self.first[k] + j:self.first[k] + j + 2] = -1, 1
                out.append(row)
        return np.array(out).reshape(len(out), self.first[-1])


def agreement(I, group):
    """R_int, R_meas (that does not depend on how often each was measured), and the number of
    reflections in it."""
    count = np.bincount(group)
    mean = np.bincount(group, I) / count
    many = count[group] > 1
    away = abs(I - mean[group])[many]
    total = abs(I[many]).sum()
    n = count[group][many]
    return away.sum() / total, (away * np.sqrt(n / (n - 1))).sum() / total, int(many.sum())


def error_model(I, sigma, group):
    """K and g of sigma'^2 = K^2 (sigma^2 + (g <I>)^2) that make the scatter of the equivalents
    what sigma' says, by maximum likelihood."""
    count = np.bincount(group)
    mean = np.maximum(np.bincount(group, I) / count, 0)[group]
    many = count[group] > 1
    if many.sum() < 20:
        raise ValueError("too few equivalents for a model of the errors")
    n = count[group][many]
    r2 = (I - mean)[many]**2 * n / (n - 1)
    r2 = np.minimum(r2, 36 * (sigma[many]**2 + (.05 * mean[many])**2))         # single blunders
    s2, m2, w = sigma[many]**2, mean[many]**2, (n - 1) / n

    def loss(p):
        v = np.exp(2 * p[0]) * (s2 + np.exp(2 * p[1]) * m2)
        return (w * (r2 / v + np.log(v))).sum() / w.sum()
    start = min(((loss((k, g)), (k, g)) for k in (-.5, 0, .5) for g in (-5, -3.5, -2.5)))[1]
    p = minimize(loss, start, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9}).x
    K, g = np.exp(p)
    return float(K), float(g if g > 1e-4 else 0.0)


@dataclass
class Scaled:
    refl: Reflections             # corrected, with the new sigma
    rows: np.ndarray              # which of the measured ones these are
    factor: np.ndarray            # by what each was divided
    absorption: np.ndarray | None        # of the crystal's shape alone
    surface: np.ndarray | None           # of the harmonics alone
    frames: np.ndarray            # of the frames alone
    before: tuple                 # agreement() as measured, with the shape, and at the end
    shaped: tuple | None
    after: tuple
    errors: tuple | None
    rejected: int
    knots: Knots
    scales: np.ndarray            # at the knots; a row for each part of a twin that has its own
    group: np.ndarray             # which are equivalent


def portions(refl, I, group, friedel=True):
    """(spots, parts of the crystal): how much of each spot of a twin comes from each part, as the
    spots of one part alone tell for the reflections in it."""
    made = refl.components
    n, part = made.domain.max(), made.domain - 1
    kind = np.unique(group.representative(made.H, friedel), axis=0, return_inverse=True)[1].ravel()
    alone = np.bincount(made.spot, minlength=len(refl))[made.spot] == 1
    at, value = kind * n + part, I[made.spot]
    count = np.bincount(at[alone], minlength=n * (kind.max() + 1)).reshape(-1, n)
    total = np.bincount(at[alone], value[alone], minlength=count.size).reshape(-1, n)
    mean = total / np.maximum(count, 1)
    size = np.ones(n)
    for k in range(1, n):
        both = (count[:, 0] > 0) & (count[:, k] > 0)
        a, b = mean[both, 0].sum(), mean[both, k].sum()
        size[k] = b / a if a > 0 and b > 0 else 1.0
    times = count @ size
    typical = value[alone].sum() / max(times.sum(), 1e-300) if alone.any() else 1.0
    known = np.where(times > 0, total.sum(1) / np.maximum(times, 1e-300), typical)
    share = np.zeros((len(refl), n))
    # none is taken for nothing at all: what is divided by it may be weak
    np.add.at(share, (made.spot, part), size[part] * np.maximum(known, 1e-3 * abs(typical))[kind])
    return share / share.sum(1, keepdims=True)


def scale(raw, group, friedel=True, order=None, width=None, shape=None, mu=None, errors=True,
          reject=None, cycles=30, only=None, parts=False):
    """Correct intensities. `order` (even, odd) of the harmonics, `width` in frames between the
    scales (None: one for each run), `shape` with `mu` the crystal, `parts`: scales of its own for
    each part of a twin. The corrections come from the reflections `only`, if given."""
    refl = raw.refl
    order = tuple(order) if order else (0, 0)
    if max(order) and raw.source is None or shape is not None and raw.source is None:
        raise ValueError("scaling: the file does not give the directions of the beams")
    if width and raw.frame is None:
        raise ValueError("scaling: the file does not number the frames")
    equal = classes(refl, group, friedel)
    before = agreement(refl.I, equal)
    A = transmission(shape, mu, raw.source, raw.beam) if shape is not None else np.ones(len(refl))
    I, sigma = refl.I / A, refl.sigma / A
    shaped = agreement(I, equal) if shape is not None else None

    knots = Knots(raw.run, raw.frame, width)
    curve = knots.matrix(raw.run, raw.frame)
    share = portions(refl, I, group, friedel) if parts and refl.components is not None else \
        np.ones((len(refl), 1))
    several = share.shape[1]
    F = sparse.hstack([sparse.diags(w) @ curve for w in share.T]).tocsr()
    Y = harmonics(raw.source, *order) + harmonics(raw.beam, *order) if max(order) else \
        np.zeros((len(refl), 0))
    own = Y.mean(0) if Y.size else np.zeros(0)
    n = F.shape[1] + Y.shape[1]
    if Y.size and n < 200:                              # mostly full: faster as such
        D = np.hstack([F.toarray(), Y - own])
    else:
        D = sparse.hstack([F, sparse.csr_matrix(Y - own)]).tocsr()
    chain = np.kron(np.eye(several), knots.springs())
    springs = np.zeros((len(chain) + Y.shape[1], n))
    springs[:len(chain), :F.shape[1]] = chain / STIFF_FRAMES
    springs[len(chain):, F.shape[1]:] = np.eye(Y.shape[1]) / STIFF_HARMONICS
    hold = springs.T @ springs + 1e-4 * np.eye(n)

    use = (np.bincount(equal)[equal] > 1) & (I > 3 * sigma)
    if only is not None:
        use &= only
    p = np.zeros(n)
    if n > 1 and use.sum() > 2 * n:
        Du, Iu, su, eq = D[use], I[use], sigma[use], np.unique(equal[use], return_inverse=True)[1]
        total = sparse.csr_matrix((np.ones(len(eq)), (eq, np.arange(len(eq)))))
        soft = np.ones(len(eq))
        for _ in range(cycles):
            g = np.exp(Du @ p)
            w = soft / (su**2 + (.03 * Iu)**2)
            S = total @ (w * g * g)
            J = (total @ (w * g * Iu) / S)[eq]
            r = (Iu - g * J) / np.sqrt(su**2 + (.03 * Iu)**2)
            soft = 1 / (1 + (r / 4)**2)**2                       # blunders count little
            w = soft / (su**2 + (.03 * Iu)**2)
            v = w * (g * J)**2
            V = total @ v
            mean = sparse.diags(1 / np.maximum(V, 1e-300)) @ (total @ sparse.diags(v) @ Du)
            N = Du.T @ (sparse.diags(v) @ Du) - mean.T @ (sparse.diags(V) @ mean)
            N = N.toarray() if sparse.issparse(N) else N
            e = w * g * J * (Iu - g * J)
            b = Du.T @ e - mean.T @ (total @ e)
            step = np.linalg.solve(N + hold, b - hold @ p)
            step *= min(1, 1 / max(abs(Du @ step).max(), 1e-12))
            p += step
            if abs(Du @ step).max() < 1e-4:
                break
        # what equivalents do not tell stays as it was: the mean of each part
        weight = share[use] * ((Iu / su)**2)[:, None]
        for k in range(several):
            own_knots = slice(k * curve.shape[1], (k + 1) * curve.shape[1])
            p[own_knots] -= np.average(curve[use] @ p[own_knots] + Du[:, F.shape[1]:] @ p[F.shape[1]:],
                                       weights=weight[:, k])
    elif n > 1:
        raise ValueError("scaling: too few equivalent reflections for these corrections")
    scales = p[:F.shape[1]].reshape(several, -1)
    frames = (share * np.exp(curve @ scales.T)).sum(1)
    surface = np.exp((Y - own) @ p[F.shape[1]:]) if Y.size else None
    factor = A * frames * (surface if surface is not None else 1)
    I, sigma = refl.I / factor, refl.sigma / factor
    model = error_model(I, sigma, equal) if errors else None
    if model:
        mean = np.maximum(np.bincount(equal, I) / np.bincount(equal), 0)[equal]
        sigma = model[0] * np.sqrt(sigma**2 + (model[1] * mean)**2)
    keep = np.ones(len(I), bool)
    if reject:
        for _ in range(5):                       # the worst of each group, then again
            w = keep / sigma**2
            W, count = np.bincount(equal, w), np.bincount(equal, keep)
            others = W[equal] - w
            mean = (np.bincount(equal, w * I)[equal] - w * I) / np.where(others > 0, others, 1)
            away = abs(I - mean) / np.sqrt(sigma**2 + 1 / np.where(others > 0, others, np.inf))
            away[~keep | (count[equal] < 3)] = 0
            worst = np.zeros(len(count))
            np.maximum.at(worst, equal, away)
            out = (away > reject) & (away == worst[equal])
            if not out.any():
                break
            keep &= ~out
    equal = np.unique(equal[keep], return_inverse=True)[1]
    after = agreement(I[keep], equal)
    new = replace(refl, I=I, sigma=sigma)[keep]
    return Scaled(new, np.flatnonzero(keep), factor[keep], A[keep] if shape is not None else None,
                  surface[keep] if surface is not None else None, frames[keep], before, shaped, after,
                  model, int((~keep).sum()), knots, np.exp(scales), equal)


ORDERS = (0, 0), (2, 1), (4, 1), (4, 3), (6, 3), (8, 5)


def choose(raw, group, friedel=True, shape=None, mu=None, orders=None, widths=None, seed=0,
           parts=None):
    """(order, width, parts) of `scale` that equivalents call for: half of the groups give the
    corrections and the other half tell what they are worth. The simplest is taken that comes
    within 2 % of the best."""
    equal = classes(raw.refl, group, friedel)
    n = equal.max() + 1
    half = np.random.default_rng(seed).permutation(n) % 2 == 0
    if orders is None:
        orders = ORDERS if raw.source is not None else ORDERS[:1]
    if widths is None:
        widths = [None]
        if raw.frame is not None:
            longest = max(np.ptp(raw.frame[raw.run == r]) for r in np.unique(raw.run))
            widths += [w for w in (longest / 4, longest / 12) if w >= 1]
    strong = raw.refl.I > 3 * raw.refl.sigma

    def worth(order, width, parts):
        out = []
        for side in (half, ~half):
            only = side[equal]
            try:
                factor = scale(raw, group, friedel, order, width, shape, mu, False,
                               only=only, parts=parts).factor
            except ValueError:                          # too few reflections for so many
                return np.inf
            rest = ~only & strong
            out.append(agreement((raw.refl.I / factor)[rest],
                                 np.unique(equal[rest], return_inverse=True)[1])[1])
        return np.mean(out)
    if parts is None:
        parts = [False, True] if raw.refl.components is not None else [False]
    best = None
    for width in widths:                                # rising numbers of parameters
        for apart in np.atleast_1d(parts):
            for order in orders:
                value = worth(order, width, bool(apart))
                if best is None or value < .98 * best[0]:
                    best = value, order, width, bool(apart)
    return best[1:]


def halves(I, group, seed=0):
    """The correlation of the means of two random halves of the equivalents (CC1/2)."""
    count = np.bincount(group)
    many = count[group] > 1
    if len(np.unique(group[many])) < 3:
        return np.nan
    g, v = group[many], I[many]
    mixed = np.lexsort((np.random.default_rng(seed).random(len(g)), g))
    g, v = g[mixed], v[mixed]
    first = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    side = (np.arange(len(g)) - np.repeat(first, np.diff(np.r_[first, len(g)]))) % 2
    means = [np.bincount(g[side == s], v[side == s], len(count)) /
             np.maximum(np.bincount(g[side == s], minlength=len(count)), 1) for s in (0, 1)]
    there = np.unique(g)
    return float(np.corrcoef(means[0][there], means[1][there])[0, 1])


def statistics(refl, group, st, friedel=True, shells=8):
    """Lines of a table: how much was measured and how well equivalents agree, by shells of d with
    the same number of reflections possible, by the order of the satellites and, of a twin, for
    the spots of each part alone. `group` numbers the equivalents."""
    made = refl.components
    H = refl.H if made is None else made.H
    spot = np.arange(len(refl)) if made is None else made.spot
    H = np.rint(H).astype(int)
    orders = abs(H[:, 3:]).max(axis=1) if H.shape[1] > 3 else np.zeros(len(H), int)
    stol = st.cell.stol(st.group.scattering(H))
    every, full = None, None
    if not st.absent(H).all():
        try:
            wanted = np.unique(abs(H[:, 3:]), axis=0)
            every = generate(st, stol.max() * (1 + 1e-6), friedel=friedel, **(
                {"satellites": np.unique(H[:, 3:], axis=0)} if H.shape[1] > 3 and len(wanted) else {}))
            full = st.cell.stol(st.group.scattering(every)), \
                abs(every[:, 3:]).max(axis=1) if H.shape[1] > 3 else np.zeros(len(every), int)
        except ValueError:                              # a very large cell: too many to list
            every = None
    unique = st.group.representative(H, friedel)
    lines = ["  d (A)            measured  different  complete  I/sigma   R_int  R_meas  CC1/2"]

    def row(name, some, possible=None):
        """Of the components `some`; the spots that have one of them."""
        rows = np.unique(spot[some])
        if not len(rows):
            return
        g = np.unique(group[rows], return_inverse=True)[1]
        n = len(np.unique(unique[some & ~st.absent(H)], axis=0))
        R = agreement(refl.I[rows], g) if np.bincount(g).max() > 1 else (np.nan,) * 3
        share = f"{100 * min(n / possible, 1):7.1f} %" if possible else " " * 9
        numbers = "".join(" " * 8 if not np.isfinite(v) else f"{v:8.3f}" for v in (
            *R[:2], halves(refl.I[rows], g)))
        lines.append(f"  {name:15s} {len(rows):9d} {n:10d} {share} "
                     f"{(refl.I[rows] / refl.sigma[rows]).mean():8.1f}{numbers}")
    edges = np.quantile(full[0], np.linspace(0, 1, shells + 1)) if every is not None and \
        len(every) >= 20 * shells else np.array([0, stol.max()])
    if len(edges) > 2:
        edges[0], edges[-1] = 0, edges[-1] * (1 + 1e-6)
        for a, b in zip(edges, edges[1:]):
            inside = (stol > a) & (stol <= b)
            row((f"{1 / (2 * a):.3f}" if a else "inf") + f" to {1 / (2 * b):.3f}", inside,
                ((full[0] > a) & (full[0] <= b)).sum())
    if orders.any():
        for m in np.unique(orders):
            row("main" if not m else f"order {m}", orders == m,
                (full[1] == m).sum() if every is not None else None)
    if made is not None:
        alone = np.bincount(spot, minlength=len(refl))[spot] == 1
        for k in range(1, made.domain.max() + 1):
            row(f"domain {k} alone", alone & (made.domain == k))
        row("overlapped", ~alone)
    row("all", np.ones(len(H), bool), len(every) if every is not None else None)
    return lines


def run(project):
    """(Scaled, lines for the reader, the new reflections' format) from a project's `scaling`."""
    spec = project.doc.get("scaling")
    if not isinstance(spec, dict) or "file" not in spec:
        raise ValueError("the project has no 'scaling' block with a 'file'")
    if set(spec) - SCALING:
        raise ValueError(f"scaling: unknown key(s) {', '.join(sorted(set(spec) - SCALING))} "
                         f"(known: {', '.join(sorted(SCALING))})")
    st = project.structure
    if st.subsystems or st.group.commensurate or st.radiation == "electron":
        raise ValueError("scaling: not for composite crystals, commensurate ones (leave out "
                         "'commensurate' while scaling) or electrons")
    order = spec.get("harmonics")
    if order is not None:
        order = [order, 0] if isinstance(order, int) and not isinstance(order, bool) else order
        if not isinstance(order, (list, tuple)) or len(order) != 2 or not all(
                isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 12 for v in order):
            raise ValueError("scaling.harmonics: the highest even and the highest odd order, such as "
                             "[4, 1]")
    width, reject = spec.get("frames"), spec.get("reject")
    for key, value, least in ("frames", width, 0), ("reject", reject, 3), ("mu", spec.get("mu"), 0):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or value < least or value == 0 and key != "frames"):
            raise ValueError(f"scaling.{key}: a number above {least}")
    wavelength = spec.get("wavelength") or st.wavelength
    d = st.group.d if st.group.modulated else 0
    raw, dropped = read_raw(project.folder, spec, st.cell, st.q if d else None, 3 + d, wavelength)
    made, parts = raw.refl.components, spec.get("parts")
    if parts is not None and (not isinstance(parts, bool) or made is None):
        raise ValueError("scaling.parts: true or false, for a twin whose spots say which part they "
                         "belong to")
    lines = [f"{len(raw.refl)} reflections in {len(np.unique(raw.run))} runs"
             + (f", of {made.domain.max()} domains" if made is not None else "")
             + (f"; {dropped} without a sigma or a direction left out" if dropped else "")]
    shape = mu = None
    if spec.get("crystal"):
        shape, mu = body(st.cell, spec["crystal"]), spec.get("mu")
        if mu is None:
            if st.radiation != "xray" or not wavelength:
                raise ValueError("scaling: 'mu', the absorption coefficient in 1/mm, is needed")
            contents = spec.get("contents")
            if contents is None:
                contents = {}
                for i, atom in enumerate(st.atoms):
                    contents[atom.element] = contents.get(atom.element, 0) \
                        + atom.occ * atom.count * st.multiplicity(i)
            if not contents:
                raise ValueError("scaling: 'mu', or the 'contents' of the cell, such as {Na: 8, "
                                 "Cl: 8}")
            mu = absorption_coefficient(contents, st.cell.volume, wavelength)
        lines.append(f"mu {mu:.4g} 1/mm" + (f", crystal {shape.volume:.3g} mm^3"
                                            if np.isfinite(shape.volume) else ""))
        if shape.idle:
            lines.append("faces that do not reach the crystal: "
                         + ", ".join(str(k + 1) for k in shape.idle))
    elif spec.get("mu") or spec.get("contents"):
        if spec.get("mu") is None and (st.radiation != "xray" or not wavelength):
            raise ValueError("scaling: 'mu', the absorption coefficient in 1/mm, is needed")
        value = spec.get("mu") or absorption_coefficient(spec["contents"], st.cell.volume,
                                                         wavelength)
        if raw.source is not None:
            thick = np.degrees(np.arccos(np.clip((raw.source * raw.beam).sum(axis=1), -1, 1)))
            low, high = (transmission(Sphere(.05), value, raw.source[[k]], raw.beam[[k]])[0]
                         for k in (np.argmin(thick), np.argmax(thick)))
            lines.append(f"mu {value:.4g} 1/mm, but no 'crystal': a sphere of 0.05 mm would let "
                         f"through {low:.3f} at one end of the angles and {high:.3f} at the other, "
                         "which equivalents cannot show and which goes into U; give the size, such "
                         "as crystal: {sphere: 0.05}")
        else:
            lines.append(f"mu {value:.4g} 1/mm is not used: there is no 'crystal'")
    if order is None or width is None or parts is None and made is not None:
        order, width, parts = choose(raw, st.group, spec.get("friedel", True), shape, mu,
                                     None if order is None else [order],
                                     None if width is None else [width or None], parts=parts)
        lines.append("corrections chosen: harmonics [{}, {}], ".format(*order) + (
            "one scale for each run" if width is None else f"a scale every {width:.3g} frames")
                     + (", for each part of the twin" if parts else ""))
    out = scale(raw, st.group, spec.get("friedel", True), order, width or None, shape, mu,
                spec.get("errors", True), reject, parts=bool(parts))

    def told(name, a):
        lines.append(f"{name:32s} R_int {a[0]:.4f}  R_meas {a[1]:.4f}  ({a[2]} reflections with "
                     "equivalents)")
    told("as measured", out.before)
    if out.shaped:
        told("absorption by the crystal's shape", out.shaped)
        lines.append(f"  transmission {out.absorption.min():.4f} to {out.absorption.max():.4f}")
    told("at the end", out.after)
    lines.append(f"  scales of the frames {out.frames.min():.4f} to {out.frames.max():.4f}")
    if out.surface is not None:
        lines.append(f"  empirical transmission {out.surface.min() / out.surface.max():.4f} to 1")
    if out.errors:
        lines.append("  errors: sigma'^2 = {0:.3f}^2 (sigma^2 + ({1:.4f} <I>)^2)".format(*out.errors))
    if out.rejected:
        lines.append(f"  {out.rejected} reflections rejected")
    lines += statistics(out.refl, out.group, st, spec.get("friedel", True))
    return out, raw, lines, "hklmnp"[:3 + d] + ("5" if raw.refl.components is not None else "")
