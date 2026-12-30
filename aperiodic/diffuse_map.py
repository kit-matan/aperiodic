"""Maps of reciprocal space on a regular grid: read, averaged by symmetry, freed of Bragg peaks and
transformed into the three-dimensional difference pair distribution function

    P(r) = sum over h of I(h) cos(2 pi h.r) dV,

in e^2/A^3 or fm^2/A^3 for a unit cell (T. Weber, A. Simonov, Z. Krist. 227 (2012) 238). Where it is
positive, more scattering power than in the average structure is found at the ends of r."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

EDGE = 1e-6


@dataclass
class Grid:
    """Values at the points origin + i step along h, k and l; NaN where nothing was measured."""
    origin: np.ndarray
    step: np.ndarray
    values: np.ndarray
    sigma: np.ndarray = None
    cell: tuple = None

    def __post_init__(self):
        self.origin, self.step = np.asarray(self.origin, float), np.asarray(self.step, float)
        self.values = np.asarray(self.values, float)
        if self.values.ndim != 3 or self.origin.shape != (3,) or self.step.shape != (3,):
            raise ValueError("a map needs three axes")
        if (self.step <= 0).any():
            raise ValueError("the steps of a map must be positive")
        if self.sigma is not None:
            self.sigma = np.asarray(self.sigma, float)
            if self.sigma.shape != self.values.shape:
                raise ValueError("the errors of a map have another shape than its values")

    @property
    def shape(self):
        return self.values.shape

    def axes(self):
        return [self.origin[k] + self.step[k] * np.arange(self.shape[k]) for k in range(3)]

    def points(self):
        return np.stack(np.meshgrid(*self.axes(), indexing="ij"), -1).reshape(-1, 3)

    def like(self, values, sigma=None):
        return Grid(self.origin, self.step, np.reshape(values, self.shape), sigma, self.cell)

    def whole(self):
        """The distance, in steps, of every point from the nearest h k l of whole numbers."""
        off = [np.abs(a - np.round(a)) for a in self.axes()]
        return np.stack(np.meshgrid(*off, indexing="ij"), -1)


def regular(axis, name):
    """First point and step of an axis."""
    axis = np.asarray(axis, float).ravel()
    if len(axis) < 2:
        return axis[0], 1.0
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    if step <= 0 or abs(np.diff(axis) - step).max() > 0.01 * abs(step):
        raise ValueError(f"the points along {name} are not evenly spaced and rising")
    return axis[0], step


def _text(value):
    value = value[()] if hasattr(value, "shape") else value
    value = np.ravel(value)[0] if np.ndim(value) else value
    return value.decode() if isinstance(value, bytes) else str(value)


def _hdf5(path):
    try:
        import h5py
    except ImportError:
        raise ValueError(f"{path}: HDF5 needs h5py: pip install h5py") from None
    with h5py.File(path, "r") as f:
        if "data" in f and "lower_limits" in f and "step_sizes" in f:        # as Yell has them
            if "is_direct" in f and bool(np.ravel(f["is_direct"][()])[0]):
                raise ValueError(f"{path}: a map of direct space, not of reciprocal space")
            cell = tuple(np.ravel(f["unit_cell"][()])) if "unit_cell" in f else None
            sigma = f["sigma"][()] if "sigma" in f else None
            return Grid(np.ravel(f["lower_limits"][()]), np.ravel(f["step_sizes"][()]), f["data"][()],
                        sigma, cell)
        found = []

        def look(name, group):
            if isinstance(group, h5py.Group) and "signal" in group.attrs and "axes" in group.attrs:
                found.append(group)
        look("/", f)
        f.visititems(look)
        for group in found:                                                  # NeXus
            signal = group[_text(group.attrs["signal"])]
            axes = [_text(a) for a in np.ravel(group.attrs["axes"])]
            if len(axes) == 1:
                axes = [a for a in axes[0].replace(":", ",").strip("[]").split(",") if a]
            if signal.ndim != 3 or len(axes) != 3:
                continue
            values, places = signal[()], []
            for k, name in enumerate(axes):
                a = np.ravel(group[name][()]).astype(float)
                if len(a) == values.shape[k] + 1:                            # edges of bins
                    a = (a[1:] + a[:-1]) / 2
                if len(a) != values.shape[k]:
                    raise ValueError(f"{path}: axis {name} has {len(a)} points for "
                                     f"{values.shape[k]} values")
                places.append(a)
            order = _order(axes)
            sigma = None
            for name in (_text(group.attrs["signal"]) + "_errors", "errors"):
                if name in group:
                    sigma = group[name][()].transpose(order)
            start = [regular(places[k], axes[k]) for k in order]
            return Grid([s[0] for s in start], [s[1] for s in start], values.transpose(order), sigma)
    raise ValueError(f"{path}: no map in it. Known are data, lower_limits and step_sizes as in Yell, "
                     "and NXdata of NeXus with three axes")


def _order(names):
    """Which axis is h, which k, which l: by their names, if these say it."""
    first = [n.lower().replace("q", "")[:1] for n in names]
    if sorted(first) == ["h", "k", "l"]:
        return [first.index(c) for c in "hkl"]
    return [0, 1, 2]


def read_map(path):
    """A map from HDF5 (Yell, NeXus), .npz (h, k, l, data, sigma) or columns h k l I (sigma)."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path}: no such file")
    kind = path.suffix.lower()
    if kind in (".h5", ".hdf5", ".nxs", ".hdf", ".nx5"):
        return _hdf5(path)
    if kind == ".npz":
        with np.load(path, allow_pickle=False) as z:
            missing = {"h", "k", "l", "data"} - set(z.files)
            if missing:
                raise ValueError(f"{path}: needs arrays h, k, l and data; missing: "
                                 f"{', '.join(sorted(missing))}")
            start = [regular(z[a], a) for a in "hkl"]
            data = z["data"]
            if data.shape != tuple(len(np.ravel(z[a])) for a in "hkl"):
                raise ValueError(f"{path}: data has the shape {data.shape}, not that of h, k and l")
            return Grid([s[0] for s in start], [s[1] for s in start], data,
                        z["sigma"] if "sigma" in z.files else None)
    try:
        rows = np.loadtxt(path, comments=("#", "!"), delimiter="," if kind == ".csv" else None, ndmin=2)
    except ValueError as e:
        raise ValueError(f"{path}: not columns of numbers h k l I (sigma): {e}") from None
    if rows.shape[1] not in (4, 5):
        raise ValueError(f"{path}: needs 4 or 5 columns, h k l I (sigma)")
    axes = [np.unique(np.round(rows[:, k], 6)) for k in range(3)]
    start = [regular(a, n) for a, n in zip(axes, "hkl")]
    shape = tuple(len(a) for a in axes)
    at = tuple(np.searchsorted(a, np.round(rows[:, k], 6)) for k, a in enumerate(axes))
    values = np.full(shape, np.nan)
    values[at] = rows[:, 3]
    sigma = None
    if rows.shape[1] == 5:
        sigma = np.full(shape, np.nan)
        sigma[at] = rows[:, 4]
    return Grid([s[0] for s in start], [s[1] for s in start], values, sigma)


def write_map(path, grid):
    """As .npz, or .h5 with the names that Yell uses."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        h, k, l = grid.axes()
        more = {} if grid.sigma is None else {"sigma": grid.sigma.astype(np.float32)}
        np.savez_compressed(path, h=h, k=k, l=l, data=grid.values.astype(np.float32), **more)
        return
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"{path}: maps of reciprocal space are written as .npz or .h5")
    import h5py
    with h5py.File(path, "w") as f:
        f["data"], f["lower_limits"], f["step_sizes"] = grid.values, grid.origin, grid.step
        f["is_direct"] = 0
        f.attrs["filetype"] = "Yell 1.0"
        if grid.cell is not None:
            f["unit_cell"] = np.array(grid.cell, float)
        if grid.sigma is not None:
            f["sigma"] = grid.sigma


# Symmetry -------------------------------------------------------------------------------------
def averaged(grid, group, friedel=True):
    """The mean over the Laue group, laid on the same grid. Points whose images are off the grid keep
    what they have. Also the internal R: the mean deviation of images from their mean."""
    from scipy.ndimage import map_coordinates
    rotations = group.laue_rotations(friedel)
    points, shape = grid.points(), grid.shape
    known = np.isfinite(grid.values)
    v = np.where(known, grid.values, 0.0)
    var = np.where(known, grid.sigma, 0.0) ** 2 if grid.sigma is not None else None
    total, count, square = (np.zeros(len(points)) for _ in range(3))
    errors, same = np.zeros(len(points)), np.zeros(len(points))
    seen = set()
    for R in rotations:
        R = np.asarray(R)[:3, :3]
        if tuple(R.ravel()) in seen:
            continue
        seen.add(tuple(R.ravel()))
        at = ((points @ R - grid.origin) / grid.step).T
        same += abs(points @ R - points).max(1) < 1e-6       # on a symmetry element: no news
        near = np.round(at)
        if abs(at - near).max() < 1e-3:                      # grid on grid
            near = near.astype(int)
            inside = np.all((near >= 0) & (near < np.array(shape)[:, None]), axis=0)
            weight, value, error = (np.zeros(len(points)) for _ in range(3))
            some = tuple(near[:, inside])
            weight[inside], value[inside] = known[some], v[some]
            if var is not None:
                error[inside] = var[some]
        else:
            share = map_coordinates(known.astype(float), at, order=1, cval=0.0)
            weight = (share > 0.999).astype(float)
            value = map_coordinates(v, at, order=1, cval=0.0) * weight
            error = map_coordinates(var, at, order=1, cval=0.0) * weight if var is not None else 0
        total += value
        square += value ** 2
        count += weight
        errors += error
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
        sigma = np.where(count > 0, np.sqrt(errors * same) / count, np.nan) if var is not None else None
        spread = np.sqrt(np.maximum(square - count * mean ** 2, 0))
    several = count > 1.5
    r = float(np.sqrt((spread[several] ** 2).sum() / max(square[several].sum(), 1e-30))) \
        if several.any() else 0.0
    return grid.like(mean, None if sigma is None else sigma.reshape(shape)), r


# Bragg peaks ----------------------------------------------------------------------------------
def near_bragg(grid, radius, centring=None):
    """The points within `radius` (one number or three, in h, k, l) of whole numbers. `centring`: a
    function that says which of these h k l can have a peak."""
    radius = np.broadcast_to(np.asarray(radius, float), 3)
    if (radius <= 0).any() or (radius >= 0.5).any():
        raise ValueError("the radius round Bragg peaks is between 0 and 0.5, in units of h, k and l")
    near = np.sum((grid.whole() / (radius + EDGE)) ** 2, axis=-1) <= 1
    if centring is not None:
        H = np.round(grid.points()[near.ravel()]).astype(int)
        near[near] = centring(H)
    return near


def filled(grid, holes, reach=1.5):
    """The map with its holes, and points without a value, filled from what is round them: means with
    Gaussian weights, wider and wider until something is met."""
    from scipy.ndimage import gaussian_filter
    known = np.isfinite(grid.values) & ~holes
    if not known.any():
        raise ValueError("nothing is left of the map")
    out, left = np.where(known, grid.values, 0.0), holes | ~np.isfinite(grid.values)
    v, w, width = out.copy(), known.astype(float), reach
    while left.any():
        a, b = (gaussian_filter(m, width, mode="constant") for m in (v, w))
        good = left & (b > 0.02)
        out[good] = a[good] / b[good]
        left &= ~good
        width *= 1.7
        if width > 4 * max(grid.shape):
            out[left] = v[known].mean()
            break
    return grid.like(out)


# The transform --------------------------------------------------------------------------------
@dataclass
class PairMap:
    """P at u, v, w in units of the cell, the origin in the middle."""
    u: list                          # three axes
    values: np.ndarray
    unit: str = ""

    def at(self, points):
        """Values at vectors in units of the cell, by cubic interpolation."""
        from scipy.ndimage import map_coordinates
        points = np.atleast_2d(points)
        steps = [a[1] - a[0] if len(a) > 1 else 1.0 for a in self.u]
        at = [(points[:, k] - self.u[k][0]) / steps[k] for k in range(3)]
        return map_coordinates(self.values, at, order=3, mode="constant", cval=np.nan)


def window(grid, kind="gauss"):
    """Weights that bring the map to zero at its ends: none, gauss (0.1 at the ends) or hann."""
    if kind in (None, "none"):
        return np.ones(grid.shape)
    top = [max(abs(a[0]), abs(a[-1])) + EDGE for a in grid.axes()]
    x = [a / t for a, t in zip(grid.axes(), top)]
    if kind == "gauss":
        w = [np.exp(-np.log(10) * v ** 2) for v in x]
    elif kind == "hann":
        w = [np.cos(np.pi / 2 * v) ** 2 for v in x]
    else:
        raise ValueError(f"window '{kind}': known are none, gauss and hann")
    return w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]


def transform(grid, volume, weights=None, finer=1, reach=None):
    """The three-dimensional pair function of a map without gaps. `volume` of the unit cell, in A^3;
    `finer`: so many times more points; `reach`: the largest u, v, w wanted."""
    if not np.isfinite(grid.values).all():
        raise ValueError("a map with gaps cannot be transformed: fill them first")
    y = grid.values if weights is None else grid.values * weights
    out, axes = y.astype(complex), []
    for k in range(3):
        n, d, o = grid.shape[k], grid.step[k], grid.origin[k]
        if n == 1:                                   # one layer: the sum along the third direction
            axes.append(np.zeros(1))
            continue
        half = 0.5 / d                               # beyond it the map repeats itself
        top = min(half, reach) if reach else half
        fine = 1 / (n * d * finer)
        m = int(np.floor(top / fine + 1e-9))
        u = np.arange(-m, m + 1) * fine
        phase = np.exp(2j * np.pi * np.outer(u, o + d * np.arange(n)))
        out = np.moveaxis(np.tensordot(phase, np.moveaxis(out, k, 0), axes=1), 0, k) * d
        axes.append(u)
    return PairMap(axes, out.real / volume)
