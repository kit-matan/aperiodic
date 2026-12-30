"""New data from several measurements: sums, averages and differences of patterns and of images,
and how evenly the pixels of a detector answer."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import chdtri

from .area import Detector, Image
from .cake import Corrections, integrate


# Adding up ----------------------------------------------------------------------------------
@dataclass
class Combined:
    """What n measurements come to, and how each agrees."""
    y: np.ndarray
    variance: np.ndarray
    used: np.ndarray                 # (n, ...): which values count
    ratio: np.ndarray                # what each has over what all of them have, for the same beam
    goof: np.ndarray                 # rms difference from all of them together, in esds


def combine(ys, variances, use=None, times=None, monitors=None, average=False, outliers=None):
    """The sum of `ys`, or their average. `monitors` say how much beam each one had: the average
    is for that of the first. Values that are missing from some, or lie more than `outliers` esds
    from the median, are made up for by the others. `times` instead gives the sum of so many
    times each, as for differences."""
    n = len(ys)
    ys, variances = np.asarray(ys), np.asarray(variances)
    use = np.ones(ys.shape, bool) if use is None else np.array(use, bool)
    use &= np.isfinite(ys)
    if times is not None:
        if average or outliers or monitors is not None:
            raise ValueError("factors to multiply by do not go with averages, monitors or outliers")
        if len(times) != n:
            raise ValueError(f"{len(times)} factors for {n} measurements")
        t = _along(times, ys)
        whole = use.all(axis=0)
        return Combined(np.where(whole, (t * np.where(use, ys, 0)).sum(axis=0), np.nan),
                        np.where(whole, (t * t * np.where(use, variances, 0)).sum(axis=0), np.nan),
                        use, np.full(n, np.nan), np.full(n, np.nan))
    if monitors is None:
        monitors = np.ones(n)
    if len(monitors) != n or not min(monitors) > 0:
        raise ValueError(f"{n} monitors above zero are needed, one for each measurement")
    m = _along(monitors, ys)
    if outliers:
        if n < 3:
            raise ValueError("outliers are told by the median of three measurements or more")
        with np.errstate(all="ignore"):
            rate = _median(np.where(use, ys / m, np.nan))
            # the esd is that of the usual value: a spike has a large one of its own
            esd = np.sqrt(np.maximum(_median(np.where(use, variances / m, np.nan)) / m,
                                     1 / m**2))
            use &= ~(abs(ys / m - rate) > outliers * esd)
    beam = np.where(use, m, 0).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(use, ys, 0).sum(axis=0) / beam
        spread = np.where(use, variances, 0).sum(axis=0) / beam**2
    ratio, goof = np.empty(n), np.empty(n)
    for k in range(n):
        shared = use[k] & (beam > monitors[k] * (1 + 1e-9)) if n > 1 else use[k]
        y, v, r = ys[k][shared], variances[k][shared], rate[shared]
        ratio[k] = y.sum() / (monitors[k] * r.sum()) if len(y) and r.sum() else np.nan
        # the rate holds the value itself
        own = v * (1 - 2 * monitors[k] / beam[shared]) + monitors[k]**2 * spread[shared]
        ok = own > 0
        goof[k] = np.sqrt(np.mean((y - monitors[k] * r)[ok]**2 / own[ok])) if ok.any() else np.nan
    size = monitors[0] if average else float(np.sum(monitors))
    return Combined(size * rate, size**2 * spread, use, ratio, goof)


def _along(v, ys):
    return np.asarray(v, float).reshape((-1,) + (1,) * (ys.ndim - 1))


def _median(rows):
    """Along the first axis, of what is not nan; nan where nothing is left."""
    rows = np.sort(rows, axis=0)                     # nan come last
    n = np.isfinite(rows).sum(axis=0)
    low, high = np.maximum((n - 1) // 2, 0), np.minimum(n // 2, len(rows) - 1)
    return (np.take_along_axis(rows, low[None], 0)[0]
            + np.take_along_axis(rows, high[None], 0)[0]) / 2


def on_points(patterns, limits=None, join=False):
    """(x, intensities, variances, which are measured) of patterns [(x, y, esd)], on the points of
    the first; with `join` those of the others go on where it ends. What lies between two points of a
    pattern is interpolated, and so is the variance: neighbours then share their noise, and
    together they weigh as much as before."""
    patterns = [tuple(np.asarray(v, float)[np.argsort(p[0], kind="stable")] for v in p)
                for p in patterns]
    x = patterns[0][0]
    if join:
        for p in patterns[1:]:
            x = np.r_[p[0][p[0] < x[0]], x, p[0][p[0] > x[-1]]]
    else:
        x = x[(x >= max(p[0][0] for p in patterns)) & (x <= min(p[0][-1] for p in patterns))]
    if limits is not None:
        x = x[(x >= limits[0]) & (x <= limits[1])]
    if len(x) < 2:
        raise ValueError("the patterns share fewer than two points" + (" between the limits"
                                                                       if limits else ""))
    y = np.array([np.interp(x, p[0], p[1]) for p in patterns])
    v = np.array([np.interp(x, p[0], p[2]**2) for p in patterns])
    return x, y, v, np.array([(x >= p[0][0]) & (x <= p[0][-1]) for p in patterns])


# Images -------------------------------------------------------------------------------------
def write_tiff(path, image, pixel, note=""):
    """An image of 32-bit floating numbers, with the size of its pixels (mm) in the description as
    Dectris writes it."""
    data = np.asarray(image, "<f4")
    text = (f"# Pixel_size {pixel[0] / 1000:.7g} m x {pixel[1] / 1000:.7g} m\n# {note}").encode(
        "ascii", "replace") + b"\0"
    text += b"\0" * (-len(text) % 4)
    tags = [(256, 4, data.shape[1]), (257, 4, data.shape[0]), (258, 3, 32), (259, 3, 1),
            (262, 3, 1), (270, 2, None), (273, 4, 8 + len(text)), (277, 3, 1),
            (278, 4, data.shape[0]), (279, 4, data.nbytes), (339, 3, 3)]
    entries = b"".join(struct.pack("<HHII", tag, kind, 1 if v is not None else len(text),
                                   8 if v is None else v) for tag, kind, v in tags)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<2sHI", b"II", 42, 8 + len(text) + data.nbytes))
        fh.write(text + data.tobytes())
        fh.write(struct.pack("<H", len(tags)) + entries + bytes(4))


@dataclass
class Response:
    """How strongly each pixel answers, 1 on average, nan where that is not known."""
    value: np.ndarray
    esd: np.ndarray
    change: float                    # of the last cycle: nine in ten pixels changed by less
    cycles: int
    goof: float                      # how much more than chance the images differ, 0 for one image


def response(images, corrections=None, gain=1.0, cycles=50):
    """What the pixels of a detector give for the same radiation. `images` are (counts, Detector,
    which pixels count) of samples whose rings are even all round. Each is compared with its own
    pattern, and the pattern found again with the pixels corrected."""
    corrections = corrections or Corrections()
    shape = images[0][0].shape
    if any(counts.shape != shape for counts, *_ in images):
        raise ValueError("the images are not all of the same size")
    places = [_expected(d, shape, corrections) for _, d, _ in images]
    value, esd = np.ones(shape), np.full(shape, np.nan)
    change = np.inf
    for cycle in range(1, cycles + 1):
        up, down, square, seen = (np.zeros(shape) for _ in range(4))
        for (counts, detector, use), (tth, factor) in zip(images, places):
            use = use & np.isfinite(value) & (value > 0)
            even = np.where(use, counts, 0) / np.where(use, value, 1)
            part, = integrate(Image(even, ""), detector, use, corrections=corrections)
            model = np.interp(tth, part.tth, part.intensity) * factor
            # on a sharp ring it is not known well what one pixel should have
            slope = np.gradient(part.intensity)
            rough = np.hypot(slope / 10, np.gradient(slope) / 2)
            rough = np.interp(tth, part.tth, rough) * factor
            ok = use & (model > 0) & (tth <= part.tth[-1]) & (tth >= part.tth[0])
            w = np.where(ok, 1 / (np.maximum(model, 1e-9) / gain + rough**2), 0)
            up += w * model * np.where(use, counts, 0)
            down += w * model**2
            square += w * np.where(use, counts, 0)**2
            seen += ok
        with np.errstate(divide="ignore", invalid="ignore"):
            new = np.where((seen > 0) & (up > 0), up / down, np.nan)
            esd = np.where(seen > 0, 1 / np.sqrt(down), np.nan)
        new /= np.nanmedian(new)
        both = np.isfinite(new) & np.isfinite(value)
        change = float(np.percentile(abs(new - value)[both], 90))
        value = new
        if change < 0.05 * np.nanmedian(esd) or change < 1e-6:
            break
    twice, goof = seen > 1, 0.0
    if twice.any():                                   # the median, for a few pixels may be odd
        left = square[twice] - up[twice]**2 / down[twice]
        goof = float(np.sqrt(np.median(left / chdtri(seen[twice] - 1, 0.5))))
    return Response(value, esd * max(goof, 1), change, cycle, goof)


def _expected(detector: Detector, shape, corrections):
    """2theta of the middle of each pixel, and what the corrections make of its counts."""
    x, y = ((np.arange(n) + 0.5) * p for n, p in zip(shape[::-1], detector.pixel))
    tth, azimuth = detector.angles(*np.meshgrid(x, y))
    t = np.linspace(0, tth.max(), 400)
    a = np.linspace(0, 360, 181)
    table = corrections.divide(detector, t, a)
    factor = map_coordinates(table, [azimuth / 2, tth / (t[1] or 1)], order=1, mode="nearest")
    return tth, factor


def usable(image):
    return np.isfinite(image.counts) & (True if image.use is None else image.use)


def stem(path):
    """The name of new files, without an ending that says what kind they are."""
    path = Path(path)
    return path.with_suffix("") if path.suffix in (".xye", ".tif", ".tiff", ".png", ".yaml") \
        else path
