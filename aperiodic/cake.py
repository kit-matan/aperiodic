"""Powder patterns from the images of area detectors: masks, corrections, integration.

The image is brought into narrow bins of azimuth and 2theta first (`area.cake`); the corrections
change slowly, so they are made on these bins, which are then added up over each slice of the
azimuth. An intensity is the mean count of the pixels, as if each were seen at right angles from
the distance of the detector.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import yaml

from .area import Detector, cake, read

MASKS = ("above", "below", "frame", "box", "spot", "polygon", "ring", "arc", "sector", "image",
         "outliers")


# Masks -----------------------------------------------------------------------------------------
def _in_polygon(corners, x, y):
    """Which of the points (columns x, rows y) lie inside: [row, column]."""
    out = np.zeros((len(y), len(x)), bool)
    p = np.asarray(corners, float)
    for (x1, y1), (x2, y2) in zip(p, np.roll(p, -1, 0)):
        rows = np.nonzero((y1 > y) != (y2 > y))[0]
        if len(rows):
            cross = x1 + (y[rows] - y1) * (x2 - x1) / (y2 - y1)
            out[rows] ^= x[None] < cross[:, None]
    return out


def _outliers(counts, tth, use, width, limit):
    """Pixels more than `limit` esds from the median of their ring, `width` degrees wide."""
    ring = (tth / width).astype(int).ravel()
    value = counts.ravel()
    inside = use.ravel() & np.isfinite(value)
    k = np.nonzero(inside)[0]
    order = k[np.lexsort((value[k], ring[k]))]
    first = np.flatnonzero(np.r_[True, np.diff(ring[order]) > 0])
    n = np.diff(np.r_[first, len(order)])

    def quantile(part):
        return value[order[first + (part * (n - 1)).astype(int)]]

    middle = quantile(0.5)
    # half of the pixels lie between the quartiles, 1.349 esds apart
    sigma = np.maximum((quantile(0.75) - quantile(0.25)) / 1.349, 1e-9)
    z = np.abs(value[order] - np.repeat(middle, n)) / np.repeat(sigma, n)
    out = np.zeros(value.shape, bool)
    out[order] = (z > limit) & (np.repeat(n, n) > 20)
    return out.reshape(counts.shape)


def pixels_in_use(image, detector, masks=(), folder="."):
    """Which pixels count, after a list of masks, each a dict of one kind (see the manual)."""
    counts = image.counts
    use = np.isfinite(counts)
    if image.use is not None:
        use &= image.use
    rows, cols = counts.shape
    x, y = ((np.arange(n) + 0.5) * p for n, p in zip((cols, rows), detector.pixel))
    angles = None
    late = []
    for mask in masks:
        if len(mask) != 1 or next(iter(mask)) not in MASKS:
            raise ValueError(f"mask {mask}: one of {', '.join(MASKS)} is needed")
        (kind, v), = mask.items()
        if kind == "outliers":
            late.append(float(v))
        elif kind == "above":
            use &= counts <= v
        elif kind == "below":
            use &= counts >= v
        elif kind in ("frame", "box"):
            x1, y1, x2, y2 = v
            inside = ((x >= x1) & (x <= x2)) & ((y >= y1) & (y <= y2))[:, None]
            use &= inside if kind == "frame" else ~inside
        elif kind == "spot":
            use &= (x - v[0])**2 + ((y - v[1])**2)[:, None] > v[2]**2
        elif kind == "polygon":
            use &= ~_in_polygon(v, x, y)
        elif kind == "image":
            use &= read(Path(folder) / v).counts == 0
        else:
            if angles is None:
                angles = detector.angles(*np.meshgrid(x, y))
            t, a = angles
            ring = np.abs(t - v[0]) <= v[1] / 2 if kind != "sector" else True
            if kind != "ring":
                ring = ring & ((a - v[-2]) % 360 <= (v[-1] - v[-2]) % 360)
            use &= ~ring
    for limit in late:
        angles = angles or detector.angles(*np.meshgrid(x, y))
        one = math.degrees(min(detector.pixel) / detector.distance)
        use &= ~_outliers(counts, angles[0], use, one, limit)
    return use


# Corrections -----------------------------------------------------------------------------------
@dataclass
class Corrections:
    polarization: float | None = None   # (horizontal - vertical) / all; None: left to the profile
    plane: float = 0.0                  # azimuth of the electric field, degrees
    solid_angle: bool = True
    sensor: float = 0.0                 # mu t of the detector's sensitive layer
    cylinder: float = 0.0               # mu R of a capillary across the beam
    axis: float = 0.0                   # azimuth of its axis
    plate: float = 0.0                  # mu t of a flat sample at right angles to the beam

    def divide(self, detector, tth, azimuth):
        """What the counts at (azimuth, 2theta) are to be divided by."""
        t, a = np.radians(tth)[None], np.radians(azimuth)[:, None]
        out = np.ones((len(azimuth), len(tth)))
        if self.polarization is not None:
            s = np.sin(t)**2
            out *= 1 - s / 2 * (1 + self.polarization * np.cos(2 * (a - math.radians(self.plane))))
        if self.solid_angle or self.sensor:
            normal = detector.axes[:, 2]
            slant = np.clip(np.sin(t) * (np.cos(a) * normal[0] + np.sin(a) * normal[1])
                            + np.cos(t) * normal[2], 1e-3, 1)
            if self.solid_angle:
                out *= slant**3
            if self.sensor:
                out *= np.expm1(-self.sensor / slant) / math.expm1(-self.sensor)
        if self.plate:
            more = self.plate * (1 / np.cos(t) - 1)
            out *= np.exp(-self.plate) * -np.expm1(-more) / np.maximum(more, 1e-12)
        if self.cylinder:
            out *= capillary(self.cylinder, tth, azimuth - self.axis)
        return out


def capillary(mu_r, tth, azimuth):
    """Transmission of a cylinder across the beam, at (azimuth from its axis, 2theta)."""
    from scipy.interpolate import RectBivariateSpline
    r, w = np.polynomial.legendre.leggauss(20)
    r, w = np.sqrt((r + 1) / 2), w / 2              # even in the area
    turn = (np.arange(64) + 0.5) * np.pi / 32
    y, z = np.outer(r, np.cos(turn)).ravel(), np.outer(r, np.sin(turn)).ravel()
    w = np.repeat(w / 64, 64)
    before = z + np.sqrt(1 - y * y)
    t = np.linspace(0, max(np.max(tth), 1.0), 41)
    a = np.linspace(0, 90, 31)
    n = np.radians(t)[None], np.radians(a)[:, None]
    along, up, on = np.sin(n[0]) * np.cos(n[1]), np.sin(n[0]) * np.sin(n[1]), np.cos(n[0])
    across = np.sqrt(np.maximum(1 - along**2, 1e-9))
    s = (y * up[..., None] + z * on[..., None]) / across[..., None]
    after = (np.sqrt(1 - y * y - z * z + s * s) - s) / across[..., None]
    T = np.exp(-mu_r * (before + after)) @ w
    a1 = np.abs((np.asarray(azimuth, float) + 90) % 180 - 90)
    order = np.argsort(a1)
    out = np.empty((len(a1), len(tth)))
    out[order] = RectBivariateSpline(a, t, T)(a1[order], tth)
    return out


# Integration -----------------------------------------------------------------------------------
@dataclass
class Slice:
    azimuth: float                      # degrees, its middle
    width: float
    tth: np.ndarray                     # degrees
    intensity: np.ndarray
    esd: np.ndarray
    pixels: np.ndarray


def integrate(image, detector, use=None, limits=None, bins=None, azimuth=(0.0, 360.0), slices=1,
              corrections=None, gain=1.0, noise=None, spread=False, split=3, edges=None):
    """The pattern of each slice of the azimuth. `noise` holds the counts that make the esds, if
    something was subtracted from the image; with `spread` they come from how unlike the pixels
    of a bin are. `edges` (degrees) are for bins that are not all as wide."""
    corrections = corrections or Corrections()
    one = math.degrees(min(detector.pixel) / detector.distance)
    if edges is not None:                           # added up from bins a quarter as wide
        edges = np.asarray(edges, float)
        limits = edges[0], edges[-1]
        bins = math.ceil(4 * (edges[-1] - edges[0]) / min(one, np.diff(edges).min()))
    first, last = limits or (0.0, detector.widest())
    bins = bins or max(int(round((last - first) / one)), 1)
    step = (last - first) / bins
    start, end = azimuth
    if not (last > first and 0 < end - start <= 360 and slices > 0):
        raise ValueError("limits run from the smaller to the larger; the azimuth over 360 "
                         "degrees at most")
    each = (end - start) / slices
    parts = max(math.ceil(each / 2), 1)             # narrow bins of 2 degrees at most
    fine = each / parts
    middle = start + (np.arange(slices * parts) + 0.5) * fine
    tth = first + (np.arange(bins) + 0.5) * step
    grid = (first, step, bins), (start, fine, slices * parts)
    n, total, square = cake(image.counts, detector, *grid, use, split)
    if noise is None:
        random = np.maximum(total, 0) / gain
    else:
        random = np.maximum(cake(noise, detector, *grid, use, split)[1], 0) / gain
    factor = corrections.divide(detector, tth, middle)
    place = None if edges is None else (edges - first) / step

    def gathered(a):
        if edges is None:
            return a.sum(0)
        return np.diff(np.interp(place, np.arange(bins + 1), np.r_[0, np.cumsum(a.sum(0))]))

    shown = tth if edges is None else (edges[1:] + edges[:-1]) / 2
    out = []
    for k in range(slices):
        j = slice(k * parts, (k + 1) * parts)
        count = gathered(n[j])
        ok = count > 0.3
        # counts are as sure as they are many: all of them over all that one would have seen
        share = n[j] * factor[j]
        seen = gathered(share)[ok]
        value = gathered(total[j])[ok] / seen
        if spread:
            var = (gathered(square[j])[ok] - 2 * value * gathered(total[j] * factor[j])[ok]
                   + value**2 * gathered(share * factor[j])[ok])
        else:
            var = np.maximum(gathered(random[j])[ok], 1 / gain)    # nothing: as if it were one
        out.append(Slice(start + (k + 0.5) * each, each, shown[ok], value,
                         np.sqrt(np.maximum(var, 1e-12)) / seen, count[ok]))
    return out


# Files -----------------------------------------------------------------------------------------
def write_detector(path, detector, masks=(), note=""):
    d = detector
    doc = {"detector": {
        "wavelength": round(float(d.wavelength), 7), "distance": round(float(d.distance), 5),
        "centre": [round(float(v), 5) for v in (d.x, d.y)],
        "tilt": [round(float(v), 6) for v in (d.tilt_x, d.tilt_y)],
        **({"depth": round(float(d.depth), 5)} if d.depth else {}),
        **({"curve": round(float(d.curve), 6)} if d.curve else {}),
        "pixel": [float(v) for v in d.pixel], "size": [int(v) for v in d.size]}}
    if masks:
        doc["masks"] = list(masks)
    text = yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=100)
    Path(path).write_text("".join(f"# {line}\n" for line in note.splitlines()) + text,
                          encoding="utf-8")


def _poni(text):
    """pyFAI: the point nearest to the sample, in metres, and three turns in radians."""
    v = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if value and not line.startswith("#"):
            v[name.strip().lower()] = value.strip()
    given = yaml.safe_load(v.get("detector_config", "{}")) or {}
    pixel = [given.get(f"pixel{k}") or v.get(f"pixelsize{k}") for k in (2, 1)]
    if None in pixel:
        raise ValueError("this .poni file names a detector but not the size of its pixels")
    a, b, _ = (float(v.get(f"rot{k}", 0)) for k in (1, 2, 3))
    # how much of the beam the rows, the columns and the normal of the detector have; its third
    # turn, about the beam, only moves the zero of the azimuth
    row, column = -math.cos(b) * math.sin(a), math.sin(b)
    normal = math.cos(a) * math.cos(b)
    if normal < 0.02:
        raise ValueError("the beam does not meet this detector")
    distance = float(v["distance"]) * 1e3 / normal
    size = math.hypot(row, column)
    tilt = math.degrees(math.atan2(size, normal)) / size if size > 1e-12 else 0.0
    shape = given.get("max_shape")
    return Detector(float(v["poni2"]) * 1e3 + distance * row,
                    float(v["poni1"]) * 1e3 + distance * column, distance,
                    float(v.get("wavelength", 0)) * 1e10, tilt * column, -tilt * row,
                    pixel=tuple(float(p) * 1e3 for p in pixel),
                    size=tuple(shape[::-1]) if shape else (2048, 2048))


def write_poni(path, d):
    """The detector for pyFAI, which knows neither `depth` nor `curve`."""
    row, column, normal = d.axes.T
    turns = (math.atan2(-row[2], normal[2]), math.asin(column[2]),
             math.atan2(column[0], column[1]))
    config = json.dumps({"pixel1": d.pixel[1] / 1e3, "pixel2": d.pixel[0] / 1e3,
                         "max_shape": [int(d.size[1]), int(d.size[0])], "orientation": 3})
    Path(path).write_text("\n".join(
        ["poni_version: 2.1", "Detector: Detector", f"Detector_config: {config}",
         f"Distance: {d.distance * normal[2] / 1e3:.9g}",
         f"Poni1: {(d.y - d.distance * column[2]) / 1e3:.9g}",
         f"Poni2: {(d.x - d.distance * row[2]) / 1e3:.9g}",
         *(f"Rot{k}: {v:.9g}" for k, v in enumerate(turns, 1)),
         f"Wavelength: {d.wavelength * 1e-10:.9g}"]) + "\n", encoding="utf-8")


def _controls(text):
    """GSAS-II: the centre in mm, the tilt and the direction it goes in."""
    v = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        v[name] = value
    missing = {"tilt", "rotation", "center", "distance", "wavelength"} - set(v)
    if missing:
        raise ValueError(f"no {', '.join(sorted(missing))} in this .imctrl file")
    tilt, turn = float(v["tilt"]), math.radians(float(v["rotation"]))
    x, y = map(float, v["center"].strip(" []").replace(",", " ").split())      # comma or none
    return Detector(x, y, float(v["distance"]) / math.cos(math.radians(tilt)),
                    float(v["wavelength"]), tilt * math.cos(turn), tilt * math.sin(turn))


def read_detector(path, image=None):
    """The detector of a file of Aperiodic, pyFAI (.poni) or GSAS-II (.imctrl), and its masks."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    masks = []
    if path.suffix == ".poni":
        d = _poni(text)
    elif path.suffix == ".imctrl":
        d = _controls(text)
    else:
        doc = yaml.safe_load(text)
        if not isinstance(doc, dict) or "detector" not in doc:
            raise ValueError(f"{path}: no detector in this file")
        v = dict(doc["detector"])
        masks = doc.get("masks") or []
        unknown = set(v) - {"wavelength", "distance", "centre", "tilt", "depth", "curve", "pixel",
                            "size"}
        if unknown:
            raise ValueError(f"{path}: unknown {', '.join(sorted(unknown))}")
        d = Detector(*v["centre"], v["distance"], v["wavelength"], *v.get("tilt", (0, 0)),
                     v.get("depth", 0.0), v.get("curve", 0.0), tuple(v["pixel"]),
                     tuple(v["size"]))
    if image is not None:
        size = image.counts.shape[::-1]
        if path.suffix == ".imctrl" and image.pixel:
            d.pixel = image.pixel
        elif path.suffix not in (".poni", ".imctrl") and size != tuple(d.size):
            raise ValueError(f"{path} is for images of {d.size[0]} x {d.size[1]} pixels, "
                             f"{image.name} has {size[0]} x {size[1]}")
        d.size = size
    return d, masks
