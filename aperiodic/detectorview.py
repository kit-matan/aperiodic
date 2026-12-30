"""What the window shows of an area detector: an image, its masks and the rings of a sample."""
from __future__ import annotations

import base64
import math

import numpy as np
import yaml

from . import area, cake

MOST = 1024                          # points of the picture along its longer side
RINGS = 150
TOP = 32767                          # the largest code of a pixel; the bit above says left out


def picture(image, use, pixel, box=None, most=MOST):
    """A part of an image, coarse enough for a screen: {size, box (mm), codes, least, step}. A
    count is least + step code^2; the highest bit marks what is left out."""
    counts = image.counts
    rows, cols = counts.shape
    x1, y1, x2, y2 = box or (0, 0, cols * pixel[0], rows * pixel[1])
    j1, j2 = (sorted((x1 / pixel[0], x2 / pixel[0])))
    i1, i2 = (sorted((y1 / pixel[1], y2 / pixel[1])))
    i1, j1 = (min(max(math.floor(v), 0), n - 1) for v, n in ((i1, rows), (j1, cols)))
    i2, j2 = min(max(math.ceil(i2), i1 + 1), rows), min(max(math.ceil(j2), j1 + 1), cols)
    k = max(math.ceil(max(i2 - i1, j2 - j1) / most), 1)
    m, n = max((i2 - i1) // k, 1), max((j2 - j1) // k, 1)
    k1, k2 = min(k, i2 - i1), min(k, j2 - j1)
    part = (slice(i1, i1 + m * k1), slice(j1, j1 + n * k2))

    def coarse(a):
        return a[part].reshape(m, k1, n, k2).sum((1, 3), dtype=np.float64)
    on = use[part[0], part[1]]
    kept = coarse(use)
    value = np.nan_to_num(np.asarray(counts[part], np.float64))
    everything = value.reshape(m, k1, n, k2).mean((1, 3))
    # what is left out may hold anything, and is not to spoil the mean of its neighbours
    used = np.where(on, value, 0).reshape(m, k1, n, k2).sum((1, 3))
    shown = np.divide(used, kept, out=everything, where=kept > 0)
    good = shown[kept > 0] if kept.any() else shown
    least, highest = float(good.min()), float(good.max())
    span = max(highest - least, 1e-12)
    codes = np.rint(TOP * np.sqrt(np.clip((shown - least) / span, 0, 1))).astype("<u2")
    codes[kept < k1 * k2 / 2] |= 0x8000
    return {"size": [n, m], "pixels": k,
            "box": [j1 * pixel[0], i1 * pixel[1], (j1 + n * k2) * pixel[0],
                    (i1 + m * k1) * pixel[1]],
            "codes": base64.b64encode(codes.tobytes()).decode("ascii"),
            "least": least, "step": span / TOP**2}


def geometry(d):
    """What the page needs to turn places into angles."""
    return {"x": d.x, "y": d.y, "distance": d.distance, "wavelength": d.wavelength,
            "tilt": d.tilt, "rotation": d.rotation, "axes": d.axes.tolist(), "depth": d.depth,
            "curve": d.curve}


def rings(detector, sample, shortest, step=2.0):
    """[{d, tth, x, y}]: where the rings of a standard, or of (cell, space group), are on the
    detector. A place outside of it is None."""
    if not detector.distance > 0 or not detector.wavelength > 0:
        raise ValueError("the rings need the wavelength and the distance")
    lines = area.lines_of(sample, max(shortest, detector.wavelength / 2 * 1.0001))
    out, a = [], np.arange(0, 360 + step / 2, step)
    for d in lines:
        tth = math.degrees(2 * math.asin(detector.wavelength / 2 / d))
        x, y = detector.locate(np.full(len(a), tth), a)
        with np.errstate(invalid="ignore"):
            on = detector.inside(x, y)
        if not on.any():
            continue
        out.append({"d": float(d), "tth": tth,
                    "x": [round(float(v), 4) if k else None for v, k in zip(x, on)],
                    "y": [round(float(v), 4) if k else None for v, k in zip(y, on)]})
        if len(out) == RINGS:
            break
    return out


def checked(masks):
    """Masks as they come from the page: each one a kind with its numbers."""
    from .area_commands import mask_of
    out = []
    for mask in masks:
        if isinstance(mask, str):
            mask = mask_of(mask.split())
        if len(mask) != 1 or next(iter(mask)) not in cake.MASKS:
            raise ValueError(f"mask {mask}: one of {', '.join(cake.MASKS)} is needed")
        out.append(mask_of(words(mask)))
    return out


def words(mask):
    """A mask as after --mask."""
    (kind, v), = mask.items()
    if kind == "image":
        return [kind, str(v)]
    return [kind, *(f"{float(n):.7g}" for n in np.ravel(v))]


def with_masks(text, masks):
    """The text of a detector's file with these masks; the notes at its top stay."""
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict) or "detector" not in doc:
        raise ValueError("no detector in this file")
    doc.pop("masks", None)
    if masks:
        doc["masks"] = masks
    notes = []
    for line in text.splitlines(keepends=True):
        if not line.startswith("#"):
            break
        notes.append(line)
    return "".join(notes) + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None,
                                           width=100)
