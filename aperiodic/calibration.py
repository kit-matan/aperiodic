"""What a sample of known cell says about the instrument.

The lines fitted in its pattern are given their indices, and the terms that turn d into 2theta or
into a time of flight are refined to their positions:

    2theta = 2 asin(lambda / 2d) + zero - 2 (s / R) cos(theta)
    T = zero + difC d + difA d^2 + difB / d
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEG = 180 / np.pi


@dataclass
class Calibration:
    values: dict
    esds: dict
    hkl: np.ndarray                  # of each line, those of one d counted once
    d: np.ndarray                    # of the known cell
    missed: np.ndarray               # observed - calculated, in the units of the pattern
    used: np.ndarray                 # which lines were taken
    goof: float


def spacings(cell, group, shortest):
    """hkl and d of the lines that a cell and a space group allow, longest first; reflections of
    the same d are one line."""
    import gemmi
    sg = gemmi.find_spacegroup_by_name(str(group))
    if sg is None:
        raise ValueError(f"unknown space group {group}")
    cell = gemmi.UnitCell(*cell)
    if not sg.is_reference_setting() and sg.ext == "R" and abs(cell.alpha - cell.gamma) > 1e-3:
        raise ValueError(f"{group}: these are rhombohedral axes, but the cell is hexagonal")
    hkl = gemmi.make_miller_array(cell, sg, shortest)
    d = np.asarray(cell.calculate_d_array(hkl), float)
    order = np.argsort(-d, kind="stable")
    hkl, d = np.asarray(hkl)[order], d[order]
    first = np.r_[True, -np.diff(d) > 1e-6 * d[1:]] if len(d) else np.zeros(0, bool)
    if not first.any():
        raise ValueError("this cell has no lines in the range of the pattern")
    return hkl[first], d[first]


def position(pattern, d, values=None):
    """Where the pattern shows lines of these d, with `values` in place of its own terms; nan
    where the wavelength is too long."""
    if pattern.unit == "us":
        kept = pattern.profile, pattern.zero
        values = dict(values or {})
        try:
            pattern.zero = values.pop("zero", kept[1])
            pattern.profile = {**kept[0], **values}
            return pattern.position(np.asarray(d, float))
        finally:
            pattern.profile, pattern.zero = kept
    p = {"wavelength": pattern.wavelength[0], "zero": pattern.zero,
         "displacement": pattern.displacement or 0.0,
         "transparency": pattern.transparency or 0.0, **(values or {})}
    p["offset_x"], p["offset_y"] = (p.get(k, v) for k, v in zip(
        ("offset_x", "offset_y"), pattern.offset or (0.0, 0.0)))
    s = p["wavelength"] / 2 / np.asarray(d, float)
    theta = np.arcsin(np.where(s < 1, s, np.nan))
    out = 2 * DEG * theta + p["zero"]
    if pattern.radius:
        out = out + DEG / pattern.radius * (
            -2 * p["displacement"] * np.cos(theta) + p["offset_x"] * np.cos(2 * theta)
            + (p["offset_y"] - p["transparency"] / 2) * np.sin(2 * theta))
    return out


def expected(pattern, cell, group):
    """hkl, d and positions of the lines of a cell within a pattern, in the order of the axis."""
    ends = pattern.x[[0, -1]]
    if pattern.unit == "us":
        shortest = float(pattern._d(ends)[0]) * 0.98
    else:
        top = min(ends[1] + 2, 179.9)
        shortest = pattern.wavelength[0] / 2 / np.sin(top / 2 / DEG)
    hkl, d = spacings(cell, group, shortest)
    x = position(pattern, d)
    keep = (x >= ends[0]) & (x <= ends[1])
    hkl, d, x = hkl[keep], d[keep], x[keep]
    order = np.argsort(x)
    return hkl[order], d[order], x[order]


FREE = {"us": ("difC", "difA", "difB", "zero"),
        "deg": ("zero", "wavelength", "displacement", "transparency", "offset_x", "offset_y")}


def calibrate(fit, esds, cell, group, free, outlier=6.0):
    """The terms `free` of the pattern of a LineFit refined to the positions of its lines, whose
    uncertainties are `esds`. The lines at long d are indexed first, where the reflections lie
    apart, and the others with the terms that these give. Lines further off than `outlier` times
    what is usual are left out."""
    pat = fit.pat
    unknown = set(free) - set(FREE[pat.unit])
    if unknown or not free:
        raise ValueError(f"--free: use {', '.join(FREE[pat.unit])}")
    if set(free) & {"displacement", "transparency", "offset_x", "offset_y"} and not pat.radius:
        raise ValueError("a sample displacement or transparency needs the goniometer radius in mm")
    x = np.array([v.x for v in fit.lines])
    esd = np.maximum(np.asarray(esds, float), 1e-3 * np.median(np.diff(pat.x)))
    width = fit.width_at(x)
    step = np.interp(x, pat.x[1:], np.diff(pat.x))
    hkl, d, _ = expected(pat, cell, group)
    order = np.argsort(-fit.spacing(x))
    start = {"zero": pat.zero,
             **{k: getattr(pat, k, None) or 0.0 for k in ("displacement", "transparency")},
             **({} if pat.unit == "us" else {"wavelength": pat.wavelength[0]}),
             **dict(zip(("offset_x", "offset_y"), getattr(pat, "offset", None) or (0.0, 0.0))),
             **(pat.profile if pat.unit == "us" else {})}
    p = np.array([start[k] for k in free], float)

    def calculated(p, which):
        return position(pat, d[which], dict(zip(free, p)))

    sizes, n = [], min(6, len(x))
    while n < len(x):
        sizes.append(n)
        n *= 2
    main = [k for k, name in enumerate(free) if name in ("difC", "wavelength", "zero")][:1] or [0]
    for size in [*sizes, *[len(x)] * 6]:
        some = order[:size]
        active = list(range(len(p))) if size >= 4 * len(p) or size == len(x) else main
        everywhere = calculated(p, np.arange(len(d)))
        nearest = np.nanargmin(abs(x[some][:, None] - everywhere[None]), axis=1)
        # one reflection for each line, one line for each reflection
        off = x[some] - everywhere[nearest]
        keep = abs(off) < 2 * np.maximum(width[some], step[some])
        for k in np.flatnonzero(keep):
            rivals = np.flatnonzero(keep & (nearest == nearest[k]))
            keep[rivals] = abs(off[rivals]) <= abs(off[rivals]).min()
        # peaks off by a part of a step say nothing about a function this smooth
        w = 1 / np.hypot(esd[some], 0.02 * step[some])
        scaled = abs(off - np.median(off[keep]) if keep.any() else off) * w
        usual = max(1.4826 * np.median(scaled[keep]), 1.0) if keep.any() else 1.0
        keep &= scaled < outlier * usual
        if keep.sum() < len(active):
            raise ValueError(f"only {keep.sum()} lines lie where this cell has them: fit more "
                             "lines, start nearer or free fewer terms")
        use, at = some[keep], nearest[keep]
        weight = w[keep]
        for _ in range(8):
            r = (x[use] - calculated(p, at)) * weight
            J = np.zeros((len(use), len(active)))
            for c, k in enumerate(active):
                h = np.zeros(len(p))
                h[k] = 1e-6 * max(abs(p[k]), 1e-2)
                J[:, c] = (calculated(p + h, at) - calculated(p - h, at)) / (2 * h[k]) * weight
            size_ = np.linalg.norm(J, axis=0)
            if (size_ == 0).any():
                raise ValueError(f"nothing depends on {free[active[int(np.argmin(size_))]]}")
            shift = np.linalg.lstsq(J / size_, r, rcond=1e-10)[0] / size_
            p[active] += shift
    # the final values and their uncertainties
    r = (x[use] - calculated(p, at)) * weight
    goof = float(np.sqrt((r**2).sum() / max(len(use) - len(p), 1)))
    cov = np.linalg.pinv((J / size_).T @ (J / size_), rcond=1e-14) / np.outer(size_, size_)
    everywhere = calculated(p, np.arange(len(d)))
    nearest = np.nanargmin(abs(x[:, None] - everywhere[None]), axis=1)
    used = np.zeros(len(x), bool)
    used[use] = True
    return Calibration(dict(zip(free, p.tolist())),
                       dict(zip(free, (np.sqrt(np.diag(cov)) * max(goof, 1.0)).tolist())),
                       hkl[nearest], d[nearest], x - everywhere[nearest], used, goof)


def apply(pattern, values):
    """Give the pattern the calibrated terms."""
    values = dict(values)
    pattern.zero = values.pop("zero", pattern.zero)
    if pattern.unit == "us":
        pattern.profile = {**pattern.profile, **values}
        return
    if "wavelength" in values:
        first = values["wavelength"]
        pattern.wavelength = tuple(w * first / pattern.wavelength[0] for w in pattern.wavelength)
    pattern.displacement = values.get("displacement", pattern.displacement)
    pattern.transparency = values.get("transparency", pattern.transparency)
    if "offset_x" in values or "offset_y" in values:
        old = pattern.offset or (0.0, 0.0)
        pattern.offset = values.get("offset_x", old[0]), values.get("offset_y", old[1])
