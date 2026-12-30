"""Strain of a loaded sample from the shape of its rings on an area detector.

A ring of planes that are d0 apart without load is seen, at each azimuth, by the grains whose
planes face the vector n halfway between the beam reversed and the ray, so that

    d = d0 (1 + n.e.n)

with the strain tensor e of the sample. One image at right angles to the beam determines e11
(along the rows of the image, azimuth 0), e22 (along its columns) and e12; the components along
the beam hardly matter at small angles and are left out.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .area import pick

NAMES = ("e11", "e12", "e22")


@dataclass
class Ring:
    given: float                        # d0, A
    azimuth: np.ndarray
    d: np.ndarray                       # A, seen
    esd: np.ndarray
    height: np.ndarray                  # counts of the ring over its mean
    strain: np.ndarray                  # e11, e12, e22, in millionths
    esds: np.ndarray
    goof: float
    used: np.ndarray

    @property
    def mean(self):
        """The average spacing round the ring."""
        return float(np.average(self.d[self.used], weights=self.esd[self.used]**-2))

    @property
    def spread(self):
        """Variance of the intensity round the ring, over its mean: 0 without texture."""
        return float(np.var(self.height[self.used]))

    def curve(self, azimuth, wavelength):
        return self.given * (1 + 1e-6 * directions(azimuth, self.given, wavelength) @ self.strain)


def directions(azimuth, d, wavelength):
    """n1^2, 2 n1 n2 and n2^2."""
    a = np.radians(azimuth)
    flat = 1 - (wavelength / (2 * d))**2                # cos^2 theta
    return np.stack([np.cos(a)**2, np.sin(2 * a), np.sin(a)**2], -1) * np.reshape(flat, (-1, 1))


def fit_ring(d0, wavelength, azimuth, d, esd, height, outlier=5.0):
    A = directions(azimuth, d0, wavelength) * 1e-6
    y, floor = d / d0 - 1, 0.0
    used = np.ones(len(d), bool)
    for _ in range(20):
        w = 1 / (esd / d0)**2 * used
        N = (A * w[:, None]).T @ A
        if used.sum() < 6 or np.linalg.cond(N) > 1e8:
            raise ValueError(f"the ring at {d0:.4f} A is seen over too little of the azimuth")
        x = np.linalg.solve(N, A.T @ (w * y))
        z = (y - A @ x) / (esd / d0)
        floor = max(1.4826 * np.median(np.abs(z[used])), 1.0)
        now = np.abs(z) < outlier * floor
        if (now == used).all():
            break
        used = now
    goof = math.sqrt((z[used]**2).sum() / max(used.sum() - 3, 1))
    return Ring(d0, azimuth, d, esd, height, x, max(goof, 1.0) * np.sqrt(np.diag(np.linalg.inv(N))),
                goof, used)


def rings_of(image, detector, spacings, offset=0.0, use=None, step=5.0, reach=10.0, least=5.0):
    """The rings with these spacings, those not seen left out. `offset`: how much farther from
    the detector than its calibrant the sample stood (mm)."""
    detector = replace(detector, distance=detector.distance + offset)
    order = np.argsort(spacings)[::-1]
    wanted = np.asarray(spacings, float)[order]
    picks = pick(image, detector, wanted, use, step, reach, least)
    theta = np.radians(picks.tth) / 2
    d = detector.wavelength / (2 * np.sin(theta))
    esd = np.maximum(d / np.tan(theta) * np.radians(picks.error) / 2, 1e-7)
    out = []
    for k, d0 in enumerate(wanted):
        m = picks.line == k
        if m.sum() < 6:
            continue
        area = picks.area[m]
        try:
            ring = fit_ring(d0, detector.wavelength, picks.azimuth[m], d[m], esd[m],
                            area / area.mean())
        except ValueError:                          # seen over too little of the azimuth
            continue
        # noise has tops as well, but not one next to the other
        miss = np.abs(ring.d - ring.curve(ring.azimuth, detector.wavelength))
        width = d[m] / np.tan(theta[m]) * np.radians(picks.width[m]) / 2
        if 1.4826 * np.median(miss) < 0.5 * np.median(width):
            out.append(ring)
    return out


def unloaded(rings):
    """The spacings that this image, without load, gives."""
    return [r.mean for r in rings]


def against(load, values, esds):
    """The straight line of a strain over the load: (slope, esd), (at no load, esd)."""
    x, y, s = (np.asarray(v, float) for v in (load, values, esds))
    A = np.c_[x, np.ones(len(x))] / s[:, None]
    C = np.linalg.inv(A.T @ A)
    p = C @ A.T @ (y / s)
    chi = (((y / s) - A @ p)**2).sum() / max(len(x) - 2, 1)
    e = np.sqrt(np.diag(C) * max(chi, 1.0))
    return (p[0], e[0]), (p[1], e[1])
