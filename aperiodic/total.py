"""From the measured scattering of a powder, liquid or glass to its pair distribution function.

    S(Q) - 1 = [ a I(Q)/(P A) - c I_empty(Q)/P - b - C(Q) - <|f|^2> ] / |<f>|^2
    F(Q) = Q (S(Q) - 1) ,   G(r) = 2/pi  integral of F(Q) sin(Qr) dQ

P is the polarisation, A the transmission of the sample, C the Compton scattering, <> an average over
the atoms. The scale a, the share c of the empty container and the constant b (fluorescence, stray
light) are found together, by linear least squares, from what is known before anything of the
structure is: no two atoms are nearer than rmin, so there G(r) = -4 pi rho r. Where the density rho is
not given, it is one more unknown.

What theory leaves wrong (multiple scattering, a detector's response, the inelastic scattering of
neutrons) changes slowly with Q, so it too shows at short distances only. A polynomial in S(Q)
of so few terms that it cannot follow anything beyond the distance `smooth` takes it away. (The idea is
that of Juhas et al., J. Appl. Cryst. 46, 560 (2013), here fitted to G(r) at short distances.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .neutrons import incoherent, scattering_length
from .pattern import cylinder_transmission
from .scattering import compton, scattering_factor

KEV = 12.398419843               # keV Angstrom
REST = 510.99895                 # keV, the electron
AVOGADRO = 0.602214076           # atoms/A^3 for one mol/cm^3
KINDS = ("intensity", "S", "S-1", "F", "barn")
WINDOWS = ("none", "lorch")


def recoil(q, wavelength, polarization=0.5, energy=False, accepts=None):
    """What turns the number of electrons that scatter incoherently into an intensity on the
    scale of Thomson's: Klein and Nishina's formula over the polarisation factor. `energy`: the
    detector weighs a photon by its energy. `accepts`: the share of the energy that a photon may
    lose before the detector counts only half of them."""
    s = q * wavelength / (4 * np.pi)
    kept = 1 / (1 + 2 * KEV / wavelength / REST * s**2)                     # E'/E
    p = polarised(q, wavelength, polarization)
    out = kept**2 * (1 + (kept + 1 / kept - 2) / (2 * p))
    if energy:
        out = out * kept
    return out if accepts is None else out / (1 + ((1 - kept) / accepts)**2)


def polarised(q, wavelength, share):
    """The polarisation factor; `share` is how much of the beam is polarised in the plane of
    scattering: 0.5 for a tube, 0 for a synchrotron in a vertical plane."""
    cosine = 1 - 2 * (q * wavelength / (4 * np.pi))**2
    return 1 - share * (1 - cosine**2)


def shortest_bond(contents):
    """A guess at the shortest distance, from the covalent radii."""
    import gemmi

    from .neutrons import nuclide
    radii = sorted(gemmi.Element(nuclide(e)[0]).covalent_r for e in contents)
    return 2 * radii[0] if len(radii) == 1 or radii[0] > 0.5 else radii[0] + radii[1]


@dataclass
class Sample:
    """What was measured, and how."""
    contents: dict                       # element: number of atoms in the formula
    radiation: str = "xray"
    wavelength: float | None = None      # A
    density: float | None = None         # g/cm^3
    polarization: float = 0.5
    muR: float = 0.0
    energy: bool = False                 # the detector weighs each photon by its energy
    accepts: float | None = None

    def __post_init__(self):
        if self.radiation not in ("xray", "neutron"):
            raise ValueError("total scattering is measured with xray or neutron")
        for name in "wavelength", "density", "accepts":
            v = getattr(self, name)
            if v is not None and not v > 0:
                raise ValueError(f"the {name} must be positive")
        if self.muR < 0 or not 0 <= self.polarization <= 1:
            raise ValueError("muR cannot be negative, and the polarisation is from 0 to 1")
        total = sum(self.contents.values())
        self.share = {e: n / total for e, n in self.contents.items()}

    @property
    def number_density(self):
        """Atoms in a cubic Angstrom."""
        from .neutrons import atomic_weight
        if self.density is None:
            return None
        return self.density * AVOGADRO / sum(c * atomic_weight(e) for e, c in self.share.items())

    def averages(self, q):
        """|<f>|^2, <|f|^2> and what one atom scatters incoherently: in electrons^2, or barn
        over 4 pi for neutrons."""
        stol, one = q / (4 * np.pi), np.ones(len(q))
        if self.radiation == "neutron":
            b = {e: scattering_length(e, self.wavelength) / 10 * one for e in self.share}
            lost = sum(c * incoherent(e) for e, c in self.share.items()) / (4 * np.pi) * one
        else:
            b = {e: scattering_factor(e, stol, "xray", self.wavelength) for e in self.share}
            lost = sum(c * compton(e, stol) for e, c in self.share.items())
            if self.wavelength:
                lost = lost * recoil(q, self.wavelength, self.polarization, self.energy,
                                     self.accepts)
        return (abs(sum(c * b[e] for e, c in self.share.items()))**2,
                sum(c * abs(b[e])**2 for e, c in self.share.items()), lost)


@dataclass
class Reduced:
    """The functions of one measurement."""
    q: np.ndarray
    S: np.ndarray
    dS: np.ndarray
    r: np.ndarray
    G: np.ndarray
    dG: np.ndarray
    qmax: float
    rmin: float
    found: dict = field(default_factory=dict)        # name: (value, was it fitted)
    left: float = 0.0        # rms of G + 4 pi rho r below rmin
    measured: np.ndarray | None = None      # the intensity per atom ...
    expected: np.ndarray | None = None      # ... and that of atoms without any order

    @property
    def F(self):
        return self.q * (self.S - 1)


def weights(q):
    """Of the trapezoidal rule; the first point also stands for all that is nearer to 0."""
    w = np.zeros(len(q))
    step = np.diff(q)
    w[:-1] += step / 2
    w[1:] += step / 2
    return w


def transform(q, r, window="none"):
    """The matrix that turns S(Q) - 1 at the points q into G(r). Below the first point S is taken
    as it is there."""
    w = q * weights(q)
    M = 2 / np.pi * np.sin(np.outer(r, q)) * w
    low, r1 = q[0], np.where(r > 1e-6, r, 1e-6)
    M[:, 0] += 2 / np.pi * np.where(r > 1e-3, np.sin(low * r1) / r1**2 - low * np.cos(low * r1) / r1,
                                    low**3 * r / 3)
    return M * lorch(q) if window == "lorch" else M


def lorch(q):
    return np.sinc(q / q[-1])


def _least(columns, target, known=()):
    """Least squares with columns of very different size."""
    size = np.sqrt((columns**2).mean(0))
    size[size == 0] = 1
    x, *_ = np.linalg.lstsq(columns / size, target, rcond=1e-12)
    return x / size


def terms_of(qmax, smooth):
    """The number of terms of a polynomial in 0..qmax that cannot follow distances beyond
    `smooth`: a wave sin(Qr) turns round qmax r / pi times."""
    return int(np.floor(qmax * smooth / np.pi)) + 1 if smooth else 0


def reduce(sample, q, y, esd, kind="intensity", empty=None, share=1.0, qmin=None, qmax=None,
           rmin=None, rmax=30.0, step=0.01, smooth=None, constant=None, window="none", scale=None):
    """G(r) of one measurement: `q` (1/A), `y`, `esd`. `empty`: the same of the container, on the
    same points; `share`: how much of it to take away, None to fit it, which only a container that
    scatters much allows. `constant` and `scale` may be
    given as well, `smooth` in A (None: chosen, 0: none)."""
    if kind not in KINDS:
        raise ValueError(f"the data are one of {', '.join(KINDS)}")
    if window not in WINDOWS:
        raise ValueError(f"the window is one of {', '.join(WINDOWS)}")
    keep = (q > 0) & (q >= (qmin or 0)) & (q <= (qmax or np.inf)) & np.isfinite(y)
    q, y, esd = q[keep], y[keep], esd[keep]
    if len(q) < 20 or (np.diff(q) <= 0).any():
        raise ValueError("Q must increase, with 20 points or more inside the limits")
    qmax = float(q[-1])
    rmin = 0.75 * shortest_bond(sample.contents) if rmin is None else rmin
    if not 0 < rmin < rmax or not 0 < step < rmax:
        raise ValueError("rmin and the step must lie between 0 and rmax")
    if rmin * qmax < 2 * np.pi:
        raise ValueError(f"rmin = {rmin:.2f} A is too short for data that end at Q = {qmax:.1f} 1/A")
    if np.diff(q).max() * rmax > np.pi:
        raise ValueError(f"points {np.diff(q).max():.3f} 1/A apart do not reach r = {rmax:g} A: "
                         f"{np.pi / np.diff(q).max():.1f} A at most")
    mean, square, lost = sample.averages(q)
    near = np.arange(1, 1 + max(20, int(4 * rmin * qmax / np.pi))) * rmin
    near /= len(near)
    M, rho = transform(q, near), sample.number_density
    line = -4 * np.pi * near                            # times rho: G below the first distance
    found, measured, expected = {}, None, None
    smooth = (min(0.9, 0.7 * rmin) if kind == "intensity" else 0.0) if smooth is None else smooth
    if not 0 <= smooth < rmin:
        raise ValueError(f"smooth must be less than rmin = {rmin:.2f} A")

    if kind == "intensity":
        p = np.ones(len(q))
        if sample.radiation == "xray":
            p = polarised(q, sample.wavelength, sample.polarization) if sample.wavelength else p
        theta = np.arcsin(np.clip(q * (sample.wavelength or 0) / (4 * np.pi), 0, 1))
        A = cylinder_transmission(sample.muR, theta)
        own, own_esd = y / p / A, esd / p / A
        columns, target = {"scale": own / mean}, -(lost + square) / mean
        if empty is not None:
            columns["container"] = -empty[0][keep] / p / mean
        columns["constant"] = -1 / mean
        given = {"scale": scale, "container": share,
                 "constant": 0.0 if constant is None and sample.radiation == "neutron" else constant}
        # the unknown of a container is a times its share, so with a given share they are one column
        free = [k for k in columns if given[k] is None]
        fixed = target.copy()
        if given["constant"] is not None:
            fixed = fixed + given["constant"] * columns["constant"]
        if "container" in columns and share is not None:
            columns["scale"] = columns["scale"] + share * columns["container"]
        if scale is not None:
            fixed = fixed + scale * columns["scale"]
        B = np.array([M @ columns[k] for k in free]).T.reshape(len(near), len(free))
        rest = -(M @ fixed)
        if rho is None:
            B = np.c_[B, -line]
        else:
            rest = rest + rho * line
        x = _least(B, rest) if B.shape[1] else np.zeros(0)
        values = {**{k: v for k, v in given.items() if v is not None}, **dict(zip(free, x))}
        a = values["scale"]
        if not a > 0:
            raise ValueError("the scale comes out negative: check the formula, rmin and the limits")
        excess = fixed + sum(values[k] * columns[k] for k in free)
        ds = a * own_esd / mean
        found["scale"] = (a, "scale" in free)
        if empty is not None:
            part = share if share is not None else values["container"] / a
            found["container"] = (part, share is None)
            if part < 0:
                raise ValueError(f"the share of the container comes out as {part:.2f}: give it")
            ds = np.hypot(ds, a * part * empty[1][keep] / p / mean)
        found["constant"] = (values["constant"], "constant" in free)
        if rho is None:
            rho = float(x[-1])
            found["density"] = (rho, True)
        measured, expected = (excess * mean + square), square
    else:
        factor = {"S": 1, "S-1": 1, "F": 1 / q, "barn": 1 / mean}[kind] * np.ones(len(q))
        excess, ds = y * factor - (kind == "S"), esd * factor

    n = terms_of(qmax, smooth)
    if n:
        t = np.polynomial.chebyshev.chebvander(2 * q / qmax - 1, n - 1)
        rest = -(M @ excess)
        B = M @ t
        if rho is None:
            B = np.c_[B, -line]
        else:
            rest = rest + rho * line
        x = _least(B, rest)
        curve = t @ x[:n]
        if rho is None:
            rho = float(x[-1])
            found["density"] = (rho, True)
        excess = excess + curve
        found["polynomial"] = (float(np.sqrt(np.mean(curve**2))), True)
    if rho is None:
        rho = float(line @ (M @ excess) / (line @ line))
        found["density"] = (rho, True)
    left = float(np.sqrt(np.mean((M @ excess - rho * line)**2)))
    r = step * np.arange(1, int(round(rmax / step)) + 1)
    T = transform(q, r, window)
    return Reduced(q, 1 + excess, ds, r, T @ excess, np.sqrt(T**2 @ ds**2), qmax, rmin, found, left,
                   measured, expected)
