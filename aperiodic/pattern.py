"""One measured powder pattern: its data, background, instrument and peak shape.

`Pattern` is constant wavelength (angles in degrees 2theta) and `TofPattern` one bank of a
time-of-flight instrument (microseconds).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np
from scipy.special import erfc, itj0y0, ive, j0

from .background import Extras, basis
from .cell import CELL
from .fundamental import DEG, EMISSION, Instrument
from .profile import Howard
from .texture import ANGLES, Texture, directions


@dataclass
class InPattern:
    """What a phase has of its own in each pattern."""
    scale: float | None = None
    X: float = 0.0                   # Lorentzian width from crystallite size, degrees
    Y: float = 0.0                   # and from strain. Time of flight: us/A^2 and us/A
    axis: tuple | None = None        # March-Dollase preferred orientation: h k l of the axis
    r: float = 1.0
    S: float = 0.0                   # Gaussian variance from size, us^2/A^4; time of flight
    extinction: float | None = None  # x of Sabine's model; time of flight
    profile: dict = field(default_factory=dict)     # widths that replace those of the pattern
    # Anisotropic strain (Stephens, J. Appl. Cryst. 32, 281 (1999)): 1/d^2 is spread with a FWHM
    # of 0.01 sqrt(sum of st_HKL h^H k^K l^L), H + K + L = 4. A number stands for the isotropic
    # tensor of that FWHM of delta d / d in per cent, as a start.
    strain: dict | float | None = None
    eta: float = 1.0                 # share of it that is Lorentzian; the rest is Gaussian
    # "march", or "exponential": exp(-r angle^2) from the axis (Sasa-Uda); or, for spherical
    # harmonics, {order: 6}: see texture.py. They replace the axis.
    texture: str | dict = "march"
    random: float | None = None      # share of the crystallites that are not oriented
    roughness: str | None = None     # of the surface: "suortti" or "pitschke", with two terms
    rough1: float = 0.0
    rough2: float = 0.0
    thickness: float | None = None   # A, of crystallites that electrons cross: Blackman's factor
    cell: list | bool | None = None  # of this pattern alone; True starts from the phase's
    # Crystallites with one axis: X and Y are the widths at right angles to it, XA and YA along it
    width_axis: tuple | None = None
    XA: float | None = None
    YA: float | None = None

    def __post_init__(self):
        self.harmonics = None
        if isinstance(self.texture, dict):
            if self.axis is not None:
                raise ValueError("texture: spherical harmonics need no axis")
            self.harmonics = Texture.read(self.texture, "po")
        elif self.texture not in ("march", "exponential"):
            raise ValueError("texture: march, exponential, or {order: ...} for harmonics")
        if self.roughness not in (None, "suortti", "pitschke"):
            raise ValueError("roughness: suortti or pitschke")
        if self.random is not None and not 0 <= self.random <= 1:
            raise ValueError("random: the share of crystallites must be between 0 and 1")
        if self.width_axis is None:
            if self.XA is not None or self.YA is not None:
                raise ValueError("XA and YA need a width_axis (h k l)")
        else:
            if np.shape(self.width_axis) != (3,) or not np.any(self.width_axis):
                raise ValueError("width_axis: three numbers h k l")
            self.XA = self.X if self.XA is None else float(self.XA)
            self.YA = self.Y if self.YA is None else float(self.YA)

    def widths(self, along=None):
        """X and Y of reflections, and the slopes of X by X, XA and of Y by Y, YA. `along` holds
        the squared cosines of the angles between them and the axis. The size is that of an
        ellipsoid's radius in reciprocal space, the strain that of one in direct space:
        X^2 = XA^2 cos^2 + X^2 sin^2, 1/Y^2 = cos^2/YA^2 + sin^2/Y^2."""
        if along is None:
            return (self.X, self.Y), (1.0, 0.0, 1.0, 0.0)
        X, XA, Y, YA = (max(float(v), 1e-9) for v in (self.X, self.XA, self.Y, self.YA))
        x = np.sqrt(XA**2 * along + X**2 * (1 - along))
        y = 1 / np.sqrt(along / YA**2 + (1 - along) / Y**2)
        return (x, y), (X * (1 - along) / x, XA * along / x,
                        (y / Y) ** 3 * (1 - along), (y / YA) ** 3 * along)


def quartic(dimension):
    """Names of the terms of the strain tensor, st400, st310, ..., and the exponents."""
    powers = [[c.count(k) for k in range(dimension)]
              for c in combinations_with_replacement(range(dimension), 4)]
    return ["st" + "".join(map(str, p)) for p in powers], np.array(powers)


def monomials(H, powers):
    return np.prod(np.asarray(H, float)[:, None, :] ** powers, axis=2)


class _Measured:
    """What every kind of pattern has: points, background and phases."""

    def _select(self):
        """Keep the points to be used and prepare the background."""
        self._start_orientation()
        if self.abs_width not in (False, True, "zero"):
            raise ValueError("abs_width: true, false or zero")
        keep = (self.x >= self.limits[0]) & (self.x <= self.limits[1])
        for a, b in self.exclude:
            keep &= (self.x < a) | (self.x > b)
        # 0 with an uncertainty of 0 says that nothing is known there
        keep &= (np.asarray(self.sigma, float) != 0) | (np.asarray(self.y, float) != 0)
        self.x, self.y, self.sigma = (np.asarray(v, float)[keep]
                                      for v in (self.x, self.y, self.sigma))
        if len(self.x) < 2:
            raise ValueError("no data points inside the limits")
        if self.difference is not None:
            if self.radiation != "neutron":
                raise ValueError("difference: magnetic scattering needs neutrons")
            self.upward = "difference in intensity"
        if (np.diff(self.x) <= 0).any():
            raise ValueError(f"the {self.axis_name} values must increase")
        if (self.sigma <= 0).any():
            raise ValueError("every point needs a positive sigma")
        self.narrow = (np.median(np.diff(self.x)) / 2) ** 2     # squared width of half a step
        if not 0 < self.weight < np.inf:
            raise ValueError("the weight of a pattern must be positive")
        self.fixed_background = np.zeros(len(self.x))
        if self.points is not None:
            self.fixed_background = np.interp(self.x, *np.array(self.points, float).T)
        self.auto_background = self.background is None or np.ndim(self.background) == 0
        n = 6 if self.background is None else self.background
        self.background = (np.zeros(int(n)) if self.auto_background
                           else np.array(self.background, float))
        self.basis = basis(self.background_function, self.x, len(self.background))
        if self.background_inverse is not None and self.x[0] <= 0:
            raise ValueError(f"background_inverse: 1/x needs positive {self.axis_name}")
        # x0 / x, which falls from 1: scattering by air at small angles
        self.inverse = self.x[0] / self.x if self.background_inverse is not None else 0.0
        self.extras = Extras(self.x, self._momentum() if self.background_debye else None,
                             self.background_peaks, self.background_debye,
                             self.background_measured)
        self.phases = {k: v if isinstance(v, InPattern) else InPattern(**(v or {}))
                       for k, v in self.phases.items()}
        for name, own in self.phases.items():
            if set(own.profile) - set(self.OWN):
                raise ValueError(f"phase {name}: its own profile can have "
                                 f"{', '.join(self.OWN)}")
            own.profile = {k: float(v) for k, v in own.profile.items()}

    def background_curve(self):
        return self.basis @ self.background + self.beside()

    def start_background(self):
        """A polynomial below the peaks: through the lowest fifth of the points in each of 20
        windows."""
        y = self.y - self.beside()
        if self.difference is not None:          # its middle, since nothing holds it above zero
            weight = np.ones(len(y))
            for _ in range(20):
                root = np.sqrt(weight)
                self.background = np.linalg.lstsq(self.basis * root[:, None], y * root,
                                                  rcond=1e-8)[0]
                r = (y - self.basis @ self.background) / self.sigma
                weight = np.where(abs(r) < 3, (1 - (r / 3) ** 2) ** 2, 1e-6) / self.sigma**2
            return
        chunks = np.array_split(np.arange(len(y)), 20)
        low = np.concatenate([c[y[c] <= np.quantile(y[c], 0.2)] for c in chunks if len(c)])
        self.background = np.linalg.lstsq(self.basis[low], y[low], rcond=1e-8)[0]

    def beside(self):
        """The background without its polynomial."""
        return (self.fixed_background + self.inverse * (self.background_inverse or 0.0)
                + self.extras.evaluate()[0])

    def _background_parameters(self):
        out = {f"b{k}": v for k, v in enumerate(self.background)}
        if self.background_inverse is not None:
            out["bx"] = self.background_inverse
        return out | self.extras.parameters()

    def _assign_background(self, p):
        self.background = np.array([p[f"b{k}"] for k in range(len(self.background))])
        self.background_inverse = p.get("bx")
        self.extras.assign(p)

    def background_columns(self):
        """The curve of each parameter of the background."""
        out = {f"b{k}": self.basis[:, k] for k in range(len(self.background))}
        if self.background_inverse is not None:
            out["bx"] = self.inverse
        return out | self.extras.evaluate()[1]

    def terms(self, own):
        """The profile of one phase: that of the pattern, with what the phase has instead."""
        return {**self.profile, **own.profile}

    def _own_parameters(self, name):
        own = self.phases[name]
        out = {f"{name}:{k}": v for k, v in own.profile.items()}
        if own.strain is not None:
            out.update({f"{name}:{k}": v for k, v in own.strain.items()})
            out[f"{name}:eta"] = own.eta
        if own.width_axis is not None:
            out[f"{name}:XA"], out[f"{name}:YA"] = own.XA, own.YA
        if own.axis is not None and own.random is not None:
            out[f"{name}:random"] = own.random
        if own.cell is not None:
            out.update({f"{name}:{k}": v for k, v in zip(CELL, own.cell)})
        if own.harmonics is not None:
            out.update({f"{name}:{k}": v for k, v in own.harmonics.terms.items()})
        return out

    def _assign_own(self, name, p):
        own = self.phases[name]
        own.profile = {k: p[f"{name}:{k}"] for k in own.profile}
        if own.strain is not None:
            own.strain = {k: p[f"{name}:{k}"] for k in own.strain}
            own.eta = p[f"{name}:eta"]
        own.random = p.get(f"{name}:random", own.random)
        own.XA, own.YA = p.get(f"{name}:XA"), p.get(f"{name}:YA")
        if own.cell is not None:
            own.cell = [p[f"{name}:{k}"] for k in CELL]
        if own.harmonics is not None:
            own.harmonics.assign([p[f"{name}:{k}"] for k in own.harmonics.names])

    def _start_orientation(self):
        """The angles of the sample for its texture, see `texture.directions`."""
        given = dict(self.orientation or {})
        if set(given) - {*ANGLES, "follows"}:
            raise ValueError(f"orientation: {', '.join(ANGLES)} and follows")
        follows = bool(given.pop("follows", self.orientation is None))
        self.sample_angles = {**{k: float(v) for k, v in given.items()}, "follows": follows}

    def facing(self, length):
        """Where the diffraction vectors of reflections with 1/d = length point in the sample."""
        return directions(self.bragg(length), **self.sample_angles)


@dataclass
class Pattern(_Measured):
    """A constant-wavelength pattern."""
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    wavelength: tuple = None         # Angstrom, strongest first; or emission
    name: str = ""
    radiation: str = "xray"
    ratio: tuple = ()                # intensity of the further wavelengths over the first
    polarization: float | None = None   # K in (1 + K cos^2 2theta): 1 unpolarised, 0 polarised
    profile: dict = field(default_factory=dict)
    zero: float = 0.0                # degrees, added to the calculated position
    displacement: float | None = None   # sample displacement in mm, flat plate; needs radius
    transparency: float | None = None   # 1/mu in mm of a thick flat plate in reflection: the rays
    #                                  come from below its surface on average; needs radius
    radius: float | None = None
    offset: tuple | None = None      # of a capillary from the centre, in mm: to the side where
    #                                  2theta grows, and towards the source; needs radius
    muR: float = 0.0                 # cylinder absorption
    background: np.ndarray = None    # Chebyshev coefficients, or how many to start from
    points: list = None              # fixed background, interpolated between these points
    limits: tuple = (-np.inf, np.inf)
    exclude: tuple = ()
    window: float = 40.0
    phases: dict = field(default_factory=dict)
    abs_width: bool | str = False    # take |U tan^2 + V tan + W| where it is negative; "zero": 0
    emission: object = None          # lines (wavelength, intensity, FWHM in mA), or a name
    instrument: object = None        # what the diffractometer adds: see fundamental.py
    weight: float = 1.0              # how much its points count beside the other patterns'
    simpson: int = 31                # points of the rule for the asymmetry `howard`
    plate: str | None = None         # a flat sample: "transmission" or "reflection", with
    mut: float = 0.0                 # mu times its thickness
    orientation: dict | None = None  # of the sample, for its texture; without it z of the sample
    #                                  is along every diffraction vector
    slit: str = "fixed"              # "variable": the divergence follows the angle, so that the
    #                                  illuminated length stays the same
    background_function: str = "chebyshev"
    background_inverse: float | None = None
    background_peaks: list | None = None     # see background.py
    background_debye: list | None = None
    background_measured: tuple | None = None     # ((x, y), scale)
    difference: object = None        # a pattern was taken off this one: see difference.py

    PROFILE = ("U", "V", "W", "X", "Y", "SHL")
    SKEW = ("asym1", "asym2", "asym3", "asym4")     # there only if one of them is given
    OWN = ("U", "V", "W")
    axis_name, unit = "2theta", "deg"
    across, upward, signed = "2θ (degrees)", "intensity", False

    def __post_init__(self):
        self.line_width = self._trials = None
        if self.emission is not None:
            self._emit()
        elif self.wavelength is None:
            raise ValueError("a pattern needs a wavelength or an emission spectrum")
        if self.instrument is not None and not isinstance(self.instrument, Instrument):
            self.instrument = Instrument(**self.instrument)
        self.wavelength = tuple(np.atleast_1d(self.wavelength).astype(float))
        self.nominal = self.wavelength[0]
        self.ratio = tuple(np.atleast_1d(self.ratio).astype(float))
        if len(self.ratio) != len(self.wavelength) - 1:
            raise ValueError("give one intensity ratio for each wavelength after the first")
        known = (*self.PROFILE, "Z", "howard", *self.SKEW)
        if set(self.profile) - set(known):
            raise ValueError(f"profile: known terms are {', '.join(known)}")
        if "W" not in self.profile and self.line_width is None:
            raise ValueError("profile: W is needed as a starting width (degrees squared)")
        used = self.PROFILE + tuple(n for n in ("Z", "howard") if n in self.profile) \
            + (self.SKEW if set(self.profile) & set(self.SKEW) else ())
        self.profile = {k: float(self.profile.get(k, 0.0)) for k in used}
        if "howard" in used:
            if self.profile["SHL"] or "asym1" in self.profile or self.instrument is not None:
                raise ValueError("profile: 'howard' goes with no other asymmetry")
            del self.profile["SHL"]
            Howard(0, self.simpson)
        if self.instrument is not None:
            if self.profile["SHL"] or "asym1" in self.profile:
                raise ValueError("instrument: the asymmetry comes from it; leave out SHL and asym")
            del self.profile["SHL"]
            self.radius = self.radius or self.instrument.terms["radius"]
        if self.displacement is not None and not self.radius:
            raise ValueError("a sample displacement needs the goniometer radius in mm")
        if self.transparency is not None:
            if not self.radius:
                raise ValueError("the transparency of a sample needs the goniometer radius in mm")
            if self.instrument is not None and self.instrument.terms.get("mu"):
                raise ValueError("the transparency of the sample is given twice: leave out either "
                                 "`transparency` or `mu` of the instrument")
        if self.offset is not None:
            self.offset = tuple(float(v) for v in self.offset)
            if len(self.offset) != 2 or not self.radius:
                raise ValueError("offset: two numbers in mm, and the goniometer radius")
        if self.plate not in (None, "transmission", "reflection"):
            raise ValueError("plate: transmission or reflection")
        if self.plate and self.muR:
            raise ValueError("the sample is a cylinder (muR) or a plate, not both")
        if self.slit not in ("fixed", "variable"):
            raise ValueError("slit: fixed or variable")
        if any(own.get("thickness") if isinstance(own, dict) else own and own.thickness
               for own in self.phases.values()) and self.radiation != "electron":
            raise ValueError("the thickness of the crystallites is for electrons")
        if self.polarization is None:
            self.polarization = 1.0 if self.radiation == "xray" else 0.0
        self._select()

    def _emit(self):
        """Wavelengths, ratios and widths from the emission spectrum."""
        if self.wavelength is not None or len(self.ratio):
            raise ValueError("give the emission spectrum or the wavelength and ratio, not both")
        if isinstance(self.emission, str):
            if self.emission not in EMISSION:
                raise ValueError(f"emission: known names are {', '.join(EMISSION)}")
            self.emission = EMISSION[self.emission]
        lines = np.array(self.emission, float)
        if lines.ndim != 2 or lines.shape[1] != 3 or (lines[:, :2] <= 0).any() \
                or (lines[:, 2] < 0).any():
            raise ValueError("emission: each line is [wavelength, intensity, width in mA]")
        lines = lines[np.argsort(-lines[:, 1], kind="stable")]
        self.wavelength, self.line_width = tuple(lines[:, 0]), tuple(lines[:, 2])
        self.ratio = tuple(lines[1:, 1] / lines[0, 1])

    def ratio_names(self):
        """ratio, or with more than two wavelengths ratio2, ratio3 and so on."""
        n = len(self.ratio)
        return ["ratio"] if n == 1 else [f"ratio{k}" for k in range(2, n + 2)]

    def aberrations(self):
        if "howard" in self.profile:
            return Howard(self.profile["howard"], self.simpson)
        return self.profile["SHL"] if self.instrument is None else self.instrument

    def microstructure(self, name):
        """What the sample adds to the widths of a phase, if the emission spectrum says how wide
        the lines would be without: {"Lorentzian": (size, strain), "Gaussian": ...}. The size is
        lambda / (FWHM cos(theta)) in nm, and the strain the FWHM of delta d / d in per cent.
        None where the sample does not broaden."""
        if self.line_width is None:
            return {}
        own = self.phases[name]
        prof = self.terms(own)
        size = max(prof["W"], 0.0)          # size / cos is size (1 + tan^2) in the square
        out = {}
        for kind, a, b in (("Lorentzian", prof["X"] + own.X, prof["Y"] + own.Y),
                           ("Gaussian", np.sqrt(size), np.sqrt(max(prof["U"] - size, 0.0)))):
            sizes = DEG * self.wavelength[0] / (10 * a) if a > 1e-3 else None
            strain = 50 * b / DEG if b > 1e-3 else None
            if sizes or strain:
                out[kind] = sizes, strain
        return out

    def trials(self):
        """(name, two values, the aberrations with each), for numerical derivatives."""
        if "howard" in self.profile:
            values = [self.profile["howard"] + h for h in (1e-4, -1e-4)]
            return [("howard", values, [Howard(v, self.simpson) for v in values])]
        if self.instrument is None:
            shl = self.profile["SHL"]
            h = max(1e-5, 1e-3 * shl)
            values = shl + h, max(shl - h, 0.0)
            return [("SHL", values, values)]
        if self._trials is None or self._trials[0] != self.instrument.terms:
            out = []
            for name, v in self.instrument.parameters().items():
                values = 1.01 * v, 0.99 * v
                out.append((name, values, [self.instrument.changed(name.split(":")[1], u)
                                           for u in values]))
            self._trials = dict(self.instrument.terms), out
        return self._trials[1]

    def parameters(self, phases):
        p = {"wavelength": self.wavelength[0], "zero": self.zero,
             **dict(zip(self.ratio_names(), self.ratio))}
        if self.displacement is not None:
            p["displacement"] = self.displacement
        if self.transparency is not None:
            p["transparency"] = self.transparency
        if self.offset is not None:
            p["offset_x"], p["offset_y"] = self.offset
        p.update(self.profile)
        if self.instrument is not None:
            p.update(self.instrument.parameters())
        if self.plate:
            p["mut"] = self.mut
        p.update(self._background_parameters())
        for ph in phases:
            own = self.phases[ph.name]
            if not ph.lebail:
                p[f"{ph.name}:scale"] = own.scale
            p[f"{ph.name}:X"], p[f"{ph.name}:Y"] = own.X, own.Y
            p.update(self._own_parameters(ph.name))
            if own.axis is not None:
                p[f"{ph.name}:r"] = own.r
            if own.roughness:
                p[f"{ph.name}:rough1"], p[f"{ph.name}:rough2"] = own.rough1, own.rough2
            if own.thickness and not ph.lebail:
                p[f"{ph.name}:thickness"] = own.thickness
        return p

    def assign(self, p, phases):
        first = p["wavelength"]
        self.wavelength = tuple(w * first / self.wavelength[0] for w in self.wavelength)
        self.ratio = tuple(p[k] for k in self.ratio_names())
        self.zero, self.displacement = p["zero"], p.get("displacement")
        self.transparency = p.get("transparency")
        if self.offset is not None:
            self.offset = p["offset_x"], p["offset_y"]
        if self.instrument is not None:
            self.instrument.assign(p)
        self.profile = {k: p[k] for k in self.profile}
        self.mut = p.get("mut", self.mut)
        self._assign_background(p)
        for ph in phases:
            own = self.phases[ph.name]
            own.X, own.Y = p[f"{ph.name}:X"], p[f"{ph.name}:Y"]
            for key in "rough1", "rough2", "thickness":
                setattr(own, key, p.get(f"{ph.name}:{key}", getattr(own, key)))
            self._assign_own(ph.name, p)
            own.scale, own.r = p.get(f"{ph.name}:scale"), p.get(f"{ph.name}:r", 1.0)

    def smax(self):
        """sin(theta)/lambda up to which reflections contribute."""
        beyond = min(1.0, 0.05 * (self.x[-1] - self.x[0]))
        top = min(self.x[-1] - self.zero + beyond, 179.9)
        return np.sin(np.radians(top / 2)) / min(self.wavelength)

    def lorentz(self, theta):
        """Lorentz and polarisation factors."""
        return (1 + self.polarization * np.cos(2 * theta) ** 2) / (1 + self.polarization) \
            / (np.sin(theta) ** 2 * np.cos(theta))

    def sample(self, theta, own):
        """What the shape and the surface of the sample take from the intensity."""
        out = cylinder_transmission(self.muR, theta)
        s, c = np.sin(theta), np.cos(theta)
        if self.slit == "variable":
            out = out * s
        if self.plate == "transmission":    # it bisects the beams, and more of it is in them
            out = out * np.exp(-self.mut * (1 / c - 1)) / c
        elif self.plate and self.mut > 0:
            out = out * -np.expm1(-2 * self.mut / s)
        if own.roughness:
            out = out * roughness(own.roughness, own.rough1, own.rough2, s)
        return out

    def _momentum(self):
        return 4 * np.pi * np.sin(np.radians(self.x - self.zero) / 2) / self.wavelength[0]

    def bragg(self, length):
        return np.arcsin(np.minimum(np.asarray(length) * self.wavelength[0] / 2, 1.0))

    def nominal_position(self, length):
        """2theta (first wavelength, no zero) of reflections with 1/d = length; nan beyond 180."""
        s = length * self.wavelength[0] / 2
        return 2 * np.degrees(np.arcsin(np.where(s < 1, s, np.nan)))


@dataclass
class TofPattern(_Measured):
    """One bank of a time-of-flight neutron diffractometer.

    With d in Angstrom and T in microseconds a peak lies at
        T = zero + difC d + difA d^2 + difB / d,
    rises as exp(alpha T) and decays as exp(-beta T), with alpha = alpha0 + alpha1 / d and
    beta = beta0 + beta1 / d^4 + betaq / d^2, and has the Gaussian variance
    sig0 + sig1 d^2 + sig2 d^4 + sigq / d (and + sigd / d^2 if that is given) and the Lorentzian
    FWHM gam0 + gam1 d + gam2 d^2. Where these turn negative the refinement stops; with
    `abs_width` their absolute values are taken, or with "zero" none at all.

    `gsas_shape` puts the rise of the Lorentzian part behind the peak, where it is a second decay.
    GSAS-II calculates peaks so, and the instrument parameters calibrated with it need the same.

    With `wcross` the neutrons are a mixture (function 10 of FullProf; GSAS's 4 is the same idea):
    n = erfc(wcross (tcross - 1/d)) / 2 of them are epithermal, the others thermal, and
        T = n (zero + difC d + difA d^2 + difB / d) + (1 - n) (zerot + difCt d - difBt / d),
        1 / alpha = n (alpha0 + alpha1 d) + (1 - n) (alpha0t - alpha1t / d),
    and 1 / beta likewise. The widths are as above, and so are alpha and beta if none of their
    thermal terms is given.
    """
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    two_theta: float                 # of the bank, degrees
    name: str = ""
    radiation: str = "neutron"
    profile: dict = field(default_factory=dict)
    zero: float = 0.0
    muR: float = 0.0                 # cylinder absorption at 1 Angstrom; goes as the wavelength
    background: np.ndarray = None
    points: list = None
    limits: tuple = (-np.inf, np.inf)
    exclude: tuple = ()
    window: float = 20.0             # reach of a peak, in widths; its tails are added
    phases: dict = field(default_factory=dict)
    abs_width: bool | str = False
    weight: float = 1.0
    background_function: str = "chebyshev"
    background_inverse: float | None = None
    background_peaks: list | None = None     # see background.py
    background_debye: list | None = None
    background_measured: tuple | None = None     # ((x, y), scale)
    difference: object = None        # a pattern was taken off this one: see difference.py
    gsas_shape: bool = False
    orientation: dict | None = None  # of the sample, for its texture: see Pattern

    PROFILE = ("difC", "difA", "difB", "alpha0", "alpha1", "beta0", "beta1", "betaq",
               "sig0", "sig1", "sig2", "sigq", "gam0", "gam1", "gam2")
    EXTRA = ("sigd",)                # there only if it is given
    OWN = PROFILE[8:]
    THERMAL = ("wcross", "tcross", "zerot", "difCt", "difBt", "alpha0t", "alpha1t",
               "beta0t", "beta1t")
    axis_name, unit = "time of flight", "us"
    across, upward, signed = "time of flight (µs)", "intensity", False
    nominal = None                   # no single wavelength

    def __post_init__(self):
        if self.radiation != "neutron":
            raise ValueError("a time-of-flight pattern is a neutron pattern")
        if not 0 < self.two_theta <= 180:
            raise ValueError("two_theta of the bank must be between 0 and 180 degrees")
        known = self.PROFILE + self.EXTRA + self.THERMAL
        if set(self.profile) - set(known):
            raise ValueError(f"profile: known terms are {', '.join(known)}")
        self.mixed = bool(set(self.profile) & set(self.THERMAL))
        self.mixed_edges = any(self.profile.get(k) for k in self.THERMAL[5:])
        if self.mixed_edges and self.profile.get("betaq"):
            raise ValueError("profile: betaq does not go with thermal terms of alpha and beta")
        if self.mixed and not (self.profile.get("wcross", 0) > 0 and self.profile.get("difCt")):
            raise ValueError("profile: thermal neutrons need wcross, which is positive, and difCt")
        self.profile = {k: float(self.profile.get(k, 0.0))
                        for k in self.PROFILE + self.THERMAL * self.mixed
                        + self.EXTRA * bool(set(self.profile) & set(self.EXTRA))}
        for terms in (("difC",), ("alpha0", "alpha1"), ("beta0", "beta1", "betaq"),
                      ("sig0", "sig1", "sig2", "sigq", "sigd")):
            if not any(self.profile.get(k) for k in terms):
                raise ValueError(f"profile: {' or '.join(terms)} is needed as a starting value")
        self._select()
        if self.position(self._d(self.x[0])) > self.x[0] + 1e-6 * abs(self.x[0]):
            raise ValueError("zero, difC, difA and difB do not give a d-spacing for every point")

    def parameters(self, phases):
        p = {"zero": self.zero, "muR": self.muR, **self.profile, **self._background_parameters()}
        for ph in phases:
            own = self.phases[ph.name]
            if not ph.lebail:
                p[f"{ph.name}:scale"] = own.scale
            p.update({f"{ph.name}:{k}": getattr(own, k) for k in ("X", "Y", "S")})
            p.update(self._own_parameters(ph.name))
            if own.extinction is not None and not ph.lebail:
                p[f"{ph.name}:extinction"] = own.extinction
            if own.axis is not None:
                p[f"{ph.name}:r"] = own.r
        return p

    def assign(self, p, phases):
        self.zero, self.muR = p["zero"], p["muR"]
        self.profile = {k: p[k] for k in self.profile}
        self._assign_background(p)
        for ph in phases:
            own = self.phases[ph.name]
            own.X, own.Y, own.S = (p[f"{ph.name}:{k}"] for k in ("X", "Y", "S"))
            self._assign_own(ph.name, p)
            own.scale, own.r = p.get(f"{ph.name}:scale"), p.get(f"{ph.name}:r", 1.0)
            own.extinction = p.get(f"{ph.name}:extinction", own.extinction)

    def position(self, d):
        """Time of flight of a peak at d."""
        c = self.profile
        out = self.zero + c["difC"] * d + c["difA"] * d**2 + c["difB"] / d
        if self.mixed:
            n = self.epithermal(d)
            out = n * out + (1 - n) * (c["zerot"] + c["difCt"] * d - c["difBt"] / d)
        return out

    def epithermal(self, d):
        """Share of epithermal neutrons in a peak at d."""
        return 0.5 * erfc(self.profile["wcross"] * (self.profile["tcross"] - 1 / d))

    def edges(self, d):
        """alpha and beta, the rates at which peaks at d rise and decay."""
        c = self.profile
        if not self.mixed_edges:
            return (c["alpha0"] + c["alpha1"] / d,
                    c["beta0"] + c["beta1"] / d**4 + c["betaq"] / d**2)
        n = self.epithermal(d)
        with np.errstate(divide="ignore"):
            return tuple(1 / (n * (c[t + "0"] + c[t + "1"] * d)
                              + (1 - n) * (c[t + "0t"] - c[t + "1t"] / d))
                         for t in ("alpha", "beta"))

    def edge_slopes(self, name, d):
        """Derivatives of the position, alpha and beta of a mixture by one of its terms."""
        kept = self.profile, self.zero
        value = self.zero if name == "zero" else self.profile[name]
        h, out = 1e-6 * max(abs(value), 1e-3), []
        for v in (value + h, value - h):
            if name == "zero":
                self.zero = v
            else:
                self.profile = {**kept[0], name: v}
            out.append(np.array([self.position(d), *self.edges(d)]))
            self.profile, self.zero = kept
        return (out[0] - out[1]) / (2 * h)

    def _d(self, T):
        """d-spacing at T, by Newton's method from the linear term."""
        c = self.profile
        d = (T - self.zero) / c["difC"]
        if self.mixed:                      # the time need not rise evenly
            grid = np.geomspace(0.02, 100, 5000)
            d = np.interp(T, np.maximum.accumulate(self.position(grid)), grid)
        for _ in range(20):
            h = 1e-5 * d
            slope = (self.position(d + h) - self.position(d - h)) / (2 * h) if self.mixed \
                else c["difC"] + 2 * c["difA"] * d - c["difB"] / d**2
            d = d - (self.position(d) - T) / slope
        return d

    def _momentum(self):
        return 2 * np.pi / self._d(self.x)

    def smax(self):
        """sin(theta)/lambda up to which reflections contribute."""
        return 0.5 / self.d_range()[0]

    def d_range(self):
        """Shortest and longest d whose peaks reach the measured points: 1 to 10 % beyond the
        ends, by the width of the broadest phase and the decay there."""
        c, d = self.profile, self._d(self.x[[0, -1]])
        width = 0
        for own in [InPattern(), *self.phases.values()]:
            _, _, variance, L = self.shape(d, own, False)
            width = np.maximum(width, np.sqrt(8 * np.log(2) * np.maximum(variance, 0))
                               + np.maximum(L, 0))
        # peaks below the range enter it with their decay, those above with their rise
        rate = np.array([self.edges(d[0])[1], self.edges(d[1])[0]])
        decay = np.where(rate > 0, 8 / np.where(rate > 0, rate, 1), 0)
        reach = np.clip((5 * width + decay) / (c["difC"] * d), 0.01, 0.1)
        return d[0] * (1 - reach[0]), d[1] * (1 + reach[1])

    def bragg(self, length):
        return np.full(np.shape(length), np.radians(self.two_theta / 2))

    def nominal_position(self, length):
        return self.position(1 / length)

    def wavelengths(self, d):
        return 2 * d * np.sin(np.radians(self.two_theta / 2))

    def strain_width(self, d, spread):
        """FWHM of peaks at d from strain that spreads 1/d^2 by 0.01 `spread`."""
        return 0.005 * abs(self.profile["difC"]) * d**3 * spread

    def variance(self, d, own):
        """The Gaussian variance of peaks at d, before strain."""
        c = self.terms(own)
        return c["sig0"] + c["sig1"] * d**2 + (c["sig2"] + own.S) * d**4 + c["sigq"] / d \
            + c.get("sigd", 0.0) / d**2

    def shape(self, d, own, check=True, spread=None, along=None):
        """alpha, beta, Gaussian variance and Lorentzian FWHM of peaks at d."""
        c = self.terms(own)
        X, Y = own.widths(along)[0]
        out = (*self.edges(d), self.variance(d, own),
               c["gam0"] + (c["gam1"] + Y) * d + (c["gam2"] + X) * d**2)
        if self.abs_width:
            out = (*out[:2], mended(out[2], self.abs_width, 1e-3, 1.0)[0],
                   mended(out[3], self.abs_width)[0])
        if check:
            for value, name in zip(out[:3], ("alpha", "beta", "the Gaussian variance")):
                if (value <= 0).any():
                    raise ValueError(f"{name} is not positive at d = {d[np.argmin(value)]:.3f}")
            if (out[3] < 0).any():
                raise ValueError(f"the Lorentzian width is negative at d = "
                                 f"{d[np.argmin(out[3])]:.3f}")
        if spread is not None:
            width = self.strain_width(d, spread)
            out = (*out[:2], out[2] + ((1 - own.eta) * width) ** 2 / (8 * np.log(2)),
                   out[3] + own.eta * width)
        return out

    def factor(self, d):
        """Lorentz factor times absorption: d^4 sin(theta) A(mu R lambda)."""
        theta = np.radians(self.two_theta / 2)
        return d**4 * np.sin(theta) * self.transmission(self.muR * self.wavelengths(d))

    def transmission(self, muR):
        """cylinder_transmission at the angle of the bank for many values of mu R: a Chebyshev
        interpolation of its logarithm, which is all but exact."""
        if not np.any(muR):
            return np.ones(np.shape(muR))
        edge = 1.02 * max(muR.max(), 0.0) + 1e-6, 1.02 * min(muR.min(), 0.0) - 1e-6
        middle, half = (edge[0] + edge[1]) / 2, (edge[0] - edge[1]) / 2
        node = np.cos(np.pi * (np.arange(16) + 0.5) / 16)
        value = np.log(_transmission(middle + half * node, np.radians(self.two_theta / 2)))
        fit = np.polynomial.chebyshev.chebfit(node, value, 15)
        return np.exp(np.polynomial.chebyshev.chebval((muR - middle) / half, fit))


def mended(value, how, least=0.0, soft=1e-6):
    """A width that may not be negative, and its slope: the absolute value, or none for "zero"."""
    if how == "zero":                       # rounded off, or no least squares would end there
        root = np.hypot(value, soft)
        return (value + root) / 2 + least, (1 + value / root) / 2
    return np.maximum(abs(value), least), np.where(value < 0, -1.0, 1.0)


def roughness(model, a, b, s):
    """Loss at small angles from a rough surface, 1 at theta = 90 degrees; s = sin(theta).
    Suortti, J. Appl. Cryst. 5, 325 (1972); Pitschke, Hermann & Mattern, Powder Diffr. 8, 74
    (1993)."""
    if model == "suortti":
        return (a + (1 - a) * np.exp(-b / s)) / (a + (1 - a) * np.exp(-b))
    return (1 - a / s * (1 - b / s)) / (1 - a * (1 - b))


def blackman(A):
    """Integrated intensity of a crystal of any orientation from two-beam theory, over the
    kinematical one: (1/A) int_0^A J0(2x) dx, with A = lambda |F| t / V of the relativistic
    electron. And d ln / d ln A."""
    A = np.maximum(np.asarray(A, float), 1e-9)
    value = itj0y0(2 * A)[0] / (2 * A)
    return value, j0(2 * A) / value - 1


def extinction(x, two_theta):
    """Sabine's extinction in a powder (Acta Cryst. A44, 368 (1988)) and its derivative by x:
    the Bragg and Laue limits, weighted by sin^2(theta) and cos^2(theta)."""
    x = np.asarray(x, float)
    if (x < 0).any():
        raise ValueError("the extinction parameter is negative")
    s2 = np.sin(np.radians(two_theta / 2)) ** 2
    bragg, dbragg = (1 + x) ** -0.5, -0.5 * (1 + x) ** -1.5
    # The Laue limit is exp(-x) (I0(x) + I1(x)); his series in x and 1/x are its expansions
    i0, i1 = ive(0, x), ive(1, x)
    laue = i0 + i1
    dlaue = np.where(x > 1e-8, -i1 / np.where(x > 1e-8, x, 1), -0.5)
    return s2 * bragg + (1 - s2) * laue, s2 * dbragg + (1 - s2) * dlaue


@lru_cache(maxsize=32)
def _transmissions(muR):
    """Of a cylinder, on a grid of angles: (angles, transmissions)."""
    grid = np.linspace(0, np.pi / 2, 91)
    return grid, np.array([_transmission(np.array([muR]), t)[0] for t in grid])


def cylinder_transmission(muR, theta):
    """Transmission of a cylinder in the equatorial plane, integrated over its cross-section."""
    if not muR:
        return np.ones(np.shape(theta))
    return np.interp(theta, *_transmissions(float(muR)))


def _transmission(muR, theta):
    """The same for an array of mu R at one angle."""
    node, w = np.polynomial.legendre.leggauss(40)
    r, wr = (node + 1) / 2, w / 2
    phi = 2 * np.pi * np.arange(80) / 80
    x, y = (r[:, None] * np.cos(phi)).ravel(), (r[:, None] * np.sin(phi)).ravel()
    weight = np.repeat(wr * r, 80) * 2 * np.pi / 80 / np.pi

    def path(ux, uy):                       # distance to the surface along (ux, uy)
        b = x * ux + y * uy
        return -b + np.sqrt(b * b + 1 - x * x - y * y)
    total = path(-1.0, 0.0) + path(np.cos(2 * theta), np.sin(2 * theta))
    return np.exp(-np.outer(muR, total)) @ weight
