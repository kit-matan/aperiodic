"""Small-angle scattering: particles of many sizes, how close they stand, and power laws.

Q = 4 pi sin(theta) / lambda in 1/A, lengths in A, intensities in 1/cm. Particles of volume V and
form factor F fill a part `volume` of the sample; if f(r) is the part of that volume per unit of
the radius r,

    I(Q) = volume contrast S(Q) int f(r) V(r) <F(Q, r)^2> dr + background

with the contrast, the square of the difference of the scattering length densities, in 10^20
cm^-4, so that a factor 10^-4 is left. <> is the mean over all directions of the particle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
from functools import cache
import math
from pathlib import Path
import re

import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.special import erf, j1

from .neutrons import atomic_weight
from .scattering import scattering_factor

R0 = 0.28179403                      # classical electron radius, 10^-12 cm
SHAPES = ("sphere", "spheroid", "cylinder", "shell")
SIZES = {"lognormal": ("radius", "width", "smallest"), "gaussian": ("radius", "width"),
         "schulz": ("radius", "width"), "ripening": ("radius",), "single": ("radius",)}
CURVES = {"unified": ("guinier", "gyration", "porod", "power", "cutoff"),
          "porod": ("porod", "power", "cutoff"),
          "peak": ("area", "position", "fwhm", "lorentz")}
PACKING = {"none": (), "hard": ("packed", "contact"), "sticky": ("packed", "contact", "stick"),
           "shells": ("packed", "contact")}
SETTINGS = ("title", "file", "limits", "errors", "radiation", "wavelength", "slit", "scale",
            "substances", "matrix", "background", "components", "free")
COMPONENT = {"type", "of", "shape", "aspect", "length", "core", "core_of", "packing", "volume",
             *(k for t in (SIZES, CURVES, PACKING) for v in t.values() for k in v)}
DEFAULTS = {"width": 0.3, "smallest": 0.0, "power": 4.0, "cutoff": 0.0, "lorentz": 0.0,
            "aspect": 1.0, "length": 0.0, "core": 0.5, "stick": 0.2}
# what may be nothing or less
OPTIONAL = {"smallest", "cutoff", "lorentz", "length"}
SIGNED = {"cutoff", "smallest", "length", "background", "lorentz", "core"}


# Substances ------------------------------------------------------------------------------------
def composition(formula):
    """{element: number} of a formula such as Ca5(PO4)3F, or [10B]4C with an isotope."""
    text = formula.replace(" ", "")
    stack, k = [{}], 0
    while k < len(text):
        m = re.compile(r"([A-Z][a-z]?|\[\d+[A-Z][a-z]?\])(\d*\.?\d*)|(\()|\)(\d*\.?\d*)").match(text, k)
        if not m:
            raise ValueError(f"'{formula}' is not a formula")
        k = m.end()
        if m.group(1):
            a = re.sub(r"\[(\d+)(\w+)\]", r"\2\1", m.group(1))                 # [10B] is B10
            stack[-1][a] = stack[-1].get(a, 0) + float(m.group(2) or 1)
        elif m.group(3):
            stack.append({})
        elif len(stack) == 1:
            raise ValueError(f"'{formula}': a bracket is not open")
        else:
            for a, n in stack.pop().items():
                stack[-1][a] = stack[-1].get(a, 0) + n * float(m.group(4) or 1)
    if len(stack) > 1 or not stack[0]:
        raise ValueError(f"'{formula}' is not a formula")
    return stack[0]


def length_density(what, radiation="xray", wavelength=None):
    """Scattering length density, 10^10 cm^-2, of {formula, density} (g/cm^3) or {sld}."""
    import gemmi
    if what is None:
        return 0.0
    if not isinstance(what, dict) or not ({"sld"} == set(what)
                                          or {"formula", "density"} == set(what)):
        raise ValueError(f"substance {what}: give formula and density, or sld")
    if "sld" in what:
        return complex(what["sld"])
    atoms = composition(what["formula"])
    weight = sum(n * atomic_weight(a) for a, n in atoms.items())
    volume = weight / float(what["density"]) / 0.602214076                      # A^3
    unit = 0.1 if radiation == "neutron" else R0                                # 10^-12 cm
    b = sum(n * complex(scattering_factor(a, 0.0, radiation, wavelength)) for a, n in atoms.items())
    if radiation == "xray":         # exactly Z, not the sum of a table's terms
        b += sum(n * (gemmi.Element(a.rstrip("0123456789")).atomic_number - complex(scattering_factor(a, 0.0)))
                 for a, n in atoms.items())
    return b * unit / volume * 100


# Sizes -----------------------------------------------------------------------------------------
def sizes(kind, p, points=200):
    """Radii and the part of the volume at each, which add up to one."""
    r = p["radius"]
    if kind == "single":
        return np.array([r]), np.ones(1)
    if kind == "lognormal":                 # ln((r - smallest) / radius) is normal
        t = np.linspace(-4.5, 4.5, points)
        return p["smallest"] + r * np.exp(p["width"] * t), _parts(np.exp(-t * t / 2))
    if kind == "gaussian":
        t = np.linspace(max(-4.5, -0.999 * r / p["width"]), 4.5, points)
        return r + p["width"] * t, _parts(np.exp(-t * t / 2))
    if kind == "schulz":                    # mean `radius`, esd `width`
        z = (r / p["width"])**2             # the gamma distribution of this shape
        s = p["width"] / r
        x = np.linspace(max(1 - 5 * s, 1e-3), 1 + 7 * s, points)
        return r * x, _parts(np.exp((z - 1) * np.log(x) - z * (x - 1)))
    # Lifshitz, Slyozov and Wagner: grains that grow at the cost of smaller ones
    x = (np.arange(points) + 0.5) / points * 1.5
    y = x**2 * (3 / (3 + x))**(7 / 3) * (1.5 / (1.5 - x))**(11 / 3) * np.exp(x / (x - 1.5))
    return r * x, _parts(y * x**3)          # it is known by number; here by volume


def _parts(y):
    return y / y.sum()


# Shapes ----------------------------------------------------------------------------------------
def _ball(x):
    """The amplitude of a sphere, 3 (sin x - x cos x) / x^3."""
    small = np.abs(x) < 0.02
    x = np.where(small, 1.0, x)
    return np.where(small, 1.0, 3 * (np.sin(x) - x * np.cos(x)) / x**3)


def _balls(x, dx):
    """The square of that, its waves averaged from x - dx / 2 to x + dx / 2: large spheres of
    many sizes have none left."""
    small = x < 0.5
    v = np.where(small, 1.0, x)
    s, c = np.sin(2 * v), np.cos(2 * v)
    fade = np.sinc(dx / np.pi)
    wave = 9 * ((1 + v * v) / 2 + fade * ((v * v - 1) / 2 * c - v * s)) / v**6
    return np.where(small, _ball(x)**2, wave)


@cache
def _nodes(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def volume_of(r, shape="sphere", aspect=1.0, length=0.0):
    if shape == "cylinder":
        return np.pi * r**2 * (length or 2 * r * aspect)
    return 4 / 3 * np.pi * r**3 * (aspect if shape == "spheroid" else 1)


def form(q, r, shape="sphere", aspect=1.0, length=0.0, core=0.0, inner=0.0, spacing=None):
    """<F^2> at [q, radius]. A shell has a core of radius `core` r, whose contrast is `inner`
    times that of the shell, which is taken as one."""
    x = np.multiply.outer(q, r)
    if shape == "sphere":
        return _balls(x, x * spacing) if spacing is not None else _ball(x)**2
    if shape == "shell":
        return (_ball(x) + (inner - 1) * core**3 * _ball(core * x))**2
    if length:
        return _turned(x, np.multiply.outer(q, np.full(len(r), length / 2)), shape)
    # these know Q and r only by their product: from a table, if that is shorter
    n = int(x.max() / 0.05) + 5
    if n > x.size:
        return _turned(x, x * aspect, shape)
    at = np.arange(n) * 0.05
    fall = 1 + at**4
    return CubicSpline(at, _turned(at, at * aspect, shape) * fall)(x) / (1 + x**4)


def _turned(across, along, shape):
    """The mean over all directions for Q r at right angles to the axis, and along it."""
    out = np.zeros(across.shape)
    # long ones are seen along the axis or not, within a narrow angle
    cos, weight = _nodes(64 + 32 * int(min(max(across.max(), along.max()), 1000) / 32))
    for c, w in zip(cos, weight):
        if shape == "spheroid":             # half axes r, r, aspect r
            out += w * _ball(np.sqrt(across**2 * (1 - c * c) + (along * c)**2))**2
        else:
            v = np.maximum(across * math.sqrt(1 - c * c), 1e-9)
            out += w * (np.sinc(along * c / np.pi) * 2 * j1(v) / v)**2
    return out


# How the particles stand -----------------------------------------------------------------------
def packing(q, kind, p):
    """The structure factor S(Q)."""
    if kind == "none":
        return np.ones(len(q))
    if kind == "shells":                    # each has `packed` neighbours or so near `contact`
        return 1 / (1 + p["packed"] * _ball(q * p["contact"]))
    return baxter(2 * q * p["contact"], p["packed"], p["stick"] if kind == "sticky" else None)


def baxter(x, packed, stick=None):
    """S(Q) of spheres that touch at a distance d, with x = Q d, after Percus and Yevick; with
    `stick`, Baxter's tau, they also attract each other where they touch."""
    f = packed
    if not 0 < f < 0.74:
        raise ValueError("packed is a volume fraction between 0 and 0.74")
    lam = 0.0
    if stick is not None:
        a, b, c = f / 12, -(stick + f / (1 - f)), (1 + f / 2) / (1 - f)**2
        root = b * b - 4 * a * c
        if root < 0:
            raise ValueError(f"no such liquid exists: packed {f:.3g} with stick {stick:.3g}")
        lam = 2 * c / (-b + math.sqrt(root))
    mu = lam * f * (1 - f)
    a = (1 + 2 * f - mu) / (1 - f)**2
    b = (mu - 3 * f) / (2 * (1 - f)**2)
    # 1 - 12 f int_0^1 (a (t^2 - 1) / 2 + b (t - 1) + lam / 12) exp(ixt) dt
    x = np.asarray(x, float)
    small = x < 0.1
    v = np.where(small, 1.0, x)
    e = np.exp(1j * v)
    i0 = (e - 1) / (1j * v)
    i1 = (e - i0) / (1j * v)
    i2 = (e - 2 * i1) / (1j * v)
    if small.any():
        terms = [sum((1j * x)**n / math.factorial(n) / (n + k + 1) for n in range(8))
                 for k in range(3)]
        i0, i1, i2 = (np.where(small, t, i) for t, i in zip(terms, (i0, i1, i2)))
    Q = 1 - 12 * f * (a / 2 * (i2 - i0) + b * (i1 - i0) + lam / 12 * i0)
    return 1 / np.abs(Q)**2


# The model -------------------------------------------------------------------------------------
def curve(q, kind, p):
    """What has no particles: a level of Beaucage's unified fit, a power law, or a peak."""
    if kind == "peak":
        x = (q - p["position"]) / p["fwhm"]
        gauss = math.sqrt(4 * math.log(2) / np.pi) * np.exp(-4 * math.log(2) * x * x)
        lorentz = 2 / np.pi / (1 + 4 * x * x)
        return p["area"] / p["fwhm"] * (p["lorentz"] * lorentz + (1 - p["lorentz"]) * gauss)
    end = np.exp(-(q * p["cutoff"])**2 / 3)
    if kind == "porod":
        return p["porod"] * q**-p["power"] * end
    x = q * p["gyration"]
    level = p["porod"] * (erf(x / math.sqrt(6))**3 / q)**p["power"] * end
    return p["guinier"] * np.exp(-x * x / 3) + level


@dataclass
class Component:
    name: str
    type: str
    values: dict
    of: str | None = None
    core_of: str | None = None
    shape: str = "sphere"
    packing: str = "none"
    contrast: float = 0.0
    inner: float = 0.0

    def __call__(self, q):
        p = self.values
        if self.type in CURVES:
            return curve(q, self.type, p)
        r, part = sizes(self.type, p)
        spacing = np.gradient(r) / r if len(r) > 1 else np.zeros(1)
        extra = {k: p[k] for k in ("aspect", "length", "core") if k in p}
        volume = volume_of(r, self.shape, p.get("aspect", 1.0), p.get("length", 0.0))
        F = form(q, r, self.shape, inner=self.inner, spacing=spacing, **extra)
        out = 1e-4 * p["volume"] * self.contrast * (F @ (part * volume))
        return out * packing(q, self.packing, p) if self.packing != "none" else out


def _component(name, block):
    block = dict(block)
    kind = block.pop("type", "lognormal")
    where = f"components: {name}"
    if kind not in SIZES and kind not in CURVES:
        raise ValueError(f"{where}: type is one of {', '.join((*SIZES, *CURVES))}")
    texts = {k: block.pop(k) for k in ("of", "core_of", "shape", "packing") if k in block}
    if kind in CURVES:
        names, need = CURVES[kind], CURVES[kind]
        if texts:
            raise ValueError(f"{where}: {next(iter(texts))} is for particles, not for {kind}")
    else:
        shape = texts.setdefault("shape", "sphere")
        pack = texts.setdefault("packing", "none")
        if shape not in SHAPES:
            raise ValueError(f"{where}: shape is one of {', '.join(SHAPES)}")
        if pack not in PACKING:
            raise ValueError(f"{where}: packing is one of {', '.join(PACKING)}")
        if "of" not in texts:
            raise ValueError(f"{where}: 'of' names the substance of the particles")
        need = ("volume", *SIZES[kind], *PACKING[pack])
        need += {"spheroid": ("aspect",), "cylinder": ("aspect", "length"),
                 "shell": ("core",)}.get(shape, ())
        names = need
    if unknown := set(block) - set(names):
        raise ValueError(f"{where}: a {kind} has no {', '.join(sorted(unknown))}; it has "
                         f"{', '.join(names)}")
    values = {}
    for k in need:
        if k not in block and k not in DEFAULTS:
            raise ValueError(f"{where}: {k} is missing")
        values[k] = float(block.get(k, DEFAULTS.get(k, 0)))
        if values[k] <= 0 and k not in SIGNED:
            raise ValueError(f"{where}: {k} must be positive")
    return Component(name, kind, values, **texts)


@dataclass
class Model:
    components: list
    background: float = 0.0
    scale: float = 1.0
    slit: float = 0.0                   # half of its length, 1/A
    free: list = field(default_factory=list)

    @classmethod
    def of(cls, doc):
        if unknown := set(doc) - set(SETTINGS):
            raise ValueError(f"unknown {', '.join(sorted(unknown))}; known: {', '.join(SETTINGS)}")
        if not doc.get("components"):
            raise ValueError("components are missing")
        parts = [_component(n, b) for n, b in doc["components"].items()]
        known = {"vacuum": None, **(doc.get("substances") or {})}
        light = doc.get("radiation", "xray"), doc.get("wavelength")
        if light[0] not in ("xray", "neutron"):
            raise ValueError("radiation is xray or neutron")

        def density(name):
            if name not in known:
                raise ValueError(f"substance {name} is not among the substances")
            return length_density(known[name], *light)

        around = density(doc.get("matrix", "vacuum"))
        for c in parts:
            if c.of:
                c.contrast = abs(density(c.of) - around)**2
                if c.shape == "shell":
                    if not c.contrast:
                        raise ValueError(f"components: {c.name}: the shell has no contrast")
                    inside = density(c.core_of or doc.get("matrix", "vacuum")) - around
                    c.inner = (inside / (density(c.of) - around)).real
        out = cls(parts, float(doc.get("background", 0)), float(doc.get("scale", 1)),
                  float(doc.get("slit", 0)))
        out.free = out.chosen(doc.get("free") or [])
        return out

    def names(self):
        return ["background", "scale",
                *(f"{c.name}:{k}" for c in self.components for k in c.values)]

    def chosen(self, patterns):
        """The names that fit the patterns. What the model does without, such as a smallest
        radius that was not written down, is only free if its full name is given."""
        names = self.names()
        without = {n for n in names if n.rsplit(":", 1)[-1] in OPTIONAL and not self.get(n)}
        out = []
        for p in patterns:
            found = [n for n in names if fnmatch.fnmatchcase(n, p)]
            if not found:
                raise ValueError(f"free: {p} fits none of {', '.join(names)}")
            out += [n for n in found if n not in out and (n == p or n not in without)]
        return out

    def get(self, name):
        if ":" not in name:
            return getattr(self, name)
        part, key = name.rsplit(":", 1)
        return next(c for c in self.components if c.name == part).values[key]

    def set(self, name, value):
        if ":" not in name:
            setattr(self, name, float(value))
        else:
            part, key = name.rsplit(":", 1)
            next(c for c in self.components if c.name == part).values[key] = float(value)

    def parts(self, q):
        """What each component adds."""
        return [self.scale * smeared(c, q, self.slit) for c in self.components]

    def __call__(self, q):
        return sum(self.parts(q)) + self.background


_SLIT = np.polynomial.legendre.leggauss(40)


def smeared(of, q, slit):
    """A curve as a slit sees it that reaches from -slit to slit at right angles to Q."""
    if not slit:
        return of(q)
    end = np.arcsinh(slit / q)[:, None]
    v = end * (_SLIT[0] + 1) / 2
    seen = q[:, None] * np.cosh(v)
    grid = np.geomspace(seen.min(), seen.max(), max(4 * len(q), 400))
    y = np.interp(np.log(seen), np.log(grid), of(grid))
    return (y * seen * end * _SLIT[1] / 2).sum(1) / slit


# Data ------------------------------------------------------------------------------------------
@dataclass
class Data:
    q: np.ndarray
    y: np.ndarray
    esd: np.ndarray
    name: str = ""

    def within(self, limits):
        ok = (self.q >= limits[0]) & (self.q <= limits[1]) if limits else np.ones(len(self.q), bool)
        if ok.sum() < 3:
            raise ValueError(f"{self.name}: fewer than three points between the limits")
        return Data(self.q[ok], self.y[ok], self.esd[ok], self.name)


def read(path):
    """Q (1/A), intensity and esd in columns; lines that are not numbers are skipped."""
    rows, found = [], {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if m := re.search(r"wavelength\s*[=:]\s*([\d.eE+-]+)", line, re.I):
            found["wavelength"] = float(m.group(1))
        try:
            values = [float(v) for v in re.split(r"[\s,;]+", line.strip()) if v]
        except ValueError:
            continue
        if len(values) >= 2:
            rows.append(values[:3])
    width = min(map(len, rows), default=0)
    if len(rows) < 3:
        raise ValueError(f"{path}: no columns of Q, intensity and esd")
    t = np.array([r[:width] for r in rows])
    esd = t[:, 2] if width > 2 else 0.03 * np.abs(t[:, 1])
    ok = (t[:, 0] > 0) & np.isfinite(t).all(1) & (esd > 0)
    t, esd = t[ok], esd[ok]
    order = np.argsort(t[:, 0], kind="stable")
    data = Data(t[order, 0], t[order, 1], esd[order], Path(path).name)
    data.found = found
    return data


# Least squares ---------------------------------------------------------------------------------
@dataclass
class Fit:
    model: Model
    data: Data
    calculated: np.ndarray
    names: list
    esds: dict
    chi2: float
    converged: bool
    correlation: np.ndarray | None = None

    @property
    def left(self):
        return max(len(self.data.q) - len(self.names), 1)

    @property
    def goof(self):
        return math.sqrt(self.chi2 / self.left)

    @property
    def Rwp(self):
        return math.sqrt(self.chi2 / np.sum((self.data.y / self.data.esd)**2))


BOUNDS = {"packed": (1e-4, 0.7), "lorentz": (0.0, 1.0), "core": (0.0, 0.999),
          "smallest": (0.0, np.inf), "cutoff": (0.0, np.inf), "length": (0.0, np.inf),
          "background": (-np.inf, np.inf), "power": (0.1, 6.0), "stick": (0.03, 100.0)}


def fit(model, data, cycles=200):
    """The free values that bring the model nearest to the data. The model is changed."""
    names = model.free
    start = np.array([model.get(n) for n in names])
    d = data

    def limits(n):
        return BOUNDS.get(n.rsplit(":", 1)[-1], (1e-30, np.inf))

    def left(x):
        for n, v in zip(names, x):
            model.set(n, v)
        return (model(d.q) - d.y) / d.esd

    if not names:
        y = model(d.q)
        return Fit(model, d, y, [], {}, float(np.sum(((y - d.y) / d.esd)**2)), True)
    low, high = np.array([limits(n) for n in names]).T
    left(start)                                 # says what is wrong with the model, if anything
    size = np.where(start == 0, 1, np.abs(start))   # all are counted in what they start from

    def tried(u):
        try:
            return left(u * size)
        except ValueError:                      # no such liquid: a step too far
            return np.full(len(d.q), 1e6)

    got = least_squares(tried, start / size, jac="3-point",
                        bounds=(low / size, high / size), x_scale="jac", max_nfev=cycles,
                        ftol=1e-10, xtol=1e-9, gtol=1e-12, tr_solver="lsmr")
    chi2 = 2 * got.cost
    r = left(got.x * size)
    N = got.jac.T @ got.jac
    scale = np.sqrt(np.maximum(np.diag(N), 1e-300))
    inverse = np.linalg.pinv(N / np.outer(scale, scale), rcond=1e-12) / np.outer(scale, scale)
    s = np.sqrt(np.maximum(np.diag(inverse), 1e-300))
    goof = math.sqrt(chi2 / max(len(d.q) - len(names), 1))
    esds = dict(zip(names, s * size * max(goof, 1.0)))
    return Fit(model, d, r * d.esd + d.y, names, esds, chi2, got.status > 0,
               inverse / np.outer(s, s))


# Files -----------------------------------------------------------------------------------------
def load(path):
    path = Path(path)
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: this is not a model")
    return doc


def updated(doc, model):
    """The document with the values of the model."""
    out = {**doc, "components": {n: dict(b) for n, b in doc["components"].items()}}
    for n in model.free:
        v = float(f"{model.get(n):.8g}")
        if ":" in n:
            part, key = n.rsplit(":", 1)
            out["components"][part][key] = v
        else:
            out[n] = v
    return out
