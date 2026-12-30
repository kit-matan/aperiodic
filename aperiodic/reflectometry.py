"""Reflectometry: X-rays and neutrons mirrored by a surface with layers upon it.

Q = 4 pi sin(theta) / lambda is at right angles to the surface, in 1/A, lengths are in A, and
scattering length densities rho in 10^-6 A^-2 (10^10 cm^-2). In each layer the wave has

    k^2 = Q^2 / 4 - 4 pi (rho - rho of the medium from which the beam comes)

and Parratt's recursion goes from the substrate up to the surface. A rough interface scatters
less, after Nevot and Croce: r exp(-2 k k' sigma^2); or the whole profile is cut in thin slices.
Neutrons with spins see rho + rho_M or rho - rho_M where the magnetisation lies along the field.
Where it does not, the two spins mix, and the same recursion runs with 2 x 2 matrices.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import numpy as np
import yaml
from scipy.optimize import differential_evolution, least_squares
from scipy.sparse import csr_array
from scipy.special import erf, ndtr

from .neutrons import atomic_weight
from .smallangle import composition, length_density

FWHM = 2 * math.sqrt(2 * math.log(2))
MOMENT = 26.9541                    # 10^-6 A^-2 per Bohr magneton in A^3
MAGNETISATION = 2.9064e-3           # 10^-6 A^-2 per kA/m, that is per emu/cm^3
SPINS = {"up": "+", "down": "-", "+": "+", "-": "-", "++": "++", "--": "--", "+-": "+-",
         "-+": "-+"}
SETTINGS = ("title", "data", "substances", "layers", "interfaces", "free", "between", "same",
            "weights")
SUBSTANCE = {"formula", "density", "sld", "absorption", "neutron", "xray"}
LAYER = {"name", "of", "thickness", "roughness", "solvent", "share", "magnetic", "angle"}
BLOCK = {"name", "repeat", "layers"}
FILE = {"file", "set", "across", "column", "dq", "limits", "range", "errors", "systematic",
        "radiation", "wavelength", "spin", "swap"}
SCALARS = {"scale": 1.0, "background": 0.0, "shift": 0.0, "resolution": 0.0, "divergence": 0.0,
           "sample": 0.0, "beam": 0.0, "polarizer": 1.0, "analyzer": 1.0}
OF_LAYER = ("thickness", "roughness", "share", "magnetic", "angle")
OF_SUBSTANCE = ("density", "sld", "absorption", "neutron", "xray")
ANY = -np.inf, np.inf
BOUNDS = {"thickness": (0, np.inf), "roughness": (0, np.inf), "share": (0, 1), "magnetic": ANY,
          "angle": ANY, "sld": ANY, "neutron": ANY, "xray": ANY, "density": (1e-6, np.inf),
          "absorption": (0, np.inf), "scale": (1e-30, np.inf), "background": ANY, "shift": ANY,
          "resolution": (0, 2), "divergence": (0, np.inf), "sample": (0, np.inf),
          "beam": (1e-9, np.inf), "polarizer": (0, 1), "analyzer": (0, 1)}
USUAL = {"thickness": 10, "roughness": 1, "share": 0.1, "sld": 1, "neutron": 1, "xray": 1,
         "magnetic": 1, "angle": 10, "shift": 1e-4, "polarizer": 0.1, "analyzer": 0.1,
         "absorption": 0.1}


# The reflectivity ------------------------------------------------------------------------------
def _k(q, rho, medium):
    """The part of the wave vector along the depth, its imaginary part not negative."""
    return np.sqrt(q**2 / 4 + 0j - 4e-6 * np.pi * (np.conj(rho) - medium))


def _once(work):
    """Remember what `work` gives, for the layers that a multilayer repeats."""
    known = {}

    def get(*key):
        if key not in known:
            known[key] = work(*key)
        return known[key]
    return get


def reflectivity(q, thickness, rho, rough=None):
    """|r|^2 of layers. rho[0] is that of the medium the beam comes from and rho[-1] that of the
    substrate, 10^-6 A^-2 with the absorption as a positive imaginary part; thickness[0] and
    [-1] do not count; rough[n] is that of the top of layer n."""
    q = np.asarray(q, float)
    # the medium: its absorption is part of what the direct beam has lost too
    medium = complex(rho[0]).real
    rho = [medium, *map(complex, rho[1:])]
    rough = np.zeros(len(rho)) if rough is None else rough
    parts = range(0, len(q), 4096)                      # so much fits into the cache
    return np.concatenate([_parratt(q[k:k + 4096], thickness, rho, rough, medium)
                           for k in parts]) if len(q) else np.zeros(0)


def _parratt(q, thickness, rho, rough, medium):
    layers = [(rho[n], float(thickness[n])) for n in range(len(rho))]
    several = len(set(layers)) < len(layers)            # else there is nothing to remember
    wave = _once(lambda r: _k(q, r, medium))

    def interface(over, under, sigma):
        above, below = wave(over), wave(under)
        total = above + below
        nothing = total == 0
        f = (above - below) / np.where(nothing, 1, total)
        f[nothing] = 0
        return f * np.exp(-2 * above * below * sigma**2) if sigma else f

    def through(r, d):
        return np.exp(2j * wave(r) * d)
    if several:
        interface, through = _once(interface), _once(through)
    r = 0
    for n in range(len(rho) - 1, 0, -1):
        f = interface(rho[n - 1], rho[n], float(rough[n]))
        r = (f + r) / (1 + f * r)
        if n > 1:
            r = r * through(*layers[n - 1])
    return r.real**2 + r.imag**2


def _along(field):
    """The matrices 1 and s.B/|B| of a field (across, along) for the spins + and -."""
    size = np.hypot(*field)
    c, s = (field[1] / size, field[0] / size) if size else (1.0, 0.0)
    return size, np.array([[c, s], [s, -c]])


def spin_reflectivity(q, thickness, rho, across, along):
    """|r|^2 for (++, +-, -+, --), the spin before and after, with sharp interfaces. The magnetic
    parts of rho lie in the plane of the layers, `along` the field and `across` it."""
    q = np.asarray(q, float)
    one = np.eye(2)
    rho = np.asarray(rho, complex)
    p, i = [], []
    for n in range(len(rho)):
        size, turn = _along((across[n], along[n]))
        here = rho[n] if n else rho[0].real
        k = np.array([_k(q, here + size, rho[0].real), _k(q, here - size, rho[0].real)]).T
        k = np.where(k == 0, 1e-12, k)

        def matrix(up, down):
            return ((up + down) / 2)[:, None, None] * one + ((up - down) / 2)[:, None, None] * turn
        p.append((matrix(k[:, 0], k[:, 1]), matrix(1 / k[:, 0], 1 / k[:, 1])))
        i.append(matrix(*(np.exp(1j * k * thickness[n])).T) if 0 < n < len(rho) - 1 else None)
    r = np.zeros((len(q), 2, 2), complex)
    for n in range(len(rho) - 1, 0, -1):
        wave = one + r
        slope = p[n - 1][1] @ p[n][0] @ (one - r)
        r = np.linalg.solve(np.swapaxes(wave + slope, 1, 2),
                            np.swapaxes(wave - slope, 1, 2)).swapaxes(1, 2)
        if n > 1:
            r = i[n - 1] @ r @ i[n - 1]
    R = np.abs(r)**2                                # [after, before]
    return np.array([R[:, 0, 0], R[:, 1, 0], R[:, 0, 1], R[:, 1, 1]])


@lru_cache(4)
def _spin_again(q, thickness, rho, across, along):
    """Sets of data of different spins often ask for the same."""
    return spin_reflectivity(np.frombuffer(q), np.frombuffer(thickness),
                             np.frombuffer(rho, complex), np.frombuffer(across),
                             np.frombuffer(along))


# The profile -----------------------------------------------------------------------------------
def profile(z, thickness, values, rough):
    """What `values` of the layers are at depths z, each interface smeared by its roughness. The
    surface is at z = 0."""
    out = np.full(len(z), values[0], np.result_type(values, float))
    at = 0.0
    for n in range(1, len(values)):
        step = ndtr((z - at) / rough[n]) if rough[n] > 0 else (z >= at) * 1.0
        out = out + (values[n] - values[n - 1]) * step
        at += thickness[n]
    return out


def sliced(thickness, columns, rough, parts=2):
    """Thin slices in place of rough interfaces: thickness and columns of the slices. Each of
    them becomes steps at even distances, `parts` to a standard deviation, their heights a
    Gaussian. The sum over even steps is that of the smooth profile but for exp(-2 pi^2 parts^2)."""
    at, which, height = [], [], []
    z = 0.0
    for n in range(1, len(thickness)):
        x = np.arange(-4.5 * parts, 4.5 * parts + 1) / parts if rough[n] > 0 else np.zeros(1)
        w = np.exp(-x**2 / 2)
        at.append(z + rough[n] * x)
        which.append(np.full(len(x), n))
        height.append(w / w.sum())
        z += thickness[n]
    at, which, height = map(np.concatenate, (at, which, height))
    order = np.argsort(at, kind="stable")
    at, which, height = at[order], which[order], height[order]
    out = []
    for c in columns:
        c = np.asarray(c)
        steps = np.r_[c[0], np.cumsum((c[which] - c[which - 1]) * height) + c[0]]
        steps[-1] = c[-1]
        out.append(steps)
    return np.r_[0, np.diff(at), 0], out


# The resolution --------------------------------------------------------------------------------
def smeared(curve, at, s, n):
    """The means of curve(q) over Gaussians of the standard deviations s at the places `at`, out
    to 5 s with n points on each. Where the places lie densely they share their points."""
    grid, weights = _shared(np.asarray(at, float).tobytes(), np.asarray(s, float).tobytes(), n)
    if grid is not None:
        return weights @ curve(grid)
    t, w = np.polynomial.legendre.leggauss(n)
    w = w * np.exp(-(5 * t)**2 / 2)
    seen = np.maximum(np.abs(at[:, None] + 5 * s[:, None] * t), 1e-9)
    return curve(seen.ravel()).reshape(seen.shape) @ (w / w.sum())


@lru_cache(32)
def _shared(at, s, n):
    """Points for all places together and the weights of each place, or None if that would save
    less than half of the work."""
    at, s = np.frombuffer(at), np.frombuffer(s)
    if len(at) < 20 or not (s > 0).all():
        return None, None
    order = np.argsort(at, kind="stable")
    at, s = at[order], s[order]
    low, high = at - 5 * s, at + 5 * s
    # how closely the points must lie: as the narrowest Gaussian there asks
    edges = np.linspace(low.min(), high.max(), 8 * len(at))
    close = np.zeros(len(edges) - 1)
    a, b = np.searchsorted(edges, low, "right") - 1, np.searchsorted(edges, high)
    for k in range(len(at)):
        part = close[a[k]:b[k]]
        np.maximum(part, n / (10 * s[k]), out=part)
    close = np.maximum(close, 1e-9)
    # Gaussians want even steps: the closeness changes in steps of 1.25
    close = 1.25 ** np.ceil(np.log(close) / math.log(1.25))
    total = np.r_[0, np.cumsum(close * np.diff(edges))]
    if total[-1] > n * len(at) / 2:
        return None, None
    grid = np.interp(np.arange(0.5, total[-1]), total, edges)
    width = np.gradient(grid)
    first, last = np.searchsorted(grid, low), np.searchsorted(grid, high)
    many = last - first
    row = np.repeat(np.arange(len(at)), many)
    column = np.arange(len(row)) - np.repeat(np.cumsum(many) - many - first, many)
    w = np.exp(-((grid[column] - at[row]) / s[row])**2 / 2) * width[column]
    w /= np.bincount(row, w, len(at))[row]
    return (np.maximum(np.abs(grid), 1e-9),
            csr_array((w, (order[row], column)), shape=(len(at), len(grid))))


# Data ------------------------------------------------------------------------------------------
@dataclass
class Data:
    q: np.ndarray
    y: np.ndarray | None = None
    esd: np.ndarray | None = None
    sigma: np.ndarray | None = None     # of the resolution in Q
    name: str = ""
    spin: str | None = None
    found: dict = field(default_factory=dict)

    def chosen(self, ok):
        return Data(self.q[ok], *(None if v is None else v[ok] for v in
                                  (self.y, self.esd, self.sigma)), self.name, self.spin, self.found)


def _spin_of(text):
    """The spin that the header of a file names."""
    words = {"unpolarized": None, "po": "+", "mo": "-", "pp": "++", "mm": "--", "pm": "+-",
             "mp": "-+", "op": None, "om": None}
    text = str(text).strip().strip("\"',").lower()
    return words.get(text, SPINS.get(text))


def _header(text):
    """What the comments before columns say: names and units of the columns, wavelength, spin."""
    found = {}
    if m := re.search(r"wavelength\s*[\"']?\s*(?:\([^)]*\))?\s*[=:]\s*\[?\s*([\d.]+)", text, re.I):
        found["wavelength"] = float(m[1])
    if m := re.search(r"polari[sz]ation[\"']?\s*[=:]\s*[\"']?([\w+-]+)", text, re.I):
        found["spin"] = _spin_of(m[1])
    if re.search(r"nm\^?-1|1/nm|/nm\b", text):
        found["unit"] = 0.1
    if re.search(r"FWHM", text):
        found["dq"] = "fwhm"
    return found


def _orso(lines):
    """The header of an ORSO file: (what it says, the order of its columns)."""
    text = "\n".join(ln.lstrip()[1:].removeprefix(" ") for ln in lines
                     if ln.lstrip().startswith("#") and "ORSO reflectivity" not in ln)
    try:
        head = yaml.safe_load(text)
    except yaml.YAMLError:
        return {}, None
    if not isinstance(head, dict):
        return {}, None
    found, order = {}, None
    columns = head.get("columns")
    if isinstance(columns, list) and all(isinstance(c, dict) for c in columns):
        names = [str(c.get("name") or f"s{c.get('error_of', '')}") for c in columns]
        if {"Qz", "R"} <= set(names):
            order = [names.index(n) if n in names else None for n in ("Qz", "R", "sR", "sQz")]
            units = str(columns[order[0]].get("unit") or "1/angstrom")
            found["unit"] = 0.1 if "nm" in units else 1.0
            if order[3] is not None:
                found["dq"] = str(columns[order[3]].get("value_is") or "sigma").lower()
    settings = head
    for k in ("data_source", "measurement", "instrument_settings"):
        settings = settings.get(k) if isinstance(settings, dict) else None
    if isinstance(settings, dict):
        wave = settings.get("wavelength")
        if isinstance(wave, dict) and isinstance(wave.get("magnitude"), (int, float)):
            found["wavelength"] = float(wave["magnitude"]) * (10 if wave.get("unit") == "nm" else 1)
        found["spin"] = _spin_of(settings.get("polarization"))
    source = head.get("data_source")
    probe = source.get("experiment") if isinstance(source, dict) else None
    probe = str(probe.get("probe") if isinstance(probe, dict) else "").lower().replace("-", "")
    if probe in ("neutron", "xray"):
        found["radiation"] = probe
    if head.get("data_set") is not None:
        found["set"] = str(head["data_set"])
    return found, order


def _table(rows, found, order, name):
    """Data of numbers in columns."""
    width = min(map(len, rows))
    t = np.array([r[:width] for r in rows], float)
    if order is None:
        order = [0, 1, *(k if k < width else None for k in (2, 3))]
    if max(k for k in order if k is not None) >= width:
        raise ValueError(f"{name}: a column that the header names is missing")
    q, y, esd, sigma = (None if k is None else t[:, k] for k in order)
    unit = found.get("unit", 1.0)
    return Data(q * unit, y, esd, None if sigma is None else np.abs(sigma) * unit, name,
                found.get("spin"), found)


def _binary(path):
    """The entries of an ORSO file in NeXus."""
    import h5py
    out = []
    with h5py.File(path) as fh:
        for name, entry in fh.items():
            info, rows = entry.get("info"), entry.get("data")
            if rows is None or info is None:
                continue
            rows = sorted(rows.items(), key=lambda kv: kv[1].attrs.get("sequence_index", 0))
            rows = np.array([np.asarray(v).ravel() for _, v in rows]).T
            columns = []

            def text(group, key):
                v = group.get(key)
                v = v[()] if v is not None else None
                return v.decode() if isinstance(v, bytes) else v
            for _, c in sorted(info["columns"].items(),
                               key=lambda kv: kv[1].attrs.get("sequence_index", 0)):
                columns.append({k: text(c, k) for k in ("name", "unit", "error_of", "value_is")
                                if k in c})
            way = "data_source/measurement/instrument_settings/polarization"
            head = {"columns": columns, "data_set": name, "data_source": {"measurement": {
                "instrument_settings": {"polarization": text(info, way)}}}}
            found, order = _orso([f"# {ln}" for ln in yaml.safe_dump(head).splitlines()])
            out.append(_table(rows.tolist(), found, order, f"{Path(path).name}:{name}"))
    return out


def read_all(path):
    """Every set of data in a file: Q, R and, if they are there, the esd of R and the resolution
    in Q. Knows ORSO's files, text and NeXus, and columns after any header."""
    path = Path(path)
    start = path.read_bytes()[:8]
    if start == b"\x89HDF\r\n\x1a\n":
        out = _binary(path)
        if not out:
            raise ValueError(f"{path}: no reflectivity in this file")
        return out
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    orso = bool(lines) and "ORSO reflectivity" in lines[0]
    sets, head, rows, more = [], [], [], {}

    def close():
        if len(rows) >= 3:
            if orso:
                found, order = _orso(head)
                more.update(found)
                found = {**more}
                more["order"] = order = order or more.get("order")
            else:
                found, order = _header("\n".join(head)), None
            sets.append(_table(rows, found, order, path.name))
    for ln in lines:
        s = ln.strip()
        words = [w for w in re.split(r"[\s,;]+", s) if w]
        try:
            row = [float(w) for w in words]
        except ValueError:
            row = None
        if row and len(row) >= 2:
            rows.append(row)
        elif s and row is None:
            if rows:
                close()
                head, rows = [], []
            head.append(ln)
    close()
    if not sets:
        raise ValueError(f"{path}: no columns of Q and the reflectivity")
    return sets


def momentum(angle, wavelength):
    """Q of an angle 2 theta in degrees."""
    return 4 * np.pi * np.sin(np.radians(np.asarray(angle) / 2)) / wavelength


def read(path, block=None):
    """The set of data that a block of a model asks for."""
    block = block or {}
    across = str(block.get("across", "")).lower()
    if across not in ("", "q", "q/nm", "theta", "2theta"):
        raise ValueError("across is q (1/A), q/nm, theta or 2theta")
    kind = "xy"
    if not across or across == "2theta":
        from .readers import READERS, recognise
        if not Path(path).read_bytes()[:8] == b"\x89HDF\r\n\x1a\n":
            try:
                kind = recognise(path)
            except ValueError:
                pass
    if kind in ("xrdml", "ras", "uxd", "raw", "brml"):
        x, y, esd = READERS[kind](path)
        data, across = Data(x, y, esd, name=Path(path).name), "2theta"
        data.found["radiation"] = "xray"
    else:
        sets = read_all(path)
        which = block.get("set", 1)
        names = [d.found.get("set", str(k + 1)) for k, d in enumerate(sets)]
        if str(which) in names:
            data = sets[names.index(str(which))]
        elif str(which).isdigit() and 1 <= int(which) <= len(sets):
            data = sets[int(which) - 1]
        else:
            raise ValueError(f"{path}: no set {which} among {', '.join(names)}")
        data.found["sets"] = len(sets)
    q = data.q
    if across in ("theta", "2theta"):
        wavelength = block.get("wavelength") or data.found.get("wavelength")
        if not wavelength:
            raise ValueError(f"{path}: angles need the wavelength")
        data.q = momentum(q * (2 if across == "theta" else 1), float(wavelength))
        data.sigma = None
    elif across == "q/nm" and data.found.get("unit", 1) == 1:
        data.q, data.sigma = q / 10, None if data.sigma is None else data.sigma / 10
    if data.esd is not None and block.get("column") == "dq":        # Q, R, dQ
        data.sigma, data.esd = data.esd, None
    dq = str(block.get("dq") or data.found.get("dq") or "sigma").lower()
    if dq not in ("sigma", "fwhm", "none"):
        raise ValueError("dq is sigma, fwhm or none")
    if data.sigma is not None:
        data.sigma = data.sigma / FWHM if dq == "fwhm" else None if dq == "none" else data.sigma
    if data.sigma is not None:
        data.found["taken"] = dq
    if data.esd is None:
        data.esd = 0.05 * np.abs(data.y)
        data.found["guessed"] = True
    data.esd = np.hypot(np.abs(data.esd) * float(block.get("errors", 1)),
                        float(block.get("systematic", 0)) * np.abs(data.y))
    ok = (data.q > 0) & np.isfinite(data.y) & np.isfinite(data.esd) & (data.esd > 0)
    if limits := block.get("limits"):
        ok &= (data.q >= limits[0]) & (data.q <= limits[1])
    if ok.sum() < 3:
        raise ValueError(f"{path}: fewer than three points of use")
    data = data.chosen(ok)
    return data.chosen(np.argsort(data.q, kind="stable"))


# The model -------------------------------------------------------------------------------------
def _checked(block, known, where):
    if not isinstance(block, dict):
        raise ValueError(f"{where}: this is not a block of settings")
    if unknown := set(block) - set(known):
        raise ValueError(f"{where}: unknown {', '.join(sorted(map(str, unknown)))}; known: "
                         f"{', '.join(sorted(known))}")
    return block


def _numbers(block, names, defaults, where):
    try:
        return {k: float(block.get(k, defaults.get(k, 0.0))) for k in names}
    except (TypeError, ValueError):
        raise ValueError(f"{where}: {', '.join(names)} are numbers") from None


def _bounded(values, where):
    for k, v in values.items():
        low, high = BOUNDS[k]
        if not low <= v <= high and not (k == "beam" and v == 0):
            raise ValueError(f"{where}: {k} cannot be {v:g}")


@dataclass
class Layer:
    name: str
    of: str
    values: dict
    solvent: str | None = None


@dataclass
class Beam:
    """How one set of data was measured."""
    name: str
    values: dict
    radiation: str = "neutron"
    wavelength: float | None = None
    spin: str | None = None
    swap: dict = field(default_factory=dict)


class Model:
    def __init__(self, doc):
        _checked(doc, SETTINGS, "the model")
        self.substances = {}
        for name, block in (doc.get("substances") or {}).items():
            where = f"substances: {name}"
            block = dict(_checked(block, SUBSTANCE, where))
            keys = set(block) - {"absorption"}
            if keys not in ({"formula", "density"}, {"sld"}, {"neutron", "xray"}, {"neutron"},
                            {"xray"}):
                raise ValueError(f"{where}: give formula and density, or sld, or neutron and xray")
            if "absorption" in block and "formula" in block:
                raise ValueError(f"{where}: the absorption follows from the formula")
            values = _numbers(block, [k for k in block if k != "formula"], {}, where)
            _bounded(values, where)
            if "formula" in block:
                composition(str(block["formula"]))
                values = {"formula": str(block["formula"]), **values}
            self.substances[str(name)] = values
        self.layers, self.order = {}, []
        if not isinstance(doc.get("layers"), list) or len(doc["layers"]) < 2:
            raise ValueError("layers is a list from the medium the beam comes from to the substrate")
        self._stack(doc["layers"], self.order, "layers")
        self.flat = self._flat(self.order)
        self.sliced = {"rough": False, "sliced": True}.get(doc.get("interfaces", "rough"))
        if self.sliced is None:
            raise ValueError("interfaces is rough or sliced")
        self.logarithmic = {"esd": False, "log": True}.get(doc.get("weights", "esd"))
        if self.logarithmic is None:
            raise ValueError("weights is esd or log")
        self.beams = {}
        for name, block in (doc.get("data") or {}).items():
            self.beams[str(name)] = self._beam(str(name), block)
        self._known_substances()
        self.same = {str(k): self._link(str(k), v) for k, v in (doc.get("same") or {}).items()}
        for name in self.same:                          # what follows another cannot lead a third
            if any(o in self.same for o, _ in self.same[name][1]):
                raise ValueError(f"same: {name} follows a value that itself follows another")
        self.between = {}
        for pattern, limits in (doc.get("between") or {}).items():
            low, high = map(float, limits)
            if not low < high:
                raise ValueError(f"between: {pattern}: the smaller value stands first")
            for n in self._fitting(pattern, "between"):
                self.between[n] = low, high
        self.tie()
        self.free = self.chosen(doc.get("free") or [])

    def _stack(self, items, out, where):
        for item in items:
            if isinstance(item, str):
                item = {"name": item}
            if isinstance(item, dict) and "layers" in item:
                _checked(item, BLOCK, where)
                times = item.get("repeat", 1)
                if not isinstance(times, int) or times < 1:
                    raise ValueError(f"{where}: repeat is a whole number")
                inside = []
                self._stack(item["layers"], inside, where)
                out.append((times, inside))
                continue
            _checked(item, LAYER, where)
            name = str(item.get("name") or item.get("of") or "")
            if not name:
                raise ValueError(f"{where}: a layer needs a name")
            if name in self.layers:
                raise ValueError(f"{where}: there are two layers {name}")
            values = _numbers(item, OF_LAYER, {}, f"{where}: {name}")
            _bounded(values, f"{where}: {name}")
            solvent = item.get("solvent")
            if values["share"] and solvent is None:
                raise ValueError(f"{where}: {name}: share is that of the solvent, which is missing")
            self.layers[name] = Layer(name, str(item.get("of", name)), values,
                                      None if solvent is None else str(solvent))
            out.append(name)

    def _flat(self, items):
        out = []
        for item in items:
            out += [item] if isinstance(item, str) else item[0] * self._flat(item[1])
        return out

    def _beam(self, name, block):
        where = f"data: {name}"
        _checked(block, FILE | set(SCALARS), where)
        if ":" in name:
            raise ValueError(f"{where}: no colon in a name")
        values = _numbers(block, SCALARS, SCALARS, where)
        _bounded(values, where)
        radiation = block.get("radiation", "neutron")
        if radiation not in ("neutron", "xray"):
            raise ValueError(f"{where}: radiation is neutron or xray")
        wavelength = block.get("wavelength")
        for k in ("divergence", "beam", "sample"):
            if values[k] and not wavelength:
                raise ValueError(f"{where}: {k} needs the wavelength")
        if bool(values["beam"]) != bool(values["sample"]):
            raise ValueError(f"{where}: a footprint needs the length of the sample and the height "
                             "of the beam")
        spin = block.get("spin")
        if spin is not None and str(spin) not in SPINS:
            raise ValueError(f"{where}: spin is one of {', '.join(SPINS)}")
        return Beam(name, values, radiation, None if wavelength is None else float(wavelength),
                    SPINS.get(str(spin)), {str(a): str(b) for a, b in
                                           (block.get("swap") or {}).items()})

    def _known_substances(self):
        for layer in self.layers.values():
            for s in (layer.of, layer.solvent):
                if s and s not in self.substances and s != "vacuum":
                    raise ValueError(f"layers: {layer.name}: {s} is not among the substances")
        for b in self.beams.values():
            for s in (*b.swap, *b.swap.values()):
                if s not in self.substances and s != "vacuum":
                    raise ValueError(f"data: {b.name}: swap: {s} is not among the substances")
            for n in self.layers.values():
                for s in filter(None, (n.of, n.solvent)):
                    self._density(b.swap.get(s, s), b)
        if self.layers[self.flat[0]].values["magnetic"]:
            raise ValueError("the medium the beam comes from cannot be magnetic")

    # names
    def names(self):
        used = {b.swap.get(s, s) for b in self.beams.values() or [Beam("", {})]
                for n in self.layers.values() for s in (n.of, n.solvent) if s}
        out = [f"{b.name}:{k}" for b in self.beams.values() for k in SCALARS]
        out += [f"{s}:{k}" for s, v in self.substances.items() if s in used
                for k in OF_SUBSTANCE if k in v or k == "absorption" and "formula" not in v]
        first, last = self.flat[0], self.flat[-1]
        for n in self.layers.values():
            out += [f"{n.name}:{k}" for k in OF_LAYER if not (
                n.name == first or k == "thickness" and n.name == last
                or k == "share" and not n.solvent)]
        return out

    def _place(self, name):
        part, _, key = name.rpartition(":")
        holder = (self.layers if key in OF_LAYER else self.substances if key in OF_SUBSTANCE
                  else self.beams)
        values = holder.get(part)
        if values is None:
            raise ValueError(f"{name} is not a value of this model")
        return (values if isinstance(values, dict) else values.values), key

    def get(self, name):
        values, key = self._place(name)
        return values.get(key, 0.0)

    def set(self, name, value):
        values, key = self._place(name)
        values[key] = float(value)

    def _fitting(self, pattern, where):
        names = self.names()
        if pattern in names:                            # brackets of a formula are no pattern
            return [pattern]
        found = [n for n in names if fnmatch.fnmatchcase(n, pattern)]
        if not found:
            raise ValueError(f"{where}: {pattern} fits none of {', '.join(names)}")
        return found

    def chosen(self, patterns):
        """The names that fit the patterns. What the model does without, such as a magnetisation
        that is nothing, is only free if its full name is given."""
        out = []
        for p in map(str, patterns):
            for n in self._fitting(p, "free"):
                key = n.rsplit(":", 1)[1]
                idle = not self.get(n) and key not in ("background", "thickness", "roughness",
                                                       "share", "sld")
                whole = key in ("polarizer", "analyzer") and self.get(n) == 1
                if n not in out and (n == p or not idle and not whole):
                    if n in self.same:
                        if n == p:
                            raise ValueError(f"free: {n} follows another value under 'same'")
                        continue
                    out.append(n)
        return out

    def _link(self, name, text):
        """'2 * film:thickness + 5' as (5, [(film:thickness, 2)])."""
        names = self.names()
        if name not in names:
            raise ValueError(f"same: {name} is not a value of this model")
        rest, constant, terms = str(text), 0.0, []
        for sign, term in re.findall(r"([+-]?)\s*((?:[^\s+*-]|(?<=[eE])-(?=\d)|(?<=\w)-(?=\w)"
                                     r"|\s*\*\s*)+)", rest):
            factor, other = -1.0 if sign == "-" else 1.0, None
            for word in filter(None, re.split(r"\s*\*\s*", term.strip())):
                try:
                    factor *= float(word)
                except ValueError:
                    if other or word not in names:
                        raise ValueError(f"same: {name}: '{text}' is not a sum of values of this "
                                         "model times numbers") from None
                    other = word
            if other is None:
                constant += factor
            else:
                terms.append((other, factor))
        if not terms:
            raise ValueError(f"same: {name}: '{text}' names no other value")
        return constant, terms

    def tie(self):
        for name, (constant, terms) in self.same.items():
            self.set(name, constant + sum(f * self.get(n) for n, f in terms))

    # what the beam sees
    def _density(self, name, beam):
        v = self.substances.get(name)
        if v is None:
            return 0j
        if "formula" in v:
            # it grows with the density; the rest is remembered
            return v["density"] * _unit_density(v["formula"], beam.radiation, beam.wavelength)
        if "sld" not in v and beam.radiation not in v:
            raise ValueError(f"substances: {name}: its {beam.radiation} density is missing")
        return v.get("sld", v.get(beam.radiation, 0.0)) + 1j * v.get("absorption", 0.0)

    def stack(self, beam):
        """(thickness, rho, roughness, magnetic, angle) of the layers from the top down."""
        seen = {}
        for n in self.layers.values():
            v = n.values
            rho = self._density(beam.swap.get(n.of, n.of), beam)
            if n.solvent:
                rho = (1 - v["share"]) * rho + v["share"] * self._density(
                    beam.swap.get(n.solvent, n.solvent), beam)
            m = v["magnetic"] if beam.radiation == "neutron" else 0.0
            seen[n.name] = v["thickness"], rho, v["roughness"], m, v["angle"]
        t, rho, s, m, a = (np.array(c) for c in zip(*(seen[n] for n in self.flat)))
        t = t.copy()
        t[0] = t[-1] = 0
        return t, rho, s, m, np.radians(a)

    def bare(self, q, beam):
        """The reflectivity at Q of a perfect instrument."""
        t, rho, s, m, a = self.stack(beam)
        across, along = m * np.sin(a), m * np.cos(a)
        mixed = np.abs(across).max() > 1e-9
        if not m.any() or not mixed:
            def one(sign):
                seen = rho + sign * along
                if self.sliced:
                    d, (seen,) = sliced(t, [seen], s)
                    return reflectivity(q, d, seen)
                return reflectivity(q, t, seen, s)
            if not m.any():
                R = one(0)
                none = np.zeros(len(q))
                return self._spins(np.array([R, none, none, R]), beam)
            none = np.zeros(len(q))
            return self._spins(np.array([one(1), none, none, one(-1)]), beam)
        d = t
        if s[1:].any():                 # rough interfaces of turning fields: only as a profile
            d, (rho, across, along) = sliced(t, [rho, across, along], s)
        return self._spins(_spin_again(*(np.asarray(v).tobytes() for v in (
            q, d, np.asarray(rho, complex), across, along))), beam)

    @staticmethod
    def _spins(R, beam):
        """What the detector counts of (++, +-, -+, --)."""
        p, a = beam.values["polarizer"], beam.values["analyzer"]
        spin = beam.spin or ""
        before = np.full(2, 0.5) if not spin else np.array(
            [1 + p, 1 - p] if spin[0] == "+" else [1 - p, 1 + p]) / 2
        after = np.ones(2) if len(spin) < 2 else np.array(
            [1 + a, 1 - a] if spin[1] == "+" else [1 - a, 1 + a]) / 2
        return (before[0] * after[0] * R[0] + before[0] * after[1] * R[1]
                + before[1] * after[0] * R[2] + before[1] * after[1] * R[3])

    def sigma(self, q, beam, measured=None):
        """The standard deviation of Q."""
        v = beam.values
        s = np.zeros(len(q)) if measured is None else measured
        if v["resolution"]:             # in place of the column of the file
            s = v["resolution"] * q / FWHM
        if v["divergence"]:
            sine = np.minimum(q * beam.wavelength / 4 / np.pi, 1)
            angle = 4 * np.pi / beam.wavelength * np.sqrt(1 - sine**2)
            s = np.hypot(s, angle * math.radians(v["divergence"]) / FWHM)
        return s

    def footprint(self, q, beam):
        """The part of the beam that falls on the sample, its height a Gaussian's FWHM."""
        v = beam.values
        if not v["sample"] or not v["beam"]:
            return 1.0
        seen = v["sample"] * q * beam.wavelength / 4 / np.pi
        return erf(seen / v["beam"] * FWHM / 2 / math.sqrt(2))

    def __call__(self, name, q, measured=None, nodes=None):
        beam = self.beams[name]
        v = beam.values
        at = np.maximum(q + v["shift"], 1e-9)
        s = self.sigma(at, beam, measured)
        if s.any():
            thick = sum(self.layers[n].values["thickness"] for n in self.flat[1:-1])
            # at least four points on every fringe
            n = nodes or min(45 + 2 * int(s.max() * thick * 3.1), 501)
            R = smeared(lambda q: self.bare(q, beam), at, s, n)
        else:
            R = self.bare(at, beam)
        return v["scale"] * self.footprint(at, beam) * R + v["background"]

    def depth(self, name, points=600):
        """z and the scattering length density of a set of data: nuclear, along the field and
        across it."""
        t, rho, s, m, a = self.stack(self.beams[name])
        thick = t.sum()
        room = max(4 * s[1:].max(initial=0), 0.05 * thick, 10)
        z = np.linspace(-room, thick + room, max(points, int((thick + 2 * room) / 1)))
        return (z, profile(z, t, rho, s), profile(z, t, m * np.cos(a), s),
                profile(z, t, m * np.sin(a), s))

    def moments(self):
        """{layer: (magnetisation in kA/m, Bohr magnetons per formula or None)}."""
        out = {}
        for n in self.layers.values():
            if m := n.values["magnetic"]:
                v, each = self.substances.get(n.of, {}), None
                if "formula" in v:
                    weight = sum(k * atomic_weight(a) for a, k in composition(v["formula"]).items())
                    each = m / MOMENT / (v["density"] * 0.602214076 / weight
                                         * (1 - n.values["share"]))
                out[n.name] = m / MAGNETISATION, each
        return out


_KNOWN = {}


def _unit_density(formula, radiation, wavelength):
    key = formula, radiation, wavelength
    if key not in _KNOWN:
        _KNOWN[key] = complex(length_density({"formula": formula, "density": 1.0}, radiation,
                                             wavelength))
    return _KNOWN[key]


# Least squares ---------------------------------------------------------------------------------
@dataclass
class Fit:
    model: Model
    data: dict
    calculated: dict
    names: list
    esds: dict
    chi2: float
    count: int
    converged: bool
    correlation: np.ndarray | None = None
    values: list = field(default_factory=list)      # of the free ones, then of what follows them

    @property
    def goof(self):
        return math.sqrt(self.chi2 / max(self.count - len(self.names), 1))

    def of(self, name):
        """(sqrt(chi^2 per point), mean distance of the logarithms) of one set."""
        d, y = self.data[name], self.calculated[name]
        ok = (d.y > 2 * d.esd) & (y > 0)
        far = float(np.mean(np.abs(np.log10(y[ok] / d.y[ok])))) if ok.any() else math.nan
        return math.sqrt(np.mean(((y - d.y) / d.esd)**2)), far


def _limits(model, name):
    if name in model.between:
        return model.between[name]
    low, high = BOUNDS[name.rsplit(":", 1)[1]]
    return float(low), float(high)


def ranges(model):
    """Where a search looks for each free value: the model's `between`, or round its start."""
    out = []
    for n in model.free:
        if n in model.between:
            out.append(model.between[n])
            continue
        v, key = model.get(n), n.rsplit(":", 1)[1]
        low, high = BOUNDS[key]
        width = {"thickness": max(0.5 * v, 10), "roughness": max(v, 10), "share": 1,
                 "angle": 90, "magnetic": max(abs(v), 1), "background": max(3 * abs(v), 1e-6),
                 "sld": max(0.5 * abs(v), 1), "neutron": max(0.5 * abs(v), 1),
                 "xray": max(0.5 * abs(v), 1), "shift": 0.002}.get(key, 0.3 * abs(v) or 0.1)
        out.append((max(v - width, low), min(v + width, high)))
    return out


def _all(model, data, nodes=None):
    model.tie()
    return {n: model(n, d.q, d.sigma, nodes) for n, d in data.items()}


def _left(model, data, nodes=None):
    out = []
    for n, y in _all(model, data, nodes).items():
        d = data[n]
        if model.logarithmic:
            ok = d.y > 0
            out.append(np.log(np.maximum(y[ok], 1e-300) / d.y[ok]) * d.y[ok] / d.esd[ok])
        else:
            out.append((y - d.y) / d.esd)
    return np.concatenate(out)


def level(model, data, names):
    """Gives the sets `names` the scale at which their strong points fit the model as it is."""
    for n in names:
        d = data[n]
        model.set(f"{n}:scale", 1.0)
        y = model(n, d.q, d.sigma)
        ok = (d.y > d.y.max() / 30) & (y > 0)
        model.set(f"{n}:scale", float(np.exp(np.median(np.log(d.y[ok] / y[ok])))))


def search(model, data, seed=0, rounds=100, most=150):
    """Differential evolution over the ranges of the free values, for a place to start from. It
    looks at the logarithms, in which every fringe counts."""
    names, where = model.free, ranges(model)
    few = {}
    for n, d in data.items():
        step = -(-len(d.q) // max(most // len(data), 40))
        d = d.chosen((d.y > d.esd) & (np.arange(len(d.q)) % step == 0))
        few[n] = d
    if not all(len(d.q) >= 3 for d in few.values()):
        raise ValueError("too few points above their esds for a search")

    def cost(x):
        for n, v in zip(names, x):
            model.set(n, v)
        out = 0.0
        for n, y in _all(model, few, 9).items():
            d = few[n]
            far = np.log(np.maximum(y, 1e-300) / d.y) / np.hypot(d.esd / d.y, 0.05)
            out += np.sum(np.minimum(far**2, 1e4))
        return out
    start = [min(max(model.get(n), low), high) for n, (low, high) in zip(names, where)]
    got = differential_evolution(cost, where, x0=start, seed=seed, maxiter=rounds, popsize=10,
                                 tol=1e-3, polish=False, init="sobol")
    for n, v in zip(names, got.x):
        model.set(n, v)
    model.tie()
    return got.nfev


def fit(model, data, cycles=100):
    """The free values that bring the model nearest to all data. The model is changed."""
    names = model.free
    count = sum(len(d.q) for d in data.values())
    if not names:
        r = _left(model, data)
        return Fit(model, data, _all(model, data), [], {}, float(r @ r), count, True)
    start = np.array([model.get(n) for n in names])
    low, high = np.array([_limits(model, n) for n in names]).T
    for n, v, a, b in zip(names, start, low, high):
        if not a <= v <= b:
            raise ValueError(f"between: {n} starts at {v:g}, outside of {a:g} to {b:g}")
    # each is counted in what it usually moves by
    size = []
    for n, v in zip(names, start):
        of, _, key = n.rpartition(":")
        usual = USUAL.get(key) or abs(v) or 1e-6
        if key == "background" and of in data:
            usual = max(usual, float(np.min(data[of].y[data[of].y > 0], initial=np.inf)))
        size.append(usual)
    size = np.array(size)

    def tried(u):
        for n, v in zip(names, u * size):
            model.set(n, v)
        return _left(model, data)
    first = tried(start / size)
    if not np.isfinite(first).all():
        raise ValueError("the model has no reflectivity at its start")
    got = least_squares(tried, np.clip(start / size, low / size, high / size), jac="3-point",
                        bounds=(low / size, high / size), x_scale="jac", max_nfev=cycles,
                        ftol=1e-8, xtol=1e-8, gtol=1e-10)
    r = tried(got.x)
    N = got.jac.T @ got.jac
    scale = np.sqrt(np.maximum(np.diag(N), 1e-300))
    inverse = np.linalg.pinv(N / np.outer(scale, scale), rcond=1e-12) / np.outer(scale, scale)
    s = np.sqrt(np.maximum(np.diag(inverse), 1e-300))
    out = Fit(model, data, _all(model, data), names, {}, float(r @ r), count, got.status > 0,
              inverse / np.outer(s, s))
    more = max(out.goof, 1.0)
    out.esds = {n: float(v) for n, v in zip(names, s * size * more)}
    # what follows others has an esd as well
    where = {n: k for k, n in enumerate(names)}
    cov = inverse * np.outer(size, size) * more**2
    for n, (_, terms) in model.same.items():
        g = np.zeros(len(names))
        for other, f in terms:
            if other in where:
                g[where[other]] += f
        if g.any():
            out.esds[n] = float(math.sqrt(max(g @ cov @ g, 0)))
    out.values = [model.get(n) for n in out.esds]
    return out


# Without a model -------------------------------------------------------------------------------
def fringes(data, critical=0.0, limits=None, longest=None):
    """What distances between interfaces the fringes tell: (d, height) of the Fourier transform
    of ln(R Q^4) less its smooth part, Q taken inside of the film."""
    q2 = data.q**2 - critical**2
    ok = (q2 > (0.3 * critical)**2) & (data.y > 0)
    if limits:
        ok &= (data.q >= limits[0]) & (data.q <= limits[1])
    q, y = np.sqrt(q2[ok]), np.log(data.y[ok] * data.q[ok]**4)
    if len(q) < 10:
        raise ValueError("fewer than ten points above the critical Q")
    n = max(len(q), 64)
    grid = np.linspace(q[0], q[-1], n)
    y = np.interp(grid, q, y)
    x = np.linspace(-1, 1, n)
    y = y - np.polyval(np.polyfit(x, y, 3), x)
    window = 0.42 + 0.5 * np.cos(np.pi * x) + 0.08 * np.cos(2 * np.pi * x)
    span = grid[-1] - grid[0]
    longest = min(longest or np.inf, np.pi * (n - 1) / span)
    d = np.arange(2 * np.pi / span, longest, 2 * np.pi / span / 12)
    wave = np.exp(1j * np.multiply.outer(d, grid - grid[0]))
    return d, np.abs(wave @ (y * window)) / window.sum() * 2


def tops(d, height, least=0.15):
    """The maxima of that, the highest first."""
    k = np.flatnonzero((height[1:-1] > height[:-2]) & (height[1:-1] >= height[2:])) + 1
    k = k[height[k] > least * height.max()]
    out = []
    for j in k[np.argsort(-height[k])]:
        a, b, c = height[j - 1:j + 2]
        out.append((d[j] + (d[1] - d[0]) * (a - c) / (2 * (a - 2 * b + c)), b))
    return out


def stitched(parts, plateau=None):
    """Scans over different ranges of Q as one: the factor of each, and all points. Each scan
    is brought to those before it by the Q they share."""
    parts = sorted(parts, key=lambda d: d.q[0])
    factors = [(1.0, 0.0, 0)]
    done = parts[0]
    for d in parts[1:]:
        ok = (d.q >= done.q[0]) & (d.q <= done.q[-1]) & (d.y > 0)
        if ok.sum() < 2:
            raise ValueError(f"{d.name}: fewer than two points at a Q of the scans before it")
        good = done.y > 0
        y = np.exp(np.interp(d.q[ok], done.q[good], np.log(done.y[good])))
        e = np.interp(d.q[ok], done.q, done.esd)
        k = np.median(y / d.y[ok])
        for _ in range(20):
            w = 1 / (e**2 + (k * d.esd[ok])**2)
            k = np.sum(w * y * d.y[ok]) / np.sum(w * d.y[ok]**2)
        goof = math.sqrt(np.sum(w * (y - k * d.y[ok])**2) / max(ok.sum() - 1, 1))
        factors.append((k, max(goof, 1) / math.sqrt(np.sum(w * d.y[ok]**2)), int(ok.sum())))
        sigma = None
        if done.sigma is not None and d.sigma is not None:
            sigma = np.r_[done.sigma, d.sigma]
        done = Data(np.r_[done.q, d.q], np.r_[done.y, k * d.y], np.r_[done.esd, k * d.esd], sigma)
        done = done.chosen(np.argsort(done.q, kind="stable"))
    if plateau:
        ok = (done.q <= plateau)
        if ok.sum() < 2:
            raise ValueError("fewer than two points below the critical Q")
        one = np.sum(done.y[ok] / done.esd[ok]**2) / np.sum(1 / done.esd[ok]**2)
        done.y, done.esd = done.y / one, done.esd / one
        factors = [(k / one, s / one, n) for k, s, n in factors]
    return parts, factors, done


# Files -----------------------------------------------------------------------------------------
def load(path):
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: this is not a model")
    return doc


def updated(doc, model):
    """The document with the values of the model."""
    out = json.loads(json.dumps(doc))

    def value(name):
        return float(f"{model.get(name):.8g}")

    def walk(items):
        for k, item in enumerate(items):
            if isinstance(item, str):
                item = items[k] = {"name": item}
            if "layers" in item:
                walk(item["layers"])
            else:
                yield_(item, str(item.get("name") or item.get("of")), OF_LAYER)

    def yield_(block, name, keys):
        for key in keys:
            if f"{name}:{key}" in moved:
                block[key] = value(f"{name}:{key}")
    moved = {*model.free, *model.same}
    walk(out["layers"])
    for name, block in (out.get("substances") or {}).items():
        yield_(block, name, OF_SUBSTANCE)
    for name, block in (out.get("data") or {}).items():
        yield_(block, name, SCALARS)
    return out
