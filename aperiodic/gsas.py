"""Read projects, instrument files and phases of GSAS-II and GSAS.

    .gpx            a project of GSAS-II: a pickle of lists and numbers. Only those are read from
                    it; anything else that a pickle could make is left as an empty shell
    .instprm        GSAS-II's instrument parameters, one `name:value` in each line
    .prm            GSAS's, in lines of 80 characters that start with INS
    .EXP            an experiment of GSAS; the phases are read from it

What GSAS-II means by its numbers was worked out from its documentation and checked against the
reflection lists and the calculated patterns that finished projects hold:

- widths are in hundredths of a degree, U, V and W as variances;
- the size S (um) and the strain M (1e-6) of crystallites are Lorentzian FWHMs of
  1.8 lambda / (pi S cos theta) and 0.018 M tan(theta) / pi hundredths of a degree, and of
  1e-4 difC d^2 / S and 1e-6 difC M d microseconds;
- displacements are in um: DisplaceX along the beam and DisplaceY across it for a capillary, Shift
  for a flat plate;
- an intensity is the scale of the pattern times that of the phase times m |F|^2 / V, with
  scattering lengths in 1e-12 cm; at a constant wavelength also times 0.005 or, before
  version 5000 or so, half the step in degrees
"""
from __future__ import annotations

from fractions import Fraction
import os
from pathlib import Path
import pickle
import re

import numpy as np

from .background import basis, bump
from .cell import CELL, Cell
from .jana import DEG, FWHM2, _plain
from .symmetry import SuperspaceGroup

ANGLES = {"U": "U", "V": "V", "W": "W", "X": "X", "Y": "Y", "Z": "Z", "SH/L": "SHL"}
TIMES = {"difC": "difC", "difA": "difA", "difB": "difB", "alpha": "alpha1", "beta-0": "beta0",
         "beta-1": "beta1", "beta-q": "betaq", "sig-0": "sig0", "sig-1": "sig1", "sig-2": "sig2",
         "sig-q": "sigd", "X": "gam1", "Y": "gam2", "Z": "gam0"}
BACKGROUNDS = {"chebyschev": "chebyshev", "chebyschev-1": "chebyshev", "cosine": "cosine",
               "lin interpolate": "linear", "inv interpolate": "inverse",
               "log interpolate": "logarithmic"}
CRYSTALLITES = {"Size": ("isotropic", (1.0, 1.0, 1.0), (False,) * 3, None),    # what it starts with
                "Mustrain": ("isotropic", (1000.0, 1000.0, 1.0), (False,) * 3, None)}
TENSOR = ("U11", "U22", "U33", "U12", "U13", "U23")
ANODES = {"CuKa": (1.54051, 1.54433), "CrKa": (2.28970, 2.29361), "FeKa": (1.93604, 1.93998),
          "CoKa": (1.78897, 1.79285), "MoKa": (0.70930, 0.713590), "AgKa": (0.559363, 0.563775)}


# Reading the files -------------------------------------------------------------------------------
class _Shell:
    """Stands for an object of a program that is not here; keeps what was stored with it."""

    def __init__(self, *args, **kw):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update({str(k): v for k, v in state.items()})


class _Reader(pickle.Unpickler):
    """Makes numbers, text, lists, dictionaries and NumPy arrays, and nothing else."""
    NUMPY = {"dtype", "ndarray", "_reconstruct", "scalar", "_frombuffer", "MaskedArray",
             "_mareconstruct"}

    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" and name in self.NUMPY:
            return super().find_class(module.replace("numpy.core", "numpy._core"), name)
        if (module, name) == ("_codecs", "encode"):
            return super().find_class(module, name)
        return _Shell


def read_gpx(path):
    """{item: {part: its data}} of a project; the data of the item itself are its part `data`."""
    out = {}
    with open(path, "rb") as f:
        while True:
            try:
                item = _Reader(f, encoding="latin-1").load()
            except EOFError:
                break
            except (pickle.UnpicklingError, ValueError, KeyError, IndexError, TypeError,
                    AttributeError, ImportError) as e:
                raise ValueError(f"{path}: not a project of GSAS-II ({e})") from None
            if not (isinstance(item, list) and item and isinstance(item[0], (list, tuple))):
                raise ValueError(f"{path}: not a project of GSAS-II")
            out[item[0][0]] = {"data": item[0][1], **{part[0]: part[1] for part in item[1:]}}
    if "Controls" not in out and "Phases" not in out:
        raise ValueError(f"{path}: not a project of GSAS-II")
    return out


def read_instrument(path, bank=None):
    """{name: value} of an instrument file, with GSAS-II's names; and what was left out of it."""
    text = Path(path).read_text(encoding="latin-1").splitlines()
    if any(line.startswith("INS") for line in text):
        return _old_instrument(text, bank, path)
    out, here = {}, True
    for line in text:
        if line.startswith("#"):
            words = line.split("Bank")
            if len(words) > 1 and words[1].split(":")[0].strip().isdigit():
                here = bank is None and not out or int(words[1].split(":")[0]) == bank
            continue
        if ":" not in line or not here:
            continue
        for part in line.split(";"):
            key, _, value = part.partition(":")
            if value.strip():
                try:
                    out[key.strip()] = float(value)
                except ValueError:
                    out[key.strip()] = value.strip()
    if "Type" not in out:
        raise ValueError(f"{path}: no instrument parameters" + (f" of bank {bank}" * bool(bank)))
    return out, []


def _old_instrument(text, bank, path):
    """The same from a file of GSAS, whose names have fixed places in the line."""
    lines = {line[:12].ljust(12): line[12:80] for line in text if line.startswith("INS")}
    bank = bank or 1

    def get(key):
        """Numbers of the line `INS bb key`."""
        for front in (f"INS {bank:2d}", f"INS{bank:3d}"):
            for have, value in lines.items():
                if have.startswith(front) and have[6:].strip() == key.strip():
                    return value
        return None
    kind = next((v.split() for k, v in lines.items() if "HTYPE" in k), ["PXC"])
    kind = kind[min(bank, len(kind)) - 1][:3]
    constants = get(" ICONS") or get("ICONS")
    if constants is None:
        raise ValueError(f"{path}: no instrument parameters of bank {bank}")
    # wavelengths (or difC and difA), zero, flags, polarisation, its kind, ratio of wavelengths
    ends = (0, 10, 20, 30, 40, 50, 55, 65)
    c = [0.0 if k == 3 else float(constants[a:b].strip() or 0)
         for k, (a, b) in enumerate(zip(ends, ends[1:]))]
    profiles = {}
    for number in "12345678":
        head = get(f"PRCF{number}")
        if head is None:
            continue
        what, count = (int(v) for v in head.split()[:2])
        values = []
        for row in range(1, (count + 3) // 4 + 1):
            line = get(f"PRCF{number}{row}") or ""
            values += [float(line[i:i + 15] or 0) for i in range(0, len(line.rstrip()), 15)]
        profiles.setdefault(what, values + [0.0] * (12 - len(values)))
    notes = []
    if kind[2] == "T":
        out = {"Type": kind, "difC": c[0], "difA": c[1], "Zero": c[2]}
        angle = get(" BNKPAR") or get("BNKPAR")
        out["2-theta"] = float(angle.split()[1]) if angle else 90.0
        if 3 in profiles:
            p = profiles[3]
            out |= {"alpha": p[0], "beta-0": p[1], "beta-1": p[2], "sig-0": p[3], "sig-1": p[4],
                    "sig-2": p[5], "X": p[7], "Y": p[8]}
        elif 1 in profiles:
            p = profiles[1]
            out |= {"alpha": p[1], "beta-0": p[2], "beta-1": p[3], "sig-0": p[4], "sig-1": p[5],
                    "sig-2": p[6]}
        else:
            raise ValueError(f"{path}: none of its peak shapes is one that is read (1 and 3)")
        return out, notes
    out = {"Type": kind, "Zero": c[2] / 100}
    if c[1]:
        out |= {"Lam1": c[0], "Lam2": c[1], "I(L2)/I(L1)": c[6] or 0.5}
    else:
        out["Lam"] = c[0]
    out["Polariz."] = c[4] if kind[1] == "X" and c[4] else 0.5
    usable = [k for k in (3, 2, 4) if k in profiles]
    if not usable:
        raise ValueError(f"{path}: none of its peak shapes is one that is read (2, 3 and 4)")
    # one whose widths are all zero was never fitted
    what = next((k for k in usable if any(profiles[k][:3])), usable[0])
    p = profiles[what]
    out |= {"U": p[0], "V": p[1], "W": p[2]}
    if what == 4:
        out |= {"X": p[4], "Y": 0.0, "SH/L": p[6] + p[7] if len(p) > 7 else 0.0}
        notes.append("the anisotropic strain of GSAS's fourth peak shape")
    elif what == 3:
        out |= {"X": p[4], "Y": p[5], "SH/L": p[6] + p[7]}
        if p[3]:
            notes.append("P, the Gaussian width by size of GSAS")
    else:
        out |= {"X": p[3], "Y": p[4], "SH/L": 0.0}
    if not out["SH/L"]:
        out["SH/L"] = 0.002                     # as GSAS-II does: 0 cannot be refined
    return out, notes


def read_experiment(path):
    """The phases of an experiment of GSAS, as blocks of a project."""
    phases = {}
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        if not line.startswith("CRS"):
            continue
        phase, key, value = phases.setdefault(line[3:6].strip(), {}), line[6:12], line[12:80]
        phase[key.strip() if "AT" not in key[:4] else key] = value
    out = []
    for number, lines in phases.items():
        if "ABC" not in lines or "SG SYM" not in lines:
            continue
        name = lines.get("PNAM", "").strip() or f"phase{number}"
        atoms, first = [], [k for k in lines if k.startswith("AT") and k.endswith("A")
                            or k.startswith(" AT") and k.endswith("A")]
        for key in first:
            a, b = lines[key], lines[key[:-1] + "B"]
            kind = _element(a[:10].strip())
            x, y, z, occ = (float(a[i:i + 10]) for i in (10, 20, 30, 40))
            U = [float(b[i:i + 10]) for i in range(0, 60, 10)] if b[60:65].strip() == "A" \
                else float(b[:10])
            atoms.append({"label": a[50:58].strip() or f"{kind}{len(atoms) + 1}",
                          "element": kind, "x": [x, y, z], "U": U, "occ": occ})
        lengths = [float(v) for v in lines["ABC"].split()[:3]]
        angles = [float(v) for v in lines["ANGLES"].split()[:3]]
        symmetry = lines["SG SYM"].strip()
        try:                                    # its origin is at the centre, if there is one
            SuperspaceGroup.from_symbol(symmetry + ":2")
            symmetry += ":2"
        except ValueError:
            SuperspaceGroup.from_symbol(symmetry)
        out.append({"name": _name(name, [p["name"] for p in out]), "cell": lengths + angles,
                    "symmetry": symmetry, "atoms": _labels(atoms)})
    if not out:
        raise ValueError(f"{path}: no phase in this experiment")
    return out


# Phases ------------------------------------------------------------------------------------------
def _name(text, taken):
    text = "".join("_" if ch in ":/*, " else ch for ch in str(text).strip()) or "phase"
    base, k = text, 1
    while text in taken:
        k += 1
        text = f"{base}_{k}"
    return text


def _labels(atoms):
    seen = set()
    for atom in atoms:
        atom["label"] = _name(atom["label"], seen)
        seen.add(atom["label"])
    return atoms


def _element(text):
    """'Fe+3' and 'FE+3' of GSAS as 'Fe3+'."""
    symbol = "".join(ch for ch in text.split("_")[0] if ch.isalpha())[:2].capitalize()
    for sign in "+-":
        if sign in text:
            return f"{symbol}{text.split(sign)[1].strip() or 1}{sign}"
    return symbol


def _operations(data, magnetic):
    """The operations that GSAS-II stored, as text; those of a magnetic group with their 1 or -1."""
    rows = [(np.asarray(R, float), np.asarray(t, float)) for R, t in data["SGOps"]]
    if data["SGInv"]:
        rows += [(-R, -t) for R, t in rows]
    rows = [(R, t + np.asarray(c, float)) for c in data["SGCen"] for R, t in rows]
    turn = [1] * len(rows)
    if magnetic:
        flips = data.get("SpnFlp")
        turn = list(flips) if flips is not None and len(flips) == len(rows) else [
            round(float(m) * np.linalg.det(R)) for m, (R, _) in zip(data["MagMom"], rows)]
        if len(turn) != len(rows):
            raise ValueError("the magnetic group of this project is not stored in full")
    return [",".join(map(_coordinate, R, t)) + (f",{'-' if s < 0 else ''}1" if magnetic else "")
            for (R, t), s in zip(rows, turn)]


def _coordinate(row, shift):
    """'-x+1/2' from a row of a rotation and its translation."""
    text = "".join(("-" if v < 0 else "+") + axis for v, axis in zip(row, "xyz") if round(v))
    shift = Fraction(float(shift) % 1).limit_denominator(24)
    return text.removeprefix("+") + (f"+{shift}" if shift % 1 else "")


def _key(group):
    return {(op.R3.astype(int).tobytes(), tuple(np.round(24 * op.v[:3]).astype(int) % 24), op.time)
            for op in group.operations}


def _group(symbol, data, magnetic=False):
    """The group and how to write it: by its symbol, if that means the same operations here."""
    listed = _operations(data, magnetic)
    stored = SuperspaceGroup(listed, None)
    if magnetic:
        return stored, listed
    try:
        named = SuperspaceGroup.from_symbol(symbol)
    except ValueError:
        named = None
    if named is not None and _key(named) == _key(stored):
        return named, symbol
    return stored, listed


def _atoms(phase, notes, name):
    """The atoms of a phase, and what is refined of them."""
    cx, ct, cs, cia = phase["General"]["AtomPtrs"][:4]
    magnetic = phase["General"]["Type"] == "magnetic"
    out, free, order = [], [], []
    for row in phase["Atoms"]:
        if magnetic and not np.any(row[cx + 4:cx + 7]) and "M" not in row[ct + 1]:
            continue
        kind = _element(row[ct])
        isotope = str((phase["General"].get("Isotope") or {}).get(row[ct], "Nat. Abund."))
        if isotope.isdigit() and not magnetic:
            symbol = re.match("[A-Za-z]+", kind).group(0)
            if symbol != kind:
                notes.append(f"{name}: {kind} is {symbol}{isotope}, without its charge")
            kind = f"{symbol}{isotope}"
        atom = {"label": row[ct - 1], "element": kind, "x": list(row[cx:cx + 3]),
                "U": row[cia + 1] if row[cia] == "I" else list(row[cia + 2:cia + 8]),
                "occ": row[cx + 3]}
        if magnetic:
            atom |= {"ion": row[ct].replace("+", ""), "moment": list(row[cx + 4:cx + 7]),
                     "nuclear": False}
            if not np.any(atom["moment"]):
                atom["moment"] = [1e-3] * 3
        out.append(atom)
        order.append(row[cia + 8])
        flags = row[ct + 1] or ""
        free.append([{"F": ["occ"], "X": ["x", "y", "z"], "M": ["mx", "my", "mz"],
                      "U": ["Uiso"] if row[cia] == "I" else list(TENSOR)}[f]
                     for f in flags if f in "FXUM"])
    _labels(out)
    return out, [f"{a['label']}.{n}" for a, f in zip(out, free) for part in f for n in part], \
        dict(zip(order, [a["label"] for a in out]))


# Patterns ----------------------------------------------------------------------------------------
def _instrument(values, notes):
    """The keys of a pattern that describe the instrument, from GSAS-II's names and values."""
    kind = values["Type"]
    if kind[2] not in "CT":
        raise ValueError(f"data of the type {kind} are not read")
    p = {"radiation": "xray" if kind[1] == "X" else "neutron"}
    if kind[2] == "T":
        p |= {"two_theta": abs(values["2-theta"]), "zero": values.get("Zero", 0.0),
              "gsas_shape": True}
        profile = {ours: values.get(name, 0.0) for name, ours in TIMES.items()}
        p["profile"] = {k: v for k, v in profile.items() if v or k in ("difC", "gam1")}
        for name in "alpha-0", "alpha-1":
            if values.get(name):
                notes.append(f"{name} of the instrument")
        return p
    if "Lam1" in values:
        p |= {"wavelength": [values["Lam1"], values["Lam2"]], "ratio": values["I(L2)/I(L1)"]}
    else:
        p["wavelength"] = values["Lam"]
    p["zero"] = values.get("Zero", 0.0)
    if p["radiation"] == "xray":
        P = float(values.get("Polariz.", 0.5))
        if not P:
            notes.append("a polarization of 0; 0.5 is written")
        p["polarization"] = (1 - P) / P if P else 1.0
    p["profile"] = {ours: values.get(name, 0.0) * (FWHM2 / 1e4 if ours in "UVW" else 0.01
                                                   if ours in "XYZ" else 1)
                    for name, ours in ANGLES.items()}
    if not p["profile"]["Z"]:
        del p["profile"]["Z"]
    p["profile"]["SHL"] = max(p["profile"]["SHL"], 0.002)       # the least it calculates with
    tan = np.tan(np.radians(np.arange(0.5, 90)))
    if (np.polyval([p["profile"][k] for k in "UVW"], tan) <= 0).any():
        p["abs_width"] = "zero"            # negative beyond the angles that were measured
    return p


def _sample(sample, p, tof, free, notes):
    """Where the sample stands, and what it absorbs."""
    def value(name):
        v = sample.get(name, [0.0, False])
        return (float(v[0]), bool(v[1])) if isinstance(v, (list, tuple)) else (float(v), False)
    radius = float(sample.get("Gonio. radius", 200.0) or 200.0)
    absorbed, on = value("Absorption")
    capillary = sample.get("Type", "").startswith("Debye")
    if tof or capillary:
        if absorbed or on:
            p["muR"] = absorbed
        if on:
            if tof:
                free.append("muR")
            else:
                notes.append("the absorption is not refined")
    if tof:
        return
    if capillary:
        (x, on_x), (y, on_y) = value("DisplaceX"), value("DisplaceY")
        if x or y or on_x or on_y:
            p |= {"offset": [-x / 2000, -y / 2000], "radius": radius}
            free += ["offset_x"] * on_x + ["offset_y"] * on_y
        return
    shift, on_s = value("Shift")
    deep, on_t = value("Transparency")
    if deep or on_t:
        # GSAS-II calls it 1/mu in cm, but its shift is that of a tenth of the number in mm
        p |= {"transparency": round(deep / 10, 9), "radius": radius}
        free += ["transparency"] * on_t
    if shift or on_s:
        p |= {"displacement": shift / 1000, "radius": radius}
        free += ["displacement"] * on_s
    for name in "SurfRoughA", "SurfRoughB":
        if any(value(name)):
            notes.append("the roughness of the surface")
            break


def _background(data, x, yb, measured, p, free, notes):
    """The background: the same curves where Aperiodic has them, else a fit to the stored one."""
    (function, refined, n, *values), more = data["Background"][:2]
    values, ours = np.asarray(values[:n], float), BACKGROUNDS.get(function)
    rest = np.asarray(yb, float)
    if ours is None:
        notes.append(f"the background function {function}; Chebyshev polynomials stand for it")
        n = max(n, 6)
        p["background"] = list(np.linalg.lstsq(basis("chebyshev", x, n), rest, rcond=None)[0]) \
            if rest.any() else n
    elif not values.any():
        p["background"] = int(n)
    else:
        if function == "chebyschev":            # these are powers, in spite of the name
            values = np.polynomial.chebyshev.poly2cheb(values)
            values = np.pad(values, (0, n - len(values)))
        p["background"] = list(values)
    if ours not in (None, "chebyshev"):
        p["background_function"] = ours
    if refined:
        free.append("b[0-9]*")
    if isinstance(p["background"], list):
        rest = rest - basis(ours or "chebyshev", x, n) @ p["background"]
    tof = "two_theta" in p
    rows = (more.get("peaksList") or [])[:more.get("nPeaks", 0)]
    if rows:
        shapes = [[row[0], 1.0, *(np.array([np.sqrt(max(FWHM2 * row[4], 0)), max(row[6], 0)])
                                  / (1 if tof else 100))] for row in rows]
        # GSAS-II gives a broad peak its whole area within the pattern: found from its curve
        curves = np.stack([bump(x, *row)[0] for row in shapes], axis=1)
        areas = np.linalg.lstsq(curves, rest, rcond=None)[0] if rest.any() else [
            row[2] * (1 if tof else _step(x)) for row in rows]
        p["background_peaks"] = [[row[0], area, *row[2:]] for row, area in zip(shapes, areas)]
        free += [f"peak{k}_{n}" for k, row in enumerate(rows)
                 for n, on in zip(("x", "area", "G", "L"), row[1::2]) if on]
    terms = (more.get("debyeTerms") or [])[:more.get("nDebye", 0)]
    if terms:
        p["background_debye"] = [[t[0], t[2], t[4]] for t in terms]
        free += [f"debye{k}_{n}" for k, t in enumerate(terms)
                 for n, on in zip("ARU", (t[1], t[3], t[5])) if on]
        notes.append("the terms of short-range order are to be scaled again")
    other = more.get("background PWDR") or ["", 0.0]
    if other[0] in measured:
        p |= {"background_file": measured[other[0]], "background_format": "xy",
              "background_scale": -float(other[1])}
        free += ["bscale"] * bool(len(other) > 2 and other[2])
    elif other[0]:
        notes.append(f"the measured background {other[0]}")


def _step(x):
    return float(np.median(np.diff(x)))


def _crystallites(own, p, out, free, tof, wavelength, difC, notes, links):
    """Widths by the size and the strain of the crystallites, and their preferred orientation.
    What one of the widths follows is added to `links`."""
    extra = {}
    for key, ours, narrow, scale in (
            ("Size", "X", "U", difC * 1e-4 if tof else DEG * wavelength / 1e4),
            ("Mustrain", "Y", "U", difC * 1e-6 if tof else 0.018 / np.pi / 100)):
        what = own.get(key)
        if what is None:
            continue
        kind, values, flags, axis = what[:4]

        def width(v):
            return scale / v if key == "Size" else scale * v
        mix = float(values[2])
        if kind == "generalized" or kind == "ellipsoidal":
            notes.append(f"the {'strain' if key == 'Mustrain' else 'size'} of the "
                         f"kind '{kind}' (use `strain`)")
            kind = "isotropic"
        out[ours] = width(values[0]) * mix
        free += [ours] * bool(flags[0])
        if kind == "uniaxial":
            if out.get("width_axis", list(axis)) != list(axis):
                notes.append(f"the axis of the {key.lower()}, which has another than the other")
                continue
            out |= {"width_axis": [int(v) for v in axis], ours + "A": width(values[1]) * mix}
            free += [ours + "A"] * bool(flags[1])
        if mix != 1:
            extra[key] = width(values[0]) * (1 - mix)
        if flags[2]:
            notes.append(f"the share of the Gaussian part of the {key.lower()} is not refined")
    if "width_axis" in out:
        for ours in "XY":                       # what is alike in all directions stays so
            if ours in out and ours + "A" not in out:
                out[ours + "A"] = out[ours]
                if ours in free:
                    links.append((ours + "A", ours))
    if extra:                                   # Gaussian parts go to U, and by size to W too
        size, strain = extra.get("Size", 0.0) ** 2, extra.get("Mustrain", 0.0) ** 2
        base = p["profile"]
        if tof:
            out["S"] = size / FWHM2
            out["profile"] = {"sig1": base.get("sig1", 0.0) + strain / FWHM2}
        else:
            out["profile"] = {"U": base["U"] + size + strain, "W": base["W"] + size}
        notes.append("Gaussian widths of crystallites are added to the phase's own profile")
    turned = own.get("Pref.Ori.")
    if turned and turned[0] == "MD" and (turned[1] != 1 or turned[2]):
        out |= {"axis": [int(v) for v in turned[3]], "r": float(turned[1])}
        free += ["r"] * bool(turned[2])
    elif turned and turned[0] == "SH" and turned[5]:
        notes.append("the texture in spherical harmonics")
    dimmed = own.get("Extinction", [0.0, False])
    if isinstance(dimmed[0], (int, float)) and (dimmed[0] or dimmed[1]):
        if tof:
            out["extinction"] = float(dimmed[0])
            free += ["extinction"] * bool(dimmed[1])
        else:
            notes.append("the extinction in the powder")
    for key in "Babinet", "Layer Disp":
        part = own.get(key)
        part = part.get("BabA") if isinstance(part, dict) else part
        if part and part[0]:
            notes.append(key)


def _strained(group_data, cell, strain):
    """The cell of one pattern: GSAS-II adds these terms to 1/d^2 = A11 h^2 + ... of the phase."""
    places = {"cubic": lambda D: [D[0]] * 3 + [0] * 3,
              "hexagonal": lambda D: [D[0], D[0], D[1], D[0], 0, 0],
              "trigonal": lambda D: [D[0], D[0], D[1], D[0], 0, 0],
              "tetragonal": lambda D: [D[0], D[0], D[1], 0, 0, 0],
              "orthorhombic": lambda D: [*D[:3], 0, 0, 0],
              "triclinic": lambda D: list(D[:6])}
    system, D = group_data["SGSys"], [float(v) for v in strain]
    if group_data.get("SGLaue") in ("3R", "3mR"):
        D = [D[0]] * 3 + [D[1]] * 3
    elif system == "monoclinic":
        place = {"a": 5, "b": 4, "c": 3}[group_data["SGUniq"]]
        D = [*D[:3], *(D[3] if k == place else 0 for k in (3, 4, 5))]
    else:
        D = places[system](D)
    G = np.linalg.inv(_metric(cell))
    A = np.array([G[0, 0], G[1, 1], G[2, 2], 2 * G[0, 1], 2 * G[0, 2], 2 * G[1, 2]]) + D
    G = np.array([[A[0], A[3] / 2, A[4] / 2], [A[3] / 2, A[1], A[5] / 2],
                  [A[4] / 2, A[5] / 2, A[2]]])
    M = np.linalg.inv(G)
    a = np.sqrt(np.diag(M))
    return [*a, *(DEG * np.arccos(M[i, j] / (a[i] * a[j])) for i, j in ((1, 2), (0, 2), (0, 1)))]


def _metric(cell):
    a, angles = np.asarray(cell[:3], float), np.cos(np.radians(cell[3:6]))
    C = np.eye(3)
    for (i, j), v in zip(((1, 2), (0, 2), (0, 1)), angles):
        C[i, j] = C[j, i] = v
    return C * np.outer(a, a)


# The project -------------------------------------------------------------------------------------
def from_gpx(path, output, histogram=None):
    """(document, [(file, columns)], notes) of the powder patterns and phases of a project.
    `histogram` takes those patterns only whose names contain this text."""
    items, output = read_gpx(path), Path(output)
    notes, files = [], []
    made = ((items.get("Controls") or {}).get("data") or {}).get("LastSavedUsing")
    early = not str(made).isdigit() or int(made) < 5000
    chosen = {k: v for k, v in items.items() if k.startswith("PWDR")
              and (histogram is None or histogram in k)}
    if not chosen:
        raise ValueError(f"{path}: no powder pattern" + (f" with '{histogram}' in its name"
                                                         if histogram else ""))
    phases = {k: v for k, v in (items.get("Phases") or {}).items()
              if isinstance(v, dict) and "General" in v}
    out, names, atoms_free, labels, flags = [], {}, {}, {}, {}
    for key, phase in phases.items():
        general = phase["General"]
        if general.get("Super") or general.get("Modulated"):
            raise ValueError(f"{key}: modulated phases are not read")
        used = [h for h, own in phase["Histograms"].items() if own.get("Use", True)]
        if not set(used) & set(chosen):
            continue
        name = names[key] = _name(key, names.values())
        magnetic = general["Type"] == "magnetic"
        data = general["SGData"]
        group, symmetry = _group(data["SpGrp"], data, magnetic)
        entry = {"name": name, "cell": [float(v) for v in general["Cell"][1:7]],
                 "symmetry": symmetry}
        if phase["Atoms"] and general["Type"] != "macromolecular":
            entry["atoms"], atoms_free[name], labels[phase["ranId"]] = _atoms(phase, notes, name)
        elif phase["Atoms"]:
            notes.append(f"{key}: the atoms of a macromolecule")
        flags[name] = bool(general["Cell"][0])
        extracted = any(phase["Histograms"][h].get("LeBail") for h in used if h in chosen)
        if extracted or not entry.get("atoms") or general.get("doPawley"):
            entry["lebail"] = True
            entry.pop("atoms", None)
            atoms_free.pop(name, None)
        out.append(entry)
        if any(v for v in (phase.get("RBModels") or {}).values()):
            notes.append(f"{key}: the rigid bodies; their atoms are free")
        held = ((items.get("Restraints") or {}).get("data") or {}).get(key) or {}
        n = sum(len(v) for kind in held.values() if isinstance(kind, dict) and kind.get("Use", True)
                for v in kind.values() if isinstance(v, list))
        if n:
            notes.append(f"{key}: its {n} restraint" + "s" * (n > 1))
    measured, blocks, first, more, links = {}, [], [], [], []
    several = len(chosen) > 1
    taken = []
    for k, (key, item) in enumerate(chosen.items()):
        stem = Path(key[5:].split(" Bank")[0].strip()).stem or f"pattern{k + 1}"
        block = _name(stem, taken)
        taken.append(block)
        file = output.with_name(f"{output.stem}-{block}.xy" if several else f"{output.stem}.xy")
        measured[key] = file.name
        x, y, w = (np.ma.filled(np.ma.asarray(v), 0).astype(float)
                   for v in item["data"][1][:3])
        there = w > 0
        files.append((file, np.column_stack([x, y, 1 / np.sqrt(np.where(there, w, 1))])[there]))
    for (key, item), block in zip(chosen.items(), taken):
        remarks, free, front = [], [], f"{block}/" if several else ""
        values = {n: v[1] if isinstance(v, (list, tuple)) else v
                  for n, v in item["Instrument Parameters"][0].items()}
        p = _instrument(values, remarks)
        tof = "two_theta" in p
        p = {**({"name": block} if several else {}), "file": measured[key], "format": "xy", **p}
        for name, v in item["Instrument Parameters"][0].items():
            ours = {**(TIMES if tof else ANGLES), "Zero": "zero", "Lam": "wavelength",
                    "Lam1": "wavelength", "I(L2)/I(L1)": "ratio"}.get(name)
            if isinstance(v, (list, tuple)) and len(v) > 2 and v[2] and ours:
                free.append(ours)
        limits = item["Limits"]
        lo, hi = (float(v) for v in limits[1][:2])
        p["limits"] = [lo, hi]
        if len(limits) > 2:
            p["exclude"] = [[float(v) for v in part[:2]] for part in limits[2:]]
        sample = item["Sample Parameters"]
        _sample(sample, p, tof, free, remarks)
        x, _, w, _, yb = (np.ma.filled(np.ma.asarray(v), 0).astype(float)
                          for v in item["data"][1][:5])
        inside = (x >= lo) & (x <= hi) & (w > 0)
        for a, b in p.get("exclude", ()):
            inside &= (x < a) | (x > b)
        step = _step(x[inside])
        if not tof and early and np.ptp(np.diff(x[inside])) > 0.05 * step and not p.get("exclude"):
            remarks.append("the steps are uneven, and GSAS-II multiplies the peaks by them")
        under = []
        _background(item, x[inside], yb[inside], measured, p, under, remarks)
        counted = float(item["data"][0].get("wtFactor", 1.0)) \
            if isinstance(item["data"][0], dict) else 1.0
        if counted != 1:
            p["weight"] = counted
        wave = p.get("wavelength")
        wave = wave[0] if isinstance(wave, list) else wave
        scale, on = sample["Scale"]
        p["phases"], scales = {}, []
        for phase_key, name in names.items():
            phase = phases[phase_key]
            own = phase["Histograms"].get(key)
            entry = next(e for e in out if e["name"] == name)
            if own is None or not own.get("Use", True):
                continue
            mine, widths, alike = {}, [], []
            _crystallites(own, p, mine, widths, tof, wave, p["profile"].get("difC"), remarks,
                          alike)
            links += [{"target": f"{front}{name}:{a}", "source": f"{front}{name}:{b}"}
                      for a, b in alike]
            free += [f"{name}:{n}" for n in widths]
            shifts = own.get("HStrain") or [[0.0], [False]]
            if np.any(shifts[0]) or any(shifts[1]):
                mine["cell"] = _strained(phase["General"]["SGData"], entry["cell"], shifts[0])
                if any(shifts[1]):
                    free += [f"{name}:{n}" for n in CELL]
            if not entry.get("lebail"):
                share, share_on = own["Scale"][:2]
                volume = Cell(*entry["cell"]).volume
                # its early versions multiply by the step, and its lengths are ten times fm
                unit = 1.0 if tof else step / 2 if early else 0.005
                if p["radiation"] != "xray":
                    unit *= 0.01
                mine["scale"] = float(scale) * float(share) / volume * unit
                scales.append((name, bool(share_on)))
            p["phases"][name] = mine
        first += [front + n for n in under]
        loose = [n for n, moves in scales if moves]
        if on and scales:                       # the scale of the pattern moves all of them
            tied = [n for n, _ in scales if n not in loose]
            if tied:
                first.append(f"{front}{tied[0]}:scale")
                base = p["phases"][tied[0]]["scale"]
                links += [{"target": f"{front}{n}:scale", "source": f"{front}{tied[0]}:scale",
                           "factor": p["phases"][n]["scale"] / base} for n in tied[1:]]
        first += [f"{front}{n}:scale" for n in loose]
        more += [front + n for n in free]
        blocks.append(p)
        notes += [f"{key}: {n}" if several else n for n in remarks]
    atoms = [f"{name}:{n}" for name, on in flags.items() if on for n in CELL]
    atoms += [f"{name}:{n}" for name, rows in atoms_free.items() for n in rows]
    held = _constraints(items, phases, names, labels, chosen, taken if several else [""], links,
                        out, notes)
    free = [[n for n in names_ if n not in held] for names_ in (first, more, atoms)]
    doc = {"title": Path(path).stem, "phases": out, "patterns": blocks}
    if any(free):
        doc["refine"] = {"free": [s for s in free if s]}
        if links:
            doc["refine"]["links"] = links
    return doc, files, list(dict.fromkeys(notes))


PHASE_NAMES = {"Afrac": "occ", "AUiso": "Uiso", "dAx": "x", "dAy": "y", "dAz": "z",
               "AMx": "mx", "AMy": "my", "AMz": "mz", **{"A" + n: n for n in TENSOR}}
SHARED = {"Size;i": "X", "Mustrain;i": "Y", "Size;a": "XA", "Mustrain;a": "YA"}


def _constraints(items, phases, names, labels, chosen, prefixes, links, out, notes):
    """Adds the links that a project holds to `links`, and returns what is not to be refined."""
    stored = (items.get("Constraints") or {}).get("data") or {}
    phase_of = {phases[k].get("ranId"): n for k, n in names.items()}
    pattern_of = {item["Sample Parameters"].get("ranId"): p
                  for (_, item), p in zip(chosen.items(), prefixes)}
    entries = {e["name"]: e for e in out}
    held, cells = set(), {}

    def ours(v):
        """Our name of a variable, `None` if it is not here."""
        if not isinstance(v, _Shell):
            return None
        phase, what = phase_of.get(v.phase), v.name
        if phase is None:
            return None
        if v.histogram is not None:
            front = pattern_of.get(v.histogram)
            if front is None or what not in SHARED:
                return None
            return f"{front}/{phase}:{SHARED[what]}" if front else f"{phase}:{SHARED[what]}"
        if v.atom is not None:
            label = next((rows[v.atom] for rows in labels.values() if v.atom in rows
                          and rows is labels.get(v.phase)), None)
            atom = next((a for a in entries[phase].get("atoms", ()) if a["label"] == label), None)
            if atom is None or what not in PHASE_NAMES:
                return None
            tensor = isinstance(atom["U"], list)
            if what == "AUiso" and tensor or what[:3] == "AU1" and not tensor \
                    or what[:2] == "AU" and what[2:].isdigit() and not tensor:
                return None
            return f"{phase}:{label}.{PHASE_NAMES[what]}"
        return None

    for rows in stored.values():
        if not isinstance(rows, list):
            continue
        for row in rows:
            terms, (constant, _, kind) = row[:-3], row[-3:]
            variables = [v for _, v in terms]
            if any(isinstance(v, _Shell) and v.name in {f"A{i}" for i in range(6)}
                   and v.atom is None and v.histogram is None for v in variables):
                pair = tuple(phase_of.get(v.phase) for v in variables)
                if kind == "e" and None not in pair and len(set(pair)) == 2:
                    cells.setdefault(tuple(sorted(pair, key=list(entries).index)), []).append(row)
                continue
            if kind == "h":
                held |= {ours(v) for v in variables}
                continue
            if all(isinstance(v, _Shell) and v.name == "Scale" for v in variables):
                continue                        # the scales are those of the phases here
            found = [ours(v) for v in variables]
            if kind == "e":
                known = [(f, m) for f, (m, _) in zip(found, terms) if f]
                for name, m in known[1:]:
                    links.append({"target": name, "source": known[0][0],
                                  **({"factor": m / known[0][1]} if m != known[0][1] else {})})
            elif any(found):
                notes.append("a constraint on " + ", ".join(f for f in found if f))
    for (base, other), rows in cells.items():
        a, b = entries[base]["cell"], entries[other]["cell"]
        if np.allclose(a, b, rtol=1e-5):
            links += [{"target": f"{other}:{n}", "source": f"{base}:{n}"} for n in CELL]
        else:
            notes.append(f"the cell of {other} follows that of {base}")
    return held


def _what(path):
    """What a file holds: instrument, experiment, phase or data."""
    text = Path(path).read_bytes()[:200000].decode("latin-1")
    for kind, mark in (("experiment", r"^CRS\d"), ("instrument", r"^INS .{8}"),
                       ("instrument", r"^#GSAS-II instrument|^Type:P"),
                       ("phase", r"^\s*_atom_site_fract_x")):
        if re.search(mark, text, re.M):
            return kind
    return "data"


def _first_bank(path):
    """The number of the first BANK of a raw file of GSAS; None for other files and for bank 1."""
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            words = line.split()
            if words[:1] == ["BANK"] and len(words) > 1 and words[1].isdigit():
                return int(words[1]) if int(words[1]) > 1 else None
    return None


def from_files(paths, output, bank=None, names=None):
    """(document, [], notes) from measured patterns, the instrument files that go with them (one
    for all, or one for each in the same order) and phases, as CIFs or an experiment of GSAS.
    Without patterns there is one for each instrument, to be simulated; without phases the project
    is for `lines` and `cell`. `names` are for the patterns, in place of those of the files."""
    from .cif import convert as read_cif
    sorts = {"data": [], "instrument": [], "experiment": [], "phase": []}
    for path in paths:
        sorts[_what(path)].append(path)
    data, instruments = sorts["data"], sorts["instrument"]
    if not instruments or not (data or sorts["phase"] or sorts["experiment"]):
        raise ValueError("give a .gpx, or patterns with their instrument files and phases (CIF, "
                         "EXP): here are " + ", ".join(f"{len(v)} {k}" for k, v in sorts.items()))
    if data and len(instruments) not in (1, len(data)):
        raise ValueError(f"{len(instruments)} instrument files for {len(data)} patterns")
    phases, notes = [], []
    for path in sorts["phase"]:
        doc, more = read_cif(path)
        if "q" in doc:
            raise ValueError(f"{path}: modulated phases are not read here")
        phases.append({"name": _name(Path(path).stem, [p["name"] for p in phases]),
                       **{k: doc[k] for k in ("cell", "symmetry", "atoms")}})
        notes += [f"{Path(path).name}: {n}" for n in more]
    for path in sorts["experiment"]:
        for phase in read_experiment(path):
            phases.append({**phase, "name": _name(phase["name"], [p["name"] for p in phases])})
    blocks, several, first = [], len(data or instruments) > 1, []
    if names and len(names) != len(data or instruments):
        raise ValueError(f"{len(names)} names for {len(data or instruments)} patterns")
    for k, path in enumerate(data or instruments):          # without data, to be simulated
        instrument, own = instruments[k if len(instruments) > 1 else 0], bank
        if data and bank is None:
            own = _first_bank(path)
        try:
            values, more = read_instrument(instrument, own)
        except ValueError:                      # a file of one bank, numbered as it likes
            if bank is not None or own is None:
                raise
            values, more = read_instrument(instrument)
            more = [*more, f"{Path(instrument).name} has no bank {own}: its first one is used"]
        name = _name(names[k] if names else Path(path).stem, [b["name"] for b in blocks])
        block = {"name": name, **({"file": os.path.relpath(path, Path(output).parent)}
                                  if data else {}),
                 **({"bank": bank} if bank else {}), **_instrument(values, more),
                 "background": 6}
        widths, wave = {}, np.atleast_1d(block.get("wavelength", 1.0))[0]
        _crystallites(CRYSTALLITES, block, widths, [], "two_theta" in block, wave,
                      block["profile"].get("difC"), more, [])
        if phases:
            block["phases"] = {p["name"]: dict(widths) for p in phases}
        blocks.append(block)
        notes += [f"{name}: {n}" for n in more]
        first += [(f"{name}/" if several else "") + n
                  for n in ("b[0-9]*", *(f"{p['name']}:scale" for p in phases))]
    if not several:
        del blocks[0]["name"]
    title = Path((data or instruments)[0]).stem
    if not phases:
        return {"title": title, "patterns": blocks}, [], notes
    return {"title": title, "phases": phases, "patterns": blocks,
            "refine": {"free": [first]}}, [], notes


def convert(paths, output, histogram=None, bank=None, names=None):
    """Write the project `output` and its data files; returns (document, notes)."""
    from .project import dump
    output, path = Path(output), paths[0]
    if Path(path).suffix.lower() == ".gpx":
        if len(paths) > 1:
            raise ValueError("a .gpx holds all of a project: give it alone")
        if names:
            raise ValueError("the patterns of a .gpx have names")
        doc, files, notes = from_gpx(path, output, histogram)
    else:
        doc, files, notes = from_files(paths, output, bank, names)
    dump(_plain(doc), output)
    text = f"# Made from {', '.join(Path(p).name for p in paths)}\n"
    if notes:
        text += "# Not carried over, or changed:\n" + "".join(f"#   {n}\n" for n in notes)
    output.write_text(text + output.read_text(encoding="utf-8"), encoding="utf-8")
    for name, rows in files:
        np.savetxt(name, rows, fmt="%.10g")
    return doc, notes
