"""Atomic scattering factors for X-rays, neutrons and electrons, and magnetic form factors."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .magnetic_table import RADIAL_INTEGRALS
from .neutrons import nuclide, scattering_length

# gamma r0 / 2 in fm per Bohr magneton: magnetic amplitude of 1 mu_B at Q = 0
MAGNETIC_LENGTH = 2.6954
FURTHEST = 2.0            # 1/A: how far the sums of Gaussians for X-rays hold


@lru_cache(None)
def _xray_table():
    """{element: curve of Compton scattering}, {element: curve of log f0 beyond FURTHEST}."""
    out, kind, s = {"compton": {}, "far": {}}, None, None
    for line in Path(__file__).with_name("xray.dat").read_text(encoding="utf-8").splitlines():
        words = line.split()
        if words[0] == ">":
            kind, s = words[1], np.array(words[2:], float)
        elif words[0] != "#":
            v = np.array(words[1:], float)
            out[kind][words[0]] = PchipInterpolator(np.r_[0, s], np.r_[0, v]) \
                if kind == "compton" else PchipInterpolator(s, np.log(v))
    return out["compton"], out["far"]


def _beyond(symbol, s2, f):
    """f0 beyond FURTHEST, joined to the Gaussians there."""
    import gemmi
    symbol = "H" if symbol == "D" else symbol
    far = _xray_table()[1].get(symbol)
    if far is None:
        return f
    table = gemmi.Element(symbol).it92
    end = sum(a * np.exp(-b * FURTHEST**2) for a, b in zip(table.a, table.b)) + table.c
    return end * np.exp(far(np.clip(np.sqrt(s2), FURTHEST, far.x[-1])) - far(FURTHEST))


def compton(element, stol):
    """How many electrons of an atom scatter X-rays incoherently, without the factors for the
    energy that is lost."""
    symbol = nuclide(element)[0]
    curve = _xray_table()[0].get("H" if symbol == "D" else symbol)
    if curve is None:
        raise ValueError(f"no Compton scattering is tabulated for '{element}'")
    return curve(np.minimum(stol, curve.x[-1]))


def scattering_factor(element, stol, radiation="xray", wavelength=None, dispersion=None):
    """f(sin(theta)/lambda): electrons (X-ray), fm (neutron), Angstrom (electron). For neutrons
    each value of `stol` may have a wavelength of its own."""
    import gemmi
    named = re.match(r"[A-Za-z]{1,2}", element)
    symbol = named.group(0) if named else nuclide(element)[0]        # which refuses it
    el = gemmi.Element(symbol)
    if el.atomic_number == 0:
        raise ValueError(f"unknown element '{element}'")
    s2 = np.asarray(stol, float) ** 2
    if radiation == "neutron":
        if dispersion is not None:
            raise ValueError("dispersion corrections apply to X-rays only")
        return scattering_length(element, wavelength) * np.ones(s2.shape, complex)
    if radiation == "electron":
        table = el.c4322
        f = sum(a * np.exp(-b * s2) for a, b in zip(table.a, table.b))
        return f.astype(complex)
    if radiation != "xray":
        raise ValueError(f"unknown radiation '{radiation}'")
    charge = re.search(r"(\d*)([+-])$", element)
    q = 0 if not charge else int(charge.group(1) or 1) * (1 if charge.group(2) == "+" else -1)
    ignoring = gemmi.IT92_get_ignore_charge()
    gemmi.IT92_set_ignore_charge(False)      # by default gemmi gives every ion the neutral atom
    try:
        table = gemmi.IT92_get_exact(el, q)
    finally:
        gemmi.IT92_set_ignore_charge(ignoring)
    if table is None:
        raise ValueError(f"no X-ray scattering factor for '{element}'")
    f = sum(a * np.exp(-b * s2) for a, b in zip(table.a, table.b)) + table.c
    if dispersion is None and wavelength:
        dispersion = gemmi.cromer_liberman(z=el.atomic_number, energy=gemmi.hc / wavelength)
    if (s2 > FURTHEST**2).any():
        f = np.where(s2 > FURTHEST**2, _beyond(el.name, s2, f), f)
    fp, fpp = dispersion if dispersion is not None else (0.0, 0.0)
    return f + fp + 1j * fpp


def _far_electron_factor(element, stol):
    """The electron form factor at any angle. The table ends at sin(theta)/lambda = 2; beyond that
    it follows from the X-ray one (Mott and Bethe)."""
    import gemmi
    f = scattering_factor(element, stol, "electron").real
    far = stol > 2
    if far.any():
        symbol = re.match(r"[A-Za-z]{1,2}", element).group(0)
        cloud = np.clip(scattering_factor(symbol, stol[far]).real, 0, None)
        f[far] = 0.0239337 * (gemmi.Element(symbol).atomic_number - cloud) / stol[far] ** 2
    return f


@lru_cache(maxsize=256)
def _absorptive_kernel(element, top):
    """For g = 0 .. 4 `top` (1/A): the products f(g/2 + p) f(g/2 - p) d2p / 2 over a grid of p,
    and the exponents p^2 - g^2/4."""
    x, w = np.polynomial.legendre.leggauss(24)
    edges = np.array([0, .5, 1, 2, 4, 8, 16, 40.])
    p = np.concatenate([(b - a) / 2 * x + (a + b) / 2 for a, b in zip(edges, edges[1:])])
    w = np.concatenate([(b - a) / 2 * w for a, b in zip(edges, edges[1:])]) * p
    angle = (np.arange(48) + .5) * np.pi / 96
    g = np.linspace(0, 2 * top, 12 * top + 1)
    square = p[None, :, None] ** 2 + g[:, None, None] ** 2 / 4
    cross = (p[:, None] * np.cos(angle))[None] * g[:, None, None]
    f = _far_electron_factor(element, np.sqrt(np.maximum(np.stack([square + cross, square - cross]),
                                                         0)) / 2)
    return g, (f[0] * f[1]).mean(axis=2) * w * np.pi, p**2 - g[:, None] ** 2 / 4


def absorptive_factor(element, stol, U):
    """(value, slope by U) of the form factor, in Angstrom, that thermal diffuse scattering of
    electrons gives to the absorption, for the isotropic displacement U in A^2 of an atom that
    vibrates by itself. It is to be multiplied by the relativistic mass ratio, the wavelength (A)
    and, as the elastic one, by the Debye-Waller factor.

    A phase plate that trembles loses from the elastic wave half the variance of its phase; with
    the phase of one atom ~ f(g) this is half the integral over the plane of
    f(g/2 + p) f(g/2 - p) [1 - exp(-4 pi^2 U (p^2 - g^2/4))] (Hall and Hirsch).
    """
    stol = np.asarray(stol, float)
    g, products, exponent = _absorptive_kernel(element, max(2, int(np.ceil(2 * stol.max(initial=0)))))
    U = max(float(U), 0.0)
    # interpolated together with the Debye-Waller factor: without it the values grow like
    # exp(pi^2 U g^2)
    square = 2 * np.pi**2 * g[:, None] ** 2
    both = square + 4 * np.pi**2 * exponent
    fade, damped = np.exp(-U * square), np.exp(-U * both)
    value = CubicSpline(g, (products * (fade - damped)).sum(1))(2 * stol)
    slope = CubicSpline(g, (products * (both * damped - square * fade)).sum(1))(2 * stol)
    square = 8 * np.pi**2 * stol**2
    return value * np.exp(U * square), (slope + square * value) * np.exp(U * square)


F_SHELLS = frozenset("Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Th Pa U Np Pu Am Cm".split())


def magnetic_form_factor(ion, stol, g=2.0):
    """<j0> + c <j2>, with the share of the orbits in the moment by g: c = (2 - g)/g for the Lande
    factor of rare earths and actinides, whose L and S make up J, and (g - 2)/g for the d electrons of
    transition metals, where g tells how much is left of L (Brown, Int. Tables C, 4.4.5). An unknown ion
    is an error, never a silent f = 1."""
    name = ion.strip()
    if name not in RADIAL_INTEGRALS:
        # 'Fe2+' -> 'Fe2', 'Cu+' -> 'Cu1' (a bare sign is a charge of one), 'Fe' -> 'Fe0'
        m = re.fullmatch(r"([A-Z][a-z]?)(\d*)(\+?)([a-c]?)", name)
        if m:
            name = m.group(1) + (m.group(2) or ("1" if m.group(3) else "0")) + m.group(4)
    if name not in RADIAL_INTEGRALS:
        raise ValueError(f"no magnetic form factor for '{ion}'")
    j0, j2 = RADIAL_INTEGRALS[name]
    s2 = np.asarray(stol, float) ** 2

    def expansion(c):
        return c[0] * np.exp(-c[1] * s2) + c[2] * np.exp(-c[3] * s2) \
            + c[4] * np.exp(-c[5] * s2) + c[6] * np.exp(-c[7] * s2) + c[8]

    f = expansion(j0)
    if g != 2.0:
        share = (2.0 - g) / g * (1 if re.match("[A-Z][a-z]?", name)[0] in F_SHELLS else -1)
        f = f + share * s2 * expansion(j2)
    return f
