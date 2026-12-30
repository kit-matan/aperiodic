"""Scattering lengths of nuclei for neutrons: isotopes, absorbers and resonances.

A natural element has the length of its mixture of isotopes, `Li`; one isotope is written `Li7`,
and D is `D` or `H2`. An absorber has an imaginary part as well, sigma_a / (2 lambda), which does
not depend on the wavelength where the absorption grows with it. It does near a resonance, so
natural Sm, Eu, Gd, Er, Yb, Lu, Cd and nine isotopes have lengths that go with the wavelength.

The sign: physicists write b' - ib'' for waves exp(-iQr). The structure factors of crystallography
are sums of exp(2 pi i hx), the complex conjugates, so here it is b' + ib'', as f' + if'' is.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

THERMAL = 1.798                      # Angstrom, 2200 m/s, for which cross-sections are given
ENERGY = 0.0818042                   # eV Angstrom^2: h^2 / 2m
LEAST = 0.01                         # fm: a natural element's smaller imaginary part is left out
# natural elements that vary because of one isotope: which, and its share of the atoms
THROUGH = {"Cd": ("Cd113", 0.1222), "Lu": ("Lu176", 0.0259)}
# Breit and Wigner's formula for one level: energy and width, eV (S. F. Mughabghab, Atlas of
# Neutron Resonances); its height is that of the absorption at 1.798 A
LEVELS = {"Cd113": (0.178, 0.113)}


@lru_cache(None)
def _tables():
    """{isotope: (b', sigma_a, mass, sigma_i)}, {element: (sigma_a, sigma_i)},
    {name: rows of (energy, b', b'')}."""
    isotopes, natural, resonances, rows = {}, {}, {}, None
    for line in Path(__file__).with_name("neutron.dat").read_text(encoding="utf-8").splitlines():
        words = line.split()
        if words[0] == "#":
            continue
        if words[0] == ">":
            rows = resonances[words[1]] = []
        elif rows is not None:
            rows.append([float(v) for v in words])
        elif words[1] == "-":
            natural[words[0]] = tuple(map(float, words[2:]))
        else:
            isotopes[words[0]] = tuple(map(float, words[1:]))
    return isotopes, natural, {k: np.array(v).T for k, v in resonances.items()}


def nuclide(element):
    """(symbol, mass number or None) of an atom's element: Li, Li7, or an ion such as Fe3+."""
    m = re.fullmatch(r"([A-Za-z]{1,2})(\d*)([+-]?)\d*", element.strip())
    if not m:
        if re.match(r"\d+-?[A-Za-z]", element):
            number, symbol = re.match(r"(\d+)-?([A-Za-z]+)", element).groups()
            raise ValueError(f"element '{element}': write this isotope as {symbol}{number}")
        raise ValueError(f"element '{element}' is not known")
    symbol, number, sign = m.groups()
    symbol = symbol.capitalize()
    if not number or sign:
        return symbol, None
    if f"{symbol}{number}" not in _tables()[0]:
        known = [k for k in _tables()[0] if re.match("[A-Za-z]+", k).group(0) == symbol]
        raise ValueError(f"no scattering length for an isotope {symbol}{number}"
                         + (f"; there are {', '.join(known)}" if known else ""))
    return symbol, int(number)


def varies(element):
    """Whether the scattering length goes with the wavelength."""
    symbol, number = nuclide(element)
    name = f"{symbol}{number or ''}"
    return name in _tables()[2] or name in THROUGH or name in LEVELS


def _resonance(name, wavelength):
    energy = ENERGY / np.asarray(wavelength, float)**2
    if name in LEVELS:
        centre, width = LEVELS[name]
        b, absorbed = _tables()[0][name][:2]

        def shape(e):
            return (e - centre + 0.5j * width) / ((e - centre)**2 + width**2 / 4)
        usual = shape(ENERGY / THERMAL**2)
        height = absorbed / (2000 * THERMAL * usual.imag)
        return b + height * (shape(energy) - usual.real)
    e, re, im = _tables()[2][name]
    return np.interp(energy, e, re) + 1j * np.interp(energy, e, im)


def scattering_length(element, wavelength=None):
    """b' + ib'' in fm for a wavelength in Angstrom, or an array of them; without one, that at
    1.798 A."""
    import gemmi
    symbol, number = nuclide(element)
    wavelength = THERMAL if wavelength is None else wavelength
    name = f"{symbol}{number or ''}"
    isotopes, natural, resonances = _tables()
    if name in resonances or name in LEVELS:
        return _resonance(name, wavelength)
    if number:
        b, absorbed = isotopes[name][:2]
        return b + 1j * absorbed / (2000 * THERMAL) * np.ones(np.shape(wavelength))
    b = gemmi.Element(symbol).neutron92.calculate_sf(0.0)
    imaginary = natural.get(symbol, (0.0, 0.0))[0] / (2000 * THERMAL)
    b = b + 1j * (imaginary if imaginary >= LEAST else 0.0) * np.ones(np.shape(wavelength))
    if name in THROUGH:
        isotope, share = THROUGH[name]
        b = b + share * (_resonance(isotope, wavelength) - _resonance(isotope, THERMAL))
    return b



def incoherent(element):
    """The incoherent cross-section in barn, of spins and isotopes."""
    symbol, number = nuclide({"D": "H2"}.get(element.strip(), element))
    isotopes, natural, _ = _tables()
    return isotopes[f"{symbol}{number}"][3] if number else natural.get(symbol, (0.0, 0.0))[1]


def atomic_weight(element):
    """Of the natural element, or of the isotope that is named."""
    import gemmi
    if re.fullmatch(r"[A-Za-z]{1,2}\d+", element) and element.capitalize() in _tables()[0]:
        return _tables()[0][element.capitalize()][2]
    return gemmi.Element(re.match(r"[A-Za-z]{1,2}", element).group(0)).weight
