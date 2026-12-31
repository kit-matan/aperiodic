"""What a substance does to X-rays and neutrons against their energy: the dispersion corrections of
its elements, how strongly it absorbs, and where its absorption edges are."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import answers
from .beside import powders
from .neutrons import THERMAL, _tables, atomic_weight, incoherent, nuclide, scattering_length
from .scaling import attenuation_table

KEV = 12.398419843                   # keV A
AVOGADRO = 0.602214076               # mol^-1 cm^3/A^3
SHELLS = ["K", *(f"{s}{k}" for s, n in (("L", 3), ("M", 5), ("N", 7)) for k in range(1, n + 1))]
NEAR = 0.1                           # keV beside an edge where the neighbours of an atom matter


def edges(symbol):
    """[(name, energy in keV)] of the absorption edges above 1 keV, the K edge first."""
    import gemmi
    energy = attenuation_table(symbol)[0]
    steps = energy[1:][np.diff(energy) == 0][::-1].tolist()
    # the K shell of the elements up to neon is bound less than that
    return list(zip(SHELLS, steps)) if gemmi.Element(symbol).atomic_number > 10 else []


def dispersion(symbol, energy):
    """(f', f'') of the free atom at each energy in keV, after Cromer and Liberman."""
    import gemmi
    z = gemmi.Element(symbol).atomic_number
    return np.array([gemmi.cromer_liberman(z=z, energy=1000 * float(e))
                     for e in np.atleast_1d(energy)]).T


class Substance:
    """Atoms {element: number} in a volume in A^3, or in an unknown one."""

    def __init__(self, atoms, volume=None):
        self.atoms = {k: n for k, n in atoms.items() if n > 0}
        self.volume = volume
        self.weight = sum(n * atomic_weight(k) for k, n in self.atoms.items())

    @classmethod
    def of_formula(cls, formula, density=None):
        from .smallangle import composition
        out = cls(composition(formula))
        if density is not None:
            if density <= 0:
                raise ValueError("--density must be above nothing")
            out.volume = out.weight / density / AVOGADRO
        return out

    @property
    def density(self):
        return None if self.volume is None else self.weight / self.volume / AVOGADRO

    def xrays(self, energy):
        """{element: its part of the mass attenuation in cm2/g} at each energy in keV."""
        out = {}
        for name, n in self.atoms.items():
            table, mu = attenuation_table(nuclide(name)[0])
            if np.min(energy) < table[0] or np.max(energy) > table[-1]:
                raise ValueError(f"attenuation is known from {table[0]:g} to {table[-1]:g} keV")
            out[name] = n * atomic_weight(name) * np.exp(np.interp(
                np.log(energy), np.log(table), np.log(mu))) / self.weight
        return out

    def neutrons(self, wavelength):
        """{element: its part of the absorption, and of the scattering, in cm2/g}, at each
        wavelength in A."""
        isotopes, natural, resonances = _tables()
        out = {}
        for name, n in self.atoms.items():
            symbol, number = nuclide({"D": "H2"}.get(name, name))
            b = scattering_length(name, wavelength)
            if number:
                absorbed = isotopes[f"{symbol}{number}"][1]
            else:
                absorbed = natural.get(symbol, (0.0, 0.0))[0]
            usual = absorbed * np.asarray(wavelength) / THERMAL
            absorbed = np.where(np.isclose(b.imag, scattering_length(name).imag), usual,
                                2000 * np.asarray(wavelength) * b.imag)
            scattered = 4 * np.pi * abs(b)**2 / 100 + incoherent(name)
            barn = n * AVOGADRO / self.weight
            out[name] = barn * absorbed, barn * scattered
        return out


# The command -----------------------------------------------------------------------------------
def sample(args):
    """(substance, wavelength of the project or None, whether it is neutrons)."""
    path = Path(args.sample)
    if path.suffix.lower() not in (".yaml", ".yml"):
        return Substance.of_formula(args.sample, args.density), None, args.neutrons
    from .__main__ import ordinary_phase
    from .project import PowderProject, Project
    p = Project.load(args.sample)
    if isinstance(p, PowderProject):
        r = p.refinement()
        st = ordinary_phase(r.phases, args.phase).structure
        fixed = [q for q in powders(r.patterns) if q.unit != "us"]
        radiation = (fixed or r.patterns)[0].radiation
        wavelength = fixed[0].wavelength[0] if fixed else None
    else:
        st = p.structure
        radiation, wavelength = st.radiation, st.wavelength
    neutrons = args.neutrons or radiation == "neutron"
    atoms = {}
    for i, a in enumerate(st.atoms):
        symbol, number = nuclide(a.element)
        name = f"{symbol}{number or ''}" if neutrons else symbol
        atoms[name] = atoms.get(name, 0.0) + a.occ * a.count * st.multiplicity(i)
    s = Substance(atoms, st.cell.volume)
    if args.density:
        s.volume = s.weight / args.density / AVOGADRO
    same = radiation == ("neutron" if neutrons else "xray")
    return s, wavelength if same else None, neutrons


def _thickness(args, s, mass):
    """What a mass attenuation in cm2/g means for the sample at hand."""
    if args.filled is None:
        return [f"  {mass:.4g} cm2/g; with --density also what it does to a sample"]
    mu = mass * args.filled / 10                                                # 1/mm
    out = [f"  attenuation {10 * mu:.4g} 1/cm ({mass:.4g} cm2/g): a part 1/e is left after "
           f"{_length(1 / mu)}"]
    if args.radius:
        out.append(f"  capillary of radius {args.radius:g} mm: mu R = {mu * args.radius:.3g}, "
                   f"{100 * math.exp(-2 * mu * args.radius):.3g} % pass through its middle")
        answers.note(muR=mu * args.radius)
    if args.thickness:
        out.append(f"  plate of {args.thickness:g} mm: mu t = {mu * args.thickness:.3g}, "
                   f"{100 * math.exp(-mu * args.thickness):.3g} % pass")
    return out


def _filled(args, s):
    """The density in g/cm^3 of what the beam meets: from what was weighed, or how much is filled."""
    if args.mass is None:
        if args.height is not None:
            raise ValueError("--height goes with --mass and --radius")
        return None if s.density is None else s.density * args.packing
    if args.height is None or args.radius is None:
        raise ValueError("--mass needs --height and --radius too: g, and mm")
    if args.packing != 1:
        raise ValueError("--packing follows from --mass, --height and --radius: leave it out")
    if min(args.mass, args.height, args.radius) <= 0:
        raise ValueError("--mass, --height and --radius are above nothing")
    filled = args.mass / (math.pi * args.radius**2 * args.height / 1000)
    if s.density is not None and filled > 1.02 * s.density:
        raise ValueError(f"{args.mass:g} g in this can would be {filled:.3g} g/cm^3, more than the "
                         f"{s.density:.3g} of the crystal: --mass is in g, --height and --radius (not the "
                         "diameter) in mm")
    return filled


def _length(mm):
    return f"{mm:.3g} mm" if mm >= .1 else f"{1000 * mm:.3g} um"


def absorption(args):
    s, own, neutrons = sample(args)
    if not 0 < args.packing <= 1:
        raise ValueError("--packing is a part of the volume, up to 1")
    waves = list(args.wavelength or ()) + [
        KEV / e if not neutrons else math.sqrt(81.8042 / e) for e in args.energy or ()]
    if any(w <= 0 for w in waves) or args.range and not 0 < args.range[0] < args.range[1]:
        raise ValueError("wavelengths and energies are above nothing, and a range goes upwards")
    if not waves and own and not args.range:
        waves = [own]
    elif not waves and neutrons and own is None and args.sample.endswith((".yaml", ".yml")) \
            and not args.range:
        waves = [1.0]
        print("time of flight: `muR` of a project is that at 1 A")
    if not waves and not args.range:
        raise ValueError("give --wavelength (A), --energy (keV; meV for neutrons) or --range")
    args.filled = _filled(args, s)
    print(" ".join(f"{k}{round(n, 3):g}" for k, n in s.atoms.items()) + (
        "" if s.density is None else f": {s.density:.4g} g/cm^3"
        + (f", {args.packing:g} of it filled" if args.packing < 1 else ""))
        + ("" if args.mass is None else f"; as filled {args.filled:.4g} g/cm^3"
           + ("" if s.density is None else f", {100 * args.filled / s.density:.0f} % of the crystal")))
    for w in waves:
        (_at_neutrons if neutrons else _at_xrays)(args, s, w)
    if not neutrons:
        _edges(s, args.range)
    if args.range:
        _range(args, s, neutrons)
    return 0


def _at_xrays(args, s, w):
    energy = KEV / w
    parts = {k: float(v) for k, v in s.xrays(energy).items()}
    total = sum(parts.values())
    print(f"{w:.5f} A, {energy:.4f} keV")
    print("  element       f'      f''  part of the absorption")
    for k, v in parts.items():
        fp, fpp = dispersion(nuclide(k)[0], energy)[:, 0]
        print(f"  {k:7s}{fp:9.3f}{fpp:9.3f}{100 * v / total:9.1f} %")
    for line in _thickness(args, s, total):
        print(line)
    for k in s.atoms:
        for name, at in edges(nuclide(k)[0]):
            if abs(energy - at) < NEAR:
                print(f"  {1000 * abs(energy - at):.0f} eV {'above' if energy > at else 'below'} "
                      f"the {name} edge of {k}: f' and f'' depend on its neighbours there; measure "
                      "them, and give them as `dispersion`")


def _at_neutrons(args, s, w):
    parts = {k: (float(a), float(b)) for k, (a, b) in s.neutrons(w).items()}
    total = sum(map(sum, parts.values()))
    print(f"{w:.5f} A, {81.8042 / w**2:.4g} meV")
    print("  element    b (fm)          absorbed  scattered, parts of the loss")
    for k, (a, b) in parts.items():
        f = complex(scattering_length(k, w))
        print(f"  {k:7s}{f.real:8.3f} {f.imag:+7.3f}i{100 * a / total:9.1f} %{100 * b / total:9.1f} %")
    for line in _thickness(args, s, total):
        print(line)


def _edges(s, limits):
    lo, hi = limits or (0, np.inf)
    rows = [(at, k, name) for k in s.atoms for name, at in edges(nuclide(k)[0]) if lo <= at <= hi]
    if rows:
        print("absorption edges" + (" in the range" if limits else " above 1 keV"))
    for at, k, name in sorted(rows, reverse=True):
        print(f"  {k + ' ' + name:8s}{at:10.4f} keV{KEV / at:10.5f} A")


def _range(args, s, neutrons):
    from .plots import plot_energies
    lo, hi = args.range
    x = np.geomspace(lo, hi, 600)
    out = Path(args.output or (Path(args.sample).with_suffix("") if Path(args.sample).suffix else
                               "sample"))
    if neutrons:
        parts = s.neutrons(x)
        curves, extra = {k: a + b for k, (a, b) in parts.items()}, {}
        head = "wavelength (A)"
    else:
        at = [e for k in s.atoms for _, e in edges(nuclide(k)[0]) if lo < e < hi]
        x = np.unique(np.r_[x, [e * f for e in at for f in (1 - 1e-6, 1 + 1e-6)]])
        curves = s.xrays(x)
        extra = {k: dispersion(nuclide(k)[0], x) for k in s.atoms}
        head = "energy (keV)  wavelength (A)"
    per = args.filled or 1
    unit = "1/cm" if args.filled else "cm2/g"
    curves = {k: per * v * np.ones(len(x)) for k, v in curves.items()}
    total = sum(curves.values())
    columns = [x, *([] if neutrons else [KEV / x]), total]
    head += f"  attenuation ({unit})"
    for k, f in extra.items():
        columns += [*f]
        head += f"  f'({k})  f''({k})"
    np.savetxt(f"{out}_energy.txt", np.column_stack(columns), fmt="%.7g", header=head)
    plot_energies(f"{out}_energy.png", x, curves, total, extra, unit)
    print(f"wrote {out}_energy.txt and {out}_energy.png")


def add(sub):
    c = sub.add_parser("absorption", help="how strongly a substance absorbs X-rays or neutrons, the "
                       "dispersion corrections of its elements and its absorption edges, at a "
                       "wavelength or over a range")
    c.add_argument("sample", help="a formula such as 'LaB6', or a project")
    c.add_argument("--phase", help="powder project: which phase")
    c.add_argument("--density", type=float, help="g/cm^3; a project's follows from its cell")
    c.add_argument("--wavelength", type=float, nargs="+", metavar="A", help="one or several (that "
                   "of the project)")
    c.add_argument("--energy", type=float, nargs="+", metavar="E", help="in place of wavelengths: "
                   "keV, for neutrons meV")
    c.add_argument("--range", type=float, nargs=2, metavar=("FROM", "TO"), help="a table and a "
                   "drawing over these energies in keV, for neutrons over wavelengths in A")
    c.add_argument("--neutrons", action="store_true", help="in place of X-rays")
    c.add_argument("--packing", type=float, default=1, metavar="PART", help="of the volume that "
                   "the powder fills, about 0.6 (1)")
    c.add_argument("--radius", type=float, help="of a capillary or can inside, mm")
    c.add_argument("--mass", type=float, metavar="G", help="of the powder in a can, g: with --height "
                   "and --radius in place of --packing")
    c.add_argument("--height", type=float, metavar="MM", help="to which the powder fills the can, mm")
    c.add_argument("--thickness", type=float, help="of a plate, mm")
    c.add_argument("-o", "--output", help="start of the names of the table and the drawing")
    c.set_defaults(run=absorption)
