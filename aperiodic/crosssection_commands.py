"""aperiodic cross-section: neutron powder data in absolute units, by the Bragg reflections themselves."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import answers
from .neutrons import incoherent, scattering_length
from .project import PowderProject, Project


def per_cell(pat, own, volume):
    """Q of the points of a neutron pattern, 1/A, and what 1 barn per steradian and cell of the
    phase gives there, in the units of the pattern.

    The cross-section of a powder has 2 pi^2 m |F|^2 / (V Q^2) barn/sr/A at each reflection when
    it is added up over Q, and the pattern `scale` m |F|^2 times the Lorentz factor when it is
    added up over its axis (J. A. M. Paddison, J. Appl. Cryst. 58 (2025) 1022, who gives the same
    for the scales of other programs). |F|^2 is in fm^2, of which 100 are a barn."""
    Q = pat._momentum()
    slope = abs(np.gradient(Q, pat.x, edge_order=2))
    if hasattr(pat, "wavelength"):
        theta = np.arcsin(np.minimum(Q * pat.wavelength[0] / (4 * np.pi), 1))
        factor = pat.lorentz(theta) * pat.sample(theta, own)
    else:
        factor = pat.factor(2 * np.pi / Q)
    return Q, own.scale * factor * volume * Q**2 * slope / (2 * np.pi**2) * 100


def isotropic(structure):
    """Barn per steradian and cell of all nuclei by themselves: the sum of (coherent + incoherent
    cross-section) / 4 pi, towards which the sum goes at high Q."""
    total = 0.0
    for i, atom in enumerate(structure.atoms):
        many, b = structure.multiplicity(i), scattering_length(atom.element)
        total += many * float(atom.occ) * (abs(b)**2 / 100 + incoherent(atom.element) / (4 * np.pi))
    return float(total)


def _unit(structure, per):
    """(how many of it are in the cell, its name)."""
    if per == "cell":
        return 1.0, "cell"
    amount = 0.0
    for i, atom in enumerate(structure.atoms):
        if per == "atom" or per in (atom.element, atom.label):
            amount += structure.multiplicity(i) * float(atom.occ)
    if not amount:
        raise ValueError(f"--per {per}: 'cell', 'atom', or an element or a label of the phase: "
                         + ", ".join(dict.fromkeys(a.label for a in structure.atoms)))
    return amount, "atom" if per == "atom" else f"atom {per}"


def cross_section(args):
    """The patterns of a refined project in barn per steradian."""
    p = Project.load(args.project)
    if not isinstance(p, PowderProject):
        raise ValueError("cross-section is for powders")
    r = p.refinement()
    r.released = sum(r.stages, [])
    r.evaluate()
    yc = r.calculate()[0]
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_barn")
    out = out.with_suffix("") if out.suffix == ".dat" else out
    start, done = 0, []
    for pat in r.patterns:
        rows = slice(start, start + len(pat.x))
        start = rows.stop
        if pat.radiation != "neutron" or not hasattr(pat, "_momentum"):
            continue
        name = pat.name or "pattern"
        there = [ph for ph in r.phases_in(pat) if not ph.lebail and pat.phases[ph.name].scale]
        if args.phase:
            there = [ph for ph in there if ph.name == args.phase]
        if not there:
            raise ValueError(f"{name}: no phase" + (f" '{args.phase}'" if args.phase else "")
                             + " with a structure and a scale")
        phase = max(there, key=lambda ph: pat.phases[ph.name].scale * ph.mass()
                    * ph.structure.cell.volume)
        own = pat.phases[phase.name]
        amount, unit = _unit(phase.structure, args.per)
        with r.at(pat, phase):
            Q, one = per_cell(pat, own, phase.structure.cell.volume)
        one = one * amount
        background = pat.background_curve()
        order = np.argsort(Q)
        table = np.c_[Q, pat.y / one, pat.sigma / one, yc[rows] / one, background / one][order]
        path = f"{out}.dat" if len(r.patterns) == 1 else f"{out}_{name}.dat"
        np.savetxt(path, table, fmt="%.8g", header=f"{name}, {phase.name}: barn / sr / {unit}\n"
                   "Q(1/A) observed esd calculated background")
        level = isotropic(phase.structure) / amount
        high = table[int(0.9 * len(table)):, 4].mean()
        print(f"{name}: {phase.name}, barn / sr / {unit}; {amount:g} of them in the cell")
        print(f"  1 barn / sr / {unit} is {one[order][0]:.5g} units of the pattern at Q = "
              f"{Q.min():.3f} and {one[order][-1]:.5g} at {Q.max():.3f} 1/A")
        print(f"  all nuclei by themselves would give {level:.4g}; the background at high Q is "
              f"{high:.4g}")
        if len(there) > 1:
            print(f"  the pattern has other phases too: this is all of it, for each cell of "
                  f"{phase.name}")
        print(f"  wrote {path}")
        done.append({"pattern": name, "phase": phase.name, "unit": f"barn/sr/{unit}",
                     "in_cell": amount, "one_at_lowest_Q": float(one[order][0]),
                     "one_at_highest_Q": float(one[order][-1]), "isotropic": level,
                     "background_at_high_Q": float(high)})
    if not done:
        raise ValueError("the project has no pattern of neutrons")
    answers.note(cross_section=done)
    return 0


def add(sub):
    c = sub.add_parser("cross-section", help="neutron powder data in barn per steradian, from the "
                       "scale of the refined Bragg reflections")
    c.add_argument("project", help="refined")
    c.add_argument("--per", default="cell", metavar="WHAT", help="cell (default), atom, or an "
                   "element or label, such as the magnetic one")
    c.add_argument("--phase", help="the phase to go by; without it, that with the largest mass")
    c.add_argument("-o", "--output", help="name of the table (PROJECT_barn.dat)")
    c.set_defaults(run=cross_section)
