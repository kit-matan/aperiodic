"""A .pcr file for FullProf: the phases of a model and, with a powder, one of its patterns.

A magnetic phase is written as one phase with nuclei and moments together (Jbt = 10) in its magnetic
space group (Isy = 2), with every operator spelled out, so that no setting is left to FullProf's own
tables. The layout follows the files that FullProf 7.30 and 7.95 write and the examples in its news
and school notes. Whatever the file does not say is told in the notes."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .commensurate import superstructure
from .export import neutral, table_entry
from .magnetic_groups import identify, plain_name
from .neutrons import atomic_weight
from .pattern import Pattern
from .riding import equivalent_u
from .structure import U_NAMES

LINE = "!" + "-" * 79
# g of the free trivalent ions, which FullProf's J... form factors take
LANDE = {"Ce": 6 / 7, "Pr": 4 / 5, "Nd": 8 / 11, "Sm": 2 / 7, "Gd": 2.0, "Tb": 3 / 2, "Dy": 4 / 3,
         "Ho": 5 / 4, "Er": 6 / 5, "Tm": 7 / 6, "Yb": 8 / 7}


def triplet(op, time=False):
    parts = str(op).replace("x1", "x").replace("x2", "y").replace("x3", "z").split(",")
    return ",".join(parts[:3] + parts[4:] if time else parts[:3])


def betas(structure, atom):
    """beta11, 22, 33, 12, 13, 23 of exp(-(b11 h^2 + ... + 2 b12 h k + ...))."""
    star = np.linalg.norm(structure.cell.reciprocal, axis=1)
    return [2 * np.pi**2 * u * star[int(n[1]) - 1] * star[int(n[2]) - 1]
            for n, u in zip(U_NAMES, atom.U)]


def magnetic_name(atom, notes):
    """The form factor: MCU2 for <j0>, JHO3 for <j0> + c <j2> of a free ion of a rare earth."""
    element = neutral(atom.ion)
    charge = "".join(c for c in atom.ion if c.isdigit())[:1] or ("1" if "+" in atom.ion else "0")
    if element in LANDE and charge == "3" and element != "Gd" and \
            abs(atom.g - LANDE[element]) < 0.02:
        return f"J{element.upper()}3"
    if atom.g != 2:
        notes.append(f"g = {atom.g:g} of {atom.label}: the form factor there is <j0> alone")
    return f"M{element.upper()}{charge}"


def _scatterer(atom, radiation):
    """CU for neutrons; for X-rays an ion as CU+2."""
    name = neutral(atom.element.lstrip("0123456789"))
    if radiation == "xray" and atom.element[-1:] in "+-":
        charge = "".join(c for c in atom.element if c.isdigit()) or "1"
        return f"{name.upper()}{atom.element[-1]}{charge}"
    return name.upper()


def _split(operations):
    """Centring vectors, those with time reversal, and one operator for each rotation."""
    plain, primed, rest = [], [], {}
    for op in operations:
        if (op.R3 == np.eye(3)).all():
            shift = np.round(op.v[:3], 6) % 1
            if op.time < 0:
                primed.append(shift)
            elif shift.any():
                plain.append(shift)
                continue
            else:
                rest[op.R3.tobytes()] = op
            continue
        old = rest.get(op.R3.tobytes())
        if old is None or (old.time, -old.v[:3].sum()) < (op.time, -op.v[:3].sum()):
            rest[op.R3.tobytes()] = op
    return plain, primed, sorted(rest.values(), key=lambda op: not (op.R3 == np.eye(3)).all())


def _magnetic_group(structure):
    group = identify(structure.group.operations, structure.cell.direct)
    plain, primed, rest = _split(structure.group.operations)
    out = [f'{plain_name(group.symbol)} number: "{group.number}"'
           "   <--Magnetic Space group symbol (BNS symbol & number)",
           "! Nsym   Cen  N_Clat N_Ant", f"{len(rest):6d}{0:6d}{len(plain):6d}{len(primed):6d}"]
    for title, shifts in ("! Centring vectors", plain), ("! Anti-Centring vectors", primed):
        if shifts:
            out += [title, *("".join(f"{v:10.5f}" for v in s) for s in shifts)]
    return out + ["! Symmetry operators",
                  *(f"{k:3d} {triplet(op, True)}" for k, op in enumerate(rest, 1))]


def _ordinary_group(structure):
    """The symbol, if it can mean this setting only; otherwise the operators, with P -1 for the
    list of reflections; and Isy, which says so."""
    seen = {}
    for op in structure.group.operations:                   # X-rays know no time reversal
        seen.setdefault((op.R3.tobytes(), tuple(np.round(op.v[:3] * 24).astype(int) % 24)), op)
    ops = list(seen.values())
    found = table_entry(ops)
    if found and found.ext.strip("\0 ") in ("", "H"):
        return [f"{found.hm:<25s}<--Space group symbol"], 0
    return ["P -1                     <--Space group symbol for hkl generation",
            "!Nsym Cen Laue MagMat", f"{len(ops):4d}   1   1   0", "!",
            *(f"SYMM {triplet(op)}" for op in ops), "!"], 1


def _numbers(values, width, digits):
    return "".join(f"{v:{width}.{digits}f}" for v in values)


def _atoms(structure, magnetic, radiation, notes):
    out = ["!Atom   Typ   Mag Vek      X         Y         Z       Biso      Occ    N_type Spc",
           "!           Rx        Ry        Rz        Ix        Iy        Iz      MagPh",
           "!    beta11    beta22    beta33    beta12    beta13    beta23"] if magnetic else \
        ["!Atom   Typ         X         Y         Z       Biso      Occ     In Fin N_t Spc /Codes",
         "!    beta11    beta22    beta33    beta12    beta13    beta23  /Codes"]
    softened = []
    for i, a in enumerate(structure.atoms):
        moves = magnetic and a.magnetic
        occ = a.occ * structure.multiplicity(i) / len(structure.group)
        rigid = a.isotropic or moves
        U = float(a.U[0]) if a.isotropic else equivalent_u(a.U, structure.cell)
        if moves and not a.isotropic:
            softened.append(a.label)
        kind = magnetic_name(a, notes) if moves else _scatterer(a, radiation)
        numbers = _numbers([*a.x, 8 * np.pi**2 * U if rigid else 0.0, occ], 10, 5)
        if magnetic:
            out.append(f"{a.label:<8s}{kind:<6s}{int(moves):3d}{0:4d}{numbers}"
                       f"{1 if moves else 0 if rigid else 2:5d}{0:5d}")
        else:
            out.append(f"{a.label:<8s}{kind:<6s}{numbers}   0   0{0 if rigid else 2:4d}{0:5d}")
        out.append(" " * 17 + _numbers(np.zeros(5), 10, 2))
        if moves:
            out += [" " * 4 + _numbers([*a.moment, 0, 0, 0, 0], 10, 5) + "  <-MagPar",
                    " " * 4 + _numbers(np.zeros(7), 10, 2)]
        elif not rigid:
            out += [_numbers(betas(structure, a), 10, 6), _numbers(np.zeros(6), 10, 2)]
    if softened:
        notes.append("the anisotropic U of magnetic atoms, isotropic there: " + ", ".join(softened))
    return out


def _untold(phase, notes):
    st, name = phase.structure, phase.name
    for text, there in (
            ("anharmonic tensors", any(len(a.anharmonic) for a in st.atoms)),
            ("multipoles or shells", any(a.multipole or a.shell for a in st.atoms)),
            ("rigid bodies, restraints or riding atoms", st.riding or st.restraints or st.rigid),
            ("the isotopes: natural elements there", any(a.element[:1].isdigit() for a in st.atoms)
             and st.radiation == "neutron")):
        if there:
            notes.append(f"{name}: {text}")


def _widths(pattern, phase, radiation, notes):
    """U, V, W, X (strain), Y (size) and S/L = D/L as FullProf means them."""
    if pattern is None:
        gauss = [0.1, -0.2, 0.2] if radiation == "neutron" else [0.0, 0.0, 0.005]
        return [*gauss, 0.0, 0.05, 0.0]
    own = pattern.phases.get(phase.name)
    p = {**pattern.profile, **(own.profile if own else {})}
    if own and any((own.axis, own.strain, own.width_axis, own.roughness, own.harmonics)):
        notes.append(f"{phase.name}: preferred orientation, strain or widths with directions, "
                     "roughness")
    return [p.get("U", 0.0), p.get("V", 0.0), p.get("W", 0.0),
            p.get("Y", 0.0) + (own.Y if own else 0.0), p.get("X", 0.0) + (own.X if own else 0.0),
            p.get("SHL", 0.0) / 2]


def _phase(phase, k, pattern, radiation, notes):
    st = phase.structure
    if st.subsystems or (st.group.modulated and not st.group.commensurate):
        raise ValueError(f"{phase.name}: FullProf needs Fourier coefficients for an incommensurate "
                         "structure, which this file does not write")
    if st.group.commensurate:
        st = superstructure(st)
        notes.append(f"{phase.name}: the modulation, written as a supercell")
    magnetic = st.magnetic and radiation == "neutron"
    if st.magnetic and not magnetic:
        notes.append(f"{phase.name}: the moments, which X-rays do not see")
    if any(not a.nuclear for a in st.atoms):
        raise ValueError(f"{phase.name}: atoms with a moment and no nucleus; the file holds nuclei "
                         "and moments in one phase")
    _untold(phase, notes)
    if magnetic:
        group, isy = _magnetic_group(st), 2
    else:
        group, isy = _ordinary_group(st)
    weight = sum(a.occ * st.multiplicity(i) * atomic_weight(a.element) * a.count
                 for i, a in enumerate(st.atoms))
    U, V, W, X, Y, axial = _widths(pattern, phase, radiation, notes)
    refined = 11.0 + 10 * k if pattern is not None else 0.0
    out = [LINE, f"!  Data for PHASE number: {k + 1:3d}  ==> Current R_Bragg for Pattern#  1:"
           "     0.00", LINE, phase.name, "!",
           "!Nat Dis Ang Pr1 Pr2 Pr3 Jbt Irf Isy Str Furth       ATZ    Nvk Npr More",
           f"{len(st.atoms):4d}   0   0 0.0 0.0 1.0{10 if magnetic else 0:4d}   0{isy:4d}   0   0"
           f"{weight:18.3f}   0   7   0", "!", *group,
           *_atoms(st, magnetic, radiation, notes),
           "!-------> Profile Parameters for Pattern #  1",
           "!  Scale        Shape1      Bov      Str1      Str2      Str3   Strain-Model",
           " 1.0000        0.00000   0.00000   0.00000   0.00000   0.00000       0",
           f"{refined:11.5f}     0.000     0.000     0.000     0.000     0.000",
           "!       U         V          W           X          Y        GauSiz   LorSiz "
           "Size-Model",
           _numbers([U, V, W, X, Y, 0, 0], 11, 6) + "    0", _numbers(np.zeros(7), 11, 3),
           "!     a          b         c        alpha      beta       gamma      #Cell Info",
           _numbers(st.cell.parameters, 11, 6), _numbers(np.zeros(6), 11, 5),
           "!  Pref1    Pref2      Asy1     Asy2     Asy3     Asy4      S_L      D_L",
           "  1.00000" + _numbers([0, 0, 0, 0, 0, axial, axial], 9, 5),
           _numbers(np.zeros(8), 9, 2)]
    return out


def _beam(pattern, radiation, wavelength):
    """lambda1, lambda2, their ratio and Cthm."""
    if pattern is not None:
        waves, ratio, K = pattern.wavelength, pattern.ratio, pattern.polarization
    elif wavelength:
        waves, ratio, K = np.atleast_1d(wavelength), (), 1.0
    elif radiation == "neutron":
        waves, ratio, K = (1.5,), (), 0.0
    else:
        waves, ratio, K = (1.540562, 1.544390), (0.5,), 1.0
    second = waves[1] if len(waves) > 1 else waves[0]
    return waves[0], second, ratio[0] if len(ratio) else 0.0, K if radiation == "xray" else 0.0


def write_pcr(phases, stem, title, pattern=None):
    """stem.pcr of the phases, objects with a `name` and a `structure`; with a pattern also
    stem.dat, for a refinement of its scales and background. Returns the files and the notes."""
    notes, files = [], [f"{stem}.pcr"]
    if pattern is not None and not isinstance(pattern, Pattern):
        notes.append(f"the pattern {pattern.name}: only those of constant wavelength")
        pattern = None
    kinds = {ph.structure.radiation for ph in phases} if pattern is None else {pattern.radiation}
    neutrons = "neutron" in kinds or (pattern is None and
                                      any(ph.structure.magnetic for ph in phases))
    radiation = "neutron" if neutrons else kinds.pop()
    if radiation == "electron":
        raise ValueError("FullProf's powder patterns are of neutrons or X-rays")
    wavelength = next((ph.structure.wavelength for ph in phases if ph.structure.wavelength), None)
    first, second, ratio, K = _beam(pattern, radiation, wavelength)
    if pattern is None:
        low, step, high, zero, excluded = 5.0, 0.05, 150.0, 0.0, []
        level = 0.0
        if not wavelength:
            notes.append(f"a wavelength: {first:g} A stands there")
    else:
        keep = (pattern.x >= pattern.limits[0]) & (pattern.x <= pattern.limits[1])
        x, y = pattern.x[keep], pattern.y[keep]
        low, high, step = x[0], x[-1], float(np.median(np.diff(x)))
        zero, level = pattern.zero, float(np.percentile(y, 10))
        excluded = [(max(a, low), min(b, high)) for a, b in pattern.exclude
                    if b > low and a < high]
        if len(pattern.wavelength) > 2:
            notes.append("more than two wavelengths")
        for text, there in (("displacement, transparency or offset of the sample",
                             pattern.displacement or pattern.transparency or pattern.offset),
                            ("absorption", pattern.muR or pattern.plate),
                            ("the asymmetry of Berar and Baldinozzi or Howard, or the instrument",
                             pattern.instrument or "asym1" in pattern.profile
                             or "howard" in pattern.profile),
                            ("the shape of the background", True)):
            if there:
                notes.append(text)
        rows = np.c_[x, y, pattern.sigma[keep]]
        np.savetxt(f"{stem}.dat", rows, fmt="%.6f %.8g %.6g", header="\n" * 5, comments="#")
        files.append(f"{stem}.dat")
    n = len(phases)
    job = (1 if neutrons else 0) if pattern is not None else (3 if neutrons else 2)
    codes = [10.0 * (n + j) + 11 if pattern is not None else 0.0 for j in range(6)]
    name = Path(stem).name
    out = [f"COMM {title}", "! Current global Chi2 (Bragg contrib.) =      0.000",
           f"! Files => DAT-file: {name}.dat,  PCR-file: {name}",
           "!Job Npr Nph Nba Nex Nsc Nor Dum Iwg Ilo Ias Res Ste Nre Cry Uni Cor Opt Aut",
           "".join(f"{v:4d}" for v in (job, 7, n, 0, len(excluded), 0, 1, *[0] * 11, 1)), "!",
           "!Ipr Ppl Ioc Mat Pcr Ls1 Ls2 Ls3 NLI Prf Ins Rpa Sym Hkl Fou Sho Ana",
           "".join(f"{v:4d}" for v in (0, 0, 1, 0, 1, 0, 4, 0, 0, 3, 10, 0, 0, 0, 0, 0, 0)), "!",
           "! Lambda1  Lambda2    Ratio    Bkpos    Wdt    Cthm     muR   AsyLim   Rpolarz "
           "->Patt# 1",
           f"{first:9.6f}{second:10.6f}{ratio:9.5f}{(low + high) / 2:9.3f}  30.0000{K:8.4f}"
           "  0.0000   40.00    0.0000", "!",
           "!NCY  Eps  R_at  R_an  R_pr  R_gl     Thmin       Step       Thmax    PSD    Sent0",
           f" 10  0.10  1.00  1.00  1.00  1.00{low:11.4f}{step:11.6f}{high:11.4f}   0.000   0.000",
           "!"]
    if excluded:
        out += ["! Excluded regions (LowT  HighT) for Pattern#  1",
                *(_numbers(pair, 13, 3) for pair in excluded), "!"]
    out += ["!", f"{n + 6 if pattern is not None else 0:8d}    !Number of refined parameters", "!",
            "!  Zero    Code    SyCos    Code   SySin    Code  Lambda     Code MORE ->Patt# 1",
            f"{zero:9.5f}    0.0  0.00000    0.0  0.00000    0.0 0.000000    0.00   0",
            "!   Background coefficients/codes  for Pattern#  1  (Polynomial of 6th degree)",
            _numbers([level, 0, 0, 0, 0, 0], 13, 3), _numbers(codes, 13, 3)]
    for k, phase in enumerate(phases):
        out += _phase(phase, k, pattern, radiation, notes)
    out += ["!  2Th1/TOF1    2Th2/TOF2  Pattern to plot", f"{low:12.3f}{high:12.3f}       1"]
    Path(f"{stem}.pcr").write_text("\n".join(out) + "\n", encoding="utf-8")
    return files, list(dict.fromkeys(notes))
