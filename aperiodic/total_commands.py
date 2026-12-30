"""aperiodic total-scattering: G(r) from the measured intensity of a powder."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import magnetic_total, total
from .plots import plot_magnetic_total, plot_total
from .readers import read
from .smallangle import composition


def _points(path, args):
    """Q, intensity and esd of a file."""
    x, y, esd = (np.asarray(v, float) for v in read(path, args.format, args.bank))
    if not args.wavelength and not args.q:
        raise ValueError("give the --wavelength, or --q for files with Q in the first column")
    q = x if args.q else 4 * np.pi / args.wavelength * np.sin(np.radians(x / 2))
    return q, y, esd


def _over(q, other):
    """A container's pattern at the points of the sample's."""
    p, y, esd = other
    if q[0] < p[0] - 0.05 or q[-1] > p[-1] + 0.05:
        raise ValueError(f"the container was measured from Q = {p[0]:.2f} to {p[-1]:.2f} 1/A only")
    return np.interp(q, p, y), np.interp(q, p, esd)


def _written(stem, name, out, sample, args, density):
    head = [f"{name}: {' '.join(f'{e}{n:g}' for e, n in sample.contents.items())}, "
            f"{sample.radiation}" + (f", wavelength={sample.wavelength:g}" if sample.wavelength
                                     else ""),
            *(f"{k}={v:.6g}{' (fitted)' if fitted else ''}" for k, (v, fitted) in out.found.items()),
            f"rho={density:.6g} atoms/A^3", f"rmin={out.rmin:.4g}", f"window={args.window}",
            f"qmin={out.q[0]:.5g}", f"qmax={out.qmax:.5g}"]
    np.savetxt(f"{stem}.gr", np.c_[out.r, out.G, out.dG], fmt="%.5f %.7g %.4g",
               header="\n".join([*head, "r (A), G(r) (1/A^2), esd"]))
    np.savetxt(f"{stem}.sq", np.c_[out.q, out.S, out.dS], fmt="%.6f %.7g %.4g",
               header="\n".join([*head, "Q (1/A), S(Q), esd"]))
    plot_total(f"{stem}.png", out, density)


def total_scattering(args):
    """The pair distribution function G(r) from the scattering of powders, liquids or glasses."""
    if args.container and args.data != "intensity":
        raise ValueError("a container is taken away from intensities only")
    if args.output and len(args.files) > 1:
        raise ValueError("--output names the files of one measurement")
    sample = total.Sample(composition(args.formula), args.radiation, args.wavelength, args.density,
                          args.polarization, args.muR, args.energy, args.accepts)
    empty = _points(args.container, args) if args.container else None
    share = None if args.container_scale == "fit" else float(args.container_scale)
    if share is not None and share < 0:
        raise ValueError("--container-scale cannot be negative")
    poor = 0
    for file in args.files:
        q, y, esd = _points(file, args)
        keep = (q >= (args.limits or (0, 0))[0]) & (q <= (args.limits or (0, np.inf))[1]) & (q > 0)
        q, y, esd = q[keep], y[keep], esd[keep]
        if len(q) < 20:
            raise ValueError(f"{file}: fewer than 20 points inside the limits")
        out = total.reduce(sample, q, y, esd, args.data, _over(q, empty) if empty else None, share,
                           rmin=args.rmin, rmax=args.rmax, step=args.step, smooth=args.smooth,
                           constant=args.constant, window=args.window, scale=args.scale)
        density = sample.number_density or out.found["density"][0]
        print(f"{Path(file).name}: Q from {out.q[0]:.2f} to {out.qmax:.2f} 1/A, no atoms nearer than "
              f"{out.rmin:.2f} A")
        for name, (v, fitted) in out.found.items():
            what = {"scale": "electrons^2 to a count" if sample.radiation == "xray"
                    else "barn / 4 pi to a count", "container": "of it taken away",
                    "constant": "added to each atom's scattering",
                    "density": "atoms/A^3", "polynomial": "of S(Q), its rms"}[name]
            print(f"  {name:<11s}{v:.5g}  {what}{'' if fitted else ', as given'}")
        # the ripples that remain, against the height of the peaks
        height = out.G[out.r > out.rmin].max()
        line = 4 * np.pi * density * out.rmin
        print(f"  below {out.rmin:.2f} A G(r) misses its line by {out.left:.3g}; the highest peak "
              f"is {height:.3g}")
        if out.left > 0.15 * height or density <= 0:
            poor += 1
            print("  NOT GOOD: check the formula, the density, the container, --limits and --rmin")
        elif line and sample.density is None and args.data == "intensity":
            print("  the density comes from G(r) itself; give --density for a better scale")
        stem = Path(args.output) if args.output else Path(file).with_name(Path(file).stem + "_total")
        stem = stem.with_suffix("") if stem.suffix in (".gr", ".sq", ".png") else stem
        _written(stem, Path(file).name, out, sample, args, density)
        print(f"wrote {stem}.gr, {stem}.sq and {stem}.png")
    return 1 if poor else 0


def _ions(words):
    """Mn2+ Fe3+=0.5: ions, and how much of the squared moment each has."""
    out = []
    for word in words or ():
        ion, _, weight = word.partition("=")
        try:
            out.append((ion, float(weight or 1)))
        except ValueError:
            raise ValueError(f"{word}: an ion with its weight looks like Mn2+=0.5") from None
    return out


def _back(args, ions):
    """I(Q) from d(r), or from f(r)."""
    lo, hi = args.limits or (0.05, 10.0)
    if not 0 < lo < hi:
        raise ValueError("--limits must be positive and increase")
    q = np.arange(lo, hi, 0.01)
    for file in args.files:
        r, y, _ = (np.asarray(v, float) for v in read(file, args.format, args.bank))
        name = Path(args.output) if args.output else Path(file)
        name = name.with_suffix(".sq")
        made = magnetic_total.scattering(r, y, q, ions, args.g)
        what = f"f(r), ions {' '.join(args.ion)}" if ions else "d(r)"
        np.savetxt(name, np.c_[q, made], fmt="%.5f %.7g",
                   header=f"magnetic intensity from {what} of {Path(file).name}\nQ (1/A), I(Q)")
        print(f"wrote {name}: the intensity from {what} up to {r[-1]:g} A")
    return 0


def magnetic_pairs(args):
    """The magnetic pair distribution functions d(r) and f(r) from magnetic scattering."""
    if args.output and len(args.files) > 1:
        raise ValueError("--output names the files of one measurement")
    ions = _ions(args.ion)
    if args.back:
        return _back(args, ions)
    less = _points(args.subtract, args) if args.subtract else None
    difference = args.difference or less is not None
    poor = 0
    for file in args.files:
        q, y, esd = _points(file, args)
        keep = (q >= (args.limits or (0, 0))[0]) & (q <= (args.limits or (0, np.inf))[1]) & (q > 0)
        q, y, esd = q[keep], y[keep], esd[keep]
        if less is not None:
            other, wide = _over(q, less)
            y, esd = y - args.subtract_scale * other, np.hypot(esd, args.subtract_scale * wide)
        out = magnetic_total.reduce(q, y, esd, ions, args.g, difference, args.scale, args.rmin, args.rmax,
                                    args.step, args.smooth, args.window, args.window_width)
        head = [f"magnetic scattering of {Path(file).name}"
                + (f" less {args.subtract_scale:g} x {Path(args.subtract).name}" if less else ""),
                f"qmin={q[0]:.5g}", f"qmax={q[-1]:.5g}", f"window={args.window or 'none'}"]
        stem = Path(args.output) if args.output else Path(file).with_name(Path(file).stem + "_magnetic")
        stem = stem.with_suffix("") if stem.suffix in (".gr", ".png") else stem
        print(f"{Path(file).name}: Q from {q[0]:.2f} to {q[-1]:.2f} 1/A")
        np.savetxt(f"{stem}_d.gr", np.c_[out.r, out.d, out.dd], fmt="%.5f %.7g %.4g",
                   header="\n".join([*head, "r (A), d(r), esd"]))
        written = [f"{stem}_d.gr"]
        if ions:
            height = abs(out.f[out.r > args.rmin]).max()
            print(f"  single atoms {out.single:.5g} in the units of the intensity"
                  + (", taken away" if difference else ", which f(r) is divided by"))
            print(f"  below {args.rmin:.2f} A f(r) misses its line by {out.left:.3g}; its largest value "
                  f"beyond is {height:.3g}")
            if difference and args.scale is None:
                print("  a difference of temperatures: the scale of f(r) is not known; refine the scale")
            if out.left > 0.15 * height:
                poor += 1
                print("  NOT GOOD: check the ion, --rmin and --limits, and whether all that is not "
                      "magnetic is gone from the intensity")
            np.savetxt(f"{stem}_f.gr", np.c_[out.r, out.f, out.df], fmt="%.5f %.7g %.4g",
                       header="\n".join([*head, f"ions={' '.join(args.ion)}", f"rmin={args.rmin:g}",
                                         f"scale={out.scale:.6g}", "r (A), f(r), esd"]))
            written.append(f"{stem}_f.gr")
        plot_magnetic_total(f"{stem}.png", out, args.rmin)
        print(f"wrote {', '.join(written)} and {stem}.png")
        ends = f"qmin: {q[0]:.4g}, qmax: {q[-1]:.4g}" + (f", window: {args.window}" if args.window else "")
        ends += f", window_width: {args.window_width:g}" if args.window == "fermi" else ""
        print(f"  a pattern of a project: {{file: {Path(written[0]).name}, pairs: true, magnetic: only, {ends}}}"
              + (f"\n  or {{file: {Path(written[1]).name}, pairs: true, magnetic: normalised, {ends}}}" if ions else ""))
        if difference:
            print("  with para: 0 for the phase, if the single atoms scatter alike at both temperatures")
    return 1 if poor else 0


def _add_magnetic(sub):
    c = sub.add_parser("magnetic-pairs", help="magnetic pair distribution functions from the magnetic "
                       "intensity of a powder: of polarised neutrons, or a difference of temperatures")
    c.add_argument("files", nargs="+", help="magnetic intensities: Q (or 2theta), intensity, esd")
    c.add_argument("--ion", nargs="+", metavar="ION", help="magnetic ions, such as Mn2+, or "
                   "Mn2+=0.7 Fe3+=0.3 with their shares of the squared moment: gives also f(r), without "
                   "the form factors")
    c.add_argument("--g", type=float, default=2.0, help="Lande's factor, for the orbital part of the "
                   "form factor (2)")
    c.add_argument("--subtract", metavar="FILE", help="the same sample at another temperature, or its "
                   "nuclear scattering, to be taken away first")
    c.add_argument("--subtract-scale", type=float, default=1.0, metavar="TIMES", help="how much of it (1)")
    c.add_argument("--difference", action="store_true", help="the files are differences of two "
                   "temperatures already")
    c.add_argument("--scale", type=float, help="the scattering of the single atoms at Q = 0 in the units "
                   "of the intensity (found from f(r) below rmin)")
    c.add_argument("--wavelength", type=float, help="A, for files with 2theta")
    c.add_argument("--q", action="store_true", help="the files have Q in 1/A, not 2theta")
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"), help="of Q, 1/A")
    c.add_argument("--rmin", type=float, default=2.0, help="A: no two moments are nearer (2)")
    c.add_argument("--rmax", type=float, default=30.0, help="A: where the curves end (30)")
    c.add_argument("--step", type=float, default=0.01, help="A: of the curves (0.01)")
    c.add_argument("--smooth", type=float, default=0.0, metavar="R", help="take away what shows in f(r) at "
                   "distances shorter than R, A, by a polynomial in I(Q)/f(Q)^2 (0: a constant only)")
    c.add_argument("--window", choices=["lorch", "fermi"], help="let the data end softly, for fewer "
                   "ripples and wider peaks")
    c.add_argument("--window-width", type=float, default=0.5, help="1/A, of the window fermi (0.5)")
    c.add_argument("--back", action="store_true", help="the other way: the files are d(r), or f(r) if "
                   "--ion is given, and the intensity I(Q) is made of them, within --limits")
    c.add_argument("--format", default="auto", help="of the files (auto)")
    c.add_argument("--bank", type=int, help="which pattern of the file")
    c.add_argument("-o", "--output", help="name of the new files, without ending")
    c.set_defaults(run=magnetic_pairs)


def add(sub):
    _add_magnetic(sub)
    c = sub.add_parser("total-scattering", help="the pair distribution function G(r) from the "
                       "intensity of a powder, liquid or glass, of one sample or of several")
    c.add_argument("files", nargs="+", help="patterns: 2theta (or Q), intensity, esd, or any format "
                   "that refine reads; all are treated alike")
    c.add_argument("--formula", required=True, help="of the sample, such as SrTiO3")
    c.add_argument("--density", type=float, help="g/cm^3, of the material and not of the powder; "
                   "without it, it is found from G(r)")
    c.add_argument("--radiation", choices=["xray", "neutron"], default="xray",
                   help="X-rays unless given")
    c.add_argument("--wavelength", type=float, help="A")
    c.add_argument("--q", action="store_true", help="the files have Q in 1/A, not 2theta")
    c.add_argument("--data", choices=total.KINDS, default="intensity", help="what the files have: "
                   "the intensity, or S(Q), S(Q) - 1, F(Q) = Q (S - 1), or <b>^2 (S - 1) in barn, "
                   "made by an instrument's own programs")
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"), help="of Q, 1/A")
    c.add_argument("--rmin", type=float, help="A: no two atoms are nearer (0.75 of the shortest "
                   "covalent bond)")
    c.add_argument("--rmax", type=float, default=30.0, help="A: where G(r) ends (30)")
    c.add_argument("--step", type=float, default=0.01, help="A: of G(r) (0.01)")
    c.add_argument("--container", metavar="FILE", help="the pattern of the empty container")
    c.add_argument("--container-scale", default="1", metavar="TIMES", help="how much of it to take "
                   "away, for as long an exposure and what the sample lets through; or fit (1)")
    c.add_argument("--constant", type=float, help="fluorescence and stray light for each atom, "
                   "electrons^2 (X-rays: fitted; neutrons: 0)")
    c.add_argument("--scale", type=float, help="of the intensity (fitted)")
    c.add_argument("--smooth", type=float, metavar="R", help="take away what shows at distances "
                   "shorter than R, A, by a polynomial in S(Q); 0: nothing (0.9, or 0.7 rmin if that "
                   "is less; 0 for data that are no intensities)")
    c.add_argument("--window", choices=total.WINDOWS, default="none", help="lorch: damp F(Q) "
                   "towards its end, for fewer ripples and wider peaks")
    c.add_argument("--polarization", type=float, default=0.5, metavar="SHARE", help="how much of "
                   "the X-rays is polarised in the plane of scattering: 0.5 for a tube, 0 for a "
                   "vertical plane at a synchrotron or a pattern already corrected (0.5)")
    c.add_argument("--muR", type=float, default=0.0, help="absorption of a cylindrical sample, not "
                   "corrected before (0)")
    c.add_argument("--energy", action="store_true", help="the detector weighs a photon by its "
                   "energy, as flat panels with a scintillator do")
    c.add_argument("--accepts", type=float, metavar="SHARE", help="of a detector with energy "
                   "resolution or an analyser: the loss of energy, relative, at which it counts "
                   "only half of the Compton scattering")
    c.add_argument("--format", default="auto", help="of the files (auto)")
    c.add_argument("--bank", type=int, help="which pattern of the file")
    c.add_argument("-o", "--output", help="name of the new files, without ending")
    c.set_defaults(run=total_scattering)
