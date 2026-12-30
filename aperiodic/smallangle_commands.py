"""aperiodic small-angle | sizes | absolute: small-angle scattering."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from . import sizes, smallangle
from .plots import plot_line, plot_sizes, plot_small_angle
from .project import dump, number


def _out(args, first, ending):
    if args.output:
        out = Path(args.output)
        return out.with_suffix("") if out.suffix in (".yaml", ".txt", ".png") else out
    return Path(first).with_name(Path(first).stem + ending)


def _wider(data, errors):
    data.esd = data.esd * errors
    return data


# A model ---------------------------------------------------------------------------------------
def _figures(fit, errors):
    return (f"Rwp {100 * fit.Rwp / errors:.2f} %, chi^2 {fit.chi2:.1f} for {len(fit.data.q)} "
            f"points and {len(fit.names)} parameters, GOF {fit.goof:.2f}"
            + ("" if fit.converged else "  NOT CONVERGED"))


def _notes(fit, least):
    """What is suspicious in a fit."""
    out = []
    for i, n in enumerate(fit.names):
        v, s = fit.model.get(n), fit.esds[n]
        if not np.isfinite(s) or s > abs(v) and not n.endswith("background"):
            out.append(f"{n} is not determined by these data")
        for j in range(i):
            c = fit.correlation[i, j]
            if abs(c) > least:
                out.append(f"{fit.names[j]} and {n} go together (correlation {c:+.3f})")
    return out


def _straight(x, y, esd):
    """Slope and intercept, each with its esd, and the goodness of fit."""
    A = np.c_[x, np.ones(len(x))] / esd[:, None]
    N = np.linalg.inv(A.T @ A)
    line = N @ A.T @ (y / esd)
    goof = math.sqrt(np.sum((A @ line - y / esd)**2) / max(len(x) - 2, 1))
    s = np.sqrt(np.diag(N)) * max(goof, 1)
    return (line[0], s[0]), (line[1], s[1]), goof


def small_angle(args):
    """Fit particles, power laws and peaks to small-angle data."""
    path = Path(args.model)
    doc = smallangle.load(path)
    if args.free is not None:
        doc["free"] = args.free
    model = smallangle.Model.of(doc)
    files = args.data
    if not files:
        if "file" not in doc:
            raise ValueError(f"{path}: 'file' is missing, and no data were given")
        files = [path.parent / doc["file"]]
    values = args.values
    if values and len(values) != len(files):
        raise ValueError("--values needs one number for each file")
    errors = float(doc.get("errors", 1))
    if errors <= 0:
        raise ValueError("errors must be positive")
    out = _out(args, path, "_fitted")
    for c in model.components:
        if c.of:
            print(f"{c.name}: contrast {c.contrast:.2f} x 10^20 cm^-4")
    fits, table, good = [], [], True
    for k, file in enumerate(files):
        data = _wider(smallangle.read(file).within(doc.get("limits")), errors)
        fit = smallangle.fit(model, data, args.cycles)
        good &= fit.converged
        fits.append(fit)
        print(f"{data.name}" + (f", {values[k]:g}" if values else "") + ": "
              + _figures(fit, errors))
        for n in fit.names:
            print(f"  {n:24s} {number(model.get(n), fit.esds[n])}")
        for note in _notes(fit, 0.98):
            print(f"  note: {note}")
        name = out if len(files) == 1 else out.with_name(f"{out.name}_{Path(file).stem}")
        parts = model.parts(data.q)
        np.savetxt(f"{name}.txt", np.c_[data.q, data.y, data.esd, fit.calculated, np.c_[
            tuple(parts)]], fmt="%.6g", header="Q observed esd calculated "
            + " ".join(c.name.replace(" ", "_") for c in model.components))
        plot_small_angle(f"{name}.png", data, fit.calculated, model, parts)
        new = smallangle.updated(doc, model)
        new["file"] = _seen_from(file, name)
        dump(new, f"{name}.yaml")
        table.append([model.get(n) for n in fit.names] + [fit.esds[n] for n in fit.names]
                     + [100 * fit.Rwp / errors])
    if len(files) == 1:
        print(f"wrote {out}.yaml, {out}.txt, {out}.png")
        return 0 if good else 1
    _series(args, out, fits, np.array(table), values)
    return 0 if good else 1


def _seen_from(file, name):
    """The path of a file from the folder of the new model."""
    return os.path.relpath(Path(file).resolve(), Path(name).resolve().parent)


def _series(args, out, fits, table, values):
    names = fits[0].names
    n = len(names)
    x = np.array(values if values else range(1, len(fits) + 1), float)
    np.savetxt(f"{out}.txt", np.c_[x, table], fmt="%.8g", header=" ".join(
        [args.by, *names, *(f"esd({a})" for a in names), "Rwp"])
        + "\n" + " ".join(f.data.name for f in fits))
    print(f"wrote {out}.txt and .yaml, .txt, .png of each")
    if not args.line:
        return
    if args.line not in names:
        raise ValueError(f"--line: {args.line} is not free; free are {', '.join(names)}")
    k = names.index(args.line)
    y, s = table[:, k], table[:, n + k]
    if len(set(x)) < 3 or not (s > 0).all():
        raise ValueError("--line needs three different values at least, and esds")
    slope, start, goof = _straight(x, y, s)
    print(f"{args.line} = {number(*slope)} {args.by} + {number(*start)}, GOF {goof:.2f}")
    plot_line(f"{out}.png", x, y, s, (slope[0], start[0]), args.by, args.line)
    print(f"wrote {out}.png")


# Sizes without a formula -----------------------------------------------------------------------
def _substance(formula, density, what):
    if (formula is None) != (density is None):
        raise ValueError(f"the {what} needs both its formula and its density")
    return {"formula": formula, "density": density} if formula else None


def find_sizes(args):
    """The distribution of sizes behind a small-angle pattern."""
    raw = smallangle.read(args.data)
    data = _wider(raw.within(args.limits), args.errors)
    wavelength = args.wavelength or raw.found.get("wavelength")
    stuff = _substance(args.formula, args.density, "substance")
    around = _substance(args.around, args.around_density, "matrix")
    if args.contrast:
        contrast = args.contrast
        stuff, around = {"sld": round(math.sqrt(contrast), 6)}, None
    elif stuff:
        light = args.radiation, wavelength
        contrast = abs(smallangle.length_density(stuff, *light)
                       - smallangle.length_density(around, *light))**2
    else:
        raise ValueError("give --formula and --density of the particles, or --contrast")
    if not 0 < args.diameters[0] < args.diameters[1]:
        raise ValueError("--diameters are the smallest and the largest")
    if args.bins < 3:
        raise ValueError("--bins must be three or more")
    edges = np.geomspace(*args.diameters, args.bins + 1)
    shape = {"shape": "sphere" if args.aspect == 1 else "spheroid", "aspect": args.aspect,
             "slit": args.slit}
    print(f"contrast {contrast:.2f} x 10^20 cm^-4, {len(data.q)} points from "
          f"{data.q[0]:.5g} to {data.q[-1]:.5g} 1/A")
    s = sizes.find(data, contrast, edges, args.method, args.background, args.floor, args.power,
                   cycles=args.cycles, **shape)
    Rwp = math.sqrt(s.chi2 / np.sum((data.y / data.esd)**2)) / args.errors
    print(f"{args.method}: chi^2 {s.chi2:.1f} for {len(data.q)} points, Rwp {100 * Rwp:.2f} %, "
          f"{s.cycles} cycles")
    if not s.reached and args.method != "nnls":
        best = sizes.least(data, contrast, edges, args.background, **shape)
        more = math.sqrt(best / len(data.q)) * args.errors
        if best > len(data.q):
            print(f"  DOES NOT FIT: no distribution of these sizes comes below chi^2 {best:.0f}; "
                  f"with --errors {1.1 * more:.2g} one would")
        else:
            print("  NOT CONVERGED: allow more --cycles")
    print(f"  volume of the particles {s.volume.sum():.5g} of the sample")
    humps = sizes.humps(s)
    print("  top (A)  median  spread of ln D  volume")
    for top, median, spread, volume in humps:
        print(f"  {top:7.0f} {median:7.0f} {spread:10.2f} {volume:14.3g}")
    out = _out(args, args.data, "_sizes")
    esd = s.esd if s.esd is not None else np.zeros(len(s.volume))
    np.savetxt(f"{out}.txt", np.c_[edges[:-1], edges[1:], s.volume, esd, s.density],
               fmt="%.6g", header="diameter from, to (A), volume in the sample, esd, volume per A")
    plot_sizes(f"{out}.png", data, s, args.background)
    doc = {"file": _seen_from(args.data, out), "limits": [float(data.q[0]), float(data.q[-1])],
           "errors": args.errors, "radiation": args.radiation,
           **({"wavelength": wavelength} if wavelength and args.radiation == "xray" else {}),
           **({"slit": args.slit} if args.slit else {}),
           "substances": {"particles": stuff, **({"around": around} if around else {})},
           **({"matrix": "around"} if around else {}), "background": args.background,
           "components": {f"size{k + 1}": {
               "type": "lognormal", "of": "particles",
               **({"shape": "spheroid", "aspect": args.aspect} if args.aspect != 1 else {}),
               "volume": float(f"{v:.4g}"), "radius": round(median / 2, 2),
               "width": round(max(spread, 0.05), 3)}
               for k, (_, median, spread, v) in enumerate(humps)},
           "free": ["background", "*:volume", "*:radius", "*:width"]}
    dump(doc, f"{out}.yaml")
    print(f"wrote {out}.txt, {out}.png and, to go on with small-angle, {out}.yaml")
    return 0 if s.reached or args.method == "nnls" else 1


# The absolute scale ----------------------------------------------------------------------------
def absolute(args):
    """Bring data on the scale of a standard."""
    known = smallangle.read(args.known).within(args.limits)
    seen = smallangle.read(args.seen).within(args.limits)
    ok = (known.q >= seen.q[0]) & (known.q <= seen.q[-1])
    if ok.sum() < 3:
        raise ValueError("the two have fewer than three points in common")
    y = np.exp(np.interp(np.log(known.q[ok]), np.log(seen.q),
                         np.log(np.maximum(seen.y, 1e-300))))
    e = np.interp(known.q[ok], seen.q, seen.esd)
    k = np.median(known.y[ok] / y)
    for _ in range(20):                         # both have esds
        w = 1 / (known.esd[ok]**2 + (k * e)**2)
        k = np.sum(w * known.y[ok] * y) / np.sum(w * y * y)
    left = known.y[ok] - k * y
    goof = math.sqrt(np.sum(w * left**2) / (ok.sum() - 1))
    s = max(goof, 1) / math.sqrt(np.sum(w * y * y))
    print(f"scale {k:.5g} +- {s:.2g} from {ok.sum()} points between {known.q[ok][0]:.4g} and "
          f"{known.q[ok][-1]:.4g} 1/A, which differ by "
          f"{100 * math.sqrt(np.mean((left / known.y[ok])**2)):.1f} %")
    folder = Path(args.output) if args.output else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    for path, times in [(args.seen, 1.0), *((p, args.longer) for p in args.data)]:
        d = smallangle.read(path)
        new = (folder or Path(path).parent) / f"{Path(path).stem}_absolute.dat"
        np.savetxt(new, np.c_[d.q, d.y * k / times, d.esd * k / times], fmt="%.6g",
                   header=f"{Path(path).name} x {k / times:.6g}\nQ (1/A), intensity (1/cm), esd")
        print(f"wrote {new}")
    return 0


# The command line ------------------------------------------------------------------------------
def add(sub):
    c = sub.add_parser("small-angle", help="fit particles, power laws and peaks to small-angle "
                       "data, of one sample or of several in turn")
    c.add_argument("model", help="the model, a .yaml")
    c.add_argument("data", nargs="*", help="Q (1/A), intensity, esd, in place of the model's "
                   "file; with several, each starts from the one before")
    c.add_argument("--free", nargs="*", metavar="NAME", help="what to refine, in place of the "
                   "model's list, such as background '*:volume'; nothing: only calculate")
    c.add_argument("--values", type=float, nargs="+", metavar="VALUE", help="what differs from "
                   "file to file, such as the concentration")
    c.add_argument("--by", default="value", metavar="NAME", help="its name (value)")
    c.add_argument("--line", metavar="NAME", help="a parameter through which to put a straight "
                   "line over the values")
    c.add_argument("--cycles", type=int, default=200, help="at most (200)")
    c.add_argument("-o", "--output", help="name of the new files, without ending")
    c.set_defaults(run=small_angle)

    c = sub.add_parser("sizes", help="the distribution of particle sizes behind small-angle data, "
                       "without a formula for it")
    c.add_argument("data", help="Q (1/A), intensity, esd")
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"), help="Q, 1/A")
    c.add_argument("--background", type=float, default=0, help="flat, in the units of the data (0)")
    c.add_argument("--errors", type=float, default=1, help="multiply the esds (1)")
    c.add_argument("--formula", help="of the particles")
    c.add_argument("--density", type=float, help="of the particles, g/cm^3")
    c.add_argument("--around", metavar="FORMULA", help="of what they are in (nothing)")
    c.add_argument("--around-density", type=float, metavar="DENSITY", help="of that, g/cm^3")
    c.add_argument("--contrast", type=float, help="in place of these, 10^20 cm^-4")
    c.add_argument("--radiation", default="xray", choices=("xray", "neutron"), help="(xray)")
    c.add_argument("--wavelength", type=float, help="A, for the dispersion corrections")
    c.add_argument("--diameters", type=float, nargs=2, default=(50, 10000),
                   metavar=("FROM", "TO"), help="A (50 10000)")
    c.add_argument("--bins", type=int, default=100, help="(100)")
    c.add_argument("--aspect", type=float, default=1, help="axis of a spheroid over its "
                   "equatorial one: more than 1 is long, less is flat (1)")
    c.add_argument("--method", default="maxent", choices=sizes.METHODS, help="maximum entropy; "
                   "interior-point gradient; or least squares without negative volumes (maxent)")
    c.add_argument("--floor", type=float, default=1e-3, help="maxent: the volume expected of a "
                   "bin before the data, over the mean (0.001)")
    c.add_argument("--power", type=float, help="ipg and nnls: weights Q^power in place of the esds")
    c.add_argument("--slit", type=float, default=0, help="half of the length of the slit, 1/A (0)")
    c.add_argument("--cycles", type=int, default=1000, help="of ipg, at most (1000)")
    c.add_argument("-o", "--output", help="name of the new files, without ending")
    c.set_defaults(run=find_sizes)

    c = sub.add_parser("absolute", help="put small-angle data on an absolute scale by a standard, "
                       "such as glassy carbon")
    c.add_argument("known", help="the standard as it should be, 1/cm")
    c.add_argument("seen", help="the standard as it was measured")
    c.add_argument("data", nargs="*", help="samples measured in the same way")
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"), help="Q over which "
                   "the two are compared, 1/A")
    c.add_argument("--longer", type=float, default=1, metavar="TIMES", help="the samples were "
                   "exposed so many times longer than the standard (1)")
    c.add_argument("-o", "--output", help="folder for the new files")
    c.set_defaults(run=absolute)
