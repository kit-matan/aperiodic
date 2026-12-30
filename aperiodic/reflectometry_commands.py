"""aperiodic reflectivity | fringes | stitch | length-density: mirrors with layers."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import reflectometry as mirror
from .plots import plot_fringes, plot_line, plot_reflectivity
from .project import dump, number
from .smallangle import length_density
from .smallangle_commands import _notes, _out, _seen_from, _straight


def _read(model, doc, folder, files):
    """{name: data} of the model's files, or of those given in their place."""
    out = {}
    blocks = doc.get("data") or {}
    for name, block in blocks.items():
        path = files.get(name) or (folder / block["file"] if "file" in block else None)
        if path is None:
            continue
        beam = model.beams[name]
        d = mirror.read(path, block)
        beam.wavelength = beam.wavelength or d.found.get("wavelength")
        if d.found.get("radiation", beam.radiation) != beam.radiation:
            if "radiation" not in block:
                raise ValueError(f"data: {name}: the file is of {d.found['radiation']}; give "
                                 "'radiation'")
            print(f"  note: {name}: the file is of {d.found['radiation']}, the model says "
                  f"{beam.radiation}")
        said, spin = d.found.get("spin"), beam.spin
        if spin is None and said:
            beam.spin = said
        elif said and spin != said:
            print(f"  note: {name}: the file says spin {said}, the model {spin}")
        if d.found.get("sets", 1) > 1 and "set" not in block:
            print(f"  note: {name}: the file has {d.found['sets']} sets; this is the first")
        if d.found.get("guessed"):
            print(f"  note: {name}: no esds in the file; 5 % is taken")
        if "taken" in d.found:
            if beam.values["resolution"]:
                print(f"  note: {name}: 'resolution' stands in place of the file's column of dQ")
            elif "dq" not in block and "dq" not in d.found:
                print(f"  note: {name}: the column of dQ is taken as standard deviations; "
                      "'dq: fwhm' says otherwise")
        elif not beam.values["resolution"] and not beam.values["divergence"]:
            print(f"  note: {name}: no resolution is known; give 'resolution' or 'divergence'")
        out[name] = d
    return out


def _grid(model, doc, points):
    """Data without a measurement: where to calculate."""
    out = {}
    for name, block in (doc.get("data") or {}).items():
        if "file" in block:
            continue
        low, high, *n = block.get("range") or (0.005, 0.25)
        if not 0 < low < high:
            raise ValueError(f"data: {name}: range is the first Q, the last and how many")
        out[name] = mirror.Data(np.geomspace(low, high, int(n[0]) if n else points), name=name)
    return out


def _simulated(args, model, out, grid):
    """Calculates what has no data, with noise if that is wanted."""
    rng = np.random.default_rng(args.seed)
    for name, d in grid.items():
        y = model(name, d.q)
        columns, head = [d.q, y], "Q reflectivity"
        if args.noise:
            esd = args.noise * np.sqrt(y * max(y.max() * 1e-4, 1e-300) + y * y)
            y = np.maximum(rng.normal(y, esd), 1e-3 * esd)
            columns, head = [d.q, y, esd, model.sigma(d.q, model.beams[name])], \
                "Q reflectivity esd dQ (sigma)"
        np.savetxt(f"{out}_{name}.txt", np.c_[tuple(columns)], fmt="%.7g", header=head)
        d.y = y
        print(f"wrote {out}_{name}.txt")


def _profiles(out, model, names):
    depths = {n: model.depth(n) for n in names}
    for n, (z, rho, along, across) in depths.items():
        columns, head = [z, rho.real, rho.imag], "depth (A), scattering length density, its " \
            "imaginary part (10^-6 A^-2)"
        if along.any() or across.any():
            columns += [along, across]
            head += ", magnetic along the field, across it"
        np.savetxt(f"{out}_{n}_profile.txt", np.c_[tuple(columns)], fmt="%.6g", header=head)
    return depths


def _tell(fit, doc):
    model = fit.model
    print(f"chi^2 {fit.chi2:.1f} for {fit.count} points and {len(fit.names)} parameters, GOF "
          f"{fit.goof:.2f}" + ("" if fit.converged else "  NOT CONVERGED"))
    for n, d in fit.data.items():
        each, far = fit.of(n)
        print(f"  {n}: {len(d.q)} points from {d.q[0]:.4g} to {d.q[-1]:.4g} 1/A, "
              f"(chi^2 per point)^1/2 {each:.2f}, mean |log10(calculated/observed)| {far:.3f}")
    for n in fit.names:
        v, s = model.get(n), fit.esds[n]
        most = 20 * max(abs(v), mirror.USUAL.get(n.rsplit(":", 1)[1], 0))
        print(f"  {n:24s} " + (number(v, s) if 1e-9 * abs(v) < s < most else f"{v:.5g} +- ?"))
    for n in model.same:
        print(f"  {n:24s} {number(model.get(n), fit.esds.get(n, 0))}  = {doc['same'][n]}")
    for n, (M, each) in model.moments().items():
        print(f"  {n}: magnetisation {M:.1f} kA/m"
              + (f", {each:.3f} Bohr magnetons per formula" if each else ""))
    for note in _notes(fit, 0.98):
        print(f"  note: {note}")
    for n in fit.names:
        low, high = mirror._limits(model, n)
        if min(model.get(n) - low, high - model.get(n)) < 1e-6 * max(abs(model.get(n)), 1e-3) \
                and np.isfinite(low if model.get(n) - low < high - model.get(n) else high):
            print(f"  note: {n} ended at the limit of what is allowed")
    thin = [n.name for n in model.layers.values() if n.name in model.flat[1:-1]
            and 0 < n.values["thickness"] < 2 * n.values["roughness"]]
    if thin and not model.sliced:
        print(f"  note: the interfaces of {', '.join(thin)} overlap, for which the usual formula "
              "is not exact; 'interfaces: sliced' is")


def reflectivity(args):
    """Fit layers to reflectivities, or calculate them."""
    path = Path(args.model)
    doc = mirror.load(path)
    if args.free is not None:
        doc["free"] = args.free
    model = mirror.Model(doc)
    if not model.beams:
        raise ValueError(f"{path}: 'data' is missing: how it was or will be measured")
    out = _out(args, path, "_fitted")
    if args.data and len(model.beams) > 1:
        raise ValueError("files in place of the model's need a model of one set of data")
    only = next(iter(model.beams))
    given = [{only: Path(f)} for f in args.data] or [{}]
    if args.values and len(args.values) != len(given):
        raise ValueError("--values needs one number for each file")
    fits, good = [], True
    for k, files in enumerate(given):
        if len(given) > 1:
            print(f"{files[only].name}" + (f", {args.values[k]:g}" if args.values else "") + ":")
        name = out if len(given) == 1 else out.with_name(f"{out.name}_{files[only].stem}")
        data = _read(model, doc, path.parent, files)
        grid = {} if files else _grid(model, doc, args.points)
        if not data:
            _simulated(args, model, name, grid)
            depths = _profiles(name, model, grid)
            plot_reflectivity(f"{name}.png", grid, {}, depths, args.fourth)
            print(f"wrote {name}.png and the profile of each")
            return 0
        if k == 0:
            alone = [n for n in data if f"{n}:scale" in model.free
                     and "scale" not in doc["data"][n]]
            mirror.level(model, data, alone)
        if args.search and model.free and (k == 0 or not args.values):
            for n, (low, high) in zip(model.free, mirror.ranges(model)):
                print(f"  looking for {n} from {low:.4g} to {high:.4g}")
            tried = mirror.search(model, data, args.seed, args.search)
            print(f"  {tried} models tried")
        fit = mirror.fit(model, data, args.cycles)
        good &= fit.converged
        fits.append(fit)
        _tell(fit, doc)
        for n, d in data.items():
            s = model.sigma(d.q, model.beams[n], d.sigma)
            np.savetxt(f"{name}_{n}.txt", np.c_[d.q, d.y, d.esd, s, fit.calculated[n]],
                       fmt="%.7g", header="Q observed esd dQ(sigma) calculated")
        depths = _profiles(name, model, data)
        plot_reflectivity(f"{name}.png", data, fit.calculated, depths, args.fourth)
        new = mirror.updated(doc, model)
        for n, block in new["data"].items():
            if "file" in block:
                block["file"] = _seen_from(files.get(n) or path.parent / block["file"], name)
            elif n in files:
                block["file"] = _seen_from(files[n], name)
        dump(new, f"{name}.yaml")
    if len(given) == 1:
        print(f"wrote {out}.yaml, {out}.png and, of each set, its points and its profile")
        return 0 if good else 1
    _series(args, out, fits, [f[only].name for f in given])
    return 0 if good else 1


def _series(args, out, fits, files):
    names = [*fits[0].names, *(n for n in fits[0].model.same if n in fits[0].esds)]
    x = np.array(args.values if args.values else range(1, len(fits) + 1), float)
    values = np.array([f.values for f in fits])[:, :len(names)]
    esds = np.array([[f.esds[n] for n in names] for f in fits])
    np.savetxt(f"{out}.txt", np.c_[x, values, esds, [f.goof for f in fits]], fmt="%.8g",
               header=" ".join([args.by, *names, *(f"esd({a})" for a in names), "GOF"])
               + "\n" + " ".join(files))
    print(f"wrote {out}.txt and the files of each")
    if not args.line:
        return
    if args.line not in names:
        raise ValueError(f"--line: {args.line} is not free; free are {', '.join(names)}")
    k = names.index(args.line)
    if len(set(x)) < 3 or not (esds[:, k] > 0).all():
        raise ValueError("--line needs three different values at least, and esds")
    slope, start, goof = _straight(x, values[:, k], esds[:, k])
    print(f"{args.line} = {number(*slope)} {args.by} + {number(*start)}, GOF {goof:.2f}")
    plot_line(f"{out}.png", x, values[:, k], esds[:, k], (slope[0], start[0]), args.by, args.line)
    print(f"wrote {out}.png")


# Before there is a model -----------------------------------------------------------------------
def _block(args):
    return {k: v for k, v in (("across", args.across), ("wavelength", args.wavelength)) if v}


def find_fringes(args):
    """The thicknesses that the fringes of a reflectivity tell."""
    data = mirror.read(args.data, _block(args))
    critical = args.critical
    if args.sld is not None:
        critical = 4 * math.sqrt(math.pi * max(args.sld, 0) * 1e-6)
    d, height = mirror.fringes(data, critical, args.limits, args.longest)
    found = mirror.tops(d, height, args.least)
    out = _out(args, args.data, "_fringes")
    np.savetxt(f"{out}.txt", np.c_[d, height], fmt="%.6g", header="distance (A), height")
    plot_fringes(f"{out}.png", d, height, found)
    if critical:
        print(f"critical Q {critical:.5f} 1/A")
    print(f"distances between interfaces, each +- {(d[1] - d[0]) * 6:.0f} A at most:")
    for x, h in found:
        print(f"  {x:8.1f} A   height {h:.3f}")
    print(f"wrote {out}.txt, {out}.png")
    return 0


def stitch(args):
    """One reflectivity of scans over different ranges."""
    parts, factors, done = mirror.stitched([mirror.read(f, _block(args)) for f in args.data],
                                           args.plateau)
    for d, (k, s, n) in zip(parts, factors):
        print(f"{d.name}: {d.q[0]:.4g} to {d.q[-1]:.4g} 1/A, x {number(k, s) if s else f'{k:.6g}'}"
              + (f" from {n} points" if n else ""))
    out = Path(args.output or Path(args.data[0]).with_name(
        Path(args.data[0]).stem + "_stitched.txt"))
    columns = [done.q, done.y, done.esd] + ([done.sigma] if done.sigma is not None else [])
    np.savetxt(out, np.c_[tuple(columns)], fmt="%.8g", header="Q (1/A) R esd"
               + (" dQ (sigma)" if done.sigma is not None else ""))
    print(f"wrote {out}, {len(done.q)} points")
    return 0


def density(args):
    """Scattering length densities of a substance."""
    what = {"formula": args.formula, "density": args.density}
    print("              10^-6 A^-2  absorption  critical Q (1/A)" + ("  angle (deg)"
                                                                     if args.wavelength else ""))
    for kind in ("neutron", "xray"):
        rho = complex(length_density(what, kind, args.wavelength))
        q = 4 * math.sqrt(math.pi * max(rho.real, 0) * 1e-6)
        angle = math.degrees(math.asin(q * args.wavelength / 4 / math.pi)) if args.wavelength \
            else None
        print(f"  {kind:8s} {rho.real:13.4f} {rho.imag:11.5f} {q:17.5f}"
              + (f" {angle:12.4f}" if angle is not None else ""))
    return 0


# The command line ------------------------------------------------------------------------------
def add(sub):
    c = sub.add_parser("reflectivity", help="fit layers on a substrate to the reflectivities of "
                       "X-rays and neutrons, polarised too, or calculate them")
    c.add_argument("model", help="the layers and how they were measured, a .yaml")
    c.add_argument("data", nargs="*", help="files in place of the model's one; with several, each "
                   "starts from the one before")
    c.add_argument("--free", nargs="*", metavar="NAME", help="what to refine, in place of the "
                   "model's list, such as film:thickness '*:scale'; nothing: only calculate")
    c.add_argument("--search", type=int, nargs="?", const=100, metavar="ROUNDS", help="look over "
                   "the whole range of each free value first, by differential evolution (100)")
    c.add_argument("--seed", type=int, default=0, help="of the random numbers (0)")
    c.add_argument("--values", type=float, nargs="+", metavar="VALUE", help="what differs from "
                   "file to file, such as the temperature")
    c.add_argument("--by", default="value", metavar="NAME", help="its name (value)")
    c.add_argument("--line", metavar="NAME", help="a parameter through which to put a straight "
                   "line over the values")
    c.add_argument("--fourth", action="store_true", help="draw R Q^4 in place of R")
    c.add_argument("--noise", type=float, metavar="PART", help="without data: add noise, such as "
                   "0.03 of the strong ones")
    c.add_argument("--points", type=int, default=400, help="without data: how many (400)")
    c.add_argument("--cycles", type=int, default=100, help="at most (100)")
    c.add_argument("-o", "--output", help="name of the new files, without ending")
    c.set_defaults(run=reflectivity)

    def scan(c):
        c.add_argument("--across", choices=("q", "q/nm", "theta", "2theta"), help="what the first "
                       "column is (q, or 2theta in the files of a diffractometer)")
        c.add_argument("--wavelength", type=float, help="A, for angles")

    c = sub.add_parser("fringes", help="the thicknesses in a film from the fringes of its "
                       "reflectivity, without a model")
    c.add_argument("data", help="Q (1/A), reflectivity, esd")
    scan(c)
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"), help="Q, 1/A")
    c.add_argument("--critical", type=float, default=0, help="critical Q of the film, 1/A (0)")
    c.add_argument("--sld", type=float, help="in its place: scattering length density of the film, "
                   "10^-6 A^-2")
    c.add_argument("--longest", type=float, help="A (what the steps in Q allow)")
    c.add_argument("--least", type=float, default=0.15, help="height of a top over that of the "
                   "highest (0.15)")
    c.add_argument("-o", "--output", help="name of the new files, without ending")
    c.set_defaults(run=find_fringes)

    c = sub.add_parser("stitch", help="put scans of a reflectivity over different ranges on one "
                       "scale, by the Q that they share")
    c.add_argument("data", nargs="+", help="Q (1/A), reflectivity, esd")
    scan(c)
    c.add_argument("--plateau", type=float, metavar="Q", help="make the reflectivity below this Q "
                   "one, 1/A")
    c.add_argument("-o", "--output", help="name of the new file")
    c.set_defaults(run=stitch)

    c = sub.add_parser("length-density", help="scattering length density of a substance and its "
                       "critical Q")
    c.add_argument("formula", help="such as SiO2, or '[10B]4C' with an isotope")
    c.add_argument("density", type=float, help="g/cm^3")
    c.add_argument("--wavelength", type=float, help="A, for the dispersion corrections and the "
                   "critical angle")
    c.set_defaults(run=density)
