"""aperiodic diffuse and delta-pdf: diffuse scattering of single crystals and its three-dimensional
pair functions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from . import answers
from .diffuse import neighbours, places_of
from .diffuse_job import Diffuse, average_structure, load, pair_function
from .diffuse_map import Grid, read_map, write_map
from .plots import plot_layers_of_maps
from .project import number

AXES = {"h": 0, "k": 1, "l": 2, "u": 0, "v": 1, "w": 2}


def _with(value, esd):
    return f"{value:.4g} (not determined)" if np.isinf(esd) else \
        number(value, esd) if esd else f"{value:.5g} (held)"


def _layer(word, letters):
    """l=0.5 -> (2, 0.5)"""
    name, _, value = word.partition("=")
    try:
        if name.strip() not in letters:
            raise ValueError
        return AXES[name.strip()], float(value or 0)
    except ValueError:
        raise ValueError(f"'{word}': a layer is given like {letters[2]}=0.5") from None


def write_xsf(path, pairs, cell, what):
    """A pair function in A, the origin in the middle, for VESTA and others."""
    v, axes = pairs.values, list(pairs.u)
    for k in range(3):
        if len(axes[k]) == 1:                            # a layer: a thin slab
            v, axes[k] = np.repeat(v, 2, axis=k), np.array([-0.05, 0.05])
    corner = np.array([a[0] for a in axes]) @ cell.direct
    rows = [f"# {what}, {pairs.unit}; vectors from the origin, which is in the middle",
            "CRYSTAL", "PRIMVEC"]
    rows += ["  %.8f %.8f %.8f" % tuple(e) for e in cell.direct]
    rows += ["PRIMCOORD", "1 1", "1  0.0 0.0 0.0", "BEGIN_BLOCK_DATAGRID_3D", "  pairs",
             "  BEGIN_DATAGRID_3D_pairs", "  %d %d %d" % v.shape, "  %.8f %.8f %.8f" % tuple(corner)]
    rows += ["  %.8f %.8f %.8f" % tuple((a[-1] - a[0]) * e) for a, e in zip(axes, cell.direct)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
        flat = v.ravel(order="F")
        whole = len(flat) // 6 * 6
        np.savetxt(f, flat[:whole].reshape(-1, 6), fmt="%.5e")
        if len(flat) > whole:
            np.savetxt(f, flat[whole:][None], fmt="%.5e")
        f.write("  END_DATAGRID_3D\nEND_BLOCK_DATAGRID_3D\n")


def _turns(structure):
    """The different rotations of the Laue group."""
    return list({R.tobytes(): R for R in (np.array(R)[:3, :3].astype(int) for R in
                                          structure.group.laue_rotations())}.values())


def peaks(pairs, structure, count=20, nearest=0.8):
    """The strongest maxima and minima away from the origin, one of each set of equivalent ones:
    (value, vector, distance, places)."""
    from scipy.ndimage import maximum_filter
    v, cell = pairs.values, structure.cell
    size = [3 if n > 1 else 1 for n in v.shape]
    top = (np.abs(v) == maximum_filter(np.abs(v), size, mode="nearest"))
    for k, n in enumerate(v.shape):                      # not on the rim
        if n > 1:
            edge = np.moveaxis(top, k, 0)
            edge[[0, -1]] = False
    at = np.argwhere(top)
    r = np.zeros(at.shape)
    for k, u in enumerate(pairs.u):                      # a parabola through three points
        if len(u) == 1:
            continue
        one = np.eye(3, dtype=int)[k]
        low, mid, high = (v[tuple((at + n * one).T)] for n in (-1, 0, 1))
        bend = low - 2 * mid + high
        off = np.where(bend == 0, 0, 0.5 * (low - high) / np.where(bend == 0, 1, bend))
        r[:, k] = u[at[:, k]] + np.clip(off, -0.5, 0.5) * (u[1] - u[0])
    d = np.linalg.norm(r @ cell.direct, axis=1)
    value = v[tuple(at.T)]
    order = [k for k in np.argsort(-abs(value)) if d[k] > nearest]
    turns = _turns(structure)
    known = _vectors(structure, 1.5 + max(d[order[:400]], default=0))
    out, seen = [], np.zeros((0, 3))
    for k in order:
        if len(out) == count:
            break
        if len(seen) and np.linalg.norm((seen - r[k]) @ cell.direct, axis=1).min() < 0.35:
            continue
        alike = [R @ r[k] for R in turns]
        seen = np.concatenate([seen, alike])
        shown = max(alike, key=lambda x: tuple(np.round(x[::-1], 4)))
        away = np.linalg.norm((known[1] - r[k]) @ cell.direct, axis=1)
        near = np.flatnonzero(away < min(0.5, away.min() + 0.1))
        names = list(dict.fromkeys(known[0][j] for j in near))
        out.append((float(value[k]), shown, float(d[k]), names))
    return out


def _vectors(structure, within):
    """Names and vectors of all pairs of places that near."""
    places = places_of(structure)
    names, vectors = [], []
    turns = _turns(structure)
    for a, b, v in neighbours(structure, min(within, 25.0)):
        name = "-".join("/".join(structure.atoms[i].label for i in places[k].atoms) for k in (a, b))
        for w in {tuple(np.round(R @ v, 5)) for R in turns}:
            names.append(name)
            vectors.append(w)
    return names, np.array(vectors).reshape(-1, 3)


def _tell_peaks(found, unit):
    print(f"\nstrongest maxima (more than in the average structure) and minima, {unit}:")
    print("     value        u       v       w       A   between")
    for value, r, d, names in found:
        print(f"  {value:9.3g}  " + " ".join(f"{x:7.3f}" for x in r + 0.0) + f"  {d:6.2f}   "
              + (", ".join(names[:4]) + (" .." if len(names) > 4 else "") or "no two atoms"))
    answers.note(peaks=[{"value": v, "vector": r, "distance": d, "between": n}
                        for v, r, d, n in found])


def _unit(structure):
    return "fm^2/A^3" if structure.radiation == "neutron" else "e^2/A^3"


def delta_pdf(args):
    """The three-dimensional pair function of a measured map, without a model."""
    grid = read_map(args.map)
    structure = average_structure({"structure": Path(args.structure).name, "phase": args.phase},
                                  Path(args.structure).parent)
    bragg = 0.0 if args.keep_bragg else args.bragg[0] if len(args.bragg) == 1 else args.bragg
    if len(np.atleast_1d(bragg)) not in (1, 3):
        raise ValueError("--bragg: one radius, or three along h, k and l")
    out = Path(args.output) if args.output else Path(args.map).with_name(
        Path(args.map).stem + "_pairs")
    lost = 100 * np.mean(~np.isfinite(grid.values))
    full, pairs, internal = pair_function(grid, structure, bragg, not args.as_measured, args.window,
                                          args.finer, args.reach, args.smooth)
    pairs.unit = "units of the map/A^3"
    print(f"{Path(args.map).name}: {' x '.join(map(str, grid.shape))} points, to "
          + " ".join(f"{n} = {abs(a).max():g}" for n, a in zip("hkl", grid.axes()))
          + f"; {lost:.0f} % without a value")
    if not args.as_measured:
        print(f"averaged over {len(_turns(structure))} rotations: R int "
              f"{100 * internal:.1f} %")
        if internal > 0.3:
            answers.warn("equivalent points of the map differ a lot: check the orientation and the "
                         "symmetry, or use --as-measured")
            print("  WARNING: equivalent points differ a lot: check the orientation and the symmetry")
    reach = [abs(a).max() for a in pairs.u]
    print("vectors to u v w = " + " ".join(f"{x:.4g}" for x in reach))
    _tell_peaks(peaks(pairs, structure, args.peaks), pairs.unit)
    write_xsf(f"{out}.xsf", pairs, structure.cell, "difference pair function")
    np.savez_compressed(f"{out}.npz", u=pairs.u[0], v=pairs.u[1], w=pairs.u[2],
                        data=pairs.values.astype(np.float32))
    plot_layers_of_maps(f"{out}.png", structure.cell, [
        (full, _layer(args.layer, "hkl"), "averaged, Bragg peaks filled"),
        (pairs, _layer(args.section, "uvw"), "pair function")], 2)
    print(f"\nwrote {out}.xsf, .npz and .png")
    return 0


def _tell_pairs(job):
    esds, at, told = job.esd, 0, []
    print()
    for p in job.pairs:
        k = len(p.names)
        print(f"{p.name}  {p.distance:.3f} A")
        joint, moves, m = p.joint(), p.shifts(), len(p.second)
        entry = {"pair": p.name, "distance": p.distance, "parameters": {}, "combinations": []}
        for name, v, e in zip(p.names, p.free, esds[at:at + k]):
            print(f"    {name:32s} {_with(v, e)}")
            entry["parameters"][name] = {"value": v, "esd": e}
        for i, a in enumerate(p.first):
            for j, b in enumerate(p.second):
                x = a.x - p.first[0].x, b.x - p.second[0].x
                far = p.x2 - p.x1 - x[0] + p.op.R3 @ x[1] + moves[i * m + j]
                far = float(np.linalg.norm(far @ job.structure.cell.direct))
                entry["combinations"].append({
                    "atoms": f"{a.label}-{b.label}", "share": joint[i, j],
                    "random": a.occ * b.occ, "distance": far})
        if p.of["K"].stop or p.of["s"].stop > p.of["s"].start:
            print("    there are: " + ", ".join(
                f"{c['atoms']} {c['share']:.3f} (at random {c['random']:.3f}) at {c['distance']:.3f} A"
                for c in entry["combinations"]))
        told.append(entry)
        at += k
    answers.note(pairs=told)


def _grid(args, cell):
    ends = args.to if len(args.to) == 3 else args.to * 3
    if len(ends) != 3 or min(ends) < 0 or not args.step > 0:
        raise ValueError("--to: one number or three, the last h, k and l; --step above 0")
    n = [int(round(e / args.step)) for e in ends]
    if np.prod([2 * k + 1.0 for k in n]) > 3e7:
        raise ValueError("more than 30 million points: a larger --step or smaller --to")
    return Grid([-k * args.step for k in n], [args.step] * 3, np.zeros([2 * k + 1 for k in n]), None,
                cell.parameters)


def diffuse(args):
    """Refine the correlations of neighbours against maps of diffuse scattering."""
    path = Path(args.project)
    doc = load(path)
    out = Path(args.output) if args.output else path.with_name(path.stem + "_refined")
    out = out.with_suffix("") if out.suffix in (".yaml", ".yml") else out
    if args.calculate:
        job = Diffuse({**doc, "data": []}, path.parent)
        grid = _grid(args, job.structure.cell)
        grid = grid.like(job.model.intensity(grid.points()))
        write_map(args.calculate, grid)
        unit = "fm^2" if job.model.structure.radiation == "neutron" else "e^2"
        print(f"{len(job.pairs)} pairs, intensity from {grid.values.min():.4g} to "
              f"{grid.values.max():.4g} {unit} per cell\nwrote {args.calculate}")
        return 0
    job = Diffuse(doc, path.parent)
    print(f"{len(job.pairs)} pairs of neighbours with {len(job.names)} parameters, "
          f"{int(job.free.sum())} of them free, {job.points} points")
    for d in job.data:
        print(f"  {d.name}: {len(d.y)} points after averaging, R int {100 * d.internal:.1f} %"
              + ("" if d.known else "; without errors, all points weigh alike"))
    print()
    job.refine(args.cycles, lambda n, x: print(f"  cycle {n:3d}   chi^2 per point {x:.5g}", flush=True))
    warnings = [] if job.converged else ["not converged: go on from the refined project"]
    _tell_pairs(job)
    print()
    fits = {}
    for d in job.data:
        rw, told = job.agreement(d)
        fits[d.name] = {"Rw": rw, "explained": told, "scale": d.scale, "background": d.background,
                        "points": len(d.y)}
        print(f"{d.name}: Rw {rw:.2f} %, {told:.2f} % of the variation explained, scale "
              f"{d.scale:.5g}, background " + (" ".join(f"{b:.4g}" for b in d.background) or "none"))
        if d.scale <= 0:
            warnings.append(f"{d.name}: a negative scale: the model has the wrong contrast")
    print(f"goodness of fit {job.gof:.3f}" + ("" if all(d.known for d in job.data) else
                                              " in units of the map"))
    lost = [n for n, e in zip(job.names, job.esd) if np.isinf(e)]
    if lost:
        warnings.append("the data do not determine " + ", ".join(lost) + ": hold or leave out some")
    warnings += job.limits()
    if job.correlation is not None:
        free = [n for n, f in zip(job.names, job.free) if f]
        for i, j in np.argwhere(np.triu(abs(job.correlation), 1) > 0.9)[:10]:
            if not {free[i], free[j]} & set(lost):
                warnings.append(f"{free[i]} and {free[j]} are correlated by "
                                f"{100 * job.correlation[i, j]:.0f} %")
    for w in warnings:
        print(f"WARNING: {w}")
    answers.warn(*warnings)
    answers.note(converged=bool(job.converged), goodness=job.gof, data=fits)
    Path(f"{out}.yaml").write_text(yaml.safe_dump(job.document(), sort_keys=False,
                                                  allow_unicode=True, default_flow_style=None),
                                      encoding="utf-8")
    written = [f"{out}.yaml"]
    for d in job.data:
        plain = "".join(c if c.isalnum() or c in "-_" else "_" for c in d.name)
        calc = d.grid.like(job.calculated(d, True))
        maps = job.pair_maps(d, args.window, args.reach, args.finer)
        write_map(f"{out}_{plain}.npz", calc)
        for m, word in zip(maps, ("observed", "calculated", "difference")):
            m.unit = _unit(d.model.structure)
            write_xsf(f"{out}_{plain}_{word}.xsf", m, job.structure.cell, f"{word} pair function")
        found = peaks(maps[2], job.structure, 8)
        print(f"\n{d.name}: what is left in the pair function; its largest value beyond 0.8 A is "
              f"{max((abs(f[0]) for f in peaks(maps[0], job.structure, 1)), default=0):.3g}")
        _tell_peaks(found, maps[2].unit)
        layer, section = _layer(args.layer, "hkl"), _layer(args.section, "uvw")
        plot_layers_of_maps(f"{out}_{plain}.png", job.structure.cell, [
            (d.grid, layer, "observed"), (calc, layer, "calculated"),
            (d.grid.like(d.grid.values - calc.values), layer, "difference"),
            *((m, section, w) for m, w in zip(maps, ("observed", "calculated", "difference")))], 3)
        written += [f"{out}_{plain}{e}" for e in (".npz", ".png", "_observed.xsf", "_calculated.xsf",
                                                  "_difference.xsf")]
    print(f"\nwrote {', '.join(written)}")
    return 0 if job.converged else 1


def _add_view(c):
    c.add_argument("--window", choices=["gauss", "hann", "none"], default="gauss", help="how the map "
                   "falls off to its ends before it is transformed (gauss)")
    c.add_argument("--finer", type=int, default=1, metavar="N", help="N times more points of the "
                   "pair function along each axis (1)")
    c.add_argument("--reach", type=float, metavar="CELLS", help="how far the pair function goes "
                   "along u, v and w (as far as the steps of the map let it)")
    c.add_argument("--layer", default="l=0", help="of the map in the picture, such as k=0.5 (l=0)")
    c.add_argument("--section", default="w=0", help="of the pair function in the picture (w=0)")
    c.add_argument("-o", "--output", help="the names of the results begin with this")


def add(sub):
    c = sub.add_parser("delta-pdf", help="the three-dimensional pair function (3D-delta-PDF) of a "
                       "map of diffuse scattering: averaged, freed of its Bragg peaks, transformed")
    c.add_argument("map", help="the map: .h5 or .nxs (Yell, NeXus), .npz with h, k, l and data, or "
                   "columns h k l I (sigma)")
    c.add_argument("structure", help="project or CIF of the average structure")
    c.add_argument("--phase", help="of a project with several")
    c.add_argument("--bragg", type=float, nargs="+", default=[0.1], metavar="RADIUS", help="what is "
                   "cut out round whole h, k and l: one radius or three, in units of h, k, l (0.1)")
    c.add_argument("--keep-bragg", action="store_true", help="cut nothing out")
    c.add_argument("--smooth", type=float, metavar="STEPS", help="width of the Gaussian that fills "
                   "holes from round them, in steps of the map (1.5)")
    c.add_argument("--as-measured", action="store_true", help="do not average over the Laue group")
    c.add_argument("--peaks", type=int, default=20, help="how many maxima and minima are listed (20)")
    _add_view(c)
    c.set_defaults(run=delta_pdf)
    c = sub.add_parser("diffuse", help="refine how neighbours in a crystal are correlated, in "
                       "occupancy, displacement and spin, against maps of diffuse scattering")
    c.add_argument("project", help="average structure, pairs and maps (see the manual)")
    c.add_argument("--cycles", type=int, help="at most (40)")
    c.add_argument("--calculate", metavar="MAP", help="no refinement: write the intensity of the "
                   "model, in e^2 or fm^2 for a cell, to MAP (.npz or .h5)")
    c.add_argument("--to", type=float, nargs="+", default=[5.0], help="the last h, k and l of "
                   "--calculate, one number or three (5)")
    c.add_argument("--step", type=float, default=0.1, help="of --calculate along h, k and l (0.1)")
    _add_view(c)
    c.set_defaults(run=diffuse)
