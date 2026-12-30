"""aperiodic rmc: a large box of atoms, moved at random until it scatters as measured."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import rmc
from .plots import plot_box, plot_curves


def _mean(values):
    return f"{np.mean(values):.4f} A, spread {np.std(values):.4f}"


def _directions(values, average):
    """Mean and spread of angles, apart for those that differ in the average structure, such as
    right and straight ones."""
    steps = np.sort(average)
    ends = steps[1:][np.diff(steps) > 15]
    of = np.searchsorted(ends, average, side="right")
    parts = [values[of == k] for k in range(len(ends) + 1)]
    return ", ".join(f"{len(p)} of {p.mean():.2f} ({p.std():.2f})" for p in parts)


def _figures(walks):
    """chi^2 of each set of data for each copy."""
    return np.array([w.costs for w in walks])


def _report(names, history):
    def tell(step, steps, walks):
        history.append(_figures(walks).mean(0))
        if step in (1, steps) or step % max(1, steps // 5) == 0:
            tried = sum(w.tried for w in walks)
            kept = sum(w.accepted for w in walks) / tried
            print(f"  {tried:9d} moves, {100 * kept:3.0f} % kept, chi^2 "
                  + ", ".join(f"{n} {v:.0f}" for n, v in zip(names, history[-1])), flush=True)
    return tell


def _agreement(d, y):
    w = 1 / d.sigma**2
    left = w * (d.y - y) ** 2
    return 100 * np.sqrt(left.sum() / (w * d.y**2).sum()), left.mean()


def _describe(model):
    """What the boxes look like, as lines of text."""
    out = []
    for name, r in model.bonds().items():
        out.append(f"{name}: {len(r)} bonds of {_mean(r)}")
    average = model.angles(average=True)
    for name, a in model.angles().items():
        out.append(f"{name}: {_directions(a, average[name])} deg")
    for name, a in model.turns().items():
        out.append(f"around {name}: turned by {a.mean():.2f} ({a.std():.2f}) deg")
    if out:
        out.append("")
    out.append("folded into one cell of the average structure:")
    for label, n, x, U in model.folded():
        out.append(f"  {label:6s} {n:7d} atoms  " + " ".join(f"{v:8.4f}" for v in x)
                   + f"  Uiso {U:.4f}")
    return out


def reverse(args):
    path = Path(args.project)
    doc = rmc.load(path)
    for key in ("tries", "copies", "seed"):
        if getattr(args, key) is not None:
            doc[key] = getattr(args, key)
    if args.start:
        doc["start"] = [str(Path(p).resolve()) for p in args.start]
    out = Path(args.output) if args.output else path.with_name(path.stem + "_box")
    out = out.with_suffix("") if out.suffix in (".yaml", ".cif", ".rmc6f") else out
    model = rmc.Reverse(doc, path.parent)
    box, walks = model.walks[0].box, model.walks
    n = np.bincount(box.kind)
    print(f"{len(box)} atoms (" + ", ".join(f"{e} {k}" for e, k in zip(box.elements, n))
          + f"), {len(walks[0].movers.members)} of them or their groups move, "
          f"distances up to {box.reach:.2f} A, {len(walks)} cop{'ies' if len(walks) > 1 else 'y'}")
    sets, history = walks[0].order, []
    model.run(report=_report([d.name for d in sets], history))
    halves = [sum(h.sum() for h in part) / max(len(part), 1)
              for part in np.array_split(np.array(history[len(history) // 2:]), 2)]
    if halves[0] - halves[1] > max(0.01 * halves[1], 10):
        print("chi^2 still falls: go on with --start " + str(out) + ".rmc6f")

    curves = model.curves()
    scale = np.mean([w.scale for w in walks], axis=0)
    print()
    for k, d in enumerate(sets):
        r, square = _agreement(d, curves[d.name])
        print(f"{d.name}: Rw {r:.2f} %, chi^2 per point {square:.2f}, scale {scale[k]:.4f}")
        plain = "".join(c if c.isalnum() or c in "-_" else "_" for c in d.name)
        np.savetxt(f"{out}_{plain}.txt", np.c_[d.x, d.y, curves[d.name], d.sigma], fmt="%.7g",
                   header=f"{'Q' if d.kind in 'FS' else 'x' if d.kind == 'Bragg' else 'r'} "
                   "observed calculated sigma")
    text = _describe(model)
    print("\n".join(["", *text]))
    r, partials = model.partials()
    np.savetxt(f"{out}_partials.txt", np.column_stack([r, *partials.values()]), fmt="%.6g",
               header="r " + " ".join(partials))
    title = str(doc.get("title") or path.stem)
    for k, crowd in enumerate(model.crowds, 1):
        rmc.write_box(f"{out}{'' if k == 1 else f'_{k}'}.rmc6f", crowd, title)
    rmc.write_cif(f"{out}.cif", model.crowds[0])
    rmc.write_cif(f"{out}_cell.cif", model.crowds[0], folded=True)
    plot_curves(f"{out}.png", [(d.name, d.kind, d.x, d.y, curves[d.name]) for d in sets])
    plot_box(f"{out}_distances.png", r, partials, model.bonds(), model.angles())
    print(f"\nwrote {out}.rmc6f, .cif, _cell.cif, .png, _distances.png, _partials.txt and the "
          "curves")
    return 0


def add(sub):
    c = sub.add_parser("rmc", help="reverse Monte Carlo: a large box of atoms, moved at random "
                       "until its G(r), F(Q) and Bragg peaks are those measured")
    c.add_argument("project", help="what is in the box and what it is compared with (see the "
                   "manual)")
    c.add_argument("-o", "--output", help="names of the results begin with this; by default the "
                   "project's name and _box")
    c.add_argument("--tries", type=float, help="moves for each atom or molecule, in place of "
                   "the project's")
    c.add_argument("--copies", type=int, help="independent boxes from the same start, run at the "
                   "same time")
    c.add_argument("--start", nargs="+", metavar="BOX", help="go on from these boxes (.rmc6f), "
                   "one for all copies or one for each")
    c.add_argument("--seed", type=int, help="of the random numbers")
    c.set_defaults(run=reverse)
