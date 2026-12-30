"""aperiodic texture: pole figures and the texture index, from refined powder patterns."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from .plots import plot_texture
from .project import PowderProject, Project, dump, number, with_paths
from .texture import SYMMETRIES, Texture, directions, fit, hemisphere

AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


def _corrections(refinement, name):
    """What the harmonics of each single pattern say of the reflections of a phase: the Cartesian
    h, the directions they face in the sample, and the densities."""
    h, y, density = [], [], []
    for i, pat in enumerate(refinement.patterns):
        for ph in () if pat.signed else refinement.placed(pat):
            own = pat.phases[ph.name].harmonics
            if ph.name != name or own is None:
                continue
            q = ph.structure.cell.cartesian_q(ph.structure.group.scattering(
                refinement.peaks[i, name].H))
            h.append(q)
            y.append(directions(pat.bragg(np.linalg.norm(q, axis=1)), **pat.sample_angles))
            density.append(own.density(q, own.along(y[-1])))
    return h, y, density


def _nearest(cell, v, most=3):
    """The lattice plane with indices up to `most` whose normal is closest to v, and the angle."""
    n = np.arange(-most, most + 1)
    h = np.stack(np.meshgrid(n, n, n, indexing="ij"), -1).reshape(-1, 3)
    h = h[np.gcd.reduce(h, axis=1) == 1]
    q = cell.cartesian_q(h)
    cosine = q @ v / np.linalg.norm(q, axis=1)
    k = np.lexsort((-h.sum(axis=1), abs(h).sum(axis=1), -cosine.round(6)))[0]
    return h[k], np.degrees(np.arccos(min(cosine[k], 1)))


def _strongest(refinement, phase, count=3):
    """The reflections that are strongest without texture, one of each direction."""
    (i, _), peaks = max(((key, p) for key, p in refinement.peaks.items() if key[1] == phase.name),
                        key=lambda item: len(item[1].H))
    H = peaks.H
    F2 = peaks.multiplicity * refinement._intensity(refinement.patterns[i], phase, H)[0]
    out, seen = [], []
    for k in np.argsort(-F2):
        q = phase.structure.cell.cartesian_q(H[k:k + 1, :3])[0]
        q /= np.linalg.norm(q)
        if not any(abs(q @ other) > 0.9999 for other in seen):
            out.append(tuple(int(i) for i in H[k, :3]))
            seen.append(q)
        if len(out) == count:
            break
    return out


def _joint(free):
    """What to free, with the terms of the phases (odf) in place of those of the patterns (po)."""
    if isinstance(free, str):
        return re.sub(r"(^|:)po(?=[\d*?\[])", r"\1odf", free)
    return [_joint(f) for f in free]


def show_texture(texture, covariance=None):
    print(f"  symmetry of the sample {texture.symmetry}, order {texture.order}, "
          f"{len(texture.terms)} terms")
    esds = np.sqrt(np.diag(covariance)) if covariance is not None else None
    line, before = "", None
    for k, (name, value) in enumerate(texture.terms.items()):
        order = name[len(texture.mark):].split("_")[0]
        text = f"{name} {number(value, esds[k]) if esds is not None else f'{value:.3f}'}"
        if line and (order != before or len(line) + len(text) > 96):
            print(f"  {line}")
            line = ""
        line, before = line + f"  {text}", order
    print(f"  {line}")
    J, esd = texture.index(covariance)
    print(f"  texture index J {number(J, esd) if esd else f'{J:.3f}'} (1 without texture)")


def texture(args):
    """Pole figures of the phases, and the texture from the corrections of single patterns."""
    projects = [Project.load(path) for path in args.projects]
    if not all(isinstance(p, PowderProject) for p in projects):
        raise ValueError("texture needs powder projects")
    refinements = [p.refinement() for p in projects]
    out = Path(args.output) if args.output else Path(args.projects[0]).with_suffix("")
    out = out.with_suffix("") if out.suffix == ".yaml" else out
    phases = {}
    for r in refinements:
        for ph in r.phases:
            if not ph.lebail and args.phase in (None, ph.name):
                phases.setdefault(ph.name, (r, ph))
    if not phases:
        raise ValueError(f"no phase {args.phase} with atoms" if args.phase else
                         "no phase with atoms")
    drawn, fitted = {}, {}
    for name, (r, ph) in phases.items():
        model, covariance = ph.texture, None
        if model is None or args.order:
            parts = [_corrections(other, name) for other in refinements]
            h, y, density = (sum((p[k] for p in parts), []) for k in range(3))
            if not h:
                if model is None:
                    print(f"{name}: no texture in the project")
                    continue
                raise ValueError(f"{name}: --order is for textures of single patterns, and the "
                                 "patterns have none")
            most = max(pat.phases[name].harmonics.order for other in refinements
                       for pat in other.patterns
                       if name in pat.phases and pat.phases[name].harmonics)
            model = Texture(args.symmetry, args.order or most)
            model.settle(ph.structure, name)
            density = np.concatenate(density)
            covariance, made = fit(model, np.vstack(h), np.vstack(y), density,
                                   np.ones(len(density)))
            fitted[name] = model
            print(f"{name}: from {len(density)} reflections of {len(h)} patterns, which it follows "
                  f"to {np.sqrt(np.mean((made - density)**2)):.3f} of a random distribution")
        else:
            print(f"{name}:")
        show_texture(model, covariance)
        cell = ph.structure.cell
        poles = [tuple(p) for p in args.pole] if args.pole else _strongest(r, ph)
        tilt, turn, v = hemisphere(args.step)
        flat = v.reshape(-1, 3)
        maps = {}
        for p in poles:
            maps[p] = model.density(cell.cartesian_q(np.array([p])), flat).reshape(v.shape[:2])
        along = args.along or (["z"] if model.symmetry == "cylindrical" else ["x", "y", "z"])
        for a in along:
            maps[a] = model.density(flat, np.array([AXES[a]])).reshape(v.shape[:2])
        print("                      lowest  highest density, over that without texture")
        for key, m in maps.items():
            k = np.unravel_index(np.argmax(m.round(6)), m.shape)
            if isinstance(key, str):
                near, angle = _nearest(cell, v[k])
                where = f"{' '.join(map(str, near))}" + (f", {angle:.0f} deg off" if angle > 1
                                                         else "")
                print(f"  planes that face {key}: {m.min():7.2f} {m.max():8.2f} at {where}")
            else:
                where = f"{tilt[k[0]]:g} deg from z"
                if model.symmetry != "cylindrical":
                    where += f", {turn[k[1]]:g} deg from x"
                print(f"  poles of {' '.join(map(str, key)):8s} {m.min():9.2f} {m.max():8.2f} "
                      f"{where}")
        if min(m.min() for m in maps.values()) < -0.5:
            print("  densities below zero: there are too few directions for this order, or too few "
                  "terms for the texture")
        drawn[name] = (cell, tilt, turn, maps)
        titles = ["_".join(map(str, k)) if not isinstance(k, str) else f"along_{k}" for k in maps]
        grid = [np.broadcast_to(tilt[:, None], v.shape[:2]), np.broadcast_to(turn, v.shape[:2])]
        np.savetxt(f"{out}_{name}.poles.txt",
                   np.column_stack([g.ravel() for g in [*grid, *maps.values()]]), fmt="%.4g",
                   header="tilt from z (or c*), turn from x (or a), degrees; density of "
                   + " ".join(titles))
    if not drawn:
        raise ValueError("no texture: give a phase 'texture: {order: 6}', or the phases in the "
                         "patterns, and refine it")
    written = [f"{out}_texture.png", *(f"{out}_{name}.poles.txt" for name in drawn)]
    plot_texture(written[0], drawn)
    if fitted and len(projects) == 1:
        doc = with_paths(projects[0].updated(refinements[0]), projects[0].folder, out.parent)
        for block in doc["phases"]:
            if block["name"] in fitted:
                block["texture"] = fitted[block["name"]].block()
        for block in doc["patterns"]:
            for name in fitted:
                if isinstance((block.get("phases") or {}).get(name), dict):
                    block["phases"][name].pop("texture", None)
        if (doc.get("refine") or {}).get("free"):
            doc["refine"]["free"] = _joint(doc["refine"]["free"])
        written.insert(0, f"{out}_joint.yaml")
        dump(doc, written[0])
    print("wrote " + ", ".join(written))
    return 0


def add(sub):
    c = sub.add_parser("texture", help="pole figures and the texture index of a refined powder "
                       "project, or the texture that the corrections of its single patterns make "
                       "together")
    c.add_argument("projects", nargs="+", help="refined projects; several are taken together")
    c.add_argument("--phase", help="only this one")
    c.add_argument("--order", type=int, help="fit a texture up to this order to the harmonics "
                   "that were refined for each pattern alone (without a texture of the phase: "
                   "up to theirs)")
    c.add_argument("--symmetry", choices=list(SYMMETRIES), default="cylindrical",
                   help="of the sample, for that fit (cylindrical)")
    c.add_argument("--pole", type=int, nargs=3, action="append", metavar=("H", "K", "L"),
                   help="draw the pole figure of these planes; repeat for more (the three "
                   "strongest reflections)")
    c.add_argument("--along", choices=list(AXES), action="append", help="draw which planes face "
                   "this axis of the sample; repeat for more (z, or all three)")
    c.add_argument("--step", type=float, default=3, help="degrees between the points (3)")
    c.add_argument("-o", "--output", help="name for the new files")
    c.set_defaults(run=texture)
