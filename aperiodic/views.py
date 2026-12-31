"""What the graphical interface shows of a project: its parameters, its fit, and its atoms.

Everything is returned as plain lists and numbers, for JSON.
"""
from __future__ import annotations

from colorsys import hls_to_rgb
from fnmatch import fnmatchcase

import numpy as np

from .geometry import SAME_PLACE, across, displacement, element, polynomials, waves_at
from .project import PowderProject, Project
from .structure import _Vector

MOST_ATOMS = 4000                    # in one drawing
MOST_POINTS = 20000


def _numbers(values, digits=6):
    return [float(f"{v:.{digits}g}") if np.isfinite(v) else None
            for v in np.asarray(values, float).ravel()]


def refinement_of(project):
    """The refinement of a project, or None if it has no data."""
    if isinstance(project, PowderProject):
        return project.refinement() if project.doc.get("patterns") else None
    return project.refinement(project.reflections()[0]) if project.doc.get("data") else None


# Parameters --------------------------------------------------------------------------------
def parameters(project, r):
    """[{name, value, state}]; the states are

    free      refined, and independent
    follows   tied to a free one, by symmetry, a link or riding
    held      held by the project: `fix` or a full site, or for powders not in `free`
    symmetry  fixed by the site symmetry
    """
    C, free = r.constraints()
    held, patterns = r.fixed(), project.settings.get("fix") or ()
    patterns = [patterns] if isinstance(patterns, str) else patterns
    full = [] if isinstance(project, PowderProject) else project.full_sites()
    out = []
    for k, (name, value) in enumerate(zip(r.names, r.get())):
        state = ("free" if name in free else "held" if k in held else
                 "follows" if C[k].any() else "symmetry")
        entry = {"name": name, "value": None if value is None else float(value), "state": state}
        if state == "held":
            entry["by"] = [p for p in patterns if fnmatchcase(name, p)] or (
                ["the rule for full sites"] if name in full else [])
        out.append(entry)
    return out


def edited(project, r, values=None, hold=(), release=()):
    """The document of the project with new values and with parameters held or released.

    A new value moves what symmetry, links and riding tie to it."""
    C, free = r.constraints()
    p = np.array([np.nan if v is None else v for v in r.get()], float)
    for name, value in (values or {}).items():
        k = _place(r, name)
        if name in free:
            p += C[:, free.index(name)] * (float(value) - p[k])
        elif k in r.fixed():
            p[k] = float(value)
        else:
            raise ValueError(f"{name} is not independent: change the parameter it follows")
    full = [] if isinstance(project, PowderProject) else [
        n for n in project.full_sites() if project.is_held(n)]
    if values:
        r.set(p)
    doc = project.updated(r) if values else {**project.doc}
    settings = dict(doc.get("refine") or {})
    if hold and not release and set(free) <= set(hold):
        raise ValueError("at least one parameter must be refined")
    for name in [*hold, *release]:
        _place(r, name)
    if not isinstance(project, PowderProject):
        # an occupancy that is held for being 1 stays held when it is given another value
        hold = [*hold, *(n for n in values or {} if n in full and n not in release)]
        if hold or release:
            doc["refine"] = _held_and_freed(project, settings, r.names, hold, release)
        return doc
    key = "free"
    # for powders `free` may be a strategy: lists of names, each refined after those before
    stages = [[q] if isinstance(q, str) else list(q) for q in settings.get(key) or []]
    covered = {n for n in r.names for stage in stages for q in stage if fnmatchcase(n, q)}
    stages = [s for s in (_without(stage, hold, r.names) for stage in stages) if s]
    new = [n for n in release if n not in covered]
    staged = any(not isinstance(q, str) for q in settings.get(key) or [])
    if staged and stages:
        stages[-1] += new
    else:
        stages += [[n] for n in new]
    if hold or release:
        settings[key] = stages if staged else [n for s in stages for n in s]
        if not stages:
            del settings[key]
        doc["refine"] = settings
    return doc


def _without(patterns, remove, names):
    """The patterns without some names; the others that they covered stay as they are."""
    out = []
    for q in [patterns] if isinstance(patterns, str) else patterns or []:
        out += [n for n in names if fnmatchcase(n, q) and n not in remove] if any(
            fnmatchcase(n, q) for n in remove) else [q]
    return out


def _held_and_freed(project, settings, names, hold, release):
    """The settings of a crystal: everything is refined but `fix` and the full sites, and these
    too if `free` names them."""
    fix = _without(settings.get("fix"), release, names)
    free = _without(settings.get("free"), hold, names)
    full = project.full_sites()
    fix += [n for n in dict.fromkeys(hold)
            if n not in full and not any(fnmatchcase(n, q) for q in fix)]
    free += [n for n in dict.fromkeys(release)
             if n in full and not any(fnmatchcase(n, q) for q in free)]
    settings = {k: v for k, v in settings.items() if k not in ("fix", "free")}
    return {**settings, **({"fix": fix} if fix else {}), **({"free": free} if free else {})}


def _place(r, name):
    if name not in r.names:
        raise ValueError(f"no parameter '{name}'")
    return r.names.index(name)


# The fit -----------------------------------------------------------------------------------
def fit(project, r):
    """A powder pattern, or observed against calculated intensities."""
    if isinstance(project, PowderProject):
        y = r.calculate()[0]
        ends = np.cumsum([0] + [len(pat.x) for pat in r.patterns])
        return {"kind": "powder", "patterns": [
            _pattern(project, i, pat, y[ends[i]:ends[i + 1]], r)
            for i, pat in enumerate(r.patterns)]}
    s = r.statistics(r.calculate()[0], len(r.constraints()[1]))
    every, gone = _with_omitted(project, r)
    Ic, d = every.calculate()[0], every.data
    order = np.argsort(-abs(d.I - Ic) / d.sigma)
    order = order[(np.arange(len(order)) < MOST_POINTS) | gone[order]]
    satellite = np.abs(d.H[:, 3:]).max(axis=1)
    names = list(project.sets)
    return {"kind": "crystal", "R1": float(s["R1"]), "wR2": float(s["wR2"]),
            "reflections": len(r.data), "shown": len(order),
            "hkl": [[float(v) if v % 1 else int(v) for v in h] for h in d.H[order]],
            "observed": _numbers(d.I[order]), "sigma": _numbers(d.sigma[order]),
            "calculated": _numbers(Ic[order]), "order": [int(m) for m in satellite[order]],
            "batch": [int(b) for b in d.batch[order]], "omitted": gone[order].tolist(),
            "sets": [names[b - 1] for b in d.batch[order]] if names else None}


def _pattern(project, i, pat, yc, r=None):
    """One pattern as the page draws it, with what the mouse can set in it."""
    block = project.doc["patterns"][i]
    everything = {k: v for k, v in block.items() if k not in ("limits", "exclude")}
    whole = pat if block.get("crystal") else PowderProject({"patterns": [everything]}, project.folder).patterns()[0]
    rest = ~np.isin(whole.x, pat.x)
    phases = [] if pat.signed or r is None else r.phases_in(pat)
    return {"name": getattr(pat, "name", None) or f"pattern {i + 1}",
            "across": pat.across, "upward": pat.upward, "signed": pat.signed,
            "x": _numbers(pat.x, 7), "observed": _numbers(pat.y),
            "calculated": _numbers(yc), "background": _numbers(pat.background_curve()),
            "unused": {"x": _numbers(whole.x[rest], 7), "y": _numbers(whole.y[rest])},
            "limits": block.get("limits"), "exclude": block.get("exclude") or [],
            "points": block.get("background_points") or [],
            "lines": [v["x"] for v in block.get("lines") or ()],
            "phases": [{"name": ph.name, "position": _numbers(
                r.reflection_table(i, ph, yc, esd=False)["position"], 7)} for ph in phases]}


def single_lines(project):
    """The patterns of a powder project without a phase, with the lines that it lists."""
    out = []
    for i, block in enumerate(project.doc.get("patterns") or []):
        only = PowderProject({"patterns": [block]}, project.folder)
        if block.get("pairs"):
            pat = only.patterns()[0]
            out.append(_pattern(project, i, pat, np.zeros(len(pat.x))))
        else:
            r = only.lines(block.get("name"))
            out.append(_pattern(project, i, r.pat, r.calculate()[0]))
    return {"kind": "powder", "patterns": out}


def marked(project, number, limits=None, exclude=None, points=None, add=None, drop=None):
    """The document with a pattern used between other limits, with other ranges left out, other
    fixed points of the background, or a line more or less. An empty list takes them away."""
    blocks = [dict(b) for b in project.doc.get("patterns") or []]
    if not 0 <= int(number) < len(blocks):
        raise ValueError("there is no such pattern")
    b = blocks[int(number)]
    if b.get("crystal"):
        raise ValueError("the reflections of a crystal have no ranges and no background")
    if b.get("pairs") and (points is not None or add is not None or drop is not None):
        raise ValueError("a pair distribution function has no background points and no lines")

    def keep(key, value):
        if value:
            b[key] = value
        else:
            b.pop(key, None)

    if limits is not None:
        keep("limits", _numbers(sorted(limits), 7))
    if exclude is not None:
        ranges = []
        for low, high in sorted(sorted(map(float, v)) for v in exclude):
            if ranges and low <= ranges[-1][1]:
                ranges[-1][1] = max(high, ranges[-1][1])
            else:
                ranges.append([low, high])
        keep("exclude", [_numbers(v, 7) for v in ranges])
    if points is not None:
        # the points take the place of the polynomial, whose constant stays; and the other way
        if bool(points) != bool(b.get("background_points")):
            b["background"] = [0.0] if points else 6
            if points:
                b.pop("background_function", None)
        keep("background_points", [_numbers(v, 7) for v in sorted(points)])
    if add is not None or drop is not None:
        only = PowderProject({"patterns": [b]}, project.folder)
        lines = only.lines(b.get("name"))
        if drop is not None:
            lines.drop(float(drop))
        if add is not None:
            lines.add(float(add))
            lines.sort()
        keep("lines", [v.row() for v in lines.lines])
    doc = {**project.doc, "patterns": blocks}
    changed = PowderProject(doc, project.folder)
    changed.refinement() if changed.phases else changed.patterns()       # is it still sound?
    return doc


def _blocks(doc):
    data = doc.get("data")
    return data if isinstance(data, list) else [data] if data else []


def _omitted(block):
    """The reflections that a data block leaves out, as rows."""
    rows = block.get("omit") or []
    return [list(rows)] if rows and np.ndim(rows[0]) == 0 else [list(h) for h in rows]


def _with_omitted(project, r):
    """The refinement with the reflections that were left out by hand put back, and which they
    are; the parameters are those of `r`."""
    if not any(_omitted(b) for b in _blocks(project.doc)):
        return r, np.zeros(len(r.data), bool)
    blocks = [{k: v for k, v in b.items() if k != "omit"} for b in _blocks(project.doc)]
    whole = Project({**project.doc, "data": blocks if project.sets else blocks[0]}, project.folder)
    data = whole.reflections()[0]
    every = whole.refinement(data)
    every.set(r.get())
    used, both = r.data, every.data
    kept = {(b, *h) for b, h in zip(used.batch.tolist(), used.H.tolist())}
    return every, np.array([(b, *h) not in kept
                            for b, h in zip(both.batch.tolist(), both.H.tolist())], bool)


def omitting(project, hkl, back=False, name=None):
    """The document of the project with a reflection left out, or taken `back`; `name` is that of
    its set of data, if there are several."""
    from .data import equivalent_to
    if isinstance(project, PowderProject) or project.experiment:
        raise ValueError("single reflections are left out of the data of a crystal, "
                         "and not with dynamical scattering")
    if project.sets and name not in project.sets:
        raise ValueError(f"no data set '{name}'")
    own = project.sets[name] if project.sets else project
    place = list(project.sets).index(name) if project.sets else 0
    block, hkl = dict(_blocks(project.doc)[place]), [float(v) if v % 1 else int(v) for v in hkl]
    rows = _omitted(block)
    if back:
        refl = Project({**own.doc, "data": {k: v for k, v in own.doc["data"].items()
                                            if k != "omit"}},
                       own.folder, own.structure).reflections()[0]
        laws = (own.settings.get("twin") or {}).get("laws") or []

        def of(row):
            return equivalent_to(refl, own.structure.group, [row], block.get("friedel", True), laws)
        this = of(hkl)
        rows = [row for row in rows if not (of(row) & this).any()]
    else:
        rows.append(hkl[:3] if not any(hkl[3:]) else hkl)
    block["omit"] = rows
    if not rows:
        del block["omit"]
    if not project.sets:
        return {**project.doc, "data": block}
    blocks = _blocks(project.doc)
    return {**project.doc, "data": [*blocks[:place], block, *blocks[place + 1:]]}


COLOURS = {
    "H": "#f2f2f2", "D": "#f2f2f2", "C": "#6b6b6b", "N": "#3b5bdb", "O": "#e03131", "F": "#74b816",
    "Na": "#9c6ade", "Mg": "#5c940d", "Al": "#b8a3a3", "Si": "#d8a76a", "P": "#f08c00",
    "S": "#f2cc0f", "Cl": "#2f9e44", "K": "#7b4fc4", "Ca": "#37b24d", "Ti": "#a9adb5",
    "Mn": "#8c4bb8", "Fe": "#d9622b", "Co": "#e07ba0", "Ni": "#40a860", "Cu": "#c47a3c",
    "Zn": "#7a80ad", "Br": "#a03a26", "I": "#7b1fa2", "Cs": "#57178f", "Ba": "#1f8a3a",
    "Pb": "#575961"}


def colour(name):
    """Of an element, as #rrggbb; those not listed get one of their own."""
    if name in COLOURS:
        return COLOURS[name]
    hue = sum(ord(c) * 31**k for k, c in enumerate(name[::-1])) % 360
    return "#" + "".join(f"{round(255 * v):02x}" for v in hls_to_rgb(hue / 360, .55, .45))


# The atoms ---------------------------------------------------------------------------------
ANIONS = ["F", "O", "N", "Cl", "Br", "I", "S", "Se", "Te", "As", "P"]      # the strongest first
SYMMETRIC = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])            # U11 U22 U33 U12 U13 U23


def _faces(points):
    """The faces of the solid with these corners, each as their numbers in order round it; one face
    if they lie in a plane."""
    from scipy.spatial import ConvexHull
    middle = points.mean(axis=0)
    _, size, axes = np.linalg.svd(points - middle)
    if size[2] < 0.05 * size[0]:
        groups = [(axes[2], range(len(points)))]
    else:
        hull, groups = ConvexHull(points), []
        for corners, plane in zip(hull.simplices, hull.equations):
            for normal, face in groups:              # facets of one plane make one face
                if normal @ plane[:3] > 0.998:
                    face.update(corners.tolist())
                    break
            else:
                groups.append((plane[:3], set(corners.tolist())))
    out = []
    for normal, face in groups:
        face = np.array(sorted(face))
        P = points[face] - points[face].mean(axis=0)
        x = P[0] / np.linalg.norm(P[0])
        out.append(face[np.argsort(np.arctan2(P @ np.cross(normal, x), P @ x))].tolist())
    return out


class Scene:
    """The atoms of a structure in a box of cells, at the phase t of its modulation."""

    def __init__(self, structure, t=0.0, cells=(1, 1, 1), complete=True):
        self.structure, self.complete = structure, complete
        self.cells = np.clip(np.array(cells, int), 1, 20)
        d = structure.group.d
        # one number is the phase of the first modulation vector
        self.t = np.asarray(t, float) if np.ndim(t) else float(t) * np.eye(max(d, 1))[0][:d]
        self.atoms, self.fractional, self.moments = [], [], []
        self.radius = np.array([element(a).covalent_r for a in structure.atoms])
        self.metal = np.array([element(a).is_metal for a in structure.atoms])
        self._collect()

    def _collect(self):
        """All candidates: the box, and with `complete` a cell around it."""
        st, edge = self.structure, 1 if self.complete else 0
        atoms, places, moments, average, axes = [], [], [], [], []
        for i, atom in enumerate(st.atoms):
            frame = st.frame(atom)
            box = self._range(frame, edge)
            seen = []
            for op in frame.group.operations:
                p = st.transform(atom, atom.get(), op)
                a = _Vector(atom, p)
                x = a.x - np.floor(a.x + 1e-9)
                near = np.array(seen).reshape(-1, 3) - x
                near = (near - np.round(near)) @ frame.cell.direct
                if (np.linalg.norm(near, axis=1) < SAME_PLACE).any():
                    continue
                seen.append(x)
                n = x - a.x + box
                P, present, m, spread = self._at(atom, a, frame, n)
                keep = np.flatnonzero(present)
                atoms += [i] * len(keep)
                places.append(P[keep])
                moments.append(m[keep])
                axes.append(spread[keep])
                x = a.x + n
                x = frame.physical(x, self.t) if st.subsystems else x    # a subsystem slides with t
                average.append((x @ frame.cell.direct)[keep])
                if len(atoms) > 40 * MOST_ATOMS:
                    raise ValueError("too many atoms to draw: show fewer cells")
        self.atoms = np.array(atoms, int)
        self.places = np.vstack(places) if places else np.zeros((0, 3))
        self.moments = np.vstack(moments) if moments else np.zeros((0, 3))
        self.average = np.vstack(average) if average else np.zeros((0, 3))
        self.axes = np.vstack(axes) if axes else np.zeros((0, 3, 3))

    def _range(self, frame, edge):
        """Translations of a subsystem that cover the box."""
        corners = np.array(np.meshgrid(*[[0, n] for n in self.cells], indexing="ij"),
                           float).reshape(3, -1).T
        own = corners @ self.structure.cell.direct @ np.linalg.inv(frame.cell.direct)
        low, high = np.floor(own.min(0) + 1e-6), np.ceil(own.max(0) - 1e-6)
        steps = [np.arange(a - edge, b + 1 + edge) for a, b in zip(low, high)]
        return np.stack(np.meshgrid(*steps, indexing="ij"), -1).reshape(-1, 3)

    def _at(self, atom, a, frame, n):
        """Cartesian positions, moments and mean square displacements of an atom after the
        translations n; the last as the axes of an ellipsoid, one rms long, nan if there is none."""
        st, x = self.structure, a.x + n
        group, waves = frame.group, st.group.combinations
        if not group.modulated:
            x4 = np.zeros(len(x))
        elif st.subsystems:
            x4 = frame.internal(x, self.t)
        else:
            x4 = x @ group.q.T + self.t
        u, present = displacement(atom, a, x4, waves)
        P = frame.physical(x + u, self.t) if st.subsystems else x + u
        moment = np.zeros((len(x), 3))
        if atom.magnetic:
            m = np.tile(a.moment, (len(x), 1))
            for k, (s, c) in enumerate(a.moment_mod):
                phase = 2 * np.pi * ((k + 1) * x4 if waves is None else x4 @ waves[k])[:, None]
                m = m + np.sin(phase) * s + np.cos(phase) * c
            D = frame.cell.direct
            moment = m @ (D / np.linalg.norm(D, axis=1)[:, None])
        return P @ frame.cell.direct, present, moment, self._spread(atom, a, frame.cell, x4)

    def _spread(self, atom, a, cell, x4):
        U = np.tile(a.U, (len(x4), 1))
        if len(a.U) == 1:
            U = np.einsum("n,ij->nij", U[:, 0], np.eye(3))
        else:
            if len(a.U_mod):
                U = U + (polynomials(a.U_mod, across(atom, a, x4)[0]) if atom.legendre
                         else waves_at(a.U_mod, x4, self.structure.group.combinations))
            T = cell.direct * np.linalg.norm(np.linalg.inv(cell.direct), axis=0)[:, None]
            U = np.einsum("ki,nkl,lj->nij", T, U[:, SYMMETRIC], T)
        size, way = np.linalg.eigh(U)                # the columns of `way`
        return np.sqrt(np.where(size > 0, size, np.nan))[:, :, None] * way.transpose(0, 2, 1)

    def _inside(self):
        """By the average positions, so that no atom comes and goes at the walls as t changes."""
        f = self.average @ np.linalg.inv(self.structure.cell.direct)
        return ((f > -1e-4) & (f < self.cells + 1e-4)).all(axis=1)

    def _bonds(self):
        """Pairs closer than their radii and 0.4 A; not between metals beside non-metals."""
        from scipy.spatial import cKDTree
        if len(self.atoms) < 2:
            return np.zeros((0, 2), int)
        a = self.atoms
        pairs = cKDTree(self.places).query_pairs(2 * self.radius.max() + .4, output_type="ndarray")
        i, j = pairs.T
        away = np.linalg.norm(self.places[i] - self.places[j], axis=1)
        touching = self.radius[a[i]] + self.radius[a[j]]
        occ = np.array([x.occ for x in self.structure.atoms])
        good = away < touching + .4
        good &= (away >= .6 * touching) | (occ[a[i]] + occ[a[j]] >= 1.001)
        part = np.array([x.part for x in self.structure.atoms])
        good &= (part[a[i]] == part[a[j]]) | (part[a[i]] == 0) | (part[a[j]] == 0)
        if not self.metal.all():
            good &= ~(self.metal[a[i]] & self.metal[a[j]])
        return pairs[good]

    def polyhedra(self, bonds, keep):
        """[(centre, its corners, faces as rows of corners in order round them)] of the atoms that
        four or more others surround, all of them of elements that take electrons from it."""
        around = {}
        for i, j in np.vstack([bonds, bonds[:, ::-1]]).tolist():
            around.setdefault(i, []).append(j)
        name = [element(a) for a in self.structure.atoms]
        out = []
        for i in keep.tolist():
            near, own = around.get(i, []), name[self.atoms[i]]
            if len(near) < 4 or own.atomic_number == 1:
                continue
            stronger = ANIONS[:ANIONS.index(own.name)] if own.name in ANIONS else ANIONS
            if all(name[self.atoms[j]].name in stronger for j in near):
                out.append((i, near, _faces(self.places[near])))
        return out

    def drawing(self):
        inside, bonds = self._inside(), self._bonds()
        if self.complete and len(bonds):         # whole molecules, and all that metals bind to
            i, j = np.vstack([bonds, bonds[:, ::-1]]).T
            molecule = ~self.metal[self.atoms[i]] & ~self.metal[self.atoms[j]]
            for _ in range(60):
                new = np.unique(j[inside[i] & molecule & ~inside[j]])
                if not len(new):
                    break
                inside[new] = True
            reach = j[inside[i] & self.metal[self.atoms[i]] & ~self.metal[self.atoms[j]]]
            inside[reach] = True
        keep = np.flatnonzero(inside)
        solids = self.polyhedra(bonds, keep) if self.complete else []
        if len(keep) > MOST_ATOMS:
            raise ValueError(f"{len(keep)} atoms are too many to draw: show fewer cells")
        number = np.full(len(inside), -1)
        number[keep] = np.arange(len(keep))
        bonds = number[bonds]
        st = self.structure
        return {"cell": [_numbers(v) for v in st.cell.direct], "cells": self.cells.tolist(),
                "modulated": bool(st.group.modulated), "t": _numbers(self.t),
                "sites": [{"label": a.label, "element": element(a).name, "occ": float(a.occ),
                           "radius": float(r), "colour": colour(element(a).name)}
                          for a, r in zip(st.atoms, self.radius)],
                "atoms": self.atoms[keep].tolist(),
                "places": [_numbers(v) for v in self.places[keep]],
                "moments": [_numbers(v, 4) for v in self.moments[keep]]
                if any(a.magnetic for a in st.atoms) else [],
                "axes": [_numbers(v, 4) for v in self.axes[keep]],
                "polyhedra": [{"centre": int(number[i]), "faces": [[int(number[near[k]]) for k in f] for f in faces]}
                              for i, near, faces in solids],
                "bonds": bonds[(bonds >= 0).all(axis=1)].tolist()}


def structures(project):
    """{name: structure} of what can be drawn."""
    if isinstance(project, PowderProject):
        return {ph.name: ph.structure for ph in project.phases
                if ph.structure.atoms and not ph.stacked}
    return {project.doc.get("title") or "structure": project.structure} \
        if project.structure.atoms else {}


def overview(path):
    """All that the window needs when a project is opened. What cannot be calculated is named."""
    project = Project.load(path)
    out = {"title": project.doc.get("title") or "", "powder": isinstance(project, PowderProject),
           "dynamical": bool(getattr(project, "experiment", None)),
           "structures": list(structures(project)), "parameters": [], "fit": None, "problem": None}
    try:
        if out["powder"] and not project.phases:
            out["fit"] = single_lines(project)
            return out
        r = refinement_of(project)
        if r is not None:
            out["parameters"] = parameters(project, r)
            if not out["dynamical"]:             # that takes long: only when asked for
                out["fit"] = fit(project, r)
    except (ValueError, OSError) as e:
        out["problem"] = str(e)
    return out
