"""Reverse Monte Carlo projects: what is in the box, what it is compared with, and what is learnt
from it. The moves themselves are in `bigbox.py`."""
from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from . import bigbox
from .bigbox import BOLTZMANN, Angles, Bonds, Box, Bragg, Curve, Movers, Walk
from .project import PowderProject, Project, _known, structure_from

TOP = {"title", "structure", "phase", "box", "reach", "step", "data", "moves", "closest", "bonds",
       "stretch", "angles", "temperature", "molecules", "swap", "start", "tries", "copies", "seed"}
SET = {"kind", "file", "name", "radiation", "sigma", "limits", "scale", "qmax", "qdamp", "pattern"}
STEEPNESS = 2.55                 # 1/A, of the Morse potential of a bond
SHORT = 1.3                      # up to so many times its length a pair is a bond


def load(path):
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: not a project of reverse Monte Carlo")
    _known(doc, TOP, "reverse Monte Carlo")
    for key in ("structure", "data", "moves"):
        if not doc.get(key) and not (key == "moves" and doc.get("molecules")):
            raise ValueError(f"{path}: '{key}' is missing")
    return doc


# The box --------------------------------------------------------------------------------------
@dataclass
class Crowd:
    """A box, and where its atoms were in the average structure."""
    box: Box
    x0: np.ndarray                       # fractions of the box, not reduced to 0..1
    site: np.ndarray                     # the atom of the asymmetric unit
    image: np.ndarray                    # the atom of the cell
    size: np.ndarray
    structure: object
    images: list                         # (site, operation) of each atom of the cell


def cell_atoms(structure):
    """(site, operation, x) for each place of the cell."""
    out = []
    for i, a in enumerate(structure.atoms):
        seen = []
        for op in structure.group.operations:
            x = op.R3 @ a.x + op.v[:3]
            if any(np.linalg.norm((x - y - np.round(x - y)) @ structure.cell.direct)
                   < structure.SITE_TOLERANCE for y in seen):
                continue
            seen.append(x)
            out.append((i, op, x - np.floor(x + 1e-9)))
    return out


def fill(structure, size, step=0.02, reach=None, rng=None):
    """A box of `size` cells of the average structure. Where atoms share a place, or leave it empty
    at times, each place gets one of them or none, in the right numbers."""
    if structure.group.modulated or structure.subsystems:
        raise ValueError("the average structure must not be modulated: describe it in a larger "
                         "cell")
    if any(not a.nuclear for a in structure.atoms):
        raise ValueError("a box has room for whole atoms only, not for moments by themselves")
    size = np.asarray(size, int)
    if size.shape != (3,) or (size < 1).any():
        raise ValueError("box: three whole numbers of cells")
    rng = rng or np.random.default_rng(0)
    atoms, places = structure.atoms, cell_atoms(structure)
    cells = np.stack(np.meshgrid(*[np.arange(n) for n in size], indexing="ij"), -1).reshape(-1, 3)
    groups = []                          # places of the cell on top of each other
    for k, (_, _, x) in enumerate(places):
        for g in groups:
            d = x - places[g[0]][2]
            if np.linalg.norm((d - np.round(d)) @ structure.cell.direct) < 0.3:
                g.append(k)
                break
        else:
            groups.append([k])
    x0, image, before = [], [], {}
    for g in groups:
        occ = np.array([atoms[places[k][0]].occ for k in g])
        if occ.sum() > 1.001:
            raise ValueError(f"{atoms[places[g[0]][0]].label}: its place is taken "
                             f"{occ.sum():.3f} times")
        # what one place rounds off, the next of its kind makes up for
        share, key = np.cumsum(occ) * len(cells), tuple(places[k][0] for k in g)
        done = before[key] = before.get(key, -1) + 1
        ends = (np.floor((done + 1) * share + 0.5) - np.floor(done * share + 0.5)).astype(int)
        order = np.arange(len(cells)) if len(g) == 1 and occ[0] > 0.999 \
            else rng.permutation(len(cells))
        for k, a, b in zip(g, [0, *ends], ends):
            x0.append((cells[np.sort(order[a:b])] + places[k][2]) / size)
            image.append(np.full(b - a, k))
    x0, image = np.concatenate(x0), np.concatenate(image)
    site = np.array([i for i, *_ in places])[image]
    elements = list(dict.fromkeys(a.element for a in atoms))
    kind = np.array([elements.index(atoms[i].element) for i in site])
    direct = size[:, None] * structure.cell.direct
    return Crowd(Box(direct, x0, kind, elements, step, reach), x0, site, image, size, structure,
                 [(i, op) for i, op, _ in places])


def pairs_of(box, name, where):
    """The numbers of two elements written A-B."""
    parts = re.fullmatch(r"([A-Z][A-Za-z0-9+-]*?)-([A-Z][A-Za-z0-9+-]*)", str(name).strip())
    if not parts or not set(parts.groups()) <= set(box.elements):
        raise ValueError(f"{where}: '{name}' is not a pair of {', '.join(box.elements)}, "
                         "written A-B")
    return tuple(box.elements.index(p) for p in parts.groups())


def near(box, a, b, low, high):
    """All pairs (i of element a, j of element b) with a distance between low and high."""
    out = []
    second = np.flatnonzero(box.kind == b)
    for i in np.flatnonzero(box.kind == a):
        j = second[second > i] if a == b else second
        r = np.linalg.norm(box.between(i, j), axis=1)
        j = j[(r >= low) & (r <= high) & (r > 1e-6)]
        out.append(np.stack([np.full(len(j), i), j], axis=1))
    return np.concatenate(out or [np.zeros((0, 2), int)]).astype(np.int64)


# What holds the atoms together ------------------------------------------------------------------
def least_distances(box, doc):
    out = np.zeros((len(box.elements),) * 2)
    for name, r in (doc.get("closest") or {}).items():
        a, b = pairs_of(box, name, "closest")
        out[a, b] = out[b, a] = float(r)
    return out


def ties(box, doc):
    """(bonds, angles) of a project, found in the average structure."""
    kT = BOLTZMANN * float(doc.get("temperature", 300))
    if kT <= 0:
        raise ValueError("temperature must be positive")
    pairs, terms = [], []
    for name, span in (doc.get("bonds") or {}).items():
        low, high = (float(v) for v in span)
        found = near(box, *pairs_of(box, name, "bonds"), low, high)
        if not len(found):
            raise ValueError(f"bonds: the average structure has no {name} between {low:g} and "
                             f"{high:g} A")
        pairs.append(found)
        terms.append(np.tile([low, high, 0, 0, 0], (len(found), 1)))
    for name, block in (doc.get("stretch") or {}).items():
        _known(block, {"length", "strength", "steepness", "within"}, f"stretch {name}")
        r0 = float(block["length"])
        found = near(box, *pairs_of(box, name, "stretch"), 0, block.get("within", SHORT * r0))
        if not len(found):
            raise ValueError(f"stretch: the average structure has no {name} this short")
        pairs.append(found)
        terms.append(np.tile([0, np.inf, float(block["strength"]) / kT,
                              float(block.get("steepness", STEEPNESS)), r0], (len(found), 1)))
    bonds = Bonds(np.concatenate(pairs), np.concatenate(terms).astype(float)) if pairs else Bonds()
    triples, terms = [], []
    for name, block in (doc.get("angles") or {}).items():
        _known(block, {"angle", "strength"}, f"angles {name}")
        parts = str(name).split("-")
        if len(parts) != 3 or not set(parts) <= set(box.elements):
            raise ValueError(f"angles: '{name}' is not of the form A-B-C, with B in the middle")
        a, c, b = (box.elements.index(p) for p in parts)
        found = corners(box, bonds.pairs, a, c, b)
        if not len(found):
            raise ValueError(f"angles: there are no bonds {name}; list them under bonds or stretch")
        triples.append(found)
        terms.append(np.tile([float(block["strength"]) / kT,
                              math.cos(math.radians(float(block["angle"])))], (len(found), 1)))
    return bonds, Angles(np.concatenate(triples), np.concatenate(terms)) if triples else Angles()


def corners(box, pairs, a, c, b):
    """(centre, i, j) for every two bonds of an atom of element c to elements a and b."""
    around = {}
    for i, j in np.unique(pairs, axis=0):
        around.setdefault(i, []).append(j)
        around.setdefault(j, []).append(i)
    out = []
    for centre, near_by in sorted(around.items()):
        if box.kind[centre] != c:
            continue
        for m, i in enumerate(near_by):
            for j in near_by[m + 1:]:
                if (box.kind[i], box.kind[j]) in ((a, b), (b, a)):
                    out.append((centre, i, j))
    return np.array(out, np.int64).reshape(-1, 3)


def molecules(box, x0, pairs):
    """Atoms joined by the bonds, and x0 with each molecule in one piece."""
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import breadth_first_order, connected_components
    n = len(box)
    graph = coo_array((np.ones(len(pairs)), tuple(np.asarray(pairs).T)), shape=(n, n)).tocsr()
    count, group = connected_components(graph, directed=False)
    x, members = x0.copy(), []
    for g in np.split(np.argsort(group, kind="stable"), np.cumsum(np.bincount(group))[:-1]):
        order, before = breadth_first_order(graph, g[0], directed=False)
        for i in order[1:]:
            d = x[i] - x[before[i]]
            x[i] -= np.round(d)
        members.append(np.sort(order))
    return members, x


def movers(crowd, doc):
    """What moves, by `moves`, `molecules` and `swap`; molecules are joined up in the box."""
    box, lists, shift, turn = crowd.box, [], [], []
    steps = {}
    for name, v in (doc.get("moves") or {}).items():
        if name not in box.elements:
            raise ValueError(f"moves: '{name}' is not one of {', '.join(box.elements)}")
        steps[box.elements.index(name)] = float(v)
    for i, k in enumerate(box.kind):
        if steps.get(k, 0) > 0:
            lists.append(np.array([i]))
            shift.append(steps[k])
            turn.append(0.0)
    rigid = doc.get("molecules")
    if rigid:
        _known(rigid, {"bonds", "shift", "turn", "spread"}, "molecules")
        if not rigid.get("bonds"):
            raise ValueError("molecules: 'bonds' says what joins their atoms, A-B: longest")
        joined = np.concatenate([near(box, *pairs_of(box, k, "molecules"), 0, float(v))
                                 for k, v in rigid["bonds"].items()])
        groups, crowd.x0 = molecules(box, crowd.x0, joined)
        box.x = crowd.x0.copy()
        step, angle = float(rigid.get("shift", 0)), math.radians(float(rigid.get("turn", 0)))
        for g in groups:
            if len(g) > 1 and (step > 0 or angle > 0) or len(g) == 1 and step > 0:
                lists.append(g)
                shift.append(step)
                turn.append(angle if len(g) > 1 else 0.0)
    swap, share = ((), ()), 0.0
    if doc.get("swap"):
        _known(doc["swap"], {"between", "share"}, "swap")
        a, b = pairs_of(box, "-".join(doc["swap"]["between"]), "swap")
        if a == b or doc.get("bonds") or doc.get("stretch") or rigid:
            raise ValueError("swap: two different elements, and neither bonds nor molecules")
        swap = np.flatnonzero(box.kind == a), np.flatnonzero(box.kind == b)
        share = float(doc["swap"].get("share", 0.1))
    if not lists and not share:
        raise ValueError("nothing moves: give 'moves', an element and its largest step in A")
    return Movers(lists or [np.array([0])], np.array(shift or [0.0]), np.array(turn or [0.0]), swap,
                  share if lists else 1.0)


# What was measured ------------------------------------------------------------------------------
def _span(block):
    """(scale to begin with, its limits or None)."""
    s = block.get("scale", 1.0)
    if isinstance(s, (list, tuple)):
        low, high = (float(v) for v in s)
        if not 0 < low < high:
            raise ValueError("scale: a number, or the least and the greatest it may be")
        return min(max(1.0, low), high), (low, high)
    return float(s), None


def curve(box, block, folder, spread):
    from .pairs import read_pairs
    kind, radiation = block["kind"], block.get("radiation", "neutron")
    path = folder / block["file"]
    x, y, *_ = read_pairs(path)
    known = (x > 1e-6) & np.isfinite(y)
    x, y = x[known], y[known]
    if (np.diff(x) <= 0).any():
        raise ValueError(f"{path}: the first column does not rise")
    keep = np.ones(len(x), bool)
    if block.get("limits"):
        low, high = block["limits"]
        keep &= (x >= low) & (x <= high)
    scale, span = _span(block)
    if kind in ("F", "S"):
        y = bigbox.within_box(x, y, box.reach)      # what is outside the limits has a say in it
        matrix, rest = bigbox.reciprocal(box, x[keep], radiation, spread, kind == "S")
    else:
        keep &= x <= box.reach - (0 if block.get("qmax") else box.step)
        matrix, rest = bigbox.real(box, x[keep], radiation, spread, block.get("qmax"),
                                   float(block.get("qdamp", 0)), kind == "D")
    if keep.sum() < 2:
        raise ValueError(f"{path}: no points within the limits and the box")
    x, y = x[keep], y[keep]
    sigma = np.full(len(x), float(block.get("sigma") or 0.02 * abs(y).max()))
    return Curve(block.get("name", f"{kind} {path.stem}"), x, y, sigma, matrix, rest, scale, span,
                 kind)


def bragg(crowd, refinement, number, name, block, spread):
    """The peaks of a phase in a refined pattern."""
    pat, phase = refinement.patterns[number], next(
        p for p in refinement.phases if p.name == name)
    peaks = refinement.peaks[number, name]
    st, box = phase.structure, crowd.box
    own = pat.phases[name].scale
    refinement._illuminate(pat, phase)
    start = sum(len(p.x) for p in refinement.patterns[:number])
    y = refinement.calculate()[0][start:start + len(pat.x)]
    A, I = refinement.parts[number, name]
    H = peaks.H[:, :3].astype(int)
    q = 4 * np.pi * st.cell.stol(st.group.scattering(peaks.H))
    from .scattering import scattering_factor
    f = np.array([scattering_factor(e, q / (4 * np.pi), st.radiation,
                                    st.waves_at(q / (4 * np.pi))).real
                  for e in box.elements])
    f = f * np.exp(-0.5 * spread[:, None] * q**2) / np.prod(crowd.size)
    ops = st.group.operations
    waves, of, turns, back = [], [], [], []
    for n, h in enumerate(H):
        sums = {}
        for op in ops:
            k, by = tuple((h @ op.R3).tolist()), np.exp(2j * np.pi * (h @ op.v[:3])) / len(ops)
            sign = 1 if k >= (0, 0, 0) else -1
            entry = sums.setdefault(k if sign > 0 else tuple(-v for v in k), [0j, 0j])
            entry[0 if sign > 0 else 1] += by
        for k, (a, b) in sums.items():
            if abs(a) + abs(b) > 1e-9:
                waves.append(k)
                of.append(n)
                turns.append(a)
                back.append(b)
    scale, span = _span(block)
    sigma = pat.sigma * float(block.get("sigma", 1))
    return Bragg(block.get("name", f"Bragg {pat.name}".strip()), pat.x, pat.y, sigma, y - A @ I,
                 A * own, peaks.multiplicity, np.array(waves) * crowd.size, np.array(of),
                 np.array(turns), np.array(back), f, scale, span)


# From a project to its walks --------------------------------------------------------------------
class Reverse:
    """A project of reverse Monte Carlo: `copies` walks from the same start."""

    def __init__(self, doc, folder="."):
        self.doc, self.folder = doc, Path(folder)
        self.refinement, structure = self._structure()
        rng = np.random.default_rng(int(doc.get("seed", 0)))
        self.crowds, self.walks = [], []
        copies, data = int(doc.get("copies", 1)), None
        if copies < 1:
            raise ValueError("copies: at least 1")
        start = doc.get("start") or []
        start = [start] if isinstance(start, str) else list(start)
        if len(start) not in (0, 1, copies):
            raise ValueError(f"start: {len(start)} boxes for {copies} copies")
        for own in rng.spawn(copies):
            crowd = fill(structure, doc.get("box", [1, 1, 1]), float(doc.get("step", 0.02)),
                         doc.get("reach"), own)
            what = movers(crowd, doc)
            bonds, angles = ties(crowd.box, doc)
            if data is None:             # the same for all: it depends on the numbers of atoms
                data = self._data(crowd)
            if start:
                read_box(self.folder / start[len(self.crowds) % len(start)], crowd)
            self.crowds.append(crowd)
            self.walks.append(Walk(crowd.box, data, what, least_distances(crowd.box, doc), bonds,
                                   angles, own))
        self.data = data

    def _structure(self):
        path = self.folder / self.doc["structure"]
        if path.suffix.lower() == ".cif":
            from .cif import convert
            return None, structure_from(convert(path)[0])
        project = Project.load(path)
        if not isinstance(project, PowderProject):
            return None, project.structure
        ref, name = project.refinement(), self.doc.get("phase")
        names = [p.name for p in ref.phases]
        if name is None and len(names) == 1:
            name = names[0]
        if name not in names:
            raise ValueError(f"phase: one of {', '.join(names)}")
        self.phase = name
        ref.calculate()
        return ref, ref.phases[names.index(name)].structure

    def _data(self, crowd):
        box, out = crowd.box, []
        spread = np.zeros(len(box.elements))
        for name, v in ((self.doc.get("molecules") or {}).get("spread") or {}).items():
            spread[box.elements.index(name)] = float(v)
        for k, block in enumerate(self.doc["data"], 1):
            _known(block, SET, f"data {k}")
            kind = block.get("kind")
            if kind == "Bragg":
                if self.refinement is None:
                    raise ValueError("Bragg: 'structure' must be the project of a refined powder "
                                     "pattern")
                number = int(block.get("pattern", 1)) - 1
                if not 0 <= number < len(self.refinement.patterns) or \
                        self.refinement.patterns[number].signed or \
                        (number, self.phase) not in self.refinement.peaks:
                    raise ValueError(f"data {k}: no pattern {number + 1} with {self.phase}")
                out.append(bragg(crowd, self.refinement, number, self.phase, block, spread))
            elif kind in bigbox.KINDS:
                if "file" not in block:
                    raise ValueError(f"data {k}: 'file' is missing")
                out.append(curve(box, block, self.folder, spread))
            else:
                raise ValueError(f"data {k}: kind is one of {', '.join(bigbox.KINDS)} or Bragg")
        return out

    def run(self, tries=None, report=None, steps=20):
        """`tries` moves for each mover, in all copies at the same time."""
        tries = float(self.doc.get("tries", 200) if tries is None else tries)
        many = max(1, int(round(tries * len(self.walks[0].movers.members) / steps)))
        for walk in self.walks:
            walk.fit_scales()
        with ThreadPoolExecutor(len(self.walks)) as pool:
            for step in range(1, steps + 1):
                list(pool.map(lambda w: w.run(many), self.walks))
                for walk in self.walks:
                    walk.reset()         # what rounding has added goes
                if report:
                    report(step, steps, self.walks)

    # What is learnt -------------------------------------------------------------------------------
    def curves(self):
        """For each set of data the mean of the copies, on the scale of the data."""
        out = {}
        for k, d in enumerate(self.walks[0].order):
            each = []
            for w in self.walks:
                plain = d.curve(w.box) if d.kind == "Bragg" else d.curve(
                    w.h.reshape(len(w.box.pairs), -1))
                base = d.background if d.kind == "Bragg" else 0.0
                each.append(base + (plain - base) * w.scale[k] / d.scale)
            out[d.name] = np.mean(each, axis=0)
        return out

    def partials(self):
        """(r, {pair: g(r)}), the mean of the copies."""
        box = self.walks[0].box
        g = np.mean([w.box.partial(w.h.reshape(len(box.pairs), -1)) for w in self.walks], axis=0)
        return box.r, {box.name(p): v for p, v in enumerate(g)}

    def bonds(self):
        """{pair of elements: distances of the bonds of all copies}."""
        out = {}
        for w in self.walks:
            i, j = w.bonds.pairs.T
            r = np.linalg.norm(w.box.between(i, j), axis=1)
            p = w.box.pair[w.box.kind[i], w.box.kind[j]]
            for k in np.unique(p):
                out.setdefault(w.box.name(k), []).append(r[p == k])
        return {k: np.concatenate(v) for k, v in out.items()}

    def angles(self, average=False):
        """{A-B-C: angles at B in degrees} between bonds; with `average` those that the same bonds
        make in the average structure."""
        out = {}
        for w, crowd in zip(self.walks, self.crowds):
            box, n = w.box, len(w.box.elements)
            if average:
                box = Box(box.direct, crowd.x0, box.kind, box.elements, box.step, box.reach)
            for c in range(n):
                for a in range(n):
                    for b in range(a, n):
                        t = corners(box, w.bonds.pairs, a, c, b)
                        if len(t):
                            u, v = box.between(t[:, 0], t[:, 1]), box.between(t[:, 0], t[:, 2])
                            cos = (u * v).sum(1) / np.sqrt((u * u).sum(1) * (v * v).sum(1))
                            name = "-".join(box.elements[k] for k in (a, c, b))
                            out.setdefault(name, []).append(
                                np.degrees(np.arccos(np.clip(cos, -1, 1))))
        return {k: np.concatenate(v) for k, v in out.items()}

    def turns(self):
        """{element: angles in degrees} by which the bonds around an atom, three at least and not
        in one plane, have turned as a whole since the average structure."""
        out = {}
        for w, crowd in zip(self.walks, self.crowds):
            box, around = w.box, {}
            for i, j in np.unique(w.bonds.pairs, axis=0):
                around.setdefault(i, []).append(j)
                around.setdefault(j, []).append(i)
            for centre, others in around.items():
                if len(others) < 3:
                    continue
                d = crowd.x0[others] - crowd.x0[centre]
                a = (d - np.round(d)) @ box.direct
                if np.linalg.svd(a, compute_uv=False)[2] < 0.2:
                    continue
                u, _, vt = np.linalg.svd(a.T @ box.between(centre, np.array(others)))
                cos = (np.trace(u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt) - 1) / 2
                out.setdefault(box.elements[box.kind[centre]], []).append(
                    math.degrees(math.acos(np.clip(cos, -1, 1))))
        return {k: np.array(v) for k, v in out.items()}

    def folded(self):
        """For each atom of the asymmetric unit (label, atoms of the box, its mean place, U_iso):
        what the box looks like on average, seen by the operations of the group. A move of the
        whole box is taken out."""
        out = []
        structure = self.crowds[0].structure
        D = structure.cell.direct
        for s, atom in enumerate(structure.atoms):
            back = []
            for crowd in self.crowds:
                moved = crowd.box.x - crowd.x0
                moved = (moved - moved.mean(0)) * crowd.size
                for k, (site, op) in enumerate(crowd.images):
                    if site == s:
                        back.append(moved[crowd.image == k] @ np.linalg.inv(op.R3).T)
            back = np.concatenate(back) if back else np.zeros((0, 3))
            if not len(back):
                continue
            # an atom on a special place has more than one operation that brings it there
            stay = [op.R3 for op in structure.group.operations if _stays(structure, atom.x, op)]
            shift = np.mean([R @ back.mean(0) for R in stay], axis=0)
            spread = (((back - shift) @ D) ** 2).sum(1).mean() / 3
            out.append((atom.label, len(back), atom.x + shift, spread))
        return out


def _stays(structure, x, op):
    d = op.R3 @ x + op.v[:3] - x
    return np.linalg.norm((d - np.round(d)) @ structure.cell.direct) < structure.SITE_TOLERANCE


# Files ----------------------------------------------------------------------------------------
def write_box(path, crowd, title="box"):
    """The box as RMCProfile writes it (.rmc6f)."""
    box = crowd.box
    n = np.bincount(box.kind, minlength=len(box.elements))
    lengths = np.linalg.norm(box.direct, axis=1)
    u = box.direct / lengths[:, None]
    angles = np.degrees(np.arccos([u[1] @ u[2], u[0] @ u[2], u[0] @ u[1]]))
    lines = ["(Version 6f format configuration file)", "Metadata title: " + title,
             "Number of types of atoms:   " + str(len(n)),
             "Atom types present:         " + " ".join(box.elements),
             "Number of each atom type:   " + " ".join(map(str, n)),
             f"Number of atoms:            {len(box)}",
             f"Number density (Ang^-3):    {len(box) / box.volume:.6f}",
             "Supercell dimensions:       " + " ".join(map(str, crowd.size)),
             "Cell (Ang/deg): " + " ".join(f"{v:.6f}" for v in (*lengths, *angles)),
             "Lattice vectors (Ang):"]
    lines += ["  " + " ".join(f"{v:14.6f}" for v in row) for row in box.direct]
    lines.append("Atoms:")
    cells = np.floor(crowd.x0 * crowd.size + 1e-6).astype(int) % crowd.size
    for i in range(len(box)):
        x = box.x[i] % 1.0
        lines.append(f"{i + 1:7d} {box.elements[box.kind[i]]:<4s} [1] " + " ".join(
            f"{v:.9f}" for v in x) + f" {crowd.image[i] + 1} " + " ".join(map(str, cells[i])))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_box(path, crowd):
    """Put the atoms where such a file has them, each at the image nearest to its start."""
    rows, on = [], False
    for ln in Path(path).read_text(encoding="latin-1").splitlines():
        words = ln.split()
        if on and len(words) >= 5:
            rest = [w for w in words[2:] if not w.startswith("[")]
            rows.append((words[1], [float(v) for v in rest[:3]]))
        on = on or ln.strip().lower().startswith("atoms:")
    box = crowd.box
    if len(rows) != len(box):
        raise ValueError(f"{path}: {len(rows)} atoms, but the box has {len(box)}")
    wrong = [e for (e, _), k in zip(rows, box.kind) if e != box.elements[k]]
    if wrong:
        raise ValueError(f"{path}: its atoms are not in the order of this box; only a file that "
                         "was written for the same structure and box can be the start")
    x = np.array([v for _, v in rows])
    box.x[:] = x - np.round(x - crowd.x0)


def write_cif(path, crowd, folded=False):
    """The box as a crystal without symmetry: whole, or all its atoms in one cell."""
    import gemmi
    box, small = crowd.box, gemmi.SmallStructure()
    many = crowd.size if folded else np.ones(3)
    direct = box.direct / many[:, None]
    lengths = np.linalg.norm(direct, axis=1)
    u = direct / lengths[:, None]
    small.cell = gemmi.UnitCell(*lengths, *np.degrees(np.arccos(
        [u[1] @ u[2], u[0] @ u[2], u[0] @ u[1]])))
    small.spacegroup_hm = "P 1"
    count = np.zeros(len(box.elements), int)
    for k, x in zip(box.kind, box.x * many % 1.0):
        count[k] += 1
        site = gemmi.SmallStructure.Site()
        site.label = f"{box.elements[k]}{count[k]}"
        site.type_symbol = box.elements[k]
        site.element = gemmi.Element(re.match(r"[A-Za-z]{1,2}", box.elements[k]).group(0))
        site.fract, site.occ = gemmi.Fractional(*x), 1.0 / np.prod(many)
        small.add_site(site)
    small.make_cif_block().write_file(str(path))
