"""Restraints: extra observations about distances, angles, planes, displacement and occupancy.

Each says that a quantity should have a value, or that several should be equal, with a standard
uncertainty. In the least squares it is an observation whose weight is 1/esd^2 on the scale of the
data's own misfit (the goodness of fit), as in SHELXL.

In a modulated structure a distance or an angle is restrained at every t: its deviations at a
number of points along t share the weight of one observation. Displacement parameters are
restrained by their average.
"""
from __future__ import annotations

import csv
from fnmatch import fnmatchcase
import io
import itertools

import numpy as np

KINDS = {"distance": (2, 0.02), "apart": (2, 0.02), "bump": (None, 0.02), "angle": (3, 2.0),
         "torsion": (4, 5.0), "chiral": (4, 0.1), "planar": (None, 0.02),
         "similar_U": (None, 0.04), "rigid_bond": (None, 0.01),
         "isotropic_U": (None, 0.1), "sum": (None, 0.01),
         "waves": (None, 0.02)}                         # atoms, usual esd
WAVES = {"line": "the moment of each atom stays on a line of its own",
         "collinear": "the moments of all these atoms have one direction",
         "circle": "the moment of each atom goes round a circle",
         "coplanar": "the moments of all these atoms lie in one plane"}
KEYS = {*KINDS, "esd", "atoms", "within", "shear", "value", "ratio"}
CONTACT, POLAR = 0.5, 0.9            # Angstrom: `bump` lets atoms come nearer than their van der
                                     # Waals radii by this, and by this where there may be a
                                     # hydrogen bond
MARGIN = 0.7                         # as far beyond that, `bump` watches the atoms
STEPS = 24                                            # points along t


def _distance(P):
    return np.linalg.norm(P[:, 1] - P[:, 0], axis=1)


def _angle(P):
    u, v = P[:, 0] - P[:, 1], P[:, 2] - P[:, 1]
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1)))


def _torsion(P):
    a, b, c = (P[:, k + 1] - P[:, k] for k in range(3))
    m, n = np.cross(a, b), np.cross(b, c)
    return np.degrees(np.arctan2((np.cross(m, n) * b).sum(1) / np.linalg.norm(b, axis=1),
                                 (m * n).sum(1)))


def _chiral(P):
    """Volume (A^3) that the vectors from the first point to the others span, by their order
    positive or negative."""
    a, b, c = (P[:, k] - P[:, 0] for k in (1, 2, 3))
    return (a * np.cross(b, c)).sum(1)


def _planes(P):
    """Distances of the points from their best plane, (t, points)."""
    away = P - P.mean(1, keepdims=True)
    normal = np.linalg.svd(away, full_matrices=False)[2][:, 2]
    k = np.argmax(abs(normal), axis=1)[:, None]       # one sign for all t
    normal = normal * np.sign(np.take_along_axis(normal, k, axis=1))
    return np.einsum("tpa,ta->tp", away, normal)


FUNCTION = {"distance": _distance, "apart": _distance, "angle": _angle, "torsion": _torsion,
            "chiral": _chiral}


class Restraints:
    """Evaluates `structure.restraints`, a list of blocks such as

        {distance: 1.53, esd: 0.02, atoms: [[C1, C2], [C2, "C3 3_655"]]}
        {distance: equal, atoms: [[C1, C2], [C3, C4]]}      likewise angle, torsion
        {distance: equal, ratio: [1, 1.63], atoms: [[P1, F1], [F1, F2]]}
        {apart: 2.8, esd: 0.02, atoms: [[C1, O7]]}          no nearer than that
        {bump: ["*"], esd: 0.02}                             the same for all that are not bonded
        {chiral: 2.5, esd: 0.1, atoms: [[C2, N1, C1, C3]]}
        {planar: [C1, C2, C3, C4], esd: 0.02}
        {similar_U: [C*, N1], esd: 0.04, within: 2.0}
        {similar_U: pairs, atoms: [[C1, C21], [C2, C22]]}
        {rigid_bond: [C*], esd: 0.01}
        {isotropic_U: [O1], esd: 0.1}
        {sum: {Fe.occ: 1, Co.occ: 1}, value: 1, esd: 0.001}
        {waves: [circle, coplanar], atoms: [Fe*], esd: 0.02}   of the moments; WAVES has them all
    """

    def __init__(self, structure):
        self.structure = structure
        self.names = structure.names
        self.items = [self._read(dict(block)) for block in structure.restraints]

    def _read(self, block):
        from .riding import parse_atom
        kinds = [k for k in KINDS if k in block]
        if len(kinds) != 1:
            raise ValueError(f"a restraint is one of {', '.join(KINDS)}; this has {sorted(block)}")
        kind, (count, usual) = kinds[0], KINDS[kinds[0]]
        st, extra, what, esd = self.structure, {}, block.pop(kind), block.pop("esd", None) or usual
        if isinstance(esd, list):                     # one for each of the groups
            if not count or len(esd) != len(block.get("atoms") or []):
                raise ValueError(f"{kind}: one esd, or as many as there are groups of atoms")
            extra["esds"], esd = np.array(esd, float), esd[0]
        esd = float(esd)
        if not (esd > 0 and np.all(extra.get("esds", 1) > 0)):
            raise ValueError(f"{kind}: the esd must be positive")
        if count:
            groups = block.pop("atoms", None) or []
            if not groups or any(not isinstance(g, (list, tuple)) or len(g) != count
                                 for g in groups):
                raise ValueError(f"{kind}: 'atoms' must be a list of groups of {count}")
            if what != "equal":
                what = float(what)
            elif len(groups) < 2:
                raise ValueError(f"{kind}: equal needs more than one")
            atoms = [[parse_atom(st, a) for a in g] for g in groups]
            extra["labels"] = ["-".join(map(str, g)) for g in groups]
            ratio = block.pop("ratio", None)
            if ratio is not None:
                if what != "equal" or kind != "distance" or len(ratio) != len(groups) \
                        or min(ratio) <= 0:
                    raise ValueError("'ratio' belongs to `distance: equal`: for each pair how long "
                                     "it is against the others")
                extra["ratio"] = np.array(ratio, float)
            if kind == "apart" and what == "equal":
                raise ValueError("apart: needs a distance")
        elif kind == "planar":
            if len(what) < 4:
                raise ValueError("planar: three atoms always lie in a plane")
            atoms, extra["labels"] = [parse_atom(st, a) for a in what], [" ".join(map(str, what))]
        elif kind == "waves":
            what = [what] if isinstance(what, str) else list(what or [])
            wrong = [w for w in what if w not in WAVES]
            if wrong or not what:
                raise ValueError(f"waves: {', '.join(WAVES)}, or several of them"
                                 + (f"; not '{wrong[0]}'" if wrong else ""))
            chosen, atoms = block.pop("atoms", None) or ["*"], []
            for pattern in [chosen] if isinstance(chosen, str) else chosen:
                hits = [i for i, a in enumerate(st.atoms) if fnmatchcase(a.label, str(pattern))
                        and (len(a.moment_mod) if {*what} & {"line", "circle"} else a.magnetic)]
                if not hits:
                    raise ValueError(f"waves: '{pattern}' matches no atom with a "
                                     + "modulated " * bool({*what} & {"line", "circle"}) + "moment")
                atoms += [i for i in hits if i not in atoms]
            if st.subsystems:
                raise ValueError("waves: not for a composite")
            return self._closed(kind, block, {"kind": kind, "target": what, "esd": esd,
                                              "atoms": atoms})
        elif kind == "sum":
            unknown = set(what) - set(self.names)
            if unknown:
                raise ValueError(f"sum: no parameter '{sorted(unknown)[0]}'")
            if "value" not in block:
                raise ValueError("sum: needs a 'value'")
            atoms, extra["value"] = what, float(block.pop("value"))
        elif kind == "similar_U" and what == "pairs":
            atoms = [tuple(parse_atom(st, a)[0] for a in g) for g in block.pop("atoms", None) or []]
            if not atoms or any(len(g) != 2 for g in atoms):
                raise ValueError("similar_U: 'atoms' must be a list of pairs")
            extra["shear"] = False
        else:
            chosen = []
            for pattern in [what] if isinstance(what, str) else what:
                hits = [i for i, a in enumerate(st.atoms) if fnmatchcase(a.label, pattern)
                        and (a.element not in ("H", "D") or "*" not in pattern)]
                if not hits:
                    raise ValueError(f"{kind}: '{pattern}' matches no atom")
                chosen += [i for i in hits if i not in chosen]
            if kind == "bump":
                if block:
                    raise ValueError(f"bump: '{sorted(block)[0]}' does not belong here")
                return {"kind": kind, "target": None, "esd": esd, "atoms": Contacts(st, chosen)}
            atoms = [(i,) for i in chosen if not st.atoms[i].isotropic] \
                if kind == "isotropic_U" else self._pairs(kind, chosen, block)
            if not atoms:
                raise ValueError(f"{kind}: nothing to restrain among {what}")
            extra["shear"] = bool(block.pop("shear", False)) if kind == "rigid_bond" else False
        if kind != "sum":
            for group in [atoms] if kind == "planar" else atoms:
                st.alone([a[0] if isinstance(a, tuple) else a for a in group], kind)
        return self._closed(kind, block, {"kind": kind, "target": what, "esd": esd,
                                          "atoms": atoms, **extra})

    @staticmethod
    def _closed(kind, block, item):
        if block:
            raise ValueError(f"{kind}: '{sorted(block)[0]}' does not belong here")
        return item

    def _pairs(self, kind, chosen, block):
        """Atoms closer than `within`, or bonded to each other or to a common third atom."""
        from .geometry import Bonding
        st = self.structure
        atoms = [st.atoms[i] for i in chosen]
        x = np.array([a.x @ st.frame(a).cell.direct for a in atoms])
        away = np.linalg.norm(x[:, None] - x[None], axis=2)
        if kind == "similar_U":
            near = away < float(block.pop("within", None) or 2.0)
        else:
            table = Bonding(st)
            r = table.radii[chosen]
            bonded = (away < r[:, None] + r[None] + 0.5) & (away > 0.6)
            for a, b in zip(*np.nonzero(bonded)):
                bonded[a, b] = atoms[a].meets(atoms[b]) \
                    and not table.named("cut", chosen[a], chosen[b])
            for a, i in enumerate(chosen):
                for j, places in table.ends("join", i):
                    if j in chosen and np.allclose(places[0], st.atoms[j].x):
                        bonded[a, chosen.index(j)] = True
            shared = bonded.astype(int) @ bonded.astype(int) > 0
            near = bonded | shared
        return [(i, j) for (a, i), (b, j) in itertools.combinations(enumerate(chosen), 2)
                if near[a, b] and atoms[a].subsystem == atoms[b].subsystem]

    # Values ---------------------------------------------------------------------------
    def evaluate(self):
        """(residuals target - value, esds, derivatives of the value by the cell, q and the
        parameters, share of an observation that each row counts for)."""
        from .geometry import Geometry
        self.geometry = Geometry(self.structure, steps=STEPS)
        self.found, parts = [], []
        for item in self.items:
            kind, target = item["kind"], item["target"]
            if kind in FUNCTION:
                rows = self._geometric(item, FUNCTION[kind], target, kind == "torsion")
            elif kind == "bump":
                rows = []
                for limit, *pair in item["atoms"].near:
                    label = "-".join(self.structure.atoms[i].label for i, *_ in pair)
                    rows += self._geometric({**item, "atoms": [pair], "labels": [label]},
                                            _distance, limit, False)
            elif kind == "planar":
                points, J, here = self._points(item["atoms"])
                value, D = self._differentiate(_planes, points[here], J[here])
                rows = [(-value.T.ravel(), np.moveaxis(D, 1, 0).reshape(-1, D.shape[2]),
                         1 / len(value))]
                self.found.append((f"planar {item['labels'][0]}: rms deviation", 0.0,
                                   float(np.sqrt((value**2).mean())), item["esd"]))
            elif kind == "waves":
                rows = self._waves(item)
            elif kind == "sum":
                index = [self.names.index(n) for n in item["atoms"]]
                c = np.array(list(item["atoms"].values()), float)
                J = np.zeros((1, self.structure.lead + len(self.names)))
                J[0, self.structure.lead + np.array(index)] = c
                value = float(c @ self.structure.get()[index])
                rows = [(np.array([item["value"] - value]), J, 1.0)]
                self.found.append((f"sum {' '.join(item['atoms'])}", item["value"], value,
                                   item["esd"]))
            else:
                rows = [self._thermal(item, pair) for pair in item["atoms"]]
            for delta, J, share in rows:
                parts.append((delta, np.full(len(delta), item["esd"]), J,
                              np.full(len(delta), share)))
        if not parts:                                 # `bump`, and nothing is too near
            return np.zeros(0), np.zeros(0), \
                np.zeros((0, self.structure.lead + len(self.names))), np.zeros(0)
        return tuple(np.concatenate(v) for v in zip(*parts))

    def report(self):
        """(what, target, value, esd) of every restraint, as evaluated last."""
        self.evaluate()
        return self.found

    def _waves(self, item):
        """The mean moments and the sines and cosines of the waves are vectors in a line or a
        plane; those of one wave can make a circle. What sticks out of the best line or plane is
        the residual, in Bohr magnetons."""
        st, rows = self.structure, []
        unit = st.cell.direct / st.cell.lengths[:, None]
        turns = {tuple(np.round(op.R3 * np.linalg.det(op.R3)).astype(int).ravel())
                 for op in st.group.operations}
        turns = [st.cell.direct.T @ np.reshape(R, (3, 3)) @ np.linalg.inv(st.cell.direct.T)
                 for R in sorted(turns)]
        vectors, slopes = [], []
        for i in item["atoms"]:
            atom, first = st.atoms[i], len(vectors)
            if atom.moment.any():
                J = np.zeros((3, st.lead + len(self.names)))
                for x, along in zip("xyz", unit):
                    J[:, st.lead + self.names.index(f"{atom.label}.m{x}")] = along
                vectors.append(atom.moment @ unit)
                slopes.append(J)
            for n, wave in enumerate(atom.moment_mod, 1):
                for part, v in zip("sc", wave):
                    J = np.zeros((3, st.lead + len(self.names)))
                    for x, along in zip("xyz", unit):
                        J[:, st.lead + self.names.index(f"{atom.label}.m{x}{part}{n}")] = along
                    vectors.append(v @ unit)
                    slopes.append(J)
                if "circle" in item["target"]:
                    (S, C), (dS, dC) = vectors[-2:], slopes[-2:]
                    size = np.sqrt(S @ S + C @ C) + 1e-6
                    value = np.array([S @ S - C @ C, 2 * S @ C]) / (2 * size)
                    D = np.array([S @ dS - C @ dC, S @ dC + C @ dS]) / size \
                        - np.outer(value, S @ dS + C @ dC) / size**2
                    rows.append((-value, D, 1.0))
                    self._tell(item, f"circle {atom.label}", value)
            if "line" in item["target"]:
                rows.append(self._flat(vectors[first:], slopes[first:], [np.eye(3)], 1))
                self._tell(item, f"line {atom.label}", rows[-1][0])
        for kind, size in ("collinear", 1), ("coplanar", 2):
            if kind in item["target"] and len(vectors) >= size:
                rows.append(self._flat(vectors, slopes, turns, size))
                self._tell(item, kind, rows[-1][0])
        return rows

    def _tell(self, item, what, residual):
        self.found.append((f"waves {what}: off by", 0.0, float(abs(residual).max()),
                           item["esd"]))

    @staticmethod
    def _flat(vectors, slopes, turns, size):
        """How far the vectors and their images are from one line (`size` 1) or plane (2)."""
        m = len(vectors)
        v = np.concatenate([np.array(vectors) @ Q.T for Q in turns])
        D = np.concatenate([np.einsum("yx,vxp->vyp", Q, np.array(slopes)) for Q in turns])
        spread, axes = np.linalg.eigh(v.T @ v)
        axes = axes.T[::-1]                              # the widest first
        spread = spread[::-1]
        along, moved = v @ axes.T, np.einsum("yx,vxp->vyp", axes, D)
        value, J = along[:, size:], moved[:, size:].copy()
        for a in range(size):                            # the line or plane turns with them
            for k in range(size, 3):
                gap = spread[a] - spread[k]
                if gap > 1e-9 * spread[0]:
                    turn = (along[:, k] @ moved[:, a] + along[:, a] @ moved[:, k]) / gap
                    J[:, k - size] -= along[:, a, None] * turn
        fewer = 2 * (m - 1) if size == 1 else m - 2      # parameters that this leaves out
        return -value.ravel(), J.reshape(value.size, -1), fewer / value.size

    def _points(self, atoms):
        """Positions (t, atoms, 3), their derivatives, and where along t all atoms exist."""
        from .geometry import Image
        out, slopes, here = [], [], True
        if len({self.structure.atoms[i].subsystem for i, *_ in atoms}) > 1:
            raise ValueError("a restraint joins atoms of different subsystems, which do not stay "
                             "at one distance")
        for i, op, n in atoms:
            key = self.geometry.__dict__.setdefault("named", {})
            image = key.setdefault((i, op), Image(i, op, None, None))
            P, J, there = self.geometry.position(
                image, n, self.structure.atoms[i].subsystem if self.structure.subsystems else None)
            full = np.zeros((*P.shape, self.structure.lead + len(self.names)))
            full[..., self.geometry.columns[i]] = J
            out.append(P)
            slopes.append(full)
            here = here & there
        if not here.any():
            raise ValueError("a restraint joins atoms that never exist together")
        return np.stack(out, axis=1), np.stack(slopes, axis=1), here

    @staticmethod
    def _differentiate(f, points, J, period=None):
        """f(points) and its derivatives by the parameters; f's own are numerical."""
        h, value = 1e-5, f(points)
        out = np.zeros((*value.shape, J.shape[-1]))
        for a in range(points.shape[1]):
            for k in range(3):
                e = np.zeros(points.shape[1:])
                e[a, k] = h
                slope = f(points + e) - f(points - e)
                if period:
                    slope -= period * np.round(slope / period)
                slope = slope / (2 * h)
                out += slope[..., None] * (J[:, a, k] if value.ndim == 1 else J[:, None, a, k])
        return value, out

    def _geometric(self, item, f, target, periodic):
        values, slopes = [], []
        for atoms in item["atoms"]:
            points, J, here = self._points(atoms)
            v, D = self._differentiate(f, points[here], J[here], 360 if periodic else None)
            if periodic:                              # all on one branch
                centre = target if target != "equal" else (values[0] if values else v)[0]
                v = v - 360 * np.round((v - centre) / 360)
            values.append(v)
            slopes.append(D)
        means = [float(v.mean()) for v in values]
        esds = item.get("esds", np.full(len(values), item["esd"]))
        targets, middle = [target] * len(values), np.zeros(slopes[0].shape[1])
        ratio = item.get("ratio", np.ones(len(values)))
        if target == "equal":                         # to the best common value, over t
            share = ratio / esds**2 / (ratio**2 / esds**2).sum()
            targets = ratio * float(share @ means)
            middle = share @ np.array([D.mean(0) for D in slopes])
        else:
            ratio = np.zeros(len(values))
        out = []
        for label, value, goal, v, D, r, esd in zip(item["labels"], means, targets, values, slopes,
                                                    ratio, esds):
            away, D, share = goal - v, D - r * middle, (item["esd"] / esd) ** 2 / len(v)
            if item["kind"] in ("apart", "bump"):     # one that is far enough is left alone
                away, D = np.maximum(away, 0), D * (v < goal)[:, None]
                share *= away.any()
            if share or item["kind"] == "apart":
                self.found.append((f"{item['kind']} {label}", float(goal), value, float(esd)))
            out.append((away, D, share))
        return out

    def _cartesian_u(self, i):
        """The Cartesian U tensor (3, 3) of atom i and its derivatives by the parameters."""
        from .structure import U_INDEX, u_matrix
        st = self.structure
        atom, J = st.atoms[i], np.zeros((3, 3, self.structure.lead + len(self.names)))
        start = self.geometry.columns[i][self.structure.lead] + 4
        if atom.isotropic:
            J[..., start] = np.eye(3)
            return atom.U[0] * np.eye(3), J
        cell = st.frame(atom).cell
        A, U = cell.direct.T * cell.reciprocal_lengths, u_matrix(atom.U)
        for k, (a, b) in enumerate(U_INDEX):
            e = np.zeros((3, 3))
            e[a, b] = e[b, a] = 1
            J[..., start + k] = A @ e @ A.T
        for k, slope in enumerate(np.moveaxis(self._slopes(atom)[0], -1, 0)):
            half = slope @ U @ A.T
            J[..., k] = half + half.T
        return A @ U @ A.T, J

    def _slopes(self, atom):
        """Derivatives by the cell and q, along the last axis, of the matrix that takes the U of
        `atom` to Cartesian axes and of the one that does so with coordinates."""
        kept = self.geometry.__dict__.setdefault("axes", {})
        if atom.subsystem not in kept:
            kept[atom.subsystem] = [self.structure.basis_slopes(atom, f, (1e-5, 1e-6)) for f in (
                lambda cell, q: cell.direct.T * cell.reciprocal_lengths,
                lambda cell, q: cell.direct)]
        return kept[atom.subsystem]

    def _thermal(self, item, pair):
        kind, label = item["kind"], "-".join(self.structure.atoms[i].label for i in pair)
        U, J = self._cartesian_u(pair[0])
        if kind == "isotropic_U":
            mean = np.trace(J) / 3
            U = U - np.trace(U) / 3 * np.eye(3)
            J = J - np.eye(3)[..., None] * mean
        else:
            U2, J2 = self._cartesian_u(pair[1])
            U, J = U - U2, J - J2
        if kind == "rigid_bond":
            atom = self.structure.atoms[pair[0]]
            cell, x = self.structure.frame(atom).cell, [self.structure.atoms[i].x for i in pair]
            bond = (x[1] - x[0]) @ cell.direct
            axes = np.linalg.svd(bond[None])[2]       # the bond, and two directions across
            n = 3 if item["shear"] else 1
            value = axes[:n] @ U @ axes[0]
            slope = np.einsum("ka,abp,b->kp", axes[:n], J, axes[0])
            turn = np.zeros((3, J.shape[2]))          # how the bond moves
            for i, sign in zip(pair, (-1, 1)):
                at = self.geometry.columns[i][self.structure.lead] + 1
                turn[:, at:at + 3] += sign * cell.direct.T
            for k, D in enumerate(np.moveaxis(self._slopes(atom)[1], -1, 0)):
                turn[:, k] = (x[1] - x[0]) @ D
            turn = axes[1:] @ turn / (bond @ axes[0])
            along = axes @ U @ axes.T
            slope[0] += 2 * along[0, 1:] @ turn
            if n == 3:
                slope[1:] += along[1:, 1:] @ turn - along[0, 0] * turn
        elif all(self.structure.atoms[i].isotropic for i in pair):
            value, slope = U[:1, 0], J[:1, 0]
        else:                                         # six components, the mixed ones twice
            from .structure import U_INDEX
            a, b = np.array(U_INDEX).T
            twice = np.where(a == b, 1, np.sqrt(2))
            value, slope = U[a, b] * twice, J[a, b] * twice[:, None]
        self.found.append((f"{kind} {label}: difference", 0.0, float(np.sqrt((value**2).sum())),
                           item["esd"]))
        return -value, slope, 1.0


class Contacts:
    """The pairs of atoms that are not joined by three bonds or fewer and come too near.

    How near they may come is reckoned from the van der Waals radii (Bondi; Alvarez), less CONTACT
    or, for two of N, O, F and Cl and for a hydrogen beside one of these, less POLAR. Metals and
    atoms that are not there together (`part`, occupancies below 1.1 together) are left out."""

    def __init__(self, structure, chosen):
        from .geometry import Geometry, element, images
        if structure.group.modulated or structure.subsystems:
            raise ValueError("bump: only for ordinary structures; name the pairs with 'apart'")
        self.structure = st = structure
        kinds = [element(a) for a in st.atoms]
        self.radii = np.array([e.vdw_r for e in kinds])
        polar = np.array([e.name in ("N", "O", "F", "Cl") for e in kinds])
        light = np.array([e.name in ("H", "D") for e in kinds])
        self.less = np.where((polar[:, None] & (polar | light)) | (light[:, None] & polar), POLAR,
                             CONTACT)
        self.chosen = [i for i in chosen if not kinds[i].is_metal]
        self.images = images(st)
        self.of = np.array([m.atom for m in self.images])
        geometry, ops = Geometry(st), st.group.operations
        self.bonds = [[(b.image.atom, ops[b.image.op].R3, ops[b.image.op].v[:3] + b.n)
                       for b in geometry.neighbours(i)] for i in range(len(st.atoms))]
        self.near = self._near()                      # always the same ones, for the least squares

    def _joined(self, i):
        """[(atom, place)] of atom i and what three bonds or fewer join to it."""
        out, last = [], [(i, np.eye(3), np.zeros(3))]
        for _ in range(4):
            out += [(j, R @ self.structure.atoms[j].x + v) for j, R, v in last]
            last = [(k, R @ S, R @ w + v) for j, R, v in last for k, S, w in self.bonds[j]]
        return out

    def _near(self):
        """[(least distance, atom, atom)], each atom as (number, operation, cells), of the pairs
        that are too near or could come to be."""
        from .geometry import translations
        st, out = self.structure, []
        ops, steps = st.group.operations, translations(st.cell, 0.1)
        x = np.array([ops[m.op].R3 @ st.atoms[m.atom].x + ops[m.op].v[:3] for m in self.images])
        for i in self.chosen:
            atom, limit = st.atoms[i], self.radii[i] + self.radii[self.of] - self.less[i][self.of]
            d = x - atom.x
            cells = -np.round(d)[:, None] + steps
            away = np.linalg.norm((d[:, None] + cells) @ st.cell.direct, axis=2)
            near = np.argwhere((away < limit[:, None] + MARGIN) & (away > 1e-3))
            joined = self._joined(i) if len(near) else ()
            for k, m in near:
                image, n = self.images[k], cells[k, m]
                j, home = image.atom, image.op == 0 and not cells[k, m].any()
                other = st.atoms[j]
                if j not in self.chosen or home and j < i:
                    continue
                if not atom.meets(other) or not home and min(atom.part, other.part) < 0 \
                        or atom.occ + other.occ < 1.1:
                    continue
                if any(a == j and np.linalg.norm((x[k] + n - p) @ st.cell.direct) < 0.05
                       for a, p in joined):
                    continue
                out.append((float(limit[k]), (i, 0, np.zeros(3, int)), (j, image.op, n.astype(int))))
        return out


def from_mogul(text, structure):
    """Restraints from the table (.csv) of the CSD's program Mogul: each bond and angle that it
    found among known structures, with their mean and standard deviation; and what was left out."""
    table = csv.reader(io.StringIO(text))
    head = next((row for row in table if {"Type", "Fragment", "Mean"} <= {v.strip() for v in row}),
                None)
    if head is None:
        raise ValueError("no line with the columns Type, Fragment and Mean: not a table of Mogul")
    head = [v.strip() for v in head]
    labels, groups, out = {a.label for a in structure.atoms}, {}, []
    for row in table:
        row = dict(zip(head, map(str.strip, row)))
        what, atoms = row.get("Type", "").lower(), row.get("Fragment", "").split()
        kind = {"bond": "distance", "angle": "angle"}.get(what)
        if not atoms:
            continue
        name = f"{what} {' '.join(atoms)}"
        try:
            mean, esd = float(row["Mean"]), float(row["Std. dev."])
        except (KeyError, ValueError):
            mean = esd = 0.0
        if kind is None:
            out.append(f"{name}: only bonds and angles are taken")
        elif not esd > 0 or not mean > 0:
            out.append(f"{name}: no mean and standard deviation "
                       f"({row.get('Classification') or 'no hits'})")
        elif set(atoms) - labels:
            out.append(f"{name}: the structure has no atom {sorted(set(atoms) - labels)[0]}")
        elif len(atoms) != KINDS[kind][0]:
            out.append(f"{name}: {KINDS[kind][0]} atoms were expected")
        else:
            now = FUNCTION[kind](np.array([[a.x @ structure.frame(a).cell.direct for n in atoms
                                            for a in structure.atoms if a.label == n]]))[0]
            if abs(now - mean) > (0.5 if kind == "distance" else 30):
                out.append(f"{name}: {now:.3f} between the atoms as listed in the project, not "
                           f"{mean:.3f}; one may have to be moved by symmetry")
            else:
                groups.setdefault((kind, mean, esd), []).append(atoms)
    return [{kind: mean, "esd": esd, "atoms": atoms}
            for (kind, mean, esd), atoms in groups.items()], out
