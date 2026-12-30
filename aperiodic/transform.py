"""Another cell, origin or modulation vector for a structure, and its subgroups.

The new axes are (a', b', c') = (a, b, c) P and the new origin lies at p, so x' = P^-1 (x - p).
The modulation functions stay what they are. Their vectors in the new axes are q P, and may be
replaced by q' = q P + N; then x4' = x4 + N.x', and every wave turns by N.x of its atom. In
superspace this is one matrix, with which the operations are conjugated. The translations that the
old lattice has and the new one lacks become centring operations, so a larger cell alone is only
another description of the same crystal. Operations that do not take the new lattice to itself are
lost, and those outside the chosen subgroup are left out; the atoms that they made equal are then
written one by one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product

import numpy as np

from .anharmonic import turned
from .cell import Cell
from .data import full_law
from .equations import Equation
from .project import FREE, TIES, _rounded, _updated_atoms, structure_from
from .riding import atom_name, parse_atom
from .structure import Atom, Structure, _shift_harmonics, _Vector, u_matrix, u_vector
from .symmetry import Operation, SuperspaceGroup, parse_operation

CODE = re.compile(r"\S+ \d+_\d{3}")
LARGEST = 96                             # operations of a group whose subgroups are listed
SAME = ("occ", "Uiso", "delta")          # parameters that no change of axes touches


def parse_axes(text):
    """'a-b,a+b,2c' -> the matrix with the new axes in its columns."""
    parts = str(text).replace(" ", "").split(",")
    if len(parts) != 3:
        raise ValueError(f"axes '{text}': expected three, such as a-b,a+b,c")
    out = np.zeros((3, 3))
    term = re.compile(r"([+-]?)(\d+(?:/\d+|\.\d+)?)?\*?([abc])")
    for j, part in enumerate(parts):
        at = 0
        while at < len(part):
            m = term.match(part, at)
            if not m or at and not m.group(1):
                raise ValueError(f"axes '{text}': cannot read '{part}'")
            out["abc".index(m.group(3)), j] += (-1 if m.group(1) == "-" else 1) * \
                float(Fraction(m.group(2) or 1))
            at = m.end()
    if not np.linalg.det(out) > 1e-6:
        raise ValueError(f"axes '{text}': they must be independent and right-handed")
    return out


def axes_name(P):
    """The text that `parse_axes` reads."""
    out = []
    for column in P.T:
        text = ""
        for value, name in zip(column, "abc"):
            f = Fraction(float(value)).limit_denominator(48)
            if f:
                text += ("-" if f < 0 else "+" if text else "") + \
                    (str(abs(f)) if abs(f) != 1 else "") + name
        out.append(text)
    return ",".join(out)


@dataclass
class Setting:
    """The change of axes for one group: P, the origin (with x4 ... if given) and N."""
    group: SuperspaceGroup
    P: np.ndarray = field(default_factory=lambda: np.eye(3))
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: np.ndarray | None = None

    def __post_init__(self):
        group, d = self.group, self.group.d
        self.P = np.asarray(self.P, float)
        origin = np.ravel(np.asarray(self.origin, float))
        if len(origin) not in (3, 3 + d) or len(origin) > 3 and not group.modulated:
            raise ValueError("the origin has three numbers, and one more for each x4 ...")
        self.origin = np.pad(origin, (0, 3 + d - len(origin)))
        self.inverse = np.linalg.inv(self.P)
        shifts = np.array([self._translation(j) for j in range(3)]).T        # d rows
        vectors = group.vectors @ self.P
        self.N = 0.0 - np.round((shifts + 0.5 - 1e-9) % 1.0 - 0.5 + 1e-9, 9)
        if self.q is not None:
            if not group.modulated:
                raise ValueError("the structure has no modulation vector")
            wanted = np.reshape(np.asarray(self.q, float), (d, 3))
            more = wanted - vectors - self.N
            if abs(more - np.round(more)).max() > 0.02:
                raise ValueError(f"q can only change by reciprocal lattice vectors: "
                                 f"{np.round(vectors + self.N, 5).tolist()} and whole numbers "
                                 "added to it")
            self.N = self.N + np.round(more)
        self.vectors = vectors + self.N
        self.volume = float(np.linalg.det(self.P))
        self.S = np.block([[self.inverse, np.zeros((3, d))], [self.N @ self.inverse, np.eye(d)]])
        self.turns = not np.allclose(self.P, np.eye(3))
        self.trivial = not (self.turns or self.origin.any() or self.N.any())

    def _translation(self, j):
        """The part along x4 ... of the translation that is the new axis j."""
        axis, found = self.P[:, j], []
        for op in self.group.operations:
            away = axis - op.v[:3]
            if (op.R == np.eye(len(op.R))).all() and op.time > 0 and \
                    abs(away - np.round(away)).max() < 0.01:
                found.append(op.v[3:])
        if not found:
            raise ValueError(f"the new axis {axes_name(self.P).split(',')[j]} is no translation "
                             "of the structure")
        return min(found, key=lambda v: abs((v + 0.5) % 1 - 0.5).sum())

    def cells(self):
        """Old lattice vectors, one for each translation that they are in the new lattice."""
        size = int(np.lcm.reduce([Fraction(float(v)).limit_denominator(1000).denominator
                                  for v in self.inverse.ravel()]))
        out = {}
        for n in sorted(product(range(size), repeat=3), key=sum):
            t = self.S[:, :3] @ n
            out.setdefault(tuple(np.round(t % 1.0 * 720).astype(int) % 720), np.array(n, float))
        return list(out.values())

    def operations(self):
        """All that are symmetry of the crystal and of the new lattice, and how many are not."""
        inverse, out, lost = np.linalg.inv(self.S), {}, 0
        cells = self.cells()
        for op in self.group.operations:
            R = self.S @ op.R @ inverse
            if abs(R - np.round(R)).max() > 1e-4:
                lost += 1
                continue
            R = np.round(R).astype(int)
            v = self.S @ (op.R @ self.origin + op.v - self.origin)
            for n in cells:
                shift = (v + self.S[:, :3] @ n) % 1.0
                near = np.round(shift * 48) / 48
                new = Operation(R, np.where(abs(shift - near) < 1e-4, near, shift) % 1.0, op.time)
                out.setdefault(new.key(), new)
        return list(out.values()), lost

    def index_matrix(self, d):
        """For rows of indices with d satellite indices."""
        if d == 0:
            return self.P
        return np.block([[self.P, np.zeros((3, d))], [-self.N, np.eye(d)]])

    def t0(self):
        """The section of a commensurate structure."""
        out = np.ravel(self.group.t0) - self.origin[3:] + self.group.vectors @ self.origin[:3]
        return (out + 1e-9) % 1.0 - 1e-9

    def atom(self, structure, atom, p, n, label, cell):
        """The atom with parameters p, moved by the old lattice vector n, in the new axes."""
        a, old, turn = _Vector(atom, p), structure.cell, self.inverse
        x = turn @ (a.x + n - self.origin[:3])
        delta = self.N @ x - self.origin[3:]
        same = Operation(np.eye(3 + self.group.d, dtype=int), np.zeros(3 + self.group.d))

        def waves(h):
            return _shift_harmonics(h, self.group, same, delta) if len(h) else h

        def tensor(v):
            T = u_matrix(v) * np.outer(old.reciprocal_lengths, old.reciprocal_lengths)
            return u_vector(turn @ T @ turn.T
                            / np.outer(cell.reciprocal_lengths, cell.reciprocal_lengths))
        moment = np.diag(cell.lengths) @ turn @ np.diag(1 / old.lengths)
        disp = a.disp if atom.legendre else waves(a.disp)
        U_mod = a.U_mod if atom.legendre else waves(a.U_mod)
        more = {}
        if atom.magnetic:
            more = {"moment": moment @ a.moment, "moment_mod": waves(a.moment_mod) @ moment.T}
        if atom.crenel is not None:
            rows = np.reshape(a.crenel, (-1, 2)).copy()
            rows[:, 0] += atom.strips @ delta
            more |= {"crenel": rows if np.ndim(atom.crenel) > 1 else rows[0],
                     "strips": atom.strips}
        return Atom(label, atom.element, x, float(a.U[0]) if atom.isotropic else tensor(a.U),
                    float(a.occ), atom.ion, atom.g, atom.dispersion, disp @ turn.T,
                    tensor(U_mod) if len(U_mod) else U_mod, waves(a.occ_mod),
                    anharmonic=turned(a.anharmonic, turn), legendre=atom.legendre,
                    nuclear=atom.nuclear, **more)


# Groups and subgroups ------------------------------------------------------------------------
def symbol(operations):
    """Name and number of the space group of the operations, without their x4 and time."""
    import spglib
    seen = {}
    for op in operations:
        seen.setdefault(Operation(op.R3, op.v[:3]).key(), op)
    found = spglib.get_spacegroup_type_from_symmetry(
        np.array([op.R3 for op in seen.values()], dtype="intc"),
        np.array([op.v[:3] for op in seen.values()]))
    return (found.international_short, found.number) if found else ("?", 0)


class Subgroups:
    """The subgroups of a finite list of operations, one of each set of conjugate ones."""

    def __init__(self, operations):
        self.operations = operations
        identity = np.eye(len(operations[0].R))
        shifts = [k for k, op in enumerate(operations) if (op.R == identity).all()
                  and op.time > 0]
        # of a large group only those that keep every translation
        self.kept = shifts if len(operations) > LARGEST else []
        if len(operations) // max(len(self.kept), 1) > LARGEST:
            raise ValueError("too large a group; choose a smaller cell first")
        where = {op.key(): k for k, op in enumerate(operations)}
        n = len(operations)
        self.table = np.array([[where[(a @ b).key()] for b in operations] for a in operations])
        self.inverse = np.argmax(self.table == where[parse_operation(
            "x1,x2,x3", len(identity) - 3).key()], axis=1)
        self.start = self.closure(self.kept or [where[parse_operation(
            "x1,x2,x3", len(identity) - 3).key()]])
        cyclic = {self.closure([*self.start, k]) for k in range(n)}
        found, frontier = set(cyclic) | {self.start}, set(cyclic)
        while frontier:
            new = {self.closure(a | c) for a in frontier for c in cyclic if not c <= a} - found
            found |= new
            frontier = new
        self.found = []
        for g in sorted(found, key=lambda g: (-len(g), sorted(g))):
            if not any(self.conjugate(g, k) in self.found for k in range(n)):
                self.found.append(g)

    def closure(self, members):
        out = frozenset(members)
        while True:
            m = np.fromiter(out, int)
            more = frozenset(self.table[np.ix_(m, m)].ravel().tolist())
            if len(more) == len(out):
                return out
            out = more

    def conjugate(self, g, k):
        m = np.fromiter(g, int)
        return frozenset(self.table[self.table[k, m], self.inverse[k]].tolist())

    def __len__(self):
        return len(self.found)

    def __getitem__(self, k):
        return [self.operations[m] for m in sorted(self.found[k])]

    def index(self, k):
        return len(self.operations) // len(self.found[k])


def chosen(operations, wanted, d=1):
    """The operations of `wanted`, a symbol or a list of generators, which must be among them."""
    have = {op.key(): op for op in operations}
    if isinstance(wanted, str) and ";" not in wanted and not re.match(r"[-+xX\d]", wanted.strip()):
        plain = {}
        for op in operations:
            plain.setdefault(Operation(op.R3, op.v[:3]).key()[:12], []).append(op)
        group = SuperspaceGroup.from_symbol(wanted)
        out = []
        for op in group.operations:
            same = plain.get(Operation(op.R3, op.v[:3]).key()[:12])
            if not same:
                raise ValueError(f"'{wanted}' is no subgroup in this cell and origin: it has "
                                 f"{','.join(str(op).split(',')[:3])}")
            out += same
        return out
    listed = wanted.split(";") if isinstance(wanted, str) else wanted
    group = SuperspaceGroup([parse_operation(t, d) for t in listed], np.zeros((d, 3)))
    for op in group.operations:
        if op.key() not in have:
            raise ValueError(f"{op} is no symmetry of the structure in this cell and origin")
    return [have[op.key()] for op in group.operations]


def lost_domains(before, after):
    """Point operations, on rows of indices of the new axes, that made the domains equal: one of
    each coset of the smaller point group and its centre, which changes no intensity."""
    def points(ops):
        return list({tuple(np.round(R, 6).ravel()): R for R in ops}.values())
    full, small = points(before), points(after)
    small = points([s * R for R in small for s in (1, -1)])
    out, covered = [], [np.round(R, 6) for R in small]
    for R in full:
        if not any(np.allclose(R, S, atol=1e-5) for S in covered):
            out.append(R)
            covered += [R @ S for S in small]
    return out


# The project ---------------------------------------------------------------------------------
def _symmetry(group):
    """The operations as a project has them, by name where a plain space group has one."""
    if group.modulated:
        return [str(op) for op in group.operations]
    if all(op.time > 0 for op in group.operations):
        import gemmi
        try:
            found = gemmi.find_spacegroup_by_ops(gemmi.GroupOps(
                [gemmi.Op(plain(op)) for op in group.operations]))
        except RuntimeError:                 # a translation or a rotation that no table has
            found = None
        if found:
            named = SuperspaceGroup.from_symbol(found.xhm())
            if {op.key() for op in named.operations} == {op.key() for op in group.operations}:
                return found.xhm()
        return [plain(op) for op in group.operations]
    return [f"{plain(op)},{op.time:+d}" for op in group.operations]


def plain(op):
    return ",".join(str(op).split(",")[:3]).replace("x1", "x").replace("x2", "y") \
        .replace("x3", "z")


def _codes(block, before, after, change):
    """A block with its equivalent atoms, `C9 3_655`, named by the operations of `after`."""
    if isinstance(block, dict):
        return {k: _codes(v, before, after, change) for k, v in block.items()}
    if isinstance(block, (list, tuple)):
        return [_codes(v, before, after, change) for v in block]
    if not isinstance(block, str) or not CODE.fullmatch(block):
        return block
    i, k, n = parse_atom(before, block)
    op = before.group.operations[k]
    v = change.S @ (op.R @ change.origin + op.v + np.pad(n, (0, before.group.d)) - change.origin)
    R = change.S @ op.R @ np.linalg.inv(change.S)
    for m, new in enumerate(after.group.operations):
        away = v[:3] - new.v[:3]
        if np.allclose(new.R3, R[:3, :3], atol=1e-4) and new.time == op.time and \
                np.allclose(away, np.round(away), atol=1e-4):
            return atom_name(after, i, m, np.round(away).astype(int))
    raise ValueError(f"'{block}' is no longer equivalent to an atom of the model")


def _invariant(name):
    return name in SAME


def _settings(settings, copies, change, whole):
    """fix, free, links, equations of `refine` for the new atoms, and what was left out."""
    out, notes = {}, []
    split = {label: names for label, names in copies.items() if len(names) > 1}

    def keeps(name):
        label, point, parameter = name.partition(".")
        return not point or whole and label not in split or _invariant(parameter)
    for key in "fix", "free":
        entries = settings.get(key) or []
        for entry in [entries] if isinstance(entries, str) else entries:
            label, point, parameter = entry.partition(".")
            if not keeps(entry) and not (whole and label in split):
                notes.append(f"{key}: {entry}")
                continue
            names = split.get(label, [label])
            out.setdefault(key, []).extend(f"{n}{point}{parameter}" for n in names)
    for link in settings.get("links") or []:
        source = link.get("sum") or [link["source"]]
        names = [link["target"], *source]
        if all(map(keeps, names)) and not any(n.partition(".")[0] in split for n in names):
            out.setdefault("links", []).append(link)
        else:
            notes.append(f"links: {link['target']}")
    for text in settings.get("equations") or []:
        equation = Equation(text)
        names = [equation.target, *equation.sources]
        if all(map(keeps, names)) and not any(n.partition(".")[0] in split for n in names):
            out.setdefault("equations", []).append(text)
        else:
            notes.append(f"equations: {text}")
    for name, ends in (settings.get("bounds") or {}).items():
        if keeps(name) and name.partition(".")[0] not in split:
            out.setdefault("bounds", {})[name] = ends
        else:
            notes.append(f"bounds: {name}")
    if settings.get("parameters"):
        out["parameters"] = settings["parameters"]
    return out, notes


def _moved_esd(esd, P):
    """Uncertainties of the cell if the axes are only renamed or multiplied."""
    places = [np.flatnonzero(abs(c) > 1e-6) for c in P.T]
    if any(len(k) != 1 for k in places) or len(esd) != 6:
        return None
    k = [int(p[0]) for p in places]
    return _rounded([abs(P[i, j]) * esd[i] for j, i in enumerate(k)] + [esd[3 + i] for i in k])


def transformed(doc, P=None, origin=None, q=None, group=None, twin=False, phase=None):
    """The project in other axes and, with `group` (a symbol, generators separated by ';' or a list
    of operations), with less symmetry: (project, structure before, after, `Setting`, notes)."""
    block = doc
    if phase is not None:
        block = next(b for b in doc["phases"] if b["name"] == phase)
        model = {k: v for k, v in block.items() if k not in ("name", "lebail", "mmax",
                                                             "satellites", "texture")}
        if "atoms" not in block:
            raise ValueError(f"phase {phase} has no atoms")
        beam = next((b for b in doc.get("patterns") or []), {})
        model["radiation"] = beam.get("radiation", "xray")
    else:
        beams = doc["data"] if isinstance(doc.get("data"), list) else []
        model = {**doc, **({k: beams[0][k] for k in ("radiation", "wavelength") if k in beams[0]}
                           if beams else {})}
    for key in ("subsystems", "dynamical"):
        if block.get(key):
            raise ValueError(f"a project with '{key}' cannot be transformed")
    if any("multipole" in a for a in block["atoms"]):
        raise ValueError("a structure with multipoles cannot be transformed")
    if any("shell" in a for a in block["atoms"]):
        raise ValueError("a structure with atoms on a shell cannot be transformed")
    before = structure_from(model)
    change = Setting(before.group, np.eye(3) if P is None else P,
                     np.zeros(3) if origin is None else origin, q)
    everything, unsuited = change.operations()
    kept = everything
    if group is not None:
        kept = chosen(everything, group, before.group.d) if isinstance(group, str) or \
            group and isinstance(group[0], str) else group
    notes = []
    if unsuited:
        notes.append(f"{unsuited} of the {len(before.group)} operations do not suit the new "
                     "lattice and are no longer symmetry")
    old = before.group
    lock = {}
    if old.commensurate:
        lock = {"t0": change.t0() if old.d > 1 else float(change.t0()[0])}
    vectors = np.where(abs(change.vectors - np.round(change.vectors * 48) / 48) < 1e-9,
                       np.round(change.vectors * 48) / 48, change.vectors)
    new_q = (vectors[0] if old.d == 1 else vectors) if old.modulated else None
    waves = old.waves if old.d > 1 else None
    new_group = SuperspaceGroup(kept, new_q, waves=waves, **lock)
    if len(new_group) != len(kept):
        raise ValueError("the operations are no group")
    for op in new_group.operations:
        away = parse_operation(str(op), old.d).v - op.v
        if abs(away - np.round(away)).max() > 1e-5:
            raise ValueError("the origin needs simple fractions of the cell along every axis that "
                             f"the symmetry fixes; it makes {op.v[:3].round(4).tolist()} of a "
                             "translation")
    direct = change.P.T @ before.cell.direct
    cell = Cell.from_reciprocal(np.linalg.inv(direct).T)
    cell = Cell(*[round(v, 7) for v in cell.parameters])

    atoms, copies, source = [], {}, []
    identity = next(op for op in old.operations if op.time > 0 and
                    (op.R == np.eye(len(op.R))).all() and not op.v.any())
    order = [identity, *(op for op in old.operations if op is not identity)]
    cells = change.cells()
    for i, atom in enumerate(before.atoms):
        taken = np.zeros((0, 3))
        for op in order:
            p = before.transform(atom, atom.get(), op)
            for n in cells:
                x = change.inverse @ (p[1:4] + n - change.origin[:3])
                away = taken - x
                if (np.linalg.norm((away - np.round(away)) @ cell.direct, axis=1)
                        < Structure.SITE_TOLERANCE).any():
                    continue
                taken = np.vstack([taken, [g.R3 @ x + g.v[:3] for g in new_group.operations]])
                names = copies.setdefault(atom.label, [])
                label = atom.label if not names else f"{atom.label}_{len(names) + 1}"
                while names and label in {a.label for a in before.atoms}:
                    label += "'"
                if names:                                    # near the first cell
                    n = n - change.P @ np.floor(x + 1e-6)
                names.append(label)
                source.append(i)
                atoms.append(change.atom(before, atom, p, n, label, cell))
    template = []
    for i, a in zip(source, atoms):
        was = block["atoms"][i]
        template.append({"label": a.label, **{k: was[k] for k in
                                              ("element", "ion", "g", "dispersion", "nuclear")
                                              if k in was},
                         "x": None, "U": None, "occ": None,
                         **({"moment": None} if "moment" in was else {}),
                         **{k: None for k in ("disp", "U_mod", "occ_mod", "moment_mod")
                            if k in was}})
    new = {"cell": _rounded(cell.parameters)}
    if old.modulated:
        new["q"] = [_rounded(v) for v in vectors] if old.d > 1 else _rounded(vectors)
    if old.d > 1:
        new["waves"] = old.waves.tolist()
    new["symmetry"] = _symmetry(new_group)
    if old.commensurate:
        new["commensurate"] = {"t0": lock["t0"] if old.d == 1 else _rounded(lock["t0"])}
        rows = (block.get("commensurate") or {}).get("supercell")
        if rows is not None:
            rows = np.array(rows) @ change.inverse.T
            whole = np.round(rows).astype(int)
            if np.allclose(rows, whole, atol=1e-4) and \
                    round(np.linalg.det(whole)) == new_group.period:
                new["commensurate"]["supercell"] = whole.tolist()
    for key in ("grid", "radiation", "wavelength"):
        if key in block:
            new[key] = block[key]
    new["atoms"] = _updated_atoms(template, atoms)
    after = structure_from({**{k: v for k, v in new.items()},
                            **{k: model[k] for k in ("radiation", "wavelength") if k in model}})

    many = len(atoms) > len(before.atoms)
    for key in ("riding", "restraints", "rigid", "bonds", "tables"):
        if not block.get(key):
            continue
        if many:
            notes.append(f"'{key}' is left out, because there are more independent atoms")
        elif key == "rigid" and not change.trivial:
            notes.append("'rigid' is left out: the bodies lie in the old axes")
        else:
            try:
                new[key] = _codes(block[key], before, after, change)
            except ValueError as e:
                notes.append(f"'{key}' is left out: {e}")
    if phase is not None:
        for key in ("mmax", "satellites", "lebail"):
            if key in block:
                new[key] = block[key]
        if "texture" in block:
            new["texture"] = {k: v for k, v in block["texture"].items() if k != "terms"}
            if block["texture"].get("terms"):
                notes.append("'terms' of the texture are left out: they are for the old axes")
        out = _powder(doc, phase, new, copies, change, notes)
    else:
        out = _crystal(doc, new, copies, change, notes, twin, everything, kept, before)
    if doc.get("solvent"):
        notes.append("'solvent' is left out: `solvent` finds it again for the new axes")
    if not change.turns and "cell_esd" in block:
        new["cell_esd"] = block["cell_esd"]
    elif "cell_esd" in block:
        esd = _moved_esd(block["cell_esd"], change.P)
        if esd:
            new["cell_esd"] = esd
            out["cell_esd"] = esd
    return out, before, after, change, notes


def _powder(doc, phase, new, copies, change, notes):
    phases = [{"name": phase, **new} if b["name"] == phase else b for b in doc["phases"]]
    patterns = []
    for block in doc.get("patterns") or []:
        own = (block.get("phases") or {}).get(phase)
        if own and change.turns:
            own = dict(own)
            for key in {"scale", "extinction"} & {k for k in own if own[k]}:
                own[key] = float(own[key] / change.volume**2)
            if own.get("axis"):                              # a reciprocal vector, h k l
                own["axis"] = _rounded(np.asarray(own["axis"], float) @ change.P)
            for key in ("strain", "texture") if isinstance(own.get("texture"), dict) \
                    else ("strain",):
                if own.pop(key, None):
                    notes.append(f"'{key}' of the pattern is left out: its terms are for the old "
                                 "axes")
            block = {**block, "phases": {**block["phases"], phase: own}}
        patterns.append(block)
    out = {**doc, "phases": phases, "patterns": patterns}
    settings = doc.get("refine") or {}
    mine = f"{phase}:"
    if settings:
        def own(names):
            return [n for n in names if n.startswith(mine)]
        free = settings.get("free") or []
        stages = [[s] if isinstance(s, str) else list(s) for s in free]
        for stage in stages:
            for name in own(stage):
                label, point, rest = name.removeprefix(mine).partition(".")
                stage += [f"{mine}{n}.{rest}" for n in copies.get(label, [])[1:]]
        new_settings = {**settings, **({"free": stages} if free else {})}
        for key in ("links", "equations", "bounds"):
            rows = settings.get(key) or []
            stay = [row for row in rows if mine not in str(row) or
                    change.trivial and all(len(n) == 1 for n in copies.values())]
            if len(stay) < len(rows):
                notes.append(f"{len(rows) - len(stay)} of 'refine: {key}' are left out")
            if rows:
                new_settings[key] = {k: rows[k] for k in stay} if key == "bounds" else stay
        out["refine"] = new_settings
    return out


def _crystal(doc, new, copies, change, notes, twin, everything, kept, before):
    out = {**({"title": doc["title"]} if "title" in doc else {}), **new}
    data = doc.get("data")
    sets = data if isinstance(data, list) else [data] if data else []
    group, turned_sets = change.group, []
    laws = [R for R in lost_domains([change.inverse @ op.R3 @ change.P for op in group.operations],
                                    [op.R3 for op in kept])]
    for block in sets:
        kind = str(block.get("format", "shelx"))
        d = group.d if group.modulated and kind in FREE and len(kind) - 3 == group.d else 0
        block = dict(block)
        if change.turns or d and change.N.any():
            T = change.index_matrix(d)
            before_it = block.get("transform")
            if before_it is not None:
                had = np.asarray(before_it, float)
                T = had @ T if had.shape[1] == len(T) else full_law(had, d=d) @ T
            block["transform"] = [_rounded(row) for row in T]
        if isinstance(data, list) and block.get("refine"):
            block["refine"] = _scales(block["refine"], change, notes)
        turned_sets.append(block)
    if sets:
        out["data"] = turned_sets if isinstance(data, list) else turned_sets[0]
    settings = doc.get("refine") or {}
    ties, left = _settings(settings, copies, change, change.trivial)
    notes += [f"left out of {note}" for note in left]
    refine = _scales({k: v for k, v in settings.items() if k not in {"fix", "free", *TIES}}, change, notes)
    refine |= ties
    if twin and laws:
        if refine.get("twin"):
            notes.append("the crystal is a twin already: the domains of the lost operations are "
                         "not added")
        elif isinstance(data, list):
            notes.append("add the twin laws of the lost operations to each set of data: "
                         f"{[R.tolist() for R in laws]}")
        else:
            refine["twin"] = {"laws": [[_rounded(row) for row in R] for R in laws],
                              "fractions": [round(1 / (len(laws) + 1), 4)] * len(laws)}
    elif laws and sets:
        notes.append(f"{len(laws)} lost point operation(s) can relate twin domains; --twin adds "
                     "them")
    if refine:
        out["refine"] = refine
    return out


def _scales(settings, change, notes):
    out = dict(settings)
    if not change.turns:
        return out
    for key, power in ("scale", 1), ("extinction", 2):
        if out.get(key) and (key == "scale" or out.get("extinction_model", "shelx") == "shelx"):
            out[key] = float(f"{out[key] / change.volume**power:.7g}")
    if out.get("twin") and out["twin"].get("laws"):
        laws = []
        for law in out["twin"]["laws"]:
            T = change.index_matrix(len(law) - 3)
            laws.append([_rounded(row) for row in np.linalg.inv(T) @ np.asarray(law, float) @ T])
        out["twin"] = {**out["twin"], "laws": laws}
    if out.get("extinction_by_domain") and out.get("extinction_model", "shelx") == "shelx":
        notes.append("the extinction of each domain is for the old cell")
    return out


def difference(before, after, change, count=400, seed=0):
    """The largest relative difference between the intensities of the two descriptions, over
    random reflections; the new cell scatters with its volume."""
    d = before.group.d if before.group.modulated else 0
    rng = np.random.default_rng(seed)
    H = np.hstack([rng.integers(-6, 7, (count, 3)), rng.integers(-2, 3, (count, d))])
    H = H[H.any(axis=1)]
    new = H @ change.index_matrix(d)
    if before.group.commensurate:                    # such a spot has other indices as well
        there = (abs(new - np.round(new)) < 1e-6).all(axis=1)
        H, new = H[there], new[there]
    whole = np.allclose(new, np.round(new), atol=1e-6) or \
        (abs(new - np.round(new)) < 1e-6).all(axis=1)
    new = np.round(new).astype(int)
    if not d:
        H, new = (np.pad(h, ((0, 0), (0, before.group.d))) for h in (H, new))
    # with a smaller cell, that of a centring, the others are extinct
    first, second = before.intensity(H)[0], after.intensity(new)[0] / change.volume**2 * whole
    return float(abs(first - second).max() / max(first.max(), 1e-12))
