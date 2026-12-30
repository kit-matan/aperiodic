"""Instructions of SHELXL that say something about the data or the model beyond single atoms: OMIT and
SHEL, MOVE, ANIS, HFIX, CHIV, NCSY and the bonds that BIND, FREE and CONN alter."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from .geometry import Geometry

HYDROGENS = {1: 1, 2: 2, 3: 3, 13: 3, 4: 1, 9: 2, 12: 6, 8: 1, 14: 1, 15: 1, 16: 1}      # of HFIX m
WARM = {3, 12, 13, 8, 14}                 # their hydrogens have 1.5 times the U of the atom, others 1.2
OPENING = np.radians(180 - 109.47)


def included(path, depth=0):
    """The text of a job, with the files in it that lines `+name` name, which must lie beside it."""
    path, out = Path(path), []
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    if not re.search(r"^\+", text, re.M):
        return text
    for line in text.split("\n"):
        if line[:1] != "+":
            out.append(line)
            continue
        name = line.lstrip("+").strip()
        other = path.parent / name
        if depth > 5 or not name or not other.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError(f"{path}: {line.strip()}: only files in the folder of the job are included")
        if not other.is_file():
            raise ValueError(f"{path}: {line.strip()}: there is no such file")
        out.append(included(other, depth + 1).rstrip("\n"))
    return "\n".join(out)


def omitted(path, lines, wavelength):
    """Keys of `data` for the OMIT and SHEL lines [(key, words)], and the atoms OMIT names."""
    data, rows, atoms, near, far = {"floor": -1.0}, [], [], np.inf, 0.0
    for key, words in lines:
        try:
            numbers = [float(w) for w in words]
        except ValueError:
            if key == "SHEL":
                raise ValueError(f"{path}: SHEL has two numbers, in Angstrom") from None
            atoms.append(words)
            continue
        if key == "SHEL":
            if len(numbers) != 2 or min(numbers) < 0:
                raise ValueError(f"{path}: SHEL has two numbers, in Angstrom")
            near, far = min(near, max(numbers) or np.inf), max(far, min(numbers))
        elif len(numbers) == 3:
            rows.append([int(v) for v in numbers])
        elif len(numbers) < 3:
            s, limit = [*numbers, *(-2.0, 180.0)[len(numbers):]]
            data.pop("floor", None), data.pop("above", None)
            data["floor" if s < 0 else "above"] = s / 2
            if limit <= 0:
                raise ValueError(f"{path}: OMIT with a negative limit of 2theta is not supported")
            if limit < 180:
                far = max(far, wavelength / 2 / np.sin(np.radians(limit / 2)))
        else:
            raise ValueError(f"{path}: OMIT {' '.join(words)}: s and 2theta, h k l, or atoms")
    if far or near < np.inf:
        far = round(float(far) - 1e-6, 6) if far else 0.01
        data["resolution"] = [near, far] if near < np.inf else far
    if rows:
        data["omit"] = rows
    return data, atoms


def moved(path, name, numbers, move):
    """The first numbers of an atom line after MOVE dx dy dz sign."""
    *shift, sign = move
    out = list(numbers)
    for k in range(3):
        held = 10 if 5 <= out[k] < 15 else 0                     # 10 + x is a fixed x
        if abs(out[k] - held) >= 5:
            raise ValueError(f"{path}: MOVE of {name}, whose coordinates use free variables")
        x = shift[k] + sign * (out[k] - held)
        if abs(x) >= 5:
            raise ValueError(f"{path}: MOVE takes {name} out of the cells near the origin")
        out[k] = held + x
    return out


def anisotropic(numbers, cell):
    """The numbers of an atom line with six U for its one, in SHELXL's order."""
    U = numbers[4]
    if len(numbers) > 5 or not 0 < U < 5:
        return numbers
    a = np.linalg.inv(cell.direct).T
    a = a / np.linalg.norm(a, axis=1)[:, None]
    g = a @ a.T * U
    return [*numbers[:4], g[0, 0], g[1, 1], g[2, 2], g[1, 2], g[0, 2], g[0, 1]]


def bonds(path, lines, names):
    """The `bonds` of a project for the lines [(key, suffix, words)] of BIND, FREE and CONN."""
    out = {"join": [], "cut": [], "most": {}, "radius": {}}
    for key, suffix, words in lines:
        if key != "CONN":
            if len(words) != 2 or all(re.fullmatch(r"-?\d+", w) for w in words):
                raise ValueError(f"{path}: {key} is supported for two atoms, not for parts")
            for residue in names.meant(suffix):
                pair = names.all(words, residue, key)
                if " " in pair[0]:
                    pair.reverse()
                out["join" if key == "BIND" else "cut"].append(pair)
            continue
        numbers = []
        while words and re.fullmatch(r"\d+\.?\d*", words[0]):
            numbers.append(float(words[0]))
            words = words[1:]
        chosen = [a for n in names.meant(suffix) for a in names.all(words, n, key)] \
            or [a for a, _ in names.atoms]
        for a in chosen if numbers else ():
            out["most"][a] = int(numbers[0])
            if len(numbers) > 1:
                out["radius"][a] = numbers[1]
    if out["most"] and min(out["most"].values()) >= 12:          # what SHELXL does anyway
        out["most"] = {}
    return {k: v for k, v in out.items() if v}


def _staggered(g, pivot, bond, heavy):
    """A unit vector across `bond`, away from the first of the other bonds of the atom there."""
    st, axis = g.structure, _unit(_along(g, bond))
    op = st.group.operations[bond.image.op].R3
    turn = np.linalg.inv(st.cell.direct) @ op.T @ st.cell.direct
    for other in g.neighbours(bond.image.atom, tolerance=.5):
        side = _along(g, other) @ turn
        side = side - side @ axis * axis
        if heavy(other) and np.linalg.norm(side) > .3:
            return _unit(side)
    return _unit(np.cross(axis, np.eye(3)[abs(axis).argmin()]))


def _along(g, bond):
    return (bond.image.x + bond.n - bond.home.x) @ g.structure.cell.direct


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _to_acceptor(g, pivot, axis, near):
    """The direction across `axis` of the N, O, F or Cl that would take the hydrogen bond of the
    atom best, or None."""
    best = None
    for b in g.neighbours(pivot, reach=3.5):
        element = re.match("[A-Za-z]+", g.structure.atoms[b.image.atom].element).group(0).upper()
        away = _along(g, b)
        d = np.linalg.norm(away)
        if element not in ("N", "O", "F", "CL") or d < 2.4 \
                or any(b.image.atom == n.image.atom and np.array_equal(b.n, n.n) for n in near):
            continue
        angle = np.degrees(np.arccos(np.clip(away @ axis / d, -1, 1)))
        side = away - away @ axis * axis
        cost = d + abs(angle - 109.5) / 40
        if np.linalg.norm(side) > .3 and (best is None or cost < best[0]):
            best = cost, _unit(side)
    return None if best is None else best[1]


def start(g, pivot, m, near, heavy, distance):
    """Coordinates of the hydrogens that HFIX `m` puts on an atom with the bonds `near`."""
    st = g.structure
    count, home = HYDROGENS[m], st.atoms[pivot].x @ st.cell.direct
    rays = _unit(np.array([_along(g, b) for b in near]))
    if len(rays) == 1 and m != 16:
        axis = rays[0]
        side = _staggered(g, pivot, near[0], heavy)
        if m == 9:                                      # in the plane of the atom next to it
            out = np.array([-np.cos(np.pi / 3) * axis + s * np.sin(np.pi / 3) * side
                            for s in (1, -1)])
        else:
            found = _to_acceptor(g, pivot, axis, near) if m in (8, 14) else None
            side = -side if found is None else found
            across = np.cross(axis, side)
            turns = 2 * np.pi * np.arange(count) / min(count, 3)
            turns[3:] += np.pi                          # the other half of a disordered methyl
            out = np.array([-np.cos(OPENING) * axis + np.sin(OPENING)
                            * (np.cos(t) * side + np.sin(t) * across) for t in turns])
    else:
        back = -_unit(rays.sum(0)) if np.linalg.norm(rays.sum(0)) > 1e-3 else \
            _unit(np.cross(rays[0], np.eye(3)[abs(rays[0]).argmin()]))
        out = back[None]
        if m == 2:
            normal = _unit(np.cross(rays[0], rays[1]))
            out = _unit(np.array([.6 * back + .8 * normal, .6 * back - .8 * normal]))
    return (home + (distance or .95) * out) @ np.linalg.inv(st.cell.direct)


def fixed_hydrogens(path, lines, names, structure, busy, counts):
    """[(code, distance, pivot, U, [(label, coordinates)])] for the lines [(suffix, words)] of
    HFIX; atoms in `busy` have hydrogens already. `counts`: {m: neighbours} of `shelx._AFIX`."""
    g, wanted, out = Geometry(structure), {}, []
    order = [a for a, _ in names.atoms]
    for suffix, words in lines:
        if not words or not re.fullmatch(r"\d+", words[0]):
            raise ValueError(f"{path}: HFIX needs a number and atoms")
        code, words, more = int(words[0]), words[1:], []
        while words and re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)", words[0]):
            more.append(float(words[0]))
            words = words[1:]
        m, n = divmod(code, 10)
        if code and (m not in HYDROGENS or n not in (3, 4, 7, 8)):
            raise ValueError(f"{path}: HFIX {code} is not supported; AFIX of single atoms is")
        for residue in names.meant(suffix):
            for a in names.all(words, residue, "HFIX"):
                wanted.setdefault(order.index(a), (code, m, more))
    taken = {a.upper() for a in order}

    def heavy(b):
        return structure.atoms[b.image.atom].element.upper() not in ("H", "D")
    for pivot, (code, m, more) in sorted(wanted.items()):
        if not code or pivot in busy:
            continue
        atom, count = structure.atoms[pivot], counts[m]
        near = [b for b in g.neighbours(pivot, tolerance=.5) if heavy(b)]
        if m == 13 or m == 14 or code % 10 in (7, 8) and m in (3, 8):
            count = 1
        if len(near) < (3 if count is None else count):
            raise ValueError(f"{path}: HFIX {code}: {atom.label} has too few neighbours")
        distance = more[1] if len(more) > 1 and more[1] else None
        at = start(g, pivot, m, near if count is None else near[:count], heavy, distance)
        body, _, residue = atom.label.partition("_")
        body = body[len(re.match("[A-Za-z]+", atom.element).group(0)):]
        labels = []
        for k in range(len(at)):
            end = "ABCDEF"[k] if len(at) > 1 else ""
            label = next(v for v in (f"H{body}{end}{t}" + (f"_{residue}" if residue else "")
                                     for t in ("", *"'\"", *map(str, range(1, 100))))
                         if v.upper() not in taken)
            taken.add(label.upper())
            labels.append(label)
        out.append((code, distance, pivot, more[0] if more else -1.5 if m in WARM else -1.2,
                    list(zip(labels, at))))
    return out


def tables(lines, names, notes):
    """The `tables` of a project for the lines [(key, suffix, words)] of CONF, MPLA and RTAB. What
    SHELXL would list of atoms that are not there is noted, for it matters to no other result."""
    out = {"torsions": [], "planes": [], "values": []}
    for key, suffix, words in lines:
        numbers = []
        if key == "RTAB":
            words = words[1:]                                       # without the name of the table
        while words and re.fullmatch(r"\d+\.?\d*", words[0]):
            numbers.append(float(words[0]))
            words = words[1:]
        if key == "CONF" and not words:
            out["torsions"] = "all"
            continue
        for residue in names.meant(suffix):
            try:
                atoms = names.all(words, residue, key)
            except ValueError as e:
                notes.append(f"not listed: {str(e).partition(': ')[2]}")
                continue
            if key == "MPLA":
                n = int(numbers[0]) if numbers else len(atoms)
                if 3 <= n <= len(atoms):
                    out["planes"].append({"atoms": atoms[:n],
                                          **({"with": atoms[n:]} if atoms[n:] else {})})
            elif key == "CONF" and len(atoms) > 3 and out["torsions"] != "all":
                out["torsions"].append(atoms)
            elif key == "RTAB" and 0 < len(atoms) < 5:
                out["values"].append(atoms)
    return {k: v for k, v in out.items() if v}


def chiral(path, lines, names, structure, sf):
    """Restraints for the lines [(suffix, words)] of CHIV: three neighbours in the order of their
    names give the volume its sign."""
    g, out = Geometry(structure), []
    index = {a.label: k for k, a in enumerate(structure.atoms)}
    for suffix, words in lines:
        numbers = []
        while words and re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)", words[0]):
            numbers.append(float(words[0]))
            words = words[1:]
        volume, esd = [*numbers[:2], *(0.0, sf)[len(numbers[:2]):]]
        for residue in names.meant(suffix):
            for a in names.all(words, residue, "CHIV"):
                near = [b for b in g.neighbours(index[a], tolerance=.5)
                        if structure.atoms[b.image.atom].element.upper() not in ("H", "D")]
                if len(near) != 3:
                    raise ValueError(f"{path}: CHIV: {a} has {len(near)} neighbours beside "
                                     "hydrogen, not three")
                near.sort(key=lambda b: structure.atoms[b.image.atom].label.upper())
                out.append({"chiral": volume, "esd": esd, "atoms": [
                    [a, *(_named(structure, b) for b in near)]]})
    return out


def _named(structure, bond):
    from .riding import atom_name
    return atom_name(structure, bond.image.atom, bond.image.op, bond.n)


def local_symmetry(path, lines, names, structure):
    """Restraints for the lines [(suffix, words)] of NCSY: the distances over three bonds, and the U,
    are alike in two residues."""
    g, out = Geometry(structure), []
    index = {a.label: k for k, a in enumerate(structure.atoms)}
    linked = [{b.image.atom for b in g.neighbours(k, tolerance=.5)
               if not b.image.op and not b.n.any()} for k in range(len(structure.atoms))]
    for suffix, words in lines:
        numbers = []
        while words and re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)", words[0]):
            numbers.append(float(words[0]))
            words = words[1:]
        if not numbers or numbers[0] != int(numbers[0]) or not numbers[0]:
            raise ValueError(f"{path}: NCSY needs the difference of the residues' numbers")
        step, sd, su = int(numbers[0]), *[*numbers[1:3], *(.1, .05)[len(numbers[1:3]):]]
        chosen = [a for n in (names.meant(suffix) if suffix else sorted(names.residues))
                  for a in (names.all(words, n, "NCSY") if words
                            else [b for b in names.heavy if names.residue(b) == n])]
        twins = {}
        for a in chosen:
            body, n = a.partition("_")[0], names.residue(a) + step
            other = f"{body}_{n}" if n else body
            if other in index:
                twins[a] = other
        for a in twins:
            two = set().union(*(linked[k] for k in linked[index[a]])) - {index[a]}
            three = set().union(*(linked[k] for k in two)) - two - linked[index[a]] - {index[a]}
            for b in twins:
                if index[b] in three and index[a] < index[b] and sd:
                    out.append({"distance": "equal", "esd": sd,
                                "atoms": [[a, b], [twins[a], twins[b]]]})
        if not twins:
            raise ValueError(f"{path}: NCSY {step}: no atom has a partner in another residue")
        if su:
            out.append({"similar_U": "pairs", "esd": su, "atoms": [list(v) for v in twins.items()]})
    return out
