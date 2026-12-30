"""The molecules of a Jana .m40 file: a model and its positions become ordinary atoms, and a
rigid body with copies.

An atom of a position is at x' = R (x - x0) + x0 + t, x0 the reference point of the molecule and
R = Rz(phi) Ry(chi) Rx(psi), or Rz(phi) Rx(chi) Rz(psi) in older files, negative for an improper
position, in Cartesian axes with x along a and z along c*. This and the units of all tensors and
waves were found with Jana2020 itself, from the structure factors it gives for small test files.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .jana import _flags, _read_atom
from .rigid import _pack, _unpack, cross_matrix, tls_matrix


@dataclass
class Molecule:
    name: str
    model: list            # labels in the model
    atoms: list            # for each position, the labels of its atoms
    occupied: list         # for each position, whether its occupancy is refined
    motion: list | None    # for each position, whether its T and L are refined; None without TLS
    fixed: bool            # no coordinate of the model is refined
    screw: bool = False    # the tensor S is not zero or refined
    free_waves: bool = False    # atoms have displacement waves of their own
    free_motion: bool = False   # atoms have a modulated U


def _rotation(angles, euler=False):
    """Turns about z, y and x, the last first; Euler's angles are about z, x and z."""
    R = np.eye(3)
    for angle, axis in zip(np.radians(angles), (2, 0, 2) if euler else (2, 1, 0)):
        c, s = np.cos(angle), np.sin(angle)
        i, j = (axis + 1) % 3, (axis + 2) % 3
        turn = np.eye(3)
        turn[[i, i, j, j], [i, j, i, j]] = c, -s, s, c
        R = R @ turn
    return R


def _waves(text):
    """Numbers of occupational, displacement and U waves behind an atom or a position."""
    return [int(v) for v in text.split()[1:4]] if text.strip() else [0, 0, 0]


def read_molecule(r, ph, counts, notes, part=1):
    """Read one molecule, of a part of a composite crystal, add its atoms to the phase and return
    the Molecule."""
    line = r.line()
    name = line[:8].strip()
    where = f"{r.where}, molecule {name}"
    words = line[8:].split()
    starred = words[1].endswith("*")
    if starred:
        r.line()                                          # the axes of the point group
    if words[1].rstrip("*") not in ("1", "0") and not starred:
        notes.append(f"the point group {words[1]} of the molecule {name}")
    model = copy.copy(ph)
    model.atoms, model.flags = [], {}
    kinds = set()
    for _ in range(counts[0]):
        kinds.add(r.lines[r.k][11:14].strip() == "0")
        _read_atom(r, model, notes)
    if len(kinds) > 1:
        raise ValueError(f"{where}: some of its atoms follow T, L and S, others do not")
    tls = kinds == {True}
    labels = [a["label"] for a in model.atoms]
    if any(k in a for a in model.atoms for k in ("crenel", "anharmonic", "multipole")):
        raise ValueError(f"{where}: an anharmonic or multipole atom, or one with a crenel, in a "
                         "molecule is not supported")
    if any("moment" in a for a in model.atoms):
        raise ValueError(f"{where}: a magnetic atom in a molecule is not supported; Jana2020 "
                         "itself does not use the moment written for it")
    x = np.array([a["x"] for a in model.atoms])
    if words[0] == "0":
        if words[2] not in labels:
            raise ValueError(f"{where}: its reference atom {words[2]} is not in it")
        centre = x[labels.index(words[2])]
    else:
        if len(words) > 5 and words[2] != "0":
            raise ValueError(f"{where}: the number {words[2]} before its reference point is not "
                             "understood")
        centre = np.array([float(line[27 + 9 * k:36 + 9 * k]) for k in range(3)])
    cell, q = ph.basis(part)
    D, back = cell.direct, np.linalg.inv(cell.direct)
    S = D * cell.reciprocal_lengths[:, None]              # U* in Cartesian axes: S^T U S
    out = Molecule(name, labels, [], [], None, not any(any(f[1:4]) for f in model.flags.values()))
    for p in range(counts[1]):
        line = r.line()
        head = line[8:].split()
        sign, occ = int(head[0]), float(line[18:27])
        waves = _waves(line[60:]) if ph.dimension == 4 else [0, 0, 0]
        text = r.lines[r.k]
        pose, _ = r.take(6)
        on = _flags(text[60:], 7)
        R = sign * _rotation(pose[:3], ph.euler)
        place = (x - centre) @ D @ R.T @ back + centre + pose[3:]
        arm = (place - centre - pose[3:]) @ D
        if tls:
            T, ft = r.take(6)
            L, fl = r.take(6)
            (screw, fs), (last, f3) = r.take(6), r.take(3)
            U = _u_of_tls(T, L, screw + last, arm, R, S, cell.reciprocal_lengths)
            out.screw = out.screw or any(screw + last) or any(fs + f3)
            out.motion = [*(out.motion or []), any(ft) or any(fl)]
        average, filling = _occupation(r, waves[0], where)
        shift = [r.take(6) for _ in range(waves[1])]      # of translation, sin and cos
        turn = [r.take(6) for _ in range(waves[1])]       # then of rotation
        shake = [[r.take(6) for _ in range(2 * waves[2])] for _ in "TL"]
        shake.append([[a + b for a, b in zip(r.take(6), r.take(3))] for _ in range(2 * waves[2])])
        if waves[2]:
            shaken = [_u_of_tls(*(v[0] for v in terms), arm, R, S, cell.reciprocal_lengths)
                      for terms in zip(*shake)]
            shaking = [any(any(v[1]) for v in terms) for terms in zip(*shake)]
        if any(waves):
            phason, _ = r.take(1)
            if phason[0]:
                raise ValueError(f"{where}: a phason displacement parameter is not supported")
        # Jana leaves the letter out when there is one position
        suffix = "" if counts[1] == 1 else "abcdefghijklmnopqrstuvwxyz"[p]
        mine = []
        for k, (a, v) in enumerate(zip(model.atoms, place)):
            f = model.flags[a["label"]]
            new = {**a, "label": a["label"] + suffix, "x": [round(float(c), 7) for c in v],
                   "occ": a["occ"] * occ * average[0]}
            n = 4 + (6 if np.ndim(a["U"]) else 1)
            own = {"disp": [], "U_mod": [], "occ_mod": []}      # flags of the waves of the atom
            for key in own:
                size = len(a.get(key, ())) * {"disp": 6, "U_mod": 12, "occ_mod": 2}[key]
                own[key], n = f[n:n + size], n + size
            moves = [any(on[1:]) or any(f[1:4])] * 3
            flags = [bool(f[0]) or on[0], *moves, *f[4:4 + (6 if np.ndim(a["U"]) else 1)]]
            if tls:
                new["U"] = U[k].round(7).tolist()
                if a["element"] in ("H", "D") and not waves[2]:    # it may ride: one number
                    new["U"] = round(float(np.trace(S.T @ _unpack(U[k]) @ S) / 3), 7)
                flags = flags[:4] + [out.motion[p]] * (6 if np.ndim(new["U"]) else 1)
            elif np.ndim(a["U"]):
                new["U"] = _turned(a["U"], R, S)
            # every wave, also one of the atom itself, has the phase of the reference point
            ahead = float((v - centre - pose[3:]) @ q) if ph.dimension == 4 else 0.0
            for key, turned in (("disp", lambda d: _pointed(d, R, D)),
                                ("U_mod", lambda u: _turned(u, R, S)),
                                ("occ_mod", lambda o: [o[0] * occ * average[0]])):
                if key in a:
                    new[key] = [_delayed(turned(wave["sin"]), turned(wave["cos"]), i, ahead)
                                for i, wave in enumerate(a[key], 1)]
            if waves[1]:
                _add(new, own, "disp", *_waves_of(shift, turn, arm[k], ahead, R, D))
            if waves[2]:
                pairs = zip(shaken[::2], shaken[1::2])
                _add(new, own, "U_mod", [_delayed(u[k], w[k], i, ahead)
                                         for i, (u, w) in enumerate(pairs, 1)],
                     [free for free in shaking for _ in range(6)])
            if waves[0]:
                if "occ_mod" in new:
                    raise ValueError(f"{where}: occupational waves of the position and of its "
                                     f"atom {a['label']} together are not supported")
                share = new["occ"] / average[0]
                _add(new, own, "occ_mod", [_delayed([u * share], [w * share], i, ahead)
                                           for i, ((u, w), _) in enumerate(filling, 1)],
                     [free for _, pair in filling for free in pair])
                flags[0] = flags[0] or average[1]
            if ph.parts > 1:
                new["subsystem"] = part
            flags += own["disp"] + own["U_mod"] + own["occ_mod"] + f[n:]
            out.free_waves = out.free_waves or "disp" in a
            out.free_motion = out.free_motion or "U_mod" in new
            if new["label"] in ph.flags:
                raise ValueError(f"{r.where}: two atoms are called '{new['label']}'")
            ph.atoms.append(new)
            ph.flags[new["label"]] = flags
            mine.append(new["label"])
        ph.mmax = max(ph.mmax, *waves)
        out.atoms.append(mine)
        out.occupied.append(on[0])
    return out


def _pointed(v, R, D):
    """A vector along the cell axes, turned."""
    return (R @ (np.array(v) @ D) @ np.linalg.inv(D)).round(7).tolist()


def _add(atom, own, key, waves, flags):
    """Add the waves of a position to those the atom has already."""
    old, have = atom.get(key, []), own[key]
    if not old:
        atom[key], own[key] = waves, flags
        return
    n, size = max(len(old), len(waves)), len(flags) // len(waves)
    zero = {c: np.zeros(size // 2) for c in ("sin", "cos")}
    pairs = [(*(w[i] if i < len(w) else zero for w in (old, waves)),) for i in range(n)]
    atom[key] = [{c: (np.array(a[c]) + b[c]).round(7).tolist() for c in zero} for a, b in pairs]
    more = [f + [False] * (n * size - len(f)) for f in (have, flags)]
    own[key] = [bool(a or b) for a, b in zip(*more)]


def _turned(U, R, S):
    M = np.linalg.solve(S.T, R @ S.T @ _unpack(np.array(U)) @ S @ R.T)
    return _pack(M @ np.linalg.inv(S)).round(7).tolist()


def _u_of_tls(T, L, screw, arm, R, S, lengths):
    """Jana writes T, L and S (row by row, the rotation first) in the axes of the model, scaled
    like beta: 2 pi^2 a*_i a*_j times what U would be."""
    scale = 2 * np.pi**2 * np.outer(lengths, lengths)
    T, L = (_pack(R @ S.T @ (_unpack(np.array(v)) / scale) @ S @ R.T) for v in (T, L))
    C = np.linalg.det(R) * R @ S.T @ (np.reshape(screw, (3, 3)) / scale) @ S @ R.T
    back = np.linalg.inv(S)
    return _pack(back.T @ _unpack(tls_matrix(arm) @ np.r_[T, L, C.ravel()]) @ back)


def _delayed(s, c, n, phase):
    """The wave n of an atom that is `phase` periods ahead of the reference point."""
    z = (np.array(c) - 1j * np.array(s)) * np.exp(-2j * np.pi * n * phase)
    return {"sin": (-z.imag).round(7).tolist(), "cos": z.real.round(7).tolist()}


def _waves_of(shift, turn, arm, phase, R, D):
    """The displacement waves of one atom, `phase` = q . (atom - reference point) ahead. They are
    written for the model and turn with the position; rotations are in radians, along the axes a,
    b and c."""
    out, flags = [], []
    axial = np.linalg.det(R) * R
    for n, ((t, ft), (w, fw)) in enumerate(zip(shift, turn), 1):
        s, c = ((R @ (t[k:k + 3] @ D) + cross_matrix(arm) @ axial @ (w[k:k + 3] @ D))
                @ np.linalg.inv(D) for k in (0, 3))
        out.append(_delayed(s, c, n, phase))
        flags += [any(ft) or any(fw)] * 6
    return out, flags


def _occupation(r, n, where):
    """((average, its flag), the waves) of the occupancy of a position."""
    if not n:
        return (1.0, False), []
    text = r.lines[r.k] if r.k < len(r.lines) else ""
    if text[9:60].strip():
        raise ValueError(f"{where}: a crenel of its occupancy is not supported")
    (average,), (flag,) = r.take(1)
    return (average, flag), [r.take(2) for _ in range(n)]


def spelled_out(commands, molecules):
    """(as written, command): a command on the atoms of a model once for each position."""
    out = []
    for command in commands:
        t = command.split()
        for m in molecules:
            if len(m.atoms) < 2 or t[0].lower() not in ("keep", "restric", "distfix", "anglefix",
                                                        "torsfix"):
                continue
            model = {name.lower(): k for k, name in enumerate(m.model)}

            def named(word, atoms):
                name, mark, rest = word.partition("#")
                stop = ";" * name.endswith(";")
                k = model.get(name.rstrip(";").lower())
                return word if k is None else atoms[k] + stop + mark + rest
            each = [" ".join(named(w, atoms) for w in t) for atoms in m.atoms]
            if each[0] != " ".join(t):
                out += [(command, e) for e in (each[:1] if t[0].lower() == "restric" else each)]
                break
        else:
            out.append((command, command))
    return out


def rigid_blocks(ph, ridden, motions, notes):
    """The 'rigid' blocks for the molecules, and links that give riding atoms the occupancy of
    their body. `motions` maps (molecule, position) to the position it has T, L and U from."""
    blocks, links = [], []
    occ = {a["label"]: a["occ"] for a in ph.atoms}
    waves = {a["label"] for a in ph.atoms if "disp" in a}
    for m in ph.molecules:
        keep = [k for k in range(len(m.model)) if not any(f"{b[k]}.x" in ridden for b in m.atoms)]
        bodies = [[b[k] for k in keep] for b in m.atoms]
        if any(m.occupied):
            for b, body in zip(m.atoms, bodies):
                links += [{"target": f"{v}.occ", "source": f"{body[0]}.occ",
                           **({} if occ[v] == occ[body[0]] else
                              {"factor": round(occ[v] / occ[body[0]], 7)})}
                          for v in b if v not in body]
        motion = None if m.free_motion else m.motion
        if len(keep) < 2 or len(bodies) == 1 and not (
                m.fixed or motion or any(m.occupied)
                or bodies[0][0] in waves and not m.free_waves):
            continue
        block = {"atoms": bodies[0]}
        if len(bodies) > 1:
            block["copies"] = bodies[1:]
        if m.fixed != (len(bodies) == 1):
            block["shape"] = "fixed" if m.fixed else "free"
        if m.free_waves:
            block["waves"] = "free"
            notes.append(f"{m.name}: atoms with waves of their own, so the displacement waves of "
                         "all its atoms are refined one by one")
        if m.free_motion:
            if m.motion or len(bodies) > 1:
                notes.append(f"{m.name}: U is modulated, so U of its atoms is refined one by one "
                             "and not as T, L and S or as that of its copies")
        elif motion:
            block["U"] = "tls"
            if not m.screw:
                notes.append(f"{m.name}: S of the T, L and S tensors is refined as well")
            motion = [motions.get((m.name.lower(), k), k) + 1 for k in range(len(bodies))]
            if len(set(motion)) < len(motion):
                block["motion"] = motion
        elif len(bodies) > 1 and len(keep) > 2:
            block["U"] = "same"
        if any(m.occupied):
            block["occ"] = "same"
        blocks.append(block)
    return blocks, links
