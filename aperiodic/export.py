"""Files for other programs: SHELXL and SHELXT (.ins, .hkl), SIR (.sir, .hkl), a CIF or PDB of the
model as it stands, for ISODISTORT and whatever else reads one, and powder patterns as columns.

Whatever a file cannot say is told in the notes, never dropped in silence."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import re

import numpy as np

from .project import Project, _write_cif, from_shelx, structure_from
from .restraints import Restraints
from .riding import parse_atom
from .shelx import _AFIX, _CENTRING, _TURNS
from .solvent import Solvent
from .structure import U_NAMES, XYZ, u_matrix
from .symmetry import parse_operation

WIDE = 99999.0                          # the largest intensity that %8.2f holds


def neutral(element):
    """Fe3+ is Fe there: a file with SFAC names elements."""
    return re.match(r"[A-Za-z]{1,2}", element).group(0).capitalize()


def contents(structure):
    out = {}
    for i, atom in enumerate(structure.atoms):
        name = neutral(atom.element)
        out[name] = out.get(name, 0.0) \
            + atom.occ * structure.share(atom) * atom.count * structure.multiplicity(i)
    return dict(sorted(out.items(), key=lambda v: (v[0] != "C", v[0] != "H", v[0])))


def _plain(project, program):
    """The structure, if these programs can know it."""
    st = project.structure
    if st.group.modulated or st.group.commensurate or st.subsystems:
        raise ValueError(f"{program} knows no modulated structures")
    if st.magnetic:
        raise ValueError(f"{program} knows no magnetic structures")
    if st.radiation == "electron" or project.sets:
        raise ValueError(f"{program}: one set of X-ray or neutron data, please")
    return st


# SHELX ----------------------------------------------------------------------------------
def lattice(operations):
    """LATT and the SYMM lines of a space group."""
    def one(v):
        return tuple(np.round(np.asarray(v, float) * 24).astype(int) % 24)
    shifts = {one(op.v[:3]) for op in operations if (op.R3 == np.eye(3)).all()}
    for number, names in _CENTRING.items():
        moves = [parse_operation(n).v[:3] for n in names]
        if number == 3:                                     # two more, and the inverse
            moves = [m * k for m in moves for k in (1, 2)]
        if number == 4:
            moves.append(moves[0] + moves[1])
        if shifts == {(0, 0, 0), *map(one, moves)}:
            break
    else:
        raise ValueError("SHELX has no lattice type for this centring: transform the cell first")
    inverse = [op for op in operations if (op.R3 == -np.eye(3)).all()]
    if inverse and one(np.zeros(3)) not in {one(op.v[:3]) for op in inverse}:
        raise ValueError("SHELX wants the origin on a centre of symmetry: move it there first, "
                         "with 'transform --origin'")
    seen, lines = {tuple(np.eye(3, dtype=int).ravel())}, []
    for op in operations:
        R = tuple(op.R3.astype(int).ravel())
        if R in seen or inverse and tuple(-v for v in R) in seen:
            continue
        seen.add(R)
        lines.append(",".join(str(op).split(",")[:3])
                     .replace("x1", "x").replace("x2", "y").replace("x3", "z").upper())
    return number if inverse else -number, lines


def _names(structure):
    """Labels of at most four characters, a letter first."""
    out, taken = {}, set()
    for atom in structure.atoms:
        name = re.sub(r"[^A-Za-z0-9]", "", atom.label)
        element = neutral(atom.element)
        if not name[:1].isalpha():
            name = element + name
        if len(name) > 4 or name.upper() in taken or name.upper() in _WORDS:
            name = next(f"{element}{c}" for c in _numbers(4 - len(element))
                        if f"{element}{c}".upper() not in taken)
        taken.add(name.upper())
        out[atom.label] = name
    return out


_WORDS = set("""TITL CELL ZERR LATT SYMM SFAC UNIT TEMP SIZE MERG FMAP PLAN BOND CONF LIST ACTA OMIT
SHEL HTAB EQIV FREE BIND CONN MPLA RTAB EXTI SWAT BASF TWIN HKLF WGHT FVAR AFIX HFIX PART RESI DFIX
DANG SADI FLAT CHIV SIMU DELU RIGU ISOR SAME SUMP EXYZ EADP MOVE ANIS NEUT DISP MOLE DEFS DAMP STIR
BLOC WIGL TIME END GRID SPEC MORE REM FRAG FEND LAUE CGLS ABIN PRIG XNPD""".split())


def _numbers(width):
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for k in range(1, 10**width):
        yield k
    for first in digits[10:]:
        for rest in (range(1, 10**(width - 1)) if width > 1 else ("",)):
            yield f"{first}{rest}"
    raise ValueError("too many atoms of one kind for names of four characters")


def _free_variables(project, structure, notes):
    """{parameter: SHELXL's code} of the held and the linked, and the free variables."""
    orders = {a.label: len(structure.stabilisers[i]) for i, a in enumerate(structure.atoms)}
    settings, codes, variables = project.settings, {}, []
    values = {n: v for a in structure.atoms for n, v in zip(
        (f"{a.label}.{k}" for k in a.names), a.get())}

    def share(name):                                        # of the site, in an occupancy
        return orders[name.rpartition(".")[0]] if name.endswith(".occ") else 1
    follows = {ln["target"]: (ln["source"], float(ln.get("factor", 1)),
                              float(ln.get("offset", 0) or 0)) for ln in settings.get("links") or []}
    links = {}
    for name, (source, a, b) in follows.items():
        while source in follows:                            # a chain, down to what is free
            source, a2, b2 = follows[source]
            a, b = a * a2, a * b2 + b
        links.setdefault(source, []).append((name, a, b))
    def held(name):
        return project.is_held(name)
    same = []                                               # EXYZ and EADP, where they say it all
    for word, those in (("EXYZ", XYZ), ("EADP", U_NAMES)):
        for a in structure.atoms:
            pairs = {t.rpartition(".")[0] for t, k, b in links.get(f"{a.label}.{those[0]}", ())}
            pairs = [t for t in pairs if t in orders and all(
                (f"{t}.{n}", 1.0, 0.0) in links.get(f"{a.label}.{n}", ()) for n in those)]
            for n in those if pairs else ():
                links[f"{a.label}.{n}"] = [v for v in links[f"{a.label}.{n}"]
                                           if v[0].rpartition(".")[0] not in pairs]
            if pairs:
                same.append((word, a.label, *pairs))
    for source, ends in links.items():
        if held(source):
            codes |= {n: 10 + values[n] / share(n) for n in (source, *(e[0] for e in ends))
                      if n in values}
            continue
        if not ends:
            continue
        ends = [(source, 1.0, 0.0), *ends]
        base = {round(-b / a, 9) for _, a, b in ends if b}
        if any(n not in values for n, *_ in ends) or len(base) > 1 or source in codes \
                or any(b and abs(-b / a) < 1e-9 for _, a, b in ends):
            notes.append(f"the links to {source}")
            continue
        base = base.pop() if base else 1.0
        k = len(variables) + 2
        mine = {}
        for name, a, b in ends:                 # a (base v) + b, with b = 0 or -a base
            c = a * base / share(name) if not b else b / share(name)
            if not 0 < c < 5:
                break
            mine[name] = (10 * k + c) if not b else -(10 * k + c)
        else:
            codes |= mine
            variables.append(values[source] / base)
            continue
        notes.append(f"the links to {source}")
    if settings.get("equations"):
        notes.append("the equations")
    for name, v in values.items():
        if name not in codes and name.endswith(".occ"):
            v = v / share(name)
            codes[name] = v + 10 if held(name) else v
        elif name not in codes and held(name) and name.split(".")[1] in (*XYZ, *U_NAMES, "Uiso"):
            codes[name] = v + 10
    return codes, variables, values, same


def _afix(block, structure, project):
    """AFIX m n and the distance of a riding block, or None."""
    if len(block.get("neighbours") or []) == 0:
        return None
    on = next(a for a in structure.atoms if a.label == block["on"])
    count, n = len(block["atoms"]), 3
    words = {k: block[k] for k in ("shape", "angle") if k in block}
    near = len(block["neighbours"])
    usual = {(1, 3): {}, (2, 2): {"angle": "shelx"}, (3, 1): {}}.get((count, near))
    if words == {"shape": "tetrahedral"} and usual is not None:
        words = usual                                       # the same but for a degree or two
    for m, (own, neighbours, usual) in _AFIX.items():
        hydrogens = {1: 1, 2: 2, 3: 3, 13: 3, 12: 6, 4: 1, 9: 2, 8: 1, 14: 1, 15: 1, 16: 1}.get(m)
        if hydrogens != count or own != words or neighbours not in (near, None) \
                or m in (3, 13, 8, 14) and (m in (8, 14)) != (neutral(on.element) in ("O", "S")):
            continue
        if "torsion" in block or block.get("length") == "free":
            n = 7 + (block.get("length") == "free") if "torsion" in block else 4
            if n > 4 and m not in _TURNS:
                continue
        d = block.get("distance")
        return f"AFIX {10 * m + n}" + (f" {d}" if d else "")
    return None


def write_shelx(project, stem, solve=False):
    """`stem`.ins and `stem`.hkl; with `solve` for SHELXT, which wants no atoms. Returns notes on
    what is left out."""
    st, notes = _plain(project, "SHELX"), []
    doc, settings = project.doc, project.settings
    number, symm = lattice(st.group.operations)
    centric = number > 0
    if st.radiation == "xray" and not st.wavelength:
        raise ValueError("SHELX: which 'wavelength'?")
    wavelength = st.wavelength or 1.0
    data = doc.get("data") or {}
    if data.get("wavelengths"):
        raise ValueError("SHELX: the reflections have wavelengths of their own")
    refl, factor = None, 1.0
    if data:
        bare = {k: v for k, v in data.items() if k not in ("merge", "friedel", "floor", "above")}
        refl, _ = Project({**doc, "data": {**bare, "merge": False}}, project.folder).reflections()
        parts = refl.components
        H = refl.H if parts is None else parts.of(np.arange(len(refl)), len(refl)).H
        if not np.allclose(H, np.round(H), atol=.02):
            raise ValueError("SHELX: the reflections have fractional indices")
        most = max(abs(refl.I).max(), refl.sigma.max())
        small = np.median(refl.sigma)
        if most >= WIDE or small < .1:                      # else the errors would be rounded away
            factor = min(WIDE / most, 10 / small if small > 0 else 1)
    else:
        notes.append("no reflections: the project has none")
    amount = contents(st) or {"C": 1.0}
    z = max(1, len(st.group))
    lines = [f"TITL {doc.get('title', Path(stem).name)}"[:76],
             "CELL {:.6g} {:.5f} {:.5f} {:.5f} {:.4f} {:.4f} {:.4f}".format(
                 wavelength, *st.cell.parameters),
             "ZERR {} {:.5f} {:.5f} {:.5f} {:.4f} {:.4f} {:.4f}".format(
                 z, *(project.cell_esd or [0] * 6)),
             f"LATT {number}", *(f"SYMM {s}" for s in symm)]
    if st.radiation == "neutron":
        lines.append("NEUT")
    lines += ["SFAC " + " ".join(amount), "UNIT " + " ".join(f"{v:.6g}" for v in amount.values())]
    twin = settings.get("twin") or {}
    five = refl is not None and refl.components is not None
    if solve:
        if five or twin.get("laws"):
            notes.append("the twinning: SHELXT takes the data as they are")
        lines += [f"HKLF {5 if five else 4}", "END"]
    else:
        lines += _model(project, st, amount, centric, five, factor, notes)
    Path(f"{stem}.ins").write_text("\n".join(map(_wrapped, lines)) + "\n", encoding="utf-8")
    if refl is not None:
        _write_hkl(f"{stem}.hkl", refl, factor)
    if st.solvent is not None and not solve:
        H = np.unique(np.vstack([st.solvent.listed, *([np.round(H[:, :3]).astype(int)]
                                                      if refl is not None else [])]), axis=0)
        H = H[st.solvent.has(H)[0]]
        Solvent.write(f"{stem}.fab", H, st.solvent.at(H))
    if refl is not None and not solve and doc.get("riding"):
        notes += _moved(st, stem)
    return notes


def _moved(st, stem):
    """The hydrogens that SHELXL's rules, as `import-shelx` has them, place elsewhere."""
    try:
        back = structure_from(from_shelx(f"{stem}.ins", f"{stem}.hkl"))
    except ValueError as e:
        return [f"read back, the file says: {e}"]
    there = {a.label.upper(): a.x for a in back.atoms}
    out = []
    for label, name in _names(st).items():
        x = next(a.x for a in st.atoms if a.label == label)
        far = np.linalg.norm((there[name.upper()] - x) @ st.cell.direct) \
            if name.upper() in there else 0
        if far > .1:
            out.append(f"{name} {far:.2f} A")
    return ["SHELXL finds the neighbours itself, and may place these elsewhere: " + ", ".join(out)
            ] if out else []


def _wrapped(line):
    """In lines of at most 76 characters, with = at the end where another follows."""
    out = []
    while len(line) > 76 and not line.startswith("TITL"):
        k = line.rindex(" ", 0, 74)
        out.append(line[:k] + " =")
        line = "     " + line[k + 1:]
    return "\n".join([*out, line])


def _model(project, st, amount, centric, five, factor, notes):
    settings, data = project.settings, project.doc.get("data") or {}
    names = _names(st)
    changed = [f"{a} = {b}" for a, b in names.items() if a.upper() != b.upper()]
    if changed:
        notes.append("names of more than four characters are new: " + ", ".join(changed[:8])
                     + (f" and {len(changed) - 8} more" if len(changed) > 8 else ""))
    if any(a.element != neutral(a.element) and a.element.title() != "D" for a in st.atoms) \
            and st.radiation == "xray":
        notes.append("the charges of the ions: SHELXL has neutral atoms")
    if project.doc.get("rigid"):
        notes.append("'rigid'")
    odd = [a.label for a in st.atoms if a.multipole or len(a.anharmonic)]
    if odd:
        notes.append("anharmonic displacements and multipoles of " + ", ".join(odd))
    if project.doc.get("hirshfeld"):
        notes.append("the calculated densities ('hirshfeld'): SHELXL has spherical atoms")
    odd = [a.label for a in st.atoms if a.shell]
    if odd:
        notes.append("the shell of " + ", ".join(odd) + ": it is one atom in the middle there")
    merge = data.get("merge", True)
    lines = ["L.S. 10", "BOND", "FMAP 2", "PLAN 5", "ACTA",
             "MERG " + ("0" if not merge else "3" if data.get("friedel", True) and not centric
                        else "2")]
    if five and merge:
        notes.append("that equivalents are averaged: with HKLF 5 SHELXL never does")
    if merge == "plain":
        notes.append("'merge: plain': SHELXL weights equivalents")
    least = data["above"] if "above" in data else -abs(data.get("floor", -100))
    if least != -1:                                     # what SHELXL does by itself
        lines.append(f"OMIT {2 * least:g}")
    if "above" in data and data.get("floor", 0) > data["above"]:
        notes.append("'floor', which SHELXL has only without a limit like 'above'")
    place = _Codes(st, names)
    if project.doc.get("bonds"):
        lines += _bonds(st, names, place)
    if st.tables:
        lines += _tables(st.tables, place)
    if st.restraints:
        lines += _restraints(st, names, place, notes)
    lines[0:0] = place.lines
    twin = settings.get("twin") or {}
    if five:
        lines.append("BASF " + " ".join(f"{f:.5f}" for f in twin.get("fractions") or []))
    elif twin.get("laws"):
        laws = [np.asarray(m, float) for m in twin["laws"]]
        turns = [np.linalg.matrix_power(laws[0], k) for k in range(1, len(laws) + 1)]
        if not all(np.allclose(a, b, atol=1e-3) for a, b in zip(laws, turns)):
            notes.append("the twin: its laws are not the powers of one, as TWIN has them")
        elif "overlap" in twin or any(abs(m - np.round(m)).max() > 1e-3 for m in laws):
            notes.append("the twin: only some of its spots coincide, which takes HKLF 5")
        else:
            lines += ["TWIN " + " ".join(f"{v:g}" for v in laws[0].T.ravel()) + f" {len(laws) + 1}",
                      "BASF " + " ".join(f"{f:.5f}" for f in twin["fractions"])]
    if settings.get("extinction"):
        if settings.get("extinction_model", "shelx") == "shelx":
            lines.append(f"EXTI {float(settings['extinction']) / factor:.6g}")
        else:
            notes.append("the extinction, which has another model")
    if st.solvent is not None:
        lines.append("ABIN")
    if settings.get("half_wave") or settings.get("third_wave"):
        notes.append("the half wavelength of the beam")
    if settings.get("batches"):
        notes.append("the scales of the batches")
    lines.append("WGHT " + " ".join(f"{float(w):.6g}" for w in settings.get("weights") or (.1, 0)))
    codes, variables, values, same = _free_variables(project, st, notes)
    scale = float(settings.get("scale") or 1) * factor**.5
    lines += [" ".join((word, *(names[a] for a in labels))) for word, *labels in same]
    lines.append("FVAR " + " ".join(f"{v:.6g}" for v in (scale, *variables)))

    ride, on = {}, {}
    for block in project.doc.get("riding") or []:
        word = _afix(block, st, project)
        if word:
            on.setdefault(block["on"], []).append((word, block))
        else:
            on.setdefault(block["on"], []).append((None, block))
            if block.get("neighbours") or block.get("shape"):
                notes.append(f"how {', '.join(block['atoms'])} ride on {block['on']}")
        if block.get("U"):
            ride |= dict.fromkeys(block["atoms"], (block["on"], float(block["U"])))
    atoms = {a.label: a for a in st.atoms}
    after = {h for blocks in on.values() for _, b in blocks for h in b["atoms"]}
    kinds = {e: k for k, e in enumerate(amount, 1)}

    def written(a, pivot=None):
        def code(name):
            full = f"{a.label}.{name}"
            return codes.get(full, values[full])
        text = f"{names[a.label]:<4s} {kinds[neutral(a.element)]} " \
            + " ".join(f"{code(c):.7f}" for c in XYZ) + f" {code('occ'):.6f}"
        if a.isotropic:
            if a.label in ride and ride[a.label][0] == pivot:
                return [f"{text} {-ride[a.label][1]:.3f}"]
            if a.label in ride:
                notes.append(f"the U of {a.label}, which follows {ride[a.label][0]}")
            return [f"{text} {code('Uiso'):.6f}"]
        U = [code(n) for n in U_NAMES]
        return [f"{text} {U[0]:.6f} {U[1]:.6f} =",
                "     " + " ".join(f"{v:.6f}" for v in (U[2], U[5], U[4], U[3]))]
    part = 0
    for a in st.atoms:
        if a.label in after:
            continue
        occ = codes[f"{a.label}.occ"]                       # of a free variable, or 1 less it
        here = a.part or (0 if abs(occ) < 15 or any(b.part for b in st.atoms) else
                          1 if occ > 0 else 2)
        if here != part:
            lines.append(f"PART {here}")
            part = here
        lines += written(a)
        for word, block in on.get(a.label, ()):
            hydrogens = [line for h in block["atoms"] for line in written(atoms[h], a.label)]
            lines += [word, *hydrogens, "AFIX 0"] if word else hydrogens
    return [*lines, *(["PART 0"] if part else []), f"HKLF {5 if five else 4}", "END"]


class _Codes:
    """Names of atoms for the instructions, with EQIV for those in other asymmetric units."""

    def __init__(self, structure, names):
        self.structure, self.names, self.known, self.lines = structure, names, {}, []

    def __call__(self, text):
        i, op, n = parse_atom(self.structure, text)
        name = self.names[self.structure.atoms[i].label]
        n = tuple(int(round(v)) for v in np.asarray(n)[:3])
        if not op and not any(n):
            return name
        if (op, n) not in self.known:
            self.known[op, n] = f"${len(self.known) + 1}"
            move = self.structure.group.operations[op]
            self.lines.append(f"EQIV {self.known[op, n]} " + ", ".join(
                "".join(f"{'+' if v > 0 else '-'}{c}" for v, c in zip(row, "xyz") if v).lstrip("+")
                + (("+" if v > 0 else "") + str(v) if v else "")
                for row, v in zip(move.R3, (Fraction(v).limit_denominator(24) + k
                                            for v, k in zip(move.v, n)))))
        return f"{name}_{self.known[op, n]}"


def _bonds(st, names, place):
    lines = [f"{word} {' '.join(sorted(map(place, pair), key=lambda v: '$' in v))}"
             for word, key in (("BIND", "join"), ("FREE", "cut")) for pair in st.bonds.get(key, ())]
    most, radius = st.bonds.get("most", {}), st.bonds.get("radius", {})
    return lines + [f"CONN {most.get(a.label, 12)}"
                    + (f" {radius[a.label]:g}" if a.label in radius else "") + f" {names[a.label]}"
                    for a in st.atoms if a.label in most or a.label in radius]


def _tables(given, place):
    chains = given.get("torsions") or []
    lines = ["CONF"] if chains == "all" else [f"CONF {' '.join(map(place, c))}" for c in chains]
    for plane in given.get("planes") or []:
        atoms = [*plane["atoms"], *(plane.get("with") or [])]
        lines.append(f"MPLA {len(plane['atoms'])} {' '.join(map(place, atoms))}")
    return lines + [f"RTAB T{k} {' '.join(map(place, row))}"
                    for k, row in enumerate(given.get("values") or [], 1)]


def _restraints(st, names, place, notes):
    """SHELXL's lines for the restraints, and notes on those that it has not."""
    lines, left = [], []
    for block, item in zip(st.restraints, Restraints(st).items):
        kind, target, esd = item["kind"], item["target"], item["esd"]
        groups = [" ".join(map(place, g)) for g in block.get("atoms") or []]
        esds = item.get("esds", [esd] * len(groups))
        if kind in ("distance", "apart") and target != "equal":
            sign = -1 if kind == "apart" else 1
            lines += [f"DFIX {sign * target:g} {s:g} {g}" for g, s in zip(groups, esds)]
        elif kind == "distance" and "ratio" not in item and "esds" not in item:
            lines.append(f"SADI {esd:g} {' '.join(groups)}")
        elif kind == "bump":
            lines.append(f"BUMP {esd:g}")
        elif kind == "planar":
            lines.append(f"FLAT {esd:g} {' '.join(map(place, block['planar']))}")
        elif kind == "similar_U" and target == "pairs":
            lines += [f"SIMU {esd:g} {esd:g} 99 {g}" for g in groups]
        elif kind in ("similar_U", "rigid_bond", "isotropic_U"):
            chosen = " ".join(names[a.label] for i, a in enumerate(st.atoms)
                              if any(i in pair for pair in item["atoms"]))
            lines.append({"similar_U": f"SIMU {esd:g} {esd:g} {block.get('within') or 2:g}",
                          "isotropic_U": f"ISOR {esd:g} {esd:g}",
                          "rigid_bond": f"{'RIGU' if item['shear'] else 'DELU'} {esd:g} {esd:g}"
                          }[kind] + f" {chosen}")
        elif kind == "chiral" and "esds" not in item:
            for g in groups:
                centre, *near = g.split()
                odd = sum(a.upper() > b.upper() for k, a in enumerate(near) for b in near[k + 1:]) % 2
                lines.append(f"CHIV {-target if odd else target:g} {esd:g} {centre}")
        else:
            left.append(kind + (" with a ratio" if "ratio" in item else ""))
    if left:
        notes.append("restraints: " + ", ".join(dict.fromkeys(left)))
    return lines


def _write_hkl(path, refl, factor):
    H, rows, number = refl.H, np.arange(len(refl)), refl.batch
    if refl.components is not None:
        parts = refl.components.of(rows, len(refl))
        H, rows = parts.H, parts.spot
        more = np.r_[rows[1:] == rows[:-1], False]
        number = np.where(more, -parts.domain, parts.domain)
    elif (number == number[0]).all():
        number = None
    H = np.round(H[:, :3]).astype(int)
    I, sigma = refl.I[rows] * factor, np.maximum(refl.sigma[rows] * factor, .01)
    with open(path, "w", encoding="utf-8") as fh:
        for k, h in enumerate(H):
            fh.write("%4d%4d%4d%8.2f%8.2f" % (*h, I[k], sigma[k])
                     + ("" if number is None else "%4d" % number[k]) + "\n")
        fh.write("   0   0   0    0.00    0.00" + ("" if number is None else "   0") + "\n")


# SIR ------------------------------------------------------------------------------------
def table_entry(operations):
    """gemmi's entry for this very setting, or None."""
    import gemmi
    return gemmi.find_spacegroup_by_ops(gemmi.GroupOps([gemmi.Op(
        ",".join(str(op).split(",")[:3]).replace("x1", "x").replace("x2", "y").replace("x3", "z"))
        for op in operations]))


def space_group_name(operations):
    """The Hermann-Mauguin symbol with blanks between its parts, None if the setting has none, and
    the choice of the origin if it is not the only one."""
    found = table_entry(operations)
    if found is None:
        return None, ""
    name, parts = found.hm, found.hm.split()
    if 3 <= found.number <= 15 and len(parts) == 4 and parts[1] == parts[3] == "1":
        name = f"{parts[0]} {parts[2]}"                    # b is the unique axis
    return name, found.ext.strip("\0 ")


def write_sir(project, stem):
    """`stem`.sir and `stem`.hkl for SIR2011, SIR2014 and later."""
    st, notes = _plain(project, "SIR"), []
    amount = contents(st)
    if not amount:
        raise ValueError("SIR needs the contents of the cell: the project has no atoms")
    data = project.doc.get("data")
    if not data:
        raise ValueError("the project has no 'data' block")
    refl, _ = Project({**project.doc, "data": {**data, "merge": False}},
                      project.folder).reflections()
    if refl.components is not None:
        raise ValueError("SIR takes no spots with several components")
    most = max(abs(refl.I).max(), refl.sigma.max())
    small = np.median(refl.sigma)
    factor = min(WIDE / most, 10 / small if small > 0 else 1) if most >= WIDE or small < .1 else 1
    refl.batch[:] = 1
    _write_hkl(f"{stem}.hkl", refl, factor)
    name, choice = space_group_name(st.group.operations)
    if not name:
        notes.append("the space group: this setting has no symbol, so SIR finds one itself")
    elif choice == "1":
        notes.append("the origin: SIR places it on the centre of symmetry (choice 2)")
    if (project.settings.get("twin") or {}).get("laws"):
        notes.append("the twinning")
    name_ = Path(stem).name
    lines = [f"%structure {name_}", f"%job {project.doc.get('title', name_)}", "%data",
             "   cell " + " ".join(f"{v:.6g}" for v in st.cell.parameters),
             *([f"   errors {' '.join(f'{v:.6g}' for v in project.cell_esd)}"]
               if any(project.cell_esd or ()) else []),
             *([f"   spacegroup {name}"] if name else []),
             "   content " + " ".join(f"{e} {max(1, round(v))}" for e, v in amount.items()),
             *([f"   wave {st.wavelength:.6g}"] if st.wavelength else []),
             f"   reflections {name_}.hkl", "   format (3i4,2f8.2)", "   fosquare", "%continue"]
    Path(f"{stem}.sir").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return notes


# CIF ------------------------------------------------------------------------------------
def write_model(structure, path, title):
    """The structure as it stands, without a refinement."""
    values = {f"{a.label}.{n}": v for a in structure.atoms for n, v in zip(a.names, a.get())}
    _write_cif(path, structure, values, {}, title, [])
    return []


# PDB ------------------------------------------------------------------------------------
def write_pdb(structure, path, title):
    """The atoms of the asymmetric unit, for programs that draw or hold molecules."""
    import gemmi
    if structure.group.modulated or structure.subsystems:
        raise ValueError("a PDB file knows no modulated structures")
    entry, notes = gemmi.Structure(), []
    entry.name = title
    entry.cell = cell = gemmi.UnitCell(*structure.cell.parameters)
    name, choice = space_group_name(structure.group.operations)
    if name:
        entry.spacegroup_hm = name
        if choice == "1":
            notes.append(f"the origin: {name} has two, this is choice 1")
    else:
        notes.append("the space group: this setting has no symbol")
    residue, orth = gemmi.Residue(), np.array(cell.orth.mat.tolist())
    residue.name, residue.seqid = "UNK", gemmi.SeqId("1")
    residue.het_flag = "H"
    star = np.linalg.norm(np.linalg.inv(orth), axis=1)
    for a in structure.atoms:
        atom = gemmi.Atom()
        atom.name, atom.element = a.label[:4], gemmi.Element(neutral(a.element))
        atom.pos = cell.orthogonalize(gemmi.Fractional(*a.x))
        atom.occ = a.occ
        U = np.eye(3) * a.U if a.isotropic else orth @ (
            u_matrix(a.U) * np.outer(star, star)) @ orth.T
        atom.b_iso = 8 * np.pi**2 * np.trace(U) / 3
        if not a.isotropic:
            atom.aniso = gemmi.SMat33f(*(U[i, j] for i, j in (
                (0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))))
        residue.add_atom(atom)
    long = [a.label for a in structure.atoms if len(a.label) > 4]
    if long:
        notes.append(f"labels of more than four letters, cut: {', '.join(long)}")
    if structure.magnetic:
        notes.append("the magnetic moments")
    chain, model = gemmi.Chain("A"), gemmi.Model(1)
    chain.add_residue(residue)
    model.add_chain(chain)
    entry.add_model(model)
    entry.write_pdb(str(path))
    return notes


# Powder patterns ------------------------------------------------------------------------
def write_pattern(pattern, path, title, gsas=False):
    """Position, counts and their uncertainty as columns; or as GSAS reads them (FXYE)."""
    rows = np.c_[pattern.x, pattern.y, pattern.sigma]
    if not gsas:
        np.savetxt(path, rows, fmt="%.6f %.8g %.6g")
        return
    from .pattern import Pattern
    if not isinstance(pattern, Pattern):
        raise ValueError("fxye: for constant wavelength only, since programs do not agree on what "
                         "the file means for times of flight; take xye")
    rows[:, 0] *= 100                       # hundredths of a degree
    n = len(rows)
    head = [f"{title[:80]:<80s}", f"BANK 1 {n} {n} CONS {rows[0, 0]:.4f} "
            f"{(rows[-1, 0] - rows[0, 0]) / max(n - 1, 1):.6f} 0 0 FXYE"]
    Path(path).write_text("\n".join(head + ["%15.6f %15.8g %15.6g" % tuple(r) for r in rows])
                          + "\n", encoding="utf-8")
