"""Read a SHELXL .ins/.res file into a Structure plus the links its free variables imply.

An atom C1 of residue 3 is called C1_3, as SHELXL itself writes it in a restraint. A name without
a residue belongs to the residue the instruction names (DFIX_3, DFIX_CF3 for every residue of the
class, DFIX_* for all), and to residue 0, which is no residue, if it names none.
"""
from __future__ import annotations

import re

import numpy as np

from .cell import Cell
from .geometry import Geometry
from .instructions import (HYDROGENS, anisotropic, bonds, chiral, fixed_hydrogens, included, local_symmetry,
                           moved, omitted, tables)
from .refine import Link
from .riding import atom_name
from .structure import U_NAMES, Atom, Structure
from .symmetry import SuperspaceGroup, _expression, parse_operation

_CENTRING = {1: [], 2: ["x+1/2,y+1/2,z+1/2"],
             3: ["x+2/3,y+1/3,z+1/3"], 4: ["x,y+1/2,z+1/2", "x+1/2,y,z+1/2"],
             5: ["x,y+1/2,z+1/2"], 6: ["x+1/2,y,z+1/2"], 7: ["x+1/2,y+1/2,z"]}
_IGNORED = set("""TITL UNIT L.S. CGLS PLAN FMAP BOND ACTA REM MORE TEMP SIZE LIST HTAB
WPDB TIME END DAMP WIGL MOLE GRID PRIG TWST""".split())
_TABLES = {"CONF", "MPLA", "RTAB"}
_NOTED = {"BLOC": "all parameters are refined at once", "STIR": "all data are used from the start",
          "XNPD": "U that are not positive definite are reported, not mended"}
_REFUSED = {"SWAT": "a model of the bulk solvent, for proteins",
            "HOPE": "an anisotropic scale, for proteins", "SPIN": "", "FEND": "",
            "ANSC": "an anisotropic scale; correct the data for absorption before",
            "ANSR": "an anisotropic scale; correct the data for absorption before",
            "BEDE": "density between the atoms: use `multipole` in the project",
            "LONE": "density between the atoms: use `multipole` in the project",
            "LAUE": "f' and f'' for each wavelength of a Laue experiment"}
_SUFFIXED = {"HFIX", "CHIV", "NCSY", "BIND", "FREE", "CONN", "OMIT", "ANIS", "BUMP", *_TABLES}

_RESTRAINT = {"DFIX", "DANG", "SADI", "FLAT", "SIMU", "DELU", "RIGU", "ISOR"}
_NUMBER = r"[-+]?(\d+\.?\d*|\.\d+)"
# AFIX m: our words, how many neighbours, and the X-H distance at room temperature by element
_CH = {"C": .98, "N": .91, "B": .98}
_CH2 = {"C": .97, "N": .90}
_CH3 = {"C": .96, "N": .89}
_FLAT = {"C": .93, "N": .86}
_OH = {"O": .82, "S": 1.20}
_AFIX = {1: ({}, 3, _CH), 2: ({"angle": "shelx"}, 2, _CH2), 3: ({}, 1, _CH3), 13: ({}, 1, _CH3),
         12: ({}, 1, _CH3), 4: ({"shape": "planar"}, 2, _FLAT), 9: ({"shape": "planar"}, 1, _FLAT),
         8: ({}, 1, _OH), 14: ({}, 1, _OH), 15: ({"shape": "apical"}, None, {"B": 1.10, "C": 1.10}),
         16: ({"shape": "apical"}, 1, {"C": .93}), 0: ({"shape": "given"}, 0, {})}
_TURNS = 0, 3, 8, 12, 13, 14


def _ring(n, side):
    a = 2 * np.pi * np.arange(n) / n
    return side / 2 / np.sin(np.pi / n) * np.stack([np.cos(a), np.sin(a), 0 * a], axis=1)


def _naphthalene(side):
    """Numbered as a figure of eight: the first six atoms are a hexagon, and so are the last six."""
    ring = _ring(6, side)
    out = _across(ring[4] - ring[1], ring[5] - ring[4])
    first = ring[:4]
    return np.concatenate([ring, first - 2 * ((first - ring[4]) @ out)[:, None] * out])


def _across(v, axis):
    axis = axis / np.linalg.norm(axis)
    v = v - v @ axis * axis
    return v / np.linalg.norm(v)


def _group_shape(m, side):
    """Cartesian coordinates of the ideal group of AFIX m6 and m9."""
    if m == 5:
        return _ring(5, side or 1.42)
    if m in (6, 7):
        return _ring(6, side or 1.39)
    if m == 10:
        inner = _ring(5, side or 1.42)
        out = np.linalg.norm(inner[0])
        return np.concatenate([inner, inner * (1 + 1.063 * (side or 1.42) / out)])
    return _naphthalene(side or 1.39)


def _riding(path, structure, groups, temperature):
    """`Riding` blocks of the AFIX groups [(code, distance, pivot, hydrogens, U factor)]."""
    g, out = Geometry(structure), []
    for code, distance, pivot, atoms, factor in groups:
        on = structure.atoms[pivot]
        block = {"atoms": [structure.atoms[i].label for i in atoms], "on": on.label}
        if code and code % 10 in (3, 4, 7, 8):
            words, count, usual = _AFIX[code // 10]
            element = re.match(r"[A-Za-z]+", on.element).group(0).capitalize()
            if not distance and code > 10:
                if element not in usual:
                    raise ValueError(f"{path}: AFIX {code} on {on.label} needs a distance")
                cold = 0 if temperature > -20 else .01 if temperature > -70 else .02
                distance = usual[element] + cold
            near = [b for b in g.neighbours(pivot, tolerance=.5)
                    if structure.atoms[b.image.atom].element.upper() not in ("H", "D")
                    and structure.atoms[atoms[0]].meets(structure.atoms[b.image.atom])]
            if code in (7, 8):
                count = 1
            if len(near) < (3 if count is None else count):
                raise ValueError(f"{path}: AFIX {code}: {on.label} has too few neighbours")
            block |= {"neighbours": [atom_name(structure, b.image.atom, b.image.op, b.n)
                                     for b in near[:count]], **words,
                      **({"distance": round(distance, 4)} if distance else {})}
            if code % 10 in (7, 8):
                block["torsion"] = "free"
            if code % 10 in (4, 8):
                block["length"] = "free"
        if factor:
            block["U"] = factor
        out.append(block)
    return out


class _Names:
    """Finds the atoms that an instruction means. `atoms` is a list of (label, element)."""

    def __init__(self, path, atoms, residues, codes=None):
        self.path, self.codes = path, codes or {}            # codes: {$1: 3_655}
        self.wrong = {}                                      # those that are no operation: why
        self.labels = [a.upper() for a, _ in atoms]
        self.atoms, self.residues = atoms, residues          # residues: {number: class}
        self.heavy = [a for a, e in atoms if e.upper() not in ("H", "D")]

    def meant(self, suffix):
        """The numbers of the residues that the end of an instruction's name stands for."""
        if not suffix:
            return [0]
        if suffix == "*":
            return sorted(self.residues)
        if suffix.isdigit():
            return [int(suffix)]
        out = [n for n, kind in self.residues.items() if kind == suffix.upper()]
        if not out:
            raise ValueError(f"{self.path}: there is no residue '{suffix}'")
        return out

    def find(self, word, residue=0, key=""):
        """C1, C1_$2, C1_3 or, in the residues before and after, C1_- and C1_+."""
        label, *ends = word.upper().split("_")
        code = None
        for end in ends:
            if end[:1] == "$":
                code = end
            elif end in ("+", "-"):
                residue += 1 if end == "+" else -1
            elif end.isdigit():
                residue = int(end)
            else:
                raise ValueError(f"{self.path}: {key}: no atom '{word}'")
        label += f"_{residue}" if residue else ""
        if code in self.wrong:
            raise ValueError(self.wrong[code])
        if label not in self.labels or code and code not in self.codes:
            raise ValueError(f"{self.path}: {key}: no atom '{label}'"
                             + (f" or no EQIV {code}" if code else ""))
        name = self.atoms[self.labels.index(label)][0]
        return f"{name} {self.codes[code]}" if code else name

    def all(self, words, residue=0, key=""):
        names = []
        words = " ".join(words).replace(">", " > ").replace("<", " < ").split()
        for k, word in enumerate(words):
            if word in "<>":
                if not 0 < k < len(words) - 1:
                    raise ValueError(f"{self.path}: {key}: {word} stands between two atoms")
                a, b = (self.labels.index(self.find(w, residue, key).split()[0].upper())
                        for w in (words[k - 1], words[k + 1]))
                if (a < b) != (word == ">"):
                    raise ValueError(f"{self.path}: {key}: {words[k - 1]} {word} {words[k + 1]} "
                                     "is empty")
                between = range(a + 1, b) if a < b else range(a - 1, b, -1)
                names += [self.atoms[i][0] for i in between if self.atoms[i][0] in self.heavy]
            elif word[0] == "$":
                kind, _, end = word[1:].upper().partition("_")
                there = self.residues if end == "*" else self.meant(end) if end else [residue]
                names += [a for a, e in self.atoms if e.upper() == kind and self.residue(a) in there]
            else:
                names.append(self.find(word, residue, key))
        return names

    @staticmethod
    def residue(label):
        end = label.rpartition("_")
        return int(end[2]) if end[0] and end[2].isdigit() else 0


def _restraint(path, key, suffix, words, names, defaults):
    """The blocks that one restraint instruction amounts to."""
    numbers, words = [], list(words)
    while words and re.fullmatch(_NUMBER, words[0]):
        numbers.append(float(words.pop(0)))
    sd, sf, su, ss = defaults

    def number(k, usual):
        return numbers[k] if len(numbers) > k else usual
    residues = names.meant(suffix)
    out = []
    for residue in residues:
        try:
            chosen = names.all(words, residue, key)
        except ValueError:
            if len(residues) == 1:
                raise
            continue                                 # not every residue has these atoms
        if key in ("DFIX", "DANG", "SADI"):
            pairs = [list(p) for p in zip(chosen[::2], chosen[1::2])]
            if len(chosen) % 2 or not pairs:
                raise ValueError(f"{path}: {key} needs pairs of atoms")
            if key == "SADI":
                out.append({"distance": "equal", "esd": number(0, sd), "atoms": pairs})
                continue
            esd = number(1, sd if key == "DFIX" else 2 * sd)
            if not numbers or not -15 < numbers[0] or not numbers[0]:
                raise ValueError(f"{path}: {key} needs a distance, or 10 m + p with the number m of a "
                                 "free variable")
            if numbers[0] < 0:
                out.append({"apart": -numbers[0], "esd": esd, "atoms": pairs})
            elif numbers[0] < 15:
                out.append({"distance": numbers[0], "esd": esd, "atoms": pairs})
            else:                                    # p times free variable m: see `_common`
                m = int((numbers[0] + 5) // 10)
                out.append({"variable": m, "ratio": numbers[0] - 10 * m, "esd": esd,
                            "atoms": pairs})
            continue
        if key == "FLAT":
            out.append({"planar": chosen, "esd": number(0, sf)})
            continue
        chosen = chosen or [a for a in names.heavy if not suffix or names.residue(a) == residue]
        if any(" " in n for n in chosen):
            raise ValueError(f"{path}: {key} on symmetry-equivalent atoms is not supported yet")
        if key == "SIMU":
            out.append({"similar_U": chosen, "esd": number(0, ss), "within": number(2, 2.0)})
        elif key == "ISOR":
            out.append({"isotropic_U": chosen, "esd": number(0, .1)})
        else:
            out.append({"rigid_bond": chosen, "esd": number(0, su if key == "DELU" else .004),
                        **({"shear": True} if key == "RIGU" else {})})
    return out


def _common(path, blocks, users, notes):
    """`blocks` with the distances that are multiples of one free variable gathered: where nothing
    else uses it, this says that their ratios are as given."""
    out, found = [], {}
    for b in blocks:
        if "variable" not in b:
            out.append(b)
            continue
        m = b["variable"]
        if m in users or m < 2:
            raise ValueError(f"{path}: a distance and other parameters share free variable {m}")
        if not b["ratio"] > 0:
            raise ValueError(f"{path}: DFIX with {b['ratio']:g} times free variable {m}")
        one = found.setdefault(m, {"distance": "equal", "ratio": [], "esd": [], "atoms": []})
        for pair in b["atoms"]:
            one["ratio"].append(round(b["ratio"], 6))
            one["esd"].append(b["esd"])
            one["atoms"].append(pair)
    for m, b in found.items():
        if len(b["atoms"]) < 2:
            notes.append(f"DFIX with free variable {m}: a single distance is not restrained by it")
            continue
        if set(b["ratio"]) == {b["ratio"][0]}:
            del b["ratio"]
        if len(set(b["esd"])) == 1:
            b["esd"] = b["esd"][0]
        out.append(b)
    return out


def _same(path, given, structure, names, defaults):
    """SAME: the 1,2 and 1,3 distances of the atoms it names, and of as many that follow it, are
    equal. Pairs that several instructions name are equal together. `given` holds (suffix, words,
    how many atoms stand before it)."""
    from .geometry import element
    order = [a for a, _ in names.atoms]
    equal = {}
    for suffix, words, start in given:
        words, esd = list(words), [defaults[0], 2 * defaults[0]]
        for k in range(2):
            if words and re.fullmatch(_NUMBER, words[0]):
                esd[k] = float(words.pop(0))
        residues = names.meant(suffix)
        if len(residues) > 1:
            raise ValueError(f"{path}: SAME needs the number of one residue, not '{suffix}'")
        first = [a for a in names.all(words, residues[0], "SAME") if a in names.heavy]
        second = [a for a in order[start:] if a in names.heavy][:len(first)]
        if len(first) < 2 or len(second) < len(first):
            raise ValueError(f"{path}: SAME: there are not enough atoms")
        if first == second:
            continue
        index = [order.index(a) for a in first]
        atoms = [structure.atoms[i] for i in index]
        x = np.array([a.x for a in atoms]) @ structure.cell.direct
        r = np.array([element(a).covalent_r for a in atoms])
        apart = np.linalg.norm(x[:, None] - x[None], axis=2)
        meet = np.array([[a.meets(b) for b in atoms] for a in atoms])
        bonded = (apart < r[:, None] + r + .5) & (apart > .1) & meet
        third = (bonded.astype(int) @ bonded.astype(int) > 0) & ~bonded
        for a in range(len(first)):
            for b in range(a):
                if bonded[a, b] or third[a, b]:
                    pairs = equal.setdefault((esd[int(third[a, b])], first[b], first[a]),
                                             [[first[b], first[a]]])
                    if [second[b], second[a]] not in pairs:
                        pairs.append([second[b], second[a]])
    return [{"distance": "equal", "esd": esd, "atoms": pairs}
            for (esd, _, _), pairs in equal.items()]


def _place(group, op, path):
    """Which operation of the group, and which lattice translation, the text `op` is."""
    whole = op                                      # parse_operation drops lattice translations
    shift = [_expression(part)[1] for part in whole.split(",")]
    op = parse_operation(whole)
    for k, mine in enumerate(group.operations):
        n = np.array(shift) - mine.v[:3]
        if (mine.R3 == op.R3).all() and abs(n - np.round(n)).max() < 1e-3:
            n = np.round(n).astype(int)
            if abs(n).max() < 5:
                return k, n
    raise ValueError(f"{path}: EQIV {whole} is not an operation of the space group")


def _misfit(path, element, numbers, radiation):
    """How far a scattering factor written out in SFAC is from ours, as a part of its largest."""
    from .scattering import scattering_factor
    s = np.linspace(0, .8, 9)
    if len(numbers) < 11:
        raise ValueError(f"{path}: SFAC {element}: fourteen numbers were expected")
    f = sum(a * np.exp(-b * s**2) for a, b in zip(numbers[:8:2], numbers[1:8:2])) + numbers[8]
    ours = scattering_factor(element, s, radiation, None,
                             (0, 0) if radiation == "xray" else None).real
    return float(abs(f - ours).max() / abs(ours).max())


def _own_factors(path, structure, given, dispersion, notes):
    """SFAC with scattering factors written out: accepted where they are ours, but for f' and f''.
    Those of electrons, which SHELXL does not have, tell that the data are of electrons."""
    if structure.radiation == "xray" and structure.wavelength and structure.wavelength < .1 and \
            sum(_misfit(path, *g, "electron") < .02 for g in given) > len(given) / 2:
        structure.radiation = "electron"
    for element, numbers in given:
        off = _misfit(path, element, numbers, structure.radiation)
        if off > (.4 if structure.radiation == "electron" else .02):
            raise ValueError(
                f"{path}: SFAC {element}: this scattering factor is not the usual one"
                + ("" if structure.radiation != "xray" or numbers[0] else
                   "; neutron data need NEUT"))
        if off > .02:
            notes.append(f"SFAC {element}: its factor for electrons differs from the one used here "
                         f"by up to {off:.0%} of its largest value")
        if structure.radiation == "xray" and element.upper() not in dispersion:
            for atom in structure.atoms:
                if atom.element == element:
                    atom.dispersion = tuple(numbers[9:11])


def _of_hklf(path, hklf):
    """Keys of `data` for the numbers of HKLF, which are n, s, a matrix and wt."""
    n, s, wt = int(hklf[0]), hklf[1] if len(hklf) > 1 else 1.0, hklf[11] if len(hklf) > 11 else 1.0
    if s <= 0 or wt <= 0:
        raise ValueError(f"{path}: HKLF with a scale of {s:g} and weights of {wt:g}")
    s = s * s if n == 3 else s                       # which there is one of F
    return {**({"wavelengths": True} if n == 2 else {}), **({"amplitudes": True} if n == 3 else {}),
            **({"factor": s} if s != 1 else {}), **({"sigma_factor": wt ** -.5} if wt != 1 else {})}


def read_ins(path):
    """Returns (structure, options): options holds scale, weights, links and fix."""
    text = included(path)
    text = re.sub(r"=[^\n]*\n\s+", " ", text)
    text = re.sub(r"(?<=\d)\(\d+\)(?=\s)", "", text)            # TEMP 25(2)
    cell = wavelength = cell_esd = None
    latt, symm, sfac, atoms, links, fix, fvar = 1, [], [], [], [], [], []
    weights, skipped, tied = (0.1, 0.0), [], []
    afix, groups, bodies, pivot, part, parts = (0,), [], [], None, 0, []
    temperature, restraints, equivalents, same = 20.0, [], {}, []
    basf, hklf, hklm, law, components = [], [4.0], np.eye(3), None, 2
    residue, residues, sums, extinction = 0, {0: ""}, [], None
    dispersion, factors_given, fragments, fragment = {}, {}, {}, None
    defaults, neutron, held = (.02, .1, .01, .04), False, []
    merg, whole, over = 2, {}, None                       # the occupancy on PART, and what AFIX sets
    limits, linked, notes, hfix, chiv, ncsy, bump = [], [], [], [], [], [], None
    move, anis, soft, listed, solvent = (0.0, 0.0, 0.0, 1.0), 0, [], [], None
    for line in text.splitlines():
        line = line.split("!")[0].rstrip()
        if not line or line[0].isspace():
            continue
        word, *rest = line.split()
        name, _, suffix = word.partition("_")
        key = name.upper()[:4]
        if fragment is not None:
            if key == "FEND":
                fragment = None
            elif key != "REM":
                fragments[fragment][1].append([float(v) for v in rest[1:4]])
            continue
        if suffix and key not in (*_RESTRAINT, "SAME", "EXYZ", "EADP", *_IGNORED, *_SUFFIXED):
            raise ValueError(f"{path}: {word} is not supported yet")
        if key == "CELL":
            wavelength, *p = map(float, rest)
            cell = Cell(*p)
        elif key == "ZERR":
            cell_esd = [float(v) for v in rest[1:7]]
        elif key == "LATT":
            latt = int(rest[0])
        elif key == "SYMM":
            symm.append(line[4:].strip())
        elif key == "SFAC":
            if len(rest) > 1 and re.fullmatch(_NUMBER, rest[1]):
                factors_given[len(sfac)] = [float(v) for v in rest[1:]]
                sfac.append(rest[0].lstrip("$").capitalize())
            else:
                sfac += [e.lstrip("$").capitalize() for e in rest]
        elif key == "MERG":
            merg = int(rest[0]) if rest else 2
        elif key == "NEUT":
            neutron = True
        elif key == "DISP":
            dispersion[rest[0].lstrip("$").upper()] = [float(v) for v in rest[1:3]]
        elif key == "FVAR":
            fvar += map(float, rest)
        elif key == "WGHT":
            weights = [*map(float, rest), *(0.1, 0.0, 0.0, 0.0, 0.0, 1 / 3)[len(rest):]]
            if abs(weights[5] - 1 / 3) < 1e-4:
                weights.pop()
                while len(weights) > 2 and not weights[-1]:
                    weights.pop()
            weights = tuple(weights)
        elif key in ("OMIT", "SHEL"):
            if key == "OMIT" and suffix:
                rest = [f"{w}_{suffix}" if "_" not in w and w[0].isalpha() else w for w in rest]
            limits.append((key, rest))
        elif key in ("BIND", "FREE", "CONN"):
            linked.append((key, suffix, rest))
        elif key == "HFIX":
            hfix.append((suffix, rest))
        elif key == "CHIV":
            chiv.append((suffix, rest))
        elif key == "NCSY":
            ncsy.append((suffix, rest))
        elif key == "BUMP":
            bump = abs(float(rest[0])) if rest else 0.0
        elif key == "MOVE":
            move = tuple([float(v) for v in rest[:4]] + [0.0, 0.0, 0.0, 1.0][len(rest[:4]):])
            if move[3] not in (1, -1):
                raise ValueError(f"{path}: MOVE ends with the sign 1 or -1")
        elif key == "ANIS":
            if rest and not rest[0].isdigit():
                soft.append((suffix, rest))
            else:
                anis = int(rest[0]) if rest else np.inf
        elif key == "SPEC":
            if not rest or abs(float(rest[0]) - .2) > 1e-6:
                notes.append("SPEC: here an atom is on a special position within "
                             f"{Structure.SITE_TOLERANCE:g} A of it")
        elif key in _NOTED:
            notes.append(f"{key}: {_NOTED[key]}")
        elif key in ("EXYZ", "EADP"):
            tied.append((key, suffix, rest))
        elif key == "TEMP":
            temperature = float(rest[0]) if rest else 20.0
        elif key == "RESI":
            number = next((int(v) for v in rest if v.lstrip("-").isdigit()), 0)
            kind = next((v for v in rest if not v.lstrip("-").isdigit()), "")
            if number < 0:
                raise ValueError(f"{path}: residue {number}")
            residue = number
            residues[number] = kind.upper()
        elif key == "PART":
            part = int(rest[0]) if rest else 0
            whole = {"occ": float(rest[1])} if len(rest) > 1 else {}
        elif key == "DEFS":
            defaults = tuple([float(v) for v in rest[:4]] + list(defaults[len(rest[:4]):]))
        elif key == "FRAG":
            fragment = int(rest[0]) if rest else 17
            axes = [float(v) for v in rest[1:7]]
            fragments[fragment] = Cell(*(axes or [1, 1, 1]), *([90] * (3 if len(axes) < 6 else 0))) \
                if len(axes) in (0, 3, 6) else None, []
            if fragments[fragment][0] is None:
                raise ValueError(f"{path}: FRAG has all of a cell or none")
        elif key == "AFIX":
            code = int(rest[0]) if rest else 0
            m, n = divmod(code, 10)
            ideal = m in (5, 6, 7, 10, 11) or m in fragments
            if not (code in (0, 1, 2, 3) or n in (3, 4) and m in _AFIX
                    or n in (7, 8) and m in _TURNS
                    or n in (6, 9) and (m == 0 or ideal)
                    or n == 5 and (m == 0 or ideal) and bodies):
                raise ValueError(f"{path}: AFIX {code} is not supported yet")
            afix = code, float(rest[1]) if len(rest) > 1 else None
            over = {k: float(v) for k, v in zip(("occ", "U"), rest[2:4])
                    if float(v) != {"occ": 11, "U": 10.08}[k]}
            if n in (3, 4, 7, 8):
                groups.append([*afix, pivot, []])
            elif code and n in (6, 9):
                shape = None
                if m in fragments:
                    frame, x = fragments[m]
                    shape = np.array(x) @ frame.direct
                elif m:
                    shape = _group_shape(m, afix[1])
                bodies.append((n == 9, shape, []))
        elif key == "BASF":
            basf += [float(v) for v in rest]
        elif key == "TWIN":
            numbers = [float(v) for v in rest]
            law = np.reshape(numbers[:9], (3, 3)).T if len(numbers) >= 9 else -np.eye(3)
            components = int(numbers[9]) if len(numbers) > 9 else 2
            if len(numbers) not in (0, 9, 10) or abs(components) < 2:
                raise ValueError(f"{path}: TWIN has nine numbers, and perhaps a tenth")
        elif key == "EXTI":
            extinction = float(rest[0]) if rest else 0.0
        elif key == "ABIN":
            solvent = [int(float(v)) for v in rest[:2]]
        elif key == "SUMP":
            sums.append([float(v) for v in rest])
        elif key == "EQIV":
            equivalents[rest[0].upper()] = "".join(rest[1:])
        elif key == "SAME":
            same.append((suffix, rest, len(atoms)))
        elif key in _TABLES:
            listed.append((key, suffix, rest))
        elif key in _RESTRAINT:
            restraints.append((key, suffix, rest))
        elif key in _REFUSED:
            raise ValueError(f"{path}: {key} is not supported" + (
                f": {_REFUSED[key]}" if _REFUSED[key] else ""))
        elif key == "HKLF":
            hklf = [float(v) for v in rest] or [4.0]
            if hklf[0] not in (2, 3, 4, 5):
                raise ValueError(f"{path}: HKLF {hklf[0]:g} is not supported, only 2, 3, 4 and 5"
                                 + ("; for a powder make a project with a pattern"
                                    if hklf[0] == 6 else ""))
            if len(hklf) > 2:
                if len(hklf) < 11:
                    raise ValueError(f"{path}: HKLF has all nine numbers of its matrix or none")
                hklm = np.reshape(hklf[2:11], (3, 3)).T          # ours acts on rows
            break
        elif key == "END":
            break
        elif key in _IGNORED:
            continue
        elif len(rest) >= 4 and re.fullmatch(r"\d+", rest[0]):
            numbers = [float(v) for v in rest[1:]] + [11.0, .05][len(rest) - 4:]
            if "occ" in {**whole, **(over or {})}:
                numbers[3] = (over or {}).get("occ", whole.get("occ"))
            if "U" in (over or {}):
                numbers[4:] = [over["U"]]
            if move != (0.0, 0.0, 0.0, 1.0):
                numbers = moved(path, word, numbers, move)
            atoms.append((f"{word}_{residue}" if residue else word, int(rest[0]), numbers))
            parts.append(part)
            here, code = len(atoms) - 1, afix[0]
            hydrogen = sfac[int(rest[0]) - 1].upper() in ("H", "D")
            if anis and not hydrogen and len(numbers) == 5:
                atoms[-1] = (*atoms[-1][:2], anisotropic(numbers, cell))
                anis -= 1
            if code % 10 in (3, 4, 7, 8):
                groups[-1][3].append(here)
                continue
            if code in (1, 2):
                held.append((here, code))
            elif code:
                _, shape, members = bodies[-1]
                if shape is None or len(members) < len(shape):
                    members.append(here)
            if not hydrogen:
                pivot = here
        else:
            skipped.append(word)
    if cell is None:
        raise ValueError(f"{path}: no CELL")
    if solvent is not None:                  # the free variables that scale and damp it
        if any(not 0 <= k <= len(fvar) for k in solvent):
            raise ValueError(f"{path}: ABIN names a free variable that FVAR does not set")
        solvent = {key: fvar[k - 1] for key, k in zip(("scale", "U"), solvent) if k}
        if solvent:
            notes.append("ABIN: the scale and the U of the solvent are held at the values of their "
                         "free variables")
    centring = _CENTRING[abs(latt)]
    group = SuperspaceGroup(symm + centring + (["-x,-y,-z"] if latt > 0 else []))

    def decode(v, name):
        """SHELXL's 10*m + p coding: a value, and what ties it."""
        m = int(np.sign(v) * ((abs(v) + 5) // 10))
        if m == 0:
            return v, None
        rest = v - 10 * m
        if m == 1:
            return rest, "fixed"
        k = abs(m)
        if k > len(fvar):
            raise ValueError(f"{path}: {name} uses free variable {k}, which FVAR does not set")
        value = rest * fvar[k - 1] if m > 0 else rest * (fvar[k - 1] - 1)
        return value, (k, rest if m > 0 else -rest, 0.0 if m > 0 else 1.0)

    first = Structure(cell, group, [Atom(n, sfac[t - 1], [decode(c, n)[0] for c in p[:3]], part=q)
                                    for (n, t, p), q in zip(atoms, parts)])
    names = _Names(path, [(a.label, a.element) for a in first.atoms], residues)
    for name, op in equivalents.items():
        try:
            k, n = _place(group, op, path)
        except ValueError as e:                 # which matters only if a restraint names it
            names.wrong[name] = str(e)
        else:
            names.codes[name] = f"{k + 1}_{''.join(str(5 + v) for v in n)}"
    first.bonds = joined = bonds(path, linked, names)
    for suffix, words in soft:
        for a in [a for n in names.meant(suffix) for a in names.all(words, n, "ANIS")]:
            k = names.labels.index(a.upper())
            atoms[k] = (*atoms[k][:2], anisotropic(atoms[k][2], cell))
    on_pivot = {}
    if hfix:
        busy = {pivot for *_, pivot, members in groups if members}
        counts = {m: _AFIX[m][1] for m in HYDROGENS}
        light = next((k for k, e in enumerate(sfac, 1) if e.upper() in ("H", "D")), None)
        if light is None:
            raise ValueError(f"{path}: HFIX needs H among the elements of SFAC")
        for code, distance, pivot, U, placed in fixed_hydrogens(path, hfix, names, first, busy,
                                                                counts):
            groups.append([code, distance, pivot, list(range(len(atoms), len(atoms) + len(placed)))])
            occ = atoms[pivot][2][3]
            if code // 10 == 12:                # two halves of a disordered methyl
                occ = 10 + (occ - 10) / 2 if 5 < occ < 15 else occ / 2
            for label, x in placed:
                if U < 0:
                    on_pivot[len(atoms)] = pivot
                atoms.append((label, light, [*map(float, x), occ, U]))
                parts.append(parts[pivot])
            if code % 10 in (7, 8):
                notes.append(f"HFIX {code} on {atoms[pivot][0]}: started from the geometry, not from "
                             "the density")
        names = _Names(path, [(n, sfac[t - 1]) for n, t, _ in atoms], residues, names.codes)

    out, users, factors = [], {}, {}
    # SHELXL's occupancy includes the site symmetry; ours is the chemical one
    probe = Structure(cell, group, [Atom(n, sfac[t - 1], [decode(c, n)[0] for c in p[:3]], part=q)
                                    for (n, t, p), q in zip(atoms, parts)])
    for k, (name, t, p) in enumerate(atoms):
        order = len(probe.stabilisers[k])
        x = []
        for c, v in zip("xyz", p[:3]):
            value, tie = decode(v, name)
            x.append(value)
            if tie == "fixed":
                fix.append(f"{name}.{c}")
            elif tie:
                users.setdefault(tie[0], []).append((f"{name}.{c}", *tie[1:]))
        occ, tie = decode(p[3], name)
        if tie == "fixed" or tie is None and p[3] == 0:
            fix.append(f"{name}.occ")
        elif tie:
            users.setdefault(tie[0], []).append((f"{name}.occ", tie[1] * order, tie[2]))
        U = p[4:10]
        if len(U) == 6:
            U = [U[0], U[1], U[2], U[5], U[4], U[3]]        # SHELXL lists 23 13 12
        elif -5 < U[0] < -0.5:
            on = on_pivot[k] if k in on_pivot else max(
                (i for i in range(k) if len(atoms[i][2]) > 5 or atoms[i][2][4] > 0), default=None)
            if on is None:
                raise ValueError(f"{path}: {name} has a riding U but follows no atom")
            factors[k] = on, -U[0]
            U = .05
        else:
            U = U[0]
        coded = [decode(v, name) for v in np.atleast_1d(U)]
        U = [v for v, _ in coded] if len(coded) > 1 else coded[0][0]
        for u, (_, tie) in zip(U_NAMES if len(coded) > 1 else ["Uiso"], coded):
            if tie == "fixed":
                fix.append(f"{name}.{u}")
            elif tie:
                users.setdefault(tie[0], []).append((f"{name}.{u}", *tie[1:]))
        element = sfac[t - 1]
        out.append(Atom(name, element, x, U, occ * order, part=parts[k],
                        dispersion=None if neutron else dispersion.get(element.upper())))
    for i, code in held:
        fix += [f"{out[i].label}.{n}" for n in out[i].names if code == 1 or n not in "xyz"]
    for members in users.values():
        # value = a v (or a (1 - v)): tie every user of a free variable to the first
        (first, a0, c0), *others = members
        for name, a, c in others:
            same_way = c == c0
            factor = a / a0 * (1 if same_way else -1)
            links.append(Link(name, first, factor, 0.0 if same_way else a))
    data, dropped = omitted(path, limits, wavelength)
    upper = {a.label.upper(): a for a in out}
    for key, number, labels in [(key, n, labels) for key, suffix, labels in tied
                                for n in names.meant(suffix)]:
        first, *others = [upper[v.upper()] for v in names.all(labels, number, key)]
        for other in others:
            shared = [n for n in first.names if (n in "xyz") == (key == "EXYZ") and n != "occ"
                      and n in other.names]
            links += [Link(f"{other.label}.{n}", f"{first.label}.{n}") for n in shared]
    for words in dropped:                               # they stay in the list, without scattering
        for a in names.all(words, 0, "OMIT"):
            atom = upper[a.upper()]
            atom.occ = 0.0
            used = {n for u in users.values() for n, *_ in u}
            fix += [f"{a}.{n}" for n in atom.names if f"{a}.{n}" not in fix]
            if used & {f"{a}.{n}" for n in atom.names}:
                raise ValueError(f"{path}: OMIT {a}, which uses free variables")
    radiation = "neutron" if neutron else "xray"
    structure = Structure(cell, group, out, radiation, wavelength, bonds=joined)
    blocks = []
    for code, distance, on, members in groups:
        if on is None or not members:
            raise ValueError(f"{path}: AFIX {code} without an atom to ride on, or atoms that ride")
        if code == 3:                                   # the same shifts as the atom before
            links += [Link(f"{out[i].label}.{c}", f"{out[on].label}.{c}",
                           offset=float(out[i].x[k] - out[on].x[k]))
                      for i in members for k, c in enumerate("xyz")]
            continue
        mine = {factors.get(i) for i in members}
        together = len(mine) == 1 and None not in mine and {f[0] for f in mine} == {on}
        blocks.append((code, distance, on, members, next(iter(mine))[1] if together else None))
        for i in members if together else ():
            del factors[i]
    for on, factor in dict.fromkeys(factors.values()):
        blocks.append((None, None, on, [i for i, f in factors.items() if f == (on, factor)], factor))
    if neutron and any(code and not distance for code, distance, *_ in blocks):
        raise ValueError(f"{path}: AFIX without a distance is not supported for neutrons")
    riding = _riding(path, structure, blocks, temperature) if blocks else []
    rigid = []
    for grows, shape, members in bodies:
        if len(members) < (2 if shape is None else len(shape)):
            raise ValueError(f"{path}: a rigid group (AFIX) has too few atoms")
        rigid.append({"atoms": [out[i].label for i in members],
                      "shape": "fixed" if shape is None else np.round(shape, 5).tolist(),
                      **({"size": "free"} if grows else {})})
    given = _same(path, same, structure, names, defaults) if same else []
    given += _common(path, [b for key, suffix, words in restraints
                            for b in _restraint(path, key, suffix, words, names, defaults)],
                     users, notes)
    if chiv:
        given += chiral(path, chiv, names, structure, defaults[1])
    if ncsy:
        given += local_symmetry(path, ncsy, names, structure)
    if bump is not None:
        given.append({"bump": ["*", *(a.label for a in out if a.element.upper() in ("H", "D"))],
                      "esd": bump or defaults[0]})
    for target, esd, *terms in sums:
        total, value = {}, target
        for c, k in zip(terms[::2], terms[1::2]):
            if len(terms) % 2 or int(k) not in users:
                raise ValueError(f"{path}: SUMP: nothing in the structure uses free variable "
                                 f"{k:g}")
            name, a, ends = users[int(k)][0]
            total[name] = total.get(name, 0) + (-c if ends else c) / a
            value -= c if ends else 0
        given.append({"sum": total, "value": value, "esd": esd})
    fix = [f for f in fix if not any(f in (f"{a}.x", f"{a}.y", f"{a}.z")
                                     for b in riding if "neighbours" in b for a in b["atoms"])]
    structure = Structure(cell, group, out, radiation, wavelength, riding=riding, restraints=given,
                          rigid=rigid, bonds=joined, tables=tables(listed, names, notes))
    _own_factors(path, structure, [(sfac[k], v) for k, v in factors_given.items()], dispersion,
                 notes)
    centric = group.centric()
    if merg == 4 and not centric and not neutron:                  # f'' counts as zero
        from .scattering import scattering_factor
        for atom in out:
            if not atom.dispersion:
                ends = [scattering_factor(atom.element, np.zeros(1), "xray", wavelength, d)[0].real
                        for d in (None, (0, 0))]
                atom.dispersion = ends[0] - ends[1],
            atom.dispersion = float(atom.dispersion[0]), 0.0
    laws = None
    if law is not None:
        half = abs(components) // (1 if components > 0 else 2)
        laws = [np.linalg.matrix_power(law, k) for k in range(half)]
        laws = [t.tolist() for t in (laws + [-t for t in laws] if components < 0 else laws)[1:]]
        basf = basf or [1 / (len(laws) + 1)] * len(laws)
        if len(basf) != len(laws) or hklf[0] == 5:
            raise ValueError(f"{path}: TWIN with {len(laws) + 1} components, and BASF with "
                             f"{len(basf)} numbers")
    return structure, {"scale": fvar[0] if fvar else None, "weights": weights, "links": links,
                       "fix": fix, "skipped": skipped, "cell_esd": cell_esd,
                       # without TWIN and HKLF 5 these are the scales of the batches after the first
                       "fractions": basf if hklf[0] == 5 else [],
                       "extinction": extinction, "solvent": solvent, "merge": merg != 0 and hklf[0] not in (2, 5),
                       "data": data | _of_hklf(path, hklf), "notes": notes,
                       "friedel": centric or merg in (3, 4),
                       "twin": {"laws": laws, "fractions": basf} if laws else None,
                       "batches": basf if basf and hklf[0] != 5 and not laws else None,
                       "hklf": int(hklf[0]), "transform": hklm.tolist()}
