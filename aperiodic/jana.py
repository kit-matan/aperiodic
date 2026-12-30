"""Read a Jana2020 (or Jana2006) structure into a project document.

A Jana structure is a set of files with one name:
    .m50  cell, modulation vector, symmetry, atom types, twin laws and refinement commands
    .m40  scale factors and atoms, each value with a flag 1 when Jana refines it
    .m41  powder: background, peak shape, and the refined cell of every phase
    .m90  the reflections or the profile that Jana refines against

What Aperiodic cannot describe is refused. What it describes differently or leaves out without
changing the structure (rigid planes, extinction, corrections of the profile) is listed in `notes`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from fractions import Fraction
from itertools import product
from math import factorial
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from .anharmonic import SIZE
from .cell import CELL, Cell
from .composite import Subsystem
from .equations import Equation, written
from .fundamental import EMISSION
from .multipole import NAMES, ORDER, projector
from .pattern import TofPattern, monomials
from .powder import _indices, strain_symmetry
from .refine import end
from .riding import atom_name
from .symmetry import SuperspaceGroup, _expression

CENTRING = {"P": [], "A": ["0 1/2 1/2"], "B": ["1/2 0 1/2"], "C": ["1/2 1/2 0"],
            "I": ["1/2 1/2 1/2"], "F": ["0 1/2 1/2", "1/2 0 1/2", "1/2 1/2 0"],
            "R": ["2/3 1/3 1/3", "1/3 2/3 2/3"], "X": []}
# Lande factors of the free trivalent ions, for form factors <j0> + (2 - g)/g <j2>
LANDE = {"Ce": 6 / 7, "Pr": 4 / 5, "Nd": 8 / 11, "Sm": 2 / 7, "Gd": 2.0, "Tb": 3 / 2,
         "Dy": 4 / 3, "Ho": 5 / 4, "Er": 6 / 5, "Tm": 7 / 6, "Yb": 8 / 7}
# equation : name[atom] = factor*name[atom] + offset, or offset - name[atom]
EQUATION = re.compile(r"equation:(\w+)\[([^]]+)\]=(-?[\d.]+(?=[-+]))?([-+]?(?:[\d.]+\*)?)"
                      r"([a-z]\w*)\[([^]]+)\]([-+][\d.]+)?", re.I)
# fixed value number name[atom], or equation : name[atom] = number
VALUE = re.compile(r"fixedvalue(?P<v1>-?[\d.]+?)(?P<n1>[a-z]\w*)\[(?P<p1>[^]]+)\]"
                   r"|equation:(?P<n2>\w+)\[(?P<p2>[^]]+)\]=(?P<v2>-?[\d.]+)", re.I)
PARAMETER = {"mx0": "mx", "my0": "my", "mz0": "mz", "t40": "x40",
             "u11": "U11", "u22": "U22", "u33": "U33", "u12": "U12", "u13": "U13", "u23": "U23",
             "uiso": "Uiso", "ai": "occ_"}
DEG = 180 / np.pi
FWHM2 = 8 * np.log(2)


class _Lines:
    """The numbers of .m40 and .m41: six to a line in columns of nine, flags from column 61."""

    def __init__(self, lines, where):
        self.lines, self.k, self.where = lines, 0, where

    def line(self):
        if self.k >= len(self.lines):
            raise ValueError(f"{self.where}: ends too early")
        self.k += 1
        return self.lines[self.k - 1]

    def take(self, n):
        """n numbers and their refinement flags."""
        values, flags = [], []
        while len(values) < n:
            text = self.line()
            m = min(6, n - len(values))
            try:
                values += [float(text[9 * i:9 * i + 9].strip() or 0) for i in range(m)]
            except ValueError as e:
                raise ValueError(f"{self.where}, line {self.k}: expected {m} numbers: "
                                 f"{text!r}") from e
            flags += _flags(text[60:], m)
        return values, flags


def _flags(text, n):
    text = text.strip()
    return [c == "1" for c in text[:n].ljust(n, "0")]


def _words(tokens, start=1):
    """'key value key value' of a header line."""
    return dict(zip(tokens[start::2], tokens[start + 1::2]))


@dataclass
class _Phase:
    name: str
    cell: list = None
    cell_esd: list = None
    dimension: int = 3
    qi: list = field(default_factory=list)         # irrational and rational parts
    qr: list = field(default_factory=list)
    waves: dict = field(default_factory=dict)
    lattice: str = "P"
    vectors: list = field(default_factory=list)
    operations: list = field(default_factory=list)
    types: list = field(default_factory=list)      # (element, words of its line)
    twins: list = field(default_factory=list)      # index laws of the domains after the first
    magnetic: bool = False
    atoms: list = field(default_factory=list)
    flags: dict = field(default_factory=dict)      # atom label -> flags in Atom.names order
    mmax: int = 0
    cell_links: list = field(default_factory=list)     # equations between a, b and c
    equations: list = field(default_factory=list)      # those that are no links
    molecules: list = field(default_factory=list)
    euler: bool = False                                # the kind of angles of its molecules
    supercell: list = field(default_factory=list)      # of a commensurate structure
    t0: float = 0.0              # or one for each modulation vector
    parts: int = 1                                     # subsystems of a composite crystal
    wmatrix: list = field(default_factory=list)        # rows of W of those after the first

    @property
    def subsystems(self):
        if self.parts == 1:
            return []
        W = np.reshape(self.wmatrix, (self.parts - 1, self.dimension, self.dimension))
        return [np.eye(self.dimension, dtype=int).tolist(), *np.round(W).astype(int).tolist()]

    @property
    def q(self):
        """The modulation vector, or rows of several."""
        out = np.zeros((self.dimension - 3, 3))
        for part in (self.qi, self.qr):
            out[:len(part)] += np.reshape(part, (-1, 3))
        return out[0] if len(out) == 1 else out

    def basis(self, part=1):
        """The cell and the modulation vector of a part of a composite crystal."""
        if part == 1:
            return Cell(*self.cell), self.q
        shared = SimpleNamespace(dimension=self.dimension, d=self.dimension - 3,
                                 vectors=np.atleast_2d(self.q))
        own = Subsystem(Cell(*self.cell), shared, np.array(self.subsystems[part - 1]))
        return Cell(*own.cell.parameters), own.q               # x along its own a, z along c*

    @property
    def harmonics(self):
        """The waves by number; the first are the modulation vectors unless the file says so."""
        d = self.dimension - 3
        waves = {k + 1: row for k, row in enumerate(np.eye(d, dtype=int).tolist())} | self.waves
        if sorted(waves) != list(range(1, len(waves) + 1)):
            raise ValueError("the numbers of the 'wave' lines have a gap")
        return [waves[k] for k in sorted(waves)]


def _read(path):
    return Path(path).read_text(encoding="latin-1").splitlines()


def _number(text):
    return float(Fraction(text)) if "/" in text else float(text)


def read_m50(path):
    """Phases, and the commands of Refine."""
    phases, commands, inside = [_Phase("")], [], False
    matrix = []                          # where the rows that follow belong
    lines = _read(path)
    stars = next((k for k, ln in enumerate(lines) if ln.startswith("****")), len(lines))
    for number, line in enumerate(lines[:stars], 1):
        t = line.split()
        if not t:
            continue
        ph, key = phases[-1], t[0].lower()
        if matrix:
            matrix.pop().append([float(v) for v in t])
        elif key == "phase":
            if ph.cell is None:
                phases.pop()
            phases.append(_Phase(re.sub(r"[\s:/*#]+", "_", " ".join(t[1:]))))
        elif key == "cell":
            ph.cell = [float(v) for v in t[1:7]]
        elif key == "esdcell":
            ph.cell_esd = [float(v) for v in t[1:7]]
        elif key == "ndim":
            ph.dimension = int(t[1])
            ph.parts = int(_words(t).get("ncomp", _words(t, 2).get("ncomp", 1)))
        elif key == "wmatrix":
            matrix = [ph.wmatrix] * ph.dimension * (ph.parts - 1)
        elif key in ("qi", "qr"):
            getattr(ph, key).append([_number(v) for v in t[1:4]])
        elif key == "lattice":
            ph.lattice = t[1].upper()
        elif key == "lattvec":
            ph.vectors.append(t[1:])
        elif key == "symmetry":
            ph.operations.append(t[1:])
        elif key == "atom":
            ph.types.append((t[1], _words(t, 2)))
        elif key == "magnetic":
            ph.magnetic = t[1] != "0"
        elif key == "twin":
            matrix = [ph.twins] * 3 * (int(t[1]) - 1)
        elif key == "commen":
            ph.supercell.append([int(v) for v in t[1:4]])
        elif key == "tzero":
            t0 = [_number(v) for v in t[1:ph.dimension - 2]]
            ph.t0 = t0[0] if len(t0) == 1 else t0
        elif key in ("ffcore", "ffval", "nslater", "zslater") and ph.types:
            ph.types[-1][1][key] = [float(v) for v in t[1:]]
    for line in lines[stars:]:
        t = line.strip()
        if t.lower() == "refine":
            inside = True
        elif t.lower().startswith("end refine"):
            break
        elif inside and t.startswith("&") and commands:
            commands[-1] += t[1:] if line.startswith("  &") and commands[-1][-1] != " " else t[1:]
        elif inside and t and not t.startswith("!"):
            commands.append(t + (" " if line.endswith(" ") else ""))
    for ph in phases:
        if ph.cell is None or not ph.operations:
            raise ValueError(f"{path}: no cell or no symmetry")
        if max(len(ph.qi), len(ph.qr)) > ph.dimension - 3:
            raise ValueError(f"{path}: more modulation vectors than ndim says")
        if ph.lattice not in CENTRING:
            raise ValueError(f"{path}: unknown lattice '{ph.lattice}'")
        if len(ph.wmatrix) != ph.dimension * (ph.parts - 1):
            raise ValueError(f"{path}: {ph.parts} composite parts, but their W matrices are missing")
        ph.twins = np.reshape(ph.twins, (-1, 3, 3)).tolist()
        if len(ph.supercell) == 1:
            ph.supercell = np.diag(ph.supercell[0]).tolist()
        if ph.supercell and np.linalg.det(ph.supercell) < 0:
            ph.supercell = [ph.supercell[k] for k in (1, 0, 2)]
    return phases, [c.strip() for c in commands]


def read_m40(path, phases, notes, blocks=1):
    """Fill the atoms of the phases; returns for each data block the scales, of which the
    last are the twin fractions, and the extinction with its flags."""
    r, counted = _Lines(_read(path), path), 6
    if r.lines and r.lines[0].strip().lower() == "commands":
        r.line()
        while (words := r.line().lower().split()) != ["end"]:
            if words[:1] == ["maxsc"]:       # the scales, and as the last the twin fractions
                counted = int(words[1])
            elif words[:1] == ["wave"] and len(phases) == 1:
                phases[0].waves[int(words[1])] = [int(v) for v in words[2:]]
            elif words:
                notes.append(f"'{' '.join(words)}' at the top of the .m40 file")
    from .jana_molecules import read_molecule
    # for each phase the atoms and molecules, of each part of a composite crystal in turn, then
    # the numbers of atoms and positions of each molecule
    counts, sizes = [], []
    for ph in phases:
        c = [int(v) for v in r.line().split()]
        parts = [part for part, n in enumerate(c[1:2 * ph.parts:2], 1) for _ in range(n)]
        if parts and 1 not in parts:
            notes.append("rigid molecules in the second part of the composite only: Jana2020 "
                         "itself calculates them as if they were in the first")
        ph.euler = c[2 * ph.parts + 1:2 * ph.parts + 2] != [1]
        counts.append(c)
        sizes.append([([int(v) for v in r.line().split()], part) for part in parts])
    # the scales, overall parameters and extinction; the number of lines depends on the version
    top = [r.line()]
    atom = re.compile(r"\S.{7} *\d+ +-?\d+[ \d]* +-?\d*\.\d{6}")
    loose = any(counts[0][:2 * phases[0].parts:2])
    first = atom if loose else re.compile(r"[A-Za-z]")       # a molecule's name
    while r.k < len(r.lines) and not first.match(r.lines[r.k]) and not r.lines[r.k].startswith("-"):
        top.append(r.line())
    if len(top) % blocks:
        raise ValueError(f"{path}: {len(top)} lines before the first atom do not fit {blocks} data "
                         "blocks")
    each, heads = len(top) // blocks, []
    for k in range(blocks):
        lines = top[k * each:(k + 1) * each]
        n = -(-counted // 6)
        mosaic = _Lines(lines[n + 2:], path).take(6) if lines[n + 2:] else ([0.0] * 6, [False] * 6)
        heads.append((_Lines(lines, path).take(counted)[0], mosaic))
    for ph, c in zip(phases, counts):
        for part, n in enumerate(c[:2 * ph.parts:2], 1):
            for _ in range(n):
                _read_atom(r, ph, notes)
                if ph.parts > 1:
                    ph.atoms[-1]["subsystem"] = part
    for ph, molecules in zip(phases, sizes):              # after the atoms of all phases
        ph.molecules = [read_molecule(r, ph, size, notes, part) for size, part in molecules]
    return heads


def _read_atom(r, ph, notes):
    line = r.line()
    label = line[:8].strip()
    where = f"{r.where}, atom {label}"
    try:
        kind, itf, extra = int(line[8:11]), int(line[11:14]), int(line[14:17].strip() or 0)
        occ, *x = (float(line[18 + 9 * k:27 + 9 * k]) for k in range(4))
        element, words = ph.types[kind - 1]
    except (ValueError, IndexError) as e:
        raise ValueError(f"{r.where}, line {r.k}: not an atom: {line!r}") from e
    waves = [0, 0, 0]
    if ph.dimension > 3 and line[60:].strip():
        waves = [int(v) for v in line[60:].split()[1:4]]
        if line[60:].split()[0].strip("0") not in ("", "1"):
            raise ValueError(f"{where}: sawtooth and zigzag modulation cannot be read; write them "
                             "as Legendre polynomials")
        if len(line[60:].split()) > 4 and any(int(v) for v in line[60:].split()[4:] if v.isdigit()):
            raise ValueError(f"{where}: modulated anharmonic parameters are not supported")
    text = r.lines[r.k] if r.k < len(r.lines) else ""
    U = r.take(6)[0]
    f = _flags(text[60:], 10)
    a = {"label": label, "element": element, "x": x, "U": U if itf > 1 else U[0], "occ": occ}
    # flags in the order of Atom.names: occ, x, U, anharmonic, disp, U_mod, occ_mod, moment,
    # crenel
    own, occupation, moments, crenel = f[:4] + (f[4:] if itf > 1 else f[4:5]), [], [], []
    if itf > 2:
        a["anharmonic"] = {}
        for letter in list(SIZE)[:itf - 2]:
            a["anharmonic"][letter], fl = r.take(SIZE[letter])
            own += fl
    legendre = False
    if waves[0]:
        text = r.lines[r.k] if r.k < len(r.lines) else ""
        legendre = "legendre" in text.lower()
        other = re.search(r"[a-z-]*ort[a-z]*|saw\S*|x-harm\S*", text[9:60].lower())
        if other:
            raise ValueError(f"{where}: {other.group(0)} modulation functions are not supported")
        (width,), (fw,) = r.take(1)
        if legendre or "crenel" in text.lower() or line[60:].split()[0].startswith("1"):
            d = ph.dimension - 3         # with several vectors one crenel along each of them
            if waves[0] > d:
                raise ValueError(f"{where}: occupational waves on top of a crenel are not "
                                 "supported")
            if waves[0] < d:
                raise ValueError(f"{where}: with {d} modulation vectors Jana2020 needs a crenel "
                                 "along each of them, and leaves the atom out without")
            if d == 1:
                (centre, _), (fc, _) = r.take(2)
                a["crenel"], crenel = [centre, width], [fc, fw]
            else:                        # `width`, their product, is not used by Jana itself
                a["crenel"] = []
                for _ in range(d):
                    strip, fl = r.take(2)
                    a["crenel"].append(strip)
                    crenel += fl
        else:                            # Jana multiplies the average occupancy into the waves
            a["occ"], own[0] = width * occ, own[0] or fw
            a["occ_mod"] = []
            for _ in range(waves[0]):
                (s, c), fl = r.take(2)
                a["occ_mod"].append({"sin": [s * occ], "cos": [c * occ]})
                occupation += fl
    first, last = ("odd", "even") if legendre else ("sin", "cos")
    # with several vectors Jana's polynomials are all along x4, here each strip has its own
    empty = ph.dimension - 4 if legendre else 0
    if waves[1]:
        a["disp"] = []
        for _ in range(waves[1]):
            v, fl = r.take(6)
            a["disp"] += [{first: v[:3], last: v[3:]}] + [{first: [0.0] * 3}] * empty
            own += fl + [False] * 6 * empty
    if waves[2]:
        if itf < 2:
            raise ValueError(f"{where}: a modulated isotropic U is not supported")
        a["U_mod"] = []
        for _ in range(waves[2]):
            (s, fs), (c, fc) = r.take(6), r.take(6)
            a["U_mod"] += [{first: s, last: c}] + [{first: [0.0] * 6}] * empty
            own += fs + fc + [False] * 12 * empty
    if any(waves):
        phason, _ = r.take(1)
        if phason[0]:
            raise ValueError(f"{where}: a phason displacement parameter is not supported")
    poles = []
    if extra and not ph.magnetic:
        a["multipole"], poles = _read_multipole(r, ph, element, words, extra, where)
        if any(waves):
            raise ValueError(f"{where}: modulated multipoles are not supported")
    elif extra:
        polar = r.k < len(r.lines) and r.lines[r.k][27:60].split() == ["1"]
        a["ion"] = words.get("atmag", element)
        if words.get("atmagj", "j0").lower() == "j0j2":
            metal = re.match("[A-Z][a-z]?", element).group(0)
            if metal in LANDE:
                a["g"] = round(LANDE[metal], 6)
                if a["ion"] == "Dy3+":
                    notes.append("Jana's own <j0> + c <j2> table of Dy3+, which is 1.133 instead "
                                 "of 1 at Q = 0: moments come out larger here")
            else:
                notes.append(f"{label}: <j0> + c <j2> form factor; set 'g' of the atom")
        a["moment"], moments = r.take(3)
        if extra > 1:
            a["moment_mod"] = []
        for _ in range(extra - 1):
            v, fl = r.take(6)
            a["moment_mod"].append({"sin": v[:3], "cos": v[3:]})
            moments += fl
        if polar:                        # length, azimuth from a, angle from c
            if abs(np.array(ph.cell[3:5]) - 90).max() > 1e-3:
                raise ValueError(f"{where}: polar moments need alpha = beta = 90")
            g = np.radians(ph.cell[5])

            def crystal(v):
                m, phi, theta = v[0], *np.radians(v[1:])
                x, y = m * np.sin(theta) * np.cos(phi), m * np.sin(theta) * np.sin(phi)
                return [x - y / np.tan(g), y / np.sin(g), m * np.cos(theta)]
            a["moment"] = crystal(a["moment"])
            for wave in a.get("moment_mod", ()):
                wave.update({k: crystal(v) for k, v in wave.items()})
            moments = [any(moments[k:k + 3]) for k in range(0, len(moments), 3) for _ in "xyz"]
    if label in ph.flags:
        raise ValueError(f"{r.where}: two atoms are called '{label}'")
    ph.atoms.append(a)
    ph.flags[label] = own + occupation + moments + crenel + poles
    magnetic = extra if ph.magnetic else 0
    ph.mmax = max(ph.mmax, 1 if any(waves) or magnetic > 1 else 0, *waves, magnetic - 1)


def _read_multipole(r, ph, element, words, extra, where):
    """Kappa (extra = 1) or multipole parameters up to l = extra - 2, and their flags. The atoms
    that give the axes stay as Jana writes them; `_structure` finds them."""
    (_, Pv, *kappas), flags = r.take(3 + (extra > 1))
    block = {"Pv": Pv, "kappa": kappas[0]}
    valence = words.get("ffval", [])
    if valence and valence[0] == -2:                 # one Slater function: r^n exp(-zeta r)
        block["valence"] = {"n": int(valence[1]), "zeta": valence[2]}
    elif valence and min(valence) >= 0:
        # populations of 1s, 2s, 2p, 3s, 3p, 3d ... in Jana's order
        shells = ["1s", "2s", "2p", "3s", "3p", "3d", "4s", "4p", "4d", "4f", "5s", "5p", "5d"]
        if any(valence[len(shells):]) or any(n and k not in ORDER
                                             for k, n in zip(shells, valence)):
            raise ValueError(f"{where}: valence shells beyond 5p are not supported")
        block["valence"] = {k: n for k, n in zip(shells, valence) if n}
    else:
        raise ValueError(f"{where}: this kind of valence density is not supported")
    if extra == 1:
        return block, flags[1:]
    count = (extra - 1) ** 2
    if count > len(NAMES):
        raise ValueError(f"{where}: multipoles beyond l = 4 are not supported")
    t = r.line().split()
    if len(t) != 4 or not re.fullmatch("[xyz]{2}", t[2]):
        raise ValueError(f"{where}: cannot read the local axes {' '.join(t)!r}")
    P, own = r.take(count)
    block |= {"kappa1": kappas[1], "lmax": extra - 2,
              "deformation": {"n": [int(v) for v in words["nslater"]][:extra - 1],
                              "zeta": words["zslater"][:extra - 1]},
              "axes": dict(zip(t[2], t[:2])), "symmetry": t[3],
              "P": {n[1:]: v for n, v in zip(NAMES, P) if v}}
    return block, flags[1:] + own


def _symmetry(ph):
    """Operations as strings, the last entry the time reversal."""
    n = ph.dimension
    axes = ["x", "y", "z"] if n == 3 else [f"x{k}" for k in range(1, n + 1)]
    out = []
    for op in ph.operations:
        time = "+1"
        if op[-1].lower() in ("m", "-m"):
            time, op = ("-1" if op[-1].startswith("-") else "+1"), op[:-1]
        if len(op) != n:
            raise ValueError(f"symmetry operation {' '.join(op)}: expected {n} coordinates")
        out.append(",".join(op) + (f",{time}" if ph.magnetic else ""))
    if ph.vectors:
        centring = ph.vectors
    else:
        centring = [v.split() for v in CENTRING[ph.lattice]]
    for v in centring:
        shift = [Fraction(t).limit_denominator(48) for t in v] + [Fraction(0)] * (n - len(v))
        if any(shift):
            out.append(",".join(f"{a}+{s}" if s else a for a, s in zip(axes, shift))
                       + (",+1" if ph.magnetic else ""))
    return out


def _structure(ph, cell=None, q=None):
    """The document of one phase and its Structure; occupancies become chemical ones."""
    from .project import structure_from
    doc = {"cell": list(cell or ph.cell)}
    if ph.dimension > 3:
        rows = [[round(float(v), 7) for v in row] for row in np.atleast_2d(ph.q if q is None else q)]
        doc["q"] = rows[0] if len(rows) == 1 else rows
        if len(rows) > 1:
            doc["waves"] = ph.harmonics
    if ph.supercell:
        doc["commensurate"] = {"t0": ph.t0, "supercell": ph.supercell}
    if ph.parts > 1:
        doc["subsystems"] = ph.subsystems
    doc["symmetry"], doc["atoms"] = _symmetry(ph), ph.atoms
    st = structure_from({**doc, "atoms": [{k: v for k, v in a.items() if k != "multipole"}
                                          for a in ph.atoms]})
    atoms = {a["label"].lower(): a for a in ph.atoms}
    for a in ph.atoms:
        axes = a.get("multipole", {}).get("axes", {})
        for axis, word in axes.items():
            name, _, code = word.partition("#")
            if name.lower() not in atoms:
                raise ValueError(f"{a['label']}: no atom {word} for the local axes")
            axes[axis] = _image(ph, st, atoms[name.lower()], code, a) if code \
                else atoms[name.lower()]["label"]
    for k, a in enumerate(ph.atoms):       # Jana counts per general position
        factor = len(st.stabilisers[k])
        a["occ"] = round(a["occ"] * factor, 6)
        for wave in a.get("occ_mod", ()):
            wave["sin"], wave["cos"] = [wave["sin"][0] * factor], [wave["cos"][0] * factor]
    return doc, structure_from(doc)


def _image(ph, st, atom, code, near=None):
    """The atom moved by a code like s3t1,0,1, as `parse_atom` reads it. Without a translation it
    is the image next to the atom `near`, if that is given."""
    m = re.fullmatch(r"(?:s(\d+))?(?:t([-+\d]+),([-+\d]+),([-+\d]+))?", code.lower())
    if not m or not 1 <= int(m[1] or 1) <= len(ph.operations):
        raise LookupError(f"{atom['label']}#{code}")
    op = [t for t in ph.operations[int(m[1] or 1) - 1] if t.lower() not in ("m", "-m")][:3]
    R, v = zip(*(_expression(t) for t in op))
    R, v = np.array(R)[:, :3], np.array(v) + [int(t or 0) for t in m.groups()[1:]]
    for k, mine in enumerate(st.group.operations):
        n = v - mine.v[:3]
        if (mine.R3 == R).all() and abs(n - np.round(n)).max() < 1e-3:
            if near is not None and m[2] is None:
                x = R @ atom["x"] + mine.v[:3] - near["x"]
                n = min((shift - np.round(x) for shift in np.indices((3, 3, 3))
                         .reshape(3, -1).T - 1),
                        key=lambda shift: np.linalg.norm((x + shift) @ st.cell.direct))
            try:
                index = [a["label"] for a in ph.atoms].index(atom["label"])
                return atom_name(st, index, k, np.round(n).astype(int))
            except ValueError:
                break
    raise LookupError(f"{atom['label']}#{code}")


# Refinement commands -------------------------------------------------------------------
def _commands(ph, doc, st, commands, notes, suffix=None):
    """Read the commands of Refine: riding atoms and restraints go into `doc`; returns links and
    the names that ride. What cannot be said becomes a note."""
    from .jana_molecules import rigid_blocks, spelled_out
    from .project import structure_from
    bare = {k: doc[k] for k in ("cell", "q", "waves", "commensurate", "subsystems", "symmetry",
                                "atoms")
            if k in doc}
    atoms = {a["label"]: a for a in ph.atoms}
    lower = {k.lower(): k for k in atoms}
    index = {a["label"]: k for k, a in enumerate(ph.atoms)}
    names = {a.label: a.names for a in st.atoms}
    out, taken = [], set()
    riding, factors, restraints, motions = [], {}, [], {}
    halves = []
    positions = {f"{m.name}#{k + 1}".lower(): (m, k) for m in ph.molecules
                 for k in range(len(m.atoms))}

    def find(pattern):
        pattern = pattern.lower()
        if suffix:
            head, _, number = pattern.rpartition("_")
            if head and number.isdigit():
                if number != suffix:
                    return []
                pattern = head
            elif suffix != "1":            # a name without number means the first phase
                return []
        if pattern in lower:
            return [lower[pattern]]
        return [v for k, v in lower.items() if fnmatchcase(k, pattern)]

    def place(word, near=None):
        """An atom, perhaps moved: C9#s3t1,0,1. None when it belongs to another phase. Without
        a translation it is the image next to the atom `near`, if that is given."""
        name, _, code = word.partition("#")
        found = find(name)
        if len(found) != 1:
            if found or suffix is None:
                raise LookupError(word)
            return None
        if not code:
            return found[0]
        return _image(ph, st, atoms[found[0]], code, near and atoms[near])

    def ride(t):
        """keep hydro shape PIVOT neighbours hydrogens NEIGHBOURS... distance HYDROGENS..."""
        shape, count = t[2].lower(), int(t[4])
        one = shape.startswith("apic")
        hydrogens = 1 if one else int(t[5])
        k = (5 if one else 6) + count
        words = [place(t[3])]
        words += [place(w, words[0]) for w in (*t[k - count:k], *t[k + 1:k + 1 + hydrogens])]
        if None in words:
            return
        if len(words) != 1 + count + hydrogens:
            raise LookupError(t[-1])
        block = {"atoms": words[1 + count:], "on": words[0], "neighbours": words[1:1 + count],
                 "shape": {"tri": "planar", "tet": "tetrahedral", "api": "apical"}[shape[:3]],
                 "distance": float(t[k])}
        if count == 3:                          # opposite the sum of the three directions
            block["shape"] = "apical"
        new = structure_from({**bare, "riding": [block]}).atoms
        moved = max(np.linalg.norm((new[index[h]].x - atoms[h]["x"]) @ st.cell.direct)
                    for h in block["atoms"])
        if moved > .05:
            notes.append(f"'{' '.join(t)}' moves the hydrogen by {moved:.2f} A")
        riding.append(block)

    def restrain(t):
        """distfix value esd A B; C D; and the same for angles and torsion angles"""
        text = " ".join(t[1:])
        m = re.match(r"(=|[-+]?\d*\.?\d+) +(\d*\.?\d+) +(.*)", text)
        size = {"distfix": 2, "anglefix": 3, "torsfix": 4}[t[0].lower()]
        if not m:
            raise LookupError(text)
        groups = [[place(w) for w in g.split()] for g in m[3].split(";") if g.strip()]
        if any(len(g) != size for g in groups):
            raise LookupError(text)
        groups = [g for g in groups if None not in g]
        if groups:
            restraints.append({{2: "distance", 3: "angle", 4: "torsion"}[size]:
                               "equal" if m[1] == "=" else float(m[1]),
                               "esd": float(m[2]), "atoms": groups})

    def tie(target, source, factor=1.0, offset=0.0):
        if target in taken:
            return
        taken.add(target)
        link = {"target": target, "source": source}
        if factor != 1:
            link["factor"] = round(factor, 7)
        if offset:
            link["offset"] = round(offset, 7)
        out.append(link)

    def same(a, b, pick):
        """b's parameters chosen by `pick` follow a's; False when the two atoms differ in kind."""
        wanted = [n for n in names[b] if pick(n)]
        if set(wanted) != {n for n in names[a] if pick(n)}:
            return False
        for n in wanted:
            tie(f"{b}.{n}", f"{a}.{n}")
        return True

    def equation(text):
        """Any other equation, between parameters of single atoms: x[O2] = 2*x[O1]*y[O3]"""
        def name(m):
            atom = find(m[2])
            if not atom and suffix:
                raise LookupError
            mine = {n.lower(): n for n in names[atom[0]]} if len(atom) == 1 else {}
            n = PARAMETER.get(m[1].lower(), m[1]).lower()
            if n not in mine or n.startswith("x40"):
                raise ValueError(m[0])
            return written(f"{atom[0]}.{mine[n]}")
        done = Equation(re.sub(r"(\w+)\[([^]]+)\]", name, text))
        if done.target in taken:
            raise ValueError(text)
        taken.add(done.target)
        ph.equations.append(done.text)

    for said, command in spelled_out(commands, ph.molecules):
        t = command.split()
        key = t[0].lower()
        if key == "restric" and t[1].lower() in positions and t[2] in ("2", "4", "12") \
                and all(w.lower() in positions for w in t[3:]) and (len(t) == 4 or t[2] == "12"):
            members = [positions[w.lower()] for w in [t[1], *t[3:]]]
            if t[2] != "4":
                first, k0 = members[0]
                motions.update({(m.name.lower(), k): k0 for m, k in members[1:]})
                for m, k in members[1:]:         # which now has the flags of the first
                    for a, b in zip(first.atoms[k0], m.atoms[k]):
                        ph.flags[b] = [ph.flags[a][j] if n[0] == "U" else f
                                       for j, (n, f) in enumerate(zip(names[b], ph.flags[b]))]
            if t[2] != "12":                     # the sum of the occupancies is kept
                halves.append([m.atoms[k] for m, k in members])
        elif key == "restric" and len(t) > 2 and t[2].isdigit():
            code = int(t[2])
            members = list(dict.fromkeys(m for p in [t[1], *t[3:]] for m in find(p)))
            if len(members) < 2:
                continue
            shared = {0: "none", 3: "Pv|kappa", 15: "Pv|kappa1?|P[0-4].*"}.get(code // 100)
            code, ok = code % 100, shared is not None
            what = code % 10
            sums = code < 10                         # the sum of the occupancies is kept
            pick = {1: lambda n: n[0] in "xyzU" and n[:3] != "x40",
                    2: lambda n: n[0] == "U", 3: lambda n: n[0] == "U",
                    4: lambda n: False}.get(what)
            if not ok or pick is None:
                notes.append(f"'{said}'")
                continue
            ok = all([same(members[0], m, lambda n: pick(n) or re.fullmatch(shared, n))
                      for m in members[1:]])
            if sums and len(members) == 2:
                a, b = members
                ratio = len(st.stabilisers[index[b]]) / len(st.stabilisers[index[a]])
                tie(f"{b}.occ", f"{a}.occ", -ratio, atoms[b]["occ"] + ratio * atoms[a]["occ"])
            elif sums:
                ok = False
            if not ok:
                notes.append(f"part of '{said}'")
        elif key == "keep" and len(t) > 5 and t[1].lower() == "hydro":
            try:
                ride(t)
            except (LookupError, ValueError):
                notes.append(f"'{said}'")
        elif key in ("distfix", "anglefix", "torsfix"):
            try:
                restrain(t)
            except LookupError:
                notes.append(f"'{said}'")
        elif key == "keep" and len(t) > 5 and t[1].lower() == "adp" and t[2].lower() == "riding":
            parent, hydrogens = find(t[3]), [h for w in t[5:] for h in find(w)]
            if len(parent) == 1 and hydrogens:
                for h in hydrogens:
                    if "Uiso" in names[h]:
                        factors[h] = parent[0], float(t[4])
                    else:
                        notes.append(f"'{said}'")
        elif ph.molecules and re.fullmatch(r"fixed value 0 s.*\[.*#.*\]", command.lower()):
            pass                                 # S of a molecule; `rigid_blocks` tells
        elif key == "fixed" and len(t) > 2 and t[1].lower() in ("xyz", "u", "all", "ai"):
            what = {"xyz": lambda n: n[0] in "xyz" and n[:3] != "x40", "u": lambda n: n[0] == "U",
                    "ai": lambda n: n.startswith("occ"), "all": lambda n: True}[t[1].lower()]
            for label in (m for p in t[2:] for m in find(p)):
                ph.flags[label] = [f and not what(n) for n, f in zip(names[label],
                                                                     ph.flags[label])]
        elif key == "equation" and (m := EQUATION.fullmatch(command.replace(" ", ""))):
            (n1, a1, first, factor, n2, a2, offset) = m.groups()
            factor = {"": 1, "+": 1, "-": -1}.get(factor, factor.rstrip("*"))
            a1, a2 = find(a1), find(a2)
            if not a1 or not a2:
                if not suffix:
                    notes.append(f"'{said}'")
                continue
            n1, n2 = PARAMETER.get(n1.lower(), n1), PARAMETER.get(n2.lower(), n2)
            a1, a2, factor, offset = a1[0], a2[0], float(factor), float(offset or 0)
            offset += float(first or 0)
            if n1 not in names[a1] or n2 not in names[a2] or (
                    st.group.commensurate and "x40" in (n1, n2)):
                notes.append(f"'{said}'")
                continue
            n1, n2 = ("t40" if n == "x40" else n for n in (n1, n2))
            tie(f"{a1}.{n1}", f"{a2}.{n2}", factor, offset)
        elif m := VALUE.fullmatch(command.replace(" ", "")):
            number, (name, pattern) = float(m["v1"] or m["v2"]), (m["n1"], m["p1"]) \
                if m["n1"] else (m["n2"], m["p2"])
            name = PARAMETER.get(name.lower(), name.lower())
            chosen = [a for a in st.atoms if a.label in find(pattern) and name in a.names]
            if not chosen or any(abs(a.get()[a.names.index(name)] - number) > 1e-6
                                 for a in chosen):
                if find(pattern) or not suffix:
                    notes.append(f"'{said}'")
                continue
            for a in chosen:
                ph.flags[a.label][a.names.index(name)] = False
        elif key == "equation" and (m := re.fullmatch(r"equation:([abc])=([abc])",
                                                      command.replace(" ", ""), re.I)):
            if not suffix or suffix == "1":
                ph.cell_links.append(m.groups())
        elif key == "equation" and "[" in command:
            try:
                equation(command.partition(":")[2])
            except LookupError:                  # of another phase
                pass
            except ValueError:
                notes.append(f"'{said}'")
        elif key in ("equation", "keep", "restric", "fixed"):
            notes.append(f"'{said}'")
    for block in riding:                        # one block where one line rides both
        mine = {factors.get(h) for h in block["atoms"]}
        if len(mine) == 1 and None not in mine and next(iter(mine))[0] == block["on"]:
            block["U"] = next(iter(mine))[1]
            for h in block["atoms"]:
                del factors[h]
    for on, factor in dict.fromkeys(factors.values()):
        riding.append({"atoms": [h for h, f in factors.items() if f == (on, factor)], "on": on,
                       "U": factor})
    ridden = structure_from({**bare, "riding": riding}).ridden if riding else set()
    if ph.molecules:
        rigid, occupied = rigid_blocks(ph, ridden, motions, notes)
        for a, b in halves:
            a, b = (next(v for v in m if f"{v}.x" not in ridden) for m in (a, b))
            tie(f"{b}.occ", f"{a}.occ", -1.0, atoms[a]["occ"] + atoms[b]["occ"])
        out += occupied
        if rigid:
            doc["rigid"] = rigid
        within = {v for r in rigid if "U" in r for b in (r["atoms"], *r.get("copies", ()))
                  for v in b}
        for block in riding[:]:                  # only its U rides, and the body has that
            if not block.get("shape") and set(block["atoms"]) & within:
                notes.append(f"the U of {', '.join(block['atoms'])} riding on {block['on']}: "
                             "it follows the rigid body")
                riding.remove(block)
        bodies = [{v for b in (r["atoms"], *r.get("copies", ())) for v in b} for r in rigid
                  if "U" in r]
        twice = [ln for ln in out if ".U" in ln["target"]
                 and any({ln[k].split(".")[0] for k in ("target", "source")} <= b for b in bodies)]
        if twice:
            notes.append("equal U within a molecule, which already has the U of its copies: "
                         + ", ".join(sorted({ln["target"].split(".")[0] for ln in twice})))
            out = [ln for ln in out if ln not in twice]
    out = [ln for ln in out if ln["target"] not in ridden]
    # a link between values that differ would move the atoms: leave it out and say so
    p = st.get()

    def value(name):
        at = end(name, st.names, lambda _: st)
        return p[at.column] - at.slide(p)
    good = []
    for ln in out:
        gap = value(ln["source"]) * ln.get("factor", 1) + ln.get("offset", 0) - value(ln["target"])
        if abs(gap) < 2e-3:
            good.append(ln)
        else:
            notes.append(f"the tie of {ln['target']} to {ln['source']}: their values differ")
    if riding:
        doc["riding"] = riding
    if restraints:
        doc["restraints"] = restraints
    return good, ridden


def _held(st, flags, links, ridden):
    """Which parameters Jana holds: those with no refined one among all that symmetry or a
    link ties them to. Returns (held, refined), as names."""
    names = st.names
    index = {n: k for k, n in enumerate(names)}
    group = list(range(len(names)))

    def root(k):
        while group[k] != k:
            k = group[k]
        return k
    zero, i = set(), 0
    for k, a in enumerate(st.atoms):
        P = st.site_projector(k)
        if a.multipole and len(a.multipole.P):
            local, first = np.eye(len(P)), a.names.index("P00")
            local[first:, first:] = projector(a.multipole.symmetry, a.multipole.lmax)
            P = P @ local
        for p, row in enumerate(P):
            if abs(row).max() < 1e-9:
                zero.add(i + p)
            for s in np.flatnonzero(abs(row) > 1e-9):
                group[root(i + p)] = root(i + int(s))
        i += len(a.names)
    for ln in links:
        target, source = (index[ln[k].replace(".t40", ".x40")] for k in ("target", "source"))
        group[root(target)] = root(source)
    marks = [f for a in st.atoms for f in flags[a.label]]
    if len(marks) != len(names):
        raise ValueError("the refinement flags do not fit the atoms")
    free = {root(k) for k, f in enumerate(marks) if f}
    names = [None if n in ridden else n for n in names]
    held = [n for k, n in enumerate(names) if n and k not in zero and root(k) not in free]
    return held, [n for k, n in enumerate(names) if n and marks[k] and k not in zero]


def _short(held, st):
    """The same names with wildcards where whole atoms or one parameter of all are meant."""
    held = set(held)
    out = []
    for suffix in ("occ", "Uiso"):
        mine = {n for n in st.names if n.endswith(f".{suffix}")}
        if len(mine) > 1 and mine <= held:
            out.append(f"*.{suffix}")
            held -= mine
    for a in st.atoms:
        mine = [f"{a.label}.{n}" for n in a.names]
        left = [n for n in mine if n in held]
        for axes, pattern in ((("x", "y", "z"), "[xyz]"), (("U11", "U22", "U33", "U12", "U13",
                                                            "U23"), "U??")):
            whole = [f"{a.label}.{n}" for n in axes]
            if set(whole) <= set(left):
                out.append(f"{a.label}.{pattern}")
                left = [n for n in left if n not in whole]
        if a.multipole and len(a.multipole.P):
            whole = {n for n in mine if ".P" in n and not n.endswith(".Pv")}
            P = projector(a.multipole.symmetry, a.multipole.lmax)
            allowed = {f"{a.label}.{n}" for n, row in zip(NAMES, P) if row.any()}
            if whole & set(left) and allowed <= held:
                out.append(f"{a.label}.P[0-4]*")
                left = [n for n in left if n not in whole]
        out += left
    return out


# Data ------------------------------------------------------------------------------------
def read_m90(path, dimension):
    """(name, header words, rows) of each data block. Rows of a crystal: indices, I, sigma, scale
    number, domain; of a powder: position, counts, sigma."""
    shared, blocks, rows, points, over = {}, [], None, None, False
    for line in _read(path):
        t = line.split()
        if line.startswith("Data "):         # in the order of the headers
            k = sum(1 for b in blocks if b[2] is not None)
            if not blocks:
                blocks.append(["Block1", shared, None])
            if k == len(blocks):
                raise ValueError(f"{path}: more data than data blocks")
            rows, points, over = [], None, False
            blocks[k][2] = rows
        elif line.startswith("manual_background"):
            points, over = [], False
            blocks[k][1]["manual"] = points
        elif not t:
            continue
        elif rows is None:
            if t[0] == "datblock":
                blocks.append([t[1] if len(t) > 1 else f"Block{len(blocks) + 1}", dict(shared),
                               None])
            (blocks[-1][1] if blocks else shared).update(_words(t, 0))
        elif not over:
            try:
                (rows if points is None else points).append([float(v) for v in t])
            except ValueError:
                over = True
    if not blocks or not all(b[2] for b in blocks):
        raise ValueError(f"{path}: no data")
    return [(name, head, _table(head, rows, dimension)) for name, head, rows in blocks]


def _table(head, rows, dimension):
    if head.get("dattype") in ("2", "-2"):
        rows = [r[:3] if len(r) > 2 else [*r, 0.0] for r in rows]
        a = np.array(rows, float)
        zero = a[:, 2] <= 0
        a[zero, 2] = np.sqrt(np.maximum(a[zero, 1], 1))
        unit = 1000 if head["dattype"] == "-2" else 1       # ms to us
        a[:, 0] *= unit
        if points := head.pop("manual", None):              # joined by straight lines
            head["manual"] = [[unit * v[0], v[1]] for v in points if len(v) > 1]
        return a
    n = dimension
    a = np.array([r[:n + 5] for r in rows if len(r) >= n + 5], float)
    return np.column_stack([a[:, :n + 2], a[:, n + 2], a[:, n + 4]])


def _polarisation(head):
    """K in (1 + K cos^2 2theta)."""
    angle = float(head.get("monangle", 0))
    setting = head.get("lpfactor", "0")
    if setting == "3" or angle < 0:
        return 0.0                          # linearly polarised, as at a synchrotron
    if setting == "0" or not angle:
        return 1.0
    c = np.cos(np.radians(2 * angle))
    perfect = float(head.get("perfmono", 0.5))
    return round(float(perfect * abs(c) + (1 - perfect) * c * c), 5)


# Copper spectra by the names of Jana's files: wavelength (A), share, Lorentzian FWHM (mA).
SPECTRA = {
    "cuka1.lam": EMISSION["CuKa1"],
    "cuk1sharp.lam": [(1.540596, 1.0, 0.401844)],
    "cuka2.lam": [(1.540596, 0.6538, 0.501844), (1.544493, 0.3462, 0.626579)],
    "cuka2_analyt.lam": [(1.540598, 0.6605, 0.5), (1.544426, 0.3395, 0.5)],
    "cuka5.lam": EMISSION["CuKa"],
}


# Powder ----------------------------------------------------------------------------------
def read_m41(path, n_phases, names=("Block1",)):
    """For each data block the settings of the pattern, and per phase; then the parameters
    likewise."""
    lines = _read(path)
    stars = next((k for k, ln in enumerate(lines) if ln.startswith("****")), None)
    if stars is None:
        raise ValueError(f"{path}: not an .m41 file")
    out = [({}, [{} for _ in range(n_phases)], [], {}, [{} for _ in range(n_phases)])
           for _ in names]

    def block(name):
        if name not in names:
            raise ValueError(f"{path}: the data block {name} is not in the .m90 file")
        return names.index(name)
    (general, own, skipped, *_), k = out[0], -1
    for line in lines[:stars]:
        t = line.split()
        if not t or t[0] == "end":
            continue
        if t[0] == "datblock":
            (general, own, skipped, *_), k = out[block(t[1])], -1
        elif t[0] == "phase":
            k += 1
        elif t[0] == "skipfrto":
            skipped.append([float(t[1]), float(t[2])])
        elif t[0] == "dirpref":
            own[max(k, 0)]["dirpref"] = [float(v) for v in t[1:4]]
        else:
            words = {"maxsat": t[1:]} if t[0] == "maxsat" else _words(t, 0)
            (general if k < 0 else own[k]).update(words)
            if k < 0:
                for o in own:
                    o.update({a: b for a, b in words.items() if a not in o})
    sections, title, k, at = [], None, -1, 0
    for line in lines[stars + 1:]:
        if line.startswith("---"):
            break
        if line.startswith("###"):
            k += 1
        elif line.startswith("##"):
            at = block(line.split()[2])
        elif line.startswith("#"):
            title = line[1:].split(" - ")[0].strip().lower()
            sections.append((at, k, title, line, []))
        elif sections:
            sections[-1][4].append(line)
    for at, k, title, heading, body in sections:
        r = _Lines(body, path)
        if title.startswith("modulation"):       # a line for each vector
            q, fl = zip(*(r.take(3) for _ in body))
            entry = (heading, list(q) if len(q) > 1 else q[0], sum(fl, []))
        else:
            n = sum(6 if len(ln[:60].rstrip()) > 46 else -(-len(ln[:60].rstrip()) // 9)
                    for ln in body)
            entry = (heading, *r.take(n))
        if title.startswith(("cell", "modulation")):         # of all data, unless given again
            for later, (*_, phase_blocks) in enumerate(out):
                if later >= at or title not in phase_blocks[max(k, 0)]:
                    phase_blocks[max(k, 0)][title] = entry
        elif title.startswith(("gauss", "lorentz", "strain", "preferred")):
            out[at][4][max(k, 0)][title] = entry
        else:
            again = title in out[at][3]              # the time of flight has two such lines
            out[at][3][title + " again" * again] = entry
    return out


def _legendre_to_chebyshev(c):
    """The same curve; both run from -1 to 1 over the pattern."""
    from numpy.polynomial import chebyshev, legendre
    out = chebyshev.poly2cheb(legendre.leg2poly(c)) if len(c) < 12 else None
    if out is None:                          # powers lose digits: go through the curve
        x = np.cos(np.pi * (np.arange(200) + 0.5) / 200)
        out = chebyshev.chebfit(x, legendre.legval(x, c), len(c) - 1)
    return np.pad(out, (0, len(c) - len(out)))


def _pattern(general, own, skipped, blocks, phase_blocks, head, rows, names, data_name, notes):
    """The pattern block, and which of its parameters Jana refines."""
    refined = ["b*"]
    get = lambda where, title: next((v for t, v in where.items() if t.startswith(title)), None)
    p = {"file": data_name, "radiation": {"2": "neutron", "3": "electron"}.get(head.get("radtype"),
                                                                                 "xray")}
    if head["dattype"] == "-2":
        return _bank(general, own, skipped, get, blocks, phase_blocks, head, rows, names, p, notes)
    if "kalpha2" in head:
        p["wavelength"] = [float(head["kalpha1"]), float(head["kalpha2"])]
        p["ratio"] = [float(head["kalphar"])]
    else:
        p["wavelength"] = float(head["lambda"])
    optics = _optics(p, general, get(blocks, "fundamental"), notes)
    wave = np.atleast_1d(p["wavelength"])[0]
    if "emission" in p:
        del p["wavelength"]
        p.pop("ratio", None)
        wave = max(p["emission"], key=lambda line: line[1])[0]
    if p["radiation"] == "xray":
        p["polarization"] = _polarisation(head)
    _, (zero, sycos, sysin), fl = get(blocks, "shift") or ("", [0, 0, 0], [False] * 3)
    p["zero"] = round(-zero / 100, 8)       # Jana subtracts it
    if fl[0]:
        refined.append("zero")
    if sycos or fl[1]:
        p["radius"] = float(general.get("radprim", 217.5))
        p["displacement"] = round(sycos / 100 / (2 * DEG) * p["radius"], 6)
        if fl[1]:
            refined.append("displacement")
    if sysin or fl[2]:
        p["radius"] = float(general.get("radprim", 217.5))
        p["transparency"] = round(sysin / 100 / DEG * 2 * p["radius"], 6)
        if fl[2]:
            refined.append("transparency")
    if general.get("absor", "0") == "1":
        p["muR"] = float(general.get("mir", 0))
    elif general.get("absor", "0") != "0":
        notes.append("the absorption correction")
    _background(p, general, get(blocks, "background"), head, refined, notes)
    if skipped:
        p["exclude"] = skipped
    profile, asymmetry = {"W": 0.0 if optics is not None else 1e-3}, general.get("asymm", "0")
    values = get(blocks, "asymmetry")
    if asymmetry == "3" and values:
        profile["SHL"] = round(float(sum(values[1][:2])), 7)
        if any(values[2][:2]):
            refined.append("SHL")
    elif asymmetry == "4" and optics is not None:
        refined += [f"instrument:{k}" for k in optics]
    elif asymmetry == "402" and values:     # Berar and Baldinozzi
        terms = [f"asym{k}" for k in range(1, 5)]
        profile.update(zip(terms, values[1]))
        refined += [n for n, on in zip(terms, values[2]) if on]
    elif asymmetry == "1" and values:       # Howard
        profile["howard"] = values[1][0] / 100
        refined += ["howard"] if values[2][0] else []
    elif asymmetry != "0":
        notes.append("the asymmetry correction; use SHL")
    p["phases"] = {}
    shared, widths = None, []
    for name, words, b in zip(names, own, phase_blocks):
        mine = {}
        gauss, lorentz = [0.0] * 4, [0.0] * 4
        g, lo = get(b, "gauss"), get(b, "lorentz")
        shape, free = words.get("proffun", "3"), []
        if g and shape != "2":
            heading, v, f = g
            if "GU" in heading or "U,V,W" in heading:
                gauss = [x * FWHM2 * 1e-4 for x in v[:4]]
                gauss[0], gauss[2] = gauss[0] + gauss[3], gauss[2] + gauss[3]    # P/cos^2
                free = [n for n, on in zip("UVW", f) if on]
            else:                            # size in nm, strain in per cent
                size, strain = DEG * wave / (10 * v[0]) if v[0] else 0.0, DEG * v[2] / 100
                gauss = [size**2 + strain**2, 0.0, size**2, 0.0]
                free = [n for n, on in zip("UW", (f[0] or f[2], f[0])) if on]
        if lo and shape != "1":
            heading, v, f = lo
            if "LX" in heading:
                lorentz = [v[0] / 100, v[2] / 100]
                refined += [f"{name}:{n}" for n, on in zip("XY", (f[0], f[2])) if on]
                if v[1] or v[3]:
                    notes.append("the anisotropic widths LXe, LYe")
            else:                            # crystallite size in nm
                lorentz = [DEG * wave / (10 * v[0]) if v[0] else 0.0, DEG * v[2] / 100]
                refined += [f"{name}:{n}" for n, on in zip("XY", (f[0], f[2])) if on]
        widths.append(gauss[:3])
        if shared is None:
            if any(gauss) or any(lorentz):
                profile.update({n: round(v, 9) for n, v in zip("UVW", gauss)})
            shared = gauss[:3]
            refined += free
        elif not np.allclose(gauss[:3], shared):
            mine["profile"] = {n: round(v, 9) for n, v in zip("UVW", gauss)}
            refined += [f"{name}:{n}" for n in free]
        mine["X"], mine["Y"] = round(lorentz[0], 7), round(lorentz[1], 7)
        _orientation(name, words, get(b, "preferred"), mine, refined, notes)
        if words.get("rough", "0") != "0":
            notes.append("the roughness correction")
        for key in "illum", "focusBB":
            if words.get(key, "0") != "0":
                notes.append(f"the correction of the intensities '{key}'")
        p["phases"][name] = mine
    tan = np.tan(np.radians(np.linspace(max(rows[0, 0], 0.1), rows[-1, 0], 500) / 2))
    if min(np.min(U * tan**2 + V * tan + W) for U, V, W in widths) < (
            0 if optics is not None else 1e-6):
        p["abs_width"] = True               # as Jana does
    p["profile"] = profile
    return p, refined


def _optics(p, general, block, notes):
    """The emission spectrum and the instrument of Jana's fundamental parameters. Returns the
    names of the refined ones, or None if the pattern does not use them."""
    if general.get("asymm", "0") != "4" or not block:
        return None
    _, v, on = block
    terms, refined = {"radius": float(general.get("radprim", 217.5))}, []
    if general.get("radsec", general.get("radprim")) != general.get("radprim"):
        notes.append("the secondary radius; the primary one is used for both")
    for names, first, switch in ((("slit",), 0, "usersw"), (("divergence",), 1, "useds"),
                                 (("source", "sample", "slit_length"), 2, "usehs"),
                                 (("soller_in",), 5, "usepsoll"),
                                 (("soller_out",), 6, "usessoll")):
        part = v[first:first + len(names)]
        if general.get(switch, "0") == "0" or len(part) < len(names) or min(part) <= 0:
            continue
        if switch.endswith("soll") and "source" not in terms:
            notes.append("the Soller slits, which need the axial lengths")
            continue
        terms.update(zip(names, part))
        refined += [n for n, free in zip(names, on[first:]) if free]
    p["instrument"] = terms
    name = general.get("lamfile", "")
    lines = SPECTRA.get(name.lower())
    if lines is None:
        lines = [(w, i, 0.5) for w, i in zip(np.atleast_1d(p["wavelength"]).tolist(),
                                             [1.0, *p.get("ratio", [])])]
        notes.append(f"the emission spectrum {name}; its lines are taken as 0.5 mA wide")
    p["emission"] = [list(line) for line in lines]
    return refined if refined else ()


def _background(p, general, background, head, refined, notes):
    if background and len(background[1]):
        c = np.array(background[1])
        kind = general.get("bckgtype", "1")
        if kind == "1":
            p["background"] = [round(float(v), 6) for v in _legendre_to_chebyshev(c)]
        elif kind == "2":
            p["background"] = [round(float(v), 6) for v in c]
        else:
            p["background"] = len(c)
            notes.append("the background function; a Chebyshev series is started instead")
    if general.get("manbckg", "0") != "0":
        if len(head.get("manual", ())) > 1:
            p["background_points"] = head["manual"]
            if not p.setdefault("background", []):
                refined[:] = [n for n in refined if not n.startswith("b")]
        else:
            notes.append("the manual background, which is not in the m90 file; the series is "
                         "started from the data instead")
            p["background"] = max(12, len(background[1]) if background else 0)


def _orientation(name, words, preferred, mine, refined, notes):
    if words.get("prefor", "0") == "0":
        return
    if words["prefor"] in ("1", "2") and preferred:
        _, values, free = preferred
        mine["axis"] = [round(v) for v in words.get("dirpref", [0, 0, 1])]
        mine["r"] = values[0]
        if free[0]:
            refined.append(f"{name}:r")
        if words["prefor"] == "2":
            mine["texture"] = "exponential"
            notes.append(f"{name}: the preferred orientation is taken as Sasa and Uda's; compare "
                         "with Jana's profile, since no example was there to check it")
        if any(values[1:2]) or any(free[1:2]):
            mine["random"] = values[1]
            refined += [f"{name}:random"] if free[1] else []
            notes.append(f"{name}: the second orientation parameter is taken as the share of "
                         "crystals without orientation; no example was there to check it")
    else:
        notes.append(f"{name}: the preferred-orientation correction")


def _strain(name, group, words, block, pattern, refined, notes):
    """The strain tensor. Jana's terms are the components of the symmetric tensor, so that each
    stands in the sum as often as its indices can be ordered; the width is in 0.01 deg."""
    values = next((v for t, v in block.items() if t.startswith("strain")), None)
    if words.get("strain") != "2" or not values:
        return
    names, powers, P = strain_symmetry(group)
    if len(values[1]) != len(names):
        raise ValueError(f"{name}: {len(values[1])} terms of strain, not {len(names)}")
    times = np.array([24 / np.prod([factorial(k) for k in p]) for p in powers])
    given = times * values[1] / DEG**2
    s = P @ given
    if not s.any():
        notes.append(f"{name}: the anisotropic strain, whose terms are all zero")
        return
    if abs(s - given).max() > 2e-3 * abs(s).max():
        notes.append(f"{name}: strain terms that the symmetry forbids; the tensor is averaged")
    lorentz = next((v[1] for t, v in block.items() if t.startswith("lorentz")), [])
    share = {"1": 0.0, "2": 1.0}.get(words.get("proffun", "3"), lorentz[4] if lorentz[4:] else 1)
    pattern["phases"][name].update(eta=float(share), strain={
        n: float(f"{v:.8g}") for n, v in zip(names, s) if v})
    if (monomials(_indices(powers), powers) @ s < 0).any():
        pattern["abs_width"] = True         # as Jana does
    linked = abs(P[:, np.array(values[2], bool)]).max(axis=1, initial=0) > 1e-9
    refined += [f"{name}:{n}" for n, on in zip(names, linked) if on]


def _bank(general, own, skipped, get, blocks, phase_blocks, head, rows, names, p, notes):
    """The same for a time-of-flight bank. The files count in ms, the parameters in us."""
    refined = ["b[0-9]*"]                   # not beta0 and beta1
    p["two_theta"] = float(head["toftth"])
    mixed, edged = general.get("tofjason", "0") != "0", general.get("asymm", "0")
    _, place, fl = get(blocks, "tof parameters")
    terms = ("zerot", "difCt", "difBt", "zero", "difC", "wcross", "tcross") if mixed else \
        ("zero", "difC", "difB", "difA") if len(place) == 4 else ("zero", "difC", "difA")
    if mixed:                               # Jana2020 calls these TCross, WCross, but adds
        _, more, on = get(blocks, "tof parameters again")                       # W (T - 1/d)
        place, fl = [*place, *more], [*fl, *on]
    profile = dict(zip(terms, place))
    p["zero"] = profile.pop("zero")
    refined += [n for n, on in zip(terms, fl) if on]
    _background(p, general, get(blocks, "background"), head, refined, notes)
    if skipped:
        p["exclude"] = [[1000 * v for v in pair] for pair in skipped]
    absorption = get(blocks, "tof absorption")
    if general.get("usetofab", "0") != "0" and absorption and absorption[1][0]:
        # exp(-A d) there; exp(-mu R lambda 16 / (3 pi)) for the mean path in a cylinder
        p["muR"] = round(absorption[1][0] * 3 * np.pi / 32
                         / np.sin(np.radians(p["two_theta"] / 2)), 6)
        if absorption[2][0]:
            refined.append("muR")
    x = rows[:, 0]
    use = np.ones(len(x), bool)
    for a, b in p.get("exclude", ()):
        use &= (x < a) | (x > b)
    ends = (x[use][[0, -1]] - p["zero"]) / profile["difC"]
    d = np.geomspace(*ends * [0.99, 1.01], 200)
    edges = get(blocks, "asymmetry") if edged != "0" else None
    if edged == "2" and edges:
        if not mixed:
            raise ValueError("the edges of the peaks are of a mixture of thermal and epithermal "
                             "neutrons, but the peak positions are not")
        terms = [t + k for k in ("", "t") for t in ("alpha0", "alpha1", "beta0", "beta1")]
        profile.update(zip(terms, edges[1]))
        refined += [n for n, on in zip(terms, edges[2]) if on]
    elif edges:
        terms = ("alpha0", "alpha1", "beta0", "beta1", "betaq")
        old = general.get("tofkey", "0") == "0"
        profile.update(zip(terms, [v / 1000 if old else v for v in edges[1]]))
        refined += [n for n, on in zip(terms, edges[2]) if on]
        for n, power in (("alpha", 1), ("beta", 4)):
            if min(profile[n + "0"] + profile[n + "1"] / d**power) <= 0:
                raise ValueError(f"{n} is not positive within the pattern")
    else:                                   # so steep that the peak is symmetrical
        profile.update(alpha0=1.0, beta0=1.0)
    p["phases"], widths = {}, TofPattern.OWN
    for k, (name, words, b) in enumerate(zip(names, own, phase_blocks)):
        mine = p["phases"][name] = {}
        shape = words.get("proffun", "3")
        both, free = [], []
        for title, prefix, skip, power in (("gauss", "sig", "2", 2), ("lorentz", "gam", "1", 1)):
            entry = get(b, title)
            v, f = entry[1:] if entry and shape != skip else ([0.0] * 3, [False] * 3)
            if general.get("tofkey", "0") == "0":            # widths in 10 us
                v = [10**power * w for w in v]
            if title == "gauss":                # sigq is new in Jana2020
                v, f = [*v, 0.0][:4], [*f, False][:4]
            both.append(list(v))
            if min(v[0] + v[1] * d**power + v[2] * d**(2 * power)) < 0:
                p["abs_width"] = True       # as Jana does
            free += [f"{prefix}{j}" for j, on in enumerate(f) if on]
        if k == 0:
            shared = both
            profile.update(zip(widths, sum(both, [])))
            refined += free
        elif not np.allclose(sum(both, []), sum(shared, [])):
            mine["profile"] = {n: round(float(v), 8) for n, v in zip(widths, sum(both, []))}
            refined += [f"{name}:{n}" for n in free]
        if words.get("strain") == "2" and get(b, "strain"):
            notes.append(f"{name}: the anisotropic strain tensor")
        _orientation(name, words, get(b, "preferred"), mine, refined, notes)
    if "abs_width" in p:
        notes.append("negative peak widths in part of the pattern: their absolute values are "
                     "taken, as in Jana; refine sig0-sig2 and gam0-gam2")
    p["profile"] = {n: round(float(v), 8) for n, v in profile.items()}
    return p, refined


def _separate(rows, laws, settings, wavelength, st, notes):
    """Leave out what Jana does: spots of two domains neither together nor apart. Returns the
    rows, and the distance in 1/A below which spots are together."""
    near, far = (2 * np.radians(float(settings.get(k, v))) / wavelength
                 for k, v in (("twdiff", 0.1), ("twmax", 0.1)))
    keep = np.ones(len(rows), bool)
    for law in laws:
        H = rows[:, :3] @ law
        if st.group.modulated:                   # with satellites the nearest spot may be another
            m = rows[:, 3:st.group.dimension]
            H = H + m @ (st.group.vectors @ law - st.group.vectors)
        gap = 2 * st.cell.stol(H - np.round(H))
        keep &= (gap < near) | (gap > far)
    if not keep.all():
        notes.append(f"{(~keep).sum()} reflections that partly overlap those of another domain, "
                     "which Jana skips too")
    return rows[keep], round(float(near), 7)


def _coinciding(rows, st, settings, wavelength):
    """Each spot as the sum of all satellites that fall together with it, within the angle
    `overdiff`, as the lines of a HKLF 5 file. `overlap` is their highest index. None if none do."""
    group, n = st.group, st.group.dimension
    mmax = int(settings["overlap"])
    reach = np.arange(-2 * mmax, 2 * mmax + 1)
    m = np.stack([g.ravel() for g in np.meshgrid(*[reach] * group.d, indexing="ij")], axis=1)
    off = m @ group.vectors
    h = -np.round(off)
    near = 2 * np.radians(float(settings.get("overdiff", 0.1))) / wavelength
    turns = np.column_stack([h, m])[2 * st.cell.stol(off + h) <= near]
    turns = turns[np.argsort(-abs(turns[:, 3:]).max(axis=1), kind="stable")]      # itself last
    if len(turns) == 1:
        return None
    out = []                                     # with a column for the domain after sigma
    rows = np.insert(rows, n + 2, 0, axis=1)
    for turn in turns:
        other = rows.copy()
        other[:, :n] += turn
        there = (abs(other[:, 3:n]) <= mmax).all(axis=1) | (not turn.any())
        other[:, n + 2] = -1 if turn.any() else 1
        out.append((np.flatnonzero(there), other[there]))
    spot = np.concatenate([s for s, _ in out])
    return np.vstack([v for _, v in out])[np.argsort(spot, kind="stable")]


def read_m42(path, notes):
    """(the `dynamical` block, thickness, scale of |F| of each frame) of electron diffraction."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = lines[:next((k for k, line in enumerate(lines) if "s.u. block" in line), len(lines))]
    end = next((k for k, line in enumerate(lines) if line.startswith("***")), len(lines))
    head, bethe = {}, {}
    for k, line in enumerate(lines[:end]):
        t = line.split()
        if t and t[0] == "ormat":
            matrix = [[float(v) for v in row.split()] for row in lines[k + 1:k + 4]]
        elif t and t[0] == "usebethe":
            if len(t) > 2 and float(t[1]) and float(t[2]):
                bethe = {"bethe": [float(t[1]), float(t[2])]}
        elif t and t[0].isalpha() and t[0] not in ("commands", "end"):
            head.update(_words(t, 0))
    if head.get("calcdyn") != "1":
        raise ValueError(f"{path}: frames that Jana does not calculate dynamically are not "
                         "supported")
    number = lambda line, k: float(line[9 * k:9 * k + 9])
    zones = [k for k in range(end + 1, len(lines)) if lines[k].startswith("# Zone")]
    plain = [line for line in lines[end + 1:zones[0]] if line.strip()]
    frames, scales, thickness = {}, {}, set()
    for k in zones:
        n = int(lines[k].split()[2])
        if lines[k + 1][54:].split()[0].upper() != "T":
            continue
        frames[n] = [number(lines[k + 1], j) for j in (0, 1, 2, 5)]
        scales[n] = number(lines[k + 2], 0)
        thickness.add(number(lines[k + 2], 1))
        if number(lines[k + 3], 0) or number(lines[k + 3], 1):
            notes.append("refined orientations of the frames")
    if len(thickness) > 1:
        notes.append("a thickness of its own for every frame: all start from the mean")
    shape, bend = "plate", [0.0, 0.0]
    if head.get("thickmodel", "1") == "2":
        bend = [number(plain[1], 0), number(plain[1], 1)] if len(plain) > 1 else bend
        shape = "cylinder" if bend[0] > 0.5 else "wedge"
    elif head.get("thickmodel", "1") != "1":
        notes.append("the distribution of the thickness: a plate takes its place")
    if bend[0] not in (0, 1) or bend[1]:
        notes.append(f"the shape between a wedge and a cylinder: it is taken as a {shape}")
    if float(head.get("mosaicity", 0)):
        notes.append("the mosaicity")
    tilt = 0.0 if head.get("tiltcorr") != "1" else number(plain[0], 0) if plain else 1.0
    block = {"orientation": matrix,
             "geometry": "rotation" if head.get("iedt") == "1" else "precession",
             "shape": shape, "tilt": tilt, "resolution": float(head["gmax"]),
             "excitation": float(head["sgmax"]), "steps": int(head["intsteps"]),
             "rsg": float(head["csgmaxr"]), "dsg": float(head.get("dsgmin", 0)),
             **bethe, "frames": frames}
    if float(head.get("omega", 0)):
        block["omega"] = float(head["omega"])
    return block, float(np.mean(list(thickness))), scales


# The project -----------------------------------------------------------------------------
def _together(base, data, chosen, counted):
    """The rows of the data blocks of a crystal, each with `counted` scale numbers of its own."""
    rows = [data[k][2].copy() for k in chosen]
    for n, table in enumerate(rows):
        table[:, -2] += counted * n
    return np.vstack(rows)


def _kinds(base, data, chosen):
    """The data blocks of a crystal of the same radiation and wavelength."""
    powder = [data[k][1].get("dattype") in ("2", "-2") for k in chosen]
    if any(powder) and not all(powder):
        raise ValueError(f"{base}: data of a crystal and of a powder; choose one with --block "
                         + " or ".join(data[k][0] for k in chosen))
    if any(powder):
        return [chosen]
    out = {}
    for k in chosen:
        head = data[k][1]
        out.setdefault((head.get("radtype"), round(float(head.get("lambda", 0)), 4)), []).append(k)
    return list(out.values())


def _sets(path, output, groups):
    """A project with a set of data for each kind of radiation."""
    output, sets, files, notes, docs = Path(output), [], [], [], {}
    for names in groups:
        name = "+".join(names)
        doc, mine, told = from_jana(path, output.with_name(f"{output.stem}-{name}{output.suffix}"),
                                    names)
        if "dynamical" in doc or doc["radiation"] == "electron":
            raise ValueError(f"{path}: electrons do not go with other data; choose with --block "
                             + " or ".join(n for g in groups for n in g))
        docs[name] = doc
        files += mine
        notes += told
        refine = doc["refine"]
        sets.append({"name": name, **{k: doc[k] for k in ("radiation", "wavelength") if k in doc},
                     **doc["data"], "refine": {k: v for k, v in refine.items()
                                               if k not in ("fix", "free", "links", "equations")}})
    first = next(iter(docs.values()))
    out = {k: v for k, v in first.items() if k not in ("radiation", "wavelength", "refine")}
    out["data"] = sets
    fix = [n for n in first["refine"].get("fix", []) if n != "extinction"] \
        + [f"{name}/extinction" for name, doc in docs.items()
           if "extinction" in doc["refine"].get("fix", [])]
    out["refine"] = {**({"fix": fix} if fix else {}),
                     **{k: first["refine"][k] for k in ("free", "links", "equations")
                        if k in first["refine"]}}
    return out, files, list(dict.fromkeys(notes))


def from_jana(path, output, block=None):
    """(document, [(data file, table)], notes) for the structure `path`, any of its files or
    their common name. The data belong in files beside `output`. `block` is the name of the data
    block to take, or a list of them, if not all."""
    path = Path(path)
    base = path.with_suffix("") if re.fullmatch(r"\.[ml]\d\d|\.ref|\.prf", path.suffix.lower()) \
        else path
    file = lambda ext: base.with_name(base.name + ext)
    for ext in (".m50", ".m40"):
        if not file(ext).exists():
            raise ValueError(f"{file(ext)} does not exist")
    notes = []
    phases, commands = read_m50(file(".m50"))
    data = read_m90(file(".m90"), phases[0].dimension) if file(".m90").exists() else []
    wanted = {block} if isinstance(block, str) else set(block or [d[0] for d in data])
    if wanted - {d[0] for d in data}:
        raise ValueError(f"{base}: no data block '{block}'"
                         + (": it has " + ", ".join(d[0] for d in data) if data else ""))
    chosen = [k for k, d in enumerate(data) if d[0] in wanted]
    kinds = _kinds(base, data, chosen)
    if len(kinds) > 1:
        return _sets(path, output, [[data[k][0] for k in kind] for kind in kinds])
    heads = read_m40(file(".m40"), phases, notes, max(len(data), 1))
    heads = [heads[k] for k in chosen or [0]]
    (scales, (mosaic, moves)), counted = heads[0], len(heads[0][0])
    twins = len(phases[0].twins)
    fractions = scales[counted - twins:]
    head = data[chosen[0]][1] if data else {}
    settings = {}
    for c in commands:
        t = c.split()
        if t[0].lower() not in ("restric", "equation", "distfix", "anglefix", "torsfix", "keep",
                                "fixed"):
            settings.update(_words(t, 0))
    output = Path(output)
    if data and all(data[k][1].get("dattype") in ("2", "-2") for k in chosen):
        return _powder(base, phases, commands, settings, data, chosen, output, notes)
    rows = _together(base, data, chosen, counted) if data else None
    if any(h[0][counted - twins:] != fractions for h in heads):
        notes.append("the twin fractions of the other data blocks: those of the first hold for all")
    if any(h[1][0] != mosaic for h in heads) and settings.get("iext", "0") != "0":
        notes.append("the extinction of the other data blocks: that of the first holds for all")
    scales = sum((h[0] for h in heads), [])
    if len(phases) > 1:
        raise ValueError(f"{base}: several phases of a single crystal are not supported")
    ph = phases[0]
    doc, st = _structure(ph)
    radiation = {"1": "xray", "2": "neutron", "3": "electron"}.get(
        head.get("radtype"), "neutron" if ph.magnetic else "xray")
    doc = {"title": base.name, "cell": doc["cell"],
           **{k: doc[k] for k in ("q", "waves") if k in doc},
           **({"commensurate": doc["commensurate"]} if "commensurate" in doc else {}),
           **({"subsystems": doc["subsystems"]} if "subsystems" in doc else {}),
           "symmetry": doc["symmetry"], "radiation": radiation}
    if "lambda" in head:
        doc["wavelength"] = float(head["lambda"])
    if any(ph.cell_esd or ()):
        doc["cell_esd"] = ph.cell_esd
    doc["atoms"] = ph.atoms
    links, ridden = _commands(ph, doc, st, commands, notes)
    held, _ = _held(st, ph.flags, links, ridden)
    held = [n for n in held if n not in {Equation(e).target for e in ph.equations}]
    refine = {}
    if rows is None:
        notes.append("there is no .m90 file, so the project has no data")
    else:
        n = ph.dimension
        overlapped = head.get("hklf5", "0") != "0" or bool((rows[:, -1] < 0).any())
        numbers = [int(v) for v in np.unique(rows[:, -2])]
        frames = radiation == "electron" and file(".m42").exists() and len(numbers) > 1
        if frames:
            block, thickness, frame_scales = read_m42(file(".m42"), notes)
            if overlapped:
                raise ValueError(f"{base}: dynamical scattering with data that list the parts of "
                                 "each spot (hklf5) is not supported")
            if any(abs(np.array(law) - np.round(law)).max() > 1e-3 for law in ph.twins):
                raise ValueError(f"{base}: dynamical scattering of a twin is imported if its "
                                 "domains have the same lattice; this law has fractions")
            doc["dynamical"] = block
            rows = rows[np.isin(rows[:, -2], list(block["frames"]))]
        elif len(numbers) > 1:
            if numbers[-1] > len(scales):
                raise ValueError(f"{file('.m90')}: scale number {numbers[-1]}, but there are only "
                                 f"{len(scales)} scales in the .m40 file")
        laws = [np.eye(3), *map(np.array, ph.twins)]
        for k, law in enumerate(laws[1:], 2) if not overlapped else ():
            # to the lattice of the first domain
            mine = rows[:, -1] == k
            rows[mine, :3] = rows[mine, :3] @ np.linalg.inv(law)
        several = [n + 2] * (len(numbers) > 1)               # the numbers of the scales
        rows = rows[:, [*range(n + 2), *[n + 3] * overlapped, *several]]
        doc["data"] = {"file": output.with_suffix(".hkl").name,
                       "format": "hklmnp"[:n] + "5" * overlapped,
                       **({} if frames else {"merge": False}),
                       **({"batches": "scale"} if len(numbers) > 1 and not frames else {})}
        if ph.twins and not overlapped and not frames:
            rows, overlap = _separate(rows, laws, settings, doc["wavelength"], st, notes)
        good = rows[:, n + 1] > 0
        if not good.all():
            notes.append(f"{(~good).sum()} reflections whose sigma is printed as 0")
            rows = rows[good]
        # the coefficient is one of |F|, so twice as large for I; `unstab` of the m90 file only
        # served the averaging of the reflections
        refine["weights"] = [2 * float(settings.get("unstab", 0.01)), 0.0]
        if any("moment" in a for a in doc["atoms"]):
            refine["weights_on"] = "observed"
        if settings.get("overlap", "0") != "0":
            whole = None
            if overlapped or ph.twins or "wavelength" not in doc:
                notes.append("'overlap': the intensities of overlapping reflections are not "
                             "summed")
            elif st.group.modulated:
                whole = _coinciding(rows, st, settings, doc["wavelength"])
            if whole is not None:
                rows, doc["data"]["format"] = whole, "hklmnp"[:n] + "5"
    if settings.get("iext", "0") != "0":
        if settings["iext"] == settings.get("itypex") == settings.get("idistr") == "1" \
                and mosaic[0] > 0:
            refine["extinction_model"] = "becker-coppens"
            refine["extinction"] = mosaic[0] * float(settings.get("radius", 0.01)) / 0.01
            refine["scale"] = scales[0]
            if ph.twins:
                refine["extinction_by_domain"] = True
        else:
            refine["extinction"] = 1e-4
            notes.append("Jana's type of extinction correction; SHELXL's formula takes its place, "
                         "from a small value")
    else:
        refine["scale"] = scales[0]
    if rows is not None and frames:
        refine.pop("scale", None), refine.pop("extinction", None)
        refine |= {"thickness": thickness, "frame_scales": frame_scales}
    elif rows is not None and len(numbers) > 1:         # Jana's scales multiply |F|
        scales = scales[numbers[0] - 1], *(scales[k - 1] for k in numbers[1:])
        refine.pop("scale", None)
        if all(scales):
            refine["scale"] = scales[0]
            refine["batches"] = {k: (s / scales[0])**2 for k, s in zip(numbers[1:], scales[1:])}
    if ph.twins:
        if rows is not None and overlapped:        # the data say what each spot is made of
            refine["twin"] = {"fractions": fractions}
        else:
            refine["twin"] = {"laws": ph.twins, "fractions": fractions}
            if rows is not None and not frames:
                refine["twin"]["overlap"] = overlap
    if held:
        refine["fix"] = _short(held, st)
    if "extinction_model" in refine and not moves[0]:
        refine.setdefault("fix", []).append("extinction")
    if links:
        refine["links"] = links
    if ph.equations:
        refine["equations"] = ph.equations
    doc["refine"] = refine
    from .project import refines_full_sites
    doc["refine"] = refines_full_sites(doc)
    files = [(output.with_suffix(".hkl"), rows)] if rows is not None else []
    return doc, files, list(dict.fromkeys(notes))


def _satellites(ph, words):
    """The satellites of the pattern: up to `maxsat`, or those of the waves of the model."""
    if ph.dimension == 3 or ph.supercell:
        return {}
    d = ph.dimension - 3
    top = [int(n) for n in words.get("maxsat", [])]
    if d == 1 and not ph.waves or ph.parts > 1:
        return {"mmax": max(top, default=max(ph.mmax, 1))}
    if words.get("satfrmod", "1") != "0" or not top:
        return {"satellites": [list(m) for m in ph.harmonics[:max(ph.mmax, d)]]}
    ranges = [range(-n, n + 1) for n in np.broadcast_to(top, d).tolist()]
    alone = words.get("nomixedsat", "1") != "0"
    return {"satellites": [list(m) for m in product(*ranges)
                           if m > (0,) * d and (np.count_nonzero(m) == 1 or not alone)]}


def _powder(base, phases, commands, settings, data, chosen, output, notes):
    settled = read_m41(base.with_name(base.name + ".m41"), len(phases), [d[0] for d in data])
    # the cells, and the choice of satellites, are those of the first pattern
    _, own, _, _, phase_blocks = settled[chosen[0]]
    top = [[_satellites(ph, words) for ph, words in zip(phases, settled[k][1])]
           for k in chosen]
    if any(t != top[0] for t in top):
        notes.append("another choice of satellites for some of the patterns")
    out, links, equations, atoms = [], [], [], []
    names, groups = [], []
    for k, (ph, b, words) in enumerate(zip(phases, phase_blocks, own)):
        name = ph.name if ph.name and ph.name not in names else f"phase{k + 1}"
        names.append(name)
        cell, q = b.get("cell parameters"), next((v for t, v in b.items()
                                                  if t.startswith("modulation")
                                                  and ph.dimension > 3), None)
        doc, st = _structure(ph, cell and cell[1], q and q[1])
        groups.append(st.group)
        entry = {"name": name, **doc}
        entry |= _satellites(ph, words)
        if settings.get("dolebail", "0") != "0" or not ph.atoms:
            entry["lebail"] = True
        out.append(entry)
        if cell:
            atoms += [f"{name}:{n}" for n, on in zip(CELL, cell[2]) if on]
        if q and not ph.supercell:
            atoms += [f"{name}:{n}" for n, on in zip(st.group.q_names, q[2]) if on]
        if ph.atoms and not entry.get("lebail"):
            mine, ridden = _commands(ph, entry, st, commands, notes,
                                     str(k + 1) if len(phases) > 1 else None)
            links += [{**ln, "target": f"{name}:{ln['target']}",
                       "source": f"{name}:{ln['source']}"} for ln in mine]
            links += [{"target": f"{name}:{a.lower()}", "source": f"{name}:{b.lower()}"}
                      for a, b in ph.cell_links]
            equations += [Equation(e).renamed(lambda n: f"{name}:{n}") for e in ph.equations]
            atoms += [f"{name}:{n}" for n in _held(st, ph.flags, mine, ridden)[1]]
    files, patterns, first, more = [], [], [], []
    scale = [f"{n}:scale" for n, e in zip(names, out) if not e.get("lebail")]
    for k in chosen:
        block, head, rows = data[k]
        general, own, skipped, blocks, phase_blocks = settled[k]
        several, remarks = len(chosen) > 1, []
        name = output.with_suffix(".xy")
        if several:
            name = output.with_name(f"{output.stem}-{block}.xy")
        pattern, refined = _pattern(general, own, skipped, blocks, phase_blocks, head, rows, names,
                                    name.name, remarks)
        if head["dattype"] != "-2":
            for phase, group, words, b in zip(names, groups, own, phase_blocks):
                _strain(phase, group, words, b, pattern, refined, remarks)
        for phase, first_of, b in zip(names, settled[chosen[0]][4], phase_blocks):
            there, cell = first_of.get("cell parameters"), b.get("cell parameters")
            if cell and cell[1] != there[1]:
                pattern["phases"][phase]["cell"] = list(cell[1])
                refined += [f"{phase}:{n}" for n, on in zip(CELL, cell[2]) if on]
        files.append((name, rows))
        patterns.append({**({"name": block} if several else {}), **pattern})
        front = f"{block}/" if several else ""
        first += [front + n for n in [*refined[:1], *scale]]
        more += [front + n for n in refined[1:]]
        notes += [f"{block}: {n}" if several else n for n in remarks]
    refine = {"free": [first] + [s for s in (more, atoms) if s]}
    if links:
        refine["links"] = links
    if equations:
        refine["equations"] = equations
    return ({"title": base.name, "phases": out, "patterns": patterns, "refine": refine}, files,
            list(dict.fromkeys(notes)))


def _plain(v):
    """Python's own numbers, for the YAML file."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


def convert(path, output, block=None):
    """Write the project `output` and its data files; returns (document, notes)."""
    from .project import dump
    output = Path(output)
    doc, files, notes = from_jana(path, output, block)
    dump(_plain(doc), output)
    text = f"# Imported from the Jana structure {doc['title']}\n"
    if notes:
        text += "# Not carried over:\n" + "".join(f"#   {n}\n" for n in notes)
    output.write_text(text + output.read_text(encoding="utf-8"), encoding="utf-8")
    for name, rows in files:
        fmt = "%.9g"
        if "phases" not in doc:
            several = doc["data"] if isinstance(doc["data"], list) else [doc["data"]]
            n = len(next(d["format"] for d in several if d["file"] == name.name).rstrip("5"))
            whole = np.allclose(rows[:, :n], np.round(rows[:, :n]))
            fmt = ["%4d" if whole else "%10.6f"] * n + ["%14.8g", "%12.6g"] + ["%4d"] * (
                rows.shape[1] - n - 2)
        np.savetxt(name, rows, fmt=fmt)
    return doc, notes
