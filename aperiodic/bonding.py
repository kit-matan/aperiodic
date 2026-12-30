"""Bond valences and hydrogen bonds, from the distances of a `Geometry`.

The valence of a bond is s = exp((R0 - d) / B). The sum over the bonds of an atom should be the
size of its charge: Brown and Altermatt, Acta Cryst. B41 (1985) 244. R0 and B are read from
bvparm.cif, the table of I. D. Brown (2020) as the IUCr distributes it. Its notice allows this only
unchanged or with the changes noted, without a fee, and for non-profit purposes.

A hydrogen bond D-H...A is listed when H...A is shorter than the van der Waals radii less 0.12 A,
D...A than these radii and 0.5 A, and the angle is wider than 100 degrees.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

LEAST = 0.01                         # valence units: weaker bonds are left out
REACH = 6.0                          # Angstrom
CHARGES = {"F": -1, "Cl": -1, "Br": -1, "I": -1, "O": -2, "S": -2, "Se": -2, "Te": -2, "N": -3,
           "P": -3, "As": -3, "C": -4, "Si": -4, "H": -1, "D": -1}         # as an anion
# of two atoms the one further to the left is the anion; what is not listed is always the cation
STANDARD = Path(__file__).with_name("bvparm.cif")
ORDER = ["F", "O", "Cl", "N", "Br", "I", "S", "Se", "C", "Te", "As", "P", "H", "Si"]
DONORS = ("N", "O", "F", "S", "Cl")
ACCEPTORS = ("N", "O", "F", "S", "Cl", "Se", "Br", "I")
_ROW = re.compile(r"\s*([A-Z][a-z]?)\s+(\d+)\s+([A-Z][a-z]?)\s+(-\d+)\s+([\d.]+)\s+([\d.]+)"
                  r"\s+(\S+)(.*)")


# Bond valences -----------------------------------------------------------------------------
class Valences:
    """The table: {(cation, its charge, anion, its charge): (R0, B)}. Of several entries for a
    pair the first is taken, which is the one its author trusts most, but those he calls
    unchecked, and unreliable, only without another. Charge 9 stands for any."""

    def __init__(self, path=STANDARD):
        self.table, unchecked = {}, {}
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            m = _ROW.match(line)
            if m:
                key = (m[1], int(m[2]), m[3], int(m[4]))
                into = unchecked if "unchecked" in m[8].lower() else self.table
                into.setdefault(key, (float(m[5]), float(m[6])))
        self.unchecked = unchecked.keys() - self.table.keys()
        self.table = {**unchecked, **self.table}
        if not self.table:
            raise ValueError(f"{path}: no bond valence parameters; it should have lines such as "
                             "'Cu 2  O -2  1.679  0.37  a ?'")

    def charges(self, cation):
        """The charges for which the table has something."""
        return sorted({q for a, q, _, _ in self.table if a == cation and q != 9})

    def find(self, cation, charge, anion, other):
        """(R0, B, the charge it was given for), or None."""
        found = {q: v for (a, q, b, p), v in self.table.items()
                 if (a, b, p) == (cation, anion, other)}
        for q in (charge, 9, *sorted(found, key=lambda q: (abs(q - charge), q))):
            if q in found:
                return (*found[q], q)
        return None


def _hydrogen_oxygen(d):
    """R0 and B of H-O, whose curve is steeper the shorter the bond: Brown, The Chemical Bond in
    Inorganic Chemistry (2002). Three straight pieces, changing over where they meet."""
    pieces = np.array([(0.907, 0.28), (0.569, 0.94), (0.99, 0.59)])
    k = np.digitize(d, (1.05, 1.70))
    return pieces[k, 0], pieces[k, 1]


@dataclass
class Sum:
    """The bond valences around one atom."""
    atom: int
    charge: int                      # that it was given, or that fits best
    assumed: bool                    # the charge was not given
    total: tuple                     # ((smallest, esd), (mean, esd), (largest, esd)) over t
    along: np.ndarray                # at each t
    present: np.ndarray
    bonds: list                      # [(Bond, mean valence)]
    other: list                      # (cation, its charge, anion): parameters of another charge
    unchecked: list                  # the same: parameters the table calls unchecked

    @property
    def off(self):
        """How far the sum is from the charge, mean square over t."""
        return float(((self.along[self.present] - abs(self.charge)) ** 2).mean())


def ion_charge(text):
    """2 of '2', 'Cu2+' or '+2', and -2 of 'O2-'."""
    m = re.fullmatch(r"([A-Z][a-z]?)?([+-]?)(\d*)([+-]?)", text.strip())
    sign = m[2] + m[4] if m else ""
    if len(sign) > 1 or not m or not (m[3] or m[1] and sign):
        raise ValueError(f"'{text}' is not a charge: write 2 or Cu2+")
    return int(m[3] or 1) * (-1 if sign == "-" else 1)


def _given(atoms, charges):
    """{number of the atom: charge} from `charges` {label or element: charge} and the ions."""
    out = {}
    names = {a.label for a in atoms} | {_symbol(a) for a in atoms}
    lost = sorted(set(charges) - names)
    if lost:
        raise ValueError(f"no atom or element '{lost[0]}'")
    for i, a in enumerate(atoms):
        for text in (a.element, a.ion):
            if text and re.fullmatch(r"[A-Z][a-z]?\d*[+-]", text):
                out[i] = ion_charge(text)
        for name in (_symbol(a), a.label):
            if name in charges:
                out[i] = charges[name]
    return out


def _symbol(atom):
    from .geometry import element
    name = element(atom).name
    return "H" if name == "D" else name


def _rank(symbol):
    return ORDER.index(symbol) if symbol in ORDER else len(ORDER)


def _anions(g, given):
    """Which atoms are anions: as given, or by comparing each with its nearest neighbour."""
    atoms, out = g.structure.atoms, []
    for i, a in enumerate(atoms):
        name = _symbol(a)
        if i in given:
            out.append(given[i] < 0)
        elif name not in ORDER:
            out.append(False)
        else:
            near = [b for b in g.neighbours(i, 3.6) if _symbol(atoms[b.image.atom]) != name]
            # hydrogen stands beside an anion that has its charge from elsewhere
            heavy = [b for b in near if _symbol(atoms[b.image.atom]) != "H"] or near
            out.append(bool(heavy) and _rank(name) < _rank(_symbol(atoms[heavy[0].image.atom])))
    return out


def valence_sums(g, table, charges=None):
    """A `Sum` for every atom that has bonds with parameters. Atoms bonded to others of the same
    sign, such as those of organic molecules, have none: their valence is not in this table.

    `charges` is {label or element: charge}. An atom without one has that of its ion; an anion
    its usual one, and a cation that of the table to which its own sum comes closest."""
    atoms = g.structure.atoms
    given = _given(atoms, charges or {})
    negative = _anions(g, given)
    charge = {i: given.get(i, CHARGES.get(_symbol(a)) if negative[i] else None)
              for i, a in enumerate(atoms)}
    around = [None] * len(atoms)

    def bonds(i):
        if around[i] is None:
            around[i] = [b for b in g.surroundings(i, REACH)
                         if negative[b.image.atom] != negative[i]]
        return around[i]
    for i, a in enumerate(atoms):
        if charge[i] is None:                # a cation whose charge was not given
            trials = [_sum(g, table, i, bonds(i), {**charge, i: q})
                      for q in table.charges(_symbol(a))]
            trials = [s for s in trials if s and not any(a_ == _symbol(a) for a_, _, _ in s.other)]
            if trials:
                charge[i] = min(trials, key=lambda s: s.off).charge
    out = []
    for i in range(len(atoms)):
        covalent = any(negative[b.image.atom] == negative[i] for b in g.neighbours(i))
        s = _sum(g, table, i, bonds(i), charge) if charge[i] and not covalent else None
        if s:
            s.assumed = i not in given
            out.append(s)
    return out


def _sum(g, table, i, bonds, charge):
    if not bonds:
        return None
    atoms = g.structure.atoms
    here = g.position(bonds[0].home, home=atoms[i].subsystem)[2]
    total, slopes, listed, other, unchecked = 0.0, [], [], set(), set()
    for b in bonds:
        j = b.image.atom
        up, down = (i, j) if charge[i] > 0 else (j, i)
        if charge[up] is None or charge[down] is None:
            continue
        cation, anion = _symbol(atoms[up]), _symbol(atoms[down])
        if (cation, anion) == ("H", "O"):
            (R0, B), q = _hydrogen_oxygen(b.along), 1
        else:
            found = table.find(cation, charge[up], anion, charge[down])
            if found is None:
                continue
            R0, B, q = found
            if q not in (9, charge[up]):
                other.add((cation, q, anion))
        s = np.exp((R0 - b.along) / B) * g.occupancy(b)
        if s.max() < LEAST:
            continue
        if (cation, q, anion, charge[down]) in table.unchecked:
            unchecked.add((cation, q, anion))
        total = total + s
        slopes += [(k, -(s / B)[:, None] * J) for k, J in b.slopes]
        listed.append((b, float(s[here].mean())))
    if not listed:
        return None
    return Sum(i, charge[i], False, g._summary(total, here, slopes), total, here,
               sorted(listed, key=lambda v: -v[1]), sorted(other), sorted(unchecked))


def instability(g, sums):
    """The global instability index: the root mean square of sum less charge over the atoms of the
    cell; above about 0.2 a structure is strained or wrong."""
    count = np.bincount([m.atom for m in g.images], minlength=len(g.structure.atoms))
    weights = [count[s.atom] * g.structure.atoms[s.atom].occ for s in sums]
    return float(np.sqrt(np.average([s.off for s in sums], weights=weights)))


# Hydrogen bonds ----------------------------------------------------------------------------
@dataclass
class HydrogenBond:
    donor: object                    # the Bond from H to D
    acceptor: object                 # the Bond from H to A
    donor_acceptor: tuple            # ((smallest, esd), (mean, esd), (largest, esd))
    angle: tuple


def hydrogen_bonds(g, donors=DONORS):
    from .geometry import element
    atoms, out = g.structure.atoms, []
    radius = [element(a).vdw_r for a in atoms]
    for i, a in enumerate(atoms):
        if _symbol(a) != "H":
            continue
        near = [b for b in g.neighbours(i, 3.6) if _symbol(atoms[b.image.atom]) != "H"]
        if not near or near[0].distance[1][0] > 1.45:
            continue
        donor, d = near[0], near[0].image.atom
        if _symbol(atoms[d]) not in donors:
            continue
        for b in near[1:]:
            j = b.image.atom
            if _symbol(atoms[j]) not in ACCEPTORS or \
                    b.distance[1][0] > radius[i] + radius[j] - 0.12 or b.distance[1][0] < 1.0:
                continue
            angle, away = g.angle(donor, b), g.apart(donor, b)
            if angle and angle[1][0] > 100 and away[1][0] < radius[d] + radius[j] + 0.5:
                out.append(HydrogenBond(donor, b, away, angle))
    return out


def hydrogen_loop(g):
    """The hydrogen bonds as a loop of a CIF."""
    from .project import number
    label, head = [a.label for a in g.structure.atoms], "_geom_hbond"
    rows = [[label[b.donor.image.atom], label[b.donor.home.atom], label[b.acceptor.image.atom],
             g.symmetry_code(b.donor), g.symmetry_code(b.acceptor),
             *(number(*v[1]) for v in (b.donor.distance, b.acceptor.distance, b.donor_acceptor,
                                       b.angle))] for b in hydrogen_bonds(g)]
    return [*(f"{head}_atom_site_label_{k}" for k in "DHA"),
            *(f"{head}_site_symmetry_{k}" for k in "DA"),
            *(f"{head}_distance_{k}" for k in ("DH", "HA", "DA")), f"{head}_angle_DHA"], rows
