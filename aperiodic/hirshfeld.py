"""Hirshfeld atoms: form factors from the calculated electron density of the molecules.

Hirshfeld, Theor. Chim. Acta 44 (1977) 129; Jayatilaka & Dittrich, Acta Cryst. A64 (2008) 383; Capelli
et al., IUCrJ 1 (2014) 361. A quantum chemical program gives the density of a molecule as it is in the
crystal. Each atom gets the share of it that it would have in a molecule of free atoms:

    rho_a(r) = rho(r) rho0_a(r) / sum_b rho0_b(r)

It is kept as radial functions times real spherical harmonics about the nucleus,

    rho_a(r) = sum_lm R_lm(r) Y_lm(r/r),    f_a(k) = 4 pi sum_lm i^l Y_lm(k/k) int R_lm(r) j_l(kr) r^2 dr

so that one calculation serves any reflection. The form factors belong to the positions they were calculated
for; `rounds` of calculation and refinement follow each other until nothing moves. The free atoms are
the Hartree-Fock ones of the multipole model (H to Xe). PySCF, an optional package, does the quantum chemistry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import lpmv, spherical_jn

from .multipole import BOHR, configuration, shell_density

KEYS = {"method", "basis", "charges", "spins", "surroundings", "rounds", "file"}
DEFAULTS = {"method": "pbe0", "basis": "def2-svp", "surroundings": 8.0, "rounds": 10}
LMAX, SHELLS, DIRECTIONS = 9, 90, 590
MOST = 400                                     # atoms of one molecule


def settings(block):
    """The block `hirshfeld` of a project with what it leaves out; `true` is all defaults."""
    from .project import _known
    if block is True:
        block = {}
    if not isinstance(block, dict):
        raise ValueError("'hirshfeld' is a block with the keys " + ", ".join(sorted(KEYS)) + ", or true")
    _known(block, KEYS, "hirshfeld")
    for key in "charges", "spins":
        if block.get(key) is not None and not isinstance(block[key], dict):
            raise ValueError(f"hirshfeld: '{key}' has the form {{N1: 1, Cl1: -1}}, one atom for each molecule")
    out = {**DEFAULTS, **block}
    if not isinstance(out["rounds"], int) or out["rounds"] < 0:
        raise ValueError("hirshfeld: 'rounds' is a whole number; 0 keeps the densities of 'file'")
    return out


# Real spherical harmonics, orthonormal -----------------------------------------------------
@lru_cache
def _orders(lmax):
    return np.array([(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)])


def harmonics(directions, lmax=LMAX):
    """Y_lm of unit vectors, one column for each l and m = -l ... l."""
    from math import factorial
    x, y, z = np.asarray(directions, float).T
    phi, out = np.arctan2(y, x), []
    for l, m in _orders(lmax):
        a = abs(m)
        front = np.sqrt((2 * l + 1) / (4 * np.pi) * factorial(l - a) / factorial(l + a))
        p = front * (-1) ** a * lpmv(a, l, np.clip(z, -1, 1))
        out.append(p if m == 0 else np.sqrt(2) * p * (np.cos(a * phi) if m > 0 else np.sin(a * phi)))
    return np.stack(out, axis=1)


# One atom ----------------------------------------------------------------------------------
class HirshfeldAtom:
    """The density of one atom: `values` (shells, harmonics) in e/bohr^3 at the distances `r` in bohr,
    each with the weight `w` of an integral over r^2 dr. Axes: the Cartesian ones of the crystal."""
    names = ()                                 # nothing of it is refined

    def __init__(self, r, w, values):
        self.r, self.w, self.values = (np.asarray(v, float) for v in (r, w, values))
        self.lmax = int(round(np.sqrt(self.values.shape[1]))) - 1
        self._known = {}

    @property
    def electrons(self):
        return float(self.w @ self.values[:, 0]) * np.sqrt(4 * np.pi)

    @property
    def dipole(self):
        """The first moment of the electrons, in e A along the axes."""
        if not self.lmax:
            return np.zeros(3)
        v = np.sqrt(4 * np.pi / 3) * (self.w * self.r) @ self.values[:, 1:4]       # y, z, x
        return v[[2, 0, 1]] * BOHR

    def factor(self, cartesian):
        """f for scattering vectors h, |h| = 1/d in 1/A, without dispersion."""
        cartesian = np.ascontiguousarray(cartesian, float)
        key = cartesian.shape, cartesian.tobytes()
        if key in self._known:
            return self._known[key]
        size = np.linalg.norm(cartesian, axis=1)
        # as many Bessel functions as there are lengths, not reflections
        lengths, which = np.unique(np.round(size, 9), return_inverse=True)
        k = 2 * np.pi * lengths * BOHR
        Y = harmonics(np.divide(cartesian, size[:, None], out=np.tile([0, 0, 1.0], (len(size), 1)),
                                where=size[:, None] > 1e-12), self.lmax)
        l = _orders(self.lmax)[:, 0]
        f = np.zeros(len(size), complex)
        for n in range(self.lmax + 1):
            J = spherical_jn(n, np.outer(k, self.r)) * self.w
            part = J @ self.values[:, l == n]
            f += 4 * np.pi * 1j ** n * (Y[:, l == n] * part[which.reshape(-1)]).sum(1)
        if len(self._known) > 200:
            self._known.clear()
        self._known[key] = f
        return f


# Molecules in the crystal --------------------------------------------------------------------
@dataclass
class Member:
    atom: int
    R: np.ndarray                              # x' = R x + t
    t: np.ndarray
    x: np.ndarray


@dataclass
class Molecule:
    members: list
    charge: int = 0
    spin: int = 0                              # unpaired electrons
    places: np.ndarray = field(default=None, repr=False)               # Cartesian, A

    def name(self, structure):
        count = {}
        for m in self.members:
            s = symbol(structure.atoms[m.atom])
            count[s] = count.get(s, 0) + 1
        order = sorted(count, key=lambda s: (s != "C", s != "H" or "C" not in count, s))
        return "".join(f"{s}{count[s] if count[s] > 1 else ''}" for s in order)


def symbol(atom):
    """The element, H for deuterium."""
    from .geometry import element
    name = element(atom).name
    return "H" if name == "D" else name


def _possible(structure):
    """Refuses what this cannot do, before anything is calculated."""
    if structure.group.modulated or structure.subsystems:
        raise ValueError("hirshfeld: not for modulated structures")
    for a in structure.atoms:
        if a.occ < 0.999 or a.part:
            raise ValueError(f"hirshfeld: {a.label} is disordered or not always there, and a molecule needs "
                             "whole atoms. Refine this structure with free atoms")
        if a.multipole or a.shell:
            raise ValueError(f"hirshfeld: {a.label} has a multipole or shell block; take it out")
        configuration(symbol(a))
        shell_density(symbol(a), {}, np.ones(1))         # says up to which element


def molecules(structure, geometry=None):
    """The molecules and ions that hold every atom of the asymmetric unit once at least, by its bonds."""
    from .geometry import Geometry
    _possible(structure)
    geometry = geometry or Geometry(structure)
    cell, ops = structure.cell, structure.group.operations
    bonds = {}

    def bonded(i):
        if i not in bonds:
            home = next(m for m in geometry.images if m.atom == i)
            R0, t0 = ops[home.op].R3, ops[home.op].v[:3]
            assert home.op == 0 or np.allclose(R0 @ structure.atoms[i].x + t0, structure.atoms[i].x)
            bonds[i] = [(b.image.atom, ops[b.image.op].R3, b.image.x + b.n
                         - ops[b.image.op].R3 @ structure.atoms[b.image.atom].x)
                        for b in geometry.neighbours(i)]
        return bonds[i]

    out, done = [], set()
    for i, atom in enumerate(structure.atoms):
        if i in done:
            continue
        members = [Member(i, np.eye(3), np.zeros(3), atom.x.copy())]
        for m in members:                      # it grows meanwhile
            for j, R, t in bonded(m.atom):
                x = m.R @ (R @ structure.atoms[j].x + t) + m.t
                near = [n for n in members if n.atom == j]
                d = [np.linalg.norm((x - n.x) @ cell.direct) for n in near]
                if d and min(d) < 0.05:
                    continue
                if any(np.linalg.norm((x - n.x - np.round(x - n.x)) @ cell.direct) < 0.05 for n in near) \
                        or len(members) >= MOST:
                    raise ValueError(
                        f"hirshfeld: the bonds of {atom.label} go on through the whole crystal, and only "
                        "molecules and separate ions can be calculated. If a contact was taken for a "
                        "bond, list it under `bonds: {cut: ..}`")
                members.append(Member(j, m.R @ R, m.R @ t + m.t, x))
        done |= {m.atom for m in members}
        out.append(Molecule(members, places=np.array([m.x for m in members]) @ cell.direct))
    return out


def with_charges(structure, found, charges=None, spins=None):
    """Gives the molecules their charge and unpaired electrons, {label of any of its atoms: number}."""
    labels = [a.label for a in structure.atoms]
    for what, given in ("charge", charges), ("spin", spins):
        for label, value in (given or {}).items():
            if label not in labels:
                raise ValueError(f"hirshfeld: there is no atom '{label}' (under '{what}s')")
            if int(value) != value:
                raise ValueError(f"hirshfeld: the {what} of the molecule with {label} is a whole number")
            for m in found:
                if any(labels[a.atom] == label for a in m.members):
                    setattr(m, what, int(value))
    import gemmi
    total = 0
    for m in found:
        n = sum(gemmi.Element(symbol(structure.atoms[a.atom])).atomic_number for a in m.members) - m.charge
        if (n - m.spin) % 2:
            name = structure.atoms[m.members[0].atom].label
            raise ValueError(
                f"hirshfeld: {m.name(structure)} with the charge {m.charge:+d} has {n} electrons, and "
                f"{m.spin} unpaired ones do not fit. Give `charges: {{{name}: ..}}` or `spins: "
                f"{{{name}: ..}}`; a hydrogen atom may be missing")
        # how many of it are in the cell: its first atom, by multiplicity
        first = m.members[0].atom
        total += m.charge * structure.multiplicity(first) / sum(a.atom == first for a in m.members)
    if abs(total) > 1e-6:
        raise ValueError(f"hirshfeld: the charges of the molecules in the cell add up to {total:+g}, not to 0")
    return found


# Quantum chemistry ---------------------------------------------------------------------------
def _pyscf():
    try:
        import pyscf
        from pyscf import dft, gto, qmmm, scf
    except ImportError:
        raise ValueError("Hirshfeld atoms need PySCF: `pip install pyscf` (Linux and macOS; on Windows "
                         "inside WSL)") from None
    return pyscf, gto, scf, dft, qmmm


@lru_cache
def _sphere():
    from pyscf.dft.LebedevGrid import MakeAngularGrid
    grid = MakeAngularGrid(DIRECTIONS)
    return grid[:, :3], grid[:, 3] * 4 * np.pi, harmonics(grid[:, :3])


@lru_cache
def radii(element):
    """Distances in bohr and weights for r^2 dr; dense at the nucleus (Treutler & Ahlrichs' map)."""
    import gemmi
    z = gemmi.Element(element).atomic_number
    x = np.cos(np.pi * np.arange(1, SHELLS + 1) / (SHELLS + 1))
    size = (0.8 if z == 1 else 1.0 if z < 11 else 1.2) / np.log(2)
    r = -size * (1 + x) ** 0.6 * np.log((1 - x) / 2)
    slope = size * (1 + x) ** 0.6 * (-0.6 / (1 + x) * np.log((1 - x) / 2) + 1 / (1 - x))
    w = np.pi / (SHELLS + 1) * np.sqrt(1 - x * x) * slope * r * r
    keep = r < 25
    return r[keep], w[keep]


class Wave:
    """A molecule's density from PySCF."""

    def __init__(self, structure, molecule, method, basis):
        _, gto, scf, dft, _ = _pyscf()
        self.symbols = [symbol(structure.atoms[m.atom]) for m in molecule.members]
        self.places, self.molecule = molecule.places / BOHR, molecule
        import gemmi
        heavy = {s for s in self.symbols if gemmi.Element(s).atomic_number > 36}
        try:
            self.mol = gto.M(atom=list(zip(self.symbols, self.places)), unit="Bohr", basis=basis,
                             ecp={s: basis for s in heavy} if basis.lower().startswith("def2") else {},
                             charge=molecule.charge, spin=molecule.spin, verbose=0)
        except (KeyError, RuntimeError) as e:
            raise ValueError(f"hirshfeld: PySCF has no basis '{basis}' for "
                             f"{', '.join(sorted(set(self.symbols)))} "
                             f"({str(e).strip() or type(e).__name__})") from None
        hf = method.lower() == "hf"
        open_shell = molecule.spin > 0
        if hf:
            self.solver = (scf.UHF if open_shell else scf.RHF)(self.mol)
        else:
            self.solver = (dft.UKS if open_shell else dft.RKS)(self.mol)
            self.solver.xc = method
            # finer ones move the form factors by less than 0.0001 e
            self.solver.grids.level = 1 if max(self.mol.atom_charges()) < 19 else 2
            try:
                dft.libxc.parse_xc(method)
            except (KeyError, ValueError):
                raise ValueError(f"hirshfeld: PySCF does not know the method '{method}'; hf, pbe, pbe0, "
                                 "b3lyp, blyp, r2scan ..") from None
        self.solver = self.solver.density_fit()
        self.density = None

    def solve(self, charges=None, close=1e-8):
        """The density with (places in bohr, charges) around it, to `close` hartree."""
        *_, qmmm = _pyscf()
        solver = self.solver
        if charges is not None and len(charges[0]):
            solver = qmmm.mm_charge(solver, charges[0], charges[1], unit="Bohr")
        solver.conv_tol = close
        solver.kernel(dm0=self.density)
        if not solver.converged:
            solver = solver.newton()
            solver.kernel(dm0=solver.make_rdm1())
            if not solver.converged:
                raise ValueError(f"hirshfeld: the calculation of {len(self.symbols)} atoms did not converge. "
                                 "Look at the structure, the charges and the spins; try the method 'hf'")
        self.density, self.energy = solver.make_rdm1(), float(solver.e_tot)
        return self.density

    def rho(self, X):
        """e/bohr^3 at points in bohr, with the electrons that a pseudopotential stands for."""
        dm = self.density if np.ndim(self.density) == 2 else self.density[0] + self.density[1]
        out = np.empty(len(X))
        step = max(1000, int(3e7 // self.mol.nao))
        for a in range(0, len(X), step):
            ao = self.mol.eval_gto("GTOval_sph", X[a:a + step])
            out[a:a + step] = np.einsum("ij,ij->i", ao @ dm, ao)
        for k, s in enumerate(self.symbols):
            if lost := self.mol.atom_nelec_core(k):
                out += shell_density(s, _core(s, lost), np.linalg.norm(X - self.places[k], axis=1))
        return out

    def free(self, X, only=None):
        return sum(shell_density(self.symbols[k], configuration(self.symbols[k]),
                                 np.linalg.norm(X - self.places[k], axis=1))
                   for k in (range(len(self.symbols)) if only is None else [only]))

    def atom(self, k):
        """The share of member k."""
        v, wv, Y = _sphere()
        r, w = radii(self.symbols[k])
        X = (r[:, None, None] * v).reshape(-1, 3) + self.places[k]
        own, total = self.free(X, k), self.free(X)
        share = np.divide(own, total, out=np.zeros(len(X)), where=total > 1e-30)
        return HirshfeldAtom(r, w, ((share * self.rho(X)).reshape(len(r), -1) * wv) @ Y)


def _core(element, n):
    """The innermost n electrons, in the order pseudopotentials take them: by shells 1s .. 3d, 4s .."""
    left, out = n, {}
    for shell in sorted(configuration(element), key=lambda s: (int(s[0]), "spd".index(s[1]))):
        out[shell] = min(left, configuration(element)[shell])
        left -= out[shell]
    return {k: v for k, v in out.items() if v}


def _around(structure, found, k, reach, atoms):
    """The charges and dipoles of all molecules with an atom within `reach` (A) of molecule k."""
    from .geometry import translations
    cell, own = structure.cell, found[k].places
    places, charges = [], []
    apart = 0.01                                # A between the two charges that stand for a dipole
    for m in found:
        X = np.array([a.x for a in m.members])
        seen = []
        size = np.linalg.norm(m.places - m.places.mean(0), axis=1).max()
        ours = np.linalg.norm(own - own.mean(0), axis=1).max()
        for op in structure.group.operations:
            Y = X @ op.R3.T + op.v[:3]
            base = np.round(Y.mean(0) - found[k].places.mean(0) @ np.linalg.inv(cell.direct))
            for n in translations(cell, reach + size + ours):
                Z = (Y - base + n) @ cell.direct
                d = np.linalg.norm(Z.mean(0) - own.mean(0))
                if d > reach + size + ours + 0.1:
                    continue
                gap = np.linalg.norm(Z[:, None] - own, axis=2)
                if gap.min() > reach or gap.min() < 0.05:      # itself
                    continue
                order = Z[np.lexsort(np.round(Z, 2).T)]
                if any(np.allclose(order, s, atol=0.03) for s in seen):
                    continue
                seen.append(order)
                turn = cell.cartesian_rotation(op.R3)
                for a, z in zip(m.members, Z):
                    q, p = atoms[a.atom]
                    p = turn @ cell.cartesian_rotation(a.R) @ p
                    size_p = np.linalg.norm(p)
                    places.append(z)
                    charges.append(q)
                    if size_p > 1e-6:
                        places += [z + p / size_p * apart / 2, z - p / size_p * apart / 2]
                        charges += [size_p / apart, -size_p / apart]
    return np.array(places).reshape(-1, 3) / BOHR, np.array(charges)


@dataclass
class Report:
    names: list
    energies: list
    charges: dict
    fields: int                                 # rounds until the charges around agreed


class Calculation:
    """Hirshfeld atoms for a structure; `run` again after the atoms have moved."""

    def __init__(self, structure, method=DEFAULTS["method"], basis=DEFAULTS["basis"], charges=None,
                 spins=None, surroundings=DEFAULTS["surroundings"], **_):
        self.structure, self.method, self.basis = structure, str(method), str(basis)
        self.charges, self.spins, self.reach = charges, spins, float(surroundings or 0)
        self.densities, self.moments = {}, None
        self.check()

    def check(self):
        return with_charges(self.structure, molecules(self.structure), self.charges, self.spins)

    def run(self, tell=lambda text: None):
        import gemmi
        st = self.structure
        found = self.check()
        waves = [Wave(st, m, self.method, self.basis) for m in found]
        for k, w in enumerate(waves):            # begin where the last round ended
            old = self.densities.get(k)
            w.density = old if old is not None and np.shape(old)[-1] == w.mol.nao else None
        # each atom from the member that is itself, without a turn
        source = {}
        for k, m in enumerate(found):
            for n, a in enumerate(m.members):
                if a.atom not in source or np.allclose(a.R, np.eye(3)) and not source[a.atom][2]:
                    source[a.atom] = k, n, np.allclose(a.R, np.eye(3))
        moments, atoms, change = self.moments, {}, np.inf
        for turn in range(1, 12):
            for k, w in enumerate(waves):
                w.solve(_around(st, found, k, self.reach, moments) if self.reach and moments else None,
                        1e-6 if self.reach and change > 0.02 else 1e-8)
                tell(f"  {found[k].name(st)}: {w.energy:.6f} hartree")
            atoms = {i: _turned(waves[k].atom(n), found[k].members[n], st.cell)
                     for i, (k, n, _) in source.items()}
            new = {}
            for i, a in atoms.items():
                z = gemmi.Element(symbol(st.atoms[i])).atomic_number
                new[i] = z - a.electrons, self._projected(i, -a.dipole)
            _neutral(st, found, new)
            change = np.inf if moments is None else max(
                max(abs(new[i][0] - moments[i][0]), np.abs(new[i][1] - moments[i][1]).max()) for i in new)
            moments = new
            if not self.reach or change < 0.003:
                break
        self.densities = {k: w.density for k, w in enumerate(waves)}
        self.moments = moments
        for i, a in atoms.items():
            st.atoms[i].hirshfeld = a
        return Report([m.name(st) for m in found], [w.energy for w in waves],
                      {st.atoms[i].label: moments[i][0] for i in sorted(moments)}, turn)

    def _projected(self, i, p):
        """A dipole as the symmetry of the site has it."""
        st = self.structure
        ops = [st.cell.cartesian_rotation(op.R3) for op, _ in st.stabilisers[i]]
        return np.mean(ops, axis=0) @ p


def _neutral(structure, found, moments):
    """Takes out what the numerical integrals leave of a wrong total charge."""
    for m in found:
        left = m.charge - sum(moments[a.atom][0] for a in m.members)
        for i in {a.atom for a in m.members}:
            q, p = moments[i]
            moments[i] = q + left / len(m.members), p


def _turned(atom, member, cell):
    """The density in the axes of the atom that is listed, from that of a copy of it."""
    if np.allclose(member.R, np.eye(3)):
        return atom
    v, wv, Y = _sphere()
    # rho(v) of the listed atom is that of the copy at R v
    turned = harmonics(v @ cell.cartesian_rotation(member.R).T)
    D = (turned * wv[:, None]).T @ Y            # Y_a(R v) = sum_b D_ab Y_b(v)
    return HirshfeldAtom(atom.r, atom.w, atom.values @ D)


# Files -----------------------------------------------------------------------------------------
def save(path, structure):
    data = {"labels": np.array([a.label for a in structure.atoms]), "cell": structure.cell.direct,
            "places": np.array([a.x for a in structure.atoms])}
    for i, a in enumerate(structure.atoms):
        data |= {f"r{i}": a.hirshfeld.r, f"w{i}": a.hirshfeld.w, f"values{i}": a.hirshfeld.values}
    np.savez_compressed(path, **data)


def attach(path, structure):
    """Gives the atoms of a structure the densities of a file, by their labels."""
    again = "Take out 'file' and refine again, to calculate the densities"
    try:
        with np.load(path, allow_pickle=False) as z:
            labels = {str(s): k for k, s in enumerate(z["labels"])}
            cell = z["cell"]
            if abs(cell - structure.cell.direct).max() > 0.02 * abs(cell).max():
                raise ValueError(f"hirshfeld: {Path(path).name} belongs to another cell. {again}")
            for a in structure.atoms:
                if a.label not in labels:
                    raise ValueError(f"hirshfeld: {Path(path).name} has no density for {a.label}. {again}")
                k = labels[a.label]
                if np.linalg.norm((a.x - z["places"][k]) @ cell) > 0.5:
                    raise ValueError(f"hirshfeld: {a.label} is not where it was when {Path(path).name} "
                                     f"was made. {again}")
                a.hirshfeld = HirshfeldAtom(z[f"r{k}"], z[f"w{k}"], z[f"values{k}"])
    except FileNotFoundError:
        raise ValueError(f"hirshfeld: there is no file '{path}'. {again}") from None
    except (KeyError, OSError) as e:
        raise ValueError(f"hirshfeld: '{path}' does not hold densities of atoms ({e})") from None


def show(project):
    """What `check` says of the block, before anything is calculated."""
    from . import answers
    rounds, st = Rounds(project), project.structure
    s = rounds.settings
    if rounds.calculation is None:
        print(f"Hirshfeld atoms: the densities of {s['file']} are kept")
        return
    found = rounds.calculation.check()
    print(f"Hirshfeld atoms, {s['method']}/{s['basis']}, of")
    for m in found:
        print(f"  {m.name(st)} with {st.atoms[m.members[0].atom].label}: {len(m.members)} atoms, charge "
              f"{m.charge:+d}, {m.spin} unpaired electrons")
    answers.note(hirshfeld={"molecules": [
        {"formula": m.name(st), "atoms": [st.atoms[a.atom].label for a in m.members],
         "charge": m.charge, "unpaired": m.spin} for m in found]})
    if any(a.hirshfeld is None for a in st.atoms):
        project.structure.uncalculated = True
        print("  they are calculated by `refine`; until then these are free atoms")


# Refinement --------------------------------------------------------------------------------------
class Rounds:
    """Calculation and refinement by turns, for a project with the block `hirshfeld`."""
    ENOUGH = 0.05                              # largest shift between two rounds, in esds

    def __init__(self, project):
        self.project, self.settings = project, settings(project.doc["hirshfeld"])
        self.calculation = None if not self.settings["rounds"] else Calculation(
            project.structure, **{k: v for k, v in self.settings.items() if k not in ("rounds", "file")})
        if self.calculation is None and not project.doc["hirshfeld"].get("file"):
            raise ValueError("hirshfeld: 'rounds: 0' needs a 'file' with the densities")
        self.shift, self.report = np.inf, None

    def run(self, data, refine, tell=print):
        """`refine(data)` makes a refinement, runs it and returns it with its result."""
        structure = self.project.structure
        if self.calculation is None:
            self.shift = 0.0
            return refine(data)
        self.project.structure.uncalculated = True         # mistakes come before the long calculation
        self.project.refinement(data)
        self.project.structure.uncalculated = False
        for n in range(1, self.settings["rounds"] + 1):
            before = structure.get().copy()
            tell(f"round {n}: {self.settings['method']}/{self.settings['basis']}")
            self.report = self.calculation.run(tell)
            r, res = refine(data)
            names = structure.names
            esds = np.array([res.esds.get(k, 0.0) for k in names])
            moved = abs(structure.get() - before)
            k = int(np.argmax(np.divide(moved, esds, out=np.zeros(len(moved)), where=esds > 0)))
            self.shift = moved[k] / esds[k] if esds[k] else 0.0
            tell(f"round {n}: R1 {res.R1:.4f}, wR2 {res.wR2:.4f}, largest shift since the last round "
                 f"{self.shift:.2f} esds" + (f" ({names[k]})" if esds[k] else ""))
            if self.shift < self.ENOUGH:
                break
        return r, res

    @property
    def converged(self):
        return self.shift < self.ENOUGH

    def note(self):
        """What the last calculation says of the molecules."""
        from . import answers
        if not self.report:
            return
        for name, energy in zip(self.report.names, self.report.energies):
            print(f"  {name}: {energy:.6f} hartree in the field of the crystal"
                  if self.calculation.reach else f"  {name}: {energy:.6f} hartree")
        print("Hirshfeld charges: " + ", ".join(f"{k} {q:+.2f}" for k, q in self.report.charges.items()))
        answers.note(hirshfeld={
            "molecules": self.report.names, "energies": self.report.energies,
            "charges": {k: round(float(q), 4) for k, q in self.report.charges.items()},
            "method": self.calculation.method, "basis": self.calculation.basis,
            "last_shift_over_esd": float(self.shift)})
