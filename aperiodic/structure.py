"""Atoms, their parameters, and structure factors with analytic derivatives.

The structure factor of a (3+1)-dimensional structure, and with an integral over each of x4, x5
... that of a (3+d)-dimensional one, is

    F(H) = sum_atoms sum_ops exp(2 pi i H.v) G(H R),
    G(H) = f(|h + m q|) * int_0^1 dx4 p(x4) exp(-2 pi^2 hq.U(x4).hq)
                              exp(2 pi i [h.x + m x4 + hq.u(x4)]),     hq = h + m q,

where x4 is the internal coordinate of the atom's average position and u, U, p and the
moment are periodic functions of it. With no modulation the integral is 1 for m = 0 and
0 for every satellite, so ordinary structures are the special case and not a second path.

Conventions
    x, u    fractional coordinates of the basic cell
    U       U_ij of the CIF definition, exp(-2 pi^2 sum h_i a*_i U_ij a*_j h_j), order
            11 22 33 12 13 23
    C, D    anharmonic coefficients, times 10^3 and 10^4 (see anharmonic.py)
    moment  Bohr magnetons along the unit vectors a/|a|, b/|b|, c/|c| (magCIF crystalaxis)
    s, c    coefficients of sin(2 pi n x4) and cos(2 pi n x4); with several modulation vectors
            n x4 is n1 x4 + n2 x5 ..., and the pairs (n1, n2) are those of `SuperspaceGroup.waves`
    Pv, k   multipole populations and contractions, in the atom's own axes (see multipole.py)
    radius, K  of the sphere on which the atoms of a spinning molecule are, and the harmonics of
            their density on it, in the Cartesian axes of the crystal (see shell.py)
    p       coefficients of the Legendre polynomials P_n(t), t from -1 to 1 across a crenel; a
            crenel of width 1 is a full site whose displacement jumps half a period from x40
    crenel  with several modulation vectors one strip (centre, width) for each row n of `strips`:
            the atom is where every n1 x4 + n2 x5 ... is in its strip, and the polynomials of
            strip k are the k-th, (k + number of strips)-th ... pairs
    occ     chemical occupancy: 1 for a full site, special position or not
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass, field
from functools import lru_cache
import os

import numpy as np
from scipy.sparse import csc_array

from . import anharmonic, kernels
from .cell import Cell
from .composite import Subsystem, matrix
from .multipole import Multipole
from .neutrons import nuclide, scattering_length, varies
from .scattering import (MAGNETIC_LENGTH, absorptive_factor, magnetic_form_factor,
                         scattering_factor)
from .shell import Shell
from .symmetry import Operation, SuperspaceGroup, alike

U_INDEX = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
U_NAMES = ("U11", "U22", "U33", "U12", "U13", "U23")
XYZ = ("x", "y", "z")
TWO_PI = 2 * np.pi
BLOCK = 500                              # reflections that a thread takes at a time


def u_matrix(v):
    m = np.zeros(np.shape(v)[:-1] + (3, 3))
    for k, (i, j) in enumerate(U_INDEX):
        m[..., i, j] = m[..., j, i] = np.asarray(v)[..., k]
    return m


def u_vector(m):
    return np.stack([m[..., i, j] for i, j in U_INDEX], axis=-1)


def _harmonics(a, width):
    """[(sin, cos), ...] -> array (n, 2, width)."""
    a = np.asarray(a if a is not None else [], float)
    return a.reshape(-1, 2, width) if a.size else np.zeros((0, 2, width))


@dataclass
class Atom:
    label: str
    element: str
    x: np.ndarray
    U: object = 0.01                 # a number is isotropic, six numbers anisotropic
    occ: float = 1.0
    ion: str | None = None           # magnetic ion; needed with a moment
    g: float = 2.0
    dispersion: tuple | None = None  # (f', f''), otherwise computed from the wavelength
    disp: np.ndarray = None          # displacement harmonics (n, sin/cos, 3)
    U_mod: np.ndarray = None         # (n, sin/cos, 6)
    occ_mod: np.ndarray = None       # (n, sin/cos)
    moment: np.ndarray | None = None
    moment_mod: np.ndarray = None    # (n, sin/cos, 3)
    crenel: tuple | None = None      # (centre, width) of the occupied x4 interval, or rows of them
    anharmonic: np.ndarray = None    # C (10 numbers), or C and D (25), E (46), F (74)
    legendre: bool = False           # disp, U_mod hold (P1, P2), (P3, P4)..., not (sin, cos)
    multipole: object = None         # the arguments of a `Multipole`
    shell: object = None             # the arguments of a `Shell`: atoms of a molecule that spins
    subsystem: int = 1               # of a composite crystal; x, U and the waves refer to it
    strips: np.ndarray = None        # whole numbers n for each row of crenel; along x4, x5 ...
                                     # unless given
    nuclear: bool = True             # False: only its moment scatters
    hirshfeld: object = None         # a `HirshfeldAtom`: its form factor for X-rays
    part: int = 0                    # of a disorder: atoms of different parts, but for part 0, do
                                     # not meet; those of a negative one have no bonds to images

    def __post_init__(self):
        if self.element[:1].isdigit():
            nuclide(self.element)            # says how an isotope is written
        self.x = np.asarray(self.x, float).copy()
        self.isotropic = np.size(self.U) == 1
        self.U = np.atleast_1d(np.asarray(self.U, float)).copy()
        if len(self.U) not in (1, 6):
            raise ValueError(f"{self.label}: U needs one number or six")
        self.anharmonic = np.array([] if self.anharmonic is None else self.anharmonic, float)
        if self.anharmonic.shape not in {(n,) for n in anharmonic.LENGTHS}:
            raise ValueError(f"{self.label}: the anharmonic tensors have 10 (C), 15 (D), 21 (E) "
                             "and 28 (F) numbers, and each needs those before it")
        if self.isotropic and len(self.anharmonic):
            raise ValueError(f"{self.label}: an anharmonic atom needs an anisotropic U")
        self.disp = _harmonics(self.disp, 3)
        self.U_mod = _harmonics(self.U_mod, 6)
        self.occ_mod = _harmonics(self.occ_mod, 1)
        self.moment_mod = _harmonics(self.moment_mod, 3)
        self.magnetic = self.moment is not None or len(self.moment_mod) > 0
        self.moment = np.zeros(3) if self.moment is None else np.asarray(self.moment, float).copy()
        if self.isotropic and len(self.U_mod):
            raise ValueError(f"{self.label}: a modulated U must be anisotropic")
        if self.magnetic and not self.ion:
            raise ValueError(f"{self.label}: a magnetic atom needs 'ion' for its form factor")
        if not self.nuclear and not self.magnetic:
            raise ValueError(f"{self.label}: without its nucleus an atom needs a moment")
        if self.crenel is not None and np.ndim(self.crenel) == 2:
            self.crenel = np.array(self.crenel, float).reshape(-1, 2)
        if self.legendre and self.crenel is None:
            raise ValueError(f"{self.label}: Legendre polynomials need a crenel to span")
        if self.multipole is not None:
            if self.magnetic:
                raise ValueError(f"{self.label}: a magnetic atom cannot have multipoles")
            self.multipole = Multipole(self, **self.multipole)
        if self.shell is not None:
            if self.modulated or self.magnetic or self.multipole:
                raise ValueError(f"{self.label}: the atoms on a shell cannot be modulated or "
                                 "magnetic, or have multipoles")
            self.shell = Shell(self, **self.shell)
        if int(self.part) != self.part:
            raise ValueError(f"{self.label}: 'part' is a whole number")
        self.part = int(self.part)
        self.names = self._names()

    def meets(self, other):
        """Whether the two can be there at once, by their parts of a disorder."""
        return self.part == other.part or not self.part or not other.part

    @property
    def aspherical(self):
        """The block that gives the atom a form factor with directions, if it has one."""
        return self.multipole or self.shell

    @property
    def count(self):
        """How many atoms a full site holds: more than one if they are on a shell."""
        return self.shell.atoms if self.shell else 1

    @property
    def modulated(self):
        return bool(len(self.disp) or len(self.U_mod) or len(self.occ_mod)
                    or len(self.moment_mod) or self.crenel is not None)

    @property
    def edges(self):
        """(centre, width) of each strip of the crenel, in rows."""
        return np.reshape([] if self.crenel is None else self.crenel, (-1, 2))

    # The parameter vector -------------------------------------------------------------
    def _names(self):
        def block(n, names):
            return [f"{a}{sc}{k + 1}" for k in range(n) for sc in "sc" for a in names]
        n = ["occ", *XYZ, *(("Uiso",) if self.isotropic else U_NAMES),
             *anharmonic.NAMES[:len(self.anharmonic)]]
        for waves, axes in ((self.disp, XYZ), (self.U_mod, U_NAMES)):
            if self.legendre:
                m = len(self.edges)
                n += [f"{a}p{2 * (k // m) + j}" + (f"_{k % m + 1}" if k % m else "")
                      for k in range(len(waves)) for j in (1, 2) for a in axes]
            else:
                n += block(len(waves), axes)
        n += block(len(self.occ_mod), ("occ",))
        if self.magnetic:
            n += ["mx", "my", "mz"] + block(len(self.moment_mod), ("mx", "my", "mz"))
        for k in range(len(self.edges)):
            n += [name + (f"_{k + 1}" if k else "") for name in ("x40", "delta")]
        if self.aspherical:
            n += self.aspherical.names
        return n

    def get(self):
        p = [[self.occ], self.x, self.U, self.anharmonic, self.disp.ravel(), self.U_mod.ravel(),
             self.occ_mod.ravel()]
        if self.magnetic:
            p += [self.moment, self.moment_mod.ravel()]
        if self.crenel is not None:
            p += [np.ravel(self.crenel)]
        if self.aspherical:
            p += [self.aspherical.get()]
        return np.concatenate(p)

    def set(self, p):
        i = 0

        def take(n):
            nonlocal i
            i += n
            return np.array(p[i - n:i], float)
        self.occ = float(take(1)[0])
        self.x = take(3)
        self.U = take(len(self.U))
        self.anharmonic = take(len(self.anharmonic))
        self.disp = take(self.disp.size).reshape(self.disp.shape)
        self.U_mod = take(self.U_mod.size).reshape(self.U_mod.shape)
        self.occ_mod = take(self.occ_mod.size).reshape(self.occ_mod.shape)
        if self.magnetic:
            self.moment = take(3)
            self.moment_mod = take(self.moment_mod.size).reshape(self.moment_mod.shape)
        if self.crenel is not None:
            self.crenel = tuple(take(2)) if np.ndim(self.crenel) == 1 else \
                take(self.crenel.size).reshape(-1, 2)
        if self.aspherical:
            self.aspherical.set(take(len(self.aspherical.names)))


def _turned_strips(strips, op):
    """Which strip an operation makes of each, and with what sign."""
    out = np.round(strips @ np.linalg.inv(op.E)).astype(int)
    to, sign = np.zeros(len(out), int), np.ones(len(out), int)
    for k, n in enumerate(out):
        for e in (1, -1):
            hit = np.flatnonzero((strips == e * n).all(axis=1))
            if len(hit):
                to[k], sign[k] = hit[0], e
                break
        else:
            raise ValueError(f"{op} turns the strip along {strips[k].tolist()} into one along "
                             f"{n.tolist()}, so the crenel needs that as well; with width 1 it is "
                             "no limit")
    return to, sign


def _shift_harmonics(h, group, op, delta):
    """Coefficients of f(E^-1 (x4 - delta)) from those of f(x4), (.., wave, sin or cos, component),
    with delta (.., d)."""
    out = np.empty_like(h)
    n = h.shape[-3]
    waves = group.harmonics(n)
    for k, (to, eps) in enumerate(zip(*group.turned_waves(op, n))):
        s, c = h[..., k, 0, :], h[..., k, 1, :]
        angle = TWO_PI * (delta @ waves[to])[..., None]
        cd, sd = np.cos(angle), np.sin(angle)
        # sin(n eps (t - d)) = eps (sin nt cos nd - cos nt sin nd)
        out[..., to, 0, :] = eps * s * cd + c * sd
        out[..., to, 1, :] = c * cd - eps * s * sd
    return out


_gauss = lru_cache(maxsize=None)(np.polynomial.legendre.leggauss)


@lru_cache(maxsize=1000)
def _strip_axes(rows):
    """Coordinates y = W x4 of which the first run across strips (their whole numbers, a tuple of
    tuples), the others along axes: the inverse of W, and the points z of the unit cell of x4 with
    W z whole. The points W^-1 y + z cover that cell evenly."""
    W = np.array(rows)
    d = W.shape[1]
    for axis in np.eye(d, dtype=int):
        if len(W) < d and np.linalg.matrix_rank(np.vstack([W, axis])) > len(W):
            W = np.vstack([W, axis])
    back, images = np.linalg.inv(W), []
    for k in np.ndindex(*[int(abs(row).sum()) + 1 for row in W]):
        z = back @ (np.array(k) - np.minimum(W, 0) @ -np.ones(d, int))
        z = z % 1.0
        z[z > 1 - 1e-9] = 0
        if not any(np.allclose(z, v) for v in images):
            images.append(z)
    assert len(images) == round(abs(np.linalg.det(W)))
    return back, images


def _legendre(x, most):
    """The Legendre polynomials of order 0 to `most` at x, and their derivatives."""
    values, slopes = [np.ones_like(x), x], [np.zeros_like(x), np.ones_like(x)]
    for n in range(1, most):
        values.append(((2 * n + 1) * x * values[n] - n * values[n - 1]) / (n + 1))
        slopes.append(slopes[n - 1] + (2 * n + 1) * values[n])
    return values, slopes


@dataclass
class Structure:
    cell: Cell
    group: SuperspaceGroup
    atoms: list = field(default_factory=list)
    radiation: str = "xray"
    wavelength: float | None = None
    grid: int | None = None          # x4 points for smooth modulations: 64, or 16 along each of
                                     # x4, x5 ... if there are several modulation vectors
    riding: list = field(default_factory=list)          # the arguments of each `Riding`
    restraints: list = field(default_factory=list)      # see `Restraints`
    rigid: list = field(default_factory=list)           # the arguments of each `Rigid`
    subsystems: list = field(default_factory=list)      # W of each subsystem of a composite
    bonds: dict = field(default_factory=dict)           # see `geometry.Bonding`
    tables: dict = field(default_factory=dict)          # what a CIF lists beside: `tables.wanted`

    sine = None                      # sin(theta) of the detector bank, for time of flight
    absorbs = True                   # False: scattering lengths without their imaginary parts
    uncalculated = False             # True: free atoms stand in until `hirshfeld` has its densities
    solvent = None                   # a `solvent.Solvent`, whose structure factors are added

    SITE_TOLERANCE = 0.02            # Angstrom, for recognising a special position

    def __post_init__(self):
        labels = [a.label for a in self.atoms]
        if len(set(labels)) != len(labels):
            raise ValueError("atom labels must be unique")
        several = self.group.d > 1
        self.grid = self.grid or (16 if several else 64)
        self._start_subsystems()
        for a in self.atoms:
            self._start_strips(a)
            for waves in (() if a.legendre else (a.disp, a.U_mod)) + (a.occ_mod, a.moment_mod):
                for op in self.frame(a).group.operations:
                    self.group.turned_waves(op, len(waves))
            if a.modulated and not self.group.modulated:
                raise ValueError(f"{a.label} is modulated but the structure has no q")
        if self.radiation != "xray" and any(a.multipole for a in self.atoms):
            raise ValueError("multipoles are for X-rays")
        self.stabilisers = [self._stabiliser(a) for a in self.atoms]
        self._orient()
        for i, a in enumerate(self.atoms):
            if a.multipole and a.multipole.symmetrise() > 2e-3:
                raise ValueError(f"{a.label}: multipole populations that the point group "
                                 f"'{a.multipole.symmetry}' forbids")
            self.symmetrise(i)
        self._start_bodies()
        self._start_riding()
        self._orient()

    def _start_strips(self, atom):
        if atom.crenel is None:
            return
        d = self.group.d
        if np.ndim(atom.crenel) == 1 and d > 1 or atom.strips is not None:
            atom.crenel = atom.edges.copy()
        m = len(atom.edges)
        if atom.strips is None and m > d:
            raise ValueError(f"{atom.label}: 'strips' has to say along which directions the {m} "
                             "strips of the crenel are")
        strips = np.eye(d, dtype=int)[:m] if atom.strips is None else np.array(atom.strips)
        if strips.shape != (m, d) or (strips != np.round(strips)).any() or \
                not strips.any(axis=1).all():
            raise ValueError(f"{atom.label}: 'strips' needs {d} whole numbers for each strip of "
                             "the crenel")
        if atom.legendre and (len(atom.disp) % m or len(atom.U_mod) % m):
            raise ValueError(f"{atom.label}: the {m} strips of its crenel need the same number of "
                             "Legendre polynomials")
        atom.strips = strips.astype(int)
        if d == 1 and m == 1 and abs(atom.strips[0, 0]) == 1:
            atom.crenel = tuple(np.ravel(atom.crenel) * [atom.strips[0, 0], 1])
            atom.strips = np.eye(1, dtype=int)
        self.limits(atom)
        for op in self.frame(atom).group.operations:
            _turned_strips(atom.strips, op)

    @staticmethod
    def share(atom):
        """How much of the internal space the crenel of the atom leaves to it, 1 without one."""
        return float(np.prod(atom.edges[Structure.limits(atom), 1]))

    @staticmethod
    def limits(atom):
        """The numbers of the strips that limit the atom or carry polynomials. With several
        modulation vectors a strip of width 1 is none."""
        if len(atom.edges) == 0:
            return np.zeros(0, int)
        use = np.arange(len(atom.edges))
        if atom.strips.shape[1] > 1 and not (atom.legendre
                                             and (len(atom.disp) or len(atom.U_mod))):
            use = use[atom.edges[:, 1] < 1 - 1e-9]
        if len(use) and np.linalg.matrix_rank(atom.strips[use]) < len(use):
            raise ValueError(f"{atom.label}: the strips of its crenel are not independent; at most "
                             "one for each modulation vector can limit the atom")
        return use

    # Subsystems -----------------------------------------------------------------------
    def _start_subsystems(self):
        for a in self.atoms:
            if a.subsystem not in range(1, max(len(self.subsystems), 1) + 1):
                raise ValueError(f"{a.label}: there is no subsystem {a.subsystem}")
        if not self.subsystems:
            return
        if not self.group.modulated:
            raise ValueError("a composite crystal needs a modulation vector")
        self.subsystems = [matrix(W, self.group.dimension) for W in self.subsystems]

    @property
    def frames(self):
        """The `Subsystem` of each subsystem, for the present cell and q."""
        key = (self.cell.parameters, *self.group.q.ravel())
        kept = self.__dict__.get("_frames")
        if kept is None or kept[0] != key or kept[1] is not self.group:
            kept = key, self.group, [Subsystem(self.cell, self.group, W)
                                     for W in self.subsystems or [None]]
            self._frames = kept
        return kept[2]

    def frame(self, atom):
        return self.frames[atom.subsystem - 1]

    def basis(self, atom, cell=None, q=None):
        """The cell and q in which `atom` is described, if those of the crystal are `cell` and `q`."""
        cell, q = self.cell if cell is None else cell, self.q if q is None else q
        if self.frame(atom).common:
            return cell, q
        group = copy.copy(self.group)
        group.q = q
        own = Subsystem(cell, group, self.subsystems[atom.subsystem - 1])
        return own.cell, own.q

    def basis_slopes(self, atom, function, h=(1e-5, 1e-6)):
        """The derivatives of `function(cell, q)`, which takes the basis of `atom`, by the cell and q
        of the crystal, along the last axis."""
        c, q, out = np.array(self.cell.parameters), self.q, []
        for k in range(6):
            e = h[0] * np.eye(6)[k]
            out.append((function(*self.basis(atom, Cell(*(c + e))))
                        - function(*self.basis(atom, Cell(*(c - e))))) / (2 * h[0]))
        for k in range(self.lead - 6):
            if not self.group.modulated:
                out.append(np.zeros_like(out[0]))
                continue
            e = h[1] * np.eye(q.size)[k].reshape(q.shape)
            out.append((function(*self.basis(atom, q=q + e))
                        - function(*self.basis(atom, q=q - e))) / (2 * h[1]))
        return np.stack(out, axis=-1)

    def alone(self, atoms, what):
        """Refuse atoms (numbers) of more than one subsystem."""
        if len({self.atoms[i].subsystem for i in atoms}) > 1:
            raise ValueError(f"{what}: its atoms belong to different subsystems, which slide along "
                             "each other")

    def _orient(self):
        for i, a in enumerate(self.atoms):
            if a.multipole:
                a.multipole.orient(self, i)

    def _start_bodies(self):
        from .rigid import Rigid
        self.bodies = [Rigid(self, **spec) for spec in self.rigid]
        members = [i for b in self.bodies for i in b.atoms]
        if len(set(members)) < len(members):
            twice = next(i for i in members if members.count(i) > 1)
            raise ValueError(f"{self.atoms[twice].label} belongs to two rigid bodies")
        for b in self.bodies:
            b.place()
        for i in members:                # the fit may have taken it off its position, or onto one
            if len(self._stabiliser(self.atoms[i])) != len(self.stabilisers[i]):
                raise ValueError(f"{self.atoms[i].label}: its place in the rigid body has another "
                                 "site symmetry than the coordinates given")

    def _start_riding(self):
        from .riding import Riding
        self.riders = [Riding(self, **spec) for spec in self.riding]
        ridden = [i for r in self.riders for i in r.hydrogens]
        parents = {i for r in self.riders for i in r.parents}
        if len(set(ridden)) < len(ridden) or parents & set(ridden):
            twice = {i for i in ridden if ridden.count(i) > 1} | parents & set(ridden)
            raise ValueError(f"{self.atoms[min(twice)].label} rides twice, or is ridden on "
                             "while it rides itself")
        # a body that leaves the U alone may have atoms whose U alone rides
        both = {i for r in self.riders for i in r.hydrogens for b in self.bodies
                if i in b.atoms and (r.shape or b.U != "free")}
        if both:
            raise ValueError(f"{self.atoms[min(both)].label} rides, so it cannot belong to a "
                             "rigid body as well")
        for r in self.riders:
            r.place()
        for i in ridden:                 # where it rides may be a special position, or not be
            atom = self.atoms[i]
            self.stabilisers[i] = self._stabiliser(atom)
            before = atom.x
            p = atom.get()
            self.symmetrise(i)
            if np.linalg.norm((atom.x - before) @ self.cell.direct) > 1e-3:
                raise ValueError(f"{atom.label} rides close to a special position but not on it")
            atom.set(p)

    @property
    def ridden(self):
        """Names of the parameters that riding computes."""
        return {f"{self.atoms[i].label}.{self.atoms[i].names[k]}"
                for r in self.riders for i in r.hydrogens for k in r.own(i)}

    @property
    def magnetic(self):
        return any(a.magnetic for a in self.atoms)

    @property
    def q(self):
        return self.group.q

    @property
    def lead(self):
        """How many columns the cell and q take before the parameters in linear relations."""
        return 6 + 3 * self.group.d

    def absent(self, H, magnetic=None):
        """Reflections that symmetry forbids, nuclear and (for neutrons) magnetic alike.

        FM(H) transforms as an axial vector that also changes sign under time reversal, so a
        reflection whose nuclear part is extinct can be purely magnetic: an anti-translation
        is the usual case. It is absent only if no transverse FM survives its little group.
        `magnetic` says whether to look for these; by default, if an atom has a moment.
        """
        H = self.group.whole(H).astype(int)
        out = self.group.absent(H)
        magnetic = self.magnetic if magnetic is None else magnetic
        if not (magnetic and self.radiation == "neutron") or not out.any():
            return out
        h = H[out]
        average, order = np.zeros((len(h), 3, 3), complex), 0
        for op, same, phase in self.group.little(h):
            rotation = op.time * op.det * self.cell.cartesian_rotation(op.R3)
            average[same] += np.exp(2j * np.pi * phase)[:, None, None] * rotation
            order += 1
        k = self.cell.cartesian_q(self.group.scattering(h))
        k = k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-12)
        average -= k[:, :, None] * np.einsum("na,nab->nb", k, average)[:, None, :]
        out[out] = abs(average).max(axis=(1, 2)) < 1e-6 * order
        return out

    # Site symmetry --------------------------------------------------------------------
    def _stabiliser(self, atom):
        """Operations that map the atom onto itself, with their lattice translations."""
        out, frame = [], self.frame(atom)
        for op in frame.group.operations:
            d = op.R3 @ atom.x + op.v[:3] - atom.x
            n = np.round(d)
            if atom.part < 0 and (op.R3 != np.eye(3)).any():
                continue                     # its images are other atoms, that are not there with it
            if np.linalg.norm((d - n) @ frame.cell.direct) < self.SITE_TOLERANCE:
                out.append((op, n))
        return out

    def multiplicity(self, i):
        return len(self.group) // len(self.stabilisers[i])

    def transform(self, atom, p, op, shift=0.0):
        """The parameter vector of the image of `atom` under `op`, an operation of its subsystem."""
        a = _Vector(atom, p)
        cell, group = self.frame(atom).cell, self.frame(atom).group
        R = op.R3.astype(float)
        delta = op.R[3:, :3] @ a.x + op.v[3:]
        def moved(h):
            if not atom.legendre:
                return _shift_harmonics(h, group, op, delta)
            # a polynomial moves with its strip, so only the parity of P_n matters
            out, m = np.empty_like(h), len(strips)
            for k in range(len(h)):
                out[strips[k % m] + k // m * m] = h[k] * np.array([[signs[k % m]], [1]])
            return out
        if atom.crenel is not None:
            strips, signs = _turned_strips(atom.strips, op)
        lengths, rec = cell.lengths, cell.reciprocal_lengths
        RU = np.diag(1 / rec) @ R @ np.diag(rec)
        Rm = op.time * op.det * np.diag(lengths) @ R @ np.diag(1 / lengths)

        def tensor(v):
            return u_vector(RU @ u_matrix(v) @ RU.T)
        parts = [[a.occ], R @ a.x + op.v[:3] - shift,
                 a.U if atom.isotropic else tensor(a.U), anharmonic.turned(a.anharmonic, R),
                 (moved(a.disp) @ R.T).ravel(),
                 tensor(moved(a.U_mod)).ravel(),
                 _shift_harmonics(a.occ_mod, group, op, delta).ravel()]
        if atom.magnetic:
            parts += [Rm @ a.moment,
                      (_shift_harmonics(a.moment_mod, group, op, delta) @ Rm.T).ravel()]
        if atom.crenel is not None:
            old = a.crenel.reshape(-1, 2)
            new = np.empty_like(old)
            for k, (to, sign) in enumerate(zip(strips, signs)):
                centre = sign * old[k, 0] + atom.strips[to] @ delta
                new[to] = centre - round(centre - old[to, 0]), old[k, 1]
            parts += [new.ravel()]
        if atom.aspherical:
            parts += [atom.aspherical.image(a.aspherical, cell.cartesian_rotation(op.R3))]
        return np.concatenate(parts)

    def image_slopes(self, i, op):
        """The derivatives of `transform` of atom i under `op` by the parameters of the atom.

        It is linear in all of them but x, on which the phases of the waves may depend."""
        atom, frame = self.atoms[i], self.frame(self.atoms[i])
        group, cell, R = frame.group, frame.cell, op.R3.astype(float)
        delta = op.R[3:, :3] @ atom.x + op.v[3:]
        slide = op.R[3:, :3].astype(float)
        rec, lengths = cell.reciprocal_lengths, cell.lengths
        RU = R * rec / rec[:, None]
        Rm = op.time * op.det * R / lengths * lengths[:, None]
        U = u_vector(RU @ u_matrix(np.eye(6)) @ RU.T).T
        if atom.crenel is not None:
            strips, signs = _turned_strips(atom.strips, op)
        n = len(atom.names)
        out, k = np.zeros((n, n)), 0

        def linear(M):
            nonlocal k
            out[k:k + len(M), k:k + len(M)] = M
            k += len(M)

        def waves(h, M, legendre=False):
            size = h[0].size if len(h) else 0
            for j in range(len(h)):
                if legendre:
                    m = len(strips)
                    to = strips[j % m] + j // m * m
                    S, turn = np.diag([signs[j % m], 1.0]), None
                else:
                    to, eps = turned[0][j], turned[1][j]
                    angle = TWO_PI * harmonics[to] @ delta
                    c, s = np.cos(angle), np.sin(angle)
                    S, turn = np.array([[eps * c, s], [-eps * s, c]]), TWO_PI * harmonics[to] @ slide
                rows = slice(k + to * size, k + (to + 1) * size)
                out[rows, k + j * size:k + (j + 1) * size] += np.kron(S, M)
                if turn is not None and turn.any():
                    moved = np.array([[-eps * s, c], [-eps * c, -s]]) @ h[j] @ M.T
                    out[rows, 1:4] += np.outer(moved, turn)
            return len(h) * size
        most = max(len(atom.disp), len(atom.U_mod), len(atom.occ_mod), len(atom.moment_mod))
        if most:
            harmonics, turned = group.harmonics(most), group.turned_waves(op, most)
        linear(np.eye(1))
        linear(R)
        linear(np.eye(1) if atom.isotropic else U)
        if len(atom.anharmonic):
            linear(np.array([anharmonic.turned(e, R) for e in np.eye(len(atom.anharmonic))]).T)
        k += waves(atom.disp, R, atom.legendre)
        k += waves(atom.U_mod, U, atom.legendre)
        k += waves(atom.occ_mod, np.eye(1))
        if atom.magnetic:
            linear(Rm)
            k += waves(atom.moment_mod, Rm)
        if atom.crenel is not None:
            for j, (to, sign) in enumerate(zip(strips, signs)):
                out[k + 2 * to, k + 2 * j], out[k + 2 * to + 1, k + 2 * j + 1] = sign, 1
                out[k + 2 * to, 1:4] = atom.strips[to] @ slide
            k += 2 * len(strips)
        if atom.aspherical:
            turn = cell.cartesian_rotation(op.R3)
            linear(np.array([atom.aspherical.image(e, turn)
                             for e in np.eye(len(atom.aspherical.names))]).T)
        return out

    def _average(self, i, p):
        if len(self.stabilisers[i]) == 1:
            return p
        atom = self.atoms[i]
        return np.mean([self.transform(atom, p, op, n) for op, n in self.stabilisers[i]], axis=0)

    def symmetrise(self, i):
        """Move atom i exactly onto its site: average over the site symmetry."""
        p = self.atoms[i].get()
        for _ in range(3):
            before, p = p, self._average(i, p)
            if (abs(p - before) <= 1e-15 * abs(p).max()).all():      # it was there already
                break
        self.atoms[i].set(p)

    def site_projector(self, i):
        """Derivative of the site average: the projector onto the allowed shifts. A phase that
        depends on x, when q has a component along a free direction, is in it."""
        if len(self.stabilisers[i]) == 1:
            return np.eye(len(self.atoms[i].names))
        J = np.mean([self.image_slopes(i, op) for op, _ in self.stabilisers[i]], axis=0)
        J[abs(J) < 1e-9] = 0
        return J

    def negative_share(self, i):
        """How much of the displacement density of an anharmonic atom is negative."""
        a = self.atoms[i]
        rec = self.frame(a).cell.reciprocal_lengths
        return anharmonic.negative_share(u_matrix(a.U) * np.outer(rec, rec), a.anharmonic)

    # Structure factors ----------------------------------------------------------------
    def structure_factors(self, H, derivatives=False, absorption=False, moments=False, only=None,
                          waves=None):
        """Returns FN (n,), FM (n, 3) or None, dFN (n, p) and dFM (n, 3, p) or None.

        FN is in electrons (or fm, or Angstrom); FM in fm, Cartesian, already projected
        perpendicular to the scattering vector. Magnetic scattering needs neutrons, or electrons
        with `moments`. With `absorption`, for electrons, FN has the form factors of
        `absorptive_factor`. `only`: the indices of the atoms that count. `waves`: a wavelength
        for each reflection, for nuclei with a resonance.
        """
        H = self.group.whole(H).astype(int)
        atoms = [(i, a) for i, a in enumerate(self.atoms) if only is None or i in only]
        compiled = [self._compiled(a, absorption) for _, a in atoms]
        solvent = self.solvent if only is None else None
        if self.group.d > 1 and len(H) > BLOCK and not all(compiled):
            with ThreadPoolExecutor(os.cpu_count()) as pool:     # hundreds of nodes for each
                parts = list(pool.map(lambda k: self.structure_factors(
                    H[k:k + BLOCK], derivatives, absorption, moments, only,
                    None if waves is None else waves[k:k + BLOCK]),
                                      range(0, len(H), BLOCK)))
            return tuple(None if v[0] is None else np.concatenate(v) for v in zip(*parts))
        self._allowed(H)
        with_m = self.magnetic and (self.radiation == "neutron" or moments)
        stol = self.cell.stol(self.group.scattering(H))
        n, start = len(H), np.cumsum([0] + [len(a.names) for _, a in atoms])
        FN = np.zeros(n, complex)
        FM = np.zeros((n, 3), complex) if with_m else None
        dN = np.zeros((n, start[-1]), complex) if derivatives else None
        dM = np.zeros((n, 3, start[-1]), complex) if derivatives and with_m else None
        places = {i: k for k, (i, _) in enumerate(atoms)}
        placed = [(i, atom, first) for (i, atom), first in zip(atoms, start.tolist())]
        if any(compiled):
            self._crystal([v for v, fast in zip(placed, compiled) if fast], H, stol,
                          int(start[-1]), derivatives, with_m, waves).factors(FN, dN, FM, dM)
        for (i, atom, first), fast in zip(placed, compiled):
            if fast:
                continue
            frame = self.frame(atom)
            here = with_m and atom.magnetic
            r = self._atom(i, atom, frame.own(H), stol, derivatives, here, absorption, waves)
            FN += r[0] * frame.share
            if here:
                FM += r[1] * frame.share
            if derivatives:
                own = slice(first, first + len(atom.names))
                dN[:, own] += r[2] * frame.share
                if here:
                    dM[:, :, own] = r[3] * frame.share
                for k, j, column in r[4]:            # of the atoms that give its axes
                    if k in places:
                        dN[:, start[places[k]] + j] += column * frame.share
        if with_m:
            k = self._directions(H)
            FM = FM - k * (k * FM).sum(1, keepdims=True)
            if derivatives:
                dM -= k[:, :, None] * np.einsum("na,nap->np", k, dM)[:, None, :]
        if solvent is not None:
            FN = FN + solvent.at(H)
        return FN, FM, dN, dM

    @staticmethod
    def _compiled(atom, absorption=False):
        """Whether the compiled loops know the atom."""
        return kernels.loops is not None and not (
            absorption or atom.aspherical or atom.hirshfeld or len(atom.anharmonic))

    def _allowed(self, H):
        if not self.group.modulated and H[:, 3].any():
            raise ValueError("satellite reflections but no modulation vector")

    def _directions(self, H):
        """Unit vectors along Q."""
        k = self.cell.cartesian_q(self.group.scattering(H))
        n = np.linalg.norm(k, axis=1, keepdims=True)
        return np.divide(k, n, out=np.zeros_like(k), where=n > 1e-9)

    def resonant(self):
        """The elements whose scattering length goes with the wavelength, in a neutron beam."""
        return [] if self.radiation != "neutron" else list(dict.fromkeys(
            a.element for a in self.atoms if a.nuclear and varies(a.element)))

    def absorbers(self):
        """The elements with an imaginary scattering length, in a neutron beam."""
        return [] if self.radiation != "neutron" else list(dict.fromkeys(
            a.element for a in self.atoms if a.nuclear and scattering_length(a.element).imag))

    def waves_at(self, stol):
        """The wavelength of reflections at sin(theta)/lambda = `stol`."""
        return self.wavelength if self.sine is None else self.sine / np.maximum(stol, 1e-9)

    def _form_factor(self, atom, stol, waves=None):
        if not atom.nuclear:
            return np.zeros(len(stol), complex)
        xray = self.radiation == "xray"
        f = scattering_factor(atom.element, stol, self.radiation, self.wavelength if xray else
                              self.waves_at(stol) if waves is None else waves,
                              atom.dispersion if xray else None)
        return f if self.absorbs or self.radiation != "neutron" else f.real + 0j

    def _section_nodes(self, atom, op, group=None):
        """What a commensurate structure shows of the atom in its image under `op`: one point of
        x4 per cell of the supercell. On the edge of a crenel it is there by half."""
        group = group or self.group              # of the subsystem, in a composite
        N = group.period
        x4 = group.q @ atom.x + group.phases(op) + group.steps
        w = np.full(N, 1 / N)
        for k in self.limits(atom):
            c, d = atom.edges[k]
            away = x4.reshape(N, -1) @ atom.strips[k] - c
            away = abs(away - np.round(away))
            w *= (np.sign(d / 2 - away + 1e-5) + np.sign(d / 2 - away - 1e-5) + 2) / 4
        return x4, w, []

    def _nodes(self, atom, mmax):
        """x4 nodes, in rows if there are several modulation vectors, and weights; a crenel also
        gets its two edges, with weight 0."""
        d = self.group.d
        strips = self.limits(atom)
        if len(strips):
            return self._strip_nodes(atom, strips, mmax)
        if not atom.modulated and not (atom.multipole and atom.multipole.turns):
            return np.zeros((1, d)), np.ones(1), []
        n = max(self.grid, 8 * (mmax + 1) if d == 1 else 14 + 2 * mmax)
        if d > 1:
            x = np.meshgrid(*[np.arange(n) / n] * d, indexing="ij")
            return np.stack([v.ravel() for v in x], axis=1), np.full(x[0].size, 1 / x[0].size), []
        return np.arange(n) / n, np.full(n, 1 / n), []

    @staticmethod
    def strip_axes(atom, strips):
        """`_strip_axes` for these strips of the atom."""
        return _strip_axes(tuple(map(tuple, atom.strips[strips].tolist())))

    def _strip_nodes(self, atom, strips, mmax):
        """The nodes inside every strip, then, with weight 0, those on the edges: for each strip
        (its number, the rows of the lower edge, those of the upper, their weights).

        Along the strips there are Gauss-Legendre nodes, along the rest equal steps."""
        d = self.group.d
        back, images = self.strip_axes(atom, strips)
        n = max(self.grid, 32) if d == 1 else max(
            self.grid, 14 + 2 * int(np.ceil(mmax * abs(back).sum(0).max())))
        x, w = _gauss(n)
        sides = [(c + width / 2 * x, width / 2 * w) for c, width in atom.edges[strips]]
        sides += [(np.arange(n) / n, np.full(n, 1 / n))] * (d - len(strips))

        def grid(parts):
            y = np.meshgrid(*[p[0] for p in parts], indexing="ij")
            weight = np.ones(1)
            for p in parts:
                weight = np.multiply.outer(weight, p[1])
            y = np.stack([v.ravel() for v in y], axis=1) @ back.T
            return (np.concatenate([y + z for z in images]),
                    np.tile(weight.ravel(), len(images)) / len(images))
        x4, weights = grid(sides)
        x4, weights, edges, size = [x4], [weights], [], len(x4)
        for i, k in enumerate(strips):
            c, width = atom.edges[k]
            rows = []
            for y in (c - width / 2, c + width / 2):
                face, along = grid([*sides[:i], (np.array([y]), np.ones(1)), *sides[i + 1:]])
                x4.append(face)
                weights.append(np.zeros(len(face)))
                rows.append(slice(size, size + len(face)))
                size += len(face)
            edges.append((k, *rows, along))
        x4 = np.concatenate(x4)
        return x4[:, 0] if d == 1 else x4, np.concatenate(weights), edges

    def _functions(self, atom, frame, nodes, derivatives, with_m):
        """The modulation at the nodes, and its derivatives by x4 where they are needed."""
        x4, w, edges = nodes
        group, unit = frame.group, frame.cell.direct / frame.cell.lengths[:, None]
        locked = group.commensurate

        def basis(n, axis=None):
            out = np.zeros((len(x4), 2 * n))
            waves = group.harmonics(n)
            angle = TWO_PI * x4.reshape(len(x4), -1) @ waves.T
            s, c = np.sin(angle), np.cos(angle)
            if axis is not None:             # the derivative by x4, or x5 ...
                s, c = TWO_PI * waves[:, axis] * c, -TWO_PI * waves[:, axis] * s
            out[:, ::2], out[:, 1::2] = s, c
            return out
        size = [len(a) for a in (atom.disp, atom.U_mod, atom.occ_mod, atom.moment_mod)]
        Bu, BU = map(basis, (0, 0) if atom.legendre else size[:2])
        Bo, Bm = map(basis, size[2:])
        across = du = dU = by_x4 = None
        if atom.legendre:
            away = x4.reshape(len(x4), -1) @ atom.strips.T - atom.edges[:, 0]
            away -= np.round(away * (1 if locked else 1 - 1e-9))     # an edge stays where it is
            across = np.clip(2 * away / atom.edges[:, 1], -1, 1)
            m = across.shape[1]

            def polynomials(coefficients):
                """Their values, and the slope of the sum along each strip."""
                n = len(coefficients)
                B, slopes = np.zeros((len(x4), n)), np.zeros((m, len(x4),
                                                              coefficients.shape[1]))
                values, steep = _legendre(across, 2 * ((n + 1) // 2 // m + 1))
                for j in range(n):
                    k, order = j // 2 % m, 2 * (j // 2 // m) + j % 2 + 1
                    B[:, j] = values[order][:, k]
                    slopes[k] += steep[order][:, k, None] * coefficients[j]
                return B, slopes
            Bu, du = polynomials(atom.disp.reshape(-1, 3))
            BU, dU = polynomials(atom.U_mod.reshape(-1, 6))
        waves = [v.reshape(-1, n) for v, n in ((atom.disp, 3), (atom.U_mod, 6),
                                               (atom.occ_mod, 1), (atom.moment_mod, 3))]
        if locked and derivatives:
            by_x4 = []
            for axis in range(group.d):
                slopes = [None if atom.legendre and j < 2 else basis(n, axis) @ v
                          for j, (n, v) in enumerate(zip(size, waves))]
                if atom.legendre:
                    stretch = atom.strips[:, axis] * 2 / atom.edges[:, 1]
                    slopes[:2] = [np.einsum("k,kna->na", stretch, v) for v in (du, dU)]
                by_x4.append(slopes)
        u, U, occupancy, moment = (B @ v for B, v in zip((Bu, BU, Bo, Bm), waves))
        return (x4, w, Bu, BU, Bo, Bm, across, du, dU, u, atom.U + U if len(atom.U_mod)
                else atom.U, atom.occ + occupancy[:, 0],
                (atom.moment + moment) @ unit if with_m else None, by_x4, edges)

    def displacement(self, atom, x4):
        """Of an atom at points x4 of its own, one in each row; in cell fractions."""
        if not len(atom.disp):
            return np.zeros((len(x4), 3))
        nodes = x4[:, 0] if self.group.d == 1 else x4, None, []
        return self._functions(atom, self.frame(atom), nodes, False, False)[9]

    def _crystal(self, atoms, H, stol, width, derivatives, with_m, waves=None):
        """`atoms`, a list of (index, atom, number of its first parameter), for the compiled loops,
        which do the same as `_atom`. Not for multipoles, shells and anharmonic atoms."""
        crystal = kernels.loops.Crystal(np.ascontiguousarray(stol**2, float), width)
        places, factors = {}, {}
        for i, atom, first in atoms:
            if atom.subsystem not in places:
                places[atom.subsystem] = self._lattice(crystal, atom, H, with_m)
            place, sections, mmax = places[atom.subsystem]
            kind = atom.element, atom.nuclear, str(atom.dispersion)      # a list, perhaps
            if kind not in factors:
                factors[kind] = crystal.factor(
                    self._form_factor(atom, stol, waves).astype(complex))
            here = with_m and atom.magnetic
            frame, order = self.frame(atom), len(self.stabilisers[i])
            group = frame.group
            sets = [self._section_nodes(atom, op, group) for op in sections] \
                if group.commensurate else [self._nodes(atom, mmax)]
            nodes, slots = [], 1 + len(atom.names) if derivatives else 1
            for points in sets:
                values = self._functions(atom, frame, points, derivatives, here)
                x4, u, U = values[0], values[9], values[10]
                sources, terms = self._sources(atom, frame, values, derivatives, here, order,
                                               slots)
                turns = [x4.reshape(len(x4), -1).T] + [u.T] * bool(len(atom.disp))
                nodes.append((
                    np.ascontiguousarray(np.vstack(turns), float),
                    np.ascontiguousarray((U - atom.U).T if len(atom.U_mod)
                                         else np.zeros((0, len(x4)))), sources))
            fm = np.ascontiguousarray(frame.share * MAGNETIC_LENGTH * magnetic_form_factor(
                atom.ion, stol, atom.g)) if here else None
            crystal.atom(place, factors[kind], float(frame.share), atom.isotropic, atom.x, atom.U,
                         bool(len(atom.disp)),
                         len(nodes[0][0][0]) == 1 and not group.commensurate, nodes, *terms, slots,
                         first, fm)
        return crystal

    def _lattice(self, crystal, atom, H, with_m):
        """Tells the compiled loops the indices and operations for the atoms of a subsystem.
        Returns its number, an operation for each different section of a commensurate structure,
        and the highest satellite."""
        frame = self.frame(atom)
        cell, group, own = frame.cell, frame.group, frame.own(H)
        kinds, sections, which = group.kinds(), {}, []
        for (_, op), *_ in kinds.lists:
            key = group.section_key(op) if group.commensurate else None
            which.append(sections.setdefault(key, (len(sections), op))[0])
        turned = np.array([(op.time * op.det * cell.cartesian_rotation(op.R3)).ravel()
                           for (_, op), *_ in kinds.lists]) if with_m else np.zeros((0, 9))
        place = crystal.lattice(
            np.ascontiguousarray(own, float), np.ascontiguousarray(group.vectors, float),
            cell.reciprocal_lengths, which, kinds.rotations, turned, kinds.start, kinds.shifts,
            kinds.opposite, kinds.times)
        return place, [op for _, op in sections.values()], int(abs(own[:, 3:]).max(initial=0))

    @staticmethod
    def _sources(atom, frame, values, derivatives, with_m, order, slots):
        """The weights of the nodes, in rows, and the terms that they enter: arrays of (slot,
        source, scale) and of the numbers before them, for FN and for the three components of FM,
        as rust/src/atom.rs says."""
        x4, w, Bu, BU, Bo, Bm, across, du, dU, u, U, occupancy, moment, by_x4, edges = values
        TURN, SHIFT, TENSOR = 1, 4, 7                          # scales: h, hq, the tensor
        locked, bare = frame.group.commensurate, w / order
        full = bare * occupancy                                # E0 and Ep of `_atom`
        rows, terms = [full], [(0, 0, 0, 1.0)]

        def row(weights):
            rows.append(weights)
            return len(rows) - 1

        def scaled(first, source, scale, count, number=1.0):
            terms.extend((first + k, source, scale + k, number) for k in range(count))
        if derivatives:
            moved, tensor = 3 * bool(len(atom.disp)), 6 * bool(len(atom.U_mod))
            terms.append((1, row(bare), 0, 1.0))
            scaled(2, 0, SHIFT if locked else TURN, 3)
            scaled(5, 0, TENSOR, len(atom.U))
            slot = 5 + len(atom.U)
            for B, size, scale in (Bu, 3, SHIFT), (BU, 6, TENSOR):
                for column in B.T:
                    scaled(slot, row(full * column), scale, size)
                    slot += size
            for column in Bo.T:
                terms.append((slot, row(bare * column), 0, 1.0))
                slot += 1
            if locked:                                         # x4 = q.x + t moves with the atom
                for q, slopes in zip(frame.group.vectors, by_x4):
                    along = [(row(full * slopes[0][:, c]), SHIFT + c) for c in range(moved)]
                    along += [(row(full * slopes[1][:, c]), TENSOR + c) for c in range(tensor)]
                    along += [(row(bare * slopes[2][:, 0]), 0)] * bool(len(atom.occ_mod))
                    terms += [(2 + k, *what, q[k]) for what in along for k in range(3)]
            slot += (3 + atom.moment_mod.size) * atom.magnetic
            for k, lower, upper, along in edges:
                ends = np.zeros((2, len(x4)))
                for end, part in zip(ends, (lower, upper)):
                    end[part] = occupancy[part] * along / order
                terms.append((slot + 2 * k, row(ends[1] - ends[0]), 0, 1.0))
                terms.append((slot + 2 * k + 1, row((ends[1] + ends[0]) / 2), 0, 1.0))
            if atom.legendre and not locked:                   # they move and stretch with it
                for k, (_, width) in enumerate(atom.edges):
                    for c, scale, slope in (
                            *((c, SHIFT + c, du) for c in range(moved)),
                            *((c, TENSOR + c, dU) for c in range(tensor))):
                        by = full * slope[k][:, c]
                        terms.append((slot + 2 * k, row(by), scale, -2 / width))
                        terms.append((slot + 2 * k + 1, row(by * across[:, k]), scale, -1 / width))
        magnetic = []
        if with_m:
            size = len(rows)
            magnetic = [(slot + b * slots, source + (b + 1) * size, scale, number)
                        for b in range(3) for slot, source, scale, number in terms]
            rows += [v * moment[:, b] for b in range(3) for v in rows[:size]]
            if derivatives:
                unit = frame.cell.direct / frame.cell.lengths[:, None]
                first = slots - 3 - atom.moment_mod.size - 2 * len(atom.edges)
                sources = [0] + [row(full * column) for column in Bm.T]
                magnetic += [(first + 3 * k + c + b * slots, source, 0, unit[c, b])
                             for k, source in enumerate(sources) for c in range(3)
                             for b in range(3)]
                if locked and len(atom.moment_mod):
                    for q, slopes in zip(frame.group.vectors, by_x4):
                        for b, column in enumerate((slopes[3] @ unit).T):
                            source = row(full * column)
                            magnetic += [(2 + k + b * slots, source, 0, q[k]) for k in range(3)]
        out = []
        for part in terms, magnetic:
            part = np.array(part, float).reshape(-1, 4)
            out += [np.ascontiguousarray(part[:, :3].astype(np.int64)), part[:, 3].copy()]
        return np.array(rows), out

    def _atom(self, i, atom, H, stol, derivatives, with_m, absorption=False, waves=None):
        if absorption:
            mean = np.array([1.0]) if atom.isotropic else self.frame(atom).cell.equivalent
            f, by_U = absorptive_factor(atom.element, stol, mean @ atom.U[:len(mean)])
        else:
            f = self._form_factor(atom, stol, waves)
        aspherical = atom.multipole and self.radiation == "xray"
        if aspherical:
            free, radial = scattering_factor(atom.element, stol).real, \
                atom.multipole.radial_parts(stol)
            dispersion = f - free
        turns = aspherical and atom.multipole.turns       # with the atoms that give its axes
        calculated = atom.hirshfeld if self.radiation == "xray" else None
        if calculated:
            dispersion = f - scattering_factor(atom.element, stol).real
        single = f                                       # of one atom of a shell
        fm = MAGNETIC_LENGTH * magnetic_form_factor(atom.ion, stol, atom.g) if with_m else None
        frame = self.frame(atom)
        cell, group = frame.cell, frame.group
        rec, unit = cell.reciprocal_lengths, cell.direct / cell.lengths[:, None]
        locked = group.commensurate

        def turn_of(x4):
            """How the density stands at the nodes, and what that does with the parameters."""
            follow = atom.multipole.leaning(self, i, x4) if derivatives else []
            return atom.multipole.turning(self, i, x4), follow

        if locked:
            seen = {}
        else:
            nodes = self._functions(atom, frame, self._nodes(
                atom, int(abs(H[:, 3:]).max(initial=0))), derivatives, with_m)
            turning = turn_of(nodes[0]) if turns else None
        npar, n = len(atom.names), len(H)
        FN, FM = np.zeros(n, complex), np.zeros((n, 3), complex)
        dN = np.zeros((n, npar), complex) if derivatives else None
        dM = np.zeros((n, 3, npar), complex) if derivatives and with_m else None
        order, others = len(self.stabilisers[i]), {}

        # Only the factors of a multipole or anharmonic atom are not so simple with -R.
        kinds = alike(group.operations, not (aspherical or calculated or atom.shell
                                             or len(atom.anharmonic)), locked)
        for same_R in kinds:
            sense, op = same_R[0]
            phases = [np.zeros(n, complex) for _ in range(4)]    # +R and -R, then with the time
            for sign, other in same_R:
                wave = np.exp(1j * TWO_PI * (H @ other.v))
                phases[sign != sense] += wave
                phases[2 + (sign != sense)] += wave * (other.time * op.time)

            def together(a, magnetic=False):
                """What all of them add up to, from the sum `a` of the first without its phase."""
                same, opposite = (w if a.ndim == 1 else w[:, None]
                                  for w in phases[2 * magnetic:][:2])
                return a * same + a.conj() * opposite if len(same_R) > 1 else a * same
            if locked:
                key = group.section_key(op)
                if key not in seen:
                    nodes = self._functions(atom, frame, self._section_nodes(atom, op, group),
                                            derivatives, with_m)
                    seen[key] = nodes, turn_of(nodes[0]) if turns else None
                nodes, turning = seen[key]
            x4, w, Bu, BU, Bo, Bm, across, du, dU, u, U, occupancy, moment, by_x4, edges = nodes
            Hr = H @ op.R
            hq = group.scattering(Hr)
            hs = hq * rec
            if atom.isotropic:
                quad = -8 * np.pi**2 * stol[:, None] ** 2
                exponent = quad * atom.U[0]
            else:
                quad = -2 * np.pi**2 * np.stack(
                    [hs[:, a] * hs[:, b] * (1 if a == b else 2) for a, b in U_INDEX], axis=1)
                exponent = quad @ np.broadcast_to(U, (len(x4), 6)).T
            phase = Hr[:, :3] @ atom.x
            E = np.exp(exponent + 1j * TWO_PI * (phase[:, None] + Hr[:, 3:] @ x4.reshape(len(x4), -1).T
                                               + hq @ u.T))
            if len(x4) == 1 and not locked:
                E = E * ~Hr[:, 3:].any(axis=1, keepdims=True)
            if len(atom.anharmonic):                   # the bracket multiplies every node
                by_c = anharmonic.terms(hq, len(atom.anharmonic))
                harmonic, E = E * (w / order), E * (1 + by_c @ atom.anharmonic)[:, None]
            if turns:                                  # f belongs to the node
                bare = E * (w * occupancy / order)
                at_nodes, by_poles, leans = atom.multipole.turned(
                    radial, cell.cartesian_q(hq), turning[0])
                at_nodes = at_nodes + dispersion[:, None]
                E, f = E * at_nodes, np.ones(n)
                if len(atom.anharmonic):
                    harmonic = harmonic * at_nodes
            elif aspherical:
                f, slopes = atom.multipole.factor(radial, cell.cartesian_q(hq), derivatives)
                f = f + dispersion
            elif calculated:
                f = calculated.factor(cell.cartesian_q(hq)) + dispersion
            elif atom.shell:
                shape, slopes = atom.shell.factor(cell.cartesian_q(hq), derivatives)
                f = single * shape
                slopes = slopes * single[:, None] if derivatives else None
            E0 = E * (w / order)                       # without occupancy
            Ep = E0 * occupancy
            S = together(Ep.sum(1))
            FN += f * S
            if with_m:
                Rc = op.time * op.det * cell.cartesian_rotation(op.R3)
                m = moment @ Rc.T
                V = Ep @ m
                FM += fm[:, None] * together(V, True)
            if not derivatives:
                continue

            # Each kernel (n, k) is contracted with every scalar parameter's basis; the
            # magnetic part is the same contraction with the moment as extra weight.
            def contract(kernel, B, scale):
                """d/d(coefficients), ordered harmonic-by-harmonic, component last."""
                return (kernel @ B)[:, :, None] * scale[:, None, :]

            one = np.ones((len(x4), 1))
            ones = np.ones((n, 1))
            channels = [(None, f)] + ([(a, fm) for a in range(3)] if with_m else [])
            for a, factor in channels:
                weight = 1.0 if a is None else m[:, a]
                Kp, K0 = Ep * weight, E0 * weight
                cols = [contract(K0, one, ones),
                        contract(Kp, one, 2j * np.pi * (hq if locked else Hr[:, :3])),
                        contract(Kp, one, quad),
                        contract(Kp, Bu, 2j * np.pi * hq),
                        contract(Kp, BU, quad if not atom.isotropic else np.zeros((n, 6))),
                        contract(K0, Bo, ones)]
                if len(atom.anharmonic):
                    cols.insert(3, (harmonic * occupancy * weight).sum(1)[:, None] * by_c)
                if locked:                   # x4 = q.x + t moves with the atom
                    for q, moved in zip(group.vectors, by_x4):
                        along = Kp * 2j * np.pi * (hq @ moved[0].T) + K0 * moved[2][:, 0]
                        if len(atom.U_mod):
                            along += Kp * (quad @ moved[1].T)
                        if a is not None:
                            along += Ep * (moved[3] @ unit @ Rc.T)[:, a]
                        cols[1] = cols[1] + (along.sum(1)[:, None] * q)[:, None, :]
                if atom.magnetic:
                    if a is None:
                        cols.append(np.zeros((n, 3 + atom.moment_mod.size)))
                    else:
                        axis = np.broadcast_to((unit @ Rc.T)[:, a], (n, 3))
                        cols += [contract(Ep, one, axis), contract(Ep, Bm, axis)]
                if atom.crenel is not None:
                    move = np.zeros((n, len(atom.edges), 2), complex)
                    for k, lower, upper, along in edges:
                        lower, upper = (
                            (E[:, rows] * (occupancy[rows] * along) * (
                                1.0 if a is None else weight[rows])).sum(1) / order
                            for rows in (lower, upper))
                        move[:, k] += np.stack([upper - lower, (upper + lower) / 2], axis=1)
                    if atom.legendre and not locked:
                        # the polynomials move and stretch with the crenel
                        for k in range(len(atom.edges)):
                            inner = Kp * 2j * np.pi * (hq @ du[k].T)
                            if len(atom.U_mod):
                                inner += Kp * (quad @ dU[k].T)
                            shift = np.stack([np.full(len(x4), 2.0), across[:, k]], axis=1)
                            move[:, k] -= inner @ shift / atom.edges[k, 1]
                    cols.append(move)
                D = factor[:, None] * together(
                    np.concatenate([c.reshape(n, -1) for c in cols], axis=1), a is not None)
                if absorption and a is None:             # the form factor depends on U
                    D[:, 4:4 + len(mean)] += (S * by_U * (shape if atom.shell else 1))[:, None] \
                        * mean
                if turns:
                    D = np.hstack([D, together(by_poles(bare))])
                    if turning[1]:
                        column = together(leans(bare, np.stack([v[2] for v in turning[1]], axis=2)))
                        for v, c in zip(turning[1], column.T):
                            others[v[:2]] = others.get(v[:2], 0) + c
                elif atom.aspherical:
                    bent = slopes * together(Kp.sum(1), a is not None)[:, None] \
                        if aspherical or atom.shell \
                        else np.zeros((n, len(atom.multipole.names)))
                    D = np.hstack([D, bent])
                if a is None:
                    dN += D
                else:
                    dM[:, a] += D
        return FN, FM, dN, dM, [(*k, v) for k, v in others.items()]

    def intensity(self, H, derivatives=False, by=None, waves=None, moments=True):
        """|FN|^2 + |FM_perp|^2 for an unpolarised beam, and its derivatives: by all parameters, or
        by those whose shifts the columns of the matrix `by` give. `waves`: see
        `structure_factors`. Without `moments` it is that of the nuclei alone."""
        if self.atoms and all(self._compiled(a) for a in self.atoms):
            return self._fast_intensity(self.group.whole(H).astype(int), derivatives, by, waves,
                                        moments)
        FN, FM, dN, dM = self.structure_factors(H, derivatives, waves=waves)
        value = abs(FN) ** 2
        grad = 2 * (FN.conj()[:, None] * dN).real if derivatives else None
        if FM is not None and moments:
            value = value + (abs(FM) ** 2).sum(1)
            if derivatives:
                grad = grad + 2 * np.einsum("na,nap->np", FM.conj(), dM).real
        return value, grad if by is None or not derivatives else grad @ by

    def _fast_intensity(self, H, derivatives, by, waves=None, moments=True):
        self._allowed(H)
        with_m = self.magnetic and self.radiation == "neutron" and moments
        first = np.cumsum([0] + [len(a.names) for a in self.atoms]).tolist()
        crystal = self._crystal(list(zip(range(len(self.atoms)), self.atoms, first)), H,
                                self.cell.stol(self.group.scattering(H)), first[-1], derivatives,
                                with_m, waves)
        value, slopes, columns = np.zeros(len(H)), None, None
        if derivatives:
            by = csc_array(np.eye(first[-1]) if by is None else by)
            slopes = np.empty((len(H), by.shape[1]))
            columns = by.data.astype(float), by.indices.astype(np.int32), \
                by.indptr.astype(np.int32)
        besides = None if self.solvent is None else \
            self.solvent.at(H).view(float).reshape(-1, 2)
        crystal.intensities(value, self._directions(H) if with_m else None, columns, slopes, besides)
        return value, slopes

    # Parameters of the whole structure ------------------------------------------------
    @property
    def names(self):
        return [f"{a.label}.{n}" for a in self.atoms for n in a.names]

    def get(self):
        return np.concatenate([a.get() for a in self.atoms])

    def set(self, p):
        i = 0
        for k, a in enumerate(self.atoms):
            a.set(p[i:i + len(a.names)])
            i += len(a.names)
            self.symmetrise(k)
        for b in self.bodies:
            b.place()
        for r in self.riders:
            r.place()
        self._orient()

    def relations(self):
        """Rows r with r . shift = 0 over a, b, c, alpha, beta, gamma, q (`lead` numbers) and the
        parameters: site symmetry, rigid bodies and riding. Then the indices, among the parameters, of
        those that depend on others through riding or T, L and S, and of the free torsions and
        lengths."""
        starts = np.cumsum([self.lead] + [len(a.names) for a in self.atoms])
        n = starts[-1]
        ridden = {(i, k) for r in self.riders for i in r.hydrogens for k in r.own(i)}
        rows, dependent, turning = [np.zeros((0, n))], [], []
        for i, atom in enumerate(self.atoms):
            block = np.zeros((len(atom.names), n))
            block[:, starts[i]:starts[i + 1]] = np.eye(len(atom.names)) - self.site_projector(i)
            keep = abs(block).max(axis=1) > 1e-9
            keep[[k for j, k in ridden if j == i]] = False
            rows.append(block[keep])
            if atom.crenel is not None:
                own = atom.names.index("x40")
                held = set(range(len(atom.edges)))
                if not self.group.commensurate:             # a few points do not tell its edges
                    held -= set(self.limits(atom))
                held = [own + 2 * k + j for k in sorted(held) for j in (0, 1)]
                # the crenel of a hydrogen follows that of its parent, where that is held too
                rows.append(np.eye(n)[[starts[i] + k for k in held if (i, k) not in ridden]])
        rows += [b.relations(starts) for b in self.bodies]
        # U that follow from T, L and S depend on where the atoms are: coordinates are never written
        # by such a U, which could take a huge factor
        dependent += [int(k) - self.lead for b in self.bodies for k in b.vibrating(starts)]
        neutral = np.zeros(n)            # the crystal keeps its charge
        for i, atom in enumerate(self.atoms):
            if atom.multipole:
                first = starts[i] + atom.names.index("Pv")
                own = atom.multipole.allowed()
                block = np.zeros((len(own), n))
                block[:, first:first + own.shape[1]] = own
                rows.append(block)
                neutral[first] = self.multiplicity(i) * atom.occ
                if len(atom.multipole.P):
                    neutral[first + 3] = neutral[first]
        if neutral.any():
            rows.append(neutral[None])
        for r in self.riders:
            block, columns, turns = r.relations(starts)
            rows.append(block)
            dependent += [int(c) - self.lead for c in columns if c not in turns]
            turning += [int(c) - self.lead for c in turns]
        return np.vstack(rows), dependent, turning

    def floating(self):
        """(moves, weights, turned): along each direction that every operation keeps, how the
        parameters change when the origin moves, and the weights whose sum over the shifts holds
        it. The origin along x4, x5 .. floats too, unless the structure is commensurate; `turned`
        marks the waves that go with it, where holding one is another way to hold the origin."""
        import re
        import gemmi
        P = np.mean([op.R3 for op in self.group.operations], axis=0)
        axes = np.linalg.svd(P)[0][:, :np.linalg.matrix_rank(P, tol=1e-6)].T
        ridden = {i for r in self.riders if r.shape for i in r.hydrogens}
        moves, weights = [], []
        for i, atom in enumerate(self.atoms):
            here = np.array([[axis["xyz".index(n)] if n in ("x", "y", "z") else 0.0
                              for n in atom.names] for axis in axes]).reshape(
                                 len(axes), len(atom.names))
            frame = self.frame(atom)
            if not frame.common:                 # the same shift in the terms of the subsystem
                here = np.array([self._moved(atom, frame.W[:, :3] @ axis) for axis in axes]
                                ).reshape(len(axes), len(atom.names))
            if self.group.commensurate and not frame.common:
                here = np.array([self._moved(atom, frame.W @ np.r_[axis, self.q @ axis])
                                 for axis in axes]).reshape(len(axes), len(atom.names))
            elif self.group.commensurate and atom.modulated:
                # in the section t0 the waves move with the origin
                for k, axis in enumerate(axes):
                    step = [Operation(np.eye(self.group.dimension, dtype=int),
                                      np.r_[axis, self.q @ axis] * h)
                            for h in (1e-5, -1e-5)]
                    ahead, behind = (self.transform(atom, atom.get(), op) for op in step)
                    waves = (ahead - behind) / 2e-5
                    if atom.crenel is not None:
                        waves[[n.startswith(("x40", "delta")) for n in atom.names]] = 0
                    here[k] = waves
            element = gemmi.Element(re.match(r"[A-Za-z]{1,2}", atom.element).group(0))
            moves.append(here)
            here = here * [n in ("x", "y", "z") for n in atom.names]
            weights.append(here * (0 if i in ridden else max(element.atomic_number, 1)))
        moves, weights = np.hstack(moves), np.hstack(weights)
        phases, turned = self._floating_phases()
        return (np.vstack([moves, phases]), np.vstack([weights, phases]),
                np.vstack([np.zeros(moves.shape, bool), turned]))

    def _moved(self, atom, shift):
        """How the parameters of an atom change when it moves along `shift` in superspace."""
        step = [Operation(np.eye(len(shift), dtype=int), np.asarray(shift) * h)
                for h in (1e-5, -1e-5)]
        ahead, behind = (self.transform(atom, atom.get(), op) for op in step)
        return ((ahead - behind + .5) % 1 - .5) / 2e-5       # a crenel may jump by a period

    def _floating_phases(self):
        """How the parameters change when the origin moves along x4, x5 .., each scaled to 1, and
        which of them ever do."""
        import re
        group, d = self.group, self.group.d
        names = [n for a in self.atoms for n in a.names]
        if not group.modulated or group.commensurate:
            return np.zeros((0, len(names))), np.zeros((0, len(names)), bool)
        P = np.mean([op.E for op in group.operations], axis=0)
        axes = np.linalg.svd(P)[0][:, :np.linalg.matrix_rank(P, tol=1e-6)].T
        waves = []
        for a in self.atoms:
            for n in a.names:
                m = re.fullmatch(r"(?:occ|m?[xyz]|U\d\d)[sc](\d+)", n)
                strip = re.fullmatch(r"x40(?:_(\d+))?", n)
                waves.append(group.harmonics(int(m[1]))[-1] if m else
                             a.strips[int(strip[1] or 1) - 1] if strip else np.zeros(d))
        waves = np.array(waves).reshape(-1, d)
        out = np.zeros((len(axes), len(names)))
        for row, axis in zip(out, axes):
            first = 0
            for atom in self.atoms:
                last = first + len(atom.names)
                frame = self.frame(atom)
                if atom.modulated or not frame.common:
                    row[first:last] = self._moved(atom, frame.W[:, 3:] @ axis)
                first = last
        size = np.linalg.norm(out, axis=1)
        some = size > 1e-4
        # x4, x5 .. of a subsystem move in their own way, or not at all
        turns = np.repeat([self.frame(a).W[3:, 3:] for a in self.atoms],
                          [len(a.names) for a in self.atoms], axis=0)
        turned = abs(np.einsum("am,nkm,nk->an", axes[some], turns, waves)) > 1e-6
        return out[some] / size[some, None], turned


class _Vector:
    """Named views into a parameter vector laid out like `atom`."""

    def __init__(self, atom, p):
        i = 0

        def take(shape):
            nonlocal i
            n = int(np.prod(shape))
            i += n
            return np.asarray(p[i - n:i], float).reshape(shape)
        self.occ = float(take((1,))[0])
        self.x = take((3,))
        self.U = take((len(atom.U),))
        self.anharmonic = take((len(atom.anharmonic),))
        self.disp = take(atom.disp.shape)
        self.U_mod = take(atom.U_mod.shape)
        self.occ_mod = take(atom.occ_mod.shape)
        if atom.magnetic:
            self.moment = take((3,))
            self.moment_mod = take(atom.moment_mod.shape)
        if atom.crenel is not None:
            self.crenel = take(np.shape(atom.crenel))
        if atom.aspherical:
            self.aspherical = take((len(atom.aspherical.names),))
