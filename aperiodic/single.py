"""A structure from the intensities of one crystal without satellites or twins.

Phases come from charge flipping without symmetry, by turns with the amplitudes as they are, which
suits heavy atoms, and as those of point atoms, which suits light ones. Nothing in a run itself says
for sure whether it has worked. So every start is judged by the atoms that it leads to: the phases
say which space groups are possible, atoms go to the maxima of the density in each of them, are
refined, give new phases and a new density, until nothing gets better, and what counts is how
well they agree with the measured reflections. If no start leads to such atoms, others are placed at
random (`dual`), which is stronger for small structures of light atoms.
"""
from __future__ import annotations

import copy
from itertools import combinations_with_replacement

import numpy as np

from .dual import solve_dual
from .scattering import scattering_factor
from .solve import (Candidate, Flipping, Phases, Solution, Solved, closed, diffraction_groups, expanded,
                    find_atoms, lattice_rotations, ranked, seen, sites, space_groups, surplus,
                    trimmed, units)
from .structure import Atom, Structure
from .symmetry import SuperspaceGroup

FOUND = 0.17             # R1 of a rough model that is surely right
REPEATED = 0.30          # and of one that two starts agree about
SAME = 0.9               # how alike their factors then are
HOPELESS = 0.60          # and of the first atoms, by which nothing is worth a refinement
HIGHER = 0.40            # how well phases agree with a symmetry for the atoms to be tried in it
NEARLY = 0.10            # R1 below which it is not asked whether the symmetry holds only nearly
P1 = SuperspaceGroup(["x1,x2,x3"], None)
RANDOM = 4               # after how many starts atoms are placed at random once
LARGE = 40               # unless there are more independent ones than this: then at the end
STARTS = ((False, 1.0, 300), (True, 1.2, 300), (True, 1.2, 1000), (True, 1.1, 600),
          (False, 1.0, 600), (True, 1.2, 1000), (True, 1.2, 1000), (True, 1.2, 1000))
# whether as point atoms, the threshold, the least number of cycles


class Crystal:
    """The measured reflections of a crystal, and how well atoms agree with them."""

    def __init__(self, cell, H, I, sigma, radiation, wavelength):
        self.cell, self.radiation, self.wavelength = cell, radiation, wavelength
        self.H, self.I = np.asarray(H, int)[:, :3], np.asarray(I, float)
        self.variance = np.zeros(len(self.I)) if sigma is None else np.asarray(sigma, float) ** 2
        self.sets = {}

    def structure(self, group, atoms):
        return Structure(self.cell, group, atoms, self.radiation, self.wavelength)

    def reflections(self, group):
        """(H, |F|, whether it is observed) of one of each set that the point group of `group` and
        Friedel's law make alike, without those that `group` forbids."""
        turns = {(s * op.R3).tobytes(): s * op.R3 for op in group.operations for s in (1, -1)}
        key = frozenset(turns)
        if key not in self.sets:
            every, mean = expanded(self.H, self.I, list(turns.values()))
            _, variance = expanded(self.H, self.variance, list(turns.values()))
            images = np.array([every @ R for R in turns.values()])
            base = 2 * int(abs(every).max()) + 3
            code = images @ np.array([base**2, base, 1], dtype=np.int64)
            one = code[0] == code.max(axis=0)        # the first of the operations is the identity
            assert (list(turns.values())[0] == np.eye(3)).all()
            self.sets[key] = every[one], np.sqrt(mean[one]), mean[one] > 2 * np.sqrt(variance[one])
        H, F, seen = self.sets[key]
        there = H.any(axis=1) & ~group.absent(np.pad(H, ((0, 0), (0, 1))))
        return H[there], F[there], seen[there]

    def forbidden(self, group):
        """The sum of |F| of the reflections that are observed though `group` forbids them."""
        self.reflections(group)
        turns = {(s * op.R3).tobytes() for op in group.operations for s in (1, -1)}
        H, F, seen = self.sets[frozenset(turns)]
        gone = seen & H.any(axis=1) & group.absent(np.pad(H, ((0, 0), (0, 1))))
        return float(F[gone].sum())

    def misfit(self, structure, freely=False):
        """R1 of the observed reflections, also of those that the group forbids. With `freely` one
        displacement factor of all atoms is fitted first."""
        H, Fo, seen = self.reflections(structure.group)
        Fc = abs(structure.structure_factors(np.pad(H[seen], ((0, 0), (0, 1))))[0])
        Fo, s2, best = Fo[seen], self.cell.stol(H[seen]) ** 2, np.inf
        gone = self.forbidden(structure.group)
        for B in np.arange(-1.5, 6.1, 0.5) if freely else (0.0,):
            c = Fc * np.exp(-B * s2)
            if c.any():
                best = min(best, (abs(Fo - c * (c @ Fo) / (c @ c)).sum() + gone)
                           / (Fo.sum() + gone))
        return float(best)

    def polished(self, structure, rounds=4, most=8, occupancies=False):
        """The structure with the places and displacements of its atoms refined, on |F| with a
        scale: a maximum of a map with rough phases can lie a few tenths of an Angstrom off.
        The strongest `most` reflections for each parameter are enough. `occupancies`: these as
        well, which tells how much each atom scatters."""
        trial = copy.deepcopy(structure)
        kind = np.array([n.rsplit(".", 1)[1] for n in trial.names])
        place, size = np.isin(kind, ("x", "y", "z")), kind == "Uiso"
        share = (kind == "occ") & occupancies
        moved = np.flatnonzero(place | size | share)
        unit = np.where(size, 0.05, 1.0)             # A^2, and 1 A along an axis
        unit[place] = 1 / np.tile(self.cell.lengths, place.sum() // 3)
        H, Fo, seen = self.reflections(structure.group)
        H, Fo = H[seen], Fo[seen]
        strong = np.sort(np.argsort(-Fo, kind="stable")[:max(most * len(moved), 1500)])
        H, Fo = np.pad(H[strong], ((0, 0), (0, 1))), Fo[strong]
        by = np.zeros((len(kind), len(moved)))
        by[moved, np.arange(len(moved))] = unit[moved]

        def compared(derivatives):
            I, dI = trial.intensity(H, derivatives, by) if derivatives else trial.intensity(H)
            c = np.sqrt(np.maximum(I, 1e-12))
            k = c @ Fo / (c @ c)
            r = Fo - k * c
            if not derivatives:
                return r, None
            J = k * dI / (2 * c)[:, None]
            return r, J - np.outer(c, c @ J) / (c @ c)           # what a scale cannot do

        damping, p = 1e-2, trial.get()
        r, J = compared(True)
        for _ in range(rounds):
            step = np.clip(gauss_newton(J, r, damping), -0.3, 0.3)
            new = p.copy()
            new[moved] += step * unit[moved]
            new[size] = np.clip(new[size], 0.002, 0.2)
            new[share] = np.clip(new[share], 0.05 * p[share], 5 * p[share])
            trial.set(new)
            r_new, _ = compared(False)
            if r_new @ r_new < r @ r:
                gain, p, damping = 1 - (r_new @ r_new) / (r @ r), trial.get(), damping / 4
                if gain < 0.01:
                    break
                r, J = compared(True)
            else:
                trial.set(p)
                damping *= 10
                if damping > 100:
                    break
        trial.set(p)
        return trial

    def density(self, structure, share=2):
        """The map of share |Fo| - (share - 1) |Fc| with the phases of the atoms, which shows
        those that are missing too."""
        H, Fo, _ = self.reflections(structure.group)
        Fc = structure.structure_factors(np.pad(H, ((0, 0), (0, 1))))[0]
        size = abs(Fc)
        F = np.maximum(share * Fo * (size @ Fo) / (Fo @ Fo) - (share - 1) * size, 0)
        return self.solved(structure.group, H, F * np.exp(1j * np.angle(Fc)), np.zeros(3))

    def solved(self, group, H, F, origin):
        return Solved(self.cell, group, self.radiation, self.wavelength, H, F, origin)

    def phased(self, structure, group):
        """(the reflections with their equivalents under `group`, the measured size of each with the
        phase that the atoms give it)."""
        every, mean = expanded(self.H, self.I, group)
        Fc = structure.structure_factors(np.pad(every, ((0, 0), (0, 1))))[0]
        return every, np.sqrt(mean) * np.exp(1j * np.angle(Fc))


class Model:
    """Atoms in a possible space group, and how well they agree with the reflections."""

    def __init__(self, candidate, structure, z, missing, R):
        self.candidate, self.structure, self.z = candidate, structure, z
        self.missing, self.R = missing, R

    @property
    def key(self):
        """Smaller is better. A group with half the operations has twice the freedom."""
        return self.R / self.candidate.order**0.45


    def sure(self, crystal):
        """Whether it is right beyond doubt. Many parameters fit few reflections by themselves."""
        n = crystal.reflections(self.structure.group)[2].sum()
        free = 1 - 4 * len(self.structure.atoms) / max(n, 1)
        return free > 0.2 and self.R / free < FOUND

    def everywhere(self):
        """All atoms of a cell, as the independent ones of P 1."""
        out = []
        for a in self.structure.atoms:
            x = np.array([op.R3 @ a.x + op.v[:3] for op in self.structure.group.operations])
            size = len(np.unique(np.round(x, 3) % 1.0 % 1.0, axis=0))
            out += [Atom(f"{a.label}_{k}", a.element, place, a.U, occ=a.occ * size / len(x))
                    for k, place in enumerate(x)]
        return out

    def moved(self, group, cell, rng, by=0.12):
        """The atoms in `group`, a subgroup, each up to `by` Angstrom off its place: while they obey
        the lost symmetry exactly, no refinement breaks it."""
        atoms, D = [], cell.direct
        taken = np.zeros((0, 3))
        for a in self.everywhere():
            d = taken - a.x
            if (np.linalg.norm((d - np.round(d)) @ D, axis=1) < 0.05).any():
                continue
            taken = np.vstack([taken] + [op.R3 @ a.x + op.v[:3] for op in group.operations])
            shift = rng.uniform(-by, by, 3) / cell.lengths
            atoms.append(Atom(a.label, a.element, a.x + shift, a.U[0]))
        return atoms


def halves(group):
    """The largest subgroups with the same translations and, but for the inversion, the same
    rotations: the intensities cannot tell them from the group."""
    one = np.eye(3, dtype=int)
    turns = list({op.R3.tobytes(): op.R3.astype(int) for op in group.operations}.values())
    laue = {(s * R).tobytes() for R in turns for s in (1, -1)}
    found = {}
    for a, b, c in combinations_with_replacement(turns, 3):
        part = closed([one, a, b, c])
        if len(part) < len(turns) and {(s * R).tobytes() for R in part for s in (1, -1)} == laue:
            found[frozenset(R.tobytes() for R in part)] = part
    return [SuperspaceGroup([op for op in group.operations
                             if any((op.R3 == R).all() for R in part)], None)
            for key, part in found.items() if not any(key < other for other in found)]


def gauss_newton(J, r, damping, rounds=12, enough=0.05):
    """About the least-squares step for the residuals r, by conjugate gradients: the parameters of
    different atoms have little to do with each other, so few rounds do, and the matrix of a
    large structure need not be made."""
    size = np.sqrt((J * J).sum(axis=0) + 1e-30)
    b = (r @ J) / size
    x, g = np.zeros(len(b)), b
    d, was = g, g @ g
    first = was
    for _ in range(rounds):
        y = J @ (d / size)
        Ad = (y @ J) / size + damping * d
        a = was / (d @ Ad)
        x, g = x + a * d, g - a * Ad
        now = g @ g
        if now < enough**2 * first:
            break
        d, was = g + now / was * d, now
    return x / size


def alike(H, F, G):
    """How well the phases of G agree with those of F, 1 at best, for the best shift of the origin,
    of either hand."""
    size = 2 * abs(H).max(axis=0) + 2
    size = [2 * int(n) for n in size]
    out = 0.0
    for other in (G, G.conj()):
        grid = np.zeros(size, complex)
        grid[tuple((H % size).T)] = F * other.conj()
        grid[tuple((-H % size).T)] = (F * other.conj()).conj()
        out = max(out, np.fft.ifftn(grid).real.max() * np.prod(size) / abs(grid).sum())
    return float(out)


class Contents:
    """What is known of the atoms: how many of each element a formula unit has."""

    def __init__(self, crystal, contents, Z):
        self.crystal, self.contents, self.Z = crystal, contents, Z
        self.size = {k: abs(complex(scattering_factor(k, 0.0, crystal.radiation))) * n
                     for k, n in contents.items()}

    def judged(self, structure, z, missing, freely=False):
        """R1, more for atoms that found no maximum and those that the formula has not."""
        wrong = {**surplus(structure.atoms, structure.group, self.cell(z)), **missing}
        return self.crystal.misfit(structure, freely) * (1 + sum(
            self.size[k] * n / (self.contents[k] * z) for k, n in wrong.items())
            / sum(self.size.values()))

    def counts(self, order, most=8):
        """The numbers of formula units worth a try, the likeliest by the room of an atom."""
        if self.Z:
            return [self.Z]
        volume = self.crystal.cell.volume / sum(n for k, n in self.contents.items()
                                                if k not in ("H", "D"))
        return sorted(units(self.contents, self.crystal.cell.volume, order),
                      key=lambda z: abs(np.log(volume / z / 17)))[:most]

    def atoms(self, order):
        """How many atoms but hydrogen the cell holds."""
        return self.counts(order)[0] * sum(n for k, n in self.contents.items()
                                           if k not in ("H", "D"))

    def settled(self, model):
        """The model with the elements dealt out anew, the strongest scatterer of the formula to the
        atom whose refined occupancy speaks for most."""
        for _ in range(3):
            st = self.crystal.polished(model.structure, 8, occupancies=True)
            power = [abs(complex(scattering_factor(a.element, 0.2, self.crystal.radiation))) *
                     a.occ / b.occ for a, b in zip(st.atoms, model.structure.atoms)]
            names = sorted((a.element for a in model.structure.atoms), key=lambda k: -abs(
                complex(scattering_factor(k, 0.2, self.crystal.radiation))))
            many = [st.multiplicity(i) for i in range(len(names))]
            if self.crystal.radiation == "neutron" or len(set(many)) > 1:
                return model                         # negative lengths; sites of several kinds
            element = dict(zip(np.argsort(-np.array(power), kind="stable").tolist(), names))
            if all(a.element == element[i] for i, a in enumerate(st.atoms)):
                return model
            atoms, number = [], {}
            for i, name in sorted(element.items(), key=lambda pair: names.index(pair[1])):
                number[name] = number.get(name, 0) + 1
                atoms.append(Atom(f"{name}{number[name]}", name, st.atoms[i].x, st.atoms[i].U[0]))
            new = self.crystal.polished(self.crystal.structure(st.group, atoms))
            R = self.judged(new, model.z, model.missing)
            if R >= model.R:
                return model
            model = Model(model.candidate, new, model.z, model.missing, R)
        return model

    def cell(self, z):
        return {k: n * z for k, n in self.contents.items()}

    def placed(self, density, z):
        """(atoms at the maxima of the density, what found none)."""
        atoms, missing = find_atoms(density, self.cell(z), U=0.04)
        group = density.structure.group
        return trimmed(atoms, group, self.cell(z), lambda some: self.crystal.misfit(
            self.crystal.structure(group, some), True)), missing

    def models(self, candidate, every, F):
        """The first models with these phases, one for each possible number of formula units."""
        group = SuperspaceGroup(candidate.operations, None)
        density, out = self.crystal.solved(group, every, F, candidate.origin), []
        for z in self.counts(len(group)):
            atoms, missing = self.placed(density, z)
            st = self.crystal.structure(group, atoms)
            out.append(Model(candidate, st, z, missing, self.judged(st, z, missing, True)))
        return sorted(out, key=lambda m: m.R)

    def recycled(self, model, rounds=12):
        """The model from maps with the phases of its own atoms, as long as they get better."""
        structure = self.crystal.polished(model.structure)
        best = Model(model.candidate, structure, model.z, model.missing,
                     self.judged(structure, model.z, model.missing))
        waited = 0
        for _ in range(rounds):
            try:
                atoms, missing = self.placed(self.crystal.density(structure), model.z)
            except ValueError:                       # a map without maxima
                break
            structure = self.crystal.polished(self.crystal.structure(structure.group, atoms))
            R = self.judged(structure, model.z, missing)
            waited = 0 if R < best.R - 0.003 else waited + 1
            if R < best.R:
                best = Model(model.candidate, structure, model.z, missing, R)
            if waited > 1:
                break
        return best


class Elements(Contents):
    """Only the elements of the crystal are known. How many atoms of each there are comes from the
    density; one "formula unit" then is the whole cell."""

    def __init__(self, crystal, names):
        if crystal.radiation == "neutron":
            raise ValueError("neutrons see hydrogen, and some nuclei as minima of the density: "
                             "this needs the formula (--contents), not only the elements")
        super().__init__(crystal, dict.fromkeys(names, 0), 1)
        self.size = {k: abs(complex(scattering_factor(k, 0.2, crystal.radiation)))
                     for k in seen(names, crystal.radiation)}
        if not self.size:
            raise ValueError("no element but hydrogen")
        self.number = crystal.cell.volume / 18       # of atoms in the cell, about

    def judged(self, structure, z, missing, freely=False):
        """R1, more if there are many parameters for the reflections."""
        n = self.crystal.reflections(structure.group)[2].sum()
        free = max(1 - 4 * len(structure.atoms) / max(n, 1), 0.1)
        return self.crystal.misfit(structure, freely) / free

    def atoms(self, order):
        return self.number

    def scales(self, charge, multiplicity):
        """How much charge there may be for each unit of scattering power: as if the strongest
        maximum, or the typical one, were each of the elements."""
        order = np.argsort(-charge, kind="stable")
        typical = order[np.searchsorted(np.cumsum(multiplicity[order]), self.number / 2)
                        if multiplicity.sum() > self.number / 2 else len(order) // 2]
        out = [charge[k] / size for k in (order[0], typical) for size in self.size.values()]
        return [k for i, k in enumerate(out) if all(abs(k / o - 1) > 0.03 for o in out[:i])]

    def nearest(self, charge):
        """The element that scatters most nearly like this, or None if it is too little for any."""
        name = min(self.size, key=lambda k: abs(np.log(max(charge, 1e-9) / self.size[k])))
        return name if charge > 0.55 * min(self.size.values()) else None

    def named(self, places, charge, U):
        """The atoms, numbered by element, that `charge` in units of scattering power makes."""
        atoms, number = [], {}
        for x, q, u in zip(places, charge, U):
            name = self.nearest(q)
            if name:
                number[name] = number.get(name, 0) + 1
                atoms.append(Atom(f"{name}{number[name]}", name, x - np.floor(x + 1e-6), u))
        return atoms

    def placed(self, density, z):
        group, D = density.structure.group, self.crystal.cell.direct
        trial, charge = sites(density, int(1.5 * self.number / len(group)) * 3 + 20)
        places, held, taken = [], [], np.zeros((0, 3))
        for k in np.argsort(-charge, kind="stable"):
            x, multiplicity = trial[k]
            d = taken - x
            if charge[k] <= 0 or sum(m for _, m in held) > 2 * self.number:
                break
            if (np.linalg.norm((d - np.round(d)) @ D, axis=1) < 0.9).any():
                continue
            taken = np.vstack([taken] + [op.R3 @ x + op.v[:3] for op in group.operations])
            places.append(x), held.append((charge[k], multiplicity))
        if not places:
            raise ValueError("the density has no maxima")
        held, best = np.array(held), None
        for scale in self.scales(*held.T):
            atoms = self.named(places, held[:, 0] / scale, [0.04] * len(places))
            if atoms:
                R = self.judged(self.crystal.structure(group, atoms), z, {}, True)
                if best is None or R < best[0]:
                    best = R, atoms
        return best[1], {}

    def settled(self, model):
        """The model with each atom as the element that its refined occupancy speaks for."""
        for _ in range(3):
            st = self.crystal.polished(model.structure, 8, occupancies=True)
            power = np.array([self.size[a.element] * a.occ / b.occ for a, b in
                              zip(st.atoms, model.structure.atoms)])
            many = np.array([st.multiplicity(i) for i in range(len(st.atoms))], float)
            tried = []
            for scale in self.scales(power, many):
                atoms = self.named([a.x for a in st.atoms], power / scale,
                                   [a.U[0] for a in st.atoms])
                if not atoms:
                    continue
                new = self.crystal.polished(self.crystal.structure(st.group, atoms))
                tried.append(Model(model.candidate, new, model.z, {},
                                   self.judged(new, model.z, {})))
            best = min(tried, key=lambda m: m.R)
            same = [a.element for a in best.structure.atoms] == \
                [a.element for a in model.structure.atoms]
            if best.R >= model.R:
                break
            model = best
            if same:
                break
        return model


def worth_trying(found, most=4):
    """Of the groups that the phases allow, the first, those that fit as well, and smaller ones that
    fit clearly better."""
    out = []
    for c in found:
        first = found[0]
        if (c is first or c.order == first.order and c.mean >= first.mean - 0.02
                or c.order < first.order and c.mean > max(o.mean for o in out) + 0.05) \
                and not any(c.same_as(o) for o in out):
            out.append(c)
    return out[:most]


def solve_crystal(cell, H, I, contents, laue, radiation="xray", wavelength=None, Z=None, name=None,
                  tries=12, cycles=300, level=1.0, seed=0, log=None, sigma=None, turns=None,
                  known=None):
    """A `Solution` for the reflections H with intensities I and the `contents` of a formula
    unit, or only the names of the elements; `laue`: the groups of rotations that
    the intensities can have; `turns`: the rotations that the crystal can have at most, if that
    is not every one of the lattice; `known`: a structure to start from in place of phases from
    nothing; the rest as in `solve`."""
    say = log or (lambda text: None)
    crystal = Crystal(cell, H, I, sigma, radiation, wavelength)
    kind = Contents(crystal, contents, Z) if isinstance(contents, dict) else \
        Elements(crystal, contents)
    lengths = {k: complex(scattering_factor(k, 0.0, radiation)).real for k in contents}
    signed = np.sign(sum(n * lengths[k] ** 3 for k, n in contents.items())) \
        if radiation == "neutron" and min(lengths.values()) < 0 else 0
    rng, flips, sets, tested, best = np.random.default_rng(seed), {}, {}, [], None
    count = kind.atoms(len(laue[0]) // 2)
    scattering = True
    earlier, poor = [], []                 # factors of good models; starts with less symmetry

    def judged(found, every, F, what):
        """The best model from these phases; remembered if it is the best so far."""
        nonlocal best
        first = [m for c in worth_trying(found) for m in kind.models(c, every, F)[:2]]
        first = sorted(first, key=lambda m: m.key)
        models = [kind.recycled(m) for m in first[:2] if m.R < HOPELESS] or first[:1]
        one = min(models, key=lambda m: m.key)
        say(f"{what}{one.candidate.name}, agreement {one.candidate.score:.2f}, its atoms "
            f"disagree by {one.R:.2f}")
        if best is None or one.key < best[0].key:
            best = one, found, every, F
        return one

    def repeated(model):
        """Whether an earlier start has led to the same atoms: chance does not do that twice."""
        if model.R > REPEATED:
            return False
        H, _, _ = crystal.reflections(P1)
        F = crystal.structure(P1, model.everywhere()).structure_factors(
            np.pad(H, ((0, 0), (0, 1))))[0]
        earlier.append(F)
        return any(alike(H, F, other) > SAME for other in earlier[:-1])

    def scattered():
        """The model from atoms placed at random, in the likeliest groups."""
        nonlocal scattering
        scattering = False
        other = solve_dual(cell, crystal.H, crystal.I, laue, count, rng, name, log=log)
        if other is not None:
            _, sg, operations, every, F = other
            own = Candidate(sg, operations, np.zeros(3), np.ones(1), np.ones(0),
                            sum((op.R3 == np.eye(3)).all() for op in operations))
            return judged([own], every, F, "from these atoms: ")
        return None

    def lower():
        """The model of the best start whose phases show less symmetry than the intensities:
        the crystal may look more symmetrical than it is, or part of the symmetry was missed."""
        if not poor:
            return None
        one = judged(*min(poor, key=lambda p: p[0])[1:], "the best with less symmetry: ")
        poor.clear()
        return one

    def exact(structure):
        """The group of the atoms, as `space_groups` finds it, and their phases."""
        turned = [s * op.R3.astype(int) for op in structure.group.operations for s in (1, -1)]
        turned = list({R.tobytes(): R for R in turned}.values())
        every, F = crystal.phased(structure, turned)
        return [c for c in ranked(space_groups(Phases(every, F, turned), None, name))
                if c.order == len(structure.group) and c.score > 0.97][:1], every, F

    if known is not None:
        found, every, F = exact(known)
        if found:
            judged(found, every, F, "from the atoms before: ")
            tries = 0

    for turn in range(tries):
        if turn == RANDOM and (best is None or best[0].R > REPEATED):
            one = lower()
            if one is not None and one.sure(crystal):
                break
        if scattering and turn >= (RANDOM if 2 * count < LARGE * len(laue[0]) else tries - 1):
            one = scattered()
            if one is not None and (one.sure(crystal) or repeated(one)):
                break
        which = turn % len(laue)
        sharp, height, least = STARTS[turn // len(laue) % len(STARTS)]
        if which not in sets:
            sets[which] = expanded(crystal.H, crystal.I, laue[which])
        every, mean = sets[which]
        if (which, sharp) not in flips:
            flips[which, sharp] = Flipping(cell, None, every, np.sqrt(mean), sharp=sharp,
                                           signed=signed)
        flip = flips[which, sharp]
        G, R = flip.run(rng, max(cycles, least) if cycles >= 300 else cycles, level * height)
        tested.append((R, len(laue[which])))
        if R == 0:
            say(f"start {turn + 1}: the density fell flat")
            continue
        F = flip.factors(G)
        found = ranked(space_groups(Phases(every, F, laue[which]), None, name))
        if not found:
            say(f"start {turn + 1}: R = {R:.3f}, no symmetry")
            continue
        if 2 * found[0].order // found[0].centring < len(laue[which]):
            say(f"start {turn + 1}: R = {R:.3f}, not the symmetry of the intensities")
            poor.append((R, found, every, F))
            continue
        one = judged(found, every, F, f"start {turn + 1}: R = {R:.3f}, ")
        if one.sure(crystal) or repeated(one):
            break
    if best is None:
        lower()
    if best is None:
        raise ValueError(f"no solution in the space group {name}" if isinstance(name, str) else
                         "no solution was found; try more starts")
    # the phases of the atoms are better than those they came from, and may show more symmetry
    model = best[0]
    parents = [model]
    rotations = [R[:3, :3] for R in (turns if turns is not None else lattice_rotations(cell))]
    for group in diffraction_groups(crystal.H, crystal.I, rotations, 0.35, sigma)[0]:
        every, F = crystal.phased(model.structure, group)
        more = [c for c in ranked(space_groups(Phases(every, F, group), None, name))
                if c.order > model.candidate.order and c.mean > HIGHER]
        if more and model is best[0]:
            parents.append(judged(more, every, F, "with the phases of the atoms: "))
    # a crystal may obey a symmetry nearly: then the atoms fit better in a part of the group
    most = max(p.candidate.order for p in parents)
    for parent in parents:
        if not NEARLY < parent.R < REPEATED or parent.candidate.order < most:
            continue
        for part in halves(parent.structure.group):
            st = crystal.polished(crystal.structure(part, parent.moved(part, cell, rng)), 8)
            if crystal.misfit(st) > 0.85 * crystal.misfit(parent.structure):
                continue
            found, every, F = exact(st)
            if found and not any(found[0].same_as(p.candidate) for p in parents):
                judged(found, every, F, "with less symmetry: ")
    model, found, every, F = best
    model = kind.settled(model)
    open_ = [c.name for c in found if c.order == model.candidate.order and
             c.mean >= model.candidate.mean - 0.02 and not c.same_as(model.candidate)]
    rest = [c for c in found if c is not model.candidate]
    doubt = "" if model.R < 0.4 else \
        f"the atoms disagree with the intensities by {model.R:.2f}, nearly as atoms anywhere would"
    return Solution([model.candidate, *rest], open_, crystal.density(model.structure),
                    model.structure, min((R for R, _ in tested), default=1.0), model.missing, {},
                    int(model.z), tested, doubt)
