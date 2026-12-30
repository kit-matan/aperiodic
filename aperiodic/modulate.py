"""A modulated structure from the peaks of a powder.

In a powder most main reflections lie on satellites, and charge flipping in superspace has too
little to divide them by. So the average structure is solved first, from what the main
reflections are likely to have of the peaks, in the space groups that the empty peaks speak for.
Then each superspace group with that average group is tried: the atoms get waves of random size
and phase, and least squares moves both until the calculated sums fit all the peaks. The
superspace group whose sums fit best is the answer.

The sums one by one say little about light atoms beside heavy ones: where peaks overlap, only
their total is known well. So at the end the atoms are fitted to the pattern itself, with whatever
background, also from random places of the light atoms.

Where the formula has two elements for the atoms of one site, they share it, and their
occupancies get waves of opposite sign.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import product

import numpy as np

from .crenels import GOOD, discontinuous, kept, wild
from .representation import generators
from .scattering import scattering_factor
from .solve import (Shared, Solution, Solved, empty_peaks, formula, lattice_rotations, powder_groups,
                    settings, solve)
from .structure import Atom, Structure
from .symmetry import Operation, SuperspaceGroup

EIGHT_PI2 = 8 * np.pi**2
LIGHT = 0.4     # of the electrons of the heaviest atom: atoms below that are hard to see beside it
NEAR = 0.1      # models that fit worse than the best by more than this share are given up


def length(cell, q, H):
    """sin(theta)/lambda of main reflections and satellites."""
    return cell.stol(H[:, :3] + H[:, 3:] @ np.atleast_2d(q))


def averaged(shared, cell, q):
    """The sums of the main reflections alone. Of a peak that also has satellites they are given
    the part that their number and the mean intensities of the peaks nearby, of either kind
    alone, suggest."""
    n, main = len(shared.I), ~shared.H[:, 3:].any(axis=1)
    mains, others = np.bincount(shared.spot, main, n), np.bincount(shared.spot, ~main, n)
    stol = np.zeros(n)
    stol[shared.spot] = length(cell, q, shared.H)
    first = np.arange(n) < len(shared.fitted)

    def level(use, count):
        near = np.exp(-0.5 * ((stol[:, None] - stol[use]) / 0.05) ** 2) + 1e-6
        return near @ shared.I[use] / (near @ count[use])

    alone = first & (others == 0), first & (mains == 0)
    a, b = (level(alone[0], mains), level(alone[1], others)) if all(k.any() for k in alone) \
        else (4.0, 1.0)                               # nothing to go by
    part = a * mains / np.maximum(a * mains + b * others, 1e-30)
    keep = mains > 0
    k, number = keep[:len(shared.fitted)], np.cumsum(keep) - 1
    return Shared(shared.H[main][:, :3], number[shared.spot[main]], shared.weight[main],
                  (shared.I * part)[keep], True, (shared.fitted * part[:len(k)])[k], shared.esd[k])


def _order(R):
    n, M = 1, R
    while (M != np.eye(len(R))).any():
        M, n = M @ R, n + 1
    return n


def superspace_groups(rows, cell, q):
    """The superspace groups whose average has the operations `rows`, (R, v) each, with the
    origin along the internal coordinates put on the first operation that has one there."""
    d, one = len(np.atleast_2d(q)), np.eye(3, dtype=int)
    whole = {R[:3, :3].astype(int).tobytes(): R[:3 + d, :3 + d]
             for R in lattice_rotations(cell, q)}
    if any(R.tobytes() not in whole for R, _ in rows):
        return []

    def operation(R, v, inside):
        full = np.eye(3 + d, dtype=int)
        full[:] = whole[R.tobytes()]
        return Operation(full, np.r_[v, inside] % 1.0)

    rows = sorted(((np.asarray(R, int), v) for R, v in rows),
                  key=lambda o: ((o[0] != one).any(), (o[0] != -one).any()))
    chosen, size = [], 1
    for row in rows:
        n = len(SuperspaceGroup([operation(*r, np.zeros(d)) for r in [*chosen, row]], q))
        if n > size:
            chosen, size = [*chosen, row], n
    choices, centred = [], False
    for R, _ in chosen:
        if not centred and (whole[R.tobytes()][3:, 3:] == -np.eye(d)).all():
            choices.append([np.zeros(d)])
            centred = True
        else:
            n = int(np.lcm(2, _order(R)))
            choices.append([np.array(c) / n for c in product(range(n), repeat=d)])
    out = {}
    for inside in product(*choices):
        group = SuperspaceGroup([operation(R, v, s) for (R, v), s in zip(chosen, inside)], q)
        if len(group) == len(rows):
            out.setdefault(frozenset(op.key() for op in group.operations), group)
    return list(out.values())


def likely_groups(cell, q, shared, rotations, name=None, reach=7.0):
    """[(evidence, how many peaks are empty, [(name of the average group, superspace group)])] by
    what the empty peaks, those of satellites included, say; the likeliest first."""
    allowed, tried = {R[:3, :3].astype(int).tobytes() for R in rotations}, []
    for sg, rows, *_ in settings():
        if (name is None or sg == name) and all(R.tobytes() in allowed for R, _ in rows):
            tried += [(sg, group) for group in superspace_groups(rows, cell, q)]
    if not tried:
        return []
    n = len(shared.fitted)
    near = shared.spot < n
    H, spot = shared.H[near], shared.spot[near]
    stol = np.zeros(n)
    stol[spot] = length(cell, q, H)
    main = np.bincount(spot, ~H[:, 3:].any(axis=1), n) > 0
    kinds = {}
    for sg, group in tried:
        left = np.bincount(spot[~group.absent(H)], minlength=n)
        kinds.setdefault((left == 0).tobytes(), (left, []))[1].append((sg, group))
    out = empty_peaks(shared.fitted, shared.esd, stol, kinds.values(), main)
    return [k for k in out if k[0] > out[0][0] - reach]


class Sums:
    """The peaks as sums over the reflections of a superspace group."""

    def __init__(self, cell, q, group, shared):
        n = len(shared.fitted)
        use = (shared.spot < n) & ~group.absent(shared.H)
        one = Shared(shared.H[use], shared.spot[use], shared.weight[use], shared.I[:n])
        turns = {op.R.astype(int).tobytes(): op.R.astype(int) for op in group.operations}
        every, number, self.rows = one.sets(list(turns.values()))
        first = np.unique(number, return_index=True)[1]
        self.H, self.observed = every[first], np.sqrt(shared.I[:n])
        self.s2 = length(cell, q, self.H) ** 2
        self.size = self.observed @ self.observed

    def compare(self, structure, B, directions=None):
        """What is missing of the square roots of the peaks, with the best scale, and its
        derivatives along `directions` and to B."""
        I, dI = structure.intensity(self.H, directions is not None)
        damp = np.exp(-2 * B * self.s2)
        S = np.maximum(self.rows @ (I * damp), 1e-12)
        c = np.sqrt(S) @ self.observed / S.sum()
        r = self.observed - c * np.sqrt(S)
        if directions is None:
            return r, None
        J = np.column_stack([self.rows @ (dI @ directions * damp[:, None]),
                             self.rows @ (I * damp * -2 * self.s2)])
        return r, c * J / (2 * np.sqrt(S))[:, None]

    def fit(self, structure, partners=(), B=0.0, rounds=30, longest=0.3, held=()):
        """Least squares on the coordinates and waves of all atoms, in Angstrom, and one
        displacement factor B: (R of the square roots of the sums, B). `partners`: pairs of the
        numbers of atoms on one site."""
        directions = self.directions(structure, partners, held)
        damping, p = 1e-2, structure.get()
        r, J = self.compare(structure, B, directions)
        for _ in range(rounds):
            N = J.T @ J
            size = np.diag(N) + 1e-9 * np.trace(N)
            step = np.linalg.lstsq(N + damping * np.diag(size), J.T @ r, rcond=None)[0]
            step[:-1] *= min(1, longest / max(abs(step[:-1]).max(), 1e-12))
            structure.set(p + directions @ step[:-1])
            new, _ = self.compare(structure, B + step[-1])
            if new @ new < r @ r:
                p, B, damping = structure.get(), B + step[-1], damping / 3
                done = r @ r - new @ new < 1e-4 * (r @ r)
                r, J = self.compare(structure, B, directions)
                if done:
                    break
            else:
                structure.set(p)
                damping *= 10
                if damping > 1e4:
                    break
        structure.set(p)
        return self.misfit(r), float(B)

    def misfit(self, r):
        """R of the square roots of the sums."""
        return float(abs(r).sum() / self.observed.sum())

    @staticmethod
    def directions(structure, partners, held=()):
        """The changes to refine, one in a column; `held`: names of parameters to leave."""
        starts = np.cumsum([0] + [len(a.names) for a in structure.atoms])
        P = np.zeros((starts[-1], starts[-1]))
        unit, free = np.ones(starts[-1]), np.zeros(starts[-1], bool)
        for i, a in enumerate(structure.atoms):
            own = slice(starts[i], starts[i + 1])
            P[own, own] = structure.site_projector(i)
            for k, name in enumerate(a.names):
                if name.startswith(("x40", "delta")):         # 0.1 Angstrom moves it by 0.03
                    unit[starts[i] + k] = 0.3
                elif name[0] in "xyz":
                    unit[starts[i] + k] = 1 / structure.cell.lengths["xyz".index(name[0])]
                free[starts[i] + k] = f"{a.label}.{name}" not in held and (
                    name[0] in "xyz" or name.startswith(("occ", "delta")) and name != "occ")
        ties = np.diag(unit)
        for i, j in partners:
            for k, name in enumerate(structure.atoms[i].names):
                a, b = starts[i] + k, starts[j] + k
                ties[b, a] = -1 if name.startswith("occ") else unit[a]
                free[b] = False
        return P @ ties[:, free]


class PowderTrials:
    """Models of one powder fitted for a few rounds, for `crenels.discontinuous`."""

    def __init__(self, sums, shared):
        self.sums, self.orders = sums, int(abs(shared.H[:, 3:]).max())
        self.n = len(shared.fitted)

    def fit(self, model, every=False):
        """(R of the differences, as that of intensities and as if all models had the same number
        of parameters, the fitted structure)."""
        for a in model.atoms:
            a.U = np.array([0.01])                   # one B for all does the rest
        held, sums, self.wild = kept(model), self.sums, []
        same = [(i, j) for j, b in enumerate(model.atoms) for i, a in enumerate(model.atoms[:j])
                if len(a.occ_mod) and len(b.occ_mod) and np.allclose(a.x, b.x, atol=1e-6)]
        try:
            model.set(model.get())
            _, B = sums.fit(model, same, rounds=40 if every else 15, held=held)
            r, _ = sums.compare(model, B)
        except (ValueError, np.linalg.LinAlgError):
            return np.inf, None
        self.wild = wild(model)
        if self.wild or not np.isfinite(r).all():
            return np.inf, None
        free = np.linalg.matrix_rank(sums.directions(model, same, held))
        for a in model.atoms:
            a.U = np.array([np.clip(0.01 + B / EIGHT_PI2, 0.003, 0.1)])
        size = np.sqrt(r @ r / sums.size)
        return 2 * size * np.sqrt(self.n / max(self.n - free, 1)), model

    def density(self, model):
        """The density with the phases of a model, and amplitudes 2 Fo - Fc: each peak is divided
        as the model has it."""
        sums = self.sums
        F = model.structure_factors(sums.H)[0]
        S = np.maximum(sums.rows @ abs(F) ** 2, 1e-12)
        ratio = sums.observed / (np.sqrt(S) @ sums.observed / S.sum() * np.sqrt(S))
        share = sums.rows.T @ ratio / np.maximum(sums.rows.T @ np.ones(len(S)), 1e-30)
        F = F * np.clip(2 * share - 1, 0, 5)
        return Solved(model.cell, model.group, model.radiation, model.wavelength, sums.H, F,
                      np.zeros(sums.H.shape[1]))


class Pattern(Sums):
    """The pattern that the peaks were taken from, as a function of the reflections."""

    def __init__(self, cell, q, group, shared):
        super().__init__(cell, q, group, shared)
        self.profile, self.peaks = shared.profile, len(shared.fitted)
        self.shapes = (self.rows.T @ self.profile.factor.T).T
        self.size = self.profile.target @ self.profile.target

    def compare(self, structure, B, directions=None):
        """The weighted differences, with the best scale and background, and their derivatives."""
        I, dI = structure.intensity(self.H, directions is not None)
        damp = np.exp(-2 * B * self.s2)
        y = self.shapes @ (I * damp)
        c = y @ self.profile.target / max(y @ y, 1e-30)
        r = self.profile.target - c * y
        if directions is None:
            return r, None
        return r, c * np.column_stack([self.shapes @ (dI @ directions * damp[:, None]),
                                       self.shapes @ (I * damp * -2 * self.s2)])

    def misfit(self, r):
        """The goodness of fit."""
        return float(np.sqrt((r @ r + self.profile.rest) / self.profile.points))


def shared_sites(atoms, wanted, structure):
    """(atoms, pairs): where the site of an atom is too large for what the formula has of its
    element, and the rest is just what it has of one that found no place, both are put there."""
    atoms, pairs = list(atoms), []
    count = {}
    for i, a in enumerate(atoms):
        count.setdefault(a.element, []).append((structure.multiplicity(i), i))
    absent = {k: n for k, n in wanted.items() if k not in count}
    for name, own in count.items():
        extra = sum(m for m, _ in own) - wanted.get(name, 0)
        other = next((k for k, n in absent.items() if abs(n - extra) < 0.01), None)
        if extra < 0.5 or other is None:
            continue
        m, i = max(own)
        if m <= extra:
            continue
        a, share = atoms[i], extra / m
        U = float(a.U[0]) if a.isotropic else a.U
        atoms[i] = Atom(a.label, name, a.x, U, occ=1 - share)
        atoms.append(Atom(f"{other}1", other, a.x, U, occ=share))
        pairs.append((i, len(atoms) - 1))
        del absent[other]
    return atoms, pairs


def with_waves(sums, group, average, pairs, orders, rng, starts):
    """[(R, B, structure, number of parameters)] of the average structure with waves, from random
    ones, the best first."""
    cell, out = average.cell, []
    paired = {i for pair in pairs for i in pair}
    first = np.flatnonzero(abs(orders).sum(axis=1) == 1) if group.d == 1 else np.arange(len(orders))
    for _ in range(starts):
        waves = np.zeros((len(average.atoms), len(orders), 2, 3))
        waves[:, first] = rng.normal(size=(len(waves), len(first), 2, 3)) * 0.12 / cell.lengths
        inside = np.zeros((len(waves), len(orders), 2))
        inside[:, first] = rng.normal(size=(len(waves), len(first), 2)) * 0.2
        for i, j in pairs:
            waves[j], inside[j] = waves[i], -inside[i]
        atoms = [Atom(a.label, a.element, a.x, 0.01, occ=a.occ, disp=w,
                      occ_mod=o if i in paired else None)
                 for i, (a, w, o) in enumerate(zip(average.atoms, waves, inside))]
        trial = Structure(cell, group, atoms, average.radiation, average.wavelength)
        trial.set(trial.get())
        R, B = sums.fit(trial, pairs)
        out.append((R, B, trial, np.linalg.matrix_rank(sums.directions(trial, pairs))))
    return sorted(out, key=lambda t: t[0])


def apart(structure, i, x, shortest=1.4):
    """Is atom i, placed at x, that far from its images and all other atoms (of the average
    structure, and not on its own site)?"""
    metric, group = structure.cell.direct, structure.group
    images = np.array([op.R3 @ x + op.v[:3] for op in group.operations])

    def distances(y):
        away = images - y
        return np.linalg.norm((away - np.round(away)) @ metric, axis=1)

    own = distances(x)
    return (own[own > 1e-3] > shortest).all() and all(
        (distances(a.x) > shortest).all() for k, a in enumerate(structure.atoms) if k != i)


def settled(structure, x, shortest=1.4):
    """(x moved to the middle of its images that are too close, number of images in the cell)."""
    group, metric = structure.group, structure.cell.direct
    for _ in range(100):
        away = x - np.array([op.R3 @ x + op.v[:3] for op in group.operations])
        away -= np.round(away)
        far = np.linalg.norm(away @ metric, axis=1)
        x = x - away[far < shortest].mean(axis=0)
        if far[far < shortest].max() < 1e-6:
            break
    return x, len(far) / (far < 1e-4).sum()


def with_missing(structure, missing, rng):
    """The structure with atoms at random places for what is `missing` of the formula, or for as
    much of it as finds room."""
    atoms, left = list(structure.atoms), {k: float(n) for k, n in missing.items()}
    out, waves = structure, structure.atoms[0].disp
    for _ in range(300):
        name = next((k for k, n in left.items() if n > .5), None)
        if name is None:
            break
        x, count = settled(structure, rng.random(3))
        if count > left[name] + .01:
            continue
        number = 1 + sum(a.element == name for a in atoms)
        trial = Structure(structure.cell, structure.group, [
            *atoms, Atom(f"{name}{number}", name, x, 0.01, disp=np.zeros_like(waves))],
            structure.radiation, structure.wavelength)
        if apart(trial, len(atoms), x):
            out, atoms = trial, trial.atoms
            left[name] -= count
    return out


def merged(structure, tied=(), shortest=1.0):
    """(the structure with every atom that has come too close to its own images on the site between
    them and without waves, their numbers)."""
    atoms, moved = list(structure.atoms), []
    for i, a in enumerate(atoms):
        x, count = settled(structure, a.x, shortest)
        if i not in tied and count < structure.multiplicity(i) - .01:
            atoms[i] = Atom(a.label, a.element, x, float(a.U[0]), disp=np.zeros_like(a.disp))
            moved.append(i)
    if not moved:
        return structure, moved
    return Structure(structure.cell, structure.group, atoms, structure.radiation,
                     structure.wavelength), moved


def lacking(structure, missing, first):
    """What is still missing once the atoms from number `first` on are there."""
    left = {k: float(n) for k, n in missing.items()}
    for i, a in list(enumerate(structure.atoms))[first:]:
        left[a.element] -= structure.multiplicity(i)
    return {k: n for k, n in left.items() if n > .5}


def from_the_pattern(pattern, trials, pairs, light, rng, starts, keep=5, missing=None):
    """The best of `trials` fitted to the pattern, and with the atoms `light` at random places of
    their sites, those `missing` {element: number in the cell} at any place, and new waves:
    [(goodness of fit, B, structure, number of parameters)], the best first. All get a few cycles,
    and the best `keep` are then fitted to the end."""
    best, B0 = trials[0][2], trials[0][1]
    lengths, out = best.cell.lengths, []
    where = [[a.names.index(c) for c in "xyz"] for a in best.atoms]
    ties = {j: i for i, j in pairs}
    along = {i: best.site_projector(i)[np.ix_(where[i], where[i])] for i in light}
    begin = [(deepcopy(t[2]), t[1]) for t in trials]
    for _ in range(starts if light or missing else 0):
        trial = deepcopy(best)
        for i in light:
            for _ in range(200):
                x = best.atoms[i].x + along[i] @ (rng.random(3) - 0.5)
                if apart(trial, i, x):
                    break
            trial.atoms[i].x = x
        if missing:
            trial = with_missing(trial, missing, rng)
        for i, a in enumerate(trial.atoms):
            a.disp = rng.normal(size=a.disp.shape) * 0.12 / lengths
            if len(a.occ_mod):
                a.occ_mod = rng.normal(size=a.occ_mod.shape) * 0.2
            if i in ties:
                a.disp = trial.atoms[ties[i]].disp.copy()
                a.occ_mod = -trial.atoms[ties[i]].occ_mod
        trial.set(trial.get())
        begin.append((trial, B0))
    for trial, B in begin:
        out.append((*pattern.fit(trial, pairs, B, rounds=12), trial))
    out.sort(key=lambda t: t[0])
    out = [(*pattern.fit(trial, pairs, B, rounds=40), trial,
            np.linalg.matrix_rank(pattern.directions(trial, pairs))) for _, B, trial in out[:keep]]
    out.sort(key=lambda t: t[0])
    # two images on top of each other fit as well as one atom between them, or slightly better
    n, tied = pattern.peaks, {i for p in pairs for i in p}
    one, moved = merged(out[0][2], tied)
    if moved:
        fits = []
        for _ in range(4):
            trial = deepcopy(one)
            for i in moved:
                trial.atoms[i].disp = rng.normal(size=trial.atoms[i].disp.shape) * 0.05 / lengths
            trial.set(trial.get())
            fits.append((*pattern.fit(trial, pairs, out[0][1], rounds=40), trial,
                         np.linalg.matrix_rank(pattern.directions(trial, pairs))))
        fits.sort(key=lambda t: t[0])
        better = fits[0]
        if 2 * n * np.log(better[0] / out[0][0]) < (out[0][3] - better[3]) * np.log(n) + 2 * n * NEAR:
            out = fits
    return out


def solve_modulated(cell, contents, q, shared, radiation="xray", wavelength=None, Z=None,
                    name=None, tries=12, cycles=300, level=1.0, seed=0, harmonics=None, waves=None,
                    log=None, starts=4):
    """A `Solution` for the modulated phase of a powder; the arguments are those of `solve`."""
    rotations = [R[:3, :3] for R in lattice_rotations(cell, q)]
    laue = powder_groups(rotations)
    contents = formula(contents)
    kinds = likely_groups(cell, q, shared, rotations, name)
    if not kinds:
        raise ValueError(f"no superspace group with this q has the average group {name}" if name
                         else "no superspace group goes with this q")
    log = log or (lambda line: None)
    for _, n, some in kinds:
        log(f"{n} peaks are empty in " + ", ".join(dict.fromkeys(sg for sg, _ in some)))
    names = list(dict.fromkeys(sg for *_, some in kinds for sg, _ in some))
    models = {}
    found = solve(cell, None, None, contents, None, radiation, wavelength, Z, names, tries, cycles,
                  level, seed, log=log, shared=averaged(shared, cell, q), laue=laue, models=models)
    highest = int(abs(shared.H[:, 3:]).max())
    d = len(np.atleast_2d(q))
    orders = np.asarray(waves if waves is not None else np.eye(d, dtype=int)) if d > 1 else \
        np.arange(1, (harmonics or min(highest, 2)) + 1)[:, None]
    rng, ranked = np.random.default_rng(seed), []
    n = len(shared.fitted)
    electrons = {k: abs(complex(scattering_factor(k, 0.0, radiation))) for k in contents}

    def criterion(R, free, missing, z):
        """More parameters always fit better: Schwarz's criterion says by how much they have to."""
        lost = sum(electrons[k] * m for k, m in missing.items()) / \
            sum(electrons[k] * m * z for k, m in contents.items())
        return 2 * n * np.log(R * (1 + lost)) + free * np.log(n)
    order = sorted(models, key=lambda k: models[k][0] / models[k][3].order**0.4)[:6]
    for sg, z in order:
        _, atoms, missing, candidate, group = models[sg, z]
        plain = Structure(cell, group, atoms, radiation, wavelength)
        atoms, pairs = shared_sites(atoms, {k: n * z for k, n in contents.items()}, plain)
        average = Structure(cell, group, atoms, radiation, wavelength)
        for whole in superspace_groups([(op.R3.astype(int), op.v[:3])
                                        for op in group.operations], cell, q):
            gone = whole.absent(shared.H)
            if not any((gone == other.absent(shared.H)).all()
                       for *_, some in kinds for name, other in some if name == sg):
                continue
            if d > 1:
                whole = SuperspaceGroup(whole.operations, q, waves=orders)
            sums = Sums(cell, q, whole, shared)
            trials = with_waves(sums, whole, average, pairs, orders, rng, starts)
            R, free = trials[0][0], trials[0][3]
            for i, j in pairs:
                missing = {k: m for k, m in missing.items() if k != atoms[j].element}
            inner = "; ".join(str(op).rsplit(",", 1)[0] for op in generators(whole))
            log(f"with waves, average {sg}, {z:g} formula units ({inner}): the peaks disagree by "
                f"{R:.3f} with {free} parameters")
            ranked.append((criterion(R, free, missing, z), len(ranked), sums, trials, candidate, z,
                           missing, pairs, {}))
    ranked.sort(key=lambda t: t[:2])
    for k, (_, i, sums, trials, candidate, z, missing, pairs, _) in enumerate(ranked[:3]):
        if 2 * trials[0][0] < GOOD:
            continue
        fits = PowderTrials(sums, shared)            # crenels may be what is wrong
        other, steps, lost = discontinuous(
            fits.density(trials[0][2]), deepcopy(trials[0][2]), fits, len(orders),
            {name: m * z for name, m in contents.items()}, missing, log=log)
        if steps:
            R, B = sums.misfit(sums.compare(other, 0.0)[0]), 0.0
            free = np.linalg.matrix_rank(sums.directions(other, (), kept(other)))
            log(f"  with {', '.join(f'{name} as {v}' for name, v in steps.items())}: {R:.3f} "
                f"with {free} parameters")
            ranked[k] = (criterion(R, free, lost, z), i, sums, [(R, B, other, free)], candidate, z,
                         lost, pairs, steps)
    top = min(ranked, key=lambda t: t[:2])
    near = 1.05
    if shared.profile is not None and not top[-1]:
        # the peaks alone hardly tell the best few apart, but the pattern does: a few starts for
        # each, and more for those that are still in the running
        fitted, few = [], [t for t in ranked if not t[-1]][:3]
        for count in (tries, 4 * tries):
            for k, (_, i, sums, trials, candidate, z, missing, pairs, steps) in enumerate(few):
                if len(fitted) == len(few) and fitted[k][0] > min(t[0] for t in fitted) + 2 * n * NEAR:
                    continue
                atoms, tied = trials[0][2].atoms, {i for p in pairs for i in p}
                heavy = LIGHT * max(electrons[a.element] for a in atoms)
                light = [i for i, a in enumerate(atoms)
                         if electrons[a.element] < heavy and i not in tied]
                add = {k: m for k, m in missing.items() if electrons[k] < heavy}
                out = from_the_pattern(Pattern(cell, q, trials[0][2].group, shared), trials, pairs,
                                       light, rng, count, missing=add)
                if len(fitted) == len(few):
                    out = sorted([*out, *fitted[k][3]], key=lambda t: t[0])[:len(out)]
                lost = lacking(out[0][2], missing, len(atoms))
                line = (criterion(out[0][0], out[0][3], lost, z), i, sums, out, candidate, z,
                        lost, pairs, steps)
                fitted[k:k + 1] = [line]
                log(f"  {candidate.name}, {z:g} formula units, fitted to the pattern: goodness of "
                    "fit " + ", ".join(f"{t[0]:.3f}" for t in out) + (
                        " of the best starts, with " + ", ".join(
                            [atoms[i].label for i in light] + [f"{m:g} more {k}" for k, m in add.items()])
                        + " at random places" if light or add else ""))
        top, near = min(fitted, key=lambda t: t[:2]), 1.01
    _, _, sums, trials, candidate, z, missing, pairs, steps = top
    best, B, structure, _ = trials[0]
    for a in structure.atoms:
        a.U = np.array([np.clip(0.01 + B / EIGHT_PI2, 0.003, 0.1)])
    labels = [] if steps else [tuple(structure.atoms[i].label for i in pair) for pair in pairs]
    if shared.profile is not None:                   # tells more than the sums
        fits = PowderTrials(Pattern(cell, q, structure.group, shared), shared)
        if steps:
            structure = fits.fit(deepcopy(structure), True)[1] or structure
        else:
            structure, steps, missing = discontinuous(
                fits.density(structure), structure, fits, len(orders),
                {k: m * z for k, m in contents.items()}, missing, log=log)
    share = {a.label for a in structure.atoms if len(a.occ_mod)}     # and no crenels instead
    R = sums.misfit(sums.compare(structure, 0.0)[0])
    # the same structure from other starts is a sign that it is one
    again = 2 if steps else sum(t[0] < near * best for t in trials)
    doubt = "only one of the starts gave these waves" if again < 2 and starts > 1 else ""
    others = [models[k][3] for k in order if models[k][3] is not candidate]
    return Solution([candidate, *others], [], found.density, structure, R, missing, {}, int(z),
                    found.tested, doubt, [pair for pair in labels if set(pair) <= share],
                    steps)
