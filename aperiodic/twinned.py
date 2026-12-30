"""A structure from the intensities of a twin.

A spot of a twin is the sum of what its domains scatter there. Where enough spots belong to one domain
alone, or two spots hold the same two reflections in other shares, the intensities of one domain
follow from the spots by least squares, and the crystal can be solved as one without twins. The
atoms then say what the shares of the domains really are, and with these it is done again.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .single import solve_crystal
from .solve import (Shared, diffraction_groups, disagreement, divide, lattice_rotations,
                    twin_symmetry)
from .symmetry import SuperspaceGroup

CLOSER = 0.005           # a change of the fractions for which the spots are divided anew
PASSES = 6               # how often at most
RIGHT = 0.25             # how far atoms that are surely right can be from the spots
CERTAIN = 0.14           # and atoms after which no twin is looked for that they do not show
LEAST = 0.04             # the smallest second domain that rough atoms can show
BETTER = 0.88            # and how much better they must fit with it
EQUAL = 0.45             # a second domain that is as large as the first, for all that is known
HIDING = 0.10            # and one large enough to keep the atoms from being found


def with_fractions(shared, fractions):
    """The same spots with other fractions of the domains."""
    share = np.r_[1 - sum(fractions), fractions]
    return replace(shared, weight=share[shared.domain - 1], fractions=list(fractions))


def divided(shared, sigma, group, cell, rounds=2):
    """(H, I, sigma) of the reflections of one domain, each of which stands for its equivalents
    under the rotations `group`, and the number of the one in each row of `shared`. What the
    spots leave open comes out near the mean intensity at that angle."""
    from scipy.optimize import lsq_linear
    from scipy.sparse import diags, vstack
    H, names = shared.names(group)
    A = shared.rows(names)
    shells = np.array_split(np.argsort(cell.stol(H[:, :3])), int(np.clip(len(H) // 30, 1, 20)))
    sigma = np.maximum(sigma, 1e-3 * max(shared.I.mean(), 1e-30))
    weighted = diags(1 / sigma) @ A
    I, mean = divide(A, shared.I, np.full(len(H), shared.I.mean()), 50), np.empty(len(H))
    for _ in range(rounds):
        for k in shells:
            mean[k] = max(I[k].mean(), 1e-6 * shared.I.max(), 1e-30)
        I = lsq_linear(vstack([weighted, diags(1 / mean)]).tocsr(),
                       np.r_[shared.I / sigma, np.ones(len(H))], (0, np.inf)).x
    known = np.asarray(weighted.multiply(weighted).sum(axis=0)).ravel()
    return H[:, :3], I, 1 / np.sqrt(known + mean**-2.0), names


def fractions_from(I, shared, sigma):
    """The fractions of the domains after the first, if a crystal without twins has the
    intensities I for the rows of `shared`."""
    from scipy.optimize import nnls
    parts = np.array([np.bincount(shared.spot, I * (shared.domain == k + 1), len(shared.I))
                      for k in range(len(shared.fractions) + 1)]).T
    # a rough model is wrong by a part of the intensity, whatever the esd
    w = 1 / np.hypot(sigma, 0.1 * shared.I + 0.01 * max(shared.I.mean(), 1e-30))
    share = nnls(parts * w[:, None], shared.I * w)[0]
    return [float(v) for v in share[1:] / max(share.sum(), 1e-30)]


def solve_twin(cell, shared, contents, laue, sigma, radiation="xray", wavelength=None, Z=None,
               name=None, tries=12, cycles=300, level=1.0, seed=0, log=None,
               known=None):
    """The `Solution` for the spots `shared` of a twin, with the fractions that its atoms ask for,
    and how far these are from the spots, as `disagreement` has it. `known`: a structure to
    start from; the rest as in `solve`."""
    say = log or (lambda text: None)
    best = None
    for _ in range(PASSES):
        H, I, esd, _ = divided(shared, sigma, laue[0], cell)
        # by the law of the twin intensities can look alike that are not
        solution = solve_crystal(cell, H, I, contents, laue[:1], radiation, wavelength, Z, name,
                                 tries, cycles, level, seed, log, esd, laue[0], known)
        full = np.pad(shared.H[:, :3], ((0, 0), (0, 1)))
        Fc = solution.structure.structure_factors(full)[0]
        solution.fractions = fractions_from(abs(Fc)**2, shared, sigma)
        new = with_fractions(shared, solution.fractions)
        R = disagreement(solution.structure, new.H, np.sqrt(new.I), new)
        say("fractions with these atoms: " + ", ".join(
            f"{f:.3f}" for f in (1 - sum(solution.fractions), *solution.fractions))
            + f"; they disagree with the spots by {R:.2f}")
        if best is None or R < best[1]:
            best = solution, R
        change = max(abs(a - b) for a, b in zip(new.fractions, shared.fractions))
        if change < CLOSER or solution.doubt:
            break
        shared, known = new, solution.structure
    return best


def possible_laws(cell, laue, most=8):
    """One rotation for each way in which domains can lie on the same lattice, though their
    intensities differ: those of the lattice that are not in the Laue group `laue`."""
    inside, laws = {R[:3, :3].tobytes() for R in laue}, []
    for R in lattice_rotations(cell):
        R = R[:3, :3]
        if np.linalg.det(R) > 0 and R.tobytes() not in inside:
            laws.append(R)
            inside |= {(S[:3, :3] @ R).tobytes() for S in laue}
    return laws[:most]


def unnoticed(cell, data, contents, solution, **rest):
    """What is better than a `solution` that was found without a thought of twins:
    (solution, law, R with it, R before), or None. Atoms that are right show the second domain by
    themselves; if there are none, the spots are divided by every law that the lattice allows."""
    rotations = [R[:3, :3] for R in lattice_rotations(cell)]
    laue, _ = diffraction_groups(np.asarray(data.H, int)[:, :3], data.I, rotations)
    say, found = rest.get("log") or (lambda text: None), []
    group = solution.structure.group if solution else SuperspaceGroup(["x1,x2,x3"], None)
    before = np.inf
    # not from the group of the solution, which a large second domain makes too high
    laws = possible_laws(cell, laue[0])
    inside = {R[:3, :3].tobytes() for R in group.laue_rotations(True)}
    for law in laws if solution else []:
        shared = Shared.twin(data, [law], [0.0], group)
        Fc = solution.structure.structure_factors(np.pad(shared.H[:, :3], ((0, 0), (0, 1))))[0]
        f = fractions_from(abs(Fc)**2, shared, data.sigma)
        before = disagreement(solution.structure, shared.H, np.sqrt(shared.I), shared)
        R = disagreement(solution.structure, shared.H, np.sqrt(shared.I), with_fractions(shared, f))
        if LEAST < f[0] < 1 - LEAST and R < BETTER * before:
            found.append((R, f, law))
    if found:
        R, f, law = min(found, key=lambda t: t[0])
        say("the atoms fit better if the crystal is a twin")
        new, now = solve_twin(cell, Shared.twin(data, [law], f, group), contents, laue[:1],
                              data.sigma, known=solution.structure, **rest)
        return (new, law, now, before) if now < before else None
    if solution and before < CERTAIN:
        return None
    for law in laws:
        groups, f = twin_symmetry(data, [law], [0.3], group, [R[:3, :3] for R in laue[0]])
        # equal halves of a twin and a symmetry of the atoms look alike: then it is the symmetry
        if f[0] < HIDING or f[0] > EQUAL and law.tobytes() in inside:
            continue
        say(f"as a twin with a second domain of {f[0]:.2f} at most:")
        try:
            new, now = solve_twin(cell, Shared.twin(data, [law], f, group), contents, groups,
                                  data.sigma, **rest)
        except ValueError:
            continue
        gain = (len(new.structure.group) / len(group)) ** 0.45 if solution else 1
        if now < RIGHT and now < BETTER * before * min(gain, 1):
            found.append((now, new, law))
    if not found:
        return None
    now, new, law = min(found, key=lambda t: t[0])
    return new, law, now, before
