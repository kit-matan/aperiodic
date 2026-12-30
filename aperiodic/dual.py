"""Phases from atoms that are placed at random and then again and again at the highest maxima.

This is the recycling between real and reciprocal space of Miller et al., Science 259, 1430 (1993),
as in Sheldrick, Acta Cryst. A64, 112 (2008): the largest normalized amplitudes get the phases of
point atoms, their density is drawn, and its maxima, some of which are left out at random, are the
next atoms. It works in a given space group and finds small structures of light atoms from
amplitudes with errors that charge flipping does not survive.
"""
from __future__ import annotations

import numpy as np
import scipy.fft
from scipy.ndimage import maximum_filter

from .solve import Flipping, Index, empty_peaks, expanded, full_name, settings
from .symmetry import SuperspaceGroup

TWO_PI = 2 * np.pi


class DualSpace:
    """The amplitudes F of the reflections H, all equivalents and Friedel mates among them, of a
    crystal with the `group` (three-dimensional) and `count` atoms in the cell."""

    def __init__(self, cell, group, H, F, count, apart=1.0):
        self.cell, self.group = cell, group
        ops = group.operations
        self.R, self.v = np.array([op.R3 for op in ops]), np.array([op.v[:3] for op in ops])
        use = ~group.absent(np.pad(H, ((0, 0), (0, group.dimension - 3)))) & H.any(axis=1)
        H, F = np.asarray(H, int)[use], np.asarray(F, float)[use]
        # a reflection in a special plane is stronger on average
        fixed = (np.einsum("ni,oij->noj", H, self.R) == H[:, None]).all(axis=2).sum(axis=1)
        E = F / np.sqrt(fixed)
        E = E / Flipping.local_mean(E, cell.stol(H))
        # one of each set of equivalents, and where it is found again
        index, first = Index(H), np.arange(len(H))
        for R in self.R:
            for sign in (1, -1):
                there = index.of(sign * H @ R)
                first = np.minimum(first, np.where(there >= 0, there, len(H)))
        self.H, self.E = H[first == np.arange(len(H))], E[first == np.arange(len(H))]
        self.number = max(1, int(np.ceil(count / len(ops))))
        self.apart = apart
        # half a step between reflections of the highest order, and the operations fit the grid
        most = abs(H).max(axis=0)
        parts = [max((int(round(1 / t)) for t in self.v[:, k] % 1 if t > 1e-6), default=1)
                 for k in range(3)]
        self.shape = tuple(self._length(2.6 * m + 1, 12 if p > 1 else 2)
                           for m, p in zip(most, parts))
        # few phases, but good ones: with more than a third of them it finds nothing
        strong = np.argsort(-self.E, kind="stable")[:max(len(self.E) // 5, 30)]
        self.strong = np.sort(strong)
        # the equivalents of the strong ones on the grid: F(H R) = F(H) exp(-2 pi i H.v)
        K = np.concatenate([self.H[self.strong] @ R for R in self.R])
        phase = np.concatenate([np.exp(-1j * TWO_PI * self.H[self.strong] @ v) for v in self.v])
        source = np.tile(np.arange(len(self.strong)), len(self.R))
        size = np.array(self.shape)
        at = np.ravel_multi_index((K % size).T, self.shape)
        _, one = np.unique(at, return_index=True)
        self.at, self.source, self.phase = K[one] % size, source[one], phase[one]
        steps = np.ceil(apart / 2 / (cell.lengths / size)).astype(int)
        self.box = tuple(np.minimum(2 * steps + 1, size))

    @staticmethod
    def _length(least, multiple):
        n = int(np.ceil(least / multiple)) * multiple
        while scipy.fft.next_fast_len(n) != n:
            n += multiple
        return n

    def factors(self, x, H=None):
        """Of point atoms of the same weight at x and all their images."""
        H = self.H if H is None else H
        out = np.zeros(len(H), complex)
        for R, v in zip(self.R, self.v):
            out += np.exp(1j * TWO_PI * (H @ (x @ R.T + v).T)).sum(axis=1)
        return out

    def density(self, F):
        """From the factors of the strong reflections."""
        G = np.zeros(self.shape, complex)
        c = F[self.source] * self.phase
        # rho(x) = sum F exp(-2 pi i H.x), and the mate of each: twice the real part
        G[tuple(self.at.T)] = c
        return scipy.fft.fftn(G).real

    def maxima(self, rho, most):
        """The highest `most` maxima that are not images of each other, and their heights."""
        top = (rho == maximum_filter(rho, self.box, mode="wrap")) & (rho > 0)
        where = np.argwhere(top)
        height = rho[top]
        order = np.argsort(-height, kind="stable")[:4 * most * len(self.R)]
        where, height = where[order], height[order]
        size = np.array(self.shape)
        shift = np.zeros(where.shape)                # the top of a parabola through the neighbours
        for k in range(3):
            step = np.eye(3, dtype=int)[k]
            a, b = (rho[tuple(((where + s * step) % size).T)] for s in (-1, 1))
            bend = a + b - 2 * height
            shift[:, k] = np.clip(np.where(bend < 0, (a - b) / 2 / np.where(bend, bend, 1), 0),
                                  -.5, .5)
        x = (where + shift) / size
        taken, out = np.zeros((0, 3)), []
        for k, point in enumerate(x):
            d = taken - point
            d = (d - np.round(d)) @ self.cell.direct
            if len(d) and (d * d).sum(axis=1).min() < self.apart**2:
                continue
            images = point @ self.R.transpose(0, 2, 1) + self.v
            near = images - np.round(images - point)
            here = np.linalg.norm((near - point) @ self.cell.direct, axis=1) < self.apart / 2
            x[k] = near[here].mean(axis=0)
            taken = np.vstack([taken, x[k] @ self.R.transpose(0, 2, 1) + self.v])
            out.append(k)
            if len(out) == most:
                break
        return x[out], height[out]

    def agreement(self, x):
        """The correlation of the measured sizes with those of the atoms, over all reflections."""
        return float(np.corrcoef(abs(self.factors(x)), self.E)[0, 1])

    def run(self, rng, cycles=100, left_out=0.3):
        """(agreement, positions) of the best atoms from one random start."""
        x, best = rng.random((self.number, 3)), (-1.0, None)
        E = self.E[self.strong]
        for k in range(cycles):
            F = self.factors(x, self.H[self.strong])
            rho = self.density(E * np.exp(1j * np.angle(F)))
            x, _ = self.maxima(rho, self.number)
            if k % 5 == 4 or k == cycles - 1:
                now = self.agreement(x)
                if now > best[0]:
                    best = now, x
            if k < 0.85 * cycles and len(x) > 3:
                x = x[rng.random(len(x)) >= left_out]
        return best



def likely_groups(cell, H, I, laue, reach=7.0, error=0.1):
    """[(names of space groups, reflections they forbid)], the likeliest first, from what is
    absent among the reflections of a single crystal; `laue`: the groups of rotations that the
    intensities can have. `error`: that of an intensity, as a part of their mean, which allows for
    absent reflections that scattering more than once makes visible."""
    out = []
    for group in laue:
        every, mean = expanded(H, I, group)
        rotations = {R[:3, :3].tobytes() for R in group}
        # one of each set of equivalents
        index, first = Index(every), np.arange(len(every))
        for R in group:
            there = index.of(every @ R)
            first = np.minimum(first, np.where(there >= 0, there, len(every)))
        one = first == np.arange(len(every))
        h, I1, kinds = every[one][:, :3], mean[one], {}
        for name, rows, _, _ in settings():
            own = {R.tobytes() for R, _ in rows}
            if own | {(-np.frombuffer(R, int)).tobytes() for R in own} != rotations:
                continue
            gone = np.zeros(len(h), bool)
            for R, v in rows:
                turn = h @ v
                gone |= (h @ R == h).all(axis=1) & (abs(turn - np.round(turn)) > 1e-6)
            kinds.setdefault(gone.tobytes(), ((~gone).astype(int), []))[1].append(name)
        found = empty_peaks(I1, np.full(len(h), error * I1.mean()), cell.stol(h), kinds.values())
        out += [(evidence - found[0][0], group, n, names) for evidence, n, names in found
                if evidence > found[0][0] - reach]
    return [(names, n, group) for _, group, n, names in sorted(out, key=lambda t: -t[0])]


def solve_dual(cell, H, I, laue, count, rng, name=None, tries=60, log=None, enough=0.65):
    """(agreement, space group, its operations, reflections, factors with phases) of the best
    start, or None. `name`: the space group or groups; without it those that the absent
    reflections make likely are tried, `tries` starts in each. A start with an agreement of
    `enough` ends it, and one that stays below 0.4 is no solution."""
    rows = {n: r for n, r, *_ in settings()}
    if name:
        kinds = []
        for n in [name] if isinstance(name, str) else name:
            group = {(s * R).tobytes(): s * R for R, _ in rows[full_name(n)] for s in (1, -1)}
            kinds.append(([full_name(n)], 0, list(group.values())))
    else:
        kinds = likely_groups(cell, H, I, laue)
        if log:
            for some, n, _ in kinds:
                log(f"{n} reflections are absent in " + ", ".join(some[:8]) +
                    (f" and {len(some) - 8} more groups" if len(some) > 8 else ""))
    best = None
    for names, _, group in kinds:
        every, mean = expanded(H, I, group)
        for sg in names:
            place = SuperspaceGroup.from_symbol(sg)
            space = DualSpace(cell, place, every, np.sqrt(np.maximum(mean, 0)), count)
            values = []
            for _ in range(tries):
                value, x = space.run(rng)
                values.append(value)
                if best is None or value > best[0]:
                    best = value, sg, place, every, mean, space, x
                if value > enough:
                    break
            if log:
                log(f"{sg}: atoms placed at random agree to {max(values):.2f} after "
                    f"{len(values)} starts")
            if best[0] > enough:
                break
        if best and best[0] > enough:
            break
    if best is None or best[0] < 0.4:
        return None
    value, sg, place, every, mean, space, x = best
    F = np.sqrt(np.maximum(mean, 0)) * np.exp(1j * np.angle(space.factors(x, every)))
    return value, sg, place.operations, every, F
