"""Where molecules of known shape lie in the cell of a powder: a search in direct space.

Each start puts the molecules anywhere, turned and folded at random, and least squares moves them to
the next minimum: first against the peaks of low resolution, whose minima are wide, then the
best of them against all. What is fitted are the sums of peaks that the pattern shows, with how
they go together (`solve.Profile`), so peaks that overlap need not be divided."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os

import numpy as np

from .cell import Cell
from .rigid import fold, hinges
from .scattering import scattering_factor

TURN, SHIFT = 0.5, 0.7           # the longest step: of an angle in radians, of a place in Angstrom
MOST_U = 0.3


@dataclass
class Molecule:
    """A piece that keeps its shape, but for the bonds about which it can turn."""
    elements: list
    X: np.ndarray                                    # Cartesian, in Angstrom
    hinges: list = field(default_factory=list)
    name: str = ""

    @classmethod
    def make(cls, elements, X, torsions=(), name=""):
        """`torsions`: the bonds that can turn, as pairs of atoms counted from 0."""
        X = np.asarray(X, float)
        return cls(list(elements), X - X.mean(axis=0),
                   hinges(X, elements, torsions, name or "molecule") if torsions else [], name)

    @property
    def turns(self):
        return 3 if len(self.elements) > 1 else 0

    def __len__(self):                               # how many numbers place it
        return 3 + self.turns + len(self.hinges)


def turning(elements, X):
    """The bonds that move atoms other than hydrogen when they turn, as pairs of atoms."""
    heavy = np.array([e not in ("H", "D") for e in elements])
    try:
        found = hinges(np.asarray(X, float), elements, "all")
    except ValueError:                               # none can turn
        return []
    return [(h.ends[1], h.ends[2]) for h in found
            if heavy[h.side].any() and heavy[np.setdiff1d(np.arange(len(X)),
                                                          [*h.side, h.ends[1], h.ends[2]])].any()]


def rotations(w):
    """The rotation matrices of the vectors w (many, 3): about them, by their lengths."""
    angle = np.linalg.norm(w, axis=1)
    k = w / np.maximum(angle, 1e-12)[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K -= K.transpose(0, 2, 1)
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * K @ K


@dataclass
class Places:
    """Many trials at once: of each molecule the centres, rotations and angles of its bonds, and
    one displacement factor for each trial."""
    centre: list
    turn: list
    angles: list
    U: np.ndarray

    def __getitem__(self, k):
        return Places(*([a[k] for a in part] for part in (self.centre, self.turn, self.angles)),
                      self.U[k])

    @staticmethod
    def joined(parts):
        return Places(*([np.concatenate(a) for a in zip(*(getattr(p, name) for p in parts))]
                        for name in ("centre", "turn", "angles")),
                      np.concatenate([p.U for p in parts]))

    def put(self, k, other, j):
        for mine, its in ((self.centre, other.centre), (self.turn, other.turn),
                          (self.angles, other.angles)):
            for a, b in zip(mine, its):
                a[k] = b[j]
        self.U[k] = other.U[j]


class Search:
    """The molecules in a cell with a space group, against the sums of `shared`, those of the peaks
    of a powder."""

    def __init__(self, structure, shared, molecules, U=0.04):
        self.cell, group = structure.cell, structure.group
        if group.modulated:
            raise ValueError("molecules are placed in structures without modulation")
        self.molecules, self.U = molecules, float(U)
        n = shared.profile.factor.shape[1]
        rotations_ = list({np.asarray(sign * op.R3, int).tobytes(): sign * np.asarray(op.R3, int)
                           for op in group.operations for sign in (1, -1)}.values())
        every, number, A = shared.sets(rotations_)
        A = A.tocsr()[:n]
        H = every[[int(np.flatnonzero(number == k)[0]) for k in range(A.shape[1])]][:, :3]
        full = np.pad(H, ((0, 0), (0, group.dimension - 3)))
        # what the group forbids has no intensity, whatever the extraction gave it
        use = np.flatnonzero(~group.absent(full) & (np.asarray(A.sum(axis=0)).ravel() > 0))
        H, self.A = H[use], A[:, use].toarray()
        self.s2 = self.cell.stol(H) ** 2
        back = np.linalg.inv(self.cell.direct)
        operations = {}
        for op in group.operations:                  # one of each rotation: the others are centring
            operations.setdefault(np.asarray(op.R3).tobytes(), op)
        self.G = np.stack([H @ op.R3 @ back.T for op in operations.values()], axis=1)
        self.phase = np.stack([np.exp(2j * np.pi * (H @ op.v[:3])) for op in operations.values()],
                              axis=1)
        self.f = [np.array([np.asarray(scattering_factor(
            e, np.sqrt(self.s2), structure.radiation, structure.wavelength)) for e in m.elements])
                  for m in molecules]
        # how far each sum reaches: the d of its first reflection
        lowest = np.where(self.A > 0, self.s2, np.inf).min(axis=1)
        self.shown = np.flatnonzero(np.isfinite(lowest))
        self.s2_of = lowest
        self.profile = shared.profile
        self.parameters = sum(len(m) for m in molecules)
        self.all = self.level(len(self.shown))

    def level(self, count):
        """(factor, target, reflections) for the `count` sums of the lowest resolution: what the
        pattern says of them whatever the others are."""
        order = self.shown[np.argsort(-self.s2_of[self.shown], kind="stable")]
        rest = np.setdiff1d(np.arange(len(self.s2_of)), order)
        high, low = np.r_[rest, order[:len(order) - count]], order[len(order) - count:]
        Q, R = np.linalg.qr(self.profile.factor[:, np.r_[high, low]])
        block, target = R[len(high):, len(high):], (Q.T @ self.profile.target)[len(high):]
        rows = np.flatnonzero(self.A[low].any(axis=0))
        return block @ self.A[np.ix_(low, rows)], target, rows

    def resolution(self, level):
        return float(1 / (2 * np.sqrt(self.s2[level[2]].max())))

    # What a trial gives ----------------------------------------------------------------------
    def random(self, rng, n):
        out = [], [], []
        for m in self.molecules:
            out[0].append(rng.random((n, 3)) @ self.cell.direct)
            q = rng.standard_normal((n, 4))
            q /= np.linalg.norm(q, axis=1)[:, None]
            angle = 2 * np.arccos(np.clip(q[:, 0], -1, 1))
            axis = q[:, 1:] / np.maximum(np.linalg.norm(q[:, 1:], axis=1), 1e-12)[:, None]
            out[1].append(rotations(axis * angle[:, None]))
            out[2].append(rng.random((n, len(m.hinges))) * 2 * np.pi)
        return Places(*out, np.full(n, self.U))

    def atoms(self, places, i):
        """Cartesian coordinates (trials, atoms, 3) of molecule i."""
        m = self.molecules[i]
        X = fold(m.X, m.hinges, places.angles[i])
        X = X - X.mean(axis=1, keepdims=True)
        return X @ places.turn[i].transpose(0, 2, 1) + places.centre[i][:, None]

    def _slopes(self, places, i, X):
        """d(coordinates) / d(numbers) of molecule i: (trials, atoms, 3, numbers)."""
        m = self.molecules[i]
        r = X - places.centre[i][:, None]
        out = [np.broadcast_to(e, r.shape) for e in np.eye(3)]
        if m.turns:
            out += [np.cross(e, r) for e in np.eye(3)]
        for h in m.hinges:
            a, b = X[:, h.ends[1]], X[:, h.ends[2]]
            axis = (b - a) / np.linalg.norm(b - a, axis=1)[:, None]
            d = np.zeros_like(X)
            d[:, h.side] = np.cross(axis[:, None], X[:, h.side] - a[:, None])
            out.append(d - d.mean(axis=1, keepdims=True))
        return np.stack(out, axis=-1)

    def residual(self, places, level, slopes=False, U=False):
        """The weighted differences with the best scale, (trials, sums), and their derivatives."""
        factor, target, rows = level
        G, phase = self.G[rows], self.phase[rows]
        F, dF = 0, []
        for i in range(len(self.molecules)):
            X, f = self.atoms(places, i), self.f[i][:, rows]
            wave = np.exp(2j * np.pi * np.tensordot(X, G, axes=(2, 2))) * phase
            F = F + np.einsum("am,kamg->km", f, wave, optimize=True)
            if slopes:
                D = self._slopes(places, i, X)
                along = np.einsum("kamg,mgc->kamc", wave, 2j * np.pi * G, optimize=True)
                along *= f[None, :, :, None]
                n, a, m, _ = along.shape
                along = along.transpose(0, 2, 1, 3).reshape(n, m, 3 * a)
                dF.append(along @ D.reshape(n, 3 * a, -1))
        damp = np.exp(-16 * np.pi**2 * places.U[:, None] * self.s2[rows])
        I = abs(F) ** 2 * damp
        S = I @ factor.T
        size = np.maximum((S * S).sum(axis=1), 1e-30)
        c = np.maximum(S @ target, 0) / size
        r = target - c[:, None] * S
        if not slopes:
            return r, None
        dF = np.concatenate(dF, axis=2)
        dI = 2 * (F.conj()[:, :, None] * dF).real * damp[:, :, None]
        dI = np.concatenate([dI, (U * -16 * np.pi**2 * self.s2[rows] * I)[:, :, None]], axis=2)
        J = np.einsum("nm,kmp->knp", factor, dI, optimize=True) * c[:, None, None]
        # the scale follows: only what is across S counts
        J -= S[:, :, None] * np.einsum("kn,knp->kp", S, J)[:, None] / size[:, None, None]
        return r, J

    # Minima ----------------------------------------------------------------------------------
    def moved(self, places, step):
        centre, turn, angles, k = [], [], [], 0
        for i, m in enumerate(self.molecules):
            centre.append(places.centre[i] + step[:, k:k + 3])
            k += 3
            turn.append(rotations(step[:, k:k + 3]) @ places.turn[i] if m.turns
                        else places.turn[i])
            k += m.turns
            angles.append(places.angles[i] + step[:, k:k + len(m.hinges)])
            k += len(m.hinges)
        return Places(centre, turn, angles, np.clip(places.U + step[:, k], 0.0, MOST_U))

    def _limits(self):
        out = []
        for m in self.molecules:
            out += [SHIFT] * 3 + [TURN] * (m.turns + len(m.hinges))
        return np.array(out + [0.03])

    def descend(self, places, level, cycles=40, U=False, tolerance=1e-4):
        """(the trials at the minima that they lead to, chi^2 there), by Levenberg's and
        Marquardt's way, each trial for itself."""
        places = places[np.arange(len(places.U))]
        limits = self._limits()
        r, J = self.residual(places, level, True, U)
        chi2 = (r * r).sum(axis=1)
        damping, going = np.full(len(chi2), 1e-2), np.arange(len(chi2))
        for _ in range(cycles):
            N = np.einsum("knp,knq->kpq", J, J, optimize=True)
            g = np.einsum("knp,kn->kp", J, r)
            size = np.einsum("kpp->kp", N)
            floor = 1e-6 * size.max(axis=1, keepdims=True) + 1e-30
            N = N + np.eye(N.shape[1]) * (damping[going, None] * size + floor)[:, None]
            step = np.linalg.solve(N, g[:, :, None])[:, :, 0]
            step /= np.maximum(1, (abs(step) / limits).max(axis=1))[:, None]
            trial = self.moved(places[going], step)
            new, _ = self.residual(trial, level)
            value = (new * new).sum(axis=1)
            better = value < chi2[going]
            done = np.where(better, chi2[going] - value < tolerance * chi2[going],
                            damping[going] > 1e4)
            places.put(going[better], trial, np.flatnonzero(better))
            chi2[going[better]] = value[better]
            damping[going] = np.where(better, damping[going] / 5, damping[going] * 5)
            r, J = r[~done], J[~done]
            again = np.flatnonzero(better[~done])
            going = going[~done]
            if not len(going):
                break
            if len(again):
                r[again], J[again] = self.residual(places[going[again]], level, True, U)
        return places, chi2

    def misfit(self, chi2, level=None):
        """The weighted R value that goes with chi^2."""
        target = (level or self.all)[1]
        return np.sqrt(np.asarray(chi2) / (target @ target))

    def run(self, tries=2000, seed=0, log=None, batch=48, enough=3):
        """The places found, best first, as (R value, how often it was found, the fractional
        coordinates of the atoms of each molecule, U). Starts are made until the best was found
        `enough` times, at most `tries`."""
        coarse = self.level(min(max(4 * self.parameters, 30), len(self.shown)))
        if log:
            log(f"{self.parameters} numbers to find; {len(self.all[1])} peaks to "
                f"{self.resolution(self.all):.2f} A, first the {len(coarse[1])} to "
                f"{self.resolution(coarse):.2f} A")
        workers = min(os.cpu_count() or 1, 8)
        seeds = np.random.SeedSequence(seed).spawn(max(1, int(np.ceil(tries / batch))))
        found, made = [], 0

        def one(s):
            rng = np.random.default_rng(s)
            places, value = self.descend(self.random(rng, batch), coarse)
            best = np.argsort(value)[:max(batch // 4, 1)]
            return self.descend(places[best], self.all, U=True)

        with ThreadPoolExecutor(workers) as pool:
            for k in range(0, len(seeds), workers):
                results = list(pool.map(one, seeds[k:k + workers]))
                made += batch * len(results)
                found += [(float(c), p[[j]]) for p, chi2 in results for j, c in enumerate(chi2)]
                found.sort(key=lambda t: t[0])
                # the same minimum ends at the same chi^2
                same = sum(c < found[0][0] * 1.01 for c, _ in found)
                if log:
                    log(f"{made} starts: R {self.misfit(found[0][0]):.3f}, found {same} "
                        f"time{'s' if same > 1 else ''}")
                if same >= enough:
                    break
        out = []
        for c, p in found:
            if out and c < out[-1][3] * 1.01:
                out[-1][1] += 1
            else:
                out.append([float(self.misfit(c)), 1, p, c])
        return [(R, n, self.fractional(p), float(p.U[0])) for R, n, p, _ in out]

    def fractional(self, places):
        """Fractional coordinates of the atoms of each molecule of a single trial, the centre of
        each inside the cell."""
        out = []
        for i in range(len(self.molecules)):
            x = self.atoms(places, i)[0] @ np.linalg.inv(self.cell.direct)
            out.append(x - np.floor(x.mean(axis=0)))
        return out


def placed(block, molecules, X, U):
    """The phase `block` with atoms for the molecules at X, held as rigid bodies whose bonds can
    turn."""
    direct = Cell(*block["cell"]).direct
    count, atoms, bodies = {}, [], []
    for m, x in zip(molecules, X):
        names = []
        for e, v in zip(m.elements, x):
            count[e] = count.get(e, 0) + 1
            names.append(f"{e}{count[e]}")
            atoms.append({"label": names[-1], "element": e, "x": [round(float(c), 6) for c in v],
                          "U": round(float(U), 5)})
        if m.turns:
            bodies.append({"atoms": names, "shape": np.round((x - x.mean(axis=0)) @ direct, 5).tolist(), "U": "one",
                           **({"torsions": [[names[h.ends[1]], names[h.ends[2]]]
                                            for h in m.hinges]} if m.hinges else {})})
    out = {k: v for k, v in block.items() if k not in ("lebail", "atoms", "rigid")}
    return {**out, "atoms": atoms, **({"rigid": bodies} if bodies else {})}


def contacts(cell, group, elements, X, most=3):
    """The shortest distances between different molecules, or a molecule and its images: (distance,
    the two atoms as (molecule, atom)). `X`: fractional coordinates of the atoms of each one."""
    names = [(i, j) for i, x in enumerate(X) for j in range(len(x))]
    x = np.vstack(X)
    owner = np.array([i for i, _ in names])
    heavy = np.array([elements[i][j] not in ("H", "D") for i, j in names])
    out = []
    steps = np.array(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")).reshape(3, -1).T
    for op in group.operations:
        image = x @ np.asarray(op.R3).T + op.v[:3]
        itself = (np.asarray(op.R3) == np.eye(3)).all() and not np.any(op.v[:3])
        for i in range(len(X)):
            for k in range(i, len(X)):
                a, b = np.flatnonzero((owner == i) & heavy), np.flatnonzero((owner == k) & heavy)
                away = np.round(image[b].mean(axis=0) - x[a].mean(axis=0))
                for t in steps - away:
                    if itself and i == k and not t.any():
                        continue
                    d = np.linalg.norm((image[b][None] + t - x[a][:, None]) @ cell.direct, axis=2)
                    p, q = np.unravel_index(d.argmin(), d.shape)
                    out.append((float(d[p, q]), names[a[p]], names[b[q]]))
    out.sort()
    kept = []
    for d, p, q in out:
        if not any(abs(d - e) < 1e-4 and {p, q} == {r, s} for e, r, s in kept):
            kept.append((d, p, q))
        if len(kept) == most:
            break
    return kept
