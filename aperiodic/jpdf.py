"""Where the atoms spend their time: the joint probability density function (j.p.d.f.) of the
displacements, and the potential that would keep them there.

Unlike a Fourier map this is made of the refined parameters alone: the sum over all atoms of the
occupancy times the density of the displacements, harmonic or with the Gram-Charlier terms. Atoms
that share a place, or lie so close that their densities overlap, add up. In a modulated structure
position, displacements and occupancy are those at the phase t.

For one kind of atom that moves in a potential V(x), by itself and classically,
p(x) ~ exp(-V / kT), so that V(x) = -kT ln(p(x) / p_max) (the effective one-particle potential).
It is worth as much as the density: nothing where that is far below its maximum, and no potential at
all where the Gram-Charlier expansion turns negative.
"""
from __future__ import annotations

import numpy as np

from .anharmonic import density
from .commensurate import superstructure
from .geometry import _Vector, displacement, images, polynomials, across, translations, waves_at
from .structure import u_matrix

BOLTZMANN = 0.08617333                 # meV / K
REACH = 6.0                            # standard deviations to which a density is followed
FAINT = 1e-4                           # of the maximum: no potential is given below this


def fractional_covariance(atom, U, cell):
    """The covariance of the displacements in fractions of the cell."""
    if atom.isotropic:
        return U[0] * cell.reciprocal @ cell.reciprocal.T
    return u_matrix(U) * np.outer(cell.reciprocal_lengths, cell.reciprocal_lengths)


class Probability:
    """The density at the phase t of the atoms `labels` (all, if none are given), or with a
    `temperature` in K their one-particle potential in meV. It can be drawn and written like a
    Fourier map."""

    def __init__(self, structure, labels=None, t=0.0, temperature=None):
        if structure.subsystems:
            raise ValueError("a probability map of a composite crystal is not supported")
        if structure.group.commensurate:
            structure = superstructure(structure)
        self.structure, self.temperature = structure, temperature
        self.superspace = structure.group.modulated and any(a.modulated for a in structure.atoms)
        self.kind = "probability" if temperature is None else "potential"
        self.unit = "1/A^3" if temperature is None else "meV"
        if temperature is not None and not temperature > 0:
            raise ValueError("the temperature is in kelvin and above zero")
        known = [a.label for a in structure.atoms]
        for label in labels or ():
            if label not in known:
                raise ValueError(f"no atom '{label}' ({', '.join(known)})")
        self.labels = list(labels or known)
        self.t = np.zeros(structure.group.d) + t
        self.images = [m for m in images(structure)
                       if structure.atoms[m.atom].label in self.labels]
        self.top = None                          # density of the zero of the potential
        if temperature is not None:
            self.top = self.highest()

    def images_of(self, i):
        """The images of atom i, itself first."""
        return [m for m in images(self.structure) if m.atom == i]

    def _state(self, image, place):
        """Position, covariance (fractional) and occupancy of an image moved to `place`; None if
        the atom is not there at this t."""
        st, atom = self.structure, self.structure.atoms[image.atom]
        a, waves = _Vector(atom, image.p), st.group.combinations
        d = st.group.d
        x4 = st.q @ place + (self.t if d != 1 else self.t[0]) if d else 0.0
        u, there = displacement(atom, a, x4, waves)
        if not there:
            return None
        U = np.array(a.U, float)
        if len(atom.U_mod):
            U = U + (polynomials(a.U_mod, across(atom, a, np.asarray(x4))[0]) if atom.legendre
                     else waves_at(a.U_mod, x4, waves))
        occupancy = a.occ + (waves_at(np.reshape(a.occ_mod, (-1, 2, 1)), x4, waves)[0]
                             if len(atom.occ_mod) else 0.0)
        covariance = fractional_covariance(atom, U, st.cell)
        if np.linalg.eigvalsh(covariance)[0] <= 0:
            raise ValueError(f"{atom.label}: the displacement tensor is not positive definite, "
                             "so it has no density")
        return place + u, covariance, float(occupancy), a.anharmonic

    def at(self, X):
        """The density, or the potential, at the fractional coordinates X (n, 3)."""
        p = self.density(X)
        return p if self.temperature is None else self.potential(p)

    def potential(self, p):
        """Infinite where the density is nothing, or not a density."""
        out = np.full(np.shape(p), np.inf)
        some = p > FAINT * self.top
        out[some] = -BOLTZMANN * self.temperature * np.log(p[some] / self.top)
        return out

    def density(self, X):
        st, X = self.structure, np.atleast_2d(np.asarray(X, float))[:, :3]
        out = np.zeros(len(X))
        if not len(X):
            return out
        middle = (X.min(0) + X.max(0)) / 2
        size = np.linalg.norm((X - middle) @ st.cell.direct, axis=1).max()
        shifts = translations(st.cell, size + 3.0)
        for image in self.images:
            base = image.x + np.round(middle - image.x)
            away = np.linalg.norm((base + shifts - middle) @ st.cell.direct, axis=1)
            for shift in shifts[away < size + 3.0]:       # 3 A: a modulation and 6 sigma
                state = self._state(image, base + shift)
                if state is None:
                    continue
                x, covariance, occupancy, anharmonic = state
                L = np.linalg.cholesky(covariance)
                z = (X - x) @ np.linalg.inv(L).T
                r2 = (z**2).sum(1)
                near = r2 < REACH**2
                if not near.any():
                    continue
                bracket = density(z[near], covariance, anharmonic)[0]
                norm = (2 * np.pi) ** 1.5 * np.linalg.det(L) * st.cell.volume
                out[near] += occupancy / norm * bracket * np.exp(-0.5 * r2[near])
        return out

    def highest(self):
        """The largest density of all, found by climbing from the atoms and from around them."""
        from scipy.optimize import minimize
        starts, D = [], self.structure.cell.direct
        seen = set()
        for m in self.images:
            if m.atom in seen and not self.superspace:
                continue
            seen.add(m.atom)
            state = self._state(m, m.x)
            if state is None:
                continue
            L = np.linalg.cholesky(state[1])
            grid = np.stack(np.meshgrid(*[np.linspace(-2, 2, 7)] * 3), -1).reshape(-1, 3)
            points = state[0] + grid @ L.T
            starts.append(points[np.argmax(self.density(points))])
        if not starts:
            raise ValueError("none of these atoms exists at this t")
        values = self.density(np.array(starts))
        best = 0.0
        for k in np.argsort(-values)[:4]:
            r = minimize(lambda r, x0=starts[k]: -self.density(x0 + r @ np.linalg.inv(D))[0],
                         np.zeros(3), method="Nelder-Mead",
                         options={"xatol": 1e-4, "fatol": 1e-7 * values.max(),
                                  "initial_simplex": 0.03 * np.vstack([np.zeros(3), np.eye(3)])})
            best = max(best, -r.fun)
        return best

    # As a map -------------------------------------------------------------------------
    def section(self, origin, first, second, a, b):
        """The values at origin + a first + b second, as an array (len(a), len(b))."""
        X = (np.asarray(origin)[:3] + np.asarray(a)[:, None, None] * np.asarray(first)[:3]
             + np.asarray(b)[:, None] * np.asarray(second)[:3])
        return self.at(X.reshape(-1, 3)).reshape(X.shape[:2])

    def shape(self, step=None):
        """Points along each axis, `step` Angstrom apart at most (0.1 A)."""
        step = step or 0.1
        n = tuple(max(8, int(np.ceil(v / step))) for v in self.structure.cell.lengths)
        if np.prod(n, dtype=float) > 2e7:
            raise ValueError(f"the map would have {'x'.join(map(str, n))} points; "
                             "give a coarser --grid")
        return n

    def physical(self, shape, t=None):
        """One cell, with the faces at 1 repeated. Each atom is added only near its place."""
        if t is not None and abs(np.zeros(len(self.t)) + t - self.t).max(initial=0) > 1e-12:
            raise ValueError("the map was made for another t")
        st, n = self.structure, np.array(shape[:3])
        out = np.zeros(tuple(n + 1))
        for image in self.images:
            base = image.x - np.floor(image.x)
            for shift in np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3), -1).reshape(-1, 3):
                state = self._state(image, base + shift)
                if state is None:
                    continue
                x, covariance, occupancy, anharmonic = state
                size = REACH * np.sqrt(np.diag(covariance))
                low = np.maximum(np.ceil((x - size) * n), 0).astype(int)
                high = np.minimum(np.floor((x + size) * n), n).astype(int)
                if (low > high).any():
                    continue
                axes = [np.arange(i, j + 1) for i, j in zip(low, high)]
                X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3) / n
                L = np.linalg.cholesky(covariance)
                z = (X - x) @ np.linalg.inv(L).T
                norm = (2 * np.pi) ** 1.5 * np.linalg.det(L) * st.cell.volume
                r2 = (z**2).sum(1)
                value = occupancy / norm * np.exp(-0.5 * r2) * (r2 < REACH**2)
                if len(anharmonic):
                    value *= density(z, covariance, anharmonic)[0]
                out[np.ix_(*axes)] += value.reshape([len(a) for a in axes])
        if self.temperature is None:
            return out
        V = self.potential(out)                  # a file needs a number everywhere
        return np.where(np.isfinite(V), V, -BOLTZMANN * self.temperature * np.log(FAINT))

    def path(self, places, step=0.02):
        """The way in Angstrom through these places, by straight lines, the values along it, and
        where along the way each place is."""
        places = np.asarray(places, float)
        legs = np.linalg.norm(np.diff(places, axis=0) @ self.structure.cell.direct, axis=1)
        if not (legs > 1e-6).all():
            raise ValueError("two places of the path are the same")
        stops, s, X = np.r_[0, np.cumsum(legs)], [[0.0]], [places[:1]]
        for k, length in enumerate(legs):
            f = np.linspace(0, 1, max(2, int(np.ceil(length / step))) + 1)[1:]
            s.append(stops[k] + f * length)
            X.append(places[k] + f[:, None] * (places[k + 1] - places[k]))
        return np.concatenate(s), self.at(np.vstack(X)), stops
