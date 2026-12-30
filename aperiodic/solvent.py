"""The scattering of a disordered solvent, which no atoms describe.

`Solvent` is a list of structure factors that the model adds to those of its atoms: SHELXL's ABIN
with its .fab file, whose lines hold h k l A B.

`Search` finds them from the measured intensities, by the method of van der Sluis & Spek (1990),
Acta Cryst. A46, 194: the density that the atoms leave over is kept where there is room for a
solvent, and is zero elsewhere. Its transform improves the phases, and so on until it stays:

    F_total(H) = F_atoms(H) + F_solvent(H)
    rho(r) = 1/V sum_H (|Fo| exp(i phase of F_total) - F_atoms) exp(-2 pi i H.r) + F000/V
    F_solvent(H) = the integral over the voids of rho(r) exp(2 pi i H.r)

F000 of the solvent, which cannot be measured, follows from the mean of rho outside the voids, for
that is zero. A reflection that was not measured counts as calculated.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.fft

from .data import generate
from .fourier import without_dispersion
from .voids import Space


def _keys(H, base):
    return ((H[:, 0] + base) * (2 * base + 1) + H[:, 1] + base) * (2 * base + 1) + H[:, 2] + base


def _turns(group):
    """One operation for each rotation."""
    out = {}
    for op in group.operations:
        out.setdefault(tuple(op.R3.ravel()), op)
    return list(out.values())


class Solvent:
    """Structure factors to add to those of the atoms. `scale` multiplies them, and `U` adds the
    factor exp(-8 pi^2 U sin^2(theta)/lambda^2), as the two numbers of ABIN do. `inverted`: for the
    other hand of the crystal than the one that they were found with."""

    def __init__(self, structure, H, F, scale=1.0, U=0.0, inverted=False):
        group = structure.group
        if group.modulated or structure.subsystems:
            raise ValueError("solvent: the structure factors of a solvent are for ordinary "
                             "structures, without modulation")
        H, F = np.asarray(H, int)[:, :3], np.asarray(F, complex)
        self.cell, self.scale, self.U, self.listed = structure.cell, float(scale), float(U), H
        F = F.conj() if inverted else F
        if not len(H):
            raise ValueError("solvent: no structure factors")
        # what is listed itself goes before what follows by symmetry, and this before the
        # opposites, which are alike for a real density
        K, C = [H], [F]
        for op in _turns(group):
            K.append(H @ op.R3), C.append(F * np.exp(-2j * np.pi * (H @ op.v[:3])))
        K, C = np.vstack(K), np.concatenate(C)
        K, C = np.vstack([K, -K]), np.r_[C, C.conj()]
        self.base = int(abs(K).max())
        self.keys, first = np.unique(_keys(K, self.base), return_index=True)
        self.F = C[first]

    @classmethod
    def read(cls, structure, path, scale=1.0, U=0.0, inverted=False):
        path, rows = Path(path), []
        if not path.is_file():
            raise ValueError(f"solvent: there is no file {path}")
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            words = line.split()
            if not words:
                continue
            try:
                row = [float(w) for w in words[:5]]
                if len(row) < 5 or any(v % 1 for v in row[:3]):
                    break
            except ValueError:
                break
            if not any(row[:3]):
                break                                # the end; PLATON's report may follow
            rows.append(row)
        if not rows:
            raise ValueError(f"solvent: {path} has no lines 'h k l A B'")
        rows = np.array(rows)
        if not np.isfinite(rows).all():
            raise ValueError(f"solvent: {path} has numbers that are not finite")
        return cls(structure, rows[:, :3], rows[:, 3] + 1j * rows[:, 4], scale, U,
                   inverted)

    def has(self, H):
        """Which of the reflections are listed, or their equivalents."""
        inside = (abs(H[:, :3]) <= self.base).all(axis=1)
        key = _keys(np.where(inside[:, None], H[:, :3], 0), self.base)
        at = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        return inside & (self.keys[at] == key), at

    def at(self, H):
        """The structure factors; 0 where nothing is listed."""
        there, at = self.has(H)
        F = np.where(there, self.F[at], 0) * self.scale
        return F * np.exp(-8 * np.pi**2 * self.U * self.cell.stol(H[:, :3]) ** 2) if self.U else F

    @staticmethod
    def write(path, H, F, note=""):
        with open(path, "w", encoding="utf-8") as fh:
            for h, f in zip(np.asarray(H).tolist(), np.asarray(F).tolist()):
                fh.write(f"{h[0]:d} {h[1]:d} {h[2]:d} {f.real:.4f} {f.imag:.4f}\n")
            fh.write("0 0 0 0.0 0.0\n")
            if note:
                fh.write("".join(f"# {line}\n" for line in note.splitlines()))


def unlisted(structure, H):
    """A sentence if the structure factors of the solvent do not reach to all of the reflections."""
    if structure.solvent is None:
        return None
    n = int((~structure.solvent.has(np.asarray(H))[0]).sum())
    return n and (f"the solvent has no structure factor for {n} of the {len(H)} reflections, and "
                  "adds nothing to them: `solvent` finds new ones")


def rescale(r, Ic):
    """Brings the scale of a refinement up to date, and returns the factor. The amplitudes all
    count alike: with the weights of the refinement a few weak reflections, to which the solvent
    matters most, would pull the scale down before it is found."""
    better = float(np.sqrt(np.maximum(r.data.I, 0) * np.maximum(Ic, 0)).sum() / Ic.sum())
    r.extra["scale"] *= better
    return better


class Search:
    """The solvent in the voids of a crystal, from a `Refinement` of the atoms."""

    def __init__(self, r, probe=1.2, step=0.2, radii=None, smallest=20.0):
        st = self.structure = r.structure
        self.r = r
        if st.group.modulated or st.subsystems:
            raise ValueError("the solvent is sought in ordinary structures, without modulation")
        if st.magnetic:
            raise ValueError("the solvent is sought from nuclear or X-ray reflections: leave out "
                             "the magnetic moments")
        self.stol = float(st.cell.stol(r.data.H[:, :3]).max())
        # the solvent matters to the reflections of the data and no further
        step = min(step, 1 / (2 * self.stol) / 2.5)
        space = Space(st, step, radii)
        self.radii, self.shape = space.radii, space.shape
        self.cavities, label = space.cavities(probe)
        self.cavities, self.of = self._large(space, label, smallest)
        if not self.cavities:
            raise ValueError(f"there is no void of {smallest:g} A^3 for a ball of radius {probe:g} "
                             "A: nothing to find a solvent in; --smallest and --probe set other "
                             "limits")
        self.H = generate(st, self.stol * (1 + 1e-9))[:, :3]
        self.phases, images = [], []
        for op in _turns(st.group):              # F(H) = exp(2 pi i H.v) F(H R)
            images.append(self.H @ op.R3)
            self.phases.append(np.exp(2j * np.pi * (self.H @ op.v[:3])))
        self.phases, self.images = np.array(self.phases), np.array(images)
        base = self.base = int(abs(self.images).max())
        n, m = self.images.shape[:2]
        keys = _keys(self.images.reshape(-1, 3), base)
        self.keys, first = np.unique(keys, return_index=True)
        self.which, self.turn = first % m, first // m
        self.F = np.zeros(m, complex)
        self.density = None
        self.measured = np.zeros(m, bool)

    def _large(self, space, label, smallest):
        """(the voids of at least this volume, a copy of `label` with the number of each kind
        of them): a void and its images have the same number."""
        kept, of = [], np.zeros(label.shape, int)
        group = self.structure.group
        for c in self.cavities:
            if c.volume < smallest:
                continue
            kept.append(c)
            for op in group.operations:
                at = np.round((op.R3 @ c.centre + op.v[:3]) * self.shape).astype(int) % self.shape
                if label[tuple(at)]:
                    of[label == label[tuple(at)]] = len(kept)
        return kept, of

    def _mine(self, H):
        """(which of the unique reflections, the factor from its F to that of H, whether to take the
        complex conjugate)."""
        key = _keys(H, self.base)
        at = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        flip = self.keys[at] != key
        opposite = _keys(-H, self.base)
        other = np.minimum(np.searchsorted(self.keys, opposite), len(self.keys) - 1)
        at = np.where(flip, other, at)
        good = self.keys[at] == np.where(flip, opposite, key)
        which = self.which[at]
        return good, which, self.phases[self.turn[at], which].conj(), flip

    def cycles(self, most=60, tolerance=1e-3):
        """Goes on until the solvent stays the same; returns the number of cycles. The scale of
        the refinement goes along."""
        st, r = self.structure, self.r
        before, st.solvent = st.solvent, None
        try:
            parts = []
            for _, share, rows, h in r.domains():
                h = h[:, :3]
                good, which, turn, flip = self._mine(h)
                parts.append((share, rows[good], which[good], turn[good], flip[good],
                              st.structure_factors(h[good])[0], without_dispersion(st, h[good])))
            for cycle in range(1, most + 1):
                st.solvent = Solvent(st, self.H, self.F) if self.F.any() else None
                Ic = r.calculate()[0]
                Ic = Ic * rescale(r, Ic) ** 2
                new = self._solvent(self._left_over(parts, Ic))
                change = np.sqrt((abs(new - self.F) ** 2).sum() / max((abs(new) ** 2).sum(), 1e-30))
                self.F = new
                if change < tolerance:
                    break
            st.solvent = Solvent(st, self.H, self.F)
            return cycle
        except BaseException:
            st.solvent = before
            raise

    def _left_over(self, parts, Ic):
        """|Fo| with the phases of the whole model, without the atoms, for each unique
        reflection."""
        total, weight = np.zeros(len(self.H), complex), np.zeros(len(self.H))
        for share, rows, which, turn, flip, Fa, F0 in parts:
            S = self.F[which] * turn
            S = np.where(flip, S.conj(), S)
            seen, I = Ic[rows], np.maximum(self.r.data.I[rows], 0)
            F2 = abs(Fa + S) ** 2
            ratio = np.sqrt(np.divide(I, seen, out=np.zeros(len(I)), where=seen > 0))
            value = (ratio * (F0 + S) - F0)
            # weak reflections, whose differences are mostly noise, move the solvent less
            value = S + seen**2 / (seen**2 + 4 * self.r.data.sigma[rows] ** 2) * (value - S)
            value = np.where(flip, value.conj(), value) * turn.conj()
            # by the part of the spot that is of this domain
            w = share * np.divide(F2, seen, out=np.zeros(len(I)), where=seen > 0)
            total += np.bincount(which, w * value.real, len(self.H)) \
                + 1j * np.bincount(which, w * value.imag, len(self.H))
            weight += np.bincount(which, w, len(self.H))
        self.measured = weight > 0
        return np.divide(total, weight, out=self.F.copy(), where=weight > 0)

    def _solvent(self, left):
        """The structure factors of what `left` has in the voids."""
        shape, V = self.shape, self.structure.cell.volume
        box = np.zeros(shape, complex)
        for image, phase in zip(self.images, self.phases):
            value = left * phase.conj()              # both signs are written, some of them twice
            box[tuple((image % shape).T)] = value
            box[tuple((-image % shape).T)] = value.conj()
        rho = scipy.fft.fftn(box, workers=-1).real / V
        inside = self.of > 0
        rho -= rho[~inside].mean()
        self.density = rho
        full = scipy.fft.ifftn(np.where(inside, rho, 0), workers=-1) * V
        # the points of the grid need not go over into each other
        return np.mean([phase * full[tuple((image % shape).T)]
                        for image, phase in zip(self.images, self.phases)], axis=0)

    def found(self):
        """For each kind of void, the scattering in one of them at H = 0: electrons, or fm, or A."""
        unit = self.structure.cell.volume / self.of.size
        return [float(self.density[self.of == k].sum() * unit / c.alike)
                for k, c in enumerate(self.cavities, 1)]
