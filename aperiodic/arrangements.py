"""Magnetic arrangements as they are, apart from how a project writes them: are two the same, and
what kind of order is one?

Two arrangements count as the same if one becomes the other by an operation of the structure
before it ordered (another domain), by the reversal of all moments or by a shift of the phase of
a wave: diffraction of unpolarised neutrons cannot tell those apart. All moments of a cell are
compared as the waves F of m = Re sum F exp(2 pi i n.x4), in Bohr magnetons along fixed axes.
"""
from __future__ import annotations

from itertools import product

import numpy as np

ALIKE = 0.98                 # of 1: the rest is the mean square difference over that of the moments


class Arrangement:
    def __init__(self, structure, parent=None, supercell=None, rotations=None):
        """`parent`: operations before the order, `supercell`: rows, the axes of `structure` in
        its cell, `rotations`: only operations with one of these."""
        st, group = structure, structure.group
        self.cell, self.group = st.cell, group
        self.unit = st.cell.direct / st.cell.lengths[:, None]
        n = max((len(a.moment_mod) for a in st.atoms), default=0)
        self.waves = np.vstack([np.zeros((1, group.d), int), group.harmonics(n)]) if n else \
            np.zeros((1, group.d), int)
        places, F, self.own = [], [], []
        for i, atom in enumerate(st.atoms):
            if not atom.magnetic:
                continue
            f = np.zeros((len(self.waves), 3), complex)
            f[0] = atom.moment @ self.unit
            for k, (s, c) in enumerate(atom.moment_mod, 1):
                f[k] = (c - 1j * s) @ self.unit
            self.own.append((atom.label, f))
            for op in group.operations:
                x, g = self._moved(atom.x, f, op.R, op.v, op.time)
                if not places or self._find(np.array(places), x) is None:
                    places.append(x)
                    F.append(g)
        self.x, self.F = np.array(places), np.array(F)
        self.turns = self._turns(parent or (), supercell, rotations)

    def _moved(self, x, f, R, v, time):
        """The place and the waves of an atom after an operation of superspace."""
        L, d = self.cell.direct.T, self.group.d
        turn = L @ R[:3, :3] @ np.linalg.inv(L) * np.linalg.det(R[:3, :3]) * time
        out = np.zeros_like(f)
        if self.group.modulated:
            shift, back = v[3:3 + d] + R[3:, :3] @ x, np.linalg.inv(R[3:, 3:])
        for k, w in enumerate(self.waves):
            if not w.any():
                out[0] = turn @ f[0]
                continue
            to = np.round(w @ back).astype(int)
            for s in (1, -1):
                hit = np.flatnonzero((self.waves == s * to).all(axis=1))
                if len(hit):
                    phase = np.exp(-2j * np.pi * (to @ shift))
                    out[hit[0]] = turn @ (f[k] * phase if s > 0 else np.conj(f[k] * phase))
                    break
            else:
                if abs(f[k]).max() > 1e-9:
                    raise ValueError("a wave without the one that symmetry makes of it")
        return (R[:3, :3] @ x + v[:3]) % 1.0, out

    def _find(self, places, x):
        d = places - x
        d = np.linalg.norm((d - np.round(d)) @ self.cell.direct, axis=1)
        return int(d.argmin()) if d.min() < 0.05 else None

    def _turns(self, parent, supercell, rotations):
        """What the operations of the parent do: (R, v) of superspace, in the axes used here."""
        M = np.eye(3) if supercell is None else np.asarray(supercell, float)
        to, d, out = np.linalg.inv(M).T, self.group.d, {}
        reach = range(int(abs(M).sum(axis=0).max()) + 1) if abs(np.linalg.det(M)) > 1.01 else (0,)
        allowed = None if rotations is None else {np.round(R).astype(int).tobytes()
                                                  for R in rotations}
        for op in parent:
            if allowed is not None and op.R3.astype(int).tobytes() not in allowed:
                continue
            T = to @ op.R3 @ M.T
            if abs(T - np.round(T)).max() > 1e-6:
                continue
            T = np.round(T).astype(int)
            R = np.eye(3 + d, dtype=int)
            R[:3, :3] = T
            if self.group.modulated:
                part = self._phases(T)
                if part is None:
                    continue
                R[3:, :3], R[3:, 3:] = part
            for n in product(reach, repeat=3):
                v = np.zeros(3 + d)
                v[:3] = (to @ (op.v[:3] + n)) % 1.0
                v[:3][v[:3] > 1 - 1e-6] = 0
                out.setdefault((R.tobytes(), tuple(np.round(v, 4))), (R, v))
        return list(out.values()) or [(np.eye(3 + d, dtype=int), np.zeros(3 + d))]

    def _phases(self, T):
        q, H, E = self.group.vectors, [], []
        for row in q @ T:
            for e in sorted(product((-1, 0, 1), repeat=len(q)), key=lambda e: abs(np.array(e)).sum()):
                h = row - np.array(e) @ q
                if any(e) and abs(h - np.round(h)).max() < 2e-4:
                    H.append(np.round(h).astype(int))
                    E.append(e)
                    break
            else:
                return None
        return (np.array(H), np.array(E)) if abs(np.linalg.det(E)) > .5 else None

    def same_lattice(self, other):
        return (self.x.shape == other.x.shape and self.waves.shape[1] == other.waves.shape[1]
                and np.allclose(self.cell.direct, other.cell.direct, atol=1e-3)
                and (not self.group.modulated
                     or np.allclose(self.group.vectors, other.group.vectors, atol=1e-4)))

    def likeness(self, other):
        """1 for the same arrangement, 0 if they have nothing in common."""
        if not self.same_lattice(other):
            return 0.0
        n = min(len(self.waves), len(other.waves))
        size = ((abs(self.F) ** 2)[:, 0].sum() + (abs(self.F) ** 2)[:, 1:].sum() / 2
                + (abs(other.F) ** 2)[:, 0].sum() + (abs(other.F) ** 2)[:, 1:].sum() / 2)
        if not size or (self.waves[:n] != other.waves[:n]).any():
            return 0.0
        best, half = 0.0, np.where(self.waves[:n].any(axis=1), .5, 1.0)
        for R, v in self.turns:
            Z = np.zeros(n, complex)
            for x, f in zip(self.x, self.F):
                x, f = self._moved(x, f, R, v, 1)
                j = self._find(other.x, x)
                if j is None:
                    break
                Z += (np.conj(f[:n]) * other.F[j][:n]).sum(axis=1)
            else:
                best = max(best, self._shifted(Z * half, self.waves[:n]))
        return float(2 * best / size)

    @staticmethod
    def _shifted(Z, waves):
        """The largest |sum of Re Z exp(2 pi i waves.t)| over the phases t."""
        d = waves.shape[1]
        if not d or not waves.any():
            return abs(Z.real.sum())
        n, centre, width = {1: 48, 2: 24}.get(d, 12), np.zeros((1, d)), 1.0
        for _ in range(5):
            t = np.concatenate([c + width * (np.array(list(product(range(n), repeat=d))) / n - .5)
                                for c in centre])
            value = abs((Z * np.exp(2j * np.pi * t @ waves.T)).real.sum(axis=1))
            centre, width, n = t[[value.argmax()]], 4 * width / n, 9
        return float(value.max())

    # -- in words ----------------------------------------------------------

    def _along(self, v):
        """A direction by its parts along a, b and c, for a person."""
        part = v @ np.linalg.inv(self.unit)
        part = part / abs(part).max()
        part = part * np.sign(part[np.argmax(abs(part) > .05)])
        return "(" + " ".join(f"{p + 0:.2f}".rstrip("0").rstrip(".").replace("-0.00", "0") or "0"
                              for p in np.where(abs(part) < .005, 0, part)) + ")"

    def shapes(self):
        """Of each atom: its label, the root mean square moment, and how the moment moves."""
        out = []
        for label, f in self.own:
            rms = np.sqrt((abs(f[0]) ** 2).sum() + (abs(f[1:]) ** 2).sum() / 2)
            words = []
            if np.linalg.norm(f[0]) > .02 * rms:
                words.append(("mean " if len(f) > 1 else "")
                             + f"{np.linalg.norm(f[0]):.2f} along {self._along(f[0].real)}")
            for w, g in zip(self.waves[1:], f[1:]):
                if np.linalg.norm(g) < .02 * rms:
                    continue
                long, axes = np.linalg.svd(np.array([g.real, g.imag]))[1:]
                name = "" if len(f) == 2 else "wave " + ",".join(map(str, w)) + ": "
                if long[1] < .1 * long[0]:
                    words.append(name + f"amplitude {long[0]:.2f} on a line along "
                                 + self._along(axes[0]))
                elif long[1] > .9 * long[0]:
                    words.append(name + f"amplitude {long.mean():.2f} on a circle across "
                                 + self._along(axes[2]))
                else:
                    words.append(name + f"amplitudes {long[0]:.2f} along {self._along(axes[0])} and "
                                 f"{long[1]:.2f} along {self._along(axes[1])}")
            out.append((label, float(rms), "; ".join(words)))
        return out

    def kind(self):
        """Of all moments of the crystal together."""
        v = self.F.reshape(-1, 3)
        long = np.linalg.svd(np.concatenate([v.real, v.imag]))[1]
        axes = np.linalg.svd(np.concatenate([v.real, v.imag]))[2]
        if not long[0]:
            return "no moment"
        if long[1] < .1 * long[0]:
            return "collinear along " + self._along(axes[0])
        if long[2] < .1 * long[0]:
            return "coplanar, across " + self._along(axes[2])
        return "not coplanar"
