"""Fourier, difference and Patterson maps, in three dimensions and in superspace.

    rho(x1, x2, x3, x4 ...) = 1/V sum_H F(H) exp(-2 pi i H.x)

with H running over main reflections and satellites. The density at r in physical space is that
of x4 = q.r + t, so every section of a modulated crystal is a plane of this function.

Coefficients. F0 is the model's structure factor without anomalous dispersion, which is what a
real density has. With the measured |Fo| and the calculated |Fc| (which has the dispersion):

    calculated   F0
    difference   (|Fo| - |Fc|) F0/|F0|
    observed     F0 + (|Fo| - |Fc|) F0/|F0|
    patterson    |Fo|^2, no phases
    deformation  F0 - that of the same model with spherical atoms in place of multipoles

|Fo| is the nuclear (or electronic) amplitude of one domain on the absolute scale. Extinction is
removed, and what a spot has from twin domains, from magnetic scattering or, in a powder, from
overlapping peaks is shared out in the proportions of the model: |Fo| = |Fc| sqrt(Io/Ic).
Units: e/A^3 for X-rays, fm/A^3 for neutrons, 1/A^2 for electrons.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .commensurate import superstructure, supercell_indices
from .geometry import displacement, element, images, translations
from .kernels import wave_sums

KINDS = ("difference", "observed", "calculated", "patterson", "deformation")
UNITS = {"xray": "e/A^3", "neutron": "fm/A^3", "electron": "1/A^2"}
APART = 0.5                          # Angstrom: closer maxima are listed as one peak
MAX_POINTS = 3e8


@dataclass
class Amplitudes:
    """|Fo| and |Fc| of single-domain reflections on the absolute scale; `weight` says how much
    each row counts among rows of the same or an equivalent reflection. `sigma` is the uncertainty
    of |Fo|, `trust` Ic^2/(Ic^2 + 4 sigma^2)."""
    H: np.ndarray
    Fo: np.ndarray
    Fc: np.ndarray
    weight: np.ndarray
    sigma: np.ndarray | None = None
    trust: np.ndarray | None = None

    def calmed(self):
        """With the differences of weak reflections, which are mostly noise, made smaller. SHELXL's
        maps come out nearly like this."""
        return Amplitudes(self.H, self.Fc + self.trust * (self.Fo - self.Fc), self.Fc, self.weight)


def crystal_amplitudes(r):
    """From a single-crystal `Refinement`."""
    st, data = r.structure, r.data
    total = r.calculate()[0]
    H, Fo, Fc, W, S, T = [], [], [], [], [], []
    for _, share, rows, h in r.domains():
        keep = total[rows] > 0
        rows, h = rows[keep], h[keep]
        if share <= 0 or not len(rows):
            continue
        F = abs(st.structure_factors(h)[0])
        H.append(h), Fc.append(F)
        T.append(total[rows] ** 2 / (total[rows] ** 2 + 4 * data.sigma[rows] ** 2))
        Fo.append(F * np.sqrt(np.maximum(data.I[rows], 0) / total[rows]))
        W.append(share * F**2 / total[rows])             # the part of the spot it stands for
        # d|Fo|/dI, where a weak intensity counts as one of its own uncertainty
        S.append(F * data.sigma[rows] / 2 / np.sqrt(
            np.maximum(data.I[rows], data.sigma[rows]) * total[rows]) / np.maximum(W[-1], 1e-9))
    H, Fo, Fc, W, S, T = (np.concatenate(v) for v in (H, Fo, Fc, W, S, T))
    keep = W > 0
    return Amplitudes(H[keep], Fo[keep], Fc[keep], W[keep], S[keep], T[keep])


def powder_amplitudes(r, i, phase, yc=None):
    """From pattern i of a `PowderRefinement`: overlapping peaks are shared out as calculated."""
    if r.patterns[i].signed:
        raise ValueError("a map needs a powder pattern; for a crystal use its own project")
    if phase.lebail:
        raise ValueError(f"phase {phase.name} has no atoms to give the phases of a map")
    t = r.reflection_table(i, phase, yc)
    r._illuminate(r.patterns[i], phase)
    Fc = abs(phase.structure.structure_factors(t["H"])[0])
    ratio = np.divide(np.maximum(t["Io"], 0), t["Ic"], out=np.zeros(len(Fc)), where=t["Ic"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = Fc / 2 * t["sigma"] / np.sqrt(np.maximum(t["Io"], t["sigma"]) * t["Ic"])
    return Amplitudes(t["H"], Fc * np.sqrt(ratio), Fc, np.ones(len(Fc)), sigma)


def without_dispersion(structure, H, spherical=False, only=None):
    """Structure factors that belong to a real density, of all atoms or `only` those with these
    numbers; `spherical` leaves out the multipoles and the calculated densities."""
    kept = [(a.dispersion, a.multipole, a.hirshfeld) for a in structure.atoms]
    structure.absorbs = False
    try:
        if structure.radiation == "xray":
            for a in structure.atoms:
                a.dispersion = (0.0, 0.0)
                if spherical:
                    a.multipole = a.hirshfeld = None
        return structure.structure_factors(H, only=only)[0]
    finally:
        structure.absorbs = True
        for a, d in zip(structure.atoms, kept):
            a.dispersion, a.multipole, a.hirshfeld = d


class Map:
    """A density given by its Fourier coefficients. That of a commensurate structure is of the
    ordinary structure in its supercell, which `structure` then is."""

    def __init__(self, structure, amplitudes, kind="difference", stol=None):
        if kind not in KINDS:
            raise ValueError(f"unknown map '{kind}' ({', '.join(KINDS)})")
        if kind == "deformation" and not any(
                a.multipole or a.hirshfeld for a in structure.atoms):
            raise ValueError("a deformation map needs atoms with multipoles or calculated densities")
        self.structure, self.kind = structure, kind
        self.unit = UNITS[structure.radiation]
        if kind == "patterson":
            self.unit = {"xray": "e^2/A^3", "neutron": "fm^2/A^3", "electron": "1/A"}[
                structure.radiation]
        A = amplitudes
        if structure.group.commensurate:             # a map of the supercell
            A = Amplitudes(supercell_indices(structure, A.H), A.Fo * structure.group.period,
                           A.Fc * structure.group.period, A.weight)
            self.structure = structure = superstructure(structure)
        s = structure.cell.stol(structure.group.scattering(A.H))
        use = (s > 1e-9) & ~structure.group.absent(A.H)
        if stol:
            use &= s <= stol
        if not use.any():
            raise ValueError("no reflections for the map")
        H, w = A.H[use], A.weight[use]
        self.stol = float(s[use].max())
        F0 = without_dispersion(structure, H)
        size = abs(F0)
        if kind == "deformation":
            F0 = F0 - without_dispersion(structure, H, spherical=True)
        unit = np.divide(F0, size, out=np.zeros_like(F0), where=size > 1e-9)
        change = (A.Fo - A.Fc)[use]
        c = {"calculated": F0, "deformation": F0, "difference": change * unit, "observed": F0 + change * unit,
             "patterson": A.Fo[use] ** 2 + 0j}[kind]
        self.H, self.c, self.weight = self._expand(H, c, w)
        if kind != "difference":
            zero = np.zeros((1, structure.group.dimension), int)
            F000 = without_dispersion(structure, zero)[0].real
            if kind == "deformation":
                F000 -= without_dispersion(structure, zero, spherical=True)[0].real
            self.H = np.vstack([np.zeros((1, structure.group.dimension), int), self.H])
            self.c = np.r_[F000 ** (2 if kind == "patterson" else 1), self.c]
            self.weight = np.r_[1.0, self.weight]
        self.c = self.c / structure.cell.volume
        self.superspace = bool(self.H[:, 3:].any())

    def _expand(self, H, c, w):
        """All symmetry-equivalent coefficients, averaged; one of each Friedel pair, counted
        twice."""
        rotations = {}
        for op in self.structure.group.operations:
            rotations.setdefault(tuple(op.R.ravel()), op)
        K, C = [], []
        for op in rotations.values():
            image = H @ op.R
            # F(H) = exp(2 pi i H.v) F(H R)
            value = c if self.kind == "patterson" else c * np.exp(-2j * np.pi * (H @ op.v))
            K.append(image), C.append(value)
        K, C, W = np.vstack(K), np.concatenate(C), np.tile(w, len(rotations))
        base = 2 * int(abs(K).max()) + 3
        key = K @ np.array([base**k for k in range(K.shape[1])][::-1], dtype=np.int64)
        flip = key < 0
        K[flip], C[flip] = -K[flip], C[flip].conj()
        _, first, inverse = np.unique(abs(key), return_index=True, return_inverse=True)
        total = np.bincount(inverse, W)
        mean = (np.bincount(inverse, W * C.real) + 1j * np.bincount(inverse, W * C.imag)) / total
        return K[first], mean, np.full(len(first), 2.0)

    @property
    def rms(self):
        """Root mean square of the map about its mean."""
        rest = self.H.any(axis=1)
        return float(np.sqrt((self.weight * abs(self.c) ** 2)[rest].sum()))

    # Values ---------------------------------------------------------------------------
    def at(self, X, derivatives=False):
        """The density at points X (n, 3 or all of superspace); with `derivatives` also gradient and Hessian."""
        X = self._full(X)
        c = self.weight * self.c
        return wave_sums(self.H, c, X, slopes=True) if derivatives else wave_sums(self.H, c, X)[:, 0].real

    def _full(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return np.pad(X, ((0, 0), (0, self.H.shape[1] - X.shape[1])))

    def section(self, origin, first, second, a, b):
        """The density at origin + a first + b second, as an array (len(a), len(b))."""
        origin, first, second = (self._full(v)[0] for v in (origin, first, second))
        A = np.exp(-2j * np.pi * np.outer(a, self.H @ first))
        B = np.exp(-2j * np.pi * np.outer(b, self.H @ second))
        fixed = self.weight * self.c * np.exp(-2j * np.pi * (self.H @ origin))
        return ((A * fixed) @ B.T).real

    def shape(self, step=None):
        """Points along each axis, `step` Angstrom apart at most; without it, a third of the
        resolution, 1/(2 sin(theta)/lambda)."""
        from scipy.fft import next_fast_len
        step = step or 1 / (2 * self.stol) / 3
        need = np.maximum(np.ceil(self.structure.cell.lengths / step).astype(int),
                          2 * abs(self.H[:, :3]).max(axis=0) + 1)
        n = [next_fast_len(int(k), real=True) for k in need]
        if self.superspace:
            n += [max(16, 8 * int(k)) for k in abs(self.H[:, 3:]).max(axis=0)]
        if np.prod(n, dtype=float) > MAX_POINTS:
            raise ValueError(f"the map would have {'x'.join(map(str, n))} points; "
                             "give a coarser --grid or a lower --stol")
        return tuple(n)

    def grid(self, shape):
        """The density over one cell; axis 0 is x1, and x4 ... follow if there are satellites."""
        import scipy.fft
        dim = len(shape)
        H = self.H[:, :dim]
        keep = (2 * abs(H) < np.array(shape)).all(axis=1)
        if not keep.all():
            raise ValueError(f"a grid of {'x'.join(map(str, shape))} points is too coarse for "
                             "the reflections")
        half = np.zeros((*shape[:-1], shape[-1] // 2 + 1), complex)
        # irfftn sums a_k exp(+2 pi i k.x) over both signs of k
        for sign, value in ((1, self.c.conj()), (-1, self.c)):
            K = sign * H
            inside = K[:, -1] >= 0
            half[tuple((K[inside] % np.array(shape)).T)] = value[inside]
        return scipy.fft.irfftn(half, shape, overwrite_x=True) * np.prod(shape, dtype=float)

    def physical(self, shape, t=0.0):
        """The density of one cell of physical space at the phase t of the modulation (one for each
        modulation vector), with the faces at 1 repeated."""
        axes = [np.arange(n + 1) / n for n in shape[:3]]
        out = np.zeros(tuple(n + 1 for n in shape[:3]))
        q = self.structure.group.vectors
        t = np.zeros(len(q)) + t
        import scipy.fft
        for m in np.unique(self.H[:, 3:], axis=0):
            part = (self.H[:, 3:] == m).all(axis=1)
            phase = m @ t + sum(np.ix_(*axes)[k] * (m @ q)[k] for k in range(3))
            box = np.zeros(tuple(shape[:3]), complex)
            box[tuple((self.H[part, :3] % np.array(shape[:3])).T)] = (self.weight * self.c)[part]
            box = np.pad(scipy.fft.fftn(box, overwrite_x=True), [(0, 1)] * 3, mode="wrap")
            out += (box * np.exp(-2j * np.pi * phase)).real if m.any() else box.real
        return out

    # Peaks ----------------------------------------------------------------------------
    def peaks(self, n=20, shape=None, sign=1, density=None):
        """The n highest maxima (or, with sign -1, deepest minima) that are not equivalent.

        Each is a dictionary: x (with x4 last if there are satellites), height, sigma (height
        over the rms of the map), and the nearest atom with its distance.
        """
        from scipy.ndimage import maximum_filter
        shape = shape or self.shape()
        rho = sign * (self.grid(shape) if density is None else density)
        top = (rho == maximum_filter(rho, size=3, mode="wrap")) & (rho > self.rms)
        where = np.argwhere(top)
        where = where[np.argsort(-rho[top], kind="stable")]
        out = []
        rms, frames, taken = self.rms, self.structure.frames, [np.zeros((0, 3))] * len(self.structure.frames)
        home = {a.label: a.subsystem - 1 for a in self.structure.atoms}
        atoms = None if self.kind == "patterson" else Surroundings(self.structure)
        for start in range(0, len(where), 4 * n):
            X = self._climb(where[start:start + 4 * n] / np.array(shape), shape, sign)
            height = sign * self.at(X)
            for k in np.argsort(-height, kind="stable"):
                x = X[k].copy()
                x -= np.floor(x + 1e-6)
                near = atoms.nearest(x) if atoms else (None, None)
                # an atom is one place in its own subsystem, and a whole row in the others
                f = home.get(near[0], 0)
                place = (X[k] if frames[f].common else frames[f].W @ X[k])[:3]
                D = frames[f].cell.direct
                d = taken[f] - place
                d = np.linalg.norm((d - np.round(d)) @ D, axis=1)
                if (d < APART).any() or (self.kind == "patterson" and np.linalg.norm(
                        (place - np.round(place)) @ D) < APART):
                    continue
                turned = [op.R3 @ place + (0 if self.kind == "patterson" else op.v[:3])
                          for op in frames[f].group.operations]
                if self.kind == "patterson":
                    turned += [-x for x in turned]
                taken[f] = np.vstack([taken[f], turned])
                out.append({"x": x if self.superspace else x[:3], "height": sign * height[k],
                            "sigma": height[k] / rms, "atom": near[0], "distance": near[1]})
            if len(out) >= n:
                break
        return sorted(out, key=lambda p: -abs(p["height"]))[:n]

    def _climb(self, X, shape, sign):
        """From grid points to the maxima, by Newton steps of at most one grid spacing."""
        X = self._full(X).copy()
        dim = len(shape)
        limit = 1 / np.array(shape)
        for _ in range(8):
            _, g, h = self.at(X, True)
            g, h = sign * g[:, :dim], sign * h[:, :dim, :dim]
            value, vector = np.linalg.eigh(h)
            # along a direction that does not curve downwards there is no maximum to go to
            size = np.where(value < -1e-3 * abs(value).max(axis=1, keepdims=True), value, -np.inf)
            step = -np.einsum("nab,nb,ncb,nc->na", vector, 1 / size, vector, g)
            step = np.clip(step, -limit, limit)
            X[:, :dim] += step
            if abs(step).max() < 1e-7:
                break
        return X


class Surroundings:
    """The atoms around a point of superspace."""

    def __init__(self, structure):
        self.structure = structure
        self.images = images(structure)
        self.x = np.array([m.x for m in self.images]).reshape(-1, 3)
        self.t = translations(structure.cell, 0.0)

    def nearest(self, x):
        """(label, distance) of the nearest atom at the phase t of the point."""
        best = (None, np.inf)
        for label, r, _ in self.within(x, 4.0):
            d = np.linalg.norm(r)
            if d < best[1]:
                best = (label, float(d))
        return best if best[0] else (None, None)

    def _phase(self, x):
        """x4 of a point, or all of x4, x5 ... if there are several; zero if it has none."""
        d = self.structure.group.d
        rest = np.append(x[3:], np.zeros(d))[:d]
        return rest if d > 1 else rest[0]

    def within(self, x, reach):
        """[(label, Cartesian vector from the point, position)] of the atoms closer than
        `reach` in the physical space that contains the point."""
        st = self.structure
        x = np.asarray(x, float)
        t = self._phase(x) - st.q @ x[:3]
        if st.subsystems:
            return self._within_composite(x[:3], t, reach)
        d = self.x - x[:3]
        out = []
        shifts = translations(st.cell, reach) if reach > 4 else self.t
        base = np.round(d)
        away = np.linalg.norm((d - base)[:, None] @ st.cell.direct
                              + shifts[None] @ st.cell.direct, axis=2)
        for m, s in np.argwhere(away < reach + 1.0):          # + the size of a modulation
            image = self.images[m]
            place = image.x - base[m] + shifts[s]
            u, there = displacement(st.atoms[image.atom], image.p, st.q @ place + t,
                                    st.group.combinations)
            r = (place + u - x[:3]) @ st.cell.direct
            if there and np.linalg.norm(r) < reach:
                out.append((st.atoms[image.atom].label, r, place + u))
        return out


    def _within_composite(self, x, t, reach):
        """The same for a point x of physical space at the phase t of the common q."""
        st, out = self.structure, []
        point = x @ st.cell.direct
        for image in self.images:
            atom = st.atoms[image.atom]
            frame = st.frame(atom)
            # where the point is in the superspace of the subsystem
            here = point @ frame.cell.reciprocal.T + frame.moved(t)
            place = image.x + np.round(here - image.x) + translations(frame.cell, reach)
            u, there = displacement(atom, image.p, frame.internal(place, t),
                                    st.group.combinations)
            r = (place + u - here) @ frame.cell.direct
            for k in np.flatnonzero(there & (np.linalg.norm(r, axis=1) < reach)):
                out.append((atom.label, r[k], (point + r[k]) @ st.cell.reciprocal.T))
        return out


# Files ------------------------------------------------------------------------------------
def write_map(path, density_map, shape, t=0.0):
    """Physical space, one cell: .xsf (VESTA, XCrySDen) or .ccp4/.map (PyMOL, Coot, Chimera)."""
    suffix = str(path).rsplit(".", 1)[-1].lower()
    if suffix not in ("xsf", "ccp4", "map"):
        raise ValueError(f"{path}: a map is written as .xsf, .ccp4 or .map")
    rho = density_map.physical(shape, t)
    st = density_map.structure
    if suffix != "xsf":
        import gemmi
        m = gemmi.Ccp4Map()
        m.grid = gemmi.FloatGrid(np.ascontiguousarray(rho[:-1, :-1, :-1], dtype=np.float32))
        m.grid.set_unit_cell(gemmi.UnitCell(*st.cell.parameters))
        m.grid.spacegroup = gemmi.SpaceGroup("P 1")
        m.update_ccp4_header()
        m.write_ccp4_map(str(path))
        return
    rows = [f"# {density_map.kind} density, {density_map.unit}"
            + (f", t = {t:g}" if density_map.superspace else ""), "CRYSTAL", "PRIMVEC"]
    rows += ["  %.8f %.8f %.8f" % tuple(v) for v in st.cell.direct]
    where = []
    for m in () if st.subsystems else images(st):
        x = m.x - np.floor(m.x + 1e-9)
        u, there = displacement(st.atoms[m.atom], m.p, st.q @ x + t, st.group.combinations)
        if there:
            where.append("%3d  %.6f %.6f %.6f" % (element(st.atoms[m.atom]).atomic_number,
                                                 *((x + u) @ st.cell.direct)))
    if st.subsystems:                    # whatever atoms are in the box
        around = Surroundings(st)
        middle = np.append(np.full(3, 0.5), 0.5 * st.group.vectors.sum(axis=1) + t)
        numbers = {a.label: element(a).atomic_number for a in st.atoms}
        for label, _, x in around.within(middle, 0.5 * abs(st.cell.direct).sum() + 0.1):
            if ((x > -1e-9) & (x < 1 - 1e-9)).all():
                where.append("%3d  %.6f %.6f %.6f" % (numbers[label], *(x @ st.cell.direct)))
    rows += ["PRIMCOORD", f"{len(where)} 1", *where, "BEGIN_BLOCK_DATAGRID_3D",
             f"  {density_map.kind}", f"  BEGIN_DATAGRID_3D_{density_map.kind}",
             "  %d %d %d" % rho.shape, "  0.0 0.0 0.0"]
    rows += ["  %.8f %.8f %.8f" % tuple(v) for v in st.cell.direct]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")
        flat = rho.ravel(order="F")
        whole = len(flat) // 6 * 6
        np.savetxt(fh, flat[:whole].reshape(-1, 6), fmt="%.5e")
        np.savetxt(fh, flat[whole:][None], fmt="%.5e")
        fh.write("  END_DATAGRID_3D\nEND_BLOCK_DATAGRID_3D\n")
