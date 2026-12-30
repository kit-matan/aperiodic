"""Reflection lists: reading and merging."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class Components:
    """What each spot of a twin is made of, when the measurement says so: row by row the number of
    the spot, the domain (1, 2, ...) and whole indices on that domain's own lattice."""
    spot: np.ndarray
    domain: np.ndarray
    H: np.ndarray

    def of(self, spots, n):
        """The components of these spots out of n, renumbered 0, 1, ..."""
        order = np.argsort(self.spot, kind="stable")
        count = np.bincount(self.spot, minlength=n)
        start = np.cumsum(count) - count
        rows = order[np.concatenate([np.arange(start[k], start[k] + count[k]) for k in spots]
                                    or [np.zeros(0, int)]).astype(int)]
        return Components(np.repeat(np.arange(len(spots)), count[spots]), self.domain[rows],
                          self.H[rows])


@dataclass
class Reflections:
    H: np.ndarray            # (n, 4 or more), from the 4th on 0 for main reflections; integers, except
                             # for spots of a twin that do not lie on the first domain's lattice
    I: np.ndarray            # intensity (F squared scale), may be negative
    sigma: np.ndarray
    batch: np.ndarray        # scale / twin batch number, 1 by default
    components: Components | None = None     # then H is the index of one of them
    wavelength: np.ndarray | None = None     # of each reflection, if they differ (time of flight)
    path: np.ndarray | None = None           # through the crystal, in cm, for the extinction

    def __len__(self):
        return len(self.H)

    def __getitem__(self, key):
        parts = self.components
        if parts is not None:
            parts = parts.of(np.arange(len(self))[key], len(self))
        return Reflections(self.H[key], self.I[key], self.sigma[key], self.batch[key], parts,
                           None if self.wavelength is None else self.wavelength[key],
                           None if self.path is None else self.path[key])

    @classmethod
    def make(cls, H, I, sigma, batch=None, fractional=False):
        H = np.atleast_2d(np.asarray(H))
        if np.allclose(H, np.round(H)):
            H = np.round(H).astype(int)
        elif not fractional:
            raise ValueError("indices must be integers; give satellites as h k l m")
        if H.shape[1] == 3:
            H = np.hstack([H, np.zeros((len(H), 1), H.dtype)])
        sigma = np.asarray(sigma, float)
        if (sigma <= 0).any():
            raise ValueError(f"{int((sigma <= 0).sum())} reflections have sigma <= 0")
        batch = np.ones(len(H), int) if batch is None else np.asarray(batch, int)
        return cls(H, np.asarray(I, float), sigma, batch)

    @classmethod
    def overlapped(cls, H, I, sigma, numbers):
        """From the lines of a HKLF 5 file: a spot with several components has a line for each,
        and all but its last have the number of their domain with a minus sign."""
        numbers = np.asarray(numbers, int)
        if len(numbers) and numbers[-1] < 0:
            raise ValueError("the last spot is not complete: its domain number is negative")
        if (numbers == 0).any():
            raise ValueError("a spot with several components needs domain numbers from 1")
        last = np.flatnonzero(numbers > 0)
        H = cls.make(H, I, np.ones(len(numbers))).H
        spot = np.searchsorted(last, np.arange(len(numbers)))
        out = cls.make(H[last], np.asarray(I)[last], np.asarray(sigma)[last])
        out.components = Components(spot, abs(numbers), H)
        return out


def read_shelx(path, overlapped=False, wavelengths=False):
    """SHELX HKLF 4, or 5 if `overlapped`: fixed columns 3i4, 2f8, i4, ending at 0 0 0. With
    `wavelengths` HKLF 2, which has that of each reflection in 8 more columns."""
    H, I, S, B, W = [], [], [], [], []
    blank = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for number, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip():
                blank = bool(H)
                continue
            try:
                h = [int(line[k:k + 4]) for k in (0, 4, 8)]
                value, sigma = float(line[12:20]), float(line[20:28])
                batch = int(line[28:32]) if line[28:32].strip() else 1
                wave = float(line[32:40]) if wavelengths and any(h) else 0
            except ValueError as e:
                if blank:                       # an empty line reads as 0 0 0, before the job
                    break
                raise ValueError(f"{path}, line {number}: not an HKLF "
                                 f"{2 if wavelengths else 4} record: {line!r}") from e
            if h == [0, 0, 0]:
                break
            H.append(h), I.append(value), S.append(sigma), B.append(batch)
            W.append(wave)
    out = (Reflections.overlapped if overlapped else Reflections.make)(H, I, S, B)
    return with_wavelengths(out, W, path) if wavelengths else out


def with_wavelengths(refl, values, path="the data"):
    values = np.asarray(values, float)
    if not (values > 0).all():
        raise ValueError(f"{path}: a wavelength that is not positive")
    return replace(refl, wavelength=values)


def _table(path, columns, missing="the intensity and its sigma"):
    """The first `columns` of a table of numbers; whatever follows them may differ from line to
    line. `#` starts a comment, and a line that is all 0 ends the table, as in SHELX's files."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for number, line in enumerate(fh, 1):
            words = line.split("#", 1)[0].split()
            if not words:
                continue
            if len(words) < columns:
                raise ValueError(f"{path}, line {number}: no column with {missing}")
            try:
                rows.append([float(w) for w in words[:columns]])
            except ValueError:
                raise ValueError(f"{path}, line {number}: not numbers: {line.strip()!r}") from None
            if not any(rows[-1]):
                rows.pop()
                break
    return np.array(rows).reshape(-1, columns)


def read_wavelengths(path, dimension, batches=False):
    """The wavelength of each reflection of a file for `read_free`: the column after sigma, or
    after the number of the batch."""
    return _table(path, dimension + 3 + batches, "the wavelength")[:, -1]


def read_paths(path, dimension, batches=False, wavelengths=False):
    """The way through the crystal of each reflection, in cm: the column after those above."""
    values = _table(path, dimension + 3 + batches + wavelengths, "the path")[:, -1]
    if not (values > 0).all():
        raise ValueError(f"{path}: a path through the crystal that is not positive")
    return values


def read_free(path, dimension=3, fractional=False, overlapped=False):
    """Whitespace-separated: h k l [m] I sigma, and the number of the domain, as in HKLF 5, if
    `overlapped`. '#' starts a comment. Fractional indices are for spots of a twin that lie off
    the lattice of the first domain."""
    rows = _table(path, dimension + 2 + overlapped,
                  "the number of the domain" if overlapped else "the intensity and its sigma")
    if overlapped:
        return Reflections.overlapped(rows[:, :dimension], *rows.T[dimension:dimension + 3])
    return Reflections.make(rows[:, :dimension], rows[:, dimension], rows[:, dimension + 1],
                            fractional=fractional)


def read_cif(path):
    """The observed F^2 of a CIF, as SHELXL's `LIST 4` writes them (.fcf), or its intensities or
    observed F; what the file marks as systematically absent or left out is not read."""
    import gemmi
    try:
        document = gemmi.cif.read(str(path))
    except (ValueError, RuntimeError) as e:
        raise ValueError(f"{path}: not a CIF ({e})") from None

    def number(text):
        return np.nan if text in ("?", ".") else gemmi.cif.as_number(text)

    for block in document:
        for prefix in ("_refln_", "_diffrn_refln_"):
            for name, esds, squared in (
                    ("F_squared_meas", ("F_squared_sigma",), True),
                    ("intensity_meas", ("intensity_sigma", "intensity_u"), True),
                    ("intensity_net", ("intensity_sigma", "intensity_u"), True),
                    ("F_meas", ("F_sigma",), False)):
                for esd in esds:
                    table = block.find(prefix, [*(f"index_{k}" for k in "hkl"), name, esd,
                                                "?observed_status", "?include_status"])
                    if not len(table):
                        continue
                    values = np.array([[number(row[k]) for k in range(5)] for row in table
                                       if not any(row.has(k) and row[k] in ("x", "-", "h", "l")
                                                  for k in (5, 6))]).reshape(-1, 5)
                    H, I, sigma = values[:, :3], values[:, 3], values[:, 4]
                    if not squared:
                        I, sigma = I * abs(I), 2 * abs(I) * sigma
                    good = np.isfinite(values).all(axis=1) & (sigma > 0)
                    return Reflections.make(H[good], I[good], sigma[good])
    raise ValueError(f"{path}: no observed intensities with esds in it")


def read_batches(path, dimension, overlapped=False):
    """The batch number of each spot of a file for `read_free`, in the column after sigma or, if
    `overlapped`, after the number of the domain."""
    rows = _table(path, dimension + 3 + overlapped, "the number of the batch")
    if overlapped:                               # the last component stands for the spot
        rows = rows[rows[:, dimension + 2] > 0]
    return rows[:, dimension + 2 + overlapped].astype(int)


def transform(refl, matrix):
    """The list with its indices multiplied by a matrix of their dimension, or a 3x3 one, as rows:
    H -> H T; or by one with three columns, which counts satellites as reflections of a larger
    cell."""
    n = refl.H.shape[1]
    T = np.asarray(matrix, float) if n > 3 and np.shape(matrix) == (n, 3) else \
        full_law(matrix, d=n - 3)

    def turned(H):
        H = H @ T
        if H.shape[1] == 3:
            H = np.pad(H, ((0, 0), (0, 1)))
        whole = np.round(H)
        return whole.astype(int) if np.allclose(H, whole, atol=1e-6) else H
    parts = refl.components
    if parts is not None:
        parts = Components(parts.spot, parts.domain, turned(parts.H))
        if not np.issubdtype(parts.H.dtype, np.integer):
            raise ValueError("the transformed indices of the components are not whole")
    return replace(refl, H=turned(refl.H), components=parts)


def padded(refl, group):
    """The list with zeros for the satellite indices that it lacks."""
    parts = refl.components
    return replace(refl, H=group.whole(refl.H), components=parts and replace(
        parts, H=group.whole(parts.H)))


def full_law(matrix, group=None, d=1):
    """A (3+d)x(3+d) matrix for index rows. A 3x3 one leaves m alone, or, with `group`, acts on the
    scattering vector h + m q: a satellite can become one of order -m."""
    T = np.asarray(matrix, float)
    d = group.d if group else d
    if T.shape == (3, 3):
        M, E = group.turn_of(T) if group else (np.zeros((d, 3)), np.eye(d))
        T = np.block([[T, np.zeros((3, d))], [M, E]])
    if T.shape != (3 + d, 3 + d) or abs(np.linalg.det(T)) < 1e-9:
        raise ValueError(f"an index matrix must be 3x3 or {3 + d}x{3 + d} and invertible")
    return T


def on_lattice(away):
    """Which rows, distances from whole indices, are within the 0.02 that a matrix typed as 0.333
    needs."""
    return (abs(away) < 0.02).all(axis=1)


def absent_in_twin(H, laws, absent, group):
    """Spots to which no domain contributes; `absent` tells it for whole indices."""
    out = np.ones(len(H), bool)
    for law in [np.eye(group.dimension), *(full_law(law, group) for law in laws)]:
        whole, away = group.nearest(H @ law)
        out &= ~on_lattice(away) | absent(whole)
    return out


def twin_rotations(rotations, laws):
    """The rotations that are symmetry of every domain. Only they relate equal intensities
    of the twin whatever its fractions."""
    out = []
    for R in rotations:
        for law in laws:
            other = np.linalg.inv(law) @ R @ law
            if not any(np.allclose(other, S, atol=0.05) for S in rotations):
                break
        else:
            out.append(R)
    return out


def write_free(path, refl, extra=None, header=""):
    """h k l m I sigma, the number of the domain if spots have components, `extra` columns."""
    H, rows, number = refl.H, np.arange(len(refl)), []
    if refl.components is not None:
        parts = refl.components.of(rows, len(refl))
        H, rows = parts.H, parts.spot
        more = np.r_[rows[1:] == rows[:-1], False]
        number = [np.where(more, -parts.domain, parts.domain)[:, None]]
    cols = [H, refl.I[rows, None], refl.sigma[rows, None], *number]
    whole = np.issubdtype(H.dtype, np.integer)
    fmt = ["%4d" if whole else "%9.4f"] * H.shape[1] + ["%14.8g", "%12.6g"] + ["%4d"] * len(number)
    if extra is not None:
        extra = np.asarray(extra).reshape(len(refl), -1)
        cols.append(extra[rows])
        fmt += ["%14.8g"] * extra.shape[1]
    np.savetxt(path, np.hstack(cols), fmt=fmt, header=header)


def classes(refl, group, friedel=True):
    """The number of the group of equivalents each spot belongs to, 0, 1, ...; spots with
    components are equivalent if those of each domain are."""
    parts = refl.components
    if parts is None:
        rep = group.representative(refl.H, friedel)
        return np.unique(rep, axis=0, return_inverse=True)[1].ravel()
    H = group.representative(parts.H, friedel)
    kind = np.unique(np.column_stack([parts.domain, H]), axis=0, return_inverse=True)[1].ravel()
    order = np.lexsort((kind, parts.spot))
    count = np.bincount(parts.spot, minlength=len(refl))
    sets = np.full((len(refl), count.max(initial=1)), -1)
    sets[parts.spot[order], np.arange(len(kind)) - np.repeat(np.cumsum(count) - count, count)] \
        = kind[order]
    return np.unique(sets, axis=0, return_inverse=True)[1].ravel()


def merge(refl, group, friedel=True, absent=None, laws=(), plain=False):
    """Average equivalents with weights 1/sigma^2 after dropping systematic absences.

    `absent` marks the absences (for spots with components, a function of whole indices);
    without it they are those of a nuclear structure.
    With twin `laws` only what is equivalent in every domain is averaged.

    sigma of a mean is the larger of the propagated value and the scatter of the group,
    both as errors of the mean. `plain`: as Jana does it, the plain mean, and its sigma
    propagated from those measured alone. `plain="shelx"`: the weights of SHELXL, I/sigma^2, or
    3/sigma where I < 3 sigma. Returns the merged list and a dictionary of statistics.
    Spots with components are averaged when they have equivalent ones of the same domains.
    """
    refl = padded(refl, group)
    if refl.components is not None:
        return _merge_components(refl, group, friedel, absent or group.absent, plain)
    gone = group.absent(refl.H) if absent is None else absent
    kept = refl[~gone]
    rotations = group.laue_rotations(friedel)
    if len(laws):
        rotations = twin_rotations(rotations, [full_law(law, group) for law in laws])
    # in whole numbers: a twin may have spots at simple fractions of the first domain's indices
    parts = next((n for n in range(1, 49)
                  if np.allclose(kept.H * n, np.round(kept.H * n), atol=1e-3 * n)), None)
    if parts is None:
        raise ValueError("the transformed indices are not simple fractions")
    rep = group.representative(np.round(kept.H * parts), rotations=rotations, parts=parts)
    keys = np.hstack([rep, kept.batch[:, None]])
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    mean, sigma, stats = _average(kept, inverse.ravel(), refl[gone], plain)
    H = unique[:, :-1] if parts == 1 else unique[:, :-1] / parts
    return Reflections(H, mean, sigma, unique[:, -1]), stats


def exactly(refl, group, chosen):
    """Which reflections have one of the `chosen` indices, not those of an equivalent. For a spot
    with components it is the last of them, as in SHELXL."""
    out = np.zeros(len(refl), bool)
    for h in chosen:
        if not 3 <= len(h) <= 3 + group.d:
            raise ValueError(f"a reflection has 3 to {3 + group.d} indices here")
        h = group.whole(np.array([list(h) + [0] * (3 + group.d - len(h))]))
        there = (abs(refl.H - h) < 1e-3).all(axis=1)
        if not there.any():
            raise ValueError(f"{' '.join(f'{v:g}' for v in h[0])} is not among the reflections")
        out |= there
    return out


def absent_spots(refl, group, absent, laws=()):
    """Which reflections the group forbids in every domain."""
    if refl.components is None:
        return absent_in_twin(refl.H, laws, absent, group)
    parts = refl.components
    return np.bincount(parts.spot, ~absent(parts.H), minlength=len(refl)) == 0


def equivalent_to(refl, group, chosen, friedel=True, laws=()):
    """Which reflections are one of the `chosen` indices, or equivalent to one. A spot with
    components counts if one of them is."""
    parts = refl.components
    H = np.asarray(refl.H if parts is None else parts.H)
    rotations = group.laue_rotations(friedel)
    if len(laws):
        rotations = twin_rotations(rotations, [full_law(law, group) for law in laws])
    rows = [list(h) + [0] * (3 + group.d - len(h)) for h in chosen]
    if any(len(h) != 3 + group.d for h in rows):
        raise ValueError(f"a reflection has 3 to {3 + group.d} indices here")
    found = np.zeros(len(H), bool)
    whole = H.dtype.kind == "i"
    mine = group.canonical(group.whole(H)) if whole else H
    for h in rows:
        h = group.whole(np.array([h]))
        images = np.concatenate([h @ R for R in rotations])
        if whole and np.allclose(images, np.round(images)):
            images = group.canonical(np.round(images).astype(int))
        there = np.zeros(len(H), bool)
        for image in np.unique(np.round(images, 6), axis=0):
            there |= (abs(mine - image) < 1e-3).all(axis=1)
        if not there.any():
            raise ValueError(f"{' '.join(f'{v:g}' for v in h[0])} is not among the reflections")
        found |= there
    if parts is None:
        return found
    return np.bincount(parts.spot, found, minlength=len(refl)) > 0


def _merge_components(refl, group, friedel, absent, plain=False):
    n, parts = len(refl), refl.components
    there = ~absent(parts.H)               # an absent component adds nothing
    parts = Components(parts.spot[there], parts.domain[there],
                       group.representative(parts.H[there], friedel))
    keep = np.bincount(parts.spot, minlength=n) > 0
    order = np.lexsort((*parts.H.T, parts.domain, parts.spot))
    parts = Components(*(v[order] for v in (parts.spot, parts.domain, parts.H)))
    kept, parts = refl[keep], parts.of(np.flatnonzero(keep), n)
    row = np.column_stack([parts.domain, parts.H]).astype(np.int64)
    ends = np.flatnonzero(np.diff(parts.spot)) + 1
    seen, inverse = {}, np.empty(len(kept), int)
    for k, block in enumerate(np.split(row, ends) if len(kept) else ()):
        inverse[k] = seen.setdefault((kept.batch[k], block.tobytes()), len(seen))
    first = np.unique(inverse, return_index=True)[1]
    mean, sigma, stats = _average(kept, inverse, refl[~keep], plain)
    parts = parts.of(first, len(kept))
    H = np.empty((len(first), group.dimension), int)
    H[parts.spot] = parts.H                      # the last component stands for the spot
    return Reflections(H, mean, sigma, kept.batch[first], parts), stats


def _average(kept, inverse, dropped, plain=False):
    """Mean intensities and their sigma of the groups numbered in `inverse`, and statistics."""
    count = np.bincount(inverse)
    w = 1 / kept.sigma**2
    internal = 1 / np.sqrt(np.bincount(inverse, w))
    if plain == "shelx":
        w = np.maximum(kept.I / kept.sigma, 3) / kept.sigma
    mean = np.bincount(inverse, w * kept.I) / np.bincount(inverse, w)
    mean = np.where(count > 1, mean, np.bincount(inverse, kept.I))         # not even rounded
    plain_mean = np.bincount(inverse, kept.I) / count
    deviation = abs(kept.I - (mean if plain == "shelx" else plain_mean)[inverse])
    n = np.maximum(count, 2)
    scatter = np.bincount(inverse, deviation) / (n * np.sqrt(n - 1))
    many = count[inverse] > 1
    total = (kept.I[many] if plain == "shelx" else np.abs(kept.I[many])).sum()
    stats = {
        "measured": len(kept) + len(dropped), "absent": len(dropped), "unique": len(count),
        "R_int": float(deviation[many].sum() / total) if total > 0 else 0.0,
        "absent_mean_I_over_sigma":
            float((dropped.I / dropped.sigma).mean()) if len(dropped) else None,
    }
    if plain and plain != "shelx":
        return plain_mean, np.sqrt(np.bincount(inverse, kept.sigma**2)) / count, stats
    return mean, np.maximum(internal, scatter), stats


def generate(structure, smax, mmax=0, friedel=True, multiplicity=False, magnetic=None,
             satellites=None):
    """Every index with sin(theta)/lambda <= smax, one per equivalent set, absences out.

    With `multiplicity`, also the number of indices each one stands for (H and -H counted
    separately, as in a powder ring). `mmax` limits each satellite index; `satellites` gives
    the indices m themselves instead, and their equivalents come with them.
    """
    if structure.subsystems:
        return _generate_composite(structure, smax, mmax, friedel, multiplicity, magnetic)
    commensurate = structure.group.commensurate
    if commensurate:                                     # higher satellites are the same spots
        mmax = int(abs(structure.group.orders).max())
    if satellites is not None:
        m = np.reshape(satellites, (-1, structure.group.d)).astype(int)
        wanted = {(0,) * structure.group.d} | {
            tuple((sign * k @ op.E).tolist()) for k in m for op in structure.group.operations
            for sign in (1, -1)}
        mmax = max(abs(v) for k in wanted for v in k)
    lim = np.floor(2 * smax * structure.cell.lengths
                   + mmax * np.abs(structure.group.vectors).sum(0) + 1e-9).astype(int)
    orders = [np.arange(-mmax, mmax + 1)] * structure.group.d
    if satellites is not None:
        orders = [np.arange(len(wanted))]
    count = float(np.prod(2. * lim + 1) * np.prod([len(m) for m in orders]))
    if count > 2e7:
        raise ValueError(f"about {count / 2:.0e} reflections up to sin(theta)/lambda = {smax:.3g} "
                         "1/A: check the wavelength, the limits of the data and the cell")
    grid = np.meshgrid(*(np.arange(-n, n + 1) for n in lim), *orders, indexing="ij")
    H = np.stack([g.ravel() for g in grid], axis=1)
    if satellites is not None:
        H = np.hstack([H[:, :3], np.array(sorted(wanted))[H[:, 3]]])
    s = structure.cell.stol(structure.group.scattering(H))
    H = H[(s <= smax) & (s > 1e-9)]
    if commensurate:
        H = np.unique(structure.group.canonical(H), axis=0)
    return _independent(structure, H, friedel, multiplicity, magnetic)


def _independent(structure, H, friedel, multiplicity, magnetic):
    H = H[~structure.absent(H, magnetic)]
    unique, count = np.unique(structure.group.representative(H, friedel), axis=0,
                              return_counts=True)
    return (unique, count) if multiplicity else unique


def _generate_composite(structure, smax, mmax, friedel, multiplicity, magnetic):
    """The main reflections of every subsystem and their satellites up to `mmax`."""
    found = []
    for frame in structure.frames:
        lim = np.floor(2 * smax * frame.cell.lengths + mmax * abs(frame.group.vectors).sum(0) + 1e-9).astype(int)
        grid = np.meshgrid(*(np.arange(-n, n + 1) for n in (*lim, *[mmax] * frame.group.d)), indexing="ij")
        found.append(np.stack([g.ravel() for g in grid], axis=1) @ frame.W)
    H = np.unique(np.vstack(found), axis=0)
    s = structure.cell.stol(structure.group.scattering(H))
    return _independent(structure, H[(s <= smax) & (s > 1e-9)], friedel, multiplicity, magnetic)
