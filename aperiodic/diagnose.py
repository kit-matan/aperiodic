"""What a finished refinement tells about its data and its model: which parameters that are held
would lower chi^2, how normal the differences are, and where in the data the misfit lies. And the
statistics of the intensities of a crystal, which need no model."""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from . import kernels
from .powder import PowderRefinement

NOT_NEGATIVE = (".Uiso", ".U11", ".U22", ".U33", ".occ", "scale", "extinction")
LEAST = 1e-6           # what is left of a derivative after the free ones: less cannot be told apart


# Parameters that are held -------------------------------------------------------------------
@dataclass
class Impact:
    """What a parameter would do if it were refined with the others."""
    name: str
    value: float
    shift: float
    esd: float                       # of the value, on the scale of the present misfit
    gain: float                      # by how much chi^2 falls, in units of the goodness of fit^2
    wR: float                        # the weighted R value then
    beyond: bool = False             # the shift goes past a bound
    step: np.ndarray | None = None   # of all parameters, to where chi^2 is expected to be least
    fall: float = 0.0                # of chi^2 with that step: the gain, if r is at its minimum


@dataclass
class Tried:
    """What it did when it was refined."""
    name: str
    value: float
    esd: float
    gain: float
    wR: float
    converged: bool


@contextmanager
def _all_free(r):
    """Every parameter that symmetry, links, equations and riding leave, those of the origin too."""
    powder = isinstance(r, PowderRefinement)
    kept = r.released if powder else r.fix
    if powder:
        r.released = ["*"]
    else:
        r.fix = []
    r.floating = list
    try:
        yield
    finally:
        del r.floating
        if powder:
            r.released = kept
        else:
            r.fix = kept
        r.constraints()


def impacts(r, wanted=None):
    """([Impact], names of those that cannot be told from free ones), the strongest first. `r` is a
    refinement at its minimum; wanted(name) says which to look at. The estimate is that of linear least squares, with the free
    parameters following and with restraints: exact for small shifts."""
    C, free = r.constraints()
    Ic, D = r.slopes(C)
    D = np.array(D)
    with _all_free(r):
        every, names = r.constraints()
        # those directions that the free ones span already, as when symmetry ties two of them
        q = np.linalg.qr(C)[0] if len(free) else np.zeros((len(C), 0))
        size = np.linalg.norm(every, axis=0)
        apart = np.linalg.norm(every - q @ (q.T @ every), axis=0) > 1e-7 * size
        if wanted:
            apart &= [bool(wanted(n)) for n in names]
        new = every[:, apart]
        names = [n for n, on in zip(names, apart) if on]
        if not names:
            return [], []
        E = np.array(r.slopes(new)[1])
    w, n = r._weights(Ic), len(free)
    both, sides = np.hstack([D, E]), np.hstack([C, new])
    N, g = kernels.normal_equations(both, w, r.y - Ic)
    chi2 = float((w * (r.y - Ic)**2).sum())
    held = r.restraints()
    scale = r._scale(chi2, n, held)
    if held:
        share = held[3] / held[1]**2 * scale
        G = held[2] @ sides
        N += (G * share[:, None]).T @ G
        g += G.T @ (share * held[0])
    extra = r.extracted(both, w, r.y - Ic)
    if extra is not None:
        N, g = extra.eliminate(N, g)
    norms = np.sqrt(np.where(np.diag(N) > 0, np.diag(N), 1.0))
    N, g = N / np.outer(norms, norms), g / norms
    # each one alone beside the free ones: Schur's complement
    inner = np.linalg.pinv(N[:n, :n], rcond=1e-10, hermitian=True)
    along = inner @ N[:n, n:]
    left = np.diag(N)[n:] - (N[:n, n:] * along).sum(axis=0)
    slope = g[n:] - along.T @ g[:n]
    values = dict(zip(r.names, r.get()))
    total = float((w * r.y**2).sum())
    ends = {r.names[k]: v for k, *v in r.bounds}
    out, same = [], []
    settled = inner @ g[:n]
    for k, (name, rest, down, size) in enumerate(zip(names, left, slope, norms[n:])):
        if not N[n + k, n + k]:
            continue                                 # it does nothing here
        if rest < LEAST:
            same.append(name)
            continue
        shift, gain = down / rest / size, down * down / rest
        low, high = ends.get(name, (-np.inf, np.inf))
        value = float(values[name])
        out.append(Impact(name, value, float(shift), float(np.sqrt(scale / rest) / size),
                          float(gain / scale), float(np.sqrt(max(chi2 - gain, 0) / total)),
                          not low <= value + shift <= high or value + shift < 0 <= value
                          and name.endswith(NOT_NEGATIVE),
                          C @ ((settled - along[:, k] * down / rest) / norms[:n])
                          + new[:, k] * shift,
                          float((gain + g[:n] @ settled) / scale)))
    return sorted(out, key=lambda v: -v.gain), same


def reached(r, impact):
    """What part of the expected gain is there once the step is made: 1 where the estimate is good.
    None if intensities are taken from the pattern, as they would have to follow."""
    if any(ph.lebail for ph in getattr(r, "phases", ())):
        return None
    start = np.array([np.nan if v is None else v for v in r.get()], float)
    Ic = r.calculate()[0]
    w, held = r._weights(Ic), r.restraints()
    unit = r._scale(float((w * (r.y - Ic)**2).sum()), r.constraints()[0].shape[1], held)

    def misfit(Ic):
        held = r.restraints()
        return float((w * (r.y - Ic)**2).sum()) \
            + (unit * float((held[3] * (held[0] / held[1])**2).sum()) if held else 0.0)
    before = misfit(Ic)
    try:
        r.set(start + impact.step)
        after = misfit(r.calculate()[0])
    except (ValueError, np.linalg.LinAlgError):
        after = np.nan
    finally:
        r.set(start)
    return (before - after) / (impact.fall * unit) if np.isfinite(after) else -np.inf


def attempt(r, name, cycles=30):
    """Refines a copy of `r` with one more parameter."""
    trial = copy.deepcopy(r)
    trial.quiet, trial.on_cycle = True, None
    C, free = r.constraints()
    before = r.statistics(r.calculate()[0], len(free))
    if isinstance(trial, PowderRefinement):
        trial.released = [*r.released, name]
        trial._generate()
    else:
        held = r.fixed()
        trial.fix = [r.names[k] for k in held if r.names[k] != name]
    done = trial._result(*trial._least_squares(cycles, 0.01, 1e-3))
    after = trial.statistics(trial.calculate()[0], done.n_parameters)
    return Tried(name, done.values[name], done.esds[name],
                 (before["chi2"] - after["chi2"]) / before["goof"]**2,
                 float(after.get("Rwp", after.get("wR2"))), done.converged)


def smoothed(doc):
    """A project with waves of the occupancy where it has crenels, from the first harmonic of the
    step: (project, labels); None if there is no crenel that a wave can stand for."""
    said = str(doc.get("refine"))
    done = []

    def of(atoms, phase=""):
        out = []
        for a in atoms:
            edges, label = np.ravel(a.get("crenel", [])), a["label"]
            waves = [w for key in ("disp", "U_mod") for w in a.get(key, [])]
            if len(edges) != 2 or not 0 < edges[1] < 1 or a.get("occ_mod") or "strips" in a \
                    or any("odd" in w or "even" in w for w in waves) \
                    or any(f"{label}.{n}" in said for n in ("x40", "delta", "t40")):
                out.append(a)
                continue
            (centre, width), occ = edges, a.get("occ", 1)
            high = 2 / np.pi * occ * np.sin(np.pi * width)
            new = {k: v for k, v in a.items() if k != "crenel"}
            out.append({**new, "occ": round(float(occ * width), 5), "occ_mod": [{
                name: [round(float(high * f(2 * np.pi * centre)), 5)]
                for name, f in (("sin", np.sin), ("cos", np.cos))}]})
            done.append(phase + label)
        return out
    if "phases" in doc:
        doc = {**doc, "phases": [{**p, "atoms": of(p["atoms"], f"{p['name']}:")}
                                 if "atoms" in p else p for p in doc["phases"]]}
        if done:
            refine = dict(doc.get("refine") or {})
            free = refine.get("free") or []
            refine["free"] = [*free, [f"{label}.occ*" for label in done]]
            doc["refine"] = refine
    elif "atoms" in doc:
        doc = {**doc, "atoms": of(doc["atoms"])}
        if done:
            refine = dict(doc.get("refine") or {})
            fix = [n for n in refine.get("fix") or []
                   if n not in {f"{label}.occ" for label in done}]
            refine.pop("fix", None)
            doc["refine"] = {**refine, **({"fix": fix} if fix else {})}
    return (doc, done) if done else None


# The differences ----------------------------------------------------------------------------
@dataclass
class Normal:
    """A normal probability plot: the sorted differences in esds against where those of a normal
    distribution are expected, and the line through its middle, from -1 to 1."""
    expected: np.ndarray
    found: np.ndarray
    slope: float
    intercept: float
    far: int = field(default=0)          # differences beyond 4 esds of the line
    chance: float = field(default=0.0)   # how many of them a normal distribution has


def normal(differences):
    y = np.sort(np.asarray(differences, float))
    n = len(y)
    if n < 10:
        raise ValueError("fewer than 10 differences are no distribution")
    x = norm.ppf((np.arange(n) + 0.5) / n)
    middle = abs(x) < 1
    slope, intercept = np.polyfit(x[middle], y[middle], 1)
    return Normal(x, y, float(slope), float(intercept),
                  int((abs(y - intercept) > 4 * slope).sum()), float(2 * n * norm.sf(4)))


@dataclass
class Stretch:
    """A part of the data and what it adds to chi^2."""
    start: float
    end: float
    share: float
    points: float                        # its share of the points
    mean: float                          # difference, in esds: which way it goes


def stretches(x, differences, count=5, parts=50):
    """The `count` parts, of the `parts` with as many points each, that add most; neighbours are
    joined."""
    chi2 = np.asarray(differences, float)**2
    if not chi2.sum() > 0:
        return []
    ends = np.linspace(0, len(x), min(parts, len(x)) + 1).round().astype(int)
    sums = np.add.reduceat(chi2, ends[:-1])
    usual = 2 * chi2.sum() / len(sums)
    worst = sorted(k for k in np.argsort(-sums)[:count] if sums[k] > usual)
    joined = []
    for k in worst:
        if joined and joined[-1][1] == k:
            joined[-1][1] = k + 1
        else:
            joined.append([k, k + 1])
    out = []
    for a, b in joined:
        a, b = ends[a], ends[b]
        out.append(Stretch(float(x[a]), float(x[b - 1]), float(chi2[a:b].sum() / chi2.sum()),
                           (b - a) / len(x), float(np.mean(np.asarray(differences)[a:b]))))
    return sorted(out, key=lambda s: -s.share)


@dataclass
class Shell:
    """Reflections of like resolution or intensity."""
    start: float
    end: float
    count: int
    ratio: float                         # sum of Io over that of Ic
    R1: float
    goof: float


def shells(by, Io, Ic, differences, count=8):
    """Equal numbers of reflections, sorted by `by`."""
    order = np.argsort(by, kind="stable")
    Fo, Fc = np.sqrt(np.maximum(Io, 0)), np.sqrt(np.maximum(Ic, 0))
    out = []
    for rows in np.array_split(order, min(count, max(len(order) // 10, 1))):
        total = Fo[rows].sum()
        out.append(Shell(float(by[rows[0]]), float(by[rows[-1]]), len(rows),
                         float(Io[rows].sum() / max(Ic[rows].sum(), 1e-300)),
                         float(abs(Fo - Fc)[rows].sum() / total) if total else float("nan"),
                         float(np.sqrt(np.mean(np.asarray(differences)[rows]**2)))))
    return out


@dataclass
class Systematic:
    """What the sigmas of the data say about a refinement that uses larger ones, and which way the
    differences go: J. Henn, J. Appl. Cryst. 58 (2025) 283 and 1174, 59 (2026) 2060."""
    predicted: float                     # the least wR2 that data with these sigmas can have
    wR2: float
    share: float                         # of the variance in the weights that the sigmas lack
    mean: float                          # difference, in esds of the refinement
    mean_z: float                        # the same over its own uncertainty
    excess: float                        # positive differences less negative ones, of all
    excess_z: float
    left_out: float                      # share of I < 0; none: they were cut off before

    @property
    def gap(self):
        return self.wR2 / self.predicted


def systematic(Io, Ic, sigma, weights, parameters):
    """`sigma`: of the data; `weights`: 1/variance as the refinement used them."""
    Io, sigma, weights = (np.asarray(v, float) for v in (Io, sigma, weights))
    n = len(Io)
    if n <= parameters + 1:
        raise ValueError("no more reflections than parameters")
    zeta = (Io - Ic) * np.sqrt(weights)
    signs = int((zeta > 0).sum()) - int((zeta < 0).sum())
    return Systematic(
        float(np.sqrt((n - parameters) / ((Io / sigma)**2).sum())),
        float(np.sqrt((zeta**2).sum() / (weights * Io**2).sum())),
        float(1 - (sigma**2).mean() / (1 / weights).mean()),
        float(zeta.mean()), float(zeta.mean() / np.sqrt(zeta.var(ddof=1) / n)),
        signs / n, signs / np.sqrt(n), float((Io < 0).mean()))


# The intensities by themselves --------------------------------------------------------------
@dataclass
class Wilson:
    s2: np.ndarray                       # (sin theta / lambda)^2 of each shell
    log: np.ndarray                      # ln <I / sum of f^2>
    scale: float                         # K: I = K F^2
    B: float
    esd: tuple                           # of ln K and B
    E2: np.ndarray                       # the normalised intensities
    spread: float                        # <|E^2 - 1|>: 0.968 with a centre, 0.736 without
    L: float                             # <|L|>: 0.637, 0.5; twins 0.5, 0.375
    centric: bool                        # the group of the model


EXPECTED = {True: (0.968, 0.637, 0.5), False: (0.736, 0.5, 0.375)}


def wilson(structure, data):
    """Wilson's plot of a crystal's reflections, of the main ones if it is modulated."""
    group, H = structure.group, np.asarray(data.H, int)
    use = H.any(axis=1) & ~(H[:, 3:].any(axis=1) if H.shape[1] > 3 else False) & ~group.absent(H)
    if getattr(data, "components", None) is not None:
        raise ValueError("overlapped reflections of a twin have no statistics of their own")
    if not (centric := _centric(group)):         # but for zones that an operation maps on -H
        for op in group.operations:
            use &= (H[:, :3] @ np.round(op.R3).astype(int) != -H[:, :3]).any(axis=1)
    H, I, sigma = H[use], data.I[use], data.sigma[use]
    if len(H) < 100:
        raise ValueError("Wilson's statistics need at least 100 reflections")
    s = structure.cell.stol(group.scattering(H))
    power = np.zeros(len(H))
    waves = None if data.wavelength is None else data.wavelength[use]
    for i, a in enumerate(structure.atoms):
        f = abs(structure._form_factor(a, s, waves))**2
        power += structure.multiplicity(i) * a.occ * a.count * f
    if not power.min() > 0:
        raise ValueError("the project has no atoms, and Wilson's plot needs the contents of the "
                         "cell")
    # a reflection that operations leave where it is, centring among them, is stronger on average
    images = np.zeros(len(H))
    for _, same, _ in group.little(H):
        images += same
    J, dJ = I / (images * power), sigma / (images * power)
    order = np.argsort(s, kind="stable")
    parts = np.array_split(order, int(np.clip(len(H) // 40, 5, 30)))
    s2 = np.array([np.mean(s[k]**2) for k in parts])
    mean = np.array([J[k].mean() for k in parts])
    noise = np.array([dJ[k].mean() for k in parts])
    seen = mean > 3 * noise
    if seen.sum() < 4:
        raise ValueError("the intensities are too weak for Wilson's statistics")
    # atoms at bond distances make waves in the plot up to d = 2 A or so
    far = seen & (s2 > 0.0625) if (seen & (s2 > 0.0625)).sum() >= 4 else seen
    (b, a), cov = np.polyfit(s2[far], np.log(mean[far]), 1, cov=True)
    E2 = np.full(len(H), np.nan)
    strong = np.concatenate([k for k, on in zip(parts, seen) if on])
    level = np.exp(np.interp(s[strong]**2, s2[seen], np.log(mean[seen])))
    E2[strong] = J[strong] / level
    for k, on in zip(parts, seen):               # each shell has <E^2> = 1
        if on:
            E2[k] /= E2[k].mean()
    E2good = E2[strong]
    return Wilson(s2[seen], np.log(mean[seen]), float(np.exp(a)), float(-b / 2),
                  (float(np.sqrt(cov[1, 1])), float(np.sqrt(cov[0, 0]) / 2)), E2good,
                  float(abs(E2good - 1).mean()), _twinning(H, E2), centric)


def _centric(group):
    return any(np.array_equal(op.R3, -np.eye(3)) for op in group.operations)


def _twinning(H, E2):
    """The mean |L| of J. E. Padilla and T. O. Yeates (2003): of reflections two steps apart, whose
    intensities are independent of each other. They must be normalised, as the cells here are so
    small that even two steps make a reflection weaker."""
    at = {tuple(h): k for k, h in enumerate(H[:, :3].tolist())}
    values = []
    for step in ((2, 0, 0), (0, 2, 0), (0, 0, 2), (2, 2, 0), (2, 0, 2), (0, 2, 2), (2, -2, 0),
                 (2, 0, -2), (0, 2, -2)):
        for h, k in at.items():
            other = at.get((h[0] + step[0], h[1] + step[1], h[2] + step[2]))
            if other is not None and E2[k] + E2[other] > 0:
                values.append(np.clip((E2[k] - E2[other]) / (E2[k] + E2[other]), -1, 1))
    return float(np.mean(np.abs(values))) if len(values) >= 50 else float("nan")
