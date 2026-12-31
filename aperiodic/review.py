"""What a model is, in plain numbers, and what in it or in its fit should not be believed yet."""
from __future__ import annotations

import numpy as np

from .compare import correlations, strongest
from .diagnose import impacts
from .export import contents
from .geometry import Geometry, element, translations
from .moments import largest_moment
from .neutrons import atomic_weight
from .transform import symbol
from .wyckoff import wyckoff_letters

DALTON = 1.66053907                       # g/cm^3 of one atomic mass unit in A^3
TOO_NEAR = 0.6                            # of the sum of the covalent radii
MOST_ATOMS = 4000                         # in the cell, for the search of short distances
WIDER = 0.005                             # part of Rwp that the right width of a phase must save
FREE_ION = 10.7                           # muB: the largest moment of any ion, Dy3+ and Ho3+


# The model --------------------------------------------------------------------------------
def shortest(st, count=6):
    """[(distance, sum of the covalent radii, label, label, occupancies together)] of the pairs of
    atoms that are nearest for their size; none if the cell is too large. In a modulated structure
    the least distance of those that are there together, at any phase t."""
    if st.subsystems or not st.atoms:
        return []
    geometry = Geometry(st, steps=50)
    every = geometry.images
    if len(every) > MOST_ATOMS:
        return []
    x = np.array([m.x for m in every])
    radii = np.array([element(a).covalent_r or 1.5 for a in st.atoms])
    of = np.array([m.atom for m in every])
    steps = translations(st.cell, 0.1)
    out = {}
    for i, atom in enumerate(st.atoms):
        d = x - x[next(k for k, m in enumerate(every) if m.atom == i)]
        d = (d - np.round(d))[:, None] + steps
        length = np.linalg.norm(d @ st.cell.direct, axis=2)
        length[(length < 1e-9) & (of == i)[:, None]] = np.inf      # itself
        length[[not atom.meets(st.atoms[k]) or m.op > 0 and min(atom.part, st.atoms[k].part) < 0
                for k, m in zip(of, every)]] = np.inf
        home = next(m for m in every if m.atom == i)
        for k, distance, occ in _nearest(geometry, home, every, length, steps, radii[of] + radii[i],
                                         count + 1):
            pair = tuple(sorted((atom.label, st.atoms[of[k]].label)))
            row = (distance, float(radii[of[k]] + radii[i]), *pair, occ)
            if pair not in out or row < out[pair]:
                out[pair] = row
    return sorted(out.values(), key=lambda v: v[0] / v[1])[:count]


def _nearest(geometry, home, every, length, steps, radii, count):
    """[(number of the image, distance, occupancies together)] of the `count` nearest to `home`
    from `length`, the average distances (images, steps)."""
    st, atom = geometry.structure, geometry.structure.atoms[home.atom]
    if not geometry.modulated:
        near = length.min(axis=1)
        return [(k, float(near[k]), atom.occ + st.atoms[every[k].atom].occ)
                for k in np.argsort(near / radii)[:count]]
    out = {}
    order = np.argsort(length / radii[:, None], axis=None)[:12 * count]
    for k, s in zip(*np.unravel_index(order, length.shape)):
        if not np.isfinite(length[k, s]):
            continue
        d = every[k].x - home.x
        P0, _, here = geometry.position(home)
        P1, _, there = geometry.position(every[k], np.round(steps[s] - np.round(d)).astype(int))
        both = here & there
        if not both.any():                                       # they take turns
            continue
        away = np.linalg.norm(P1 - P0, axis=1)[both].min()
        if k not in out or away < out[k]:
            out[k] = float(away)
    return [(k, d, atom.occ + st.atoms[every[k].atom].occ)
            for k, d in sorted(out.items(), key=lambda v: v[1] / radii[v[0]])[:count]]


def formula(st):
    """What the cell holds, in words, and its density in g/cm^3; None for a composite."""
    if st.subsystems or not st.atoms:
        return None, None
    held = contents(st)
    weight = sum(n * atomic_weight(name) for name, n in held.items())
    return " ".join(f"{name}{n:.4g}" for name, n in held.items()), DALTON * weight / st.cell.volume


def structure(st, name):
    """The structure as built, to be compared with the one that was meant."""
    if hasattr(st, "steps"):                                 # layers with stacking faults
        return {"name": name, "layers": True}
    out = {"name": name, "cell": list(st.cell.parameters), "volume": st.cell.volume,
           "operations": len(st.group), "radiation": st.radiation}
    try:
        hm, number = symbol(st.group.operations)
        out["space_group"] = {"symbol": hm, "number": number}
    except ImportError:                                      # spglib is not needed otherwise
        pass
    if st.group.modulated:
        out["q"] = st.q
    held, density = formula(st)
    if held:
        out |= {"cell_contents": held, "density_g_cm3": round(density, 4)}
    letters = wyckoff_letters(st)
    out["atoms"] = [
        {"label": a.label, "element": a.element, "x": np.round(a.x, 6),
         "multiplicity": st.multiplicity(k), "wyckoff": letters[k] or None, "occ": a.occ,
         "U": a.U[0] if a.isotropic else a.U,
         **({"moment": a.moment} if a.magnetic else {}),
         **({"modulated": True} if a.modulated else {})} for k, a in enumerate(st.atoms)]
    near = shortest(st)
    if near:
        out["shortest_distances"] = [{"atoms": f"{a} - {b}", "A": round(d, 4)}
                                     for d, _, a, b, _ in near]
    return out


def doubts_of(st, name=""):
    """Sentences on what is hardly right in a structure."""
    if hasattr(st, "steps"):
        return []
    out, where = [], f"{name}: " if name else ""
    for d, radii, a, b, occ in shortest(st):
        if d >= TOO_NEAR * radii or occ < 1.001 and (a != b or d > 0.05):
            continue
        if a == b:
            told = f"{a} is {d:.3f} A from its own image: put it on the special position"
        elif d < 0.3:
            told = (f"{a} and {b} are {d:.3f} A apart: is one atom listed twice (symmetry makes the "
                    "equivalent ones itself)? Two atoms that share a place have occupancies that "
                    "add up to 1 at most")
        else:
            told = (f"{a} and {b} are {d:.3f} A apart, nearer than atoms come: look at the "
                    "coordinates, the space group and its setting or origin")
        out.append(where + told)
    for a in st.atoms:
        U = np.linalg.eigvalsh(_tensor(st, a))
        if U.min() < -1e-9:
            out.append(f"{where}{a.label} has a negative U ({U.min():.4g} A^2), which no atom can "
                       "have: absorption, background, occupancy or element may be wrong")
        elif U.mean() > 0.15 and a.element not in ("H", "D"):
            out.append(f"{where}{a.label} has a very large U ({U.mean():.3g} A^2): is it there, "
                       "and is it this element?")
        if not -1e-6 <= a.occ <= 1.0005 and not a.shell:
            out.append(f"{where}{a.label} has the occupancy {a.occ:.4g}; a full site is 1, on "
                       "special positions too")
    if st.magnetic and (m := largest_moment(st)) > FREE_ION:
        out.append(f"{where}a moment of {m:.3g} muB is more than any ion has")
    return out


def _tensor(st, a):
    """The Cartesian displacement tensor of an atom, in A^2."""
    if a.isotropic:
        return a.U[0] * np.eye(3)
    U = a.U[[0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(3, 3)
    M = st.cell.direct.T * st.cell.reciprocal_lengths
    return M @ U @ M.T


# The fit ----------------------------------------------------------------------------------
def parameters(r, result):
    """{name: {value, esd}} of what was refined or follows from it."""
    ridden = set(r.ridden())
    return {n: {"value": v, "esd": result.esds[n]} for n, v in result.values.items()
            if result.esds[n] > 0 and n not in ridden}


def hang_together(r, least=0.95):
    """The pairs of refined parameters that the data hardly tell apart."""
    try:
        names, matrix, _ = correlations(r)
    except (ValueError, np.linalg.LinAlgError):
        return []
    return strongest(names, matrix, least, 10)


def low_together(result, structures):
    """{phase: (labels of the atoms whose U is below zero, how much U all atoms lack)}, where that is
    so for two atoms or more: then it is hardly the atoms."""
    out = {}
    for name, st in structures.items():
        if hasattr(st, "steps"):
            continue
        U = {a.label: _tensor(st, a) for a in st.atoms if a.element not in ("H", "D")}
        mean = {k: np.trace(v) / 3 for k, v in U.items()}
        low = [k for k, v in U.items() if mean[k] < -1e-9 or np.linalg.eigvalsh(v).min() < -1e-9
               and mean[k] < 0.002]
        if len(low) > 1 and 3 * len(low) >= len(U):
            out[name] = low, -min(mean.values())
    return out


def absorption_for(lack, wavelength):
    """The mu R of a cylinder that makes all U too small by `lack` when it is left out: after Hewat
    (Acta Cryst. A35, 248 (1979)) its transmission grows as exp((0.0368 mu R + 0.375 (mu R)^2)
    sin^2 theta)."""
    slope = 16 * np.pi**2 * lack / wavelength**2
    return (np.sqrt(0.0368**2 + 1.5 * slope) - 0.0368) / 0.75


def _why_low(r, result, labels, lack):
    """What makes U of many atoms negative, for the data at hand."""
    told = f"{', '.join(labels[:6])}{' and others' if len(labels) > 6 else ''} have a negative U " \
           "together, so this is hardly the atoms. "
    for i, pat in enumerate(getattr(r, "patterns", ())):
        if not hasattr(pat, "muR"):
            continue
        name = r._prefix(i) + "muR"
        if result.esds.get(name, 0) > 0:
            return told + (f"{name} is free, and does nearly the same as all U: calculate it with "
                           "`absorption --mass --height --radius` and hold it")
        if not getattr(pat, "plate", None) and not pat.muR:
            wave = getattr(pat, "wavelength", None)
            size = 0 if wave is None or lack <= 0 else absorption_for(lack, np.atleast_1d(wave)[0])
            return told + ("No absorption is corrected (muR 0): `absorption --mass --height --radius` "
                           "calculates it" + (f"; mu R of {size:.2g} or more would do this"
                                              if 0 < size < 2 else ""))
    return told + ("Look at what weakens all intensities with the angle alike: absorption, the "
                   "background at high angles, " + ("the size of the beam on the sample"
                                                    if hasattr(r, "patterns") else "extinction"))


def wrong_widths(r, result):
    """[(phase, name of the parameter, its shift, Rwp now, Rwp then)] of phases whose lines have a width
    that the data do not have, while nothing about it is refined."""
    if not hasattr(r, "patterns") or not result.converged:
        return []
    wanted = {f"{r._prefix(i)}{ph.name}:{k}" for i, pat in enumerate(r.patterns)
              if hasattr(pat, "phases") for ph in r.phases_in(pat) for k in "XY"}
    wanted -= {n for n, e in result.esds.items() if e > 0}
    if not wanted:
        return []
    try:
        found = impacts(r, wanted.__contains__)[0]
    except (ValueError, np.linalg.LinAlgError):
        return []
    from .ranking import runs
    edges, i0 = [], 0
    for pat in r.patterns:
        edges.append((i0, i0 + len(pat.x)))
        i0 += len(pat.x)
    t = runs(np.sqrt(r._weights(r.yc)) * (r.y - r.yc), edges)
    out, seen = [], set()
    for v in found:
        phase = v.name.rpartition(":")[0]
        if phase not in seen and v.gain > 10 * t and v.wR < (1 - WIDER) * result.Rwp:
            out.append((phase, v.name, v.shift, result.Rwp, v.wR))
        seen.add(phase)
    return out


def doubts_after(result, structures, pairs=(), r=None):
    """Sentences on what to look at before a refinement is believed; `structures` is {name: the
    structure}, `r` the refinement."""
    out, low = [], low_together(result, structures) if r is not None else {}
    if not result.converged:
        out.append("the refinement has not converged: its values and esds mean nothing yet. Go on "
                   "from the _refined.yaml that it wrote, or refine fewer parameters")
    for names in result.singular:
        out.append(f"the data do not determine a combination of {', '.join(names)}: hold one of "
                   "them, or tie them")
    for name, value in result.at_bounds.items():
        out.append(f"{name} ended at its bound, {value:.6g}")
    for a, b, c in pairs:
        out.append(f"{a} and {b} are correlated by {c:+.3f}: neither is known well by itself")
    if (f := getattr(result, "flack", None)) and f.verdict() not in (
            "this hand", "the data do not tell the hands apart"):
        out.append(f"Flack's parameter is {f.x:.2f}, esd {f.esd:.2f}: {f.verdict()}. See `hand`")
    if result.goof < 0.7:
        out.append(f"S is {result.goof:.2f}, below 1: the sigmas of the data are too large, or "
                   "not counting statistics; the esds go with them")
    elif result.goof > 3:
        out.append(f"S is {result.goof:.2f}: the model does not explain the data within their "
                   "errors, and the esds are too small. `fit-check` shows where the fit is bad")
    for phase, name, shift, now, then in (
            [] if r is None or low else wrong_widths(r, result)):       # one cause at a time
        out.append(f"the lines of {phase} are {'broader' if shift > 0 else 'sharper'} than in the model: "
                   f"with {name} free, Rwp would go from {now:.4f} to about {then:.4f}")
    for name, st in structures.items():
        where = f"{name}: " if len(structures) > 1 else ""
        own = doubts_of(st, name if where else "")
        if name in low:
            own = [d for d in own if "has a negative U" not in d]
            own.append(where + _why_low(r, result, *low[name]))
        out += own
    return out
