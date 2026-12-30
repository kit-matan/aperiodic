"""aperiodic phonons: the lattice vibrations of a structure as symmetry sorts them; what of them
light and neutrons see, and what becomes of them in a distorted structure."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
import re

import numpy as np

from .modes import Modes
from .modes_commands import _origin, structure_of
from .phonons import LETTERS, Followed, Vibrations
from .transform import axes_name, parse_axes

R2 = 2**-.5
AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "x'": (R2, R2, 0), "y'": (-R2, R2, 0)}


def _numbers(text, option):
    try:
        out = [float(Fraction(v)) for v in str(text).split(",")]
    except (ValueError, ZeroDivisionError):
        out = []
    if len(out) != 3:
        raise ValueError(f"{option} {text}: three numbers or fractions such as 1/2,0,0")
    return np.array(out)


def _short(v):
    return "(" + " ".join(str(Fraction(round(24 * x), 24)) if abs(24 * x - round(24 * x)) < 1e-4
                          else f"{x:.5g}" for x in np.asarray(v) + 0.0) + ")"


def _seen(f):
    """What light sees of a family at k = 0, in words."""
    if f.count == f.acoustic:
        return "acoustic"
    words = [w for w, yes in (("infrared", f.infrared), ("Raman", f.raman)) if yes]
    return (", ".join(words) or "silent") + (f"; {f.acoustic} acoustic" if f.acoustic else "")


def _title(f):
    return f.symbol + (f" ({f.name})" if f.symbol and f.name != f.symbol else "") or f.name


# The table -------------------------------------------------------------------------------------
def _table(v, explained=True):
    print(f"k = {_short(v.k)}: {sum(f.count * f.dimension for f in v.families)} modes, "
          f"{sum(f.count for f in v.families)} frequencies")
    shown = [f for f in v.families if f.count]
    heads = [_title(f) for f in shown]
    wide = max(len("modes"), *map(len, heads))
    names = [label + "".join(f"/{a.label}" for a in v.shared[label] if a.label != label)
             for label in v.labels]
    size = [max(len(n), 3) for n in names]
    print(f"  {'modes':{wide}s}  each  number  "
          + " ".join(f"{n:>{s}s}" for n, s in zip(names, size)))
    for f, head in zip(shown, heads):
        print(f"  {head:{wide}s}  {f.dimension:4d}  {f.count:6d}  "
              + " ".join(f"{f.atoms[label] or '.':>{s}}" for label, s in zip(v.labels, size))
              + (f"  {_seen(f)}" if v.zero else ""))
    rest = [_title(f) for f in v.families if not f.count]
    if rest:
        print("  no modes: " + ", ".join(rest))
    if explained:
        print("each: how many modes share one frequency; number: how many such frequencies, "
              "and from which atoms")
    if not v.names:
        print(f"no names of the representations: {v.why}")
    if v.zero:
        for word, own in (("infrared", [f for f in v.families if f.infrared]),
                          ("Raman", [f for f in v.families if f.raman]),
                          ("silent", [f for f in v.families if f.count > f.acoustic
                                      and not f.infrared and not f.raman])):
            print(f"{word}: " + (" + ".join(f"{f.count - f.acoustic} {f.symbol}" for f in own)
                                 or "none"))


# Light -----------------------------------------------------------------------------------------
def _tensors(v):
    raman = [f for f in v.families if f.raman]
    if not raman:
        return
    print("Raman tensors, one for each partner; x along a, z along c*, y perpendicular to both"
          + (". An infrared mode has its dipole beside it" if any(f.infrared for f in raman)
             else ""))
    for f in raman:
        blocks, heads = v.tensor_text(f), []
        for p in range(f.dimension):
            own = [_direction(d[:, p]) for d in f.directions] if f.infrared else []
            heads.append(f"{f.symbol}" + (f" ({', '.join(own)})" if any(own) else ""))
        width = [max(len(t) for t in b.ravel()) for b in blocks]
        full = [max(3 * w + 2, len(h)) for w, h in zip(width, heads)]
        print("  " + "    ".join(f"{h:{n}s}" for h, n in zip(heads, full)).rstrip())
        for row in range(3):
            print("  " + "    ".join(f"{' '.join(f'{t:>{w}s}' for t in b[row]):{n}s}"
                                     for b, w, n in zip(blocks, width, full)).rstrip())


def _direction(d):
    names = [(x, "xyz"[i]) for i, x in enumerate(d) if abs(x) > 1e-6]
    if not names:
        return ""
    top = max(abs(x) for x, _ in names)
    return "".join(("-" if x < 0 else "+" if n else "")
                   + (f"{abs(x) / top:.3g}" if abs(abs(x) / top - 1) > 1e-3 else "") + axis
                   for n, (x, axis) in enumerate(names))


def _polarisation(text):
    """The four directions of Porto's notation: z(xy)-z."""
    one = r"(-?[xyz]'?)"
    found = re.fullmatch(rf"{one}\({one},?{one}\){one}", text.replace(" ", ""))
    if not found or any(w.strip("-") not in AXES for w in found.groups()):
        raise ValueError(f"--porto {text}: such as \"z(xy)-z\", light along z, polarised along x, "
                         "seen from -z along y; x' and y' are x and y turned by 45 degrees")
    out = [np.array(AXES[w.strip("-")], float) * (-1 if w[0] == "-" else 1)
           for w in found.groups()]
    if abs(out[0] @ out[1]) > 1e-9 or abs(out[3] @ out[2]) > 1e-9:
        raise ValueError(f"--porto {text}: light is polarised across its direction")
    return out


def _form(G):
    terms = []
    for i, j in product(range(len(G)), repeat=2):
        c = G[i, j] * (1 if i == j else 2)
        if j < i or abs(c) < 1e-6:
            continue
        name = LETTERS[i] + ("^2" if i == j else LETTERS[j])
        size = "" if abs(abs(c) - 1) < 1e-4 else f"{abs(c):.4g} "
        terms.append((" - " if c < 0 else " + ") + size + name)
    text = "".join(terms)
    return text[3:] if text.startswith(" + ") else text.replace(" - ", "-", 1)


def _porto(v, texts):
    print("Raman intensities, from the letters of the tensors above; other modes are not seen")
    polar = False
    for text in texts:
        into, first, second, out = _polarisation(text)
        lines = []
        for f in v.families:
            if not f.raman:
                continue
            for word, partners in _sorts(f, into - out):
                form = _form(v.scattered(f, first, second, partners))
                if form:
                    polar = polar or " " in word
                    lines.append(f"    {f.symbol + word:12s} {form}")
        print("\n".join([f"  {text}" + ("" if lines else ": none"), *lines]))
    if polar:
        print("TO, LO: a dipole across and along the direction of the phonon. An LO mode has a "
              "tensor with numbers of its own, since its electric field scatters too")


def _sorts(f, q):
    """[(word, projector on partners)]: the transverse and the longitudinal ones of a polar
    mode, where its symmetry fixes the dipole."""
    whole = np.eye(f.dimension)
    if not f.infrared or np.linalg.norm(q) < 1e-9:
        return [("", whole)]
    if len(f.directions) > 1:
        return [(" polar", whole)]
    D = f.directions[0]
    along = q / np.linalg.norm(q) @ D
    size = np.linalg.norm(along) / np.linalg.norm(D, 2)
    if size < 1e-6:
        return [(" TO", whole)]
    P = np.outer(along, along) / (along @ along)
    return [(" LO" if size > 1 - 1e-6 else " oblique", P)] + (
        [(" TO", whole - P)] if f.dimension > 1 else [])


# Neutrons --------------------------------------------------------------------------------------
def _nearest(structure, Q):
    """The k of the first zone that Q belongs to: Q less the nearest reflection."""
    zero = Vibrations(structure).analysis
    base = np.round(Q)
    near = [base + d for d in product(range(-2, 3), repeat=3)]
    G = min((g for g in near if zero._equivalent(g)), key=lambda g: (
        round(np.linalg.norm((Q - g) @ structure.cell.reciprocal), 6), (-g).tolist()))
    return Q - G


def _places(v, most):
    """[(Q, how many alike)]: the points G + k up to |Q| = `most`, one of those that the
    operations keeping k or turning it round relate."""
    st = v.structure
    B = 2 * np.pi * st.cell.reciprocal
    reach = np.ceil(most / 2 / np.pi * st.cell.lengths + abs(v.k)).astype(int) + 1
    if np.prod(2. * reach + 1) > 2e6:
        raise ValueError("--qmax: too many reflections; a smaller one, please")
    H = np.array(list(product(*[range(-n, n + 1) for n in reach])), float)
    H = H[[v.analysis._equivalent(h) for h in H]] if len(H) < 5e4 else \
        H[abs(np.exp(2j * np.pi * H @ v.analysis.centring.T).mean(axis=1) - 1) < 1e-6]
    Q = H + v.k
    size = np.linalg.norm(Q @ B, axis=1)
    keep = (size <= most + 1e-9) & (size > 1e-9)
    Q, size = Q[keep], size[keep]
    turns = [op.R3 for op in v.analysis.keep] + [-op.R3 for op in v.analysis.keep]
    if len(v.analysis.flip):
        turns += [op.R3 for op in v.analysis.flip] + [-op.R3 for op in v.analysis.flip]
    out, seen = [], set()
    for n in sorted(range(len(Q)), key=lambda n: (round(size[n], 5),
                                                  (-np.round(Q[n], 5)).tolist())):
        if tuple(np.round(Q[n], 4) + 0.0) in seen:
            continue
        alike = {tuple(np.round(Q[n] @ R, 4) + 0.0) for R in turns}
        seen |= alike
        out.append((Q[n], sum(v.reachable(q) for q in alike)))
    return out


def _neutrons(structure, args):
    asked = [_numbers(q, "--neutron") for q in args.neutron or ()]
    jobs = []
    if args.k:
        v = Vibrations(structure, _numbers(args.k, "-k"))
        for q in asked:
            if not v.reachable(q):
                raise ValueError(f"--neutron {_short(q)}: not k {_short(v.k)} plus a reflection")
        jobs = [(v, [(q, None) for q in asked])]
    else:
        for q in asked:
            k = _nearest(structure, q)
            job = next((j for j in jobs if abs(j[0].k - k).max() < 1e-6), None)
            if job is None:
                jobs.append(job := (Vibrations(structure, k), []))
            job[1].append((q, None))
    if args.qmax:
        if not args.k:
            jobs.append((Vibrations(structure), []))
        jobs[0 if args.k else -1][1].extend(_places(jobs[0 if args.k else -1][0], args.qmax))
    print("inelastic neutron scattering: percent of the sum of |F|^2 of all modes, the same "
          "whatever the forces are; 0: extinct. The factors 1/frequency, of temperature and of "
          "Debye and Waller are left out")
    for v, places in jobs:
        shown = [f for f in v.families if f.count]
        heads = [_title(f) for f in shown]
        width = [max(5, len(h)) for h in heads]
        print(f"k = {_short(v.k)}")
        print(f"  {'Q':22s} |Q| (1/A)  " + " ".join(f"{h:>{w}s}" for h, w in zip(heads, width))
              + ("  alike" if any(n for _, n in places) else ""))
        seen = np.zeros(len(shown))
        for q, alike in places:
            part = 100 * v.neutron(q)[[f.count > 0 for f in v.families]]
            seen = np.maximum(seen, part)
            size = 2 * np.pi * np.linalg.norm(q @ structure.cell.reciprocal)
            print(f"  {_short(q):22s} {size:9.4f}  " + " ".join(
                f"{'0' if p < 1e-6 else f'{p:.1f}':>{w}s}" for p, w in zip(part, width))
                + (f"  {alike:5d}" if alike else ""))
        never = [h for h, s in zip(heads, seen) if s < 1e-6]
        if args.qmax and never and places:
            print("  nowhere in this list: " + ", ".join(never))


# A transition ----------------------------------------------------------------------------------
def _through(parent, args):
    child = structure_of(args.to, args.to_phase)
    P = args.axes and parse_axes(args.axes)
    origin = args.origin and _origin(args.origin)
    f = Followed(Modes(parent, child, P, origin))
    print(f"to the cell {axes_name(f.modes.P)}, origin "
          + ", ".join(f"{v:.6g}" for v in f.modes.origin) + " of the parent. What the modes of "
          "the parent become at k = 0 of the distorted structure, for one frequency")
    rows = []
    for (n, m), into in f.table.items():
        v, g = f.stars[n][0], f.stars[n][0].families[m]
        light = [w for w, yes in (("infrared", "infrared"), ("Raman", "raman")) if any(
            getattr(h, yes) and c for h, c in zip(f.child.families, into))]
        before = [w for w, yes in (("infrared", g.infrared), ("Raman", g.raman)) if yes]
        new = [w for w in light if w not in before]
        rows.append((_short(v.k), _title(g), str(g.count), " + ".join(
            (f"{c} " if c > 1 else "") + h.symbol for h, c in zip(f.child.families, into) if c),
            ("now " + ", ".join(new)) if new else ""))
    width = [max(len(r[i]) for r in rows + [("k", "modes", "number", "", "")]) for i in range(4)]
    for r in [("k", "modes", "number", "become", ""), *rows]:
        print("  " + "  ".join(f"{t:{w}s}" for t, w in zip(r, width))
              + (f"  {r[4]}" if r[4] else ""))
    print("at k = 0 of the distorted structure")
    _table(f.child, False)


def run(args):
    structure = structure_of(args.structure, args.phase)
    if structure.group.modulated:
        raise ValueError("vibrations are sorted for ordinary structures, and this one is modulated")
    if (args.axes or args.origin or args.to_phase) and not args.to:
        raise ValueError("--axes, --origin and --to-phase are for --to")
    if args.neutron or args.qmax:
        if args.porto or args.to:
            raise ValueError("neutrons, --porto and --to: one at a time")
        _neutrons(structure, args)
        return 0
    v = Vibrations(structure, _numbers(args.k, "-k") if args.k else np.zeros(3))
    if (args.porto or args.to) and not v.zero:
        raise ValueError("--porto and --to start at k = 0; leave out -k")
    _table(v)
    if v.zero and not args.to:
        _tensors(v)
    if args.porto:
        _porto(v, args.porto)
    if args.to:
        _through(structure, args)
    return 0


def add(sub):
    c = sub.add_parser("phonons", help="the lattice vibrations by symmetry: how many of each kind, "
                       "seen by infrared light, Raman scattering and neutrons, and through a "
                       "transition")
    c.add_argument("structure", help="a CIF or a project")
    c.add_argument("-k", metavar="KX,KY,KZ", help="wave vector, such as 1/2,0,0; without it k = 0. "
                   "Before a minus sign: -k=-1/2,0,0")
    c.add_argument("--porto", nargs="+", metavar="GEOMETRY", help="which modes Raman scattering "
                   "shows in these, in Porto's notation: \"z(xy)-z\"; x' and y' are x and y turned "
                   "by 45 degrees about z")
    c.add_argument("--neutron", nargs="+", metavar="H,K,L", help="which modes neutrons see at "
                   "these points, such as 2.5,0,0, and which are extinct there")
    c.add_argument("--qmax", type=float, metavar="Q", help="the same at all points of k up to this "
                   "|Q| = 4 pi sin(theta) / wavelength (1/A)")
    c.add_argument("--to", metavar="STRUCTURE", help="CIF or project of the structure after a "
                   "transition: what the modes become there")
    c.add_argument("--axes", help="with --to: of its cell in those of the first structure, such as "
                   "a+c,a-c,2b; without it the cell with the smallest displacements is found")
    c.add_argument("--origin", help="with --to: of that cell, such as 1/2,0,1/2")
    c.add_argument("--phase", help="of the project, if it has several")
    c.add_argument("--to-phase", help="the same for a project after --to")
    c.set_defaults(run=run)
