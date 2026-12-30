"""aperiodic spin: the symmetry of a magnetic structure without spin-orbit coupling."""
from __future__ import annotations

import numpy as np

from .lookup import expression
from .modes_commands import structure_of
from .spin_groups import (MOMENTS, MOST_WAVE, PLACES, WAVES, SpinGroup, direction, polynomial,
                          spin_part, spin_rotations)
from .tensors import Kind

# name, without spin-orbit coupling, with it, letter, meaning
PROPERTIES = (
    ("magnetisation", "M", "aeV", "M", "net moment of the spins: M_i"),
    ("orbital", "aeV", "aeV", "L", "net orbital moment"),
    ("hall", "a{V2}", "a{V2}", "s", "anomalous Hall conductivity, and the Kerr effect"),
    ("magnetoelectric", "MV", "aeV2", "a", "linear magnetoelectric effect of the spins: "
     "M_i = a_ij E_j"),
    ("piezomagnetic", "M[V2]", "aeV[V2]", "q", "piezomagnetic effect of the spins: "
     "M_i = q_ijk s_jk"),
    ("spin-current", "MV2", "aeV3", "z", "spin current that turns round with the moments: spin i "
     "along j for a field along k (splitter)"),
    ("spin-hall", "aMV2", "eV3", "h", "spin current that does not: the ordinary spin Hall effect"),
)


def spin(args):
    st = structure_of(args.model, args.phase)
    g = SpinGroup.of(st, args.places, args.moments)
    if g.own_axes:
        a = g.cell.parameters
        print("the symmetry does not keep the given cell; axes, operations and indices below are "
              "those of the primitive cell\n  " + " ".join(f"{v:.4f}" for v in a[:3]) + "  "
              + " ".join(f"{v:.3f}" for v in a[3:]))
    _order(g)
    _groups(g)
    if args.operations:
        _operations(g)
    _splitting(g)
    _moments(g)
    _reflections(g)
    _properties(g, args.tensor)
    return 0


def _order(g):
    if g.dimension == 1:
        text = f"collinear, moments along {direction(g.normal, g.cell)}"
    elif g.dimension == 2:
        text = f"coplanar, moments across {direction(g.normal, g.cell)}"
    else:
        text = "neither on a line nor in a plane"
    print(f"moments: {text}")
    if g.dimension < 3:
        print("  (exchange alone does not say how this " + ("line" if g.dimension == 1 else "plane")
              + " lies in the crystal)")
    if g.moved > 5e-4:
        print(f"  the refined moments are up to {g.moved:.3f} uB from exact symmetry")


def kind(g):
    """What sort of magnet it is, in words."""
    if g.dimension == 1:
        turned = [op for op in g.operations if op.time < 0]
        if not turned:
            return ("ferromagnet or ferrimagnet: no operation takes a moment into the opposite one")
        if any(abs(abs(op.R3.trace()) - 3) < 1e-6 for op in turned):
            return "antiferromagnet with twofold degenerate bands"
        return f"altermagnet, {WAVES[g.waves[0][0]]} wave" if g.waves else \
            f"altermagnet of a wave above the order {MOST_WAVE}"
    if len(g.net()):
        return "with a net moment"
    odd = [WAVES[n] for n, _, _ in g.waves]
    return "antiferromagnet with " + (f"split bands, {' and '.join(odd)} wave" if odd else
                                      "twofold degenerate bands")


def _named(ops, cell):
    import spglib
    seen = {op.R3.tobytes() + np.round(op.v[:3], 4).tobytes(): op for op in ops}.values()
    found = spglib.get_spacegroup_type_from_symmetry(
        np.array([op.R3 for op in seen], dtype="intc"), np.array([op.v[:3] for op in seen]),
        lattice=cell.direct, symprec=1e-3)
    return (found.number, found.international_short) if found else (0, "?")


def _groups(g):
    from .magnetic_groups import identify
    from .symmetry import Operation
    print(f"kind: {kind(g)}")
    whole, quiet = _named(g.operations, g.cell), _named(g.quiet, g.cell)
    it, ik = g.indices
    print("spin group, without spin-orbit coupling")
    print(f"  symmetry of the crystal in it            {whole[0]:3d}  {whole[1]}")
    print(f"  of this, without any turn of the moments {quiet[0]:3d}  {quiet[1]}")
    print(f"  index {it * ik}: {it} for the rotations, {ik} for the translations")
    if g.dimension == 1:
        reversing = [Operation(op.R, op.v, op.time) for op in g.operations]
        if any(op.time < 0 for op in reversing):
            print("  primes where the moments are reversed:   "
                  + str(identify(reversing, g.cell.direct, 1e-3).symbol))
        print("  and any turn about the line of the moments, any mirror that contains it")
    else:
        print(f"  turns of the moments: {spin_rotations([op.spin for op in g.operations])}"
              + ("" if all(op.time > 0 for op in g.operations) else ", some with time reversal")
              + (", and the mirror of their plane" if g.dimension == 2 else ""))
    ops = [op for op, _ in g.with_coupling]
    name = identify(ops, g.cell.direct, 1e-3)
    print(f"magnetic group, with spin-orbit coupling\n  {name}")
    n, many = len(ops), len(g.operations)
    if n < many:
        print(f"  {n} of the {many} operations are left")


def _operations(g):
    left = {id(op.R) for op, _ in g.with_coupling}
    print("operations and what they do to the moments; * those of the magnetic group; ' with time "
          "reversal")
    for op in g.operations:
        what = {1: "kept", -1: "reversed"}[op.time] if g.dimension == 1 else \
            spin_part(op.spin, g.cell)
        place = str(op).rsplit(",", 2)[0]
        for old, new in (("x1", "x"), ("x2", "y"), ("x3", "z")):
            place = place.replace(old, new)
        print(f"  {'*' if id(op.R) in left else ' '} {place:28s} {what}")


def _splitting(g):
    print("bands without spin-orbit coupling, of electrons and, for collinear moments, of magnons")
    if not g.waves:
        print("  up and down have the same energy at every k" if abs(g.spin_at_k).max() < 1e-6
              else f"  split, but not up to the order {MOST_WAVE}")
        return
    print("  energy of a spin near k = 0; x along a, z along c*, y perpendicular to both")
    n = 0
    for order, rows, places in g.waves:
        name = WAVES[order]
        if g.dimension == 1:
            along = g.normal / g.normal[np.argmax(abs(g.normal))]
            rows = rows.reshape(len(rows), 3, -1) @ np.eye(len(places))
            rows = np.einsum("nip,i->np", rows, along) / (along @ along)
            texts = [polynomial(r / r[np.argmax(abs(r) > 1e-6)], places) for r in rows]
            if order == 0:
                print(f"  {name} wave: split everywhere, as in any ferromagnet")
                continue
            print(f"  {name} wave: up - down = " + " + ".join(
                f"{chr(65 + n + i)}*({t})" for i, t in enumerate(texts)))
            n += len(texts)
            _where(g, rows, places)
            continue
        print(f"  {name} wave, {len(rows)} free:")
        for row in rows:
            parts = row.reshape(3, -1)
            print(f"    {chr(65 + n)}: " + ", ".join(
                f"{'xyz'[i]}: {polynomial(p, places)}" for i, p in enumerate(parts)
                if abs(p).max() > 1e-6))
            n += 1


def _where(g, rows, places):
    """Where the splitting vanishes, and where it is largest."""
    planes = []
    B = np.linalg.inv(g.cell.reciprocal)
    for S, Q in g.reciprocal_action:
        flips = S @ g.normal @ g.normal < 0
        M = Q if np.linalg.det(Q) < 0 else -Q               # the splitting is even in k
        if flips and abs(np.trace(M) - 1) < 1e-6:
            value, vector = np.linalg.eigh((M + M.T) / 2)
            u = vector[:, 0] @ B                            # hkl normal to the plane
            text = _simple(u)
            if text and text not in planes:
                planes.append(text)
    if planes:
        print(f"    no splitting in the planes through k = 0 across {', '.join(sorted(planes))}*")
    if len(rows) > 1:
        return
    best = (0, None)
    n = np.array([h for h in np.ndindex(9, 9, 9)]) - 4
    n = n[(n != 0).any(axis=1) & (np.gcd.reduce(n, axis=1) == 1)]
    k = n @ g.cell.reciprocal
    k /= np.linalg.norm(k, axis=1)[:, None]
    size = abs(k[:, places].prod(axis=2) @ rows[0])
    top = np.nonzero(size > size.max() * .999)[0]
    best = n[min(top, key=lambda i: (abs(n[i]).sum(), (n[i] < 0).sum(), tuple(-n[i])))]
    print(f"    largest near the direction ({' '.join(map(str, best))})")


def _simple(u):
    u = u / abs(u).max()
    for k in range(1, 9):
        if abs(u * k - np.round(u * k)).max() < 1e-3 * k:
            u = np.round(u * k).astype(int)
            u = u * np.sign(u[np.nonzero(u)[0][0]])
            return "(" + " ".join(map(str, u.tolist())) + ")"
    return ""


def _free(rows, g):
    if len(rows) == 3:
        return "any"
    if not len(rows):
        return "none"
    if len(rows) == 1:
        return "along " + direction(rows[0], g.cell)
    return "in the plane across " + direction(np.cross(*rows), g.cell)


def _moments(g):
    free, tied = g.free_moments(), g.free_moments(coupling=True)

    def names(members):
        return ", ".join(dict.fromkeys(g.labels[i] for i in members))
    print("free moments of the atoms in the primitive magnetic cell")
    for title, sets in (("without coupling", free), ("with coupling", tied)):
        print(f"  {title}: {sum(len(rows) for _, rows in sets)} free in all")
        for members, rows in sets:
            print(f"    {names(members)} ({len(members)} atom{'s' * (len(members) > 1)}): {_free(rows, g)}")
    net = g.net()
    print("  net moment without coupling: " + ("0" if not len(net) else _free(net, g)))
    relations = g.relations()
    if relations:
        print("  exchange alone ties these atoms (components along a, b and c):")
        for name, first, M in relations:
            source = [f"{first}.m{x}" for x in "xyz"]
            text = expression(M.T, np.zeros(3), source).split(",")
            print(f"    {name}.mx, .my, .mz = {', '.join(text)}")


def _reflections(g):
    looks = g.lookup(), g.lookup(coupling=True)
    zones = {}
    for look in looks:
        rows = {zone.label: zone.rows for zone in look.zones}
        for name, _ in look.conditions(magnetic=True):
            zones.setdefault(name, rows[name])
    print("conditions for magnetic reflections, with the present direction of the moments")
    if not zones:
        print("  none")
        return
    table = [(name, *(look.on_zone(rows) or "all" for look in looks))
             for name, rows in sorted(zones.items(), key=lambda z: -len(z[1]))]
    width = max(16, *(len(row[1]) for row in table))
    print(f"  {'':10s} {'without coupling':{width}s}  with coupling")
    for name, a, b in table:
        print(f"  {name:10s} {a:{width}s}  {b}" + ("  *" if a != b else ""))


def _properties(g, chosen):
    known = {name: (free, tied, letter, text) for name, free, tied, letter, text in PROPERTIES}
    print("properties: numbers of free components")
    print(f"  {'':16s} {'without':>8s} {'with coupling':>14s}")
    for name, (free, tied, _, text) in known.items():
        print(f"  {name:16s} {len(g.tensor(free)):8d} {len(g.tensor(tied, True)):14d}  {text}")
    for name in chosen or ():
        if name in known:
            free, tied, letter, _ = known[name]
        else:
            free = tied = Kind(name).text
            letter = "t"
        print(f"{name}; axes: x along a, z along c*, y perpendicular to both")
        for title, form in (("without coupling", g.tensor(free, False, letter)),
                            ("with coupling", g.tensor(tied, True, letter))):
            print(f"  {title}, {len(form)} free")
            for line in form.lines():
                print(f"    {line}")


def add(sub):
    c = sub.add_parser("spin", help="the spin group of a magnetic structure: what exchange alone "
                       "allows, without spin-orbit coupling; altermagnets, free moments, "
                       "reflections and properties, next to the magnetic group")
    c.add_argument("model", help="a project or a magnetic CIF")
    c.add_argument("--phase", help="of a project with several")
    c.add_argument("--places", type=float, default=PLACES, metavar="A",
                   help=f"how far an atom may be from its symmetric place (default {PLACES} A)")
    c.add_argument("--moments", type=float, default=MOMENTS, metavar="UB",
                   help="how far a moment may be from its symmetric value; larger than a canting "
                   f"for the symmetry without it (default {MOMENTS} uB)")
    c.add_argument("--operations", action="store_true", help="list the operations")
    c.add_argument("--tensor", action="append", metavar="PROPERTY", help="the form of a property: "
                   + ", ".join(p[0] for p in PROPERTIES) + "; or a Jahn symbol with M for an index "
                   "of spins, such as \"[V2]M\". Again for further ones")
    c.set_defaults(run=spin)

