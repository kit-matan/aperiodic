"""The command `tables`: torsion angles, least-squares planes and stacked rings, with esds."""
from __future__ import annotations

from . import answers
from .project import number
from .tables import Tables, chains_of, plane_lines, wanted


def tables(args):
    from .__main__ import _of_t, geometry_of
    g = geometry_of(args)
    st, t = g.structure, Tables(g)
    given = {"torsions": [], "planes": [], "values": []}
    if args.torsions is not None:
        given["torsions"] = [args.torsions] if args.torsions else "all"
    if args.plane:
        given["planes"] = [{"atoms": args.plane, "with": args.off or []}]
    elif args.off:
        raise ValueError("--off names atoms whose distance from a --plane is listed")
    if args.of:
        given["values"] = args.of
    rings = args.rings is not None
    if not rings and not any(given.values()):
        given = st.tables or {"torsions": "all"}
        rings = not st.tables
    asked = wanted(st, given)
    order = (1, 0, 2) if g.modulated else (1,)
    if g.modulated:
        print("mean, smallest and largest over t")

    def line(what, value, unit=""):
        print(f"  {what:36s}" + "".join(f"{number(*value[k]):>13s}" for k in order) + unit)

    chains = None if asked["torsions"] == "all" else chains_of(t, asked["torsions"])
    if chains is None or chains:
        found = t.torsions(chains, hydrogen=args.with_hydrogen) if chains is None else \
            t.torsions(chains)
        print("torsion angles, in degrees" if found else "no torsion angles: no four atoms are "
              "bonded in a row")
        for chain, value in found:
            names = [t.name(s) for s in chain]
            line(" - ".join(names), value)
            answers.note(torsions=[{"atoms": names, **_of_t(value, g.modulated)}])
    if asked["values"]:
        print("distances in A, angles and torsion angles in degrees, chiral volumes in A^3")
    for row in asked["values"]:
        spots = [t.named(a) for a in row]
        value = t.measure(spots) if len(spots) > 1 else t.chiral_volume(spots[0].atom)[1]
        if value is None:
            print(f"  {' - '.join(row)}: these atoms are never there together")
            continue
        line(" - ".join(row), value)
        answers.note(values=[{"atoms": row, **_of_t(value, g.modulated)}])
    if asked["planes"]:
        print("distances from least-squares planes, x, y and z in fractions of the cell")

        def note(plane, angle):
            answers.note(planes=[{
                "atoms": [t.name(s) for s in plane.atoms], "equation": [*plane.equation, plane.s],
                "rms": plane.rms, **({"angle_to_the_one_before": _of_t(angle, False)} if angle
                                     else {}),
                "distances": [{"atom": t.name(s), **_of_t(v, g.modulated)}
                              for s, v in plane.rows]}])
        print("\n".join("  " + v for v in plane_lines(t, asked["planes"], note)))
    if rings:
        _rings(t, args.rings or 4.2, note=answers.note)
    return 0


def _rings(t, reach, note):
    from .__main__ import _of_t
    if not reach > 0:
        raise ValueError("--rings is followed by a distance in Angstrom")
    rings = t.rings()
    print("flat rings of five and six atoms" if rings else "no flat rings of five or six atoms")
    for k, ring in enumerate(rings, 1):
        atoms = [t.name(s) for s in ring]
        print(f"  R{k:<3d} {' '.join(atoms)}")
        note(rings=[{"name": f"R{k}", "atoms": atoms}])
    if not rings:
        return
    found = t.stacks(rings, reach)
    print(f"rings with their centres closer than {reach:g} A, within 30 degrees of parallel: "
          "distance of the centres,\nangle of the planes, distance of the second centre from the "
          "first plane, shift along it" if found else f"no rings stacked closer than {reach:g} A")
    for s in found:
        k = next(k for k, ring in enumerate(rings, 1) if ring is s.first)
        two = next(j for j, ring in enumerate(rings, 1)
                   if {v.atom for v in ring} == {v.atom for v in s.second})
        where = t.code(s.second[0])
        print(f"  R{k} ... R{two} {where:10s}" + "".join(
            f"{number(*v[1]):>13s}" for v in (s.distance, s.angle, s.height, s.shift))
            + f"   {t.name(s.second[0])}")
        note(stacks=[{"rings": [f"R{k}", f"R{two}"], "second_begins_with": t.name(s.second[0]),
                      **{key: _of_t(v, t.g.modulated) for key, v in (
                          ("distance", s.distance), ("angle", s.angle), ("height", s.height),
                          ("shift", s.shift))}}])


def add(sub):
    c = sub.add_parser("tables", help="torsion angles, least-squares planes, stacked rings, and any "
                       "distance or angle, with uncertainties")
    c.add_argument("project", help="without options: what its block `tables` names, or, if it has "
                   "none, all torsion angles and rings")
    c.add_argument("--phase", help="name of the phase, for a powder with several")
    c.add_argument("--torsions", nargs="*", metavar="ATOM",
                   help="torsion angles along this chain of atoms; without atoms all of them")
    c.add_argument("--with-hydrogen", action="store_true",
                   help="also those that hydrogens take part in")
    c.add_argument("--plane", nargs="+", metavar="ATOM", help="the least-squares plane through "
                   "these atoms; an equivalent one is 'N1 7_555'")
    c.add_argument("--off", nargs="+", metavar="ATOM",
                   help="also list how far these are from the plane")
    c.add_argument("--of", nargs="+", action="append", metavar="ATOM",
                   help="the distance of two atoms, the angle of three, the torsion angle of four, or "
                        "the chiral volume of one; may be given several times")
    c.add_argument("--rings", nargs="?", const=4.2, type=float, metavar="A",
                   help="flat rings, and which are stacked with their centres closer than this "
                        "(4.2)")
    c.set_defaults(run=tables)
