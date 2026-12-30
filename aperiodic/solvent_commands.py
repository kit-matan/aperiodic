"""The command `solvent`: the scattering of a disordered solvent, found from the data."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import answers
from .solvent import Search, Solvent, rescale
from .voids import radii_given

LOW = 0.15                    # sin(theta)/lambda below which a solvent scatters most
UNITS = {"xray": "electrons", "neutron": "fm", "electron": "A"}


def solvent(args):
    """Rounds of a search for the solvent and a refinement of the atoms, until both stay."""
    from .__main__ import output_name, show_sets
    from .project import PowderProject, Project, dump, with_paths
    p = Project.load(args.project)
    if isinstance(p, PowderProject) or p.sets or p.experiment:
        raise ValueError("`solvent` needs one set of data of a single crystal, without the "
                         "'dynamical' block: the method takes an intensity for each reflection")
    if args.rounds < 1:
        raise ValueError("--rounds is at least 1")
    radii = radii_given(args.radii)
    data, stats = p.reflections()
    st = p.structure
    st.solvent = None                     # one that was found before does not count
    show_sets(p, data, stats)
    r = p.refinement(data)
    rescale(r, r.calculate()[0])
    before = r.statistics(r.calculate()[0])
    print(f"the atoms alone, as given: R1 {before['R1']:.4f}, wR2 {before['wR2']:.4f}")
    unit = UNITS[st.radiation]
    held = None
    for number in range(1, args.rounds + 1):
        search = Search(r, args.probe, args.step, radii, args.smallest)
        search.cycles()
        res = r.refine(cycles=args.cycles or p.settings.get("cycles", 50))
        found = np.array(search.found())
        print(f"round {number}: {', '.join(f'{v:.1f}' for v in found)} {unit} in "
              f"{'the void' if len(found) == 1 else 'one void of each kind'}; R1 {res.R1:.4f}, "
              f"wR2 {res.wR2:.4f}, S {res.goof:.3f}" + ("" if res.converged else
                                                        ", NOT CONVERGED"), flush=True)
        steady = held is not None and len(held) == len(found) and \
            (abs(found - held) <= np.maximum(0.01 * abs(found), 0.1)).all()
        held = found
        if steady and res.converged:
            break
    else:
        steady = False
    done = steady and res.converged
    voids = _show(search, found, unit)
    _doubts(search, found, done, unit)
    out = output_name(args) if args.output else \
        Path(Path(args.project).with_suffix("").as_posix() + "_solvent")
    out.parent.mkdir(parents=True, exist_ok=True)
    Solvent.write(f"{out}.fab", search.H, search.F,
                  "h k l A B of the disordered solvent, by the method of van der Sluis & Spek "
                  "(1990), Acta Cryst. A46, 194")
    doc = with_paths(p.updated(r), p.folder, out.parent)
    doc["solvent"] = {"file": f"{out.name}.fab", "voids": voids}
    dump(doc, f"{out}.yaml")
    answers.note(converged=done, before={k: before[k] for k in ("R1", "wR2")}, R1=res.R1,
                 wR2=res.wR2, S=res.goof, voids=voids, unit=unit)
    print(f"wrote {out}.yaml, {out}.fab; `refine {out}.yaml` goes on with them")
    return 0 if done else 1


def _show(search, found, unit):
    out, total = [], 0.0
    print(f"  {'number':>6s}{'volume/A^3':>12s}{unit:>12s}{'A^3 for one':>13s}  centre")
    for c, amount in zip(search.cavities, found):
        total += c.alike * amount
        print(f"  {c.alike:6d}{c.volume:12.1f}{amount:12.1f}"
              f"{c.volume / amount if amount > .05 else np.nan:13.2f}  "
              + " ".join(f"{v:.4f}" for v in c.centre))
        out.append({"x": [round(float(v), 4) for v in c.centre], "alike": int(c.alike),
                    "volume": round(float(c.volume), 1), "scattering": round(float(amount), 1)})
    print(f"in the cell {total:.1f} {unit}")
    return out


def _doubts(search, found, done, unit):
    """What keeps the numbers from being believed."""
    said = []
    if not done:
        said.append("the solvent and the atoms have not settled: more --rounds, or a better "
                    "structure first")
    low = search.structure.cell.stol(search.H) < LOW
    gone = low & ~search.measured
    if gone.any():
        share = (abs(search.F[gone]) ** 2).sum() / max((abs(search.F[low]) ** 2).sum(), 1e-30)
        said.append(f"{gone.sum()} of the {low.sum()} unique reflections with d above "
                    f"{0.5 / LOW:.1f} A were not measured, and {100 * share:.0f} % of the "
                    f"solvent's scattering there is in them: the {unit} in the "
                    "voids rest on that guess")
    if (found < 0).any() and unit == "electrons":
        said.append("a void holds less than nothing: the scale or the absorption is wrong, or "
                    "something in the structure is")
    for sentence in said:
        print(f"NOTE: {sentence}")
    answers.warn(*said)


def add(sub):
    c = sub.add_parser("solvent", help="a disordered solvent that cannot be described with atoms: "
                       "its electrons in the voids of a crystal, and its structure factors for "
                       "the refinement of the rest (the method that is known as SQUEEZE)")
    c.add_argument("project")
    c.add_argument("--probe", type=float, default=1.2, metavar="A", help="radius of the ball that "
                   "must find room in a void (1.2)")
    c.add_argument("--step", type=float, default=0.2, metavar="A", help="of the grid (0.2)")
    c.add_argument("--radii", nargs="+", metavar="NAME=A", help="radii of elements or atoms in "
                   "place of the van der Waals radii, such as O=1.35")
    c.add_argument("--smallest", type=float, default=20.0, metavar="A^3", help="leave out voids "
                   "with less volume (20; a water molecule in a hydrogen bond needs 40)")
    c.add_argument("--rounds", type=int, default=10, help="at most so many rounds of a search and "
                   "a refinement (10)")
    c.add_argument("--cycles", type=int, help="at most so many cycles of each refinement")
    c.add_argument("-o", "--output", help="name of the new project, without .yaml "
                   "(<project>_solvent)")
    c.set_defaults(run=solvent)
