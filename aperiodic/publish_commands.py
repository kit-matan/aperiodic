"""The command `publish`: the whole refinement as one CIF."""
from __future__ import annotations

from pathlib import Path

from . import archive
from .project import PowderProject, Project
from .publish import Information, crystal, powder, questionnaire, write


def _as_it_is(r, path):
    """The result without any change of the parameters, but with the largest shift that one cycle
    more would bring; that is tried on a copy."""
    result = r.evaluate()
    if result.n_parameters:
        p = Project.load(path)
        copy = p.refinement() if isinstance(p, PowderProject) else p.refinement(p.reflections()[0])
        result.max_shift = copy.refine(cycles=1).max_shift
    return result


def publish(args):
    path = Path(args.project)
    p = Project.load(path)
    of_powder = isinstance(p, PowderProject)
    out = Path(args.output or path.with_name(path.stem + "_full.cif"))
    if args.write_information:
        file = Path(args.write_information)
        if file.exists():
            raise ValueError(f"{file} exists already")
        if of_powder:
            several = len(p.doc["patterns"]) > 1
            write(file, questionnaire([ph.name for ph in p.phases], [
                b.get("name", str(k + 1) if several else "")
                for k, b in enumerate(p.doc["patterns"])]))
        else:
            write(file, questionnaire(crystal=True))
        print(f"wrote {file}; put what you know in place of the question marks, and give it with "
              "--information")
        return 0
    files = args.information or [p.folder / f for f in p.information]
    info = Information(files)
    title = p.doc.get("title", path.stem)
    if of_powder:
        if not p.phases:
            raise ValueError("this project has no phase")
        r = p.refinement()
        if any(ph.lebail for ph in r.phases):        # their intensities are not in the project
            result = r.refine(cycles=p.settings.get("cycles", 50))
        else:
            result = _as_it_is(r, path)
        text, notes = powder(r, result, title, info, args.tolerance)
        print(f"Rwp {result.Rwp:.4f}, S {result.goof:.3f}")
    else:
        from .__main__ import chosen_set, difference_density
        data, stats = p.reflections()
        r = p.refinement(data)
        result = _as_it_is(r, path)
        text, notes = crystal(r, result, title, info, args.tolerance, cell_esd=p.cell_esd,
                              difference=difference_density(chosen_set(p, r, None)),
                              project=p, stats=stats)
        print(f"R1 {result.R1:.4f}, wR2 {result.wR2:.4f}, S {result.goof:.3f}")
    if result.max_shift > 0.1:
        notes.insert(0, f"not refined to the end: one cycle more would shift a parameter by "
                     f"{result.max_shift:.1f} of its esd")
    if not args.without_files:
        text += "\n".join(archive.files(path, p, notes)) + "\n"
    write(out, text)
    for note in notes:
        print(f"note: {note}")
    print(f"wrote {out}")
    return 0


def unpacked(args):
    for path in archive.unpack(args.cif, args.output or Path(args.cif).with_suffix("")):
        print(f"wrote {path}")
    return 0


def add(sub):
    c = sub.add_parser(
        "publish", help="the whole refinement as one CIF: structure, distances, reflections and "
        "the measured points, with what you tell of the sample and the instrument")
    c.add_argument("project", help="a refined project")
    c.add_argument("-o", "--output", help="the CIF (_full.cif beside the project)")
    c.add_argument("--information", nargs="+", metavar="FILE",
                   help="files of information, later ones first in rank; without it those that the "
                        "project names")
    c.add_argument("--write-information", metavar="FILE",
                   help="write an empty file of information with the usual questions, and stop")
    c.add_argument("--tolerance", type=float, default=0.4, metavar="A",
                   help="list distances up to the sum of the covalent radii plus this (0.4)")
    c.add_argument("--without-files", action="store_true",
                   help="leave out the project and the measured reflections, with which anyone can "
                        "repeat the refinement (see `unpack`)")
    c.set_defaults(run=publish)
    c = sub.add_parser("unpack", help="write the files of the refinement that a CIF holds: the "
                       "project and data of `publish`, or SHELXL's .res, .hkl and .fab")
    c.add_argument("cif", help="a CIF of `publish`, of SHELXL, or from a database")
    c.add_argument("-o", "--output", metavar="FOLDER",
                   help="where to (a folder with the name of the CIF beside it)")
    c.set_defaults(run=unpacked)
