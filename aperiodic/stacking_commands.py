"""aperiodic stacking: crystals built of layers with stacking faults."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .cif import convert
from .plots import plot_area, plot_faults, plot_layers, plot_rods
from .powder import average_cell
from .project import PowderProject, Project, dump, structure_from
from .simulate import Simulation
from .stacking import Layer, Stacked, Step, layer_of


def _open(path, name):
    """The project, if it is one of stacked layers, and the structure."""
    if path.suffix.lower() not in (".yaml", ".yml"):
        return None, structure_from(convert(path)[0])
    project = Project.load(path)
    if not isinstance(project, PowderProject):
        return None, project.structure
    having = [ph for ph in project.phases if ph.structure.atoms and not ph.lebail]
    stacked = [ph for ph in having if ph.stacked]
    chosen = [ph for ph in having if ph.name == name] if name else stacked or having
    if len(chosen) != 1:
        raise ValueError("name the phase with --phase: " + ", ".join(ph.name for ph in having))
    return project if chosen[0].stacked else None, chosen[0]


def _laue(structure):
    """The highest class that its cell is sure to have with c normal to the layers."""
    a, b, _, alpha, beta, gamma = average_cell(structure.group, structure.cell.parameters)
    if max(abs(alpha - 90), abs(beta - 90)) > 1e-4:
        return "-1"
    if abs(a - b) < 1e-6 * a and abs(gamma - 120) < 1e-4 and _turns(structure, 3):
        return "-3"
    if abs(a - b) < 1e-6 * a and abs(gamma - 90) < 1e-4 and _turns(structure, 4):
        return "4/m"
    if abs(gamma - 90) < 1e-4 and len({abs(op.R3).tobytes() for op in structure.group.operations}
                                      ) == 1 and _turns(structure, 2) and _turns(structure, 2, 0):
        return "mmm"
    return "-1"


def _turns(structure, n, axis=2):
    """Whether there is an n-fold axis, or its inverse, along a cell axis."""
    trace = {2: -1, 3: 0, 4: 1}[n]
    e = np.eye(3)[axis]
    return any(np.trace(R) * d == trace and np.allclose(R @ e * d, e)
               for op in structure.group.operations
               for R, d in [(op.R3, round(float(np.linalg.det(op.R3))))])


def _convert(args, structure):
    """Write a project whose only layer is a cell of an ordinary structure."""
    if not args.output:
        raise ValueError("this is an ordinary structure: -o FILE.yaml writes a project with it as "
                         "a layer")
    if structure.group.modulated or structure.subsystems:
        raise ValueError("a modulated structure can't be a layer: describe it in a larger cell")
    cell, atoms, shift = layer_of(structure)
    model = Stacked(cell, [Layer("A", atoms)], [Step(0, 0, 1.0, shift)], args.laue
                    or _laue(structure))
    print("\n".join(model.report("a layer")))
    out = Path(args.output).with_suffix(".yaml")
    dump({"title": Path(args.file).stem + ", stacked layers",
          "phases": [model.block("layers")],
          "patterns": [{"wavelength": [1.5405, 1.5443], "ratio": 0.5, "profile": {"W": 0.02},
                        "limits": [5, 90], "background": [50.0], "phases": {"layers": {}}}],
          "refine": {"free": ["layers:scale"]}}, out)
    print(f"wrote {out}: add kinds of layers and steps between them")


def _kinds(model, words):
    names = [la.name for la in model.layers]
    for w in words:
        if w not in names:
            raise ValueError(f"--sequence: '{w}' is none of the layers {', '.join(names)}")
    return [names.index(w) for w in words]


def _view(model, given):
    """Along which u a + v b a drawing looks: where the shifts are seen best."""
    if given:
        if not any(given):
            raise ValueError("--view: two whole numbers u v, not both 0")
        return np.array(given, float)
    flat = np.array([s.shift for s in model.steps]) * [1, 1, 0] @ model.cell.direct
    best = None
    for uv in (0, 1), (1, 0), (1, 1), (1, -1):
        look = uv @ model.cell.direct[:2]
        seen = np.sum((flat @ look) ** 2) / (look @ look)
        if best is None or seen < best[0] - 1e-6:
            best = seen, np.array(uv, float)
    return best[1]


def _area(args, model, out):
    h, k = args.zone
    if not (h or k):
        raise ValueError("--zone: two whole numbers h k, not both 0")
    c = model.cell
    apart, height = (float(np.linalg.norm(c.cartesian_q(v))) for v in ([h, k, 0], [0, 0, 1]))
    top = args.area
    if not top > 0:
        raise ValueError("--area: the largest l, above 0")
    count = max(1, int(1.2 * top * height / apart))
    rods = [(n * apart, *model.along(n * h, n * k, top, 0.02)) for n in range(-count, count + 1)]
    path = f"{out}_area.png"
    plot_area(path, rods, height, f"rods n({h} {k}), n to {count}, l to {top:g}")
    return path


def _rods(args, model, out):
    rods = [(h, k, *model.along(h, k, args.top)) for h, k in args.rod]
    path = f"{out}_rods.txt"
    np.savetxt(path, np.column_stack([rods[0][2], *(r[3] for r in rods)]), fmt="%.6g",
               header="l " + " ".join(f"I({h},{k})" for h, k, *_ in rods))
    plot_rods(f"{out}_rods.png", rods)
    for h, k, x, y in rods:
        crest = 1 + np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (x[1:-1] >= 0)
                                   & (y[1:-1] > 0.02 * y.max()))
        print(f"rod {h} {k}: maxima at l = " + (", ".join(
            f"{x[i]:.3f} ({100 * y[i] / y.max():.0f} %)" for i in crest) or "none"))
    return [path, f"{out}_rods.png"]


def _vary(args, project, phase, out):
    if args.steps < 1:
        raise ValueError("--steps: at least 1")
    names = [n.removeprefix(f"{phase}:").removesuffix(".p") for n in args.vary]
    values = np.linspace(args.start, args.stop, args.steps + 1)
    curves, pattern = [], None
    for value in values:
        project = Project.load(args.file)
        model = next(ph.structure for ph in project.phases if ph.name == phase)
        model.set_probability(names, float(value))
        s = Simulation(project, args.range, args.step)
        pattern = s.patterns[0]
        curves.append(s.curves[0])
        shares = ", ".join(f"{la.name} {100 * g:.1f} %" for la, g in zip(model.layers,
                                                                      model.shares()))
        print(f"{' = '.join(names)} = {value:.4g}: " + ", ".join(
            f"{model.step_name(t)} {t.p:.4g}" for t in model.steps) + f"; {shares}")
    path = f"{out}_series.txt"
    label = "probability of " + ", ".join(names)
    np.savetxt(path, np.column_stack([pattern.x, *curves]), fmt="%.6g",
               header=f"{pattern.axis_name}, then the pattern for each {label}: "
               + " ".join(f"{v:.6g}" for v in values))
    plot_faults(f"{out}_series.png", pattern.x, values, curves, pattern.across, label)
    return [path, f"{out}_series.png"]


def stacking(args):
    """Describe, draw and vary a crystal of layers with stacking faults."""
    path = Path(args.file)
    project, found = _open(path, args.phase)
    wanted = args.area is not None or args.rod or args.vary or args.draw or args.sequence
    if project is None:
        if wanted:
            raise ValueError("this is an ordinary structure; write it as layers first, with -o")
        _convert(args, getattr(found, "structure", found))
        return 0
    if args.laue:
        raise ValueError("--laue is for a structure that is made into a layer")
    model = found.structure
    print("\n".join(model.report(found.name)))
    out = Path(args.output).with_suffix("") if args.output else path.with_suffix("")
    written = []
    if args.draw or args.sequence:
        if args.draw is not None and args.draw < 1:
            raise ValueError("--draw: how many layers")
        shown = [(" ".join(words), _kinds(model, words)) for words in args.sequence or ()]
        if args.draw:
            rng = np.random.default_rng(args.seed)
            shown += [(f"{args.draw} layers at random", model.sequence(args.draw, rng))]
        written.append(f"{out}_layers.png")
        plot_layers(written[-1], model, shown, _view(model, args.view))
    if args.area is not None:
        written.append(_area(args, model, out))
    if args.rod:
        written += _rods(args, model, out)
    if args.vary:
        written += _vary(args, project, found.name, out)
    if written:
        print("wrote " + ", ".join(written))
    return 0


def add(sub):
    c = sub.add_parser("stacking", help="layers with stacking faults: describe, draw, simulate, "
                       "or make a layer of an ordinary structure")
    c.add_argument("file", help="project with a phase of layers; or a CIF or project of an "
                   "ordinary structure, for -o")
    c.add_argument("-o", "--output", metavar="OUT", help="start of the names of the files written; "
                   "for an ordinary structure the project to write")
    c.add_argument("--phase", metavar="NAME", help="which phase, if there are several")
    c.add_argument("--laue", metavar="CLASS", help="Laue class of the new layer, such as -1, -3m "
                   "or 6/mmm; as high as its symmetry is sure to allow if not given")
    c.add_argument("--draw", type=int, metavar="COUNT", help="draw so many layers stacked at "
                   "random")
    c.add_argument("--sequence", action="append", nargs="+", metavar="LAYER",
                   help="draw these layers one on the other; can be given several times")
    c.add_argument("--view", type=int, nargs=2, metavar=("U", "V"), help="draw as seen along "
                   "u a + v b")
    c.add_argument("--seed", type=int, default=0, help="for the random layers")
    c.add_argument("--area", type=float, metavar="L", help="draw the electron diffraction pattern "
                   "of the rods n(h, k) of --zone, up to this l")
    c.add_argument("--zone", type=int, nargs=2, default=[1, 0], metavar=("H", "K"),
                   help="for --area (1 0)")
    c.add_argument("--rod", type=int, nargs=2, action="append", metavar=("H", "K"),
                   help="write and draw the intensity along this rod; can be given several times")
    c.add_argument("--top", type=float, default=5.0, metavar="L", help="largest l of --rod (5)")
    c.add_argument("--vary", nargs="+", metavar="STEP", help="powder patterns for several "
                   "probabilities of these steps, such as 'A>A'; the others that leave the same "
                   "layer share the rest")
    c.add_argument("--start", type=float, default=0.0, metavar="P", help="first probability (0)")
    c.add_argument("--stop", type=float, default=1.0, metavar="P", help="last probability (1)")
    c.add_argument("--steps", type=int, default=10, help="steps between them (10)")
    c.add_argument("--range", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="of the patterns of --vary; those of the project if not given")
    c.add_argument("--step", type=float, help="between the points of those patterns")
    c.set_defaults(run=stacking)
