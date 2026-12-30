"""A project to begin with: from the files that are at hand, or an example that can be refined."""
from __future__ import annotations

from fnmatch import fnmatchcase
import os
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from .data import Reflections, generate, write_free
from .gsas import ANODES
from .peaks import _line_width
from .project import PHASE, PowderProject, Project, dump, structure_from
from .readers import read
from .simulate import Simulation
from .views import parameters

TUBES = {name[:-2].lower(): waves for name, waves in ANODES.items()}
STRUCTURES = (".cif", ".mcif", ".yaml", ".yml", ".pdb", ".ent", ".xyz", ".rmc6f", ".dif")
BACKGROUND = 6                           # terms to begin with


# From files -------------------------------------------------------------------------------
def _phase(path, radiation, notes):
    """(name, the project of one structure) of a file."""
    path = Path(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        p = Project.load(path)
        if not isinstance(p, PowderProject):
            return path.stem, dict(p.doc)
        if len(p.doc["phases"]) != 1:
            raise ValueError(f"{path} has several phases: copy the project instead")
        return p.doc["phases"][0]["name"], dict(p.doc["phases"][0])
    if path.suffix.lower() not in STRUCTURES:
        raise ValueError(f"{path}: a structure comes from {', '.join(STRUCTURES)}; "
                         "`import-shelx`, `import-jana` and `import-gsas` read other projects")
    if path.suffix.lower() in (".cif", ".mcif"):
        from .cif import convert
        doc, told = convert(path, None, None, None, radiation)
    else:
        from .coordinates import convert
        doc, told = convert(path, None, None, radiation or "xray")
    notes += [f"{path.name}: {n}" for n in told]
    return path.stem, doc


def _waves(text, radiation):
    """The wavelength of a pattern: a number, or the element of an X-ray tube."""
    tube = str(text).lower().removesuffix("ka")
    if tube in TUBES:
        if radiation != "xray":
            raise ValueError(f"--wavelength {text} is an X-ray tube, the radiation {radiation}")
        return {"wavelength": list(TUBES[tube]), "ratio": 0.5}
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value < 30:
        raise ValueError(f"--wavelength {text}: a number in A, or one of the X-ray tubes "
                         + ", ".join(k.capitalize() for k in TUBES))
    return {"wavelength": value}


def line_width(x, y):
    """The full width at half height of the lines of a measured pattern."""
    step = np.median(np.diff(x))
    n = max(int(round(1.5 / step)), 10)          # a stretch wider than any line, if in degrees
    n = min(n, max(len(x) // 10, 3))
    under = uniform_filter1d(minimum_filter1d(uniform_filter1d(y, 3), n), n)
    return float(np.clip(_line_width(x, y - under), 2 * step, 2.0))


def powder(files, patterns, wavelengths, radiation="xray", kind="auto", lebail=False, folder="."):
    """(document, notes) of a powder project."""
    notes, phases = [], []
    for path in files:
        name, doc = _phase(path, radiation, notes)
        name = re.sub(r"[^\w.+-]", "_", name)
        if name in {b["name"] for b in phases}:
            raise ValueError(f"two phases are called {name}: rename a file")
        block = {"name": name, **{k: v for k, v in doc.items() if k in PHASE - {"name"}}}
        if lebail:
            block = {k: v for k, v in block.items() if k not in ("atoms", "riding", "rigid",
                                                                 "restraints", "bonds")} | {"lebail": True}
        phases.append(block)
    if len(wavelengths) not in (1, len(patterns)):
        raise ValueError("--wavelength: one for all patterns, or one for each"
                         + ("" if wavelengths else "; without it nothing can be calculated. For "
                            "time of flight there is `import-gsas` with the instrument's file"))
    blocks = []
    for k, path in enumerate(patterns):
        x, y, _ = read(path, kind, None, False)
        width = line_width(x, y)
        waves = _waves(wavelengths[k if len(wavelengths) > 1 else 0], radiation)
        blocks.append({
            "name": re.sub(r"\W", "_", Path(path).stem), "file": _beside(path, folder),
            **({"format": kind} if kind != "auto" else {}), "radiation": radiation, **waves,
            "background": BACKGROUND, "profile": {"W": float(f"{(0.7 * width) ** 2:.3g}"), **(
                {"X": float(f"{0.4 * width:.2g}"), "Y": 0.0} if radiation == "xray" else
                {"U": 0.0, "V": 0.0})}})
        notes.append(f"{Path(path).name}: {len(x)} points from {x[0]:g} to {x[-1]:g} degrees; the "
                     f"lines are about {width:.2g} degrees wide, and the profile starts from that")
    if radiation == "xray" and any("ratio" in b for b in blocks):
        notes.append("polarization: 1, a tube without a monochromator; (cos 2theta_M)^2 with one "
                     "(0.8 for graphite and Cu)")
    if len({b["name"] for b in blocks}) < len(blocks):
        for k, b in enumerate(blocks, 1):
            b["name"] = f"p{k}"
    doc = {"title": Path(patterns[0]).stem, "phases": phases, "patterns": blocks}
    doc["refine"] = {"free": stages(PowderProject(doc, Path(folder)))}
    return doc, notes


def stages(project):
    """What to refine one after another, as far as the project has it."""
    trial = PowderProject({**project.doc, "refine": {"free": [["*"]]}}, project.folder)
    names = [v["name"] for v in parameters(trial, trial.refinement()) if v["state"] == "free"]
    patterns = project.doc["patterns"]
    of = "*/" if len(patterns) > 1 else ""       # a name is of a pattern only without ':'
    wide = "XY" if all(b["radiation"] == "xray" for b in patterns) else "UV"
    wanted = [[f"{of}b[0-{max(b['background'] for b in patterns) - 1}]", "*:scale"],
              [f"{of}zero", "*:[abc]", "*:alpha", "*:beta", "*:gamma"], [f"{of}W"],
              [of + k for k in wide], ["*.x", "*.y", "*.z"], ["*.m[xyz]"], ["*.Uiso"]]
    kept = [[p for p in stage if any(fnmatchcase(n, p) for n in names)] for stage in wanted]
    return [stage for stage in kept if stage]


def _beside(path, folder):
    """The name of a file as seen from the project."""
    if not Path(path).is_file():
        raise ValueError(f"there is no file {path}")
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:                           # on another drive of Windows
        return str(Path(path).resolve())


def crystal(file, data, kind=None, wavelength=None, radiation=None, folder="."):
    """(document, notes) of a single-crystal project."""
    notes = []
    name, doc = _phase(file, radiation, notes)
    doc = {"title": name, **{k: v for k, v in doc.items() if k not in ("name", "data", "refine",
                                                                       "title")}}
    if radiation:
        doc["radiation"] = radiation
    if wavelength:
        doc["wavelength"] = _waves(wavelength, radiation or "xray")["wavelength"]
        if isinstance(doc["wavelength"], list):          # the mean of the doublet
            a, b = doc["wavelength"]
            doc["wavelength"] = round((2 * a + b) / 3, 5)
    if data:
        doc["data"] = {"file": _beside(data, folder), "format": kind or reflection_format(data)}
        doc["refine"] = {"fix": ["*.occ"]}
        notes.append(f"{Path(data).name} is read as '{doc['data']['format']}'")
    return doc, notes


def reflection_format(path):
    """`shelx` for the fixed columns of SHELX, else by the number of columns."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = [ln.rstrip("\n") for _, ln in zip(range(200), fh)]
    if Path(path).suffix.lower() in (".cif", ".fcf") or any(ln.startswith("data_") for ln in lines):
        return "cif"
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path} is empty")
    fixed = re.compile(r"(?:[ \d-]{3}\d){3}[ \d.-]{8}[ \d.-]{8}(?!\d*\.)")
    if all(fixed.match(ln) and "." in ln[12:28] and len(ln.split()[0]) < 9 for ln in lines[:20]) \
            and all(_number(ln[i:i + 8]) for ln in lines[:20] for i in (12, 20)):
        return "shelx"
    count = len(lines[0].split())
    if not 5 <= count <= 8 or not all(map(_number, lines[0].split())):
        raise ValueError(f"{path}: say with --format what the columns are; its first line is "
                         f"{lines[0]!r:.80}")
    return ("hkl", "hklm", "hklmn", "hklmnp")[count - 5]


def _number(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


# Examples ---------------------------------------------------------------------------------
RUTILE = {"cell": [4.594, 4.594, 2.959, 90, 90, 90], "symmetry": "P 42/m n m"}
MAGNET = {
    "cell": [5.1, 6.3, 7.7, 90, 103, 90], "q": [0, 0.2871, 0],
    "symmetry": ["-x1,x2,-x3+1/2,x4+1/2,+1", "-x1,-x2,-x3,-x4,+1"], "radiation": "neutron",
    "wavelength": 1.5, "atoms": [
        {"label": "Fe1", "element": "Fe", "ion": "Fe3+", "x": [0.12, 0.23, 0.37], "U": 0.012,
         "moment": [1.0, 2.0, -0.5],
         "moment_mod": [{"sin": [1.5, 0.4, 2.0], "cos": [-0.7, 1.1, 0.3]}],
         "disp": [{"sin": [0.012, -0.02, 0.006], "cos": [0.004, 0.009, -0.011]}]},
        {"label": "O1", "element": "O", "x": [0.41, 0.62, 0.14], "U": 0.012,
         "disp": [{"sin": [0.02, 0.01, -0.015], "cos": [-0.008, 0.014, 0.01]}]}]}


def _titania(x=0.305):
    return {"name": "TiO2", **RUTILE, "atoms": [
        {"label": "Ti", "element": "Ti", "x": [0, 0, 0], "U": 0.005},
        {"label": "O", "element": "O", "x": [x, x, 0], "U": 0.006}]}


def _fluoride(x=0.305, moment=4.6):
    """MnF2, whose moments point along c, up at the corner and down in the centre."""
    return {"name": "MnF2", "cell": [4.874, 4.874, 3.3, 90, 90, 90],
            "symmetry": ["-y+1/2,x+1/2,z+1/2,-1", "-x,-y,-z,+1", "x+1/2,-y+1/2,-z+1/2,+1"],
            "atoms": [
                {"label": "Mn", "element": "Mn", "ion": "Mn2+", "x": [0, 0, 0], "U": 0.005,
                 "moment": [0, 0, moment]},
                {"label": "F", "element": "F", "x": [x, x, 0], "U": 0.008}]}


def _simulated_powder(true, start, pattern, limits, folder, stem):
    doc = {"phases": [true], "patterns": [{**pattern, "limits": limits}]}
    s = Simulation(PowderProject({**doc, "refine": {"free": [["*"]]}}, folder), limits, 0.02, 8000,
                   150, 1)
    pat = s.refinement.patterns[0]
    np.savetxt(folder / f"{stem}.xy", np.column_stack([pat.x, pat.y, pat.sigma]),
               fmt="%.5f %.6g %.6g")
    doc = {"phases": [start], "patterns": [{"name": "p", "file": f"{stem}.xy", **pattern,
                                            "background": 4}]}
    return {**doc, "refine": {"free": stages(PowderProject(doc, folder))}}


def example(kind, path):
    """Write simulated data beside `path` and return the project that refines them. It starts a
    little beside the values the data were made with."""
    folder, stem = path.parent, path.stem + "_data"
    title = f"example, {kind}: SIMULATED data, not a measurement"
    if kind == "powder":
        doc = _simulated_powder(_titania(), {**_titania(0.31),
                                             "cell": [4.598, 4.598, 2.962, 90, 90, 90]},
                                {"radiation": "xray", **_waves("Cu", "xray"),
                                 "profile": {"W": 0.006, "X": 0.03, "Y": 0.05}},
                                [20, 120], folder, stem)
    elif kind == "magnetic":
        doc = _simulated_powder(_fluoride(), _fluoride(0.31, 4.0),
                                {"radiation": "neutron", "wavelength": 1.6,
                                 "profile": {"U": 0.1, "V": -0.1, "W": 0.08}},
                                [10, 140], folder, stem)
    else:
        doc = dict(MAGNET) if kind == "modulated" else {
            "radiation": "xray", "wavelength": 0.71073,
            **{k: v for k, v in _titania().items() if k != "name"}}
        st, rng = structure_from(doc), np.random.default_rng(1)
        H = generate(st, 0.45, 2) if kind == "modulated" else generate(st, 0.8)
        I = 0.25 * st.intensity(H)[0]
        sigma = np.sqrt((0.02 * I) ** 2 + 0.01 * I + (0.004 * I.mean()) ** 2)
        write_free(folder / f"{stem}.hkl", Reflections.make(H, rng.normal(I, sigma), sigma),
                   header=f"simulated: {' '.join('hklm'[:H.shape[1]])} I sigma")
        doc["atoms"] = [{**a, "x": [round(v + 0.004 * (v % 0.5 != 0), 4) for v in a["x"]]}
                        for a in doc["atoms"]]
        doc |= {"data": {"file": f"{stem}.hkl", "format": "hkl" + "m" * (H.shape[1] - 3)},
                "refine": {"fix": ["*.occ"]}}
    return {"title": title, **doc}


def write(doc, path):
    """Write a new project; one that exists is never replaced."""
    if path.exists():
        raise ValueError(f"{path} exists already; choose another name")
    dump(doc, path)
    text = path.read_text(encoding="utf-8")
    told = ("# aperiodic check: what the program makes of this file, and every mistake in it\n"
            "# aperiodic keys: what else can be written here\n"
            + ("# free: each line is refined together with those before it\n"
               if "phases" in doc else ""))
    path.write_text(told + text, encoding="utf-8")

