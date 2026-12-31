"""Building a model in the window: a project as the values of a form, and the form read back.

The form has the cell, symmetry, modulation vectors, atoms and waves of every structure, its rigid
bodies, riding atoms and restraints, the data and the domains of a twin. What it does not have, such
as an anharmonic U, stays as it is in the project. Numbers are written as text; fractions such as 1/3 are understood.
"""
from __future__ import annotations

from copy import deepcopy
from fnmatch import fnmatchcase
from fractions import Fraction
from itertools import product
import re

import numpy as np

from .cell import Cell
from .readers import READERS
from .equations import Equation
from .project import (FREE, IN_PAIRS, PAIRS, TIES, PowderProject, Project, _is_legendre, bonds_without,
                      relabelled, tables_without)
from .restraints import KINDS, Restraints
from .symmetry import SuperspaceGroup

WAVES = {"disp": (3, 0.002, "[xyz]"), "U_mod": (6, 0.0005, r"U\d\d"), "occ_mod": (1, 0.02, "occ"),
         "moment_mod": (3, 0.2, "m[xyz]")}       # numbers in a row, first size, names
FORMATS = ["hkl", *FREE[1:], "shelx", "shelx5"]
OF_ATOMS = ("riding", "restraints", "rigid")
GIVEN = "as in the text"                          # the shape of a rigid body, as coordinates
IN_PATTERN = ("name", "file", "format", "radiation", "wavelength", "two_theta", "ratio",
              "polarization", "limits", "background", "profile")
OF_PAIRS = "qmin", "qmax", "qdamp", "qbroad"
PART = {"": None, "all": True, "none": False, "only": "only", "normalised": "normalised"}     # of moments


# Numbers as text ----------------------------------------------------------------------------
def number(text, what):
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return text
    text = str(text).strip()
    for kind in int, float, lambda t: float(Fraction(t)):
        try:
            value = kind(text)
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(value):
            return value
    raise ValueError(f"{what}: '{text}' is not a number")


def numbers(text, what, count=None):
    """The numbers in a line; `count` is how many are wanted, or a set of possibilities."""
    out = [number(t, what) for t in re.split(r"[\s,;]+", str(text or "").strip()) if t]
    wanted = {count} if isinstance(count, int) else count
    if wanted and len(out) not in wanted:
        raise ValueError(f"{what} needs {' or '.join(map(str, sorted(wanted)))} "
                         f"number{'s' * (wanted != {1})}")
    return out


def _text(values):
    return " ".join(str(v) for v in np.ravel(np.array(values, object))) \
        if values is not None else ""


def _rows(values):
    return [] if values is None else [list(values)] if np.ndim(values) == 1 else \
        [list(v) for v in values]


def _names(text):
    """Atoms in a line, apart by spaces or commas; `C9 3_655` is one."""
    return re.findall(r"[^\s,;]+(?:[ \t]+\d+_\d+(?![^\s,;]))?", str(text or ""))


def _line(names):
    return ", ".join([names] if isinstance(names, str) else map(str, names or []))


def _lines(text):
    return [ln for ln in str(text or "").splitlines() if ln.strip()]


# The project as a form ----------------------------------------------------------------------
def _atom(a, structure, i):
    U = a.get("U", 0.01)
    out = {"was": a["label"], "label": a["label"], "element": a["element"],
           "x": [str(v) for v in a["x"]], "U": _text(U), "occ": str(a.get("occ", 1)),
           "ion": a.get("ion") or "", "g": str(a.get("g", "")),
           "moment": _text(a.get("moment")), "crenel": _text(np.ravel(a.get("crenel") or []).tolist()),
           "waves": {k: len(a.get(k) or []) for k in WAVES},
           "legendre": _is_legendre(a),
           "more": [k for k in ("dispersion", "anharmonic", "multipole", "shell",
                                "strips") if a.get(k)]}
    if structure is not None:
        out["multiplicity"] = structure.multiplicity(i)
    return out


def _rigid(b):
    shape = b.get("shape") or ""
    return {"atoms": _line(b["atoms"]), "copies": "\n".join(map(_line, b.get("copies") or [])),
            "shape": shape if isinstance(shape, str) else GIVEN, "U": b.get("U") or "",
            "occ": b.get("occ") or "", "motion": _text(b.get("motion")),
            "torsions": b["torsions"] if isinstance(b.get("torsions"), str) else
            ", ".join(map(" ".join, b.get("torsions") or [])),
            "size": b.get("size") or "", "waves": b.get("waves") or "",
            "symmetry": _symmetry(b.get("symmetry"))}


def _symmetry(v):
    """2, or 2 C1=C4 if it says which atoms the operations take to each other."""
    if not isinstance(v, dict):
        return "" if v is None else str(v)
    return " ".join([str(v.get("group", "")), *(f"{a}={b}" for a, b in (v.get("maps") or {}).items())])


def _riding(b):
    return {**{k: _line(b.get(k)) for k in ("atoms", "on", "neighbours")},
            **{k: "" if b.get(k) is None else str(b[k])
               for k in ("shape", "distance", "angle", "U", "torsion", "length")}}


def _restraint(b):
    kind = next((k for k in KINDS if k in b), "distance")
    what = b.get(kind, "")
    if KINDS[kind][0]:
        atoms, value = "\n".join(map(_line, b.get("atoms") or [])), what
    elif kind == "sum":
        atoms, value = _line(f"{k} {v}" for k, v in what.items()), b.get("value", "")
    else:
        atoms, value = _line(what), ""
    return {"kind": kind, "value": str(value), "atoms": atoms, "esd": str(b.get("esd", "")),
            "within": str(b.get("within", "")), "shear": bool(b.get("shear"))}


SHOWN = {"rigid": _rigid, "riding": _riding, "restraints": _restraint}


def _twin(block):
    laws = block.get("laws") or [None] * len(block.get("fractions") or [])
    return {"overlap": str(block.get("overlap") or ""), "domains": [
        {"was": i, "law": "\n".join(map(_text, law or [])), "fraction": str(f)}
        for i, (law, f) in enumerate(zip(laws, block.get("fractions") or []))]}


def _structure(block, structure, name):
    symmetry = block.get("symmetry", "")
    out = {"was": name, "name": name, "cell": [str(v) for v in block.get("cell") or [""] * 6],
           "q": "\n".join(_text(q) for q in _rows(block.get("q"))),
           "waves": "\n".join(_text(w) for w in block.get("waves") or []),
           "symmetry": symmetry if isinstance(symmetry, str) else "\n".join(map(str, symmetry)),
           "atoms": [_atom(a, structure, i) for i, a in enumerate(block.get("atoms") or [])],
           "lebail": bool(block.get("lebail")),
           **{k: [{"was": i, **show(b)} for i, b in enumerate(block.get(k) or [])]
              for k, show in SHOWN.items()},
           "more": [k for k in ("commensurate", "subsystems") if block.get(k)]}
    if structure is not None:
        out["about"] = about(structure)
    return out


def about(structure):
    """One line on the symmetry and the cell."""
    group = structure.group
    text = f"{len(group)} operations, V = {structure.cell.volume:.2f} \u00c5\u00b3"
    if not group.modulated and all(op.time > 0 for op in group.operations):
        import gemmi
        found = gemmi.find_spacegroup_by_ops(gemmi.GroupOps(
            [gemmi.Op(",".join(str(op).split(",")[:3]).replace("x1", "x").replace("x2", "y")
                      .replace("x3", "z")) for op in group.operations]))
        if found:
            text = f"{found.xhm()}, no. {found.number}: {text}"
    return text


def form(project):
    """What the page shows of a project."""
    doc = project.doc
    out = {"title": str(doc.get("title") or ""), "powder": isinstance(project, PowderProject),
           "readers": list(READERS), "formats": FORMATS, "kinds": list(KINDS), "given": GIVEN}
    if out["powder"]:
        out["structures"] = [_structure(b, ph.structure, b["name"])
                             for b, ph in zip(doc["phases"], project.phases)]
        out["patterns"] = []
        for i, b in enumerate(doc.get("patterns") or []):
            if b.get("crystal"):
                out["patterns"].append({"was": i, "name": b.get("name", ""), "crystal": b["crystal"],
                                        "radiation": b.get("radiation", "xray")})
                continue
            shown = {k: _text(b[k]) if k in b else "" for k in IN_PATTERN if k != "profile"}
            if b.get("pairs"):
                out["patterns"].append({
                    **shown, **{k: _text(b[k]) if k in b else "" for k in OF_PAIRS}, "was": i,
                    "pairs": True, "radiation": b.get("radiation", "xray"),
                    "window": b.get("window") or "",
                    "magnetic": next(k for k, v in PART.items() if v == b.get("magnetic"))})
                continue
            given = b.get("background")
            shown.update(
                was=i, profile=", ".join(f"{k} {v}" for k, v in (b.get("profile") or {}).items()),
                format=b.get("format", "auto"), radiation=b.get("radiation", "xray"),
                background=str(len(given) if np.ndim(given) else given if given is not None else 6))
            out["patterns"].append(shown)
        return out
    out["structures"] = [_structure(doc, project.structure, "")]
    data = doc.get("data") or {}
    if isinstance(data, list):
        data = {"file": f"{len(data)} sets, see the project file"}
    out.update(radiation=doc.get("radiation", "xray"), wavelength=_text(doc.get("wavelength")),
               data={"file": str(data.get("file", "")), "format": str(data.get("format", "shelx")),
                     "merge": data.get("merge", True), "friedel": data.get("friedel")},
               twin=_twin((doc.get("refine") or {}).get("twin") or {}))
    return out


def blank(powder=False):
    """The form of a project that does not exist yet."""
    structure = {**_structure({"cell": [10, 10, 10, 90, 90, 90], "symmetry": "P 1"}, None,
                              "phase1" if powder else ""), "was": None}
    out = {"title": "", "powder": powder, "readers": list(READERS), "formats": FORMATS,
           "kinds": list(KINDS), "given": GIVEN, "structures": [structure]}
    if powder:
        return {**out, "patterns": []}
    return {**out, "radiation": "xray", "wavelength": "0.71073",
            "data": {"file": "", "format": "hkl", "merge": True, "friedel": None}, "twin": _twin({})}


# The form as a project ----------------------------------------------------------------------
def _put(block, key, value):
    """An empty value takes the key away."""
    if value in (None, "", [], {}):
        block.pop(key, None)
    else:
        block[key] = value


def _isotropic(cell, U):
    return float(cell.equivalent @ np.asarray(U, float))


def _anisotropic(cell, U):
    R = cell.reciprocal / np.linalg.norm(cell.reciprocal, axis=1)[:, None]
    G = U * R @ R.T
    return [round(float(v), 7) for v in (G[0, 0], G[1, 1], G[2, 2], G[0, 1], G[0, 2], G[1, 2])]


def with_tensors(doc, cell, patterns):
    """The project of a crystal with six U for the isotropic atoms whose labels fit one of the
    patterns; hydrogens only if they are named without `*` or `?`."""
    atoms, found = [], set()
    for a in doc["atoms"]:
        fits = [w for w in patterns if fnmatchcase(a["label"], w)]
        found |= set(fits)
        if a["element"].upper() in ("H", "D"):
            fits = [w for w in fits if not set(w) & set("*?")]
        atoms.append({**a, "U": _anisotropic(cell, a.get("U", .01))}
                     if fits and np.ndim(a.get("U", .01)) == 0 else a)
    if missing := [w for w in patterns if w not in found]:
        raise ValueError(f"no atom '{missing[0]}'")
    return {**doc, "atoms": atoms}


def _read_atom(given, old, cell):
    label = str(given.get("label", "")).strip()
    if not label:
        raise ValueError("every atom needs a label")
    if set(label) & set(".:/*?[] ,"):
        raise ValueError(f"atom '{label}': a label has no spaces and none of . : / * ? [ ] ,")
    element = str(given.get("element", "")).strip()
    if not element:
        raise ValueError(f"{label}: which element?")
    a = {**deepcopy(old), "label": label, "element": element}
    if len(given["x"]) != 3:
        raise ValueError(f"{label} needs three coordinates")
    a["x"] = [number(v, f"{label}, {n}") for n, v in zip("xyz", given["x"])]
    U = numbers(given.get("U") or "0.01", f"{label}, U", {1, 6})
    if given.get("anisotropic") is not None and bool(given["anisotropic"]) != (len(U) == 6):
        U = _anisotropic(cell, U[0]) if len(U) == 1 else [round(_isotropic(cell, U), 7)]
    a["U"] = U[0] if len(U) == 1 else U
    occ = str(given.get("occ", "")).strip()
    occ = number(occ, f"{label}, occupancy") if occ else 1
    if occ != a.get("occ", 1) or "occ" in a:
        a["occ"] = occ
    _put(a, "ion", str(given.get("ion") or "").strip())
    g = str(given.get("g") or "").strip()
    _put(a, "g", number(g, f"{label}, g") if g else None)
    _put(a, "moment", numbers(given.get("moment"), f"{label}, moment", {0, 3}))
    crenel = numbers(given.get("crenel"), f"{label}, crenel", {0, 2, 4, 6})
    _put(a, "crenel", crenel if len(crenel or ()) < 3 else
         [list(crenel[k:k + 2]) for k in range(0, len(crenel), 2)])
    if not crenel:
        a.pop("strips", None)
    fresh = {}
    for key, (width, _, _) in WAVES.items():
        have = a.get(key) or []
        n = (given.get("waves") or {}).get(key, len(have))
        n = number(n or 0, f"{label}, waves")
        if not isinstance(n, int) or not 0 <= n <= 20:
            raise ValueError(f"{label}: the number of waves is a whole number up to 20")
        if n > len(have):
            if have and {"odd", "even"} & set(have[0]):
                raise ValueError(f"{label}: Legendre polynomials are added in the text")
            fresh[key] = len(have)
            have = have + [{"sin": [0.0] * width, "cos": [0.0] * width}
                           for _ in range(n - len(have))]
        _put(a, key, have[:n])
    return a, fresh


def _read_rigid(b, old):
    where = f"rigid body {b['atoms']}: "
    out = {"atoms": _names(b["atoms"])}
    _put(out, "copies", [_names(ln) for ln in _lines(b.get("copies"))])
    _put(out, "shape", old.get("shape") if b.get("shape") == GIVEN else b.get("shape"))
    for key in "U", "occ":
        _put(out, key, b.get(key))
    _put(out, "motion", numbers(b.get("motion"), where + "motion"))
    turning = str(b.get("torsions") or "").strip()
    _put(out, "torsions", turning if turning in ("", "all") else
         [_names(pair) for pair in turning.split(",")])
    _put(out, "within", old.get("within"))
    for key in "size", "waves":
        _put(out, key, str(b.get(key) or "").strip())
    words = str(b.get("symmetry") or "").split()
    if words:
        maps = dict(w.split("=", 1) for w in words[1:] if "=" in w)
        if len(maps) < len(words) - 1:
            raise ValueError(where + "symmetry is a point group, and then atoms as C1=C4")
        kept = old.get("symmetry") if isinstance(old.get("symmetry"), dict) else {}
        more = {k: v for k, v in kept.items() if k == "tolerance"}
        out["symmetry"] = {"group": words[0], **({"maps": maps} if maps else {}), **more} \
            if maps or more else words[0]
    return out


def _read_riding(b, old):
    where = f"riding {b['atoms']}: "
    on = _names(b.get("on"))
    if len(on) != 1:
        raise ValueError(f"{where}on which atom?")
    out = {"atoms": _names(b["atoms"]), "on": on[0]}
    _put(out, "neighbours", _names(b.get("neighbours")))
    for key in "shape", "distance", "angle", "U", "torsion", "length":
        text = str(b.get(key) or "").strip()
        if text:
            out[key] = text if key in ("shape", "torsion", "length") or text == "shelx" else \
                number(text, where + key)
    return out


def _read_restraint(b, old):
    kind, value = b["kind"], str(b.get("value") or "").strip()
    if kind not in KINDS:
        raise ValueError(f"a restraint is one of {', '.join(KINDS)}")
    if KINDS[kind][0]:
        if not value:
            raise ValueError(f"{kind}: to what? A number, or equal")
        out = {kind: value if value == "equal" else number(value, kind),
               "atoms": [_names(ln) for ln in _lines(b["atoms"])]}
    elif kind == "sum":
        pairs = [t.split() for t in re.split(r"[,;\n]+", b["atoms"]) if t.strip()]
        if any(len(p) not in (1, 2) for p in pairs):
            raise ValueError("sum: write it as Fe.occ 1, Co.occ 1")
        out = {kind: {p[0]: number(p[1], p[0]) if len(p) > 1 else 1 for p in pairs},
               "value": number(value, "sum")}
    else:
        out = {kind: _names(b["atoms"])}
        if kind == "similar_U":
            _put(out, "within", (numbers(b.get("within"), f"{kind}, within", {0, 1}) or [None])[0])
        if kind == "rigid_bond":
            _put(out, "shear", b.get("shear") or None)
    _put(out, "esd", (numbers(b.get("esd"), f"{kind}, esd", {0, 1}) or [None])[0])
    return out


READ = {"rigid": _read_rigid, "riding": _read_riding, "restraints": _read_restraint}


def _read_list(given, old, key):
    """The blocks of `rigid`, `riding` or `restraints`; one that was not touched stays as it is."""
    out = []
    for b in given:
        was = b.get("was")
        before = old[was] if was is not None and was < len(old) else {}
        same = before and {k: b.get(k) for k in SHOWN[key](before)} == SHOWN[key](before)
        out.append(before if same else READ[key](b, before))
    return out


def _read_twin(given, old):
    domains = given.get("domains") or []
    if not domains:
        return None
    before, laws, fractions = old.get("laws") or [], [], []
    shown = _twin(old)["domains"]
    for k, d in enumerate(domains):
        was, where = d.get("was"), f"twin domain {k + 2}, "
        rows = [numbers(ln, where + "law") for ln in _lines(d.get("law"))]
        if any(len(r) != len(rows) for r in rows) or rows and not 3 <= len(rows) <= 6:
            raise ValueError(f"{where}law: a matrix of three rows of three numbers, or 3 + d with d "
                             "modulation vectors")
        same = was is not None and was < len(shown) and d["law"] == shown[was]["law"]
        laws.append(before[was] if same and before else rows)
        fractions.append(number(d.get("fraction") or 0, where + "fraction"))
    if any(laws) and not all(laws):
        raise ValueError("twin: every domain needs a law, or none if the data list the domains")
    if min(fractions) < 0 or sum(fractions) > 1:
        raise ValueError("twin: the fractions are positive and leave something for the first "
                         "domain")
    out = {k: v for k, v in old.items() if k not in ("laws", "fractions", "overlap")}
    if any(laws):
        out["laws"] = laws
    out["fractions"] = fractions
    _put(out, "overlap", (numbers(given.get("overlap"), "twin, overlap", {0, 1}) or [None])[0])
    return out


def _read_structure(given, old, where):
    block = deepcopy(old)
    if len(given["cell"]) != 6:
        raise ValueError(f"{where}cell needs six numbers")
    block["cell"] = [number(v, f"{where}{n}") for n, v in
                     zip(("a", "b", "c", "alpha", "beta", "gamma"), given["cell"])]
    q = [numbers(line, f"{where}q", 3) for line in str(given.get("q") or "").splitlines()
         if line.strip()]
    before = _rows(block.get("q"))
    if q != before:
        _put(block, "q", q[0] if len(q) == 1 else q)
    _put(block, "waves", [numbers(line, f"{where}waves", len(q))
                          for line in str(given.get("waves") or "").splitlines() if line.strip()])
    text = str(given.get("symmetry") or "").strip()
    if not text:
        raise ValueError(f"{where}symmetry is missing: a symbol such as P n m a, or operations")
    block["symmetry"] = [t.strip() for t in re.split(r"[;\n]+", text) if t.strip()] \
        if "," in text else text
    cell, was = Cell(*block["cell"]), {a["label"]: a for a in old.get("atoms") or []}
    atoms, fresh, names = [], {}, {}
    for a in given.get("atoms") or []:
        source = a.get("was")
        atom, new = _read_atom(a, was.get(source, {}), cell)
        if atom["label"] in {b["label"] for b in atoms}:
            raise ValueError(f"two atoms are called {atom['label']}")
        if source in was:
            names[source] = atom["label"]
        if new:
            fresh[len(atoms)] = new
        atoms.append(atom)
    block["atoms"] = atoms
    if not atoms and not where:
        raise ValueError("a single-crystal model needs an atom")
    if not atoms and "atoms" not in old:
        del block["atoms"]
    gone = set(was) - set(names)
    for key in OF_ATOMS:
        if given.get(key) is not None:
            _put(block, key, _read_list(given[key], block.get(key) or [], key))
        if block.get(key):
            lost = gone & {n.split()[0].partition(".")[0] for n in _strings(block[key]) if n}
            lost -= {a["label"] for a in atoms}
            if lost:
                raise ValueError(f"{min(lost)} is in '{key}': take it out there before removing "
                                 "the atom")
            block[key] = relabelled(block[key], names)
    if block.get("bonds"):
        block["bonds"] = bonds_without(relabelled(block["bonds"], names), gone - set(names.values()))
    if block.get("tables"):
        block["tables"] = tables_without(relabelled(block["tables"], names),
                                         gone - set(names.values()))
    return block, fresh, names, gone


def _strings(block):
    if isinstance(block, str) and "=" in block:
        equation = Equation(block)
        yield from (equation.target, *equation.sources)
    elif isinstance(block, str):
        yield block
    elif isinstance(block, dict) and "sum" in block:
        yield from block["sum"]
    elif isinstance(block, (dict, list, tuple)):
        for v in block.values() if isinstance(block, dict) else block:
            yield from _strings(v)


def _settings(settings, names, gone, prefix=""):
    """`fix`, `free`, `links` and `equations` with the new labels, and without the atoms that are gone."""
    def lost(name):
        return any(name.startswith(f"{prefix}{label}.") for label in gone)
    out = dict(settings)
    for key in "fix", "free":
        if key in out:
            kept = [[n for n in s if not lost(n)] if not isinstance(s, str) else s
                    for s in out[key] if not isinstance(s, str) or not lost(s)]
            out[key] = relabelled([s for s in kept if s], names, prefix)
    for key in "links", "equations":
        if out.get(key):
            out[key] = relabelled([ln for ln in out[key] if not any(map(lost, _strings(ln)))],
                                  names, prefix)
    if out.get("bounds"):
        out["bounds"] = relabelled({k: v for k, v in out["bounds"].items() if not lost(k)},
                                   names, prefix)
    _used_parameters(out)
    return {k: v for k, v in out.items() if k not in ("fix", "free", *TIES) or v}


def _used_parameters(settings):
    """Without the parameters that no equation has any more."""
    if settings.get("parameters"):
        used = set(_strings(settings.get("equations") or []))
        settings["parameters"] = {k: v for k, v in settings["parameters"].items() if k in used}


def _start(structure, fresh, block):
    """Give new waves a small amplitude that the site allows: from zero they would not refine."""
    rng = np.random.default_rng(0)
    for i, new in fresh.items():
        atom, P = structure.atoms[i], structure.site_projector(i)
        p = atom.get()
        for key, first in new.items():
            width, size, names = WAVES[key]
            own = np.array([bool(m) and int(m[1]) > first for m in
                            (re.fullmatch(names + r"[sc](\d+)", n) for n in atom.names)])
            step = P[np.ix_(own, own)] @ (1 + 0.2 * rng.random(own.sum()))
            if abs(step).max(initial=0) < 1e-6:
                step = P[np.ix_(own, own)] @ rng.standard_normal(own.sum())
            if abs(step).max(initial=0) > 1e-6:
                p[own] = np.round(size * step / abs(step).max(), 6)
        atom.set(p)
        for key in new:
            block["atoms"][i][key] = [{"sin": np.ravel(s).tolist(), "cos": np.ravel(c).tolist()}
                                      for s, c in getattr(atom, key)]


def read(form, doc=None, folder="."):
    """The project document that the form describes; `doc` is the one it was made from."""
    old = deepcopy(doc or {})
    title = str(form.get("title") or "").strip()
    given = form["structures"]
    if not given:
        raise ValueError("a project needs a structure")
    if form.get("powder"):
        new, fresh = _read_powder(form, old), []
        blocks = new["phases"]
    else:
        block, one, names, gone = _read_structure(given[0], old, "")
        new = {**({"title": title} if title else {}), **{k: v for k, v in block.items()
                                                         if k != "title"}}
        new["radiation"] = form.get("radiation") or "xray"
        _put(new, "wavelength", (numbers(form.get("wavelength"), "wavelength", {0, 1})
                                 or [None])[0])
        _read_data(form.get("data") or {}, new)
        if doc is None:
            new["refine"] = {"fix": ["*.occ"]}
        elif new.get("refine"):
            new["refine"] = _settings(new["refine"], names, gone)
        if form.get("twin") is not None:
            settings = dict(new.get("refine") or {})
            _put(settings, "twin", _read_twin(form["twin"], settings.get("twin") or {}))
            _put(new, "refine", settings)
        project = Project(new, folder)
        _start(project.structure, one, new)
        project = Project(new, folder)
        Restraints(project.structure)                    # says what makes no sense
        if new.get("data"):
            project.reflections()
        return new
    fresh = new.pop("fresh")
    project = PowderProject(new, folder)
    for block, one, phase in zip(blocks, fresh, project.phases):
        _start(phase.structure, one, block)
    project = PowderProject(new, folder)
    for phase in project.phases:
        if phase.structure is not None:
            Restraints(phase.structure)
    project.patterns()
    return new


def _read_data(given, new):
    if isinstance(new.get("data"), list):                # several sets: the page leaves them alone
        return
    file = str(given.get("file") or "").strip()
    if not file:
        new.pop("data", None)
        return
    data = {**(new.get("data") or {}), "file": file, "format": given.get("format") or "hkl"}
    for key, usual in ("merge", True), ("friedel", None):
        if given.get(key, usual) != data.get(key, usual):
            data[key] = given[key]
    new["data"] = data


def _read_powder(form, old):
    title = str(form.get("title") or "").strip()
    before = {b["name"]: b for b in old.get("phases") or []}
    settings = dict(old.get("refine") or {})
    phases, fresh, renamed = [], [], {}
    for given in form["structures"]:
        name = str(given.get("name") or "").strip()
        if not name:
            raise ValueError("every phase needs a name")
        if name in {b["name"] for b in phases}:
            raise ValueError(f"two phases are called {name}")
        was = given.get("was")
        block, new, names, gone = _read_structure(given, before.get(was, {}), f"{name}, ")
        _put(block, "lebail", bool(given.get("lebail")) or None)
        phases.append({"name": name, **{k: v for k, v in block.items() if k != "name"}})
        fresh.append(new)
        if was in before:
            renamed[was] = name
            settings = _settings(settings, names, gone, f"{was}:")
    lost = set(before) - set(renamed)
    settings = _phases_in(settings, renamed, lost)
    patterns = [_read_pattern(p, old.get("patterns") or [], renamed, lost)
                for p in form.get("patterns") or []]
    out = {**({"title": title} if title else {}), "phases": phases, "patterns": patterns}
    if settings:
        out["refine"] = settings
    if not old:
        out["refine"] = {"free": [["b*", "*:scale"] if any(b.get("atoms") for b in phases)
                                  else ["b*"]]}
    if not patterns:
        del out["patterns"]
    return {**{k: v for k, v in old.items() if k not in ("title", *out, "patterns", "refine")},
            **out, "fresh": fresh}


def _phases_in(settings, renamed, lost):
    def new(name):
        before, colon, rest = name.partition(":")
        *bank, phase = before.split("/")
        return "/".join([*bank, renamed.get(phase, phase)]) + colon + rest if colon else name

    def dead(name):
        before, colon, _ = name.partition(":")
        return bool(colon) and before.split("/")[-1] in lost
    out = dict(settings)
    if "free" in out:
        out["free"] = [s for s in ([new(n) for n in s if not dead(n)] if not isinstance(s, str)
                                   else new(s) for s in out["free"]
                                   if not isinstance(s, str) or not dead(s)) if s]
    if out.get("links"):
        out["links"] = [{k: new(v) if isinstance(v, str) else v for k, v in ln.items()}
                        for ln in out["links"] if not any(map(dead, _strings(ln)))]
    if out.get("equations"):
        out["equations"] = [Equation(e).renamed(new) for e in out["equations"]
                            if not any(map(dead, _strings(e)))]
    if out.get("bounds"):
        out["bounds"] = {new(k): v for k, v in out["bounds"].items() if not dead(k)}
    _used_parameters(out)
    return {k: v for k, v in out.items() if v}


def _read_pattern(given, old, renamed, lost):
    was = given.get("was")
    b = deepcopy(old[was]) if was is not None else {}
    name = str(given.get("name") or "").strip()
    where = f"pattern {name}, " if name else "pattern, "
    _put(b, "name", name)
    if b.get("crystal"):                                 # written by hand; it keeps what it has
        if b["crystal"] in lost:
            raise ValueError(f"{where}crystal: its phase {b['crystal']} is gone, so remove it too")
        return {**b, "crystal": renamed.get(b["crystal"], b["crystal"])}
    b["file"] = str(given.get("file") or "").strip()
    if not b["file"]:
        raise ValueError(f"{where}file: which one?")
    if given.get("pairs"):
        b["pairs"] = True
        for key in set(b) - PAIRS:                       # of the powder pattern that it was
            del b[key]
        b["radiation"] = given.get("radiation") or "xray"
        for key, count in ("limits", {0, 2}), *((k, {0, 1}) for k in OF_PAIRS):
            v = numbers(given.get(key), where + key, count)
            _put(b, key, v if key == "limits" or not v else v[0])
        for key, value in ("window", given.get("window") or None), ("magnetic", PART.get(given.get("magnetic") or "")):
            b.pop(key, None)
            if value is not None:
                b[key] = value
        if b.get("phases"):
            b["phases"] = {renamed.get(k, k): {n: x for n, x in (v or {}).items() if n in IN_PAIRS}
                           for k, v in b["phases"].items() if k not in lost}
        return b
    if b.pop("pairs", None):
        b = {k: v for k, v in b.items() if k in ("name", "file", "weight")}
    for key, usual in ("format", "auto"), ("radiation", "xray"):
        if given.get(key) and (key in b or given[key] != usual):
            b[key] = given[key]
    for key, count in (("wavelength", None), ("two_theta", {0, 1}), ("ratio", None),
                       ("polarization", {0, 1}), ("limits", {0, 2})):
        v = numbers(given.get(key), where + key, count)
        # a list of one stays a list if it was one
        _put(b, key, v if key == "limits" or len(v) != 1 or np.ndim(b.get(key)) else v[0])
    n = numbers(given.get("background") or "6", where + "background", 1)[0]
    if not isinstance(n, int) or not 0 <= n <= 60:
        raise ValueError(f"{where}background: the number of terms, up to 60")
    have = b.get("background")
    b["background"] = (list(have) + [0.0] * n)[:n] if np.ndim(have) else n
    profile = {}
    for item in re.split(r"[,;\n]+", str(given.get("profile") or "")):
        if item.strip():
            m = re.fullmatch(r"\s*([\w-]+)\s*[=: ]\s*(\S.*?)\s*", item)
            if not m:
                raise ValueError(f"{where}profile: write it as U 0.1, V -0.2, W 0.1")
            key, v = m[1], numbers(m[2], where + m[1])
            profile[key] = v if key not in (b.get("profile") or {}) and len(v) > 1 or \
                np.ndim((b.get("profile") or {}).get(key)) else v[0]
    if profile or "emission" not in b:
        b["profile"] = profile
    if b.get("phases"):
        b["phases"] = {renamed.get(k, k): v for k, v in b["phases"].items() if k not in lost}
    return b


# Help with the symmetry ---------------------------------------------------------------------
def grow(symmetry, q):
    """The superspace operations, without shifts along the new axes, that a space group has with
    the vectors `q`; rotations that do not keep the vectors are left out."""
    text = str(symmetry).strip()
    group = SuperspaceGroup.from_symbol(text) if "," not in text else SuperspaceGroup(
        [",".join(t.split(",")[:3] + [p for p in t.split(",")[3:] if p.strip() in ("+1", "-1")])
         for t in re.split(r"[;\n]+", text) if t.strip()])
    vectors = np.array([numbers(line, "q", 3) for line in str(q).splitlines() if line.strip()],
                       float)
    if not 1 <= len(vectors) <= 3:
        raise ValueError("give one to three modulation vectors")
    d, out = len(vectors), []
    for op in group.operations:
        rows = []
        for turned in vectors @ op.R3:
            for E in sorted(product((0, 1, -1), repeat=d), key=np.count_nonzero):
                M = turned - E @ vectors
                if np.any(E) and np.allclose(M, np.round(M), atol=1e-4):
                    rows.append([*np.round(M).astype(int), *E])
                    break
        if len(rows) == d:
            text = ",".join(str(op).split(",")[:3])
            for row in rows:
                text += "," + "".join(f"{'+' if v > 0 else '-'}{abs(v) if abs(v) > 1 else ''}"
                                      f"x{k}" for k, v in enumerate(row, 1) if v).lstrip("+")
            out.append(text + (",-1" if op.time < 0 else ""))
    found = SuperspaceGroup(out, vectors[0] if d == 1 else vectors)
    if len(found) != len(out):
        raise ValueError("these operations need shifts along the new axes; take them from the "
                         "tables of superspace groups and write them here")
    return {"symmetry": "\n".join(out), "operations": len(out), "of": len(group)}
