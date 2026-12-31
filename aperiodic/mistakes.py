"""Every mistake in a project at once, for whoever wrote it.

Loading a project stops at the first thing that is wrong. This takes the project apart and
loads each piece alone, an atom, a phase, a pattern, a name in `free`, so that the rules are those of the
program itself and what is wrong in one piece does not hide what is wrong in another.
"""
from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path

import yaml

from .project import (PATTERN, PHASE, STACKED, TOP, PowderProject, Project, _known, structure_from)
from .powder import PowderRefinement
from .refine import alike
from .scattering import scattering_factor

# what a wrong piece may raise: things of the wrong kind end in the last ones
WRONG = (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError)
OF_ALL = ("cell", "symmetry", "q", "waves", "commensurate", "subsystems", "grid")


class _Search:
    def __init__(self, folder):
        self.folder, self.found = Path(folder), []

    def add(self, where, message):
        message = message.removeprefix(f"{where}: ")
        if not any(message == m["message"] for m in self.found):
            self.found.append({"where": where.rstrip("/"), "message": message})

    def attempt(self, where, action, *given):
        """What the action returns, or None after its complaint has been noted."""
        try:
            return action(*given)
        except WRONG as e:
            if isinstance(e, OSError) and e.filename:
                message = f"{e.strerror}: {e.filename}"
            elif isinstance(e, KeyError):
                message = f"{e.args[0]!r} is missing"
            elif isinstance(e, (ValueError, OSError)):
                message = str(e)
            else:
                message = f"something of the wrong kind here ({e})"
            self.add(where, message)

    # Pieces ---------------------------------------------------------------------------
    def structure(self, where, doc):
        """The structure of a phase or a crystal, if all of it is right."""
        before = len(self.found)
        missing = {"cell", "symmetry"} - set(doc)
        if missing:
            self.add(where or "project", f"missing {', '.join(sorted(missing))}")
        frame = {k: doc[k] for k in OF_ALL if k in doc}
        beam = {k: doc[k] for k in ("radiation", "wavelength") if k in doc}
        plain = None
        for part in ([frame] if not missing else [{"symmetry": "P 1", "cell": frame["cell"]}]
                     if "cell" in frame else []):
            plain = self.attempt(where or "cell, symmetry", structure_from, {**part, "atoms": []})
        frame = frame if not missing else {}
        atoms, labels = doc.get("atoms") or [], set()
        if not isinstance(atoms, list):
            self.add(f"{where}atoms", "'atoms' is a list, one line '- {label: .., element: .., "
                     "x: [..]}' for each atom")
            return None
        for k, a in enumerate(atoms, 1):
            name = a.get("label", k) if isinstance(a, dict) else k
            alone = frame if plain is not None and frame else {
                "cell": [10, 10, 10, 90, 90, 90], "symmetry": "P 1"}
            st = self.attempt(f"{where}atoms/{name}", structure_from,
                              {**alone, **beam, "atoms": [a]})
            if st:
                self.attempt(f"{where}atoms/{name}", scattering_factor, st.atoms[0].element, 0.0,
                             st.radiation)
            if name in labels:
                self.add(f"{where}atoms/{name}", f"two atoms have the label {name}")
            labels.add(name)
        if len(self.found) == before:
            return self.attempt(where or "project", structure_from, {"atoms": [], **{
                k: v for k, v in doc.items() if k in TOP}})

    def names(self, patterns, names, key):
        """Patterns such as `*:scale` that match no parameter."""
        for text in patterns:
            if not isinstance(text, str):
                self.add(f"refine/{key}", f"{text!r} is not the name of a parameter")
            elif not any(fnmatchcase(n, text) for n in names):
                self.add(f"refine/{key}", f"'{text}' matches no parameter{alike(text, names)}")

    # Projects -------------------------------------------------------------------------
    def crystal(self, doc):
        self.attempt("project", _known, doc, TOP, "project")
        st = self.structure("", doc)
        blocks = doc.get("data")
        for k, block in enumerate(blocks if isinstance(blocks, list) else [blocks] if blocks
                                  else [], 1):
            name = f"data/{block.get('name', k)}" if isinstance(blocks, list) and \
                isinstance(block, dict) else "data"
            if isinstance(block, dict) and "file" not in block:
                self.add(name, "missing file")
            elif isinstance(block, dict) and not (self.folder / str(block["file"])).is_file():
                self.add(f"{name}/file", f"there is no file {self.folder / str(block['file'])}")
        settings = doc.get("refine") or {}
        if st is not None:
            named = {k: settings[k] for k in ("fix", "free")
                     if isinstance(settings, dict) and settings.get(k)}
            bare = {k: v for k, v in doc.items() if k != "refine"} if named else doc
            before = len(self.found)
            p = self.attempt("project", Project, bare, self.folder)
            if p is not None and p.doc.get("hirshfeld"):
                from .hirshfeld import Rounds
                self.attempt("hirshfeld", Rounds, p)
                p.structure.uncalculated = True
            if p is not None and p.doc.get("data") and len(self.found) == before:
                read = self.attempt("data", p.reflections)
                r = read and self.attempt("refine", p.refinement, read[0])
                for key, names in named.items() if r else ():
                    self.names([names] if isinstance(names, str) else names, r.names, key)

    def powder(self, doc):
        self.attempt("project", _known, doc, {"title", "phases", "patterns", "refine",
                                              "information"}, "powder project")
        self.attempt("refine", PowderProject, {"refine": doc.get("refine")}, self.folder)
        phases, patterns = doc.get("phases") or [], doc.get("patterns") or []
        for key, blocks in ("phases", phases), ("patterns", patterns):
            if not isinstance(blocks, list):
                self.add(key, f"'{key}' is a list: each starts with a dash, '- name: ..'")
                return
        for k, block in enumerate(phases, 1):
            if self.attempt(f"phases/{k}", _known, block, STACKED | PHASE, "phase") is None \
                    and not isinstance(block, dict):
                continue
            where = f"phases/{block.get('name', k)}"
            before = len(self.found)
            if "layers" not in block:
                self.structure(f"{where}/", {key: v for key, v in block.items() if key in TOP})
            if len(self.found) == before:
                self.attempt(where, PowderProject, {"phases": [
                    {n: v for n, v in block.items() if n in STACKED | PHASE}]}, self.folder)
        names = {b.get("name") for b in phases if isinstance(b, dict)}
        for k, block in enumerate(patterns, 1):
            where = f"patterns/{block.get('name', k)}" if isinstance(block, dict) \
                else f"patterns/{k}"
            if isinstance(block, dict) and block.get("file") and \
                    not (self.folder / str(block["file"])).is_file():
                self.add(f"{where}/file", f"there is no file {self.folder / str(block['file'])}")
                continue
            taken = block.get("difference") if isinstance(block, dict) else None
            if isinstance(taken, dict) and taken.get("file") and \
                    not (self.folder / str(taken["file"])).is_file():
                self.add(f"{where}/difference/file",
                         f"there is no file {self.folder / str(taken['file'])}")
                continue
            if isinstance(block, dict) and "crystal" in block:
                if not self.found:                   # it needs its phase
                    self.attempt(where, PowderProject({"phases": phases, "patterns": [block]},
                                                      self.folder).patterns)
                continue
            self.attempt(where, PowderProject({"patterns": [block]}, self.folder).patterns)
            for name in set((isinstance(block, dict) and block.get("phases")) or {}) - names:
                self.add(f"{where}/phases", f"there is no phase {name!r} "
                         f"({', '.join(map(str, names))})")
        if not self.found and phases:
            self.free(doc)

    def free(self, doc):
        """The names in `free`, once everything else is right."""
        settings = doc.get("refine") or {}
        p = self.attempt("project", PowderProject, doc, self.folder)
        if p is None or not patterns_of(doc):
            return
        r = self.attempt("project", PowderRefinement, p.phases, p.patterns(), [["*"]])
        free = settings.get("free")
        if r is not None and isinstance(free, list):
            self.names([n for s in free for n in (s if isinstance(s, list) else [s])], r.names,
                       "free")
        if not self.found:
            r = self.attempt("refine", p.refinement)
            if r is not None:
                self.attempt("refine", r.constraints)


def patterns_of(doc):
    return doc.get("patterns") or []


def not_yaml(e):
    """(where, message) of an error of the YAML reader."""
    at = getattr(e, "problem_mark", None)
    return (f"line {at.line + 1}, column {at.column + 1}" if at else "file",
            "this is not YAML: " + (getattr(e, "problem", None) or str(e))
            + ". A list or a block in one line needs its brackets closed, and a text with a "
            "colon, * or # its quotes")


def find(path):
    """[{where, message}] of all that is wrong in a project file."""
    path = Path(path)
    look = _Search(path.parent)
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        look.add(*not_yaml(e))
        return look.found
    except (OSError, UnicodeError) as e:
        look.add("file", f"{getattr(e, 'strerror', None) or e}: {path}")
        return look.found
    if not isinstance(doc, dict):
        look.add("file", "not a project file: it should start with keys such as cell: or phases:")
        return look.found
    (look.powder if "phases" in doc or "patterns" in doc else look.crystal)(doc)
    return look.found
