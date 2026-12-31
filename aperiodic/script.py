"""Refinements from Python, and in steps.

    from aperiodic.script import Job
    job = Job("pbso4.yaml")
    job["patterns/xray/limits"] = [16, 158.4]
    job.free("PbSO4:a", "PbSO4:b", "PbSO4:c")
    print(job.refine().Rwp)
    job.write("step5")
"""
from __future__ import annotations

import copy
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

from .beside import CrystalPattern
from .project import PowderProject, Project, dump, with_paths

STEP = {"name", "copy", "set", "free", "fix", "cycles", "save"}


def _flat(items):
    items = [items] if isinstance(items, str) else items or []
    return [name for item in items for name in ([item] if isinstance(item, str) else item)]


class Job:
    """A project to work on. `doc` is the content of its file, as lists and dictionaries, and may
    be changed as you like; job["phases/NaCl/atoms/Na/U"] is a shorter way into it. A phase, a
    pattern, an atom, a set of data are found by name or by their number, from 1."""

    def __init__(self, project, folder=None):
        if isinstance(project, dict):
            self.doc, self.folder = copy.deepcopy(project), Path(folder or ".")
        else:
            p = Project.load(project)
            self.doc, self.folder = p.doc, p.folder
        self.refinement = self.result = None

    @classmethod
    def from_files(cls, *files, output, names=None, bank=None):
        """A new project, written to `output`, of patterns, the instrument file of each and
        phases as CIFs, as `import-gsas` takes them; `names` are for the patterns. What could not
        be taken over stands in `notes`."""
        from .gsas import convert
        notes = convert([str(f) for f in files], str(output), None, bank, names)[1]
        job = cls(output)
        job.notes = notes
        return job

    # its content ---------------------------------------------------------------------------
    def _find(self, path, make=False):
        """(what holds the last part of the path, its key there)"""
        parts, at = [p for p in str(path).split("/") if p], self.doc
        if not parts:
            raise KeyError("an empty name")
        for depth, part in enumerate(parts):
            key = part
            if isinstance(at, list):
                names = [str(v.get("name", v.get("label"))) if isinstance(v, dict) else None
                         for v in at]
                if part in names:
                    key = names.index(part)
                elif part.isdigit() and 1 <= int(part) <= len(at):
                    key = int(part) - 1
                else:
                    raise KeyError(f"{path}: no '{part}' among " + (", ".join(
                        n for n in names if n not in (None, "None")) or f"{len(at)} of them"))
            elif not isinstance(at, dict):
                raise KeyError(f"{path}: '{parts[depth - 1]}' has no parts")
            if depth == len(parts) - 1:
                return at, key
            if isinstance(at, dict) and at.get(key) is None:
                if not make:
                    raise KeyError(f"{path}: there is no '{part}'")
                at[key] = {}
            at = at[key]

    def __getitem__(self, path):
        at, key = self._find(path)
        if isinstance(at, dict) and key not in at:
            raise KeyError(f"{path}: there is no '{key}'")
        return at[key]

    def __setitem__(self, path, value):
        at, key = self._find(path, make=True)
        at[key] = copy.deepcopy(value)

    def __delitem__(self, path):
        at, key = self._find(path)
        del at[key]

    @property
    def project(self):
        """The `Project` or `PowderProject` as it now is, checked as when it is read."""
        doc = copy.deepcopy(self.doc)
        powder = "phases" in doc or "patterns" in doc
        return (PowderProject if powder else Project)(doc, self.folder)

    @property
    def powder(self):
        return "phases" in self.doc or "patterns" in self.doc

    # what is refined -----------------------------------------------------------------------
    def free(self, *names):
        """Refine these parameters too; names may hold '*'. A crystal refines everything that is
        not held, so there it takes names out of `fix`, and the occupancies of full sites, which
        are held without being named there, go into `free`."""
        settings = self.doc.setdefault("refine", {})
        if self.powder:
            old = _flat(settings.get("free"))
            settings["free"] = old + [n for n in _flat(names) if n not in old]
        else:
            full, names = self.project.full_sites(), _flat(names)
            sites = [n for n in names if any(fnmatchcase(s, n) for s in full)]
            old = _flat(settings.get("free"))
            if sites:
                settings["free"] = old + [n for n in sites if n not in old]
            fixed = _flat(settings.get("fix"))
            self._leave(settings, "fix", [n for n in names if n not in sites or any(
                fnmatchcase(f, n) for f in fixed)])

    def fix(self, *names):
        """Refine these no longer. For a powder they must be named as in `free`, or by a pattern
        that covers names there."""
        settings = self.doc.setdefault("refine", {})
        if self.powder:
            self._leave(settings, "free", names)
        else:
            names, old = _flat(names), _flat(settings.get("fix"))
            settings["fix"] = old + [n for n in names if n not in old]
            freed = [f for f in _flat(settings.get("free"))
                     if not any(fnmatchcase(f, n) for n in names)]
            for f in freed:
                if any(fnmatchcase(n, f) for n in names):
                    raise ValueError(f"'free: {f}' refines it: say there what is to be refined")
            settings["free"] = freed
            if not freed:
                del settings["free"]

    @staticmethod
    def _leave(settings, key, names):
        old, names = _flat(settings.get(key)), _flat(names)
        for name in names:
            if not any(n == name or fnmatchcase(n, name) for n in old):
                raise ValueError(f"'{name}' is not in '{key}': {', '.join(old) or 'empty'}")
        settings[key] = [n for n in old if not any(
            n == name or fnmatchcase(n, name) for name in names)]

    # results -------------------------------------------------------------------------------
    def _made(self, still=False):
        p = self.project
        if still and self.powder and not p.settings.get("free"):
            p.settings["free"] = ["*:scale"]                # not moved, but it must have one
        if self.powder:
            return p, p.refinement(), None
        data = p.reflections()[0]
        return p, p.refinement(data), data

    def refine(self, cycles=None):
        """Least squares. The refined values go into `doc`; the result has R values, `values` and
        `esds` by the names of the parameters."""
        p, r, data = self._made()
        result = r.refine(cycles=cycles or p.settings.get("cycles", 50))
        self.doc = p.updated(r)
        self._last, self.refinement, self.result = (p, data), r, result
        return result

    def calculate(self):
        """The same without a change of any parameter."""
        p, r, data = self._made(still=True)
        self._last, self.refinement, self.result = (p, data), r, r.evaluate()
        return self.result

    def _done(self):
        if self.refinement is None:
            raise ValueError("refine or calculate first")
        return self.refinement

    def _index(self, r, name):
        names = [pat.name for pat in r.patterns]
        if name is None and len(names) == 1:
            return 0
        if name not in names:
            raise ValueError("choose a pattern: " + ", ".join(names))
        return names.index(name)

    def pattern(self, name=None):
        """x, observed, calculated, background and sigma of a pattern after the last refinement."""
        r = self._done()
        i = self._index(r, name)
        start = sum(len(p.x) for p in r.patterns[:i])
        pat = r.patterns[i]
        return SimpleNamespace(
            name=pat.name, x=pat.x, observed=pat.y, calculated=r.yc[start:start + len(pat.x)],
            background=None if pat.signed else pat.background_curve(), sigma=pat.sigma)

    def reflections(self, phase=None, pattern=None):
        """Of a phase in a pattern: a dictionary with H, m, d, position, Io, sigma, Ic, |F|^2 on
        the absolute scale. Of a crystal: H, Io, sigma, Ic."""
        r = self._done()
        if not self.powder:
            return {"H": r.data.H, "Io": r.data.I, "sigma": r.data.sigma, "Ic": self.result.Ic}
        i = self._index(r, pattern)
        if isinstance(r.patterns[i], CrystalPattern):
            data = r.patterns[i].data
            return {"H": data.H, "Io": data.I, "sigma": data.sigma,
                    "Ic": self.pattern(pattern).calculated}
        found = {ph.name: ph for ph in r.phases_in(r.patterns[i])}
        if phase is None and len(found) == 1:
            phase = next(iter(found))
        if phase not in found:
            raise ValueError("choose a phase: " + ", ".join(found))
        return r.reflection_table(i, found[phase], self.pattern(pattern).calculated)

    def simulate(self, limits=None, step=None, **options):
        """Patterns calculated on points of their own, as `simulate` does: [x, observed,
        calculated..] as from `pattern`; `peak`, `background`, `seed` (for counting statistics),
        and for a crystal `wavelength`, `width`, `radiation`, `order`."""
        from .simulate import Simulation
        s = Simulation(self.project, limits, step, options.pop("peak", None),
                       options.pop("background", None), options.pop("seed", None), **options)
        return [SimpleNamespace(name=pat.name, x=pat.x, observed=pat.y, calculated=curve,
                                background=None if pat.signed else pat.background_curve(),
                                sigma=pat.sigma)
                for pat, curve in zip(s.refinement.patterns, s.curves)]

    # files ---------------------------------------------------------------------------------
    def save(self, path):
        """The project alone, as it now is."""
        path = Path(path)
        self.project                                # so that no wrong one is written
        dump(with_paths(self.doc, self.folder, path.parent), path)

    def write(self, output, plot=False):
        """All files that `refine -o OUTPUT` writes, for the last refinement; returns their
        names."""
        from .__main__ import write_crystal, write_powder
        r, (p, data) = self._done(), self._last
        if self.powder:
            return write_powder(p, r, self.result, Path(output), plot)
        return write_crystal(p, r, self.result, Path(output), data)

    # steps ---------------------------------------------------------------------------------
    def step(self, free=(), fix=(), set=None, copy=None, cycles=None, save=None, name=None):
        """Change what `set` names, {"patterns/xray/limits": [16, 158]}, give what `copy` names
        the present value of something else, {to: from}, free and fix parameters, refine, and save
        the project under `save`, a name in its folder."""
        for path, other in (copy or {}).items():
            self[path] = self[other]
        for path, value in (set or {}).items():
            self[path] = value
        if fix:
            self.fix(*_flat(fix))
        if free:
            self.free(*_flat(free))
        result = self.refine(cycles)
        if save:
            self.save(self.folder / save)
        return result

    def run(self, steps, report=None):
        """Do several steps, a list of dictionaries with the arguments of `step`; each begins with
        the values of the one before. report(number, step, job) is called after each."""
        if not isinstance(steps, list) or not steps or not all(
                isinstance(s, dict) for s in steps):
            raise ValueError("steps are a list, and each has some of " + ", ".join(sorted(STEP)))
        for k, step in enumerate(steps, 1):
            if set(step) - STEP:
                raise ValueError(f"step {k}: unknown key(s) {', '.join(sorted(set(step) - STEP))}; "
                                 f"known: {', '.join(sorted(STEP))}")
        for k, step in enumerate(steps, 1):
            try:
                self.step(**step)
            except (KeyError, ValueError) as e:
                raise ValueError(f"step {k}, {step.get('name', '')}: {e.args[0]}") from e
            if report:
                report(k, step, self)
        return self.result

    def figures(self):
        """{pattern: Rwp} of a powder, or {"R1": .., "wR2": ..}"""
        self._done()
        if self.powder:
            return {name: s["Rwp"] for name, s in self.result.patterns.items()}
        return {"R1": self.result.R1, "wR2": self.result.wR2}
