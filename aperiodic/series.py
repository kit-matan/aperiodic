"""One refinement after the other through a series of measurements: temperatures, pressures,
compositions... Each starts from the result of its neighbour."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import glob
from pathlib import Path
import re

import numpy as np
import yaml

from .cell import CELL
from .geometry import Geometry
from .parametric import Results, fits
from .project import PowderProject, Project, _known, dump, number

KEYS = {"title", "vary", "unit", "files", "read", "starts", "retry", "cycles", "distances", "plot",
        "output", "formulas", "fits", "table"}
FIGURES = ("figure", "goof", "converged", "from")


@dataclass
class Point:
    """The result at one value of what varies."""
    value: float
    kept: Path                                   # its project
    figure: float                                # Rwp, or wR2 of a single crystal
    goof: float
    converged: bool
    source: str                                  # what it started from
    values: dict = field(default_factory=dict)
    esds: dict = field(default_factory=dict)     # above zero for what was refined
    names: list = field(default_factory=list)    # of the covariance matrix, volumes included
    covariance: object = None


def _number(text):
    """-20, 1.5, m20 or 1p5, as file names have them"""
    text = re.sub(r"^m(?=\d)", "-", text).replace("p", ".")
    try:
        return float(text)
    except ValueError:
        return None


def written_in(path, what):
    """The number behind `what` at the head of a file: 'Temp (K) = 6.778'."""
    with open(path, "rb") as fh:
        text = fh.read(100000).decode("latin-1")
    found = re.search(re.escape(what) + r"""["']?\s*[=:]?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)""",
                      text)
    if not found:
        raise ValueError(f"read: '{what}' with a number is not at the head of {path}")
    return float(found[1])


def listed_in(table, folder):
    """{name of a file: number} out of a table with a line for each measurement:
    {file, value: column, name: column}, columns by their heading or counted from 1."""
    if not isinstance(table, dict) or not {"file", "value"} <= set(table):
        raise ValueError("table: needs 'file' and 'value', the column with the numbers")
    _known(table, {"file", "value", "name"}, "table")
    with open(Path(folder) / table["file"], encoding="utf-8", errors="replace") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    mark = next((m for m in "\t,;" if any(m in ln for ln in lines[:2])), None)
    rows = [[w.strip() for w in ln.lstrip("#").split(mark)] for ln in lines]
    heads, columns = rows[0] if rows else [], {}
    for what in "name", "value":
        column = table.get(what, 1)
        if isinstance(column, int):
            columns[what] = column - 1
        elif column in heads:
            columns[what] = heads.index(column)
        else:
            raise ValueError(f"table: no column '{column}' among {', '.join(heads)}")
    out = {}
    for row in rows:
        if 0 <= min(columns.values()) and max(columns.values()) < len(row):
            try:
                out[Path(row[columns["name"]]).name] = float(row[columns["value"]])
            except ValueError:
                continue                         # a heading
    if not out:
        raise ValueError(f"table: no names and numbers in {table['file']}")
    return out


def find(files, folder, read=None, table=None):
    """[(value, [files])] in rising order of a `files` block: a name with {} where the value stands,
    several of them if there are several patterns, or {value: file or files}. With `read` the value
    is what the files themselves say, and with `table` what a table says of each; the name then
    has * for whatever differs."""
    if read or table:
        if read and table:
            raise ValueError("read, table: only one of them")
        given = listed_in(table, folder) if table else {}
        out = {}
        if not isinstance(files, str):
            raise ValueError(f"{'read' if read else 'table'}: files needs to be one name, with *")
        here = "" if Path(files).is_absolute() else f"{glob.escape(str(folder))}/"
        for path in sorted(glob.glob(here + files)):
            if table and Path(path).name not in given:
                raise ValueError(f"table: {Path(path).name} is not in {table['file']}")
            value = given[Path(path).name] if table else written_in(path, read)
            if value in out:
                raise ValueError(f"files: {out[value][0]} and {path} have the same value")
            out[value] = [str(Path(path).relative_to(folder)) if here else path]
        if not out:
            raise ValueError(f"files: there is no {files} in {folder}")
        return sorted(out.items())
    if isinstance(files, dict):
        out = {float(k): [v] if isinstance(v, str) else list(v) for k, v in files.items()}
    else:
        out, patterns = {}, [files] if isinstance(files, str) else list(files)
        for name in patterns:
            if name.count("{}") != 1:
                raise ValueError(f"files: '{name}' needs one {{}} where the value stands")
            before, after = name.split("{}")
            shape = re.compile(re.escape(before) + r"([-+mp.\d]+)" + re.escape(after))
            found = {}
            here = "" if Path(before).is_absolute() else f"{glob.escape(str(folder))}/"
            for path in glob.glob(f"{here}{glob.escape(before)}*{glob.escape(after)}"):
                path = str(Path(path).relative_to(folder)) if here else path
                match = shape.fullmatch(path)
                value = _number(match[1]) if match else None
                if value is not None:
                    if value in found:
                        raise ValueError(f"files: {found[value]} and {path} have the same value")
                    found[value] = path
            if not found:
                raise ValueError(f"files: there is no {name} in {folder}")
            for value, path in found.items():
                out.setdefault(value, []).append(path)
        short = [v for v, paths in out.items() if len(paths) < len(patterns)]
        if short:
            raise ValueError(f"files: not every pattern has a file for {min(short):g}")
    for paths in out.values():
        for path in paths:
            if not (Path(folder) / path).is_file():
                raise ValueError(f"files: there is no {path}")
    return sorted(out.items())


def route(values, starts):
    """[(value, start, value it follows)] in the order of the refinements: each start goes up to
    the next one, and the lowest also down from there; the value it follows is None at a start."""
    first = sorted(starts)
    lost = [s for s in first if s not in values]
    if lost:
        raise ValueError(f"starts: there is no measurement at {lost[0]:g}")
    out = []
    for k, start in enumerate(first):
        end = first[k + 1] if k + 1 < len(first) else np.inf
        run = [v for v in values if start <= v < end]
        out += [(v, start, None if v == start else run[i - 1]) for i, v in enumerate(run)]
        if k == 0:
            below = [v for v in values if v < start][::-1]
            out += [(v, start, ([start] + below)[i]) for i, v in enumerate(below)]
    return out


def _with_files(doc, paths):
    """The project with other data files."""
    if "phases" in doc or "patterns" in doc:
        if len(doc["patterns"]) != len(paths):
            raise ValueError(f"the project has {len(doc['patterns'])} patterns, but there are "
                             f"{len(paths)} files for each value")
        same = [{**b, "file": str(p)} for b, p in zip(doc["patterns"], paths)]
        for b in same:                           # the format is that of the new files
            if b.get("format", "auto") != "auto" and Path(b["file"]).suffix.lower() == ".xrdml":
                b["format"] = "auto"
        return {**doc, "patterns": same}
    if len(paths) != 1:
        raise ValueError("a single crystal has one file for each value")
    if "data" not in doc:
        raise ValueError("the project needs a 'data' block, for the format of the files")
    return {**doc, "data": {**doc["data"], "file": str(paths[0])}}


class Series:
    def __init__(self, doc, folder=".", output=None):
        _known(doc, KEYS, "series")
        missing = {"files", "starts"} - set(doc)
        if missing:
            raise ValueError(f"series: missing {', '.join(sorted(missing))}")
        self.doc, self.folder = doc, Path(folder)
        self.name, self.unit = doc.get("vary", "temperature"), doc.get("unit", "")
        self.files = dict(find(doc["files"], self.folder, doc.get("read"),
                               doc.get("table")))
        starts = doc["starts"]
        if isinstance(starts, str):
            starts = {min(self.files): starts}
        self.starts = {float(k): v for k, v in starts.items()}
        self.route = route(list(self.files), self.starts)
        self.output = Path(output) if output else self.folder / doc.get("output", "series")
        self.pairs = doc.get("distances") or []
        if not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in self.pairs):
            raise ValueError("distances: a list of pairs of atoms, such as [[Fe1, O1]]")
        self.points = {}
        self.powder = None

    @classmethod
    def load(cls, path, output=None):
        with open(path, encoding="utf-8", errors="replace") as fh:
            doc = yaml.safe_load(fh)
        if not isinstance(doc, dict) or "files" not in doc:
            raise ValueError(f"{path}: not the file of a series, which has 'files' and 'starts'")
        return cls(doc, Path(path).parent, output)

    def _start(self, start):
        path = self.folder / self.starts[start]
        with open(path, encoding="utf-8", errors="replace") as fh:
            return yaml.safe_load(fh)

    def _refined(self, doc, paths):
        """(figure, goof, converged, new document, values, esds, refinement, (names, covariance))"""
        doc = _with_files(doc, [(self.folder / p).resolve() for p in paths])
        self.powder = powder = "phases" in doc or "patterns" in doc
        p = (PowderProject if powder else Project)(doc, self.folder)
        cycles = self.doc.get("cycles", p.settings.get("cycles", 50))
        if powder and not p.phases:
            return self._lines(p, cycles)
        r = p.refinement() if powder else p.refinement(p.reflections()[0])
        res = r.refine(cycles=cycles)
        values, esds = dict(res.values), dict(res.esds)
        phases = [(f"{ph.name}:", ph) for ph in r.phases] if powder else [("", None)]
        kept = [k for k, n in enumerate(r.names) if esds.get(n, 0) > 0]
        names, rows = [r.names[k] for k in kept], list(np.eye(len(r.names))[kept])
        for prefix, ph in phases:
            st = ph.structure if ph else r.structure
            slope = self._cell(prefix, st, r, ph, values, esds)
            if slope is not None and esds[f"{prefix}V"] > 0:
                names.append(f"{prefix}V")
                rows.append(slope)
            self._bonds(prefix, st, r, ph, p, values, esds)
        if powder:
            for name, s in res.patterns.items():
                for phase, v in s["phases"].items():
                    if "weight_fraction" in v:
                        where = f"{name}/" if len(res.patterns) > 1 else ""
                        values[f"{where}{phase}:weight_fraction"] = v["weight_fraction"]
        return (res.Rwp if powder else res.wR2, res.goof, bool(res.converged), p.updated(r),
                values, esds, r, (names, np.array(rows) @ r.covariance @ np.array(rows).T))

    @staticmethod
    def _lines(p, cycles):
        """The same of a pattern of which only the lines are fitted."""
        r = p.lines()
        res = r.refine(cycles)
        kept = [k for k, n in enumerate(r.names) if res.esds.get(n, 0) > 0]
        return (res.Rwp, res.goof, res.converged, p.with_lines(r), res.values, res.esds, r,
                ([r.names[k] for k in kept], r.covariance[np.ix_(kept, kept)]))

    @staticmethod
    def _cell(prefix, st, r, ph, values, esds):
        """The volume with its esd; its slopes by all parameters."""
        if ph is None:
            return None
        names = [f"{prefix}{c}" for c in CELL]
        cell = st.cell
        step = np.array([1e-5] * 3 + [1e-4] * 3)
        slope = [(type(cell)(*(np.array(cell.parameters) + step * e)).volume - cell.volume)
                 / (step @ e) for e in np.eye(6)]
        where = [r.names.index(n) for n in names]
        row = np.zeros(len(r.names))
        row[where] = slope
        values[f"{prefix}V"] = cell.volume
        esds[f"{prefix}V"] = float(np.sqrt(max(row @ r.covariance @ row, 0)))
        return row

    def _bonds(self, prefix, st, r, ph, p, values, esds):
        labels = [a.label for a in st.atoms]
        pairs = [pair for pair in self.pairs if set(pair) <= set(labels)]
        if not pairs or ph and ph.lebail:
            return
        g = Geometry.of(r, ph) if ph else Geometry.of(r, cell_esd=p.cell_esd)
        for first, second in pairs:
            near = [b for b in g.neighbours(labels.index(first))
                    if st.atoms[b.image.atom].label == second]
            if near:                             # the shortest; the mean over t if modulated
                bond = min(near, key=lambda b: b.distance[1][0])
                values[f"{prefix}{first}-{second}"], esds[f"{prefix}{first}-{second}"] = \
                    map(float, bond.distance[1])

    def run(self, report=lambda point, refinement: None):
        """Refine them all. If one fits worse than its neighbour did, or does not converge, it is
        also tried from the start itself, and the better one is kept."""
        self.output.mkdir(parents=True, exist_ok=True)
        docs = {}
        for value, start, before in self.route:
            tries = [(docs[before], f"{before:g}")] if before in docs else []
            if not tries:
                tries = [(self._start(start), "start")]
            best, k = None, 0
            while k < len(tries):
                doc, source = tries[k]
                k += 1
                try:
                    out = self._refined(doc, self.files[value])
                except (ValueError, np.linalg.LinAlgError) as e:
                    out, failure = None, e
                if out and (best is None or (not out[2], out[0]) < (not best[0][2], best[0][0])):
                    best = out, source
                poor = out is None or not out[2] or (
                    before in self.points and out[1] > 1.5 * self.points[before].goof)
                if poor and self.doc.get("retry", True) and source != "start" and k == 1:
                    tries.append((self._start(start), "start"))
            if best is None:
                raise ValueError(f"{self.name} {value:g}: {failure}")
            (figure, goof, converged, doc, values, esds, r, kept), source = best
            path = self.output / f"{self.name}_{value:g}.yaml"
            dump(doc, path)
            docs[value] = doc
            self.points[value] = Point(value, path, figure, goof, converged, source, values, esds,
                                       *kept)
            report(self.points[value], r)
        return [self.points[v] for v in sorted(self.points)]

    # the table ------------------------------------------------------------------------
    def table(self, path=None):
        """Write everything that is refined anywhere, with esds, one line for each value."""
        points = [self.points[v] for v in sorted(self.points)]
        names = list(dict.fromkeys(
            n for p in points for n in p.values
            if p.esds.get(n, 0) > 0 or n.endswith(":weight_fraction")))
        path = Path(path or self.output / "series.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            out = csv.writer(fh)
            out.writerow([self.name, *FIGURES, *(c for n in names for c in (n, f"esd {n}"))])
            for p in points:
                out.writerow([f"{p.value:.12g}", f"{p.figure:.5f}", f"{p.goof:.4f}",
                              int(p.converged), p.source,
                              *(f"{v:.9g}" if v is not None else "" for n in names
                                for v in (p.values.get(n), p.esds.get(n)))])
        np.savez_compressed(self.output / "covariances.npz", values=[p.value for p in points],
                            **{f"names{k}": np.array(p.names, str) for k, p in enumerate(points)},
                            **{f"covariance{k}": p.covariance for k, p in enumerate(points)})
        return path

    def functions(self, table):
        """(Results with the formulas, fits) of what stands in the folder of the series. The
        formulas are written to formulas.csv, the fits to fits.csv."""
        kept = self.output / "covariances.npz"
        if not kept.is_file():
            raise ValueError(f"there is no {kept}: run the series again, without --table")
        x = table[self.name]
        with np.load(kept) as file:
            if len(x) != len(file["values"]) or not np.allclose(file["values"], x, 1e-9, 0):
                raise ValueError(f"{kept} and series.csv are not of the same run")
            matrices = [([str(n) for n in file[f"names{k}"]], file[f"covariance{k}"])
                        for k in range(len(x))]
        out = Results(self.name, x, {n: v for n, v in table.items() if n != self.name},
                      {n[4:]: v for n, v in table.items() if n.startswith("esd ")}, matrices)
        formulas = self.doc.get("formulas") or {}
        if not isinstance(formulas, dict):
            raise ValueError("formulas: {name: formula}, such as {b/c: 'TiO2:b / TiO2:c'}")
        for name, text in formulas.items():
            out.add(str(name), text)
        if formulas:
            with open(self.output / "formulas.csv", "w", newline="", encoding="utf-8") as fh:
                write = csv.writer(fh)
                write.writerow([self.name, *(c for n in formulas for c in (n, f"esd {n}"))])
                for k, value in enumerate(x):
                    write.writerow([f"{value:g}", *(f"{v[k]:.9g}" for n in formulas
                                                    for v in (out.values[n], out.esds[n]))])
        done = fits(out, self.doc.get("fits") or [])
        if done:
            with open(self.output / "fits.csv", "w", newline="", encoding="utf-8") as fh:
                write = csv.writer(fh)
                write.writerow(["columns", "parameter", "value", "esd", "chi2", "freedom"])
                for f in done:
                    for n, v, e in zip(f.names, f.values, f.esds):
                        write.writerow(["; ".join(row[0] for row in f.rows), n, f"{v:.9g}",
                                        f"{e:.3g}", f"{f.chi2:.5g}", f.free])
        return out, done


def described(fit):
    """A fit, in lines."""
    lines = [f"{column} = {equation.text.split('=', 1)[1].strip()}, {int(ok.sum())} values"
             for column, equation, ok in fit.rows]
    if fit.columns:                              # b1 may have been meant as a parameter
        lines.append("  with the refined values of " + ", ".join(fit.columns))
    for n, v, e in zip(fit.names, fit.values, fit.esds):
        lines.append(f"  {n:14s} " + (number(v, e) if np.isfinite(e) else f"{v:.6g}, undetermined"))
    figure = f"chi^2 {fit.chi2:.4g} for {fit.free} degrees of freedom"
    if fit.free > 0 and fit.chi2 > fit.free:
        figure += f"; the esds are multiplied by {np.sqrt(fit.chi2 / fit.free):.3g}"
    return lines + [f"  {figure}" + ("" if fit.converged else "  NOT CONVERGED")]


def read_table(path):
    """{column: numbers} of a series.csv; the first column is what varies."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    head, rows = rows[0], rows[1:]
    out = {}
    for k, name in enumerate(head):
        if name != "from":
            out[name] = np.array([float(r[k]) if r[k] else np.nan for r in rows])
    return out


def expansion(x, y, esd):
    """Mean relative change of a length per unit of x, with esd, by a weighted straight line."""
    good = np.isfinite(y) & np.isfinite(esd) & (esd > 0)
    if good.sum() < 3:
        return None
    A = np.column_stack([np.ones(good.sum()), x[good] - x[good].mean()])
    w = 1 / esd[good]
    N = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
    c = N @ (A * w[:, None]).T @ (y[good] * w)
    left = (y[good] - A @ c) * w
    scale = max(1.0, np.sqrt(left @ left / max(good.sum() - 2, 1)))
    return c[1] / c[0], np.sqrt(N[1, 1]) * scale / c[0]


